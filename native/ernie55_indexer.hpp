#pragma once

// Paged Lightning Indexer scoring and single-launch 1024-thread radix top-K
// selection for ERNIE 5.5 MLA-DSA. Preserves exact (score, ~idx) tie-breaking
// in exact mode and uses Metal 4 MPP matmul2d(16, 32, 16) (BK=16, tail-NaN safe)
// on NAX GPUs for non-exact prefill chunks.

#include "metal_kernel.hpp"
#include "row_contiguous.hpp"
#include <mlx/mlx.h>
#include <mlx/primitives.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vf::ernie55 {

inline bool ernie55_vec_decode_enabled() {
    // VESPERFORGE_ERNIE55_VEC_DECODE=0 disables widened BK=32 Lightning Indexer
    // scoring and vectorized HCA/MLA decode attention kernels for comparison.
    const char* value = std::getenv("VESPERFORGE_ERNIE55_VEC_DECODE");
    return value == nullptr || std::string_view(value) != "0";
}

inline bool ernie55_indexer_pipe_enabled() {
    // VESPERFORGE_ERNIE55_INDEXER_PIPE=0 disables one-tile lag evaluation
    // pipelining in select_mla_dsa_indices for comparison.
    const char* value = std::getenv("VESPERFORGE_ERNIE55_INDEXER_PIPE");
    return value == nullptr || std::string_view(value) != "0";
}

inline bool ernie55_radix_chunk_loop_enabled() {
    // VESPERFORGE_ERNIE55_RADIX_CHUNK_LOOP=0 disables chunk-wise radix loops
    // in radix_select_chunks for stock comparison.
    const char* value = std::getenv("VESPERFORGE_ERNIE55_RADIX_CHUNK_LOOP");
    return value == nullptr || std::string_view(value) != "0";
}

inline bool ernie55_radix_seg_enabled() {
    // VESPERFORGE_ERNIE55_RADIX_SEG=0 disables multi-TG segmented radix chunk
    // selection for narrow batches and falls back to the single-TG chunk loop.
    const char* value = std::getenv("VESPERFORGE_ERNIE55_RADIX_SEG");
    return value == nullptr || std::string_view(value) != "0";
}

inline bool ernie55_radix_refine_bin_enabled() {
    // VESPERFORGE_ERNIE55_RADIX_REFINE_BIN=0 disables refined 6-bit mantissa
    // high-bin partitioning in segmented radix top-K and falls back to >> 21u.
    const char* value = std::getenv("VESPERFORGE_ERNIE55_RADIX_REFINE_BIN");
    return value == nullptr || std::string_view(value) != "0";
}

inline int ernie55_radix_seg_mode() {
    // VESPERFORGE_ERNIE55_RADIX_SEG_MODE selects segmented radix scheduling for
    // A/B runs: 0 = force legacy 16-seg narrow-GPU schedule, 1 = force wide-GPU
    // schedule, unset = auto (vf::device_gpu_cores() > 32).
    const char* value = std::getenv("VESPERFORGE_ERNIE55_RADIX_SEG_MODE");
    if (value == nullptr) {
        return -1;
    }
    if (std::string_view(value) == "0") {
        return 0;
    }
    if (std::string_view(value) == "1") {
        return 1;
    }
    return -1;
}

}  // namespace vf::ernie55

namespace vf::ernie55::indexer_detail {

namespace mx = mlx::core;
using Array = mx::array;

inline constexpr int kIndexerMaxPages = 16;
inline constexpr int kRadixMaxChunks = 16;

inline thread_local uint64_t indexer_bk32_dispatches = 0;
inline thread_local uint64_t indexer_nax_dispatches = 0;
inline thread_local uint64_t indexer_pipe_lag_evals = 0;
inline std::atomic<uint64_t> indexer_radix_chunk_loop_hits{0};
inline std::atomic<uint64_t> indexer_radix_seg_hits{0};

inline uint64_t indexer_radix_chunk_loop_hit_count() noexcept {
    return indexer_radix_chunk_loop_hits.load(std::memory_order_relaxed);
}

inline uint64_t indexer_radix_seg_hit_count() noexcept {
    return indexer_radix_seg_hits.load(std::memory_order_relaxed);
}

inline void validate_indexer_pages(int d_idx, const std::vector<Array>& page_rows_list,
                                   int page_rows, int batch_rows) {
    if ((d_idx % 8) != 0) throw std::invalid_argument("indexer d_idx must be a multiple of 8");
    if (page_rows <= 0) throw std::invalid_argument("indexer page_rows must be positive");
    if (page_rows_list.empty()) throw std::invalid_argument("indexer page_rows_list must not be empty");
    const int64_t needed_pages =
        (static_cast<int64_t>(batch_rows) + page_rows - 1) / page_rows;
    if (needed_pages > kIndexerMaxPages) {
        throw std::invalid_argument("indexer batch_rows exceeds kIndexerMaxPages");
    }
    if (static_cast<int64_t>(batch_rows) > static_cast<int64_t>(page_rows_list.size()) * page_rows) {
        throw std::invalid_argument("indexer batch_rows exceeds page_rows_list capacity");
    }
    for (size_t i = 0; i < page_rows_list.size(); ++i) {
        const int64_t rem = static_cast<int64_t>(batch_rows) - static_cast<int64_t>(i) * page_rows;
        const int64_t min_rows = std::max<int64_t>(0, std::min<int64_t>(page_rows, rem));
        if (page_rows_list[i].ndim() != 2 || page_rows_list[i].shape(0) < min_rows ||
            page_rows_list[i].shape(1) != d_idx) {
            throw std::invalid_argument("indexer page row capacity is shorter than batch_rows");
        }
    }
}

// Returns true only when `a` is a row contiguous [rows, cols] array of 2-byte elements that starts
// on an 8-byte boundary now or is certain to after evaluation. `AsType` and `Full` keep the strides
// of their input. They can also reuse its buffer and offset when the element sizes match.
inline bool is_vec4_aligned_2d(const Array& a, int cols, int depth = 0) {
    if (depth > 8 || a.itemsize() != 2 || a.ndim() != 2 || a.shape(0) <= 0 || cols <= 0 ||
        a.shape(1) != cols || (cols % 4) != 0) {
        return false;
    }
    if (a.status() != Array::Status::unscheduled && a.data_shared_ptr() != nullptr) {
        return a.flags().row_contiguous && a.strides(1) == 1 &&
               (a.shape(0) == 1 || a.strides(0) == cols) &&
               (reinterpret_cast<uintptr_t>(a.data<void>()) % 8u) == 0u;
    }
    if (!a.has_primitive()) {
        return false;
    }
    const std::string_view op = a.primitive().name();
    if (op == "Concatenate" || op == "CustomKernel") {
        return true;
    }
    if (a.inputs().empty()) {
        return false;
    }
    const Array& in = a.inputs()[0];
    if (op == "Full" && is_single_element_fill(in)) {
        return true;
    }
    if (op == "AsType" && in.itemsize() != a.itemsize()) {
        return is_known_row_contiguous(in);
    }
    return (op == "AsType" || op == "Full" || op == "SliceUpdate" || op == "Contiguous" || op == "Copy") &&
           is_vec4_aligned_2d(in, cols, depth + 1);
}

inline bool is_bf16_vec4_aligned_2d(const Array& a, int expected_cols) {
    return a.dtype() == mx::bfloat16 && is_vec4_aligned_2d(a, expected_cols);
}

inline Array materialize_bf16_vec4_aligned_2d(const Array& p, int expected_cols) {
    if (is_bf16_vec4_aligned_2d(p, expected_cols)) {
        return p;
    }
    Array c = mx::contiguous(p);
    mx::eval(c);
    if (is_bf16_vec4_aligned_2d(c, expected_cols)) {
        return c;
    }
    const size_t nbytes = c.nbytes();
    auto buf = mx::allocator::malloc(nbytes);
    if (nbytes > 0) {
        std::memcpy(buf.buffer().raw_ptr(), c.data<void>(), nbytes);
    }
    return Array(std::move(buf), c.shape(), c.dtype());
}

inline Array make_i32_arr(const int32_t* data, const mx::Shape& shape) {
    size_t n = 1;
    for (int d : shape) n *= static_cast<size_t>(d);
    auto buf = mx::allocator::malloc(n * sizeof(int32_t));
    std::memcpy(buf.buffer().raw_ptr(), data, n * sizeof(int32_t));
    return Array(std::move(buf), shape, mx::int32);
}

inline std::vector<std::string> paged_inputs(const char* prefix, int n_fixed,
                                             const std::vector<std::string>& fixed, int n_pages) {
    std::vector<std::string> out = fixed;
    out.reserve(static_cast<size_t>(n_fixed + n_pages));
    for (int i = 0; i < n_pages; ++i) out.push_back(std::string(prefix) + std::to_string(i));
    return out;
}

inline std::vector<Array> bind_pages(std::vector<Array> args, const std::vector<Array>& pages, int n_max) {
    args.reserve(args.size() + static_cast<size_t>(n_max));
    for (int i = 0; i < n_max; ++i) args.push_back(pages[static_cast<size_t>(i) < pages.size() ? static_cast<size_t>(i) : 0]);
    return args;
}

inline Array score_pages_simd_bk32(const Array& iq, const Array& u, const std::vector<Array>& page_rows_list,
                                   const Array& old_counts, int page_rows, int batch_rows, int batch_base_idx,
                                   bool pages_verified_aligned = false) {
    const int q_len = iq.shape(0), h_idx = iq.shape(1), d_idx = iq.shape(2);
    std::vector<Array> safe_pages;
    const std::vector<Array>* bound_pages = &page_rows_list;
    if (!pages_verified_aligned) {
        safe_pages.reserve(page_rows_list.size());
        for (const Array& p : page_rows_list) {
            safe_pages.push_back(materialize_bf16_vec4_aligned_2d(p, d_idx));
        }
        bound_pages = &safe_pages;
    }
    const std::array<int32_t, 4> pvals{q_len, batch_rows, batch_base_idx, page_rows};
    auto args = bind_pages({mx::contiguous(iq), mx::contiguous(u), old_counts, make_i32_arr(pvals.data(), {4})},
                           *bound_pages, kIndexerMaxPages);
    static const auto bk32_kernel = vf::metal_kernel(
        "vf_ernie55_indexer_paged_simd_bk32",
        paged_inputs("page", 4, {"iq", "u", "old_counts", "params"}, kIndexerMaxPages), {"keys"},
        R"metal(
        #include <metal_simdgroup_matrix>
        constexpr int BK = 32, KPAD = D_IDX + 8, K_TILES = D_IDX / 8;
        const int k_tile = int(threadgroup_position_in_grid.x) * BK, q_tile = int(threadgroup_position_in_grid.y) * BQ;
        const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        const int q_len = params[0], batch_rows = params[1], batch_base = params[2], page_rows = params[3];
        if (k_tile >= batch_rows || q_tile >= q_len) return;
        const int q_take = min(BQ, q_len - q_tile), k_take = min(BK, batch_rows - k_tile);
        int max_old = 0;
        for (int qi = 0; qi < q_take; ++qi) max_old = max(max_old, old_counts[q_tile + qi]);
        if (batch_base + k_tile >= max_old) {
            for (uint idx = tid; idx < uint(q_take * k_take); idx += 256u)
                keys[size_t(q_tile + int(idx) / k_take) * uint(batch_rows) + uint(k_tile + int(idx) % k_take)] = 0xFFFFFFFFu;
            return;
        }
        const device bfloat* pp[16] = {page0,page1,page2,page3,page4,page5,page6,page7,page8,page9,page10,page11,page12,page13,page14,page15};
        threadgroup bfloat k_shared[BK * KPAD];
        for (int idx = int(tid); idx < BK * (D_IDX / 4); idx += 256) {
            const int r = idx / (D_IDX / 4), d = (idx % (D_IDX / 4)) * 4;
            vec<bfloat, 4> v = vec<bfloat, 4>(bfloat(0.0f));
            if (r < k_take) {
                const int rb = k_tile + r;
                v = *(const device vec<bfloat, 4>*)(pp[rb / page_rows] + size_t(rb % page_rows) * uint(D_IDX) + uint(d));
            }
            *(threadgroup vec<bfloat, 4>*)(&k_shared[r * KPAD + d]) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint fr = ((lane >> 2) & 4u) + ((lane >> 1) & 3u), fc = (((lane >> 2) & 2u) | (lane & 1u)) * 2u;
        threadgroup float hw[H_IDX][BK];
        for (int qi = 0; qi < q_take; ++qi) {
            const int t = q_tile + qi, old_cnt = old_counts[t];
            if (batch_base + k_tile >= old_cnt) {
                if (tid < uint(k_take)) keys[size_t(t) * uint(batch_rows) + uint(k_tile + int(tid))] = 0xFFFFFFFFu;
                continue;
            }
            for (int hb = int(sg) * 8; hb < H_IDX; hb += 64) {
                const int h = hb + int(fr);
                const bool valid_h = h < H_IDX;
                const device T* qr = iq + (size_t(t) * uint(H_IDX) + uint(valid_h ? h : 0)) * uint(D_IDX);
                float2 q_reg[K_TILES];
                for (int tile = 0; tile < K_TILES; ++tile) {
                    const int kd_q = tile * 8 + int(fc);
                    q_reg[tile] = valid_h ? float2(float(qr[kd_q]), float(qr[kd_q + 1])) : float2(0.0f);
                }
                const float uw = valid_h ? u[size_t(t) * uint(H_IDX) + uint(h)] : 0.0f;
                for (int kb = 0; kb < 4; ++kb) {
                    const int k0 = kb * 8;
                    if (k0 >= k_take) break;
                    simdgroup_matrix<float, 8, 8> acc(0.0f);
                    for (int tile = 0; tile < K_TILES; ++tile) {
                        const int kd_k = tile * 8 + int(fr);
                        const float2 kv = float2(float(k_shared[(k0 + int(fc)) * KPAD + kd_k]),
                                                 float(k_shared[(k0 + int(fc) + 1) * KPAD + kd_k]));
                        simdgroup_matrix<float, 8, 8> km, qm;
                        reinterpret_cast<thread float2&>(km.thread_elements()) = kv;
                        reinterpret_cast<thread float2&>(qm.thread_elements()) = q_reg[tile];
                        simdgroup_multiply_accumulate(acc, qm, km, acc);
                    }
                    if (valid_h) {
                        const float2 d0 = reinterpret_cast<thread float2&>(acc.thread_elements());
                        hw[h][k0 + int(fc)] = max(0.0f, d0[0]) * uw;
                        hw[h][k0 + int(fc) + 1] = max(0.0f, d0[1]) * uw;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < uint(k_take)) {
                const int col = k_tile + int(tid);
                uint ok = 0xFFFFFFFFu;
                if (batch_base + col < old_cnt) {
                    float sum = 0.0f;
                    for (int h = 0; h < H_IDX; ++h) sum += hw[h][tid];
                    if (!metal::isnan(sum)) {
                        if (sum == 0.0f) sum = 0.0f;
                        const uint bits = as_type<uint>(sum);
                        ok = ~((bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u));
                    }
                }
                keys[size_t(t) * uint(batch_rows) + uint(col)] = ok;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        )metal");
    const int bq = (q_len >= 4) ? 4 : q_len;
    ++indexer_bk32_dispatches;
    return bk32_kernel(args, {{q_len, batch_rows}}, {mx::uint32},
                       {((batch_rows + 31) / 32) * 256, (q_len + bq - 1) / bq, 1}, {256, 1, 1},
                       {{"T", iq.dtype()}, {"H_IDX", h_idx}, {"D_IDX", d_idx}, {"BQ", bq}}, std::nullopt, false, {})[0];
}

inline Array score_pages_simd(const Array& iq, const Array& u, const std::vector<Array>& page_rows_list,
                              const Array& old_counts, int page_rows, int batch_rows, int batch_base_idx) {
    const int q_len = iq.shape(0), h_idx = iq.shape(1), d_idx = iq.shape(2);
    if (q_len == 0) return mx::zeros({0, batch_rows}, mx::uint32);
    if (batch_rows == 0) return mx::zeros({q_len, 0}, mx::uint32);
    validate_indexer_pages(d_idx, page_rows_list, page_rows, batch_rows);
    bool all_aligned = true;
    for (const Array& p : page_rows_list) {
        if (!is_bf16_vec4_aligned_2d(p, d_idx)) {
            all_aligned = false;
            break;
        }
    }
    const bool use_bk32 = all_aligned &&
                          ernie55_vec_decode_enabled() &&
                          mx::default_device() == mx::Device::gpu &&
                          h_idx > 0 &&
                          d_idx > 0 && d_idx <= 128 &&
                          (static_cast<size_t>(h_idx) * 32u * sizeof(float) +
                           32u * static_cast<size_t>(d_idx + 8) * 2u <= 28672u);
    if (use_bk32) {
        return score_pages_simd_bk32(iq, u, page_rows_list, old_counts, page_rows, batch_rows, batch_base_idx, true);
    }
    std::vector<Array> safe_pages;
    const std::vector<Array>* bound_pages = &page_rows_list;
    if (!all_aligned) {
        safe_pages.reserve(page_rows_list.size());
        for (const Array& p : page_rows_list) {
            safe_pages.push_back(materialize_bf16_vec4_aligned_2d(p, d_idx));
        }
        bound_pages = &safe_pages;
    }
    const std::array<int32_t, 4> pvals{q_len, batch_rows, batch_base_idx, page_rows};
    auto args = bind_pages({mx::contiguous(iq), mx::contiguous(u), old_counts, make_i32_arr(pvals.data(), {4})},
                           *bound_pages, kIndexerMaxPages);
    static const auto simd_kernel = vf::metal_kernel(
        "vf_ernie55_indexer_paged_simd",
        paged_inputs("page", 4, {"iq", "u", "old_counts", "params"}, kIndexerMaxPages), {"keys"},
        R"metal(
        #include <metal_simdgroup_matrix>
        constexpr int BK = 8, KPAD = D_IDX + 8, K_TILES = D_IDX / 8;
        const int k_tile = int(threadgroup_position_in_grid.x) * BK, q_tile = int(threadgroup_position_in_grid.y) * BQ;
        const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        const int q_len = params[0], batch_rows = params[1], batch_base = params[2], page_rows = params[3];
        if (k_tile >= batch_rows || q_tile >= q_len) return;
        const int q_take = min(BQ, q_len - q_tile), k_take = min(BK, batch_rows - k_tile);
        int max_old = 0;
        for (int qi = 0; qi < q_take; ++qi) max_old = max(max_old, old_counts[q_tile + qi]);
        if (batch_base + k_tile >= max_old) {
            for (uint idx = tid; idx < uint(q_take * k_take); idx += 256u)
                keys[size_t(q_tile + int(idx) / k_take) * uint(batch_rows) + uint(k_tile + int(idx) % k_take)] = 0xFFFFFFFFu;
            return;
        }
        const device bfloat* pp[16] = {page0,page1,page2,page3,page4,page5,page6,page7,page8,page9,page10,page11,page12,page13,page14,page15};
        threadgroup bfloat k_shared[BK * KPAD];
        for (int idx = int(tid); idx < BK * (D_IDX / 4); idx += 256) {
            const int r = idx / (D_IDX / 4), d = (idx % (D_IDX / 4)) * 4;
            vec<bfloat, 4> v = vec<bfloat, 4>(bfloat(0.0f));
            if (r < k_take) {
                const int rb = k_tile + r;
                v = *(const device vec<bfloat, 4>*)(pp[rb / page_rows] + size_t(rb % page_rows) * uint(D_IDX) + uint(d));
            }
            *(threadgroup vec<bfloat, 4>*)(&k_shared[r * KPAD + d]) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint fr = ((lane >> 2) & 4u) + ((lane >> 1) & 3u), fc = (((lane >> 2) & 2u) | (lane & 1u)) * 2u;
        threadgroup float hw[H_IDX][BK];
        for (int qi = 0; qi < q_take; ++qi) {
            const int t = q_tile + qi, old_cnt = old_counts[t];
            if (batch_base + k_tile >= old_cnt) {
                if (tid < uint(k_take)) keys[size_t(t) * uint(batch_rows) + uint(k_tile + int(tid))] = 0xFFFFFFFFu;
                continue;
            }
            for (int hb = int(sg) * 8; hb < H_IDX; hb += 64) {
                simdgroup_matrix<float, 8, 8> acc(0.0f);
                const int h = hb + int(fr);
                const bool valid_h = h < H_IDX;
                const device T* qr = iq + (size_t(t) * uint(H_IDX) + uint(valid_h ? h : 0)) * uint(D_IDX);
                for (int tile = 0; tile < K_TILES; ++tile) {
                    const int kd_k = tile * 8 + int(fr), kd_q = tile * 8 + int(fc);
                    const float2 kv = float2(float(k_shared[int(fc) * KPAD + kd_k]), float(k_shared[(int(fc) + 1) * KPAD + kd_k]));
                    const float2 qv = valid_h ? float2(float(qr[kd_q]), float(qr[kd_q + 1])) : float2(0.0f);
                    simdgroup_matrix<float, 8, 8> km, qm;
                    reinterpret_cast<thread float2&>(km.thread_elements()) = kv;
                    reinterpret_cast<thread float2&>(qm.thread_elements()) = qv;
                    simdgroup_multiply_accumulate(acc, qm, km, acc);
                }
                if (valid_h) {
                    const float2 d0 = reinterpret_cast<thread float2&>(acc.thread_elements());
                    const float uw = u[size_t(t) * uint(H_IDX) + uint(h)];
                    hw[h][fc] = max(0.0f, d0[0]) * uw; hw[h][fc + 1u] = max(0.0f, d0[1]) * uw;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < uint(k_take)) {
                const int col = k_tile + int(tid);
                uint ok = 0xFFFFFFFFu;
                if (batch_base + col < old_cnt) {
                    float sum = 0.0f;
                    for (int h = 0; h < H_IDX; ++h) sum += hw[h][tid];
                    if (!metal::isnan(sum)) {
                        if (sum == 0.0f) sum = 0.0f;
                        const uint bits = as_type<uint>(sum);
                        ok = ~((bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u));
                    }
                }
                keys[size_t(t) * uint(batch_rows) + uint(col)] = ok;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        )metal");
    const int bq = (q_len >= 4) ? 4 : q_len;
    return simd_kernel(args, {{q_len, batch_rows}}, {mx::uint32},
                       {((batch_rows + 7) / 8) * 256, (q_len + bq - 1) / bq, 1}, {256, 1, 1},
                       {{"T", iq.dtype()}, {"H_IDX", h_idx}, {"D_IDX", d_idx}, {"BQ", bq}}, std::nullopt, false, {})[0];
}

// Metal 4 NAX prefill scorer using matmul2d(16, 32, 16) with zero-padded staging.
inline Array score_pages_nax_or_simd(const Array& iq, const Array& u, const std::vector<Array>& page_rows_list,
                                     const Array& old_counts, int page_rows, int batch_rows,
                                     int batch_base_idx, bool allow_nax) {
    const int q_len = iq.shape(0), h_idx = iq.shape(1), d_idx = iq.shape(2);
    if (q_len == 0) return mx::zeros({0, batch_rows}, mx::uint32);
    if (batch_rows == 0) return mx::zeros({q_len, 0}, mx::uint32);
    validate_indexer_pages(d_idx, page_rows_list, page_rows, batch_rows);
    if (!allow_nax || q_len <= 16 || d_idx != 128 || iq.dtype() != mx::bfloat16 ||
        mx::default_device() != mx::Device::gpu || !mx::metal::is_nax_available()) {
        return score_pages_simd(iq, u, page_rows_list, old_counts, page_rows, batch_rows, batch_base_idx);
    }
    static const auto nax_kernel = vf::metal_kernel(
        "vf_ernie55_indexer_paged_nax",
        paged_inputs("page", 4, {"iq", "u", "old_counts", "params"}, kIndexerMaxPages), {"keys"},
        R"metal(
        constexpr int D = 128, KPAD = 136;
        const int S = params[0], B_ROWS = params[1], B_BASE = params[2], P_ROWS = params[3];
        #if __METAL_VERSION__ >= 400
        const uint tid = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const int sm0 = int(threadgroup_position_in_grid.y) * 64, sn0 = int(threadgroup_position_in_grid.x) * 64;
        const int sm = sm0 + int(sg / 2u) * 32, sn = sn0 + int(sg % 2u) * 32;
        const device bfloat* pp[16] = {page0,page1,page2,page3,page4,page5,page6,page7,page8,page9,page10,page11,page12,page13,page14,page15};
        threadgroup bfloat k_shared[64 * KPAD];
        for (uint idx = tid; idx < uint(64 * (D / 4)); idx += 128u) {
            const int lp = int(idx / (D / 4)), kd = int(idx % (D / 4)) * 4, gp = sn0 + lp;
            vec<bfloat, 4> v = vec<bfloat, 4>(bfloat(0.0f));
            if (gp < B_ROWS) v = *(const device vec<bfloat, 4>*)(pp[gp / P_ROWS] + ulong(gp % P_ROWS) * D + kd);
            *(threadgroup vec<bfloat, 4>*)(&k_shared[lp * KPAD + kd]) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const short qid = short(lane >> 2), fm = short((qid & 4) | ((lane >> 1) & 3)), fn = short(((qid & 2) | (lane & 1)) * 4);
        int max_old_sg = 0;
        for (int r = sm; r < min(sm + 32, S); ++r) max_old_sg = max(max_old_sg, old_counts[r]);
        float acc[2][16] = {{0.0f}, {0.0f}};
        int qrow[2][2];
        for (short tm = 0; tm < 2; ++tm) for (short i = 0; i < 2; ++i) qrow[tm][i] = min(sm + tm * 16 + fm + i * 8, S - 1);
        if (sm < S && sn < B_ROWS && (B_BASE + sn) < max_old_sg) {
            constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroup> op;
            const threadgroup bfloat* kb[2][2];
            const int kl = int(sg % 2u) * 32;
            for (short tn = 0; tn < 2; ++tn) for (short i = 0; i < 2; ++i) kb[tn][i] = &k_shared[(kl + tn * 16 + fm + i * 8) * KPAD + fn];
            for (int h = 0; h < H_IDX; ++h) {
                auto a0 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
                auto a1 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
                auto bt = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
                auto c0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(bt)>, float>();
                auto c1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(bt)>, float>();
                for (short e = 0; e < 16; ++e) { c0[e] = 0.0f; c1[e] = 0.0f; }
                const int qs = H_IDX * D;
                const device bfloat* p[4] = {iq + ulong(qrow[0][0]) * qs + h * D + fn, iq + ulong(qrow[0][1]) * qs + h * D + fn,
                                             iq + ulong(qrow[1][0]) * qs + h * D + fn, iq + ulong(qrow[1][1]) * qs + h * D + fn};
                for (short kk = 0; kk < D; kk += 16) {
                    const vec<bfloat, 4> v0 = *(const device vec<bfloat, 4>*)(p[0] + kk), v1 = *(const device vec<bfloat, 4>*)(p[1] + kk);
                    const vec<bfloat, 4> v2 = *(const device vec<bfloat, 4>*)(p[2] + kk), v3 = *(const device vec<bfloat, 4>*)(p[3] + kk);
                    for (short j = 0; j < 4; ++j) { a0[j] = v0[j]; a0[4 + j] = v1[j]; a1[j] = v2[j]; a1[4 + j] = v3[j]; }
                    for (short tn = 0; tn < 2; ++tn) for (short i = 0; i < 2; ++i) {
                        const vec<bfloat, 4> vb = *(const threadgroup vec<bfloat, 4>*)(kb[tn][i] + kk);
                        for (short j = 0; j < 4; ++j) bt[tn * 8 + i * 4 + j] = vb[j];
                    }
                    op.run(a0, bt, c0); op.run(a1, bt, c1);
                }
                for (short i = 0; i < 2; ++i) {
                    const float w0 = u[ulong(qrow[0][i]) * H_IDX + h], w1 = u[ulong(qrow[1][i]) * H_IDX + h];
                    for (short tn = 0; tn < 2; ++tn) for (short j = 0; j < 4; ++j) {
                        const short e = tn * 8 + i * 4 + j;
                        acc[0][e] += max(float(c0[e]), 0.0f) * w0; acc[1][e] += max(float(c1[e]), 0.0f) * w1;
                    }
                }
            }
        }
        for (short tm = 0; tm < 2; ++tm) for (short i = 0; i < 2; ++i) {
            const int s = sm + tm * 16 + fm + i * 8;
            if (s >= S) continue;
            const int old_cnt = old_counts[s];
            for (short tn = 0; tn < 2; ++tn) for (short j = 0; j < 4; ++j) {
                const int p = sn + tn * 16 + fn + j;
                if (p >= B_ROWS) continue;
                uint ok = 0xFFFFFFFFu;
                if (B_BASE + p < old_cnt) {
                    float val = acc[tm][tn * 8 + i * 4 + j];
                    if (!metal::isnan(val)) {
                        if (val == 0.0f) val = 0.0f;
                        const uint bits = as_type<uint>(val);
                        ok = ~((bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u));
                    }
                }
                keys[ulong(s) * B_ROWS + p] = ok;
            }
        }
        #else
        (void)S; (void)B_ROWS; (void)B_BASE; (void)P_ROWS;
        #endif
        )metal",
        "#if __METAL_VERSION__ >= 400\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n#endif\n");
    bool all_aligned = true;
    for (const Array& p : page_rows_list) {
        if (!is_bf16_vec4_aligned_2d(p, d_idx)) {
            all_aligned = false;
            break;
        }
    }
    std::vector<Array> safe_pages;
    const std::vector<Array>* bound_pages = &page_rows_list;
    if (!all_aligned) {
        safe_pages.reserve(page_rows_list.size());
        for (const Array& p : page_rows_list) {
            safe_pages.push_back(materialize_bf16_vec4_aligned_2d(p, d_idx));
        }
        bound_pages = &safe_pages;
    }
    const std::array<int32_t, 4> pvals{q_len, batch_rows, batch_base_idx, page_rows};
    auto args = bind_pages({mx::contiguous(iq), mx::contiguous(u), old_counts, make_i32_arr(pvals.data(), {4})},
                           *bound_pages, kIndexerMaxPages);
    ++indexer_nax_dispatches;
    return nax_kernel(args, {{q_len, batch_rows}}, {mx::uint32},
                      {((batch_rows + 63) / 64) * 128, (q_len + 63) / 64, 1}, {128, 1, 1},
                      {{"H_IDX", h_idx}}, std::nullopt, false, {})[0];
}

// Single-launch 1024-thread radix top-K over up to 16 scored key chunks.
inline Array radix_select_chunks(const std::vector<Array>& key_chunks, const Array& old_counts,
                                 const Array& q_positions, int chunk_stride, int topk, int topk_w, int near_w) {
    if (key_chunks.empty() || old_counts.ndim() != 1 || q_positions.ndim() != 1 ||
        old_counts.shape(0) <= 0 || q_positions.shape(0) != old_counts.shape(0) ||
        chunk_stride <= 0) {
        throw std::invalid_argument(
            "radix_select_chunks requires non-empty chunks, positive stride, and 1D counts/positions");
    }
    const int qn = old_counts.shape(0);
    for (size_t c = 0; c < key_chunks.size(); ++c) {
        const Array& ch = key_chunks[c];
        if (ch.ndim() != 2 || ch.shape(0) != qn) {
            throw std::invalid_argument("radix_select_chunks requires 2D chunks with shape(0) == qn");
        }
        const bool len_ok = (c + 1 < key_chunks.size())
            ? (ch.shape(1) == chunk_stride)
            : (ch.shape(1) > 0 && ch.shape(1) <= chunk_stride);
        if (!len_ok) {
            throw std::invalid_argument(
                "radix_select_chunks chunk width must match chunk_stride on non-last chunks");
        }
    }
    std::vector<Array> bound = key_chunks;
    int eff_stride = chunk_stride;
    if (static_cast<int>(bound.size()) > kRadixMaxChunks) {
        Array merged = mx::concatenate(bound, -1);
        eff_stride = merged.shape(1);
        bound = {std::move(merged)};
    }
    const int n_chunks = static_cast<int>(bound.size());
    std::array<int32_t, kRadixMaxChunks> c_lens{};
    for (int c = 0; c < n_chunks; ++c) c_lens[static_cast<size_t>(c)] = bound[static_cast<size_t>(c)].shape(1);
    const std::array<int32_t, 6> pvals{qn, n_chunks, eff_stride, topk, topk_w, near_w};
    // VESPERFORGE_ERNIE55_RADIX_TG_CAPTURE=0 uses the stock radix kernels.
    const char* capture_value = std::getenv("VESPERFORGE_ERNIE55_RADIX_TG_CAPTURE");
    // MLX binds inputs smaller than eight elements in the constant address space.
    const bool capture = topk <= 2048 && (!capture_value || std::string_view(capture_value) != "0") &&
                         std::all_of(bound.begin(), bound.end(), [](const Array& ch) { return ch.size() >= 8; });
    const std::vector<std::pair<std::string, mx::fast::TemplateArg>> radix_options{{"Capture", capture}};
    static const std::string capture_source = R"metal(
        // The cutoff histogram and the captured candidates have disjoint lifetimes.
        struct CapturedKeys {
            uint strict_ids[2048];
            uint ids[2560];
            uint keys[2560];
        };
        union RadixScratch {
            atomic_uint hist[2048];
            CapturedKeys captured;
        };
        static_assert(sizeof(RadixScratch) + sizeof(uint) * (32 + 7) <= 32 * 1024,
                      "radix capture exceeds the threadgroup budget");
        threadgroup RadixScratch scratch;
        threadgroup uint capture_count;
        threadgroup atomic_uint strict_count, candidate_count;
        const auto load_keys = [](const device uint* cp, uint off, uint limit) {
            if (off + 3u < limit) {
                return uint4(*reinterpret_cast<const device packed_uint4*>(cp + off));
            }
            uint4 keys(0u);
            for (uint j = 0u; off + j < limit && j < 4u; ++j) keys[j] = cp[off + j];
            return keys;
        };
        const auto vector_histogram = [&](threadgroup atomic_uint* hist, uint prefix, uint pm,
                                          uint sh, uint mk, uint nb) {
            for (uint c = 0u; c < n_chunks; ++c) {
                const uint c_base = c * c_stride;
                if (c_base >= visible) break;
                const uint limit = min(uint(chunk_lens[c]), visible - c_base);
                const device uint* cp = row_chunk(c);
                for (uint base = 0u; base < limit; base += 4u * TG) {
                    const uint off = base + 4u * tid;
                    const uint4 keys = load_keys(cp, off, limit);
                    for (uint j = 0u; j < 4u; ++j) {
                        const uint key = keys[j];
                        const uint bin = off + j < limit && (key & pm) == prefix ? ((key >> sh) & mk) : nb;
                        const bool uni = simd_all(simd_broadcast_first(bin) == bin);
                        if (bin < nb && (!uni || lane == 0u)) {
                            atomic_fetch_add_explicit(&hist[bin], uni ? 32u : 1u, memory_order_relaxed);
                        }
                    }
                }
            }
        };
        const auto capture_row = [&](uint prefix, uint mask, uint need) {
            if (tid == 0u) {
                atomic_store_explicit(&strict_count, 0u, memory_order_relaxed);
                atomic_store_explicit(&candidate_count, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const auto reserve = [&](threadgroup atomic_uint* count, uint n) {
                const uint rank = simd_prefix_exclusive_sum(n);
                const uint total = simd_sum(n);
                uint base = 0u;
                if (lane == 0u && total > 0u) {
                    base = atomic_fetch_add_explicit(count, total, memory_order_relaxed);
                }
                return simd_broadcast_first(base) + rank;
            };
            for (uint c = 0u; c < n_chunks; ++c) {
                const uint c_base = c * c_stride;
                if (c_base >= visible) break;
                const uint limit = min(uint(chunk_lens[c]), visible - c_base);
                const device uint* cp = row_chunk(c);
                for (uint base = 0u; base < limit; base += 4u * TG) {
                    const uint off = base + 4u * tid;
                    const uint4 keys = load_keys(cp, off, limit);
                    uint strict = 0u, candidate = 0u;
                    for (uint j = 0u; j < 4u; ++j) {
                        if (off + j < limit) {
                            strict |= uint(keys[j] < prefix) << j;
                            candidate |= uint(need != 0u && (keys[j] & mask) == prefix) << j;
                        }
                    }
                    uint s = reserve(&strict_count, popcount(strict));
                    uint k = reserve(&candidate_count, popcount(candidate));
                    for (uint j = 0u; j < 4u; ++j) {
                        const uint id = c_base + off + j;
                        if ((strict & (1u << j)) != 0u) scratch.captured.strict_ids[s++] = id;
                        if ((candidate & (1u << j)) != 0u) {
                            scratch.captured.keys[k] = keys[j];
                            scratch.captured.ids[k++] = id;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint candidates = atomic_load_explicit(&candidate_count, memory_order_relaxed);
            // Merge ascending blocks by comparing mirrored elements first. Every
            // comparator keeps the lower element on the left, so virtual padding
            // past the last candidate stays at infinity and needs no storage.
            for (uint width = 2u; width / 2u < candidates; width *= 2u) {
                for (uint gap = width / 2u; gap > 0u; gap /= 2u) {
                    for (uint t = tid; t < (width + candidates - 1u) / width * (width / 2u); t += TG) {
                        const uint i = 2u * t - (t & (gap - 1u));
                        const uint j = i ^ (gap == width / 2u ? width - 1u : gap);
                        if (j >= candidates) continue;
                        const uint ki = scratch.captured.keys[i], kj = scratch.captured.keys[j];
                        const uint ii = scratch.captured.ids[i], ij = scratch.captured.ids[j];
                        if (ki > kj || (ki == kj && ii > ij)) {
                            scratch.captured.keys[i] = kj;
                            scratch.captured.keys[j] = ki;
                            scratch.captured.ids[i] = ij;
                            scratch.captured.ids[j] = ii;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            const uint strict_size = top - need;
            for (uint i = tid; i < need; i += TG) {
                scratch.captured.strict_ids[strict_size + i] = scratch.captured.ids[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint width = 2u; width / 2u < top; width *= 2u) {
                for (uint gap = width / 2u; gap > 0u; gap /= 2u) {
                    for (uint t = tid; t < (width + top - 1u) / width * (width / 2u); t += TG) {
                        const uint i = 2u * t - (t & (gap - 1u));
                        const uint j = i ^ (gap == width / 2u ? width - 1u : gap);
                        if (j >= top) continue;
                        const uint a = scratch.captured.strict_ids[i], b = scratch.captured.strict_ids[j];
                        scratch.captured.strict_ids[i] = min(a, b);
                        scratch.captured.strict_ids[j] = max(a, b);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            for (uint i = tid; i < top; i += TG) out_row[i] = int(scratch.captured.strict_ids[i]);
        };
        )metal";
    static const auto radix_kernel = vf::metal_kernel(
        "vf_ernie55_indexer_radix_topk",
        paged_inputs("chunk", 4, {"old_counts", "q_pos", "params", "chunk_lens"}, kRadixMaxChunks), {"out"},
        R"metal(
        constexpr uint TG = 1024u;
        const uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup, row = threadgroup_position_in_grid.y;
        if (int(row) >= params[0]) return;
        const uint n_chunks = uint(params[1]), c_stride = uint(params[2]), topk = uint(params[3]), topk_w = uint(params[4]), near_w = uint(params[5]);
        const auto rk_c = [&](uint c, size_t off) -> uint {
            switch (c) {
                case 0u: return chunk0[off]; case 1u: return chunk1[off];
                case 2u: return chunk2[off]; case 3u: return chunk3[off];
                case 4u: return chunk4[off]; case 5u: return chunk5[off];
                case 6u: return chunk6[off]; case 7u: return chunk7[off];
                case 8u: return chunk8[off]; case 9u: return chunk9[off];
                case 10u: return chunk10[off]; case 11u: return chunk11[off];
                case 12u: return chunk12[off]; case 13u: return chunk13[off];
                case 14u: return chunk14[off]; default: return chunk15[off];
            }
        };
        const auto rk = [&](uint i) -> uint {
            if (n_chunks == 1u) return chunk0[size_t(row) * uint(chunk_lens[0]) + i];
            const uint c = i / c_stride;
            return rk_c(c, size_t(row) * uint(chunk_lens[c]) + (i - c * c_stride));
        };
        device int* out_row = out + size_t(row) * (topk_w + near_w);
        const uint total_cols = (n_chunks - 1u) * c_stride + uint(chunk_lens[n_chunks - 1u]);
        const uint visible = min(uint(max(0, old_counts[row])), total_cols);
        const uint top = min(topk, visible);
        for (uint k = top + tid; k < topk_w; k += TG) out_row[k] = -1;
        const int near_cnt = q_pos[row] + 1 - int(visible);
        for (uint k = tid; k < near_w; k += TG) out_row[topk_w + k] = (int(k) < near_cnt) ? (int(visible) + int(k)) : -1;
        if (top == 0u) return;

        const auto device_ptr = [](auto ptr) {
            if constexpr (Capture) return ptr;
            else return static_cast<const device uint*>(nullptr);
        };
        const auto chunk_ptr = [&](uint c) -> const device uint* {
            switch (c) {
                case 0u: return device_ptr(chunk0); case 1u: return device_ptr(chunk1);
                case 2u: return device_ptr(chunk2); case 3u: return device_ptr(chunk3);
                case 4u: return device_ptr(chunk4); case 5u: return device_ptr(chunk5);
                case 6u: return device_ptr(chunk6); case 7u: return device_ptr(chunk7);
                case 8u: return device_ptr(chunk8); case 9u: return device_ptr(chunk9);
                case 10u: return device_ptr(chunk10); case 11u: return device_ptr(chunk11);
                case 12u: return device_ptr(chunk12); case 13u: return device_ptr(chunk13);
                case 14u: return device_ptr(chunk14); default: return device_ptr(chunk15);
            }
        };
        const auto row_chunk = [&](uint c) { return chunk_ptr(c) + size_t(row) * uint(chunk_lens[c]); };
        )metal" + capture_source + R"metal(
        threadgroup atomic_uint stock_hist[Capture ? 1 : 2048];
        threadgroup atomic_uint* hist = Capture ? scratch.hist : stock_hist;
        threadgroup uint sg_sum[32], tg_cutoff, tg_rem, tg_done;
        const auto tg_excl_scan = [&](uint v) -> uint {
            const uint p = simd_prefix_exclusive_sum(v);
            if (lane == 31u) sg_sum[sg] = p + v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) sg_sum[lane] = simd_prefix_exclusive_sum(sg_sum[lane]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint rank = sg_sum[sg] + p;
            if constexpr (Capture) threadgroup_barrier(mem_flags::mem_threadgroup);
            return rank;
        };
        uint prefix = 0u, need = top, done = 0u;
        if (visible > top) {
            const uint shs[3] = {21u, 10u, 0u}, mks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
            const uint nbs[3] = {2048u, 2048u, 1024u}, pms[3] = {0u, 0xFFE00000u, 0xFFFFFC00u};
            for (int pass = 0; pass < 3; ++pass) {
                const uint nb = nbs[pass], sh = shs[pass], mk = mks[pass], pm = pms[pass];
                for (uint b = tid; b < nb; b += TG) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
                if (tid == 0u) tg_done = 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if constexpr (Capture) {
                    vector_histogram(hist, prefix, pm, sh, mk, nb);
                } else {
                    for (uint base = 0u; base < visible; base += TG) {
                        const uint i = base + tid; uint bin = nb;
                        if (i < visible) {
                            const uint key = rk(i);
                            if (pass == 0 || (key & pm) == prefix) bin = (key >> sh) & mk;
                        }
                        const bool uni = simd_all(simd_broadcast_first(bin) == bin);
                        if (bin < nb && (!uni || lane == 0u)) atomic_fetch_add_explicit(&hist[bin], uni ? 32u : 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint b0 = tid * 2u;
                const uint c0 = (b0 < nb) ? atomic_load_explicit(&hist[b0], memory_order_relaxed) : 0u;
                const uint c1 = (b0 + 1u < nb) ? atomic_load_explicit(&hist[b0 + 1u], memory_order_relaxed) : 0u;
                const uint before0 = tg_excl_scan(c0 + c1);
                for (uint j = 0u; j < 2u; ++j) {
                    const uint b = b0 + j, c = (j == 0u) ? c0 : c1, bef = before0 + (j == 0u ? 0u : c0);
                    if (b < nb && bef < need && need <= bef + c) {
                        if constexpr (Capture) capture_count = c;
                        const uint rem = need - bef;
                        if (pass < 2 && rem == c && b + 1u < nb) { tg_cutoff = prefix | ((b + 1u) << sh); tg_rem = 0u; tg_done = 1u; }
                        else { tg_cutoff = prefix | (b << sh); tg_rem = rem; }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                prefix = tg_cutoff; need = tg_rem; done = tg_done;
                if constexpr (Capture) {
                    if (pass < 2 && (done != 0u || capture_count <= 2560u)) {
                        capture_row(prefix, pass == 0 ? 0xFFE00000u : 0xFFFFFC00u, need);
                        return;
                    }
                }
                if (done != 0u) break;
            }
        }
        const uint span = (visible + TG - 1u) / TG, start = tid * span, stop = min(start + span, visible);
        uint strict_cnt = 0u, tie_cnt = 0u;
        if (visible == top) strict_cnt = stop > start ? (stop - start) : 0u;
        else for (uint i = start; i < stop; ++i) {
            const uint key = rk(i);
            if (key < prefix) ++strict_cnt; else if (done == 0u && key == prefix) ++tie_cnt;
        }
        const uint tie_rank = tg_excl_scan(tie_cnt), tie_take = (need > tie_rank) ? min(tie_cnt, need - tie_rank) : 0u;
        uint slot = tg_excl_scan(strict_cnt + tie_take);
        if (visible == top) { for (uint i = start; i < stop; ++i) out_row[slot++] = int(i); }
        else {
            uint used = 0u;
            for (uint i = start; i < stop; ++i) {
                const uint key = rk(i);
                if (key < prefix) out_row[slot++] = int(i);
                else if (done == 0u && key == prefix && used < tie_take) { out_row[slot++] = int(i); ++used; }
            }
        }
        )metal");
    auto args = bind_pages({old_counts, q_positions, make_i32_arr(pvals.data(), {6}),
                            make_i32_arr(c_lens.data(), {kRadixMaxChunks})}, bound, kRadixMaxChunks);
    bool chunks_shape_ok = n_chunks > 1 && qn > 0 && eff_stride > 0 &&
                           old_counts.ndim() == 1 && old_counts.dtype() == mx::int32 &&
                           old_counts.shape(0) == qn &&
                           q_positions.ndim() == 1 && q_positions.dtype() == mx::int32 &&
                           q_positions.shape(0) == qn;
    for (int c = 0; chunks_shape_ok && c < n_chunks; ++c) {
        const Array& ch = bound[static_cast<size_t>(c)];
        const bool len_ok = (c + 1 < n_chunks)
            ? (ch.shape(1) == eff_stride)
            : (ch.shape(1) > 0 && ch.shape(1) <= eff_stride);
        chunks_shape_ok = ch.ndim() == 2 && ch.dtype() == mx::uint32 &&
                          ch.shape(0) == qn && len_ok &&
                          ch.size() >= 8 && is_known_row_contiguous(ch);
    }
    const bool chunks_ready = chunks_shape_ok &&
                              ernie55_radix_chunk_loop_enabled() &&
                              mx::default_device() == mx::Device::gpu &&
                              is_known_row_contiguous(old_counts) &&
                              is_known_row_contiguous(q_positions);
    const int64_t total_cols_i64 =
        static_cast<int64_t>(n_chunks - 1) * eff_stride +
        bound[static_cast<size_t>(n_chunks - 1)].shape(1);
    const int max_seg_qn = (total_cols_i64 >= 524288) ? 8 : 4;
    const bool seg_eligible = chunks_ready && capture && ernie55_radix_seg_enabled() &&
                              qn <= max_seg_qn && total_cols_i64 >= 65536;
    if (seg_eligible) {
        static const std::string topk_bin_header = R"metal(
inline uint ernie55_topk_hi_bin(uint hi) {
    if (hi < 0x37000000u) return hi >> 23u;                              // [0..109]     9-bit prefix
    if (hi < 0x45000000u) return 110u + ((hi - 0x37000000u) >> 17u);     // [110..1901]  15-bit prefix (6-bit mantissa)
    if (hi < 0x80000000u) return 1902u + ((hi - 0x45000000u) >> 24u);    // [1902..1960] 8-bit prefix
    return 1961u + ((hi - 0x80000000u) >> 25u);                          // [1961..2024] 7-bit prefix
}
inline void ernie55_topk_bin_to_prefix(uint bin, thread uint& prefix, thread uint& bits_done) {
    if (bin < 110u)       { prefix = bin << 23u; bits_done = 9u; }
    else if (bin < 1902u) { prefix = 0x37000000u + ((bin - 110u) << 17u); bits_done = 15u; }
    else if (bin < 1961u) { prefix = 0x45000000u + ((bin - 1902u) << 24u); bits_done = 8u; }
    else                  { prefix = 0x80000000u + ((bin - 1961u) << 25u); bits_done = 7u; }
}
)metal";

        static const auto seg_hist_kernel = vf::metal_kernel(
            "vf_ernie55_indexer_seg_hist",
            paged_inputs("chunk", 3, {"old_counts", "params", "chunk_lens"}, kRadixMaxChunks),
            {"part_hist"},
            R"metal(
            constexpr uint TG = 512u;
            constexpr uint NB = 2048u;
            const uint tid = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const uint seg = threadgroup_position_in_grid.x;
            const uint row = threadgroup_position_in_grid.y;
            const uint num_segs = uint(params[6]);
            if (int(row) >= params[0] || seg >= num_segs) return;
            const uint n_chunks = uint(params[1]);
            const uint c_stride = uint(params[2]);
            const uint topk = uint(params[3]);
            const bool refine_bin = (params[7] != 0);
            const uint total_cols = (n_chunks - 1u) * c_stride + uint(chunk_lens[n_chunks - 1u]);
            const uint visible = min(uint(max(0, old_counts[row])), total_cols);
            const uint top = min(topk, visible);
            if (top == 0u || visible <= top) return;

            const device uint* cptrs[16] = {
                chunk0 + size_t(row) * size_t(chunk_lens[0]),
                chunk1 + size_t(row) * size_t(chunk_lens[1]),
                chunk2 + size_t(row) * size_t(chunk_lens[2]),
                chunk3 + size_t(row) * size_t(chunk_lens[3]),
                chunk4 + size_t(row) * size_t(chunk_lens[4]),
                chunk5 + size_t(row) * size_t(chunk_lens[5]),
                chunk6 + size_t(row) * size_t(chunk_lens[6]),
                chunk7 + size_t(row) * size_t(chunk_lens[7]),
                chunk8 + size_t(row) * size_t(chunk_lens[8]),
                chunk9 + size_t(row) * size_t(chunk_lens[9]),
                chunk10 + size_t(row) * size_t(chunk_lens[10]),
                chunk11 + size_t(row) * size_t(chunk_lens[11]),
                chunk12 + size_t(row) * size_t(chunk_lens[12]),
                chunk13 + size_t(row) * size_t(chunk_lens[13]),
                chunk14 + size_t(row) * size_t(chunk_lens[14]),
                chunk15 + size_t(row) * size_t(chunk_lens[15])
            };
            device H* dst = part_hist + (size_t(row) * size_t(num_segs) + size_t(seg)) * NB;
            const uint seg_span = (visible + num_segs - 1u) / num_segs;
            const uint seg_start = min(seg * seg_span, visible);
            const uint seg_stop = min(seg_start + seg_span, visible);
            if (seg_start >= seg_stop) {
                for (uint b = tid; b < NB; b += TG) dst[b] = H(0u);
                return;
            }

            threadgroup atomic_uint local_hist[NB];
            for (uint b = tid; b < NB; b += TG) {
                atomic_store_explicit(&local_hist[b], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const auto load_keys = [](const device uint* cp, uint off, uint limit) {
                if (off + 3u < limit) {
                    return uint4(*reinterpret_cast<const device packed_uint4*>(cp + off));
                }
                uint4 keys(0u);
                for (uint j = 0u; off + j < limit && j < 4u; ++j) keys[j] = cp[off + j];
                return keys;
            };

            uint cur = seg_start;
            while (cur < seg_stop) {
                const uint c = cur / c_stride;
                const uint c_base = c * c_stride;
                const uint c_off = cur - c_base;
                const uint c_lim = min(uint(chunk_lens[c]), seg_stop - c_base);
                const device uint* cp = cptrs[c];
                for (uint base = c_off; base < c_lim; base += 4u * TG) {
                    const uint off = base + 4u * tid;
                    const uint4 keys = load_keys(cp, off, c_lim);
                    for (uint j = 0u; j < 4u; ++j) {
                        const uint bin = (off + j < c_lim)
                            ? (refine_bin ? ernie55_topk_hi_bin(keys[j]) : (keys[j] >> 21u))
                            : NB;
                        const bool uni = simd_all(simd_broadcast_first(bin) == bin);
                        if (bin < NB && (!uni || lane == 0u)) {
                            atomic_fetch_add_explicit(&local_hist[bin], uni ? 32u : 1u, memory_order_relaxed);
                        }
                    }
                }
                cur = c_base + c_lim;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint b = tid; b < NB; b += TG) {
                dst[b] = H(atomic_load_explicit(&local_hist[b], memory_order_relaxed));
            }
            )metal",
            topk_bin_header,
            false);

        static const auto seg_capture_kernel = vf::metal_kernel(
            "vf_ernie55_indexer_seg_capture",
            paged_inputs("chunk", 4, {"old_counts", "params", "chunk_lens", "part_hist"}, kRadixMaxChunks),
            {"seg_meta", "captured_strict", "captured_cand"},
            R"metal(
            constexpr uint TG = 512u;
            constexpr uint NB = 2048u;
            const uint tid = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint seg = threadgroup_position_in_grid.x;
            const uint row = threadgroup_position_in_grid.y;
            const uint num_segs = uint(params[6]);
            if (int(row) >= params[0] || seg >= num_segs) return;
            const uint n_chunks = uint(params[1]);
            const uint c_stride = uint(params[2]);
            const uint topk = uint(params[3]);
            const bool refine_bin = (params[7] != 0);
            const uint total_cols = (n_chunks - 1u) * c_stride + uint(chunk_lens[n_chunks - 1u]);
            const uint visible = min(uint(max(0, old_counts[row])), total_cols);
            const uint top = min(topk, visible);
            if (top == 0u || visible <= top) {
                if (seg == 0u && tid == 0u) {
                    device uint* meta = seg_meta + size_t(row) * 8u;
                    meta[0] = 1u;
                    meta[1] = 0u;
                    meta[2] = 0u;
                    meta[3] = 0u;
                    meta[4] = 0u;
                    meta[5] = 0u;
                    meta[6] = visible;
                    meta[7] = top;
                }
                return;
            }

            const device H* row_hist = part_hist + size_t(row) * size_t(num_segs) * NB;
            uint4 g(0u), pre_s(0u), my_s(0u);
            for (uint s = 0u; s < num_segs; ++s) {
                const vec<H, 4> raw = *reinterpret_cast<const device vec<H, 4>*>(
                    row_hist + size_t(s) * NB + size_t(tid) * 4u);
                const uint4 v = uint4(raw);
                g += v;
                if (s < seg) pre_s += v;
                if (s == seg) my_s = v;
            }

            threadgroup uint sg_sum[16];
            threadgroup uint tg_cutoff_bin;
            threadgroup uint tg_bin_count;
            threadgroup uint tg_strict_above;
            threadgroup uint tg_pre_cand;
            threadgroup uint tg_my_cand;
            threadgroup atomic_uint local_s_cnt;
            threadgroup atomic_uint local_c_cnt;

            const auto tg_excl_scan = [&](uint v) -> uint {
                const uint p = simd_prefix_exclusive_sum(v);
                if (lane == 31u) sg_sum[sg] = p + v;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const uint sv = (lane < 16u) ? sg_sum[lane] : 0u;
                    const uint sp = simd_prefix_exclusive_sum(sv);
                    if (lane < 16u) sg_sum[lane] = sp;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint rank = sg_sum[sg] + p;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                return rank;
            };
            const auto tg_sum = [&](uint v) -> uint {
                const uint s = simd_sum(v);
                if (lane == 0u) sg_sum[sg] = s;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const uint tot = simd_sum((lane < 16u) ? sg_sum[lane] : 0u);
                    if (lane == 0u) sg_sum[0] = tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint res = sg_sum[0];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                return res;
            };

            const uint before0 = tg_excl_scan(g.x + g.y + g.z + g.w);
            uint bef = before0;
            for (uint j = 0u; j < 4u; ++j) {
                const uint c = g[j];
                if (bef < top && top <= bef + c) {
                    tg_cutoff_bin = tid * 4u + j;
                    tg_bin_count = c;
                    tg_strict_above = bef;
                    tg_pre_cand = pre_s[j];
                    tg_my_cand = my_s[j];
                }
                bef += c;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint cutoff_bin = tg_cutoff_bin;
            const uint bin_count = tg_bin_count;
            const uint strict_above = tg_strict_above;
            const uint rem = top - strict_above;
            const uint max_bins = refine_bin ? 2025u : NB;
            const bool exact_done = (rem == bin_count && cutoff_bin + 1u < max_bins);
            const uint strict_bin_limit = exact_done ? (cutoff_bin + 1u) : cutoff_bin;
            uint prefix = 0u;
            uint bits_done = 11u;
            if (refine_bin) {
                ernie55_topk_bin_to_prefix(strict_bin_limit, prefix, bits_done);
            } else {
                prefix = strict_bin_limit << 21u;
                bits_done = 11u;
            }
            const uint prefix_mask = 0xFFFFFFFFu << (32u - bits_done);
            const uint need = exact_done ? 0u : rem;
            const uint strict_total = exact_done ? top : strict_above;
            const uint cand_total = exact_done ? 0u : bin_count;
            const uint seg_pre_cand = exact_done ? 0u : tg_pre_cand;
            const uint seg_my_cand = exact_done ? 0u : tg_my_cand;
            const bool fast_ok = (exact_done || bin_count <= 2560u) &&
                                 strict_total <= 2048u &&
                                 (strict_total + cand_total <= 2048u + 2560u);

            if (seg == 0u && tid == 0u) {
                device uint* meta = seg_meta + size_t(row) * 8u;
                meta[0] = fast_ok ? 0u : 1u;
                meta[1] = prefix;
                meta[2] = need;
                meta[3] = strict_total;
                meta[4] = cand_total;
                meta[5] = (exact_done ? 0x100u : 0u) | bits_done;
                meta[6] = visible;
                meta[7] = top;
            }
            if (!fast_ok) return;

            uint p_strict = 0u, m_strict = 0u;
            for (uint j = 0u; j < 4u; ++j) {
                if (tid * 4u + j < strict_bin_limit) {
                    p_strict += pre_s[j];
                    m_strict += my_s[j];
                }
            }
            const uint total_pre_s = tg_sum(p_strict);
            const uint total_my_s = tg_sum(m_strict);
            if (total_my_s + seg_my_cand == 0u) return;

            if (tid == 0u) {
                atomic_store_explicit(&local_s_cnt, 0u, memory_order_relaxed);
                atomic_store_explicit(&local_c_cnt, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const auto reserve = [&](threadgroup atomic_uint* count, uint n) {
                const uint rank = simd_prefix_exclusive_sum(n);
                const uint total = simd_sum(n);
                uint base = 0u;
                if (lane == 0u && total > 0u) {
                    base = atomic_fetch_add_explicit(count, total, memory_order_relaxed);
                }
                return simd_broadcast_first(base) + rank;
            };
            const auto load_keys = [](const device uint* cp, uint off, uint limit) {
                if (off + 3u < limit) {
                    return uint4(*reinterpret_cast<const device packed_uint4*>(cp + off));
                }
                uint4 keys(0u);
                for (uint j = 0u; off + j < limit && j < 4u; ++j) keys[j] = cp[off + j];
                return keys;
            };

            const device uint* cptrs[16] = {
                chunk0 + size_t(row) * size_t(chunk_lens[0]),
                chunk1 + size_t(row) * size_t(chunk_lens[1]),
                chunk2 + size_t(row) * size_t(chunk_lens[2]),
                chunk3 + size_t(row) * size_t(chunk_lens[3]),
                chunk4 + size_t(row) * size_t(chunk_lens[4]),
                chunk5 + size_t(row) * size_t(chunk_lens[5]),
                chunk6 + size_t(row) * size_t(chunk_lens[6]),
                chunk7 + size_t(row) * size_t(chunk_lens[7]),
                chunk8 + size_t(row) * size_t(chunk_lens[8]),
                chunk9 + size_t(row) * size_t(chunk_lens[9]),
                chunk10 + size_t(row) * size_t(chunk_lens[10]),
                chunk11 + size_t(row) * size_t(chunk_lens[11]),
                chunk12 + size_t(row) * size_t(chunk_lens[12]),
                chunk13 + size_t(row) * size_t(chunk_lens[13]),
                chunk14 + size_t(row) * size_t(chunk_lens[14]),
                chunk15 + size_t(row) * size_t(chunk_lens[15])
            };
            device uint* dst_strict = captured_strict + size_t(row) * 2048u;
            device ulong* dst_cand = captured_cand + size_t(row) * 2560u;

            const uint seg_span = (visible + num_segs - 1u) / num_segs;
            const uint seg_start = min(seg * seg_span, visible);
            const uint seg_stop = min(seg_start + seg_span, visible);
            uint cur = seg_start;
            while (cur < seg_stop) {
                const uint c = cur / c_stride;
                const uint c_base = c * c_stride;
                const uint c_off = cur - c_base;
                const uint c_lim = min(uint(chunk_lens[c]), seg_stop - c_base);
                const device uint* cp = cptrs[c];
                for (uint base = c_off; base < c_lim; base += 4u * TG) {
                    const uint off = base + 4u * tid;
                    const uint4 keys = load_keys(cp, off, c_lim);
                    uint strict_m = 0u, cand_m = 0u;
                    for (uint j = 0u; j < 4u; ++j) {
                        if (off + j < c_lim) {
                            strict_m |= uint(keys[j] < prefix) << j;
                            cand_m |= uint(need != 0u && (keys[j] & prefix_mask) == prefix) << j;
                        }
                    }
                    uint s = total_pre_s + reserve(&local_s_cnt, popcount(strict_m));
                    uint k = seg_pre_cand + reserve(&local_c_cnt, popcount(cand_m));
                    for (uint j = 0u; j < 4u; ++j) {
                        const uint id = c_base + off + j;
                        if ((strict_m & (1u << j)) != 0u) dst_strict[s++] = id;
                        if ((cand_m & (1u << j)) != 0u) {
                            dst_cand[k++] = (ulong(keys[j]) << 32u) | ulong(id);
                        }
                    }
                }
                cur = c_base + c_lim;
            }
            )metal",
            topk_bin_header,
            false);

        static const auto seg_finish_kernel = vf::metal_kernel(
            "vf_ernie55_indexer_seg_finish",
            paged_inputs("chunk", 7,
                         {"old_counts", "q_pos", "params", "chunk_lens", "seg_meta",
                          "captured_strict", "captured_cand"},
                         kRadixMaxChunks),
            {"out"},
            R"metal(
            constexpr uint TG = 1024u;
            const uint tid = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint row = threadgroup_position_in_grid.y;
            if (int(row) >= params[0]) return;
            const uint n_chunks = uint(params[1]);
            const uint c_stride = uint(params[2]);
            const uint topk = uint(params[3]);
            const uint topk_w = uint(params[4]);
            const uint near_w = uint(params[5]);

            device int* out_row = out + size_t(row) * size_t(topk_w + near_w);
            const uint total_cols = (n_chunks - 1u) * c_stride + uint(chunk_lens[n_chunks - 1u]);
            const uint visible = min(uint(max(0, old_counts[row])), total_cols);
            const uint top = min(topk, visible);
            for (uint k = top + tid; k < topk_w; k += TG) out_row[k] = -1;
            const int near_cnt = q_pos[row] + 1 - int(visible);
            for (uint k = tid; k < near_w; k += TG) {
                out_row[topk_w + k] = (int(k) < near_cnt) ? (int(visible) + int(k)) : -1;
            }
            if (top == 0u) return;

            struct SegCaptured {
                uint strict_ids[2048];
                ulong cands[2560];
            };
            union SegScratch {
                atomic_uint hist[2048];
                SegCaptured captured;
            };
            static_assert(sizeof(SegScratch) + sizeof(uint) * (32 + 4) <= 32 * 1024,
                          "seg finish scratch exceeds threadgroup budget");
            threadgroup SegScratch scratch;
            threadgroup uint sg_sum[32];
            threadgroup uint tg_cutoff;
            threadgroup uint tg_rem;
            threadgroup uint tg_done;

            const device uint* meta = seg_meta + size_t(row) * 8u;
            if (meta[0] == 0u) {
                const uint need = meta[2];
                const uint strict_total = meta[3];
                const uint cand_total = meta[4];
                const device uint* src_strict = captured_strict + size_t(row) * 2048u;
                const device ulong* src_cand = captured_cand + size_t(row) * 2560u;
                for (uint i = tid; i < strict_total; i += TG) {
                    scratch.captured.strict_ids[i] = src_strict[i];
                }
                if (need > 0u) {
                    for (uint i = tid; i < cand_total; i += TG) {
                        scratch.captured.cands[i] = src_cand[i];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint width = 2u; width / 2u < cand_total; width *= 2u) {
                        for (uint gap = width / 2u; gap > 0u; gap /= 2u) {
                            for (uint t = tid; t < (width + cand_total - 1u) / width * (width / 2u); t += TG) {
                                const uint i = 2u * t - (t & (gap - 1u));
                                const uint j = i ^ (gap == width / 2u ? width - 1u : gap);
                                if (j >= cand_total) continue;
                                const ulong a = scratch.captured.cands[i];
                                const ulong b = scratch.captured.cands[j];
                                scratch.captured.cands[i] = min(a, b);
                                scratch.captured.cands[j] = max(a, b);
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                    for (uint i = tid; i < need; i += TG) {
                        scratch.captured.strict_ids[strict_total + i] =
                            uint(scratch.captured.cands[i] & 0xFFFFFFFFul);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint width = 2u; width / 2u < top; width *= 2u) {
                    for (uint gap = width / 2u; gap > 0u; gap /= 2u) {
                        for (uint t = tid; t < (width + top - 1u) / width * (width / 2u); t += TG) {
                            const uint i = 2u * t - (t & (gap - 1u));
                            const uint j = i ^ (gap == width / 2u ? width - 1u : gap);
                            if (j >= top) continue;
                            const uint a = scratch.captured.strict_ids[i];
                            const uint b = scratch.captured.strict_ids[j];
                            scratch.captured.strict_ids[i] = min(a, b);
                            scratch.captured.strict_ids[j] = max(a, b);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                for (uint i = tid; i < top; i += TG) {
                    out_row[i] = int(scratch.captured.strict_ids[i]);
                }
                return;
            }

            if (visible == top) {
                for (uint i = tid; i < top; i += TG) out_row[i] = int(i);
                return;
            }

            const device uint* cptrs[16] = {
                chunk0 + size_t(row) * size_t(chunk_lens[0]),
                chunk1 + size_t(row) * size_t(chunk_lens[1]),
                chunk2 + size_t(row) * size_t(chunk_lens[2]),
                chunk3 + size_t(row) * size_t(chunk_lens[3]),
                chunk4 + size_t(row) * size_t(chunk_lens[4]),
                chunk5 + size_t(row) * size_t(chunk_lens[5]),
                chunk6 + size_t(row) * size_t(chunk_lens[6]),
                chunk7 + size_t(row) * size_t(chunk_lens[7]),
                chunk8 + size_t(row) * size_t(chunk_lens[8]),
                chunk9 + size_t(row) * size_t(chunk_lens[9]),
                chunk10 + size_t(row) * size_t(chunk_lens[10]),
                chunk11 + size_t(row) * size_t(chunk_lens[11]),
                chunk12 + size_t(row) * size_t(chunk_lens[12]),
                chunk13 + size_t(row) * size_t(chunk_lens[13]),
                chunk14 + size_t(row) * size_t(chunk_lens[14]),
                chunk15 + size_t(row) * size_t(chunk_lens[15])
            };
            const auto tg_excl_scan = [&](uint v) -> uint {
                const uint p = simd_prefix_exclusive_sum(v);
                if (lane == 31u) sg_sum[sg] = p + v;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) sg_sum[lane] = simd_prefix_exclusive_sum(sg_sum[lane]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint rank = sg_sum[sg] + p;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                return rank;
            };
            const auto load_keys = [](const device uint* cp, uint off, uint limit) {
                if (off + 3u < limit) {
                    return uint4(*reinterpret_cast<const device packed_uint4*>(cp + off));
                }
                uint4 keys(0u);
                for (uint j = 0u; off + j < limit && j < 4u; ++j) keys[j] = cp[off + j];
                return keys;
            };

            uint prefix = meta[1];
            uint need = meta[2];
            uint done = (meta[5] >> 8u) & 1u;
            uint bits_done = meta[5] & 0xFFu;
            while (bits_done < 32u && done == 0u) {
                const uint nbits = min(11u, 32u - bits_done);
                const uint sh = 32u - bits_done - nbits;
                const uint nb = 1u << nbits;
                const uint mk = nb - 1u;
                const uint pm = 0xFFFFFFFFu << (32u - bits_done);
                for (uint b = tid; b < nb; b += TG) {
                    atomic_store_explicit(&scratch.hist[b], 0u, memory_order_relaxed);
                }
                if (tid == 0u) tg_done = 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint c = 0u; c < n_chunks; ++c) {
                    const uint c_base = c * c_stride;
                    if (c_base >= visible) break;
                    const uint c_lim = min(uint(chunk_lens[c]), visible - c_base);
                    const device uint* cp = cptrs[c];
                    for (uint base = 0u; base < c_lim; base += 4u * TG) {
                        const uint off = base + 4u * tid;
                        const uint4 keys = load_keys(cp, off, c_lim);
                        for (uint j = 0u; j < 4u; ++j) {
                            const uint key = keys[j];
                            const uint bin = (off + j < c_lim && (key & pm) == prefix)
                                ? ((key >> sh) & mk) : nb;
                            const bool uni = simd_all(simd_broadcast_first(bin) == bin);
                            if (bin < nb && (!uni || lane == 0u)) {
                                atomic_fetch_add_explicit(&scratch.hist[bin], uni ? 32u : 1u,
                                                          memory_order_relaxed);
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint b0 = tid * 2u;
                const uint c0 = (b0 < nb) ? atomic_load_explicit(&scratch.hist[b0], memory_order_relaxed) : 0u;
                const uint c1 = (b0 + 1u < nb) ? atomic_load_explicit(&scratch.hist[b0 + 1u], memory_order_relaxed) : 0u;
                const uint before0 = tg_excl_scan(c0 + c1);
                for (uint j = 0u; j < 2u; ++j) {
                    const uint b = b0 + j;
                    const uint c = (j == 0u) ? c0 : c1;
                    const uint bef = before0 + (j == 0u ? 0u : c0);
                    if (b < nb && bef < need && need <= bef + c) {
                        const uint rem = need - bef;
                        if (bits_done + nbits < 32u && rem == c && b + 1u < nb) {
                            tg_cutoff = prefix | ((b + 1u) << sh);
                            tg_rem = 0u;
                            tg_done = 1u;
                        } else {
                            tg_cutoff = prefix | (b << sh);
                            tg_rem = rem;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                prefix = tg_cutoff;
                need = tg_rem;
                done = tg_done;
                bits_done += nbits;
            }
            const uint span = (visible + TG - 1u) / TG;
            const uint start = tid * span;
            const uint stop = min(start + span, visible);
            uint strict_cnt = 0u;
            uint tie_cnt = 0u;
            uint cur = start;
            while (cur < stop) {
                const uint c = cur / c_stride;
                if (c >= n_chunks) break;
                const uint c_base = c * c_stride;
                const uint seg_end = min(stop, c_base + uint(chunk_lens[c]));
                if (seg_end <= cur) break;
                const device uint* cp = cptrs[c];
                for (uint i = cur; i < seg_end; ++i) {
                    const uint key = cp[i - c_base];
                    if (key < prefix) ++strict_cnt;
                    else if (done == 0u && key == prefix) ++tie_cnt;
                }
                cur = seg_end;
            }
            const uint tie_rank = tg_excl_scan(tie_cnt);
            const uint tie_take = (need > tie_rank) ? min(tie_cnt, need - tie_rank) : 0u;
            uint slot = tg_excl_scan(strict_cnt + tie_take);
            uint used = 0u;
            cur = start;
            while (cur < stop) {
                const uint c = cur / c_stride;
                if (c >= n_chunks) break;
                const uint c_base = c * c_stride;
                const uint seg_end = min(stop, c_base + uint(chunk_lens[c]));
                if (seg_end <= cur) break;
                const device uint* cp = cptrs[c];
                for (uint i = cur; i < seg_end; ++i) {
                    const uint key = cp[i - c_base];
                    if (key < prefix) out_row[slot++] = int(i);
                    else if (done == 0u && key == prefix && used < tie_take) {
                        out_row[slot++] = int(i);
                        ++used;
                    }
                }
                cur = seg_end;
            }
            )metal",
            "",
            false);

        const bool refine_bin = ernie55_radix_refine_bin_enabled();
        const int seg_mode = ernie55_radix_seg_mode();
        const bool wide_gpu = (seg_mode == 1) || (seg_mode < 0 && vf::device_gpu_cores() > 32);
        const int num_segs = wide_gpu
            ? ((qn <= 2 && total_cols_i64 >= 131072) ? 32 : (qn <= 4 ? 16 : 8))
            : (qn <= 4 ? 16 : 8);
        const int64_t seg_span_i64 = (total_cols_i64 + num_segs - 1) / num_segs;
        const mx::Dtype hist_dtype = (seg_span_i64 <= 65535) ? mx::uint16 : mx::uint32;
        const bool use_u16_hist = (hist_dtype == mx::uint16);

        auto probe_seg_launch = [&](int probe_qn, mx::Dtype probe_hist_dtype, const char* route) {
            return vf::launches(route, [&] {
                Array dummy_i = mx::zeros({probe_qn}, mx::int32);
                Array dummy_c = mx::zeros({probe_qn, 8}, mx::uint32);
                std::array<int32_t, 8> dp{probe_qn, 2, 8, 1, 1, 0, 16, 1};
                std::array<int32_t, kRadixMaxChunks> dl{};
                dl[0] = 8;
                dl[1] = 8;
                Array dp_a = make_i32_arr(dp.data(), {8});
                Array dl_a = make_i32_arr(dl.data(), {kRadixMaxChunks});
                std::vector<Array> probe_chunks{dummy_c, dummy_c};
                const std::vector<std::pair<std::string, mx::fast::TemplateArg>> probe_tpl{
                    {"H", probe_hist_dtype}};
                auto h_args = bind_pages({dummy_i, dp_a, dl_a}, probe_chunks, kRadixMaxChunks);
                Array ph = seg_hist_kernel(h_args, {{probe_qn, 16, 2048}}, {probe_hist_dtype},
                                           {512 * 16, probe_qn, 1}, {512, 1, 1}, probe_tpl,
                                           std::nullopt, false, {})[0];
                auto c_args = bind_pages({dummy_i, dp_a, dl_a, ph}, probe_chunks, kRadixMaxChunks);
                auto cap = seg_capture_kernel(
                    c_args, {{probe_qn, 8}, {probe_qn, 2048}, {probe_qn, 2560}},
                    {mx::uint32, mx::uint32, mx::uint64},
                    {512 * 16, probe_qn, 1}, {512, 1, 1}, probe_tpl, std::nullopt, false, {});
                auto f_args = bind_pages({dummy_i, dummy_i, dp_a, dl_a, cap[0], cap[1], cap[2]},
                                         probe_chunks, kRadixMaxChunks);
                Array out = seg_finish_kernel(f_args, {{probe_qn, 1}}, {mx::int32},
                                              {1024, probe_qn, 1}, {1024, 1, 1}, {},
                                              std::nullopt, false, {})[0];
                mx::eval(out);
                mx::synchronize();
            });
        };
        const bool seg_launchable = (qn < 8)
            ? (use_u16_hist
                   ? [&]() {
                         static const bool ok =
                             probe_seg_launch(1, mx::uint16, "ernie55 radix seg small u16");
                         return ok;
                     }()
                   : [&]() {
                         static const bool ok =
                             probe_seg_launch(1, mx::uint32, "ernie55 radix seg small u32");
                         return ok;
                     }())
            : (use_u16_hist
                   ? [&]() {
                         static const bool ok =
                             probe_seg_launch(8, mx::uint16, "ernie55 radix seg large u16");
                         return ok;
                     }()
                   : [&]() {
                         static const bool ok =
                             probe_seg_launch(8, mx::uint32, "ernie55 radix seg large u32");
                         return ok;
                     }());
        if (seg_launchable) {
            const std::array<int32_t, 8> seg_pvals{
                qn, n_chunks, eff_stride, topk, topk_w, near_w, num_segs, refine_bin ? 1 : 0};
            Array params_a = make_i32_arr(seg_pvals.data(), {8});
            Array clens_a = make_i32_arr(c_lens.data(), {kRadixMaxChunks});
            const std::vector<std::pair<std::string, mx::fast::TemplateArg>> hist_tpl{
                {"H", hist_dtype}};
            auto h_args = bind_pages({old_counts, params_a, clens_a}, bound, kRadixMaxChunks);
            Array part_hist = seg_hist_kernel(
                h_args, {{qn, num_segs, 2048}}, {hist_dtype},
                {512 * num_segs, qn, 1}, {512, 1, 1}, hist_tpl, std::nullopt, false, {})[0];
            auto c_args = bind_pages({old_counts, params_a, clens_a, part_hist},
                                     bound, kRadixMaxChunks);
            auto cap = seg_capture_kernel(
                c_args, {{qn, 8}, {qn, 2048}, {qn, 2560}},
                {mx::uint32, mx::uint32, mx::uint64},
                {512 * num_segs, qn, 1}, {512, 1, 1}, hist_tpl, std::nullopt, false, {});
            auto f_args = bind_pages(
                {old_counts, q_positions, params_a, clens_a, cap[0], cap[1], cap[2]},
                bound, kRadixMaxChunks);
            indexer_radix_seg_hits.fetch_add(1, std::memory_order_relaxed);
            return seg_finish_kernel(
                f_args, {{qn, topk_w + near_w}}, {mx::int32},
                {1024, qn, 1}, {1024, 1, 1}, {}, std::nullopt, false, {})[0];
        }
    }
    if (chunks_ready) {
        static const auto chunk_loop_kernel = vf::metal_kernel(
            "vf_ernie55_indexer_radix_topk_chunk_loop",
            paged_inputs("chunk", 4, {"old_counts", "q_pos", "params", "chunk_lens"}, kRadixMaxChunks), {"out"},
            R"metal(
            #pragma clang fp reassociate(off) contract(off)
            constexpr uint TG = 1024u;
            const uint tid = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint row = threadgroup_position_in_grid.y;
            if (int(row) >= params[0]) return;
            const uint n_chunks = uint(params[1]);
            const uint c_stride = uint(params[2]);
            const uint topk = uint(params[3]);
            const uint topk_w = uint(params[4]);
            const uint near_w = uint(params[5]);
            const device uint* cptrs[16] = {
                chunk0 + size_t(row) * size_t(chunk_lens[0]),
                chunk1 + size_t(row) * size_t(chunk_lens[1]),
                chunk2 + size_t(row) * size_t(chunk_lens[2]),
                chunk3 + size_t(row) * size_t(chunk_lens[3]),
                chunk4 + size_t(row) * size_t(chunk_lens[4]),
                chunk5 + size_t(row) * size_t(chunk_lens[5]),
                chunk6 + size_t(row) * size_t(chunk_lens[6]),
                chunk7 + size_t(row) * size_t(chunk_lens[7]),
                chunk8 + size_t(row) * size_t(chunk_lens[8]),
                chunk9 + size_t(row) * size_t(chunk_lens[9]),
                chunk10 + size_t(row) * size_t(chunk_lens[10]),
                chunk11 + size_t(row) * size_t(chunk_lens[11]),
                chunk12 + size_t(row) * size_t(chunk_lens[12]),
                chunk13 + size_t(row) * size_t(chunk_lens[13]),
                chunk14 + size_t(row) * size_t(chunk_lens[14]),
                chunk15 + size_t(row) * size_t(chunk_lens[15])
            };
            device int* out_row = out + size_t(row) * size_t(topk_w + near_w);
            const uint total_cols = (n_chunks - 1u) * c_stride + uint(chunk_lens[n_chunks - 1u]);
            const uint visible = min(uint(max(0, old_counts[row])), total_cols);
            const uint top = min(topk, visible);
            for (uint k = top + tid; k < topk_w; k += TG) out_row[k] = -1;
            const int near_cnt = q_pos[row] + 1 - int(visible);
            for (uint k = tid; k < near_w; k += TG) {
                out_row[topk_w + k] = (int(k) < near_cnt) ? (int(visible) + int(k)) : -1;
            }
            if (top == 0u) return;

            const auto row_chunk = [&](uint c) { return cptrs[c]; };
            )metal" + capture_source + R"metal(
            threadgroup atomic_uint stock_hist[Capture ? 1 : 2048];
            threadgroup atomic_uint* hist = Capture ? scratch.hist : stock_hist;
            threadgroup uint sg_sum[32];
            threadgroup uint tg_cutoff;
            threadgroup uint tg_rem;
            threadgroup uint tg_done;
            const auto tg_excl_scan = [&](uint v) -> uint {
                const uint p = simd_prefix_exclusive_sum(v);
                if (lane == 31u) sg_sum[sg] = p + v;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) sg_sum[lane] = simd_prefix_exclusive_sum(sg_sum[lane]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint rank = sg_sum[sg] + p;
                if constexpr (Capture) threadgroup_barrier(mem_flags::mem_threadgroup);
                return rank;
            };
            uint prefix = 0u;
            uint need = top;
            uint done = 0u;
            if (visible > top) {
                const uint shs[3] = {21u, 10u, 0u};
                const uint mks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
                const uint nbs[3] = {2048u, 2048u, 1024u};
                const uint pms[3] = {0u, 0xFFE00000u, 0xFFFFFC00u};
                for (int pass = 0; pass < 3; ++pass) {
                    const uint nb = nbs[pass];
                    const uint sh = shs[pass];
                    const uint mk = mks[pass];
                    const uint pm = pms[pass];
                    for (uint b = tid; b < nb; b += TG) {
                        atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
                    }
                    if (tid == 0u) tg_done = 0u;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if constexpr (Capture) {
                        vector_histogram(hist, prefix, pm, sh, mk, nb);
                    } else {
                        for (uint c = 0u; c < n_chunks; ++c) {
                            const uint c_base = c * c_stride;
                            if (c_base >= visible) break;
                            const uint c_lim = min(uint(chunk_lens[c]), visible - c_base);
                            const device uint* cp = cptrs[c];
                            for (uint base = 0u; base < c_lim; base += TG) {
                                const uint off = base + tid;
                                uint bin = nb;
                                if (off < c_lim) {
                                    const uint key = cp[off];
                                    if (pass == 0 || (key & pm) == prefix) {
                                        bin = (key >> sh) & mk;
                                    }
                                }
                                const bool uni = simd_all(simd_broadcast_first(bin) == bin);
                                if (bin < nb && (!uni || lane == 0u)) {
                                    atomic_fetch_add_explicit(&hist[bin], uni ? 32u : 1u, memory_order_relaxed);
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint b0 = tid * 2u;
                    const uint c0 = (b0 < nb) ? atomic_load_explicit(&hist[b0], memory_order_relaxed) : 0u;
                    const uint c1 = (b0 + 1u < nb) ? atomic_load_explicit(&hist[b0 + 1u], memory_order_relaxed) : 0u;
                    const uint before0 = tg_excl_scan(c0 + c1);
                    for (uint j = 0u; j < 2u; ++j) {
                        const uint b = b0 + j;
                        const uint c = (j == 0u) ? c0 : c1;
                        const uint bef = before0 + (j == 0u ? 0u : c0);
                        if (b < nb && bef < need && need <= bef + c) {
                            if constexpr (Capture) capture_count = c;
                            const uint rem = need - bef;
                            if (pass < 2 && rem == c && b + 1u < nb) {
                                tg_cutoff = prefix | ((b + 1u) << sh);
                                tg_rem = 0u;
                                tg_done = 1u;
                            } else {
                                tg_cutoff = prefix | (b << sh);
                                tg_rem = rem;
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    prefix = tg_cutoff;
                    need = tg_rem;
                    done = tg_done;
                    if constexpr (Capture) {
                        if (pass < 2 && (done != 0u || capture_count <= 2560u)) {
                            capture_row(prefix, pass == 0 ? 0xFFE00000u : 0xFFFFFC00u, need);
                            return;
                        }
                    }
                    if (done != 0u) break;
                }
            }
            const uint span = (visible + TG - 1u) / TG;
            const uint start = tid * span;
            const uint stop = min(start + span, visible);
            uint strict_cnt = 0u;
            uint tie_cnt = 0u;
            if (visible == top) {
                strict_cnt = stop > start ? (stop - start) : 0u;
            } else {
                uint cur = start;
                while (cur < stop) {
                    const uint c = cur / c_stride;
                    if (c >= n_chunks) break;
                    const uint c_base = c * c_stride;
                    const uint seg_end = min(stop, c_base + uint(chunk_lens[c]));
                    if (seg_end <= cur) break;
                    const device uint* cp = cptrs[c];
                    for (uint i = cur; i < seg_end; ++i) {
                        const uint key = cp[i - c_base];
                        if (key < prefix) ++strict_cnt;
                        else if (done == 0u && key == prefix) ++tie_cnt;
                    }
                    cur = seg_end;
                }
            }
            const uint tie_rank = tg_excl_scan(tie_cnt);
            const uint tie_take = (need > tie_rank) ? min(tie_cnt, need - tie_rank) : 0u;
            uint slot = tg_excl_scan(strict_cnt + tie_take);
            if (visible == top) {
                for (uint i = start; i < stop; ++i) out_row[slot++] = int(i);
            } else {
                uint used = 0u;
                uint cur = start;
                while (cur < stop) {
                    const uint c = cur / c_stride;
                    if (c >= n_chunks) break;
                    const uint c_base = c * c_stride;
                    const uint seg_end = min(stop, c_base + uint(chunk_lens[c]));
                    if (seg_end <= cur) break;
                    const device uint* cp = cptrs[c];
                    for (uint i = cur; i < seg_end; ++i) {
                        const uint key = cp[i - c_base];
                        if (key < prefix) out_row[slot++] = int(i);
                        else if (done == 0u && key == prefix && used < tie_take) {
                            out_row[slot++] = int(i);
                            ++used;
                        }
                    }
                    cur = seg_end;
                }
            }
            )metal",
            "",
            false);
        auto probe_launch = [&](int probe_qn, bool capture_probe, const char* route) {
            return vf::launches(route, [&] {
                Array dummy_i = mx::zeros({probe_qn}, mx::int32);
                Array dummy_c = mx::zeros({probe_qn, 8}, mx::uint32);
                std::array<int32_t, 6> dp{probe_qn, 2, 8, 1, 1, 0};
                std::array<int32_t, kRadixMaxChunks> dl{};
                dl[0] = 8;
                dl[1] = 8;
                std::vector<Array> probe_chunks{dummy_c, dummy_c};
                auto pargs = bind_pages({dummy_i, dummy_i, make_i32_arr(dp.data(), {6}),
                                         make_i32_arr(dl.data(), {kRadixMaxChunks})},
                                        probe_chunks, kRadixMaxChunks);
                auto out = chunk_loop_kernel(pargs, {{probe_qn, 1}}, {mx::int32}, {1024, probe_qn, 1},
                                             {1024, 1, 1}, {{"Capture", capture_probe}}, std::nullopt, false, {})[0];
                mx::eval(out);
                mx::synchronize();
            });
        };
        const bool launchable = (qn < 8)
            ? [&]() {
                  if (capture) {
                      static const bool ok = probe_launch(1, true, "ernie55 radix capture small");
                      return ok;
                  }
                  static const bool ok = probe_launch(1, false, "ernie55 radix chunk loop small");
                  return ok;
              }()
            : [&]() {
                  if (capture) {
                      static const bool ok = probe_launch(8, true, "ernie55 radix capture large");
                      return ok;
                  }
                  static const bool ok = probe_launch(8, false, "ernie55 radix chunk loop large");
                  return ok;
              }();
        if (launchable) {
            indexer_radix_chunk_loop_hits.fetch_add(1, std::memory_order_relaxed);
            return chunk_loop_kernel(args, {{qn, topk_w + near_w}}, {mx::int32}, {1024, qn, 1},
                                     {1024, 1, 1}, radix_options, std::nullopt, false, {})[0];
        }
    }
    return radix_kernel(args, {{qn, topk_w + near_w}}, {mx::int32}, {1024, qn, 1}, {1024, 1, 1}, radix_options, std::nullopt, false, {})[0];
}

}  // namespace vf::ernie55::indexer_detail
