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

inline bool ernie55_indexer_nax_enabled() {
    // VESPERFORGE_ERNIE55_INDEXER_NAX=0 disables zero-ULP NAX sparse indexer
    // scoring and cutoff-band exact rescoring for A/B comparison.
    const char* value = std::getenv("VESPERFORGE_ERNIE55_INDEXER_NAX");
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
inline thread_local uint64_t indexer_exact_nax_dispatches = 0;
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

// Shared Metal helpers for zero-ULP wide-NAX sparse indexing with uint16 key
// compression, fused global histograms, and exact FP32 cutoff-band rescoring.
inline const std::string& exact_nax_metal_header() {
    static const std::string hdr = R"metal(
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
#include <metal_simdgroup_matrix>

inline uint ernie55_f32_to_desc_key(float score) {
    if (metal::isnan(score)) return 0xFFFFFFFFu;
    if (score == 0.0f) score = 0.0f;
    const uint bits = as_type<uint>(score);
    const uint ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return ~ord;
}

inline float ernie55_desc_key_to_f32(uint key) {
    const uint ord = ~key;
    const uint bits = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
    return as_type<float>(bits);
}

inline bool ernie55_bf16_norm_unsafe(float x, bfloat bx) {
    const float ax = fabs(x);
    return (float(bx) != x) || (!isfinite(x)) || (ax > 0.0f && ax < 0x1.0p-62f) || (ax > 0x1.0p60f);
}

inline bool ernie55_f32_norm_unsafe(float x) {
    const float ax = fabs(x);
    return (!isfinite(x)) || (ax > 0.0f && ax < 0x1.0p-62f) || (ax > 0x1.0p60f);
}

constant uint kErnieZeroBin = 1963u;
constant uint kErnieNegInfBin = 2028u;

inline uint ernie55_hi_bin(uint key) {
    if (key < 0x39000000u) {
        return key >> 23;
    }
    if (key < 0x47000000u) {
        return 114u + ((key - 0x39000000u) >> 17);
    }
    if (key < 0x7FFFFFFFu) {
        return 1906u + ((key - 0x47000000u) >> 24);
    }
    if (key == 0x7FFFFFFFu) {
        return kErnieZeroBin;
    }
    if (key < 0xFF800000u) {
        return 1964u + ((key - 0x80000000u) >> 25);
    }
    if (key == 0xFF800000u) {
        return kErnieNegInfBin;
    }
    return 2029u;
}

inline void ernie55_hi_bin_range(uint bin, thread uint& lo, thread uint& hi) {
    if (bin < 114u) {
        lo = bin << 23;
        hi = lo | 0x7FFFFFu;
        return;
    }
    if (bin < 1906u) {
        lo = 0x39000000u + ((bin - 114u) << 17);
        hi = lo | 0x1FFFFu;
        return;
    }
    if (bin < kErnieZeroBin) {
        lo = 0x47000000u + ((bin - 1906u) << 24);
        hi = (bin == 1962u) ? 0x7FFFFFFEu : (lo | 0xFFFFFFu);
        return;
    }
    if (bin == kErnieZeroBin) {
        lo = 0x7FFFFFFFu;
        hi = 0x7FFFFFFFu;
        return;
    }
    if (bin < kErnieNegInfBin) {
        lo = 0x80000000u + ((bin - 1964u) << 25);
        hi = (bin == 2027u) ? 0xFF7FFFFFu : (lo | 0x1FFFFFFu);
        return;
    }
    if (bin == kErnieNegInfBin) {
        lo = 0xFF800000u;
        hi = 0xFF800000u;
        return;
    }
    lo = 0xFF800001u;
    hi = 0xFFFFFFFFu;
}

inline ushort4 ernie55_load_u16x4(const device ushort* p) {
    return ushort4(*(const device packed_ushort4*)p);
}

inline void ernie55_bitonic_sort_atomic(
    threadgroup atomic_uint* buf, uint n, uint tid, uint threads) {
    for (uint k = 2u; k <= n; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint i = tid; i < n; i += threads) {
                const uint ixj = i ^ j;
                if (ixj > i) {
                    const uint a = atomic_load_explicit(&buf[i], memory_order_relaxed);
                    const uint b = atomic_load_explicit(&buf[ixj], memory_order_relaxed);
                    const bool asc = (i & k) == 0u;
                    if ((asc && a > b) || (!asc && a < b)) {
                        atomic_store_explicit(&buf[i], b, memory_order_relaxed);
                        atomic_store_explicit(&buf[ixj], a, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Exact FP32 scorer isomorphic to score_pages_simd_bk32 using
// simdgroup_matrix<float, 8, 8> and sequential head summation.
template <int H_IDX>
inline uint ernie55_exact_score_8keys_sg(
    const threadgroup bfloat* q_sram,
    const threadgroup float* u_sram,
    const device bfloat* const* pp,
    int page_rows,
    const uint local_p[8],
    uint n_valid,
    uint lane,
    threadgroup float (*sg_hw)[8]) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    const uint fr = ((lane >> 2) & 4u) + ((lane >> 1) & 3u);
    const uint fc = (((lane >> 2) & 2u) | (lane & 1u)) * 2u;
    const uint p0 = (fc < n_valid) ? local_p[fc] : 0xFFFFFFFFu;
    const uint p1 = (fc + 1u < n_valid) ? local_p[fc + 1u] : 0xFFFFFFFFu;
    const device bfloat* kp0 = (p0 != 0xFFFFFFFFu)
        ? (pp[p0 / uint(page_rows)] + size_t(p0 % uint(page_rows)) * 128ul)
        : nullptr;
    const device bfloat* kp1 = (p1 != 0xFFFFFFFFu)
        ? (pp[p1 / uint(page_rows)] + size_t(p1 % uint(page_rows)) * 128ul)
        : nullptr;

    simdgroup_matrix<float, 8, 8> keys[16];
    #pragma unroll
    for (int tile = 0; tile < 16; ++tile) {
        const uint kd_k = uint(tile * 8) + fr;
        const float k0 = (kp0 != nullptr) ? float(kp0[kd_k]) : 0.0f;
        const float k1 = (kp1 != nullptr) ? float(kp1[kd_k]) : 0.0f;
        reinterpret_cast<thread float2&>(keys[tile].thread_elements()) = float2(k0, k1);
    }

    float key_sum = 0.0f;
    for (int hb = 0; hb < H_IDX; hb += 8) {
        const int h = hb + int(fr);
        simdgroup_matrix<float, 8, 8> acc(0.0f);
        const threadgroup bfloat* qr = q_sram + size_t(h) * 128ul + fc;
        #pragma unroll
        for (int tile = 0; tile < 16; ++tile) {
            const float2 qv = float2(float(qr[tile * 8]), float(qr[tile * 8 + 1]));
            simdgroup_matrix<float, 8, 8> qm;
            reinterpret_cast<thread float2&>(qm.thread_elements()) = qv;
            simdgroup_multiply_accumulate(acc, qm, keys[tile], acc);
        }
        const float uw = u_sram[h];
        const float2 d0 = reinterpret_cast<thread float2&>(acc.thread_elements());
        sg_hw[fr][fc] = max(0.0f, d0[0]) * uw;
        sg_hw[fr][fc + 1u] = max(0.0f, d0[1]) * uw;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 8u) {
            #pragma unroll
            for (int hr = 0; hr < 8; ++hr) {
                key_sum += sg_hw[hr][lane];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    return (lane < n_valid) ? ernie55_f32_to_desc_key(key_sum) : 0xFFFFFFFFu;
}
)metal";
    return hdr;
}

inline std::tuple<Array, Array, Array> score_pages_exact_nax_key16_hist(
    const Array& iq_hm,
    const Array& u_hm,
    const std::vector<Array>& page_rows_list,
    const Array& old_counts,
    int page_rows,
    int batch_rows,
    int batch_base_idx) {
    const int h_idx = iq_hm.shape(0);
    const int q_len = iq_hm.shape(1);
    const int d_idx = iq_hm.shape(2);
    validate_indexer_pages(d_idx, page_rows_list, page_rows, batch_rows);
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

    static const auto score_hist_kernel = vf::metal_kernel(
        "vf_ernie55_indexer_exact_nax_score_hist",
        paged_inputs("page", 4, {"iq", "u", "old_counts", "params"}, kIndexerMaxPages),
        {"scores", "global_hist", "k_stats"},
        R"metal(
        constexpr int D = 128;
        constexpr int KPAD = 136;
        const int S = params[0];
        const int B_ROWS = params[1];
        const int B_BASE = params[2];
        const int P_ROWS = params[3];
        const int S_STRIDE = params[4];
        #if __METAL_VERSION__ >= 400
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const int sm0 = int(threadgroup_position_in_grid.x) * 64;
        const int sn0 = int(threadgroup_position_in_grid.y) * 64;
        if (sm0 >= S || sn0 >= B_ROWS) return;

        int group_max_old = 0;
        const int q_end = min(sm0 + 64, S);
        for (int r = sm0; r < q_end; ++r) {
            group_max_old = max(group_max_old, old_counts[r]);
        }
        if (B_BASE + sn0 >= group_max_old) return;

        const device bfloat* pp[16] = {
            page0, page1, page2, page3, page4, page5, page6, page7,
            page8, page9, page10, page11, page12, page13, page14, page15
        };
        threadgroup bfloat k_shared[64 * KPAD];
        threadgroup float sg_k_max[4];
        threadgroup uint sg_k_lossy[4];
        static_assert(
            sizeof(k_shared) + sizeof(sg_k_max) + sizeof(sg_k_lossy) <= 32u * 1024u,
            "NAX exact scorer exceeds 32 KiB threadgroup memory");

        float local_max_k_l2_sq = 0.0f;
        uint local_lossy = 0u;
        for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
            const uint lp = idx >> 5;
            const uint c4 = idx & 31u;
            const uint kd = c4 * 4u;
            const int gp = sn0 + int(lp);
            vec<bfloat, 4> v = vec<bfloat, 4>(bfloat(0.0f));
            float k_part = 0.0f;
            if (gp < B_ROWS && (B_BASE + gp) < group_max_old) {
                const vec<bfloat, 4> bv = *(const device vec<bfloat, 4>*)(
                    pp[gp / P_ROWS] + size_t(gp % P_ROWS) * D + kd);
                v = bv;
                const float4 fv = float4(float(bv[0]), float(bv[1]), float(bv[2]), float(bv[3]));
                if (ernie55_bf16_norm_unsafe(fv.x, bv[0]) ||
                    ernie55_bf16_norm_unsafe(fv.y, bv[1]) ||
                    ernie55_bf16_norm_unsafe(fv.z, bv[2]) ||
                    ernie55_bf16_norm_unsafe(fv.w, bv[3])) {
                    local_lossy = 1u;
                }
                k_part = ((fv.x * fv.x + fv.y * fv.y) + fv.z * fv.z) + fv.w * fv.w;
            }
            *(threadgroup vec<bfloat, 4>*)(&k_shared[lp * KPAD + kd]) = v;
            const float k_l2_sq = simd_sum(k_part);
            if (lane == 0u) {
                if (!isfinite(k_l2_sq)) {
                    local_lossy = 1u;
                } else {
                    local_max_k_l2_sq = max(local_max_k_l2_sq, k_l2_sq);
                }
            }
        }
        const uint sg_lossy = simd_any(local_lossy != 0u) ? 1u : 0u;
        if (lane == 0u) {
            sg_k_max[sg] = local_max_k_l2_sq;
            sg_k_lossy[sg] = sg_lossy;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            const float tg_max_k_l2_sq = max(
                max(sg_k_max[0], sg_k_max[1]), max(sg_k_max[2], sg_k_max[3]));
            const uint tg_lossy = sg_k_lossy[0] | sg_k_lossy[1] | sg_k_lossy[2] | sg_k_lossy[3];
            if (tg_max_k_l2_sq > 0.0f) {
                atomic_fetch_max_explicit(
                    (device atomic_uint*)(&k_stats[0]),
                    as_type<uint>(tg_max_k_l2_sq),
                    memory_order_relaxed);
            }
            if (tg_lossy != 0u) {
                atomic_fetch_or_explicit(
                    (device atomic_uint*)(&k_stats[1]), 1u, memory_order_relaxed);
            }
        }

        const int sm = sm0 + int(sg / 2u) * 32;
        const int sn = sn0 + int(sg % 2u) * 32;
        if (sm >= S || sn >= B_ROWS) return;

        int max_old_sg = 0;
        const int sg_q_end = min(sm + 32, S);
        for (int r = sm; r < sg_q_end; ++r) {
            max_old_sg = max(max_old_sg, old_counts[r]);
        }
        if (B_BASE + sn >= max_old_sg) return;

        using Extents = metal::dextents<int32_t, 2>;
        using Strides = metal::array<int32_t, 2>;
        using DevBf = metal::tensor<device bfloat, Extents, metal::tensor_inline>;
        using ShBf = metal::tensor<threadgroup bfloat, Extents, metal::tensor_inline>;

        constexpr auto desc = matmul2d_descriptor(
            16, 32, 64, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;

        const int kl = int(sg % 2u) * 32;
        const int q0_valid = min(16, S - sm);
        const int q1_valid = max(0, min(16, S - (sm + 16)));
        const int r0_lane = int(((lane >> 2) & 4u) | ((lane >> 1) & 3u));
        const int r1_lane = r0_lane + 8;
        const int s0_a = min(sm + r0_lane, S - 1);
        const int s0_b = min(sm + r1_lane, S - 1);
        const int s1_a = min(sm + 16 + r0_lane, S - 1);
        const int s1_b = min(sm + 16 + r1_lane, S - 1);

        ShBf k_lo(&k_shared[kl * KPAD], Extents(64, 32), Strides{1, KPAD});
        ShBf k_hi(&k_shared[kl * KPAD + 64], Extents(64, 32), Strides{1, KPAD});

        auto c0_proto = op.template get_destination_cooperative_tensor<DevBf, ShBf, float>();
        float acc0[16];
        float acc1[16];
        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < 16; ++e) {
            acc0[e] = 0.0f;
            acc1[e] = 0.0f;
        }

        for (int h = 0; h < H_IDX; ++h) {
            auto c0 = op.template get_destination_cooperative_tensor<DevBf, ShBf, float>();
            #pragma clang loop unroll(full)
            for (uint16_t e = 0; e < c0.get_capacity(); ++e) {
                c0[e] = 0.0f;
            }
            const device bfloat* qh_base = iq + size_t(h) * size_t(S) * D;
            const device bfloat* q0_ptr = qh_base + size_t(sm) * D;
            DevBf q0_lo((device bfloat*)q0_ptr, Extents(64, q0_valid), Strides{1, D});
            DevBf q0_hi((device bfloat*)(q0_ptr + 64), Extents(64, q0_valid), Strides{1, D});
            op.run(q0_lo, k_lo, c0);
            op.run(q0_hi, k_hi, c0);

            const device float* uh = u + size_t(h) * size_t(S);
            const float w0_a = uh[s0_a];
            const float w0_b = uh[s0_b];
            #pragma clang loop unroll(full)
            for (uint16_t e = 0; e < c0.get_capacity(); ++e) {
                if (c0.is_valid_element(e)) {
                    const auto idx = c0.get_multidimensional_index(e);
                    const float w0 = (int(idx[1]) == r0_lane) ? w0_a : w0_b;
                    acc0[e] += max(0.0f, float(c0[e])) * w0;
                }
            }

            if (q1_valid > 0) {
                auto c1 = op.template get_destination_cooperative_tensor<DevBf, ShBf, float>();
                #pragma clang loop unroll(full)
                for (uint16_t e = 0; e < c1.get_capacity(); ++e) {
                    c1[e] = 0.0f;
                }
                const device bfloat* q1_ptr = qh_base + size_t(sm + 16) * D;
                DevBf q1_lo((device bfloat*)q1_ptr, Extents(64, q1_valid), Strides{1, D});
                DevBf q1_hi((device bfloat*)(q1_ptr + 64), Extents(64, q1_valid), Strides{1, D});
                op.run(q1_lo, k_lo, c1);
                op.run(q1_hi, k_hi, c1);

                const float w1_a = uh[s1_a];
                const float w1_b = uh[s1_b];
                #pragma clang loop unroll(full)
                for (uint16_t e = 0; e < c1.get_capacity(); ++e) {
                    if (c1.is_valid_element(e)) {
                        const auto idx = c1.get_multidimensional_index(e);
                        const float w1 = (int(idx[1]) == r0_lane) ? w1_a : w1_b;
                        acc1[e] += max(0.0f, float(c1[e])) * w1;
                    }
                }
            }
        }

        // Write compressed uint16 keys and fuse per-row global histogram updates.
        for (int tm = 0; tm < 2; ++tm) {
            if (tm == 1 && q1_valid <= 0) break;
            const int row_base = sm + tm * 16;
            int last_s = -1;
            uint last_bin = 0xFFFFFFFFu;
            uint run_cnt = 0u;
            #pragma clang loop unroll(full)
            for (uint16_t e = 0; e < c0_proto.get_capacity(); ++e) {
                if (!c0_proto.is_valid_element(e)) continue;
                const auto idx = c0_proto.get_multidimensional_index(e);
                const int s = row_base + int(idx[1]);
                const int p = sn + int(idx[0]);
                if (s >= S || p >= B_ROWS) continue;
                const int old_cnt = old_counts[s];
                if (B_BASE + p >= old_cnt) continue;
                const float val = (tm == 0) ? acc0[e] : acc1[e];
                const uint dk = ernie55_f32_to_desc_key(val);
                scores[size_t(s) * size_t(S_STRIDE) + size_t(p)] = ushort(dk >> 16);
                const uint bin = ernie55_hi_bin(dk);
                if (s == last_s && bin == last_bin) {
                    ++run_cnt;
                } else {
                    if (run_cnt > 0u) {
                        device atomic_uint* row_hist =
                            (device atomic_uint*)(global_hist + size_t(last_s) * 2048ul);
                        atomic_fetch_add_explicit(&row_hist[last_bin], run_cnt, memory_order_relaxed);
                    }
                    last_s = s;
                    last_bin = bin;
                    run_cnt = 1u;
                }
            }
            if (run_cnt > 0u) {
                device atomic_uint* row_hist =
                    (device atomic_uint*)(global_hist + size_t(last_s) * 2048ul);
                atomic_fetch_add_explicit(&row_hist[last_bin], run_cnt, memory_order_relaxed);
            }
        }
        #else
        (void)D; (void)KPAD; (void)S; (void)B_ROWS; (void)B_BASE; (void)P_ROWS; (void)S_STRIDE;
        #endif
        )metal",
        exact_nax_metal_header(),
        true);

    const int score_stride = std::max(batch_rows, 8);
    const std::array<int32_t, 5> pvals{q_len, batch_rows, batch_base_idx, page_rows, score_stride};
    Array iq_in = is_known_row_contiguous(iq_hm) ? iq_hm : mx::contiguous(iq_hm);
    Array u_in = is_known_row_contiguous(u_hm) ? u_hm : mx::contiguous(u_hm);
    Array oc_in = is_known_row_contiguous(old_counts) ? old_counts : mx::contiguous(old_counts);
    auto args = bind_pages(
        {iq_in, u_in, oc_in, make_i32_arr(pvals.data(), {5})},
        *bound_pages, kIndexerMaxPages);
    auto outs = score_hist_kernel(
        args,
        {{q_len, score_stride}, {q_len, 2048}, {2}},
        {mx::uint16, mx::uint32, mx::uint32},
        {((q_len + 63) / 64) * 128, (batch_rows + 63) / 64, 1},
        {128, 1, 1},
        {{"H_IDX", h_idx}},
        0.0f,
        false,
        {});
    return {std::move(outs[0]), std::move(outs[1]), std::move(outs[2])};
}

inline Array select_exact_nax_chunks(
    const Array& iq,
    const Array& u,
    const std::vector<std::vector<Array>>& chunk_pages_list,
    const std::vector<int>& chunk_rows_list,
    const std::vector<int>& chunk_bases_list,
    const std::vector<Array>& score_u16_chunks,
    const Array& global_hist,
    const Array& k_stats,
    const Array& old_counts,
    const Array& q_positions,
    int page_rows,
    int chunk_stride,
    int topk,
    int topk_w,
    int near_w) {
    const int qn = iq.shape(0);
    const int h_idx = iq.shape(1);
    const int d_idx = iq.shape(2);

    std::vector<Array> bound_scores = score_u16_chunks;
    int eff_stride = chunk_stride;
    std::array<int32_t, kRadixMaxChunks> c_lens{};
    int total_cols = 0;
    if (static_cast<int>(bound_scores.size()) > kRadixMaxChunks) {
        std::vector<Array> trimmed;
        trimmed.reserve(bound_scores.size());
        for (size_t c = 0; c < bound_scores.size(); ++c) {
            const int len_c = chunk_rows_list[c];
            total_cols += len_c;
            trimmed.push_back(
                bound_scores[c].shape(1) == len_c
                    ? bound_scores[c]
                    : mx::slice(bound_scores[c], {0, 0}, {qn, len_c}));
        }
        Array merged = mx::concatenate(trimmed, -1);
        if (merged.shape(1) < 8) {
            merged = mx::pad(merged, {{0, 0}, {0, 8 - merged.shape(1)}});
        }
        eff_stride = total_cols;
        c_lens[0] = total_cols;
        bound_scores = {std::move(merged)};
    } else {
        for (size_t c = 0; c < bound_scores.size(); ++c) {
            const int len_c = chunk_rows_list[c];
            c_lens[c] = len_c;
            total_cols += len_c;
        }
    }
    const int n_score_chunks = static_cast<int>(bound_scores.size());

    Array iq_c = is_known_row_contiguous(iq) ? iq : mx::contiguous(iq);
    Array u_c = is_known_row_contiguous(u) ? u : mx::contiguous(u);
    Array oc_c = is_known_row_contiguous(old_counts) ? old_counts : mx::contiguous(old_counts);
    Array qp_c = is_known_row_contiguous(q_positions) ? q_positions : mx::contiguous(q_positions);

    static const auto partition_kernel = vf::metal_kernel(
        "vf_ernie55_indexer_exact_nax_partition",
        paged_inputs(
            "chunk", 7,
            {"global_hist", "iq", "u", "old_counts", "k_stats", "params", "chunk_lens"},
            kRadixMaxChunks),
        {"row_meta", "def_ids", "band_ids"},
        R"metal(
        const uint r = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint Q = uint(params[0]);
        const uint n_chunks = uint(params[1]);
        const uint c_stride = uint(params[2]);
        const uint TOPK = uint(params[3]);
        const uint total_cols = uint(params[4]);
        if (r >= Q) return;

        const uint vis = min(uint(max(old_counts[r], 0)), total_cols);
        const uint top = min(TOPK, vis);
        device uint* meta = row_meta + size_t(r) * 8ul;
        device uint* dst_def = def_ids + size_t(r) * 2048ul;
        device uint* dst_band = band_ids + size_t(r) * 2048ul;

        if (vis <= top) {
            if (tid == 0u) {
                meta[0] = 0u;
                meta[1] = vis;
                meta[2] = 0u;
                meta[3] = 0u;
                meta[4] = 0u;
                meta[5] = vis;
                meta[6] = top;
                meta[7] = 1u;
            }
            return;
        }

        const device ushort* cptrs[16] = {
            chunk0 + size_t(r) * size_t(max(chunk_lens[0], 8)),
            chunk1 + size_t(r) * size_t(max(chunk_lens[1], 8)),
            chunk2 + size_t(r) * size_t(max(chunk_lens[2], 8)),
            chunk3 + size_t(r) * size_t(max(chunk_lens[3], 8)),
            chunk4 + size_t(r) * size_t(max(chunk_lens[4], 8)),
            chunk5 + size_t(r) * size_t(max(chunk_lens[5], 8)),
            chunk6 + size_t(r) * size_t(max(chunk_lens[6], 8)),
            chunk7 + size_t(r) * size_t(max(chunk_lens[7], 8)),
            chunk8 + size_t(r) * size_t(max(chunk_lens[8], 8)),
            chunk9 + size_t(r) * size_t(max(chunk_lens[9], 8)),
            chunk10 + size_t(r) * size_t(max(chunk_lens[10], 8)),
            chunk11 + size_t(r) * size_t(max(chunk_lens[11], 8)),
            chunk12 + size_t(r) * size_t(max(chunk_lens[12], 8)),
            chunk13 + size_t(r) * size_t(max(chunk_lens[13], 8)),
            chunk14 + size_t(r) * size_t(max(chunk_lens[14], 8)),
            chunk15 + size_t(r) * size_t(max(chunk_lens[15], 8))
        };

        threadgroup atomic_uint ref_hist[512];
        threadgroup float sg_norms[8];
        threadgroup uint sg_lossy[8];
        threadgroup uint sg_totals[8];
        threadgroup uint tg_cutoff_bin;
        threadgroup uint tg_strict_tot;
        threadgroup uint tg_bucket_cnt;
        threadgroup uint tg_cut_bin;
        threadgroup uint tg_scalar;
        threadgroup atomic_uint def_cursor;
        threadgroup atomic_uint band_cursor;

        // Phase 0: compute Weyl error bound delta_q and guard q and u inputs.
        float my_norm = 0.0f;
        uint my_lossy = 0u;
        for (uint h = sg; h < uint(H_IDX); h += 8u) {
            const device bfloat* qp = iq + (size_t(r) * uint(H_IDX) + h) * 128ul + lane * 4u;
            const vec<bfloat, 4> bv = *(const device vec<bfloat, 4>*)qp;
            const float4 fv = float4(float(bv[0]), float(bv[1]), float(bv[2]), float(bv[3]));
            const uint lane_lossy = uint(
                ernie55_bf16_norm_unsafe(fv.x, bv[0]) ||
                ernie55_bf16_norm_unsafe(fv.y, bv[1]) ||
                ernie55_bf16_norm_unsafe(fv.z, bv[2]) ||
                ernie55_bf16_norm_unsafe(fv.w, bv[3]));
            const float q_part = ((fv.x * fv.x + fv.y * fv.y) + fv.z * fv.z) + fv.w * fv.w;
            const float q_l2_sq = simd_sum(q_part);
            uint h_lossy = simd_any(lane_lossy != 0u) ? 1u : 0u;
            if (lane == 0u) {
                const float wh = u[size_t(r) * uint(H_IDX) + h];
                if (ernie55_f32_norm_unsafe(wh) || !isfinite(q_l2_sq)) {
                    h_lossy = 1u;
                } else {
                    my_norm += fabs(wh) * sqrt(max(q_l2_sq, 0.0f));
                }
                my_lossy |= h_lossy;
            }
        }
        if (lane == 0u) {
            sg_norms[sg] = my_norm;
            sg_lossy[sg] = my_lossy;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float q_w_norm = 0.0f;
        uint lossy_q = 0u;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            q_w_norm += sg_norms[s];
            lossy_q |= sg_lossy[s];
        }
        const float k_max_l2_sq = as_type<float>(k_stats[0]);
        const uint lossy_k = k_stats[1];
        const float K_max = sqrt(max(k_max_l2_sq, 0.0f));
        const float max_score_bound = q_w_norm * K_max;
        const float delta_q = (1.0f / 16384.0f) * max_score_bound;
        bool force_fallback =
            (lossy_q != 0u) || (lossy_k != 0u) || !isfinite(k_max_l2_sq) ||
            !isfinite(max_score_bound) || (max_score_bound > 0x1.0p120f) || !isfinite(delta_q);
        const uint inputs_exact = force_fallback ? 0u : 1u;

        uint u16_lo = 0u;
        uint u16_hi = 0xFFFFu;
        if (!force_fallback) {
            if (tid == 0u) {
                tg_cutoff_bin = 2029u;
                tg_strict_tot = 0u;
                tg_bucket_cnt = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const device uint* row_hist = global_hist + size_t(r) * 2048ul;
            uint blk_sum = 0u;
            const uint b0 = tid * 8u;
            uint bin_c[8];
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint c = row_hist[b0 + i];
                bin_c[i] = c;
                blk_sum += c;
            }
            const uint sg_sum = simd_sum(blk_sum);
            const uint loc_exc = simd_prefix_exclusive_sum(blk_sum);
            if (lane == 0u) sg_totals[sg] = sg_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint running = loc_exc;
            for (uint s = 0u; s < sg; ++s) running += sg_totals[s];
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint c = bin_c[i];
                if (running < top && top <= running + c) {
                    tg_cutoff_bin = b0 + i;
                    tg_strict_tot = running;
                    tg_bucket_cnt = c;
                }
                running += c;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint bin_lo = 0u;
            uint bin_hi = 0u;
            ernie55_hi_bin_range(tg_cutoff_bin, bin_lo, bin_hi);
            const uint coarse_span = bin_hi - bin_lo;
            if (coarse_span > 0u && tg_bucket_cnt > 512u) {
                const uint b16_lo = bin_lo >> 16;
                const uint b16_hi = bin_hi >> 16;
                uint delta_prefix = 0u;
                const uint rem = top - tg_strict_tot;
                if (coarse_span <= 0x1FFFFu) {
                    uint c0 = 0u;
                    for (uint c = 0u; c < n_chunks; ++c) {
                        const uint c_base = c * c_stride;
                        if (c_base >= vis) break;
                        const uint c_lim = min(uint(chunk_lens[c]), vis - c_base);
                        const uint vec_end_c = c_lim & ~3u;
                        const device ushort* cp = cptrs[c];
                        for (uint pos = tid * 4u; pos < vec_end_c; pos += 1024u) {
                            const ushort4 v = ernie55_load_u16x4(cp + pos);
                            c0 += uint(uint(v.x) == b16_lo);
                            c0 += uint(uint(v.y) == b16_lo);
                            c0 += uint(uint(v.z) == b16_lo);
                            c0 += uint(uint(v.w) == b16_lo);
                        }
                        if (tid < (c_lim - vec_end_c)) {
                            c0 += uint(uint(cp[vec_end_c + tid]) == b16_lo);
                        }
                    }
                    const uint sg_s = simd_sum(c0);
                    if (lane == 0u) sg_totals[sg] = sg_s;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) {
                        uint tot0 = 0u;
                        for (uint s = 0u; s < 8u; ++s) tot0 += sg_totals[s];
                        tg_scalar = tot0;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (rem > tg_scalar) {
                        delta_prefix = 0x10000u;
                    }
                } else {
                    atomic_store_explicit(&ref_hist[tid], 0u, memory_order_relaxed);
                    atomic_store_explicit(&ref_hist[tid + 256u], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint c = 0u; c < n_chunks; ++c) {
                        const uint c_base = c * c_stride;
                        if (c_base >= vis) break;
                        const uint c_lim = min(uint(chunk_lens[c]), vis - c_base);
                        const uint vec_end_c = c_lim & ~3u;
                        const device ushort* cp = cptrs[c];
                        for (uint pos = tid * 4u; pos < vec_end_c; pos += 1024u) {
                            const ushort4 v = ernie55_load_u16x4(cp + pos);
                            const uint ks[4] = {uint(v.x), uint(v.y), uint(v.z), uint(v.w)};
                            #pragma unroll
                            for (uint i = 0u; i < 4u; ++i) {
                                if (ks[i] >= b16_lo && ks[i] <= b16_hi) {
                                    atomic_fetch_add_explicit(
                                        &ref_hist[(ks[i] - b16_lo) & 511u], 1u, memory_order_relaxed);
                                }
                            }
                        }
                        if (tid < (c_lim - vec_end_c)) {
                            const uint k16 = uint(cp[vec_end_c + tid]);
                            if (k16 >= b16_lo && k16 <= b16_hi) {
                                atomic_fetch_add_explicit(
                                    &ref_hist[(k16 - b16_lo) & 511u], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint c0 = atomic_load_explicit(&ref_hist[tid * 2u], memory_order_relaxed);
                    const uint c1 = atomic_load_explicit(&ref_hist[tid * 2u + 1u], memory_order_relaxed);
                    const uint ps = c0 + c1;
                    const uint sg_s = simd_sum(ps);
                    const uint le = simd_prefix_exclusive_sum(ps);
                    if (lane == 0u) sg_totals[sg] = sg_s;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint before = le;
                    for (uint s = 0u; s < sg; ++s) before += sg_totals[s];
                    if (before < rem && rem <= before + c0) {
                        tg_cut_bin = tid * 2u;
                    } else if (before + c0 < rem && rem <= before + ps) {
                        tg_cut_bin = tid * 2u + 1u;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    delta_prefix = tg_cut_bin << 16;
                }
                bin_lo = bin_lo + delta_prefix;
                bin_hi = min(bin_hi, bin_lo + 0xFFFFu);
            }

            const float s_hi = ernie55_desc_key_to_f32(bin_lo);
            const float s_lo = ernie55_desc_key_to_f32(bin_hi);
            if (!isfinite(s_lo) || !isfinite(s_hi)) {
                force_fallback = true;
            } else {
                const float margin = 2.001f * delta_q + 1e-37f;
                const float B_hi = s_hi + margin;
                const float B_lo = s_lo - margin;
                if (!isfinite(B_hi) || !isfinite(B_lo)) {
                    force_fallback = true;
                } else {
                    const uint K_lo = ernie55_f32_to_desc_key(B_hi);
                    const uint K_hi = ernie55_f32_to_desc_key(B_lo);
                    u16_lo = K_lo >> 16;
                    u16_hi = K_hi >> 16;
                }
            }
        }

        // Phase 1: single-pass uint16x4 scan partitioning into def_ids and band_ids.
        uint n_def = 0u;
        uint n_band = 0u;
        if (!force_fallback) {
            if (tid == 0u) {
                atomic_store_explicit(&def_cursor, 0u, memory_order_relaxed);
                atomic_store_explicit(&band_cursor, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint c = 0u; c < n_chunks; ++c) {
                const uint c_base = c * c_stride;
                if (c_base >= vis) break;
                const uint c_lim = min(uint(chunk_lens[c]), vis - c_base);
                const uint vec_end = c_lim & ~3u;
                const device ushort* cp = cptrs[c];
                for (uint base = sg * 128u; base < vec_end; base += 1024u) {
                    const uint pos = base + lane * 4u;
                    uint d_pos[4];
                    uint d_cnt = 0u;
                    uint b_pos[4];
                    uint b_cnt = 0u;
                    if (pos < vec_end) {
                        const ushort4 v = ernie55_load_u16x4(cp + pos);
                        const ushort vals[4] = {v.x, v.y, v.z, v.w};
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) {
                            const uint k16 = uint(vals[i]);
                            if (k16 < u16_lo) {
                                d_pos[d_cnt++] = c_base + pos + i;
                            } else if (k16 <= u16_hi) {
                                b_pos[b_cnt++] = c_base + pos + i;
                            }
                        }
                    }
                    const uint dw_cnt = simd_sum(d_cnt);
                    if (dw_cnt > 0u) {
                        const uint d_loc = simd_prefix_exclusive_sum(d_cnt);
                        uint d_base = 0u;
                        if (lane == 0u) {
                            d_base = atomic_fetch_add_explicit(&def_cursor, dw_cnt, memory_order_relaxed);
                        }
                        d_base = simd_broadcast_first(d_base);
                        for (uint i = 0u; i < d_cnt; ++i) {
                            const uint slot = d_base + d_loc + i;
                            if (slot < 2048u) dst_def[slot] = d_pos[i];
                        }
                    }
                    const uint bw_cnt = simd_sum(b_cnt);
                    if (bw_cnt > 0u) {
                        const uint b_loc = simd_prefix_exclusive_sum(b_cnt);
                        uint b_base = 0u;
                        if (lane == 0u) {
                            b_base = atomic_fetch_add_explicit(&band_cursor, bw_cnt, memory_order_relaxed);
                        }
                        b_base = simd_broadcast_first(b_base);
                        for (uint i = 0u; i < b_cnt; ++i) {
                            const uint slot = b_base + b_loc + i;
                            if (slot < 2048u) dst_band[slot] = b_pos[i];
                        }
                    }
                }
                if (tid < (c_lim - vec_end)) {
                    const uint p = c_base + vec_end + tid;
                    const uint k16 = uint(cp[vec_end + tid]);
                    if (k16 < u16_lo) {
                        const uint slot = atomic_fetch_add_explicit(&def_cursor, 1u, memory_order_relaxed);
                        if (slot < 2048u) dst_def[slot] = p;
                    } else if (k16 <= u16_hi) {
                        const uint slot = atomic_fetch_add_explicit(&band_cursor, 1u, memory_order_relaxed);
                        if (slot < 2048u) dst_band[slot] = p;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            n_def = atomic_load_explicit(&def_cursor, memory_order_relaxed);
            n_band = atomic_load_explicit(&band_cursor, memory_order_relaxed);
            if (n_def > top || n_band > 2048u || (n_def + n_band) < top) {
                force_fallback = true;
            }
        }

        if (tid == 0u) {
            meta[0] = force_fallback ? 1u : 0u;
            meta[1] = n_def;
            meta[2] = n_band;
            meta[3] = u16_lo;
            meta[4] = u16_hi;
            meta[5] = vis;
            meta[6] = top;
            meta[7] = inputs_exact;
        }
        )metal",
        exact_nax_metal_header(),
        false);

    const std::array<int32_t, 5> part_pvals{qn, n_score_chunks, eff_stride, topk, total_cols};
    auto part_args = bind_pages(
        {global_hist, iq_c, u_c, oc_c, k_stats,
         make_i32_arr(part_pvals.data(), {5}), make_i32_arr(c_lens.data(), {kRadixMaxChunks})},
        bound_scores, kRadixMaxChunks);
    auto part_outs = partition_kernel(
        part_args,
        {{qn, 8}, {qn, 2048}, {qn, 2048}},
        {mx::uint32, mx::uint32, mx::uint32},
        {qn * 256, 1, 1},
        {256, 1, 1},
        {{"H_IDX", h_idx}},
        std::nullopt,
        false,
        {});
    Array row_meta = std::move(part_outs[0]);
    Array def_ids = std::move(part_outs[1]);
    Array cur_band_ids = std::move(part_outs[2]);
    Array cur_band_keys = cur_band_ids;

    static const auto rescore_chunk_kernel = vf::metal_kernel(
        "vf_ernie55_indexer_exact_nax_rescore_chunk",
        paged_inputs(
            "page", 7,
            {"iq", "u", "old_counts", "row_meta", "in_band_ids", "in_band_keys", "params"},
            kIndexerMaxPages),
        {"out_band_ids", "out_band_keys"},
        R"metal(
        const uint r = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint Q = uint(params[0]);
        const uint chunk_base = uint(params[1]);
        const uint batch_rows = uint(params[2]);
        const int page_rows = params[3];
        const uint chunk_idx = uint(params[4]);
        if (r >= Q) return;

        const device uint* meta = row_meta + size_t(r) * 8ul;
        const uint force_fb = meta[0];
        const uint n_def = meta[1];
        const uint n_band = meta[2];
        const uint vis = meta[5];
        const uint top = meta[6];
        const device uint* src_ids = in_band_ids + size_t(r) * 2048ul;
        const device uint* src_keys = in_band_keys + size_t(r) * 2048ul;
        device uint* dst_ids = out_band_ids + size_t(r) * 2048ul;
        device uint* dst_keys = out_band_keys + size_t(r) * 2048ul;

        if (vis <= top) return;

        const device bfloat* pp[16] = {
            page0, page1, page2, page3, page4, page5, page6, page7,
            page8, page9, page10, page11, page12, page13, page14, page15
        };

        threadgroup bfloat q_sram[H_IDX * 128];
        threadgroup float u_sram[H_IDX];
        threadgroup float sg_hw[8][8][8];
        threadgroup atomic_uint fb_hist[2048];
        threadgroup uint sg_totals[8];
        threadgroup uint tg_cutoff;
        threadgroup uint tg_rem;
        threadgroup uint tg_done;
        threadgroup uint wave_keys[64];
        static_assert(
            sizeof(q_sram) + sizeof(u_sram) + sizeof(sg_hw) + sizeof(fb_hist) +
            sizeof(sg_totals) + sizeof(wave_keys) + 64u <= 32u * 1024u,
            "NAX rescore chunk exceeds 32 KiB threadgroup memory");

        if (force_fb == 0u) {
            const uint need = top - n_def;
            if (need == 0u || n_band == 0u) return;
            for (uint i = tid; i < n_band; i += 256u) {
                dst_ids[i] = src_ids[i];
                dst_keys[i] = (chunk_idx == 0u) ? 0xFFFFFFFFu : src_keys[i];
            }
            if (chunk_base >= vis) return;

            // Stage query row into TG SRAM.
            for (uint h = sg; h < uint(H_IDX); h += 8u) {
                const device bfloat* qp = iq + (size_t(r) * uint(H_IDX) + h) * 128ul + lane * 4u;
                *(threadgroup vec<bfloat, 4>*)(&q_sram[h * 128u + lane * 4u]) =
                    *(const device vec<bfloat, 4>*)qp;
                if (lane == 0u) {
                    u_sram[h] = u[size_t(r) * uint(H_IDX) + h];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint chunk_end = min(vis, chunk_base + batch_rows);
            for (uint b_base = sg * 8u; b_base < n_band; b_base += 64u) {
                uint local_p[8];
                uint band_slot[8];
                uint n_valid = 0u;
                for (uint i = 0u; i < 8u && (b_base + i) < n_band; ++i) {
                    const uint p = src_ids[b_base + i];
                    if (p >= chunk_base && p < chunk_end) {
                        local_p[n_valid] = p - chunk_base;
                        band_slot[n_valid] = b_base + i;
                        ++n_valid;
                    }
                }
                if (n_valid > 0u) {
                    const uint key = ernie55_exact_score_8keys_sg<H_IDX>(
                        q_sram, u_sram, pp, page_rows, local_p, n_valid, lane, sg_hw[sg]);
                    if (lane < n_valid) {
                        dst_keys[band_slot[lane]] = key;
                    }
                }
            }
            return;
        }

        // Exact streaming per-chunk fallback when inputs are lossy or band overflows.
        const uint prev_n = min(top, chunk_base);
        const uint chunk_vis = (vis > chunk_base) ? min(batch_rows, vis - chunk_base) : 0u;
        if (chunk_vis == 0u) {
            for (uint i = tid; i < prev_n; i += 256u) {
                dst_ids[i] = src_ids[i];
                dst_keys[i] = src_keys[i];
            }
            return;
        }

        for (uint h = sg; h < uint(H_IDX); h += 8u) {
            const device bfloat* qp = iq + (size_t(r) * uint(H_IDX) + h) * 128ul + lane * 4u;
            *(threadgroup vec<bfloat, 4>*)(&q_sram[h * 128u + lane * 4u]) =
                *(const device vec<bfloat, 4>*)qp;
            if (lane == 0u) {
                u_sram[h] = u[size_t(r) * uint(H_IDX) + h];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint avail = prev_n + chunk_vis;
        const uint target = min(top, avail);
        if (avail == target) {
            for (uint i = tid; i < prev_n; i += 256u) {
                dst_ids[i] = src_ids[i];
                dst_keys[i] = src_keys[i];
            }
            for (uint c_base = 0u; c_base < chunk_vis; c_base += 64u) {
                const uint sg_p0 = c_base + sg * 8u;
                uint local_p[8];
                uint n_valid = 0u;
                for (uint i = 0u; i < 8u && (sg_p0 + i) < chunk_vis; ++i) {
                    local_p[n_valid++] = sg_p0 + i;
                }
                if (n_valid > 0u) {
                    const uint key = ernie55_exact_score_8keys_sg<H_IDX>(
                        q_sram, u_sram, pp, page_rows, local_p, n_valid, lane, sg_hw[sg]);
                    if (lane < n_valid) {
                        dst_ids[prev_n + sg_p0 + lane] = chunk_base + sg_p0 + lane;
                        dst_keys[prev_n + sg_p0 + lane] = key;
                    }
                }
            }
            return;
        }

        // 3-pass (11, 11, 10 bits) radix selection over prev union chunk_c.
        const uint shs[3] = {21u, 10u, 0u};
        const uint mks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
        const uint nbs[3] = {2048u, 2048u, 1024u};
        const uint pms[3] = {0u, 0xFFE00000u, 0xFFFFFC00u};
        uint prefix = 0u;
        uint need = target;
        uint done = 0u;
        for (int pass = 0; pass < 3; ++pass) {
            const uint nb = nbs[pass];
            const uint sh = shs[pass];
            const uint mk = mks[pass];
            const uint pm = pms[pass];
            for (uint b = tid; b < nb; b += 256u) {
                atomic_store_explicit(&fb_hist[b], 0u, memory_order_relaxed);
            }
            if (tid == 0u) tg_done = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint i = tid; i < prev_n; i += 256u) {
                const uint k = src_keys[i];
                if (pass == 0 || (k & pm) == prefix) {
                    atomic_fetch_add_explicit(&fb_hist[(k >> sh) & mk], 1u, memory_order_relaxed);
                }
            }
            for (uint c_base = 0u; c_base < chunk_vis; c_base += 64u) {
                const uint sg_p0 = c_base + sg * 8u;
                uint local_p[8];
                uint n_valid = 0u;
                for (uint i = 0u; i < 8u && (sg_p0 + i) < chunk_vis; ++i) {
                    local_p[n_valid++] = sg_p0 + i;
                }
                if (n_valid > 0u) {
                    const uint k = ernie55_exact_score_8keys_sg<H_IDX>(
                        q_sram, u_sram, pp, page_rows, local_p, n_valid, lane, sg_hw[sg]);
                    if (lane < n_valid && (pass == 0 || (k & pm) == prefix)) {
                        atomic_fetch_add_explicit(&fb_hist[(k >> sh) & mk], 1u, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint step = nb / 256u;
            const uint b0 = tid * step;
            uint blk_sum = 0u;
            uint bc[8];
            for (uint j = 0u; j < step; ++j) {
                const uint c = atomic_load_explicit(&fb_hist[b0 + j], memory_order_relaxed);
                bc[j] = c;
                blk_sum += c;
            }
            const uint sg_s = simd_sum(blk_sum);
            const uint loc_e = simd_prefix_exclusive_sum(blk_sum);
            if (lane == 0u) sg_totals[sg] = sg_s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint run = loc_e;
            for (uint s = 0u; s < sg; ++s) run += sg_totals[s];
            for (uint j = 0u; j < step; ++j) {
                const uint c = bc[j];
                if (run < need && need <= run + c) {
                    const uint rem = need - run;
                    if (pass < 2 && rem == c && b0 + j + 1u < nb) {
                        tg_cutoff = prefix | ((b0 + j + 1u) << sh);
                        tg_rem = 0u;
                        tg_done = 1u;
                    } else {
                        tg_cutoff = prefix | ((b0 + j) << sh);
                        tg_rem = rem;
                    }
                }
                run += c;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix = tg_cutoff;
            need = tg_rem;
            done = tg_done;
            if (done != 0u) break;
        }

        // Emit winners in ascending position order: prev first, then chunk_c.
        uint out_cursor = 0u;
        uint eq_seen = 0u;
        for (uint base = 0u; base < prev_n && out_cursor < target; base += 256u) {
            const uint idx = base + tid;
            const bool valid = idx < prev_n;
            const uint k = valid ? src_keys[idx] : 0xFFFFFFFFu;
            const uint p = valid ? src_ids[idx] : 0u;
            const uint is_eq = uint(valid && done == 0u && k == prefix);
            const uint eq_sg = simd_sum(is_eq);
            const uint eq_loc = simd_prefix_exclusive_sum(is_eq);
            if (lane == 0u) sg_totals[sg] = eq_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint eq_rank = eq_seen + eq_loc;
            uint ch_eq = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                if (s < sg) eq_rank += sg_totals[s];
                ch_eq += sg_totals[s];
            }
            const uint is_win = uint(valid && (k < prefix || (is_eq != 0u && eq_rank < need)));
            const uint w_sg = simd_sum(is_win);
            const uint w_loc = simd_prefix_exclusive_sum(is_win);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) sg_totals[sg] = w_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint w_rank = out_cursor + w_loc;
            uint ch_w = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                if (s < sg) w_rank += sg_totals[s];
                ch_w += sg_totals[s];
            }
            if (is_win != 0u && w_rank < target) {
                dst_ids[w_rank] = p;
                dst_keys[w_rank] = k;
            }
            eq_seen += ch_eq;
            out_cursor += ch_w;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint c_base = 0u; c_base < chunk_vis && out_cursor < target; c_base += 64u) {
            const uint chunk_n = min(64u, chunk_vis - c_base);
            const uint sg_p0 = c_base + sg * 8u;
            uint local_p[8];
            uint n_valid = 0u;
            for (uint i = 0u; i < 8u && (sg_p0 + i) < chunk_vis; ++i) {
                local_p[n_valid++] = sg_p0 + i;
            }
            if (n_valid > 0u) {
                const uint k = ernie55_exact_score_8keys_sg<H_IDX>(
                    q_sram, u_sram, pp, page_rows, local_p, n_valid, lane, sg_hw[sg]);
                if (lane < n_valid) {
                    wave_keys[sg * 8u + lane] = k;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const bool valid = tid < chunk_n;
            const uint k = valid ? wave_keys[tid] : 0xFFFFFFFFu;
            const uint is_eq = uint(valid && done == 0u && k == prefix);
            const uint eq_sg = simd_sum(is_eq);
            const uint eq_loc = simd_prefix_exclusive_sum(is_eq);
            if (lane == 0u && sg < 2u) sg_totals[sg] = eq_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint eq_rank = eq_seen + eq_loc + ((sg == 1u) ? sg_totals[0] : 0u);
            const uint ch_eq = sg_totals[0] + sg_totals[1];
            const uint is_win = uint(valid && (k < prefix || (is_eq != 0u && eq_rank < need)));
            const uint w_sg = simd_sum(is_win);
            const uint w_loc = simd_prefix_exclusive_sum(is_win);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u && sg < 2u) sg_totals[sg] = w_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint w_rank = out_cursor + w_loc + ((sg == 1u) ? sg_totals[0] : 0u);
            const uint ch_w = sg_totals[0] + sg_totals[1];
            if (is_win != 0u && w_rank < target) {
                dst_ids[w_rank] = chunk_base + c_base + tid;
                dst_keys[w_rank] = k;
            }
            eq_seen += ch_eq;
            out_cursor += ch_w;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        )metal",
        exact_nax_metal_header(),
        false);

    for (size_t c = 0; c < chunk_pages_list.size(); ++c) {
        const auto& pages = chunk_pages_list[c];
        bool all_aligned = true;
        for (const Array& p : pages) {
            if (!is_bf16_vec4_aligned_2d(p, d_idx)) {
                all_aligned = false;
                break;
            }
        }
        std::vector<Array> safe_pages;
        const std::vector<Array>* bound_pages = &pages;
        if (!all_aligned) {
            safe_pages.reserve(pages.size());
            for (const Array& p : pages) {
                safe_pages.push_back(materialize_bf16_vec4_aligned_2d(p, d_idx));
            }
            bound_pages = &safe_pages;
        }
        const std::array<int32_t, 5> r_pvals{
            qn, chunk_bases_list[c], chunk_rows_list[c], page_rows, static_cast<int32_t>(c)};
        auto r_args = bind_pages(
            {iq_c, u_c, oc_c, row_meta, cur_band_ids, cur_band_keys, make_i32_arr(r_pvals.data(), {5})},
            *bound_pages, kIndexerMaxPages);
        auto r_outs = rescore_chunk_kernel(
            r_args,
            {{qn, 2048}, {qn, 2048}},
            {mx::uint32, mx::uint32},
            {qn * 256, 1, 1},
            {256, 1, 1},
            {{"H_IDX", h_idx}},
            std::nullopt,
            false,
            {});
        cur_band_ids = std::move(r_outs[0]);
        cur_band_keys = std::move(r_outs[1]);
    }

    static const auto finish_kernel = vf::metal_kernel(
        "vf_ernie55_indexer_exact_nax_finish",
        {"old_counts", "q_pos", "row_meta", "def_ids", "band_ids", "band_keys", "params"},
        {"out"},
        R"metal(
        const uint r = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint Q = uint(params[0]);
        const uint TOPK = uint(params[1]);
        const uint topk_w = uint(params[2]);
        const uint near_w = uint(params[3]);
        const uint total_cols = uint(params[4]);
        if (r >= Q) return;

        const uint vis = min(uint(max(old_counts[r], 0)), total_cols);
        const uint top = min(TOPK, vis);
        device int* out_row = out + size_t(r) * size_t(topk_w + near_w);

        for (uint k = top + tid; k < topk_w; k += 256u) out_row[k] = -1;
        const int near_cnt = q_pos[r] + 1 - int(vis);
        for (uint k = tid; k < near_w; k += 256u) {
            out_row[topk_w + k] = (int(k) < near_cnt) ? (int(vis) + int(k)) : -1;
        }
        if (top == 0u) return;

        if (vis == top) {
            for (uint i = tid; i < top; i += 256u) out_row[i] = int(i);
            return;
        }

        const device uint* meta = row_meta + size_t(r) * 8ul;
        const uint force_fb = meta[0];
        const uint n_def = meta[1];
        const uint n_band = meta[2];
        const device uint* src_def = def_ids + size_t(r) * 2048ul;
        const device uint* src_band = band_ids + size_t(r) * 2048ul;
        const device uint* src_keys = band_keys + size_t(r) * 2048ul;

        if (force_fb != 0u) {
            for (uint i = tid; i < top; i += 256u) {
                out_row[i] = int(src_band[i]);
            }
            return;
        }

        threadgroup atomic_uint smem[6656];
        threadgroup uint sg_totals[8];
        threadgroup uint tg_cut_bin;
        threadgroup uint tg_cut_rem;
        threadgroup uint tg_cut_cnt;
        static_assert(
            sizeof(smem) + sizeof(sg_totals) + 32u <= 32u * 1024u,
            "NAX finish exceeds 32 KiB threadgroup memory");

        for (uint i = tid; i < n_def; i += 256u) {
            atomic_store_explicit(&smem[i], src_def[i], memory_order_relaxed);
        }

        const uint need = top - n_def;
        if (need > 0u) {
            for (uint i = tid; i < n_band; i += 256u) {
                atomic_store_explicit(&smem[2048u + i], src_band[i], memory_order_relaxed);
                atomic_store_explicit(&smem[4096u + i], src_keys[i], memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 4-pass 256-bin SRAM radix selection over exact 32-bit keys.
            constexpr uint kHistOff = 6144u;
            uint key_prefix = 0u;
            uint rem = need;
            uint eq_cnt = 0u;
            for (int pass = 0; pass < 4; ++pass) {
                const uint sh = uint((3 - pass) * 8);
                const uint mask = (pass == 0) ? 0u : (~0u << (sh + 8u));
                atomic_store_explicit(&smem[kHistOff + tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = tid; idx < n_band; idx += 256u) {
                    const uint k = atomic_load_explicit(&smem[4096u + idx], memory_order_relaxed);
                    if ((k & mask) == key_prefix) {
                        atomic_fetch_add_explicit(
                            &smem[kHistOff + ((k >> sh) & 255u)], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint c_bin = atomic_load_explicit(&smem[kHistOff + tid], memory_order_relaxed);
                const uint sg_s = simd_sum(c_bin);
                const uint le = simd_prefix_exclusive_sum(c_bin);
                if (lane == 0u) sg_totals[sg] = sg_s;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint before = le;
                for (uint s = 0u; s < sg; ++s) before += sg_totals[s];
                if (before < rem && rem <= before + c_bin) {
                    tg_cut_bin = tid;
                    tg_cut_rem = rem - before;
                    tg_cut_cnt = c_bin;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                key_prefix |= (tg_cut_bin << sh);
                rem = tg_cut_rem;
                eq_cnt = tg_cut_cnt;
            }

            const uint cutoff_key = key_prefix;
            const uint take_eq = rem;
            uint max_tie_pos = 0x7FFFFFFFu;
            if (take_eq < eq_cnt) {
                uint pos_prefix = 0u;
                uint pos_rem = take_eq;
                const int start_shift = (vis <= (1u << 18)) ? 9 : ((vis <= (1u << 27)) ? 18 : 27);
                for (int sh = start_shift; sh >= 0; sh -= 9) {
                    const uint pmask = (sh == start_shift) ? 0u : (~0u << uint(sh + 9));
                    atomic_store_explicit(&smem[kHistOff + tid], 0u, memory_order_relaxed);
                    atomic_store_explicit(&smem[kHistOff + tid + 256u], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint idx = tid; idx < n_band; idx += 256u) {
                        if (atomic_load_explicit(&smem[4096u + idx], memory_order_relaxed) == cutoff_key) {
                            const uint p = atomic_load_explicit(&smem[2048u + idx], memory_order_relaxed);
                            if ((p & pmask) == pos_prefix) {
                                atomic_fetch_add_explicit(
                                    &smem[kHistOff + ((p >> uint(sh)) & 511u)], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint c0 = atomic_load_explicit(&smem[kHistOff + tid * 2u], memory_order_relaxed);
                    const uint c1 = atomic_load_explicit(&smem[kHistOff + tid * 2u + 1u], memory_order_relaxed);
                    const uint ps = c0 + c1;
                    const uint sg_s = simd_sum(ps);
                    const uint le = simd_prefix_exclusive_sum(ps);
                    if (lane == 0u) sg_totals[sg] = sg_s;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint before = le;
                    for (uint s = 0u; s < sg; ++s) before += sg_totals[s];
                    if (before < pos_rem && pos_rem <= before + c0) {
                        tg_cut_bin = tid * 2u;
                        tg_cut_rem = pos_rem - before;
                    } else if (before + c0 < pos_rem && pos_rem <= before + ps) {
                        tg_cut_bin = tid * 2u + 1u;
                        tg_cut_rem = pos_rem - (before + c0);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    pos_prefix |= (tg_cut_bin << uint(sh));
                    pos_rem = tg_cut_rem;
                }
                max_tie_pos = pos_prefix;
            }

            uint my_wins[8];
            uint my_cnt = 0u;
            for (uint idx = tid; idx < n_band; idx += 256u) {
                const uint k = atomic_load_explicit(&smem[4096u + idx], memory_order_relaxed);
                const uint p = atomic_load_explicit(&smem[2048u + idx], memory_order_relaxed);
                if (k < cutoff_key || (k == cutoff_key && p <= max_tie_pos)) {
                    my_wins[my_cnt++] = p;
                }
            }
            const uint w_sg = simd_sum(my_cnt);
            const uint w_loc = simd_prefix_exclusive_sum(my_cnt);
            if (lane == 0u) sg_totals[sg] = w_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint w_base = n_def + w_loc;
            for (uint s = 0u; s < sg; ++s) w_base += sg_totals[s];
            for (uint i = 0u; i < my_cnt; ++i) {
                atomic_store_explicit(&smem[w_base + i], my_wins[i], memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sort_n = 1u;
        while (sort_n < top) sort_n <<= 1;
        for (uint i = top + tid; i < sort_n; i += 256u) {
            atomic_store_explicit(&smem[i], 0xFFFFFFFFu, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sort_n > 1u) {
            ernie55_bitonic_sort_atomic(smem, sort_n, tid, 256u);
        }
        for (uint i = tid; i < top; i += 256u) {
            out_row[i] = int(atomic_load_explicit(&smem[i], memory_order_relaxed));
        }
        )metal",
        exact_nax_metal_header(),
        false);

    const std::array<int32_t, 5> fin_pvals{qn, topk, topk_w, near_w, total_cols};
    ++indexer_exact_nax_dispatches;
    return finish_kernel(
        {oc_c, qp_c, row_meta, def_ids, cur_band_ids, cur_band_keys, make_i32_arr(fin_pvals.data(), {5})},
        {{qn, topk_w + near_w}},
        {mx::int32},
        {qn * 256, 1, 1},
        {256, 1, 1},
        {},
        std::nullopt,
        false,
        {})[0];
}

}  // namespace vf::ernie55::indexer_detail
