#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <string_view>

#include "metal_kernel.hpp"
#include "row_contiguous.hpp"
#include "stream_sync.hpp"

namespace vf::ernie55 {

namespace mx = mlx::core;
using Array = mx::array;
namespace prefill_detail {

inline constexpr int kPageBindings = 15;
inline constexpr int kWidePageBindings = 22;
inline thread_local uint64_t prefill_pipe_submissions = 0;
inline thread_local uint64_t prefill_hg2_dispatches = 0;
inline constexpr auto kHeader = R"metal(
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;
)metal";

inline constexpr auto kGeometry = R"metal(
    constexpr int D = 512;
    constexpr int KD = MLA ? 576 : D;
    constexpr int BK = 32;
    const int t = int(threadgroup_position_in_grid.x);
    const int lane = int(thread_index_in_simdgroup);
    const int group = int(simdgroup_index_in_threadgroup);
    const int heads = dims[0];
    const int pos = dims[1] + t;
    const int page_rows = dims[2];
    const int first = dims[3];
    const int end = dims[4];
    const int width = dims[5];
    const int ratio = dims[6];
    const int window = dims[7];
    const int base = dims[8];
    const int ring = dims[9];
    const float scale = as_type<float>(dims[10]);
    const int page_end = min(end, MLA ? pos + 1 : (pos + 1) / ratio);
    const int count = width > 0 ? width : max(0, page_end - first);
    const int swa_start = max(0, pos - window + 1);
    const int swa_count = !MLA && LAST ? pos - swa_start + 1 : 0;
    const int page_tiles = (count + BK - 1) / BK;
    const device bfloat* pages[] = {
        p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14
    };

    auto row = [&](int tile, int col) -> const device bfloat* {
        if (tile >= page_tiles) {
            const int i = swa_start + (tile - page_tiles) * BK + col;
            if (i > pos) return nullptr;
            const int slot = ring ? i % ring : i - base;
            return swa + size_t(slot) * D;
        }
        const int k = tile * BK + col;
        if (k >= count) return nullptr;
        const int id = width > 0 ? selected[size_t(t) * width + k] : first + k;
        if (id < first || id >= page_end) return nullptr;
        const int local = id - first;
        return pages[local / page_rows] + size_t(local % page_rows) * KD;
    };
    auto state_index = [&](int h) { return (size_t(t) * heads + h) * (D + 2); };
)metal";

inline constexpr auto kNax = R"metal(
#if __METAL_VERSION__ >= 400
    using namespace mpp::tensor_ops;
    using Extents = dextents<int, 2>;
    using Strides = metal::array<int, 2>;
    using Dev = tensor<device bfloat, Extents, tensor_inline>;
    using Shared = tensor<threadgroup bfloat, Extents, tensor_inline>;
    constexpr int H = 16;
    constexpr int BD = 32;
    constexpr int slice = D / 4;
    constexpr auto sum = matmul2d_descriptor::mode::multiply_accumulate;
    matmul2d<matmul2d_descriptor(H, BK, BD, false, true, true, sum), execution_simdgroup> qk;
    matmul2d<matmul2d_descriptor(H, BD, BK, false, false, true, sum), execution_simdgroup> pv;
    const int hg = HG > 1 ? (group >> 2) : 0;
    const int sg_col = HG > 1 ? (group & 3) : group;
    const int head = (int(threadgroup_position_in_grid.y) * HG + hg) * H;
    const int nhead = clamp(heads - head, 0, H);

    threadgroup ulong rows[BK];
    constexpr int KV_BUFS = HG > 1 ? 2 : 1;
    alignas(16) threadgroup bfloat kv_slice[KV_BUFS][4][BK][BD];
    threadgroup float partial[HG][3][H][BK];
    threadgroup bfloat probabilities[HG][H][BK];
    threadgroup float row_factor[HG][H];
    threadgroup int tg_tile;
    threadgroup uint tg_direct;
    static_assert(sizeof(rows) + sizeof(kv_slice) + sizeof(partial) +
                  sizeof(probabilities) + sizeof(row_factor) +
                  sizeof(tg_tile) + sizeof(tg_direct) <= 32 * 1024);

    auto scores = qk.template get_destination_cooperative_tensor<Dev, Dev, float>();
    auto accum = pv.template get_destination_cooperative_tensor<Shared, Dev, float>();
    using Out = decltype(accum);
    Out o0, o1, o2, o3;
    auto outputs = [&](auto f) {
        f(o0, sg_col * slice);
        f(o1, sg_col * slice + BD);
        f(o2, sg_col * slice + 2 * BD);
        f(o3, sg_col * slice + 3 * BD);
    };
    outputs([&](thread Out& o, int d) {
        #pragma unroll
        for (int e = 0; e < o.get_capacity(); ++e) {
            const auto xy = o.get_multidimensional_index(e);
            o[e] = FIRST || xy[1] >= nhead ? 0.0f : state[state_index(head + xy[1]) + d + xy[0]];
        }
    });

    const int r = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    float2 m(-INFINITY), l(0.0f);
    if (sg_col == 0 && nhead > 0) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int h = head + r + i * 8;
            if (h >= heads) continue;
            m[i] = FIRST ? sink[h] : state[state_index(h) + D];
            l[i] = FIRST ? float(isfinite(m[i])) : state[state_index(h) + D + 1];
        }
    }

    const int total_tiles = page_tiles + (swa_count + BK - 1) / BK;
    int tile = 0;
    for (;;) {
        bool direct = false;
        const device bfloat* rp = nullptr;
        if (FAST) {
            if (group == 0) {
                int cur = tile;
                bool is_direct = false;
                while (cur < total_tiles) {
                    const auto rp0 = row(cur, lane);
                    if (simd_any(rp0 != nullptr)) {
                        rows[lane] = reinterpret_cast<ulong>(rp0);
                        const int slot = cur * BK + lane;
                        const int swa_idx = swa_start + (cur - page_tiles) * BK;
                        const int first_id = cur < page_tiles && width
                            ? selected[size_t(t) * width + cur * BK]
                            : first + cur * BK;
                        const bool same_page = first_id >= first && (first_id - first) % page_rows <= page_rows - BK;
                        const bool adjacent = cur < page_tiles
                            ? same_page && (!width || (slot < width && selected[size_t(t) * width + slot] == first_id + lane))
                            : !ring || swa_idx % ring <= ring - BK;
                        is_direct = simd_all(rp0 && adjacent);
                        break;
                    }
                    ++cur;
                }
                if (lane == 0) {
                    tg_tile = cur < total_tiles ? cur : -1;
                    tg_direct = is_direct ? 1u : 0u;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int cur_tile = tg_tile;
            if (cur_tile < 0) break;
            tile = cur_tile + 1;
            direct = tg_direct != 0u;
            rp = reinterpret_cast<const device bfloat*>(rows[lane]);
        } else {
            if (tile >= total_tiles) break;
            if (group == 0) rows[lane] = reinterpret_cast<ulong>(row(tile, lane));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            rp = reinterpret_cast<const device bfloat*>(rows[lane]);
            if (!simd_any(rp != nullptr)) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                ++tile;
                continue;
            }
            const int slot = tile * BK + lane;
            const int swa_idx = swa_start + (tile - page_tiles) * BK;
            const int first_id = tile < page_tiles && width
                ? selected[size_t(t) * width + tile * BK]
                : first + tile * BK;
            const bool same_page = first_id >= first && (first_id - first) % page_rows <= page_rows - BK;
            const bool adjacent = tile < page_tiles
                ? same_page && (!width || (slot < width && selected[size_t(t) * width + slot] == first_id + lane))
                : !ring || swa_idx % ring <= ring - BK;
            direct = simd_all(rp && adjacent);
            ++tile;
        }
        const auto kv = reinterpret_cast<const device bfloat*>(rows[0]);

        #pragma unroll
        for (int e = 0; e < scores.get_capacity(); ++e) scores[e] = 0.0f;
        auto dot = [&](int col, bool active_sg, int buf_idx, bool need_sg_pre_barrier) {
            if (direct) {
                if (active_sg && nhead > 0) {
                    const int stride = col < D ? D : 64;
                    const auto qp = (col < D ? q + col : rope + col - D) + (size_t(t) * heads + head) * stride;
                    Dev q_view((device bfloat*)qp, Extents(BD, nhead), Strides{1, stride});
                    Dev k_view((device bfloat*)kv + col, Extents(BD, BK), Strides{1, KD});
                    qk.run(q_view, k_view, scores);
                }
            } else {
                const int b = HG > 1 ? buf_idx : 0;
                if (HG == 1 && active_sg && need_sg_pre_barrier) simdgroup_barrier(mem_flags::mem_threadgroup);
                if (active_sg) {
                    auto dst = reinterpret_cast<threadgroup uint4*>(&kv_slice[b][sg_col][lane][0]);
                    if (HG > 1) {
                        const int j0 = hg * 2;
                        #pragma unroll
                        for (int j = 0; j < 2; ++j)
                            dst[j0 + j] = rp ? *reinterpret_cast<const device uint4*>(rp + col + (j0 + j) * 8) : uint4(0);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < BD / 8; ++j)
                            dst[j] = rp ? *reinterpret_cast<const device uint4*>(rp + col + j * 8) : uint4(0);
                    }
                }
                if (HG > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
                else if (active_sg) simdgroup_barrier(mem_flags::mem_threadgroup);
                if (active_sg && nhead > 0) {
                    const int stride = col < D ? D : 64;
                    const auto qp = (col < D ? q + col : rope + col - D) + (size_t(t) * heads + head) * stride;
                    Dev q_view((device bfloat*)qp, Extents(BD, nhead), Strides{1, stride});
                    Shared k_view(&kv_slice[b][sg_col][0][0], Extents(BD, BK), Strides{1, BD});
                    qk.run(q_view, k_view, scores);
                }
            }
        };
        #pragma unroll
        for (int s = 0; s < 4; ++s) dot(sg_col * slice + s * BD, true, s & 1, s > 0);
        if (MLA) dot(D + sg_col * BD, sg_col < 2, 0, true);
        if (sg_col != 0 && nhead > 0)
            #pragma unroll
            for (int e = 0; e < scores.get_capacity(); ++e) {
                const auto xy = scores.get_multidimensional_index(e);
                partial[hg][sg_col - 1][xy[1]][xy[0]] = scores[e];
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_col == 0 && nhead > 0) {
            float2 next = m;
            #pragma unroll
            for (int e = 0; e < scores.get_capacity(); ++e) {
                const auto xy = scores.get_multidimensional_index(e);
                const int h = xy[1], k = xy[0];
                const float s = scores[e] + partial[hg][0][h][k] + partial[hg][1][h][k] + partial[hg][2][h][k];
                scores[e] = rows[k] && h < nhead ? s * scale : -INFINITY;
                next[h / 8] = max(next[h / 8], scores[e]);
            }
            next = max(next, simd_shuffle_xor(next, 1));
            next = max(next, simd_shuffle_xor(next, 8));
            float2 keep, weights(0);
            for (int i = 0; i < 2; ++i) {
                keep[i] = isfinite(next[i]) ? fast::exp(m[i] - next[i]) : 1.0f;
                if ((lane & 9) == 0) row_factor[hg][r + i * 8] = keep[i];
            }
            m = next;
            #pragma unroll
            for (int e = 0; e < scores.get_capacity(); ++e) {
                const auto xy = scores.get_multidimensional_index(e);
                const int i = xy[1] / 8;
                const float w = isfinite(m[i]) ? fast::exp(scores[e] - m[i]) : 0.0f;
                weights[i] += w;
                probabilities[hg][xy[1]][xy[0]] = bfloat(w);
            }
            weights += simd_shuffle_xor(weights, 1);
            l = l * keep + weights + simd_shuffle_xor(weights, 8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Shared p_view(&probabilities[hg][0][0], Extents(BK, H), Strides{1, BK});
        const bool scale_o = nhead > 0 && (!FAST || !simd_all(row_factor[hg][lane & 15] == 1.0f));
        auto pv_slice = [&](thread Out& o, int d, int buf_idx, bool need_sg_pre_barrier) {
            if (scale_o) {
                #pragma unroll
                for (int e = 0; e < o.get_capacity(); ++e)
                    o[e] *= row_factor[hg][o.get_multidimensional_index(e)[1]];
            }
            if (direct) {
                if (nhead > 0) {
                    Dev v_view((device bfloat*)kv + d, Extents(BD, BK), Strides{1, KD});
                    pv.run(p_view, v_view, o);
                }
            } else {
                const int b = HG > 1 ? buf_idx : 0;
                if (HG == 1 && need_sg_pre_barrier) simdgroup_barrier(mem_flags::mem_threadgroup);
                {
                    auto dst = reinterpret_cast<threadgroup uint4*>(&kv_slice[b][sg_col][lane][0]);
                    if (HG > 1) {
                        const int j0 = hg * 2;
                        #pragma unroll
                        for (int j = 0; j < 2; ++j)
                            dst[j0 + j] = rp ? *reinterpret_cast<const device uint4*>(rp + d + (j0 + j) * 8) : uint4(0);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < BD / 8; ++j)
                            dst[j] = rp ? *reinterpret_cast<const device uint4*>(rp + d + j * 8) : uint4(0);
                    }
                }
                if (HG > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
                else simdgroup_barrier(mem_flags::mem_threadgroup);
                if (nhead > 0) {
                    Shared v_view(&kv_slice[b][sg_col][0][0], Extents(BD, BK), Strides{1, BD});
                    pv.run(p_view, v_view, o);
                }
            }
        };
        pv_slice(o0, sg_col * slice, 0, false);
        pv_slice(o1, sg_col * slice + BD, 1, true);
        pv_slice(o2, sg_col * slice + 2 * BD, 0, true);
        pv_slice(o3, sg_col * slice + 3 * BD, 1, true);
        // The next row-table barrier retires PV before any new weights or kv_slice are published.
    }
    // Reuse one partial-score column for the final normalization after all PV reads.
    if (sg_col == 0 && nhead > 0 && (lane & 9) == 0)
        for (int i = 0; i < 2; ++i) {
            const int row_id = r + i * 8;
            const int h = head + row_id;
            if (LAST) partial[hg][0][row_id][0] = l[i] > 0 ? 1.0f / l[i] : 0.0f;
            else if (h < heads) {
                out[state_index(h) + D] = O(m[i]);
                out[state_index(h) + D + 1] = O(l[i]);
            }
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (nhead > 0) {
        outputs([&](thread Out& o, int d) {
            #pragma unroll
            for (int e = 0; e < o.get_capacity(); ++e) {
                const auto xy = o.get_multidimensional_index(e);
                const int h = head + xy[1];
                if (h >= heads) continue;
                const int col = d + xy[0];
                if (LAST) out[(size_t(t) * heads + h) * D + col] = O(o[e] * partial[hg][0][xy[1]][0]);
                else out[state_index(h) + col] = O(o[e]);
            }
        });
    }
#endif
)metal";

// Set VESPERFORGE_ERNIE55_PREFILL_DEDUP=0 to disable upfront contiguous deduplication.
inline bool prefill_dedup_enabled() {
    const char* env = std::getenv("VESPERFORGE_ERNIE55_PREFILL_DEDUP");
    return !(env && std::string_view(env) == "0");
}

// Set VESPERFORGE_ERNIE55_PREFILL_HG2=0 to fall back to the 128-thread single-head-group kernel.
inline bool prefill_hg2_enabled() {
    const char* env = std::getenv("VESPERFORGE_ERNIE55_PREFILL_HG2");
    return !(env && std::string_view(env) == "0");
}

inline bool prefill_pipe_active(int seq, int heads, int num_batches) {
    // Set VESPERFORGE_ERNIE55_PREFILL_PIPE=0 to evaluate all page batches together.
    const char* env = std::getenv("VESPERFORGE_ERNIE55_PREFILL_PIPE");
    return num_batches >= 2 && 4LL * seq * heads * 514 >= (32LL << 20) &&
           !(env && std::string_view(env) == "0");
}

template<int Bindings, class Pool>
inline Array run_batches(const Array& q, const Array& rope, const Array& sink, const Array& swa,
                 const Array& selected, const Pool& pool, int start, int ratio,
                 int window, int base, int ring, float scale, bool mla, int selection_width,
                 int total, bool pipe_active) {
    const int seq = q.shape(0);
    const int heads = q.shape(1);
    const auto sink_f32 = sink.dtype() == mx::float32 ? sink : mx::astype(sink, mx::float32);
    const int page_rows = pool.page_rows();
    const int batch_rows = Bindings * page_rows;
    const int num_batches = std::max(1, (total + batch_rows - 1) / batch_rows);
    static const auto kernel = [] {
        std::vector<std::string> names{"q", "rope", "sink", "swa", "selected", "dims", "state"};
        for (int i = 0; i < Bindings; ++i) names.push_back("p" + std::to_string(i));
        std::string geometry(kGeometry);
        if constexpr (Bindings == kWidePageBindings) {
            geometry.insert(geometry.find("p14") + 3, ", p15, p16, p17, p18, p19, p20, p21");
        }
        return vf::metal_kernel(Bindings == kWidePageBindings ? "ernie_prefill_nax_22" : "ernie_prefill_nax",
                                names, {"out"}, geometry + kNax, kHeader);
    }();
    const bool dedup = prefill_dedup_enabled();
    const Array dummy_bf16 = mx::zeros({8}, mx::bfloat16);
    const Array dummy_i32 = mx::zeros({8}, mx::int32);
    const Array q_in = dedup ? (vf::is_known_row_contiguous(q) ? q : mx::contiguous(q)) : q;
    const Array rope_in = dedup
        ? (mla ? (vf::is_known_row_contiguous(rope) ? rope : mx::contiguous(rope)) : dummy_bf16)
        : rope;
    const Array swa_in = dedup
        ? (!mla ? (vf::is_known_row_contiguous(swa) && (swa.offset() % 16u == 0u) ? swa : mx::contiguous(swa))
                : dummy_bf16)
        : swa;
    const Array selected_in = dedup
        ? ((mla && selection_width > 0)
               ? (vf::is_known_row_contiguous(selected) ? selected : mx::contiguous(selected))
               : dummy_i32)
        : selected;
    const Array page_dummy = dedup ? dummy_bf16 : q;
    const bool fast_kernel = prefill_hg2_enabled();
    const int hg = (fast_kernel && heads > 16) ? 2 : 1;
    const int tg_threads = hg * 128;
    const int head_blocks = (heads + hg * 16 - 1) / (hg * 16);
    const size_t state_bytes = static_cast<size_t>(seq) * static_cast<size_t>(heads) * 514u * sizeof(float);
    // Wait one submission behind to release page state while the GPU advances.
    std::optional<Array> prev_state;
    Array state = mx::zeros({8}, mx::float32);
    for (int b = 0; b < num_batches; ++b) {
        const bool last = b + 1 == num_batches;
        const int first = b * batch_rows;
        const int end = std::min(first + batch_rows, total);
        const int32_t dims[] = {heads, start, page_rows, first, end, selection_width, ratio,
                                window, base, ring, std::bit_cast<int32_t>(scale)};
        std::vector<Array> args{q_in, rope_in, sink_f32, swa_in, selected_in, Array(dims, {11}, mx::int32), state};
        for (int i = 0; i < Bindings; ++i) {
            const int page = b * Bindings + i;
            args.push_back(page * page_rows < end ? pool.page_ptr(page)->rows : page_dummy);
        }
        const auto dtype = last ? mx::bfloat16 : mx::float32;
        if (hg == 2) ++prefill_hg2_dispatches;
        state = kernel(
            args, {{seq, heads, last ? 512 : 514}}, {dtype},
            {seq * tg_threads, head_blocks, 1}, {tg_threads, 1, 1},
            {{"O", dtype}, {"MLA", mla}, {"FIRST", b == 0}, {"LAST", last}, {"HG", hg}, {"FAST", fast_kernel}},
            std::nullopt, false, {})[0];
        if (pipe_active) {
            // Drain pending command-buffer completion callbacks before fast empty
            // batches outrun buffer recycling and allocate an extra state or output buffer.
            if (b >= 3 && mx::get_cache_memory() < state_bytes) {
                mx::synchronize();
            }
            if (!last) {
                vf::async_eval(state);
                ++prefill_pipe_submissions;
                if (prev_state) mx::eval(*prev_state);
                prev_state = state;
            }
        }
    }
    return state;
}

template<class Pool>
inline Array run(const Array& q, const Array& rope, const Array& sink, const Array& swa,
                 const Array& selected, const Pool& pool, int start, int ratio,
                 int window, int base, int ring, float scale, bool mla, int selection_width) {
    const int seq = q.shape(0);
    const int heads = q.shape(1);
    if (seq == 0) return mx::zeros({0, heads, 512}, mx::bfloat16);
    const int total = std::min(pool.length(), (start + seq) / ratio);
    const int page_rows = pool.page_rows();
    if ((page_rows % 32) == 0 && total > kPageBindings * page_rows) {
        const int wide_batch_rows = kWidePageBindings * page_rows;
        const int wide_batches = std::max(1, (total + wide_batch_rows - 1) / wide_batch_rows);
        return run_batches<kWidePageBindings>(q, rope, sink, swa, selected, pool, start,
            ratio, window, base, ring, scale, mla, selection_width, total,
            prefill_pipe_active(seq, heads, wide_batches));
    }
    const int narrow_batch_rows = kPageBindings * page_rows;
    const int narrow_batches = std::max(1, (total + narrow_batch_rows - 1) / narrow_batch_rows);
    return run_batches<kPageBindings>(q, rope, sink, swa, selected, pool, start,
        ratio, window, base, ring, scale, mla, selection_width, total,
        prefill_pipe_active(seq, heads, narrow_batches));
}

inline void require_nax() {
    if (!mx::metal::is_nax_available()) throw std::invalid_argument("ERNIE 5.5 attention requires NAX");
}

} // namespace prefill_detail

// q is [seq, heads, 512] BF16. swa is chronological from swa_base or a ring.
template<class Pool>
inline Array hca_prefill_attention(const Array& q, const Array& sink, const Pool& pool,
                                   const Array& swa, int start, int ratio, int window,
                                   int swa_base, int ring_size = 0) {
    prefill_detail::require_nax();
    return prefill_detail::run(q, q, sink, swa, mx::zeros({1, 8}, mx::int32), pool, start, ratio,
                               window, swa_base, ring_size, 1.0f / std::sqrt(512.0f), false, 0);
}

// q_abs and q_rope hold [seq, heads, 512/64] BF16 after the absorption projection.
template<class Pool>
inline Array mla_prefill_attention(const Array& q_abs, const Array& q_rope, const Array& sink,
                                   const Pool& pool, const Array& selected, int start,
                                   float scale, bool dense_causal) {
    prefill_detail::require_nax();
    return prefill_detail::run(q_abs, q_rope, sink, q_abs, selected, pool, start, 1, 0, 0, 0,
                               scale, true, dense_causal ? 0 : selected.shape(1));
}

} // namespace vf::ernie55
