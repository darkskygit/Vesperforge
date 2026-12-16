#pragma once

#include "deepseek41_attention.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vf::dsv41 {

inline constexpr int kIndexerCohortMaxChunkLanes = 16;
inline constexpr int kIndexerCohortMaxSlabs = 16;
inline constexpr int kIndexerCohortBudgetElements = 16 * 65536;

inline Array make_host_zero_uint32_1x1() {
    auto buf = mx::allocator::malloc(sizeof(uint32_t));
    std::memset(buf.buffer().raw_ptr(), 0, sizeof(uint32_t));
    return Array(std::move(buf), {1, 1}, mx::uint32);
}

// Single-kernel fused partial traditional RoPE and 8-lane SIMD FP4 UE8M0 quant-dequant for
// indexer queries [N, H, 128] with GS=32. Matches apply_partial_traditional_gpu followed by
// fp4_ue8m0_bf16_gpu bit for bit.
inline Array indexer_query_rope_fp4_gpu(const Array& x,
                                        const Array& inv_freqs,
                                        const Array& positions,
                                        int rope_dim,
                                        int gs = 32) {
    auto cont = mx::contiguous(x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16));
    if (cont.ndim() != 3) {
        return quant::fp4_ue8m0_bf16_gpu(
            rope::apply_partial_traditional_gpu(cont, inv_freqs, positions, rope_dim, false), gs);
    }
    const int n = cont.shape(0);
    const int heads = cont.shape(1);
    const int dim = cont.shape(2);
    const int nope_dim = dim - rope_dim;
    const int total_heads = n * heads;
    if (total_heads == 0) {
        return cont;
    }
    if (mx::default_device() != mx::Device::gpu || !mx::metal::is_available() ||
        dim != 128 || gs != 32 || nope_dim < 0 || rope_dim <= 0 ||
        (nope_dim % 4) != 0 || (rope_dim % 4) != 0) {
        return quant::fp4_ue8m0_bf16_gpu(
            rope::apply_partial_traditional_gpu(cont, inv_freqs, positions, rope_dim, false), gs);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_indexer_q_rope_fp4",
        {"x", "inv_freqs", "positions", "params"},
        {"out"},
        R"metal(
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint head_idx = threadgroup_position_in_grid.x * 4u + sg;
        const uint total_heads = uint(params[0]);
        if (head_idx >= total_heads) return;
        const uint t = head_idx / uint(HEADS);
        const uint elem = head_idx * 128u + lane * 4u;
        const packed_bfloat4 v = *reinterpret_cast<const device packed_bfloat4*>(x + elem);
        bfloat4 r;
        if (lane < uint(NOPE_QUADS)) {
            r = bfloat4(v.x, v.y, v.z, v.w);
        } else {
            const uint rp0 = (lane - uint(NOPE_QUADS)) * 2u;
            const float pos = float(positions[t]);
            const float a0 = pos * inv_freqs[rp0];
            const float c0 = cos(a0);
            const float s0 = sin(a0);
            const float a1 = pos * inv_freqs[rp0 + 1u];
            const float c1 = cos(a1);
            const float s1 = sin(a1);
            const float re0 = float(v.x);
            const float im0 = float(v.y);
            const float re1 = float(v.z);
            const float im1 = float(v.w);
            r = bfloat4(
                bfloat(re0 * c0 - im0 * s0),
                bfloat(re0 * s0 + im0 * c0),
                bfloat(re1 * c1 - im1 * s1),
                bfloat(re1 * s1 + im1 * c1));
        }
        float amax = 6.0f * ldexp(1.0f, -126);
        amax = max(amax, fabs(float(r.x)));
        amax = max(amax, fabs(float(r.y)));
        amax = max(amax, fabs(float(r.z)));
        amax = max(amax, fabs(float(r.w)));
        amax = max(amax, simd_shuffle_xor(amax, 4));
        amax = max(amax, simd_shuffle_xor(amax, 2));
        amax = max(amax, simd_shuffle_xor(amax, 1));
        const uchar sc_u8 = dsv41_f32_ceil_pow2_ue8m0(amax * (1.0f / 6.0f));
        const float sc = dsv41_ue8m0_to_f32(sc_u8);
        const auto qdq = [&](bfloat bv) -> bfloat {
            const uchar q = dsv41_f32_to_e2m1fn(clamp(float(bv) / sc, -6.0f, 6.0f));
            return bfloat(dsv41_e2m1fn_to_f32(q) * sc);
        };
        *reinterpret_cast<device packed_bfloat4*>(out + elem) = packed_bfloat4(
            qdq(r.x), qdq(r.y), qdq(r.z), qdq(r.w));
        )metal",
        quant::kQuantMetalHeader);

    std::array<int32_t, 1> pvals{total_heads};
    auto pbuf = mx::allocator::malloc(sizeof(pvals));
    std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
    Array params(std::move(pbuf), {1}, mx::int32);

    auto flat = mx::reshape(cont, {n * heads * dim});
    const int tgs = (total_heads + 3) / 4;
    auto out = kernel({flat, mx::contiguous(inv_freqs), mx::contiguous(positions), params},
                      {{n * heads * dim}}, {mx::bfloat16},
                      {tgs * 128, 1, 1}, {128, 1, 1},
                      {{"HEADS", heads}, {"NOPE_QUADS", nope_dim / 4}},
                      std::nullopt, false, {})[0];
    return mx::reshape(std::move(out), cont.shape());
}

// Multi-slab ragged NAX indexer scorer for a chunk of C <= 16 single-row lanes.
// Each lane keeps its own split-K NAX matmul order (matching q_len == 1 indexer_score_nax_gpu
// bit for bit) and writes ~0ul sentinel keys past its own vis_len.
template <bool StoreScores>
inline std::vector<Array> indexer_score_nax_cohort_chunk_gpu(
    const Array& iq,                        // [W, 32, 128] bf16
    const Array& iw,                        // [W, 32] bf16
    const Array& cand_mask,                 // [C, mask_words] uint32 or [1, 1] zero buffer
    std::span<const Array> unique_slabs,    // 1..16 contiguous [cap, idx_stride] uint8 slabs
    std::span<const int32_t> vis_lens,      // [C]
    std::span<const int32_t> slab_ids,      // [C] in [0, unique_slabs.size())
    std::span<const int32_t> src_rows,      // [C] row index into iq / iw
    int max_kn,
    bool uses_cands,
    int block_size,
    int mask_words,
    int idx_stride,
    int gs) {
    const int c_lanes = static_cast<int>(vis_lens.size());
    assert(c_lanes >= 1 && c_lanes <= kIndexerCohortMaxChunkLanes);
    assert(!unique_slabs.empty() && unique_slabs.size() <= kIndexerCohortMaxSlabs);

    static const auto kernel = [] {
        std::vector<std::string> inputs{"iq", "iw", "cand_mask", "params"};
        for (int s = 0; s < kIndexerCohortMaxSlabs; ++s) {
            inputs.push_back("slab" + std::to_string(s));
        }
        std::string body = R"metal(
        constexpr int tile = 32;
        constexpr int dim = 128;
        constexpr int half_dim = 64;
        constexpr int heads = 32;
        constexpr int bank_stride = dim + 8;
        constexpr int dot_stride = tile + 4;
        const int c_lanes = params[0];
        const int max_kn = params[1];
        const int masked = params[2];
        const int block_size = params[3];
        const int mask_words = params[4];
        const int l = int(threadgroup_position_in_grid.y);
        if (l >= c_lanes) return;
        const int vis_len = params[6 + l];
        const int slab_id = params[22 + l];
        const int q_row = params[38 + l];
        const int lane = int(thread_index_in_simdgroup);
        const int span_first = int(threadgroup_position_in_grid.x) * TILES * tile;

        const device uchar* index_k = slab0;
        switch (slab_id) {
        )metal";
        for (int s = 0; s < kIndexerCohortMaxSlabs; ++s) {
            const auto id = std::to_string(s);
            body += "case " + id + ": index_k = slab" + id + "; break;\n";
        }
        body += R"metal(
        }

        const auto e2m1 = [](uint n) {
            const uint m = n & 7u;
            const uint mag = m < 2u ? m * 0x3F000000u : ((126u + (m >> 1)) << 23) | ((m & 1u) << 22);
            return as_type<float>(((n & 8u) << 28) | mag);
        };
        threadgroup bfloat bank[tile * bank_stride];
        threadgroup bfloat reduced[heads][dot_stride];

        using Extents = metal::dextents<int32_t, 2>;
        using Strides = metal::array<int32_t, 2>;
        using DeviceTile = metal::tensor<device bfloat, Extents, metal::tensor_inline>;
        using SharedTile = metal::tensor<threadgroup bfloat, Extents, metal::tensor_inline>;

        for (int t = 0; t < TILES; ++t) {
            const int first = span_first + t * tile;
            if (first >= max_kn) break;
            const int g = first + lane;
            const bool in_vis = g < vis_len;
            const bool in_out = g < max_kn;
            if (first >= vis_len) {
                if (in_out) {
                    const size_t out_idx = size_t(l) * max_kn + g;
                    DSV41_STORE_SCORE(out_idx, -INFINITY);
                    keys[out_idx] = ~0ul;
                }
                continue;
            }

            bool keep = in_vis;
            if (keep && masked != 0) {
                const int b = g / block_size;
                keep = ((cand_mask[size_t(l) * mask_words + (b >> 5)] >> (b & 31)) & 1u) != 0u;
            }
            const bool any_keep = simd_any(keep);
            if (!any_keep) {
                if (in_out) {
                    const size_t out_idx = size_t(l) * max_kn + g;
                    DSV41_STORE_SCORE(out_idx, -INFINITY);
                    keys[out_idx] = in_vis ? dsv41_score_to_sort_key(-INFINITY, uint(g)) : ~0ul;
                }
                continue;
            }

            for (int i = lane; i < tile * (dim / 8); i += 32) {
                const int col = i / (dim / 8);
                const int word = i % (dim / 8);
                bfloat4 lo = bfloat4(0);
                bfloat4 hi = bfloat4(0);
                if (first + col < vis_len) {
                    const device uchar* k_row = index_k + size_t(first + col) * IDX_STRIDE;
                    const uint packed = *reinterpret_cast<const device uint*>(k_row + word * 4);
                    const float sc = dsv41_ue8m0_to_f32(k_row[dim / 2 + (word * 8) / GS]);
                    for (int j = 0; j < 4; ++j) {
                        const uint pk = (packed >> (8 * j)) & 0xFFu;
                        const bfloat even = bfloat(e2m1(pk & 0xFu) * sc);
                        const bfloat odd = bfloat(e2m1(pk >> 4) * sc);
                        if (j < 2) {
                            lo[2 * j] = even;
                            lo[2 * j + 1] = odd;
                        } else {
                            hi[2 * j - 4] = even;
                            hi[2 * j - 3] = odd;
                        }
                    }
                }
                auto* dst = reinterpret_cast<threadgroup bfloat4*>(bank + col * bank_stride + word * 8);
                dst[0] = lo;
                dst[1] = hi;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            DeviceTile query((device bfloat*)iq + size_t(q_row) * heads * dim, Extents(dim, heads), Strides{1, dim});
            SharedTile key_tile(bank, Extents(dim, tile), Strides{1, bank_stride});
            constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
                heads, tile, half_dim, false, true, true,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
            mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
            auto a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            using Left = decltype(query.template slice<half_dim, heads>(0, 0));
            using Right = decltype(key_tile.template slice<half_dim, tile>(0, 0));
            auto lo = op.template get_destination_cooperative_tensor<Left, Right, float>();
            auto hi = op.template get_destination_cooperative_tensor<Left, Right, float>();
            for (uint16_t i = 0; i < lo.get_capacity(); ++i) {
                lo[i] = 0.0f;
                hi[i] = 0.0f;
            }
            a.load(query.template slice<half_dim, heads>(0, 0));
            auto key_lo = key_tile.template slice<half_dim, tile>(0, 0);
            op.run(a, key_lo, lo);
            a.load(query.template slice<half_dim, heads>(half_dim, 0));
            auto key_hi = key_tile.template slice<half_dim, tile>(half_dim, 0);
            op.run(a, key_hi, hi);
            auto dots = op.template get_destination_cooperative_tensor<Left, Right, bfloat>();
            for (uint16_t i = 0; i < lo.get_capacity(); ++i) dots[i] = bfloat(lo[i] + hi[i]);
            SharedTile target(&reduced[0][0], Extents(tile, heads), Strides{1, dot_stride});
            dots.store(target);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float sum = 0.0f;
            if (keep) {
                for (int h = 0; h < heads; ++h) {
                    const float dot = float(reduced[h][lane]);
                    const float relu = dot > 0.0f ? dot : 0.0f;
                    sum += float(bfloat(relu * float(iw[q_row * heads + h])));
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (in_out) {
                const size_t out_idx = size_t(l) * max_kn + g;
                if (in_vis) {
                    const float score = keep ? float(bfloat(sum)) : -INFINITY;
                    DSV41_STORE_SCORE(out_idx, score);
                    keys[out_idx] = dsv41_score_to_sort_key(score, uint(g));
                } else {
                    DSV41_STORE_SCORE(out_idx, -INFINITY);
                    keys[out_idx] = ~0ul;
                }
            }
        }
        )metal";
        return vf::metal_kernel(
            StoreScores ? "vf_dsv41_indexer_nax_cohort_scores" : "vf_dsv41_indexer_nax_cohort_keys",
            inputs,
            StoreScores ? std::vector<std::string>{"scores", "keys"} : std::vector<std::string>{"keys"},
            body,
            std::string("#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n") +
                quant::kQuantMetalHeader +
                (StoreScores ? "\n#define DSV41_STORE_SCORE(i, x) scores[i] = (x)\n"
                             : "\n#define DSV41_STORE_SCORE(i, x) ((void)0)\n"));
    }();

    std::array<int32_t, 54> pvals{};
    pvals[0] = c_lanes;
    pvals[1] = max_kn;
    pvals[2] = uses_cands ? 1 : 0;
    pvals[3] = block_size;
    pvals[4] = mask_words;
    pvals[5] = idx_stride;
    for (int l = 0; l < c_lanes; ++l) {
        pvals[6 + l] = vis_lens[static_cast<size_t>(l)];
        pvals[22 + l] = slab_ids[static_cast<size_t>(l)];
        pvals[38 + l] = src_rows[static_cast<size_t>(l)];
    }
    auto pbuf = mx::allocator::malloc(sizeof(pvals));
    std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
    Array params(std::move(pbuf), {54}, mx::int32);

    std::vector<Array> inputs;
    inputs.reserve(4 + kIndexerCohortMaxSlabs);
    inputs.push_back(mx::contiguous(iq));
    inputs.push_back(mx::contiguous(iw));
    inputs.push_back(mx::contiguous(cand_mask));
    inputs.push_back(std::move(params));
    for (int s = 0; s < kIndexerCohortMaxSlabs; ++s) {
        const size_t idx = static_cast<size_t>(s) < unique_slabs.size() ? static_cast<size_t>(s) : 0u;
        inputs.push_back(mx::contiguous(unique_slabs[idx]));
    }

    const int spans = (max_kn + indexer_nax_tiles * 32 - 1) / (indexer_nax_tiles * 32);
    const mx::Shape shape{c_lanes, max_kn};
    auto shapes = StoreScores ? std::vector<mx::Shape>{shape, shape} : std::vector<mx::Shape>{shape};
    auto dtypes = StoreScores ? std::vector<mx::Dtype>{mx::float32, mx::uint64}
                              : std::vector<mx::Dtype>{mx::uint64};
    return kernel(inputs, shapes, dtypes,
                  {spans * 32, c_lanes, 1}, {32, 1, 1},
                  {{"TILES", indexer_nax_tiles}, {"GS", gs}, {"IDX_STRIDE", idx_stride}},
                  std::nullopt, false, {});
}

// Single-kernel ragged two-pass 256-bin histogram Top-K with native ascending index output.
// Produces [C, topk_k] int32 matching select_topk_gpu bit for bit for every lane, padding
// lanes shorter than topk_k with -1 and replacing keys with (key >> 48) >= 0xFF80u by -1.
inline Array indexer_topk_ragged_hist_gpu(const Array& keys,
                                          std::span<const int32_t> vis_lens,
                                          int topk_k) {
    const int c_lanes = keys.shape(0);
    const int max_kn = keys.shape(1);
    assert(c_lanes == static_cast<int>(vis_lens.size()) && c_lanes > 0 && topk_k > 0);

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_indexer_topk_ragged_hist",
        {"keys", "vis_lens", "params"},
        {"out"},
        R"metal(
        constexpr uint bins = 256, simd_width = 32;
        static_assert(TG == bins && TG / simd_width == 8 && bins / simd_width == 8);
        const uint row = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tid = sg * simd_width + lane;
        const uint max_kn = uint(params[0]);
        const uint topk_k = uint(params[1]);
        const uint size = uint(vis_lens[row]);
        const device ulong* row_keys = keys + size_t(row) * max_kn;
        device int* dst = out + size_t(row) * topk_k;

        if (size <= topk_k) {
            for (uint i = tid; i < topk_k; i += TG) {
                if (i < size) {
                    const ulong key = row_keys[i];
                    const uint score16 = uint(key >> 48);
                    dst[i] = (score16 >= 0x007Fu && score16 < 0xFF80u) ? int(uint(key)) : -1;
                } else {
                    dst[i] = -1;
                }
            }
            return;
        }

        constexpr uint copies = 4;
        threadgroup atomic_uint histogram[copies][bins];
        threadgroup uint cutoff_byte, remaining;
        uint cutoff = 0u, need = topk_k;
        for (int shift = 8; shift >= 0; shift -= 8) {
            for (uint bank = 0; bank < copies; ++bank) {
                atomic_store_explicit(&histogram[bank][tid], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint mask = shift == 8 ? 0u : (~0u << uint(shift + 8));
            for (uint base = 0; base < size; base += TG) {
                const uint pos = base + tid;
                uint bin = bins;
                if (pos < size) {
                    const uint key16 = uint(row_keys[pos] >> 48);
                    if ((key16 & mask) == cutoff) {
                        bin = (key16 >> uint(shift)) & 255u;
                    }
                }
                const bool uniform = simd_all(simd_broadcast_first(bin) == bin);
                if (bin < bins && (!uniform || lane == 0u)) {
                    atomic_fetch_add_explicit(&histogram[sg % copies][bin],
                                              uniform ? simd_width : 1u,
                                              memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                uint counts[8];
                uint total = 0u;
                for (uint j = 0; j < 8u; ++j) {
                    uint bin_count = 0u;
                    for (uint bank = 0; bank < copies; ++bank) {
                        bin_count += atomic_load_explicit(&histogram[bank][lane * 8u + j],
                                                          memory_order_relaxed);
                    }
                    counts[j] = bin_count;
                    total += bin_count;
                }
                uint before = simd_prefix_exclusive_sum(total);
                if (before < need && need <= before + total) {
                    for (uint j = 0; j < 8u; ++j) {
                        if (need <= before + counts[j]) {
                            cutoff_byte = lane * 8u + j;
                            remaining = need - before;
                            break;
                        }
                        before += counts[j];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cutoff |= cutoff_byte << uint(shift);
            need = remaining;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup uint by_group[TG / simd_width];
        const auto exclusive = [&](uint value) -> uint {
            const uint local = simd_prefix_exclusive_sum(value);
            if (lane == simd_width - 1u) by_group[sg] = local + value;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const uint count = lane < TG / simd_width ? by_group[lane] : 0u;
                const uint before = simd_prefix_exclusive_sum(count);
                if (lane < TG / simd_width) by_group[lane] = before;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint result = by_group[sg] + local;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return result;
        };

        const uint span = (size + TG - 1u) / TG;
        const uint begin = min(tid * span, size);
        const uint end = min(begin + span, size);
        uint first_count = 0u, equal_count = 0u;
        for (uint i = begin; i < end; ++i) {
            const uint key16 = uint(row_keys[i] >> 48);
            first_count += uint(key16 < cutoff);
            equal_count += uint(key16 == cutoff);
        }
        const uint equal_before = exclusive(equal_count);
        uint take = equal_before < need ? min(need - equal_before, equal_count) : 0u;
        uint slot = exclusive(first_count + take);
        for (uint i = begin; i < end; ++i) {
            const ulong key = row_keys[i];
            const uint score16 = uint(key >> 48);
            if (score16 < cutoff || (score16 == cutoff && take != 0u)) {
                if (score16 == cutoff) --take;
                dst[slot++] = (score16 >= 0x007Fu && score16 < 0xFF80u) ? int(uint(key)) : -1;
            }
        }
        )metal");

    auto vbuf = mx::allocator::malloc(vis_lens.size() * sizeof(int32_t));
    std::memcpy(vbuf.buffer().raw_ptr(), vis_lens.data(), vis_lens.size() * sizeof(int32_t));
    Array vis_arr(std::move(vbuf), {c_lanes}, mx::int32);

    std::array<int32_t, 2> pvals{max_kn, topk_k};
    auto pbuf = mx::allocator::malloc(sizeof(pvals));
    std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
    Array params(std::move(pbuf), {2}, mx::int32);

    return kernel({mx::contiguous(keys), std::move(vis_arr), std::move(params)},
                  {{c_lanes, topk_k}}, {mx::int32},
                  {c_lanes * indexer_select_threads, 1, 1}, {indexer_select_threads, 1, 1},
                  {{"TG", indexer_select_threads}}, std::nullopt, false, {})[0];
}

// Fast path for Layer-20 candidate bitmask when every lane has num_blocks <= candidate_topk_blocks.
// Computes block max with newest-block +inf pin and packs [C, max_mask_words] uint32 in one launch.
inline Array cohort_cand_mask_all_blocks_gpu(const Array& scores,
                                             std::span<const int32_t> vis_lens,
                                             int block_size) {
    const int c_lanes = scores.shape(0);
    const int max_kn = scores.shape(1);
    int max_blocks = 1;
    for (int32_t v : vis_lens) {
        max_blocks = std::max(max_blocks, (v + block_size - 1) / block_size);
    }
    const int max_words = (max_blocks + 31) / 32;

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_cohort_cand_mask_fast",
        {"scores", "vis_lens", "params"},
        {"mask"},
        R"metal(
        const uint word_idx = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint max_kn = uint(params[0]);
        const uint block_size = uint(params[1]);
        const uint max_words = uint(params[2]);
        const uint vis_len = uint(vis_lens[row]);
        const uint num_blocks = (vis_len + block_size - 1u) / block_size;
        const uint b = word_idx * 32u + lane;
        bool active = false;
        if (b < num_blocks && vis_len > 0u) {
            const uint last = (vis_len - 1u) / block_size;
            if (b == last) {
                active = true;
            } else {
                const uint p0 = b * block_size;
                const uint p1 = min(p0 + block_size, vis_len);
                const device float* row_scores = scores + size_t(row) * max_kn;
                float mx_v = -INFINITY;
                for (uint p = p0; p < p1; ++p) {
                    mx_v = max(mx_v, row_scores[p]);
                }
                active = mx_v > -INFINITY;
            }
        }
        const uint bits = uint(static_cast<simd_vote::vote_t>(simd_ballot(active)));
        if (lane == 0u) {
            mask[size_t(row) * max_words + word_idx] = bits;
        }
        )metal");

    auto vbuf = mx::allocator::malloc(vis_lens.size() * sizeof(int32_t));
    std::memcpy(vbuf.buffer().raw_ptr(), vis_lens.data(), vis_lens.size() * sizeof(int32_t));
    Array vis_arr(std::move(vbuf), {c_lanes}, mx::int32);

    std::array<int32_t, 3> pvals{max_kn, block_size, max_words};
    auto pbuf = mx::allocator::malloc(sizeof(pvals));
    std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
    Array params(std::move(pbuf), {3}, mx::int32);

    return kernel({mx::contiguous(scores), std::move(vis_arr), std::move(params)},
                  {{c_lanes, max_words}}, {mx::uint32},
                  {max_words * 32, c_lanes, 1}, {32, 1, 1},
                  {}, std::nullopt, false, {})[0];
}

// General Layer-20 ragged block-max + histogram Top-K candidate bitmask and optional sorted blocks.
// Returns {cand_mask [C, max_words] uint32, cand_blocks [C, k_blk] int32}.
inline std::pair<Array, Array> cohort_cand_mask_topk_gpu(const Array& scores,
                                                         std::span<const int32_t> vis_lens,
                                                         int block_size,
                                                         int topk_blocks) {
    const int c_lanes = scores.shape(0);
    const int max_kn = scores.shape(1);
    int max_blocks = 1;
    for (int32_t v : vis_lens) {
        max_blocks = std::max(max_blocks, (v + block_size - 1) / block_size);
    }
    const int max_words = (max_blocks + 31) / 32;

    static const auto block_kernel = vf::metal_kernel(
        "vf_dsv41_cohort_block_max_pin",
        {"scores", "vis_lens", "params"},
        {"block_keys"},
        R"metal(
        const uint b = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        const uint max_blocks = uint(params[0]);
        const uint c_lanes = uint(params[1]);
        const uint max_kn = uint(params[2]);
        const uint block_size = uint(params[3]);
        if (b >= max_blocks || row >= c_lanes) return;
        const uint vis_len = uint(vis_lens[row]);
        const uint num_blocks = (vis_len + block_size - 1u) / block_size;
        const size_t out_idx = size_t(row) * max_blocks + b;
        if (b >= num_blocks || vis_len == 0u) {
            block_keys[out_idx] = ~0ul;
            return;
        }
        float mx_v = -INFINITY;
        const uint last = (vis_len - 1u) / block_size;
        if (b == last) {
            mx_v = INFINITY;
        } else {
            const uint p0 = b * block_size;
            const uint p1 = min(p0 + block_size, vis_len);
            const device float* row_scores = scores + size_t(row) * max_kn;
            for (uint p = p0; p < p1; ++p) {
                mx_v = max(mx_v, row_scores[p]);
            }
        }
        block_keys[out_idx] = dsv41_score_to_sort_key(mx_v, b);
        )metal",
        quant::kQuantMetalHeader);

    static const auto select_kernel = vf::metal_kernel(
        "vf_dsv41_cohort_cand_select_hist",
        {"block_keys", "vis_lens", "params"},
        {"mask", "cand_blocks"},
        R"metal(
        constexpr uint bins = 256, simd_width = 32;
        static_assert(TG == bins && TG / simd_width == 8 && bins / simd_width == 8);
        const uint row = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tid = sg * simd_width + lane;
        const uint max_blocks = uint(params[0]);
        const uint block_size = uint(params[1]);
        const uint topk_blocks = uint(params[2]);
        const uint max_words = uint(params[3]);
        const uint vis_len = uint(vis_lens[row]);
        const uint num_blocks = (vis_len + block_size - 1u) / block_size;
        const device ulong* row_keys = block_keys + size_t(row) * max_blocks;
        device uint* row_mask = mask + size_t(row) * max_words;
        device int* row_blocks = cand_blocks + size_t(row) * topk_blocks;

        for (uint w = tid; w < max_words; w += TG) {
            row_mask[w] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_device);

        if (num_blocks <= topk_blocks) {
            for (uint b = tid; b < topk_blocks; b += TG) {
                if (b < num_blocks) {
                    const ulong key = row_keys[b];
                    const uint score16 = uint(key >> 48);
                    row_blocks[b] = int(b);
                    if (score16 >= 0x007Fu && score16 < 0xFF80u) {
                        atomic_fetch_or_explicit((device atomic_uint*)&row_mask[b >> 5],
                                                 1u << (b & 31u), memory_order_relaxed);
                    }
                } else {
                    row_blocks[b] = -1;
                }
            }
            return;
        }

        constexpr uint copies = 4;
        threadgroup atomic_uint histogram[copies][bins];
        threadgroup uint cutoff_byte, remaining;
        uint cutoff = 0u, need = topk_blocks;
        for (int shift = 8; shift >= 0; shift -= 8) {
            for (uint bank = 0; bank < copies; ++bank) {
                atomic_store_explicit(&histogram[bank][tid], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint mask_bits = shift == 8 ? 0u : (~0u << uint(shift + 8));
            for (uint base = 0; base < num_blocks; base += TG) {
                const uint pos = base + tid;
                uint bin = bins;
                if (pos < num_blocks) {
                    const uint key16 = uint(row_keys[pos] >> 48);
                    if ((key16 & mask_bits) == cutoff) {
                        bin = (key16 >> uint(shift)) & 255u;
                    }
                }
                const bool uniform = simd_all(simd_broadcast_first(bin) == bin);
                if (bin < bins && (!uniform || lane == 0u)) {
                    atomic_fetch_add_explicit(&histogram[sg % copies][bin],
                                              uniform ? simd_width : 1u,
                                              memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                uint counts[8];
                uint total = 0u;
                for (uint j = 0; j < 8u; ++j) {
                    uint bin_count = 0u;
                    for (uint bank = 0; bank < copies; ++bank) {
                        bin_count += atomic_load_explicit(&histogram[bank][lane * 8u + j],
                                                          memory_order_relaxed);
                    }
                    counts[j] = bin_count;
                    total += bin_count;
                }
                uint before = simd_prefix_exclusive_sum(total);
                if (before < need && need <= before + total) {
                    for (uint j = 0; j < 8u; ++j) {
                        if (need <= before + counts[j]) {
                            cutoff_byte = lane * 8u + j;
                            remaining = need - before;
                            break;
                        }
                        before += counts[j];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cutoff |= cutoff_byte << uint(shift);
            need = remaining;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup uint by_group[TG / simd_width];
        const auto exclusive = [&](uint value) -> uint {
            const uint local = simd_prefix_exclusive_sum(value);
            if (lane == simd_width - 1u) by_group[sg] = local + value;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const uint count = lane < TG / simd_width ? by_group[lane] : 0u;
                const uint before = simd_prefix_exclusive_sum(count);
                if (lane < TG / simd_width) by_group[lane] = before;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint result = by_group[sg] + local;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return result;
        };

        const uint span = (num_blocks + TG - 1u) / TG;
        const uint begin = min(tid * span, num_blocks);
        const uint end = min(begin + span, num_blocks);
        uint first_count = 0u, equal_count = 0u;
        for (uint i = begin; i < end; ++i) {
            const uint key16 = uint(row_keys[i] >> 48);
            first_count += uint(key16 < cutoff);
            equal_count += uint(key16 == cutoff);
        }
        const uint equal_before = exclusive(equal_count);
        uint take = equal_before < need ? min(need - equal_before, equal_count) : 0u;
        uint slot = exclusive(first_count + take);
        for (uint i = begin; i < end; ++i) {
            const ulong key = row_keys[i];
            const uint score16 = uint(key >> 48);
            if (score16 < cutoff || (score16 == cutoff && take != 0u)) {
                if (score16 == cutoff) --take;
                row_blocks[slot++] = int(i);
                if (score16 >= 0x007Fu && score16 < 0xFF80u) {
                    atomic_fetch_or_explicit((device atomic_uint*)&row_mask[i >> 5],
                                             1u << (i & 31u), memory_order_relaxed);
                }
            }
        }
        )metal");

    auto vbuf = mx::allocator::malloc(vis_lens.size() * sizeof(int32_t));
    std::memcpy(vbuf.buffer().raw_ptr(), vis_lens.data(), vis_lens.size() * sizeof(int32_t));
    Array vis_arr(std::move(vbuf), {c_lanes}, mx::int32);

    std::array<int32_t, 4> bpvals{max_blocks, c_lanes, max_kn, block_size};
    auto bpbuf = mx::allocator::malloc(sizeof(bpvals));
    std::memcpy(bpbuf.buffer().raw_ptr(), bpvals.data(), sizeof(bpvals));
    Array bparams(std::move(bpbuf), {4}, mx::int32);

    const uint32_t gx = static_cast<uint32_t>(((max_blocks + 63) / 64) * 64);
    Array block_keys = block_kernel({mx::contiguous(scores), vis_arr, std::move(bparams)},
                                    {{c_lanes, max_blocks}}, {mx::uint64},
                                    {gx, static_cast<uint32_t>(c_lanes), 1u}, {64u, 1u, 1u},
                                    {}, std::nullopt, false, {})[0];

    std::array<int32_t, 4> spvals{max_blocks, block_size, topk_blocks, max_words};
    auto spbuf = mx::allocator::malloc(sizeof(spvals));
    std::memcpy(spbuf.buffer().raw_ptr(), spvals.data(), sizeof(spvals));
    Array sparams(std::move(spbuf), {4}, mx::int32);

    auto res = select_kernel({std::move(block_keys), std::move(vis_arr), std::move(sparams)},
                             {{c_lanes, max_words}, {c_lanes, topk_blocks}},
                             {mx::uint32, mx::int32},
                             {c_lanes * indexer_select_threads, 1, 1}, {indexer_select_threads, 1, 1},
                             {{"TG", indexer_select_threads}}, std::nullopt, false, {});
    return {std::move(res[0]), std::move(res[1])};
}

// Batched multi-slab ragged NAX indexer + histogram Top-K for single-row decode cohorts.
// Falls back to attention_select_globals_single_row_cohort when NAX is unavailable or stock
// control is selected.
inline CohortGlobalSelection attention_select_globals_single_row_cohort_batched(
    const Array* iq_rot,
    const Array* iw,
    const std::vector<int>& starts,
    int layer,
    const std::vector<Session*>& sessions,
    std::vector<LaneSharedAttn>& shared_attns,
    bool shard_prefill,
    std::vector<Array>* profile_roots = nullptr) {
    const Config& cfg = sessions.front()->config;
    const int ratio = cfg.compress_ratio(layer);
    const bool is_index_src = (ratio > 0 && cfg.is_index_source(layer));
    if (!is_index_src || !iq_rot || !iw || stock_indexer_control() ||
        !indexer_nax_route(iq_rot->dtype(), cfg.index_n_heads, cfg.index_head_dim, cfg.index_k_group_size)) {
        return attention_select_globals_single_row_cohort(
            iq_rot, iw, starts, layer, sessions, shared_attns, shard_prefill, profile_roots);
    }

    const int width = static_cast<int>(sessions.size());
    const bool is_cand_src = (layer == cfg.candidate_source_layer);
    const bool uses_cands = (cfg.candidate_source_layer >= 0 && layer > cfg.candidate_source_layer);
    const int owner_idx = cfg.kv_source_index(layer);
    const int idx_stride = cfg.packed_index_k_bytes_per_row();

    std::vector<std::optional<std::tuple<Array, Array, bool>>> slots(static_cast<size_t>(width));
    std::optional<Array> shared_dummy_global;
    std::optional<Array> shared_dummy_topk;
    auto dummy_global_buf = [&]() -> const Array& {
        if (!shared_dummy_global) {
            shared_dummy_global = make_host_zero_uint8(1, cfg.packed_global_kv_bytes_per_row());
        }
        return *shared_dummy_global;
    };
    auto dummy_topk_buf = [&]() -> const Array& {
        if (!shared_dummy_topk) {
            shared_dummy_topk = mx::reshape(make_host_filled_int32(1, -1), {1, 1});
        }
        return *shared_dummy_topk;
    };

    struct EligibleLane {
        int lane = 0;
        int vis_len = 0;
        const GlobalKvSlab* slab = nullptr;
    };
    std::vector<EligibleLane> eligible;
    eligible.reserve(static_cast<size_t>(width));
    int max_vis_eligible = 0;

    for (int i = 0; i < width; ++i) {
        const auto& session = *sessions[static_cast<size_t>(i)];
        auto& shared = shared_attns[static_cast<size_t>(i)];
        const int start_pos = starts[static_cast<size_t>(i)];
        const int max_vis_len = (start_pos + 1) / ratio;
        const auto& pool = session.global_pools[static_cast<size_t>(owner_idx)];
        const GlobalKvSlab* slab = pool.page_ptr(0);

        const bool compact_cone = uses_cands && shared.cand_blocks && shared.cand_mask &&
                                  use_compact_cone(cfg, max_vis_len);
        const bool sharded = !is_cand_src && shard_prefill &&
                             use_sharded_indexer(1, max_vis_len, cfg.index_topk);
        const bool missing_cand = uses_cands && !shared.cand_mask.has_value();
        const bool ok = cfg.index_topk > 0 && (!is_cand_src || cfg.candidate_topk_blocks > 0) &&
                        max_vis_len >= 256 && slab != nullptr && !compact_cone && !sharded && !missing_cand;
        if (ok) {
            eligible.push_back({i, max_vis_len, slab});
            max_vis_eligible = std::max(max_vis_eligible, max_vis_len);
            continue;
        }

        std::optional<Array> iq_row, iw_row;
        if (max_vis_len > 0) {
            iq_row = mx::slice(*iq_rot, {i, 0, 0}, {i + 1, cfg.index_n_heads, cfg.index_head_dim});
            iw_row = mx::slice(*iw, {i, 0}, {i + 1, cfg.index_n_heads});
        }
        slots[static_cast<size_t>(i)] = attention_select_globals(
            iq_row ? &*iq_row : nullptr, iw_row ? &*iw_row : nullptr, start_pos, 1, layer,
            session, shared, shard_prefill, profile_roots);
        if (!std::get<2>(*slots[static_cast<size_t>(i)])) {
            std::get<0>(*slots[static_cast<size_t>(i)]) = dummy_global_buf();
            std::get<1>(*slots[static_cast<size_t>(i)]) = dummy_topk_buf();
        }
    }

    std::optional<Array> batched_topk_out;
    if (!eligible.empty()) {
        const int topk_k = std::min(cfg.index_topk, max_vis_eligible);
        const bool all_eligible = static_cast<int>(eligible.size()) == width;
        Array iq_cont = mx::contiguous(*iq_rot);
        Array iw_cont = mx::contiguous(*iw);
        std::optional<Array> zero_mask;
        auto zero_mask_buf = [&]() -> const Array& {
            if (!zero_mask) {
                zero_mask = make_host_zero_uint32_1x1();
            }
            return *zero_mask;
        };

        std::vector<Array> chunk_topks;
        size_t pos = 0;
        while (pos < eligible.size()) {
            std::vector<Array> uniq_slabs;
            std::unordered_map<const GlobalKvSlab*, int32_t> slab_map;
            std::vector<int32_t> vis_lens;
            std::vector<int32_t> slab_ids;
            std::vector<int32_t> src_rows;
            std::vector<int> chunk_lanes;
            int chunk_max_kn = 0;

            size_t end = pos;
            while (end < eligible.size() &&
                   static_cast<int>(end - pos) < kIndexerCohortMaxChunkLanes) {
                const auto& e = eligible[end];
                const int next_max_kn = std::max(chunk_max_kn, e.vis_len);
                const int next_count = static_cast<int>(end - pos) + 1;
                if (next_count > 1 &&
                    static_cast<int64_t>(next_count) * static_cast<int64_t>(next_max_kn) >
                        kIndexerCohortBudgetElements) {
                    break;
                }
                int32_t sid = 0;
                if (auto it = slab_map.find(e.slab); it != slab_map.end()) {
                    sid = it->second;
                } else {
                    if (static_cast<int>(uniq_slabs.size()) >= kIndexerCohortMaxSlabs) {
                        break;
                    }
                    sid = static_cast<int32_t>(uniq_slabs.size());
                    slab_map.emplace(e.slab, sid);
                    uniq_slabs.push_back(e.slab->index_bytes);
                }
                chunk_max_kn = next_max_kn;
                vis_lens.push_back(e.vis_len);
                slab_ids.push_back(sid);
                src_rows.push_back(e.lane);
                chunk_lanes.push_back(e.lane);
                ++end;
            }

            const int c_lanes = static_cast<int>(chunk_lanes.size());
            int max_mask_words = 1;
            Array cm_chunk = zero_mask_buf();
            if (uses_cands) {
                for (int lane : chunk_lanes) {
                    max_mask_words = std::max(max_mask_words, shared_attns[static_cast<size_t>(lane)].cand_mask->shape(1));
                }
                if (c_lanes == 1) {
                    cm_chunk = *shared_attns[static_cast<size_t>(chunk_lanes[0])].cand_mask;
                } else {
                    std::vector<Array> rows;
                    rows.reserve(static_cast<size_t>(c_lanes));
                    for (int lane : chunk_lanes) {
                        const Array& cm = *shared_attns[static_cast<size_t>(lane)].cand_mask;
                        const int w = cm.shape(1);
                        rows.push_back(w == max_mask_words
                                           ? cm
                                           : mx::pad(cm, {0, 1}, {0, 0}, {0, max_mask_words - w}));
                    }
                    cm_chunk = mx::concatenate(rows, 0);
                }
            }

            std::vector<Array> scored = is_cand_src
                ? indexer_score_nax_cohort_chunk_gpu<true>(
                      iq_cont, iw_cont, cm_chunk, uniq_slabs, vis_lens, slab_ids, src_rows,
                      chunk_max_kn, uses_cands, cfg.candidate_block_size, max_mask_words,
                      idx_stride, cfg.index_k_group_size)
                : indexer_score_nax_cohort_chunk_gpu<false>(
                      iq_cont, iw_cont, cm_chunk, uniq_slabs, vis_lens, slab_ids, src_rows,
                      chunk_max_kn, uses_cands, cfg.candidate_block_size, max_mask_words,
                      idx_stride, cfg.index_k_group_size);

            if (is_cand_src) {
                const Array& scores_chunk = scored[0];
                bool needs_topk_blocks = false;
                for (int32_t v : vis_lens) {
                    const int nb = (v + cfg.candidate_block_size - 1) / cfg.candidate_block_size;
                    if (nb > cfg.candidate_topk_blocks) {
                        needs_topk_blocks = true;
                        break;
                    }
                }
                if (!needs_topk_blocks) {
                    Array mask_chunk = cohort_cand_mask_all_blocks_gpu(
                        scores_chunk, vis_lens, cfg.candidate_block_size);
                    for (int l = 0; l < c_lanes; ++l) {
                        auto& shared = shared_attns[static_cast<size_t>(chunk_lanes[static_cast<size_t>(l)])];
                        const int nb = (vis_lens[static_cast<size_t>(l)] + cfg.candidate_block_size - 1) /
                                       cfg.candidate_block_size;
                        const int mw = (nb + 31) / 32;
                        shared.cand_mask = mx::slice(mask_chunk, {l, 0}, {l + 1, mw});
                        shared.cand_blocks.reset();
                    }
                } else {
                    auto [mask_chunk, blocks_chunk] = cohort_cand_mask_topk_gpu(
                        scores_chunk, vis_lens, cfg.candidate_block_size, cfg.candidate_topk_blocks);
                    for (int l = 0; l < c_lanes; ++l) {
                        auto& shared = shared_attns[static_cast<size_t>(chunk_lanes[static_cast<size_t>(l)])];
                        const int v = vis_lens[static_cast<size_t>(l)];
                        const int nb = (v + cfg.candidate_block_size - 1) / cfg.candidate_block_size;
                        const int mw = (nb + 31) / 32;
                        shared.cand_mask = mx::slice(mask_chunk, {l, 0}, {l + 1, mw});
                        if (use_compact_cone(cfg, v)) {
                            shared.cand_blocks = mx::slice(blocks_chunk, {l, 0},
                                                           {l + 1, cfg.candidate_topk_blocks});
                        } else {
                            shared.cand_blocks.reset();
                        }
                    }
                }
            }

            const Array& keys_chunk = scored.back();
            Array topk_chunk = indexer_topk_ragged_hist_gpu(keys_chunk, vis_lens, topk_k);
            if (all_eligible) {
                chunk_topks.push_back(std::move(topk_chunk));
            } else {
                for (int l = 0; l < c_lanes; ++l) {
                    const int lane = chunk_lanes[static_cast<size_t>(l)];
                    const int v = vis_lens[static_cast<size_t>(l)];
                    const int k_w = std::min(v, topk_k);
                    auto& shared = shared_attns[static_cast<size_t>(lane)];
                    shared.topk_idxs = mx::slice(topk_chunk, {l, 0}, {l + 1, k_w});
                    shared.topk_batched.reset();
                    shared.topk_batched_row = -1;
                }
            }
            pos = end;
        }

        if (all_eligible) {
            Array full_batched = (chunk_topks.size() == 1)
                                     ? std::move(chunk_topks[0])
                                     : mx::concatenate(chunk_topks, 0);
            for (int i = 0; i < width; ++i) {
                const int v = eligible[static_cast<size_t>(i)].vis_len;
                const int k_w = std::min(v, topk_k);
                auto& shared = shared_attns[static_cast<size_t>(i)];
                shared.topk_idxs = mx::slice(full_batched, {i, 0}, {i + 1, k_w});
                shared.topk_batched = full_batched;
                shared.topk_batched_row = i;
            }
            batched_topk_out = std::move(full_batched);
        }

        for (const auto& e : eligible) {
            const auto& session = *sessions[static_cast<size_t>(e.lane)];
            auto& shared = shared_attns[static_cast<size_t>(e.lane)];
            Array global_main = session.global_pools[static_cast<size_t>(owner_idx)].main_view(e.vis_len);
            Array topk_arg = *shared.topk_idxs;
            if (active_profile) {
                if (is_cand_src && shared.cand_mask) {
                    if (shared.cand_blocks) {
                        profile_lane_roots(ProfilePhase::indexer_score_topk, profile_roots, topk_arg,
                                           *shared.cand_mask, *shared.cand_blocks);
                    } else {
                        profile_lane_roots(ProfilePhase::indexer_score_topk, profile_roots, topk_arg,
                                           *shared.cand_mask);
                    }
                } else {
                    profile_lane_roots(ProfilePhase::indexer_score_topk, profile_roots, topk_arg);
                }
            }
            slots[static_cast<size_t>(e.lane)].emplace(std::move(global_main), std::move(topk_arg), true);
        }
    }

    CohortGlobalSelection result;
    result.lanes.reserve(static_cast<size_t>(width));
    for (auto& slot : slots) {
        result.lanes.push_back(std::move(*slot));
    }
    result.batched_topk = std::move(batched_topk_out);
    return result;
}

}  // namespace vf::dsv41
