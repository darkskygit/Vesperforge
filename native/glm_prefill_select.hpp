#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "text_weights.hpp"

#include <array>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vf::glm_prefill_select {

inline constexpr int budget = 512;
inline constexpr int width = 4;
inline constexpr int output_width = budget * width + width - 1;

// Same fallback expression as glm53::select_long_nax, starting at its BF16 or
// FP32 negative scores. Kept here because glm53.hpp calls into this header.
inline Array stock(const Array& scores, int past, int context) {
    const int rows = scores.shape(0), pools = scores.shape(1);
    auto chosen = mx::astype(mx::slice(mx::argpartition(scores, budget - 1, -1),
                                      {0, 0}, {rows, budget}), mx::int32);
    auto end = mx::arange(past + 1, past + rows + 1, mx::int32);
    auto complete = mx::floor_divide(end, Array(width));
    chosen = mx::sort(mx::where(chosen < mx::expand_dims(complete, 1),
                                chosen, Array(pools)), 1);
    auto ids = mx::expand_dims(chosen, -1) * width + mx::arange(width, mx::int32);
    ids = mx::where((ids < context) & mx::expand_dims(chosen < pools, -1), ids, Array(-1));
    auto tail = mx::expand_dims(complete * width, 1) + mx::arange(width - 1, mx::int32);
    tail = mx::where(tail < mx::expand_dims(end, 1), tail, Array(-1));
    return mx::concatenate({mx::reshape(ids, {rows, budget * width}), tail}, -1);
}

// One 64-bit word per 65,536 pools (each of the 1,024 threads keeps one bit
// per pool it owns), rounded up to a power of two so few variants compile:
// W = 1 up to 65,536 pools (256K tokens), 4 up to 262,144 (1M tokens).
inline constexpr int max_words = 16;
inline constexpr int max_radix_pools = max_words * 64 * 1024;
inline constexpr int seg_min_pools = 65536;
inline constexpr int seg_max_rows = 8;

inline int words_for(int pools) {
    int words = 1;
    while (words * 64 * 1024 < pools) {
        words *= 2;
    }
    return words;
}

// Set VESPERFORGE_GLM_PREFILL_RADIX_V2=0 to fall back to the original single-TG radix path.
inline bool radix_v2_enabled() {
    const auto* flag = std::getenv("VESPERFORGE_GLM_PREFILL_RADIX_V2");
    return !flag || std::string_view(flag) != "0";
}

// Set VESPERFORGE_GLM_PREFILL_RADIX_REFINE_BIN=0 to disable refined high-bin
// partitioning in prefill radix top-K and fall back to the uniform >> 5 map.
inline bool radix_refine_bin_enabled() {
    const auto* flag = std::getenv("VESPERFORGE_GLM_PREFILL_RADIX_REFINE_BIN");
    return !flag || std::string_view(flag) != "0";
}

// Set VESPERFORGE_GLM_PREFILL_RADIX_SEG_MODE to select segmented radix
// scheduling for A/B runs: 0 forces the narrow-GPU schedule, 1 forces the
// wide-GPU schedule, and unset uses vf::device_gpu_cores() > 32.
inline int radix_seg_mode() {
    const auto* flag = std::getenv("VESPERFORGE_GLM_PREFILL_RADIX_SEG_MODE");
    if (!flag) {
        return -1;
    }
    if (std::string_view(flag) == "0") {
        return 0;
    }
    if (std::string_view(flag) == "1") {
        return 1;
    }
    return -1;
}

inline int seg_count_for(int rows) {
    const int mode = radix_seg_mode();
    const bool wide_gpu = mode == 1 || (mode < 0 && vf::device_gpu_cores() > 32);
    if (wide_gpu) {
        if (rows <= 4) {
            return 16;
        }
        return 8;
    }
    if (rows <= 2) {
        return 16;
    }
    if (rows <= 4) {
        return 8;
    }
    return 4;
}

inline const std::string& prefill_bin_header() {
    static const std::string header = R"metal(
inline uint glm_prefill_order_key32(uint bits) {
    const uint mag = bits & 0x7fffffffu;
    if (mag == 0u) return 0x80000000u;
    if (mag > 0x7f800000u) return 0xffffffffu;
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}
inline uint glm_prefill_hi_bin(uint k) {
    if (k < 0x3800u) return k >> 7u;                                // [0..111]     rem=7 (128 vals/bin)
    if (k < 0x4400u) return 112u + ((k - 0x3800u) >> 1u);           // [112..1647]  rem=1 (2 bf16/bin, 16x finer)
    return 1648u + ((k - 0x4400u) >> 7u);                           // [1648..2023] rem=7 (128 vals/bin)
}
inline void glm_prefill_bin_range(uint bin, thread uint& base, thread uint& rem_mask, thread uint& lo_bins) {
    if (bin < 112u)       { base = bin << 7u;                       rem_mask = 0x7Fu; lo_bins = 128u; }
    else if (bin < 1648u) { base = 0x3800u + ((bin - 112u) << 1u);  rem_mask = 0x01u; lo_bins = 2u;   }
    else                  { base = 0x4400u + ((bin - 1648u) << 7u); rem_mask = 0x7Fu; lo_bins = 128u; }
}
)metal";
    return header;
}

inline Array radix_v1(const Array& scores, int past, int context) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm_prefill_pool_indices_v1", {"scores", "bounds"}, {"ids"}, R"metal(
        constexpr uint TG = 1024, capture_cap = 3072, shards = 4;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint row = threadgroup_position_in_grid.y;
        const int end = bounds[0] + int(row) + 1;
        const uint pools = uint(scores_shape[1]);
        const uint visible = min(uint(end / 4), pools);
        const uint top = min(512u, visible);
        const device bfloat* input = scores + size_t(row) * pools;
        device int* out = ids + size_t(row) * 2051;

        const auto order_key = [](ushort bits) {
            const uint magnitude = bits & 0x7fffu;
            if (magnitude == 0u) return 0x8000u; // both signed zeros tie
            if (magnitude > 0x7f80u) return 0xffffu; // MLX sorts NaNs last
            return (bits & 0x8000u) ? ((~uint(bits)) & 0xffffu) : (uint(bits) | 0x8000u);
        };
        const auto count_bits = [](ulong bits) {
            return popcount(uint(bits)) + popcount(uint(bits >> 32));
        };

        if (top < 512u && tid >= top && tid < 512u) {
            for (uint j = 0; j < 4; ++j) out[tid * 4 + j] = -1;
        }
        if (tid < 3u) {
            const int index = (end / 4) * 4 + int(tid);
            out[2048 + tid] = index < end ? index : -1;
        }
        if (top == 0u) return;

        const auto write_pool = [&](uint slot, uint pool) {
            for (uint j = 0; j < 4; ++j) {
                const int index = int(pool * 4 + j);
                out[slot * 4 + j] = index < bounds[1] ? index : -1;
            }
        };
        if (visible == top) {
            if (tid < top) write_pool(tid, tid);
            return;
        }

        // The high histogram has four shards. After that scan the same
        // storage holds the low histogram and the packed candidate IDs.
        threadgroup atomic_uint scratch[shards * TG];
        threadgroup atomic_uint captured_count, selected_count;
        threadgroup uint cutoff, remaining, bucket_count, tie_pool;
        threadgroup uint selected[512];
        threadgroup uint ties_before[32], hits_before[32];

        const auto read_keys = [&](uint i) {
            uint4 keys(0x10000u);
            if (i + 4 <= visible) {
                // Metal packed vectors only require element alignment.
                const auto words = ushort4(*reinterpret_cast<const device packed_ushort4*>(input + i));
                for (uint j = 0; j < 4; ++j) keys[j] = order_key(words[j]);
            } else {
                for (uint j = 0; j < 4 && i + j < visible; ++j) {
                    keys[j] = order_key(as_type<ushort>(input[i + j]));
                }
            }
            return keys;
        };
        const auto add_bin = [&](uint bin, uint limit, uint offset) {
            const uint first = simd_broadcast_first(bin);
            const bool uniform = simd_all(first == bin);
            if (bin < limit && (!uniform || lane == 0)) {
                atomic_fetch_add_explicit(&scratch[offset + bin],
                                          uniform ? 32u : 1u, memory_order_relaxed);
            }
        };
        for (uint s = 0; s < shards; ++s) {
            atomic_store_explicit(&scratch[s * TG + tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid * 4; i < ((visible + 127u) & ~127u); i += TG * 4) {
            const auto keys = read_keys(i);
            for (uint j = 0; j < 4; ++j) add_bin(keys[j] >> 6, TG, (group % shards) * TG);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0) {
            uint counts[32];
            uint total = 0;
            for (uint j = 0; j < 32; ++j) {
                const uint bin = lane * 32 + j;
                uint count = 0;
                for (uint s = 0; s < shards; ++s) {
                    count += atomic_load_explicit(&scratch[s * TG + bin], memory_order_relaxed);
                }
                counts[j] = count;
                total += count;
            }
            uint before = simd_prefix_exclusive_sum(total);
            if (before < top && top <= before + total) {
                for (uint j = 0; j < 32; ++j) {
                    if (top <= before + counts[j]) {
                        cutoff = (lane * 32 + j) << 6;
                        remaining = top - before;
                        bucket_count = counts[j];
                        break;
                    }
                    before += counts[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi = cutoff;
        uint need = remaining;
        const bool capture = bucket_count <= capture_cap;
        const uint candidates = bucket_count + top - need;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < shards * 64) {
            atomic_store_explicit(&scratch[tid], 0u, memory_order_relaxed);
        }
        if (tid == 0) atomic_store_explicit(&captured_count, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid * 4; i < ((visible + 127u) & ~127u); i += TG * 4) {
            const auto keys = read_keys(i);
            for (uint j = 0; j < 4; ++j) {
                const uint key = keys[j];
                const bool in_bucket = (key & ~63u) == hi;
                add_bin(in_bucket ? key & 63u : 64u, 64u, (group % shards) * 64);
                if (capture && key < hi + 64) {
                    const uint slot = atomic_fetch_add_explicit(&captured_count, 1u, memory_order_relaxed);
                    // Low codes 0..63 follow code 0 for all strict high hits.
                    const uint code = in_bucket ? (key & 63u) + 1u : 0u;
                    atomic_store_explicit(&scratch[512 + slot], ((i + j) << 7) | code,
                                          memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0) {
            uint counts[2] = {0, 0};
            for (uint s = 0; s < shards; ++s) {
                counts[0] += atomic_load_explicit(&scratch[s * 64 + lane * 2], memory_order_relaxed);
                counts[1] += atomic_load_explicit(&scratch[s * 64 + lane * 2 + 1], memory_order_relaxed);
            }
            const uint before = simd_prefix_exclusive_sum(counts[0] + counts[1]);
            if (before < need && need <= before + counts[0] + counts[1]) {
                const uint which_bin = need > before + counts[0] ? 1u : 0u;
                cutoff = hi + lane * 2 + which_bin;
                remaining = need - before - (which_bin == 1u ? counts[0] : 0u);
                bucket_count = counts[which_bin];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint prefix = cutoff;
        need = remaining;

        if (capture) {
            const uint tie_code = (prefix & 63u) + 1u;
            uint max_tie_pool = pools;
            if (need < bucket_count) {
                uint id_prefix = 0;
                uint id_need = need;
                for (int shift = 18; shift >= 0; shift -= 9) {
                    if (tid < 512) atomic_store_explicit(&scratch[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint j = tid; j < candidates; j += TG) {
                        const uint candidate = atomic_load_explicit(&scratch[512 + j], memory_order_relaxed);
                        const uint id = candidate >> 7;
                        if ((candidate & 127u) == tie_code && (id >> (shift + 9)) == id_prefix) {
                            atomic_fetch_add_explicit(&scratch[(id >> shift) & 511u], 1u,
                                                      memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (group == 0) {
                        uint counts[16];
                        uint total = 0;
                        for (uint j = 0; j < 16; ++j) {
                            counts[j] = atomic_load_explicit(&scratch[lane * 16 + j], memory_order_relaxed);
                            total += counts[j];
                        }
                        uint before = simd_prefix_exclusive_sum(total);
                        if (before < id_need && id_need <= before + total) {
                            for (uint j = 0; j < 16; ++j) {
                                if (id_need <= before + counts[j]) {
                                    tie_pool = (id_prefix << 9) | (lane * 16 + j);
                                    remaining = id_need - before;
                                    break;
                                }
                                before += counts[j];
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    id_prefix = tie_pool;
                    id_need = remaining;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                max_tie_pool = id_prefix;
            }

            if (tid == 0) atomic_store_explicit(&selected_count, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = tid; j < candidates; j += TG) {
                const uint candidate = atomic_load_explicit(&scratch[512 + j], memory_order_relaxed);
                const uint code = candidate & 127u, id = candidate >> 7;
                if (code < tie_code || (code == tie_code && id <= max_tie_pool)) {
                    const uint slot = atomic_fetch_add_explicit(&selected_count, 1u, memory_order_relaxed);
                    selected[slot] = id;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint size = 2; size <= 512; size *= 2) {
                for (uint stride = size / 2; stride != 0; stride /= 2) {
                    if (tid < 256) {
                        const uint left = 2 * tid - tid % stride;
                        const uint right = left + stride;
                        const uint a = selected[left], b = selected[right];
                        const bool asc = (left & size) == 0;
                        selected[left] = asc ? min(a, b) : max(a, b);
                        selected[right] = asc ? max(a, b) : min(a, b);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if (tid < top) write_pool(tid, selected[tid]);
            return;
        }

        const uint span = (visible + TG - 1) / TG;
        const uint start = tid * span;
        const uint stop = min(start + span, visible);
        ulong hits[W], ties[W];
        for (uint w = 0; w < W; ++w) {
            hits[w] = 0;
            ties[w] = 0;
        }
        for (uint i = start; i < stop; ++i) {
            const uint key = order_key(as_type<ushort>(input[i]));
            const uint at = i - start;
            const ulong bit = 1ul << (at % 64);
            if (key < prefix) hits[at / 64] |= bit;
            else if (key == prefix) ties[at / 64] |= bit;
        }
        uint tie_count = 0;
        for (uint w = 0; w < W; ++w) tie_count += count_bits(ties[w]);
        uint tie_rank = simd_prefix_exclusive_sum(tie_count);
        if (lane == 31) ties_before[group] = tie_rank + tie_count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0) {
            const uint before = simd_prefix_exclusive_sum(ties_before[lane]);
            ties_before[lane] = before;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tie_rank += ties_before[group];
        const uint take = min(tie_count, need - min(need, tie_rank));
        uint drop = tie_count - take;
        for (int w = int(W) - 1; w >= 0 && drop != 0; --w) {
            while (drop != 0 && ties[w] != 0) {
                const uint hi = uint(ties[w] >> 32);
                const uint bit = hi ? 63u - clz(hi) : 31u - clz(uint(ties[w]));
                ties[w] ^= 1ul << bit;
                --drop;
            }
        }
        uint hit_count = 0;
        for (uint w = 0; w < W; ++w) {
            hits[w] |= ties[w];
            hit_count += count_bits(hits[w]);
        }
        uint slot = simd_prefix_exclusive_sum(hit_count);
        if (lane == 31) hits_before[group] = slot + hit_count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0) {
            const uint before = simd_prefix_exclusive_sum(hits_before[lane]);
            hits_before[lane] = before;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        slot += hits_before[group];
        for (uint w = 0; w < W; ++w) {
            ulong bits = hits[w];
            while (bits != 0) {
                const uint lo = uint(bits);
                const uint bit = lo ? ctz(lo) : 32u + ctz(uint(bits >> 32));
                write_pool(slot, start + w * 64 + bit);
                bits &= bits - 1ul;
                ++slot;
            }
        }
        )metal");
    const int rows = scores.shape(0);
    const std::array<int32_t, 8> bounds_host{past, context, 0, 0, 0, 0, 0, 0};
    return kernel({scores, Array(bounds_host.data(), {8}, mx::int32)}, {{rows, output_width}},
                  {mx::int32}, {1024, rows, 1}, {1024, 1, 1},
                  {{"W", words_for(scores.shape(1))}}, std::nullopt, false, {})[0];
}

inline Array radix_wide_bf16(const Array& scores, int past, int context,
                             std::optional<bool> force_refine_bin = std::nullopt) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm_prefill_pool_indices", {"scores", "bounds"}, {"ids"}, R"metal(
        constexpr uint TG = 1024u;
        constexpr uint HI_BITS = 11u;
        constexpr uint HI_BINS = 1u << HI_BITS;
        constexpr uint LO_BITS = 16u - HI_BITS;
        constexpr uint LO_BINS_UNIFORM = 1u << LO_BITS;
        constexpr uint LO_MASK_UNIFORM = LO_BINS_UNIFORM - 1u;
        constexpr uint CODE_SHIFT = REFINE_BIN ? 8u : (LO_BITS + 1u);
        constexpr uint CODE_MASK = (1u << CODE_SHIFT) - 1u;
        constexpr uint HI_SHARDS = 2u;
        constexpr uint LO_SHARDS = 4u;
        constexpr uint SCRATCH_SIZE = HI_SHARDS * HI_BINS;
        constexpr uint CAND_OFFSET = 512u;
        constexpr uint CAPTURE_CAP = SCRATCH_SIZE - CAND_OFFSET;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint row = threadgroup_position_in_grid.y;
        const int end = bounds[0] + int(row) + 1;
        const uint pools = uint(scores_shape[1]);
        const uint visible = end >= 4 ? min(uint(end / 4), pools) : 0u;
        const uint top = min(512u, visible);
        const device bfloat* input = scores + size_t(row) * pools;
        device int* out = ids + size_t(row) * 2051u;

        const auto order_key = [](ushort bits) {
            const uint magnitude = bits & 0x7fffu;
            if (magnitude == 0u) return 0x8000u; // both signed zeros tie
            if (magnitude > 0x7f80u) return 0xffffu; // MLX sorts NaNs last
            return (bits & 0x8000u) ? ((~uint(bits)) & 0xffffu) : (uint(bits) | 0x8000u);
        };
        const auto count_bits = [](ulong bits) {
            return popcount(uint(bits)) + popcount(uint(bits >> 32));
        };

        if (top < 512u && tid >= top && tid < 512u) {
            for (uint j = 0u; j < 4u; ++j) out[tid * 4u + j] = -1;
        }
        if (tid < 3u) {
            const int index = (end / 4) * 4 + int(tid);
            out[2048u + tid] = index < end ? index : -1;
        }
        if (top == 0u) return;

        const auto write_pool = [&](uint slot, uint pool) {
            for (uint j = 0u; j < 4u; ++j) {
                const int index = int(pool * 4u + j);
                out[slot * 4u + j] = index < bounds[1] ? index : -1;
            }
        };
        if (visible == top) {
            if (tid < top) write_pool(tid, tid);
            return;
        }

        // The high histogram uses 16 KiB across shards. After Pass 1, the same
        // storage holds the low histogram / ID-tie bins and packed candidates.
        threadgroup atomic_uint scratch[SCRATCH_SIZE];
        threadgroup atomic_uint captured_count, selected_count;
        threadgroup uint cutoff, remaining, bucket_count, tie_pool;
        threadgroup uint selected[512];
        threadgroup uint ties_before[32], hits_before[32];
        static_assert(sizeof(scratch) + sizeof(captured_count) + sizeof(selected_count) +
                      4 * sizeof(uint) + sizeof(selected) + sizeof(ties_before) +
                      sizeof(hits_before) <= 32 * 1024,
                      "wide prefill radix exceeds 32 KiB TG SRAM");

        const auto read_keys8 = [&](uint i, thread uint (&keys)[8]) {
            if (i + 8u <= visible) {
                // Two packed_ushort4 loads read 16 bytes with 2-byte alignment safety.
                const auto w0 = ushort4(*reinterpret_cast<const device packed_ushort4*>(input + i));
                const auto w1 = ushort4(*reinterpret_cast<const device packed_ushort4*>(input + i + 4u));
                for (uint j = 0u; j < 4u; ++j) keys[j] = order_key(w0[j]);
                for (uint j = 0u; j < 4u; ++j) keys[j + 4u] = order_key(w1[j]);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    keys[j] = (i + j < visible) ? order_key(as_type<ushort>(input[i + j])) : 0x20000u;
                }
            }
        };
        const auto add_bin = [&](uint bin, uint limit, uint offset) {
            const uint first = simd_broadcast_first(bin);
            const bool uniform = simd_all(first == bin);
            if (bin < limit && (!uniform || lane == 0u)) {
                atomic_fetch_add_explicit(&scratch[offset + bin],
                                          uniform ? 32u : 1u, memory_order_relaxed);
            }
        };

        for (uint s = 0u; s < SCRATCH_SIZE; s += TG) {
            atomic_store_explicit(&scratch[s + tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint hi_shard_off = (group % HI_SHARDS) * HI_BINS;
        const uint loop_len = (visible + 255u) & ~255u;
        for (uint i = tid * 8u; i < loop_len; i += TG * 8u) {
            uint keys[8];
            read_keys8(i, keys);
            for (uint j = 0u; j < 8u; ++j) {
                const uint bin = REFINE_BIN ? glm_prefill_hi_bin(keys[j]) : (keys[j] >> LO_BITS);
                add_bin(bin, HI_BINS, hi_shard_off);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Parallel 1024-thread reduction over HI_BINS.
        constexpr uint BPT = HI_BINS / TG;
        uint counts[BPT];
        uint thread_tot = 0u;
        const uint b0 = tid * BPT;
        for (uint j = 0u; j < BPT; ++j) {
            uint c = 0u;
            for (uint s = 0u; s < HI_SHARDS; ++s) {
                c += atomic_load_explicit(&scratch[s * HI_BINS + b0 + j], memory_order_relaxed);
            }
            counts[j] = c;
            thread_tot += c;
        }
        const uint p_hi = simd_prefix_exclusive_sum(thread_tot);
        if (lane == 31u) hits_before[group] = p_hi + thread_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            hits_before[lane] = simd_prefix_exclusive_sum(hits_before[lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            uint before = hits_before[group] + p_hi;
            for (uint j = 0u; j < BPT; ++j) {
                const uint c = counts[j];
                if (before < top && top <= before + c) {
                    cutoff = b0 + j;
                    remaining = top - before;
                    bucket_count = c;
                }
                before += c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cutoff_bin = cutoff;
        uint hi_base = cutoff_bin << LO_BITS;
        uint lo_mask = LO_MASK_UNIFORM;
        uint lo_bins = LO_BINS_UNIFORM;
        if (REFINE_BIN) {
            glm_prefill_bin_range(cutoff_bin, hi_base, lo_mask, lo_bins);
        }
        const uint hi_end = hi_base + lo_mask;
        uint need = remaining;
        const uint candidates = bucket_count + top - need;
        const bool capture = candidates <= CAPTURE_CAP;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < LO_SHARDS * lo_bins) {
            atomic_store_explicit(&scratch[tid], 0u, memory_order_relaxed);
        }
        if (tid == 0u) atomic_store_explicit(&captured_count, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint lo_shard_off = (group % LO_SHARDS) * lo_bins;
        for (uint i = tid * 8u; i < loop_len; i += TG * 8u) {
            uint keys[8];
            read_keys8(i, keys);
            uint cap_mask = 0u;
            for (uint j = 0u; j < 8u; ++j) {
                const uint key = keys[j];
                const bool in_bucket = REFINE_BIN
                    ? (key >= hi_base && key <= hi_end)
                    : ((key & ~LO_MASK_UNIFORM) == hi_base);
                const uint sub = REFINE_BIN ? (key - hi_base) : (key & LO_MASK_UNIFORM);
                add_bin(in_bucket ? sub : lo_bins, lo_bins, lo_shard_off);
                if (capture && key <= hi_end) {
                    cap_mask |= 1u << j;
                }
            }
            if (capture) {
                const uint cnt = popcount(cap_mask);
                if (simd_any(cnt != 0u)) {
                    const uint rank = simd_prefix_exclusive_sum(cnt);
                    const uint total = simd_broadcast(rank + cnt, 31u);
                    uint base = 0u;
                    if (lane == 0u) {
                        base = atomic_fetch_add_explicit(&captured_count, total, memory_order_relaxed);
                    }
                    uint slot = simd_broadcast_first(base) + rank;
                    uint m = cap_mask;
                    while (m != 0u) {
                        const uint j = ctz(m);
                        m &= m - 1u;
                        const uint key = keys[j];
                        const uint code = (key >= hi_base) ? ((key - hi_base) + 1u) : 0u;
                        atomic_store_explicit(&scratch[CAND_OFFSET + slot],
                                              ((i + j) << CODE_SHIFT) | code,
                                              memory_order_relaxed);
                        ++slot;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (group == 0u) {
            const uint lbpl = max(1u, lo_bins / 32u);
            uint lcounts[4];
            uint total = 0u;
            for (uint k = 0u; k < lbpl; ++k) {
                const uint idx = lane * lbpl + k;
                uint sum = 0u;
                if (idx < lo_bins) {
                    for (uint s = 0u; s < LO_SHARDS; ++s) {
                        sum += atomic_load_explicit(&scratch[s * lo_bins + idx],
                                                    memory_order_relaxed);
                    }
                }
                lcounts[k] = sum;
                total += sum;
            }
            uint before = simd_prefix_exclusive_sum(total);
            if (before < need && need <= before + total) {
                for (uint k = 0u; k < lbpl; ++k) {
                    const uint idx = lane * lbpl + k;
                    if (idx < lo_bins && need <= before + lcounts[k]) {
                        cutoff = hi_base + idx;
                        remaining = need - before;
                        bucket_count = lcounts[k];
                        break;
                    }
                    before += lcounts[k];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint prefix = cutoff;
        need = remaining;

        if (capture) {
            const uint tie_code = (prefix - hi_base) + 1u;
            uint max_tie_pool = pools;
            if (need < bucket_count) {
                uint id_prefix = 0u;
                uint id_need = need;
                const int first_shift = visible > (1u << 18) ? 18 : 9;
                for (int shift = first_shift; shift >= 0; shift -= 9) {
                    if (tid < 512u) atomic_store_explicit(&scratch[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint j = tid; j < candidates; j += TG) {
                        const uint candidate = atomic_load_explicit(&scratch[CAND_OFFSET + j],
                                                                    memory_order_relaxed);
                        const uint id = candidate >> CODE_SHIFT;
                        if ((candidate & CODE_MASK) == tie_code && (id >> (shift + 9)) == id_prefix) {
                            atomic_fetch_add_explicit(&scratch[(id >> shift) & 511u], 1u,
                                                      memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (group == 0u) {
                        uint tcounts[16];
                        uint total = 0u;
                        for (uint j = 0u; j < 16u; ++j) {
                            tcounts[j] = atomic_load_explicit(&scratch[lane * 16u + j],
                                                              memory_order_relaxed);
                            total += tcounts[j];
                        }
                        uint before = simd_prefix_exclusive_sum(total);
                        if (before < id_need && id_need <= before + total) {
                            for (uint j = 0u; j < 16u; ++j) {
                                if (id_need <= before + tcounts[j]) {
                                    tie_pool = (id_prefix << 9) | (lane * 16u + j);
                                    remaining = id_need - before;
                                    break;
                                }
                                before += tcounts[j];
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    id_prefix = tie_pool;
                    id_need = remaining;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                max_tie_pool = id_prefix;
            }

            if (tid == 0u) atomic_store_explicit(&selected_count, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint base = 0u; base < candidates; base += TG) {
                const uint j = base + tid;
                bool keep = false;
                uint id = 0u;
                if (j < candidates) {
                    const uint candidate = atomic_load_explicit(&scratch[CAND_OFFSET + j],
                                                                memory_order_relaxed);
                    const uint code = candidate & CODE_MASK;
                    id = candidate >> CODE_SHIFT;
                    keep = (code < tie_code) || (code == tie_code && id <= max_tie_pool);
                }
                const uint ballot = uint(simd_vote::vote_t(simd_ballot(keep)));
                if (ballot != 0u) {
                    const uint total = popcount(ballot);
                    const uint rank = popcount(ballot & ((1u << lane) - 1u));
                    uint dst_base = 0u;
                    if (lane == 0u) {
                        dst_base = atomic_fetch_add_explicit(&selected_count, total,
                                                             memory_order_relaxed);
                    }
                    const uint base_slot = simd_broadcast_first(dst_base);
                    if (keep) {
                        selected[base_slot + rank] = id;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 512-element bitonic sort: stride <= 16 runs in-warp via simd_shuffle_xor.
            uint val = tid < 512u ? selected[tid] : 0u;
            if (tid < 512u) {
                for (uint size = 2u; size <= 32u; size *= 2u) {
                    const bool dir = (tid & size) == 0u;
                    for (uint stride = size >> 1u; stride != 0u; stride >>= 1u) {
                        const uint partner = simd_shuffle_xor(val, stride);
                        const bool want_min = ((tid & stride) == 0u) == dir;
                        val = want_min ? min(val, partner) : max(val, partner);
                    }
                }
                selected[tid] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint size = 64u; size <= 512u; size *= 2u) {
                for (uint stride = size >> 1u; stride >= 32u; stride >>= 1u) {
                    if (tid < 256u) {
                        const uint left = 2u * tid - (tid & (stride - 1u));
                        const uint right = left + stride;
                        const uint a = selected[left], b = selected[right];
                        const bool asc = (left & size) == 0u;
                        selected[left] = asc ? min(a, b) : max(a, b);
                        selected[right] = asc ? max(a, b) : min(a, b);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (tid < 512u) {
                    uint v = selected[tid];
                    const bool dir = (tid & size) == 0u;
                    for (uint stride = 16u; stride != 0u; stride >>= 1u) {
                        const uint partner = simd_shuffle_xor(v, stride);
                        const bool want_min = ((tid & stride) == 0u) == dir;
                        v = want_min ? min(v, partner) : max(v, partner);
                    }
                    if (size < 512u) selected[tid] = v;
                    else val = v;
                }
                if (size < 512u) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid < 512u) write_pool(tid, val);
            return;
        }

        // Overflow fallback: bitmask scan over contiguous per-thread spans.
        const uint span = (visible + TG - 1u) / TG;
        const uint start = tid * span;
        const uint stop = min(start + span, visible);
        ulong hits[W], ties[W];
        for (uint w = 0u; w < W; ++w) {
            hits[w] = 0ul;
            ties[w] = 0ul;
        }
        for (uint i = start; i < stop; ++i) {
            const uint key = order_key(as_type<ushort>(input[i]));
            const uint at = i - start;
            const ulong bit = 1ul << (at & 63u);
            if (key < prefix) hits[at >> 6u] |= bit;
            else if (key == prefix) ties[at >> 6u] |= bit;
        }
        uint tie_count = 0u;
        for (uint w = 0u; w < W; ++w) tie_count += count_bits(ties[w]);
        uint tie_rank = simd_prefix_exclusive_sum(tie_count);
        if (lane == 31u) ties_before[group] = tie_rank + tie_count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            ties_before[lane] = simd_prefix_exclusive_sum(ties_before[lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tie_rank += ties_before[group];
        const uint take = min(tie_count, need - min(need, tie_rank));
        uint drop = tie_count - take;
        for (int w = int(W) - 1; w >= 0 && drop != 0u; --w) {
            while (drop != 0u && ties[w] != 0ul) {
                const uint hi_w = uint(ties[w] >> 32);
                const uint bit = hi_w ? 63u - clz(hi_w) : 31u - clz(uint(ties[w]));
                ties[w] ^= 1ul << bit;
                --drop;
            }
        }
        uint hit_count = 0u;
        for (uint w = 0u; w < W; ++w) {
            hits[w] |= ties[w];
            hit_count += count_bits(hits[w]);
        }
        uint slot = simd_prefix_exclusive_sum(hit_count);
        if (lane == 31u) hits_before[group] = slot + hit_count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            hits_before[lane] = simd_prefix_exclusive_sum(hits_before[lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        slot += hits_before[group];
        for (uint w = 0u; w < W; ++w) {
            ulong bits = hits[w];
            while (bits != 0ul) {
                const uint lo_w = uint(bits);
                const uint bit = lo_w ? ctz(lo_w) : 32u + ctz(uint(bits >> 32));
                write_pool(slot, start + w * 64u + bit);
                bits &= bits - 1ul;
                ++slot;
            }
        }
        )metal",
        prefill_bin_header());
    const int rows = scores.shape(0);
    const bool refine_bin = force_refine_bin.value_or(radix_refine_bin_enabled());
    const std::array<int32_t, 8> bounds_host{past, context, 0, 0, 0, 0, 0, 0};
    return kernel({scores, Array(bounds_host.data(), {8}, mx::int32)}, {{rows, output_width}},
                  {mx::int32}, {1024, rows, 1}, {1024, 1, 1},
                  {{"W", words_for(scores.shape(1))}, {"REFINE_BIN", refine_bin}},
                  std::nullopt, false, {})[0];
}

inline Array radix_segmented_bf16(const Array& scores, int past, int context, int segs,
                                  std::optional<mx::Dtype> force_hist_dtype = std::nullopt,
                                  std::optional<bool> force_refine_bin = std::nullopt) {
    static const auto seg_hist_kernel = vf::metal_kernel(
        "vf_glm_prefill_radix_seg_hist",
        {"scores", "params"}, {"part_hist"},
        R"metal(
        constexpr uint TG = TG1;
        constexpr uint HI_BINS = 1u << HI_BITS;
        constexpr uint LO_BITS = 16u - HI_BITS;
        constexpr uint SHARDS = HI_BINS <= 1024u ? 4u : 2u;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint seg = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const int past = params[0];
        const uint num_rows = uint(params[2]);
        const uint num_segs = uint(params[3]);
        if (row >= num_rows || seg >= num_segs) return;

        const int end = past + int(row) + 1;
        const uint pools = uint(scores_shape[1]);
        const uint visible = end >= 4 ? min(uint(end / 4), pools) : 0u;
        if (visible <= 512u) return;

        const uint seg_span = (((visible + num_segs - 1u) / num_segs) + 7u) & ~7u;
        const uint seg_start = min(seg * seg_span, visible);
        const uint seg_stop = min(seg_start + seg_span, visible);
        const device bfloat* input = scores + size_t(row) * pools;
        device H* dst = part_hist + (size_t(row) * size_t(num_segs) + size_t(seg)) * HI_BINS;

        if (seg_start >= seg_stop) {
            for (uint b = tid; b < HI_BINS; b += TG) dst[b] = H(0);
            return;
        }

        threadgroup atomic_uint local_hist[SHARDS * HI_BINS];
        static_assert(sizeof(local_hist) <= 32 * 1024, "seg hist exceeds 32 KiB TG SRAM");
        for (uint i = tid; i < SHARDS * HI_BINS; i += TG) {
            atomic_store_explicit(&local_hist[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const auto order_key = [](ushort bits) {
            const uint magnitude = bits & 0x7fffu;
            if (magnitude == 0u) return 0x8000u;
            if (magnitude > 0x7f80u) return 0xffffu;
            return (bits & 0x8000u) ? ((~uint(bits)) & 0xffffu) : (uint(bits) | 0x8000u);
        };
        const uint shard_off = (group % SHARDS) * HI_BINS;
        const auto add_bin = [&](uint bin) {
            const uint first = simd_broadcast_first(bin);
            const bool uniform = simd_all(first == bin);
            if (bin < HI_BINS && (!uniform || lane == 0u)) {
                atomic_fetch_add_explicit(&local_hist[shard_off + bin],
                                          uniform ? 32u : 1u, memory_order_relaxed);
            }
        };

        const uint seg_len = seg_stop - seg_start;
        const uint loop_len = (seg_len + 255u) & ~255u;
        for (uint off = tid * 8u; off < loop_len; off += TG * 8u) {
            const uint i = seg_start + off;
            uint keys[8];
            if (i + 8u <= seg_stop) {
                const auto w0 = ushort4(*reinterpret_cast<const device packed_ushort4*>(input + i));
                const auto w1 = ushort4(*reinterpret_cast<const device packed_ushort4*>(input + i + 4u));
                for (uint j = 0u; j < 4u; ++j) keys[j] = order_key(w0[j]);
                for (uint j = 0u; j < 4u; ++j) keys[j + 4u] = order_key(w1[j]);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    keys[j] = (i + j < seg_stop) ? order_key(as_type<ushort>(input[i + j])) : 0x20000u;
                }
            }
            for (uint j = 0u; j < 8u; ++j) {
                add_bin(REFINE_BIN ? glm_prefill_hi_bin(keys[j]) : (keys[j] >> LO_BITS));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = tid; b < HI_BINS; b += TG) {
            uint sum = 0u;
            for (uint s = 0u; s < SHARDS; ++s) {
                sum += atomic_load_explicit(&local_hist[s * HI_BINS + b], memory_order_relaxed);
            }
            dst[b] = H(sum);
        }
        )metal",
        prefill_bin_header());

    static const auto seg_capture_kernel = vf::metal_kernel(
        "vf_glm_prefill_radix_seg_capture",
        {"scores", "params", "part_hist"}, {"seg_meta", "seg_cands"},
        R"metal(
        constexpr uint TG = TG2;
        constexpr uint HI_BINS = 1u << HI_BITS;
        constexpr uint LO_BITS = 16u - HI_BITS;
        constexpr uint LO_BINS_UNIFORM = 1u << LO_BITS;
        constexpr uint LO_MASK_UNIFORM = LO_BINS_UNIFORM - 1u;
        constexpr uint MAX_LO_BINS = REFINE_BIN ? 128u : LO_BINS_UNIFORM;
        constexpr uint CODE_SHIFT = REFINE_BIN ? 8u : (LO_BITS + 1u);
        constexpr uint BPT = HI_BINS / TG;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint seg = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const int past = params[0];
        const uint num_rows = uint(params[2]);
        const uint num_segs = uint(params[3]);
        const uint cap_slots = uint(params[4]);
        if (row >= num_rows || seg >= num_segs) return;

        const int end = past + int(row) + 1;
        const uint pools = uint(scores_shape[1]);
        const uint visible = end >= 4 ? min(uint(end / 4), pools) : 0u;
        const uint top = min(512u, visible);
        if (visible <= 512u) return;

        const device H* row_hist = part_hist + size_t(row) * size_t(num_segs) * HI_BINS;

        threadgroup uint sg_vals[32];
        threadgroup uint tg_cutoff_bin, tg_need, tg_bucket_cnt, tg_strict_tot;
        threadgroup atomic_uint local_cnt;
        threadgroup atomic_uint lo_hist[MAX_LO_BINS * 4u];
        static_assert(sizeof(sg_vals) + 4 * sizeof(uint) + sizeof(local_cnt) + sizeof(lo_hist) <= 32 * 1024,
                      "seg capture exceeds 32 KiB TG SRAM");

        const auto tg_excl_scan = [&](uint v) -> uint {
            const uint p = simd_prefix_exclusive_sum(v);
            if (lane == 31u) sg_vals[group] = p + v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0u) {
                const uint n_sg = TG / 32u;
                const uint x = lane < n_sg ? sg_vals[lane] : 0u;
                sg_vals[lane] = simd_prefix_exclusive_sum(x);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint rank = sg_vals[group] + p;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return rank;
        };
        const auto tg_sum = [&](uint v) -> uint {
            const uint s = simd_sum(v);
            if (lane == 0u) sg_vals[group] = s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0u) {
                const uint n_sg = TG / 32u;
                const uint x = lane < n_sg ? sg_vals[lane] : 0u;
                sg_vals[0] = simd_sum(x);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint res = sg_vals[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return res;
        };

        uint tot_b[BPT], pre_b[BPT], my_b[BPT];
        uint thread_tot = 0u;
        for (uint j = 0u; j < BPT; ++j) {
            tot_b[j] = 0u;
            pre_b[j] = 0u;
            my_b[j] = 0u;
        }
        const uint b0 = tid * BPT;
        for (uint s = 0u; s < num_segs; ++s) {
            const device H* sh = row_hist + size_t(s) * HI_BINS + b0;
            for (uint j = 0u; j < BPT; ++j) {
                const uint c = uint(sh[j]);
                tot_b[j] += c;
                if (s < seg) pre_b[j] += c;
                if (s == seg) my_b[j] = c;
            }
        }
        for (uint j = 0u; j < BPT; ++j) thread_tot += tot_b[j];
        const uint before0 = tg_excl_scan(thread_tot);
        {
            uint bef = before0;
            for (uint j = 0u; j < BPT; ++j) {
                const uint c = tot_b[j];
                if (bef < top && top <= bef + c) {
                    tg_cutoff_bin = b0 + j;
                    tg_need = top - bef;
                    tg_bucket_cnt = c;
                    tg_strict_tot = bef;
                }
                bef += c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cutoff_bin = tg_cutoff_bin;
        const uint need = tg_need;
        const uint bucket_cnt = tg_bucket_cnt;
        const uint strict_tot = tg_strict_tot;
        const uint total_cands = strict_tot + bucket_cnt;
        const bool overflow = total_cands > cap_slots;
        uint hi_base = cutoff_bin << LO_BITS;
        uint lo_mask = LO_MASK_UNIFORM;
        uint lo_bins = LO_BINS_UNIFORM;
        if (REFINE_BIN) {
            glm_prefill_bin_range(cutoff_bin, hi_base, lo_mask, lo_bins);
        }
        const uint hi_end = hi_base + lo_mask;

        if (seg == 0u && tid == 0u) {
            device uint* meta = seg_meta + size_t(row) * 8u;
            meta[0] = overflow ? 1u : 0u;
            meta[1] = hi_base;
            meta[2] = need;
            meta[3] = strict_tot;
            meta[4] = bucket_cnt;
            meta[5] = total_cands;
            meta[6] = lo_bins;
            meta[7] = top;
        }

        const uint seg_span = (((visible + num_segs - 1u) / num_segs) + 7u) & ~7u;
        const uint seg_start = min(seg * seg_span, visible);
        const uint seg_stop = min(seg_start + seg_span, visible);
        const device bfloat* input = scores + size_t(row) * pools;
        device uint* dst_cands = seg_cands + size_t(row) * size_t(cap_slots);

        const auto order_key = [](ushort bits) {
            const uint magnitude = bits & 0x7fffu;
            if (magnitude == 0u) return 0x8000u;
            if (magnitude > 0x7f80u) return 0xffffu;
            return (bits & 0x8000u) ? ((~uint(bits)) & 0xffffu) : (uint(bits) | 0x8000u);
        };

        if (overflow) {
            // Compute per-segment low-bit histogram in place into seg_cands[row, seg * lo_bins..].
            uint my_cut = 0u;
            for (uint j = 0u; j < BPT; ++j) {
                if (b0 + j == cutoff_bin) my_cut = my_b[j];
            }
            const uint seg_cut_cnt = tg_sum(my_cut);
            device uint* lo_dst = dst_cands + size_t(seg) * lo_bins;
            if (seg_cut_cnt == 0u || seg_start >= seg_stop) {
                for (uint b = tid; b < lo_bins; b += TG) lo_dst[b] = 0u;
                return;
            }
            for (uint i = tid; i < lo_bins * 4u; i += TG) {
                atomic_store_explicit(&lo_hist[i], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint shard_off = (group % 4u) * lo_bins;
            const uint seg_len = seg_stop - seg_start;
            const uint loop_len = (seg_len + 255u) & ~255u;
            for (uint off = tid * 8u; off < loop_len; off += TG * 8u) {
                const uint i = seg_start + off;
                uint keys[8];
                if (i + 8u <= seg_stop) {
                    const auto w0 = ushort4(*reinterpret_cast<const device packed_ushort4*>(input + i));
                    const auto w1 = ushort4(*reinterpret_cast<const device packed_ushort4*>(input + i + 4u));
                    for (uint j = 0u; j < 4u; ++j) keys[j] = order_key(w0[j]);
                    for (uint j = 0u; j < 4u; ++j) keys[j + 4u] = order_key(w1[j]);
                } else {
                    for (uint j = 0u; j < 8u; ++j) {
                        keys[j] = (i + j < seg_stop) ? order_key(as_type<ushort>(input[i + j])) : 0x20000u;
                    }
                }
                for (uint j = 0u; j < 8u; ++j) {
                    const uint k = keys[j];
                    const bool in_bucket = REFINE_BIN
                        ? (k >= hi_base && k <= hi_end)
                        : ((k & ~LO_MASK_UNIFORM) == hi_base);
                    const uint sub = REFINE_BIN ? (k - hi_base) : (k & LO_MASK_UNIFORM);
                    const uint bin = in_bucket ? sub : lo_bins;
                    const uint first = simd_broadcast_first(bin);
                    const bool uniform = simd_all(first == bin);
                    if (bin < lo_bins && (!uniform || lane == 0u)) {
                        atomic_fetch_add_explicit(&lo_hist[shard_off + bin],
                                                  uniform ? 32u : 1u, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint b = tid; b < lo_bins; b += TG) {
                uint sum = 0u;
                for (uint s = 0u; s < 4u; ++s) {
                    sum += atomic_load_explicit(&lo_hist[s * lo_bins + b], memory_order_relaxed);
                }
                lo_dst[b] = sum;
            }
            return;
        }

        uint p_cands = 0u, m_cands = 0u;
        for (uint j = 0u; j < BPT; ++j) {
            if (b0 + j <= cutoff_bin) {
                p_cands += pre_b[j];
                m_cands += my_b[j];
            }
        }
        const uint seg_pre_cands = tg_sum(p_cands);
        const uint seg_my_cands = tg_sum(m_cands);
        if (seg_my_cands == 0u || seg_start >= seg_stop) return;

        if (tid == 0u) atomic_store_explicit(&local_cnt, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint seg_len = seg_stop - seg_start;
        const uint loop_len = (seg_len + 255u) & ~255u;
        for (uint off = tid * 8u; off < loop_len; off += TG * 8u) {
            const uint i = seg_start + off;
            uint keys[8];
            if (i + 8u <= seg_stop) {
                const auto w0 = ushort4(*reinterpret_cast<const device packed_ushort4*>(input + i));
                const auto w1 = ushort4(*reinterpret_cast<const device packed_ushort4*>(input + i + 4u));
                for (uint j = 0u; j < 4u; ++j) keys[j] = order_key(w0[j]);
                for (uint j = 0u; j < 4u; ++j) keys[j + 4u] = order_key(w1[j]);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    keys[j] = (i + j < seg_stop) ? order_key(as_type<ushort>(input[i + j])) : 0x20000u;
                }
            }
            uint cap_mask = 0u;
            for (uint j = 0u; j < 8u; ++j) {
                if (keys[j] <= hi_end) {
                    cap_mask |= 1u << j;
                }
            }
            const uint cnt = popcount(cap_mask);
            if (simd_any(cnt != 0u)) {
                const uint rank = simd_prefix_exclusive_sum(cnt);
                const uint total = simd_broadcast(rank + cnt, 31u);
                uint base = 0u;
                if (lane == 0u) {
                    base = atomic_fetch_add_explicit(&local_cnt, total, memory_order_relaxed);
                }
                uint slot = seg_pre_cands + simd_broadcast_first(base) + rank;
                uint m = cap_mask;
                while (m != 0u) {
                    const uint j = ctz(m);
                    m &= m - 1u;
                    const uint k = keys[j];
                    const uint code = (k >= hi_base) ? ((k - hi_base) + 1u) : 0u;
                    dst_cands[slot++] = ((i + j) << CODE_SHIFT) | code;
                }
            }
        }
        )metal",
        prefill_bin_header());

    static const auto seg_finish_kernel = vf::metal_kernel(
        "vf_glm_prefill_radix_seg_finish",
        {"scores", "params", "seg_meta", "seg_cands"}, {"ids"},
        R"metal(
        constexpr uint TG = 1024u;
        constexpr uint LO_BITS = 16u - HI_BITS;
        constexpr uint LO_BINS_UNIFORM = 1u << LO_BITS;
        constexpr uint CODE_SHIFT = REFINE_BIN ? 8u : (LO_BITS + 1u);
        constexpr uint CODE_MASK = (1u << CODE_SHIFT) - 1u;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint row = threadgroup_position_in_grid.z;
        const int past = params[0];
        const int context = params[1];
        const uint num_rows = uint(params[2]);
        const uint num_segs = uint(params[3]);
        const uint cap_slots = uint(params[4]);
        if (row >= num_rows) return;

        const int end = past + int(row) + 1;
        const uint pools = uint(scores_shape[1]);
        const uint visible = end >= 4 ? min(uint(end / 4), pools) : 0u;
        const uint top = min(512u, visible);
        device int* out = ids + size_t(row) * 2051u;

        if (top < 512u && tid >= top && tid < 512u) {
            for (uint j = 0u; j < 4u; ++j) out[tid * 4u + j] = -1;
        }
        if (tid < 3u) {
            const int tail = (end / 4) * 4 + int(tid);
            out[2048u + tid] = tail < end ? tail : -1;
        }
        if (top == 0u) return;

        const auto write_pool = [&](uint slot, uint pool) {
            for (uint j = 0u; j < 4u; ++j) {
                const int index = int(pool * 4u + j);
                out[slot * 4u + j] = index < context ? index : -1;
            }
        };
        if (visible == top) {
            if (tid < top) write_pool(tid, tid);
            return;
        }

        threadgroup atomic_uint scratch[512];
        threadgroup atomic_uint selected_count;
        threadgroup uint selected[512];
        threadgroup uint ties_before[32], hits_before[32];
        threadgroup uint cutoff, remaining, bucket_count, tie_pool;
        static_assert(sizeof(scratch) + sizeof(selected_count) + sizeof(selected) +
                      sizeof(ties_before) + sizeof(hits_before) + 4 * sizeof(uint) <= 32 * 1024,
                      "seg finish exceeds 32 KiB TG SRAM");

        const device uint* meta = seg_meta + size_t(row) * 8u;
        const uint overflow = meta[0];
        const uint hi_base = meta[1];
        uint need = meta[2];
        const uint total_cands = meta[5];
        const uint lo_bins = REFINE_BIN ? meta[6] : LO_BINS_UNIFORM;
        const device uint* src_cands = seg_cands + size_t(row) * size_t(cap_slots);

        if (overflow == 0u) {
            if (tid < lo_bins) {
                atomic_store_explicit(&scratch[tid], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = tid; j < total_cands; j += TG) {
                const uint code = src_cands[j] & CODE_MASK;
                if (code > 0u) {
                    atomic_fetch_add_explicit(&scratch[code - 1u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0u) {
                const uint lbpl = max(1u, lo_bins / 32u);
                uint lcounts[4];
                uint total = 0u;
                for (uint k = 0u; k < lbpl; ++k) {
                    const uint idx = lane * lbpl + k;
                    lcounts[k] = (idx < lo_bins)
                        ? atomic_load_explicit(&scratch[idx], memory_order_relaxed)
                        : 0u;
                    total += lcounts[k];
                }
                uint before = simd_prefix_exclusive_sum(total);
                if (before < need && need <= before + total) {
                    for (uint k = 0u; k < lbpl; ++k) {
                        const uint idx = lane * lbpl + k;
                        if (idx < lo_bins && need <= before + lcounts[k]) {
                            cutoff = hi_base + idx;
                            remaining = need - before;
                            bucket_count = lcounts[k];
                            break;
                        }
                        before += lcounts[k];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint tie_code = (cutoff - hi_base) + 1u;
            need = remaining;
            uint max_tie_pool = visible;
            if (need < bucket_count) {
                uint id_prefix = 0u;
                uint id_need = need;
                const int first_shift = visible > (1u << 18) ? 18 : 9;
                for (int shift = first_shift; shift >= 0; shift -= 9) {
                    if (tid < 512u) atomic_store_explicit(&scratch[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint j = tid; j < total_cands; j += TG) {
                        const uint cand = src_cands[j];
                        const uint id = cand >> CODE_SHIFT;
                        if ((cand & CODE_MASK) == tie_code && (id >> (shift + 9)) == id_prefix) {
                            atomic_fetch_add_explicit(&scratch[(id >> shift) & 511u], 1u,
                                                      memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (group == 0u) {
                        uint counts[16];
                        uint total = 0u;
                        for (uint k = 0u; k < 16u; ++k) {
                            counts[k] = atomic_load_explicit(&scratch[lane * 16u + k],
                                                             memory_order_relaxed);
                            total += counts[k];
                        }
                        uint before = simd_prefix_exclusive_sum(total);
                        if (before < id_need && id_need <= before + total) {
                            for (uint k = 0u; k < 16u; ++k) {
                                if (id_need <= before + counts[k]) {
                                    tie_pool = (id_prefix << 9) | (lane * 16u + k);
                                    remaining = id_need - before;
                                    break;
                                }
                                before += counts[k];
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    id_prefix = tie_pool;
                    id_need = remaining;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                max_tie_pool = id_prefix;
            }

            if (tid == 0u) atomic_store_explicit(&selected_count, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint base = 0u; base < total_cands; base += TG) {
                const uint j = base + tid;
                bool keep = false;
                uint id = 0u;
                if (j < total_cands) {
                    const uint cand = src_cands[j];
                    const uint code = cand & CODE_MASK;
                    id = cand >> CODE_SHIFT;
                    keep = (code < tie_code) || (code == tie_code && id <= max_tie_pool);
                }
                const uint ballot = uint(simd_vote::vote_t(simd_ballot(keep)));
                if (ballot != 0u) {
                    const uint total = popcount(ballot);
                    const uint rank = popcount(ballot & ((1u << lane) - 1u));
                    uint dst_base = 0u;
                    if (lane == 0u) {
                        dst_base = atomic_fetch_add_explicit(&selected_count, total,
                                                             memory_order_relaxed);
                    }
                    const uint base_slot = simd_broadcast_first(dst_base);
                    if (keep) {
                        selected[base_slot + rank] = id;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint val = tid < 512u ? selected[tid] : 0u;
            if (tid < 512u) {
                for (uint size = 2u; size <= 32u; size *= 2u) {
                    const bool dir = (tid & size) == 0u;
                    for (uint stride = size >> 1u; stride != 0u; stride >>= 1u) {
                        const uint partner = simd_shuffle_xor(val, stride);
                        const bool want_min = ((tid & stride) == 0u) == dir;
                        val = want_min ? min(val, partner) : max(val, partner);
                    }
                }
                selected[tid] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint size = 64u; size <= 512u; size *= 2u) {
                for (uint stride = size >> 1u; stride >= 32u; stride >>= 1u) {
                    if (tid < 256u) {
                        const uint left = 2u * tid - (tid & (stride - 1u));
                        const uint right = left + stride;
                        const uint a = selected[left], b = selected[right];
                        const bool asc = (left & size) == 0u;
                        selected[left] = asc ? min(a, b) : max(a, b);
                        selected[right] = asc ? max(a, b) : min(a, b);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (tid < 512u) {
                    uint v = selected[tid];
                    const bool dir = (tid & size) == 0u;
                    for (uint stride = 16u; stride != 0u; stride >>= 1u) {
                        const uint partner = simd_shuffle_xor(v, stride);
                        const bool want_min = ((tid & stride) == 0u) == dir;
                        v = want_min ? min(v, partner) : max(v, partner);
                    }
                    if (size < 512u) selected[tid] = v;
                    else val = v;
                }
                if (size < 512u) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid < 512u) write_pool(tid, val);
            return;
        }

        // Overflow fallback: reduce per-segment low-bit histograms written into seg_cands,
        // then emit ascending pool IDs from contiguous per-thread spans.
        if (tid < lo_bins) {
            uint sum = 0u;
            for (uint s = 0u; s < num_segs; ++s) {
                sum += src_cands[size_t(s) * lo_bins + tid];
            }
            atomic_store_explicit(&scratch[tid], sum, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            const uint lbpl = max(1u, lo_bins / 32u);
            uint lcounts[4];
            uint total = 0u;
            for (uint k = 0u; k < lbpl; ++k) {
                const uint idx = lane * lbpl + k;
                lcounts[k] = (idx < lo_bins)
                    ? atomic_load_explicit(&scratch[idx], memory_order_relaxed)
                    : 0u;
                total += lcounts[k];
            }
            uint before = simd_prefix_exclusive_sum(total);
            if (before < need && need <= before + total) {
                for (uint k = 0u; k < lbpl; ++k) {
                    const uint idx = lane * lbpl + k;
                    if (idx < lo_bins && need <= before + lcounts[k]) {
                        cutoff = hi_base + idx;
                        remaining = need - before;
                        break;
                    }
                    before += lcounts[k];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint prefix = cutoff;
        need = remaining;

        const auto order_key = [](ushort bits) {
            const uint magnitude = bits & 0x7fffu;
            if (magnitude == 0u) return 0x8000u;
            if (magnitude > 0x7f80u) return 0xffffu;
            return (bits & 0x8000u) ? ((~uint(bits)) & 0xffffu) : (uint(bits) | 0x8000u);
        };
        const device bfloat* input = scores + size_t(row) * pools;
        const uint span = (visible + TG - 1u) / TG;
        const uint start = tid * span;
        const uint stop = min(start + span, visible);
        uint ties = 0u, higher = 0u;
        for (uint i = start; i < stop; ++i) {
            const uint key = order_key(as_type<ushort>(input[i]));
            ties += uint(key == prefix);
            higher += uint(key < prefix);
        }
        uint tie_rank = simd_prefix_exclusive_sum(ties);
        if (lane == 31u) ties_before[group] = tie_rank + ties;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            ties_before[lane] = simd_prefix_exclusive_sum(ties_before[lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tie_rank += ties_before[group];
        const uint hits = higher + min(ties, need - min(need, tie_rank));
        uint slot = simd_prefix_exclusive_sum(hits);
        if (lane == 31u) hits_before[group] = slot + hits;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            hits_before[lane] = simd_prefix_exclusive_sum(hits_before[lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        slot += hits_before[group];
        for (uint i = start; i < stop; ++i) {
            const uint key = order_key(as_type<ushort>(input[i]));
            if (key < prefix || (key == prefix && tie_rank++ < need)) {
                write_pool(slot++, i);
            }
        }
        )metal");

    constexpr int hi_bits = 11;
    constexpr int hi_bins = 1 << hi_bits;
    constexpr int tg1 = 512;
    constexpr int tg2 = 512;
    constexpr int cap_slots = 3584;
    const int rows = scores.shape(0);
    const int pools = scores.shape(1);
    const bool refine_bin = force_refine_bin.value_or(radix_refine_bin_enabled());
    const int seg_span_max = (((pools + segs - 1) / segs) + 7) & ~7;
    const mx::Dtype hist_dtype =
        force_hist_dtype.value_or(seg_span_max <= 65535 ? mx::uint16 : mx::uint32);
    const std::array<int32_t, 8> params_host{past, context, rows, segs, cap_slots, pools, 0, 0};
    const Array params(params_host.data(), {8}, mx::int32);
    auto part_hist = seg_hist_kernel(
        {scores, params}, {{rows, segs, hi_bins}}, {hist_dtype},
        {tg1 * segs, rows, 1}, {tg1, 1, 1},
        {{"H", hist_dtype}, {"HI_BITS", hi_bits}, {"TG1", tg1}, {"REFINE_BIN", refine_bin}},
        std::nullopt, false, {})[0];
    auto cap = seg_capture_kernel(
        {scores, params, part_hist},
        {{rows, 8}, {rows, cap_slots}}, {mx::uint32, mx::uint32},
        {tg2 * segs, rows, 1}, {tg2, 1, 1},
        {{"H", hist_dtype}, {"HI_BITS", hi_bits}, {"TG2", tg2}, {"REFINE_BIN", refine_bin}},
        std::nullopt, false, {});
    return seg_finish_kernel(
        {scores, params, cap[0], cap[1]},
        {{rows, output_width}}, {mx::int32},
        {1024, 1, rows}, {1024, 1, 1},
        {{"HI_BITS", hi_bits}, {"REFINE_BIN", refine_bin}},
        std::nullopt, false, {})[0];
}

inline Array radix_wide_f32(const Array& scores, int past, int context,
                            std::optional<bool> force_refine_bin = std::nullopt) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm_prefill_pool_indices_f32", {"scores", "bounds"}, {"ids"}, R"metal(
        constexpr uint TG = 1024u;
        constexpr uint HI_BITS = 11u;
        constexpr uint HI_BINS = 1u << HI_BITS;
        constexpr uint LO_BITS = 16u - HI_BITS;
        constexpr uint LO_BINS_UNIFORM = 1u << LO_BITS;
        constexpr uint LO_MASK_UNIFORM = LO_BINS_UNIFORM - 1u;
        constexpr uint HI_SHARDS = 2u;
        constexpr uint SCRATCH_SIZE = HI_SHARDS * HI_BINS;
        constexpr uint CAND_OFFSET = 512u;
        constexpr uint CAPTURE_CAP = 3072u;
        static_assert(CAND_OFFSET + CAPTURE_CAP <= SCRATCH_SIZE,
                      "f32 prefill candidate table exceeds scratch storage");
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint row = threadgroup_position_in_grid.y;
        const int end = bounds[0] + int(row) + 1;
        const uint pools = uint(scores_shape[1]);
        const uint visible = end >= 4 ? min(uint(end / 4), pools) : 0u;
        const uint top = min(512u, visible);
        const device float* input = scores + size_t(row) * pools;
        device int* out = ids + size_t(row) * 2051u;

        const auto count_bits = [](ulong bits) {
            return popcount(uint(bits)) + popcount(uint(bits >> 32));
        };

        if (top < 512u && tid >= top && tid < 512u) {
            for (uint j = 0u; j < 4u; ++j) out[tid * 4u + j] = -1;
        }
        if (tid < 3u) {
            const int index = (end / 4) * 4 + int(tid);
            out[2048u + tid] = index < end ? index : -1;
        }
        if (top == 0u) return;

        const auto write_pool = [&](uint slot, uint pool) {
            for (uint j = 0u; j < 4u; ++j) {
                const int index = int(pool * 4u + j);
                out[slot * 4u + j] = index < bounds[1] ? index : -1;
            }
        };
        if (visible == top) {
            if (tid < top) write_pool(tid, tid);
            return;
        }

        // Pass 1 uses scratch[4096] as a 2-shard 2048-bin histogram over the upper 16 bits of
        // the monotonic FP32 order key. In capture mode, strict hits go straight into selected[]
        // while cutoff-bin candidates store (pool_id, sub_key) in scratch[512..] and cand_keys[].
        threadgroup atomic_uint scratch[SCRATCH_SIZE];
        threadgroup uint cand_keys[CAPTURE_CAP];
        threadgroup atomic_uint captured_count, selected_count;
        threadgroup uint cutoff, remaining, bucket_count, tie_pool;
        threadgroup uint selected[512];
        threadgroup uint ties_before[32], hits_before[32];
        static_assert(sizeof(scratch) + sizeof(cand_keys) + sizeof(captured_count) +
                      sizeof(selected_count) + 4 * sizeof(uint) + sizeof(selected) +
                      sizeof(ties_before) + sizeof(hits_before) <= 32 * 1024,
                      "wide f32 prefill radix exceeds 32 KiB TG SRAM");

        const auto read_keys4 = [&](uint i, thread uint (&keys)[4]) {
            if (i + 4u <= visible) {
                const auto w0 = uint4(*reinterpret_cast<const device packed_uint4*>(input + i));
                for (uint j = 0u; j < 4u; ++j) keys[j] = glm_prefill_order_key32(w0[j]);
            } else {
                for (uint j = 0u; j < 4u; ++j) {
                    keys[j] = (i + j < visible)
                        ? glm_prefill_order_key32(as_type<uint>(input[i + j]))
                        : 0u;
                }
            }
        };
        const auto add_bin = [&](uint bin, uint limit, uint offset) {
            const uint first = simd_broadcast_first(bin);
            const bool uniform = simd_all(first == bin);
            if (bin < limit && (!uniform || lane == 0u)) {
                atomic_fetch_add_explicit(&scratch[offset + bin],
                                          uniform ? 32u : 1u, memory_order_relaxed);
            }
        };

        for (uint s = 0u; s < SCRATCH_SIZE; s += TG) {
            atomic_store_explicit(&scratch[s + tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint hi_shard_off = (group % HI_SHARDS) * HI_BINS;
        const uint loop_len = (visible + 127u) & ~127u;
        for (uint i = tid * 4u; i < loop_len; i += TG * 4u) {
            uint keys[4];
            read_keys4(i, keys);
            for (uint j = 0u; j < 4u; ++j) {
                const uint hi16 = (i + j < visible) ? (keys[j] >> 16u) : 0x20000u;
                const uint bin = REFINE_BIN ? glm_prefill_hi_bin(hi16) : (hi16 >> LO_BITS);
                add_bin(bin, HI_BINS, hi_shard_off);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr uint BPT = HI_BINS / TG;
        uint counts[BPT];
        uint thread_tot = 0u;
        const uint b0 = tid * BPT;
        for (uint j = 0u; j < BPT; ++j) {
            uint c = 0u;
            for (uint s = 0u; s < HI_SHARDS; ++s) {
                c += atomic_load_explicit(&scratch[s * HI_BINS + b0 + j], memory_order_relaxed);
            }
            counts[j] = c;
            thread_tot += c;
        }
        const uint p_hi = simd_prefix_exclusive_sum(thread_tot);
        if (lane == 31u) hits_before[group] = p_hi + thread_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            hits_before[lane] = simd_prefix_exclusive_sum(hits_before[lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            uint before = hits_before[group] + p_hi;
            for (uint j = 0u; j < BPT; ++j) {
                const uint c = counts[j];
                if (before < top && top <= before + c) {
                    cutoff = b0 + j;
                    remaining = top - before;
                    bucket_count = c;
                }
                before += c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cutoff_bin = cutoff;
        uint hi_base = cutoff_bin << LO_BITS;
        uint lo_mask = LO_MASK_UNIFORM;
        uint lo_bins = LO_BINS_UNIFORM;
        if (REFINE_BIN) {
            glm_prefill_bin_range(cutoff_bin, hi_base, lo_mask, lo_bins);
        }
        const uint hi_end = hi_base + lo_mask;
        const uint hi_base_key = hi_base << 16u;
        uint need = remaining;
        const uint captured_total = bucket_count;
        const bool capture = captured_total <= CAPTURE_CAP;
        const int first_sub_shift = lo_bins <= 4u ? 9 : 18;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (capture) {
            if (tid == 0u) {
                atomic_store_explicit(&captured_count, 0u, memory_order_relaxed);
                atomic_store_explicit(&selected_count, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint i = tid * 4u; i < loop_len; i += TG * 4u) {
                uint keys[4];
                read_keys4(i, keys);
                uint strict_mask = 0u;
                uint cap_mask = 0u;
                for (uint j = 0u; j < 4u; ++j) {
                    if (i + j < visible) {
                        const uint hi16 = keys[j] >> 16u;
                        if (hi16 < hi_base) {
                            strict_mask |= 1u << j;
                        } else if (hi16 <= hi_end) {
                            cap_mask |= 1u << j;
                        }
                    }
                }
                const uint strict_cnt = popcount(strict_mask);
                if (simd_any(strict_cnt != 0u)) {
                    const uint rank = simd_prefix_exclusive_sum(strict_cnt);
                    const uint total = simd_broadcast(rank + strict_cnt, 31u);
                    uint base = 0u;
                    if (lane == 0u) {
                        base = atomic_fetch_add_explicit(&selected_count, total, memory_order_relaxed);
                    }
                    uint slot = simd_broadcast_first(base) + rank;
                    uint m = strict_mask;
                    while (m != 0u) {
                        const uint j = ctz(m);
                        m &= m - 1u;
                        selected[slot++] = i + j;
                    }
                }
                const uint cap_cnt = popcount(cap_mask);
                if (simd_any(cap_cnt != 0u)) {
                    const uint rank = simd_prefix_exclusive_sum(cap_cnt);
                    const uint total = simd_broadcast(rank + cap_cnt, 31u);
                    uint base = 0u;
                    if (lane == 0u) {
                        base = atomic_fetch_add_explicit(&captured_count, total, memory_order_relaxed);
                    }
                    uint slot = simd_broadcast_first(base) + rank;
                    uint m = cap_mask;
                    while (m != 0u) {
                        const uint j = ctz(m);
                        m &= m - 1u;
                        atomic_store_explicit(&scratch[CAND_OFFSET + slot], i + j, memory_order_relaxed);
                        cand_keys[slot] = keys[j] - hi_base_key;
                        ++slot;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Refine the full remaining 17..23 bits of the FP32 order key inside TG SRAM.
            uint sub_prefix = 0u;
            uint sub_need = need;
            for (int shift = first_sub_shift; shift >= 0; shift -= 9) {
                if (tid < 512u) atomic_store_explicit(&scratch[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint j = tid; j < captured_total; j += TG) {
                    const uint sk = cand_keys[j];
                    if ((sk >> (shift + 9)) == sub_prefix) {
                        atomic_fetch_add_explicit(&scratch[(sk >> shift) & 511u], 1u,
                                                  memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (group == 0u) {
                    uint tcounts[16];
                    uint total = 0u;
                    for (uint k = 0u; k < 16u; ++k) {
                        tcounts[k] = atomic_load_explicit(&scratch[lane * 16u + k],
                                                          memory_order_relaxed);
                        total += tcounts[k];
                    }
                    uint before = simd_prefix_exclusive_sum(total);
                    if (before < sub_need && sub_need <= before + total) {
                        for (uint k = 0u; k < 16u; ++k) {
                            if (sub_need <= before + tcounts[k]) {
                                cutoff = (sub_prefix << 9u) | (lane * 16u + k);
                                remaining = sub_need - before;
                                bucket_count = tcounts[k];
                                break;
                            }
                            before += tcounts[k];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                sub_prefix = cutoff;
                sub_need = remaining;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const uint cutoff_sub = sub_prefix;
            need = sub_need;
            const uint tie_total = bucket_count;
            uint max_tie_pool = pools;
            if (need < tie_total) {
                uint id_prefix = 0u;
                uint id_need = need;
                const int first_id_shift = visible > (1u << 18) ? 18 : 9;
                for (int shift = first_id_shift; shift >= 0; shift -= 9) {
                    if (tid < 512u) atomic_store_explicit(&scratch[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint j = tid; j < captured_total; j += TG) {
                        if (cand_keys[j] == cutoff_sub) {
                            const uint id = atomic_load_explicit(&scratch[CAND_OFFSET + j],
                                                                 memory_order_relaxed);
                            if ((id >> (shift + 9)) == id_prefix) {
                                atomic_fetch_add_explicit(&scratch[(id >> shift) & 511u], 1u,
                                                          memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (group == 0u) {
                        uint tcounts[16];
                        uint total = 0u;
                        for (uint k = 0u; k < 16u; ++k) {
                            tcounts[k] = atomic_load_explicit(&scratch[lane * 16u + k],
                                                              memory_order_relaxed);
                            total += tcounts[k];
                        }
                        uint before = simd_prefix_exclusive_sum(total);
                        if (before < id_need && id_need <= before + total) {
                            for (uint k = 0u; k < 16u; ++k) {
                                if (id_need <= before + tcounts[k]) {
                                    tie_pool = (id_prefix << 9u) | (lane * 16u + k);
                                    remaining = id_need - before;
                                    break;
                                }
                                before += tcounts[k];
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    id_prefix = tie_pool;
                    id_need = remaining;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                max_tie_pool = id_prefix;
            }

            for (uint base = 0u; base < captured_total; base += TG) {
                const uint j = base + tid;
                bool keep = false;
                uint id = 0u;
                if (j < captured_total) {
                    const uint sk = cand_keys[j];
                    id = atomic_load_explicit(&scratch[CAND_OFFSET + j], memory_order_relaxed);
                    keep = (sk < cutoff_sub) || (sk == cutoff_sub && id <= max_tie_pool);
                }
                const uint ballot = uint(simd_vote::vote_t(simd_ballot(keep)));
                if (ballot != 0u) {
                    const uint total = popcount(ballot);
                    const uint rank = popcount(ballot & ((1u << lane) - 1u));
                    uint dst_base = 0u;
                    if (lane == 0u) {
                        dst_base = atomic_fetch_add_explicit(&selected_count, total,
                                                             memory_order_relaxed);
                    }
                    const uint base_slot = simd_broadcast_first(dst_base);
                    if (keep) {
                        selected[base_slot + rank] = id;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint val = tid < 512u ? selected[tid] : 0u;
            if (tid < 512u) {
                for (uint size = 2u; size <= 32u; size *= 2u) {
                    const bool dir = (tid & size) == 0u;
                    for (uint stride = size >> 1u; stride != 0u; stride >>= 1u) {
                        const uint partner = simd_shuffle_xor(val, stride);
                        const bool want_min = ((tid & stride) == 0u) == dir;
                        val = want_min ? min(val, partner) : max(val, partner);
                    }
                }
                selected[tid] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint size = 64u; size <= 512u; size *= 2u) {
                for (uint stride = size >> 1u; stride >= 32u; stride >>= 1u) {
                    if (tid < 256u) {
                        const uint left = 2u * tid - (tid & (stride - 1u));
                        const uint right = left + stride;
                        const uint a = selected[left], b = selected[right];
                        const bool asc = (left & size) == 0u;
                        selected[left] = asc ? min(a, b) : max(a, b);
                        selected[right] = asc ? max(a, b) : min(a, b);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (tid < 512u) {
                    uint v = selected[tid];
                    const bool dir = (tid & size) == 0u;
                    for (uint stride = 16u; stride != 0u; stride >>= 1u) {
                        const uint partner = simd_shuffle_xor(v, stride);
                        const bool want_min = ((tid & stride) == 0u) == dir;
                        v = want_min ? min(v, partner) : max(v, partner);
                    }
                    if (size < 512u) selected[tid] = v;
                    else val = v;
                }
                if (size < 512u) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid < 512u) write_pool(tid, val);
            return;
        }

        // Overflow fallback: resolve the exact 32-bit FP32 cutoff key with 9-bit radix passes
        // over device scores, then emit ascending pool IDs from contiguous per-thread spans.
        constexpr uint SUB_BINS = 512u;
        constexpr uint SUB_SHARDS = 4u;
        const uint sub_shard_off = (group % SUB_SHARDS) * SUB_BINS;
        uint sub_prefix = 0u;
        uint sub_need = need;
        for (int shift = first_sub_shift; shift >= 0; shift -= 9) {
            for (uint s = 0u; s < SUB_SHARDS * SUB_BINS; s += TG) {
                atomic_store_explicit(&scratch[s + tid], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid * 4u; i < loop_len; i += TG * 4u) {
                uint keys[4];
                read_keys4(i, keys);
                for (uint j = 0u; j < 4u; ++j) {
                    uint bin = SUB_BINS;
                    if (i + j < visible) {
                        const uint hi16 = keys[j] >> 16u;
                        if (hi16 >= hi_base && hi16 <= hi_end) {
                            const uint sk = keys[j] - hi_base_key;
                            if ((sk >> (shift + 9)) == sub_prefix) {
                                bin = (sk >> shift) & 511u;
                            }
                        }
                    }
                    add_bin(bin, SUB_BINS, sub_shard_off);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0u) {
                uint tcounts[16];
                uint total = 0u;
                for (uint k = 0u; k < 16u; ++k) {
                    uint sum = 0u;
                    for (uint s = 0u; s < SUB_SHARDS; ++s) {
                        sum += atomic_load_explicit(&scratch[s * SUB_BINS + lane * 16u + k],
                                                    memory_order_relaxed);
                    }
                    tcounts[k] = sum;
                    total += sum;
                }
                uint before = simd_prefix_exclusive_sum(total);
                if (before < sub_need && sub_need <= before + total) {
                    for (uint k = 0u; k < 16u; ++k) {
                        if (sub_need <= before + tcounts[k]) {
                            cutoff = (sub_prefix << 9u) | (lane * 16u + k);
                            remaining = sub_need - before;
                            break;
                        }
                        before += tcounts[k];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sub_prefix = cutoff;
            sub_need = remaining;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint prefix = hi_base_key + sub_prefix;
        need = sub_need;

        const uint span = (visible + TG - 1u) / TG;
        const uint start = tid * span;
        const uint stop = min(start + span, visible);
        ulong hits[W], ties[W];
        for (uint w = 0u; w < W; ++w) {
            hits[w] = 0ul;
            ties[w] = 0ul;
        }
        for (uint i = start; i < stop; ++i) {
            const uint key = glm_prefill_order_key32(as_type<uint>(input[i]));
            const uint at = i - start;
            const ulong bit = 1ul << (at & 63u);
            if (key < prefix) hits[at >> 6u] |= bit;
            else if (key == prefix) ties[at >> 6u] |= bit;
        }
        uint tie_count = 0u;
        for (uint w = 0u; w < W; ++w) tie_count += count_bits(ties[w]);
        uint tie_rank = simd_prefix_exclusive_sum(tie_count);
        if (lane == 31u) ties_before[group] = tie_rank + tie_count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            ties_before[lane] = simd_prefix_exclusive_sum(ties_before[lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tie_rank += ties_before[group];
        const uint take = min(tie_count, need - min(need, tie_rank));
        uint drop = tie_count - take;
        for (int w = int(W) - 1; w >= 0 && drop != 0u; --w) {
            while (drop != 0u && ties[w] != 0ul) {
                const uint hi_w = uint(ties[w] >> 32);
                const uint bit = hi_w ? 63u - clz(hi_w) : 31u - clz(uint(ties[w]));
                ties[w] ^= 1ul << bit;
                --drop;
            }
        }
        uint hit_count = 0u;
        for (uint w = 0u; w < W; ++w) {
            hits[w] |= ties[w];
            hit_count += count_bits(hits[w]);
        }
        uint slot = simd_prefix_exclusive_sum(hit_count);
        if (lane == 31u) hits_before[group] = slot + hit_count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            hits_before[lane] = simd_prefix_exclusive_sum(hits_before[lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        slot += hits_before[group];
        for (uint w = 0u; w < W; ++w) {
            ulong bits = hits[w];
            while (bits != 0ul) {
                const uint lo_w = uint(bits);
                const uint bit = lo_w ? ctz(lo_w) : 32u + ctz(uint(bits >> 32));
                write_pool(slot, start + w * 64u + bit);
                bits &= bits - 1ul;
                ++slot;
            }
        }
        )metal",
        prefill_bin_header());
    const int rows = scores.shape(0);
    const bool refine_bin = force_refine_bin.value_or(radix_refine_bin_enabled());
    const std::array<int32_t, 8> bounds_host{past, context, 0, 0, 0, 0, 0, 0};
    return kernel({scores, Array(bounds_host.data(), {8}, mx::int32)}, {{rows, output_width}},
                  {mx::int32}, {1024, rows, 1}, {1024, 1, 1},
                  {{"W", words_for(scores.shape(1))}, {"REFINE_BIN", refine_bin}},
                  std::nullopt, false, {})[0];
}

inline Array radix_segmented_f32(const Array& scores, int past, int context, int segs,
                                 std::optional<mx::Dtype> force_hist_dtype = std::nullopt,
                                 std::optional<bool> force_refine_bin = std::nullopt) {
    static const auto seg_hist_kernel = vf::metal_kernel(
        "vf_glm_prefill_radix_seg_hist_f32",
        {"scores", "params"}, {"part_hist"},
        R"metal(
        constexpr uint TG = TG1;
        constexpr uint HI_BINS = 1u << HI_BITS;
        constexpr uint LO_BITS = 16u - HI_BITS;
        constexpr uint SHARDS = HI_BINS <= 1024u ? 4u : 2u;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint seg = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const int past = params[0];
        const uint num_rows = uint(params[2]);
        const uint num_segs = uint(params[3]);
        if (row >= num_rows || seg >= num_segs) return;

        const int end = past + int(row) + 1;
        const uint pools = uint(scores_shape[1]);
        const uint visible = end >= 4 ? min(uint(end / 4), pools) : 0u;
        if (visible <= 512u) return;

        const uint seg_span = (((visible + num_segs - 1u) / num_segs) + 7u) & ~7u;
        const uint seg_start = min(seg * seg_span, visible);
        const uint seg_stop = min(seg_start + seg_span, visible);
        const device float* input = scores + size_t(row) * pools;
        device H* dst = part_hist + (size_t(row) * size_t(num_segs) + size_t(seg)) * HI_BINS;

        if (seg_start >= seg_stop) {
            for (uint b = tid; b < HI_BINS; b += TG) dst[b] = H(0);
            return;
        }

        threadgroup atomic_uint local_hist[SHARDS * HI_BINS];
        static_assert(sizeof(local_hist) <= 32 * 1024, "seg hist f32 exceeds 32 KiB TG SRAM");
        for (uint i = tid; i < SHARDS * HI_BINS; i += TG) {
            atomic_store_explicit(&local_hist[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint shard_off = (group % SHARDS) * HI_BINS;
        const auto add_bin = [&](uint bin) {
            const uint first = simd_broadcast_first(bin);
            const bool uniform = simd_all(first == bin);
            if (bin < HI_BINS && (!uniform || lane == 0u)) {
                atomic_fetch_add_explicit(&local_hist[shard_off + bin],
                                          uniform ? 32u : 1u, memory_order_relaxed);
            }
        };

        const uint seg_len = seg_stop - seg_start;
        const uint loop_len = (seg_len + 127u) & ~127u;
        for (uint off = tid * 4u; off < loop_len; off += TG * 4u) {
            const uint i = seg_start + off;
            uint hi16[4];
            if (i + 4u <= seg_stop) {
                const auto w0 = uint4(*reinterpret_cast<const device packed_uint4*>(input + i));
                for (uint j = 0u; j < 4u; ++j) hi16[j] = glm_prefill_order_key32(w0[j]) >> 16u;
            } else {
                for (uint j = 0u; j < 4u; ++j) {
                    hi16[j] = (i + j < seg_stop)
                        ? (glm_prefill_order_key32(as_type<uint>(input[i + j])) >> 16u)
                        : 0x20000u;
                }
            }
            for (uint j = 0u; j < 4u; ++j) {
                add_bin(REFINE_BIN ? glm_prefill_hi_bin(hi16[j]) : (hi16[j] >> LO_BITS));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = tid; b < HI_BINS; b += TG) {
            uint sum = 0u;
            for (uint s = 0u; s < SHARDS; ++s) {
                sum += atomic_load_explicit(&local_hist[s * HI_BINS + b], memory_order_relaxed);
            }
            dst[b] = H(sum);
        }
        )metal",
        prefill_bin_header());

    static const auto seg_capture_kernel = vf::metal_kernel(
        "vf_glm_prefill_radix_seg_capture_f32",
        {"scores", "params", "part_hist"}, {"seg_meta", "seg_cands"},
        R"metal(
        constexpr uint TG = TG2;
        constexpr uint HI_BINS = 1u << HI_BITS;
        constexpr uint LO_BITS = 16u - HI_BITS;
        constexpr uint LO_BINS_UNIFORM = 1u << LO_BITS;
        constexpr uint LO_MASK_UNIFORM = LO_BINS_UNIFORM - 1u;
        constexpr uint BPT = HI_BINS / TG;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint seg = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const int past = params[0];
        const uint num_rows = uint(params[2]);
        const uint num_segs = uint(params[3]);
        const uint cap_slots = uint(params[4]);
        if (row >= num_rows || seg >= num_segs) return;

        const int end = past + int(row) + 1;
        const uint pools = uint(scores_shape[1]);
        const uint visible = end >= 4 ? min(uint(end / 4), pools) : 0u;
        const uint top = min(512u, visible);
        if (visible <= 512u) return;

        const device H* row_hist = part_hist + size_t(row) * size_t(num_segs) * HI_BINS;

        threadgroup uint sg_vals[32];
        threadgroup uint tg_cutoff_bin, tg_need, tg_bucket_cnt, tg_strict_tot;
        threadgroup atomic_uint local_cnt;

        const auto tg_excl_scan = [&](uint v) -> uint {
            const uint p = simd_prefix_exclusive_sum(v);
            if (lane == 31u) sg_vals[group] = p + v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0u) {
                const uint n_sg = TG / 32u;
                const uint x = lane < n_sg ? sg_vals[lane] : 0u;
                sg_vals[lane] = simd_prefix_exclusive_sum(x);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint rank = sg_vals[group] + p;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return rank;
        };
        const auto tg_sum = [&](uint v) -> uint {
            const uint s = simd_sum(v);
            if (lane == 0u) sg_vals[group] = s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0u) {
                const uint n_sg = TG / 32u;
                const uint x = lane < n_sg ? sg_vals[lane] : 0u;
                sg_vals[0] = simd_sum(x);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint res = sg_vals[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return res;
        };

        uint tot_b[BPT], pre_b[BPT], my_b[BPT];
        uint thread_tot = 0u;
        for (uint j = 0u; j < BPT; ++j) {
            tot_b[j] = 0u;
            pre_b[j] = 0u;
            my_b[j] = 0u;
        }
        const uint b0 = tid * BPT;
        for (uint s = 0u; s < num_segs; ++s) {
            const device H* sh = row_hist + size_t(s) * HI_BINS + b0;
            for (uint j = 0u; j < BPT; ++j) {
                const uint c = uint(sh[j]);
                tot_b[j] += c;
                if (s < seg) pre_b[j] += c;
                if (s == seg) my_b[j] = c;
            }
        }
        for (uint j = 0u; j < BPT; ++j) thread_tot += tot_b[j];
        const uint before0 = tg_excl_scan(thread_tot);
        {
            uint bef = before0;
            for (uint j = 0u; j < BPT; ++j) {
                const uint c = tot_b[j];
                if (bef < top && top <= bef + c) {
                    tg_cutoff_bin = b0 + j;
                    tg_need = top - bef;
                    tg_bucket_cnt = c;
                    tg_strict_tot = bef;
                }
                bef += c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cutoff_bin = tg_cutoff_bin;
        const uint need = tg_need;
        const uint bucket_cnt = tg_bucket_cnt;
        const uint strict_tot = tg_strict_tot;
        const uint total_cands = strict_tot + bucket_cnt;
        const bool overflow = total_cands > cap_slots;
        uint hi_base = cutoff_bin << LO_BITS;
        uint lo_mask = LO_MASK_UNIFORM;
        uint lo_bins = LO_BINS_UNIFORM;
        if (REFINE_BIN) {
            glm_prefill_bin_range(cutoff_bin, hi_base, lo_mask, lo_bins);
        }
        const uint hi_end = hi_base + lo_mask;

        if (seg == 0u && tid == 0u) {
            device uint* meta = seg_meta + size_t(row) * 8u;
            meta[0] = overflow ? 1u : 0u;
            meta[1] = hi_base;
            meta[2] = need;
            meta[3] = strict_tot;
            meta[4] = bucket_cnt;
            meta[5] = total_cands;
            meta[6] = lo_bins;
            meta[7] = hi_end;
        }
        if (overflow) return;

        uint p_cands = 0u, m_cands = 0u;
        for (uint j = 0u; j < BPT; ++j) {
            if (b0 + j <= cutoff_bin) {
                p_cands += pre_b[j];
                m_cands += my_b[j];
            }
        }
        const uint seg_pre_cands = tg_sum(p_cands);
        const uint seg_my_cands = tg_sum(m_cands);
        const uint seg_span = (((visible + num_segs - 1u) / num_segs) + 7u) & ~7u;
        const uint seg_start = min(seg * seg_span, visible);
        const uint seg_stop = min(seg_start + seg_span, visible);
        if (seg_my_cands == 0u || seg_start >= seg_stop) return;

        const device float* input = scores + size_t(row) * pools;
        device uint* dst_cands = seg_cands + size_t(row) * size_t(cap_slots) * 2u;

        if (tid == 0u) atomic_store_explicit(&local_cnt, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint seg_len = seg_stop - seg_start;
        const uint loop_len = (seg_len + 127u) & ~127u;
        for (uint off = tid * 4u; off < loop_len; off += TG * 4u) {
            const uint i = seg_start + off;
            uint keys[4];
            if (i + 4u <= seg_stop) {
                const auto w0 = uint4(*reinterpret_cast<const device packed_uint4*>(input + i));
                for (uint j = 0u; j < 4u; ++j) keys[j] = glm_prefill_order_key32(w0[j]);
            } else {
                for (uint j = 0u; j < 4u; ++j) {
                    keys[j] = (i + j < seg_stop)
                        ? glm_prefill_order_key32(as_type<uint>(input[i + j]))
                        : 0u;
                }
            }
            uint cap_mask = 0u;
            for (uint j = 0u; j < 4u; ++j) {
                if (i + j < seg_stop && (keys[j] >> 16u) <= hi_end) {
                    cap_mask |= 1u << j;
                }
            }
            const uint cnt = popcount(cap_mask);
            if (simd_any(cnt != 0u)) {
                const uint rank = simd_prefix_exclusive_sum(cnt);
                const uint total = simd_broadcast(rank + cnt, 31u);
                uint base = 0u;
                if (lane == 0u) {
                    base = atomic_fetch_add_explicit(&local_cnt, total, memory_order_relaxed);
                }
                uint slot = seg_pre_cands + simd_broadcast_first(base) + rank;
                uint m = cap_mask;
                while (m != 0u) {
                    const uint j = ctz(m);
                    m &= m - 1u;
                    dst_cands[slot * 2u + 0u] = i + j;
                    dst_cands[slot * 2u + 1u] = keys[j];
                    ++slot;
                }
            }
        }
        )metal",
        prefill_bin_header());

    static const auto seg_finish_kernel = vf::metal_kernel(
        "vf_glm_prefill_radix_seg_finish_f32",
        {"scores", "params", "seg_meta", "seg_cands"}, {"ids"},
        R"metal(
        constexpr uint TG = 1024u;
        constexpr uint SUB_BINS = 512u;
        constexpr uint SUB_SHARDS = 4u;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint row = threadgroup_position_in_grid.z;
        const int past = params[0];
        const int context = params[1];
        const uint num_rows = uint(params[2]);
        const uint cap_slots = uint(params[4]);
        if (row >= num_rows) return;

        const int end = past + int(row) + 1;
        const uint pools = uint(scores_shape[1]);
        const uint visible = end >= 4 ? min(uint(end / 4), pools) : 0u;
        const uint top = min(512u, visible);
        device int* out = ids + size_t(row) * 2051u;

        if (top < 512u && tid >= top && tid < 512u) {
            for (uint j = 0u; j < 4u; ++j) out[tid * 4u + j] = -1;
        }
        if (tid < 3u) {
            const int tail = (end / 4) * 4 + int(tid);
            out[2048u + tid] = tail < end ? tail : -1;
        }
        if (top == 0u) return;

        const auto write_pool = [&](uint slot, uint pool) {
            for (uint j = 0u; j < 4u; ++j) {
                const int index = int(pool * 4u + j);
                out[slot * 4u + j] = index < context ? index : -1;
            }
        };
        if (visible == top) {
            if (tid < top) write_pool(tid, tid);
            return;
        }

        threadgroup atomic_uint scratch[SUB_SHARDS * SUB_BINS];
        threadgroup atomic_uint selected_count;
        threadgroup uint selected[512];
        threadgroup uint ties_before[32], hits_before[32];
        threadgroup uint cutoff, remaining, bucket_count, tie_pool;
        static_assert(sizeof(scratch) + sizeof(selected_count) + sizeof(selected) +
                      sizeof(ties_before) + sizeof(hits_before) + 4 * sizeof(uint) <= 32 * 1024,
                      "seg finish f32 exceeds 32 KiB TG SRAM");

        const device uint* meta = seg_meta + size_t(row) * 8u;
        const uint overflow = meta[0];
        const uint hi_base = meta[1];
        uint need = meta[2];
        const uint total_cands = meta[5];
        const uint lo_bins = meta[6];
        const uint hi_end = meta[7];
        const uint hi_base_key = hi_base << 16u;
        const int first_sub_shift = lo_bins <= 4u ? 9 : 18;
        const device uint* src_cands = seg_cands + size_t(row) * size_t(cap_slots) * 2u;

        if (overflow == 0u) {
            uint sub_prefix = 0u;
            uint sub_need = need;
            for (int shift = first_sub_shift; shift >= 0; shift -= 9) {
                if (tid < 512u) atomic_store_explicit(&scratch[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint j = tid; j < total_cands; j += TG) {
                    const uint key32 = src_cands[j * 2u + 1u];
                    if (key32 >= hi_base_key) {
                        const uint sk = key32 - hi_base_key;
                        if ((sk >> (shift + 9)) == sub_prefix) {
                            atomic_fetch_add_explicit(&scratch[(sk >> shift) & 511u], 1u,
                                                      memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (group == 0u) {
                    uint counts[16];
                    uint total = 0u;
                    for (uint k = 0u; k < 16u; ++k) {
                        counts[k] = atomic_load_explicit(&scratch[lane * 16u + k],
                                                         memory_order_relaxed);
                        total += counts[k];
                    }
                    uint before = simd_prefix_exclusive_sum(total);
                    if (before < sub_need && sub_need <= before + total) {
                        for (uint k = 0u; k < 16u; ++k) {
                            if (sub_need <= before + counts[k]) {
                                cutoff = (sub_prefix << 9u) | (lane * 16u + k);
                                remaining = sub_need - before;
                                bucket_count = counts[k];
                                break;
                            }
                            before += counts[k];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                sub_prefix = cutoff;
                sub_need = remaining;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const uint cutoff_key32 = hi_base_key + sub_prefix;
            need = sub_need;
            const uint tie_total = bucket_count;
            uint max_tie_pool = visible;
            if (need < tie_total) {
                uint id_prefix = 0u;
                uint id_need = need;
                const int first_id_shift = visible > (1u << 18) ? 18 : 9;
                for (int shift = first_id_shift; shift >= 0; shift -= 9) {
                    if (tid < 512u) atomic_store_explicit(&scratch[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint j = tid; j < total_cands; j += TG) {
                        if (src_cands[j * 2u + 1u] == cutoff_key32) {
                            const uint id = src_cands[j * 2u + 0u];
                            if ((id >> (shift + 9)) == id_prefix) {
                                atomic_fetch_add_explicit(&scratch[(id >> shift) & 511u], 1u,
                                                          memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (group == 0u) {
                        uint counts[16];
                        uint total = 0u;
                        for (uint k = 0u; k < 16u; ++k) {
                            counts[k] = atomic_load_explicit(&scratch[lane * 16u + k],
                                                             memory_order_relaxed);
                            total += counts[k];
                        }
                        uint before = simd_prefix_exclusive_sum(total);
                        if (before < id_need && id_need <= before + total) {
                            for (uint k = 0u; k < 16u; ++k) {
                                if (id_need <= before + counts[k]) {
                                    tie_pool = (id_prefix << 9u) | (lane * 16u + k);
                                    remaining = id_need - before;
                                    break;
                                }
                                before += counts[k];
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    id_prefix = tie_pool;
                    id_need = remaining;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                max_tie_pool = id_prefix;
            }

            if (tid == 0u) atomic_store_explicit(&selected_count, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint base = 0u; base < total_cands; base += TG) {
                const uint j = base + tid;
                bool keep = false;
                uint id = 0u;
                if (j < total_cands) {
                    id = src_cands[j * 2u + 0u];
                    const uint key32 = src_cands[j * 2u + 1u];
                    keep = (key32 < cutoff_key32) || (key32 == cutoff_key32 && id <= max_tie_pool);
                }
                const uint ballot = uint(simd_vote::vote_t(simd_ballot(keep)));
                if (ballot != 0u) {
                    const uint total = popcount(ballot);
                    const uint rank = popcount(ballot & ((1u << lane) - 1u));
                    uint dst_base = 0u;
                    if (lane == 0u) {
                        dst_base = atomic_fetch_add_explicit(&selected_count, total,
                                                             memory_order_relaxed);
                    }
                    const uint base_slot = simd_broadcast_first(dst_base);
                    if (keep) {
                        selected[base_slot + rank] = id;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint val = tid < 512u ? selected[tid] : 0u;
            if (tid < 512u) {
                for (uint size = 2u; size <= 32u; size *= 2u) {
                    const bool dir = (tid & size) == 0u;
                    for (uint stride = size >> 1u; stride != 0u; stride >>= 1u) {
                        const uint partner = simd_shuffle_xor(val, stride);
                        const bool want_min = ((tid & stride) == 0u) == dir;
                        val = want_min ? min(val, partner) : max(val, partner);
                    }
                }
                selected[tid] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint size = 64u; size <= 512u; size *= 2u) {
                for (uint stride = size >> 1u; stride >= 32u; stride >>= 1u) {
                    if (tid < 256u) {
                        const uint left = 2u * tid - (tid & (stride - 1u));
                        const uint right = left + stride;
                        const uint a = selected[left], b = selected[right];
                        const bool asc = (left & size) == 0u;
                        selected[left] = asc ? min(a, b) : max(a, b);
                        selected[right] = asc ? max(a, b) : min(a, b);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (tid < 512u) {
                    uint v = selected[tid];
                    const bool dir = (tid & size) == 0u;
                    for (uint stride = 16u; stride != 0u; stride >>= 1u) {
                        const uint partner = simd_shuffle_xor(v, stride);
                        const bool want_min = ((tid & stride) == 0u) == dir;
                        v = want_min ? min(v, partner) : max(v, partner);
                    }
                    if (size < 512u) selected[tid] = v;
                    else val = v;
                }
                if (size < 512u) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid < 512u) write_pool(tid, val);
            return;
        }

        // Overflow fallback: resolve the exact 32-bit FP32 cutoff key across device scores,
        // then emit ascending pool IDs from contiguous per-thread spans.
        const device float* input = scores + size_t(row) * pools;
        const uint sub_shard_off = (group % SUB_SHARDS) * SUB_BINS;
        const uint loop_len = (visible + 127u) & ~127u;
        const auto add_sub = [&](uint bin) {
            const uint first = simd_broadcast_first(bin);
            const bool uniform = simd_all(first == bin);
            if (bin < SUB_BINS && (!uniform || lane == 0u)) {
                atomic_fetch_add_explicit(&scratch[sub_shard_off + bin],
                                          uniform ? 32u : 1u, memory_order_relaxed);
            }
        };
        uint sub_prefix = 0u;
        uint sub_need = need;
        for (int shift = first_sub_shift; shift >= 0; shift -= 9) {
            for (uint s = 0u; s < SUB_SHARDS * SUB_BINS; s += TG) {
                atomic_store_explicit(&scratch[s + tid], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid * 4u; i < loop_len; i += TG * 4u) {
                uint keys[4];
                if (i + 4u <= visible) {
                    const auto w0 = uint4(*reinterpret_cast<const device packed_uint4*>(input + i));
                    for (uint j = 0u; j < 4u; ++j) keys[j] = glm_prefill_order_key32(w0[j]);
                } else {
                    for (uint j = 0u; j < 4u; ++j) {
                        keys[j] = (i + j < visible)
                            ? glm_prefill_order_key32(as_type<uint>(input[i + j]))
                            : 0u;
                    }
                }
                for (uint j = 0u; j < 4u; ++j) {
                    uint bin = SUB_BINS;
                    if (i + j < visible) {
                        const uint hi16 = keys[j] >> 16u;
                        if (hi16 >= hi_base && hi16 <= hi_end) {
                            const uint sk = keys[j] - hi_base_key;
                            if ((sk >> (shift + 9)) == sub_prefix) {
                                bin = (sk >> shift) & 511u;
                            }
                        }
                    }
                    add_sub(bin);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0u) {
                uint counts[16];
                uint total = 0u;
                for (uint k = 0u; k < 16u; ++k) {
                    uint sum = 0u;
                    for (uint s = 0u; s < SUB_SHARDS; ++s) {
                        sum += atomic_load_explicit(&scratch[s * SUB_BINS + lane * 16u + k],
                                                    memory_order_relaxed);
                    }
                    counts[k] = sum;
                    total += sum;
                }
                uint before = simd_prefix_exclusive_sum(total);
                if (before < sub_need && sub_need <= before + total) {
                    for (uint k = 0u; k < 16u; ++k) {
                        if (sub_need <= before + counts[k]) {
                            cutoff = (sub_prefix << 9u) | (lane * 16u + k);
                            remaining = sub_need - before;
                            break;
                        }
                        before += counts[k];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sub_prefix = cutoff;
            sub_need = remaining;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint prefix = hi_base_key + sub_prefix;
        need = sub_need;

        const uint span = (visible + TG - 1u) / TG;
        const uint start = tid * span;
        const uint stop = min(start + span, visible);
        uint ties = 0u, higher = 0u;
        for (uint i = start; i < stop; ++i) {
            const uint key = glm_prefill_order_key32(as_type<uint>(input[i]));
            ties += uint(key == prefix);
            higher += uint(key < prefix);
        }
        uint tie_rank = simd_prefix_exclusive_sum(ties);
        if (lane == 31u) ties_before[group] = tie_rank + ties;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            ties_before[lane] = simd_prefix_exclusive_sum(ties_before[lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tie_rank += ties_before[group];
        const uint hits = higher + min(ties, need - min(need, tie_rank));
        uint slot = simd_prefix_exclusive_sum(hits);
        if (lane == 31u) hits_before[group] = slot + hits;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            hits_before[lane] = simd_prefix_exclusive_sum(hits_before[lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        slot += hits_before[group];
        for (uint i = start; i < stop; ++i) {
            const uint key = glm_prefill_order_key32(as_type<uint>(input[i]));
            if (key < prefix || (key == prefix && tie_rank++ < need)) {
                write_pool(slot++, i);
            }
        }
        )metal",
        prefill_bin_header());

    constexpr int hi_bits = 11;
    constexpr int hi_bins = 1 << hi_bits;
    constexpr int tg1 = 512;
    constexpr int tg2 = 512;
    constexpr int cap_slots = 3584;
    const int rows = scores.shape(0);
    const int pools = scores.shape(1);
    const bool refine_bin = force_refine_bin.value_or(radix_refine_bin_enabled());
    const int seg_span_max = (((pools + segs - 1) / segs) + 7) & ~7;
    const mx::Dtype hist_dtype =
        force_hist_dtype.value_or(seg_span_max <= 65535 ? mx::uint16 : mx::uint32);
    const std::array<int32_t, 8> params_host{past, context, rows, segs, cap_slots, pools, 0, 0};
    const Array params(params_host.data(), {8}, mx::int32);
    auto part_hist = seg_hist_kernel(
        {scores, params}, {{rows, segs, hi_bins}}, {hist_dtype},
        {tg1 * segs, rows, 1}, {tg1, 1, 1},
        {{"H", hist_dtype}, {"HI_BITS", hi_bits}, {"TG1", tg1}, {"REFINE_BIN", refine_bin}},
        std::nullopt, false, {})[0];
    auto cap = seg_capture_kernel(
        {scores, params, part_hist},
        {{rows, 8}, {rows, cap_slots, 2}}, {mx::uint32, mx::uint32},
        {tg2 * segs, rows, 1}, {tg2, 1, 1},
        {{"H", hist_dtype}, {"HI_BITS", hi_bits}, {"TG2", tg2}, {"REFINE_BIN", refine_bin}},
        std::nullopt, false, {});
    return seg_finish_kernel(
        {scores, params, cap[0], cap[1]},
        {{rows, output_width}}, {mx::int32},
        {1024, 1, rows}, {1024, 1, 1},
        {}, std::nullopt, false, {})[0];
}

inline Array radix_wide(const Array& scores, int past, int context,
                        std::optional<bool> force_refine_bin = std::nullopt) {
    if (scores.dtype() == mx::float32) {
        return radix_wide_f32(scores, past, context, force_refine_bin);
    }
    return radix_wide_bf16(scores, past, context, force_refine_bin);
}

inline Array radix_segmented(const Array& scores, int past, int context, int segs,
                             std::optional<mx::Dtype> force_hist_dtype = std::nullopt,
                             std::optional<bool> force_refine_bin = std::nullopt) {
    if (scores.dtype() == mx::float32) {
        return radix_segmented_f32(scores, past, context, segs, force_hist_dtype, force_refine_bin);
    }
    return radix_segmented_bf16(scores, past, context, segs, force_hist_dtype, force_refine_bin);
}

inline Array radix(const Array& scores, int past, int context) {
    if (scores.dtype() == mx::bfloat16 && !radix_v2_enabled()) {
        return radix_v1(scores, past, context);
    }
    const int rows = scores.shape(0);
    const int pools = scores.shape(1);
    if (rows <= seg_max_rows && pools >= seg_min_pools) {
        return radix_segmented(scores, past, context, seg_count_for(rows));
    }
    return radix_wide(scores, past, context);
}

inline thread_local uint64_t calls = 0;

// Pre-compile all selector PSOs with device-guarded (numel >= 8) inputs without modifying `calls`.
inline void prewarm() {
    if (mx::default_device() != mx::Device::gpu) {
        return;
    }
    const auto stream = vf::new_stream(mx::default_device());
    const mx::StreamContext scope(stream);
    const bool refine = radix_refine_bin_enabled();
    std::vector<Array> out;
    for (const mx::Dtype dtype : {mx::bfloat16, mx::float32}) {
        const auto dummy = mx::zeros({1, 8}, dtype);
        out.push_back(radix_wide(dummy, 0, 8, refine));
        out.push_back(radix_segmented(dummy, 0, 8, 2, mx::uint16, refine));
        out.push_back(radix_segmented(dummy, 0, 8, 2, mx::uint32, refine));
    }
    mx::eval(out);
}

inline bool probe() {
    try {
        const auto stream = vf::new_stream(mx::default_device());
        const mx::StreamContext scope(stream);
        constexpr int rows = 8;
        // Cover 1, 2 and 4 words (up to 1M tokens), signed zeros, all NaN, BF16-colliding
        // FP32 scores, and all ties across both the wide and narrow segmented paths.
        for (const mx::Dtype dtype : {mx::bfloat16, mx::float32}) {
            const auto neg_zero = Array(-0.0f, dtype);
            const auto pos_zero = Array(0.0f, dtype);
            const auto qnan = Array(std::numeric_limits<float>::quiet_NaN(), dtype);
            const auto pos_inf = Array(std::numeric_limits<float>::infinity(), dtype);
            for (const auto [pools, past] : {std::pair{40000, 2037}, std::pair{40000, 158799},
                                             std::pair{100000, 399990}, std::pair{262144, 1048568}}) {
                const auto ids = mx::arange(pools, mx::int32);
                auto end = mx::arange(past + 1, past + rows + 1, mx::int32);
                auto mixed = dtype == mx::float32
                    ? mx::subtract(Array(-1.0f, mx::float32),
                                   mx::multiply(mx::astype(ids, mx::float32), Array(1e-7f, mx::float32)))
                    : mx::astype(mx::remainder(ids, Array(37)) - 18, mx::bfloat16);
                auto signed_zeros = mx::where(mx::remainder(ids, Array(2)) == 0, neg_zero, pos_zero);
                auto all_tie = mx::zeros({pools}, dtype);
                auto row_idx = mx::expand_dims(mx::arange(rows, mx::int32), 1);
                auto scores = mx::where(row_idx == 0, mixed,
                              mx::where(row_idx == 1, signed_zeros,
                              mx::where(row_idx == 2, all_tie,
                              mx::where(mx::expand_dims(mx::remainder(end, Array(2)) == 0, 1),
                                        all_tie, mixed))));
                scores = mx::where(ids < mx::expand_dims(mx::floor_divide(end, Array(width)), 1),
                                   scores, pos_inf);
                const auto ref = stock(scores, past, past + rows);
                if (!mx::array_equal(radix_wide(scores, past, past + rows), ref).item<bool>()) {
                    return false;
                }
                if (pools >= seg_min_pools &&
                    !mx::array_equal(radix_segmented(scores, past, past + rows, seg_count_for(rows)),
                                     ref).item<bool>()) {
                    return false;
                }
            }
            // Full-visibility all-NaN check across both wide and segmented paths.
            {
                constexpr int nan_pools = 65536;
                const int nan_past = nan_pools * width - 1;
                const auto all_nan = mx::full({1, nan_pools}, qnan);
                const auto ref = stock(all_nan, nan_past, nan_past + 1);
                if (!mx::array_equal(radix_wide(all_nan, nan_past, nan_past + 1), ref).item<bool>() ||
                    !mx::array_equal(radix_segmented(all_nan, nan_past, nan_past + 1,
                                                     seg_count_for(1)), ref).item<bool>()) {
                    return false;
                }
            }
        }
        prewarm();
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

inline std::optional<Array> try_select(
    const Array& scores, int past, int rows, int pools, int pool_width, int pool_budget, int context) {
    const auto* flag = std::getenv("VESPERFORGE_GLM_PREFILL_FAST_SELECT");
    if ((flag && std::string_view(flag) == "0") || mx::default_device() != mx::Device::gpu ||
        pool_width != width || pool_budget != budget || rows < 1 || rows > 2048 ||
        pools < budget || pools > max_radix_pools || scores.shape() != mx::Shape{rows, pools} ||
        (scores.dtype() != mx::bfloat16 && scores.dtype() != mx::float32) || past < 0 ||
        past >= std::numeric_limits<int>::max() - rows) {
        return std::nullopt;
    }
    static const bool available = probe();
    if (!available) {
        return std::nullopt;
    }
    ++calls;
    return radix(scores, past, context);
}

} // namespace vf::glm_prefill_select
