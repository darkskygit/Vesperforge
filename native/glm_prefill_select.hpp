#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "text_weights.hpp"

#include <cstdlib>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>

namespace vf::glm_prefill_select {

inline constexpr int budget = 512;
inline constexpr int width = 4;
inline constexpr int output_width = budget * width + width - 1;

// Same fallback expression as glm53::select_long_nax, starting at its BF16
// negative scores. Kept here because glm53.hpp calls into this header.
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

inline int words_for(int pools) {
    int words = 1;
    while (words * 64 * 1024 < pools) {
        words *= 2;
    }
    return words;
}

inline Array radix(const Array& scores, int past, int context) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm_prefill_pool_indices", {"scores", "bounds"}, {"ids"}, R"metal(
        constexpr uint TG = 1024, bins = 256, shards = 4;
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

        const auto order_key = [](bfloat value) {
            const ushort bits = as_type<ushort>(value);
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

        threadgroup atomic_uint histogram[shards * bins];
        threadgroup uint cutoff, remaining;
        threadgroup uint ties_before[32], hits_before[32];
        uint prefix = 0, need = top;
        if (visible > top) {
            for (int shift = 8; shift >= 0; shift -= 8) {
                atomic_store_explicit(&histogram[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                // Coalesced reads in both passes. Spread colliding bins across
                // shards and count a uniform SIMD group with one atomic.
                for (uint base = 0; base < visible; base += TG) {
                    const uint i = base + tid;
                    uint bin = bins;
                    if (i < visible) {
                        const uint key = order_key(input[i]);
                        if (shift == 8 || (key >> 8) == (prefix >> 8)) {
                            bin = (key >> shift) & 255u;
                        }
                    }
                    const uint first = simd_broadcast_first(bin);
                    const bool uniform = simd_all(first == bin);
                    if (bin < bins && (!uniform || lane == 0)) {
                        const uint shard = group % shards;
                        atomic_fetch_add_explicit(&histogram[shard * bins + bin],
                                                  uniform ? 32u : 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (group == 0) {
                    uint values[8];
                    uint total = 0;
                    for (uint j = 0; j < 8; ++j) {
                        const uint bin = lane * 8 + j;
                        uint count = 0;
                        for (uint s = 0; s < shards; ++s) {
                            count += atomic_load_explicit(&histogram[s * bins + bin],
                                                          memory_order_relaxed);
                        }
                        values[j] = count;
                        total += count;
                    }
                    uint before = simd_prefix_exclusive_sum(total);
                    if (before < need && need <= before + total) {
                        for (uint j = 0; j < 8; ++j) {
                            if (need <= before + values[j]) {
                                cutoff = prefix | ((lane * 8 + j) << shift);
                                remaining = need - before;
                                break;
                            }
                            before += values[j];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                prefix = cutoff;
                need = remaining;
            }
        }

        // Contiguous segments make both exclusive scans follow ascending IDs.
        // At 65,536 pools each thread owns at most 64 bits per mask.
        // Each thread owns `span` consecutive pools (at most 64 * W), one bit
        // each in W 64-bit words.
        const uint span = (visible + TG - 1) / TG;
        const uint start = tid * span;
        const uint stop = min(start + span, visible);
        ulong hits[W], ties[W];
        for (uint w = 0; w < W; ++w) {
            hits[w] = 0;
            ties[w] = 0;
        }
        for (uint i = start; i < stop; ++i) {
            const uint key = order_key(input[i]);
            const uint at = i - start;
            const ulong bit = 1ul << (at % 64);
            if (visible == top || key < prefix) hits[at / 64] |= bit;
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
        // Drop high tie bits to keep the lowest pool IDs at the cutoff.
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
                const int pool = int(start + w * 64 + bit);
                for (int j = 0; j < 4; ++j) {
                    const int index = pool * 4 + j;
                    out[slot * 4 + j] = index < bounds[1] ? index : -1;
                }
                bits &= bits - 1ul;
                ++slot;
            }
        }
        )metal");
    const int rows = scores.shape(0);
    return kernel({scores, Array({past, context})}, {{rows, output_width}}, {mx::int32},
                  {1024, rows, 1}, {1024, 1, 1}, {{"W", words_for(scores.shape(1))}},
                  std::nullopt, false, {})[0];
}

inline bool probe() {
    try {
        const auto stream = vf::new_stream(mx::default_device());
        const mx::StreamContext scope(stream);
        constexpr int rows = 8;
        // One case per selector width: 1, 2 and 4 words (up to 1M tokens).
        for (const auto [pools, past] : {std::pair{40000, 2037}, std::pair{40000, 158799},
                                         std::pair{100000, 399990}, std::pair{262144, 1048568}}) {
            const auto ids = mx::arange(pools, mx::int32);
            auto end = mx::arange(past + 1, past + rows + 1, mx::int32);
            auto mixed = mx::astype(mx::remainder(ids, Array(37)) - 18, mx::bfloat16);
            auto tied = mx::zeros({pools}, mx::bfloat16);
            auto scores = mx::where(
                mx::expand_dims(mx::remainder(end, Array(2)) == 0, 1), tied, mixed);
            scores = mx::where(ids < mx::expand_dims(mx::floor_divide(end, Array(width)), 1),
                               scores, Array(std::numeric_limits<float>::infinity(), mx::bfloat16));
            if (!mx::array_equal(radix(scores, past, past + rows),
                                 stock(scores, past, past + rows)).item<bool>()) {
                return false;
            }
        }
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

inline thread_local uint64_t calls = 0;

inline std::optional<Array> try_select(
    const Array& scores, int past, int rows, int pools, int pool_width, int pool_budget, int context) {
    const auto* flag = std::getenv("VESPERFORGE_GLM_PREFILL_FAST_SELECT");
    if ((flag && std::string_view(flag) == "0") || mx::default_device() != mx::Device::gpu ||
        pool_width != width || pool_budget != budget || rows < 1 || rows > 2048 ||
        pools < budget || pools > max_radix_pools || scores.shape() != mx::Shape{rows, pools} ||
        scores.dtype() != mx::bfloat16 || past < 0 ||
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
