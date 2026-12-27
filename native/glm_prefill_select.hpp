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
            // Find the lowest IDs at the cutoff by selecting on the pool
            // ID, first its high bits and then its low bits.
            uint max_tie_pool = pools;
            if (need < bucket_count) {
                // The candidate buffer starts at 512. Keep its contents
                // live by using two 9-bit passes plus the high two bits.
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
                write_pool(slot, start + w * 64 + bit);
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
