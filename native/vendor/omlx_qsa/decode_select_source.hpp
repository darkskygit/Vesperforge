// SPDX-License-Identifier: Apache-2.0
// oMLX qwen4_exp/qsa_fast.py SHA-256 72e5dba28c36cd6a4d25682cbb96acd3097111465e7d4c797be0a28fabbc96e3
#pragma once

namespace vf::omlx_qsa {

inline constexpr auto decode_select_header = R"metal(
// MLX's sum(maximum(head_scores, 0), axis=heads) / divisor for one block:
// maximum keeps NaN, the column reduce adds head by head onto 0, and the
// divide is IEEE.
// `stride` is the head stride of `head_scores` (its block count, or the wider
// block count of a shared two-row score matrix).
inline float qsa_decode_block_score(
    const device float* head_scores, uint stride, uint e, uint heads, float divisor) {
    float total = 0.0f;
    for (uint h = 0; h < heads; ++h) {
        const float v = head_scores[size_t(h) * stride + e];
        total = (metal::isnan(v) ? v : (v > 0.0f ? v : 0.0f)) + total;
    }
    return metal::precise::divide(total, divisor);
}

// Order of MLX's sort comparator as unsigned keys, for block scores: those
// are +0 (maximum turns -0 into +0), positive or NaN, and every NaN sorts
// equal and above +inf.
inline uint qsa_order_key(float score) {
    return metal::isnan(score) ? 0xFFFFFFFFu : as_type<uint>(score);
}

inline uint qsa_block_key(
    const device float* head_scores, uint stride, uint e, uint heads, float divisor) {
    return qsa_order_key(qsa_decode_block_score(head_scores, stride, e, heads, divisor));
}
)metal";
inline constexpr auto decode_select_source = R"metal(
    // One row: head_scores [H, 1, n], tokens [K * R + tail].
    const uint n = uint(head_scores_shape[head_scores_ndim - 1]);
    const uint stride = n;
    const device float* hs = head_scores;
    device int* out = tokens;
    const uint tail = uint(tail_buf[0]);
    constexpr uint TG = 1024;
    // Keep the original scalar mask layout for PER <= 64.
    typedef metal::conditional_t<(PER > 32), ulong, uint> mask_t;
    constexpr uint WORDS = (PER + 63) / 64;
    constexpr uint WORD_BITS = sizeof(mask_t) * 8;
    const float div = divisor[0];
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup atomic_uint hist[256];
    threadgroup uint decided[2];
    // Each entry counts at most one SIMD-group (32 lanes).
    typedef metal::conditional_t<(PER > 64), uchar, uint> count_t;
    threadgroup count_t sg_counts[PER][TG / 32];

    // Thread tid owns blocks tid, tid + TG, ... (slots past n are never read).
    // The first KEEP keys live in registers. Beyond them a key is
    // recomputed from the score rows on every read: 64 live keys would halve
    // the threadgroup limit below TG, and the rows stay resident in cache.
    uint keys[KEEP > 0 ? KEEP : 1];
    for (int j = 0; j < KEEP; ++j) {
        const uint e = j * TG + tid;
        keys[j] = e < n ? qsa_block_key(hs, stride, e, H, div) : 0u;
    }
#define QSA_KEY(j) (int(j) < KEEP ? keys[int(j) < KEEP ? (j) : 0] \
                               : qsa_block_key(hs, stride, (j) * TG + tid, H, div))

    // Radix-select the K-th largest key, eight bits per pass from the top:
    // `prefix` holds the decided high bits, `remaining` how many of the keys
    // sharing them are still to be selected.
    uint prefix = 0;
    uint remaining = K;
    for (uint pass = 0; pass < 4; ++pass) {
        const uint shift = 24 - 8 * pass;
        if (tid < 256) {
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < PER; ++j) {
            const uint e = j * TG + tid;
            if (e < n) {
                const uint key = QSA_KEY(j);
                if (pass == 0 || (key >> (shift + 8)) == prefix) {
                    atomic_fetch_add_explicit(
                        &hist[(key >> shift) & 255u], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            // Lane l owns digits 8l..8l+7; find the digit where the count of
            // larger keys first reaches `remaining`.
            uint counts[8];
            uint owned = 0;
            for (uint j = 0; j < 8; ++j) {
                counts[j] = atomic_load_explicit(&hist[8 * lane + j], memory_order_relaxed);
                owned += counts[j];
            }
            const uint above = simd_sum(owned) - simd_prefix_inclusive_sum(owned);
            if (above < remaining && remaining <= above + owned) {
                uint acc = above;
                for (int j = 7; j >= 0; --j) {
                    if (acc + counts[j] >= remaining) {
                        decided[0] = (prefix << 8) | (8 * lane + uint(j));
                        decided[1] = remaining - acc;
                        break;
                    }
                    acc += counts[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = decided[0];
        remaining = decided[1];
    }

    // Keys equal to the threshold tie. The stable sort puts the highest-index
    // ties last, so the lowest `skip` of them stay unselected.
    const uint threshold = prefix;
    const uint skip =
        atomic_load_explicit(&hist[threshold & 255u], memory_order_relaxed) - remaining;

    // Bit j of `hits`: block j * TG + tid is selected. Ties rank by block
    // index: chunk j holds blocks [j * TG, (j + 1) * TG), and the simdgroups'
    // tie counts of every chunk meet in threadgroup memory at once.
    mask_t hits[WORDS] = {};
    if (skip == 0) {
        for (uint j = 0; j < PER; ++j) {
            const uint e = j * TG + tid;
            hits[j / WORD_BITS] |= mask_t(e < n && QSA_KEY(j) >= threshold) << (j % WORD_BITS);
        }
    } else {
        mask_t ties[WORDS] = {};
        for (uint j = 0; j < PER; ++j) {
            const uint e = j * TG + tid;
            const uint tie = uint(e < n && QSA_KEY(j) == threshold);
            ties[j / WORD_BITS] |= mask_t(tie) << (j % WORD_BITS);
            const uint simd_ties = simd_sum(tie);
            if (lane == 0) {
                sg_counts[j][sg] = simd_ties;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint carry = 0;
        for (uint j = 0; j < PER; ++j) {
            const uint e = j * TG + tid;
            const uint v = sg_counts[j][lane];
            const uint before = simd_shuffle(simd_prefix_exclusive_sum(v), sg);
            const uint tie = uint((ties[j / WORD_BITS] >> (j % WORD_BITS)) & mask_t(1));
            const uint rank = carry + before + simd_prefix_exclusive_sum(tie);
            hits[j / WORD_BITS] |= mask_t(e < n && (tie ? rank >= skip : QSA_KEY(j) > threshold)) << (j % WORD_BITS);
            carry += simd_sum(v);
        }
    }

    // Winning blocks in increasing index order, each widened to its R tokens,
    // then the tail tokens: the simdgroups' hit counts of every chunk place
    // the winners (after the tie ranking's reads of the counts).
    if (skip != 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < PER; ++j) {
        const uint simd_hits = simd_sum(uint((hits[j / WORD_BITS] >> (j % WORD_BITS)) & mask_t(1)));
        if (lane == 0) {
            sg_counts[j][sg] = simd_hits;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint carry = 0;
    for (uint j = 0; j < PER; ++j) {
        const uint v = sg_counts[j][lane];
        const uint before = simd_shuffle(simd_prefix_exclusive_sum(v), sg);
        const uint hit = uint((hits[j / WORD_BITS] >> (j % WORD_BITS)) & mask_t(1));
        const uint rank = carry + before + simd_prefix_exclusive_sum(hit);
        if (hit) {
            const uint e = j * TG + tid;
            for (uint r = 0; r < R; ++r) {
                out[rank * R + r] = int(e * R + r);
            }
        }
        carry += simd_sum(v);
    }
    if (tid < tail) {
        out[K * R + tid] = int(n * R + tid);
    }
)metal";

// Two verify rows of one sequence share one score matrix [2 * H, 1, stride]
// (row r at heads [r * H, (r + 1) * H)). Threadgroup r selects among the first
// counts[r] blocks of its row exactly as the one-row source does for a matrix of
// width counts[r]: the block scores, keys, radix passes, tie ranks and output
// order are the same, and columns past counts[r] are never read.
inline constexpr auto decode_select_pair_source = R"metal(
    const uint row = threadgroup_position_in_grid.y;
    const uint stride = uint(head_scores_shape[head_scores_ndim - 1]);
    const uint n = uint(counts[row]);
    const device float* hs = head_scores + size_t(row) * H * stride;
    device int* out = row == 0 ? tokens0 : tokens1;
    const uint tail = uint(counts[2 + row]);
    constexpr uint TG = 1024;
    // Keep the original scalar mask layout for PER <= 64.
    typedef metal::conditional_t<(PER > 32), ulong, uint> mask_t;
    constexpr uint WORDS = (PER + 63) / 64;
    constexpr uint WORD_BITS = sizeof(mask_t) * 8;
    const float div = divisor[0];
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup atomic_uint hist[256];
    threadgroup uint decided[2];
    // Each entry counts at most one SIMD-group (32 lanes).
    typedef metal::conditional_t<(PER > 64), uchar, uint> count_t;
    threadgroup count_t sg_counts[PER][TG / 32];

    // Thread tid owns blocks tid, tid + TG, ... (slots past n are never read).
    // The first KEEP keys live in registers. Beyond them a key is
    // recomputed from the score rows on every read: 64 live keys would halve
    // the threadgroup limit below TG, and the rows stay resident in cache.
    uint keys[KEEP > 0 ? KEEP : 1];
    for (int j = 0; j < KEEP; ++j) {
        const uint e = j * TG + tid;
        keys[j] = e < n ? qsa_block_key(hs, stride, e, H, div) : 0u;
    }
#define QSA_KEY(j) (int(j) < KEEP ? keys[int(j) < KEEP ? (j) : 0] \
                               : qsa_block_key(hs, stride, (j) * TG + tid, H, div))

    // Radix-select the K-th largest key, eight bits per pass from the top:
    // `prefix` holds the decided high bits, `remaining` how many of the keys
    // sharing them are still to be selected.
    uint prefix = 0;
    uint remaining = K;
    for (uint pass = 0; pass < 4; ++pass) {
        const uint shift = 24 - 8 * pass;
        if (tid < 256) {
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < PER; ++j) {
            const uint e = j * TG + tid;
            if (e < n) {
                const uint key = QSA_KEY(j);
                if (pass == 0 || (key >> (shift + 8)) == prefix) {
                    atomic_fetch_add_explicit(
                        &hist[(key >> shift) & 255u], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            // Lane l owns digits 8l..8l+7; find the digit where the count of
            // larger keys first reaches `remaining`.
            uint counts[8];
            uint owned = 0;
            for (uint j = 0; j < 8; ++j) {
                counts[j] = atomic_load_explicit(&hist[8 * lane + j], memory_order_relaxed);
                owned += counts[j];
            }
            const uint above = simd_sum(owned) - simd_prefix_inclusive_sum(owned);
            if (above < remaining && remaining <= above + owned) {
                uint acc = above;
                for (int j = 7; j >= 0; --j) {
                    if (acc + counts[j] >= remaining) {
                        decided[0] = (prefix << 8) | (8 * lane + uint(j));
                        decided[1] = remaining - acc;
                        break;
                    }
                    acc += counts[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = decided[0];
        remaining = decided[1];
    }

    // Keys equal to the threshold tie. The stable sort puts the highest-index
    // ties last, so the lowest `skip` of them stay unselected.
    const uint threshold = prefix;
    const uint skip =
        atomic_load_explicit(&hist[threshold & 255u], memory_order_relaxed) - remaining;

    // Bit j of `hits`: block j * TG + tid is selected. Ties rank by block
    // index: chunk j holds blocks [j * TG, (j + 1) * TG), and the simdgroups'
    // tie counts of every chunk meet in threadgroup memory at once.
    mask_t hits[WORDS] = {};
    if (skip == 0) {
        for (uint j = 0; j < PER; ++j) {
            const uint e = j * TG + tid;
            hits[j / WORD_BITS] |= mask_t(e < n && QSA_KEY(j) >= threshold) << (j % WORD_BITS);
        }
    } else {
        mask_t ties[WORDS] = {};
        for (uint j = 0; j < PER; ++j) {
            const uint e = j * TG + tid;
            const uint tie = uint(e < n && QSA_KEY(j) == threshold);
            ties[j / WORD_BITS] |= mask_t(tie) << (j % WORD_BITS);
            const uint simd_ties = simd_sum(tie);
            if (lane == 0) {
                sg_counts[j][sg] = simd_ties;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint carry = 0;
        for (uint j = 0; j < PER; ++j) {
            const uint e = j * TG + tid;
            const uint v = sg_counts[j][lane];
            const uint before = simd_shuffle(simd_prefix_exclusive_sum(v), sg);
            const uint tie = uint((ties[j / WORD_BITS] >> (j % WORD_BITS)) & mask_t(1));
            const uint rank = carry + before + simd_prefix_exclusive_sum(tie);
            hits[j / WORD_BITS] |= mask_t(e < n && (tie ? rank >= skip : QSA_KEY(j) > threshold)) << (j % WORD_BITS);
            carry += simd_sum(v);
        }
    }

    // Winning blocks in increasing index order, each widened to its R tokens,
    // then the tail tokens: the simdgroups' hit counts of every chunk place
    // the winners (after the tie ranking's reads of the counts).
    if (skip != 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < PER; ++j) {
        const uint simd_hits = simd_sum(uint((hits[j / WORD_BITS] >> (j % WORD_BITS)) & mask_t(1)));
        if (lane == 0) {
            sg_counts[j][sg] = simd_hits;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint carry = 0;
    for (uint j = 0; j < PER; ++j) {
        const uint v = sg_counts[j][lane];
        const uint before = simd_shuffle(simd_prefix_exclusive_sum(v), sg);
        const uint hit = uint((hits[j / WORD_BITS] >> (j % WORD_BITS)) & mask_t(1));
        const uint rank = carry + before + simd_prefix_exclusive_sum(hit);
        if (hit) {
            const uint e = j * TG + tid;
            for (uint r = 0; r < R; ++r) {
                out[rank * R + r] = int(e * R + r);
            }
        }
        carry += simd_sum(v);
    }
    if (tid < tail) {
        out[K * R + tid] = int(n * R + tid);
    }
)metal";

} // namespace vf::omlx_qsa
