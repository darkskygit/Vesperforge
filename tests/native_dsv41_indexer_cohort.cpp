// DeepSeek-V4.1 indexer cohort selector 0-ULP adversarial parity and AB/BA benchmark.
//
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_dsv41_indexer_cohort.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_dsv41_indexer_cohort
//   /tmp/native_dsv41_indexer_cohort
//   /tmp/native_dsv41_indexer_cohort --bench

#include "dsv41_indexer_cohort.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mx = mlx::core;
using namespace vf::dsv41;

namespace {

// Exact baseline 256-thread single-TG histogram Top-K reference kernel for 0-ULP parity and A/B timing.
Array ref_indexer_topk_256_chunks_gpu(std::span<const Array> keys_chunks,
                                      std::span<const int32_t> chunk_ids,
                                      std::span<const int32_t> local_rows,
                                      std::span<const int32_t> vis_lens,
                                      std::span<const int32_t> chunk_max_kns,
                                      int topk_k) {
    const int total_rows = static_cast<int>(vis_lens.size());
    static const auto kernel = vf::metal_kernel(
        "vf_ref_dsv41_indexer_topk_256",
        {"keys0", "keys1", "keys2", "keys3", "row_meta", "params"},
        {"out"},
        R"metal(
        constexpr uint bins = 256, simd_width = 32;
        static_assert(TG == bins && TG / simd_width == 8 && bins / simd_width == 8);
        const uint row = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tid = sg * simd_width + lane;
        const uint chunk_id = uint(row_meta[row * 4u + 0u]);
        const uint local_row = uint(row_meta[row * 4u + 1u]);
        const uint size = uint(row_meta[row * 4u + 2u]);
        const uint max_kn = uint(row_meta[row * 4u + 3u]);
        const uint topk_k = uint(params[0]);
        const device ulong* base_keys = keys0;
        if (chunk_id == 1u) base_keys = keys1;
        else if (chunk_id == 2u) base_keys = keys2;
        else if (chunk_id == 3u) base_keys = keys3;
        const device ulong* row_keys = base_keys + size_t(local_row) * max_kn;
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

    auto mbuf = mx::allocator::malloc(static_cast<size_t>(total_rows) * 4u * sizeof(int32_t));
    auto* mptr = static_cast<int32_t*>(mbuf.buffer().raw_ptr());
    for (int r = 0; r < total_rows; ++r) {
        const size_t idx = static_cast<size_t>(r);
        mptr[r * 4 + 0] = chunk_ids[idx];
        mptr[r * 4 + 1] = local_rows[idx];
        mptr[r * 4 + 2] = vis_lens[idx];
        mptr[r * 4 + 3] = chunk_max_kns[idx];
    }
    Array row_meta(std::move(mbuf), {total_rows * 4}, mx::int32);
    std::array<int32_t, 1> pvals{topk_k};
    auto pbuf = mx::allocator::malloc(sizeof(pvals));
    std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
    Array params(std::move(pbuf), {1}, mx::int32);

    std::vector<Array> inputs;
    inputs.reserve(6);
    const int n_chunks = static_cast<int>(keys_chunks.size());
    for (int c = 0; c < kIndexerTopkMaxChunks; ++c) {
        const int cid = c < n_chunks ? c : 0;
        inputs.push_back(mx::contiguous(keys_chunks[static_cast<size_t>(cid)]));
    }
    inputs.push_back(std::move(row_meta));
    inputs.push_back(std::move(params));

    return kernel(inputs, {{total_rows, topk_k}}, {mx::int32},
                  {total_rows * 256, 1, 1}, {256, 1, 1},
                  {{"TG", 256}}, std::nullopt, false, {})[0];
}

Array ref_indexer_topk_256_gpu(const Array& keys, std::span<const int32_t> vis_lens, int topk_k) {
    const int c_lanes = keys.shape(0);
    const int max_kn = keys.shape(1);
    std::vector<int32_t> chunk_ids(static_cast<size_t>(c_lanes), 0);
    std::vector<int32_t> local_rows(static_cast<size_t>(c_lanes));
    std::vector<int32_t> chunk_max_kns(static_cast<size_t>(c_lanes), max_kn);
    for (int i = 0; i < c_lanes; ++i) local_rows[static_cast<size_t>(i)] = i;
    const std::array<Array, 1> chunks{keys};
    return ref_indexer_topk_256_chunks_gpu(chunks, chunk_ids, local_rows, vis_lens, chunk_max_kns, topk_k);
}

uint64_t score_to_sort_key_cpu(float score, uint32_t idx) {
    if (score == 0.0f) score = 0.0f;
    const uint32_t bits = std::bit_cast<uint32_t>(score);
    const uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<uint64_t>(~ord) << 32) | static_cast<uint64_t>(idx);
}

float round_bf16(float x) {
    if (!std::isfinite(x)) return x;
    uint32_t bits = std::bit_cast<uint32_t>(x);
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    bits &= 0xFFFF0000u;
    return std::bit_cast<float>(bits);
}

uint32_t xorshift32(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

void require_true(bool cond, std::string_view label) {
    if (!cond) {
        throw std::runtime_error(std::string(label));
    }
}

void require_equal_i32(const Array& want, const Array& got, std::string_view label) {
    if (want.shape() != got.shape() || want.dtype() != got.dtype()) {
        throw std::runtime_error(std::string(label) + ": shape/dtype mismatch");
    }
    if (!mx::array_equal(want, got).item<bool>()) {
        auto w = mx::contiguous(want);
        auto g = mx::contiguous(got);
        mx::eval(w, g);
        const auto* wp = w.data<int32_t>();
        const auto* gp = g.data<int32_t>();
        const int cols = w.ndim() >= 2 ? w.shape(1) : static_cast<int>(w.size());
        for (size_t i = 0; i < w.size(); ++i) {
            if (wp[i] != gp[i]) {
                throw std::runtime_error(std::string(label) + " mismatch at row " +
                                         std::to_string(i / static_cast<size_t>(cols)) + " col " +
                                         std::to_string(i % static_cast<size_t>(cols)) + " want=" +
                                         std::to_string(wp[i]) + " got=" + std::to_string(gp[i]));
            }
        }
        throw std::runtime_error(std::string(label) + ": array_equal failed");
    }
}

void require_equal_u32(const Array& want, const Array& got, std::string_view label) {
    if (want.shape() != got.shape() || want.dtype() != got.dtype()) {
        throw std::runtime_error(std::string(label) + ": shape/dtype mismatch");
    }
    if (!mx::array_equal(want, got).item<bool>()) {
        auto w = mx::contiguous(want);
        auto g = mx::contiguous(got);
        mx::eval(w, g);
        const auto* wp = w.data<uint32_t>();
        const auto* gp = g.data<uint32_t>();
        for (size_t i = 0; i < w.size(); ++i) {
            if (wp[i] != gp[i]) {
                throw std::runtime_error(std::string(label) + " u32 mismatch at " +
                                         std::to_string(i) + " want=" + std::to_string(wp[i]) +
                                         " got=" + std::to_string(gp[i]));
            }
        }
        throw std::runtime_error(std::string(label) + ": array_equal failed");
    }
}

enum class Pattern { random_bf16, all_equal, duplicate_buckets, extremes_nan_inf, all_neg_inf };

const char* pattern_name(Pattern p) {
    switch (p) {
        case Pattern::random_bf16: return "random";
        case Pattern::all_equal: return "all_equal";
        case Pattern::duplicate_buckets: return "dup_buckets";
        case Pattern::extremes_nan_inf: return "extremes";
        case Pattern::all_neg_inf: return "all_neginf";
    }
    return "unknown";
}

void fill_row(float* scores_out, uint64_t* keys_out, int vis_len, int max_kn, Pattern pat, uint32_t seed) {
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float pos_qnan = std::bit_cast<float>(0x7FC00000u);
    const float neg_qnan = std::bit_cast<float>(0xFFC00000u);
    uint32_t rng = seed ? seed : 1u;

    for (int i = 0; i < max_kn; ++i) {
        if (i >= vis_len) {
            if (scores_out) scores_out[i] = neg_inf;
            if (keys_out) keys_out[i] = ~uint64_t{0};
            continue;
        }
        float s = 0.0f;
        switch (pat) {
            case Pattern::random_bf16: {
                const uint32_t r = xorshift32(rng);
                s = round_bf16(static_cast<float>(static_cast<int32_t>(r & 0xFFFFu) - 32768) * 0.001f);
                break;
            }
            case Pattern::all_equal:
                s = 1.5f;
                break;
            case Pattern::duplicate_buckets: {
                static constexpr std::array<float, 5> kBuckets{-2.0f, -0.0f, 0.0f, 0.5f, 3.25f};
                s = kBuckets[xorshift32(rng) % kBuckets.size()];
                break;
            }
            case Pattern::extremes_nan_inf: {
                const int m = i % 37;
                if (m == 0) s = neg_inf;
                else if (m == 3) s = pos_qnan;
                else if (m == 5) s = neg_qnan;
                else if (m == 7 && i < 64) s = pos_inf;
                else if (m == 11) s = -0.0f;
                else if (m == 13) s = 0.0f;
                else s = round_bf16(static_cast<float>((i % 29) - 14) * 0.25f);
                break;
            }
            case Pattern::all_neg_inf:
                s = neg_inf;
                break;
        }
        if (scores_out) scores_out[i] = s;
        if (keys_out) keys_out[i] = score_to_sort_key_cpu(s, static_cast<uint32_t>(i));
    }
}

Array keys64_to_keys16(const Array& keys64) {
    return mx::astype(mx::right_shift(keys64, Array(uint64_t{48}, mx::uint64)), mx::uint16);
}

Array scores_to_block_keys16_cpu(const float* scores, std::span<const int32_t> vis_lens, int max_kn, int block_size) {
    const int c_lanes = static_cast<int>(vis_lens.size());
    const int max_blocks = (max_kn + block_size - 1) / block_size;
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float neg_inf = -std::numeric_limits<float>::infinity();
    std::vector<uint16_t> out(static_cast<size_t>(c_lanes) * static_cast<size_t>(max_blocks), uint16_t{0xFFFFu});
    for (int r = 0; r < c_lanes; ++r) {
        const int vis = vis_lens[static_cast<size_t>(r)];
        const int nb = (vis + block_size - 1) / block_size;
        for (int b = 0; b < nb; ++b) {
            float mx_v = neg_inf;
            if (b == nb - 1) {
                mx_v = pos_inf;
            } else {
                const int p0 = b * block_size;
                const int p1 = std::min(p0 + block_size, vis);
                for (int p = p0; p < p1; ++p) {
                    mx_v = std::fmax(mx_v, scores[static_cast<size_t>(r) * static_cast<size_t>(max_kn) + p]);
                }
            }
            out[static_cast<size_t>(r) * static_cast<size_t>(max_blocks) + b] =
                static_cast<uint16_t>(score_to_sort_key_cpu(mx_v, static_cast<uint32_t>(b)) >> 48);
        }
    }
    return Array(out.data(), {c_lanes, max_blocks}, mx::uint16);
}

void test_dispatch_and_guards() {
    auto with_seg_mode = [](const char* mode, auto&& fn) {
        const char* prev = std::getenv("VESPERFORGE_DSV41_COHORT_SEG_MODE");
        std::string saved = prev ? std::string(prev) : std::string();
        const bool had_prev = (prev != nullptr);
        if (mode != nullptr) {
            setenv("VESPERFORGE_DSV41_COHORT_SEG_MODE", mode, 1);
        } else {
            unsetenv("VESPERFORGE_DSV41_COHORT_SEG_MODE");
        }
        fn();
        if (had_prev) {
            setenv("VESPERFORGE_DSV41_COHORT_SEG_MODE", saved.c_str(), 1);
        } else {
            unsetenv("VESPERFORGE_DSV41_COHORT_SEG_MODE");
        }
    };

    with_seg_mode("0", [&]() {
        require_true(indexer_choose_segments(32768, 1) == 1, "32K must stay single-TG");
        require_true(indexer_choose_segments(65535, 1) == 1, "65535 must stay wide single-TG");
        require_true(indexer_choose_segments(65536, 1) == 11, "64K must unlock segmented multi-TG");
        require_true(indexer_choose_segments(65536, 8) == 8, "W=8 64K must use 8 segments");
        require_true(indexer_choose_segments(65536, 16) == 4, "W=16 64K must use 4 segments");
        {
            const char* prev = std::getenv("VESPERFORGE_DSV41_COHORT_SEG_EXTENDED");
            std::string saved = prev ? std::string(prev) : std::string();
            const bool had_prev = (prev != nullptr);
            setenv("VESPERFORGE_DSV41_COHORT_SEG_EXTENDED", "0", 1);
            require_true(indexer_choose_segments(65536, 1) == 1, "ENV=0 must revert 64K to wide single-TG");
            if (had_prev) {
                setenv("VESPERFORGE_DSV41_COHORT_SEG_EXTENDED", saved.c_str(), 1);
            } else {
                unsetenv("VESPERFORGE_DSV41_COHORT_SEG_EXTENDED");
            }
        }
        require_true(indexer_choose_segments(200000, 32) == 1, "W=32 200K narrow must fall back to wide single-TG");
        require_true(indexer_choose_segments(200000, 24) == 3, "W=24 200K narrow must use 3 segments");
        require_true(indexer_choose_segments(200000, 16) == 4, "W=16 200K narrow must use 4 segments");
        require_true(indexer_choose_segments(200000, 1) == 32, "W=1 200K narrow must use 32 segments");
        require_true(indexer_choose_segments(200000, 4) == 16, "W=4 200K narrow must use 16 segments");
        require_true(indexer_choose_segments(1048576, 1) == 32, "W=1 1M narrow must cap at 32 segments");
        require_true(indexer_choose_cand_segments(25600, 4) == 16, "cand W=4 25600 narrow must use 16 segments");
    });

    with_seg_mode("1", [&]() {
        require_true(indexer_choose_segments(200000, 32) == 4, "W=32 200K wide must use 4 segments");
        require_true(indexer_choose_segments(200000, 16) == 8, "W=16 200K wide must use 8 segments");
        require_true(indexer_choose_segments(200000, 8) == 16, "W=8 200K wide must use 16 segments");
        require_true(indexer_choose_segments(200000, 4) == 32, "W=4 200K wide must cap at 32 segments");
        require_true(indexer_choose_segments(200000, 1) == 32, "W=1 200K wide must cap at 32 segments");
        require_true(indexer_choose_cand_segments(25600, 4) == 17, "cand W=4 25600 wide must use 17 segments");
        require_true(indexer_choose_cand_segments(65536, 2) == 32, "cand W=2 65536 wide must cap at 32 segments");
    });

    with_seg_mode(nullptr, [&]() {
        require_true(indexer_choose_segments(200000, 4, 20) == 16, "auto 20C must use narrow target");
        require_true(indexer_choose_segments(200000, 4, 80) == 32, "auto 80C must use wide target");
        require_true(indexer_choose_cand_segments(65536, 4, 20) == 16, "cand auto 20C must use narrow target");
        require_true(indexer_choose_cand_segments(65536, 4, 80) == 32, "cand auto 80C must use wide target");
    });

    auto chunk_sizes = [](const std::vector<IndexerCohortChunkItem>& items, int compact_slots,
                          bool single_session = false) {
        std::vector<int> out;
        size_t pos = 0;
        while (pos < items.size()) {
            const size_t end = indexer_cohort_next_chunk_end(items, pos, compact_slots, single_session);
            require_true(end > pos, "chunker must make progress");
            out.push_back(static_cast<int>(end - pos));
            pos = end;
        }
        return out;
    };
    const std::array<int, 4> fake_slabs{0, 1, 2, 3};
    auto make_4x4 = [&](int vis, bool compact) {
        std::vector<IndexerCohortChunkItem> items;
        for (int s = 0; s < 4; ++s) {
            for (int r = 0; r < 4; ++r) {
                items.push_back({&fake_slabs[static_cast<size_t>(s)], vis + r, compact});
            }
        }
        return items;
    };
    require_true(chunk_sizes(make_4x4(100000, false), 16384) == std::vector<int>({8, 8}),
                 "4x4 100K must align chunks to {8, 8}");
    require_true(chunk_sizes(make_4x4(200000, false), 16384) == std::vector<int>({4, 4, 4, 4}),
                 "4x4 200K must align chunks to {4, 4, 4, 4}");
    require_true(chunk_sizes(make_4x4(200000, true), 16384) == std::vector<int>({16}),
                 "4x4 compact 16K must fit in single chunk {16}");
    {
        std::vector<IndexerCohortChunkItem> w4r1;
        for (int s = 0; s < 4; ++s) w4r1.push_back({&fake_slabs[static_cast<size_t>(s)], 200000, false});
        require_true(chunk_sizes(w4r1, 16384) == std::vector<int>({4}), "4x1 200K must stay single chunk {4}");
    }
    {
        std::vector<IndexerCohortChunkItem> w1r5;
        for (int r = 0; r < 5; ++r) w1r5.push_back({&fake_slabs[0], 200000 + r, false});
        require_true(chunk_sizes(w1r5, 16384) == std::vector<int>({5}), "1x5 200K must stay single chunk {5}");
    }
    {
        auto w4r4_1m = make_4x4(1000000, false);
        require_true(chunk_sizes(w4r4_1m, 16384) == std::vector<int>(16, 1),
                     "4x4 1M must still respect element budget");
    }
    for (const int vis : {8192, 200000, 524288, 1048576}) {
        for (int r = 1; r <= kIndexerCohortMaxSlabGroup + 1; ++r) {
            std::vector<IndexerCohortChunkItem> verify;
            for (int i = 0; i < r; ++i) verify.push_back({&fake_slabs[0], vis - r + i + 1, false});
            const auto sizes = chunk_sizes(verify, 16384, true);
            if (r <= kIndexerCohortMaxSlabGroup) {
                require_true(sizes == std::vector<int>({r}), "single-session verification stays together");
            } else {
                require_true(sizes == chunk_sizes(verify, 16384), "wide batch keeps the chunk budget");
            }
        }
    }
    {
        std::vector<IndexerCohortChunkItem> verify(6, {&fake_slabs[0], 1048576, false});
        verify.front().vis_len -= 20;
        require_true(chunk_sizes(verify, 16384, true) == chunk_sizes(verify, 16384),
                     "ragged visibility keeps the chunk budget");
        verify.front() = {&fake_slabs[1], 1048576, false};
        require_true(chunk_sizes(verify, 16384, true) == chunk_sizes(verify, 16384),
                     "distinct slabs keep the chunk budget");
        verify.front() = {&fake_slabs[0], 1048576, true};
        require_true(chunk_sizes(verify, 16384, true) == chunk_sizes(verify, 16384),
                     "compact and dense still use separate chunks");
    }

    auto expect_invalid = [](auto&& fn, std::string_view label) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require_true(threw, std::string(label) + ": expected std::invalid_argument");
    };

    Array keys = mx::zeros({1, 64}, mx::uint16);
    Array block_keys = mx::zeros({1, 8}, mx::uint16);
    const std::array<int32_t, 1> vis1{64};
    const std::array<int32_t, 2> vis2{64, 64};
    const std::array<int32_t, 1> zero1{0};
    const std::array<Array, 1> chunks1{keys};
    const std::span<const Array> empty_chunks{};

    expect_invalid([&]() { (void)indexer_topk_ragged_hist_gpu(keys, vis1, 0); }, "topk_k=0");
    expect_invalid([&]() { (void)indexer_topk_ragged_hist_gpu(keys, vis1, -4); }, "topk_k<0");
    expect_invalid([&]() { (void)indexer_topk_ragged_hist_gpu(keys, vis2, 8); }, "topk vis mismatch");
    expect_invalid([&]() {
        (void)indexer_topk_ragged_hist_chunks_gpu(empty_chunks, zero1, zero1, vis1, vis1, 8);
    }, "empty chunks");
    expect_invalid([&]() {
        (void)indexer_topk_ragged_hist_chunks_gpu(chunks1, zero1, zero1, vis1, vis1, 0);
    }, "chunks topk_k=0");
    expect_invalid([&]() { (void)cohort_cand_mask_topk_gpu(block_keys, vis1, 8, 0); }, "topk_blocks=0");
    expect_invalid([&]() { (void)cohort_cand_mask_topk_gpu(block_keys, vis1, 0, 8); }, "block_size=0");
    expect_invalid([&]() { (void)cohort_cand_mask_topk_gpu(block_keys, vis2, 8, 8); }, "cand vis mismatch");

    std::puts("[dsv41 guards & dispatch] host entry guards and segment policy passed");
}

void test_topk_grid_and_patterns() {
    const std::array<int, 10> sizes{1024, 16384, 32768, 65536, 65537, 131072, 131071, 200000, 200003, 262144};
    const std::array<Pattern, 5> patterns{
        Pattern::random_bf16, Pattern::all_equal, Pattern::duplicate_buckets,
        Pattern::extremes_nan_inf, Pattern::all_neg_inf};

    for (int s : sizes) {
        for (Pattern pat : patterns) {
            if (s > 65537 && pat == Pattern::all_neg_inf && s != 200000) continue;
            const int w = (s >= 200000) ? 1 : 4;
            std::vector<int32_t> vis_lens(static_cast<size_t>(w), s);
            std::vector<uint64_t> kh(static_cast<size_t>(w) * static_cast<size_t>(s));
            for (int r = 0; r < w; ++r) {
                fill_row(nullptr, kh.data() + static_cast<size_t>(r) * static_cast<size_t>(s),
                         s, s, pat, 1009u + static_cast<uint32_t>(s) * 7u + static_cast<uint32_t>(r));
            }
            Array keys(kh.data(), {w, s}, mx::uint64);
            Array keys16 = keys64_to_keys16(keys);
            mx::eval(keys, keys16);

            for (int k : {512, 2048}) {
                if (k > s) continue;
                Array want = ref_indexer_topk_256_gpu(keys, vis_lens, k);
                Array got = indexer_topk_ragged_hist_gpu(keys16, vis_lens, k);
                mx::eval(want, got);
                require_equal_i32(want, got,
                                  "topk S=" + std::to_string(s) + " W=" + std::to_string(w) +
                                      " K=" + std::to_string(k) + " pat=" + pattern_name(pat));
            }
        }
    }

    for (int s : {1024, 16384, 65536, 131072, 200000, 262144}) {
        for (int w : {1, 4, 16, 32}) {
            std::vector<int32_t> vis_lens(static_cast<size_t>(w));
            for (int r = 0; r < w; ++r) {
                vis_lens[static_cast<size_t>(r)] = std::max(300, s - (r % 7) * 13);
            }
            std::vector<uint64_t> kh(static_cast<size_t>(w) * static_cast<size_t>(s));
            for (int r = 0; r < w; ++r) {
                const Pattern pat = (r % 4 == 1)   ? Pattern::duplicate_buckets
                                    : (r % 4 == 2) ? Pattern::all_equal
                                    : (r % 4 == 3) ? Pattern::extremes_nan_inf
                                                   : Pattern::random_bf16;
                fill_row(nullptr, kh.data() + static_cast<size_t>(r) * static_cast<size_t>(s),
                         vis_lens[static_cast<size_t>(r)], s, pat,
                         7001u + static_cast<uint32_t>(s) + static_cast<uint32_t>(r) * 31u);
            }
            Array keys(kh.data(), {w, s}, mx::uint64);
            Array keys16 = keys64_to_keys16(keys);
            mx::eval(keys, keys16);
            Array want = ref_indexer_topk_256_gpu(keys, vis_lens, 512);
            Array got = indexer_topk_ragged_hist_gpu(keys16, vis_lens, 512);
            mx::eval(want, got);
            require_equal_i32(want, got,
                              "width-matrix S=" + std::to_string(s) + " W=" + std::to_string(w));
            mx::synchronize();
        }
    }

    std::puts("[dsv41 indexer topk] 0-ULP adversarial parity passed across 1K..262K, W=1..32 & all patterns");
}

void test_stock_mlx_parity() {
    constexpr int kTopk = 512;

    // 1. wide_kernel (S = 65536) including size <= topk_k short-row branch vs stock select_topk_gpu.
    {
        constexpr int max_kn = 65536;
        const std::array<int32_t, 3> vis_lens{300, 512, 65536};
        std::vector<float> sh(static_cast<size_t>(3) * max_kn);
        std::vector<uint64_t> kh(static_cast<size_t>(3) * max_kn);
        fill_row(sh.data() + 0 * max_kn, kh.data() + 0 * max_kn, 300, max_kn, Pattern::extremes_nan_inf, 111u);
        fill_row(sh.data() + 1 * max_kn, kh.data() + 1 * max_kn, 512, max_kn, Pattern::duplicate_buckets, 222u);
        fill_row(sh.data() + 2 * max_kn, kh.data() + 2 * max_kn, 65536, max_kn, Pattern::extremes_nan_inf, 333u);
        Array scores(sh.data(), {3, max_kn}, mx::float32);
        Array keys(kh.data(), {3, max_kn}, mx::uint64);
        Array keys16 = keys64_to_keys16(keys);
        mx::eval(scores, keys, keys16);

        Array got = indexer_topk_ragged_hist_gpu(keys16, vis_lens, kTopk);
        mx::eval(got);
        for (int r = 0; r < 3; ++r) {
            const int v = vis_lens[static_cast<size_t>(r)];
            Array want = select_topk_gpu(mx::slice(scores, {r, 0}, {r + 1, v}),
                                         mx::slice(keys, {r, 0}, {r + 1, v}), kTopk);
            const int vw = std::min(v, kTopk);
            require_equal_i32(want, mx::slice(got, {r, 0}, {r + 1, vw}),
                              "stock-wide row=" + std::to_string(r));
            if (vw < kTopk) {
                require_equal_i32(mx::full({1, kTopk - vw}, -1, mx::int32),
                                  mx::slice(got, {r, vw}, {r + 1, kTopk}),
                                  "stock-wide pad row=" + std::to_string(r));
            }
        }
    }

    // 2. Multi-chunk (> 4 chunks, 6 chunks across 2 launch groups) mixing short, wide, and segmented vs stock MLX.
    {
        const std::array<int, 6> chunk_max{400, 16385, 65536, 131072, 65536, 200003};
        std::vector<Array> score_chunks, key_chunks, key16_chunks;
        std::vector<int32_t> chunk_ids, local_rows, vis_lens, max_kns;
        for (int c = 0; c < 6; ++c) {
            const int mk = chunk_max[static_cast<size_t>(c)];
            const int v = (c == 0) ? 300 : mk;
            std::vector<float> sh(static_cast<size_t>(mk));
            std::vector<uint64_t> kh(static_cast<size_t>(mk));
            const Pattern pat = (c % 3 == 0)   ? Pattern::extremes_nan_inf
                                : (c % 3 == 1) ? Pattern::duplicate_buckets
                                               : Pattern::random_bf16;
            fill_row(sh.data(), kh.data(), v, mk, pat, 5001u + static_cast<uint32_t>(c * 29));
            score_chunks.emplace_back(sh.data(), mx::Shape{1, mk}, mx::float32);
            key_chunks.emplace_back(kh.data(), mx::Shape{1, mk}, mx::uint64);
            key16_chunks.push_back(keys64_to_keys16(key_chunks.back()));
            chunk_ids.push_back(c);
            local_rows.push_back(0);
            vis_lens.push_back(v);
            max_kns.push_back(mk);
        }
        mx::eval(score_chunks);
        mx::eval(key_chunks);
        mx::eval(key16_chunks);

        Array got = indexer_topk_ragged_hist_chunks_gpu(
            key16_chunks, chunk_ids, local_rows, vis_lens, max_kns, kTopk);
        mx::eval(got);
        for (int r = 0; r < 6; ++r) {
            const int v = vis_lens[static_cast<size_t>(r)];
            Array want = select_topk_gpu(mx::slice(score_chunks[static_cast<size_t>(r)], {0, 0}, {1, v}),
                                         mx::slice(key_chunks[static_cast<size_t>(r)], {0, 0}, {1, v}), kTopk);
            const int vw = std::min(v, kTopk);
            require_equal_i32(want, mx::slice(got, {r, 0}, {r + 1, vw}),
                              "stock-6chunk row=" + std::to_string(r));
            if (vw < kTopk) {
                require_equal_i32(mx::full({1, kTopk - vw}, -1, mx::int32),
                                  mx::slice(got, {r, vw}, {r + 1, kTopk}),
                                  "stock-6chunk pad row=" + std::to_string(r));
            }
        }
    }

    // 3. 1M (1,048,576) W=1 all-equal tie-break against stock MLX select_topk_gpu and 256-thread reference.
    {
        constexpr int kOneM = 1048576;
        std::vector<float> sh(kOneM, 1.5f);
        std::vector<uint64_t> kh(kOneM);
        for (int i = 0; i < kOneM; ++i) {
            kh[static_cast<size_t>(i)] = score_to_sort_key_cpu(1.5f, static_cast<uint32_t>(i));
        }
        Array scores(sh.data(), {1, kOneM}, mx::float32);
        Array keys(kh.data(), {1, kOneM}, mx::uint64);
        Array keys16 = keys64_to_keys16(keys);
        mx::eval(scores, keys, keys16);
        const std::array<int32_t, 1> vis{kOneM};

        Array got = indexer_topk_ragged_hist_gpu(keys16, vis, kTopk);
        Array want_ref = ref_indexer_topk_256_gpu(keys, vis, kTopk);
        Array want_stock = select_topk_gpu(scores, keys, kTopk);
        mx::eval(got, want_ref, want_stock);
        require_equal_i32(want_ref, got, "1M all_equal vs ref256");
        require_equal_i32(want_stock, got, "1M all_equal vs stock select_topk_gpu");
        mx::synchronize();
    }

    // 4. cohort_cand_mask_topk_gpu direct parity (both single-TG and segmented paths, 64K & 200K).
    for (int s : {16384, 65537, 200003}) {
        constexpr int kBlockSize = 8;
        constexpr int kTopkBlocks = 2048;
        const std::array<int32_t, 4> vis{1000, std::min(s, 32768), s - 13, s};
        std::vector<float> sh(static_cast<size_t>(4) * s);
        fill_row(sh.data() + 0 * s, nullptr, vis[0], s, Pattern::extremes_nan_inf, 8101u + s);
        fill_row(sh.data() + 1 * s, nullptr, vis[1], s, Pattern::all_equal, 8102u + s);
        fill_row(sh.data() + 2 * s, nullptr, vis[2], s, Pattern::duplicate_buckets, 8103u + s);
        fill_row(sh.data() + 3 * s, nullptr, vis[3], s, Pattern::random_bf16, 8104u + s);
        Array scores(sh.data(), {4, s}, mx::float32);
        Array bkeys16 = scores_to_block_keys16_cpu(sh.data(), vis, s, kBlockSize);
        mx::eval(scores, bkeys16);

        auto [got_mask, got_blocks] = cohort_cand_mask_topk_gpu(bkeys16, vis, kBlockSize, kTopkBlocks);
        mx::eval(got_mask, got_blocks);
        for (int r = 0; r < 4; ++r) {
            const int v = vis[static_cast<size_t>(r)];
            const int nb = 1 + (v - 1) / kBlockSize;
            const int mw = 1 + (nb - 1) / 32;
            auto row_s = mx::slice(scores, {r, 0}, {r + 1, v});
            auto [b_sc, b_keys] = block_scores_and_keys_gpu(row_s, v - 1, 1, kBlockSize);
            const int k_blk = std::min(kTopkBlocks, nb);
            Array top_b = (k_blk < nb)
                              ? mx::sort(mx::astype(mx::slice(mx::argpartition(b_keys, k_blk, -1), {0, 0}, {1, k_blk}),
                                                    mx::int32),
                                         -1)
                              : mx::broadcast_to(mx::expand_dims(mx::arange(0, nb, mx::int32), 0), {1, nb});
            Array want_mask = pack_candidate_bitmask_gpu(top_b, b_sc, nb);
            mx::eval(want_mask, top_b);
            require_equal_u32(want_mask, mx::slice(got_mask, {r, 0}, {r + 1, mw}),
                              "stock-cand mask S=" + std::to_string(s) + " row=" + std::to_string(r));
            require_equal_i32(top_b, mx::slice(got_blocks, {r, 0}, {r + 1, k_blk}),
                              "stock-cand blocks S=" + std::to_string(s) + " row=" + std::to_string(r));
        }
        mx::synchronize();
    }

    std::puts("[dsv41 stock MLX parity] wide short-row, 6-chunk concat, 1M all-equal & cand_mask (single+seg) exact at 0 ULP");
}

void require_equal_bits(const Array& want, const Array& got, std::string_view label) {
    if (want.shape() != got.shape() || want.dtype() != got.dtype()) {
        throw std::runtime_error(std::string(label) + ": shape/dtype mismatch");
    }
    auto w = mx::contiguous(want);
    auto g = mx::contiguous(got);
    auto wv = w.dtype() == mx::float32 ? mx::view(w, mx::uint32) : w;
    auto gv = g.dtype() == mx::float32 ? mx::view(g, mx::uint32) : g;
    if (!mx::array_equal(wv, gv).item<bool>()) {
        auto diff = mx::not_equal(wv, gv);
        const int bad = mx::sum(mx::astype(diff, mx::int32)).item<int>();
        const uint32_t first = mx::argmax(mx::reshape(diff, {-1})).item<uint32_t>();
        throw std::runtime_error(std::string(label) + ": " + std::to_string(bad) +
                                 " bit mismatches, first=" + std::to_string(first));
    }
}

Array synth_bf16(const mx::Shape& shape, uint32_t seed, float scale) {
    size_t n = 1;
    for (auto d : shape) n *= static_cast<size_t>(d);
    std::vector<float> vals(n);
    uint32_t x = seed;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        vals[i] = static_cast<float>(static_cast<int32_t>(x)) * (1.0f / 2147483648.0f) * scale;
    }
    return mx::astype(Array(vals.data(), shape, mx::float32), mx::bfloat16);
}

void test_grouped_slab_scorer_parity() {
    if (!indexer_nax_route(mx::bfloat16, 32, 128, 32)) {
        std::puts("[dsv41 grouped slab scorer] skipped (NAX unavailable)");
        return;
    }
    constexpr int kHeads = 32;
    constexpr int kDim = 128;
    constexpr int kGs = 32;
    constexpr int kBlock = 8;
    constexpr int kIdxStride = kDim / 2 + kDim / kGs;

    // 1. Cross-K=64 cancellation and non-associative head sum adversarial check (W=1 R=4,5).
    for (const int rows : {4, 5}) {
        constexpr int kS = 1024;
        auto major = mx::ones({kS, 96}, mx::bfloat16);
        auto minor = mx::zeros({kS, 32}, mx::bfloat16);
        auto k_mat = mx::concatenate({major, minor}, 1);
        std::array<float, kDim> cancel{};
        cancel[0] = 1.0f;
        cancel[64] = -1.0f;
        cancel[96] = 0x1p-27f;
        k_mat = mx::slice_update(k_mat, mx::astype(Array(cancel.data(), {1, kDim}), mx::bfloat16),
                                 {kS - 1, 0}, {kS, kDim});
        Array slab = quant::pack_fp4_ue8m0_gpu(k_mat, kGs);
        Array iq = mx::ones({rows, kHeads, kDim}, mx::bfloat16);
        std::vector<float> iw_v(static_cast<size_t>(rows) * kHeads, 0.0f);
        for (int r = 0; r < rows; ++r) {
            iw_v[static_cast<size_t>(r) * kHeads + 0] = 1.0f;
            iw_v[static_cast<size_t>(r) * kHeads + 1] = 0x1p-24f;
            iw_v[static_cast<size_t>(r) * kHeads + 2] = 0x1p-24f;
            iw_v[static_cast<size_t>(r) * kHeads + 3] = 0x1p-24f;
            iw_v[static_cast<size_t>(r) * kHeads + 4] = 0.5f;
        }
        Array iw = mx::astype(Array(iw_v.data(), {rows, kHeads}, mx::float32), mx::bfloat16);
        Array zmask = make_host_zero_uint32_1x1();
        mx::eval(slab, iq, iw, zmask);

        std::array<Array, 1> slabs{slab};
        std::vector<int32_t> vis(static_cast<size_t>(rows));
        std::vector<int32_t> sids(static_cast<size_t>(rows), 0);
        std::vector<int32_t> src(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r) {
            vis[static_cast<size_t>(r)] = kS - (rows - 1 - r);
            src[static_cast<size_t>(r)] = r;
        }
        auto got_both = indexer_score_nax_cohort_chunk_gpu<true>(
            iq, iw, zmask, slabs, vis, sids, src, kS, false, kBlock, 1, kIdxStride, kGs);
        auto got_keys = indexer_score_nax_cohort_chunk_gpu<false>(
            iq, iw, zmask, slabs, vis, sids, src, kS, false, kBlock, 1, kIdxStride, kGs);
        mx::eval(got_both);
        mx::eval(got_keys);

        for (int r = 0; r < rows; ++r) {
            const std::array<int32_t, 1> v1{vis[static_cast<size_t>(r)]};
            const std::array<int32_t, 1> s1{0};
            const std::array<int32_t, 1> q1{r};
            auto want = indexer_score_nax_cohort_chunk_gpu<true>(
                iq, iw, zmask, slabs, v1, s1, q1, kS, false, kBlock, 1, kIdxStride, kGs);
            mx::eval(want);
            require_equal_bits(want[0], mx::slice(got_both[0], {r, 0}, {r + 1, kS}),
                               "grouped cancel keys R=" + std::to_string(rows) + " r=" + std::to_string(r));
            require_equal_bits(want[1], mx::slice(got_both[1], {r, 0}, {r + 1, kS / kBlock}),
                               "grouped cancel block_keys R=" + std::to_string(rows) + " r=" + std::to_string(r));
            require_equal_bits(want[0], mx::slice(got_keys[0], {r, 0}, {r + 1, kS}),
                               "grouped cancel keys-only R=" + std::to_string(rows) + " r=" + std::to_string(r));
        }
    }

    // 2. Mixed non-contiguous slabs, >MaxSlabGroup rows, ragged tile-boundary vis_lens, masked=true.
    {
        constexpr int kS = 2048;
        constexpr int kC = 14;
        Array iq = synth_bf16({kC, kHeads, kDim}, 9101u, 0.8f);
        Array iw = synth_bf16({kC, kHeads}, 9102u, 0.8f);
        Array slab0 = quant::pack_fp4_ue8m0_gpu(synth_bf16({kS, kDim}, 9103u, 0.8f), kGs);
        Array slab1 = quant::pack_fp4_ue8m0_gpu(synth_bf16({kS, kDim}, 9104u, 0.8f), kGs);
        const int words = (kS / kBlock + 31) / 32;
        std::vector<uint32_t> mbits(static_cast<size_t>(kC) * words, 0u);
        uint32_t st = 9105u;
        for (int r = 0; r < kC; ++r) {
            for (int w = 0; w < words; ++w) {
                // Leave row 0 all-masked in even words to exercise mixed all-masked / active tiles.
                st = st * 1664525u + 1013904223u;
                mbits[static_cast<size_t>(r) * words + w] = (r == 0 && (w % 2 == 0)) ? 0u : (st ^ (st >> 7));
            }
        }
        Array mask(mbits.data(), {kC, words}, mx::uint32);
        mx::eval(iq, iw, slab0, slab1, mask);

        std::array<Array, 2> slabs{slab0, slab1};
        const std::array<int32_t, kC> vis{31, 32, 33, 255, 256, 257, 513, 1023, 1024, 1500, 2045, 2046, 2047, 2048};
        const std::array<int32_t, kC> sids{0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0};
        const std::array<int32_t, kC> src{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};

        auto got = indexer_score_nax_cohort_chunk_gpu<true>(
            iq, iw, mask, slabs, vis, sids, src, kS, true, kBlock, words, kIdxStride, kGs);
        mx::eval(got);
        for (int r = 0; r < kC; ++r) {
            const std::array<int32_t, 1> v1{vis[static_cast<size_t>(r)]};
            const std::array<int32_t, 1> s1{sids[static_cast<size_t>(r)]};
            const std::array<int32_t, 1> q1{src[static_cast<size_t>(r)]};
            Array m1 = mx::slice(mask, {r, 0}, {r + 1, words});
            auto want = indexer_score_nax_cohort_chunk_gpu<true>(
                iq, iw, m1, slabs, v1, s1, q1, kS, true, kBlock, words, kIdxStride, kGs);
            mx::eval(want);
            require_equal_bits(want[0], mx::slice(got[0], {r, 0}, {r + 1, kS}),
                               "grouped mixed masked keys r=" + std::to_string(r));
            require_equal_bits(want[1], mx::slice(got[1], {r, 0}, {r + 1, kS / kBlock}),
                               "grouped mixed masked block_keys r=" + std::to_string(r));
        }
    }

    // 3. Long-context W=1 R=5 and W=4 R=4 at S=65536 bit-exact against single-row scorer.
    for (const auto& [W, R] : std::array<std::pair<int, int>, 2>{{{1, 5}, {4, 4}}}) {
        constexpr int kS = 65536;
        const int C = W * R;
        Array iq = synth_bf16({C, kHeads, kDim}, 9200u + C, 0.7f);
        Array iw = synth_bf16({C, kHeads}, 9300u + C, 0.7f);
        std::vector<Array> slabs;
        std::vector<int32_t> vis, sids, src;
        for (int w = 0; w < W; ++w) {
            slabs.push_back(quant::pack_fp4_ue8m0_gpu(synth_bf16({kS, kDim}, 9400u + w * 11u, 0.7f), kGs));
            for (int r = 0; r < R; ++r) {
                vis.push_back(kS - (R - 1 - r));
                sids.push_back(w);
                src.push_back(w * R + r);
            }
        }
        Array zmask = make_host_zero_uint32_1x1();
        mx::eval(iq, iw, zmask);
        mx::eval(slabs);

        auto got = indexer_score_nax_cohort_chunk_gpu<false>(
            iq, iw, zmask, slabs, vis, sids, src, kS, false, kBlock, 1, kIdxStride, kGs);
        mx::eval(got);
        for (int r : {0, C / 2, C - 1}) {
            const std::array<int32_t, 1> v1{vis[static_cast<size_t>(r)]};
            const std::array<int32_t, 1> s1{sids[static_cast<size_t>(r)]};
            const std::array<int32_t, 1> q1{src[static_cast<size_t>(r)]};
            auto want = indexer_score_nax_cohort_chunk_gpu<false>(
                iq, iw, zmask, slabs, v1, s1, q1, kS, false, kBlock, 1, kIdxStride, kGs);
            mx::eval(want);
            require_equal_bits(want[0], mx::slice(got[0], {r, 0}, {r + 1, kS}),
                               "grouped long W=" + std::to_string(W) + " R=" + std::to_string(R) +
                                   " r=" + std::to_string(r));
        }
        mx::synchronize();
    }

    std::puts("[dsv41 grouped slab scorer] cancellation, mixed-slab masked & 64K W1R5/W4R4 exact at 0 ULP");
}

void test_single_session_verify_selector_parity() {
    constexpr int heads = 32;
    constexpr int dim = 128;
    constexpr int gs = 32;
    if (!indexer_nax_route(mx::bfloat16, heads, dim, gs)) {
        std::puts("[dsv41 single-session verify] skipped (NAX unavailable)");
        return;
    }

    constexpr int period = 257;
    constexpr int max_rows = 16;
    const auto cfg = Config::production_40();
    const auto iq_base = synth_bf16({max_rows - 2, heads, dim}, 9501u, 0.7f);
    // Row 0: random bf16; Row 1: zero query (all-equal tied scores); Row 2: NaN weight boundary; Rows 3..15: random bf16.
    const auto iq = mx::concatenate({mx::slice(iq_base, {0, 0, 0}, {1, heads, dim}),
                                     mx::zeros({1, heads, dim}, mx::bfloat16),
                                     synth_bf16({1, heads, dim}, 9504u, 0.7f),
                                     mx::slice(iq_base, {1, 0, 0}, {max_rows - 2, heads, dim})}, 0);
    const auto iw_base = synth_bf16({max_rows - 2, heads}, 9502u, 0.7f);
    const auto nan_row = mx::full({1, heads}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
    const auto tie_w = mx::ones({1, heads}, mx::bfloat16);
    const auto iw = mx::concatenate({mx::slice(iw_base, {0, 0}, {1, heads}),
                                     tie_w,
                                     nan_row,
                                     mx::slice(iw_base, {1, 0}, {max_rows - 2, heads})}, 0);
    const auto tile = quant::pack_fp4_ue8m0_gpu(synth_bf16({period, dim}, 9503u, 0.7f), gs);
    mx::eval(iq, iw, tile);

    for (const int context : {8192, 65536, 200007}) {
        for (const int layer : {cfg.kv_sources.front(), cfg.candidate_source_layer}) {
            Session session(cfg);
            auto& pool = session.global_pools[static_cast<size_t>(cfg.kv_source_index(layer))];
            const int ratio = cfg.compress_ratio(layer);
            const int vis = context / ratio;
            const auto packed = mx::slice(mx::tile(tile, {(vis + period - 1) / period, 1}),
                                          {0, 0}, {vis, pool.index_stride()});
            pool.append_gpu(mx::zeros({vis, pool.main_stride()}, mx::uint8), packed);
            const std::array<int, 5> widths{1, 4, 6, 12, 16};
            for (const int rows : widths) {
                const int start = context - rows;
                const auto iq_sub = mx::slice(iq, {0, 0, 0}, {rows, heads, dim});
                const auto iw_sub = mx::slice(iw, {0, 0}, {rows, heads});
                std::vector<LaneSharedAttn> shared(1);
                auto grouped = attention_select_globals_ragged_cohort_batched(
                    &iq_sub, &iw_sub, {start}, {rows}, layer, {&session}, shared, false);
                require_true(grouped.batched_topk.has_value(), "verification uses the batched selector");
                mx::eval(*grouped.batched_topk);
                for (int r = 0; r < rows; ++r) {
                    const auto q = mx::slice(iq_sub, {r, 0, 0}, {r + 1, heads, dim});
                    const auto w = mx::slice(iw_sub, {r, 0}, {r + 1, heads});
                    std::vector<LaneSharedAttn> stock_shared(1);
                    const auto stock = attention_select_globals(
                        &q, &w, start + r, 1, layer, session, stock_shared[0], false);
                    require_equal_bits(std::get<1>(stock), std::get<1>(grouped.lanes[static_cast<size_t>(r)]),
                                       "single-session verify vs stock argpartition token IDs");
                    if (layer == cfg.candidate_source_layer) {
                        const Array& got_mask = (rows == 1) ? *shared[0].cand_mask
                                                            : shared[0].cand_by_row[static_cast<size_t>(r)];
                        require_equal_bits(*stock_shared[0].cand_mask, got_mask,
                                           "single-session verify vs stock argpartition candidate mask");
                        if (stock_shared[0].cand_blocks.has_value()) {
                            const Array& got_blocks = (rows == 1)
                                                          ? *shared[0].cand_blocks
                                                          : shared[0].cand_blocks_by_row[static_cast<size_t>(r)];
                            require_equal_bits(*stock_shared[0].cand_blocks, got_blocks,
                                               "single-session verify vs stock argpartition candidate blocks");
                        }
                    }
                }
            }
            mx::synchronize();
        }
    }
    std::puts("[dsv41 single-session verify] L2 and L20 widths 1, 4, 6, 12, 16 at 8K/64K/200K exact at 0 ULP vs argpartition");
}

void test_batched_candidate_reuse() {
    const auto cfg = Config::production_40();
    if (!indexer_nax_route(mx::bfloat16, cfg.index_n_heads, cfg.index_head_dim,
                           cfg.index_k_group_size)) return;

    constexpr char control[] = "VESPERFORGE_DSV41_COHORT_CAND_DIRECT";
    const char* old_value = std::getenv(control);
    const std::optional<std::string> old_control = old_value ? std::optional<std::string>(old_value) : std::nullopt;
    struct Shape {
        std::vector<int> ends;
        std::vector<int> lengths;
    };
    const std::array cases{
        Shape{{32768}, {4}},
        Shape{{32768, 32768}, {4, 4}},
        Shape{{16100, 100000, 84000}, {1, 4, 6}},
        Shape{{200000, 200000, 200000, 200000}, {6, 6, 6, 6}},
    };

    for (const auto& [ends, lengths] : cases) {
        const auto width = lengths.size();
        const int rows = std::accumulate(lengths.begin(), lengths.end(), 0);
        const int heads = cfg.index_n_heads;
        std::vector<std::unique_ptr<Session>> owners;
        std::vector<Session*> sessions;
        std::vector<int> starts;
        constexpr int period = 257;
        const int source = cfg.candidate_source_layer;
        const int owner = cfg.kv_source_index(source);
        for (size_t lane = 0; lane < width; ++lane) {
            owners.push_back(std::make_unique<Session>(cfg));
            sessions.push_back(owners.back().get());
            starts.push_back(ends[lane] - lengths[lane]);
            auto& pool = sessions.back()->global_pools[static_cast<size_t>(owner)];
            const auto tile = quant::pack_fp4_ue8m0_gpu(
                synth_bf16({period, cfg.index_head_dim}, 9560u + static_cast<uint32_t>(lane), 0.7f),
                cfg.index_k_group_size);
            const int end = ends[lane];
            const auto packed = mx::slice(mx::tile(tile, {(end + period - 1) / period, 1}),
                                          {0, 0}, {end, pool.index_stride()});
            pool.append_gpu(mx::zeros({end, pool.main_stride()}, mx::uint8), packed);
        }

        const auto iq = synth_bf16({rows, heads, cfg.index_head_dim}, 9550u, 0.7f);
        const auto inf = std::numeric_limits<float>::infinity();
        // Keep one finite row beside poisoned rows in the same session and in the same chunk.
        const auto iw = mx::concatenate({
            mx::full({1, heads}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16),
            mx::full({1, heads}, inf, mx::bfloat16),
            mx::full({1, heads}, -inf, mx::bfloat16),
            synth_bf16({rows - 3, heads}, 9551u, 0.7f),
        }, 0);
        auto select = [&](int layer, std::vector<LaneSharedAttn>& shared) {
            return attention_select_globals_ragged_cohort_batched(
                &iq, &iw, starts, lengths, layer, sessions, shared, false);
        };
        auto compare = [](const CohortGlobalSelection& want, const CohortGlobalSelection& got) {
            require_true(want.batched_topk && got.batched_topk, "all candidate test rows stay batched");
            require_equal_bits(*want.batched_topk, *got.batched_topk, "batched candidate Top-K");
            for (size_t r = 0; r < got.lanes.size(); ++r) {
                require_true(std::get<2>(want.lanes[r]) == std::get<2>(got.lanes[r]),
                             "candidate reuse keeps global selection state");
                require_equal_bits(std::get<1>(want.lanes[r]), std::get<1>(got.lanes[r]),
                                   "per-row candidate Top-K");
            }
        };

        std::vector<LaneSharedAttn> legacy(width), direct(width);
        ::setenv(control, "0", 1);
        const auto want_source = select(source, legacy);
        ::setenv(control, "1", 1);
        compare(want_source, select(source, direct));
        if (width == 1) {
            require_true(!direct.front().cand_mask_batched && !direct.front().cand_by_row.empty(),
                         "one stream keeps per-row candidates");
        } else {
            const auto& mask = direct.front().cand_mask_batched;
            require_true(mask && mask->shape(0) == rows, "candidate producer publishes one full carrier");
            int row = 0;
            for (size_t lane = 0; lane < width; ++lane) {
                const auto& shared = direct[lane];
                require_true(shared.cand_mask_batched && shared.cand_mask_batched->id() == mask->id() &&
                                 shared.cand_batched_row == row && !legacy[lane].cand_mask_batched &&
                                 shared.cand_by_row.empty() && shared.cand_blocks_by_row.empty() &&
                                 !shared.cand_mask && !shared.cand_blocks,
                             "lane shares the producer carrier without per-row candidate slices");
                row += lengths[lane];
            }
        }

        auto fallback = direct;
        if (width > 1) {
            // Give the first lane its own view to force the carrier identity check to fail.
            auto& first = fallback.front();
            const auto mask = *first.cand_mask_batched;
            first.cand_mask_batched = mx::slice(mask, {0, 0}, {lengths.front(), mask.shape(1)});
            if (first.cand_blocks_batched) {
                const auto blocks = *first.cand_blocks_batched;
                first.cand_blocks_batched = mx::slice(blocks, {0, 0}, {lengths.front(), blocks.shape(1)});
            }
        }
        for (int layer : {24, 28, 32, 36}) {
            const auto want = select(layer, legacy);
            compare(want, select(layer, direct));
            compare(want, select(layer, fallback));
            for (size_t lane = 0; lane < width; ++lane) {
                require_true(!fallback[lane].cand_mask_batched && !fallback[lane].cand_blocks_batched,
                             "fallback releases the batched references after unpacking");
                if (width > 1) {
                    require_true(direct[lane].cand_mask_batched && direct[lane].cand_by_row.empty() &&
                                     direct[lane].cand_blocks_by_row.empty(),
                                 "consumer keeps using the same carrier");
                }
            }
        }
        mx::synchronize();
    }
    if (old_control) ::setenv(control, old_control->c_str(), 1);
    else ::unsetenv(control);
    std::puts("[dsv41 candidate reuse] same-length, ragged, poisoned rows, and fallback exact at 0 ULP");
}

void test_sparse_attention_binds_one_global_slab() {
    constexpr int capacity_rows = 4096;
    constexpr int visible_rows = 1024;
    constexpr int query_rows = 6;
    auto cfg = Config::production_40();
    cfg.global_page_rows = capacity_rows;
    cfg.index_topk = visible_rows;
    const int layer = cfg.kv_sources.front();
    const int ratio = cfg.compress_ratio(layer);
    const int start = visible_rows * ratio - query_rows;
    Session session(cfg);
    auto& pool = session.global_pools.front();
    require_true(pool.main_slab_bytes(0).shape(0) == 1, "empty pool uses a dummy binding");

    // Leave a populated row just beyond the logical end after rollback.
    const auto main = quant::pack_fp4_e4m3_gpu(
        synth_bf16({visible_rows + 1, cfg.head_dim}, 1751u, 0.5f), cfg.global_kv_group_size);
    pool.append_gpu(main, mx::zeros({visible_rows + 1, pool.index_stride()}, mx::uint8));
    pool.truncate(visible_rows);
    const auto slab = pool.main_slab_bytes(visible_rows);
    const auto prefix = pool.main_view(visible_rows);
    mx::eval(slab, prefix);
    require_true(slab.shape(0) == capacity_rows && slab.flags().row_contiguous &&
                     slab.buffer_size() == slab.nbytes() && slab.nbytes() - prefix.nbytes() > 16384,
                 "bind the whole row-contiguous allocation with more than 16 KiB of slack");
    require_true(slab.data<uint8_t>() == prefix.data<uint8_t>(), "visible prefix aliases the slab");
    require_equal_bits(mx::slice(main, {0, 0}, {visible_rows, pool.main_stride()}), prefix,
                       "visible main KV bytes");

    for (int invalid : {-1, visible_rows + 1, capacity_rows + 1}) {
        bool rejected = false;
        try {
            (void)pool.main_slab_bytes(invalid);
        } catch (const std::out_of_range&) {
            rejected = true;
        }
        require_true(rejected, "main slab rejects requests outside the stored visible range");
    }

    // Tied index scores select every causal row, including the last visible index.
    const auto iq = mx::zeros({query_rows, cfg.index_n_heads, cfg.index_head_dim}, mx::bfloat16);
    const auto iw = mx::ones({query_rows, cfg.index_n_heads}, mx::bfloat16);
    std::vector<LaneSharedAttn> shared(1);
    const auto selected = attention_select_globals_ragged_cohort_batched(
        &iq, &iw, {start}, {query_rows}, layer, {&session}, shared, false);

    const auto swa = quant::pack_fp8_ue8m0_gpu(
        synth_bf16({cfg.swa_ring_size, cfg.head_dim}, 1752u, 0.5f), cfg.swa_main_group_size);
    const auto sink = mx::zeros({cfg.num_heads}, mx::float32);
    std::vector<SparseAttnLane> lanes;
    std::vector<SparseAttnLane> sliced_lanes;
    require_true(selected.lanes.size() == query_rows, "selector supplies one binding per query");
    for (int r = 0; r < query_rows; ++r) {
        const int visible = (start + r + 1) / ratio;
        const auto& [global_main, topk, has_global] = selected.lanes[static_cast<size_t>(r)];
        require_true(has_global && global_main.id() == slab.id(), "all queries bind the same global slab ID");
        require_equal_i32(mx::reshape(mx::arange(0, visible, mx::int32), {1, visible}), topk,
                          "Top-K stops at the row's causal boundary");
        lanes.push_back({synth_bf16({1, cfg.num_heads, cfg.head_dim}, 1753u + uint32_t(r), 0.4f),
                         swa, global_main, topk, Array(0.0f), start + r, cfg.window_size,
                         cfg.swa_ring_size, 0, 0, true, has_global});
        sliced_lanes.push_back(lanes.back());
        sliced_lanes.back().global_main = pool.main_view(visible);
    }

    const Array* batched_topk = selected.batched_topk ? &*selected.batched_topk : nullptr;
    if (batched_topk) {
        for (int r = 0; r < query_rows; ++r) {
            const int visible = (start + r + 1) / ratio;
            const auto tail = mx::slice(*batched_topk, {r, visible}, {r + 1, visible_rows});
            require_equal_i32(mx::full({1, visible_rows - visible}, -1, mx::int32), tail,
                              "batched Top-K masks slots past the causal boundary");
        }
    }
    const auto got = sparse_attn_split_gpu(lanes, sink, cfg.swa_main_group_size,
                                           cfg.global_kv_group_size, nullptr, batched_topk);
    const auto want = sparse_attn_split_gpu(sliced_lanes, sink, cfg.swa_main_group_size,
                                            cfg.global_kv_group_size);
    require_equal_bits(mx::view(want, mx::uint16), mx::view(got, mx::uint16),
                       "whole-slab sparse attention output");
    std::puts("[dsv41 sparse attention] one slab ID across six queries, causal bounds, and prefix parity at 0 ULP");
}

// Baseline 4-SG single-SG-reduction compact cone kernel for 0-ULP parity and ABBA benchmarking.
template <bool StoreScores>
std::vector<Array> ref_indexer_score_nax_compact_4sg_gpu(
    const Array& iq,
    const Array& iw,
    const Array& cand_mask,
    std::span<const Array> unique_slabs,
    std::span<const int32_t> vis_lens,
    std::span<const int32_t> slab_ids,
    std::span<const int32_t> src_rows,
    int max_kn,
    bool uses_cands,
    int block_size,
    int mask_words,
    int idx_stride,
    int gs,
    const Array& compact_blocks) {
    const int c_lanes = static_cast<int>(vis_lens.size());
    static const auto kernel = [] {
        std::vector<std::string> inputs{"iq", "iw", "cand_mask", "params", "compact_blocks"};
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
        constexpr int max_rows = 32;
        constexpr int tg_threads = 128;
        const int c_lanes = params[0];
        const int max_kn = params[1];
        const int masked = params[2];
        const int block_size = params[3];
        const int mask_words = params[4];
        const int l = int(threadgroup_position_in_grid.y);
        if (l >= c_lanes) return;
        const int vis_len = params[6 + l];
        const int slab_id = params[6 + max_rows + l];
        const int q_row = params[6 + 2 * max_rows + l];
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int tid = int(thread_index_in_threadgroup);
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
        alignas(16) threadgroup bfloat bank[tile * bank_stride];
        alignas(16) threadgroup bfloat reduced[heads][dot_stride];
        threadgroup uint tg_any_keep;

        using Extents = metal::dextents<int32_t, 2>;
        using Strides = metal::array<int32_t, 2>;
        using DeviceTile = metal::tensor<device bfloat, Extents, metal::tensor_inline>;
        using SharedTile = metal::tensor<threadgroup bfloat, Extents, metal::tensor_inline>;

        const auto global_row = [&](int col) {
            const int block = compact_blocks[size_t(l) * (max_kn / block_size) + col / block_size];
            if (block < 0) return vis_len;
            const long row = long(block) * long(block_size) + long(col % block_size);
            return row < long(vis_len) ? int(row) : vis_len;
        };
        for (int t = 0; t < TILES; ++t) {
            const int first = span_first + t * tile;
            if (first >= max_kn) break;
            const int col = first + lane;
            const bool in_out = col < max_kn;
            const int g = in_out ? global_row(col) : vis_len;
            const bool in_vis = g >= 0 && g < vis_len;

            bool keep = false;
            if (sg == 0) {
                keep = in_vis;
                if (keep && masked != 0) {
                    const int b = g / block_size;
                    keep = ((cand_mask[size_t(l) * mask_words + (b >> 5)] >> (b & 31)) & 1u) != 0u;
                }
                const bool any_keep = simd_any(keep);
                if (lane == 0) tg_any_keep = any_keep ? 1u : 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tg_any_keep == 0u) {
                if (sg == 0 && in_out) {
                    const size_t out_idx = size_t(l) * max_kn + col;
                    DSV41_STORE_SCORE(out_idx, -INFINITY);
                    keys[out_idx] = dsv41_score_to_sort_key(-INFINITY, uint(g));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }

            for (int i = tid; i < tile * (dim / 8); i += tg_threads) {
                const int col = i / (dim / 8);
                const int word = i % (dim / 8);
                bfloat4 lo = bfloat4(0);
                bfloat4 hi = bfloat4(0);
                const int src = first + col < max_kn ? global_row(first + col) : vis_len;
                if (src >= 0 && src < vis_len) {
                    const device uchar* k_row = index_k + size_t(src) * IDX_STRIDE;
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
            threadgroup_barrier(mem_flags::mem_threadgroup);

            DeviceTile query((device bfloat*)iq + size_t(q_row) * heads * dim, Extents(dim, heads), Strides{1, dim});
            SharedTile key_tile(bank, Extents(dim, tile), Strides{1, bank_stride});
            constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
                heads, tile, half_dim, false, true, true,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
            using Left = decltype(query.template slice<half_dim, heads>(0, 0));
            using Right = decltype(key_tile.template slice<half_dim, tile>(0, 0));
            mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
            auto lo = op.template get_destination_cooperative_tensor<Left, Right, float>();
            auto hi = op.template get_destination_cooperative_tensor<Left, Right, float>();
            for (uint16_t i = 0; i < lo.get_capacity(); ++i) {
                lo[i] = 0.0f;
                hi[i] = 0.0f;
            }
            auto q_lo = query.template slice<half_dim, heads>(0, 0);
            auto key_lo = key_tile.template slice<half_dim, tile>(0, 0);
            op.run(q_lo, key_lo, lo);
            auto q_hi = query.template slice<half_dim, heads>(half_dim, 0);
            auto key_hi = key_tile.template slice<half_dim, tile>(half_dim, 0);
            op.run(q_hi, key_hi, hi);
            auto dots = op.template get_destination_cooperative_tensor<Left, Right, bfloat>();
            for (uint16_t i = 0; i < lo.get_capacity(); ++i) dots[i] = bfloat(lo[i] + hi[i]);
            SharedTile target(&reduced[0][0], Extents(tile, heads), Strides{1, dot_stride});
            dots.store(target);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0) {
                float sum = 0.0f;
                if (keep) {
                    for (int h = 0; h < heads; ++h) {
                        const float dot = float(reduced[h][lane]);
                        const float relu = dot > 0.0f ? dot : 0.0f;
                        sum += float(bfloat(relu * float(iw[q_row * heads + h])));
                    }
                }
                if (in_out) {
                    const size_t out_idx = size_t(l) * max_kn + col;
                    const float score = keep ? float(bfloat(sum)) : -INFINITY;
                    DSV41_STORE_SCORE(out_idx, score);
                    keys[out_idx] = dsv41_score_to_sort_key(score, uint(g));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        )metal";
        return vf::metal_kernel(
            StoreScores ? "vf_ref_dsv41_indexer_compact_4sg_scores" : "vf_ref_dsv41_indexer_compact_4sg_keys",
            inputs,
            StoreScores ? std::vector<std::string>{"scores", "keys"} : std::vector<std::string>{"keys"},
            body,
            std::string("#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n") +
                quant::kQuantMetalHeader +
                (StoreScores ? "\n#define DSV41_STORE_SCORE(i, x) scores[i] = (x)\n"
                             : "\n#define DSV41_STORE_SCORE(i, x) ((void)0)\n"));
    }();

    std::array<int32_t, 6 + 3 * kIndexerCohortMaxChunkLanes> pvals{};
    pvals[0] = c_lanes;
    pvals[1] = max_kn;
    pvals[2] = uses_cands ? 1 : 0;
    pvals[3] = block_size;
    pvals[4] = mask_words;
    pvals[5] = idx_stride;
    for (int l = 0; l < c_lanes; ++l) {
        pvals[6 + l] = vis_lens[static_cast<size_t>(l)];
        pvals[6 + kIndexerCohortMaxChunkLanes + l] = slab_ids[static_cast<size_t>(l)];
        pvals[6 + 2 * kIndexerCohortMaxChunkLanes + l] = src_rows[static_cast<size_t>(l)];
    }
    auto pbuf = mx::allocator::malloc(sizeof(pvals));
    std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
    Array params(std::move(pbuf), {static_cast<int>(pvals.size())}, mx::int32);

    std::vector<Array> inputs;
    inputs.reserve(5 + kIndexerCohortMaxSlabs);
    inputs.push_back(mx::contiguous(iq));
    inputs.push_back(mx::contiguous(iw));
    inputs.push_back(mx::contiguous(cand_mask));
    inputs.push_back(std::move(params));
    inputs.push_back(mx::contiguous(compact_blocks));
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
                  {spans * 128, c_lanes, 1}, {128, 1, 1},
                  {{"TILES", indexer_nax_tiles}, {"GS", gs}, {"IDX_STRIDE", idx_stride}},
                  std::nullopt, false, {});
}

void test_compact_cone_4sg_and_w16_long_parity() {
    if (!indexer_nax_route(mx::bfloat16, 32, 128, 32)) {
        std::puts("[dsv41 compact cone 4sg-red] skipped (NAX unavailable)");
        return;
    }
    constexpr int kHeads = 32;
    constexpr int kDim = 128;
    constexpr int kGs = 32;
    constexpr int kBlock = 8;
    constexpr int kIdxStride = kDim / 2 + kDim / kGs;

    // 0. Cross-K=64 cancellation and non-associative head-sum adversarial check in compact mode.
    {
        constexpr int kS = 512;
        constexpr int kBlocks = 32;
        constexpr int kSlots = kBlocks * kBlock;
        auto major = mx::ones({kS, 96}, mx::bfloat16);
        auto minor = mx::zeros({kS, 32}, mx::bfloat16);
        auto k_mat = mx::concatenate({major, minor}, 1);
        std::array<float, kDim> cancel{};
        cancel[0] = 1.0f;
        cancel[64] = -1.0f;
        cancel[96] = 0x1p-27f;
        k_mat = mx::slice_update(k_mat, mx::astype(Array(cancel.data(), {1, kDim}), mx::bfloat16),
                                 {kS - 1, 0}, {kS, kDim});
        Array slab = quant::pack_fp4_ue8m0_gpu(k_mat, kGs);
        Array iq = mx::ones({2, kHeads, kDim}, mx::bfloat16);
        std::vector<float> iw_v(2 * kHeads, 0.0f);
        for (int r = 0; r < 2; ++r) {
            iw_v[static_cast<size_t>(r) * kHeads + 0] = 1.0f;
            iw_v[static_cast<size_t>(r) * kHeads + 1] = 0x1p-24f;
            iw_v[static_cast<size_t>(r) * kHeads + 2] = 0x1p-24f;
            iw_v[static_cast<size_t>(r) * kHeads + 3] = 0x1p-24f;
            iw_v[static_cast<size_t>(r) * kHeads + 4] = 0.5f;
        }
        Array iw = mx::astype(Array(iw_v.data(), {2, kHeads}, mx::float32), mx::bfloat16);
        std::vector<int32_t> blks(2 * kBlocks);
        for (int r = 0; r < 2; ++r) {
            for (int j = 0; j < kBlocks; ++j) {
                blks[static_cast<size_t>(r) * kBlocks + j] = (j == kBlocks - 1) ? (kS / kBlock - 1) : j * 2;
            }
        }
        Array blocks(blks.data(), {2, kBlocks}, mx::int32);
        Array zmask = make_host_zero_uint32_1x1();
        mx::eval(slab, iq, iw, blocks, zmask);
        std::array<Array, 1> slabs{slab};
        const std::array<int32_t, 2> vis{kS, kS - 1};
        const std::array<int32_t, 2> sids{0, 0};
        const std::array<int32_t, 2> src{0, 1};
        auto want = ref_indexer_score_nax_compact_4sg_gpu<false>(
            iq, iw, zmask, slabs, vis, sids, src, kSlots, false, kBlock, 1, kIdxStride, kGs, blocks);
        auto got = indexer_score_nax_cohort_chunk_gpu<false>(
            iq, iw, zmask, slabs, vis, sids, src, kSlots, false, kBlock, 1, kIdxStride, kGs, &blocks);
        mx::eval(want);
        mx::eval(got);
        require_equal_bits(keys64_to_keys16(want[0]), got[0], "compact 4sg-red cancel keys16");
    }

    // 1. W=16 (4 sessions x 4 rows), 200K table, compact_cone 2048 blocks (16,384 slots) bit-exact vs 4-SG ref.
    {
        constexpr int kSessions = 4;
        constexpr int kRowsPerSession = 4;
        constexpr int kC = kSessions * kRowsPerSession;
        constexpr int kVis = 200000;
        constexpr int kTopkBlocks = 2048;
        constexpr int kCompactSlots = kTopkBlocks * kBlock;
        const int num_blocks = (kVis + kBlock - 1) / kBlock;
        const int mask_words = (num_blocks + 31) / 32;

        Array iq = synth_bf16({kC, kHeads, kDim}, 12101u, 0.7f);
        Array iw = synth_bf16({kC, kHeads}, 12102u, 0.7f);
        std::vector<Array> slabs;
        std::vector<int32_t> vis, sids, src;
        slabs.reserve(kSessions);
        for (int s = 0; s < kSessions; ++s) {
            slabs.push_back(quant::pack_fp4_ue8m0_gpu(synth_bf16({kVis, kDim}, 12200u + s * 19u, 0.7f), kGs));
            for (int r = 0; r < kRowsPerSession; ++r) {
                vis.push_back(kVis - (kRowsPerSession - 1 - r) * 3);
                sids.push_back(s);
                src.push_back(s * kRowsPerSession + r);
            }
        }
        std::vector<int32_t> blk_host(static_cast<size_t>(kC) * kTopkBlocks, -1);
        std::vector<uint32_t> mask_host(static_cast<size_t>(kC) * mask_words, 0u);
        for (int r = 0; r < kC; ++r) {
            const int row_blocks = (vis[static_cast<size_t>(r)] + kBlock - 1) / kBlock;
            for (int j = 0; j < kTopkBlocks; ++j) {
                // Include negative pad blocks on row 0 tail and stride across the 200K range.
                if (r == 0 && j >= kTopkBlocks - 12) {
                    blk_host[static_cast<size_t>(r) * kTopkBlocks + j] = -1;
                    continue;
                }
                const int b = (j * 11 + r * 3) % row_blocks;
                blk_host[static_cast<size_t>(r) * kTopkBlocks + j] = b;
                // Mask out every 9th block to exercise mixed active/masked tiles and all-masked tiles.
                if ((j % 9) != 0 && !(r == 1 && j >= 64 && j < 96)) {
                    mask_host[static_cast<size_t>(r) * mask_words + (b >> 5)] |= (1u << (b & 31));
                }
            }
        }
        Array blocks(blk_host.data(), {kC, kTopkBlocks}, mx::int32);
        Array mask(mask_host.data(), {kC, mask_words}, mx::uint32);
        mx::eval(iq, iw, blocks, mask);
        mx::eval(slabs);

        auto want_keys = ref_indexer_score_nax_compact_4sg_gpu<false>(
            iq, iw, mask, slabs, vis, sids, src, kCompactSlots, true, kBlock, mask_words, kIdxStride, kGs, blocks);
        auto got_keys = indexer_score_nax_cohort_chunk_gpu<false>(
            iq, iw, mask, slabs, vis, sids, src, kCompactSlots, true, kBlock, mask_words, kIdxStride, kGs, &blocks);
        mx::eval(want_keys);
        mx::eval(got_keys);
        require_equal_bits(keys64_to_keys16(want_keys[0]), got_keys[0], "compact 4sg-red W=16 200K keys16");

        // Also check end-to-end Top-K parity on compact 16,384 slots.
        std::vector<int32_t> cvis(kC, kCompactSlots);
        Array want_topk = ref_indexer_topk_256_gpu(want_keys[0], cvis, 512);
        Array got_topk = indexer_topk_ragged_hist_gpu(got_keys[0], cvis, 512, &blocks, kBlock);
        mx::eval(want_topk, got_topk);
        require_equal_i32(want_topk, got_topk, "compact 4sg-red W=16 topk");

        // 2. Session-aligned chunking {4, 4, 4, 4} vs unaligned {5, 5, 5, 1} on W=16 200K uncompacted table.
        Array zmask = make_host_zero_uint32_1x1();
        auto run_chunked = [&](std::span<const int> sizes) {
            std::vector<Array> key_chunks;
            std::vector<int32_t> cids, lrows, cv, cmk;
            int off = 0;
            for (size_t ci = 0; ci < sizes.size(); ++ci) {
                const int cnt = sizes[ci];
                std::vector<Array> u_slabs;
                std::vector<int32_t> s_map(kSessions, -1);
                std::vector<int32_t> v_sub, s_sub, q_sub;
                int mk = 0;
                for (int j = 0; j < cnt; ++j) {
                    const int idx = off + j;
                    const int sid_g = sids[static_cast<size_t>(idx)];
                    if (s_map[static_cast<size_t>(sid_g)] < 0) {
                        s_map[static_cast<size_t>(sid_g)] = static_cast<int32_t>(u_slabs.size());
                        u_slabs.push_back(slabs[static_cast<size_t>(sid_g)]);
                    }
                    mk = std::max(mk, vis[static_cast<size_t>(idx)]);
                    v_sub.push_back(vis[static_cast<size_t>(idx)]);
                    s_sub.push_back(s_map[static_cast<size_t>(sid_g)]);
                    q_sub.push_back(src[static_cast<size_t>(idx)]);
                    cids.push_back(static_cast<int32_t>(ci));
                    lrows.push_back(j);
                    cv.push_back(vis[static_cast<size_t>(idx)]);
                }
                for (int j = 0; j < cnt; ++j) cmk.push_back(mk);
                auto sc = indexer_score_nax_cohort_chunk_gpu<false>(
                    iq, iw, zmask, u_slabs, v_sub, s_sub, q_sub, mk, false, kBlock, 1, kIdxStride, kGs);
                key_chunks.push_back(std::move(sc[0]));
                off += cnt;
            }
            return indexer_topk_ragged_hist_chunks_gpu(key_chunks, cids, lrows, cv, cmk, 512);
        };
        const std::array<int, 4> old_chunks{5, 5, 5, 1};
        const std::array<int, 4> new_chunks{4, 4, 4, 4};
        Array topk_old = run_chunked(old_chunks);
        Array topk_new = run_chunked(new_chunks);
        mx::eval(topk_old, topk_new);
        require_equal_i32(topk_old, topk_new, "W=16 200K aligned {4,4,4,4} vs unaligned {5,5,5,1}");
        mx::synchronize();
    }

    std::puts("[dsv41 compact cone 4sg-red & W=16 200K] 0-ULP parity passed");
}

struct TimingStats {
    double batch_wall_ms = 0.0;
    double wall_ms = 0.0;
};

template <class Fn>
TimingStats measure_kernel(Fn&& fn, int warmup, int reps, int batch_iters) {
    for (int i = 0; i < warmup; ++i) {
        auto out = fn();
        mx::eval(out);
    }
    mx::synchronize();

    std::vector<double> batch_samples;
    batch_samples.reserve(static_cast<size_t>(reps));
    for (int r = 0; r < reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<Array> outs;
        outs.reserve(static_cast<size_t>(batch_iters));
        for (int b = 0; b < batch_iters; ++b) {
            outs.push_back(fn());
        }
        mx::eval(outs);
        mx::synchronize();
        const auto t1 = std::chrono::steady_clock::now();
        batch_samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() / batch_iters);
    }

    std::vector<double> wall_samples;
    wall_samples.reserve(static_cast<size_t>(reps));
    for (int r = 0; r < reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        auto out = fn();
        mx::eval(out);
        mx::synchronize();
        const auto t1 = std::chrono::steady_clock::now();
        wall_samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    std::sort(batch_samples.begin(), batch_samples.end());
    std::sort(wall_samples.begin(), wall_samples.end());
    return {
        batch_samples[batch_samples.size() / 2],
        wall_samples[wall_samples.size() / 2],
    };
}

void run_bench(std::string_view single_mode) {
    constexpr int kTopk = 512;
    constexpr int kWarmup = 5;
    constexpr int kReps = 11;

    const std::array<int, 5> sizes{16384, 32768, 65536, 131072, 200000};
    const std::array<int, 4> widths{1, 4, 16, 32};

    if (single_mode.empty()) {
        std::puts("op,W,S,ref_batch_wall_ms,new_batch_wall_ms,batch_wall_speedup_pct,ref_wall_ms,new_wall_ms,wall_speedup_pct");
    } else {
        std::puts("mode,op,W,S,batch_wall_ms,wall_ms");
    }

    for (int w : widths) {
        for (int s : sizes) {
            const int batch_iters = (w == 32 && s >= 131072) ? 4 : 8;
            std::vector<int32_t> vis_lens(static_cast<size_t>(w), s);
            std::vector<uint64_t> kh(static_cast<size_t>(w) * static_cast<size_t>(s));
            for (int r = 0; r < w; ++r) {
                fill_row(nullptr, kh.data() + static_cast<size_t>(r) * static_cast<size_t>(s),
                         s, s, Pattern::random_bf16,
                         31337u + static_cast<uint32_t>(s) + static_cast<uint32_t>(r) * 17u);
            }
            Array keys(kh.data(), {w, s}, mx::uint64);
            Array keys16 = keys64_to_keys16(keys);
            mx::eval(keys, keys16);
            mx::synchronize();

            auto run_topk_ref = [&]() { return ref_indexer_topk_256_gpu(keys, vis_lens, kTopk); };
            auto run_topk_new = [&]() { return indexer_topk_ragged_hist_gpu(keys16, vis_lens, kTopk); };

            if (single_mode == "ref") {
                auto t = measure_kernel(run_topk_ref, kWarmup, kReps, batch_iters);
                std::printf("ref,topk,%d,%d,%.4f,%.4f\n", w, s, t.batch_wall_ms, t.wall_ms);
            } else if (single_mode == "new") {
                auto t = measure_kernel(run_topk_new, kWarmup, kReps, batch_iters);
                std::printf("new,topk,%d,%d,%.4f,%.4f\n", w, s, t.batch_wall_ms, t.wall_ms);
            } else {
                auto a1 = measure_kernel(run_topk_ref, kWarmup, kReps, batch_iters);
                auto b1 = measure_kernel(run_topk_new, kWarmup, kReps, batch_iters);
                auto b2 = measure_kernel(run_topk_new, kWarmup, kReps, batch_iters);
                auto a2 = measure_kernel(run_topk_ref, kWarmup, kReps, batch_iters);
                const double ref_b = 0.5 * (a1.batch_wall_ms + a2.batch_wall_ms);
                const double new_b = 0.5 * (b1.batch_wall_ms + b2.batch_wall_ms);
                const double ref_w = 0.5 * (a1.wall_ms + a2.wall_ms);
                const double new_w = 0.5 * (b1.wall_ms + b2.wall_ms);
                const double sp_b = (ref_b - new_b) / ref_b * 100.0;
                const double sp_w = (ref_w - new_w) / ref_w * 100.0;
                std::printf("topk,%d,%d,%.4f,%.4f,%+.2f%%,%.4f,%.4f,%+.2f%%\n",
                            w, s, ref_b, new_b, sp_b, ref_w, new_w, sp_w);
            }
            mx::synchronize();
        }
    }

    if (single_mode.empty() && indexer_nax_route(mx::bfloat16, 32, 128, 32)) {
        constexpr int kHeads = 32;
        constexpr int kDim = 128;
        constexpr int kGs = 32;
        constexpr int kBlock = 8;
        constexpr int kIdxStride = kDim / 2 + kDim / kGs;
        constexpr int kSessions = 4;
        constexpr int kRowsPerSession = 4;
        constexpr int kC = kSessions * kRowsPerSession;
        constexpr int kVis200 = 200000;
        constexpr int kVis100 = 100000;
        constexpr int kTopkBlocks = 2048;
        constexpr int kCompactSlots = kTopkBlocks * kBlock;
        const int num_blocks = (kVis200 + kBlock - 1) / kBlock;
        const int mask_words = (num_blocks + 31) / 32;

        Array iq = synth_bf16({kC, kHeads, kDim}, 22101u, 0.7f);
        Array iw = synth_bf16({kC, kHeads}, 22102u, 0.7f);
        std::vector<Array> slabs200;
        std::vector<int32_t> vis200, vis100, sids, src;
        for (int s = 0; s < kSessions; ++s) {
            slabs200.push_back(quant::pack_fp4_ue8m0_gpu(synth_bf16({kVis200, kDim}, 22200u + s * 17u, 0.7f), kGs));
            for (int r = 0; r < kRowsPerSession; ++r) {
                vis200.push_back(kVis200 - (kRowsPerSession - 1 - r));
                vis100.push_back(kVis100 - (kRowsPerSession - 1 - r));
                sids.push_back(s);
                src.push_back(s * kRowsPerSession + r);
            }
        }
        std::vector<int32_t> blk_host(static_cast<size_t>(kC) * kTopkBlocks, 0);
        std::vector<uint32_t> mask_host(static_cast<size_t>(kC) * mask_words, 0u);
        for (int r = 0; r < kC; ++r) {
            for (int j = 0; j < kTopkBlocks; ++j) {
                const int b = (j * 11 + r * 3) % num_blocks;
                blk_host[static_cast<size_t>(r) * kTopkBlocks + j] = b;
                mask_host[static_cast<size_t>(r) * mask_words + (b >> 5)] |= (1u << (b & 31));
            }
        }
        Array blocks(blk_host.data(), {kC, kTopkBlocks}, mx::int32);
        Array mask(mask_host.data(), {kC, mask_words}, mx::uint32);
        Array zmask = make_host_zero_uint32_1x1();
        mx::eval(iq, iw, blocks, mask, zmask);
        mx::eval(slabs200);
        mx::synchronize();

        auto print_abba = [&](const char* op, int w, int s, auto&& fn_ref, auto&& fn_new, int iters) {
            auto a1 = measure_kernel(fn_ref, kWarmup, kReps, iters);
            auto b1 = measure_kernel(fn_new, kWarmup, kReps, iters);
            auto b2 = measure_kernel(fn_new, kWarmup, kReps, iters);
            auto a2 = measure_kernel(fn_ref, kWarmup, kReps, iters);
            const double ref_b = 0.5 * (a1.batch_wall_ms + a2.batch_wall_ms);
            const double new_b = 0.5 * (b1.batch_wall_ms + b2.batch_wall_ms);
            const double ref_w = 0.5 * (a1.wall_ms + a2.wall_ms);
            const double new_w = 0.5 * (b1.wall_ms + b2.wall_ms);
            const double sp_b = (ref_b - new_b) / ref_b * 100.0;
            const double sp_w = (ref_w - new_w) / ref_w * 100.0;
            std::printf("%s,%d,%d,%.4f,%.4f,%+.2f%%,%.4f,%.4f,%+.2f%%\n",
                        op, w, s, ref_b, new_b, sp_b, ref_w, new_w, sp_w);
            mx::synchronize();
        };

        // Compact cone 4-SG parallel reduction vs serial SG0 baseline ABBA (W=1, 4, 16).
        for (int w : {1, 4, 16}) {
            Array b_sub = mx::slice(blocks, {0, 0}, {w, kTopkBlocks});
            Array m_sub = mx::slice(mask, {0, 0}, {w, mask_words});
            std::span<const int32_t> v_sub(vis200.data(), static_cast<size_t>(w));
            std::span<const int32_t> s_sub(sids.data(), static_cast<size_t>(w));
            std::span<const int32_t> q_sub(src.data(), static_cast<size_t>(w));
            mx::eval(b_sub, m_sub);
            auto fn_ref = [&]() {
                return ref_indexer_score_nax_compact_4sg_gpu<false>(
                    iq, iw, m_sub, slabs200, v_sub, s_sub, q_sub, kCompactSlots, true,
                    kBlock, mask_words, kIdxStride, kGs, b_sub)[0];
            };
            auto fn_new = [&]() {
                return indexer_score_nax_cohort_chunk_gpu<false>(
                    iq, iw, m_sub, slabs200, v_sub, s_sub, q_sub, kCompactSlots, true,
                    kBlock, mask_words, kIdxStride, kGs, &b_sub)[0];
            };
            print_abba("compact_cone", w, kCompactSlots, fn_ref, fn_new, 4);
        }

        // Session-aligned chunking ABBA: 200K {5,5,5,1} vs {4,4,4,4} and 100K {10,6} vs {8,8}.
        auto run_chunk_plan = [&](const std::vector<int32_t>& vis_vec, std::span<const int> plan, bool store_scores) {
            std::vector<Array> key_chunks;
            std::vector<int32_t> cids, lrows, cv, cmk;
            int off = 0;
            for (size_t ci = 0; ci < plan.size(); ++ci) {
                const int cnt = plan[ci];
                std::vector<Array> u_slabs;
                std::vector<int32_t> s_map(kSessions, -1);
                std::vector<int32_t> v_sub, s_sub, q_sub;
                int mk = 0;
                for (int j = 0; j < cnt; ++j) {
                    const int idx = off + j;
                    const int sg_id = sids[static_cast<size_t>(idx)];
                    if (s_map[static_cast<size_t>(sg_id)] < 0) {
                        s_map[static_cast<size_t>(sg_id)] = static_cast<int32_t>(u_slabs.size());
                        u_slabs.push_back(slabs200[static_cast<size_t>(sg_id)]);
                    }
                    mk = std::max(mk, vis_vec[static_cast<size_t>(idx)]);
                    v_sub.push_back(vis_vec[static_cast<size_t>(idx)]);
                    s_sub.push_back(s_map[static_cast<size_t>(sg_id)]);
                    q_sub.push_back(src[static_cast<size_t>(idx)]);
                    cids.push_back(static_cast<int32_t>(ci));
                    lrows.push_back(j);
                    cv.push_back(vis_vec[static_cast<size_t>(idx)]);
                }
                for (int j = 0; j < cnt; ++j) cmk.push_back(mk);
                auto sc = store_scores
                    ? indexer_score_nax_cohort_chunk_gpu<true>(
                          iq, iw, zmask, u_slabs, v_sub, s_sub, q_sub, mk, false, kBlock, 1, kIdxStride, kGs)
                    : indexer_score_nax_cohort_chunk_gpu<false>(
                          iq, iw, zmask, u_slabs, v_sub, s_sub, q_sub, mk, false, kBlock, 1, kIdxStride, kGs);
                key_chunks.push_back(std::move(sc[0]));
                off += cnt;
            }
            return indexer_topk_ragged_hist_chunks_gpu(key_chunks, cids, lrows, cv, cmk, kTopk);
        };
        const std::array<int, 4> p200_old{5, 5, 5, 1};
        const std::array<int, 4> p200_new{4, 4, 4, 4};
        print_abba("chunk_align_l20", kC, kVis200,
                   [&]() { return run_chunk_plan(vis200, p200_old, true); },
                   [&]() { return run_chunk_plan(vis200, p200_new, true); }, 2);
        const std::array<int, 2> p100_old{10, 6};
        const std::array<int, 2> p100_new{8, 8};
        print_abba("chunk_align_100k", kC, kVis100,
                   [&]() { return run_chunk_plan(vis100, p100_old, false); },
                   [&]() { return run_chunk_plan(vis100, p100_new, false); }, 2);
    }
}

void test_inline_block_keys_nan_and_mixed_compact_parity() {
    if (!indexer_nax_route(mx::bfloat16, 32, 128, 32)) {
        std::puts("[dsv41 inline block_keys & mixed compact] skipped (NAX unavailable)");
        return;
    }
    constexpr int kHeads = 32;
    constexpr int kDim = 128;
    constexpr int kGs = 32;
    constexpr int kIdxStride = kDim / 2 + kDim / kGs;

    // 1. Direct GPU EmitBlockKeys=true (single-row + grouped multi-row) for block_size=4 and 8,
    //    covering all-NaN full non-last blocks, partial tail blocks, and out-of-range tail blocks.
    {
        constexpr int kMaxKn = 136;
        Array slab = quant::pack_fp4_ue8m0_gpu(synth_bf16({kMaxKn, kDim}, 9101u, 0.7f), kGs);
        Array iq_base = synth_bf16({4, kHeads, kDim}, 9102u, 0.7f);
        Array iw_base = synth_bf16({4, kHeads}, 9103u, 0.7f);
        // Make rows 1 and 3 produce all-NaN scores via NaN iw while rows 0 and 2 are finite.
        Array nan_row = mx::full({1, kHeads}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
        Array iw = mx::slice_update(iw_base, nan_row, {1, 0}, {2, kHeads});
        iw = mx::slice_update(iw, nan_row, {3, 0}, {4, kHeads});
        Array zmask = make_host_zero_uint32_1x1();
        mx::eval(slab, iq_base, iw, zmask);

        const std::array<Array, 1> slabs{slab};
        const std::array<int32_t, 4> vis{131, 123, 64, 32};
        const std::array<int32_t, 4> sids{0, 0, 0, 0};
        const std::array<int32_t, 4> srcs{0, 1, 2, 3};

        for (const int bs : {4, 8}) {
            const int max_blocks = (kMaxKn + bs - 1) / bs;
            auto grouped = indexer_score_nax_cohort_chunk_gpu<true>(
                iq_base, iw, zmask, slabs, vis, sids, srcs, kMaxKn, false, bs, 1, kIdxStride, kGs);
            mx::eval(grouped);
            auto [got_mask, got_blocks] = cohort_cand_mask_topk_gpu(grouped[1], vis, bs, 8);
            mx::eval(got_mask, got_blocks);

            // Check single-row kernel matches grouped kernel bit-for-bit on both finite and all-NaN rows.
            for (int r = 0; r < 4; ++r) {
                const std::array<int32_t, 1> v1{vis[static_cast<size_t>(r)]};
                const std::array<int32_t, 1> s1{0};
                const std::array<int32_t, 1> q1{r};
                auto single = indexer_score_nax_cohort_chunk_gpu<true>(
                    iq_base, iw, zmask, slabs, v1, s1, q1, kMaxKn, false, bs, 1, kIdxStride, kGs);
                mx::eval(single);
                require_equal_bits(single[0], mx::slice(grouped[0], {r, 0}, {r + 1, kMaxKn}),
                                   "emit_bk single-vs-grouped keys bs=" + std::to_string(bs) + " r=" + std::to_string(r));
                require_equal_bits(single[1], mx::slice(grouped[1], {r, 0}, {r + 1, max_blocks}),
                                   "emit_bk single-vs-grouped bkeys bs=" + std::to_string(bs) + " r=" + std::to_string(r));

                // Verify block_keys16 directly against CPU reference derived from token keys16.
                auto k16_c = mx::contiguous(single[0]);
                auto bk16_c = mx::contiguous(single[1]);
                mx::eval(k16_c, bk16_c);
                const auto* kp = k16_c.data<uint16_t>();
                const auto* bkp = bk16_c.data<uint16_t>();
                const int v = vis[static_cast<size_t>(r)];
                const int nb = (v + bs - 1) / bs;
                const bool is_nan_row = (r == 1 || r == 3);
                for (int b = 0; b < max_blocks; ++b) {
                    uint16_t want_bk = 0xFFFFu;
                    if (b < nb) {
                        if (b == nb - 1) {
                            want_bk = 0x007Fu;
                        } else {
                            uint16_t best = 0xFF80u;
                            const int end = std::min(v, (b + 1) * bs);
                            for (int t = b * bs; t < end; ++t) {
                                const uint16_t rk = kp[t];
                                if (rk >= 0x007Fu && rk <= 0xFF80u && rk < best) best = rk;
                            }
                            want_bk = best;
                        }
                    }
                    if (is_nan_row && b < nb - 1 && want_bk != 0xFF80u) {
                        throw std::runtime_error("expected all-NaN non-last block ref=0xFF80");
                    }
                    if (bkp[b] != want_bk) {
                        throw std::runtime_error("emit_bk mismatch bs=" + std::to_string(bs) +
                                                 " r=" + std::to_string(r) + " b=" + std::to_string(b) +
                                                 " got=" + std::to_string(bkp[b]) +
                                                 " want=" + std::to_string(want_bk));
                    }
                }
                if (is_nan_row) {
                    // Only the pinned last block is active in mask and selected first in cand_blocks.
                    const int last_b = nb - 1;
                    const int mw = 1 + (max_blocks - 1) / 32;
                    auto m_c = mx::contiguous(mx::slice(got_mask, {r, 0}, {r + 1, mw}));
                    auto cb_c = mx::contiguous(mx::slice(got_blocks, {r, 0}, {r + 1, 8}));
                    mx::eval(m_c, cb_c);
                    const auto* mp = m_c.data<uint32_t>();
                    const auto* cbp = cb_c.data<int32_t>();
                    for (int w = 0; w < mw; ++w) {
                        const uint32_t want_w = (w == (last_b / 32)) ? (1u << (last_b % 32)) : 0u;
                        if (mp[w] != want_w) {
                            throw std::runtime_error("all-NaN cand_mask mismatch bs=" + std::to_string(bs) +
                                                     " r=" + std::to_string(r) + " w=" + std::to_string(w));
                        }
                    }
                    // cand_blocks is emitted in ascending block-ID order: {0..6, last_b} when nb > 8,
                    // or {0..nb-1, -1..} when nb <= 8.
                    const int k_sel = std::min(8, nb);
                    for (int j = 0; j < 8; ++j) {
                        const int want_b = (j >= k_sel) ? -1 : ((nb > 8 && j == 7) ? last_b : j);
                        if (cbp[j] != want_b) {
                            throw std::runtime_error("all-NaN cand_blocks[" + std::to_string(j) +
                                                     "] mismatch bs=" + std::to_string(bs) +
                                                     " r=" + std::to_string(r) +
                                                     " got=" + std::to_string(cbp[j]) +
                                                     " want=" + std::to_string(want_b));
                        }
                    }
                }
            }
        }
    }

    // 2. Mixed normal (chunk 0, [1,1] placeholder blocks) + COMPACT (chunk 1, multi-block)
    //    across short (<=32K), wide (40K/64K), and segmented (>64K) Top-K emission kernels.
    {
        constexpr int kBlockSize = 8;
        constexpr int kTopk = 2048;
        require_true(indexer_choose_segments(65544, 2) > 1, "65544 must exercise segmented Top-K emission");
        for (const int n_slots : {16384, 40960, 65536, 65544}) {
            const int blocks_per_row = n_slots / kBlockSize;
            std::vector<float> s0(static_cast<size_t>(n_slots));
            std::vector<uint64_t> k0(static_cast<size_t>(n_slots));
            fill_row(s0.data(), k0.data(), n_slots, n_slots, Pattern::random_bf16, 9201u + n_slots);

            std::vector<float> s1(static_cast<size_t>(n_slots));
            std::vector<uint64_t> k1(static_cast<size_t>(n_slots));
            fill_row(s1.data(), k1.data(), n_slots, n_slots, Pattern::duplicate_buckets, 9202u + n_slots);

            std::vector<int32_t> blk1(static_cast<size_t>(blocks_per_row));
            for (int b = 0; b < blocks_per_row; ++b) {
                blk1[static_cast<size_t>(b)] = b * 3 + 1;
            }
            Array k0_u64(k0.data(), {1, n_slots}, mx::uint64);
            Array k1_u64(k1.data(), {1, n_slots}, mx::uint64);
            Array k0_u16 = keys64_to_keys16(k0_u64);
            Array k1_u16 = keys64_to_keys16(k1_u64);
            Array blk0 = make_host_zero_int32_1x1();
            Array blk1_arr(blk1.data(), {1, blocks_per_row}, mx::int32);
            mx::eval(k0_u64, k1_u64, k0_u16, k1_u16, blk0, blk1_arr);

            const std::array<Array, 2> key_chunks{k0_u16, k1_u16};
            const std::array<Array, 2> blk_chunks{blk0, blk1_arr};
            const std::array<int32_t, 2> cids{0, 1};
            const std::array<int32_t, 2> lrows{0, 0};
            const std::array<int32_t, 2> vis{n_slots, n_slots};
            const std::array<int32_t, 2> mks{n_slots, n_slots};

            Array got = indexer_topk_ragged_hist_chunks_gpu(
                key_chunks, cids, lrows, vis, mks, kTopk, blk_chunks, kBlockSize);
            mx::eval(got);

            // Reference: chunk 0 direct token IDs, chunk 1 remapped via blk1.
            Array want0 = select_topk_gpu(Array(s0.data(), {1, n_slots}, mx::float32), k0_u64, kTopk);
            Array want1_pos = select_topk_gpu(Array(s1.data(), {1, n_slots}, mx::float32), k1_u64, kTopk);
            mx::eval(want0, want1_pos);
            require_equal_i32(want0, mx::slice(got, {0, 0}, {1, kTopk}),
                              "mixed-compact chunk0 n=" + std::to_string(n_slots));

            auto w1_c = mx::contiguous(want1_pos);
            auto g1_c = mx::contiguous(mx::slice(got, {1, 0}, {2, kTopk}));
            mx::eval(w1_c, g1_c);
            const auto* wp = w1_c.data<int32_t>();
            const auto* gp = g1_c.data<int32_t>();
            for (int i = 0; i < kTopk; ++i) {
                const int32_t pos = wp[i];
                const int32_t want_id = (pos < 0) ? -1 : blk1[static_cast<size_t>(pos / kBlockSize)] * kBlockSize + (pos % kBlockSize);
                if (gp[i] != want_id) {
                    throw std::runtime_error("mixed-compact chunk1 mismatch n=" + std::to_string(n_slots) +
                                             " i=" + std::to_string(i) + " got=" + std::to_string(gp[i]) +
                                             " want=" + std::to_string(want_id));
                }
            }
        }
    }

    std::puts("[dsv41 inline block_keys & mixed compact] EmitBlockKeys=true (bs=4/8, all-NaN, partial tail) & mixed normal+COMPACT exact at 0 ULP");
}

struct DecodeIndexerFixture {
    static constexpr int heads = 32, dim = 128, gs = 32, topk = 512, block = 8, block_count = 2048;
    Array iq, iw, dummy;
    std::vector<Array> slabs, blocks, masks;
    std::vector<int> starts;

    DecodeIndexerFixture(int width, int visible, bool ragged, bool special)
        : iq(synth_bf16({width, heads, dim}, 31416u, 0.7f)),
          iw(synth_bf16({width, heads}, 31417u, 0.7f)), dummy(mx::zeros({1, 8}, mx::uint32)) {
        if (special) {
            std::vector<uint16_t> weights(width * heads + 2, 0x3f80);
            weights[2] = 0x7fc0;
            const std::array<uint16_t, 6> values{0x7f80, 0xff80, 1u, 0x8001u, 0u, 0x8000u};
            std::copy(values.begin(), values.end(), weights.begin() + 2 + heads);
            const Array w(weights.data(), {int(weights.size())}, mx::uint16);
            iw = mx::reshape(mx::view(mx::slice(w, {2}, {int(weights.size())}), mx::bfloat16), {width, heads});
            mx::eval(iw);
            require_true(iw.offset() == 4u, "single-row cohort weight byte offset");
        }
        for (int i = 0; i < width; ++i) {
            const int rows = visible - (ragged ? i * 67 : 0);
            starts.push_back(rows - 1);
            auto raw = synth_bf16({rows, dim}, 31418u + i, 0.7f);
            slabs.push_back(quant::pack_fp4_ue8m0_gpu(raw, gs));
            const int num_blocks = (rows + block - 1) / block;
            std::vector<int32_t> ids(block_count);
            std::vector<uint32_t> bits((num_blocks + 31) / 32, 0u);
            for (int j = 0; j < block_count; ++j) {
                const int id = j * num_blocks / block_count;
                ids[j] = id;
                if (j % 17 != 3) bits[id / 32] |= 1u << (id % 32);
            }
            blocks.emplace_back(ids.data(), mx::Shape{1, block_count}, mx::int32);
            masks.emplace_back(bits.data(), mx::Shape{1, int(bits.size())}, mx::uint32);
        }
        mx::eval(iq, iw, dummy);
        mx::eval(slabs);
        mx::synchronize();
    }

    std::pair<Array, Array> stock_score(int lane, bool masked = false) const {
        const auto q = mx::slice(iq, {lane, 0, 0}, {lane + 1, heads, dim});
        const auto w = mx::slice(iw, {lane, 0}, {lane + 1, heads});
        const auto& mask = masked ? masks[lane] : dummy;
        return indexer_score_and_keys_gpu(q, w, slabs[lane], mask, starts[lane], 1,
                                          block, mask.shape(1), masked, gs);
    }

    Array stock_cone(int lane) const {
        const auto q = mx::slice(iq, {lane, 0, 0}, {lane + 1, heads, dim});
        const auto w = mx::slice(iw, {lane, 0}, {lane + 1, heads});
        return select_cone_index_gpu(q, w, slabs[lane], blocks[lane], masks[lane], starts[lane], 1, gs, topk);
    }

    std::vector<Array> dense(bool masked = false) const {
        const std::vector<Array> unmasked(slabs.size(), dummy);
        auto out = indexer_score_single_row_cohort_gpu(
            iq, iw, slabs, masked ? masks : unmasked, starts, 1, block, masked, gs, topk);
        require_true(out.has_value(), "single-row dense scorer must use direct bindings");
        return std::move(*out);
    }

    Array cone() const {
        auto out = select_cone_index_cohort_gpu(iq, iw, slabs, blocks, masks, starts, 1, gs, topk);
        require_true(out.has_value(), "single-row cone must use direct bindings");
        return std::move(*out);
    }
};

void test_single_row_decode_indexer_cohort() {
    if (!indexer_nax_route(mx::bfloat16, 32, 128, 32)) return;
    const auto cfg = Config::production_40();
    for (int width : {2, 3, 4}) {
        for (bool ragged : {false, true}) {
            DecodeIndexerFixture f(width, 16800, ragged, true);
            if (width == 2 && !ragged) {
                for (int size : {0, 7}) {
                    auto masks = f.masks;
                    masks.back() = mx::zeros({1, size}, mx::uint32);
                    const auto before = fused_cone_select_calls();
                    require_true(!select_cone_index_cohort_gpu(
                        f.iq, f.iw, f.slabs, f.blocks, masks, f.starts, 1, f.gs, f.topk) &&
                        fused_cone_select_calls() == before, "compact cohort rejects short device slots");
                    const auto dense_before = indexer_single_row_cohort_score_calls;
                    require_true(!indexer_score_single_row_cohort_gpu(
                        f.iq, f.iw, f.slabs, masks, f.starts, 1, f.block, true, f.gs, f.topk) &&
                        indexer_single_row_cohort_score_calls == dense_before, "dense cohort rejects short device slots");
                }
            }
            std::vector<Session> sessions;
            sessions.reserve(width);
            std::vector<Session*> lanes;
            std::vector<LaneSharedAttn> shared(width);
            for (int i = 0; i < width; ++i) {
                sessions.emplace_back(cfg);
                lanes.push_back(&sessions.back());
                auto& pool = sessions.back().global_pools[cfg.kv_source_index(20)];
                pool.append_gpu(mx::zeros({f.slabs[i].shape(0), pool.main_stride()}, mx::uint8), f.slabs[i]);
                shared[i].cand_blocks = f.blocks[i];
                shared[i].cand_mask = f.masks[i];
            }
            const auto before_cone = fused_cone_select_calls();
            auto cone = attention_select_globals_single_row_cohort(&f.iq, &f.iw, f.starts, 24, lanes, shared, false);
            require_true(cone.batched_topk.has_value() && fused_cone_select_calls() == before_cone + 1,
                         "production compact cohort makes one fused select call");
            const auto before_dense = indexer_single_row_cohort_score_calls;
            auto dense = attention_select_globals_single_row_cohort(&f.iq, &f.iw, f.starts, 20, lanes, shared, false);
            require_true(dense.batched_topk.has_value() && indexer_single_row_cohort_score_calls == before_dense + 1,
                         "production dense cohort makes one scorer call");
            const auto masked = f.dense(true);
            for (int i = 0; i < width; ++i) {
                require_equal_bits(f.stock_cone(i), std::get<1>(cone.lanes[i]), "production compact top-k");
                auto [sc, keys] = f.stock_score(i);
                require_equal_bits(select_topk_gpu(sc, keys, f.topk), std::get<1>(dense.lanes[i]), "production dense top-k");
                LaneSharedAttn stock_shared;
                update_single_row_candidates(sc, f.starts[i], f.slabs[i].shape(0), 1, cfg, stock_shared);
                require_equal_bits(*stock_shared.cand_mask, *shared[i].cand_mask, "production candidate mask");
                auto [masked_sc, masked_keys] = f.stock_score(i, true);
                require_equal_bits(masked_sc, mx::slice(masked[0], {i, 0}, {i + 1, masked_sc.shape(1)}), "masked scores");
                require_equal_bits(masked_keys, mx::slice(masked[1], {i, 0}, {i + 1, masked_keys.shape(1)}), "masked keys");
            }
        }
    }
}

bool bench_single_row_decode_indexer_cohort(bool resume) {
    using Clock = std::chrono::steady_clock;
    if (!indexer_nax_route(mx::bfloat16, 32, 128, 32)) return false;
    std::puts("op,visible,abba,sample,arm,wall_ms,peak_bytes");
    std::fflush(stdout);
    bool passed = true;
    for (bool compact : {true, false}) {
        for (int visible : {32768, 200000}) {
            if (resume && compact && visible == 32768) continue;
            DecodeIndexerFixture f(4, visible, false, false);
            const auto* op = compact ? "compact" : "dense";
            const auto stock = [&]() -> Array {
                std::vector<Array> scores, keys;
                for (int i = 0; i < 4; ++i) {
                    if (compact) {
                        keys.push_back(f.stock_cone(i));
                    } else {
                        auto [sc, sk] = f.stock_score(i);
                        scores.push_back(std::move(sc));
                        keys.push_back(std::move(sk));
                    }
                }
                auto key_rows = mx::concatenate(keys, 0);
                return compact ? key_rows : select_topk_gpu(mx::concatenate(scores, 0), key_rows, f.topk);
            };
            const auto batch = [&]() -> Array {
                if (compact) return f.cone();
                auto out = f.dense();
                return select_topk_gpu(out[0], out[1], f.topk);
            };
            mx::eval(stock());
            mx::eval(batch());
            require_equal_bits(stock(), batch(), op);
            if (!compact) {
                auto out = f.dense();
                for (int i = 0; i < 4; ++i) {
                    auto [sc, sk] = f.stock_score(i);
                    require_equal_bits(sc, mx::slice(out[0], {i, 0}, {i + 1, visible}), "dense benchmark scores");
                    require_equal_bits(sk, mx::slice(out[1], {i, 0}, {i + 1, visible}), "dense benchmark keys");
                }
            }
            for (int i = 0; i < 5; ++i) {
                mx::eval(stock());
                mx::eval(batch());
                mx::synchronize();
            }

            std::array<std::vector<double>, 2> times;
            std::array<size_t, 2> peaks{};
            for (int round = 0; round < 8; ++round) {
                int sample = 0;
                for (int arm : {0, 1, 1, 0}) {
                    mx::synchronize();
                    mx::reset_peak_memory();
                    const auto start = Clock::now();
                    mx::eval(arm == 0 ? stock() : batch());
                    mx::synchronize();
                    const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                    const auto peak = mx::get_peak_memory();
                    times[arm].push_back(elapsed);
                    peaks[arm] = std::max(peaks[arm], peak);
                    std::printf("%s,%d,%d,%d,%c,%.6f,%zu\n", op, visible, round, sample++, 'A' + arm, elapsed, peak);
                    std::fflush(stdout);
                }
            }
            const auto metrics = [](std::vector<double>& data) {
                std::sort(data.begin(), data.end());
                return std::array{data.front(), (data[7] + data[8]) * 0.5, data[14], data[15],
                                  std::accumulate(data.begin(), data.end(), 0.0) / data.size(),
                                  std::accumulate(data.begin() + 2, data.end() - 2, 0.0) / (data.size() - 4)};
            };
            const auto a = metrics(times[0]), b = metrics(times[1]);
            const auto delta = int64_t(peaks[1]) - int64_t(peaks[0]);
            const auto span_a = times[0].back() / times[0].front();
            const auto span_b = times[1].back() / times[1].front();
            const double median_gain = (a[1] - b[1]) / a[1] * 100.0;
            const double threshold = !compact && visible == 200000 ? 3.0 : 1.0;
            const bool pass = delta <= 0 && median_gain > threshold;
            std::fprintf(stderr, "%s %d: exact, peak A %zu B %zu delta %lld, span %.3fx/%.3fx, gain",
                         op, visible, peaks[0], peaks[1], static_cast<long long>(delta), span_a, span_b);
            for (size_t i = 0; i < a.size(); ++i) {
                const double gain = (a[i] - b[i]) / a[i] * 100.0;
                std::fprintf(stderr, " %.2f%%", gain);
            }
            std::fprintf(stderr, " %s\n", pass ? "PASS" : "FAIL");
            passed &= pass;
        }
    }
    return passed;
}

void test_topk_pass2_capture_boundaries() {
    // Exercise both wide single-TG (g_rows >= 8 or <= 64K) and segmented (g_rows < 8, > 64K)
    // Pass-2 capture and fallback paths across:
    //   1. Exact 4096 vs 4097 total_le_hi capture/fallback tight boundary (dense + HAS_COMPACT)
    //   2. Near-1M pos upper bound (1,048,573, non-4-multiple) with winners at the very tail
    //   3. +qNaN (0x003F in lt_hi), +Inf (0x007F), -Inf (0xFF80), -qNaN (0xFFC0) sentinels
    //   4. +2B and +4B unaligned byte offsets on keys buffer
    //   5. VESPERFORGE_DSV41_COHORT_TOPK_CAPTURE=0 fallback 0-ULP parity
    auto run_with_env = [](bool enable_capture, auto&& fn) -> Array {
        const char* prev = std::getenv("VESPERFORGE_DSV41_COHORT_TOPK_CAPTURE");
        std::string saved = prev ? std::string(prev) : std::string();
        const bool had_prev = (prev != nullptr);
        setenv("VESPERFORGE_DSV41_COHORT_TOPK_CAPTURE", enable_capture ? "1" : "0", 1);
        Array out = fn();
        mx::eval(out);
        if (had_prev) {
            setenv("VESPERFORGE_DSV41_COHORT_TOPK_CAPTURE", saved.c_str(), 1);
        } else {
            unsetenv("VESPERFORGE_DSV41_COHORT_TOPK_CAPTURE");
        }
        return out;
    };

    // 1. Exact 4096/4097 capture/fallback tight boundary on both wide (g_rows=8) and segmented (g_rows=2),
    //    with dense and HAS_COMPACT mapping, plus +qNaN/-Inf/-qNaN sentinels in lt_hi and eq_hi.
    for (int g_rows : {2, 8}) {
        constexpr int kLen = 131072;  // divisible by block_size=8, > 64K so g_rows=2 is segmented & g_rows=8 is wide
        constexpr int kBlockSize = 8;
        constexpr int kTopk = 2048;
        constexpr int kBpr = kLen / kBlockSize;

        std::vector<uint16_t> keys_h(static_cast<size_t>(g_rows) * kLen, 0x9000u);
        std::vector<int32_t> blk_h(static_cast<size_t>(g_rows) * kBpr);
        for (int r = 0; r < g_rows; ++r) {
            uint16_t* row = keys_h.data() + static_cast<size_t>(r) * kLen;
            // Alternate exact total_le_hi = 4096 (capture) and 4097 (fallback) across rows.
            // Place 1000 elements in hi=0x00 (including +qNaN 0x003F and +Inf 0x007F) and
            // 3096 or 3097 elements in hi=0x10 so cutoff_hi=0x10 and total_le_hi is 4096 or 4097.
            const int eq_hi_cnt = (r % 2 == 0) ? 3096 : 3097;
            for (int i = 0; i < 1000; ++i) {
                const int pos = (i * 127 + r * 7 + 3) % kLen;
                if (i % 19 == 0) row[pos] = 0x003Fu;      // +qNaN (invalid sentinel in lt_hi!)
                else if (i % 23 == 0) row[pos] = 0x007Fu; // +Inf (valid boundary)
                else row[pos] = static_cast<uint16_t>(0x0080u + (i % 120));
            }
            int placed = 0;
            for (int pos = kLen - 1; pos >= 0 && placed < eq_hi_cnt; --pos) {
                if ((row[pos] >> 8) != 0x00u) {
                    row[pos] = static_cast<uint16_t>(0x1000u + (placed % 256));
                    ++placed;
                }
            }
            // Also inject -Inf and -qNaN in remaining slots.
            row[0] = 0xFF80u;
            row[1] = 0xFFC0u;
            for (int b = 0; b < kBpr; ++b) {
                blk_h[static_cast<size_t>(r) * kBpr + b] = b * 5 + r + 1;
            }
        }
        Array keys16(keys_h.data(), {g_rows, kLen}, mx::uint16);
        Array blocks(blk_h.data(), {g_rows, kBpr}, mx::int32);
        std::vector<int32_t> vis(static_cast<size_t>(g_rows), kLen);
        mx::eval(keys16, blocks);

        for (bool compact : {false, true}) {
            const Array* bp = compact ? &blocks : nullptr;
            const int bs = compact ? kBlockSize : 0;
            Array want = run_with_env(false, [&]() {
                return indexer_topk_ragged_hist_gpu(keys16, vis, kTopk, bp, bs);
            });
            Array got = run_with_env(true, [&]() {
                return indexer_topk_ragged_hist_gpu(keys16, vis, kTopk, bp, bs);
            });
            require_equal_i32(want, got,
                              "capture-4096-4097 g_rows=" + std::to_string(g_rows) +
                                  " compact=" + std::to_string(compact ? 1 : 0));
        }
        mx::synchronize();
    }

    // 2. +2B and +4B unaligned byte offsets on keys buffer + non-4-multiple vis_len (wide + segmented).
    for (int elem_off : {1, 2}) {  // +2B and +4B byte offsets for uint16
        for (int g_rows : {1, 8}) {
            constexpr int kLen = 131075;  // % 4 == 3 (tail of 3 elements)
            constexpr int kTopk = 512;
            const int total_elems = g_rows * kLen + elem_off;
            std::vector<uint16_t> raw(static_cast<size_t>(total_elems), 0x8800u);
            uint32_t rng = 98765u + static_cast<uint32_t>(elem_off * 13 + g_rows);
            for (int r = 0; r < g_rows; ++r) {
                uint16_t* row = raw.data() + elem_off + static_cast<size_t>(r) * kLen;
                for (int i = 0; i < kLen; ++i) {
                    const uint32_t x = xorshift32(rng);
                    row[i] = static_cast<uint16_t>(0x0080u + (x % 0xFF00u));
                }
                // Force winners into the non-4-multiple tail elements!
                row[kLen - 3] = 0x0080u;
                row[kLen - 2] = 0x003Fu;  // +qNaN sentinel in tail
                row[kLen - 1] = 0x007Fu;  // +Inf valid winner in last element
            }
            Array flat(raw.data(), {total_elems}, mx::uint16);
            Array sliced = mx::reshape(mx::slice(flat, {elem_off}, {total_elems}), {g_rows, kLen});
            mx::eval(sliced);
            require_true(sliced.offset() == static_cast<int64_t>(elem_off) * static_cast<int64_t>(sizeof(uint16_t)),
                         "unaligned keys16 byte offset");
            std::vector<int32_t> vis(static_cast<size_t>(g_rows), kLen);
            Array want = run_with_env(false, [&]() { return indexer_topk_ragged_hist_gpu(sliced, vis, kTopk); });
            Array got = run_with_env(true, [&]() { return indexer_topk_ragged_hist_gpu(sliced, vis, kTopk); });
            require_equal_i32(want, got,
                              "unaligned-offset=" + std::to_string(elem_off * 2) +
                                  "B g_rows=" + std::to_string(g_rows));
        }
        mx::synchronize();
    }

    // 3. Near-1M pos upper bound (1,048,573, non-4-multiple) with winners at pos >= 1,048,000,
    //    exercising both segmented (g_rows=1) and wide (g_rows=8) 22-bit pos packing.
    for (int g_rows : {1, 8}) {
        constexpr int kNearOneM = 1048573;
        constexpr int kTopk = 2048;
        std::vector<uint16_t> kh(static_cast<size_t>(g_rows) * kNearOneM, 0xC000u);
        for (int r = 0; r < g_rows; ++r) {
            uint16_t* row = kh.data() + static_cast<size_t>(r) * kNearOneM;
            // Place 2500 candidates at the very end [kNearOneM - 2500 .. kNearOneM - 1]
            for (int j = 0; j < 2500; ++j) {
                const int pos = kNearOneM - 2500 + j;
                row[pos] = (j % 41 == 0) ? 0x003Fu : static_cast<uint16_t>(0x0100u + ((j + r) % 256));
            }
            row[kNearOneM - 1] = 0x007Fu;
            row[0] = 0xFF80u;
        }
        Array keys16(kh.data(), {g_rows, kNearOneM}, mx::uint16);
        std::vector<int32_t> vis(static_cast<size_t>(g_rows), kNearOneM);
        mx::eval(keys16);

        Array want = run_with_env(false, [&]() { return indexer_topk_ragged_hist_gpu(keys16, vis, kTopk); });
        Array got = run_with_env(true, [&]() { return indexer_topk_ragged_hist_gpu(keys16, vis, kTopk); });
        require_equal_i32(want, got, "near-1M-tail g_rows=" + std::to_string(g_rows));
        mx::synchronize();
    }

    std::puts("[dsv41 pass2 capture] 4096/4097 boundary, +2B/+4B offsets, near-1M tail, NaN/-Inf & env fallback exact at 0 ULP");
}

void test_cand_mask_pass2_capture_boundaries() {
    auto run_with_env = [](bool enable_capture, auto&& fn) -> std::pair<Array, Array> {
        const char* prev = std::getenv("VESPERFORGE_DSV41_COHORT_CAND_CAPTURE");
        std::string saved = prev ? std::string(prev) : std::string();
        const bool had_prev = (prev != nullptr);
        setenv("VESPERFORGE_DSV41_COHORT_CAND_CAPTURE", enable_capture ? "1" : "0", 1);
        auto out = fn();
        mx::eval(out.first, out.second);
        if (had_prev) {
            setenv("VESPERFORGE_DSV41_COHORT_CAND_CAPTURE", saved.c_str(), 1);
        } else {
            unsetenv("VESPERFORGE_DSV41_COHORT_CAND_CAPTURE");
        }
        return out;
    };

    // 1. Exact 4096 vs 4097 capture/fallback tight boundary on wide single-TG (lanes=8 & 25K)
    //    and segmented multi-TG (lanes=2 & 65536), with sentinels (0x003F/0x007F/0xFF80/0xFFC0)
    //    and padded output_words.
    for (int num_blocks : {25000, 65536}) {
        for (int lanes : {2, 8}) {
            constexpr int kBs = 8;
            constexpr int kTopk = 2048;
            const int out_words = (num_blocks + 31) / 32 + 5;
            std::vector<uint16_t> kh(static_cast<size_t>(lanes) * num_blocks, 0x9000u);
            for (int r = 0; r < lanes; ++r) {
                uint16_t* row = kh.data() + static_cast<size_t>(r) * num_blocks;
                const int eq_hi_cnt = (r % 2 == 0) ? 3096 : 3097;
                for (int i = 0; i < 1000; ++i) {
                    const int pos = (i * 23 + r * 5 + 3) % num_blocks;
                    if (i % 19 == 0) row[pos] = 0x003Fu;       // +qNaN (invalid in mask, kept in blocks)
                    else if (i % 23 == 0) row[pos] = 0x007Fu;  // +Inf (valid boundary)
                    else row[pos] = static_cast<uint16_t>(0x0080u + (i % 120));
                }
                int placed = 0;
                for (int pos = num_blocks - 1; pos >= 0 && placed < eq_hi_cnt; --pos) {
                    if ((row[pos] >> 8) != 0x00u) {
                        row[pos] = static_cast<uint16_t>(0x1000u + (placed % 256));
                        ++placed;
                    }
                }
                row[0] = 0xFF80u;  // -Inf (invalid)
                row[1] = 0xFFC0u;  // -qNaN (invalid)
            }
            Array keys(kh.data(), {lanes, num_blocks}, mx::uint16);
            std::vector<int32_t> vis(static_cast<size_t>(lanes), num_blocks * kBs);
            mx::eval(keys);

            auto want = run_with_env(false, [&]() {
                return cohort_cand_mask_topk_gpu(keys, vis, kBs, kTopk, out_words);
            });
            auto got = run_with_env(true, [&]() {
                return cohort_cand_mask_topk_gpu(keys, vis, kBs, kTopk, out_words);
            });
            const std::string tag = "cand-4096-4097 nb=" + std::to_string(num_blocks) +
                                    " L=" + std::to_string(lanes);
            require_equal_u32(want.first, got.first, tag + " mask");
            require_equal_i32(want.second, got.second, tag + " blocks");
            mx::synchronize();
        }
    }

    // 2. +2B and +4B unaligned byte offsets + non-4-multiple num_blocks (capture + overflow fallback).
    for (int elem_off : {1, 2}) {
        for (int num_blocks : {25003, 65539}) {
            for (int lanes : {1, 8}) {
                for (bool force_overflow : {false, true}) {
                    constexpr int kBs = 8;
                    constexpr int kTopk = 2048;
                    const int total = lanes * num_blocks + elem_off;
                    std::vector<uint16_t> raw(static_cast<size_t>(total), 0x8800u);
                    uint32_t rng = 61234u + static_cast<uint32_t>(elem_off * 17 + lanes * 3 + num_blocks +
                                                                  (force_overflow ? 500 : 0));
                    for (int r = 0; r < lanes; ++r) {
                        uint16_t* row = raw.data() + elem_off + static_cast<size_t>(r) * num_blocks;
                        for (int i = 0; i < num_blocks; ++i) {
                            const uint32_t x = xorshift32(rng);
                            row[i] = force_overflow
                                         ? static_cast<uint16_t>(0x2000u + (x & 3u))
                                         : static_cast<uint16_t>(0x0080u + (x % 0xFF00u));
                        }
                        row[num_blocks - 3] = 0x0080u;
                        row[num_blocks - 2] = 0x003Fu;
                        row[num_blocks - 1] = 0x007Fu;
                    }
                    Array flat(raw.data(), {total}, mx::uint16);
                    Array sliced = mx::reshape(mx::slice(flat, {elem_off}, {total}), {lanes, num_blocks});
                    mx::eval(sliced);
                    require_true(sliced.offset() ==
                                     static_cast<int64_t>(elem_off) * static_cast<int64_t>(sizeof(uint16_t)),
                                 "cand unaligned byte offset");
                    std::vector<int32_t> vis(static_cast<size_t>(lanes), num_blocks * kBs);
                    auto want = run_with_env(false, [&]() {
                        return cohort_cand_mask_topk_gpu(sliced, vis, kBs, kTopk);
                    });
                    auto got = run_with_env(true, [&]() {
                        return cohort_cand_mask_topk_gpu(sliced, vis, kBs, kTopk);
                    });
                    const std::string tag = "cand-unaligned off=" + std::to_string(elem_off * 2) +
                                            "B nb=" + std::to_string(num_blocks) +
                                            " L=" + std::to_string(lanes) +
                                            " ovf=" + std::to_string(force_overflow ? 1 : 0);
                    require_equal_u32(want.first, got.first, tag + " mask");
                    require_equal_i32(want.second, got.second, tag + " blocks");
                    mx::synchronize();
                }
            }
        }
    }

    // 3. Tail where vec_end % 32 == 0 and num_blocks % 32 in {1, 2, 3} under overflow fallback,
    //    plus 1M (131072) tail winners and ragged mixed rows (vis_len=0, <=topk, >topk).
    for (int rem : {1, 2, 3}) {
        for (int lanes : {1, 8}) {
            const int num_blocks = 65536 + rem;
            constexpr int kBs = 8;
            constexpr int kTopk = 2048;
            std::vector<uint16_t> kh(static_cast<size_t>(lanes) * num_blocks, 0x2000u);
            for (int r = 0; r < lanes; ++r) {
                uint16_t* row = kh.data() + static_cast<size_t>(r) * num_blocks;
                row[num_blocks - 1] = 0x0080u;  // winner in the last scalar tail word
            }
            Array keys(kh.data(), {lanes, num_blocks}, mx::uint16);
            std::vector<int32_t> vis(static_cast<size_t>(lanes), num_blocks * kBs);
            mx::eval(keys);
            auto want = run_with_env(false, [&]() { return cohort_cand_mask_topk_gpu(keys, vis, kBs, kTopk); });
            auto got = run_with_env(true, [&]() { return cohort_cand_mask_topk_gpu(keys, vis, kBs, kTopk); });
            const std::string tag = "cand-tail32 rem=" + std::to_string(rem) + " L=" + std::to_string(lanes);
            require_equal_u32(want.first, got.first, tag + " mask");
            require_equal_i32(want.second, got.second, tag + " blocks");
            mx::synchronize();
        }
    }

    // 4. 1M (131072 blocks) ragged batch with vis_len=0, <=topk, capture, and all-equal rows.
    {
        constexpr int kBs = 8;
        constexpr int kTopk = 2048;
        constexpr int kMaxBlocks = 131072;
        const std::vector<int32_t> vis{0, 1024 * kBs, 2048 * kBs, kMaxBlocks * kBs, kMaxBlocks * kBs};
        const int lanes = static_cast<int>(vis.size());
        std::vector<uint16_t> kh(static_cast<size_t>(lanes) * kMaxBlocks, 0xC000u);
        // Row 1 & 2: <= topk with sentinels
        for (int r : {1, 2}) {
            uint16_t* row = kh.data() + static_cast<size_t>(r) * kMaxBlocks;
            for (int i = 0; i < vis[static_cast<size_t>(r)] / kBs; ++i) {
                row[i] = (i % 7 == 0) ? 0x003Fu : ((i % 11 == 0) ? 0xFF80u : 0x0100u);
            }
        }
        // Row 3: 1M capture with winners at very tail
        {
            uint16_t* row = kh.data() + static_cast<size_t>(3) * kMaxBlocks;
            for (int j = 0; j < 2500; ++j) {
                const int pos = kMaxBlocks - 2500 + j;
                row[pos] = (j % 37 == 0) ? 0x003Fu : static_cast<uint16_t>(0x0100u + (j % 256));
            }
            row[kMaxBlocks - 1] = 0x007Fu;
            row[0] = 0xFF80u;
        }
        // Row 4: 1M all-equal tie (overflow fallback)
        std::fill_n(kh.data() + static_cast<size_t>(4) * kMaxBlocks, kMaxBlocks, uint16_t(0x4000u));

        Array keys(kh.data(), {lanes, kMaxBlocks}, mx::uint16);
        mx::eval(keys);
        auto want = run_with_env(false, [&]() { return cohort_cand_mask_topk_gpu(keys, vis, kBs, kTopk); });
        auto got = run_with_env(true, [&]() { return cohort_cand_mask_topk_gpu(keys, vis, kBs, kTopk); });
        require_equal_u32(want.first, got.first, "cand-1M-ragged mask");
        require_equal_i32(want.second, got.second, "cand-1M-ragged blocks");
        mx::synchronize();
    }

    std::puts("[dsv41 cand pass2 capture] 4096/4097 boundary, +2B/+4B offsets, tail32, 1M ragged, NaN/-Inf & env fallback exact at 0 ULP");
}

void test_segmented_multi_tg_4096_capture() {
    auto run_with_seg_env = [](bool extended, auto&& fn) -> Array {
        const char* prev = std::getenv("VESPERFORGE_DSV41_COHORT_SEG_EXTENDED");
        std::string saved = prev ? std::string(prev) : std::string();
        const bool had_prev = (prev != nullptr);
        setenv("VESPERFORGE_DSV41_COHORT_SEG_EXTENDED", extended ? "1" : "0", 1);
        Array out = fn();
        mx::eval(out);
        if (had_prev) {
            setenv("VESPERFORGE_DSV41_COHORT_SEG_EXTENDED", saved.c_str(), 1);
        } else {
            unsetenv("VESPERFORGE_DSV41_COHORT_SEG_EXTENDED");
        }
        return out;
    };

    // 1. Tight total_cap boundaries {2049, 3000, 4096, 4097} under num_segs = 4 (g_rows=16) and
    //    num_segs = 8 (g_rows=8) with dense and HAS_COMPACT mapping + sentinels (0x003F/0x007F/0xFF80/0xFFC0).
    for (int len : {65536, 131072}) {
        for (int g_rows : {8, 16}) {
            constexpr int kBlockSize = 8;
            constexpr int kTopk = 2048;
            const int bpr = len / kBlockSize;
            const std::array<int, 4> caps{2049, 3000, 4096, 4097};
            std::vector<uint16_t> kh(static_cast<size_t>(g_rows) * static_cast<size_t>(len), 0x9000u);
            std::vector<int32_t> bh(static_cast<size_t>(g_rows) * static_cast<size_t>(bpr));
            for (int r = 0; r < g_rows; ++r) {
                uint16_t* row = kh.data() + static_cast<size_t>(r) * static_cast<size_t>(len);
                const int target_cap = caps[static_cast<size_t>(r) % caps.size()];
                constexpr int kLtCount = 1000;
                const int eq_hi_cnt = target_cap - kLtCount;
                for (int i = 0; i < kLtCount; ++i) {
                    const int pos = (i * 59 + r * 11 + 5) % len;
                    if (i % 19 == 0) row[pos] = 0x003Fu;
                    else if (i % 23 == 0) row[pos] = 0x007Fu;
                    else row[pos] = static_cast<uint16_t>(0x0080u + (i % 120));
                }
                int placed = 0;
                for (int pos = len - 1; pos >= 0 && placed < eq_hi_cnt; --pos) {
                    if ((row[pos] >> 8) != 0x00u) {
                        row[pos] = static_cast<uint16_t>(0x1000u + (placed % 256));
                        ++placed;
                    }
                }
                row[0] = 0xFF80u;
                row[1] = 0xFFC0u;
                for (int b = 0; b < bpr; ++b) {
                    bh[static_cast<size_t>(r) * static_cast<size_t>(bpr) + static_cast<size_t>(b)] =
                        b * 3 + r + 1;
                }
            }
            Array keys16(kh.data(), {g_rows, len}, mx::uint16);
            Array blocks(bh.data(), {g_rows, bpr}, mx::int32);
            std::vector<int32_t> vis(static_cast<size_t>(g_rows), len);
            mx::eval(keys16, blocks);

            for (bool compact : {false, true}) {
                const Array* bp = compact ? &blocks : nullptr;
                const int bs = compact ? kBlockSize : 0;
                Array want = run_with_seg_env(false, [&]() {
                    return indexer_topk_ragged_hist_gpu(keys16, vis, kTopk, bp, bs);
                });
                Array got = run_with_seg_env(true, [&]() {
                    return indexer_topk_ragged_hist_gpu(keys16, vis, kTopk, bp, bs);
                });
                require_equal_i32(want, got,
                                  "seg4096 len=" + std::to_string(len) + " rows=" + std::to_string(g_rows) +
                                      " compact=" + std::to_string(compact ? 1 : 0));
            }
            mx::synchronize();
        }
    }

    // 2. +2B and +4B unaligned byte offsets on keys buffer with g_rows in {8, 16} and non-4-multiple lengths.
    for (int elem_off : {1, 2}) {
        for (int g_rows : {8, 16}) {
            constexpr int kLen = 65539;
            constexpr int kTopk = 2048;
            const int total = g_rows * kLen + elem_off;
            std::vector<uint16_t> raw(static_cast<size_t>(total), 0x8800u);
            uint32_t rng = 44441u + static_cast<uint32_t>(elem_off * 19 + g_rows * 7);
            for (int r = 0; r < g_rows; ++r) {
                uint16_t* row = raw.data() + elem_off + static_cast<size_t>(r) * kLen;
                for (int i = 0; i < kLen; ++i) {
                    row[i] = static_cast<uint16_t>(0x0080u + (xorshift32(rng) % 0xFF00u));
                }
                row[kLen - 3] = 0x0080u;
                row[kLen - 2] = 0x003Fu;
                row[kLen - 1] = 0x007Fu;
            }
            Array flat(raw.data(), {total}, mx::uint16);
            Array sliced = mx::reshape(mx::slice(flat, {elem_off}, {total}), {g_rows, kLen});
            mx::eval(sliced);
            require_true(sliced.offset() == static_cast<int64_t>(elem_off) * static_cast<int64_t>(sizeof(uint16_t)),
                         "seg4096 unaligned byte offset");
            std::vector<int32_t> vis(static_cast<size_t>(g_rows), kLen);
            Array want = run_with_seg_env(false, [&]() { return indexer_topk_ragged_hist_gpu(sliced, vis, kTopk); });
            Array got = run_with_seg_env(true, [&]() { return indexer_topk_ragged_hist_gpu(sliced, vis, kTopk); });
            require_equal_i32(want, got,
                              "seg4096-unaligned off=" + std::to_string(elem_off * 2) +
                                  "B rows=" + std::to_string(g_rows));
            mx::synchronize();
        }
    }

    // 3. Prewarm threshold shapes (kIndexerTopkShortThreshold+1 wide and kIndexerTopkSegmentedThreshold+1 segmented)
    //    across g_rows in {1, 2, 8, 16} verify 0-ULP parity with ENV=0 fallback.
    for (int width : {kIndexerTopkShortThreshold + 1, kIndexerTopkSegmentedThreshold + 1}) {
        for (int rows : {1, 2, 8, 16}) {
            const std::vector<int32_t> vis(static_cast<size_t>(rows), width);
            const auto ranks = mx::full({rows, width}, 0x7FFF, mx::uint16);
            Array want = run_with_seg_env(false, [&]() { return indexer_topk_ragged_hist_gpu(ranks, vis, 2048); });
            Array got = run_with_seg_env(true, [&]() { return indexer_topk_ragged_hist_gpu(ranks, vis, 2048); });
            require_equal_i32(want, got,
                              "seg4096-prewarm width=" + std::to_string(width) + " rows=" + std::to_string(rows));
        }
    }

    std::puts("[dsv41 segmented multi-tg 4096] cap={2049,3000,4096,4097}, +2B/+4B, sentinels, ENV=0 & prewarm exact at 0 ULP");
}

struct ScopedEnvVar {
    std::string name;
    std::string saved;
    bool had_prev = false;

    ScopedEnvVar(const char* key, const char* value) : name(key) {
        const char* prev = std::getenv(key);
        if (prev != nullptr) {
            had_prev = true;
            saved = prev;
        }
        if (value != nullptr) {
            setenv(key, value, 1);
        } else {
            unsetenv(key);
        }
    }
    ~ScopedEnvVar() {
        if (had_prev) {
            setenv(name.c_str(), saved.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

uint32_t cpu_rank16_hi_bin(uint32_t rk) {
    if (rk < 0x3900u) return rk >> 8u;
    if (rk < 0x3B00u) return 57u + ((rk - 0x3900u) >> 4u);
    if (rk < 0x4100u) return 89u + ((rk - 0x3B00u) >> 3u);
    if (rk < 0x4300u) return 281u + ((rk - 0x4100u) >> 4u);
    return 313u + ((rk - 0x4300u) >> 8u);
}

void cpu_rank16_bin_range(uint32_t bin, uint32_t& base, uint32_t& rem_mask) {
    if (bin < 57u) {
        base = bin << 8u;
        rem_mask = 0xFFu;
    } else if (bin < 89u) {
        base = 0x3900u + ((bin - 57u) << 4u);
        rem_mask = 0x0Fu;
    } else if (bin < 281u) {
        base = 0x3B00u + ((bin - 89u) << 3u);
        rem_mask = 0x07u;
    } else if (bin < 313u) {
        base = 0x4100u + ((bin - 281u) << 4u);
        rem_mask = 0x0Fu;
    } else {
        base = 0x4300u + ((bin - 313u) << 8u);
        rem_mask = 0xFFu;
    }
}

void fill_clustered_rank16_row(uint16_t* row, int len, uint16_t band_base, uint16_t band_span, uint32_t& rng) {
    // Concentrate the top ~6000 keys inside one 256-wide >>8 byte (overflowing 4096 capture on legacy >>8),
    // while spreading across multiple refined 8-wide or 16-wide bins so refined bucketing stays <= 4096.
    const uint16_t bg_lo = static_cast<uint16_t>(band_base + band_span);
    const uint32_t bg_span = std::max<uint32_t>(1u, 0xFF00u - bg_lo);
    for (int i = 0; i < len; ++i) {
        row[i] = static_cast<uint16_t>(bg_lo + (xorshift32(rng) % bg_span));
    }
    const int cluster_cnt = std::min(len, 6000);
    for (int i = 0; i < cluster_cnt; ++i) {
        const int pos = static_cast<int>(xorshift32(rng) % static_cast<uint32_t>(len));
        const uint16_t offset = static_cast<uint16_t>((static_cast<uint32_t>(i) * band_span) /
                                                      static_cast<uint32_t>(cluster_cnt));
        row[pos] = static_cast<uint16_t>(band_base + offset);
    }
}

void test_rank16_refined_bins_adversarial_parity() {
    // 0. Exhaustive CPU bijection and monotonicity check across all 65,536 uint16 rank keys.
    uint32_t prev_bin = 0u;
    for (uint32_t rk = 0u; rk <= 0xFFFFu; ++rk) {
        const uint32_t b = cpu_rank16_hi_bin(rk);
        require_true(b <= 501u, "rank16 refined bin must be <= 501");
        require_true(b >= prev_bin, "rank16 refined bin must be monotonic");
        uint32_t base = 0u, rem_mask = 0u;
        cpu_rank16_bin_range(b, base, rem_mask);
        require_true(rem_mask <= 0xFFu, "rank16 rem_mask must fit in 8 bits");
        require_true(rk >= base && rk <= base + rem_mask, "rank16 bin range must enclose key");
        prev_bin = b;
    }

    auto require_cand_equal = [](const std::pair<Array, Array>& a,
                                 const std::pair<Array, Array>& b,
                                 const std::string& label) {
        require_equal_bits(a.first, b.first, label + " mask");
        require_equal_i32(a.second, b.second, label + " blocks");
    };

    // 1. Realistic 200K clustered scores across all three refined bands:
    //    (+0.5, +2048] -> [0x3B00..0x40FF], (+0.0156, +0.5] -> [0x4100..0x42FF], (+2048, +32768] -> [0x3900..0x3AFF].
    //    Verify legacy >>8 overflows 4096 capture while refined hits can_capture fast path at 0 ULP.
    {
        struct BandCase {
            const char* name;
            uint16_t base;
            uint16_t span;
        };
        const std::array<BandCase, 3> bands{{
            {"pos_mid_0p5_2048", 0x3E00u, 0x00F0u},
            {"pos_lo_0p0156_0p5", 0x4100u, 0x00F0u},
            {"pos_hi_2048_32768", 0x3900u, 0x00F0u},
        }};
        constexpr int kLen = 204800;
        constexpr int kTopk = 2048;
        uint32_t rng = 0x9A111001u;
        for (const auto& band : bands) {
            std::vector<uint16_t> host(static_cast<size_t>(kLen));
            fill_clustered_rank16_row(host.data(), kLen, band.base, band.span, rng);

            // Verify legacy >>8 overflows 4096 while refined 502-bin stays <= 4096.
            std::array<uint32_t, 256> h_old{};
            std::array<uint32_t, 512> h_new{};
            for (uint16_t k : host) {
                ++h_old[k >> 8u];
                ++h_new[cpu_rank16_hi_bin(k)];
            }
            uint32_t old_cap = 0u, new_cap = 0u;
            for (uint32_t b = 0u; b < 256u; ++b) {
                old_cap += h_old[b];
                if (old_cap >= kTopk) break;
            }
            for (uint32_t b = 0u; b < 512u; ++b) {
                new_cap += h_new[b];
                if (new_cap >= kTopk) break;
            }
            require_true(old_cap > 4096u, std::string(band.name) + ": legacy >>8 must overflow 4096 capture");
            require_true(new_cap <= 4096u, std::string(band.name) + ": refined bins must fit 4096 capture");

            Array keys16(host.data(), {1, kLen}, mx::uint16);
            mx::eval(keys16);
            const std::vector<int32_t> vis{kLen};

            Array want = [&]() {
                ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", "0");
                ScopedEnvVar e_seg("VESPERFORGE_DSV41_COHORT_SEG_MODE", "0");
                Array out = indexer_topk_ragged_hist_gpu(keys16, vis, kTopk);
                mx::eval(out);
                return out;
            }();
            for (const char* seg_mode : {"0", "1"}) {
                ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", "1");
                ScopedEnvVar e_seg("VESPERFORGE_DSV41_COHORT_SEG_MODE", seg_mode);
                Array got = indexer_topk_ragged_hist_gpu(keys16, vis, kTopk);
                mx::eval(got);
                require_equal_i32(want, got, std::string("clustered200k ") + band.name + " seg=" + seg_mode);
            }
            mx::synchronize();
        }
    }

    // 2. Heavy-tie / all-equal extreme inputs:
    //    (a) size = 200,000 all-equal across refined and coarse bands (uint16 part_hist path),
    //    (b) g_rows = 16, size = 262,148 (num_segs = 4 under SEG_MODE=0 -> seg_len = 65,537 > 65535 -> uint32 part_hist fallback).
    {
        constexpr int kTopk = 2048;
        for (uint16_t tie_key : {uint16_t(0x3E40u), uint16_t(0x4120u), uint16_t(0x3980u), uint16_t(0x0080u), uint16_t(0xFF00u)}) {
            Array keys16 = mx::full({1, 200000}, tie_key, mx::uint16);
            mx::eval(keys16);
            const std::vector<int32_t> vis{200000};
            Array want = [&]() {
                ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", "0");
                ScopedEnvVar e_seg("VESPERFORGE_DSV41_COHORT_SEG_MODE", "0");
                Array out = indexer_topk_ragged_hist_gpu(keys16, vis, kTopk);
                mx::eval(out);
                return out;
            }();
            for (const char* seg_mode : {"0", "1"}) {
                ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", "1");
                ScopedEnvVar e_seg("VESPERFORGE_DSV41_COHORT_SEG_MODE", seg_mode);
                Array got = indexer_topk_ragged_hist_gpu(keys16, vis, kTopk);
                mx::eval(got);
                require_equal_i32(want, got, "all_equal_200k key=" + std::to_string(tie_key) + " seg=" + seg_mode);
            }
            mx::synchronize();
        }

        // seg_len > 65535 boundary (g_rows=16, len=262148, SEG_MODE=0 -> num_segs=4, seg_len=65537).
        {
            constexpr int kRows = 16;
            constexpr int kLen = 262148;
            {
                ScopedEnvVar e_seg("VESPERFORGE_DSV41_COHORT_SEG_MODE", "0");
                const int ns = indexer_choose_segments(kLen, kRows);
                require_true(ns == 4 && ((kLen + ns - 1) / ns) > 65535, "must exercise seg_len > 65535 uint32 fallback");
            }
            Array keys16 = mx::full({kRows, kLen}, uint16_t(0x3E40u), mx::uint16);
            mx::eval(keys16);
            const std::vector<int32_t> vis(static_cast<size_t>(kRows), kLen);
            Array want = [&]() {
                ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", "0");
                ScopedEnvVar e_seg("VESPERFORGE_DSV41_COHORT_SEG_MODE", "0");
                Array out = indexer_topk_ragged_hist_gpu(keys16, vis, kTopk);
                mx::eval(out);
                return out;
            }();
            Array got = [&]() {
                ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", "1");
                ScopedEnvVar e_seg("VESPERFORGE_DSV41_COHORT_SEG_MODE", "0");
                Array out = indexer_topk_ragged_hist_gpu(keys16, vis, kTopk);
                mx::eval(out);
                return out;
            }();
            require_equal_i32(want, got, "all_equal_seg_len_gt_65535");
            mx::synchronize();
        }
    }

    // 3. All 4 piecewise boundaries + special floats (+inf, -inf, NaN, -0.0, +0.0,
    //    0x38FF/0x3900/0x3AFF/0x3B00/0x40FF/0x4100/0x42FF/0x4300) across:
    //    (a) indexer_topk_ragged_hist_chunks_gpu segmented multi-TG,
    //    (b) wide_kernel single-TG,
    //    (c) cohort_cand_mask_topk_gpu (both single-TG select_kernel and segmented cand_seg_*).
    {
        const auto float_to_rank16 = [](float v) -> uint16_t {
            return static_cast<uint16_t>(score_to_sort_key_cpu(v, 0u) >> 48);
        };
        const std::vector<uint16_t> edge_keys{
            0x38FFu, 0x3900u, 0x3AFFu, 0x3B00u, 0x40FFu, 0x4100u, 0x42FFu, 0x4300u,
            0x0000u, 0x007Eu, 0x007Fu, 0x0080u, 0xFF7Fu, 0xFF80u, 0xFFFFu,
            float_to_rank16(std::numeric_limits<float>::infinity()),
            float_to_rank16(-std::numeric_limits<float>::infinity()),
            float_to_rank16(std::numeric_limits<float>::quiet_NaN()),
            float_to_rank16(-0.0f),
            float_to_rank16(+0.0f),
        };

        auto fill_boundary_rows = [&](int rows, int len, uint32_t seed) {
            std::vector<uint16_t> h(static_cast<size_t>(rows) * static_cast<size_t>(len));
            uint32_t rng = seed;
            for (int r = 0; r < rows; ++r) {
                uint16_t* row = h.data() + static_cast<size_t>(r) * static_cast<size_t>(len);
                const uint16_t focus = edge_keys[static_cast<size_t>(r) % edge_keys.size()];
                for (int i = 0; i < len; ++i) {
                    const uint32_t pick = xorshift32(rng) % 16u;
                    if (pick < 4u) {
                        row[i] = edge_keys[xorshift32(rng) % edge_keys.size()];
                    } else if (pick < 6u) {
                        row[i] = focus;
                    } else {
                        row[i] = static_cast<uint16_t>(xorshift32(rng) & 0xFFFFu);
                    }
                }
                // Place every edge key explicitly near the start and non-4-multiple tail.
                for (size_t e = 0; e < edge_keys.size() && static_cast<int>(e) < len; ++e) {
                    row[e] = edge_keys[e];
                    row[len - 1 - static_cast<int>(e)] = edge_keys[e];
                }
            }
            return h;
        };

        // (a) segmented multi-TG (len=65541) and (b) wide_kernel single-TG (len=49155).
        for (int len : {49155, 65541}) {
            constexpr int kRows = 8;
            constexpr int kTopk = 2048;
            auto h = fill_boundary_rows(kRows, len, 0x9A112000u + static_cast<uint32_t>(len));
            Array keys16(h.data(), {kRows, len}, mx::uint16);
            mx::eval(keys16);
            const std::vector<int32_t> vis(static_cast<size_t>(kRows), len);

            for (const char* cap_mode : {"1", "0"}) {
                ScopedEnvVar e_cap("VESPERFORGE_DSV41_COHORT_TOPK_CAPTURE", cap_mode);
                Array want = [&]() {
                    ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", "0");
                    ScopedEnvVar e_seg("VESPERFORGE_DSV41_COHORT_SEG_MODE", "0");
                    Array out = indexer_topk_ragged_hist_gpu(keys16, vis, kTopk);
                    mx::eval(out);
                    return out;
                }();
                for (const char* seg_mode : {"0", "1"}) {
                    ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", "1");
                    ScopedEnvVar e_seg("VESPERFORGE_DSV41_COHORT_SEG_MODE", seg_mode);
                    Array got = indexer_topk_ragged_hist_gpu(keys16, vis, kTopk);
                    mx::eval(got);
                    require_equal_i32(want, got,
                                      "boundaries_topk len=" + std::to_string(len) +
                                          " cap=" + cap_mode + " seg=" + seg_mode);
                }
            }
            mx::synchronize();
        }

        // (c) cohort_cand_mask_topk_gpu: single-TG select_kernel (25,600 blocks) and segmented cand_seg_* (36,867 blocks).
        for (int nblocks : {25600, 36867}) {
            constexpr int kLanes = 2;
            constexpr int kBlockSize = 8;
            constexpr int kTopkBlocks = 2048;
            auto h = fill_boundary_rows(kLanes, nblocks, 0x9A113000u + static_cast<uint32_t>(nblocks));
            Array bkeys(h.data(), {kLanes, nblocks}, mx::uint16);
            mx::eval(bkeys);
            const std::vector<int32_t> vis(static_cast<size_t>(kLanes), nblocks * kBlockSize);

            for (const char* cap_mode : {"1", "0"}) {
                ScopedEnvVar e_cap("VESPERFORGE_DSV41_COHORT_CAND_CAPTURE", cap_mode);
                auto want = [&]() {
                    ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", "0");
                    ScopedEnvVar e_seg("VESPERFORGE_DSV41_COHORT_SEG_MODE", "0");
                    auto out = cohort_cand_mask_topk_gpu(bkeys, vis, kBlockSize, kTopkBlocks);
                    mx::eval(out.first, out.second);
                    return out;
                }();
                for (const char* seg_mode : {"0", "1"}) {
                    ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", "1");
                    ScopedEnvVar e_seg("VESPERFORGE_DSV41_COHORT_SEG_MODE", seg_mode);
                    auto got = cohort_cand_mask_topk_gpu(bkeys, vis, kBlockSize, kTopkBlocks);
                    mx::eval(got.first, got.second);
                    require_cand_equal(want, got,
                                       "boundaries_cand nblocks=" + std::to_string(nblocks) +
                                           " cap=" + cap_mode + " seg=" + seg_mode);
                }
            }
            mx::synchronize();
        }
    }

    std::puts("[dsv41 rank16 refined 502-bin] bijection, 200K clustered capture, heavy-tie/uint32 fallback & boundaries exact at 0 ULP");
}

bool bench_rank16_refined_bins_abba() {
    using Clock = std::chrono::steady_clock;
    constexpr int kRounds = 8;
    constexpr int kWarmup = 16;
    std::puts("kernel,shape,dist,seg_mode,round,sample,arm,wall_ms,peak_bytes");
    std::fflush(stdout);

    auto measure_abba = [&](const char* kernel_name,
                            const std::string& shape_name,
                            const char* dist_name,
                            const char* seg_mode,
                            auto&& run_arm_a,
                            auto&& run_arm_b,
                            auto&& verify_parity) -> bool {
        mx::synchronize();
        verify_parity();
        for (int w = 0; w < kWarmup; ++w) {
            run_arm_a();
            run_arm_b();
            mx::synchronize();
        }
        std::array<std::vector<double>, 2> times;
        std::array<size_t, 2> peaks{};
        for (int round = 0; round < kRounds; ++round) {
            int sample = 0;
            for (int arm : {0, 1, 1, 0}) {
                mx::synchronize();
                mx::reset_peak_memory();
                const auto t0 = Clock::now();
                if (arm == 0) {
                    run_arm_a();
                } else {
                    run_arm_b();
                }
                mx::synchronize();
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                const size_t peak = mx::get_peak_memory();
                times[static_cast<size_t>(arm)].push_back(ms);
                peaks[static_cast<size_t>(arm)] = std::max(peaks[static_cast<size_t>(arm)], peak);
                std::printf("%s,%s,%s,%s,%d,%d,%c,%.6f,%zu\n",
                            kernel_name, shape_name.c_str(), dist_name, seg_mode,
                            round, sample++, 'A' + arm, ms, peak);
            }
        }
        std::fflush(stdout);
        auto median = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
        };
        const double med_a = median(times[0]);
        const double med_b = median(times[1]);
        const double gain_pct = (med_a - med_b) / med_a * 100.0;
        const int64_t delta_peak = static_cast<int64_t>(peaks[1]) - static_cast<int64_t>(peaks[0]);
        std::fprintf(stderr,
                     "SUMMARY %s %s %s seg=%s: medA=%.4fms medB=%.4fms gain=%+.2f%% peakA=%zu peakB=%zu dPeak=%lld\n",
                     kernel_name, shape_name.c_str(), dist_name, seg_mode,
                     med_a, med_b, gain_pct, peaks[0], peaks[1], static_cast<long long>(delta_peak));
        return delta_peak <= 0;
    };

    bool all_ok = true;
    // 1. indexer_topk_ragged_hist_gpu: 204,800 x g_rows in {1, 2, 4, 8} x {clustered, uniform, heavy_tie} x SEG_MODE in {0, 1}.
    constexpr int kLen = 204800;
    constexpr int kTopk = 2048;
    for (int g_rows : {1, 2, 4, 8}) {
        const std::vector<int32_t> vis(static_cast<size_t>(g_rows), kLen);
        const std::string shape = "204800x" + std::to_string(g_rows);
        for (const char* dist : {"clustered", "uniform", "heavy_tie"}) {
            std::vector<uint16_t> h(static_cast<size_t>(g_rows) * static_cast<size_t>(kLen));
            uint32_t rng = 0x9A11A000u + static_cast<uint32_t>(g_rows * 17 + dist[0]);
            for (int r = 0; r < g_rows; ++r) {
                uint16_t* row = h.data() + static_cast<size_t>(r) * static_cast<size_t>(kLen);
                if (std::strcmp(dist, "clustered") == 0) {
                    fill_clustered_rank16_row(row, kLen, 0x3E00u, 0x00F0u, rng);
                } else if (std::strcmp(dist, "uniform") == 0) {
                    for (int i = 0; i < kLen; ++i) {
                        row[i] = static_cast<uint16_t>(0x0080u + (xorshift32(rng) % 0xFF00u));
                    }
                } else {
                    for (int i = 0; i < kLen; ++i) {
                        row[i] = (i % 16 == 0) ? uint16_t(0x3E40u) : uint16_t(0x7000u + (xorshift32(rng) & 0x0FFFu));
                    }
                }
            }
            Array keys16(h.data(), {g_rows, kLen}, mx::uint16);
            mx::eval(keys16);

            for (const char* seg_mode : {"0", "1"}) {
                ScopedEnvVar e_seg("VESPERFORGE_DSV41_COHORT_SEG_MODE", seg_mode);
                auto run_a = [&]() {
                    ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", "0");
                    mx::eval(indexer_topk_ragged_hist_gpu(keys16, vis, kTopk));
                };
                auto run_b = [&]() {
                    ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", "1");
                    mx::eval(indexer_topk_ragged_hist_gpu(keys16, vis, kTopk));
                };
                auto verify = [&]() {
                    Array a = [&]() {
                        ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", "0");
                        Array out = indexer_topk_ragged_hist_gpu(keys16, vis, kTopk);
                        mx::eval(out);
                        return out;
                    }();
                    Array b = [&]() {
                        ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", "1");
                        Array out = indexer_topk_ragged_hist_gpu(keys16, vis, kTopk);
                        mx::eval(out);
                        return out;
                    }();
                    require_equal_i32(a, b, "bench topk " + shape + " " + dist + " seg=" + seg_mode);
                };
                all_ok &= measure_abba("indexer_topk", shape, dist, seg_mode, run_a, run_b, verify);
            }
        }
    }

    // 2. cohort_cand_mask_topk_gpu: 25,600 blocks x c_lanes in {1, 4} x {clustered, uniform}.
    constexpr int kBlocks = 25600;
    constexpr int kBlockSize = 8;
    constexpr int kTopkBlocks = 2048;
    for (int c_lanes : {1, 4}) {
        const std::vector<int32_t> vis(static_cast<size_t>(c_lanes), kBlocks * kBlockSize);
        const std::string shape = "25600x" + std::to_string(c_lanes);
        for (const char* dist : {"clustered", "uniform"}) {
            std::vector<uint16_t> h(static_cast<size_t>(c_lanes) * static_cast<size_t>(kBlocks));
            uint32_t rng = 0x9A11B000u + static_cast<uint32_t>(c_lanes * 23 + dist[0]);
            for (int r = 0; r < c_lanes; ++r) {
                uint16_t* row = h.data() + static_cast<size_t>(r) * static_cast<size_t>(kBlocks);
                if (std::strcmp(dist, "clustered") == 0) {
                    fill_clustered_rank16_row(row, kBlocks, 0x3E00u, 0x00F0u, rng);
                } else {
                    for (int i = 0; i < kBlocks; ++i) {
                        row[i] = static_cast<uint16_t>(0x0080u + (xorshift32(rng) % 0xFF00u));
                    }
                }
            }
            Array bkeys(h.data(), {c_lanes, kBlocks}, mx::uint16);
            mx::eval(bkeys);

            ScopedEnvVar e_seg("VESPERFORGE_DSV41_COHORT_SEG_MODE", "0");
            auto run_a = [&]() {
                ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", "0");
                auto out = cohort_cand_mask_topk_gpu(bkeys, vis, kBlockSize, kTopkBlocks);
                mx::eval(out.first, out.second);
            };
            auto run_b = [&]() {
                ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", "1");
                auto out = cohort_cand_mask_topk_gpu(bkeys, vis, kBlockSize, kTopkBlocks);
                mx::eval(out.first, out.second);
            };
            auto verify = [&]() {
                auto a = [&]() {
                    ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", "0");
                    auto out = cohort_cand_mask_topk_gpu(bkeys, vis, kBlockSize, kTopkBlocks);
                    mx::eval(out.first, out.second);
                    return out;
                }();
                auto b = [&]() {
                    ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", "1");
                    auto out = cohort_cand_mask_topk_gpu(bkeys, vis, kBlockSize, kTopkBlocks);
                    mx::eval(out.first, out.second);
                    return out;
                }();
                require_equal_bits(a.first, b.first, "bench cand mask " + shape + " " + dist);
                require_equal_i32(a.second, b.second, "bench cand blocks " + shape + " " + dist);
            };
            all_ok &= measure_abba("cand_mask_topk", shape, dist, "0", run_a, run_b, verify);
        }
    }
    return all_ok;
}

void test_short_wide_and_shared_scratch_boundaries() {
    const auto float_to_rank16 = [](float v) -> uint16_t {
        return static_cast<uint16_t>(score_to_sort_key_cpu(v, 0u) >> 48);
    };
    const std::vector<uint16_t> edge_keys{
        0x38FFu, 0x3900u, 0x3AFFu, 0x3B00u, 0x40FFu, 0x4100u, 0x42FFu, 0x4300u,
        0x0000u, 0x007Eu, 0x007Fu, 0x0080u, 0xFF7Fu, 0xFF80u, 0xFFFFu,
        float_to_rank16(std::numeric_limits<float>::infinity()),
        float_to_rank16(-std::numeric_limits<float>::infinity()),
        float_to_rank16(std::numeric_limits<float>::quiet_NaN()),
        float_to_rank16(-0.0f),
        float_to_rank16(+0.0f),
    };

    auto make_mixed_rows = [&](int rows, int cols, uint32_t seed) {
        std::vector<uint16_t> h(static_cast<size_t>(rows) * static_cast<size_t>(cols));
        uint32_t rng = seed;
        for (int r = 0; r < rows; ++r) {
            uint16_t* row = h.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
            if (r == 0) {
                // Clustered with edge keys & NaNs at head and non-4-multiple tail.
                fill_clustered_rank16_row(row, cols, 0x3E00u, 0x00F0u, rng);
                for (size_t e = 0; e < edge_keys.size() && static_cast<int>(e) < cols; ++e) {
                    row[e] = edge_keys[e];
                    row[cols - 1 - static_cast<int>(e)] = edge_keys[e];
                }
            } else if (r == 1) {
                // All-equal tie row (forces >4096 capture overflow fallback).
                std::fill(row, row + cols, uint16_t(0x3E40u));
            } else if (r == 2) {
                // All-NaN row (must emit -1).
                std::fill(row, row + cols, float_to_rank16(std::numeric_limits<float>::quiet_NaN()));
            } else {
                // Uniform random with NaN tail.
                for (int i = 0; i < cols; ++i) {
                    row[i] = static_cast<uint16_t>(xorshift32(rng) & 0xFFFFu);
                }
                row[cols - 1] = float_to_rank16(std::numeric_limits<float>::quiet_NaN());
            }
        }
        return h;
    };

    // 1. Boundary lengths (4096, 4097, 16384, 16387, 32768, 32769, 32771, 65536) x
    //    HAS_COMPACT in {false, true} x all 8 combinations of (SHORT_WIDE, TOPK_CAPTURE, REFINE_BIN).
    constexpr int kRows = 4;
    constexpr int kBlockSize = 8;
    for (int len : {4096, 4097, 16384, 16387, 32768, 32769, 32771, 65536}) {
        const int padded_cols = ((len + kBlockSize - 1) / kBlockSize) * kBlockSize;
        const int nblocks = padded_cols / kBlockSize;
        auto h = make_mixed_rows(kRows, padded_cols, 0x9A114100u + static_cast<uint32_t>(len));
        Array keys16(h.data(), {kRows, padded_cols}, mx::uint16);
        std::vector<int32_t> blk_host(static_cast<size_t>(kRows) * static_cast<size_t>(nblocks));
        for (int r = 0; r < kRows; ++r) {
            for (int b = 0; b < nblocks; ++b) {
                blk_host[static_cast<size_t>(r) * static_cast<size_t>(nblocks) + static_cast<size_t>(b)] =
                    b * 3 + r;
            }
        }
        Array blocks(blk_host.data(), {kRows, nblocks}, mx::int32);
        mx::eval(keys16, blocks);
        const std::vector<int32_t> vis(static_cast<size_t>(kRows), len);

        for (bool use_compact : {false, true}) {
            const Array* blk_ptr = use_compact ? &blocks : nullptr;
            for (int topk : {512, 2048}) {
                Array want = [&]() {
                    ScopedEnvVar e_sw("VESPERFORGE_DSV41_COHORT_SHORT_WIDE", "0");
                    ScopedEnvVar e_cap("VESPERFORGE_DSV41_COHORT_TOPK_CAPTURE", "0");
                    ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", "0");
                    Array out = indexer_topk_ragged_hist_gpu(keys16, vis, topk, blk_ptr, kBlockSize);
                    mx::eval(out);
                    return out;
                }();
                for (const char* sw : {"0", "1"}) {
                    for (const char* cap : {"0", "1"}) {
                        for (const char* ref : {"0", "1"}) {
                            ScopedEnvVar e_sw("VESPERFORGE_DSV41_COHORT_SHORT_WIDE", sw);
                            ScopedEnvVar e_cap("VESPERFORGE_DSV41_COHORT_TOPK_CAPTURE", cap);
                            ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", ref);
                            Array got = indexer_topk_ragged_hist_gpu(keys16, vis, topk, blk_ptr, kBlockSize);
                            mx::eval(got);
                            require_equal_i32(
                                want, got,
                                "short_wide_boundary len=" + std::to_string(len) +
                                    " cmp=" + std::to_string(use_compact ? 1 : 0) +
                                    " k=" + std::to_string(topk) +
                                    " sw=" + sw + " cap=" + cap + " ref=" + ref);
                        }
                    }
                }
            }
        }
        mx::synchronize();
    }

    // 2. topk_k >= size guard above 4096 (4097 and 8192).
    for (int len : {4097, 8192}) {
        auto h = make_mixed_rows(2, len, 0x9A114200u + static_cast<uint32_t>(len));
        Array keys16(h.data(), {2, len}, mx::uint16);
        mx::eval(keys16);
        const std::vector<int32_t> vis{len, len};
        Array want = [&]() {
            ScopedEnvVar e_sw("VESPERFORGE_DSV41_COHORT_SHORT_WIDE", "0");
            Array out = indexer_topk_ragged_hist_gpu(keys16, vis, len);
            mx::eval(out);
            return out;
        }();
        Array got = [&]() {
            ScopedEnvVar e_sw("VESPERFORGE_DSV41_COHORT_SHORT_WIDE", "1");
            Array out = indexer_topk_ragged_hist_gpu(keys16, vis, len);
            mx::eval(out);
            return out;
        }();
        require_equal_i32(want, got, "short_wide_topk_ge_size len=" + std::to_string(len));
        mx::synchronize();
    }

    // 3. Shared TG SRAM in cohort_cand_mask_topk_gpu: clustered capture + all-equal >4096 overflow
    //    across CAPTURE x REFINE_BIN combinations.
    {
        constexpr int kNBlocks = 16387;
        constexpr int kTopkBlocks = 2048;
        auto h = make_mixed_rows(kRows, kNBlocks, 0x9A114300u);
        Array bkeys(h.data(), {kRows, kNBlocks}, mx::uint16);
        mx::eval(bkeys);
        const std::vector<int32_t> vis(static_cast<size_t>(kRows), kNBlocks * kBlockSize);
        auto want = [&]() {
            ScopedEnvVar e_cap("VESPERFORGE_DSV41_COHORT_CAND_CAPTURE", "0");
            ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", "0");
            auto out = cohort_cand_mask_topk_gpu(bkeys, vis, kBlockSize, kTopkBlocks);
            mx::eval(out.first, out.second);
            return out;
        }();
        for (const char* cap : {"0", "1"}) {
            for (const char* ref : {"0", "1"}) {
                ScopedEnvVar e_cap("VESPERFORGE_DSV41_COHORT_CAND_CAPTURE", cap);
                ScopedEnvVar e_ref("VESPERFORGE_DSV41_COHORT_REFINE_BIN", ref);
                auto got = cohort_cand_mask_topk_gpu(bkeys, vis, kBlockSize, kTopkBlocks);
                mx::eval(got.first, got.second);
                require_equal_bits(want.first, got.first, std::string("shared_scratch_cand_mask cap=") + cap + " ref=" + ref);
                require_equal_i32(want.second, got.second, std::string("shared_scratch_cand_blocks cap=") + cap + " ref=" + ref);
            }
        }
        mx::synchronize();
    }

    std::puts("[dsv41 short-wide & shared TG scratch] 4096..65536 boundaries, compact, NaN, ties, overflow & 8-way toggle parity exact at 0 ULP");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--bench-rank16-bins") {
        return bench_rank16_refined_bins_abba() ? 0 : 1;
    }
    if (argc == 2 && (std::string_view(argv[1]) == "--bench-single-row-decode" ||
                      std::string_view(argv[1]) == "--bench-single-row-decode-remaining")) {
        return bench_single_row_decode_indexer_cohort(std::string_view(argv[1]).ends_with("-remaining")) ? 0 : 1;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--test-single-row-decode") {
        test_single_row_decode_indexer_cohort();
        return 0;
    }
    bool bench = false;
    std::string single_mode;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--bench") {
            bench = true;
        } else if (arg == "--mode=ref") {
            bench = true;
            single_mode = "ref";
        } else if (arg == "--mode=new") {
            bench = true;
            single_mode = "new";
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 2;
        }
    }
    if (bench) {
        run_bench(single_mode);
        return 0;
    }
    test_single_row_decode_indexer_cohort();
    test_dispatch_and_guards();
    test_topk_grid_and_patterns();
    test_stock_mlx_parity();
    test_sparse_attention_binds_one_global_slab();
    test_grouped_slab_scorer_parity();
    test_single_session_verify_selector_parity();
    test_batched_candidate_reuse();
    test_compact_cone_4sg_and_w16_long_parity();
    test_inline_block_keys_nan_and_mixed_compact_parity();
    test_topk_pass2_capture_boundaries();
    test_cand_mask_pass2_capture_boundaries();
    test_segmented_multi_tg_4096_capture();
    test_rank16_refined_bins_adversarial_parity();
    test_short_wide_and_shared_scratch_boundaries();
    return 0;
}
