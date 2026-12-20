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

void test_dispatch_and_guards() {
    require_true(indexer_choose_segments(32768, 1) == 1, "32K must stay single-TG");
    require_true(indexer_choose_segments(65536, 1) == 1, "64K must use wide single-TG");
    require_true(indexer_choose_segments(200000, 32) == 1, "W=32 200K must fall back to wide single-TG");
    require_true(indexer_choose_segments(200000, 24) == 1, "W=24 200K (segs<=2) must fall back to wide single-TG");
    require_true(indexer_choose_segments(200000, 1) == 32, "W=1 200K must use 32 segments");
    require_true(indexer_choose_segments(200000, 4) == 12, "W=4 200K must use 12 segments");
    require_true(indexer_choose_segments(1048576, 1) == 32, "W=1 1M must cap at 32 segments");

    auto expect_invalid = [](auto&& fn, std::string_view label) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require_true(threw, std::string(label) + ": expected std::invalid_argument");
    };

    Array keys = mx::zeros({1, 64}, mx::uint64);
    Array scores = mx::zeros({1, 64}, mx::float32);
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
    expect_invalid([&]() { (void)cohort_cand_mask_topk_gpu(scores, vis1, 8, 0); }, "topk_blocks=0");
    expect_invalid([&]() { (void)cohort_cand_mask_topk_gpu(scores, vis1, 0, 8); }, "block_size=0");
    expect_invalid([&]() { (void)cohort_cand_mask_topk_gpu(scores, vis2, 8, 8); }, "cand vis mismatch");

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
            mx::eval(keys);

            for (int k : {512, 2048}) {
                if (k > s) continue;
                Array want = ref_indexer_topk_256_gpu(keys, vis_lens, k);
                Array got = indexer_topk_ragged_hist_gpu(keys, vis_lens, k);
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
            mx::eval(keys);
            Array want = ref_indexer_topk_256_gpu(keys, vis_lens, 512);
            Array got = indexer_topk_ragged_hist_gpu(keys, vis_lens, 512);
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
        mx::eval(scores, keys);

        Array got = indexer_topk_ragged_hist_gpu(keys, vis_lens, kTopk);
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
        std::vector<Array> score_chunks, key_chunks;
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
            chunk_ids.push_back(c);
            local_rows.push_back(0);
            vis_lens.push_back(v);
            max_kns.push_back(mk);
        }
        mx::eval(score_chunks);
        mx::eval(key_chunks);

        Array got = indexer_topk_ragged_hist_chunks_gpu(
            key_chunks, chunk_ids, local_rows, vis_lens, max_kns, kTopk);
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
        mx::eval(scores, keys);
        const std::array<int32_t, 1> vis{kOneM};

        Array got = indexer_topk_ragged_hist_gpu(keys, vis, kTopk);
        Array want_ref = ref_indexer_topk_256_gpu(keys, vis, kTopk);
        Array want_stock = select_topk_gpu(scores, keys, kTopk);
        mx::eval(got, want_ref, want_stock);
        require_equal_i32(want_ref, got, "1M all_equal vs ref256");
        require_equal_i32(want_stock, got, "1M all_equal vs stock select_topk_gpu");
        mx::synchronize();
    }

    // 4. cohort_cand_mask_topk_gpu direct parity against stock MLX block_scores + argpartition + pack_bitmask.
    {
        constexpr int kBlockSize = 8;
        constexpr int kTopkBlocks = 2048;
        constexpr int s = 65537;
        const std::array<int32_t, 2> vis{1000, s};
        std::vector<float> sh(static_cast<size_t>(2) * s);
        fill_row(sh.data() + 0 * s, nullptr, 1000, s, Pattern::extremes_nan_inf, 8101u);
        fill_row(sh.data() + 1 * s, nullptr, s, s, Pattern::duplicate_buckets, 8102u);
        Array scores(sh.data(), {2, s}, mx::float32);
        mx::eval(scores);

        auto [got_mask, got_blocks] = cohort_cand_mask_topk_gpu(scores, vis, kBlockSize, kTopkBlocks);
        mx::eval(got_mask, got_blocks);
        for (int r = 0; r < 2; ++r) {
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
                              "stock-cand mask row=" + std::to_string(r));
            require_equal_i32(top_b, mx::slice(got_blocks, {r, 0}, {r + 1, k_blk}),
                              "stock-cand blocks row=" + std::to_string(r));
        }
    }

    std::puts("[dsv41 stock MLX parity] wide short-row, 6-chunk concat, 1M all-equal & cand_mask exact at 0 ULP");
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
                               "grouped cancel scores R=" + std::to_string(rows) + " r=" + std::to_string(r));
            require_equal_bits(want[1], mx::slice(got_both[1], {r, 0}, {r + 1, kS}),
                               "grouped cancel keys R=" + std::to_string(rows) + " r=" + std::to_string(r));
            require_equal_bits(want[1], mx::slice(got_keys[0], {r, 0}, {r + 1, kS}),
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
                               "grouped mixed masked scores r=" + std::to_string(r));
            require_equal_bits(want[1], mx::slice(got[1], {r, 0}, {r + 1, kS}),
                               "grouped mixed masked keys r=" + std::to_string(r));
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
    const std::array<int, 3> widths{1, 4, 32};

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
            mx::eval(keys);
            mx::synchronize();

            auto run_topk_ref = [&]() { return ref_indexer_topk_256_gpu(keys, vis_lens, kTopk); };
            auto run_topk_new = [&]() { return indexer_topk_ragged_hist_gpu(keys, vis_lens, kTopk); };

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
}

}  // namespace

int main(int argc, char** argv) {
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
    test_dispatch_and_guards();
    test_topk_grid_and_patterns();
    test_stock_mlx_parity();
    test_sparse_attention_binds_one_global_slab();
    test_grouped_slab_scorer_parity();
    return 0;
}
