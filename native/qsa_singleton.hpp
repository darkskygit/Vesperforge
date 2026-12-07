#pragma once

#include "metal_kernel.hpp"
#include "qsa_block_keys.hpp"
#include "text_weights.hpp"
#include "vendor/omlx_qsa/decode_select_source.hpp"
#include "vendor/omlx_qsa/dispatch.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <map>
#include <string_view>
#include <tuple>
#include <vector>
#include <array>

namespace vf::qsa_singleton {

inline thread_local uint64_t selected_rows = 0;
inline thread_local uint64_t bank_updates = 0;
inline thread_local uint64_t bank_grows = 0;

inline bool selector_enabled() {
    static const bool enabled = [] {
        const auto* value = std::getenv("VESPERFORGE_FLASH_QSA_SINGLETON");
        return !value || std::string_view(value) != "0";
    }();
    return enabled && mx::default_device() == mx::Device::gpu;
}

inline bool bank_enabled() {
    static const bool enabled = [] {
        const auto* value = std::getenv("VESPERFORGE_FLASH_QSA_INDEX_BANK");
        return !value || std::string_view(value) != "0";
    }();
    return enabled && mx::default_device() == mx::Device::gpu;
}

inline constexpr int threads = 1024;
// Bound scratch space for this kernel. Larger score rows use the generic top-k.
inline constexpr int max_per = 512;
inline thread_local uint64_t pair_rows = 0;

inline int blocks_per_thread(int blocks) {
    return static_cast<int>(std::bit_ceil(static_cast<unsigned>((blocks + threads - 1) / threads)));
}

inline bool supported(int blocks, int tail) {
    return blocks > 512 && blocks <= threads * max_per && tail >= 0 && tail < 4;
}

inline const Array& divisor() {
    static const Array value({std::sqrt(128.0f)});
    return value;
}

inline const Array& tail_scalar(int tail) {
    static const std::array<Array, 4> values{
        Array({0}, mx::int32), Array({1}, mx::int32),
        Array({2}, mx::int32), Array({3}, mx::int32),
    };
    return values.at(static_cast<size_t>(tail));
}

inline Array select(const Array& scores, int per, int keep, int tail) {
    static const auto kernel = vf::metal_kernel(
        "vesperforge_qsa_decode_select_tokens", {"head_scores", "divisor", "tail_buf"}, {"tokens"},
        omlx_qsa::decode_select_source, omlx_qsa::decode_select_header, true);
    return kernel({scores, divisor(), tail_scalar(tail)}, {{1, 2048 + tail}}, {mx::int32}, {threads, 1, 1},
                  {threads, 1, 1},
                  {{"H", 4}, {"K", 512}, {"R", 4}, {"PER", per}, {"KEEP", keep}},
                  std::nullopt, false, {})[0];
}

// Rows [2 * 4, 1, stride] of two verify queries; row r selects among its first counts[r] blocks.
inline std::vector<Array> select_pair(const Array& scores, const Array& counts, int per, int keep,
                                      int tail0, int tail1) {
    static const auto kernel = vf::metal_kernel(
        "vesperforge_qsa_decode_select_pair", {"head_scores", "divisor", "counts"},
        {"tokens0", "tokens1"}, omlx_qsa::decode_select_pair_source,
        omlx_qsa::decode_select_header, true);
    Array meta = counts;
    if (counts.size() == 2) {
        const int32_t tail_vals[] = {tail0, tail1};
        meta = mx::concatenate({counts, Array(tail_vals, {2}, mx::int32)}, 0);
    }
    return kernel({scores, divisor(), meta}, {{1, 2048 + tail0}, {1, 2048 + tail1}},
                  {mx::int32, mx::int32}, {threads, 2, 1}, {threads, 1, 1},
                  {{"H", 4}, {"K", 512}, {"R", 4}, {"PER", per}, {"KEEP", keep}},
                  std::nullopt, false, {});
}

// Keys held in registers: all of them up to 32 per thread. Wider variants keep the first
// 32 (or none, if that variant cannot launch 1,024 threads) and recomputes the rest.
inline int keep_override() {
    static const int value = [] {
        const auto* setting = std::getenv("VESPERFORGE_FLASH_QSA_SELECT_KEEP");
        return setting ? std::atoi(setting) : -1;
    }();
    return value;
}

inline std::vector<int> keep_candidates(int per) {
    if (per <= 32) {
        return {per};
    }
    const int forced = keep_override();
    if (forced >= 0 && forced <= 32) {
        return {forced};
    }
    return {32, 0};
}

// Equal scores rank by block index: the probe keeps the last 512 blocks and the tail.
inline bool probe_exact(const Array& ids, int blocks, int tail) {
    const auto* data = ids.data<int32_t>();
    const int first = (blocks - 512) * 4;
    bool exact = true;
    for (int i = 0; i < 2048 + tail; ++i) {
        exact &= data[i] == first + i;
    }
    return exact;
}

// The first register budget that JITs, launches with 1,024 threads and ranks ties
// exactly, or -1. Validated once without introducing a per-token fence; only this
// one-time probe may fail quietly, request calls propagate every error.
inline int qualified_keep(int per, int tail = 3) {
    (void)tail;
    using KernelKey = std::tuple<mx::Device, int>;
    static thread_local std::map<KernelKey, int> qualified;
    auto [entry, fresh] = qualified.try_emplace({mx::default_device(), per}, -1);
    if (fresh) {
        // Equal scores also exercise stable tie ranking in the upper half of PER,
        // and probe_tail = 3 exercises the runtime tail write path.
        constexpr int probe_tail = 3;
        const int probe_blocks = std::max(513, (per / 2) * threads + 1);
        for (const int keep : keep_candidates(per)) {
            try {
                auto probe = select(mx::zeros({4, 1, probe_blocks}, mx::float32), per, keep, probe_tail);
                mx::eval(probe);
                if (probe_exact(probe, probe_blocks, probe_tail)) {
                    entry->second = keep;
                    break;
                }
            } catch (const std::exception&) {
            }
        }
    }
    return entry->second;
}

inline std::optional<Array> tokens(const Array& head_scores, int key_tokens) {
    if (head_scores.ndim() == 2 && head_scores.shape(0) == 1 && head_scores.dtype() == mx::uint32) {
        const int blocks = head_scores.shape(1);
        const int tail = key_tokens - 4 * blocks;
        if (!supported(blocks, tail)) {
            return std::nullopt;
        }
        const int per = qsa_block_keys::blocks_per_thread(blocks);
        const int keep = qsa_block_keys::qualified_keep(per);
        if (keep < 0) {
            return std::nullopt;
        }
        const std::array<int, 1> counts{blocks}, tails{tail};
        return qsa_block_keys::select(head_scores, counts, tails, per, keep, 2048 + tail);
    }
    if (head_scores.ndim() != 3 || head_scores.shape(0) != 4 || head_scores.shape(1) != 1
        || head_scores.dtype() != mx::float32) {
        return std::nullopt;
    }
    const int blocks = head_scores.shape(-1);
    const int tail = key_tokens - 4 * blocks;
    if (!supported(blocks, tail)) {
        return std::nullopt;
    }
    const int per = blocks_per_thread(blocks);
    const int keep = qualified_keep(per, tail);
    if (keep < 0) {
        return std::nullopt;
    }
    return select(head_scores, per, keep, tail);
}

// Index scores of two verify rows with one read of the index bank: the queries
// [2, 4, 128] become one batched product [8, 1, stride]. Each row equals the
// one-row product [4, 1, stride] bit for bit only if the matmul plan keeps the
// per-element reduction order; a one-time probe on a private stream checks that
// for random rows at small and large widths.
inline Array pair_head_scores(const Array& queries, const Array& keys, mx::StreamOrDevice stream = {}) {
    const int rows = queries.shape(0);
    auto q = mx::reshape(mx::astype(queries, mx::float32, stream),
                         {rows * queries.shape(1), 1, queries.shape(2)}, stream);
    return mx::matmul(q, mx::transpose(mx::astype(keys, mx::float32, stream), stream), stream);
}

inline Array row_head_scores(const Array& queries, const Array& keys, mx::StreamOrDevice stream = {}) {
    return mx::matmul(mx::astype(mx::transpose(queries, {1, 0, 2}, stream), mx::float32, stream),
                      mx::transpose(mx::astype(keys, mx::float32, stream), stream), stream);
}

inline bool pair_enabled() {
    static const bool enabled = [] {
        const auto* value = std::getenv("VESPERFORGE_FLASH_QSA_PAIR");
        return !value || std::string_view(value) != "0";
    }();
    return enabled && mx::default_device() == mx::Device::gpu;
}

inline bool pair_scores_qualified() {
    static thread_local std::map<mx::Device, bool> qualified;
    const auto device = mx::default_device();
    auto [entry, fresh] = qualified.try_emplace(device, false);
    if (!fresh) {
        return entry->second;
    }
    try {
        const auto stream = mx::new_stream(device);
        uint64_t seed = 0x5eed;
        auto full_keys = mx::random::normal({65536, 128}, mx::float32, 0.0f, 1.0f,
                                            mx::random::key(seed++), stream);
        std::vector<Array> checks;
        for (const int blocks : {600, 4097, 32769, 50098, 65536}) {
            auto queries = mx::astype(
                mx::random::normal({2, 4, 128}, mx::float32, 0.0f, 1.0f, mx::random::key(seed++), stream),
                mx::bfloat16, stream);
            auto keys = blocks == 65536 ? full_keys : mx::slice(full_keys, {0, 0}, {blocks, 128}, stream);
            auto pair = mx::reshape(pair_head_scores(queries, keys, stream), {2, 4, 1, blocks}, stream);
            for (int r = 0; r < 2; ++r) {
                // Row 0 of a verify pair may see one block less than the shared matrix.
                const int visible = blocks - (r == 0 ? 1 : 0);
                auto row_q = mx::slice(queries, {r, 0, 0}, {r + 1, 4, 128}, stream);
                auto row_k = mx::slice(keys, {0, 0}, {visible, 128}, stream);
                auto expected = row_head_scores(row_q, row_k, stream);
                auto got = mx::slice(mx::reshape(mx::slice(pair, {r, 0, 0, 0}, {r + 1, 4, 1, blocks}, stream),
                                                 {4, 1, blocks}, stream),
                                     {0, 0, 0}, {4, 1, visible}, stream);
                // Bitwise: compare the raw words, so -0/+0 and NaN payloads count too.
                checks.push_back(mx::array_equal(mx::view(expected, mx::uint32, stream),
                                                 mx::view(got, mx::uint32, stream), false, stream));
            }
        }
        mx::eval(checks);
        bool same = true;
        for (const auto& ok : checks) {
            same &= ok.item<bool>();
        }
        entry->second = same;
    } catch (const std::exception&) {
        entry->second = false;
    }
    return entry->second;
}

// Register budget of the two-row selector for PER, or -1: it must launch
// and rank an all-equal probe exactly for both rows (row 0 one block shorter).
inline int qualified_pair_keep(int per, int tail0 = 2, int tail1 = 3) {
    (void)tail0;
    (void)tail1;
    using KernelKey = std::tuple<mx::Device, int>;
    static thread_local std::map<KernelKey, int> qualified;
    auto [entry, fresh] = qualified.try_emplace({mx::default_device(), per}, -1);
    if (fresh) {
        constexpr int p_tail0 = 2, p_tail1 = 3;
        const int probe_blocks = std::max(514, (per / 2) * threads + 2);
        const int32_t counts[] = {probe_blocks - 1, probe_blocks, p_tail0, p_tail1};
        for (const int keep : keep_candidates(per)) {
            try {
                auto probe = select_pair(mx::zeros({8, 1, probe_blocks}, mx::float32),
                                         Array(counts, {4}, mx::int32), per, keep, p_tail0, p_tail1);
                mx::eval(probe);
                if (probe_exact(probe[0], probe_blocks - 1, p_tail0) &&
                    probe_exact(probe[1], probe_blocks, p_tail1)) {
                    entry->second = keep;
                    break;
                }
            } catch (const std::exception&) {
            }
        }
    }
    return entry->second;
}

// Selected tokens of two verify rows: row r sees blocks [0, blocks[r]) of `keys`
// (FP32 or BF16 index bank, at least blocks[1] rows) and key_tokens[r] tokens. Same token
// lists as `tokens(index_head_scores(row_query, keys[:blocks[r]]), key_tokens[r])`.
// A BF16 bank is scored by the fused key route (one read of the bank for both rows).
inline std::optional<std::array<Array, 2>> pair_tokens(const Array& queries, const Array& keys,
                                                       std::array<int, 2> blocks,
                                                       std::array<int, 2> key_tokens) {
    if (!pair_enabled() || queries.shape() != mx::Shape{2, 4, 128} || keys.ndim() != 2 ||
        keys.shape(1) != 128) {
        return std::nullopt;
    }
    if (keys.dtype() == mx::bfloat16) {
        const std::array<int, 2> tails{key_tokens[0] - 4 * blocks[0], key_tokens[1] - 4 * blocks[1]};
        const std::array<Array, 1> bank{keys};
        auto selected = qsa_block_keys::tokens(queries, bank, blocks, tails, 2);
        if (selected) {
            pair_rows += 2;
            return std::array<Array, 2>{std::move(selected->rows[0]), std::move(selected->rows[1])};
        }
    }
    if (keys.dtype() != mx::float32 && keys.dtype() != mx::bfloat16 && keys.dtype() != mx::float16) {
        return std::nullopt;
    }
    const int stride = std::max(blocks[0], blocks[1]);
    if (keys.shape(0) < stride) {
        return std::nullopt;
    }
    const std::array<int, 2> tails{key_tokens[0] - 4 * blocks[0], key_tokens[1] - 4 * blocks[1]};
    for (int r = 0; r < 2; ++r) {
        if (!supported(blocks[r], tails[r])) {
            return std::nullopt;
        }
    }
    const int per = blocks_per_thread(stride);
    const int keep = qualified_pair_keep(per, tails[0], tails[1]);
    if (keep < 0 || !pair_scores_qualified()) {
        return std::nullopt;
    }
    const auto bank = keys.shape(0) == stride ? keys : mx::slice(keys, {0, 0}, {stride, 128});
    const int32_t count_values[] = {blocks[0], blocks[1], tails[0], tails[1]};
    auto selected = select_pair(pair_head_scores(queries, bank), Array(count_values, {4}, mx::int32),
                                per, keep, tails[0], tails[1]);
    pair_rows += 2;
    return std::array<Array, 2>{std::move(selected[0]), std::move(selected[1])};
}

// Pre-qualify selector pipelines at model load so short-warmup benchmarks never
// pay Metal JIT or score-probe latency inside the first request's decode window.
inline void prewarm(bool mtp) {
    if (!selector_enabled() || mx::default_device() != mx::Device::gpu) {
        return;
    }
    // PER 128 and 256 cover contexts through 512K and 1M tokens, respectively.
    for (const int per : {1, 2, 4, 8, 16, 32, 64, 128, 256}) {
        (void)qualified_keep(per);
        if (mtp && pair_enabled()) {
            (void)qualified_pair_keep(per);
        }
    }
    if (mtp && pair_enabled()) {
        (void)pair_scores_qualified();
    }
    qsa_block_keys::prewarm();
}

// Decode top-512 when the single-threadgroup selector is unavailable.
// The scores stay the caller's exact FP32
// head sums; only argpartition is replaced by the oMLX radix top-k that Flash
// prefill already links. The block set is identical when both keep the higher
// block id among equal scores, which a one-time probe on a private stream checks.
inline thread_local uint64_t topk_rows = 0;

inline bool topk_enabled() {
    static const bool enabled = [] {
        const auto* value = std::getenv("VESPERFORGE_FLASH_QSA_TOPK");
        return !value || std::string_view(value) != "0";
    }();
    return enabled && mx::default_device() == mx::Device::gpu;
}

inline Array portable_picks(const Array& score, int budget, mx::StreamOrDevice stream = {}) {
    const int blocks = score.shape(-1);
    auto picks = mx::argpartition(score, -budget, -1, stream);
    return mx::sort(mx::astype(mx::slice(picks, {0, blocks - budget}, {score.shape(0), blocks}, stream),
                               mx::int32, stream), -1, stream);
}

inline Array topk_picks(const Array& score, mx::StreamOrDevice stream = {}) {
    const int rows = score.shape(0);
    const int blocks = score.shape(1);
    auto picks = omlx_qsa::qsa_topk_indices(mx::reshape(score, {1, rows, blocks}, stream), 512, stream);
    return mx::sort(mx::astype(mx::reshape(picks, {rows, 512}, stream), mx::int32, stream), -1, stream);
}

inline bool topk_qualified() {
    static thread_local std::map<mx::Device, bool> qualified;
    const auto device = mx::default_device();
    auto [entry, fresh] = qualified.try_emplace(device, false);
    if (!fresh) {
        return entry->second;
    }
    try {
        // Few distinct values put many equal scores across the 512 boundary, at a
        // size below and above the single-threadgroup selector limit.
        const auto stream = mx::new_stream(device);
        bool same = true;
        for (const int blocks : {1031, threads * 32 + 4099}) {
            auto ids = mx::arange(blocks, mx::uint32, stream);
            auto buckets = mx::remainder(mx::multiply(ids, Array(7919u), stream), Array(13u), stream);
            auto score = mx::reshape(mx::astype(buckets, mx::float32, stream), {1, blocks}, stream);
            auto equal = mx::array_equal(topk_picks(score, stream), portable_picks(score, 512, stream),
                                         false, stream);
            auto flat = mx::zeros({1, blocks}, mx::float32, stream);
            auto equal_flat = mx::array_equal(topk_picks(flat, stream), portable_picks(flat, 512, stream),
                                              false, stream);
            mx::eval(equal, equal_flat);
            same &= equal.item<bool>() && equal_flat.item<bool>();
        }
        entry->second = same;
    } catch (const std::exception&) {
        entry->second = false;
    }
    return entry->second;
}

// Ascending int32 block ids [rows, 512] of the best blocks of FP32 `score` [rows, blocks].
inline std::optional<Array> top_blocks(const Array& score) {
    if (score.ndim() != 2 || score.dtype() != mx::float32 || score.shape(1) <= 512 ||
        !topk_enabled() || !topk_qualified()) {
        return std::nullopt;
    }
    topk_rows += score.shape(0);
    return topk_picks(score);
}

} // namespace vf::qsa_singleton
