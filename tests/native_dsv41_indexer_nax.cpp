// DeepSeek-V4.1 fused FP4 NAX Indexer parity suite. Every case compares the fused scorer against
// the stock dequantize, MLX matmul and reduce graph (VESPERFORGE_DSV41_INDEXER_NAX=0) at 0 ULP.
//
// Standalone build and run command (macOS Apple silicon with NAX, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     native/deepseek41.cpp tests/native_dsv41_indexer_nax.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_dsv41_indexer_nax
//   /tmp/native_dsv41_indexer_nax                 # parity
//   /tmp/native_dsv41_indexer_nax --bench         # stock and fused timing, CSV on stdout
//   /tmp/native_dsv41_indexer_nax --bench-cone    # compact cone and u32 shard key timing

#include "deepseek41.hpp"
#include "dsv41_indexer_cohort.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace vf;
using namespace vf::dsv41;

constexpr int kHeads = 32;
constexpr int kDim = 128;
constexpr int kGroup = 32;
constexpr int kBlock = 8;

void require_true(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "ASSERTION FAILED: %s\n", msg.c_str());
        throw std::runtime_error(msg);
    }
}

void use_stock(bool stock) {
    if (stock) {
        setenv("VESPERFORGE_DSV41_INDEXER_NAX", "0", 1);
    } else {
        unsetenv("VESPERFORGE_DSV41_INDEXER_NAX");
    }
}

Array synth_array(const mx::Shape& shape, mx::Dtype dtype, uint32_t seed, float scale) {
    size_t n = 1;
    for (auto d : shape) n *= static_cast<size_t>(d);
    std::vector<float> vals(n);
    uint32_t x = seed;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        vals[i] = static_cast<float>(static_cast<int32_t>(x)) * (1.0f / 2147483648.0f) * scale;
    }
    Array f32(vals.begin(), shape, mx::float32);
    return dtype == mx::float32 ? f32 : mx::astype(f32, dtype);
}

Array synth_mask(int rows, int words, uint32_t seed) {
    std::vector<uint32_t> bits(static_cast<size_t>(rows) * words);
    uint32_t x = seed;
    for (auto& w : bits) {
        x = x * 1664525u + 1013904223u;
        w = x ^ (x >> 7);
    }
    return Array(bits.begin(), {rows, words}, mx::uint32);
}

void require_same(const Array& got, const Array& want, const std::string& label) {
    require_true(got.shape() == want.shape(), label + ": shape mismatch");
    auto g = mx::contiguous(got);
    auto w = mx::contiguous(want);
    auto diff = mx::not_equal(g.dtype() == mx::float32 ? mx::view(g, mx::uint32) : g,
                              w.dtype() == mx::float32 ? mx::view(w, mx::uint32) : w);
    const int bad = mx::sum(mx::astype(diff, mx::int32)).item<int>();
    if (bad != 0) {
        auto first = mx::argmax(mx::reshape(diff, {-1})).item<uint32_t>();
        std::fprintf(stderr, "FAIL [%s]: %d mismatches, first flat index %u\n", label.c_str(), bad, first);
        throw std::runtime_error(label + " diverged");
    }
}

// The u64 sort key of a u32 token key whose shard starts at token `first_id`.
Array widen_token_keys(const Array& keys, int first_id) {
    const auto u64 = [](uint64_t v) { return Array(v, mx::uint64); };
    const auto k = mx::astype(keys, mx::uint64);
    const auto rank = mx::right_shift(k, u64(16));
    const auto positive = mx::equal(mx::bitwise_and(rank, u64(0x8000)), u64(0));
    const auto fill = mx::where(positive, u64(0xffffull << 32), u64(0));
    const auto id = mx::add(mx::bitwise_and(k, u64(0xffff)), u64(static_cast<uint64_t>(first_id)));
    return mx::bitwise_or(mx::bitwise_or(mx::left_shift(rank, u64(48)), fill), id);
}

struct Case {
    int q_len;
    int max_vis;
    int ratio;
    int start;
    bool masked;
    bool quantized_query;
};

std::string describe(const Case& c) {
    return "q_len=" + std::to_string(c.q_len) + " max_vis=" + std::to_string(c.max_vis) +
           " ratio=" + std::to_string(c.ratio) + " start=" + std::to_string(c.start) +
           " masked=" + std::to_string(c.masked) + " fp4_query=" + std::to_string(c.quantized_query);
}

void check_case(const Case& c, uint32_t seed) {
    auto iq = synth_array({c.q_len, kHeads, kDim}, mx::bfloat16, seed, 0.7f);
    if (c.quantized_query) iq = quant::fp4_ue8m0_bf16_gpu(iq, kGroup);
    auto iw = synth_array({c.q_len, kHeads}, mx::bfloat16, seed + 1, 0.7f);
    auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({c.max_vis, kDim}, mx::bfloat16, seed + 2, 0.7f), kGroup);
    const int blocks = (c.max_vis + kBlock - 1) / kBlock;
    const int words = c.masked ? (blocks + 31) / 32 : 1;
    auto mask = c.masked ? synth_mask(c.q_len, words, seed + 3) : mx::zeros({1, 1}, mx::uint32);
    mx::eval(iq, iw, packed, mask);
    const auto label = describe(c);

    use_stock(true);
    auto [want_s, want_k] = indexer_score_and_keys_gpu(iq, iw, packed, mask, c.start, c.ratio, kBlock, words,
                                                       c.masked, kGroup);
    mx::eval(want_s, want_k);
    use_stock(false);
    auto [got_s, got_k] = indexer_score_and_keys_gpu(iq, iw, packed, mask, c.start, c.ratio, kBlock, words,
                                                     c.masked, kGroup);
    require_same(got_s, want_s, label + " scores");
    require_same(got_k, want_k, label + " keys");

    // The key only scorer feeds the sharded selector.
    const int chunk = indexer_shard_width(c.q_len);
    auto flat = mx::reshape(iq, {c.q_len * kHeads, kDim});
    use_stock(true);
    auto stock_parts = indexer_score_bf16_shards<false>(flat, iw, packed, mask, c.q_len, kHeads, kDim, chunk,
                                                        c.start, c.ratio, kBlock, words, c.masked, kGroup, nullptr);
    auto stock_keys = mx::concatenate(stock_parts.keys, 1);
    mx::eval(stock_keys);
    use_stock(false);
    auto parts = indexer_score_bf16_shards<false>(flat, iw, packed, mask, c.q_len, kHeads, kDim, chunk,
                                                  c.start, c.ratio, kBlock, words, c.masked, kGroup, nullptr);
    require_true(parts.scores.empty() && parts.keys.size() == stock_parts.keys.size(),
                 label + ": key only scorer changed the shard layout");
    std::vector<Array> widened;
    for (size_t shard = 0; shard < parts.keys.size(); ++shard) {
        require_true(parts.keys[shard].dtype() == mx::uint32, label + ": key only scorer must emit u32 keys");
        widened.push_back(widen_token_keys(parts.keys[shard], static_cast<int>(shard) * chunk));
    }
    require_same(mx::concatenate(widened, 1), stock_keys, label + " key only keys");
    if (parts.keys.size() > 1) {
        const int topk = std::min(512, c.max_vis - 1);
        require_same(select_indexer_shards(parts.keys, topk), select_indexer_shards(stock_parts.keys, topk),
                     label + " u32 shard selection");
    }
}

void test_parity() {
    uint32_t seed = 4001u;
    int cases = 0;
    for (const int q_len : {1, 2, 3, 4, 16, 64, 1024}) {
        for (const int max_vis : {256, 1024, 4096, 16384}) {
            for (const int ratio : {1, 2, 4}) {
                // Full view for the last row, then a start that masks the newer half of the cache.
                for (const int start : {max_vis * ratio - q_len, (max_vis * ratio) / 2}) {
                    for (const bool masked : {false, true}) {
                        if (q_len == 1024 && (ratio == 2 || masked != (max_vis == 4096))) continue;
                        const bool fp4 = ((seed >> 1) & 1u) != 0u;
                        check_case({q_len, max_vis, ratio, std::max(start, 0), masked, fp4}, seed);
                        seed += 7u;
                        ++cases;
                    }
                }
            }
        }
    }
    // Shard tails of at most 64 keys switch MLX to its split K matmul.
    for (const int max_vis : {8192 + 1, 8192 + 40, 8192 + 64, 8192 + 65, 16384 + 33}) {
        for (const int q_len : {33, 64}) {
            check_case({q_len, max_vis, 2, max_vis * 2 - q_len, false, false}, seed);
            check_case({q_len, max_vis, 1, max_vis - q_len, true, true}, seed + 1);
            seed += 7u;
            cases += 2;
        }
    }
    std::printf("[indexer nax] %d cases, scores, keys and key only keys exact\n", cases);
}

// MLX adds the two FP32 halves of K for one row. This key cancels to 0 that way and to
// 2^-27 in a serial sum.
void test_split_order() {
    const int width = 517;
    auto major = mx::ones({width, 96}, mx::bfloat16);
    auto minor = mx::zeros({width, 32}, mx::bfloat16);
    auto k = mx::concatenate({major, minor}, 1);
    std::array<float, kDim> cancellation{};
    cancellation[0] = 1.0f;
    cancellation[64] = -1.0f;
    cancellation[96] = 0x1p-27f;
    k = mx::slice_update(k, mx::astype(Array(cancellation.data(), {1, kDim}), mx::bfloat16),
                         {width - 1, 0}, {width, kDim});
    auto packed = quant::pack_fp4_ue8m0_gpu(k, kGroup);
    setenv("VESPERFORGE_DSV41_INDEXER_BM64", "1", 1);
    for (const int rows : {1, 2, 3, 6, 64, 65}) {
        auto q = mx::ones({rows, kHeads, kDim}, mx::bfloat16);
        auto iw = mx::broadcast_to(mx::astype(mx::arange(kHeads) == 0, mx::bfloat16), {rows, kHeads});
        const int start = width - rows;
        auto mask = mx::zeros({1, 1}, mx::uint32);
        use_stock(true);
        auto [want_s, want_k] = indexer_score_and_keys_gpu(q, iw, packed, mask, start, 1, 1, 1, false, kGroup);
        mx::eval(want_s, want_k);
        use_stock(false);
        auto [got_s, got_k] = indexer_score_and_keys_gpu(q, iw, packed, mask, start, 1, 1, 1, false, kGroup);
        require_same(got_s, want_s, "cancellation scores rows=" + std::to_string(rows));
        require_same(got_k, want_k, "cancellation keys rows=" + std::to_string(rows));
        if (rows == indexer_nax_prefill_rows) {
            constexpr int tail = 17;
            const auto split_keys = indexer_score_nax_gpu<true>(
                q, iw, packed, mask, width - tail, tail, start, 1, kBlock, 1, false, kGroup, true, false).back();
            const auto want_ranks = mx::astype(mx::right_shift(split_keys, Array(48, mx::uint64)), mx::uint16);
            const auto ranks = [&](bool split) {
                return indexer_score_nax_gpu<false, false, true>(
                    q, iw, packed, mask, width - tail, tail, start, 1, kBlock, 1, false, kGroup, split, false).back();
            };
            const auto got_ranks = ranks(true);
            require_same(got_ranks, want_ranks, "non-source split-K tail ranks");
            require_true(mx::any(mx::not_equal(got_ranks, ranks(false))).item<bool>(),
                         "cancellation must distinguish serial and split K ranks");
        }
    }
    unsetenv("VESPERFORGE_DSV41_INDEXER_BM64");
    std::puts("[indexer nax] split and serial K order on cancelling keys exact");
}

IndexerBlockSelection full_block_selection(const Array& iq, const Array& iw, const Array& packed,
                                            int start, int ratio, const Config& cfg) {
    const auto mask = mx::zeros({1, 1}, mx::uint32);
    const int rows = iq.shape(0);
    auto [scores, keys] = indexer_score_and_keys_gpu(iq, iw, packed, mask, start, ratio, kBlock, 1, false, kGroup);
    auto [block_scores, block_keys] = block_scores_and_keys_gpu(scores, start, ratio, kBlock);
    const int blocks = block_keys.shape(1);
    const int topk = std::min(cfg.candidate_topk_blocks, blocks);
    auto selected = topk < blocks
        ? mx::astype(mx::slice(mx::argpartition(block_keys, topk, -1), {0, 0}, {rows, topk}), mx::int32)
        : mx::broadcast_to(mx::expand_dims(mx::arange(0, blocks, mx::int32), 0), {rows, blocks});
    return {select_topk_gpu(scores, keys, cfg.index_topk),
            pack_candidate_bitmask_gpu(selected, block_scores, blocks), mx::sort(selected, -1)};
}

void test_fused_candidate_block_selection() {
    auto cfg = Config::production_40();
    cfg.candidate_topk_blocks = 13;
    cfg.index_topk = 187;
    // A short final shard covers partial blocks and uses MLX split K.
    // The long case also crosses the Metal input-buffer limit for one merge.
    for (const auto& [rows, shards] : std::array<std::pair<int, int>, 4>{{{16, 1}, {64, 1}, {65, 1}, {3, 17}}}) {
        const int visible = indexer_shard_width(rows) * shards + 33;
        for (bool special : {false, true}) {
            const auto iq = special ? mx::ones({rows, kHeads, kDim}, mx::bfloat16)
                                    : synth_array({rows, kHeads, kDim}, mx::bfloat16, 251u, 1.0f);
            const auto raw = special ? mx::ones({visible, kDim}, mx::bfloat16)
                                     : synth_array({visible, kDim}, mx::bfloat16, 252u, 1.0f);
            const auto packed = quant::pack_fp4_ue8m0_gpu(raw, kGroup);
            auto iw = synth_array({rows, kHeads}, mx::bfloat16, 253u, 1.0f);
            if (special) {
                const float inf = std::numeric_limits<float>::infinity();
                const float nan = std::numeric_limits<float>::quiet_NaN();
                const std::array<float, 4> weights{1.0f, inf, -inf, nan};
                auto first_head = mx::reshape(mx::tile(Array(weights.data(), {4}, mx::float32), {(rows + 3) / 4}),
                                              {((rows + 3) / 4) * 4, 1});
                iw = mx::pad(mx::astype(mx::slice(first_head, {0, 0}, {rows, 1}), mx::bfloat16),
                             {1}, {0}, {kHeads - 1});
            }
            const int start = visible * 2 - rows;
            const auto full = full_block_selection(iq, iw, packed, start, 2, cfg);
            const auto fused = select_indexer_blocks(iq, iw, packed, mx::zeros({1, 1}, mx::uint32), start, 2, cfg, true);
            require_true(fused.blocks.has_value(), "fused selection must materialize compact block IDs");
            require_same(fused.topk, full.topk, "fused candidate token IDs");
            require_same(fused.mask, full.mask, "fused candidate bit mask");
            require_same(*fused.blocks, *full.blocks, "fused sorted candidate block IDs");
        }
    }
    std::puts("[indexer nax] fused candidate blocks match on ties, infinities, NaNs and partial blocks");
}

// Sorted unique candidate blocks per row, spread over the visible blocks.
Array synth_cone_blocks(int rows, int num_blocks, int count, uint32_t seed) {
    std::vector<int32_t> ids;
    uint32_t x = seed;
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < count; ++j) {
            const int lo = static_cast<int>(static_cast<int64_t>(j) * num_blocks / count);
            const int hi = static_cast<int>(static_cast<int64_t>(j + 1) * num_blocks / count);
            x = x * 1664525u + 1013904223u;
            ids.push_back(lo + static_cast<int>((x >> 8) % static_cast<uint32_t>(hi - lo)));
        }
    }
    return Array(ids.begin(), {rows, count}, mx::int32);
}

Array select_cone(bool stock, const Array& iq, const Array& iw, const Array& packed, const Array& blocks,
                  const Array& mask, int start, int ratio, int topk) {
    use_stock(stock);
    auto out = select_cone_index_gpu(iq, iw, packed, blocks, mask, start, ratio, kGroup, topk);
    mx::eval(out);
    use_stock(false);
    return out;
}

// The fused cone scorer and its histogram selection match the gathered stock graph, including
// masked and future blocks, tied scores, infinite and NaN weights and cancelling keys.
void test_cone_parity() {
    constexpr int count = 2048;
    int cases = 0;
    uint32_t seed = 7001u;
    for (const int visible : {16392, 65539}) {
        const int num_blocks = (visible + kBlock - 1) / kBlock;
        const int words = (num_blocks + 31) / 32;
        auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({visible, kDim}, mx::bfloat16, seed, 0.7f), kGroup);
        for (const int q_len : {1, 2, 3, 4, 16, 17}) {
            for (const int ratio : {1, 4}) {
                for (const int variant : {0, 1, 2}) {
                    // The newest rows see the whole cache. Older rows lose the newest blocks.
                    const int start = visible * ratio - q_len - (variant == 1 ? 40 * ratio : 0);
                    auto blocks = synth_cone_blocks(q_len, num_blocks, count, seed + 1);
                    auto mask = synth_mask(q_len, words, seed + 2);
                    auto iq = variant == 1 ? mx::zeros({q_len, kHeads, kDim}, mx::bfloat16)
                                           : synth_array({q_len, kHeads, kDim}, mx::bfloat16, seed + 3, 0.7f);
                    auto iw = synth_array({q_len, kHeads}, mx::bfloat16, seed + 4, 0.7f);
                    if (variant == 2) {
                        const float inf = std::numeric_limits<float>::infinity();
                        const float nan = std::numeric_limits<float>::quiet_NaN();
                        const std::array<float, 4> weights{1.0f, inf, -inf, nan};
                        auto first = mx::reshape(mx::tile(Array(weights.data(), {4}, mx::float32), {(q_len + 3) / 4}),
                                                 {((q_len + 3) / 4) * 4, 1});
                        iw = mx::concatenate({mx::astype(mx::slice(first, {0, 0}, {q_len, 1}), mx::bfloat16),
                                              mx::slice(iw, {0, 1}, {q_len, kHeads})}, 1);
                    }
                    mx::eval(blocks, mask, iq, iw);
                    for (const int topk : {512, 2048}) {
                        const auto label = "cone q_len=" + std::to_string(q_len) + " visible=" +
                                           std::to_string(visible) + " ratio=" + std::to_string(ratio) +
                                           " variant=" + std::to_string(variant) + " topk=" + std::to_string(topk);
                        require_same(select_cone(false, iq, iw, packed, blocks, mask, start, ratio, topk),
                                     select_cone(true, iq, iw, packed, blocks, mask, start, ratio, topk), label);
                        ++cases;
                    }
                    seed += 11u;
                }
            }
        }
    }

    // One row splits K and drops the cancelling key below the competitors. More rows keep it.
    constexpr int visible = 32768;
    constexpr int topk = 512;
    constexpr int cancel_block = 100;
    constexpr int first_competitor = 200;
    std::vector<float> cancel(kDim, 0.0f), competitor(kDim, 0.0f);
    cancel[0] = 1.0f;
    cancel[64] = -1.0f;
    cancel[96] = 0x1p-27f;
    competitor[96] = 0x1p-28f;
    std::vector<float> raw(static_cast<size_t>(visible) * kDim, 0.0f);
    std::copy(cancel.begin(), cancel.end(), raw.begin() + static_cast<size_t>(cancel_block) * kBlock * kDim);
    for (int i = 0; i < topk; ++i) {
        const int token = (first_competitor + 2 * (i / kBlock)) * kBlock + i % kBlock;
        std::copy(competitor.begin(), competitor.end(), raw.begin() + static_cast<size_t>(token) * kDim);
    }
    auto packed = quant::pack_fp4_ue8m0_gpu(mx::astype(Array(raw.begin(), {visible, kDim}, mx::float32),
                                                       mx::bfloat16), kGroup);
    const int words = visible / kBlock / 32;
    for (const int q_len : {1, 3}) {
        std::vector<int32_t> ids;
        for (int r = 0; r < q_len; ++r) {
            for (int j = 0; j < count; ++j) ids.push_back(2 * j);
        }
        auto blocks = Array(ids.begin(), {q_len, count}, mx::int32);
        auto mask = mx::full({q_len, words}, 0x55555555u, mx::uint32);
        auto iq = mx::ones({q_len, kHeads, kDim}, mx::bfloat16);
        auto iw = mx::broadcast_to(mx::astype(mx::arange(kHeads) == 0, mx::bfloat16), {q_len, kHeads});
        const int start = visible - q_len;
        auto got = select_cone(false, iq, iw, packed, blocks, mask, start, 1, topk);
        require_same(got, select_cone(true, iq, iw, packed, blocks, mask, start, 1, topk),
                     "cone cancellation q_len=" + std::to_string(q_len));
        const auto row = mx::slice(got, {0, 0}, {1, topk});
        const bool kept = mx::any(mx::equal(row, Array(cancel_block * kBlock))).item<bool>();
        require_true(kept == (q_len > 1), "cone cancellation must follow the split or serial K order");
        cases += 1;
    }
    std::printf("[indexer nax] %d compact cone cases, selected token IDs exact\n", cases);
}

// The verify rows of a decode step take one fused launch that keeps each row's one-row order.
void test_shared_rows() {
    for (const int width : {517, 16385, 100013}) {
        auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({width, kDim}, mx::bfloat16, 991u, 0.7f), kGroup);
        for (const int ratio : {1, 4}) {
            for (int rows = 2; rows <= 6; ++rows) {
                const int start = width * ratio - rows;
                auto q = synth_array({rows, kHeads, kDim}, mx::bfloat16, 993u + rows, 0.7f);
                auto iw = synth_array({rows, kHeads}, mx::bfloat16, 994u + rows, 0.7f);
                auto [scores, keys] = indexer_shared_nax_scores_gpu(q, iw, packed, start, ratio, kGroup);
                use_stock(true);
                for (int r = 0; r < rows; ++r) {
                    const int vis = (start + r + 1) / ratio;
                    if (vis < 256) continue;
                    auto [want_s, want_k] = indexer_score_and_keys_gpu(
                        mx::slice(q, {r, 0, 0}, {r + 1, kHeads, kDim}), mx::slice(iw, {r, 0}, {r + 1, kHeads}),
                        mx::slice(packed, {0, 0}, {vis, packed.shape(1)}), mx::zeros({1, 1}, mx::uint32),
                        start + r, ratio, 1, 1, false, kGroup);
                    const auto label = "shared rows=" + std::to_string(rows) + " row=" + std::to_string(r) +
                                       " width=" + std::to_string(width);
                    require_same(mx::slice(scores, {r, 0}, {r + 1, vis}), want_s, label + " scores");
                    require_same(mx::slice(keys, {r, 0}, {r + 1, vis}), want_k, label + " keys");
                }
                use_stock(false);
            }
        }
    }
    std::puts("[indexer nax] shared verify rows match one-row MLX scores exact");
}

// Times the production loop of one Indexer layer: query tiles of 64 rows (16 past 64K keys),
// with the stock graph dequantizing the cache once per layer.
double run_layer(bool stock, const Array& iq, const Array& iw, const Array& packed, int start) {
    use_stock(stock);
    const int q_len = iq.shape(0);
    const int max_vis = packed.shape(0);
    const int q_tile = std::min(q_len, max_vis > indexer_long_visible ? indexer_long_query_tile : 64);
    const auto mask = mx::zeros({1, 1}, mx::uint32);
    mx::synchronize();
    const auto t0 = std::chrono::steady_clock::now();
    std::optional<Array> pre;
    if (stock && max_vis <= 262144) pre = dequant_index_k_bf16_gpu(packed, kDim, kGroup);
    std::vector<Array> outs;
    for (int q0 = 0; q0 < q_len; q0 += q_tile) {
        const int qn = std::min(q_tile, q_len - q0);
        auto [s, k] = indexer_score_and_keys_gpu(
            mx::slice(iq, {q0, 0, 0}, {q0 + qn, kHeads, kDim}), mx::slice(iw, {q0, 0}, {q0 + qn, kHeads}),
            packed, mask, start + q0, 1, kBlock, 1, false, kGroup, pre ? &*pre : nullptr);
        outs.push_back(std::move(s));
        outs.push_back(std::move(k));
        if (outs.size() >= 16) {
            mx::eval(outs);
            outs.clear();
        }
    }
    mx::eval(outs);
    mx::synchronize();
    const auto t1 = std::chrono::steady_clock::now();
    use_stock(false);
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void bench_prefill_indexer_cell(std::string_view change, int rows, int visible) {
    const bool blocks = change == "block-max";
    require_true(blocks || change == "bm64", "expected block-max or bm64");
    const auto iq = synth_array({rows, kHeads, kDim}, mx::bfloat16, 561u, 0.7f);
    const auto iw = synth_array({rows, kHeads}, mx::bfloat16, 562u, 0.7f);
    const auto packed = quant::pack_fp4_ue8m0_gpu(
        synth_array({visible, kDim}, mx::bfloat16, 563u, 0.7f), kGroup);
    const auto mask = mx::zeros({1, 1}, mx::uint32);
    const auto cfg = Config::production_40();
    const int ratio = blocks ? 1 : 2;
    const bool long_vis = visible > indexer_long_visible;
    const int q_tile = blocks && long_vis ? indexer_long_query_tile : 64;
    const int shard_width = long_vis ? indexer_shard_width(indexer_long_query_tile) : 0;
    const int start = visible * ratio - rows;
    mx::eval(iq, iw, packed, mask);

    const auto run = [&](bool candidate) {
        mx::synchronize();
        const auto begin = std::chrono::steady_clock::now();
        std::vector<Array> roots;
        const int tile = !blocks && long_vis && !candidate ? indexer_long_query_tile : q_tile;
        for (int off = 0; off < rows; off += tile) {
            const int end = std::min(off + tile, rows);
            const auto q = mx::slice(iq, {off, 0, 0}, {end, kHeads, kDim});
            const auto w = mx::slice(iw, {off, 0}, {end, kHeads});
            if (blocks) {
                auto out = candidate
                    ? select_indexer_blocks(q, w, packed, mask, start + off, ratio, cfg, true)
                    : full_block_selection(q, w, packed, start + off, ratio, cfg);
                roots.push_back(std::move(out.topk));
                roots.push_back(std::move(out.mask));
                roots.push_back(std::move(*out.blocks));
            } else {
                auto [scores, keys] = indexer_score_and_keys_gpu(
                    q, w, packed, mask, start + off, ratio, kBlock, 1, false, kGroup, nullptr, shard_width);
                roots.push_back(std::move(scores));
                roots.push_back(std::move(keys));
            }
            if (roots.size() >= 16 || end == rows) {
                mx::eval(roots);
                roots.clear();
            }
        }
        mx::synchronize();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    };

    const auto measure = [&](bool test) {
        setenv("VESPERFORGE_DSV41_INDEXER_BM64", !blocks && test ? "1" : "0", 1);
        return run(test);
    };
    // Compare every query tile in this cell before timing.
    for (int off = 0; off < rows; off += q_tile) {
        const int end = std::min(off + q_tile, rows);
        const auto q = mx::slice(iq, {off, 0, 0}, {end, kHeads, kDim});
        const auto w = mx::slice(iw, {off, 0}, {end, kHeads});
        setenv("VESPERFORGE_DSV41_INDEXER_BM64", "0", 1);
        if (blocks) {
            const auto a = full_block_selection(q, w, packed, start + off, ratio, cfg);
            const auto b = select_indexer_blocks(q, w, packed, mask, start + off, ratio, cfg, true);
            require_same(a.topk, b.topk, "cell token IDs");
            require_same(a.mask, b.mask, "cell block mask");
            require_same(*a.blocks, *b.blocks, "cell block IDs");
        } else {
            std::vector<Array> scores, keys;
            const int narrow_tile = long_vis ? indexer_long_query_tile : q_tile;
            for (int first = off; first < end; first += narrow_tile) {
                const int last = std::min(first + narrow_tile, end);
                auto [sc, key] = indexer_score_and_keys_gpu(
                    mx::slice(iq, {first, 0, 0}, {last, kHeads, kDim}),
                    mx::slice(iw, {first, 0}, {last, kHeads}), packed, mask,
                    start + first, ratio, kBlock, 1, false, kGroup);
                scores.push_back(std::move(sc));
                keys.push_back(std::move(key));
            }
            setenv("VESPERFORGE_DSV41_INDEXER_BM64", "1", 1);
            const auto b = indexer_score_and_keys_gpu(
                q, w, packed, mask, start + off, ratio, kBlock, 1, false, kGroup, nullptr, shard_width);
            require_same(mx::concatenate(scores, 0), b.first, "cell scores");
            require_same(mx::concatenate(keys, 0), b.second, "cell keys");
        }
    }
    std::printf("0 ULP %.*s N=%d S=%d\n", int(change.size()), change.data(), rows, visible);
    std::puts("change,N,S,pair,order,baseline_ms,candidate_ms");
    std::fflush(stdout);
    measure(false);
    measure(true);
    for (int pair = 0; pair < 4; ++pair) {
        const bool ab = pair % 2 == 0;
        const auto first = measure(!ab);
        const auto second = measure(ab);
        std::printf("%.*s,%d,%d,%d,%s,%.6f,%.6f\n", int(change.size()), change.data(), rows, visible, pair,
                    ab ? "AB" : "BA", ab ? first : second, ab ? second : first);
        std::fflush(stdout);
    }
    unsetenv("VESPERFORGE_DSV41_INDEXER_BM64");
}

// Interleaved stock and fused timing with the peak memory of each run, in CSV on stdout.
template <class Run>
void bench_pairs(const std::string& cell, int pairs, Run run) {
    const auto once = [&](bool candidate) {
        mx::synchronize();
        mx::clear_cache();
        mx::reset_peak_memory();
        const auto t0 = std::chrono::steady_clock::now();
        run(candidate);
        mx::synchronize();
        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return std::pair{ms, mx::get_peak_memory() / 1048576.0};
    };
    once(false);
    once(true);
    std::vector<double> base, cand;
    for (int p = 0; p < pairs; ++p) {
        const bool ab = p % 2 == 0;
        const auto first = once(!ab);
        const auto second = once(ab);
        const auto& b = ab ? first : second;
        const auto& c = ab ? second : first;
        base.push_back(b.first);
        cand.push_back(c.first);
        std::printf("%s,%d,%s,%.4f,%.4f,%.1f,%.1f\n", cell.c_str(), p, ab ? "AB" : "BA", b.first, c.first,
                    b.second, c.second);
        std::fflush(stdout);
    }
    std::sort(base.begin(), base.end());
    std::sort(cand.begin(), cand.end());
    const double mb = base[pairs / 2], mc = cand[pairs / 2];
    std::printf("%s,median,,%.4f,%.4f,speedup=%.3fx\n", cell.c_str(), mb, mc, mb / mc);
    std::fflush(stdout);
}

// Run the original selector at its query and key shard boundaries. The
// boundaries matter when the last shard or query tile changes the K order.
IndexerBlockSelection legacy_prefill_selection(const Array& q, const Array& w, const Array& packed,
                                                const Array& mask, int start, int ratio, const Config& cfg,
                                                bool source, bool masked, bool keep_blocks) {
    const int rows = q.shape(0);
    const int visible = packed.shape(0);
    const int full_tile = visible > indexer_long_visible ? indexer_long_query_tile : 64;
    std::vector<Array> ids, masks, blocks;
    for (int q0 = 0; q0 < rows;) {
        const bool wide = rows - q0 >= 64;
        const int qn = wide ? 64 : std::min(full_tile, rows - q0);
        const int shard = wide ? indexer_shard_width(full_tile) : 0;
        const auto iq = mx::slice(q, {q0, 0, 0}, {q0 + qn, kHeads, kDim});
        const auto iw = mx::slice(w, {q0, 0}, {q0 + qn, kHeads});
        auto cm = masked ? mx::slice(mask, {q0, 0}, {q0 + qn, mask.shape(1)}) : mask;
        if (source) {
            const int block_count = (visible + kBlock - 1) / kBlock;
            const bool fused = cfg.candidate_topk_blocks < block_count && cfg.index_topk < visible &&
                visible > (shard ? shard : indexer_shard_width(qn));
            auto selected = fused
                ? select_indexer_blocks(iq, iw, packed, cm, start + q0, ratio, cfg, keep_blocks, shard)
                : full_block_selection(iq, iw, packed, start + q0, ratio, cfg);
            ids.push_back(std::move(selected.topk));
            masks.push_back(std::move(selected.mask));
            if (keep_blocks) blocks.push_back(std::move(*selected.blocks));
        } else {
            ids.push_back(select_indexer_tile(iq, iw, packed, cm, start + q0, ratio, cfg, masked, nullptr,
                                             true, shard));
        }
        q0 += qn;
    }
    return {mx::concatenate(ids, 0),
            source ? mx::concatenate(masks, 0) : mask,
            keep_blocks ? std::optional<Array>{mx::concatenate(blocks, 0)} : std::nullopt};
}

struct PrefillIndexerCase {
    int rows;
    int visible;
    bool source;
    bool masked;
    bool poison;
};

struct PrefillIndexerFixture {
    Config cfg;
    Session session;
    int layer;
    int start;
    int ratio;
    Array q;
    Array w;
    Array mask;
    bool source;
    bool masked;
    bool keep_blocks;

    static int layer_for(const PrefillIndexerCase& test, const Config& cfg) {
        return test.source ? cfg.candidate_source_layer : test.masked ? 24 : 2;
    }

    static Config config(const PrefillIndexerCase& test) {
        auto cfg = Config::production_40();
        cfg.index_topk = 2048;
        if (test.visible <= 8192 + 64) cfg.candidate_topk_blocks = 97;
        cfg.max_position_embeddings = std::max(cfg.max_position_embeddings,
                                               test.visible * cfg.compress_ratio(layer_for(test, cfg)));
        return cfg;
    }

    explicit PrefillIndexerFixture(const PrefillIndexerCase& test)
        : cfg(config(test)), session(cfg), layer(layer_for(test, cfg)),
          start(test.visible * cfg.compress_ratio(layer) - test.rows), ratio(cfg.compress_ratio(layer)),
          q(test.poison ? mx::ones({test.rows, kHeads, kDim}, mx::bfloat16)
                        : synth_array({test.rows, kHeads, kDim}, mx::bfloat16, 4341u, 0.7f)),
          w(synth_array({test.rows, kHeads}, mx::bfloat16, 4342u, 0.7f)),
          mask(test.masked ? synth_mask(test.rows, (test.visible + 255) / 256, 4343u)
                           : mx::zeros({1, 1}, mx::uint32)),
          source(test.source), masked(test.masked),
          keep_blocks(source && test.visible >= indexer_long_visible && use_compact_cone(cfg, test.visible)) {
        auto raw = test.poison ? mx::ones({test.visible, kDim}, mx::bfloat16)
                               : synth_array({test.visible, kDim}, mx::bfloat16, 4344u, 0.7f);
        auto packed = quant::pack_fp4_ue8m0_gpu(raw, kGroup);
        if (test.poison) {
            const float inf = std::numeric_limits<float>::infinity();
            const float nan = std::numeric_limits<float>::quiet_NaN();
            const std::array<float, 8> values{1.0f, inf, -inf, nan, -nan, -1.0f, 0.0f, -0.0f};
            auto first = mx::reshape(mx::tile(Array(values.data(), {8}, mx::float32), {(test.rows + 7) / 8}),
                                     {((test.rows + 7) / 8) * 8, 1});
            w = mx::pad(mx::astype(mx::slice(first, {0, 0}, {test.rows, 1}), mx::bfloat16),
                        {1}, {0}, {kHeads - 1});
            const int stride = packed.shape(1);
            packed = mx::slice_update(packed, mx::full({1, stride}, 255, mx::uint8),
                                      {test.visible - 1, 0}, {test.visible, stride});
        }
        pool().append_gpu(mx::zeros({test.visible, cfg.packed_global_kv_bytes_per_row()}, mx::uint8), packed);
        mx::eval(q, w, mask, pool().index_view(test.visible));
    }

    PagedGlobalPool& pool() { return session.global_pools[static_cast<size_t>(cfg.kv_source_index(layer))]; }

    IndexerBlockSelection select(bool candidate) {
        if (!candidate) {
            return legacy_prefill_selection(q, w, pool().index_view((start + q.shape(0)) / ratio), mask,
                                            start, ratio, cfg, source, masked, keep_blocks);
        }
        LaneSharedAttn shared;
        if (masked) shared.cand_mask = mask;
        auto [global, top, has_global] = attention_select_globals(&q, &w, start, q.shape(0), layer,
                                                                  session, shared, true);
        require_true(has_global, "rank prefill must have global selection");
        return {std::move(top), source ? std::move(*shared.cand_mask) : mask, std::move(shared.cand_blocks)};
    }
};

void check_prefill_rank_selection(PrefillIndexerFixture& fixture, const std::string& label) {
    const auto expected = fixture.select(false);
    const auto selected = fixture.select(true);
    require_same(selected.topk, expected.topk, label + " token slots");
    require_same(selected.mask, expected.mask, label + " block mask");
    require_true(selected.blocks.has_value() == expected.blocks.has_value(), label + " compact blocks presence");
    if (selected.blocks) require_same(*selected.blocks, *expected.blocks, label + " compact block IDs");
}

void test_prefill_rank_selection() {
    for (const auto& test : std::array<PrefillIndexerCase, 7>{{
        {513, 2048, true, false, true},
        {577, 2039, false, true, true},
        {577, 4097, false, true, false},
        {514, 8192 + 33, true, false, true},
        {513, 65536 + 17, true, false, false},
        {579, 65536 + 33, false, false, false},
        {579, 65536 + 65, false, false, false},
    }}) {
        PrefillIndexerFixture fixture(test);
        check_prefill_rank_selection(fixture, "rank prefill rows=" + std::to_string(test.rows) +
                                     " visible=" + std::to_string(test.visible));
    }
    std::puts("[indexer nax] rank prefill matches legacy token slots, block masks and compact IDs, including masked histogram and split-K tails");
}

void bench_prefill_ranks(int rows, int visible) {
    for (bool source : {false, true}) {
        PrefillIndexerFixture fixture({rows, visible, source, false, false});
        const std::string cell = (source ? "source_" : "tokens_") + std::to_string(rows) +
                                 "_" + std::to_string(visible);
        check_prefill_rank_selection(fixture, cell);
        bench_pairs(cell, 4, [&](bool candidate) {
            auto selected = fixture.select(candidate);
            if (selected.blocks) mx::eval(selected.topk, selected.mask, *selected.blocks);
            else mx::eval(selected.topk, selected.mask);
        });
    }
}

// The compact cone of one consumer layer: the stock gathered graph in the row tiles of the
// previous selector against the fused scorer in whole query tiles. Then the u64 and u32 token
// keys of the sharded long prefill selector.
void bench_cone() {
    constexpr int pairs = 6;
    constexpr int visible = 262144;
    const auto cfg = Config::production_40();
    const int num_blocks = visible / kBlock;
    const int words = num_blocks / 32;
    auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({visible, kDim}, mx::bfloat16, 91u, 0.7f), kGroup);
    mx::eval(packed);
    std::puts("cell,pair,order,baseline_ms,candidate_ms,baseline_peak_mib,candidate_peak_mib");
    for (const int q_len : {1, 16, 128, 1024}) {
        auto iq = quant::fp4_ue8m0_bf16_gpu(synth_array({q_len, kHeads, kDim}, mx::bfloat16, 92u, 0.7f), kGroup);
        auto iw = synth_array({q_len, kHeads}, mx::bfloat16, 93u, 0.7f);
        auto blocks = synth_cone_blocks(q_len, num_blocks, cfg.candidate_topk_blocks, 94u);
        auto mask = synth_mask(q_len, words, 95u);
        mx::eval(iq, iw, blocks, mask);
        const int start = visible - q_len;
        const auto run = [&](bool fused, std::vector<Array>* outs) {
            const int tile = std::min(q_len, indexer_long_query_tile);
            const int sub = fused ? tile : q_len >= 768 ? 16 : std::min(tile, 4);
            use_stock(!fused);
            std::vector<Array> roots, all;
            for (int q0 = 0; q0 < q_len; q0 += sub) {
                const int end = std::min(q0 + sub, q_len);
                roots.push_back(select_cone_index_gpu(
                    mx::slice(iq, {q0, 0, 0}, {end, kHeads, kDim}), mx::slice(iw, {q0, 0}, {end, kHeads}), packed,
                    mx::slice(blocks, {q0, 0}, {end, blocks.shape(1)}), mx::slice(mask, {q0, 0}, {end, words}),
                    start + q0, 1, kGroup, cfg.index_topk));
                if (roots.size() >= 16 || end == q_len) {
                    mx::eval(roots);
                    if (outs) all.insert(all.end(), roots.begin(), roots.end());
                    roots.clear();
                }
            }
            use_stock(false);
            if (outs) *outs = std::move(all);
        };
        std::vector<Array> want, got;
        run(false, &want);
        run(true, &got);
        require_same(mx::concatenate(got, 0), mx::concatenate(want, 0), "bench cone q_len=" + std::to_string(q_len));
        bench_pairs("cone_q" + std::to_string(q_len) + "_vis" + std::to_string(visible), pairs,
                    [&](bool fused) { run(fused, nullptr); });
    }
    for (const int vis : {262144, 524288}) {
        constexpr int rows = 16;
        auto big = quant::pack_fp4_ue8m0_gpu(synth_array({vis, kDim}, mx::bfloat16, 96u, 0.7f), kGroup);
        auto iq = quant::fp4_ue8m0_bf16_gpu(synth_array({rows, kHeads, kDim}, mx::bfloat16, 97u, 0.7f), kGroup);
        auto iw = synth_array({rows, kHeads}, mx::bfloat16, 98u, 0.7f);
        const int vis_words = (vis / kBlock + 31) / 32;
        auto mask = synth_mask(rows, vis_words, 99u);
        mx::eval(big, iq, iw, mask);
        const int start = vis - rows;
        const int chunk = indexer_shard_width(rows);
        const auto select = [&](bool key_u32) {
            std::vector<Array> keys;
            for (int k0 = 0; k0 < vis; k0 += chunk) {
                const int kn = std::min(chunk, vis - k0);
                keys.push_back(indexer_score_nax_gpu<false>(iq, iw, big, mask, k0, kn, start, 1, kBlock, vis_words,
                                                            true, kGroup, indexer_nax_split_k(rows, kn), key_u32)[0]);
            }
            auto out = select_indexer_shards(keys, cfg.index_topk);
            mx::eval(out);
            return out;
        };
        require_same(select(true), select(false), "bench shards vis=" + std::to_string(vis));
        bench_pairs("shards_q16_vis" + std::to_string(vis), pairs, [&](bool key_u32) { select(key_u32); });
    }
}

void bench() {
    constexpr int pairs = 7;
    std::vector<std::pair<int, int>> cells;
    for (const int q_len : {64, 256, 1024, 4096}) {
        for (const int max_vis : {4096, 16384, 65536}) cells.emplace_back(q_len, max_vis);
    }
    for (const int q_len : {1, 4, 16}) cells.emplace_back(q_len, 65536);
    std::puts("q_len,max_vis,pair,order,stock_ms,nax_ms,stock_peak_mib,nax_peak_mib");
    for (const auto& [q_len, max_vis] : cells) {
        auto iq = quant::fp4_ue8m0_bf16_gpu(synth_array({q_len, kHeads, kDim}, mx::bfloat16, 77u, 0.7f), kGroup);
        auto iw = synth_array({q_len, kHeads}, mx::bfloat16, 78u, 0.7f);
        auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({max_vis, kDim}, mx::bfloat16, 79u, 0.7f), kGroup);
        mx::eval(iq, iw, packed);
        // Causal prefill whose last row sees the whole cache.
        const int start = max_vis - q_len;
        run_layer(true, iq, iw, packed, start);
        run_layer(false, iq, iw, packed, start);
        for (int p = 0; p < pairs; ++p) {
            double t_stock = 0, t_nax = 0;
            size_t peak_stock = 0, peak_nax = 0;
            const auto stock_run = [&] {
                mx::clear_cache();
                mx::reset_peak_memory();
                t_stock = run_layer(true, iq, iw, packed, start);
                peak_stock = mx::get_peak_memory();
            };
            const auto nax_run = [&] {
                mx::clear_cache();
                mx::reset_peak_memory();
                t_nax = run_layer(false, iq, iw, packed, start);
                peak_nax = mx::get_peak_memory();
            };
            if (p % 2 == 0) {
                stock_run();
                nax_run();
            } else {
                nax_run();
                stock_run();
            }
            std::printf("%d,%d,%d,%s,%.4f,%.4f,%.1f,%.1f\n", q_len, max_vis, p, p % 2 == 0 ? "AB" : "BA",
                        t_stock, t_nax, peak_stock / 1048576.0, peak_nax / 1048576.0);
            std::fflush(stdout);
        }
    }
}

void test_query_rope_fp4_parity() {
    const Config cfg = Config::production_40();
    const Array inv_freqs = rope::inv_freqs_gpu(cfg, true);
    uint32_t seed = 8101u;
    for (const int width : {1, 4, 16, 32}) {
        auto iq = synth_array({width, kHeads, kDim}, mx::bfloat16, seed, 0.9f);
        std::vector<int32_t> pos_vals(static_cast<size_t>(width));
        for (int i = 0; i < width; ++i) {
            pos_vals[static_cast<size_t>(i)] = 257 + i * 313;
        }
        Array positions(pos_vals.data(), {width}, mx::int32);
        mx::eval(iq, positions, inv_freqs);

        Array want = quant::fp4_ue8m0_bf16_gpu(
            rope::apply_partial_traditional_gpu(iq, inv_freqs, positions, cfg.rope_head_dim, false), kGroup);
        Array got = indexer_query_rope_fp4_gpu(iq, inv_freqs, positions, cfg.rope_head_dim, kGroup);
        mx::eval(want, got);
        require_same(mx::view(mx::contiguous(got), mx::uint16),
                     mx::view(mx::contiguous(want), mx::uint16),
                     "indexer_query_rope_fp4 uint16 bits W=" + std::to_string(width));
        seed += 11u;
    }
    std::puts("[indexer cohort] fused query RoPE-FP4 matches stock at 0 ULP (uint16 exact)");
}

uint64_t score_to_sort_key_cpu(float score, uint32_t idx) {
    if (score == 0.0f) score = 0.0f;
    uint32_t bits = 0;
    std::memcpy(&bits, &score, sizeof(bits));
    const uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<uint64_t>(~ord) << 32) | static_cast<uint64_t>(idx);
}

void test_cohort_nan_inf_and_store_scores() {
    // 1. Two-row vis=300/513 with +qNaN, -qNaN, +inf, -inf and finite BF16 scores for Top-K & L20 cand_mask.
    constexpr int max_kn = 513;
    const std::array<int32_t, 2> vis_lens{300, 513};
    const uint32_t pos_qnan_bits = 0x7FC00000u;
    const uint32_t neg_qnan_bits = 0xFFC00000u;
    float pos_qnan = 0.0f, neg_qnan = 0.0f;
    std::memcpy(&pos_qnan, &pos_qnan_bits, sizeof(float));
    std::memcpy(&neg_qnan, &neg_qnan_bits, sizeof(float));
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float neg_inf = -std::numeric_limits<float>::infinity();

    std::vector<float> scores_host(static_cast<size_t>(2 * max_kn), neg_inf);
    std::vector<uint64_t> keys_host(static_cast<size_t>(2 * max_kn), ~uint64_t{0});
    for (int r = 0; r < 2; ++r) {
        const int vis = vis_lens[static_cast<size_t>(r)];
        for (int g = 0; g < vis; ++g) {
            float s = neg_inf;
            if (g == 3 || g == 17) s = pos_qnan;
            else if (g == 5 || g == 29) s = neg_qnan;
            else if (g == 7) s = pos_inf;
            else if (g % 9 == 0) s = neg_inf;
            else s = static_cast<float>((g % 31) - 10) * 0.25f;
            scores_host[static_cast<size_t>(r * max_kn + g)] = s;
            keys_host[static_cast<size_t>(r * max_kn + g)] = score_to_sort_key_cpu(s, static_cast<uint32_t>(g));
        }
    }
    Array scores_arr(scores_host.data(), {2, max_kn}, mx::float32);
    Array keys_arr(keys_host.data(), {2, max_kn}, mx::uint64);
    std::vector<uint16_t> keys16_host(keys_host.size());
    for (size_t i = 0; i < keys_host.size(); ++i) {
        keys16_host[i] = static_cast<uint16_t>(keys_host[i] >> 48);
    }
    Array keys16_arr(keys16_host.data(), {2, max_kn}, mx::uint16);
    const int max_blks = (max_kn + kBlock - 1) / kBlock;
    std::vector<uint16_t> bkeys16_host(static_cast<size_t>(2 * max_blks), uint16_t{0xFFFFu});
    for (int r = 0; r < 2; ++r) {
        const int vis = vis_lens[static_cast<size_t>(r)];
        const int nb = (vis + kBlock - 1) / kBlock;
        for (int b = 0; b < nb; ++b) {
            float mx_v = neg_inf;
            if (b == nb - 1) {
                mx_v = pos_inf;
            } else {
                const int p0 = b * kBlock;
                const int p1 = std::min(p0 + kBlock, vis);
                for (int p = p0; p < p1; ++p) {
                    const float v = scores_host[static_cast<size_t>(r * max_kn + p)];
                    mx_v = std::fmax(mx_v, v);
                }
            }
            bkeys16_host[static_cast<size_t>(r * max_blks + b)] =
                static_cast<uint16_t>(score_to_sort_key_cpu(mx_v, static_cast<uint32_t>(b)) >> 48);
        }
    }
    Array bkeys16_arr(bkeys16_host.data(), {2, max_blks}, mx::uint16);
    mx::eval(scores_arr, keys_arr, keys16_arr, bkeys16_arr);

    Array got_topk = indexer_topk_ragged_hist_gpu(keys16_arr, vis_lens, 512);
    mx::eval(got_topk);
    for (int r = 0; r < 2; ++r) {
        const int vis = vis_lens[static_cast<size_t>(r)];
        auto row_s = mx::slice(scores_arr, {r, 0}, {r + 1, vis});
        auto row_k = mx::slice(keys_arr, {r, 0}, {r + 1, vis});
        Array want_row = select_topk_gpu(row_s, row_k, 512);
        const int valid_w = std::min(vis, 512);
        require_same(mx::slice(got_topk, {r, 0}, {r + 1, valid_w}), want_row,
                     "nan/inf topk row=" + std::to_string(r));
        if (valid_w < 512) {
            require_same(mx::slice(got_topk, {r, valid_w}, {r + 1, 512}),
                         mx::full({1, 512 - valid_w}, -1, mx::int32),
                         "nan/inf topk pad row=" + std::to_string(r));
        }
    }

    // L20 cand_mask: fast path (all blocks) and histogram path (both <= topk_blocks and > topk_blocks).
    Array got_mask_fast = cohort_cand_mask_all_blocks_gpu(bkeys16_arr, vis_lens, kBlock);
    auto [got_mask_hist, got_blocks_hist] = cohort_cand_mask_topk_gpu(bkeys16_arr, vis_lens, kBlock, 40);
    mx::eval(got_mask_fast, got_mask_hist, got_blocks_hist);
    for (int r = 0; r < 2; ++r) {
        const int vis = vis_lens[static_cast<size_t>(r)];
        const int nb = (vis + kBlock - 1) / kBlock;
        const int mw = (nb + 31) / 32;
        auto row_s = mx::slice(scores_arr, {r, 0}, {r + 1, vis});
        auto [b_sc, b_keys] = block_scores_and_keys_gpu(row_s, vis - 1, 1, kBlock);
        Array all_b = mx::broadcast_to(mx::expand_dims(mx::arange(0, nb, mx::int32), 0), {1, nb});
        Array want_fast = pack_candidate_bitmask_gpu(all_b, b_sc, nb);
        require_same(mx::slice(got_mask_fast, {r, 0}, {r + 1, mw}), want_fast,
                     "nan/inf cand_mask fast row=" + std::to_string(r));

        const int k_blk = std::min(40, nb);
        Array top_b = (k_blk < nb)
                          ? mx::astype(mx::slice(mx::argpartition(b_keys, k_blk, -1), {0, 0}, {1, k_blk}), mx::int32)
                          : all_b;
        Array want_hist = pack_candidate_bitmask_gpu(top_b, b_sc, nb);
        require_same(mx::slice(got_mask_hist, {r, 0}, {r + 1, mw}), want_hist,
                     "nan/inf cand_mask hist row=" + std::to_string(r));
    }

    // 2. Direct parity of EmitBlockKeys=true and EmitBlockKeys=false scorer instances including tail 0xFFFF sentinels.
    const std::array<int32_t, 3> scorer_vis{300, 513, 1024};
    const int scorer_max_kn = 1024;
    const int scorer_max_blks = (scorer_max_kn + kBlock - 1) / kBlock;
    auto iq = quant::fp4_ue8m0_bf16_gpu(synth_array({3, kHeads, kDim}, mx::bfloat16, 7301u, 0.7f), kGroup);
    auto iw = synth_array({3, kHeads}, mx::bfloat16, 7302u, 0.7f);
    std::vector<Array> slabs;
    for (int r = 0; r < 3; ++r) {
        slabs.push_back(quant::pack_fp4_ue8m0_gpu(
            synth_array({scorer_vis[static_cast<size_t>(r)], kDim}, mx::bfloat16, 7310u + static_cast<uint32_t>(r), 0.7f),
            kGroup));
    }
    const std::array<int32_t, 3> slab_ids{0, 1, 2};
    const std::array<int32_t, 3> src_rows{0, 1, 2};
    const int idx_stride = slabs[0].shape(1);
    Array zero_mask = make_host_zero_uint32_1x1();
    auto scored_true = indexer_score_nax_cohort_chunk_gpu<true>(
        iq, iw, zero_mask, slabs, scorer_vis, slab_ids, src_rows,
        scorer_max_kn, false, kBlock, 1, idx_stride, kGroup);
    auto scored_false = indexer_score_nax_cohort_chunk_gpu<false>(
        iq, iw, zero_mask, slabs, scorer_vis, slab_ids, src_rows,
        scorer_max_kn, false, kBlock, 1, idx_stride, kGroup);
    require_true(scored_true.size() == 2 && scored_false.size() == 1, "EmitBlockKeys output count mismatch");
    require_same(scored_false[0], scored_true[0], "EmitBlockKeys=false keys vs EmitBlockKeys=true keys");

    for (int r = 0; r < 3; ++r) {
        const int vis = scorer_vis[static_cast<size_t>(r)];
        const int nb = (vis + kBlock - 1) / kBlock;
        auto [want_s, want_k] = indexer_score_and_keys_gpu(
            mx::slice(iq, {r, 0, 0}, {r + 1, kHeads, kDim}),
            mx::slice(iw, {r, 0}, {r + 1, kHeads}),
            slabs[static_cast<size_t>(r)], zero_mask, vis - 1, 1, kBlock, 1, false, kGroup);
        auto [want_bs, want_bk] = block_scores_and_keys_gpu(want_s, vis - 1, 1, kBlock);
        Array want_k16 = mx::astype(mx::right_shift(want_k, Array(uint64_t{48}, mx::uint64)), mx::uint16);
        Array want_bk16 = mx::astype(mx::right_shift(want_bk, Array(uint64_t{48}, mx::uint64)), mx::uint16);
        require_same(mx::slice(scored_true[0], {r, 0}, {r + 1, vis}), want_k16,
                     "EmitBlockKeys=true keys row=" + std::to_string(r));
        require_same(mx::slice(scored_true[1], {r, 0}, {r + 1, nb}), want_bk16,
                     "EmitBlockKeys=true block_keys row=" + std::to_string(r));
        if (vis < scorer_max_kn) {
            const int tail = scorer_max_kn - vis;
            require_same(mx::slice(scored_true[0], {r, vis}, {r + 1, scorer_max_kn}),
                         mx::full({1, tail}, uint16_t{0xFFFFu}, mx::uint16),
                         "EmitBlockKeys=true tail 0xFFFF row=" + std::to_string(r));
            require_same(mx::slice(scored_false[0], {r, vis}, {r + 1, scorer_max_kn}),
                         mx::full({1, tail}, uint16_t{0xFFFFu}, mx::uint16),
                         "EmitBlockKeys=false tail 0xFFFF row=" + std::to_string(r));
        }
        if (nb < scorer_max_blks) {
            const int btail = scorer_max_blks - nb;
            require_same(mx::slice(scored_true[1], {r, nb}, {r + 1, scorer_max_blks}),
                         mx::full({1, btail}, uint16_t{0xFFFFu}, mx::uint16),
                         "EmitBlockKeys=true block tail 0xFFFF row=" + std::to_string(r));
        }
    }
    std::puts("[indexer cohort] NaN/inf Top-K, L20 cand_mask and EmitBlockKeys=true/false tail sentinels exact");
}

void populate_cohort_sessions(const Config& cfg,
                              const std::vector<int>& starts,
                              int layer,
                              uint32_t seed,
                              std::vector<Session>& storage,
                              std::vector<Session*>& ptrs,
                              bool constant_ties = false) {
    const int ratio = cfg.compress_ratio(layer);
    const int owner_idx = cfg.kv_source_index(layer);
    const int main_stride = cfg.packed_global_kv_bytes_per_row();
    storage.clear();
    ptrs.clear();
    storage.reserve(starts.size());
    ptrs.reserve(starts.size());
    for (size_t i = 0; i < starts.size(); ++i) {
        storage.emplace_back(cfg);
        const int vis = (starts[i] + 1) / ratio;
        if (vis > 0) {
            Array raw_k = constant_ties
                              ? mx::full({vis, kDim}, (i % 2 == 0) ? 0.5f : 0.0f, mx::bfloat16)
                              : synth_array({vis, kDim}, mx::bfloat16, seed + static_cast<uint32_t>(i * 17u), 0.7f);
            if (constant_ties && vis > 64) {
                // Inject a handful of distinct rows plus large tie plateaus to stress cutoff ties.
                auto hot = mx::full({16, kDim}, 1.0f, mx::bfloat16);
                raw_k = mx::slice_update(raw_k, hot, {32, 0}, {48, kDim});
            }
            Array packed = quant::pack_fp4_ue8m0_gpu(raw_k, kGroup);
            Array dummy_main = mx::zeros({vis, main_stride}, mx::uint8);
            storage.back().global_pools[static_cast<size_t>(owner_idx)].append_gpu(dummy_main, packed);
            mx::eval(storage.back().global_pools[static_cast<size_t>(owner_idx)].index_view(vis));
        }
    }
    for (auto& s : storage) ptrs.push_back(&s);
}

// The stock selector consumes per-row candidates. Keep the batch carrier on
// the tested path and expose its original row widths to the stock comparison.
void unpack_test_candidates(LaneSharedAttn& shared, const Config& cfg, int start, int ratio, int length) {
    if (!shared.cand_mask_batched) return;
    shared.cand_by_row.clear();
    shared.cand_blocks_by_row.clear();
    for (int r = 0; r < length; ++r) {
        const int row = shared.cand_batched_row + r;
        const int visible = (start + r + 1) / ratio;
        const int blocks = (visible + cfg.candidate_block_size - 1) / cfg.candidate_block_size;
        auto mask = mx::slice(*shared.cand_mask_batched, {row, 0}, {row + 1, (blocks + 31) / 32});
        std::optional<Array> compact;
        if (shared.cand_blocks_batched && use_compact_cone(cfg, visible)) {
            compact = mx::slice(*shared.cand_blocks_batched, {row, 0}, {row + 1, cfg.candidate_topk_blocks});
        }
        if (length == 1) {
            shared.cand_mask = std::move(mask);
            shared.cand_blocks = std::move(compact);
        } else {
            shared.cand_by_row.push_back(std::move(mask));
            shared.cand_blocks_by_row.push_back(compact ? std::move(*compact) : mx::zeros({1, 1}, mx::int32));
        }
    }
    shared.cand_mask_batched.reset();
    shared.cand_blocks_batched.reset();
    shared.cand_batched_row = -1;
}

void check_cohort_selection_parity(const Config& cfg,
                                   const std::vector<int>& starts,
                                   int layer,
                                   std::vector<Session*>& sessions,
                                   const std::vector<LaneSharedAttn>& init_shared,
                                   const std::string& label,
                                   uint32_t seed,
                                   std::vector<LaneSharedAttn>* out_shared = nullptr,
                                   bool expect_batched_topk = false) {
    const int width = static_cast<int>(sessions.size());
    const int ratio = cfg.compress_ratio(layer);
    auto iq = quant::fp4_ue8m0_bf16_gpu(synth_array({width, kHeads, kDim}, mx::bfloat16, seed, 0.7f), kGroup);
    auto iw = synth_array({width, kHeads}, mx::bfloat16, seed + 1u, 0.7f);
    mx::eval(iq, iw);

    std::vector<LaneSharedAttn> shared_stock = init_shared;
    std::vector<LaneSharedAttn> shared_batch = init_shared;

    for (int i = 0; i < width; ++i) {
        unpack_test_candidates(shared_stock[i], cfg, starts[i], ratio, 1);
    }
    auto want = attention_select_globals_single_row_cohort(
        &iq, &iw, starts, layer, sessions, shared_stock, false);
    auto got = attention_select_globals_single_row_cohort_batched(
        &iq, &iw, starts, layer, sessions, shared_batch, false);

    require_true(got.lanes.size() == want.lanes.size(), label + ": lane count mismatch");
    if (expect_batched_topk) {
        require_true(got.batched_topk.has_value(), label + ": expected batched_topk hit for all-eligible cohort");
    }
    for (int i = 0; i < width; ++i) {
        const std::string lane_lbl = label + " lane=" + std::to_string(i);
        require_true(std::get<2>(got.lanes[static_cast<size_t>(i)]) ==
                         std::get<2>(want.lanes[static_cast<size_t>(i)]),
                     lane_lbl + ": has_global mismatch");
        require_same(std::get<1>(got.lanes[static_cast<size_t>(i)]),
                     std::get<1>(want.lanes[static_cast<size_t>(i)]),
                     lane_lbl + " topk");
        const auto& ss = shared_stock[static_cast<size_t>(i)];
        auto sb = shared_batch[static_cast<size_t>(i)];
        unpack_test_candidates(sb, cfg, starts[i], ratio, 1);
        require_true(sb.cand_mask.has_value() == ss.cand_mask.has_value(), lane_lbl + ": cand_mask presence");
        if (ss.cand_mask) {
            require_same(*sb.cand_mask, *ss.cand_mask, lane_lbl + " cand_mask");
        }
        require_true(sb.cand_blocks.has_value() == ss.cand_blocks.has_value(), lane_lbl + ": cand_blocks presence");
        if (ss.cand_blocks) {
            require_same(*sb.cand_blocks, *ss.cand_blocks, lane_lbl + " cand_blocks");
        }
        if (got.batched_topk) {
            const int vis = (starts[static_cast<size_t>(i)] + 1) / ratio;
            const int topk_w = got.batched_topk->shape(1);
            const int valid_w = std::min(vis, topk_w);
            auto row = mx::slice(*got.batched_topk, {i, 0}, {i + 1, valid_w});
            require_same(row, std::get<1>(want.lanes[static_cast<size_t>(i)]), lane_lbl + " batched_topk prefix");
            if (valid_w < topk_w) {
                auto tail = mx::slice(*got.batched_topk, {i, valid_w}, {i + 1, topk_w});
                require_same(tail, mx::full({1, topk_w - valid_w}, -1, mx::int32), lane_lbl + " batched_topk pad");
            }
        }
    }
    if (out_shared != nullptr) {
        *out_shared = std::move(shared_batch);
    }
}

void test_cohort_ragged_parity() {
    const Config cfg = Config::production_40();
    uint32_t seed = 9101u;

    // 1. Width sweep W=1,4,16,32 with ragged lengths including vis_len < 512, exact 512, and > 512.
    for (const int width : {1, 4, 16, 32}) {
        std::vector<int> starts(static_cast<size_t>(width));
        for (int i = 0; i < width; ++i) {
            const int vis = (i == 0) ? 300
                          : (i == 1) ? 511
                          : (i == 2) ? 512
                          : (i == 3) ? 513
                                     : 640 + i * 97;
            starts[static_cast<size_t>(i)] = vis - 1;
        }
        std::vector<Session> storage;
        std::vector<Session*> ptrs;
        populate_cohort_sessions(cfg, starts, 20, seed, storage, ptrs);
        std::vector<LaneSharedAttn> shared_l20(static_cast<size_t>(width));
        std::vector<LaneSharedAttn> shared_after_l20;
        check_cohort_selection_parity(cfg, starts, 20, ptrs, shared_l20,
                                      "L20 ragged W=" + std::to_string(width), seed + 100u, &shared_after_l20, true);
        // Feed L20 cand_mask into L24 (uses_cands=true).
        check_cohort_selection_parity(cfg, starts, 24, ptrs, shared_after_l20,
                                      "L24 cand_mask W=" + std::to_string(width), seed + 200u, nullptr, true);
        seed += 500u;
    }

    // 2. Mixed cohort with vis_len < 256 (fallback) + vis_len >= 256 (batched) + > 16384 (L20 histogram cand_mask).
    {
        std::vector<int> starts{127, 255, 383, 511, 1023, 4095, 16383, 17023};
        std::vector<Session> storage;
        std::vector<Session*> ptrs;
        populate_cohort_sessions(cfg, starts, 20, seed, storage, ptrs);
        std::vector<LaneSharedAttn> shared_l20(starts.size());
        std::vector<LaneSharedAttn> shared_after_l20;
        check_cohort_selection_parity(cfg, starts, 20, ptrs, shared_l20,
                                      "L20 mixed<256&>16K", seed + 100u, &shared_after_l20);
        check_cohort_selection_parity(cfg, starts, 24, ptrs, shared_after_l20,
                                      "L24 mixed<256&>16K", seed + 200u);
        seed += 500u;
    }

    // 3. Heavy tie-break plateaus on 16-bit BF16 keys at W=32.
    {
        std::vector<int> starts(32);
        for (int i = 0; i < 32; ++i) starts[static_cast<size_t>(i)] = (320 + i * 64) - 1;
        std::vector<Session> storage;
        std::vector<Session*> ptrs;
        populate_cohort_sessions(cfg, starts, 20, seed, storage, ptrs, /*constant_ties=*/true);
        std::vector<LaneSharedAttn> shared_l20(32);
        check_cohort_selection_parity(cfg, starts, 20, ptrs, shared_l20, "L20 tie-break W=32", seed + 100u);
        seed += 500u;
    }

    // 4. All -inf masked blocks and sparse cand_mask on L24 at W=32.
    {
        std::vector<int> starts(32);
        for (int i = 0; i < 32; ++i) starts[static_cast<size_t>(i)] = (300 + i * 73) - 1;
        std::vector<Session> storage;
        std::vector<Session*> ptrs;
        populate_cohort_sessions(cfg, starts, 20, seed, storage, ptrs);
        std::vector<LaneSharedAttn> shared_l24(32);
        for (int i = 0; i < 32; ++i) {
            const int vis = starts[static_cast<size_t>(i)] + 1;
            const int nb = (vis + kBlock - 1) / kBlock;
            const int mw = (nb + 31) / 32;
            if (i % 4 == 0) {
                // Entire lane masked to -inf.
                shared_l24[static_cast<size_t>(i)].cand_mask = mx::zeros({1, mw}, mx::uint32);
            } else if (i % 4 == 1) {
                // Only one block active -> fewer than 512 valid keys, rest -inf.
                std::vector<uint32_t> bits(static_cast<size_t>(mw), 0u);
                bits[0] = 0x4u;
                shared_l24[static_cast<size_t>(i)].cand_mask = Array(bits.data(), {1, mw}, mx::uint32);
            } else {
                shared_l24[static_cast<size_t>(i)].cand_mask = synth_mask(1, mw, seed + static_cast<uint32_t>(i));
            }
            mx::eval(*shared_l24[static_cast<size_t>(i)].cand_mask);
        }
        check_cohort_selection_parity(cfg, starts, 24, ptrs, shared_l24, "L24 all-inf & sparse mask W=32", seed + 100u);
        seed += 500u;
    }

    // 5. Ratio=2 encoder index_source layer (L2) at W=32.
    {
        std::vector<int> starts(32);
        for (int i = 0; i < 32; ++i) starts[static_cast<size_t>(i)] = (600 + i * 111) * 2 - 1;
        std::vector<Session> storage;
        std::vector<Session*> ptrs;
        populate_cohort_sessions(cfg, starts, 2, seed, storage, ptrs);
        std::vector<LaneSharedAttn> shared_l2(32);
        check_cohort_selection_parity(cfg, starts, 2, ptrs, shared_l2, "L2 ratio=2 ragged W=32", seed + 100u);
    }

    std::puts("[indexer cohort] W=1/4/16/32 ragged, ties, all-inf masks and L20->L24 exact at 0 ULP");
}

void test_cohort_mixed_multirow_parity() {
    const Config cfg = Config::production_40();
    constexpr int width = 32;
    std::vector<int> lengths(width, 1);
    lengths[3] = 2;
    lengths[19] = 2;  // 30x1 + 2x2 = 34 rows

    auto run_mixed_case = [&](const std::vector<int>& starts, int layer,
                              const std::vector<LaneSharedAttn>& init_shared,
                              const std::string& label, uint32_t seed,
                              bool enable_profile,
                              std::vector<LaneSharedAttn>* out_shared = nullptr,
                              bool expect_batched_topk = false) {
        const int ratio = cfg.compress_ratio(layer);
        const bool is_cand_src = (layer == cfg.candidate_source_layer);
        const bool uses_cands = (cfg.candidate_source_layer >= 0 && layer > cfg.candidate_source_layer);
        const int owner_idx = cfg.kv_source_index(layer);
        int total_rows = 0;
        for (int len : lengths) total_rows += len;

        std::vector<Session> storage;
        std::vector<Session*> ptrs;
        storage.reserve(width);
        ptrs.reserve(width);
        const int main_stride = cfg.packed_global_kv_bytes_per_row();
        for (int i = 0; i < width; ++i) {
            storage.emplace_back(cfg);
            const int vis = (starts[static_cast<size_t>(i)] + lengths[static_cast<size_t>(i)]) / ratio;
            if (vis > 0) {
                auto raw_k = synth_array({vis, kDim}, mx::bfloat16, seed + static_cast<uint32_t>(i * 29u), 0.7f);
                auto packed = quant::pack_fp4_ue8m0_gpu(raw_k, kGroup);
                auto dummy_main = mx::zeros({vis, main_stride}, mx::uint8);
                storage.back().global_pools[static_cast<size_t>(owner_idx)].append_gpu(dummy_main, packed);
                mx::eval(storage.back().global_pools[static_cast<size_t>(owner_idx)].index_view(vis));
            }
        }
        for (auto& s : storage) ptrs.push_back(&s);

        auto iq = quant::fp4_ue8m0_bf16_gpu(synth_array({total_rows, kHeads, kDim}, mx::bfloat16, seed + 1u, 0.7f),
                                             kGroup);
        auto iw = synth_array({total_rows, kHeads}, mx::bfloat16, seed + 2u, 0.7f);
        mx::eval(iq, iw);

        // Reference: per-lane / per-row stock selection matching attention_prepare_lane_after_swa
        // and attention_prepare_exact_rows_after_swa.
        std::vector<LaneSharedAttn> shared_ref = init_shared;
        std::vector<Array> ref_topks;
        ref_topks.reserve(static_cast<size_t>(total_rows));
        int offset = 0;
        for (int i = 0; i < width; ++i) {
            const int len = lengths[static_cast<size_t>(i)];
            const auto& session = *ptrs[static_cast<size_t>(i)];
            auto& sh = shared_ref[static_cast<size_t>(i)];
            unpack_test_candidates(sh, cfg, starts[i], ratio, len);
            if (len == 1) {
                const int pos_r = starts[static_cast<size_t>(i)];
                const int vis_r = (pos_r + 1) / ratio;
                std::optional<Array> iq_r, iw_r;
                if (vis_r > 0) {
                    iq_r = mx::slice(iq, {offset, 0, 0}, {offset + 1, kHeads, kDim});
                    iw_r = mx::slice(iw, {offset, 0}, {offset + 1, kHeads});
                }
                auto [g_main, topk, has_g] = attention_select_globals(
                    iq_r ? &*iq_r : nullptr, iw_r ? &*iw_r : nullptr, pos_r, 1, layer,
                    session, sh, false, nullptr);
                (void)g_main;
                (void)has_g;
                ref_topks.push_back(std::move(topk));
            } else {
                sh.topk_by_row.clear();
                if (is_cand_src) {
                    sh.cand_by_row.clear();
                    sh.cand_blocks_by_row.clear();
                }
                const auto& pool = session.global_pools[static_cast<size_t>(owner_idx)];
                for (int r = 0; r < len; ++r) {
                    const int pos_r = starts[static_cast<size_t>(i)] + r;
                    const int vis_r = (pos_r + 1) / ratio;
                    if (vis_r == 0) {
                        Array dummy = mx::full({1, 1}, -1, mx::int32);
                        sh.topk_by_row.push_back(dummy);
                        if (is_cand_src) {
                            sh.cand_by_row.push_back(mx::zeros({1, 1}, mx::uint32));
                            sh.cand_blocks_by_row.push_back(mx::zeros({1, 1}, mx::int32));
                        }
                        ref_topks.push_back(std::move(dummy));
                        continue;
                    }
                    auto iq_r = mx::slice(iq, {offset + r, 0, 0}, {offset + r + 1, kHeads, kDim});
                    auto iw_r = mx::slice(iw, {offset + r, 0}, {offset + r + 1, kHeads});
                    Array idx_k_r = pool.index_view(vis_r);
                    const bool has_cm = uses_cands && r < static_cast<int>(sh.cand_by_row.size());
                    const Array cm_r = has_cm ? sh.cand_by_row[static_cast<size_t>(r)]
                                              : mx::zeros({1, 1}, mx::uint32);
                    const int cw_r = has_cm ? cm_r.shape(1) : 1;
                    auto [sc_r, keys_r] = indexer_score_and_keys_gpu(
                        iq_r, iw_r, idx_k_r, cm_r, pos_r, ratio, cfg.candidate_block_size,
                        cw_r, uses_cands, cfg.index_k_group_size, nullptr);
                    if (is_cand_src) {
                        const int nb = (vis_r + cfg.candidate_block_size - 1) / cfg.candidate_block_size;
                        auto [b_sc, b_keys] = block_scores_and_keys_gpu(sc_r, pos_r, ratio, cfg.candidate_block_size);
                        const int k_blk = std::min(cfg.candidate_topk_blocks, nb);
                        Array top_b = (k_blk < nb)
                                          ? mx::astype(mx::slice(mx::argpartition(b_keys, k_blk, -1), {0, 0}, {1, k_blk}),
                                                       mx::int32)
                                          : mx::broadcast_to(mx::expand_dims(mx::arange(0, nb, mx::int32), 0), {1, nb});
                        sh.cand_by_row.push_back(pack_candidate_bitmask_gpu(top_b, b_sc, nb));
                        sh.cand_blocks_by_row.push_back(use_compact_cone(cfg, vis_r)
                                                            ? mx::sort(top_b, -1)
                                                            : mx::zeros({1, 1}, mx::int32));
                    }
                    Array tk = select_topk_gpu(sc_r, keys_r, cfg.index_topk);
                    sh.topk_by_row.push_back(tk);
                    ref_topks.push_back(std::move(tk));
                }
            }
            offset += len;
        }

        // Test both 4-SG + fused Top-K and PROFILE=1 root collection.
        std::vector<LaneSharedAttn> shared_got = init_shared;
        std::vector<Array> profile_roots;
        std::optional<ProfileScope> prof_scope;
        if (enable_profile) {
            auto run = std::make_shared<ProfileRun>(false, cfg.prefill_chunk_rows, false);
            prof_scope.emplace(std::move(run), false, true);
        }
        auto got = attention_select_globals_ragged_cohort_batched(
            &iq, &iw, starts, lengths, layer, ptrs, shared_got, false,
            enable_profile ? &profile_roots : nullptr);
        if (enable_profile) {
            require_true(!profile_roots.empty(), label + ": expected non-empty profile_roots under PROFILE=1");
            mx::eval(profile_roots);
            prof_scope.reset();
        }

        require_true(static_cast<int>(got.lanes.size()) == total_rows, label + ": expanded row count mismatch");
        if (expect_batched_topk) {
            require_true(got.batched_topk.has_value(), label + ": expected batched_topk hit");
        }
        offset = 0;
        for (int i = 0; i < width; ++i) {
            const int len = lengths[static_cast<size_t>(i)];
            for (int r = 0; r < len; ++r) {
                const int row_idx = offset + r;
                const std::string rl = label + " lane=" + std::to_string(i) + " r=" + std::to_string(r);
                require_same(std::get<1>(got.lanes[static_cast<size_t>(row_idx)]),
                             ref_topks[static_cast<size_t>(row_idx)], rl + " topk");
                if (got.batched_topk) {
                    const int vis_r = (starts[static_cast<size_t>(i)] + r + 1) / ratio;
                    const int topk_w = got.batched_topk->shape(1);
                    const int valid_w = std::min(vis_r, topk_w);
                    require_same(mx::slice(*got.batched_topk, {row_idx, 0}, {row_idx + 1, valid_w}),
                                 ref_topks[static_cast<size_t>(row_idx)], rl + " batched_topk prefix");
                }
            }
            auto got_candidates = shared_got[static_cast<size_t>(i)];
            unpack_test_candidates(got_candidates, cfg, starts[i], ratio, len);
            if (len == 1) {
                require_true(got_candidates.cand_mask.has_value() ==
                                 shared_ref[static_cast<size_t>(i)].cand_mask.has_value(),
                             label + " single cand_mask presence");
                if (shared_ref[static_cast<size_t>(i)].cand_mask) {
                    require_same(*got_candidates.cand_mask,
                                 *shared_ref[static_cast<size_t>(i)].cand_mask,
                                 label + " single cand_mask");
                }
            } else if (is_cand_src) {
                require_true(got_candidates.cand_by_row.size() == static_cast<size_t>(len),
                             label + " multi cand_by_row size");
                for (int r = 0; r < len; ++r) {
                    require_same(got_candidates.cand_by_row[static_cast<size_t>(r)],
                                 shared_ref[static_cast<size_t>(i)].cand_by_row[static_cast<size_t>(r)],
                                 label + " multi cand_by_row");
                }
            }
            offset += len;
        }
        if (out_shared) *out_shared = std::move(shared_got);
    };

    // Case 1: All-eligible 30x1 + 2x2 across L2 (ratio=2), L20 (cand_src), L24 (uses_cands) with PROFILE=1.
    {
        std::vector<int> starts(width);
        for (int i = 0; i < width; ++i) {
            const int vis = (i == 0) ? 300
                          : (i == 1) ? 511
                          : (i == 2) ? 512
                          : (i == 3) ? 513
                                     : 3500 + i * 37;
            starts[static_cast<size_t>(i)] = vis - 1;
        }
        std::vector<LaneSharedAttn> init(width);
        std::vector<LaneSharedAttn> after_l20;
        run_mixed_case(starts, 20, init, "mixed30x1+2x2 L20 PROFILE=1", 21001u, true, &after_l20, true);
        run_mixed_case(starts, 24, after_l20, "mixed30x1+2x2 L24 PROFILE=1", 21501u, true, nullptr, true);

        std::vector<int> starts_r2(width);
        for (int i = 0; i < width; ++i) starts_r2[static_cast<size_t>(i)] = (1700 + i * 41) * 2 - 1;
        run_mixed_case(starts_r2, 2, init, "mixed30x1+2x2 L2 ratio=2", 22001u, false, nullptr, true);
    }

    // Case 2: Mixed boundary lengths (<256 fallback + >16384 L20 histogram cand_mask) in 30x1 + 2x2.
    {
        std::vector<int> starts(width);
        for (int i = 0; i < width; ++i) {
            if (i == 0) starts[static_cast<size_t>(i)] = 127;          // single <256 fallback
            else if (i == 3) starts[static_cast<size_t>(i)] = 254;     // len=2: r=0 vis=255 (fallback), r=1 vis=256 (batched)
            else if (i == 19) starts[static_cast<size_t>(i)] = 16400;  // len=2 >16384 histogram cand_mask
            else starts[static_cast<size_t>(i)] = 1024 + i * 53;
        }
        std::vector<LaneSharedAttn> init(width);
        std::vector<LaneSharedAttn> after_l20;
        run_mixed_case(starts, 20, init, "mixed30x1+2x2 boundary L20", 23001u, true, &after_l20, false);
        run_mixed_case(starts, 24, after_l20, "mixed30x1+2x2 boundary L24", 23501u, true, nullptr, false);
    }

    // Case 3: Multi-chunk Top-K kernel with +qNaN, -qNaN, +inf, -inf across 3 chunks.
    {
        const uint32_t pos_qnan_bits = 0x7FC00000u;
        const uint32_t neg_qnan_bits = 0xFFC00000u;
        float pos_qnan = 0.0f, neg_qnan = 0.0f;
        std::memcpy(&pos_qnan, &pos_qnan_bits, sizeof(float));
        std::memcpy(&neg_qnan, &neg_qnan_bits, sizeof(float));
        const float pos_inf = std::numeric_limits<float>::infinity();
        const float neg_inf = -std::numeric_limits<float>::infinity();

        const std::array<int, 3> chunk_max_kn{300, 513, 1024};
        std::vector<Array> score_chunks, key_chunks;
        std::vector<int32_t> chunk_ids, local_rows, vis_lens, max_kns;
        for (int c = 0; c < 3; ++c) {
            const int mk = chunk_max_kn[static_cast<size_t>(c)];
            std::vector<float> sh(static_cast<size_t>(2 * mk), neg_inf);
            std::vector<uint64_t> kh(static_cast<size_t>(2 * mk), ~uint64_t{0});
            const std::array<int32_t, 2> rvis{mk - 17, mk};
            for (int r = 0; r < 2; ++r) {
                const int v = rvis[static_cast<size_t>(r)];
                for (int g = 0; g < v; ++g) {
                    float s = neg_inf;
                    if (g == 3 || g == 17) s = pos_qnan;
                    else if (g == 5 || g == 29) s = neg_qnan;
                    else if (g == 7) s = pos_inf;
                    else if (g % 9 == 0) s = neg_inf;
                    else s = static_cast<float>(((g + c * 7 + r * 3) % 31) - 10) * 0.25f;
                    sh[static_cast<size_t>(r * mk + g)] = s;
                    kh[static_cast<size_t>(r * mk + g)] = score_to_sort_key_cpu(s, static_cast<uint32_t>(g));
                }
                chunk_ids.push_back(c);
                local_rows.push_back(r);
                vis_lens.push_back(v);
                max_kns.push_back(mk);
            }
            score_chunks.emplace_back(sh.data(), mx::Shape{2, mk}, mx::float32);
            key_chunks.emplace_back(kh.data(), mx::Shape{2, mk}, mx::uint64);
        }
        mx::eval(score_chunks);
        mx::eval(key_chunks);

        std::vector<Array> key16_chunks;
        key16_chunks.reserve(key_chunks.size());
        for (const auto& kc : key_chunks) {
            key16_chunks.push_back(mx::astype(mx::right_shift(kc, Array(uint64_t{48}, mx::uint64)), mx::uint16));
        }
        mx::eval(key16_chunks);

        Array got = indexer_topk_ragged_hist_chunks_gpu(
            key16_chunks, chunk_ids, local_rows, vis_lens, max_kns, 512);
        mx::eval(got);
        for (size_t idx = 0; idx < vis_lens.size(); ++idx) {
            const int c = chunk_ids[idx];
            const int lr = local_rows[idx];
            const int v = vis_lens[idx];
            auto rs = mx::slice(score_chunks[static_cast<size_t>(c)], {lr, 0}, {lr + 1, v});
            auto rk = mx::slice(key_chunks[static_cast<size_t>(c)], {lr, 0}, {lr + 1, v});
            Array want = select_topk_gpu(rs, rk, 512);
            const int vw = std::min(v, 512);
            require_same(mx::slice(got, {static_cast<int>(idx), 0}, {static_cast<int>(idx) + 1, vw}),
                         want, "multi-chunk nan/inf row=" + std::to_string(idx));
            if (vw < 512) {
                require_same(mx::slice(got, {static_cast<int>(idx), vw}, {static_cast<int>(idx) + 1, 512}),
                             mx::full({1, 512 - vw}, -1, mx::int32),
                             "multi-chunk nan/inf pad row=" + std::to_string(idx));
            }
        }
    }
    std::puts("[indexer cohort] 30x1+2x2 mixed multi-row, boundaries, NaN/inf multi-chunk & PROFILE=1 exact at 0 ULP");
}

void bench_cohort_mixed() {
    const Config cfg = Config::production_40();
    constexpr int width = 32;
    constexpr int pairs = 7;
    const Array inv_freqs = rope::inv_freqs_gpu(cfg, true);

    std::vector<int> starts(width);
    std::vector<int> lengths(width, 1);
    lengths[3] = 2;
    lengths[19] = 2;
    int total_rows = 34;
    std::vector<int32_t> pos_vals;
    pos_vals.reserve(static_cast<size_t>(total_rows));
    for (int i = 0; i < width; ++i) {
        starts[static_cast<size_t>(i)] = 3584 + i * 8 - 1;
        for (int r = 0; r < lengths[static_cast<size_t>(i)]; ++r) {
            pos_vals.push_back(starts[static_cast<size_t>(i)] + r);
        }
    }
    Array positions(pos_vals.data(), {total_rows}, mx::int32);

    std::vector<Session> storage;
    std::vector<Session*> ptrs;
    storage.reserve(width);
    ptrs.reserve(width);
    const int main_stride = cfg.packed_global_kv_bytes_per_row();
    for (int i = 0; i < width; ++i) {
        storage.emplace_back(cfg);
        for (size_t owner = 0; owner < cfg.kv_sources.size(); ++owner) {
            const int layer = cfg.kv_sources[owner];
            const int ratio = cfg.compress_ratio(layer);
            const int vis = (starts[static_cast<size_t>(i)] + lengths[static_cast<size_t>(i)]) / ratio;
            auto raw_k = synth_array({vis, kDim}, mx::bfloat16, 32000u + static_cast<uint32_t>(i * 31 + owner * 7), 0.7f);
            auto packed = quant::pack_fp4_ue8m0_gpu(raw_k, kGroup);
            auto dummy_main = mx::zeros({vis, main_stride}, mx::uint8);
            storage.back().global_pools[owner].append_gpu(dummy_main, packed);
            mx::eval(storage.back().global_pools[owner].index_view(vis));
        }
    }
    for (auto& s : storage) ptrs.push_back(&s);

    std::vector<Array> iqs, iws;
    for (size_t idx = 0; idx < cfg.index_sources.size(); ++idx) {
        iqs.push_back(synth_array({total_rows, kHeads, kDim}, mx::bfloat16, 45000u + static_cast<uint32_t>(idx * 13), 0.7f));
        iws.push_back(synth_array({total_rows, kHeads}, mx::bfloat16, 46000u + static_cast<uint32_t>(idx * 13), 0.7f));
    }
    mx::eval(iqs);
    mx::eval(iws);
    mx::eval(positions, inv_freqs);

    auto run_mixed_batched = [&]() -> double {
        std::vector<LaneSharedAttn> shared(width);
        mx::synchronize();
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<Array> roots;
        roots.reserve(cfg.index_sources.size());
        for (size_t li = 0; li < cfg.index_sources.size(); ++li) {
            const int layer = cfg.index_sources[li];
            Array iq_rot = indexer_query_rope_fp4_gpu(iqs[li], inv_freqs, positions, cfg.rope_head_dim, kGroup);
            auto sel = attention_select_globals_ragged_cohort_batched(
                &iq_rot, &iws[li], starts, lengths, layer, ptrs, shared, false);
            if (sel.batched_topk) {
                roots.push_back(*sel.batched_topk);
            } else {
                for (const auto& lane : sel.lanes) roots.push_back(std::get<1>(lane));
            }
        }
        mx::eval(roots);
        mx::synchronize();
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    run_mixed_batched();
    std::vector<double> vals;
    for (int p = 0; p < pairs; ++p) {
        const double ms = run_mixed_batched();
        vals.push_back(ms);
        std::printf("mixed_30x1+2x2_8layers,iter=%d,ms=%.4f\n", p, ms);
    }
    std::sort(vals.begin(), vals.end());
    std::printf("median,mixed_30x1+2x2_8layers,%.4f\n", vals[pairs / 2]);
}

void bench_cohort() {
    const Config cfg = Config::production_40();
    constexpr int width = 32;
    constexpr int pairs = 7;
    const Array inv_freqs = rope::inv_freqs_gpu(cfg, true);

    // Production 8 index_sources: L2, L8, L14 (ratio=2), L20 (cand_src, ratio=1), L24/28/32/36 (uses_cands, ratio=1).
    std::vector<int> starts(width);
    std::vector<int32_t> pos_vals(width);
    for (int i = 0; i < width; ++i) {
        starts[static_cast<size_t>(i)] = 4096 + i * 128 - 1;  // 4K..8K ragged tokens
        pos_vals[static_cast<size_t>(i)] = starts[static_cast<size_t>(i)];
    }
    Array positions(pos_vals.data(), {width}, mx::int32);

    std::vector<Session> storage;
    std::vector<Session*> ptrs;
    storage.reserve(width);
    ptrs.reserve(width);
    const int main_stride = cfg.packed_global_kv_bytes_per_row();
    for (int i = 0; i < width; ++i) {
        storage.emplace_back(cfg);
        for (size_t owner = 0; owner < cfg.kv_sources.size(); ++owner) {
            const int layer = cfg.kv_sources[owner];
            const int ratio = cfg.compress_ratio(layer);
            const int vis = (starts[static_cast<size_t>(i)] + 1) / ratio;
            auto raw_k = synth_array({vis, kDim}, mx::bfloat16, 12000u + static_cast<uint32_t>(i * 31 + owner * 7), 0.7f);
            auto packed = quant::pack_fp4_ue8m0_gpu(raw_k, kGroup);
            auto dummy_main = mx::zeros({vis, main_stride}, mx::uint8);
            storage.back().global_pools[owner].append_gpu(dummy_main, packed);
            mx::eval(storage.back().global_pools[owner].index_view(vis));
        }
    }
    for (auto& s : storage) ptrs.push_back(&s);

    std::vector<Array> iqs, iws;
    for (size_t idx = 0; idx < cfg.index_sources.size(); ++idx) {
        iqs.push_back(synth_array({width, kHeads, kDim}, mx::bfloat16, 15000u + static_cast<uint32_t>(idx * 13), 0.7f));
        iws.push_back(synth_array({width, kHeads}, mx::bfloat16, 16000u + static_cast<uint32_t>(idx * 13), 0.7f));
    }
    mx::eval(iqs);
    mx::eval(iws);
    mx::eval(positions, inv_freqs);

    auto run_8_layers = [&](bool batched) -> double {
        std::vector<LaneSharedAttn> shared(width);
        mx::synchronize();
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<Array> roots;
        roots.reserve(width * 2);
        for (size_t li = 0; li < cfg.index_sources.size(); ++li) {
            const int layer = cfg.index_sources[li];
            Array iq_rot = batched
                ? indexer_query_rope_fp4_gpu(iqs[li], inv_freqs, positions, cfg.rope_head_dim, kGroup)
                : quant::fp4_ue8m0_bf16_gpu(
                      rope::apply_partial_traditional_gpu(iqs[li], inv_freqs, positions, cfg.rope_head_dim, false),
                      kGroup);
            auto sel = batched
                ? attention_select_globals_single_row_cohort_batched(
                      &iq_rot, &iws[li], starts, layer, ptrs, shared, false)
                : attention_select_globals_single_row_cohort(
                      &iq_rot, &iws[li], starts, layer, ptrs, shared, false);
            if (sel.batched_topk) {
                roots.push_back(*sel.batched_topk);
            } else {
                for (int i = 0; i < width; ++i) roots.push_back(std::get<1>(sel.lanes[static_cast<size_t>(i)]));
            }
        }
        mx::eval(roots);
        mx::synchronize();
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    // Warmup both routes.
    run_8_layers(false);
    run_8_layers(true);

    std::vector<double> stock_vals, cohort_vals;
    std::puts("pair,order,stock_ms,cohort_ms,delta_ms,delta_pct");
    for (int p = 0; p < pairs; ++p) {
        double ts = 0.0, tc = 0.0;
        if (p % 2 == 0) {
            ts = run_8_layers(false);
            tc = run_8_layers(true);
        } else {
            tc = run_8_layers(true);
            ts = run_8_layers(false);
        }
        stock_vals.push_back(ts);
        cohort_vals.push_back(tc);
        const double dms = tc - ts;
        const double dpct = (dms / ts) * 100.0;
        std::printf("%d,%s,%.4f,%.4f,%.4f,%.2f%%\n", p, p % 2 == 0 ? "AB" : "BA", ts, tc, dms, dpct);
        std::fflush(stdout);
    }
    std::sort(stock_vals.begin(), stock_vals.end());
    std::sort(cohort_vals.begin(), cohort_vals.end());
    const double ms = stock_vals[pairs / 2];
    const double mc = cohort_vals[pairs / 2];
    std::printf("median,W=%d_8layers,%.4f,%.4f,%.4f,%.2f%%\n",
                width, ms, mc, mc - ms, ((mc - ms) / ms) * 100.0);
}

struct EnvGuard {
    const char* name;
    std::optional<std::string> prev;
    explicit EnvGuard(const char* n, const char* val) : name(n) {
        if (const char* cur = std::getenv(n)) prev = std::string(cur);
        if (val) setenv(n, val, 1);
        else unsetenv(n);
    }
    ~EnvGuard() {
        if (prev) setenv(name, prev->c_str(), 1);
        else unsetenv(name);
    }
};

void test_prefill_rank_capture() {
    constexpr int first = 128 * 1024;
    constexpr int k = 2048;
    constexpr int tail_size = 37;
    constexpr auto capture_env = "VESPERFORGE_DSV41_INDEXER_TOPK_CAPTURE";
    const EnvGuard vec4("VESPERFORGE_DSV41_INDEXER_TOPK_VEC4", nullptr);
    const auto compare = [&](const Array& ranks, const Array* tail, const std::string& label) {
        for (bool block_mask : {false, true}) {
            const auto select = [&](const char* capture) {
                const EnvGuard route(capture_env, capture);
                return select_indexer_ranks(ranks, tail, k, block_mask);
            };
            const auto want = select("0");
            const auto got = select(nullptr);
            require_same(got[0], want[0], label + (block_mask ? " block IDs" : " token IDs"));
            if (block_mask) require_same(got[1], want[1], label + " mask");
        }
    };

    // Scatter both cutoff and better keys so selection must restore column order.
    // The tail contributes one cutoff key to the exact capture capacity.
    for (int offset : {1, 2}) {
        for (int candidates : {4096, 4097}) {
            for (bool split : {false, true}) {
                std::vector<uint16_t> keys(first + offset, 0x9000u);
                for (int i = 0; i < candidates - int(split); ++i) {
                    const int col = (i * 37 + 509) % first;
                    keys[offset + col] = i < k - 2 ? 0x7fffu : 0x8001u;
                }
                const Array flat(keys.begin(), {first + offset}, mx::uint16);
                const Array ranks = mx::reshape(mx::slice(flat, {offset}, {offset + first}), {1, first});
                std::vector<uint16_t> tail_keys(tail_size, 0x9000u);
                tail_keys.back() = 0x8001u;
                const Array tail(tail_keys.begin(), {1, tail_size}, mx::uint16);
                compare(ranks, split ? &tail : nullptr,
                        "rank capture candidates=" + std::to_string(candidates) +
                        " offset bytes=" + std::to_string(2 * offset) + " tail=" + std::to_string(split));
            }
        }
    }
    for (uint16_t key : {0x0000u, 0x8000u, 0xffffu}) {
        const Array ranks = mx::full({1, first}, key, mx::uint16);
        const Array tail = mx::full({1, tail_size}, key, mx::uint16);
        compare(ranks, &tail, "rank capture all equal key=" + std::to_string(key));
    }
    std::puts("[indexer nax] rank capture capacity, split tails, offsets and equal-key fallback match at 0 ULP");
}

void test_prefill_rank16_refine_bin() {
    const auto compare_all = [&](const Array& ranks, const Array* tail, int k, const std::string& label) {
        for (bool block_mask : {false, true}) {
            const auto run_cfg = [&](const char* vec4_env, const char* refine_env) {
                const EnvGuard g_vec4("VESPERFORGE_DSV41_INDEXER_TOPK_VEC4", vec4_env);
                const EnvGuard g_ref("VESPERFORGE_DSV41_RANK_TOPK_REFINE", refine_env);
                const EnvGuard g_cap("VESPERFORGE_DSV41_INDEXER_TOPK_CAPTURE", nullptr);
                auto out = select_indexer_ranks(ranks, tail, k, block_mask);
                mx::eval(out);
                return out;
            };
            const auto want_scalar = run_cfg("0", "0");
            const auto want_legacy = run_cfg(nullptr, "0");
            const auto got_refine = run_cfg(nullptr, nullptr);
            const std::string suffix = block_mask ? " block_mask=1" : " block_mask=0";
            require_same(got_refine[0], want_scalar[0], label + suffix + " ids vs scalar");
            require_same(got_refine[0], want_legacy[0], label + suffix + " ids vs legacy");
            if (block_mask) {
                require_same(got_refine[1], want_scalar[1], label + suffix + " bits vs scalar");
                require_same(got_refine[1], want_legacy[1], label + suffix + " bits vs legacy");
            }
        }
    };

    // 1. All 5 piecewise bin boundaries, tested both below and above the 32K capture gate.
    for (int first : {16384, 32768}) {
        constexpr int k = 512;
        constexpr int tail_size = 29;
        for (uint16_t boundary : {uint16_t{0x38FFu}, uint16_t{0x3AFFu}, uint16_t{0x40FFu}, uint16_t{0x42FFu}}) {
            for (bool split : {false, true}) {
                std::vector<uint16_t> keys(static_cast<size_t>(first), static_cast<uint16_t>(boundary + 0x0200u));
                for (int i = 0; i < k + 64; ++i) {
                    const int col = (i * 53 + 17) % first;
                    keys[static_cast<size_t>(col)] = (i < k - 32) ? boundary : static_cast<uint16_t>(boundary + 1u);
                }
                const Array ranks(keys.begin(), {1, first}, mx::uint16);
                std::vector<uint16_t> tail_keys(tail_size, static_cast<uint16_t>(boundary + 0x0200u));
                tail_keys[3] = boundary;
                tail_keys[19] = static_cast<uint16_t>(boundary + 1u);
                const Array tail(tail_keys.begin(), {1, tail_size}, mx::uint16);
                compare_all(ranks, split ? &tail : nullptr, k,
                            "refine_boundary first=" + std::to_string(first) +
                            " b=" + std::to_string(boundary) + " tail=" + std::to_string(split));
            }
        }
    }

    // 2. Hot-zone single 8-ULP bin [0x3D10..0x3D17] at exact capacity 4096 vs overflow 4097
    // with +2 B unaligned slice (offset=1).
    {
        constexpr int first = 32768;
        constexpr int k = 512;
        constexpr int tail_size = 37;
        for (int candidates : {4096, 4097}) {
            for (bool split : {false, true}) {
                constexpr int offset = 1;
                std::vector<uint16_t> keys(static_cast<size_t>(first + offset), 0x4500u);
                for (int i = 0; i < candidates - int(split); ++i) {
                    const int col = (i * 37 + 509) % first;
                    keys[static_cast<size_t>(offset + col)] =
                        static_cast<uint16_t>(0x3D10u + (i < k - 10 ? (i & 3) : 4 + (i & 3)));
                }
                const Array flat(keys.begin(), {first + offset}, mx::uint16);
                const Array ranks = mx::reshape(mx::slice(flat, {offset}, {offset + first}), {1, first});
                std::vector<uint16_t> tail_keys(tail_size, 0x4500u);
                tail_keys.back() = 0x3D14u;
                const Array tail(tail_keys.begin(), {1, tail_size}, mx::uint16);
                compare_all(ranks, split ? &tail : nullptr, k,
                            "refine_hot8 cand=" + std::to_string(candidates) + " offset=1 tail=" + std::to_string(split));
            }
        }
    }

    // 3. Special values (+Inf, -Inf, +/-qNaN), all-0xFFFF sentinel check, and exact high_count == topk.
    {
        constexpr int first = 16384;
        constexpr int k = 512;
        constexpr int tail_size = 19;
        for (uint16_t fill : {uint16_t{0x007Fu}, uint16_t{0xFF80u}, uint16_t{0x0001u}, uint16_t{0xFFFFu}}) {
            const Array ranks = mx::full({1, first}, fill, mx::uint16);
            const Array tail = mx::full({1, tail_size}, fill, mx::uint16);
            compare_all(ranks, &tail, k, "refine_special_all key=" + std::to_string(fill));
        }
        // Mixed special values and exact high_count == topk boundary.
        std::vector<uint16_t> keys(first, 0x4400u);
        for (int i = 0; i < k; ++i) {
            const int col = (i * 29 + 11) % first;
            if (i < 8) keys[static_cast<size_t>(col)] = 0x0001u;       // +qNaN (invalid, smallest rank)
            else if (i < 16) keys[static_cast<size_t>(col)] = 0x007Fu; // +Inf (valid)
            else keys[static_cast<size_t>(col)] = 0x3C00u;             // exact bin [0x3C00..0x3C07]
        }
        keys[first - 1] = 0xFF80u;
        keys[first - 2] = 0xFFFFu;
        const Array ranks(keys.begin(), {1, first}, mx::uint16);
        compare_all(ranks, nullptr, k, "refine_exact_high_count_eq_topk");
    }

    // 4. True 1M columns (first = 1,048,576) with winners at col >= 1,048,000 for 22-bit col packing.
    {
        constexpr int first = 1048576;
        for (int k : {512, 2048}) {
            std::vector<uint16_t> keys(static_cast<size_t>(first), 0x4500u);
            for (int i = 0; i < k; ++i) {
                const int col = first - 1 - i;
                keys[static_cast<size_t>(col)] = static_cast<uint16_t>(0x3C20u + (i & 7));
            }
            // Add extra cutoff ties below 1,048,000 to verify tie-break order across 1M span.
            for (int i = 0; i < 64; ++i) {
                keys[static_cast<size_t>(1048000 + i)] = 0x3C23u;
            }
            const Array ranks(keys.begin(), {1, first}, mx::uint16);
            compare_all(ranks, nullptr, k, "refine_1M_high_col k=" + std::to_string(k));
        }
    }

    std::puts("[indexer nax] rank16 502-bin refine, single-u32 capture, 1M col packing and vectorized pass4 exact at 0 ULP");
}

Array synth_clustered_ranks(int rows, int cols, uint32_t seed) {
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    std::vector<uint16_t> vals(n);
    uint32_t x = seed;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        const uint32_t s = (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + ((x >> 24) & 255u);
        vals[i] = static_cast<uint16_t>(0x3B00u + s);
    }
    return Array(vals.begin(), {rows, cols}, mx::uint16);
}

Array synth_uniform_ranks(int rows, int cols, uint32_t seed) {
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    std::vector<uint16_t> vals(n);
    uint32_t x = seed;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        vals[i] = static_cast<uint16_t>(x >> 16);
    }
    return Array(vals.begin(), {rows, cols}, mx::uint16);
}

void bench_prefill_ranks_refine() {
    constexpr int pairs = 8;
    std::puts("cell,pair,order,baseline_ms,candidate_ms,delta_pct,baseline_peak_mib,candidate_peak_mib,delta_peak_bytes");
    std::fflush(stdout);

    const auto run_cell = [&](const std::string& name, auto&& fn, auto&& verify_fn) {
        verify_fn();
        const auto once = [&](bool cand) {
            const EnvGuard g("VESPERFORGE_DSV41_RANK_TOPK_REFINE", cand ? nullptr : "0");
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            const auto t0 = std::chrono::steady_clock::now();
            fn();
            mx::synchronize();
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            const size_t peak = mx::get_peak_memory();
            return std::pair{ms, peak};
        };
        once(false);
        once(true);
        once(false);
        once(true);

        std::vector<double> base_ms, cand_ms;
        std::vector<size_t> base_pk, cand_pk;
        for (int p = 0; p < pairs; ++p) {
            const bool ab = (p % 4 == 0 || p % 4 == 3);
            const auto first = once(!ab);
            const auto second = once(ab);
            const auto b = ab ? first : second;
            const auto c = ab ? second : first;
            base_ms.push_back(b.first);
            cand_ms.push_back(c.first);
            base_pk.push_back(b.second);
            cand_pk.push_back(c.second);
            const double delta_pct = (b.first - c.first) / b.first * 100.0;
            const int64_t dp = static_cast<int64_t>(c.second) - static_cast<int64_t>(b.second);
            std::printf("%s,%d,%s,%.4f,%.4f,%+.2f%%,%.2f,%.2f,%lld\n",
                        name.c_str(), p, ab ? "AB" : "BA",
                        b.first, c.first, delta_pct,
                        b.second / 1048576.0, c.second / 1048576.0,
                        static_cast<long long>(dp));
            std::fflush(stdout);
        }
        std::sort(base_ms.begin(), base_ms.end());
        std::sort(cand_ms.begin(), cand_ms.end());
        std::sort(base_pk.begin(), base_pk.end());
        std::sort(cand_pk.begin(), cand_pk.end());
        const double mb = (base_ms[3] + base_ms[4]) * 0.5;
        const double mc = (cand_ms[3] + cand_ms[4]) * 0.5;
        const double delta_pct = (mb - mc) / mb * 100.0;
        const size_t pb = base_pk[pairs / 2];
        const size_t pc = cand_pk[pairs / 2];
        const int64_t dp = static_cast<int64_t>(pc) - static_cast<int64_t>(pb);
        std::printf("%s,median,%.3fx,%.4f,%.4f,%+.2f%%,%.2f,%.2f,%lld\n",
                    name.c_str(), mb / mc, mb, mc, delta_pct,
                    pb / 1048576.0, pc / 1048576.0,
                    static_cast<long long>(dp));
        std::fflush(stdout);
    };

    enum class Dist { Clustered, HeavyTie, Uniform };
    struct RankCell {
        const char* name;
        int rows;
        int size;
        int k;
        bool mask;
        Dist dist;
        uint32_t seed;
    };
    const std::array<RankCell, 9> rank_cells{{
        {"G1_200K_L2_r512_vis100000_k512",      512,  100000,  512, false, Dist::Clustered, 7001u},
        {"G2_200K_L20_tok_r128_vis200000_k512", 128,  200000,  512, false, Dist::Clustered, 7002u},
        {"G3_200K_L20_blk_r128_vis25000_k2048", 128,   25000, 2048, true,  Dist::Clustered, 7003u},
        {"G5_1M_L2_r64_vis500000_k512",          64,  500000,  512, false, Dist::Clustered, 7005u},
        {"G6_1M_L20_tok_r32_vis1000000_k512",    32, 1000000,  512, false, Dist::Clustered, 7006u},
        {"G7_1M_L20_blk_r32_vis125000_k2048",    32,  125000, 2048, true,  Dist::Clustered, 7007u},
        {"G8_200K_heavy_tie_r128_vis200000_k512",128, 200000,  512, false, Dist::HeavyTie,  7008u},
        {"G9_200K_uniform_r128_vis200000_k512", 128,  200000,  512, false, Dist::Uniform,   7009u},
        {"G10_short_8K_r512_vis8192_k512",      512,    8192,  512, false, Dist::Clustered, 7010u},
    }};

    const auto run_rank_cell = [&](const RankCell& c) {
        Array ranks = c.dist == Dist::Clustered
            ? synth_clustered_ranks(c.rows, c.size, c.seed)
            : (c.dist == Dist::HeavyTie
                   ? mx::full({c.rows, c.size}, uint16_t{0x3D14u}, mx::uint16)
                   : synth_uniform_ranks(c.rows, c.size, c.seed));
        mx::eval(ranks);
        run_cell(
            c.name,
            [&]() {
                auto out = select_indexer_ranks(ranks, nullptr, c.k, c.mask);
                mx::eval(out);
            },
            [&]() {
                const auto eval_mode = [&](const char* env) {
                    const EnvGuard g("VESPERFORGE_DSV41_RANK_TOPK_REFINE", env);
                    auto out = select_indexer_ranks(ranks, nullptr, c.k, c.mask);
                    mx::eval(out);
                    return out;
                };
                const auto b0 = eval_mode("0");
                const auto b1 = eval_mode(nullptr);
                require_same(b1[0], b0[0], std::string(c.name) + " ids 0-ULP");
                if (c.mask) require_same(b1[1], b0[1], std::string(c.name) + " bits 0-ULP");
            });
    };

    for (size_t i = 0; i < 3; ++i) run_rank_cell(rank_cells[i]);

    // G4_200K_L20_e2e_r128_vis200000: full select_indexer_rank_tile<true> NAX scoring + dual select_indexer_ranks.
    {
        const auto cfg = Config::production_40();
        constexpr int rows = 128;
        constexpr int visible = 200000;
        const int start = visible - rows;
        const int sw = indexer_shard_width(rows);
        auto iq = synth_array({rows, kHeads, kDim}, mx::bfloat16, 7041u, 0.7f);
        auto iw = synth_array({rows, kHeads}, mx::bfloat16, 7042u, 0.7f);
        auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({visible, kDim}, mx::bfloat16, 7043u, 0.7f), kGroup);
        auto mask = mx::zeros({1, 1}, mx::uint32);
        mx::eval(iq, iw, packed, mask);
        run_cell(
            "G4_200K_L20_e2e_r128_vis200000",
            [&]() {
                auto sel = select_indexer_rank_tile<true>(iq, iw, packed, mask, start, 1, cfg, false, sw);
                mx::eval(sel.topk, sel.mask, *sel.blocks);
            },
            [&]() {
                const auto eval_mode = [&](const char* env) {
                    const EnvGuard g("VESPERFORGE_DSV41_RANK_TOPK_REFINE", env);
                    auto sel = select_indexer_rank_tile<true>(iq, iw, packed, mask, start, 1, cfg, false, sw);
                    mx::eval(sel.topk, sel.mask, *sel.blocks);
                    return sel;
                };
                const auto b0 = eval_mode("0");
                const auto b1 = eval_mode(nullptr);
                require_same(b1.topk, b0.topk, "G4_200K_L20_e2e_r128_vis200000 topk 0-ULP");
                require_same(b1.mask, b0.mask, "G4_200K_L20_e2e_r128_vis200000 mask 0-ULP");
                require_same(*b1.blocks, *b0.blocks, "G4_200K_L20_e2e_r128_vis200000 blocks 0-ULP");
            });
    }

    for (size_t i = 3; i < rank_cells.size(); ++i) run_rank_cell(rank_cells[i]);
}

// Strict 0-ULP regression for wide M32_BK128 NAX scoring and packed_ushort4 rank histogram selection.
void test_prefill_m32_and_vec4_parity() {
    auto cfg = Config::production_40();
    cfg.index_topk = 512;
    cfg.candidate_topk_blocks = 128;

    const auto check_case = [&](int rows, int vis, int ratio, bool store_blocks, bool uses_cands,
                                bool inject_special_iw, uint32_t seed) {
        const Array iq = synth_array({rows, kHeads, kDim}, mx::bfloat16, seed, 0.5f);
        Array iw = synth_array({rows, kHeads}, mx::bfloat16, seed + 1u, 0.5f);
        if (inject_special_iw) {
            // Inject qNaN, +Inf and -Inf into iw so they survive ReLU and test score rank validity.
            std::vector<uint16_t> special_rows(static_cast<size_t>(3 * kHeads), 0x3c00u);
            std::fill_n(special_rows.data(), kHeads, uint16_t{0x7fc0u});                 // row 0: qNaN
            std::fill_n(special_rows.data() + kHeads, kHeads, uint16_t{0x7f80u});        // row 1: +Inf
            std::fill_n(special_rows.data() + 2 * kHeads, kHeads, uint16_t{0xff80u});    // row 2: -Inf
            Array special_arr(special_rows.data(), {3, kHeads}, mx::uint16);
            iw = mx::slice_update(iw, mx::view(special_arr, mx::bfloat16), {0, 0}, {3, kHeads});
        }
        const Array raw_k = synth_array({vis, kDim}, mx::bfloat16, seed + 2u, 0.5f);
        const Array packed = quant::pack_fp4_ue8m0_gpu(raw_k, kGroup);
        const int num_blocks = (vis + kBlock - 1) / kBlock;
        const int mask_words = std::max(1, (num_blocks + 31) / 32);
        Array mask = mx::zeros({1, 1}, mx::uint32);
        if (uses_cands) {
            std::vector<uint32_t> host_mask(static_cast<size_t>(rows * mask_words), 0xA5A5A5A5u);
            mask = Array(host_mask.data(), {rows, mask_words}, mx::uint32);
        }
        mx::eval({iq, iw, packed, mask});

        const int start = vis * ratio - rows;
        const int sw = indexer_shard_width(64);
        const std::string tag = "m32_vec4 r=" + std::to_string(rows) + " vis=" + std::to_string(vis) +
            " blk=" + std::to_string(store_blocks) + " cands=" + std::to_string(uses_cands) +
            " special_iw=" + std::to_string(inject_special_iw);

        auto run_mode = [&](const char* m32_val, const char* v4_val) {
            EnvGuard g_m32("VESPERFORGE_DSV41_INDEXER_NAX_M32", m32_val);
            EnvGuard g_v4("VESPERFORGE_DSV41_INDEXER_TOPK_VEC4", v4_val);
            if (store_blocks) {
                auto sel = select_indexer_rank_tile<true>(iq, iw, packed, mask, start, ratio, cfg, false, sw);
                Array tk = std::move(sel.topk);
                Array mk = std::move(sel.mask);
                Array bk = std::move(*sel.blocks);
                mx::eval({tk, mk, bk});
                return std::tuple{std::move(tk), std::move(mk), std::move(bk)};
            }
            Array tk = select_indexer_rank_tile<false>(iq, iw, packed, mask, start, ratio, cfg, uses_cands, sw);
            mx::eval(tk);
            return std::tuple{std::move(tk), Array(0), Array(0)};
        };

        auto [want_topk, want_mask, want_blocks] = run_mode("0", "0");
        // Verify orthogonal (M32=1, VEC4=0), (M32=0, VEC4=1) and combined (M32=1, VEC4=1) against stock.
        for (const auto& [m32_v, v4_v, label] : std::array<std::tuple<const char*, const char*, const char*>, 3>{{
                 {nullptr, "0", " m32_only"},
                 {"0", nullptr, " vec4_only"},
                 {nullptr, nullptr, " combined"},
             }}) {
            auto [got_topk, got_mask, got_blocks] = run_mode(m32_v, v4_v);
            require_same(got_topk, want_topk, tag + label + " topk");
            if (store_blocks) {
                require_same(got_mask, want_mask, tag + label + " cand_mask");
                require_same(got_blocks, want_blocks, tag + label + " cand_blocks");
            }
        }
    };

    // Non-multiple-of-32 visible lengths (with/without split-K tail), vis=1028 (mul4, non-mul32),
    // tail rows < 64, StoreBlocks=true/false (vis=2048 avoids size==topk early exit),
    // uses_cands=true/false, and qNaN/±Inf in iw.
    check_case(64, 8201, 2, false, false, false, 601u);  // non-mul32 + split-K tail (9 <= 64)
    check_case(81, 1029, 2, false, false, false, 605u);  // tail rows < 64 (64 + 17) + unaligned vis
    check_case(64, 1028, 2, false, false, false, 607u);  // mul4 non-mul32 vis=1028
    check_case(64, 4096, 1, true,  false, false, 609u);  // StoreBlocks=true (L20) aligned
    check_case(81, 8201, 1, true,  false, false, 613u);  // StoreBlocks=true + tail rows + split-K tail
    check_case(64, 4096, 1, false, true,  false, 617u);  // uses_cands=true (L24)
    check_case(64, 2048, 2, false, false, true,  621u);  // qNaN/±Inf in iw
    check_case(64, 2048, 1, true,  false, true,  625u);  // qNaN/±Inf in iw + StoreBlocks=true (256 > 128 blocks)

    // Direct select_indexer_ranks regression on an offset=2 (4-byte-aligned, non-8-byte-aligned)
    // row_contiguous view to exercise packed_ushort4 reads with block_mask=false and true.
    {
        constexpr int rows = 8;
        constexpr int cols = 1028;
        constexpr int offset = 2;
        const Array raw = synth_array({rows * cols + offset}, mx::float32, 631u, 4.0f);
        Array flat_ranks = mx::astype(mx::clip(mx::multiply(raw, Array(4096.0f)) + Array(32768.0f),
                                               Array(0.0f), Array(65535.0f)),
                                      mx::uint16);
        Array unaligned_view = mx::reshape(mx::slice(flat_ranks, {offset}, {offset + rows * cols}), {rows, cols});
        mx::eval(unaligned_view);
        require_true(unaligned_view.flags().row_contiguous, "offset=2 view must be row_contiguous");

        for (bool block_mask : {false, true}) {
            std::vector<Array> want, got;
            {
                EnvGuard g_v4("VESPERFORGE_DSV41_INDEXER_TOPK_VEC4", "0");
                want = select_indexer_ranks(unaligned_view, nullptr, 512, block_mask);
                mx::eval(want);
            }
            {
                EnvGuard g_v4("VESPERFORGE_DSV41_INDEXER_TOPK_VEC4", nullptr);
                got = select_indexer_ranks(unaligned_view, nullptr, 512, block_mask);
                mx::eval(got);
            }
            require_same(got[0], want[0], block_mask ? "offset=2 block_mask ids" : "offset=2 token ids");
            if (block_mask) {
                require_same(got[1], want[1], "offset=2 block_mask bits");
            }
        }
    }
    std::puts("[indexer nax] wide M32_BK128 + packed_ushort4 rank histogram 0-ULP parity passed");
}

void test_shortlist_capture() {
    constexpr auto env_name = "VESPERFORGE_DSV41_SHORTLIST_CAPTURE";
    const auto compare = [&](std::span<const Array> shards, int topk, int first_id, bool cone,
                             const std::string& label) {
        Array want(0), got(0);
        {
            const EnvGuard g(env_name, "0");
            want = indexer_local_shortlist(shards, topk, first_id, cone);
            mx::eval(want);
        }
        {
            const EnvGuard g(env_name, nullptr);
            got = indexer_local_shortlist(shards, topk, first_id, cone);
            mx::eval(got);
        }
        require_same(got, want, label);
    };

    // Build u32 keys with controllable candidate count (4096 vs 4097), +4B unaligned offset,
    // non-multiple-of-4 tail sizes (covering both low-SRAM FAST and CAPTURE thresholds), and special ranks.
    for (int offset : {0, 1}) {
        for (int candidates : {4096, 4097}) {
            for (int size : {8193, 32769, 32770, 32771, 65536}) {
                constexpr int topk = 2048;
                std::vector<uint32_t> raw(static_cast<size_t>(size + offset));
                for (int i = 0; i < size; ++i) {
                    raw[static_cast<size_t>(offset + i)] = (0x9000u << 16) | static_cast<uint32_t>(i & 0xffff);
                }
                for (int i = 0; i < candidates; ++i) {
                    const int col = (i * 37 + 509) % size;
                    const uint32_t rank = i < topk - 3 ? 0x7fffu : 0x8001u;
                    raw[static_cast<size_t>(offset + col)] = (rank << 16) | static_cast<uint32_t>(col & 0xffff);
                }
                const Array flat(raw.begin(), {size + offset}, mx::uint32);
                const Array shard = mx::reshape(mx::slice(flat, {offset}, {offset + size}), {1, size});
                mx::eval(shard);
                require_true(shard.flags().row_contiguous, "shortlist u32 view must be row_contiguous");
                const std::string tag = "shortlist u32 size=" + std::to_string(size) +
                    " off=" + std::to_string(offset * 4) + "B cand=" + std::to_string(candidates);
                compare(std::span(&shard, 1), topk, 12345, false, tag);
                compare(std::span(&shard, 1), topk, 0, true, tag + " cone");
            }
        }
    }

    // Multi-shard u32 (16 shards, mixed sizes including size <= topk, size % 4 != 0, and +4B offset).
    {
        constexpr int rows = 4;
        constexpr int topk = 512;
        const std::array<int, 16> sizes{
            256, 512, 513, 514, 515, 1025, 2047, 4099,
            8193, 12345, 16384, 20001, 30002, 40003, 50000, 65536
        };
        std::vector<Array> shards;
        shards.reserve(sizes.size());
        uint32_t rng = 0x13579bdfu;
        for (size_t s = 0; s < sizes.size(); ++s) {
            const int n = sizes[s];
            const int off = static_cast<int>(s & 1u);
            std::vector<uint32_t> buf(static_cast<size_t>(rows * n + off));
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < n; ++c) {
                    rng = rng * 1664525u + 1013904223u;
                    const uint32_t rk = (rng >> 16) & 0xffffu;
                    buf[static_cast<size_t>(off + r * n + c)] = (rk << 16) | static_cast<uint32_t>(c & 0xffff);
                }
            }
            const Array flat(buf.begin(), {rows * n + off}, mx::uint32);
            shards.push_back(mx::reshape(mx::slice(flat, {off}, {off + rows * n}), {rows, n}));
        }
        mx::eval(shards);
        compare(shards, topk, 65536, false, "shortlist 16-shard mixed u32");
    }

    // Special ranks (-Inf, qNaN, +Inf, max rank 0xffff at pos=65535) and all-equal dense-tie fallback.
    {
        constexpr int topk = 64;
        constexpr int size = 65536;
        std::vector<uint32_t> buf(static_cast<size_t>(size));
        for (int c = 0; c < size; ++c) {
            buf[static_cast<size_t>(c)] = (0xffffu << 16) | static_cast<uint32_t>(c);
        }
        // Inject +Inf (rank 0x007f), normal positive (0x4000), -0 (0x8000), -Inf (0xff80), NaN (0x0000, 0xffff).
        const std::array<uint32_t, 8> special_ranks{0x0000u, 0x003fu, 0x007fu, 0x3fffu, 0x8000u, 0xc000u, 0xff80u, 0xffffu};
        for (size_t i = 0; i < special_ranks.size(); ++i) {
            const int col = static_cast<int>(i * 97 + 13);
            buf[static_cast<size_t>(col)] = (special_ranks[i] << 16) | static_cast<uint32_t>(col);
        }
        const Array shard(buf.begin(), {1, size}, mx::uint32);
        mx::eval(shard);
        compare(std::span(&shard, 1), topk, 0, false, "shortlist u32 special ranks + pos=65535");
        compare(std::span(&shard, 1), topk, 0, true, "shortlist cone special ranks + -Inf/NaN");

        for (uint32_t rk : {0x0000u, 0x8000u, 0xffffu}) {
            std::vector<uint32_t> tie(4099);
            for (size_t i = 0; i < tie.size(); ++i) tie[i] = (rk << 16) | static_cast<uint32_t>(i);
            const Array tie_arr(tie.begin(), {1, static_cast<int>(tie.size())}, mx::uint32);
            mx::eval(tie_arr);
            compare(std::span(&tie_arr, 1), topk, 0, false, "shortlist u32 dense tie rk=" + std::to_string(rk));
            compare(std::span(&tie_arr, 1), topk, 0, true, "shortlist cone dense tie rk=" + std::to_string(rk));
        }
    }

    // Shortlist::u64: size <= topk, exact 4096/4097 capture boundary, dense-tie, and size > 65536 fallback.
    {
        constexpr int topk = 2048;
        for (int size : {1024, 2048, 8192, 65537}) {
            std::vector<uint64_t> vals(static_cast<size_t>(size));
            uint64_t rng = 0x2468ace13579bdf0ull ^ static_cast<uint64_t>(size);
            for (int i = 0; i < size; ++i) {
                rng = rng * 6364136223846793005ull + 1442695040888963407ull;
                const uint64_t rk = (rng >> 48) & 0xffffull;
                const uint64_t fill = (rk & 0x8000ull) == 0 ? 0xffffull : 0ull;
                vals[static_cast<size_t>(i)] = (rk << 48) | (fill << 32) | static_cast<uint64_t>(i);
            }
            const Array shard(vals.begin(), {1, size}, mx::uint64);
            mx::eval(shard);
            compare(std::span(&shard, 1), topk, 0, false, "shortlist u64 size=" + std::to_string(size));
        }
        for (int candidates : {4096, 4097}) {
            for (int size : {8192, 65536}) {
                std::vector<uint64_t> vals(static_cast<size_t>(size));
                for (int i = 0; i < size; ++i) {
                    vals[static_cast<size_t>(i)] = (0x9000ull << 48) | static_cast<uint64_t>(i);
                }
                for (int i = 0; i < candidates; ++i) {
                    const int col = (i * 37 + 19) % size;
                    const uint64_t rk = i < topk - 2 ? 0x7fffull : 0x8001ull;
                    vals[static_cast<size_t>(col)] = (rk << 48) | static_cast<uint64_t>(col);
                }
                const Array shard(vals.begin(), {1, size}, mx::uint64);
                mx::eval(shard);
                compare(std::span(&shard, 1), topk, 0, false,
                        "shortlist u64 size=" + std::to_string(size) + " cand=" + std::to_string(candidates));
            }
        }
        // u64 dense-tie fallback.
        {
            constexpr int size = 8192;
            std::vector<uint64_t> vals(static_cast<size_t>(size));
            for (int i = 0; i < size; ++i) vals[static_cast<size_t>(i)] = (0x8000ull << 48) | static_cast<uint64_t>(i);
            const Array shard(vals.begin(), {1, size}, mx::uint64);
            mx::eval(shard);
            compare(std::span(&shard, 1), topk, 0, false, "shortlist u64 dense tie");
        }
    }

    std::puts("[indexer nax] shortlist capture u32/u64/cone, +4B offset, 4096/4097 & >65536 fallback 0-ULP passed");
}

void bench_shortlist() {
    constexpr auto env_name = "VESPERFORGE_DSV41_SHORTLIST_CAPTURE";
    constexpr int topk = 2048;
    constexpr int abba_blocks = 8;
    constexpr int iters_per_sample = 6;

    enum class Dist { uniform, peaked, dense_tie };
    const auto dist_name = [](Dist d) -> const char* {
        switch (d) {
            case Dist::uniform: return "random-uniform";
            case Dist::peaked: return "realistic-peaked";
            case Dist::dense_tie: return "dense-tie";
        }
        return "";
    };
    const auto make_rank = [](Dist d, uint32_t& rng, int col) -> uint32_t {
        rng = rng * 1664525u + 1013904223u;
        if (d == Dist::dense_tie) return 0x4200u;
        if (d == Dist::uniform) return (rng >> 16) & 0xffffu;
        // Realistic peaked: ~3% strong tokens near 0x2000..0x3eff, bulk around 0x7800..0x87ff.
        if (((rng >> 8) & 31u) == 0u) return 0x2000u + ((rng >> 16) & 0x1fffu);
        return 0x7800u + (((rng >> 16) ^ static_cast<uint32_t>(col & 0xff)) & 0x0fffu);
    };

    struct BenchCase {
        const char* name;
        int shards;
        int width;
        bool u64;
    };
    const std::array<BenchCase, 5> cases{{
        {"1M_16x65536_u32", 16, 65536, false},
        {"200K_4x50000_u32", 4, 50000, false},
        {"u64_merge_4096", 1, 4096, true},
        {"u64_merge_8192", 1, 8192, true},
        {"u64_merge_32768", 1, 32768, true},
    }};

    std::puts("case,q,dist,stock_ms,capture_ms,speedup_pct,delta_peak_bytes");
    for (const auto& bc : cases) {
        for (int q : {1, 4, 16}) {
            for (Dist d : {Dist::uniform, Dist::peaked, Dist::dense_tie}) {
                std::vector<Array> shards;
                shards.reserve(static_cast<size_t>(bc.shards));
                uint32_t rng = 0x9e3779b9u ^ static_cast<uint32_t>(q * 131 + bc.width);
                for (int s = 0; s < bc.shards; ++s) {
                    if (bc.u64) {
                        std::vector<uint64_t> buf(static_cast<size_t>(q * bc.width));
                        for (int r = 0; r < q; ++r) {
                            for (int c = 0; c < bc.width; ++c) {
                                const uint64_t rk = make_rank(d, rng, c);
                                const uint64_t fill = (rk & 0x8000ull) == 0 ? 0xffffull : 0ull;
                                buf[static_cast<size_t>(r * bc.width + c)] =
                                    (rk << 48) | (fill << 32) | static_cast<uint64_t>(c);
                            }
                        }
                        shards.emplace_back(buf.begin(), mx::Shape{q, bc.width}, mx::uint64);
                    } else {
                        std::vector<uint32_t> buf(static_cast<size_t>(q * bc.width));
                        for (int r = 0; r < q; ++r) {
                            for (int c = 0; c < bc.width; ++c) {
                                const uint32_t rk = make_rank(d, rng, c);
                                buf[static_cast<size_t>(r * bc.width + c)] =
                                    (rk << 16) | static_cast<uint32_t>(c & 0xffff);
                            }
                        }
                        shards.emplace_back(buf.begin(), mx::Shape{q, bc.width}, mx::uint32);
                    }
                }
                mx::eval(shards);
                mx::synchronize();

                // Verify 0-ULP parity first.
                {
                    Array want(0), got(0);
                    {
                        const EnvGuard g(env_name, "0");
                        want = indexer_local_shortlist(shards, topk, 0, false);
                        mx::eval(want);
                    }
                    {
                        const EnvGuard g(env_name, "1");
                        got = indexer_local_shortlist(shards, topk, 0, false);
                        mx::eval(got);
                    }
                    require_same(got, want, std::string(bc.name) + " q=" + std::to_string(q) + " " + dist_name(d));
                }
                mx::synchronize();

                // Measure isolated peak memory for stock vs capture after releasing previous outputs.
                auto measure_peak = [&](const char* val) -> size_t {
                    mx::synchronize();
                    mx::reset_peak_memory();
                    {
                        const EnvGuard g(env_name, val);
                        Array out = indexer_local_shortlist(shards, topk, 0, false);
                        mx::eval(out);
                        mx::synchronize();
                    }
                    mx::synchronize();
                    return mx::get_peak_memory();
                };
                const size_t peak_stock = measure_peak("0");
                const size_t peak_capture = measure_peak("1");
                const int64_t delta_peak = static_cast<int64_t>(peak_capture) - static_cast<int64_t>(peak_stock);

                auto time_one = [&](bool capture) -> double {
                    const EnvGuard g(env_name, capture ? "1" : "0");
                    mx::synchronize();
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int it = 0; it < iters_per_sample; ++it) {
                        Array out = indexer_local_shortlist(shards, topk, 0, false);
                        mx::eval(out);
                    }
                    mx::synchronize();
                    const auto t1 = std::chrono::steady_clock::now();
                    return std::chrono::duration<double, std::milli>(t1 - t0).count() /
                           static_cast<double>(iters_per_sample);
                };

                // Warmup both PSOs.
                time_one(false);
                time_one(true);

                std::vector<double> stock_ms, cap_ms;
                stock_ms.reserve(abba_blocks * 2);
                cap_ms.reserve(abba_blocks * 2);
                for (int b = 0; b < abba_blocks; ++b) {
                    stock_ms.push_back(time_one(false));
                    cap_ms.push_back(time_one(true));
                    cap_ms.push_back(time_one(true));
                    stock_ms.push_back(time_one(false));
                }
                std::sort(stock_ms.begin(), stock_ms.end());
                std::sort(cap_ms.begin(), cap_ms.end());
                const double med_s = 0.5 * (stock_ms[stock_ms.size() / 2 - 1] + stock_ms[stock_ms.size() / 2]);
                const double med_c = 0.5 * (cap_ms[cap_ms.size() / 2 - 1] + cap_ms[cap_ms.size() / 2]);
                const double speedup_pct = ((med_s - med_c) / med_s) * 100.0;
                std::printf("%s,%d,%s,%.4f,%.4f,%+.2f%%,%lld\n",
                            bc.name, q, dist_name(d), med_s, med_c, speedup_pct,
                            static_cast<long long>(delta_peak));
                std::fflush(stdout);
            }
        }
    }
}

void test_ordered_shard_merge_and_fused_ranked_ids() {
    constexpr auto env_merge = "VESPERFORGE_DSV41_ORDERED_SHARD_MERGE";
    constexpr auto env_fused = "VESPERFORGE_DSV41_FUSED_RANKED_IDS";
    constexpr auto env_stock = "VESPERFORGE_DSV41_STOCK_INDEXER";
    constexpr auto env_cap = "VESPERFORGE_DSV41_SHORTLIST_CAPTURE";

    const auto make_u32_shards = [](int rows, int visible, uint32_t seed, bool dense_tie, bool special) {
        const int chunk = indexer_shard_width(rows);
        std::vector<Array> shards;
        uint32_t rng = seed;
        for (int k0 = 0; k0 < visible; k0 += chunk) {
            const int kn = std::min(chunk, visible - k0);
            std::vector<uint32_t> buf(static_cast<size_t>(rows) * static_cast<size_t>(kn));
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < kn; ++c) {
                    uint32_t rk = 0;
                    if (dense_tie) {
                        rk = 0x4200u;
                    } else {
                        rng = rng * 1664525u + 1013904223u;
                        if (((rng >> 8) & 31u) == 0u) {
                            rk = 0x2000u + ((rng >> 16) & 0x1fffu);
                        } else {
                            rk = 0x7800u + ((rng >> 16) & 0x0fffu);
                        }
                    }
                    if (special && (c % 997 == 0)) {
                        constexpr std::array<uint32_t, 8> kSpec{
                            0x0000u, 0x003fu, 0x007fu, 0x3fffu, 0x8000u, 0xc000u, 0xff80u, 0xffffu};
                        rk = kSpec[static_cast<size_t>((r + c) & 7)];
                    }
                    buf[static_cast<size_t>(r) * static_cast<size_t>(kn) + static_cast<size_t>(c)] =
                        (rk << 16) | static_cast<uint32_t>(c & 0xffff);
                }
            }
            shards.emplace_back(buf.begin(), mx::Shape{rows, kn}, mx::uint32);
        }
        mx::eval(shards);
        return shards;
    };

    const auto check_shards_parity = [&](const std::vector<Array>& shards, int topk, const std::string& label) {
        Array want(0), got(0), stock(0);
        {
            const EnvGuard g1(env_merge, "0");
            const EnvGuard g2(env_fused, "0");
            want = select_indexer_shards(shards, topk);
            mx::eval(want);
        }
        {
            const EnvGuard g1(env_merge, "1");
            const EnvGuard g2(env_fused, "1");
            got = select_indexer_shards(shards, topk);
            mx::eval(got);
        }
        require_same(got, want, label + " fused_vs_legacy");
        {
            const EnvGuard g(env_stock, "1");
            stock = select_indexer_shards(shards, topk);
            mx::eval(stock);
        }
        require_same(stock, want, label + " stock_control");
    };

    // 1. Multi-row x multi-visible shard merge parity (single-level and recursive >16 shards).
    for (int rows : {1, 2, 4, 8, 16, 32, 63}) {
        for (int visible : {65537, 102400, 262144, 262145}) {
            if (rows == 63 && visible == 262145) continue;
            auto shards = make_u32_shards(rows, visible, 0x359001u ^ static_cast<uint32_t>(rows * 31 + visible),
                                          false, rows == 4);
            check_shards_parity(shards, 2048,
                                "shards r=" + std::to_string(rows) + " vis=" + std::to_string(visible));
        }
    }
    for (int rows : {1, 4, 16}) {
        for (int visible : {524288, 524289}) {
            auto shards = make_u32_shards(rows, visible, 0x359101u ^ static_cast<uint32_t>(rows * 17 + visible),
                                          false, visible == 524289);
            check_shards_parity(shards, 2048,
                                "shards_1M r=" + std::to_string(rows) + " vis=" + std::to_string(visible));
        }
    }
    // Dense-tie and small topk values across multi-shard merge.
    for (int topk : {1, 7, 512, 2047, 2048}) {
        auto shards = make_u32_shards(2, 102400, 0x359201u + static_cast<uint32_t>(topk), topk == 512, true);
        check_shards_parity(shards, topk, "shards topk=" + std::to_string(topk));
    }
    // Fewer valid tokens than topk (visible < topk across 2 shards so legacy argpartition also has > topk inputs).
    {
        auto s0 = make_u32_shards(3, 257, 0x359301u, false, true);
        auto s1 = make_u32_shards(3, 256, 0x359302u, false, true);
        std::vector<Array> two_shards{std::move(s0[0]), std::move(s1[0])};
        check_shards_parity(two_shards, 2048, "shards visible_lt_topk");
    }

    // 2. Shortlist::u64 +8B offset, odd lengths, 4096..65536 capture range, dense-tie, and >65536 fallback.
    {
        constexpr int topk = 2048;
        for (int offset : {0, 1}) {
            for (int size : {4096, 4097, 8193, 16385, 32769, 65535, 65537}) {
                std::vector<uint64_t> raw(static_cast<size_t>(size + offset));
                uint64_t rng = 0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(size * 13 + offset);
                for (int i = 0; i < size; ++i) {
                    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
                    const uint64_t rk = (rng >> 48) & 0xffffull;
                    const uint64_t fill = (rk & 0x8000ull) == 0 ? 0xffffull : 0ull;
                    raw[static_cast<size_t>(offset + i)] = (rk << 48) | (fill << 32) | static_cast<uint64_t>(i);
                }
                const Array flat(raw.begin(), {size + offset}, mx::uint64);
                const Array shard = mx::reshape(mx::slice(flat, {offset}, {offset + size}), {1, size});
                mx::eval(shard);
                require_true(shard.flags().row_contiguous, "u64 offset view must be row_contiguous");
                Array want(0), got(0);
                {
                    const EnvGuard g(env_cap, "0");
                    want = indexer_local_shortlist(std::span(&shard, 1), topk, 0, false);
                    mx::eval(want);
                }
                {
                    const EnvGuard g(env_cap, "1");
                    got = indexer_local_shortlist(std::span(&shard, 1), topk, 0, false);
                    mx::eval(got);
                }
                require_same(got, want, "u64_vec2 size=" + std::to_string(size) +
                             " off=" + std::to_string(offset * 8) + "B");
            }
        }
    }

    // 3. Direct indexer_ranked_token_ids boundary & adversarial tests:
    //    - topk in {1, 7, 512, 2047, 2048} (<8 constant-address-space keys when rows=1, topk in {1, 7})
    //    - sorted fast path vs unsorted bitonic fallback
    //    - special floats (+inf, -inf, +0, -0, qNaN, -qNaN, sNaN, subnormal)
    //    - 0xfffffffeu (~0ul) and 0xffffffffu (valid token_id 0x7fffffff) boundary with non-pow2 topk
    //    - rows=0 / topk=0 early exit and ENV=0 fallback
    {
        const auto encode_f32_key = [](float score, uint32_t token_id) -> uint64_t {
            uint32_t bits = 0;
            std::memcpy(&bits, &score, sizeof(bits));
            const uint32_t ordered = (bits & 0x80000000u) != 0u ? ~bits : (bits ^ 0x80000000u);
            const uint32_t rank = ~ordered;
            return (static_cast<uint64_t>(rank) << 32) | static_cast<uint64_t>(token_id);
        };
        const auto check_ranked = [&](const Array& sel, int topk, const std::string& label) {
            Array want(0), got(0);
            {
                const EnvGuard g(env_fused, "0");
                want = indexer_ranked_token_ids(sel, topk);
                mx::eval(want);
            }
            {
                const EnvGuard g(env_fused, "1");
                got = indexer_ranked_token_ids(sel, topk);
                mx::eval(got);
            }
            require_same(got, want, label);
        };

        const float pos_inf = std::numeric_limits<float>::infinity();
        const float neg_inf = -std::numeric_limits<float>::infinity();
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float neg_qnan = -std::numeric_limits<float>::quiet_NaN();
        const float snan = std::numeric_limits<float>::signaling_NaN();
        const std::array<float, 10> spec_scores{
            1.5f, 0.0f, -0.0f, -2.5f, pos_inf, neg_inf, qnan, neg_qnan, snan, 1e-40f};

        for (int rows : {1, 2, 7, 16}) {
            for (int topk : {1, 7, 512, 2047, 2048}) {
                for (bool unsorted : {false, true}) {
                    std::vector<uint64_t> keys(static_cast<size_t>(rows) * static_cast<size_t>(topk));
                    uint32_t rng = 0x55aa1234u ^ static_cast<uint32_t>(rows * 97 + topk * 13 + (unsorted ? 1 : 0));
                    for (int r = 0; r < rows; ++r) {
                        for (int c = 0; c < topk; ++c) {
                            const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(topk) + static_cast<size_t>(c);
                            const uint32_t tid = unsorted
                                ? static_cast<uint32_t>((topk - 1 - c) * 3 + (r & 1))
                                : static_cast<uint32_t>(c * 2 + 1);
                            if (c == topk - 1 && topk >= 7) {
                                // ~0ul -> packed 0xfffffffeu (invalid, must map to -1)
                                keys[idx] = ~0ull;
                            } else if (c == 0 && unsorted && topk >= 7) {
                                // valid token_id 0x7fffffff -> packed 0xffffffffu (boundary against padding)
                                keys[idx] = encode_f32_key(3.0f, 0x7fffffffu);
                            } else if (c < static_cast<int>(spec_scores.size())) {
                                keys[idx] = encode_f32_key(spec_scores[static_cast<size_t>(c)], tid);
                            } else {
                                rng = rng * 1664525u + 1013904223u;
                                const float s = static_cast<float>(static_cast<int32_t>(rng)) * 1e-8f;
                                keys[idx] = encode_f32_key(s, tid);
                            }
                        }
                    }
                    const Array sel(keys.begin(), {rows, topk}, mx::uint64);
                    mx::eval(sel);
                    check_ranked(sel, topk,
                                 "ranked r=" + std::to_string(rows) + " k=" + std::to_string(topk) +
                                 (unsorted ? " unsorted" : " sorted"));
                }
            }
        }
        // Special boundary: rows=1, topk=1 with ~0ul and with 0x7fffffff valid.
        {
            const uint64_t k_pad = ~0ull;
            const Array a_pad(&k_pad, {1, 1}, mx::uint64);
            mx::eval(a_pad);
            check_ranked(a_pad, 1, "ranked topk=1 ~0ul");
            const uint64_t k_max = encode_f32_key(1.0f, 0x7fffffffu);
            const Array a_max(&k_max, {1, 1}, mx::uint64);
            mx::eval(a_max);
            check_ranked(a_max, 1, "ranked topk=1 0x7fffffff");
        }
        // rows=0 early exit.
        {
            const Array empty = mx::zeros({0, 16}, mx::uint64);
            const EnvGuard g(env_fused, "1");
            const Array out = indexer_ranked_token_ids(empty, 16);
            require_true(out.shape() == mx::Shape({0, 16}) && out.dtype() == mx::int32, "ranked rows=0 shape");
        }
    }

    std::puts("[indexer nax] ordered shard merge, u64 vec2 capture, and fused ranked token IDs 0-ULP passed");
}

void bench_shard_merge() {
    constexpr auto env_merge = "VESPERFORGE_DSV41_ORDERED_SHARD_MERGE";
    constexpr auto env_fused = "VESPERFORGE_DSV41_FUSED_RANKED_IDS";
    constexpr int topk = 2048;
    constexpr int abba_blocks = 8;
    constexpr int iters_per_sample = 6;

    std::puts("surface,rows,visible,shards,off_ms,on_ms,speedup_pct,delta_peak_bytes");
    for (int visible : {102400, 262144, 524288}) {
        for (int rows : {1, 2, 4, 8, 16}) {
            const int chunk = indexer_shard_width(rows);
            std::vector<Array> shards;
            uint32_t rng = 0x359b0001u ^ static_cast<uint32_t>(rows * 131 + visible);
            for (int k0 = 0; k0 < visible; k0 += chunk) {
                const int kn = std::min(chunk, visible - k0);
                std::vector<uint32_t> buf(static_cast<size_t>(rows) * static_cast<size_t>(kn));
                for (int r = 0; r < rows; ++r) {
                    for (int c = 0; c < kn; ++c) {
                        rng = rng * 1664525u + 1013904223u;
                        const uint32_t rk = (((rng >> 8) & 31u) == 0u)
                            ? (0x2000u + ((rng >> 16) & 0x1fffu))
                            : (0x7800u + (((rng >> 16) ^ static_cast<uint32_t>(c & 0xff)) & 0x0fffu));
                        buf[static_cast<size_t>(r) * static_cast<size_t>(kn) + static_cast<size_t>(c)] =
                            (rk << 16) | static_cast<uint32_t>(c & 0xffff);
                    }
                }
                shards.emplace_back(buf.begin(), mx::Shape{rows, kn}, mx::uint32);
            }
            mx::eval(shards);
            mx::synchronize();

            // 0-ULP parity check.
            {
                Array want(0), got(0);
                {
                    const EnvGuard g1(env_merge, "0");
                    const EnvGuard g2(env_fused, "0");
                    want = select_indexer_shards(shards, topk);
                    mx::eval(want);
                }
                {
                    const EnvGuard g1(env_merge, "1");
                    const EnvGuard g2(env_fused, "1");
                    got = select_indexer_shards(shards, topk);
                    mx::eval(got);
                }
                require_same(got, want, "bench_shard_merge r=" + std::to_string(rows) +
                             " vis=" + std::to_string(visible));
            }
            mx::synchronize();

            auto measure_peak = [&](const char* val) -> size_t {
                mx::synchronize();
                mx::reset_peak_memory();
                {
                    const EnvGuard g1(env_merge, val);
                    const EnvGuard g2(env_fused, val);
                    Array out = select_indexer_shards(shards, topk);
                    mx::eval(out);
                    mx::synchronize();
                }
                mx::synchronize();
                return mx::get_peak_memory();
            };
            const size_t peak_off = measure_peak("0");
            const size_t peak_on = measure_peak("1");
            const int64_t delta_peak = static_cast<int64_t>(peak_on) - static_cast<int64_t>(peak_off);

            auto time_one = [&](bool on) -> double {
                const EnvGuard g1(env_merge, on ? "1" : "0");
                const EnvGuard g2(env_fused, on ? "1" : "0");
                mx::synchronize();
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters_per_sample; ++it) {
                    Array out = select_indexer_shards(shards, topk);
                    mx::eval(out);
                }
                mx::synchronize();
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::milli>(t1 - t0).count() /
                       static_cast<double>(iters_per_sample);
            };

            time_one(false);
            time_one(true);
            std::vector<double> off_ms, on_ms;
            off_ms.reserve(abba_blocks * 2);
            on_ms.reserve(abba_blocks * 2);
            for (int b = 0; b < abba_blocks; ++b) {
                off_ms.push_back(time_one(false));
                on_ms.push_back(time_one(true));
                on_ms.push_back(time_one(true));
                off_ms.push_back(time_one(false));
            }
            std::sort(off_ms.begin(), off_ms.end());
            std::sort(on_ms.begin(), on_ms.end());
            const double med_off = 0.5 * (off_ms[off_ms.size() / 2 - 1] + off_ms[off_ms.size() / 2]);
            const double med_on = 0.5 * (on_ms[on_ms.size() / 2 - 1] + on_ms[on_ms.size() / 2]);
            const double speedup_pct = ((med_off - med_on) / med_off) * 100.0;
            std::printf("select_indexer_shards,%d,%d,%zu,%.4f,%.4f,%+.2f%%,%lld\n",
                        rows, visible, shards.size(), med_off, med_on, speedup_pct,
                        static_cast<long long>(delta_peak));
            std::fflush(stdout);
        }
    }

    // Also measure select_indexer_blocks (L20) on rows in {1, 4, 16} x visible in {102400, 262144}.
    {
        auto cfg = Config::production_40();
        for (int visible : {102400, 262144}) {
            auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({visible, kDim}, mx::bfloat16, 0x359c01u + visible, 0.7f),
                                                    kGroup);
            mx::eval(packed);
            for (int rows : {1, 4, 16}) {
                auto iq = synth_array({rows, kHeads, kDim}, mx::bfloat16, 0x359d01u + rows, 0.7f);
                auto iw = synth_array({rows, kHeads}, mx::bfloat16, 0x359e01u + rows, 0.7f);
                auto mask = mx::zeros({1, 1}, mx::uint32);
                mx::eval(iq, iw, mask);
                mx::synchronize();
                const int start = visible * 2 - rows;

                // 0-ULP parity check.
                {
                    Array want_tk(0), want_mk(0), got_tk(0), got_mk(0);
                    {
                        const EnvGuard g1(env_merge, "0");
                        const EnvGuard g2(env_fused, "0");
                        auto s = select_indexer_blocks(iq, iw, packed, mask, start, 2, cfg, false);
                        want_tk = std::move(s.topk);
                        want_mk = std::move(s.mask);
                        mx::eval(want_tk, want_mk);
                    }
                    {
                        const EnvGuard g1(env_merge, "1");
                        const EnvGuard g2(env_fused, "1");
                        auto s = select_indexer_blocks(iq, iw, packed, mask, start, 2, cfg, false);
                        got_tk = std::move(s.topk);
                        got_mk = std::move(s.mask);
                        mx::eval(got_tk, got_mk);
                    }
                    require_same(got_tk, want_tk, "bench_blocks topk r=" + std::to_string(rows));
                    require_same(got_mk, want_mk, "bench_blocks mask r=" + std::to_string(rows));
                }
                mx::synchronize();

                auto measure_peak = [&](const char* val) -> size_t {
                    mx::synchronize();
                    mx::reset_peak_memory();
                    {
                        const EnvGuard g1(env_merge, val);
                        const EnvGuard g2(env_fused, val);
                        auto s = select_indexer_blocks(iq, iw, packed, mask, start, 2, cfg, false);
                        mx::eval(s.topk, s.mask);
                        mx::synchronize();
                    }
                    mx::synchronize();
                    return mx::get_peak_memory();
                };
                const size_t peak_off = measure_peak("0");
                const size_t peak_on = measure_peak("1");
                const int64_t delta_peak = static_cast<int64_t>(peak_on) - static_cast<int64_t>(peak_off);

                auto time_one = [&](bool on) -> double {
                    const EnvGuard g1(env_merge, on ? "1" : "0");
                    const EnvGuard g2(env_fused, on ? "1" : "0");
                    mx::synchronize();
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int it = 0; it < 4; ++it) {
                        auto s = select_indexer_blocks(iq, iw, packed, mask, start, 2, cfg, false);
                        mx::eval(s.topk, s.mask);
                    }
                    mx::synchronize();
                    const auto t1 = std::chrono::steady_clock::now();
                    return std::chrono::duration<double, std::milli>(t1 - t0).count() / 4.0;
                };
                time_one(false);
                time_one(true);
                std::vector<double> off_ms, on_ms;
                off_ms.reserve(abba_blocks * 2);
                on_ms.reserve(abba_blocks * 2);
                for (int b = 0; b < abba_blocks; ++b) {
                    off_ms.push_back(time_one(false));
                    on_ms.push_back(time_one(true));
                    on_ms.push_back(time_one(true));
                    off_ms.push_back(time_one(false));
                }
                std::sort(off_ms.begin(), off_ms.end());
                std::sort(on_ms.begin(), on_ms.end());
                const double med_off = 0.5 * (off_ms[off_ms.size() / 2 - 1] + off_ms[off_ms.size() / 2]);
                const double med_on = 0.5 * (on_ms[on_ms.size() / 2 - 1] + on_ms[on_ms.size() / 2]);
                const double speedup_pct = ((med_off - med_on) / med_off) * 100.0;
                std::printf("select_indexer_blocks,%d,%d,%d,%.4f,%.4f,%+.2f%%,%lld\n",
                            rows, visible, (visible + indexer_shard_width(rows) - 1) / indexer_shard_width(rows),
                            med_off, med_on, speedup_pct, static_cast<long long>(delta_peak));
                std::fflush(stdout);
            }
        }
    }
}

void test_select_topk_fused_parity() {
    const char* env_fast = "VESPERFORGE_DSV41_FAST_SELECT_TOPK";
    const char* env_refine = "VESPERFORGE_DSV41_SELECT_TOPK_REFINE_BIN";
    const char* env_seg = "VESPERFORGE_DSV41_SELECT_TOPK_SEG_MODE";
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float neg_inf = -std::numeric_limits<float>::infinity();
    float pos_qnan = 0.0f;
    float neg_qnan = 0.0f;
    const uint32_t pos_qnan_bits = 0x7FC00000u;
    const uint32_t neg_qnan_bits = 0xFFC00000u;
    std::memcpy(&pos_qnan, &pos_qnan_bits, sizeof(float));
    std::memcpy(&neg_qnan, &neg_qnan_bits, sizeof(float));

    // 0. Core-count segmented routing unit test (gpu_cores in {20, 80} x mode in {0, 1, -1}).
    {
        for (const int cores : {20, 80}) {
            for (const char* mode_str : {"0", "1", static_cast<const char*>(nullptr)}) {
                const EnvGuard g_seg(env_seg, mode_str);
                const bool wide = (mode_str && std::string_view(mode_str) == "1") ||
                                  (!mode_str && cores > 32);
                require_true(select_topk_num_segs(1, 65536, cores) == 1, "num_segs w<=65536");
                require_true(select_topk_num_segs(2, 65536, cores) == 1, "num_segs q=2 w<=65536");
                if (!wide) {
                    require_true(select_topk_num_segs(1, 200000, cores) == 16, "narrow q=1 w=200k");
                    require_true(select_topk_num_segs(2, 1000000, cores) == 16, "narrow q=2 w=1M");
                    require_true(select_topk_num_segs(4, 200000, cores) == 8, "narrow q=4 w=200k");
                    require_true(select_topk_num_segs(4, 1000000, cores) == 8, "narrow q=4 w=1M");
                    require_true(select_topk_num_segs(8, 200000, cores) == 1, "narrow q=8 w=200k");
                    require_true(select_topk_num_segs(8, 1000000, cores) == 1, "narrow q=8 w=1M");
                    require_true(select_topk_num_segs(16, 1000000, cores) == 1, "narrow q=16 w=1M");
                } else {
                    require_true(select_topk_num_segs(1, 100000, cores) == 16, "wide q=1 w=100k");
                    require_true(select_topk_num_segs(1, 200000, cores) == 32, "wide q=1 w=200k");
                    require_true(select_topk_num_segs(2, 1000000, cores) == 32, "wide q=2 w=1M");
                    require_true(select_topk_num_segs(4, 100000, cores) == 16, "wide q=4 w=100k");
                    require_true(select_topk_num_segs(4, 1000000, cores) == 16, "wide q=4 w=1M");
                    require_true(select_topk_num_segs(8, 131072, cores) == 1, "wide q=8 w=131072");
                    require_true(select_topk_num_segs(8, 200000, cores) == 8, "wide q=8 w=200k");
                    require_true(select_topk_num_segs(8, 1000000, cores) == 16, "wide q=8 w=1M span promote");
                    require_true(select_topk_num_segs(16, 1000000, cores) == 1, "wide q=16 w=1M");
                }
            }
        }
    }

    auto run_select = [&](const Array& scores, const Array& keys, int k, bool fast,
                          const char* refine_val = nullptr, const char* seg_val = nullptr) -> Array {
        const EnvGuard g_fast(env_fast, fast ? "1" : "0");
        const EnvGuard g_refine(env_refine, refine_val);
        const EnvGuard g_seg(env_seg, seg_val);
        auto out = select_topk_gpu(scores, keys, k);
        mx::eval(out);
        return out;
    };

    auto check_pair = [&](const Array& scores, const Array& keys, int k, const std::string& label,
                          const char* refine_val = nullptr, const char* seg_val = nullptr) {
        const auto want = run_select(scores, keys, k, false);
        const auto got = run_select(scores, keys, k, true, refine_val, seg_val);
        require_same(got, want, label);
    };

    auto check_three_modes = [&](const Array& scores, const Array& keys, int k, const std::string& label) {
        const auto want = run_select(scores, keys, k, false);
        require_same(run_select(scores, keys, k, true, "1", "0"), want, label + " seg0");
        require_same(run_select(scores, keys, k, true, "1", "1"), want, label + " seg1");
        require_same(run_select(scores, keys, k, true, "0", "0"), want, label + " ref0");
    };

    int cases = 0;
    // 1. Matrix across single-TG and multi-TG segmented paths with uniform, heavy-hi32-tie,
    //    all-equal 64-bit, arbitrary 64-bit lo32 tie-break, and special float scores (-inf/NaN/-0.0).
    for (const int q_len : {1, 2, 4, 16}) {
        for (const int width : {2049, 16384, 65536, 200000, 262144, 1000000}) {
            // Skip q_len=16 x 1M for all-variant matrix to keep parity suite runtime concise,
            // while still testing q_len=16 at 1M with arbitrary keys + overflow.
            const bool big_16 = (q_len == 16 && width >= 200000);
            const size_t total = static_cast<size_t>(q_len) * static_cast<size_t>(width);

            // Variant A: standard score_to_sort_key with special float values (-inf, NaN, -0.0, +inf).
            {
                std::vector<float> s_host(total);
                std::vector<uint64_t> k_host(total);
                uint32_t x = 0xD6070001u ^ static_cast<uint32_t>(q_len * 31 + width);
                for (int r = 0; r < q_len; ++r) {
                    for (int c = 0; c < width; ++c) {
                        x = x * 1664525u + 1013904223u;
                        float s = static_cast<float>(static_cast<int32_t>(x)) * (1.0f / 2147483648.0f);
                        if (c == 0) s = pos_inf;
                        else if (c == 1) s = neg_inf;
                        else if (c == 2) s = pos_qnan;
                        else if (c == 3) s = neg_qnan;
                        else if (c == 4) s = -0.0f;
                        else if (c == 5) s = 0.0f;
                        else if ((c & 1023) == 17) s = neg_inf;
                        const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(width) + static_cast<size_t>(c);
                        s_host[idx] = s;
                        k_host[idx] = score_to_sort_key_cpu(s, static_cast<uint32_t>(c));
                    }
                }
                Array sc(s_host.data(), {q_len, width}, mx::float32);
                Array ky(k_host.data(), {q_len, width}, mx::uint64);
                mx::eval(sc, ky);
                for (const int k : {1, 37, 2048}) {
                    if (big_16 && k == 37) continue;
                    check_pair(sc, ky, k,
                               "select_topk std q=" + std::to_string(q_len) + " w=" + std::to_string(width) +
                                   " k=" + std::to_string(k));
                    ++cases;
                }
            }

            if (big_16 && width != 1000000) continue;

            // Variant B: heavy high-32-bit ties triggering overflow fallback + arbitrary low-32-bit tie-break.
            {
                std::vector<float> s_host(total, 1.0f);
                std::vector<uint64_t> k_host(total);
                uint32_t x = 0xD6070002u ^ static_cast<uint32_t>(q_len * 17 + width);
                for (int r = 0; r < q_len; ++r) {
                    const uint64_t shared_hi = (r % 2 == 0) ? (0x3F800000ull << 32) : 0ull;
                    for (int c = 0; c < width; ++c) {
                        x = x * 1664525u + 1013904223u;
                        uint64_t kv = shared_hi | static_cast<uint64_t>(x ^ (x >> 11));
                        if (c == 7) kv = 0ull;
                        else if (c == 9) kv = ~0ull;
                        else if ((c & 7) == 0) kv = shared_hi | 0x00001234ull;
                        const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(width) + static_cast<size_t>(c);
                        if ((c & 63) == 13) s_host[idx] = neg_inf;
                        else if ((c & 63) == 29) s_host[idx] = pos_qnan;
                        else if ((c & 63) == 31) s_host[idx] = -0.0f;
                        k_host[idx] = kv;
                    }
                }
                Array sc(s_host.data(), {q_len, width}, mx::float32);
                Array ky(k_host.data(), {q_len, width}, mx::uint64);
                mx::eval(sc, ky);
                check_pair(sc, ky, 2048,
                           "select_topk hi32_tie q=" + std::to_string(q_len) + " w=" + std::to_string(width));
                ++cases;
            }

            // Variant C: all-equal 64-bit keys (exact 64-bit tie overflow -> smallest col indices).
            if (!big_16 || width == 1000000) {
                Array sc = mx::full({q_len, width}, 0.5f, mx::float32);
                Array ky = mx::full({q_len, width}, uint64_t{0x55AA55AA12345678ull}, mx::uint64);
                mx::eval(sc, ky);
                check_pair(sc, ky, 2048,
                           "select_topk all_equal q=" + std::to_string(q_len) + " w=" + std::to_string(width));
                ++cases;
            }
        }
    }

    // 2. Non-contiguous slices (including non-16B-aligned offsets and non-multiple-of-4 widths).
    for (const auto& [q_len, full_w, off, sub_w] : std::array<std::tuple<int, int, int, int>, 4>{{
             {4, 16500, 17, 16384},
             {2, 70000, 31, 66000},
             {2, 200100, 3, 200003},
             {1, 65600, 1, 65535},
         }}) {
        auto sc_full = synth_array({q_len, full_w}, mx::float32, 0xD60700A1u + sub_w, 1.0f);
        std::vector<uint64_t> k_host(static_cast<size_t>(q_len) * static_cast<size_t>(full_w));
        uint32_t x = 0xD60700B1u + static_cast<uint32_t>(sub_w);
        for (auto& v : k_host) {
            x = x * 1664525u + 1013904223u;
            v = (static_cast<uint64_t>(x) << 32) | static_cast<uint64_t>(x ^ 0xA5A5A5A5u);
        }
        Array ky_full(k_host.data(), {q_len, full_w}, mx::uint64);
        mx::eval(sc_full, ky_full);
        Array sc_slice = mx::slice(sc_full, {0, off}, {q_len, off + sub_w});
        Array ky_slice = mx::slice(ky_full, {0, off}, {q_len, off + sub_w});
        check_three_modes(sc_slice, ky_slice, 2048,
                          "select_topk non_contig off=" + std::to_string(off) + " w=" + std::to_string(sub_w));
        cases += 3;
    }

    // 2b. Clustered score distributions [4.0, 4.99] and [2.0, 32.0] mixed with negatives/-Inf/+-0.0/+-qNaN
    //     across q_len in {1, 2, 4, 8} x width in {65536, 200000, 1000000} in SEG_MODE=0, SEG_MODE=1, REFINE_BIN=0.
    for (const int dist_id : {0, 1}) {
        for (const int q_len : {1, 2, 4, 8}) {
            for (const int width : {65536, 200000, 1000000}) {
                const size_t total = static_cast<size_t>(q_len) * static_cast<size_t>(width);
                std::vector<float> s_host(total);
                std::vector<uint64_t> k_host(total);
                uint32_t x = 0xD6300100u ^ static_cast<uint32_t>(dist_id * 997 + q_len * 37 + width);
                for (int r = 0; r < q_len; ++r) {
                    for (int c = 0; c < width; ++c) {
                        x = x * 1664525u + 1013904223u;
                        const float u = static_cast<float>(x >> 8) * (1.0f / 16777216.0f);
                        float s = (dist_id == 0) ? (4.0f + 0.99f * u) : (2.0f + 30.0f * u);
                        if ((c & 127) == 5) s = -s;
                        else if (c == 0) s = neg_inf;
                        else if (c == 1) s = pos_qnan;
                        else if (c == 2) s = neg_qnan;
                        else if (c == 3) s = -0.0f;
                        else if (c == 4) s = 0.0f;
                        else if ((c & 2047) == 19) s = neg_inf;
                        const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(width) + static_cast<size_t>(c);
                        s_host[idx] = s;
                        k_host[idx] = score_to_sort_key_cpu(s, static_cast<uint32_t>(c));
                    }
                }
                Array sc(s_host.data(), {q_len, width}, mx::float32);
                Array ky(k_host.data(), {q_len, width}, mx::uint64);
                mx::eval(sc, ky);
                check_three_modes(sc, ky, 2048,
                                  "select_topk clustered_" + std::to_string(dist_id) +
                                      " q=" + std::to_string(q_len) + " w=" + std::to_string(width));
                cases += 3;
            }
        }
    }

    // 2c. Coarse/dense region boundary values (+-1 neighborhood) and forced overflow paths under SEG_MODE=1 (num_segs=32).
    {
        constexpr std::array<uint32_t, 8> kBoundaries{
            0x00000000u, 0x36FFFFFFu, 0x37000000u, 0x44FFFFFFu,
            0x45000000u, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu,
        };
        for (const int width : {16384, 200000}) {
            const int q_len = 2;
            const size_t total = static_cast<size_t>(q_len) * static_cast<size_t>(width);
            std::vector<float> s_host(total, 1.0f);
            std::vector<uint64_t> k_host(total);
            uint32_t x = 0xD6300200u + static_cast<uint32_t>(width);
            for (int r = 0; r < q_len; ++r) {
                for (int c = 0; c < width; ++c) {
                    x = x * 1664525u + 1013904223u;
                    const uint32_t b = kBoundaries[static_cast<size_t>(c) % kBoundaries.size()];
                    uint32_t hi = b;
                    const int delta = (c / static_cast<int>(kBoundaries.size())) % 3 - 1;
                    if (delta < 0 && b > 0u) hi = b - 1u;
                    else if (delta > 0 && b < 0xFFFFFFFFu) hi = b + 1u;
                    const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(width) + static_cast<size_t>(c);
                    k_host[idx] = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(x);
                    if ((c & 255) == 7) s_host[idx] = neg_inf;
                }
            }
            Array sc(s_host.data(), {q_len, width}, mx::float32);
            Array ky(k_host.data(), {q_len, width}, mx::uint64);
            mx::eval(sc, ky);
            check_pair(sc, ky, 2048, "select_topk hi_boundaries w=" + std::to_string(width), "1", "1");
            ++cases;
        }

        // Forced overflows under SEG_MODE=1 (num_segs=32 at q=2, width=200000) and single-TG (q=1, width=65536).
        for (const auto& [q_len, width] : std::array<std::pair<int, int>, 2>{{{2, 200000}, {1, 65536}}}) {
            const size_t total = static_cast<size_t>(q_len) * static_cast<size_t>(width);
            // (a) >16448 same high-32-bit (common_bits > mid_bits_done fast skip).
            {
                std::vector<float> s_host(total, 2.0f);
                std::vector<uint64_t> k_host(total);
                uint32_t x = 0xD6300301u + static_cast<uint32_t>(width);
                for (int r = 0; r < q_len; ++r) {
                    for (int c = 0; c < width; ++c) {
                        x = x * 1664525u + 1013904223u;
                        const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(width) + static_cast<size_t>(c);
                        if (c < 25000) {
                            k_host[idx] = (0x3F800000ull << 32) | static_cast<uint64_t>(x);
                        } else {
                            k_host[idx] = (0x41000000ull << 32) | static_cast<uint64_t>(x);
                        }
                    }
                }
                Array sc(s_host.data(), {q_len, width}, mx::float32);
                Array ky(k_host.data(), {q_len, width}, mx::uint64);
                mx::eval(sc, ky);
                check_pair(sc, ky, 2048, "select_topk ovf_hi32 w=" + std::to_string(width), "1", "1");
                ++cases;
            }
            // (b) >16448 same high-15-bit in dense region [0x37000000..0x45000000) exercising MID_BINS=256.
            {
                std::vector<float> s_host(total, 2.0f);
                std::vector<uint64_t> k_host(total);
                uint32_t x = 0xD6300302u + static_cast<uint32_t>(width);
                for (int r = 0; r < q_len; ++r) {
                    for (int c = 0; c < width; ++c) {
                        x = x * 1664525u + 1013904223u;
                        const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(width) + static_cast<size_t>(c);
                        if (c < 25000) {
                            const uint32_t hi = 0x3E000000u | (x & 0x0001FFFFu);
                            k_host[idx] = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(x ^ 0x5A5A5A5Au);
                        } else {
                            k_host[idx] = (0x41000000ull << 32) | static_cast<uint64_t>(x);
                        }
                    }
                }
                Array sc(s_host.data(), {q_len, width}, mx::float32);
                Array ky(k_host.data(), {q_len, width}, mx::uint64);
                mx::eval(sc, ky);
                check_pair(sc, ky, 2048, "select_topk ovf_hi15_mid256 w=" + std::to_string(width), "1", "1");
                ++cases;
            }
            // (c) >4096 identical 64-bit keys (exact 64-bit tie overflow, also hits nbins < TG in single-TG).
            {
                std::vector<float> s_host(total, 2.0f);
                std::vector<uint64_t> k_host(total);
                uint32_t x = 0xD6300303u + static_cast<uint32_t>(width);
                for (int r = 0; r < q_len; ++r) {
                    for (int c = 0; c < width; ++c) {
                        x = x * 1664525u + 1013904223u;
                        const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(width) + static_cast<size_t>(c);
                        if (c < 25000) {
                            k_host[idx] = 0x3F80000012345678ull;
                        } else {
                            k_host[idx] = (0x41000000ull << 32) | static_cast<uint64_t>(x);
                        }
                    }
                }
                Array sc(s_host.data(), {q_len, width}, mx::float32);
                Array ky(k_host.data(), {q_len, width}, mx::uint64);
                mx::eval(sc, ky);
                check_pair(sc, ky, 2048, "select_topk ovf_eq64 w=" + std::to_string(width), "1", "1");
                ++cases;
            }
        }
    }

    // 3. Peak memory verification at q_len=4, width=1000000, k=2048: fused path must reduce peak memory.
    {
        constexpr int q_len = 4;
        constexpr int width = 1000000;
        constexpr int k = 2048;
        auto sc = synth_array({q_len, width}, mx::float32, 0xD60700C1u, 1.0f);
        std::vector<uint64_t> k_host(static_cast<size_t>(q_len) * static_cast<size_t>(width));
        uint32_t x = 0xD60700C2u;
        for (int r = 0; r < q_len; ++r) {
            for (int c = 0; c < width; ++c) {
                x = x * 1664525u + 1013904223u;
                const float s = static_cast<float>(static_cast<int32_t>(x)) * (1.0f / 2147483648.0f);
                k_host[static_cast<size_t>(r) * static_cast<size_t>(width) + static_cast<size_t>(c)] =
                    score_to_sort_key_cpu(s, static_cast<uint32_t>(c));
            }
        }
        Array ky(k_host.data(), {q_len, width}, mx::uint64);
        mx::eval(sc, ky);
        mx::synchronize();

        auto measure_peak = [&](bool fast) -> size_t {
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            {
                const EnvGuard g(env_fast, fast ? "1" : "0");
                auto out = select_topk_gpu(sc, ky, k);
                mx::eval(out);
                mx::synchronize();
            }
            return mx::get_peak_memory();
        };
        // Warmup pipeline compilation first.
        measure_peak(false);
        measure_peak(true);
        const size_t peak_off = measure_peak(false);
        const size_t peak_on = measure_peak(true);
        require_true(peak_on < peak_off,
                     "select_topk fused peak must be below stock at q=4 w=1M (on=" +
                         std::to_string(peak_on) + " off=" + std::to_string(peak_off) + ")");
        std::printf("[select_topk] %d parity cases exact (0-ULP); q=4 w=1M peak_off=%.2f MiB peak_on=%.2f MiB delta=%+.2f MiB\n",
                    cases, peak_off / 1048576.0, peak_on / 1048576.0,
                    (static_cast<double>(peak_on) - static_cast<double>(peak_off)) / 1048576.0);
    }
}

void bench_select_topk() {
    const char* env_fast = "VESPERFORGE_DSV41_FAST_SELECT_TOPK";
    const char* env_refine = "VESPERFORGE_DSV41_SELECT_TOPK_REFINE_BIN";
    const char* env_seg = "VESPERFORGE_DSV41_SELECT_TOPK_SEG_MODE";
    constexpr int abba_blocks = 8;
    constexpr int k = 2048;
    std::puts("pair,dist,q_len,width,k,med_a_ms,med_b_ms,speedup_pct,peak_stock_b,peak_a_b,peak_b_b,delta_peak_vs_stock_b,delta_peak_vs_a_b");
    std::fflush(stdout);

    auto make_dist = [](const std::string& dist, int q_len, int width, uint32_t seed) -> std::pair<Array, Array> {
        const size_t total = static_cast<size_t>(q_len) * static_cast<size_t>(width);
        std::vector<float> s_host(total);
        std::vector<uint64_t> k_host(total);
        uint32_t x = seed;
        for (int r = 0; r < q_len; ++r) {
            for (int c = 0; c < width; ++c) {
                x = x * 1664525u + 1013904223u;
                float s = 0.0f;
                if (dist == "clustered_4_5") {
                    const float u = static_cast<float>(x >> 8) * (1.0f / 16777216.0f);
                    s = 4.0f + 0.99f * u;
                } else if (dist == "clustered_2_32") {
                    const float u = static_cast<float>(x >> 8) * (1.0f / 16777216.0f);
                    s = 2.0f + 30.0f * u;
                } else if (dist == "uniform") {
                    s = static_cast<float>(static_cast<int32_t>(x)) * (1.0f / 2147483648.0f);
                } else {
                    // heavy_tie: quantize to 16 coarse levels so cutoff bin has tens of thousands of ties.
                    s = static_cast<float>(static_cast<int>((x >> 28) & 15u) - 8) * 0.5f;
                }
                const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(width) + static_cast<size_t>(c);
                s_host[idx] = s;
                k_host[idx] = score_to_sort_key_cpu(s, static_cast<uint32_t>(c));
            }
        }
        Array sc(s_host.data(), {q_len, width}, mx::float32);
        Array ky(k_host.data(), {q_len, width}, mx::uint64);
        mx::eval(sc, ky);
        return {std::move(sc), std::move(ky)};
    };

    struct ModeCfg {
        const char* fast;
        const char* refine;
        const char* seg;
    };

    auto run_pair = [&](const char* pair_name, const std::string& dist, int q_len, int width,
                        ModeCfg cfg_a, ModeCfg cfg_b) {
        auto [sc, ky] = make_dist(dist, q_len, width, 0xD6301000u + static_cast<uint32_t>(q_len * 131 + width));
        mx::synchronize();

        auto eval_cfg = [&](ModeCfg c) -> Array {
            const EnvGuard g1(env_fast, c.fast);
            const EnvGuard g2(env_refine, c.refine);
            const EnvGuard g3(env_seg, c.seg);
            auto out = select_topk_gpu(sc, ky, k);
            mx::eval(out);
            return out;
        };

        // 0-ULP parity against stock before timing.
        const Array want = eval_cfg({"0", nullptr, nullptr});
        require_same(eval_cfg(cfg_a), want, std::string(pair_name) + "_a " + dist);
        require_same(eval_cfg(cfg_b), want, std::string(pair_name) + "_b " + dist);

        auto measure_peak = [&](ModeCfg c) -> size_t {
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            (void)eval_cfg(c);
            mx::synchronize();
            return mx::get_peak_memory();
        };
        const size_t peak_stock = measure_peak({"0", nullptr, nullptr});
        const size_t peak_a = measure_peak(cfg_a);
        const size_t peak_b = measure_peak(cfg_b);
        const int64_t delta_vs_stock = static_cast<int64_t>(peak_b) - static_cast<int64_t>(peak_stock);
        const int64_t delta_vs_a = static_cast<int64_t>(peak_b) - static_cast<int64_t>(peak_a);

        const int inner = (width <= 65536 && q_len <= 4) ? 16 : 6;
        auto time_one = [&](ModeCfg c) -> double {
            const EnvGuard g1(env_fast, c.fast);
            const EnvGuard g2(env_refine, c.refine);
            const EnvGuard g3(env_seg, c.seg);
            mx::synchronize();
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < inner; ++it) {
                auto out = select_topk_gpu(sc, ky, k);
                mx::eval(out);
            }
            mx::synchronize();
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(inner);
        };
        time_one(cfg_a);
        time_one(cfg_b);
        std::vector<double> a_ms, b_ms;
        a_ms.reserve(abba_blocks * 2);
        b_ms.reserve(abba_blocks * 2);
        for (int b = 0; b < abba_blocks; ++b) {
            a_ms.push_back(time_one(cfg_a));
            b_ms.push_back(time_one(cfg_b));
            b_ms.push_back(time_one(cfg_b));
            a_ms.push_back(time_one(cfg_a));
        }
        std::sort(a_ms.begin(), a_ms.end());
        std::sort(b_ms.begin(), b_ms.end());
        const double med_a = 0.5 * (a_ms[a_ms.size() / 2 - 1] + a_ms[a_ms.size() / 2]);
        const double med_b = 0.5 * (b_ms[b_ms.size() / 2 - 1] + b_ms[b_ms.size() / 2]);
        const double speedup_pct = ((med_a - med_b) / med_a) * 100.0;
        std::printf("%s,%s,%d,%d,%d,%.4f,%.4f,%+.2f%%,%zu,%zu,%zu,%lld,%lld\n",
                    pair_name, dist.c_str(), q_len, width, k, med_a, med_b, speedup_pct,
                    peak_stock, peak_a, peak_b,
                    static_cast<long long>(delta_vs_stock), static_cast<long long>(delta_vs_a));
        std::fflush(stdout);
    };

    const std::array<std::string, 4> dists{"clustered_4_5", "clustered_2_32", "uniform", "heavy_tie"};
    // Pair A: baseline (REFINE_BIN=0, SEG_MODE=0) vs default (REFINE_BIN=1, SEG_MODE=auto).
    for (const auto& dist : dists) {
        for (const int q_len : {1, 2, 4, 8, 16}) {
            for (const int width : {65536, 200000, 1000000}) {
                run_pair("pair_a", dist, q_len, width, {"1", "0", "0"}, {"1", "1", nullptr});
            }
        }
    }
    // Pair B: narrow schedule (REFINE_BIN=1, SEG_MODE=0) vs wide schedule (REFINE_BIN=1, SEG_MODE=1).
    for (const auto& dist : dists) {
        for (const int q_len : {1, 2, 4, 8}) {
            for (const int width : {200000, 1000000}) {
                run_pair("pair_b", dist, q_len, width, {"1", "1", "0"}, {"1", "1", "1"});
            }
        }
    }
}

void test_cone_m32_and_mask_skip_parity() {
    constexpr int count = 2048;
    uint32_t seed = 8101u;
    int cases = 0;

    // 1. Multi-row compact cone M32_BK128 + SGS=3 parity across q_len and visible lengths.
    for (const int visible : {32768, 65536, 65539, 131072, 204800}) {
        const int num_blocks = (visible + kBlock - 1) / kBlock;
        const int words = (num_blocks + 31) / 32;
        auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({visible, kDim}, mx::bfloat16, seed, 0.7f), kGroup);
        mx::eval(packed);
        for (const int q_len : {1, 2, 3, 4, 16, 17, 64}) {
            const int start = visible - q_len;
            auto blocks = synth_cone_blocks(q_len, num_blocks, count, seed + 1u);
            auto mask = synth_mask(q_len, words, seed + 2u);
            auto iq = synth_array({q_len, kHeads, kDim}, mx::bfloat16, seed + 3u, 0.7f);
            auto iw = synth_array({q_len, kHeads}, mx::bfloat16, seed + 4u, 0.7f);
            mx::eval(blocks, mask, iq, iw);
            const uint64_t calls_before = cone_m32_calls();
            auto got = select_cone(false, iq, iw, packed, blocks, mask, start, 1, 2048);
            const uint64_t calls_after = cone_m32_calls();
            if (q_len >= 2) {
                require_true(calls_after > calls_before,
                             "expected CONE_M32 path for q_len=" + std::to_string(q_len));
            } else {
                require_true(calls_after == calls_before, "did not expect CONE_M32 path for q_len=1");
            }
            if (visible <= 65539 || q_len == 16) {
                auto want_stock = select_cone(true, iq, iw, packed, blocks, mask, start, 1, 2048);
                require_same(got, want_stock,
                             "cone m32 vs stock q=" + std::to_string(q_len) + " vis=" + std::to_string(visible));
            }
            {
                const EnvGuard g_m32("VESPERFORGE_DSV41_CONE_M32", "0");
                auto want_old = select_cone(false, iq, iw, packed, blocks, mask, start, 1, 2048);
                require_same(got, want_old,
                             "cone m32 vs 16x32x16 q=" + std::to_string(q_len) + " vis=" + std::to_string(visible));
            }
            seed += 13u;
            ++cases;
        }
    }

    // 2. Catastrophic cancellation cancel_block under CONE_M32 (serial-K order).
    {
        constexpr int visible = 32768;
        constexpr int topk = 512;
        constexpr int cancel_block = 100;
        constexpr int first_competitor = 200;
        std::vector<float> cancel(kDim, 0.0f), competitor(kDim, 0.0f);
        cancel[0] = 1.0f;
        cancel[64] = -1.0f;
        cancel[96] = 0x1p-27f;
        competitor[96] = 0x1p-28f;
        std::vector<float> raw(static_cast<size_t>(visible) * kDim, 0.0f);
        std::copy(cancel.begin(), cancel.end(), raw.begin() + static_cast<size_t>(cancel_block) * kBlock * kDim);
        for (int i = 0; i < topk; ++i) {
            const int token = (first_competitor + 2 * (i / kBlock)) * kBlock + i % kBlock;
            std::copy(competitor.begin(), competitor.end(), raw.begin() + static_cast<size_t>(token) * kDim);
        }
        auto packed = quant::pack_fp4_ue8m0_gpu(
            mx::astype(Array(raw.begin(), {visible, kDim}, mx::float32), mx::bfloat16), kGroup);
        const int words = visible / kBlock / 32;
        for (const int q_len : {3, 16}) {
            std::vector<int32_t> ids;
            ids.reserve(static_cast<size_t>(q_len) * count);
            for (int r = 0; r < q_len; ++r) {
                for (int j = 0; j < count; ++j) ids.push_back(2 * j);
            }
            auto blocks = Array(ids.begin(), {q_len, count}, mx::int32);
            auto mask = mx::full({q_len, words}, 0x55555555u, mx::uint32);
            auto iq = mx::ones({q_len, kHeads, kDim}, mx::bfloat16);
            auto iw = mx::broadcast_to(mx::astype(mx::arange(kHeads) == 0, mx::bfloat16), {q_len, kHeads});
            const int start = visible - q_len;
            const uint64_t calls_before = cone_m32_calls();
            auto got = select_cone(false, iq, iw, packed, blocks, mask, start, 1, topk);
            require_true(cone_m32_calls() > calls_before, "cancel_block must hit CONE_M32");
            require_same(got, select_cone(true, iq, iw, packed, blocks, mask, start, 1, topk),
                         "cone m32 cancellation q_len=" + std::to_string(q_len));
            const auto row = mx::slice(got, {0, 0}, {1, topk});
            require_true(mx::any(mx::equal(row, Array(cancel_block * kBlock))).item<bool>(),
                         "cone m32 cancellation must keep cancel_block under serial-K");
            ++cases;
        }
    }

    // 3. Adversarial edge cases: qNaN/+Inf/-Inf/-0.0 in iw, negative fill blocks (-1 with valid_count < topk),
    //    partial causal diagonal block, and +2B/+4B unaligned sliced inputs.
    {
        constexpr int q_len = 16;
        constexpr int visible = 16395;
        constexpr int num_blocks = (visible + kBlock - 1) / kBlock;
        constexpr int words = (num_blocks + 31) / 32;
        constexpr int bcols = 64;
        constexpr int topk = 128;
        auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({visible, kDim}, mx::bfloat16, 8501u, 0.7f), kGroup);
        auto iq = synth_array({q_len, kHeads, kDim}, mx::bfloat16, 8502u, 0.7f);
        auto iw = synth_array({q_len, kHeads}, mx::bfloat16, 8503u, 0.7f);
        {
            std::vector<uint16_t> sp(static_cast<size_t>(4 * kHeads), 0x3c00u);
            std::fill_n(sp.data() + 0 * kHeads, kHeads, uint16_t{0x7fc0u});  // qNaN
            std::fill_n(sp.data() + 1 * kHeads, kHeads, uint16_t{0x7f80u});  // +Inf
            std::fill_n(sp.data() + 2 * kHeads, kHeads, uint16_t{0xff80u});  // -Inf
            std::fill_n(sp.data() + 3 * kHeads, kHeads, uint16_t{0x8000u});  // -0.0
            Array sp_arr(sp.data(), {4, kHeads}, mx::uint16);
            iw = mx::slice_update(iw, mx::view(sp_arr, mx::bfloat16), {0, 0}, {4, kHeads});
        }
        std::vector<int32_t> blk_host(static_cast<size_t>(q_len * bcols), -1);
        std::vector<uint32_t> mask_host(static_cast<size_t>(q_len * words), 0u);
        for (int r = 0; r < q_len; ++r) {
            int j = 0;
            for (int b = 4; b <= 7; ++b) blk_host[static_cast<size_t>(r * bcols + j++)] = b;
            mask_host[static_cast<size_t>(r * words + 0)] |= (1u << 4) | (1u << 7);
            const int comp_len = visible - q_len + r + 1;
            const int diag_b = (comp_len - 1) / kBlock;
            blk_host[static_cast<size_t>(r * bcols + j++)] = diag_b;
            mask_host[static_cast<size_t>(r * words + (diag_b >> 5))] |= (1u << (diag_b & 31));
        }
        auto blocks = Array(blk_host.begin(), {q_len, bcols}, mx::int32);
        auto mask = Array(mask_host.begin(), {q_len, words}, mx::uint32);
        mx::eval(packed, iq, iw, blocks, mask);

        const int start = visible - q_len;
        auto got = select_cone(false, iq, iw, packed, blocks, mask, start, 1, topk);
        auto want = select_cone(true, iq, iw, packed, blocks, mask, start, 1, topk);
        require_same(got, want, "cone m32 adversarial diag, -1, special iw");

        auto iq_pad = mx::concatenate({mx::zeros({1}, mx::bfloat16), mx::reshape(iq, {-1})}, 0);
        auto iq_u = mx::reshape(mx::slice(iq_pad, {1}, {1 + q_len * kHeads * kDim}), {q_len, kHeads, kDim});
        auto iw_pad = mx::concatenate({mx::zeros({1}, mx::bfloat16), mx::reshape(iw, {-1})}, 0);
        auto iw_u = mx::reshape(mx::slice(iw_pad, {1}, {1 + q_len * kHeads}), {q_len, kHeads});
        auto blk_pad = mx::concatenate({mx::zeros({1}, mx::int32), mx::reshape(blocks, {-1})}, 0);
        auto blk_u = mx::reshape(mx::slice(blk_pad, {1}, {1 + q_len * bcols}), {q_len, bcols});
        auto msk_pad = mx::concatenate({mx::zeros({1}, mx::uint32), mx::reshape(mask, {-1})}, 0);
        auto msk_u = mx::reshape(mx::slice(msk_pad, {1}, {1 + q_len * words}), {q_len, words});
        mx::eval(iq_u, iw_u, blk_u, msk_u);
        require_same(select_cone(false, iq_u, iw_u, packed, blk_u, msk_u, start, 1, topk),
                     want, "cone m32 +2B/+4B unaligned slices");
        cases += 2;
    }

    // 4. Orthogonal 2x2 switch matrix {CONE_M32=0/1} x {INDEXER_MASK_SKIP=0/1} on attention_select_globals.
    for (const auto& [vis, rows] : std::array<std::pair<int, int>, 2>{{{32768, 128}, {131072, 130}}}) {
        auto cfg = Config::production_40();
        Session session(cfg);
        const int ratio = cfg.compress_ratio(24);
        const int start = vis * ratio - rows;
        auto raw_k = synth_array({vis, kDim}, mx::bfloat16, 8601u + vis, 0.7f);
        auto packed = quant::pack_fp4_ue8m0_gpu(raw_k, kGroup);
        auto& pool = session.global_pools[static_cast<size_t>(cfg.kv_source_index(24))];
        pool.append_gpu(mx::zeros({vis, cfg.packed_global_kv_bytes_per_row()}, mx::uint8), packed);
        auto iq20 = synth_array({rows, kHeads, kDim}, mx::bfloat16, 8602u + vis, 0.7f);
        auto iw20 = synth_array({rows, kHeads}, mx::bfloat16, 8603u + vis, 0.7f);
        auto iq24 = synth_array({rows, kHeads, kDim}, mx::bfloat16, 8604u + vis, 0.7f);
        auto iw24 = synth_array({rows, kHeads}, mx::bfloat16, 8605u + vis, 0.7f);
        mx::eval(iq20, iw20, iq24, iw24, pool.index_view(vis));

        LaneSharedAttn src_shared;
        auto [g20, t20, ok20] = attention_select_globals(&iq20, &iw20, start, rows, 20, session, src_shared, true);
        require_true(ok20 && src_shared.cand_mask.has_value(), "L20 must produce cand_mask");
        if (src_shared.cand_blocks) mx::eval(t20, *src_shared.cand_mask, *src_shared.cand_blocks);
        else mx::eval(t20, *src_shared.cand_mask);

        const auto run_combo = [&](const char* m32_v, const char* skip_v) {
            const EnvGuard g1("VESPERFORGE_DSV41_CONE_M32", m32_v);
            const EnvGuard g2("VESPERFORGE_DSV41_INDEXER_MASK_SKIP", skip_v);
            LaneSharedAttn sh;
            sh.cand_mask = src_shared.cand_mask;
            sh.cand_blocks = src_shared.cand_blocks;
            auto [g24, t24, ok24] = attention_select_globals(&iq24, &iw24, start, rows, 24, session, sh, true);
            require_true(ok24, "L24 must produce global selection");
            mx::eval(t24);
            return t24;
        };

        const auto baseline = run_combo("0", "0");
        for (int mask_bits = 1; mask_bits < 4; ++mask_bits) {
            const char* m_v = (mask_bits & 1) ? nullptr : "0";
            const char* k_v = (mask_bits & 2) ? nullptr : "0";
            const uint64_t calls_before = cone_m32_calls();
            const auto got = run_combo(m_v, k_v);
            const uint64_t calls_after = cone_m32_calls();
            if (vis >= indexer_long_visible) {
                require_true(((mask_bits & 1) != 0) == (calls_after > calls_before),
                             "CONE_M32 call count mismatch for switch combo");
            }
            require_same(got, baseline,
                         "switch matrix vis=" + std::to_string(vis) + " bits=" + std::to_string(mask_bits));
            ++cases;
        }
    }

    std::printf("[indexer nax] %d cone M32 and mask-skip parity cases exact\n", cases);
}

void bench_cone_m32_and_mask_skip() {
    constexpr int pairs = 8;
    std::puts("cell,pair,order,baseline_ms,candidate_ms,baseline_peak_mib,candidate_peak_mib,delta_peak_bytes");
    std::fflush(stdout);

    const auto run_8x_abba = [&](const std::string& cell, auto&& run_fn) {
        const auto once = [&](bool cand) {
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            const auto t0 = std::chrono::steady_clock::now();
            run_fn(cand);
            mx::synchronize();
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            const size_t peak = mx::get_peak_memory();
            return std::pair{ms, peak};
        };
        once(false);
        once(true);
        once(false);
        once(true);

        std::vector<double> base_ms, cand_ms;
        std::vector<size_t> base_pk, cand_pk;
        for (int p = 0; p < pairs; ++p) {
            const bool ab = (p % 4 == 0 || p % 4 == 3);
            const auto first = once(!ab);
            const auto second = once(ab);
            const auto b = ab ? first : second;
            const auto c = ab ? second : first;
            base_ms.push_back(b.first);
            cand_ms.push_back(c.first);
            base_pk.push_back(b.second);
            cand_pk.push_back(c.second);
            const int64_t dp = static_cast<int64_t>(c.second) - static_cast<int64_t>(b.second);
            std::printf("%s,%d,%s,%.4f,%.4f,%.2f,%.2f,%lld\n",
                        cell.c_str(), p, ab ? "AB" : "BA",
                        b.first, c.first,
                        b.second / 1048576.0, c.second / 1048576.0,
                        static_cast<long long>(dp));
            std::fflush(stdout);
        }
        std::sort(base_ms.begin(), base_ms.end());
        std::sort(cand_ms.begin(), cand_ms.end());
        std::sort(base_pk.begin(), base_pk.end());
        std::sort(cand_pk.begin(), cand_pk.end());
        const double mb = (base_ms[3] + base_ms[4]) * 0.5;
        const double mc = (cand_ms[3] + cand_ms[4]) * 0.5;
        const size_t pb = base_pk[pairs / 2];
        const size_t pc = cand_pk[pairs / 2];
        const int64_t dp = static_cast<int64_t>(pc) - static_cast<int64_t>(pb);
        std::printf("%s,median,%.3fx,%.4f,%.4f,%.2f,%.2f,%lld\n",
                    cell.c_str(), mb / mc, mb, mc,
                    pb / 1048576.0, pc / 1048576.0,
                    static_cast<long long>(dp));
        std::fflush(stdout);
    };

    struct L24Fixture {
        Config cfg;
        Session session;
        int vis;
        int rows;
        int start;
        Array iq24;
        Array iw24;
        LaneSharedAttn src_shared;

        L24Fixture(int visible, int seqlen, uint32_t seed)
            : cfg(Config::production_40()), session(cfg), vis(visible), rows(seqlen),
              start(visible - seqlen),
              iq24(synth_array({seqlen, kHeads, kDim}, mx::bfloat16, seed + 4u, 0.7f)),
              iw24(synth_array({seqlen, kHeads}, mx::bfloat16, seed + 5u, 0.7f)) {
            auto raw_k = synth_array({visible, kDim}, mx::bfloat16, seed + 1u, 0.7f);
            auto packed = quant::pack_fp4_ue8m0_gpu(raw_k, kGroup);
            auto& pool = session.global_pools[static_cast<size_t>(cfg.kv_source_index(24))];
            pool.append_gpu(mx::zeros({visible, cfg.packed_global_kv_bytes_per_row()}, mx::uint8), packed);
            auto iq20 = synth_array({seqlen, kHeads, kDim}, mx::bfloat16, seed + 2u, 0.7f);
            auto iw20 = synth_array({seqlen, kHeads}, mx::bfloat16, seed + 3u, 0.7f);
            mx::eval(iq20, iw20, iq24, iw24, pool.index_view(visible));
            auto [g20, t20, ok20] = attention_select_globals(&iq20, &iw20, start, seqlen, 20, session, src_shared, true);
            require_true(ok20 && src_shared.cand_mask.has_value(), "L20 must produce cand_mask");
            if (src_shared.cand_blocks) mx::eval(t20, *src_shared.cand_mask, *src_shared.cand_blocks);
            else mx::eval(t20, *src_shared.cand_mask);
        }

        Array run_l24() {
            LaneSharedAttn sh;
            sh.cand_mask = src_shared.cand_mask;
            sh.cand_blocks = src_shared.cand_blocks;
            auto [g24, t24, ok24] = attention_select_globals(&iq24, &iw24, start, rows, 24, session, sh, true);
            require_true(ok24, "L24 must produce global selection");
            mx::eval(t24);
            return t24;
        }
    };

    // C1: 32K L24 e2e (INDEXER_MASK_SKIP=0 vs default)
    {
        L24Fixture fx(32768, 4096, 9100u);
        auto run_c1 = [&](bool cand) {
            const EnvGuard g("VESPERFORGE_DSV41_INDEXER_MASK_SKIP", cand ? nullptr : "0");
            return fx.run_l24();
        };
        require_same(run_c1(true), run_c1(false), "C1_32K_L24_e2e 0-ULP");
        run_8x_abba("C1_32K_L24_e2e", [&](bool cand) { (void)run_c1(cand); });
    }

    // C2: 128K L24 e2e (CONE_M32=0 vs default)
    {
        L24Fixture fx(131072, 4096, 9200u);
        auto run_c2 = [&](bool cand) {
            const EnvGuard g("VESPERFORGE_DSV41_CONE_M32", cand ? nullptr : "0");
            return fx.run_l24();
        };
        require_same(run_c2(true), run_c2(false), "C2_128K_L24_e2e 0-ULP");
        run_8x_abba("C2_128K_L24_e2e", [&](bool cand) { (void)run_c2(cand); });
    }

    // C3: 200K L24 e2e (CONE_M32=0 vs default)
    {
        L24Fixture fx(204800, 4096, 9300u);
        auto run_c3 = [&](bool cand) {
            const EnvGuard g("VESPERFORGE_DSV41_CONE_M32", cand ? nullptr : "0");
            return fx.run_l24();
        };
        require_same(run_c3(true), run_c3(false), "C3_200K_L24_e2e 0-ULP");
        run_8x_abba("C3_200K_L24_e2e", [&](bool cand) { (void)run_c3(cand); });
    }

    // C4 & C5: 128K / 200K replay_cone_decoder 4 layers (L=24/28/32/36, rows=2048/1536/1024/512)
    for (const auto& [cell, vis, seed] : std::array<std::tuple<const char*, int, uint32_t>, 2>{{
             {"C4_128K_cone_replay", 131072, 9400u},
             {"C5_200K_cone_replay", 204800, 9500u},
         }}) {
        L24Fixture fx(vis, 2048, seed);
        constexpr std::array<int, 4> layers{24, 28, 32, 36};
        constexpr std::array<int, 4> lens{2048, 1536, 1024, 512};
        auto run_replay = [&](bool cand) {
            const EnvGuard g("VESPERFORGE_DSV41_CONE_M32", cand ? nullptr : "0");
            std::vector<Array> outs;
            outs.reserve(4);
            for (size_t i = 0; i < 4; ++i) {
                const int r = lens[i];
                const int off = 2048 - r;
                LaneSharedAttn sh;
                sh.cand_mask = mx::slice(*fx.src_shared.cand_mask, {off, 0}, {2048, fx.src_shared.cand_mask->shape(1)});
                sh.cand_blocks = mx::slice(*fx.src_shared.cand_blocks, {off, 0},
                                           {2048, fx.src_shared.cand_blocks->shape(1)});
                auto iq_sub = mx::slice(fx.iq24, {off, 0, 0}, {2048, kHeads, kDim});
                auto iw_sub = mx::slice(fx.iw24, {off, 0}, {2048, kHeads});
                auto [g2, t, ok] = attention_select_globals(&iq_sub, &iw_sub, fx.start + off, r,
                                                            layers[i], fx.session, sh, true);
                require_true(ok, "cone replay layer must produce global selection");
                mx::eval(t);
                outs.push_back(std::move(t));
            }
            return outs;
        };
        auto a = run_replay(false);
        auto b = run_replay(true);
        for (size_t i = 0; i < 4; ++i) {
            require_same(b[i], a[i], std::string(cell) + " layer=" + std::to_string(layers[i]));
        }
        run_8x_abba(cell, [&](bool cand) { (void)run_replay(cand); });
    }

    // C7: adversarial uniform random cone blocks (q_len=1024, vis=131072, qn=16)
    {
        constexpr int vis = 131072;
        constexpr int q_len = 1024;
        const auto cfg = Config::production_40();
        const int num_blocks = vis / kBlock;
        const int words = num_blocks / 32;
        auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({vis, kDim}, mx::bfloat16, 9701u, 0.7f), kGroup);
        auto iq = synth_array({q_len, kHeads, kDim}, mx::bfloat16, 9702u, 0.7f);
        auto iw = synth_array({q_len, kHeads}, mx::bfloat16, 9703u, 0.7f);
        auto blocks = synth_cone_blocks(q_len, num_blocks, cfg.candidate_topk_blocks, 9704u);
        auto mask = synth_mask(q_len, words, 9705u);
        mx::eval(packed, iq, iw, blocks, mask);
        const int start = vis - q_len;
        auto run_c7 = [&](bool cand) {
            const EnvGuard g("VESPERFORGE_DSV41_CONE_M32", cand ? nullptr : "0");
            const int tile = indexer_long_query_tile;
            std::vector<Array> out;
            for (int q0 = 0; q0 < q_len; q0 += tile) {
                const int end = std::min(q0 + tile, q_len);
                auto t = select_cone_index_gpu(
                    mx::slice(iq, {q0, 0, 0}, {end, kHeads, kDim}),
                    mx::slice(iw, {q0, 0}, {end, kHeads}), packed,
                    mx::slice(blocks, {q0, 0}, {end, blocks.shape(1)}),
                    mx::slice(mask, {q0, 0}, {end, words}),
                    start + q0, 1, kGroup, cfg.index_topk);
                mx::eval(t);
                out.push_back(std::move(t));
            }
            return mx::concatenate(out, 0);
        };
        require_same(run_c7(true), run_c7(false), "C7_rand_cone_q1024 0-ULP");
        run_8x_abba("C7_rand_cone_q1024", [&](bool cand) { (void)run_c7(cand); });
    }
}

void test_compact_cone_prefill_tile_parity() {
    {
        const EnvGuard g_unset("VESPERFORGE_DSV41_COMPACT_CONE_TILE_ROWS", nullptr);
        const int auto_r16 = compact_cone_prefill_tile_rows(16384, true, indexer_long_query_tile);
        const int auto_u32 = compact_cone_prefill_tile_rows(16384, false, indexer_long_query_tile);
        require_true(auto_r16 > indexer_long_query_tile && auto_r16 <= 512 && (auto_r16 % 3) == 0,
                     "auto rank16 compact cone tile rows must be a multiple of 3 above 16");
        require_true(auto_u32 >= indexer_long_query_tile && auto_u32 * 2 == auto_r16 && (auto_u32 % 3) == 0,
                     "auto u32 compact cone tile rows must halve rank16 and stay a multiple of 3");
    }
    {
        const EnvGuard g0("VESPERFORGE_DSV41_COMPACT_CONE_TILE_ROWS", "0");
        require_true(compact_cone_prefill_tile_rows(16384, true, 16) == 16 &&
                         compact_cone_prefill_tile_rows(16384, true, 64) == 64,
                     "TILE_ROWS=0 must fall back to fallback_rows");
    }
    {
        const EnvGuard g16("VESPERFORGE_DSV41_COMPACT_CONE_TILE_ROWS", "16");
        require_true(compact_cone_prefill_tile_rows(16384, true, 16) == 16 &&
                         compact_cone_prefill_tile_rows(16384, true, 64) == 64,
                     "TILE_ROWS=16 must fall back to fallback_rows");
    }
    {
        const EnvGuard g_lo("VESPERFORGE_DSV41_COMPACT_CONE_TILE_ROWS", "8");
        require_true(compact_cone_prefill_tile_rows(16384, true, 16) == 16,
                     "TILE_ROWS below 16 must clamp to 16");
    }
    {
        const EnvGuard g_hi("VESPERFORGE_DSV41_COMPACT_CONE_TILE_ROWS", "1024");
        require_true(compact_cone_prefill_tile_rows(16384, true, 16) == 512,
                     "TILE_ROWS above 512 must clamp to 512");
    }

    const auto cfg = Config::production_40();
    int cases = 0;
    uint32_t seed = 9800u;

    for (const int max_vis : {65536, 65537, 200000}) {
        const int num_blocks = (max_vis + kBlock - 1) / kBlock;
        const int words = (num_blocks + 31) / 32;
        Session session(cfg);
        auto& pool = session.global_pools[static_cast<size_t>(cfg.kv_source_index(24))];
        auto raw_k = synth_array({max_vis, kDim}, mx::bfloat16, seed + 1u, 0.7f);
        auto packed = quant::pack_fp4_ue8m0_gpu(raw_k, kGroup);
        pool.append_gpu(mx::zeros({max_vis, cfg.packed_global_kv_bytes_per_row()}, mx::uint8), packed);
        mx::eval(pool.index_view(max_vis));

        const std::vector<int> seqlens = (max_vis == 200000)
                                             ? std::vector<int>{16, 49, 98, 256, 2048}
                                             : std::vector<int>{16, 49, 98, 256};
        for (const int seqlen : seqlens) {
            const int start = max_vis - seqlen;
            auto iq = synth_array({seqlen, kHeads, kDim}, mx::bfloat16, seed + 2u, 0.7f);
            auto iw = synth_array({seqlen, kHeads}, mx::bfloat16, seed + 3u, 0.7f);
            auto blocks = synth_cone_blocks(seqlen, num_blocks, cfg.candidate_topk_blocks, seed + 4u);
            auto dense_mask = pack_candidate_bitmask_gpu(
                blocks, mx::ones({seqlen, cfg.candidate_topk_blocks}, mx::float32), num_blocks);
            auto sparse_mask = mx::bitwise_and(dense_mask, synth_mask(seqlen, words, seed + 5u));
            mx::eval(iq, iw, blocks, dense_mask, sparse_mask);
            seed += 11u;

            for (const bool sparse : {false, true}) {
                const Array& mask = sparse ? sparse_mask : dense_mask;
                const std::vector<bool> rank16_modes =
                    (seqlen == 2048) ? std::vector<bool>{true, false} : std::vector<bool>{true, false};
                for (const bool rank16 : rank16_modes) {
                    const EnvGuard g_r16("VESPERFORGE_DSV41_CONE_SELECT_RANK16", rank16 ? nullptr : "0");
                    const auto run_tile = [&](const char* tile_env) {
                        const EnvGuard g_tile("VESPERFORGE_DSV41_COMPACT_CONE_TILE_ROWS", tile_env);
                        LaneSharedAttn sh;
                        sh.cand_mask = mask;
                        sh.cand_blocks = blocks;
                        auto [g, topk, ok] = attention_select_globals(&iq, &iw, start, seqlen, 24, session, sh, true);
                        require_true(ok, "compact cone tile parity must produce global selection");
                        mx::eval(topk);
                        return topk;
                    };
                    const auto want = run_tile("16");
                    for (const char* tile_env : {static_cast<const char*>(nullptr), "48", "96", "192"}) {
                        const auto got = run_tile(tile_env);
                        const std::string label =
                            "compact_cone_tile vis=" + std::to_string(max_vis) +
                            " seqlen=" + std::to_string(seqlen) +
                            " sparse=" + std::to_string(sparse ? 1 : 0) +
                            " rank16=" + std::to_string(rank16 ? 1 : 0) +
                            " tile=" + std::string(tile_env ? tile_env : "auto");
                        require_same(got, want, label);
                        ++cases;
                    }
                }
            }
        }
    }

    std::printf("[indexer nax] %d compact cone prefill tile parity cases exact\n", cases);
}

void bench_compact_cone_tile() {
    constexpr int pairs = 8;
    std::puts("cell,tile_rows,pair,order,baseline_ms,candidate_ms,delta_pct,baseline_peak_mib,candidate_peak_mib,delta_peak_bytes");
    std::fflush(stdout);

    const auto cfg = Config::production_40();
    struct BenchCell {
        const char* name;
        int visible;
        int seqlen;
        uint32_t seed;
    };
    const std::array<BenchCell, 4> cells{{
        {"C1_200K_L24_s1024", 204800, 1024, 9910u},
        {"C2_200K_L24_s2048", 204800, 2048, 9920u},
        {"C3_200K_L24_s4096", 204800, 4096, 9930u},
        {"C4_100K_L24_s2048", 102400, 2048, 9940u},
    }};
    constexpr std::array<int, 4> tile_candidates{48, 96, 192, 384};

    for (const auto& cell : cells) {
        Session session(cfg);
        auto& pool = session.global_pools[static_cast<size_t>(cfg.kv_source_index(24))];
        auto raw_k = synth_array({cell.visible, kDim}, mx::bfloat16, cell.seed + 1u, 0.7f);
        auto packed = quant::pack_fp4_ue8m0_gpu(raw_k, kGroup);
        pool.append_gpu(mx::zeros({cell.visible, cfg.packed_global_kv_bytes_per_row()}, mx::uint8), packed);

        const int start = cell.visible - cell.seqlen;
        auto iq20 = synth_array({cell.seqlen, kHeads, kDim}, mx::bfloat16, cell.seed + 2u, 0.7f);
        auto iw20 = synth_array({cell.seqlen, kHeads}, mx::bfloat16, cell.seed + 3u, 0.7f);
        auto iq24 = synth_array({cell.seqlen, kHeads, kDim}, mx::bfloat16, cell.seed + 4u, 0.7f);
        auto iw24 = synth_array({cell.seqlen, kHeads}, mx::bfloat16, cell.seed + 5u, 0.7f);
        mx::eval(iq20, iw20, iq24, iw24, pool.index_view(cell.visible));

        LaneSharedAttn src_shared;
        auto [g20, t20, ok20] = attention_select_globals(&iq20, &iw20, start, cell.seqlen, 20, session, src_shared, true);
        require_true(ok20 && src_shared.cand_mask && src_shared.cand_blocks, "L20 must produce cand_mask and cand_blocks");
        mx::eval(t20, *src_shared.cand_mask, *src_shared.cand_blocks);

        auto run_l24 = [&](const char* tile_env) {
            const EnvGuard g("VESPERFORGE_DSV41_COMPACT_CONE_TILE_ROWS", tile_env);
            LaneSharedAttn sh;
            sh.cand_mask = src_shared.cand_mask;
            sh.cand_blocks = src_shared.cand_blocks;
            auto [g24, t24, ok24] = attention_select_globals(&iq24, &iw24, start, cell.seqlen, 24, session, sh, true);
            require_true(ok24, "L24 must produce global selection");
            mx::eval(t24);
            return t24;
        };

        const auto base_ref = run_l24("16");
        for (const int tile : tile_candidates) {
            const std::string tile_str = std::to_string(tile);
            require_same(run_l24(tile_str.c_str()), base_ref,
                         std::string(cell.name) + " tile=" + tile_str + " 0-ULP");

            const auto once = [&](bool cand) {
                mx::synchronize();
                mx::clear_cache();
                mx::reset_peak_memory();
                const auto t0 = std::chrono::steady_clock::now();
                (void)run_l24(cand ? tile_str.c_str() : "16");
                mx::synchronize();
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                const size_t peak = mx::get_peak_memory();
                return std::pair{ms, peak};
            };
            once(false);
            once(true);
            once(false);
            once(true);

            std::vector<double> base_ms, cand_ms;
            std::vector<size_t> base_pk, cand_pk;
            for (int p = 0; p < pairs; ++p) {
                const bool ab = (p % 4 == 0 || p % 4 == 3);
                const auto first = once(!ab);
                const auto second = once(ab);
                const auto b = ab ? first : second;
                const auto c = ab ? second : first;
                base_ms.push_back(b.first);
                cand_ms.push_back(c.first);
                base_pk.push_back(b.second);
                cand_pk.push_back(c.second);
                const double delta_pct = (b.first - c.first) / b.first * 100.0;
                const int64_t dp = static_cast<int64_t>(c.second) - static_cast<int64_t>(b.second);
                std::printf("%s,%d,%d,%s,%.4f,%.4f,%+.2f%%,%.2f,%.2f,%lld\n",
                            cell.name, tile, p, ab ? "AB" : "BA",
                            b.first, c.first, delta_pct,
                            b.second / 1048576.0, c.second / 1048576.0,
                            static_cast<long long>(dp));
                std::fflush(stdout);
            }
            std::sort(base_ms.begin(), base_ms.end());
            std::sort(cand_ms.begin(), cand_ms.end());
            std::sort(base_pk.begin(), base_pk.end());
            std::sort(cand_pk.begin(), cand_pk.end());
            const double mb = (base_ms[3] + base_ms[4]) * 0.5;
            const double mc = (cand_ms[3] + cand_ms[4]) * 0.5;
            const double delta_pct = (mb - mc) / mb * 100.0;
            const size_t pb = base_pk[pairs / 2];
            const size_t pc = cand_pk[pairs / 2];
            const int64_t dp = static_cast<int64_t>(pc) - static_cast<int64_t>(pb);
            std::printf("%s,%d,median,%.3fx,%.4f,%.4f,%+.2f%%,%.2f,%.2f,%lld\n",
                        cell.name, tile, mb / mc, mb, mc, delta_pct,
                        pb / 1048576.0, pc / 1048576.0,
                        static_cast<long long>(dp));
            std::fflush(stdout);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--bench-prefill-ranks") {
        try {
            require_true(mx::metal::is_nax_available(), "benchmark needs a NAX GPU");
            mx::set_default_device(mx::Device::gpu);
            bench_prefill_ranks_refine();
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "prefill rank refine benchmark FAILED: %s\n", e.what());
            return 1;
        }
    }
    if (argc == 4 && std::string_view(argv[1]) == "--bench-prefill-ranks") {
        try {
            require_true(mx::metal::is_nax_available(), "benchmark needs a NAX GPU");
            mx::set_default_device(mx::Device::gpu);
            bench_prefill_ranks(std::stoi(argv[2]), std::stoi(argv[3]));
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "prefill rank benchmark FAILED: %s\n", e.what());
            return 1;
        }
    }
    if (argc == 5 && std::string_view(argv[1]) == "--prefill-indexer-cell") {
        try {
            require_true(mx::metal::is_nax_available(), "benchmark needs a NAX GPU");
            mx::set_default_device(mx::Device::gpu);
            bench_prefill_indexer_cell(argv[2], std::stoi(argv[3]), std::stoi(argv[4]));
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "prefill indexer benchmark FAILED: %s\n", e.what());
            return 1;
        }
    }
    const bool ranks_only = argc == 2 && std::string_view(argv[1]) == "--test-prefill-ranks";
    const bool select_topk_only = argc == 2 && std::string_view(argv[1]) == "--test-select-topk";
    const bool run_bench = argc == 2 && std::string_view(argv[1]) == "--bench";
    const bool run_bench_cohort = argc == 2 && std::string_view(argv[1]) == "--bench-cohort";
    const bool run_bench_cohort_mixed = argc == 2 && std::string_view(argv[1]) == "--bench-cohort-mixed";
    const bool run_bench_cone = argc == 2 && std::string_view(argv[1]) == "--bench-cone";
    const bool run_bench_shortlist = argc == 2 && std::string_view(argv[1]) == "--bench-shortlist";
    const bool run_bench_shard_merge = argc == 2 && std::string_view(argv[1]) == "--bench-shard-merge";
    const bool run_bench_select_topk = argc == 2 && std::string_view(argv[1]) == "--bench-select-topk";
    const bool run_bench_cone_m32 = argc == 2 && std::string_view(argv[1]) == "--bench-cone-m32";
    const bool run_bench_compact_cone_tile = argc == 2 && std::string_view(argv[1]) == "--bench-compact-cone-tile";
    if (argc != 1 && !ranks_only && !select_topk_only && !run_bench && !run_bench_cohort &&
        !run_bench_cohort_mixed && !run_bench_cone && !run_bench_shortlist &&
        !run_bench_shard_merge && !run_bench_select_topk && !run_bench_cone_m32 &&
        !run_bench_compact_cone_tile) {
        std::fprintf(stderr,
                     "usage: %s [--bench|--bench-cohort|--bench-cohort-mixed|--bench-cone|--bench-cone-m32|--bench-compact-cone-tile|--bench-shortlist|--bench-shard-merge|--bench-select-topk|--test-select-topk]\n",
                     argv[0]);
        return 2;
    }
    if (!mx::metal::is_available() || !mx::metal::is_nax_available()) {
        if (!run_bench && !run_bench_cohort && !run_bench_cohort_mixed && !run_bench_cone &&
            !run_bench_shortlist && !run_bench_shard_merge && !run_bench_select_topk &&
            !run_bench_cone_m32 && !run_bench_compact_cone_tile) {
            std::puts("skip: this GPU does not support NAX");
            return 0;
        }
        std::fprintf(stderr, "native_dsv41_indexer_nax: benchmark needs a NAX GPU\n");
        return 1;
    }
    mx::set_default_device(mx::Device::gpu);
    try {
        if (run_bench) {
            bench();
            return 0;
        }
        if (run_bench_cohort) {
            bench_cohort();
            return 0;
        }
        if (run_bench_cohort_mixed) {
            bench_cohort_mixed();
            return 0;
        }
        if (run_bench_cone) {
            bench_cone();
            return 0;
        }
        if (run_bench_cone_m32) {
            bench_cone_m32_and_mask_skip();
            return 0;
        }
        if (run_bench_compact_cone_tile) {
            bench_compact_cone_tile();
            return 0;
        }
        if (run_bench_shortlist) {
            bench_shortlist();
            return 0;
        }
        if (run_bench_shard_merge) {
            bench_shard_merge();
            return 0;
        }
        if (run_bench_select_topk) {
            bench_select_topk();
            return 0;
        }
        if (select_topk_only) {
            test_select_topk_fused_parity();
            return 0;
        }
        test_select_topk_fused_parity();
        test_prefill_rank_selection();
        test_prefill_m32_and_vec4_parity();
        test_prefill_rank_capture();
        test_prefill_rank16_refine_bin();
        test_shortlist_capture();
        test_ordered_shard_merge_and_fused_ranked_ids();
        if (ranks_only) return 0;
        test_cone_m32_and_mask_skip_parity();
        test_compact_cone_prefill_tile_parity();
        test_split_order();
        test_fused_candidate_block_selection();
        test_shared_rows();
        test_cone_parity();
        test_parity();
        test_query_rope_fp4_parity();
        test_cohort_nan_inf_and_store_scores();
        test_cohort_ragged_parity();
        test_cohort_mixed_multirow_parity();
        std::puts("native_dsv41_indexer_nax: all passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "native_dsv41_indexer_nax FAILED: %s\n", e.what());
        return 1;
    }
}
