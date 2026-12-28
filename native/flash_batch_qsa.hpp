#pragma once

// Cross-lane sparse QSA decode for W = 2..4 independent requests: one selector dispatch
// with one 1,024-thread threadgroup per lane (instead of W single-threadgroup dispatches)
// and one two-pass indexed attention over all lanes' query heads (instead of W pairs).
// Each lane reads its own block keys or FP32 head scores, K/V cache and token list through its own
// buffer; per-lane arithmetic is the one-lane kernels' (the two-row selector body and the
// indexed decode partial/reduce passes), so every lane's tokens and output equal its
// one-lane `qsa_singleton::tokens` and `qsa_indexed_decode::attention` bit for bit.

#include "stream_sync.hpp"
#include "device_verdicts.hpp"
#include "metal_kernel.hpp"
#include "qsa_indexed_decode.hpp"
#include "qsa_singleton.hpp"
#include "qsa_paged.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace vf::flash_batch_qsa {
namespace mx = mlx::core;
using mx::array;

inline constexpr int max_lanes = 4;
inline constexpr int token_slots = 2048 + 3;  // 512 blocks of 4 tokens and a tail of up to 3

inline thread_local std::array<uint64_t, max_lanes + 1> select_calls{};
inline thread_local std::array<uint64_t, max_lanes + 1> attention_calls{};

inline bool enabled() {
    static const bool requested = [] {
        const auto* flag = std::getenv("VESPERFORGE_FLASH_BATCH_QSA");
        return !flag || std::string_view(flag) != "0";
    }();
    return requested && mx::default_device() == mx::Device::gpu;
}

inline void replace_once(std::string& text, std::string_view from, std::string_view to) {
    const auto at = text.find(from);
    if (at == std::string::npos || text.find(from, at + 1) != std::string::npos) {
        throw std::logic_error("unexpected QSA kernel source near: " + std::string(from));
    }
    text.replace(at, from.size(), to);
}

inline std::string select_source(bool block_keys) {
    std::string text(omlx_qsa::decode_select_pair_source);
    // Row `row` of the grid is row `row % rpl` of lane `row / rpl`: one decode row per lane
    // (rpl 1, scores [4, 1, blocks]) or both verify rows of an MTP pair (rpl 2, scores
    // [2 * 4, 1, stride] as `qsa_singleton::pair_head_scores` returns them). The row count
    // per lane is a launch argument, so one pipeline serves every lane layout.
    replace_once(text, "const uint stride = uint(head_scores_shape[head_scores_ndim - 1]);",
                 "const uint score_lane = row / uint(rpl);\n"
                 "    const uint stride = score_lane == 0 ? uint(scores0_shape[scores0_ndim - 1])\n"
                 "        : score_lane == 1 ? uint(scores1_shape[scores1_ndim - 1])\n"
                 "        : score_lane == 2 ? uint(scores2_shape[scores2_ndim - 1])\n"
                 "                    : uint(scores3_shape[scores3_ndim - 1]);");
    replace_once(text, "const uint n = uint(counts[row]);",
                 "const uint n = uint(counts[1 + 2 * row]);");
    const std::string row_base =
        "(score_lane == 0 ? scores0 : score_lane == 1 ? scores1 : score_lane == 2 ? scores2 : scores3)";
    replace_once(text, "const device float* hs = head_scores + size_t(row) * H * stride;",
                 block_keys ? "const device uint* hs = " + row_base + " + size_t(row % uint(rpl)) * stride;"
                            : "const device float* hs = " + row_base + " + size_t(row % uint(rpl)) * H * stride;");
    if (block_keys) {
        replace_once(text, "const float div = divisor[0];", "");
        replace_once(text, "qsa_block_key(hs, stride, e, H, div)", "hs[e]");
        replace_once(text, "qsa_block_key(hs, stride, (j) * TG + tid, H, div)", "hs[(j) * TG + tid]");
    }
    replace_once(text, "device int* out = row == 0 ? tokens0 : tokens1;",
                 "device int* out = tokens + size_t(row) * uint(counts[0]);");
    replace_once(text, "const uint tail = uint(counts[2 + row]);",
                 "const uint tail = uint(counts[2 + 2 * row]);");
    return text;
}

inline std::string tile_candidates_source() {
    std::string text(omlx_qsa::decode_select_pair_source);
    qsa_block_keys::use_decode_threadgroup(text);
    replace_once(text, "const uint stride = uint(head_scores_shape[head_scores_ndim - 1]);",
                 "const uint tile = threadgroup_position_in_grid.x;\n"
                 "    const uint score_lane = row / uint(rpl);\n"
                 "    const uint total_blocks = uint(counts[1 + 2 * row]);\n"
                 "    const uint base = tile * TILE_BLOCKS;\n"
                 "    if (base >= total_blocks) return;\n"
                 "    const uint stride = score_lane == 0 ? uint(scores0_shape[scores0_ndim - 1])\n"
                 "        : score_lane == 1 ? uint(scores1_shape[scores1_ndim - 1])\n"
                 "        : score_lane == 2 ? uint(scores2_shape[scores2_ndim - 1])\n"
                 "                    : uint(scores3_shape[scores3_ndim - 1]);");
    replace_once(text, "const uint n = uint(counts[row]);",
                 "const uint n = min(uint(TILE_BLOCKS), total_blocks - base);");
    const std::string row_base =
        "(score_lane == 0 ? scores0 : score_lane == 1 ? scores1 : score_lane == 2 ? scores2 : scores3)";
    replace_once(text, "const device float* hs = head_scores + size_t(row) * H * stride;",
                 "const device uint* hs = " + row_base + " + size_t(row % uint(rpl)) * stride + base;");
    replace_once(text, "const float div = divisor[0];", "");
    replace_once(text, "device int* out = row == 0 ? tokens0 : tokens1;",
                 "device ulong* out = candidates + size_t(row) * uint(counts[counts_shape[0] - 1]) + size_t(tile) * K;");
    replace_once(text, "const uint tail = uint(counts[2 + row]);", "");
    replace_once(text, "uint keys[KEEP > 0 ? KEEP : 1];",
                 "if (n <= K) {\n"
                 "        if (tid < n) {\n"
                 "            out[tid] = (ulong(hs[tid]) << 32) | ulong(base + tid);\n"
                 "        }\n"
                 "        return;\n"
                 "    }\n"
                 "    uint keys[KEEP > 0 ? KEEP : 1];");
    replace_once(text, "keys[j] = e < n ? qsa_block_key(hs, stride, e, H, div) : 0u;",
                 "keys[j] = e < n ? hs[e] : 0u;");
    replace_once(text, "qsa_block_key(hs, stride, (j) * TG + tid, H, div))", "hs[(j) * TG + tid])");
    replace_once(text,
                 "for (uint r = 0; r < R; ++r) {\n"
                 "                out[rank * R + r] = int(e * R + r);\n"
                 "            }",
                 "out[rank] = (ulong(QSA_KEY(j)) << 32) | ulong(base + e);");
    replace_once(text,
                 "if (tid < tail) {\n"
                 "        out[K * R + tid] = int(n * R + tid);\n"
                 "    }",
                 "");
    return text;
}

// Probes run on their own stream: a variant that cannot launch must not fail work that
// is already queued on the decode stream.
inline mx::Stream probe_stream() {
    static thread_local std::map<mx::Device, mx::Stream> streams;
    const auto device = mx::default_device();
    auto it = streams.find(device);
    if (it == streams.end()) {
        it = streams.emplace(device, vf::new_stream(device)).first;
    }
    return it->second;
}

// Token lists [rows, 2051] over W inputs of the same format: FP32 dots or uint32 keys.
// Each lane owns `rpl` rows. Row r ranks its first blocks[r] blocks and outputs
// 2048 + tails[r] tokens.
inline array select(std::span<const array> scores, std::span<const int> blocks, std::span<const int> tails,
                    int rpl, int per, int keep, mx::StreamOrDevice stream = {}) {
    static const auto head_kernel = vf::metal_kernel(
        "vf_flash_batch_qsa_select", {"scores0", "scores1", "scores2", "scores3", "divisor", "counts", "rpl"},
        {"tokens"}, select_source(false), omlx_qsa::decode_select_header, true);
    static const auto key_kernel = vf::metal_kernel(
        "vf_flash_batch_qsa_select_keys", {"scores0", "scores1", "scores2", "scores3", "divisor", "counts", "rpl"},
        {"tokens"}, select_source(true), omlx_qsa::decode_select_header, true);
    const bool block_keys = scores.front().dtype() == mx::uint32;
    const auto& kernel = block_keys ? key_kernel : head_kernel;
    const int lanes = static_cast<int>(scores.size());
    const int rows = static_cast<int>(blocks.size());
    std::vector<array> inputs;
    for (int r = 0; r < max_lanes; ++r) {
        inputs.push_back(scores[r < lanes ? r : 0]);
    }
    inputs.push_back(qsa_singleton::divisor());
    inputs.push_back(qsa_block_keys::make_select_counts(blocks, tails, token_slots));
    inputs.push_back(array(rpl));
    return kernel(inputs, {{rows, token_slots}}, {mx::int32}, {qsa_singleton::threads, rows, 1},
                  {qsa_singleton::threads, 1, 1},
                  {{"H", 4}, {"K", 512}, {"R", 4}, {"PER", per}, {"KEEP", keep}},
                  std::nullopt, false, stream)[0];
}

inline array tile_candidates(std::span<const array> scores, const array& counts, int rows, int rpl,
                             int max_tiles, mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_flash_batch_qsa_tile_candidates", {"scores0", "scores1", "scores2", "scores3", "counts", "rpl"},
        {"candidates"}, tile_candidates_source(), omlx_qsa::decode_select_header, true);
    const int lanes = static_cast<int>(scores.size());
    std::vector<array> inputs;
    for (int r = 0; r < max_lanes; ++r) {
        inputs.push_back(scores[r < lanes ? r : 0]);
    }
    inputs.push_back(counts);
    inputs.push_back(array(rpl));
    const int tg = qsa_block_keys::decode_select_threads;
    return kernel(inputs, {{rows, max_tiles * 512}}, {mx::uint64},
                  {max_tiles * tg, rows, 1}, {tg, 1, 1},
                  {{"H", 4}, {"K", 512}, {"R", 1}, {"PER", 16}, {"KEEP", 16},
                   {"TILE_BLOCKS", qsa_block_keys::decode_tile_blocks}},
                  std::nullopt, false, stream)[0];
}

// Register budget of the W-lane selector with `rpl` rows per lane for PER, or -1: it must
// launch and rank an all-equal probe exactly on rows of different lengths and tails
// (with two rows per lane, row 0 one block shorter, as a verify pair reads its bank).
inline int qualified_keep(int per, int rpl = 1, bool block_keys = false) {
    using Key = std::tuple<mx::Device, int, int, bool>;
    static DeviceVerdicts<Key, int> qualified;
    return qualified.get({mx::default_device(), per, rpl, block_keys}, [&]() -> int {
        int verdict = -1;
        const auto stream = probe_stream();
        const int probe_blocks = std::max(518, (per / 2) * qsa_singleton::threads + 4);
        constexpr std::array<int, max_lanes> shorter{3, 0, 1, 2};
        constexpr std::array<int, 2 * max_lanes> tail_cycle{1, 3, 0, 2, 2, 0, 3, 1};
        std::vector<array> scores;
        std::vector<int> blocks, tails;
        for (int n = 0; n < max_lanes; ++n) {
            const int stride = probe_blocks - shorter[n];
            scores.push_back(block_keys ? mx::zeros({rpl, stride}, mx::uint32, stream)
                                        : mx::zeros({4 * rpl, 1, stride}, mx::float32, stream));
            for (int j = 0; j < rpl; ++j) {
                blocks.push_back(stride - (rpl - 1 - j));
                tails.push_back(tail_cycle[blocks.size() - 1]);
            }
        }
        for (const int keep : qsa_singleton::keep_candidates(per)) {
            try {
                auto probe = select(scores, blocks, tails, rpl, per, keep, stream);
                mx::eval(probe);
                bool exact = true;
                for (int r = 0; r < static_cast<int>(blocks.size()); ++r) {
                    auto row = mx::contiguous(mx::slice(probe, {r, 0}, {r + 1, 2048 + tails[r]}, stream), false,
                                              stream);
                    mx::eval(row);
                    exact &= qsa_singleton::probe_exact(row, blocks[r], tails[r]);
                }
                if (exact) {
                    verdict = keep;
                    break;
                }
            } catch (const std::exception&) {
            }
        }
        return verdict;
    });
}

inline bool qualified_block_keys_tile_select(int rpl = 1) {
    using Key = std::tuple<mx::Device, int>;
    static DeviceVerdicts<Key, bool> qualified;
    return qualified.get({mx::default_device(), rpl}, [&]() -> bool {
        bool verdict = false;
        const int merge_keep = qsa_block_keys::qualified_merge_keep(2);
        if (merge_keep < 0) {
            return false;
        }
        try {
            const auto stream = probe_stream();
            constexpr std::array<int, max_lanes> lane_blocks{
                520, qsa_block_keys::decode_tile_blocks,
                qsa_block_keys::decode_tile_blocks + 300, qsa_block_keys::decode_tile_blocks + 520};
            constexpr std::array<int, 2 * max_lanes> tail_cycle{1, 3, 0, 2, 2, 0, 3, 1};
            std::vector<array> scores;
            std::vector<int> blocks, tails;
            for (int n = 0; n < max_lanes; ++n) {
                scores.push_back(mx::zeros({rpl, lane_blocks[n]}, mx::uint32, stream));
                for (int j = 0; j < rpl; ++j) {
                    blocks.push_back(lane_blocks[n] - (rpl - 1 - j));
                    tails.push_back(tail_cycle[blocks.size() - 1]);
                }
            }
            const int rows = static_cast<int>(blocks.size());
            auto counts = qsa_block_keys::make_select_counts(blocks, tails, token_slots, 2 * 512);
            auto cands = tile_candidates(scores, counts, rows, rpl, 2, stream);
            auto probe = qsa_block_keys::decode_merge_counts(cands, counts, rows, token_slots, 2, merge_keep, stream);
            mx::eval(probe);
            const auto* ids = probe.data<int32_t>();
            bool exact = true;
            for (int r = 0; r < rows; ++r) {
                const int first = (blocks[r] - 512) * 4;
                for (int i = 0; i < 2048 + tails[r]; ++i) {
                    exact &= ids[r * token_slots + i] == first + i;
                }
            }
            verdict = exact;
        } catch (const std::exception&) {
            verdict = false;
        }
        return verdict;
    });
}

// Row token lists; `packed` is the selector's [rows, 2051] output they are rows of, which
// the batched attention reads in place.
struct Tokens : std::vector<array> {
    std::optional<array> packed;
};

inline bool remap_lanes(Tokens& selected, std::span<qsa_paged::Pool::Append> appends, int rows) {
    std::vector<array> roots;
    roots.reserve(appends.size() * (rows + 2));
    for (size_t n = 0; n < appends.size(); ++n) {
        if (!appends[n].pool) continue;
        for (int r = 0; r < rows; ++r) {
            auto& indices = selected[n * rows + r];
            indices = mx::contiguous(indices);
            roots.push_back(indices);
        }
    }
    if (roots.empty()) return false;
    qsa_paged::Pool::evaluate(std::move(roots), appends);

    for (size_t n = 0; n < appends.size(); ++n) {
        auto& append = appends[n];
        if (!append.pool) continue;
        const int first = static_cast<int>(n) * rows;
        const std::span<array> picks(selected.data() + first, static_cast<size_t>(rows));
        append.pool->remap_evaluated(picks, append.past + append.keys.shape(1));
        if (selected.packed) {
            std::vector<array> padded;
            padded.reserve(rows);
            for (const auto& row : picks) {
                const int width = row.shape(1);
                padded.push_back(width == token_slots ? row :
                    mx::concatenate({row, mx::full({1, token_slots - width}, -1, mx::int32)}, 1));
            }
            const auto lane = rows == 1 ? padded.front() : mx::concatenate(padded, 0);
            selected.packed = mx::slice_update(*selected.packed, lane, {first, 0}, {first + rows, token_slots});
        }
    }
    return true;
}

inline std::optional<Tokens> select_rows(std::span<const array> scores, std::span<const int> blocks,
                                                     std::span<const int> tails, int rpl) {
    int widest = 0;
    for (int r = 0; r < static_cast<int>(blocks.size()); ++r) {
        if (!qsa_singleton::supported(blocks[r], tails[r])) {
            return std::nullopt;
        }
        widest = std::max(widest, blocks[r]);
    }
    const bool block_keys = scores.front().dtype() == mx::uint32;
    array all(0);
    if (block_keys && widest > qsa_block_keys::decode_single_stage_max_blocks) {
        const int max_tiles = (widest + qsa_block_keys::decode_tile_blocks - 1) / qsa_block_keys::decode_tile_blocks;
        if (max_tiles > qsa_block_keys::max_decode_tiles) {
            return std::nullopt;
        }
        const int merge_per = qsa_block_keys::decode_merge_per(max_tiles);
        const int merge_keep = qsa_block_keys::qualified_merge_keep(merge_per);
        if (!qualified_block_keys_tile_select(rpl) || merge_keep < 0) {
            return std::nullopt;
        }
        const int rows = static_cast<int>(blocks.size());
        auto counts = qsa_block_keys::make_select_counts(blocks, tails, token_slots, max_tiles * 512);
        auto cands = tile_candidates(scores, counts, rows, rpl, max_tiles);
        all = qsa_block_keys::decode_merge_counts(cands, counts, rows, token_slots, merge_per, merge_keep);
    } else {
        const int per = qsa_singleton::blocks_per_thread(widest);
        const int keep = qualified_keep(per, rpl, block_keys);
        if (keep < 0) {
            return std::nullopt;
        }
        all = select(scores, blocks, tails, rpl, per, keep);
    }
    ++select_calls[scores.size()];
    Tokens out;
    for (int r = 0; r < static_cast<int>(blocks.size()); ++r) {
        out.push_back(mx::slice(all, {r, 0}, {r + 1, 2048 + tails[r]}));
    }
    out.packed = std::move(all);
    return out;
}

// Lane token lists of the singleton selector, or nullopt when any lane is out of its range.
inline std::optional<Tokens> tokens(std::span<const array> head_scores,
                                                std::span<const int> key_tokens) {
    const int lanes = static_cast<int>(head_scores.size());
    if (!enabled() || !qsa_singleton::selector_enabled() || lanes < 2 || lanes > max_lanes ||
        key_tokens.size() != head_scores.size()) {
        return std::nullopt;
    }
    const bool block_keys = head_scores.front().dtype() == mx::uint32;
    std::vector<int> blocks(lanes), tails(lanes);
    for (int r = 0; r < lanes; ++r) {
        const auto& s = head_scores[r];
        const bool valid = block_keys
            ? s.dtype() == mx::uint32 && s.ndim() == 2 && s.shape(0) == 1
            : s.dtype() == mx::float32 && s.ndim() == 3 && s.shape(0) == 4 && s.shape(1) == 1;
        if (!valid) {
            return std::nullopt;
        }
        blocks[r] = s.shape(-1);
        tails[r] = key_tokens[r] - 4 * blocks[r];
    }
    return select_rows(head_scores, blocks, tails, 1);
}

// Token lists of W verify pairs (2W rows): lane n's FP32 head scores [8, 1, stride]
// (`qsa_singleton::pair_head_scores`), its rows' visible blocks and key counts. Row
// 2n + j equals `qsa_singleton::pair_tokens` row j of lane n bit for bit.
inline std::optional<Tokens> pair_tokens(std::span<const array> head_scores,
                                                     std::span<const int> blocks,
                                                     std::span<const int> key_tokens) {
    const int lanes = static_cast<int>(head_scores.size());
    if (!enabled() || !qsa_singleton::selector_enabled() || !qsa_singleton::pair_enabled() || lanes < 2 ||
        lanes > max_lanes || static_cast<int>(blocks.size()) != 2 * lanes || key_tokens.size() != blocks.size()) {
        return std::nullopt;
    }
    std::vector<int> tails(2 * lanes);
    for (int n = 0; n < lanes; ++n) {
        const auto& s = head_scores[n];
        if (s.ndim() != 3 || s.shape(0) != 8 || s.shape(1) != 1 || s.dtype() != mx::float32 ||
            s.shape(2) != std::max(blocks[2 * n], blocks[2 * n + 1])) {
            return std::nullopt;
        }
    }
    for (int r = 0; r < 2 * lanes; ++r) {
        tails[r] = key_tokens[r] - 4 * blocks[r];
    }
    auto out = select_rows(head_scores, blocks, tails, 2);
    if (out) {
        qsa_singleton::pair_rows += 2 * lanes;
    }
    return out;
}

// BF16 scoring for W verify pairs in one launch. Each pair shares its lane's bank.
inline std::optional<Tokens> pair_tokens(const array& queries, std::span<const array> banks,
                                         std::span<const int> blocks, std::span<const int> key_tokens) {
    const int lanes = static_cast<int>(banks.size());
    if (!enabled() || !qsa_singleton::selector_enabled() || !qsa_singleton::pair_enabled() ||
        lanes < 2 || lanes > max_lanes || blocks.size() != 2 * banks.size() ||
        key_tokens.size() != blocks.size()) {
        return std::nullopt;
    }
    std::vector<int> tails;
    for (size_t r = 0; r < blocks.size(); ++r) {
        tails.push_back(key_tokens[r] - 4 * blocks[r]);
    }
    auto fused = qsa_block_keys::tokens(queries, banks, blocks, tails, 2);
    if (!fused) {
        return std::nullopt;
    }
    ++select_calls[lanes];
    qsa_singleton::pair_rows += 2 * lanes;
    return Tokens{std::move(fused->rows), std::move(fused->packed)};
}

inline const std::string& partials_source() {
    static const std::string source = [] {
        std::string text(qsa_indexed_decode::partials_source());
        // Queries [W, heads, 256] and token lists [W, SLOTS] arrive packed; each lane's K/V
        // cache keeps its own buffer and strides.
        replace_once(text, "const int block = threadgroup_position_in_grid.z;",
                     "const int lane_id = int(threadgroup_position_in_grid.z) / BLOCKS;\n"
                     "    const int kv_lane = lane_id / rpl[0];\n"
                     "    const int block = int(threadgroup_position_in_grid.z) % BLOCKS;\n"
                     "    const device T* queries = queries_all + size_t(lane_id) * (2 * GQA) * 256;\n"
                     "    const int queries_strides[3] = {0, 256, 1};\n"
                     "    const device int* indices = indices_all + size_t(lane_id) * SLOTS;\n"
                     "    const int indices_strides[2] = {0, 1};\n"
                     "    const device T* keys = kv_lane == 0 ? keys0 : kv_lane == 1 ? keys1\n"
                     "        : kv_lane == 2 ? keys2 : keys3;\n"
                     "    const device T* values = kv_lane == 0 ? values0 : kv_lane == 1 ? values1\n"
                     "        : kv_lane == 2 ? values2 : values3;\n"
                     "    auto keys_strides = kv_lane == 0 ? keys0_strides : kv_lane == 1\n"
                     "        ? keys1_strides : kv_lane == 2 ? keys2_strides : keys3_strides;\n"
                     "    auto values_strides = kv_lane == 0 ? values0_strides : kv_lane == 1\n"
                     "        ? values1_strides : kv_lane == 2 ? values2_strides : values3_strides;");
        replace_once(text, "const int count = int(indices_shape[1]);",
                     "const int count = counts[lane_id];");
        replace_once(text, "const int partial = head * BLOCKS + block;",
                     "const int partial = (lane_id * 2 * GQA + head) * BLOCKS + block;");
        return text;
    }();
    return source;
}

// MLX uses device storage for arrays with eight or more elements.
inline array device_int(int value) {
    const int32_t data[8] = {value};
    return array(data, {8}, mx::int32);
}

inline constexpr int single_pass_group = 2;

// Set VESPERFORGE_FLASH_BATCH_QSA_SINGLE_PASS_GROUP=1 to fall back to the ungrouped single-pass kernel.
inline bool single_pass_grouped_enabled() {
    const auto* flag = std::getenv("VESPERFORGE_FLASH_BATCH_QSA_SINGLE_PASS_GROUP");
    return !flag || std::string_view(flag) != "1";
}

// Grouped single-pass batched QSA attention: one threadgroup shares 16B K/V loads across
// GROUP query heads of the same kv_head for one query row, preserving exact per-head slot
// traversal and FP32 softmax reduction order.
inline constexpr auto single_pass_grouped_source = R"metal(
    constexpr int parts = 32;
    constexpr int elements = 8;
    constexpr uint groups_per_kv = (uint(GQA) + uint(GROUP) - 1u) / uint(GROUP);
    const uint tg_id = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint kv_head = tg_id / groups_per_kv;
    const uint local_head0 = (tg_id % groups_per_kv) * uint(GROUP);
    const uint head0 = kv_head * uint(GQA) + local_head0;
    const uint active = min(uint(GROUP), uint(GQA) - local_head0);
    const uint part = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const uint cache = row / uint(rpl[0]);
    const auto query_row = queries_all + size_t(row) * (2u * uint(GQA)) * 256u;
    const auto token_row = indices_all + size_t(row) * uint(SLOTS);
    const int count = counts[row];
    const auto key_bank = cache == 0 ? keys0 : cache == 1 ? keys1 : cache == 2 ? keys2 : keys3;
    const auto value_bank = cache == 0 ? values0 : cache == 1 ? values1 : cache == 2 ? values2 : values3;
    const auto ks = cache == 0 ? keys0_strides : cache == 1 ? keys1_strides
        : cache == 2 ? keys2_strides : keys3_strides;
    const auto vs = cache == 0 ? values0_strides : cache == 1 ? values1_strides
        : cache == 2 ? values2_strides : values3_strides;
    const auto key_token_stride = ks[1];
    const auto value_token_stride = vs[1];
    const auto key = key_bank + size_t(kv_head) * ks[0] + lane * elements;
    const auto value = value_bank + size_t(kv_head) * vs[0] + lane * elements;
    auto output_row = out + size_t(row) * (2u * uint(GQA)) * 256u;

    float q[GROUP][elements];
    float acc[GROUP][elements];
    float peak[GROUP];
    float total[GROUP];
    for (int g = 0; g < GROUP; ++g) {
        peak[g] = Limits<float>::finite_min;
        total[g] = 0.f;
        for (int i = 0; i < elements; ++i) {
            acc[g][i] = 0.f;
        }
        if (uint(g) < active) {
            const auto query = query_row + size_t(head0 + uint(g)) * 256u + lane * elements;
            const packed_bfloat4 q0 = *reinterpret_cast<const device packed_bfloat4*>(query);
            const packed_bfloat4 q1 = *reinterpret_cast<const device packed_bfloat4*>(query + 4);
            q[g][0] = 0.0625f * float(q0[0]);
            q[g][1] = 0.0625f * float(q0[1]);
            q[g][2] = 0.0625f * float(q0[2]);
            q[g][3] = 0.0625f * float(q0[3]);
            q[g][4] = 0.0625f * float(q1[0]);
            q[g][5] = 0.0625f * float(q1[1]);
            q[g][6] = 0.0625f * float(q1[2]);
            q[g][7] = 0.0625f * float(q1[3]);
        } else {
            for (int i = 0; i < elements; ++i) {
                q[g][i] = 0.f;
            }
        }
    }

    const bool kv_aligned16 =
        ((uintptr_t(key) | uintptr_t(value) | (size_t(key_token_stride) * sizeof(T)) |
          (size_t(value_token_stride) * sizeof(T))) & 15ul) == 0ul;
    if (kv_aligned16) {
        for (int slot = int(part); slot < count; slot += parts) {
            const size_t tok = size_t(token_row[size_t(slot)]);
            const uint4 kw = *reinterpret_cast<const device uint4*>(key + tok * key_token_stride);
            const bfloat2 k01 = as_type<bfloat2>(kw.x);
            const bfloat2 k23 = as_type<bfloat2>(kw.y);
            const bfloat2 k45 = as_type<bfloat2>(kw.z);
            const bfloat2 k67 = as_type<bfloat2>(kw.w);
            const float kf0 = float(k01.x);
            const float kf1 = float(k01.y);
            const float kf2 = float(k23.x);
            const float kf3 = float(k23.y);
            const float kf4 = float(k45.x);
            const float kf5 = float(k45.y);
            const float kf6 = float(k67.x);
            const float kf7 = float(k67.y);
            float keep_g[GROUP];
            float add_g[GROUP];
            for (int g = 0; g < GROUP; ++g) {
                if (uint(g) < active) {
                    float score = 0.f;
                    {
                        #pragma clang fp reassociate(off)
                        score += q[g][0] * kf0;
                        score += q[g][1] * kf1;
                        score += q[g][2] * kf2;
                        score += q[g][3] * kf3;
                        score += q[g][4] * kf4;
                        score += q[g][5] * kf5;
                        score += q[g][6] * kf6;
                        score += q[g][7] * kf7;
                    }
                    score = simd_sum(score);
                    const float next_peak = max(peak[g], score);
                    const float keep = fast::exp(peak[g] - next_peak);
                    const float add = fast::exp(score - next_peak);
                    total[g] = total[g] * keep + add;
                    peak[g] = next_peak;
                    keep_g[g] = keep;
                    add_g[g] = add;
                }
            }
            const uint4 vw = *reinterpret_cast<const device uint4*>(value + tok * value_token_stride);
            const bfloat2 v01 = as_type<bfloat2>(vw.x);
            const bfloat2 v23 = as_type<bfloat2>(vw.y);
            const bfloat2 v45 = as_type<bfloat2>(vw.z);
            const bfloat2 v67 = as_type<bfloat2>(vw.w);
            const float vf0 = float(v01.x);
            const float vf1 = float(v01.y);
            const float vf2 = float(v23.x);
            const float vf3 = float(v23.y);
            const float vf4 = float(v45.x);
            const float vf5 = float(v45.y);
            const float vf6 = float(v67.x);
            const float vf7 = float(v67.y);
            for (int g = 0; g < GROUP; ++g) {
                if (uint(g) < active) {
                    const float keep = keep_g[g];
                    const float add = add_g[g];
                    acc[g][0] = acc[g][0] * keep + add * vf0;
                    acc[g][1] = acc[g][1] * keep + add * vf1;
                    acc[g][2] = acc[g][2] * keep + add * vf2;
                    acc[g][3] = acc[g][3] * keep + add * vf3;
                    acc[g][4] = acc[g][4] * keep + add * vf4;
                    acc[g][5] = acc[g][5] * keep + add * vf5;
                    acc[g][6] = acc[g][6] * keep + add * vf6;
                    acc[g][7] = acc[g][7] * keep + add * vf7;
                }
            }
        }
    } else {
        for (int slot = int(part); slot < count; slot += parts) {
            const size_t tok = size_t(token_row[size_t(slot)]);
            const auto k = key + tok * key_token_stride;
            const packed_bfloat4 k0 = *reinterpret_cast<const device packed_bfloat4*>(k);
            const packed_bfloat4 k1 = *reinterpret_cast<const device packed_bfloat4*>(k + 4);
            const float kf0 = float(k0[0]);
            const float kf1 = float(k0[1]);
            const float kf2 = float(k0[2]);
            const float kf3 = float(k0[3]);
            const float kf4 = float(k1[0]);
            const float kf5 = float(k1[1]);
            const float kf6 = float(k1[2]);
            const float kf7 = float(k1[3]);
            float keep_g[GROUP];
            float add_g[GROUP];
            for (int g = 0; g < GROUP; ++g) {
                if (uint(g) < active) {
                    float score = 0.f;
                    {
                        #pragma clang fp reassociate(off)
                        score += q[g][0] * kf0;
                        score += q[g][1] * kf1;
                        score += q[g][2] * kf2;
                        score += q[g][3] * kf3;
                        score += q[g][4] * kf4;
                        score += q[g][5] * kf5;
                        score += q[g][6] * kf6;
                        score += q[g][7] * kf7;
                    }
                    score = simd_sum(score);
                    const float next_peak = max(peak[g], score);
                    const float keep = fast::exp(peak[g] - next_peak);
                    const float add = fast::exp(score - next_peak);
                    total[g] = total[g] * keep + add;
                    peak[g] = next_peak;
                    keep_g[g] = keep;
                    add_g[g] = add;
                }
            }
            const auto v = value + tok * value_token_stride;
            const packed_bfloat4 v0 = *reinterpret_cast<const device packed_bfloat4*>(v);
            const packed_bfloat4 v1 = *reinterpret_cast<const device packed_bfloat4*>(v + 4);
            const float vf0 = float(v0[0]);
            const float vf1 = float(v0[1]);
            const float vf2 = float(v0[2]);
            const float vf3 = float(v0[3]);
            const float vf4 = float(v1[0]);
            const float vf5 = float(v1[1]);
            const float vf6 = float(v1[2]);
            const float vf7 = float(v1[3]);
            for (int g = 0; g < GROUP; ++g) {
                if (uint(g) < active) {
                    const float keep = keep_g[g];
                    const float add = add_g[g];
                    acc[g][0] = acc[g][0] * keep + add * vf0;
                    acc[g][1] = acc[g][1] * keep + add * vf1;
                    acc[g][2] = acc[g][2] * keep + add * vf2;
                    acc[g][3] = acc[g][3] * keep + add * vf3;
                    acc[g][4] = acc[g][4] * keep + add * vf4;
                    acc[g][5] = acc[g][5] * keep + add * vf5;
                    acc[g][6] = acc[g][6] * keep + add * vf6;
                    acc[g][7] = acc[g][7] * keep + add * vf7;
                }
            }
        }
    }

    threadgroup float peaks[GROUP][parts], totals[GROUP][parts], transpose[4][parts][parts + 1];
    if (lane == 0) {
        for (int g = 0; g < GROUP; ++g) {
            if (uint(g) < active) {
                peaks[g][part] = peak[g];
                totals[g][part] = total[g];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int g = 0; g < GROUP; ++g) {
        if (uint(g) < active) {
            const float factor = fast::exp(peaks[g][lane] - simd_max(peaks[g][lane]));
            const float denom = simd_sum(totals[g][lane] * factor);
            for (int base = 0; base < elements; base += 4) {
                for (int b = 0; b < 4; ++b) {
                    transpose[b][lane][part] = acc[g][base + b];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int b = 0; b < 4; ++b) {
                    const float merged = simd_sum(transpose[b][part][lane] * factor);
                    acc[g][base + b] = denom == 0.f ? merged : merged / denom;
                }
                if (base + 4 < elements || uint(g + 1) < active) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if (lane == 0) {
                const auto dst = output_row + size_t(head0 + uint(g)) * 256u + part * elements;
                *reinterpret_cast<device packed_bfloat4*>(dst) =
                    packed_bfloat4(T(acc[g][0]), T(acc[g][1]), T(acc[g][2]), T(acc[g][3]));
                *reinterpret_cast<device packed_bfloat4*>(dst + 4) =
                    packed_bfloat4(T(acc[g][4]), T(acc[g][5]), T(acc[g][6]), T(acc[g][7]));
            }
        }
    }
)metal";

inline std::vector<array> pack_attention_inputs(std::span<const array> q, std::span<const array> k,
                                                std::span<const array> v,
                                                std::span<const array> indices, int rpl,
                                                const array* packed, const array* q_packed) {
    namespace qid = qsa_indexed_decode;
    // `lanes` counts query rows here; row r reads the K/V cache of lane r / rpl.
    const int lanes = static_cast<int>(q.size());
    const int kv_lanes = static_cast<int>(k.size());
    const int heads = q[0].shape(1);
    const bool in_place = packed && packed->shape() == mx::Shape{lanes, token_slots} &&
                          packed->dtype() == mx::int32 && packed->flags().row_contiguous;
    std::vector<int32_t> counts(std::max(8, lanes));
    std::vector<array> padded;
    for (int r = 0; r < lanes; ++r) {
        const int count = indices[r].shape(1);
        counts[r] = count;
        auto row = mx::reshape(indices[r], {1, count});
        if (in_place) {
            continue;
        }
        padded.push_back(count == token_slots ? row
            : mx::concatenate({row, mx::zeros({1, token_slots - count}, mx::int32)}, 1));
    }
    const mx::Shape q_shape{lanes, heads, qid::head_dim};
    const bool use_packed_q = q_packed && q_packed->shape() == q_shape &&
                              q_packed->dtype() == q[0].dtype();
    std::vector<array> inputs{use_packed_q ? mx::contiguous(*q_packed)
                                           : mx::contiguous(mx::concatenate(std::vector<array>(q.begin(), q.end()), 0)),
                              in_place ? mx::contiguous(*packed) : mx::contiguous(mx::concatenate(padded, 0)),
                              array(counts.data(), {static_cast<int>(counts.size())}, mx::int32)};
    for (const auto* group : {&k, &v}) {
        for (int r = 0; r < max_lanes; ++r) {
            inputs.push_back((*group)[r < kv_lanes ? r : 0]);
        }
    }
    inputs.push_back(device_int(rpl));
    return inputs;
}

inline array launch_single_pass(std::span<const array> q, std::span<const array> k,
                                std::span<const array> v, std::span<const array> indices,
                                int rpl = 1, const array* packed = nullptr,
                                const array* q_packed = nullptr) {
    namespace qid = qsa_indexed_decode;
    const int lanes = static_cast<int>(q.size());
    const int heads = q[0].shape(1);
    const int gqa = heads / qid::kv_heads;
    auto inputs = pack_attention_inputs(q, k, v, indices, rpl, packed, q_packed);
    if (!single_pass_grouped_enabled()) {
        static const auto single = vf::metal_kernel(
            "vf_flash_batch_qsa_single_pass",
            {"queries_all", "indices_all", "counts", "keys0", "keys1", "keys2", "keys3",
             "values0", "values1", "values2", "values3", "rpl"},
            {"out"}, std::string(R"metal(
                const uint head = threadgroup_position_in_grid.x;
                const uint row = threadgroup_position_in_grid.y;
                const uint cache = row / uint(rpl[0]);
                const auto query_row = queries_all + size_t(row) * (2 * GQA) * 256;
                constexpr int query_stride = 256;
                const auto token_row = indices_all + size_t(row) * SLOTS;
                constexpr int token_stride = 1;
                const int count = counts[row];
                const auto key_bank = cache == 0 ? keys0 : cache == 1 ? keys1 : cache == 2 ? keys2 : keys3;
                const auto value_bank = cache == 0 ? values0 : cache == 1 ? values1 : cache == 2 ? values2 : values3;
                const auto ks = cache == 0 ? keys0_strides : cache == 1 ? keys1_strides
                    : cache == 2 ? keys2_strides : keys3_strides;
                const auto vs = cache == 0 ? values0_strides : cache == 1 ? values1_strides
                    : cache == 2 ? values2_strides : values3_strides;
                const auto key_head_stride = ks[0], key_token_stride = ks[1];
                const auto value_head_stride = vs[0], value_token_stride = vs[1];
                auto output_row = out + size_t(row) * (2 * GQA) * 256;
            )metal") + qid::single_pass_source, "", false);
        return single(inputs, {{lanes, heads, qid::head_dim}}, {q[0].dtype()},
                      {qid::single_pass_threads * heads, lanes, 1}, {qid::single_pass_threads, 1, 1},
                      {{"T", q[0].dtype()}, {"GQA", gqa}, {"SLOTS", token_slots}},
                      std::nullopt, false, {})[0];
    }
    static const auto grouped = vf::metal_kernel(
        "vf_flash_batch_qsa_single_pass_grouped",
        {"queries_all", "indices_all", "counts", "keys0", "keys1", "keys2", "keys3",
         "values0", "values1", "values2", "values3", "rpl"},
        {"out"}, single_pass_grouped_source, "", false);
    const int groups_per_kv = (gqa + single_pass_group - 1) / single_pass_group;
    const int total_tgs = qid::kv_heads * groups_per_kv;
    return grouped(inputs, {{lanes, heads, qid::head_dim}}, {q[0].dtype()},
                   {qid::single_pass_threads * total_tgs, lanes, 1}, {qid::single_pass_threads, 1, 1},
                   {{"T", q[0].dtype()}, {"GQA", gqa}, {"SLOTS", token_slots},
                    {"GROUP", single_pass_group}},
                   std::nullopt, false, {})[0];
}

// Set VESPERFORGE_FLASH_BATCH_QSA_2PASS_FAST=0 to fall back to the vendored two-pass kernels.
inline bool two_pass_fast_enabled() {
    const auto* flag = std::getenv("VESPERFORGE_FLASH_BATCH_QSA_2PASS_FAST");
    return !flag || std::string_view(flag) != "0";
}

inline constexpr auto batch_two_pass_shared_partials_header = R"metal(
template <typename T>
inline uint4 vf_load_kv_vec(const device T* ptr, bool aligned16) {
    if (aligned16) {
        return *reinterpret_cast<const device uint4*>(ptr);
    }
    const packed_bfloat4 p0 = *reinterpret_cast<const device packed_bfloat4*>(ptr);
    const packed_bfloat4 p1 = *reinterpret_cast<const device packed_bfloat4*>(ptr + 4);
    return uint4(
        as_type<uint>(bfloat2(p0[0], p0[1])),
        as_type<uint>(bfloat2(p0[2], p0[3])),
        as_type<uint>(bfloat2(p1[0], p1[1])),
        as_type<uint>(bfloat2(p1[2], p1[3])));
}
)metal";

// Cooperative shared-KV first pass for batched two-pass QSA decode (GQA >= 8):
// simdgroups 0..3 load TILE K rows and simdgroups 4..7 load TILE V rows into
// double-buffered threadgroup SRAM so all GQA query heads reuse each KV load
// while keeping exact per-slot FP32 accumulation order.
inline constexpr auto batch_two_pass_shared_partials_source = R"metal(
    constexpr int components = 8;
    constexpr int TILE = 4;
    static_assert(GQA >= 8, "shared KV tile loader requires at least 8 simdgroups");
    const uint kv_head = threadgroup_position_in_grid.x;
    const uint z = threadgroup_position_in_grid.z;
    const uint lane_id = z / uint(BLOCKS);
    const uint block = z % uint(BLOCKS);
    const uint kv_lane = lane_id / uint(rpl[0]);
    const uint sg = thread_position_in_threadgroup.y;
    const uint lane = thread_index_in_simdgroup;
    const uint head = kv_head * uint(GQA) + sg;
    const uint col = lane * uint(components);
    const int count = counts[lane_id];

    const device T* query_row = queries_all + size_t(lane_id) * (2u * uint(GQA)) * 256u;
    const device int* token_row = indices_all + size_t(lane_id) * uint(SLOTS);
    const device T* key_bank = kv_lane == 0u ? keys0 : kv_lane == 1u ? keys1
        : kv_lane == 2u ? keys2 : keys3;
    const device T* value_bank = kv_lane == 0u ? values0 : kv_lane == 1u ? values1
        : kv_lane == 2u ? values2 : values3;
    const auto ks = kv_lane == 0u ? keys0_strides : kv_lane == 1u ? keys1_strides
        : kv_lane == 2u ? keys2_strides : keys3_strides;
    const auto vs = kv_lane == 0u ? values0_strides : kv_lane == 1u ? values1_strides
        : kv_lane == 2u ? values2_strides : values3_strides;
    const auto key_token_stride = ks[1];
    const auto value_token_stride = vs[1];
    const device T* key_base = key_bank + size_t(kv_head) * ks[0] + size_t(col);
    const device T* value_base = value_bank + size_t(kv_head) * vs[0] + size_t(col);

    thread float q[components];
    thread float out[components] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    {
        const device T* qp = query_row + size_t(head) * 256u + size_t(col);
        const packed_bfloat4 q0 = *reinterpret_cast<const device packed_bfloat4*>(qp);
        const packed_bfloat4 q1 = *reinterpret_cast<const device packed_bfloat4*>(qp + 4);
        q[0] = 0.0625f * float(q0[0]);
        q[1] = 0.0625f * float(q0[1]);
        q[2] = 0.0625f * float(q0[2]);
        q[3] = 0.0625f * float(q0[3]);
        q[4] = 0.0625f * float(q1[0]);
        q[5] = 0.0625f * float(q1[1]);
        q[6] = 0.0625f * float(q1[2]);
        q[7] = 0.0625f * float(q1[3]);
    }

    threadgroup uint4 k_sram[2][TILE][32];
    threadgroup uint4 v_sram[2][TILE][32];
    static_assert(sizeof(k_sram) + sizeof(v_sram) <= 32 * 1024,
                  "shared KV threadgroup memory exceeds 32 KiB");

    const bool kv_aligned16 =
        ((uintptr_t(key_base) | uintptr_t(value_base) |
          (size_t(key_token_stride) * sizeof(T)) |
          (size_t(value_token_stride) * sizeof(T))) & 15ul) == 0ul;

    float max_score = Limits<float>::finite_min;
    float sum_exp_score = 0.f;
    int slot = int(block);
    const int full_limit = count - (TILE - 1) * BLOCKS;
    uint buf = 0u;

    if (slot < full_limit) {
        if (sg < 4u) {
            const size_t tok = size_t(token_row[size_t(slot + int(sg) * BLOCKS)]);
            k_sram[0][sg][lane] = vf_load_kv_vec(key_base + tok * key_token_stride, kv_aligned16);
        } else if (sg < 8u) {
            const uint t = sg - 4u;
            const size_t tok = size_t(token_row[size_t(slot + int(t) * BLOCKS)]);
            v_sram[0][t][lane] = vf_load_kv_vec(value_base + tok * value_token_stride, kv_aligned16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        while (slot < full_limit) {
            const int next_slot = slot + TILE * BLOCKS;
            const uint next_buf = buf ^ 1u;
            if (next_slot < full_limit) {
                if (sg < 4u) {
                    const size_t tok = size_t(token_row[size_t(next_slot + int(sg) * BLOCKS)]);
                    k_sram[next_buf][sg][lane] = vf_load_kv_vec(key_base + tok * key_token_stride, kv_aligned16);
                } else if (sg < 8u) {
                    const uint t = sg - 4u;
                    const size_t tok = size_t(token_row[size_t(next_slot + int(t) * BLOCKS)]);
                    v_sram[next_buf][t][lane] = vf_load_kv_vec(value_base + tok * value_token_stride, kv_aligned16);
                }
            }
            for (int t = 0; t < TILE; ++t) {
                const uint4 kw = k_sram[buf][t][lane];
                const bfloat2 k01 = as_type<bfloat2>(kw.x);
                const bfloat2 k23 = as_type<bfloat2>(kw.y);
                const bfloat2 k45 = as_type<bfloat2>(kw.z);
                const bfloat2 k67 = as_type<bfloat2>(kw.w);
                float score = 0.f;
                {
                    #pragma clang fp reassociate(off)
                    score += q[0] * float(k01.x);
                    score += q[1] * float(k01.y);
                    score += q[2] * float(k23.x);
                    score += q[3] * float(k23.y);
                    score += q[4] * float(k45.x);
                    score += q[5] * float(k45.y);
                    score += q[6] * float(k67.x);
                    score += q[7] * float(k67.y);
                }
                score = simd_sum(score);
                const float next = max(max_score, score);
                const float keep = fast::exp(max_score - next);
                const float add = fast::exp(score - next);
                max_score = next;
                sum_exp_score = sum_exp_score * keep + add;
                const uint4 vw = v_sram[buf][t][lane];
                const bfloat2 v01 = as_type<bfloat2>(vw.x);
                const bfloat2 v23 = as_type<bfloat2>(vw.y);
                const bfloat2 v45 = as_type<bfloat2>(vw.z);
                const bfloat2 v67 = as_type<bfloat2>(vw.w);
                out[0] = out[0] * keep + add * float(v01.x);
                out[1] = out[1] * keep + add * float(v01.y);
                out[2] = out[2] * keep + add * float(v23.x);
                out[3] = out[3] * keep + add * float(v23.y);
                out[4] = out[4] * keep + add * float(v45.x);
                out[5] = out[5] * keep + add * float(v45.y);
                out[6] = out[6] * keep + add * float(v67.x);
                out[7] = out[7] * keep + add * float(v67.y);
            }
            slot = next_slot;
            buf = next_buf;
            if (slot < full_limit) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    for (; slot < count; slot += BLOCKS) {
        const size_t tok = size_t(token_row[size_t(slot)]);
        if (sg == 0u) {
            k_sram[buf][0][lane] = vf_load_kv_vec(key_base + tok * key_token_stride, kv_aligned16);
        } else if (sg == 1u) {
            v_sram[buf][0][lane] = vf_load_kv_vec(value_base + tok * value_token_stride, kv_aligned16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint4 kw = k_sram[buf][0][lane];
        const bfloat2 k01 = as_type<bfloat2>(kw.x);
        const bfloat2 k23 = as_type<bfloat2>(kw.y);
        const bfloat2 k45 = as_type<bfloat2>(kw.z);
        const bfloat2 k67 = as_type<bfloat2>(kw.w);
        float score = 0.f;
        {
            #pragma clang fp reassociate(off)
            score += q[0] * float(k01.x);
            score += q[1] * float(k01.y);
            score += q[2] * float(k23.x);
            score += q[3] * float(k23.y);
            score += q[4] * float(k45.x);
            score += q[5] * float(k45.y);
            score += q[6] * float(k67.x);
            score += q[7] * float(k67.y);
        }
        score = simd_sum(score);
        const float next = max(max_score, score);
        const float keep = fast::exp(max_score - next);
        const float add = fast::exp(score - next);
        max_score = next;
        sum_exp_score = sum_exp_score * keep + add;
        const uint4 vw = v_sram[buf][0][lane];
        const bfloat2 v01 = as_type<bfloat2>(vw.x);
        const bfloat2 v23 = as_type<bfloat2>(vw.y);
        const bfloat2 v45 = as_type<bfloat2>(vw.z);
        const bfloat2 v67 = as_type<bfloat2>(vw.w);
        out[0] = out[0] * keep + add * float(v01.x);
        out[1] = out[1] * keep + add * float(v01.y);
        out[2] = out[2] * keep + add * float(v23.x);
        out[3] = out[3] * keep + add * float(v23.y);
        out[4] = out[4] * keep + add * float(v45.x);
        out[5] = out[5] * keep + add * float(v45.y);
        out[6] = out[6] * keep + add * float(v67.x);
        out[7] = out[7] * keep + add * float(v67.y);
        if (slot + BLOCKS < count) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const size_t partial = (size_t(lane_id) * (2u * uint(GQA)) + size_t(head)) * uint(BLOCKS) + size_t(block);
    if (lane == 0u) {
        sums[partial] = sum_exp_score;
        maxs[partial] = max_score;
    }
    device T* dst = partials + partial * 256u + size_t(col);
    *reinterpret_cast<device packed_bfloat4*>(dst) =
        packed_bfloat4(T(out[0]), T(out[1]), T(out[2]), T(out[3]));
    *reinterpret_cast<device packed_bfloat4*>(dst + 4) =
        packed_bfloat4(T(out[4]), T(out[5]), T(out[6]), T(out[7]));
)metal";

// Vectorized second pass for batched two-pass QSA decode: 16B partial loads,
// bank-conflict-free 4-way transpose (3 barriers instead of 16), and packed 8B stores.
inline constexpr auto batch_two_pass_fast_reduce_source = R"metal(
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int elem_per_thread = D / BD;
    typedef float U;

    thread U o[elem_per_thread] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    threadgroup U outputs[4][BD][BN + 1];
    static_assert(sizeof(outputs) <= 32 * 1024, "reduce threadgroup memory exceeds 32 KiB");

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const size_t q_offset = size_t(threadgroup_position_in_grid.x);
    const device T* pp = partials + q_offset * uint(BLOCKS) * uint(D) + size_t(simd_gid) * uint(D)
        + size_t(simd_lid) * uint(elem_per_thread);
    const device float* sp = sums + q_offset * uint(BLOCKS);
    const device float* mp = maxs + q_offset * uint(BLOCKS);

    U sum_exp_score = 0.0f;
    U max_score = Limits<U>::finite_min;

    for (int b = 0; b < BLOCKS / BN; ++b) {
        max_score = max(max_score, mp[simd_lid + uint(BN * b)]);
    }
    max_score = simd_max(max_score);

    for (int b = 0; b < BLOCKS / BN; ++b) {
        const U factor = fast::exp(mp[simd_lid + uint(BN * b)] - max_score);
        sum_exp_score += factor * sp[simd_lid + uint(BN * b)];
    }
    sum_exp_score = simd_sum(sum_exp_score);

    const bool pp_aligned16 = (uintptr_t(pp) & 15ul) == 0ul;
    if (pp_aligned16) {
        for (int b = 0; b < BLOCKS / BN; ++b) {
            const U factor = fast::exp(mp[simd_gid] - max_score);
            const uint4 pw = *reinterpret_cast<const device uint4*>(pp);
            const bfloat2 p01 = as_type<bfloat2>(pw.x);
            const bfloat2 p23 = as_type<bfloat2>(pw.y);
            const bfloat2 p45 = as_type<bfloat2>(pw.z);
            const bfloat2 p67 = as_type<bfloat2>(pw.w);
            o[0] += factor * static_cast<U>(p01.x);
            o[1] += factor * static_cast<U>(p01.y);
            o[2] += factor * static_cast<U>(p23.x);
            o[3] += factor * static_cast<U>(p23.y);
            o[4] += factor * static_cast<U>(p45.x);
            o[5] += factor * static_cast<U>(p45.y);
            o[6] += factor * static_cast<U>(p67.x);
            o[7] += factor * static_cast<U>(p67.y);
            mp += BN;
            sp += BN;
            pp += BN * D;
        }
    } else {
        for (int b = 0; b < BLOCKS / BN; ++b) {
            const U factor = fast::exp(mp[simd_gid] - max_score);
            const packed_bfloat4 p0 = *reinterpret_cast<const device packed_bfloat4*>(pp);
            const packed_bfloat4 p1 = *reinterpret_cast<const device packed_bfloat4*>(pp + 4);
            o[0] += factor * static_cast<U>(p0[0]);
            o[1] += factor * static_cast<U>(p0[1]);
            o[2] += factor * static_cast<U>(p0[2]);
            o[3] += factor * static_cast<U>(p0[3]);
            o[4] += factor * static_cast<U>(p1[0]);
            o[5] += factor * static_cast<U>(p1[1]);
            o[6] += factor * static_cast<U>(p1[2]);
            o[7] += factor * static_cast<U>(p1[3]);
            mp += BN;
            sp += BN;
            pp += BN * D;
        }
    }

    for (int base = 0; base < elem_per_thread; base += 4) {
        for (int k = 0; k < 4; ++k) {
            outputs[k][simd_lid][simd_gid] = o[base + k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < 4; ++k) {
            const U merged = simd_sum(outputs[k][simd_gid][simd_lid]);
            o[base + k] = sum_exp_score == 0.0f ? merged : (merged / sum_exp_score);
        }
        if (base + 4 < elem_per_thread) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (simd_lid == 0u) {
        device T* dst = out + q_offset * uint(D) + size_t(simd_gid) * uint(elem_per_thread);
        *reinterpret_cast<device packed_bfloat4*>(dst) =
            packed_bfloat4(static_cast<T>(o[0]), static_cast<T>(o[1]),
                           static_cast<T>(o[2]), static_cast<T>(o[3]));
        *reinterpret_cast<device packed_bfloat4*>(dst + 4) =
            packed_bfloat4(static_cast<T>(o[4]), static_cast<T>(o[5]),
                           static_cast<T>(o[6]), static_cast<T>(o[7]));
    }
)metal";

inline array launch_two_pass(std::span<const array> q, std::span<const array> k,
                             std::span<const array> v, std::span<const array> indices,
                             int rpl = 1, const array* packed = nullptr,
                             const array* q_packed = nullptr) {
    namespace qid = qsa_indexed_decode;
    const int lanes = static_cast<int>(q.size());
    const int heads = q[0].shape(1);
    const int gqa = heads / qid::kv_heads;
    const mx::Shape q_shape{lanes, heads, qid::head_dim};
    auto inputs = pack_attention_inputs(q, k, v, indices, rpl, packed, q_packed);
    const mx::Shape sums_shape{lanes * heads, qid::blocks};
    if (two_pass_fast_enabled() && gqa >= 8) {
        static const auto first = vf::metal_kernel(
            "vf_flash_batch_qsa_indexed_1_shared",
            {"queries_all", "indices_all", "counts", "keys0", "keys1", "keys2", "keys3",
             "values0", "values1", "values2", "values3", "rpl"},
            {"partials", "sums", "maxs"}, batch_two_pass_shared_partials_source,
            batch_two_pass_shared_partials_header, false);
        static const auto second = vf::metal_kernel(
            "vf_flash_batch_qsa_indexed_2_fast", {"partials", "sums", "maxs"}, {"out"},
            batch_two_pass_fast_reduce_source, "", true);
        const auto partial = first(
            inputs, {{lanes * heads, qid::blocks, qid::head_dim}, sums_shape, sums_shape},
            {q[0].dtype(), mx::float32, mx::float32}, {32 * qid::kv_heads, gqa, qid::blocks * lanes},
            {32, gqa, 1}, {{"BLOCKS", qid::blocks}, {"T", q[0].dtype()}, {"GQA", gqa}, {"SLOTS", token_slots}},
            std::nullopt, false, {});
        auto out = second(partial, {{1, lanes * heads, qid::head_dim}}, {q[0].dtype()},
                          {1024 * lanes * heads, 1, 1}, {1024, 1, 1},
                          {{"BLOCKS", qid::blocks}, {"D", qid::head_dim}, {"T", q[0].dtype()}},
                          std::nullopt, false, {})[0];
        return mx::reshape(out, q_shape);
    }
    static const auto first = vf::metal_kernel(
        "vf_flash_batch_qsa_indexed_1",
        {"queries_all", "indices_all", "counts", "keys0", "keys1", "keys2", "keys3",
         "values0", "values1", "values2", "values3", "rpl"},
        {"partials", "sums", "maxs"}, partials_source(), "", false);
    static const auto second = vf::metal_kernel(
        "vf_flash_batch_qsa_indexed_2", {"partials", "sums", "maxs"}, {"out"},
        omlx_qsa::indexed_decode_reduce, "", true);
    const auto partial = first(
        inputs, {{lanes * heads, qid::blocks, qid::head_dim}, sums_shape, sums_shape},
        {q[0].dtype(), mx::float32, mx::float32}, {32 * qid::kv_heads, gqa, qid::blocks * lanes},
        {32, gqa, 1}, {{"BLOCKS", qid::blocks}, {"T", q[0].dtype()}, {"GQA", gqa}, {"SLOTS", token_slots}},
        std::nullopt, false, {});
    auto out = second(partial, {{1, lanes * heads, qid::head_dim}}, {q[0].dtype()},
                      {1024 * lanes * heads, 1, 1}, {1024, 1, 1},
                      {{"BLOCKS", qid::blocks}, {"D", qid::head_dim}, {"T", q[0].dtype()}},
                      std::nullopt, false, {})[0];
    return mx::reshape(out, q_shape);
}

// Indexed decode attention of W lanes without the device plan check (the caller checks it):
// q [1, heads, 256], k/v [2, keys, 256] (strided), indices [1, 2048..2051] int32 per lane.
// Returns [W, heads, 256].
inline array launch(std::span<const array> q, std::span<const array> k, std::span<const array> v,
                    std::span<const array> indices, int rpl = 1, const array* packed = nullptr,
                    const array* q_packed = nullptr) {
    namespace qid = qsa_indexed_decode;
    if (qid::stock_single_pass()) {
        return launch_single_pass(q, k, v, indices, rpl, packed, q_packed);
    }
    return launch_two_pass(q, k, v, indices, rpl, packed, q_packed);
}

// Verify four ragged queries over two distinct caches before enabling the batch route.
inline bool launches(int heads) {
    namespace qid = qsa_indexed_decode;
    if (!qid::matches_stock_plan() || !qid::supported_query_heads(heads)) {
        return false;
    }
    const auto probe = [](int h) {
        bool exact = false;
        const bool runnable = vf::launches("batched indexed QSA decode", [&] {
            constexpr int rpl = 2;
            constexpr int keys = 2 * token_slots;
            std::vector<array> q, k, v, ids, expected;
            for (int lane = 0; lane < 2; ++lane) {
                k.push_back(qid::probe_input({qid::kv_heads, keys, qid::head_dim}, 7 + lane));
                v.push_back(qid::probe_input({qid::kv_heads, keys, qid::head_dim}, 9 + lane));
                for (int r = 0; r < rpl; ++r) {
                    const int row = lane * rpl + r;
                    const int count = token_slots - 3 + row;
                    q.push_back(qid::probe_input({1, h, qid::head_dim}, 11 + row));
                    ids.push_back(mx::reshape(mx::arange(r, r + 2 * count, 2, mx::int32), {1, count}));
                    expected.push_back(qid::stock_attention(q.back(), k.back(), v.back(), ids.back()));
                }
            }
            exact = qid::same_bits(launch(q, k, v, ids, rpl), mx::concatenate(expected, 0));
        });
        return runnable && exact;
    };
    if (heads == 24) {
        static const bool ok = probe(24);
        return ok;
    }
    static const bool ok = probe(16);
    return ok;
}

inline thread_local uint64_t gate_calls = 0;

// Set VESPERFORGE_FLASH_BATCH_QSA_GATE=0 to select the stock per-lane sigmoid gate path.
inline bool gate_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const auto* value = std::getenv("VESPERFORGE_FLASH_BATCH_QSA_GATE");
    return !value || std::string_view(value) != "0";
}

// Contiguous [lanes, heads, 256] output of batched indexed attention, or nullopt when ineligible.
inline std::optional<array> attention_contiguous(std::span<const array> q, std::span<const array> k,
                                                 std::span<const array> v,
                                                 std::span<const array> indices, int rpl = 1,
                                                 const array* packed = nullptr,
                                                 const array* q_packed = nullptr) {
    const int lanes = static_cast<int>(q.size());
    const int kv_lanes = static_cast<int>(k.size());
    if (!enabled() || rpl < 1 || kv_lanes < 1 || kv_lanes > max_lanes || lanes != kv_lanes * rpl ||
        (kv_lanes == 1 && rpl != 4 && rpl != 6 && rpl != 8) ||
        static_cast<int>(v.size()) != kv_lanes || static_cast<int>(indices.size()) != lanes ||
        !(qsa_indexed_decode::enabled() || qsa_indexed_decode::batch_enabled()) ||
        !qsa_indexed_decode::matches_stock_plan()) {
        return std::nullopt;
    }
    for (int r = 0; r < lanes; ++r) {
        if (!qsa_indexed_decode::supports(q[r], k[r / rpl], v[r / rpl], indices[r]) ||
            q[r].shape(1) != q[0].shape(1)) {
            return std::nullopt;
        }
    }
    if (!launches(q[0].shape(1))) {
        return std::nullopt;
    }
    auto all = launch(q, k, v, indices, rpl, packed, q_packed);
    ++attention_calls[kv_lanes];
    return all;
}

// Fuse sigmoid(gate) * attended across all batched rows into [rows, q_heads * 256].
inline std::optional<array> gate_output(const array& attended, const array& q_proj, int q_heads,
                                        mx::StreamOrDevice stream = {}) {
    namespace qid = qsa_indexed_decode;
    if (!gate_enabled() || !qid::supported_query_heads(q_heads) ||
        attended.ndim() != 3 || q_proj.ndim() != 2 ||
        attended.dtype() != mx::bfloat16 || q_proj.dtype() != mx::bfloat16 ||
        attended.shape(0) <= 0 || attended.shape(1) != q_heads ||
        attended.shape(2) != qid::head_dim ||
        q_proj.shape(0) != attended.shape(0) ||
        q_proj.shape(1) != q_heads * 2 * qid::head_dim) {
        return std::nullopt;
    }
    const int rows = attended.shape(0);
    if (static_cast<uint64_t>(rows) >
        static_cast<uint64_t>(std::numeric_limits<int>::max()) /
            static_cast<uint64_t>(q_heads * 2 * qid::head_dim)) {
        return std::nullopt;
    }
    static const auto kernel = vf::metal_kernel(
        "vf_flash_batch_qsa_gate", {"attn", "q_proj", "rows"}, {"out"},
        R"metal(
        constexpr uint HD = 256u;
        const uint d4 = thread_position_in_grid.x;
        const uint h = thread_position_in_grid.y;
        const uint r = threadgroup_position_in_grid.z;
        const uint d = d4 * 4u;
        if (d >= HD || h >= uint(QH) || r >= uint(rows[0])) return;
        const size_t att_off = (size_t(r) * uint(QH) + h) * HD + d;
        const size_t qg_off = (size_t(r) * uint(QH) + h) * (2u * HD) + HD + d;
        const auto a = *(const device packed_bfloat4*)(attn + att_off);
        const auto g = *(const device packed_bfloat4*)(q_proj + qg_off);
        packed_bfloat4 result;
        for (uint i = 0u; i < 4u; ++i) {
            const T gi = g[i];
            const auto sy = 1 / (1 + metal::precise::exp(metal::abs(gi)));
            const T s = static_cast<T>((gi < T(0)) ? sy : 1 - sy);
            result[i] = static_cast<T>(a[i] * s);
        }
        *(device packed_bfloat4*)(out + att_off) = result;
        )metal", "", true);
    auto out = kernel({attended, q_proj, device_int(rows)},
                      {{rows, q_heads * qid::head_dim}}, {attended.dtype()},
                      {qid::head_dim / 4, q_heads, rows}, {qid::head_dim / 4, 1, 1},
                      {{"T", attended.dtype()}, {"QH", q_heads}},
                      std::nullopt, false, stream)[0];
    ++gate_calls;
    return out;
}

// Per-lane outputs [1, heads, 256] of the batched indexed attention, or nullopt where the
// one-lane kernel would not run (then each lane takes `qsa_singleton`'s gathered control).
// With `rpl` 2, q and indices hold both rows of each verify pair (2W rows) and k/v the W
// lanes' caches. A single cache can also serve 4, 6 or 8 consecutive queries. The
// index count of each row bounds that query's reads from the shared cache.
inline std::optional<std::vector<array>> attention(std::span<const array> q, std::span<const array> k,
                                                   std::span<const array> v,
                                                   std::span<const array> indices, int rpl = 1,
                                                   const array* packed = nullptr) {
    auto all = attention_contiguous(q, k, v, indices, rpl, packed);
    if (!all) {
        return std::nullopt;
    }
    const int lanes = static_cast<int>(q.size());
    std::vector<array> out;
    out.reserve(lanes);
    for (int r = 0; r < lanes; ++r) {
        out.push_back(mx::slice(*all, {r, 0, 0}, {r + 1, all->shape(1), all->shape(2)}));
    }
    return out;
}

// Prewarm selector and shared-cache attention kernels before long-context decode. The row
// count per lane is a launch argument of every kernel here, so one pipeline per register
// budget serves decode lanes and verify pairs, and one attention pipeline serves all lanes.
inline void prewarm(bool mtp, int heads = qsa_indexed_decode::query_heads) {
    if (!enabled() || !qsa_singleton::selector_enabled()) {
        return;
    }
    for (const int per : {1, 2, 4, 8, 16, 32, 64, 128, 256, 512}) {
        (void)qualified_keep(per, 1);
        if (mtp && qsa_singleton::pair_enabled()) {
            (void)qualified_keep(per, 2);
        }
    }
    if (qsa_block_keys::enabled() && qsa_block_keys::qualified()) {
        for (const int per : {1, 2, 4, 8, 16, 32}) {
            (void)qualified_keep(per, 1, true);
        }
        (void)qualified_block_keys_tile_select(1);
        qsa_block_keys::prewarm();
    }
    namespace qid = qsa_indexed_decode;
    if ((qid::enabled() || qid::batch_enabled()) && qid::matches_stock_plan() && qid::supported_query_heads(heads)) {
        (void)launches(heads);
        if (gate_enabled()) {
            const struct RestoreGateCalls {
                uint64_t saved;
                ~RestoreGateCalls() { gate_calls = saved; }
            } restore{gate_calls};
            constexpr int rows = 4;
            auto attention = mx::zeros({rows, heads, qid::head_dim}, mx::bfloat16);
            auto projection = mx::zeros({rows, heads * 2 * qid::head_dim}, mx::bfloat16);
            if (auto out = gate_output(attention, projection, heads)) {
                mx::eval(*out);
                mx::synchronize();
            }
        }
    }
}

} // namespace vf::flash_batch_qsa
