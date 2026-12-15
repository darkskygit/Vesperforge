#pragma once

#include "stream_sync.hpp"
#include "device_verdicts.hpp"
#include "metal_kernel.hpp"
#include "qsa_block_keys.hpp"
#include "qsa_paged.hpp"
#include "text_weights.hpp"
#include "vendor/omlx_qsa/nax_source.hpp"
#include "vendor/omlx_qsa/simdgroup_source.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <string_view>
#include <sys/sysctl.h>
#include <tuple>
#include <vector>

namespace vf::qsa_native {

struct Counts {
    uint64_t dense_rows = 0;
    uint64_t portable_sparse_rows = 0;
    uint64_t nax_sparse_rows = 0;
    uint64_t metal_sparse_rows = 0;
    uint64_t native_peak_score_bytes = 0;
    uint64_t native_score_flushes = 0;
    uint64_t sheet_select_rows = 0;
    uint64_t paged_dispatches = 0;
};

inline thread_local Counts counts;
constexpr int max_score_entries = 128 * 1024 * 1024;
constexpr int large_host_max_score_entries = 1024 * 1024 * 1024;
constexpr uint64_t large_score_host_bytes = uint64_t{128} << 30;
constexpr int narrow_prefill_rows = 256;

inline int default_max_score_entries() {
    static const int entries = [] {
        uint64_t mem_bytes = 0;
        size_t len = sizeof(mem_bytes);
        if (sysctlbyname("hw.memsize", &mem_bytes, &len, nullptr, 0) == 0 &&
            len == sizeof(mem_bytes) && mem_bytes >= large_score_host_bytes) {
            return large_host_max_score_entries;
        }
        return max_score_entries;
    }();
    return entries;
}

inline int effective_max_score_entries() {
    const auto* setting = std::getenv("VESPERFORGE_QSA_MAX_SCORE_ENTRIES");
    const int fallback = default_max_score_entries();
    if (!setting || !*setting) {
        return fallback;
    }
    const std::string_view sv(setting);
    int64_t value = 0;
    const char* end = sv.data() + sv.size();
    const auto [ptr, ec] = std::from_chars(sv.data(), end, value);
    if (ec != std::errc{} || value <= 0) {
        return fallback;
    }
    int64_t mult = 1;
    if (ptr != end) {
        if (ptr + 1 != end) {
            return fallback;
        }
        if (*ptr == 'k' || *ptr == 'K') {
            mult = 1024;
        } else if (*ptr == 'm' || *ptr == 'M') {
            mult = 1024 * 1024;
        } else {
            return fallback;
        }
    }
    if (value > std::numeric_limits<int>::max() / mult) {
        return fallback;
    }
    return static_cast<int>(std::max<int64_t>(32, value * mult));
}

inline int score_tile_rows(int blocks) {
    return std::max(32, effective_max_score_entries() / blocks);
}

enum class Mode { automatic, portable, native };
enum class Route { portable, nax, metal };

inline Mode mode(const char* setting) {
    if (!setting) {
        return Mode::automatic;
    }
    return std::string_view(setting) == "1" ? Mode::native : Mode::portable;
}

inline bool supported_dtype(mx::Dtype dtype) {
    return dtype == mx::bfloat16 || dtype == mx::float16;
}

inline Route candidate_route(Mode requested, bool has_nax, const Array& q, const Array& k,
                             const Array& v, const Array& index_q, const Array& index_k) {
    const auto dtype = q.dtype();
    const auto index_dtype = index_q.dtype();
    if (requested == Mode::portable || q.shape(0) < 2 ||
        !supported_dtype(dtype) || dtype != k.dtype() || dtype != v.dtype() ||
        !supported_dtype(index_dtype) || index_dtype != index_k.dtype()) {
        return Route::portable;
    }
    if (has_nax && dtype == mx::bfloat16 &&
        (requested == Mode::native || index_dtype == mx::bfloat16)) {
        return Route::nax;
    }
    return Route::metal;
}

// Query heads per QSA layer: 24 (Flash-Next 80B, GQA 12) or 16 (Qwen4-35B-A3B, GQA 8).
// Both share two K/V heads. The NAX kernel keeps one 16-row fragment per K/V head.
inline constexpr bool supported_heads(int heads) { return heads == 24 || heads == 16; }

inline Array metal_attention(const Array& q, const Array& k, const Array& v,
                             const Array& indices, int past, mx::StreamOrDevice stream = {}, int paged = 0) {
    constexpr float scale = 1.0f / 16.0f;
    static const auto kernel = vf::metal_kernel(
        "vf_qsa_sparse_gqa_simdgroup", {"q", "k", "v", "sel", "params", "scale"}, {"out"},
        omlx_qsa::simdgroup_source, omlx_qsa::simdgroup_header, false);
    auto aligned = [&](const Array& a) {
        if (a.strides(3) == 1 && a.offset() % 16 == 0 && a.strides(1) % 8 == 0 && a.strides(2) % 8 == 0) {
            return a;
        }
        return mx::contiguous(a, false, stream);
    };
    const int heads = q.shape(1);
    const int rows = q.shape(2);
    const int kv_heads = k.shape(1);
    const int gqa = heads / kv_heads;
    const int head_tiles = (gqa + 7) / 8;
    return kernel({aligned(q), aligned(k), aligned(v), indices, Array({past, k.shape(2)}), Array({scale})},
                  {{1, rows, heads, 256}}, {q.dtype()}, {rows * 128, kv_heads, head_tiles}, {128, 1, 1},
                  {{"T", q.dtype()}, {"GQA", gqa}, {"HEADS", heads}, {"TOPK", 512}, {"PAGED", paged}},
                  std::nullopt, false, stream)[0];
}

inline bool probe_metal_attention(mx::Device device, mx::Dtype dtype, int heads) {
    try {
        const auto stream = vf::new_stream(device);
        constexpr int rows = 2;
        constexpr int kv_len = 40;
        constexpr int past = 38;
        const int gqa = heads / 2;
        auto q = mx::astype(
            mx::random::normal({1, heads, rows, 256}, mx::float32, 0.0f, 0.5f, mx::random::key(811), stream),
            dtype, stream);
        auto k = mx::astype(
            mx::random::normal({1, 2, kv_len, 256}, mx::float32, 0.0f, 0.5f, mx::random::key(812), stream),
            dtype, stream);
        auto v = mx::astype(
            mx::random::normal({1, 2, kv_len, 256}, mx::float32, 0.0f, 0.5f, mx::random::key(813), stream),
            dtype, stream);
        std::vector<int32_t> idx(rows * 512, 0);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < 10; ++b) {
                idx[r * 512 + b] = b;
            }
        }
        auto indices = Array(idx.data(), {rows, 512}, mx::int32);
        auto got = metal_attention(q, k, v, indices, past, stream);

        // Two-step FP32 reference covering 9 complete blocks (36 tokens) plus 3 or 4 tail tokens.
        auto qf = mx::astype(mx::transpose(mx::squeeze(q, 0, stream), {1, 0, 2}, stream), mx::float32, stream);
        auto kf = mx::astype(mx::squeeze(k, 0, stream), mx::float32, stream);
        auto vf_arr = mx::astype(mx::squeeze(v, 0, stream), mx::float32, stream);
        std::vector<Array> refs;
        for (int r = 0; r < rows; ++r) {
            const int visible = past + r + 1;
            auto qr = mx::reshape(mx::slice(qf, {r, 0, 0}, {r + 1, heads, 256}, stream), {2, gqa, 256}, stream);
            auto kr = mx::slice(kf, {0, 0, 0}, {2, visible, 256}, stream);
            auto vr = mx::slice(vf_arr, {0, 0, 0}, {2, visible, 256}, stream);
            auto scores = mx::multiply(mx::matmul(qr, mx::transpose(kr, {0, 2, 1}, stream), stream),
                                       Array(1.0f / 16.0f), stream);
            auto probs = mx::softmax(scores, -1, false, stream);
            refs.push_back(mx::reshape(mx::matmul(probs, vr, stream), {1, heads, 256}, stream));
        }
        auto expected = mx::astype(mx::expand_dims(mx::concatenate(refs, 0, stream), 0, stream), dtype, stream);
        auto diff = mx::max(mx::abs(mx::subtract(mx::astype(got, mx::float32, stream),
                                                 mx::astype(expected, mx::float32, stream), stream), stream),
                            false, stream);
        mx::eval(diff);
        const float max_abs = diff.item<float>();
        if (!(max_abs <= 0.004f)) {
            std::fprintf(stderr,
                         "vesperforge: QSA simdgroup sparse attention probe exceeded tolerance (max_abs=%g), using portable path\n",
                         max_abs);
            return false;
        }
        return true;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: QSA simdgroup sparse attention probe failed, using portable path: %s\n",
                     error.what());
        return false;
    }
}

inline Array nax_attention(const Array& q, const Array& k, const Array& v,
                           const Array& indices, int past, mx::StreamOrDevice stream = {}, int paged = 0) {
    constexpr float scale = 1.0f / 16.0f;
    static const auto kernel = vf::metal_kernel(
        "omlx_qwen4_qsa_nax_query_attention", {"q", "k", "v", "sel", "params", "scale"},
        {"out"}, omlx_qsa::nax_source, omlx_qsa::nax_header, false);
    const int heads = q.shape(1);
    const int rows = q.shape(2);
    return kernel({q, k, v, indices, Array({past, k.shape(2)}), Array({scale})},
                  {{1, rows, heads, 256}}, {q.dtype()}, {rows * 64, k.shape(1), 1}, {64, 1, 1},
                  {{"GQA", heads / k.shape(1)}, {"TOPK", 512}, {"PAGED", paged}, {"PT", mx::float16}, {"PV_TERMS", 2}},
                  std::nullopt, false, stream)[0];
}

inline bool probe_nax_attention(mx::Device device, int heads = 24) {
    try {
        // Compile and launch one synthetic query before building the request graph.
        // A separate stream keeps probe errors out of the request command encoder.
        const auto stream = vf::new_stream(device);
        auto q = mx::zeros({1, heads, 1, 256}, mx::bfloat16, stream);
        auto kv = mx::zeros({1, 2, 4, 256}, mx::bfloat16, stream);
        auto indices = mx::zeros({1, 512}, mx::int32, stream);
        auto out = nax_attention(q, kv, kv, indices, 3, stream);
        mx::eval(out);
        return true;
    } catch (const std::runtime_error&) {
        return false;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

inline bool native_available(mx::Device device, Route candidate, mx::Dtype index_dtype,
                             mx::Dtype attention_dtype, int heads = 24) {
    using Key = std::tuple<mx::Device, Route, bool, bool, int>;
    static std::mutex mutex;
    static std::map<Key, bool> available;
    const Key key{device, candidate, index_dtype == mx::bfloat16, attention_dtype == mx::bfloat16,
                  heads};
    std::lock_guard lock(mutex);
    auto [entry, inserted] = available.try_emplace(key, false);
    if (inserted) {
        const bool use_nax = candidate == Route::nax;
        entry->second = use_nax ? probe_nax_attention(device, heads)
                               : probe_metal_attention(device, attention_dtype, heads);
    }
    return entry->second;
}

inline Route route(const Array& q, const Array& k, const Array& v,
                   const Array& index_q, const Array& index_k) {
    if (q.shape(0) < 2) {
        return Route::portable;
    }
    const auto requested = mode(std::getenv("VESPERFORGE_QSA_NATIVE"));
    const auto device = mx::default_device();
    if (requested == Mode::portable || device != mx::Device::gpu) {
        return Route::portable;
    }
    const int heads = q.ndim() == 3 ? q.shape(1) : 0;
    if (!supported_heads(heads) || k.ndim() != 3 || k.shape(0) != 2 ||
        v.ndim() != 3 || v.shape(0) != 2) {
        return Route::portable;
    }
    const auto candidate = candidate_route(requested, mx::metal::is_nax_available(),
                                           q, k, v, index_q, index_k);
    if (candidate == Route::portable ||
        !native_available(device, candidate, index_q.dtype(), q.dtype(), heads)) {
        return Route::portable;
    }
    return candidate;
}

inline Array scores(const Array& queries, const Array& keys, int offset, mx::StreamOrDevice stream = {}) {
    return qsa_block_keys::prefill_scores(queries, mx::reshape(keys, {keys.shape(2), 128}, stream), offset, stream);
}

inline Array portable_picks(const Array& scores, mx::StreamOrDevice stream = {}) {
    const int rows = scores.shape(1);
    const int blocks = scores.shape(2);
    auto order = mx::argpartition(scores, -512, -1, stream);
    return mx::sort(mx::astype(mx::slice(order, {0, 0, blocks - 512}, {1, rows, blocks}, stream),
                               mx::int32, stream), -1, stream);
}

// Qualify each selector width on a private stream against MLX's portable top-k.
// The prefix changes within the probe, including on rows with many cutoff ties.
inline bool sheet_select_qualified(int per) {
    if (per > 512) {
        return false;
    }
    using Key = std::tuple<mx::Device, int>;
    static DeviceVerdicts<Key, bool> qualified;
    return qualified.get({mx::default_device(), per}, [&]() -> bool {
        bool verdict = false;
        try {
            constexpr int rows = 8;
            const int blocks = std::max(600, (per / 2) * qsa_block_keys::threads + 17);
            const int offset = 4 * blocks - rows - 4;
            const auto stream = qsa_block_keys::probe_stream();
            auto columns = mx::arange(blocks, mx::int32, stream);
            auto row_ids = mx::reshape(mx::arange(rows, mx::int32, stream), {rows, 1}, stream);
            auto complete = mx::floor_divide(mx::add(row_ids, Array(offset + 1), stream), Array(4), stream);
            auto visible = mx::less(columns, complete, stream);
            auto few = mx::astype(mx::remainder(mx::add(mx::multiply(columns, Array(7919), stream),
                                                       mx::multiply(row_ids, Array(31), stream), stream),
                                               Array(13), stream), mx::float32, stream);
            auto zeros = mx::zeros({rows, blocks}, mx::float32, stream);
            auto random = mx::random::normal({rows, blocks}, mx::float32, 0.0f, 1.0f,
                                             mx::random::key(blocks), stream);
            std::vector<Array> checks;
            for (const auto& sheet : {few, zeros, random}) {
                auto masked = mx::where(visible, sheet, Array(-std::numeric_limits<float>::infinity()), stream);
                auto scores = mx::reshape(masked, {1, rows, blocks}, stream);
                auto expected = mx::reshape(portable_picks(scores, stream), {rows, 512}, stream);
                auto got = qsa_block_keys::prefill_select(scores, offset, 0, stream);
                checks.push_back(mx::array_equal(expected, got, false, stream));
            }
            mx::eval(checks);
            verdict = std::all_of(checks.begin(), checks.end(), [](const Array& ok) { return ok.item<bool>(); });
        } catch (const std::exception&) {
            verdict = false;
        }
        return verdict;
    });
}

// Compare FP32 score sheets bit for bit so qualification rejects 1-ULP dot drift
// even when the top-512 selected block IDs still match.
inline bool prefill_scores_bitwise_equal(const Array& got, const Array& ref,
                                         mx::StreamOrDevice stream = {}) {
    if (got.dtype() != mx::float32 || ref.dtype() != mx::float32 || got.shape() != ref.shape()) {
        return false;
    }
    auto same = mx::array_equal(mx::view(got, mx::uint32, stream),
                                mx::view(ref, mx::uint32, stream), false, stream);
    mx::eval(same);
    return same.item<bool>();
}

inline Array stock_prefill_scores(const Array& queries, const Array& bank, int offset,
                                  mx::StreamOrDevice stream = {}) {
    const int rows = queries.shape(2);
    const int blocks = bank.shape(0);
    auto head_scores = mx::matmul(
        mx::astype(mx::squeeze(queries, 0, stream), mx::float32, stream),
        mx::transpose(mx::astype(bank, mx::float32, stream), stream), stream);
    auto summed = mx::divide(
        mx::sum(mx::maximum(head_scores, Array(0.0f), stream), 0, false, stream),
        qsa_block_keys::divisor(), stream);
    auto complete = mx::floor_divide(
        mx::add(mx::reshape(mx::arange(rows, mx::int32, stream), {rows, 1}, stream),
                Array(offset + 1), stream),
        Array(4), stream);
    auto visible = mx::less(mx::arange(blocks, mx::int32, stream), complete, stream);
    const float masked = std::bit_cast<float>(0xFF7FFFFFu);
    return mx::reshape(mx::where(visible, summed, Array(masked), stream), {1, rows, blocks}, stream);
}

// Qualify the register path and the tiled merge on the current GPU against
// MLX FP32 matmul scores and portable top-k selection.
inline bool tiled_prefill_qualified(mx::Dtype dtype) {
    using namespace qsa_block_keys;
    using Key = std::tuple<mx::Device, bool, Variant>;
    static DeviceVerdicts<Key, bool> qualified;
    const auto variant = current_variant();
    return qualified.get({mx::default_device(), dtype == mx::bfloat16, variant}, [&]() -> bool {
        bool verdict = false;
        try {
            constexpr int rows = 16;
            constexpr int blocks = prefill_register_tile + 16;
            constexpr int offset = 4 * blocks - rows - 3;
            const auto stream = probe_stream();
            const auto query = mx::astype(mx::random::normal({1, 4, rows, 128}, mx::float32, 0.0f, 1.0f,
                                                             mx::random::key(951), stream), dtype, stream);
            const auto bank = mx::astype(mx::random::normal({blocks, 128}, mx::float32, 0.0f, 1.0f,
                                                            mx::random::key(952), stream), dtype, stream);
            auto ref = stock_prefill_scores(query, bank, offset, stream);
            auto scores = prefill_scores_tile(query, bank, offset, 0, blocks, stream);
            auto tile_scores = prefill_scores_tile(query, bank, offset, 64, blocks - 64, stream);
            auto tile_ref = mx::slice(ref, {0, 0, 64}, {1, rows, blocks}, stream);
            auto got = prefill_tiled_picks(query, bank, offset, stream);
            auto want = mx::reshape(portable_picks(ref, stream), {rows, prefill_topk}, stream);
            auto long_ok = mx::array_equal(got, want, false, stream);
            const auto zeros = mx::zeros({1, 4, rows, 128}, dtype, stream);
            auto short_bank = mx::slice(bank, {0, 0}, {prefill_register_tile, 128}, stream);
            auto short_got = prefill_tiled_picks(zeros, short_bank, offset, stream);
            auto short_want = mx::broadcast_to(mx::arange(prefill_register_tile - prefill_topk,
                prefill_register_tile, mx::int32, stream), {rows, prefill_topk}, stream);
            auto short_ok = mx::array_equal(short_got, short_want, false, stream);
            mx::eval(long_ok, short_ok);
            verdict = prefill_scores_bitwise_equal(scores, ref, stream) &&
                      prefill_scores_bitwise_equal(tile_scores, tile_ref, stream) &&
                      long_ok.item<bool>() && short_ok.item<bool>();
            if (!verdict) {
                std::fprintf(stderr,
                             "vesperforge: QSA prefill scoring probe did not match stock (%s, %s), using stock path\n",
                             variant == Variant::nax ? "nax" : "simdgroup",
                             dtype == mx::bfloat16 ? "bf16" : "fp16");
            }
        } catch (const std::exception& error) {
            std::fprintf(stderr,
                         "vesperforge: QSA prefill scoring probe failed (%s, %s), using stock path: %s\n",
                         variant == Variant::nax ? "nax" : "simdgroup",
                         dtype == mx::bfloat16 ? "bf16" : "fp16", error.what());
            verdict = false;
        }
        return verdict;
    });
}

inline bool sheet_select_enabled() {
    static const bool sheet_select_enabled = [] {
        const auto* value = std::getenv("VESPERFORGE_QSA_PREFILL_SELECT");
        return !value || std::string_view(value) != "0";
    }();
    return sheet_select_enabled;
}

inline Array picks(const Array& block_scores, int offset = -1) {
    const int rows = block_scores.shape(1);
    const int per = qsa_block_keys::blocks_per_thread(block_scores.shape(2));
    if (offset >= 0 && (offset + 1) / 4 >= 512 && sheet_select_enabled() &&
        mx::default_device() == mx::Device::gpu && sheet_select_qualified(per)) {
        counts.sheet_select_rows += rows;
        return mx::reshape(qsa_block_keys::prefill_select(block_scores, offset, 0), {1, rows, 512});
    }
    return portable_picks(block_scores);
}

inline Array indexed_attention(const Array& q, const Array& k, const Array& v,
                               const Array& selected, int past, Route selected_route,
                               qsa_paged::Pool* pool = nullptr, std::span<qsa_paged::Pool::Append> appends = {}) {
    constexpr int topk = 512;
    const int rows = q.shape(2);
    auto indices = mx::contiguous(mx::reshape(
        selected.dtype() == mx::int32 ? selected : mx::astype(selected, mx::int32), {rows, topk}));
    const auto launch = [&](const Array& query, const Array& keys, const Array& values,
                            const Array& picks, int offset) {
        if (selected_route == Route::nax) {
            counts.nax_sparse_rows += query.shape(2);
            return nax_attention(query, keys, values, picks, offset, {}, pool != nullptr);
        }
        counts.metal_sparse_rows += query.shape(2);
        return metal_attention(query, keys, values, picks, offset, {}, pool != nullptr);
    };
    if (!pool) return launch(q, k, v, indices, past);

    constexpr int batch_rows = 64;
    constexpr int columns = topk + 1;
    qsa_paged::Pool::evaluate({indices}, appends);
    const auto* logical = indices.data<int32_t>();
    std::vector<Array> outputs;
    for (int first = 0; first < rows;) {
        int count = std::min(batch_rows, rows - first);
        std::vector<int32_t> picks(size_t(count) * columns, -1);
        for (int r = 0; r < count; ++r) {
            const int end = past + first + r + 1;
            const int complete = end / 4;
            auto* row = picks.data() + size_t(r) * columns;
            for (int i = 0; i < std::min(topk, complete); ++i) {
                const int block = logical[size_t(first + r) * topk + i];
                if (block < 0 || block >= complete) throw std::out_of_range("invalid QSA selected block");
                row[i] = block;
            }
            if (end % 4) row[topk] = complete;
        }

        std::vector<int> pages;
        pages.reserve(picks.size());
        while (true) {
            pages.clear();
            for (size_t i = 0; i < size_t(count) * columns; ++i) {
                if (picks[i] >= 0) pages.push_back(picks[i] * 4 / qsa_paged::page_rows);
            }
            std::sort(pages.begin(), pages.end());
            pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
            if (count == 1 || pool->fits(pages)) break;
            count /= 2;
        }

        pool->fault_pages(std::move(pages));
        picks.resize(size_t(count) * columns);
        for (auto& block : picks) block = block < 0 ? 0 : pool->physical_row(block * 4) / 4;
        auto query = mx::slice(q, {0, 0, first, 0}, {1, q.shape(1), first + count, 256});
        auto keys = mx::expand_dims(pool->keys, 0);
        auto values = mx::expand_dims(pool->values, 0);
        outputs.push_back(launch(query, keys, values, Array(picks.data(), {count, columns}, mx::int32), past + first));
        vf::async_eval(outputs.back());
        ++counts.paged_dispatches;
        first += count;
    }
    return outputs.size() == 1 ? outputs.front() : mx::concatenate(outputs, 1);
}

inline Array rows(const Array& q, const Array& k, const Array& v,
                  const Array& index_q, const Array& index_k, int past, Route selected_route,
                  qsa_paged::Pool* pool = nullptr, std::span<qsa_paged::Pool::Append> appends = {}) {
    const int length = q.shape(0);
    const int blocks = index_k.shape(0);
    // Size the FP32 score tiles for this host. Score, selection, and indexed
    // attention stay on the request stream as one graph.
    const bool score_ok = tiled_prefill_qualified(index_q.dtype());
    const bool tiled = score_ok && sheet_select_enabled() &&
                       (past + 1) / 4 >= qsa_block_keys::prefill_topk &&
                       blocks >= qsa_block_keys::prefill_topk;
    const int score_columns = tiled ? qsa_block_keys::prefill_score_columns(blocks) : blocks;
    const int raw_tile = score_tile_rows(score_columns);
    // Stock scoring materializes 4 index heads before reducing, so cap its tile to a quarter.
    const int tile = score_ok ? raw_tile : std::max(1, raw_tile / 4);
    auto index_bank = mx::reshape(index_k, {1, 1, blocks, 128});
    auto keys = mx::expand_dims(k, 0);
    auto values = mx::expand_dims(v, 0);
    std::vector<Array> out;
    for (int start = 0; start < length; start += tile) {
        const int stop = std::min(length, start + tile);
        auto iq = mx::slice(index_q, {start, 0, 0}, {stop, 4, 128});
        iq = mx::expand_dims(mx::transpose(iq, {1, 0, 2}), 0);
        auto query = mx::slice(q, {start, 0, 0}, {stop, q.shape(1), 256});
        query = mx::expand_dims(mx::transpose(query, {1, 0, 2}), 0);
        auto selected = tiled
            ? mx::reshape(qsa_block_keys::prefill_tiled_picks(iq, index_k, past + start),
                          {1, stop - start, qsa_block_keys::prefill_topk})
            : picks(score_ok ? scores(iq, index_bank, past + start)
                             : stock_prefill_scores(iq, index_k, past + start),
                    past + start);
        if (tiled) counts.sheet_select_rows += stop - start;
        auto output = mx::squeeze(
            indexed_attention(query, keys, values, selected, past + start, selected_route, pool, appends), 0);
        const int columns = tiled
            ? qsa_block_keys::prefill_score_columns(std::min(blocks, (past + stop) / 4)) : blocks;
        const auto score_bytes = uint64_t{sizeof(float)} * (stop - start) * columns;
        counts.native_peak_score_bytes = std::max(counts.native_peak_score_bytes, score_bytes);
        if (score_bytes >= (uint64_t{512} << 20)) {
            // Submit large (>= 512 MiB) score-sheet tiles asynchronously without blocking the host
            // so two QSA layers in the same 8-layer group reuse one score buffer instead of stacking.
            vf::async_eval(output);
        }
        out.push_back(std::move(output));
    }
    return out.size() == 1 ? out.front() : mx::concatenate(out, 0);
}

} // namespace vf::qsa_native
