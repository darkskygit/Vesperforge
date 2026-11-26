#pragma once

#include "text_weights.hpp"
#include "vendor/omlx_qsa/dispatch.hpp"
#include "vendor/omlx_qsa/nax_source.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <string_view>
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
};

inline thread_local Counts counts;
constexpr int max_score_entries = 128 * 1024 * 1024;
constexpr int narrow_prefill_rows = 256;

inline int effective_max_score_entries() {
    const auto* setting = std::getenv("VESPERFORGE_QSA_MAX_SCORE_ENTRIES");
    if (!setting || !*setting) {
        return max_score_entries;
    }
    const std::string_view sv(setting);
    int64_t value = 0;
    const char* end = sv.data() + sv.size();
    const auto [ptr, ec] = std::from_chars(sv.data(), end, value);
    if (ec != std::errc{} || value <= 0) {
        return max_score_entries;
    }
    int64_t mult = 1;
    if (ptr != end) {
        if (ptr + 1 != end) {
            return max_score_entries;
        }
        if (*ptr == 'k' || *ptr == 'K') {
            mult = 1024;
        } else if (*ptr == 'm' || *ptr == 'M') {
            mult = 1024 * 1024;
        } else {
            return max_score_entries;
        }
    }
    if (value > std::numeric_limits<int>::max() / mult) {
        return max_score_entries;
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
    if (requested == Mode::portable || q.shape(0) < 32 ||
        !supported_dtype(dtype) || dtype != k.dtype() || dtype != v.dtype() ||
        !supported_dtype(index_dtype) || index_dtype != index_k.dtype()) {
        return Route::portable;
    }
    if (has_nax && dtype == mx::bfloat16 &&
        (requested == Mode::native || index_dtype == mx::bfloat16)) {
        return Route::nax;
    }
    return requested == Mode::native ? Route::metal : Route::portable;
}

// Query heads per QSA layer: 24 (Flash-Next 80B, GQA 12) or 16 (Qwen4-35B-A3B, GQA 8).
// Both share two K/V heads; the NAX kernel keeps one 16-row fragment per K/V head.
inline constexpr bool supported_heads(int heads) { return heads == 24 || heads == 16; }

inline Array nax_attention(const Array& q, const Array& k, const Array& v,
                           const Array& indices, int past, mx::StreamOrDevice stream = {}) {
    constexpr float scale = 1.0f / 16.0f;
    static const auto kernel = mx::fast::metal_kernel(
        "omlx_qwen4_qsa_nax_query_attention", {"q", "k", "v", "sel", "params", "scale"},
        {"out"}, omlx_qsa::nax_source, omlx_qsa::nax_header, false);
    const int heads = q.shape(1);
    const int rows = q.shape(2);
    return kernel({q, k, v, indices, Array({past, k.shape(2)}), Array({scale})},
                  {{1, rows, heads, 256}}, {q.dtype()}, {rows * 64, k.shape(1), 1}, {64, 1, 1},
                  {{"GQA", heads / k.shape(1)}, {"TOPK", 512}, {"PT", mx::float16}, {"PV_TERMS", 2}},
                  std::nullopt, false, stream)[0];
}

inline bool probe_nax_attention(mx::Device device, int heads = 24) {
    try {
        // Compile and launch one synthetic query before building the request graph.
        // A separate stream keeps probe errors out of the request command encoder.
        const auto stream = mx::new_stream(device);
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
        entry->second = omlx_qsa::kernels_available(device, index_dtype, attention_dtype, use_nax) &&
                        (!use_nax || probe_nax_attention(device, heads));
    }
    return entry->second;
}

inline Route route(const Array& q, const Array& k, const Array& v,
                   const Array& index_q, const Array& index_k) {
    if (q.shape(0) < 32) {
        return Route::portable;
    }
    const auto requested = mode(std::getenv("VESPERFORGE_QSA_NATIVE"));
    const auto device = mx::default_device();
    if (requested == Mode::portable || device != mx::Device::gpu) {
        return Route::portable;
    }
    const int heads = q.ndim() == 3 ? q.shape(1) : 0;
    if (!supported_heads(heads)) {
        return Route::portable;
    }
    const auto candidate = candidate_route(requested, mx::metal::is_nax_available(),
                                           q, k, v, index_q, index_k);
    // The Metal sparse GQA primitive is built for 24 query heads only.
    if (candidate == Route::portable || (candidate == Route::metal && heads != 24) ||
        !native_available(device, candidate, index_q.dtype(), q.dtype(), heads)) {
        return Route::portable;
    }
    return candidate;
}

inline Array scores(const Array& queries, const Array& keys, int offset) {
    return omlx_qsa::qsa_indexer_scores(queries, keys, 4, offset, {});
}

inline Array picks(const Array& block_scores) {
    return omlx_qsa::qsa_topk_indices(block_scores, 512, {});
}

inline Array indexed_attention(const Array& q, const Array& k, const Array& v,
                               const Array& selected, int past, Route selected_route) {
    constexpr float scale = 1.0f / 16.0f;
    if (selected_route == Route::nax) {
        const int rows = q.shape(2);
        counts.nax_sparse_rows += rows;
        auto indices = mx::contiguous(mx::reshape(mx::astype(selected, mx::int32), {rows, 512}));
        return nax_attention(q, k, v, indices, past);
    }
    counts.metal_sparse_rows += q.shape(2);
    auto out = omlx_qsa::sparse_gqa_attention(q, k, v, mx::expand_dims(selected, 1),
                                              scale, past, 64, 64, {});
    return mx::transpose(out, {0, 2, 1, 3});
}

inline Array rows(const Array& q, const Array& k, const Array& v,
                  const Array& index_q, const Array& index_k, int past, Route selected_route) {
    const int length = q.shape(0);
    const int blocks = index_k.shape(0);
    // Bound a FP32 score sheet to 256 MiB (configurable) at long context. The same K/V bank
    // is addressed directly by both attention kernels, with no per-query gather.
    const int tile = score_tile_rows(blocks);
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
        auto selected = picks(scores(iq, index_bank, past + start));
        auto output = mx::squeeze(
            indexed_attention(query, keys, values, selected, past + start, selected_route), 0);
        const auto score_bytes = uint64_t{sizeof(float)} * (stop - start) * blocks;
        counts.native_peak_score_bytes = std::max(counts.native_peak_score_bytes, score_bytes);
        if (length > narrow_prefill_rows && stop < length) {
            // Finish this tile before constructing another score sheet.
            mx::eval(output);
            ++counts.native_score_flushes;
        }
        out.push_back(std::move(output));
    }
    return out.size() == 1 ? out.front() : mx::concatenate(out, 0);
}

} // namespace vf::qsa_native
