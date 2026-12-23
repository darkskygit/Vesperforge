#pragma once

#include "flash_compile_island.hpp"
#include "flash_hc_bulk.hpp"
#include "gguf_repack.hpp"
#include "text_weights.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mlx/primitives.h>
#include <string_view>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace vf {
namespace ple_detail {

inline constexpr int heads_per_order = 8;
inline constexpr int heads = 2 * heads_per_order;
// Flash-Next 80B: 16 heads x 160 = 2560. Qwen4-35B-A3B: 16 heads x 128 = 2048. The
// embedding width equals the hidden size; the running geometry is read from the tensors.
inline constexpr int head_width = 160;
inline constexpr int shards = 128;
inline constexpr int hidden_size = 2560;
inline constexpr int streams = 4;
inline constexpr int channels = hidden_size * streams;

inline constexpr bool supported_head_width(int width) { return width == 160 || width == 128; }
inline constexpr int dilation = 3;
inline constexpr int conv_history = (4 - 1) * dilation;
inline constexpr float norm_eps = 1e-6f;

template <std::size_t N>
inline std::array<int64_t, N> read_ints(const Array& data) {
    if (data.ndim() != 1 || data.size() != N || data.dtype() != mx::int64) {
        throw std::runtime_error("invalid PLE hash tensor shape or dtype");
    }
    auto values = mx::contiguous(data);
    values.eval();
    std::array<int64_t, N> result;
    std::copy_n(values.data<int64_t>(), N, result.begin());
    return result;
}

struct Hash {
    std::array<int64_t, 3> multipliers;
    std::array<int64_t, heads> sizes;
    std::array<int64_t, heads> offsets;
};
static_assert(sizeof(Hash) == (3 + 2 * heads) * sizeof(int64_t));
static_assert(offsetof(Hash, sizes) == 3 * sizeof(int64_t));
static_assert(offsetof(Hash, offsets) == (3 + heads) * sizeof(int64_t));

struct HashTables : Hash {
    int shard_rows;
};

inline HashTables read_hash_tables(const Weights& weights, const std::string& prefix,
                                   size_t mapped_shard_rows = 0) {
    HashTables tables{
        {
            read_ints<3>(weights.get(prefix + ".layer_multipliers")),
            read_ints<heads>(weights.get(prefix + ".ngram_heads_vocab_sizes")),
            read_ints<heads>(weights.get(prefix + ".ngram_heads_offsets")),
        },
        0,
    };
    int64_t rows = 0;
    for (int head = 0; head < heads; ++head) {
        const auto size = tables.sizes[head];
        if (size <= 0 || size > std::numeric_limits<int32_t>::max() - rows ||
            tables.offsets[head] != rows) {
            throw std::runtime_error("invalid PLE n-gram vocabulary");
        }
        rows += size;
    }
    // Checkpoints pad the combined vocabulary to `make_ngram_vocab_size_divisible_by`
    // (128 or 512) before splitting it evenly across the 128 shards.
    const auto min_shard_rows = (rows + shards - 1) / shards;
    const auto max_shard_rows = ((rows + 511) / 512 * 512 + shards - 1) / shards;
    const auto shard0_key = prefix + ".ngram_embedding.shards.0.weight";
    int64_t actual = min_shard_rows;
    if (mapped_shard_rows > 0) {
        actual = static_cast<int64_t>(mapped_shard_rows);
    } else if (weights.has(shard0_key)) {
        const auto& w0 = weights.get(shard0_key);
        if (w0.ndim() == 2) {
            actual = w0.shape(0);
        }
    }
    if (actual < min_shard_rows || actual > max_shard_rows ||
        actual > std::numeric_limits<int32_t>::max()) {
        throw std::runtime_error("invalid PLE shard row count");
    }
    tables.shard_rows = static_cast<int>(actual);
    return tables;
}

inline thread_local uint64_t packed_decode_calls = 0;
inline thread_local uint64_t host_packed_decode_calls = 0;

struct ShardRow {
    int32_t row;
    int32_t position;
};

struct HostShardEntry {
    const uint8_t* weight = nullptr;
    const uint8_t* scales = nullptr;
    const uint8_t* biases = nullptr;
    size_t weight_row_bytes = 0;
    size_t scale_row_bytes = 0;
    size_t bias_row_bytes = 0;
    int32_t rows = 0;
};

struct HostShardCache {
    const Weights* owner = nullptr;
    std::string prefix;
    uint64_t epoch = 0;
    bool valid = false;
    bool iq4_nl = false;
    std::optional<mx::Dtype> dense_dtype;
    int head_width = ple_detail::head_width;
    int bits = 0;
    int group_size = 0;
    int packed_cols = 0;
    int group_cols = 0;
    mx::Dtype scales_dtype = mx::bfloat16;
    mx::Dtype biases_dtype = mx::bfloat16;
    std::array<HostShardEntry, shards> entries{};
};

template<class Emit>
inline void hash_token(uint32_t token, uint32_t eos, const HashTables& tables,
                       std::array<uint32_t, 2>& history, Emit&& emit) {
    const auto previous = history[1];
    const auto older = previous == eos ? eos : history[0];
    // Unsigned multiplication preserves the two's-complement MLX hash bits.
    const uint64_t bigram = (token * static_cast<uint64_t>(tables.multipliers[0])) ^
                            (previous * static_cast<uint64_t>(tables.multipliers[1]));
    const uint64_t trigram = bigram ^
                             (older * static_cast<uint64_t>(tables.multipliers[2]));
    for (int head = 0; head < heads; ++head) {
        const auto mixed = std::bit_cast<int64_t>(head < heads_per_order ? bigram : trigram);
        const auto size = tables.sizes[head];
        const auto remainder = mixed % size;
        const auto index = tables.offsets[head] + remainder + (remainder < 0 ? size : 0);
        emit(static_cast<int32_t>(index / tables.shard_rows),
             static_cast<int32_t>(index % tables.shard_rows));
    }
    history = {previous, token};
}

inline bool packed_row_enabled() {
    static const bool enabled = [] {
        const auto* flag = std::getenv("VESPERFORGE_PLE_PACKED_ROW");
        return !flag || std::string_view(flag) != "0";
    }();
    return enabled;
}

inline uint16_t f16_to_bf16_rne(uint16_t half);

inline const HostShardCache* ensure_host_shards(const Weights& weights,
                                                const std::string& shard_prefix,
                                                std::optional<HostShardCache>& slot) {
    if (slot && slot->owner == &weights && slot->prefix == shard_prefix) {
        if (slot->epoch == weights.resident_ple_epoch) {
            return slot->valid ? &*slot : nullptr;
        }
        slot.reset();
    }

    HostShardCache cache;
    cache.owner = &weights;
    cache.prefix = shard_prefix;
    cache.epoch = weights.resident_ple_epoch;

    std::array<const Array*, shards> w_ptrs{};
    std::array<const Array*, shards> s_ptrs{};
    std::array<const Array*, shards> b_ptrs{};
    std::vector<Array> pending_eval;

    for (int shard = 0; shard < shards; ++shard) {
        const auto key = shard_prefix + std::to_string(shard);
        if (!weights.has(key + ".weight")) {
            slot = std::move(cache);
            return nullptr;
        }
        const bool shard_iq4 = weights.is_iq4_nl(key);
        if (shard == 0) {
            cache.iq4_nl = shard_iq4;
        } else if (shard_iq4 != cache.iq4_nl) {
            slot = std::move(cache);
            return nullptr;
        }
        const auto& w = weights.get(key + ".weight");
        const bool dense = w.dtype() == mx::bfloat16 || w.dtype() == mx::float16;
        if (shard == 0 && dense) {
            cache.dense_dtype = w.dtype();
        }
        if (dense != cache.dense_dtype.has_value() ||
            (dense && w.dtype() != *cache.dense_dtype)) {
            slot = std::move(cache);
            return nullptr;
        }
        if (shard_iq4 || dense) {
            if (weights.has(key + ".scales") || weights.has(key + ".biases") ||
                w.ndim() != 2 || w.shape(0) <= 0 || w.shape(1) <= 0 ||
                (shard_iq4 && (w.dtype() != mx::uint8 || w.shape(1) % iq4_nl::block_bytes != 0))) {
                slot = std::move(cache);
                return nullptr;
            }
            const int width = dense ? w.shape(1) :
                (w.shape(1) / iq4_nl::block_bytes) * iq4_nl::block_elements;
            if (!supported_head_width(width)) {
                slot = std::move(cache);
                return nullptr;
            }
            if (shard == 0) {
                cache.head_width = width;
                cache.packed_cols = w.shape(1);
            } else if (w.shape(1) != cache.packed_cols) {
                slot = std::move(cache);
                return nullptr;
            }
            if (!w.is_available() || w.has_primitive()) {
                pending_eval.push_back(w);
            }
            w_ptrs[shard] = &w;
            continue;
        }
        if (!weights.has(key + ".scales") || !weights.has(key + ".biases")) {
            slot = std::move(cache);
            return nullptr;
        }
        const auto& s = weights.get(key + ".scales");
        const auto& b = weights.get(key + ".biases");
        const auto q = weights.quant(key);

        if (w.ndim() != 2 || w.dtype() != mx::uint32 ||
            s.ndim() != 2 || b.ndim() != 2 ||
            (s.dtype() != mx::bfloat16 && s.dtype() != mx::float16) ||
            b.dtype() != s.dtype() ||
            w.shape(0) <= 0 || s.shape(0) != w.shape(0) || b.shape(0) != w.shape(0) ||
            w.shape(1) <= 0 || s.shape(1) <= 0 || b.shape(1) != s.shape(1) ||
            q.bits <= 0 || q.group_size <= 0 ||
            int64_t(w.shape(1)) * 32 % q.bits != 0 ||
            !supported_head_width(static_cast<int>(int64_t(w.shape(1)) * 32 / q.bits)) ||
            int64_t(s.shape(1)) * q.group_size != int64_t(w.shape(1)) * 32 / q.bits) {
            slot = std::move(cache);
            return nullptr;
        }

        if (shard == 0) {
            cache.head_width = static_cast<int>(int64_t(w.shape(1)) * 32 / q.bits);
            cache.bits = q.bits;
            cache.group_size = q.group_size;
            cache.packed_cols = w.shape(1);
            cache.group_cols = s.shape(1);
            cache.scales_dtype = s.dtype();
            cache.biases_dtype = b.dtype();
        } else if (q.bits != cache.bits || q.group_size != cache.group_size ||
                   s.dtype() != cache.scales_dtype || b.dtype() != cache.biases_dtype ||
                   w.shape(1) != cache.packed_cols || s.shape(1) != cache.group_cols) {
            slot = std::move(cache);
            return nullptr;
        }

        for (const Array* arr : {&w, &s, &b}) {
            if (!arr->is_available() || arr->has_primitive()) {
                pending_eval.push_back(*arr);
            }
        }
        w_ptrs[shard] = &w;
        s_ptrs[shard] = &s;
        b_ptrs[shard] = &b;
    }

    if (!pending_eval.empty()) {
        mx::eval(std::move(pending_eval));
    }

    auto extract = [](const Array& arr, size_t& row_bytes) -> const uint8_t* {
        if (!arr.is_available() || arr.has_primitive() || !arr.flags().row_contiguous ||
            (arr.shape(1) > 1 && arr.strides(1) != 1)) {
            return nullptr;
        }
        const size_t stride = arr.shape(0) == 1
            ? static_cast<size_t>(arr.shape(1))
            : static_cast<size_t>(arr.strides(0));
        if (stride < static_cast<size_t>(arr.shape(1))) {
            return nullptr;
        }
        row_bytes = stride * arr.dtype().size();
        return arr.data<uint8_t>();
    };

    for (int shard = 0; shard < shards; ++shard) {
        auto& entry = cache.entries[shard];
        entry.rows = w_ptrs[shard]->shape(0);
        entry.weight = extract(*w_ptrs[shard], entry.weight_row_bytes);
        if (cache.iq4_nl || cache.dense_dtype) {
            if (!entry.weight) {
                slot = std::move(cache);
                return nullptr;
            }
            continue;
        }
        entry.scales = extract(*s_ptrs[shard], entry.scale_row_bytes);
        entry.biases = extract(*b_ptrs[shard], entry.bias_row_bytes);
        if (!entry.weight || !entry.scales || !entry.biases) {
            slot = std::move(cache);
            return nullptr;
        }
    }

    cache.valid = true;
    slot = std::move(cache);
    return &*slot;
}

inline std::optional<Array> host_packed_rows(const Weights& weights, const std::string& shard_prefix,
                                             std::span<const uint32_t> tokens, uint32_t eos,
                                             const HashTables& tables,
                                             std::array<uint32_t, 2>& history,
                                             std::optional<HostShardCache>& host_cache_slot) {
    if (tokens.size() != 1 && tokens.size() != 2) {
        return std::nullopt;
    }
    const auto* cache = ensure_host_shards(weights, shard_prefix, host_cache_slot);
    if (!cache) {
        return std::nullopt;
    }

    struct Loc {
        int32_t shard;
        int32_t row;
    };
    std::array<Loc, 2 * heads> locs{};
    auto next_history = history;
    int pos = 0;
    bool in_bounds = true;
    for (auto token : tokens) {
        hash_token(token, eos, tables, next_history, [&](int32_t shard, int32_t row) {
            if (shard < 0 || shard >= shards || row < 0 || row >= cache->entries[shard].rows) {
                in_bounds = false;
                return;
            }
            locs[pos++] = {shard, row};
        });
    }
    if (!in_bounds) {
        return std::nullopt;
    }

    const int count = pos;
    if (cache->iq4_nl || cache->dense_dtype) {
        const size_t total_values = static_cast<size_t>(count) * static_cast<size_t>(cache->head_width);
        Array out(mx::allocator::malloc(total_values * sizeof(mx::bfloat16_t)),
                  {static_cast<int>(tokens.size()), heads * cache->head_width}, mx::bfloat16);
        auto* dst = out.data<uint16_t>();
        for (int i = 0; i < count; ++i) {
            const auto& entry = cache->entries[locs[i].shard];
            const size_t row = static_cast<size_t>(locs[i].row);
            const auto* src = entry.weight + row * entry.weight_row_bytes;
            auto* target = dst + size_t(i) * cache->head_width;
            if (cache->iq4_nl) {
                iq4_nl::dequantize_row_cpu(src, cache->head_width,
                                           out.data<mx::bfloat16_t>() + size_t(i) * cache->head_width);
            } else {
                std::memcpy(target, src, size_t(cache->head_width) * sizeof(uint16_t));
                if (*cache->dense_dtype == mx::float16) {
                    std::transform(target, target + cache->head_width, target, f16_to_bf16_rne);
                }
            }
        }
        history = next_history;
        return out;
    }
    const size_t packed_row_bytes = static_cast<size_t>(cache->packed_cols) * sizeof(uint32_t);
    const size_t group_row_bytes = static_cast<size_t>(cache->group_cols) * cache->scales_dtype.size();

    Array packed(mx::allocator::malloc(static_cast<size_t>(count) * packed_row_bytes),
                 {count, cache->packed_cols}, mx::uint32);
    Array scales(mx::allocator::malloc(static_cast<size_t>(count) * group_row_bytes),
                 {count, cache->group_cols}, cache->scales_dtype);
    Array biases(mx::allocator::malloc(static_cast<size_t>(count) * group_row_bytes),
                 {count, cache->group_cols}, cache->biases_dtype);

    auto* packed_dst = packed.data<uint8_t>();
    auto* scales_dst = scales.data<uint8_t>();
    auto* biases_dst = biases.data<uint8_t>();

    for (int i = 0; i < count; ++i) {
        const auto& entry = cache->entries[locs[i].shard];
        const size_t row = static_cast<size_t>(locs[i].row);
        std::memcpy(packed_dst + static_cast<size_t>(i) * packed_row_bytes,
                    entry.weight + row * entry.weight_row_bytes, packed_row_bytes);
        std::memcpy(scales_dst + static_cast<size_t>(i) * group_row_bytes,
                    entry.scales + row * entry.scale_row_bytes, group_row_bytes);
        std::memcpy(biases_dst + static_cast<size_t>(i) * group_row_bytes,
                    entry.biases + row * entry.bias_row_bytes, group_row_bytes);
    }

    history = next_history;
    auto values = mx::dequantize(std::move(packed), std::move(scales), std::move(biases),
                                 cache->group_size, cache->bits);
    return mx::reshape(std::move(values), {static_cast<int>(tokens.size()), heads * cache->head_width});
}

// Each head owns a disjoint interval. For a single token the global rows
// increase with head index, so shard traversal already gives head order.
inline std::optional<Array> packed_singleton(const Weights& weights, const std::string& prefix,
        const std::array<std::vector<ShardRow>, shards>& buckets) {
    std::vector<Array> packed, scales, biases;
    Quant common{};
    for (int shard = 0; shard < shards; ++shard) {
        if (buckets[shard].empty()) continue;
        const auto key = prefix + std::to_string(shard);
        if (!weights.affine(key) || !weights.has(key + ".scales")) return std::nullopt;
        const auto quant = weights.quant(key);
        const auto& w = weights.get(key + ".weight");
        const auto& s = weights.get(key + ".scales");
        const auto& b = weights.get(key + ".biases");
        if (packed.empty()) common = quant;
        if (quant.bits != common.bits || quant.group_size != common.group_size ||
            (!scales.empty() && (scales.front().dtype() != s.dtype() || biases.front().dtype() != b.dtype()))) {
            return std::nullopt;
        }
        for (const auto& entry : buckets[shard]) {
            auto row = [&](const Array& a) {
                return mx::slice(a, {entry.row, 0}, {entry.row + 1, a.shape(1)});
            };
            packed.push_back(row(w));
            scales.push_back(row(s));
            biases.push_back(row(b));
        }
    }
    auto values = mx::dequantize(mx::concatenate(std::move(packed), 0),
                                 mx::concatenate(std::move(scales), 0),
                                 mx::concatenate(std::move(biases), 0),
                                 common.group_size, common.bits);
    return mx::reshape(values, {1, -1});
}

inline Array embeddings(const Weights& weights, const std::string& prefix,
                        std::span<const uint32_t> tokens, uint32_t eos,
                        const HashTables& tables, std::array<uint32_t, 2>& history,
                        bool decoding = false,
                        std::optional<HostShardCache>* host_shards = nullptr) {
    const bool use_packed_row = packed_row_enabled();
    if (decoding && use_packed_row && (tokens.size() == 1 || tokens.size() == 2)) {
        std::optional<HostShardCache> local_shards;
        auto& slot = host_shards ? *host_shards : local_shards;
        if (auto result = host_packed_rows(weights, prefix, tokens, eos, tables, history, slot)) {
            ++packed_decode_calls;
            ++host_packed_decode_calls;
            return *result;
        }
    }

    std::array<std::vector<ShardRow>, shards> buckets;
    int32_t position = 0;
    for (auto token : tokens) {
        hash_token(token, eos, tables, history, [&](int32_t shard, int32_t row) {
            buckets[shard].push_back({row, position++});
        });
    }

    if (decoding && use_packed_row && tokens.size() == 1) {
        if (auto result = packed_singleton(weights, prefix, buckets)) {
            ++packed_decode_calls;
            return *result;
        }
    }

    std::vector<int32_t> order(position);
    std::vector<Array> gathered;
    int32_t shard_position = 0;
    for (int shard = 0; shard < shards; ++shard) {
        const auto& bucket = buckets[shard];
        if (bucket.empty()) {
            continue;
        }
        std::vector<int32_t> rows;
        rows.reserve(bucket.size());
        for (const auto& entry : bucket) {
            rows.push_back(entry.row);
            order[entry.position] = shard_position++;
        }
        auto ids = Array(rows.begin(), {static_cast<int>(rows.size())}, mx::int32);
        gathered.push_back(weights.embedding(ids, prefix + std::to_string(shard)));
    }

    // Gather each touched shard once, then restore token-major, head-major order.
    auto flat = mx::concatenate(std::move(gathered), 0);
    auto permutation = Array(order.begin(), {position}, mx::int32);
    return mx::reshape(mx::take(flat, permutation, 0), {static_cast<int>(tokens.size()), -1});
}

}  // namespace ple_detail
}  // namespace vf

extern "C" {
typedef bool (*VfPlePackRows)(const void* tables, const vf::ple_detail::Hash* hash,
                              const uint32_t* tokens, size_t count, uint32_t eos,
                              uint32_t* history_two, uint8_t* weight, uint8_t* scales,
                              uint8_t* biases);
typedef void (*VfPlePrefetchRows)(const void* tables, const vf::ple_detail::Hash* hash,
                                  const uint32_t* tokens, size_t count, uint32_t eos,
                                  const uint32_t* history_two);
}

namespace vf {
namespace ple_detail {

using PackRows = VfPlePackRows;
using PrefetchRows = VfPlePrefetchRows;

struct MappedSource {
    const void* tables = nullptr;
    size_t shard_rows = 0;
    PackRows pack = nullptr;
    // Affine sources use the group size and bit width. Raw sources use a GGUF encoding.
    int head_width = ple_detail::head_width;
    int group_size = 32;
    int bits = 4;
    PrefetchRows prefetch = nullptr;
    std::optional<gguf::Encoding> gguf_encoding;
    // Affine scales and biases are FP16 on disk. Kernels read BF16, as after `ingest_tensor`.
    bool f16_scales = false;

    explicit operator bool() const { return pack != nullptr; }
};

// Rounds one FP16 value to the nearest BF16, ties to even, as `mx::astype` does on the GPU.
// Every NaN becomes the canonical quiet NaN 0x7fc0, which is what MLX produces.
inline uint16_t f16_to_bf16_rne(uint16_t half) {
    const auto bits = std::bit_cast<uint32_t>(static_cast<float>(std::bit_cast<_Float16>(half)));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return 0x7fc0;
    }
    return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

inline thread_local uint64_t mapped_calls = 0;

inline Array mapped_embeddings(const MappedSource& source, std::span<const uint32_t> tokens,
                               uint32_t eos, const Hash& hash, std::array<uint32_t, 2>& history) {
    const int bits = source.bits;
    const int group_size = source.group_size;
    const int head_width = source.head_width;
    if (!supported_head_width(head_width) ||
        tokens.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max() / heads)) {
        throw std::runtime_error("unsupported mapped PLE row layout or token count");
    }
    const int positions = static_cast<int>(tokens.size()) * heads;
    uint32_t boundary[2]{history[0], history[1]};
    const auto pack = [&](uint8_t* weight, uint8_t* scales, uint8_t* biases) {
        if (!source.pack(source.tables, &hash, tokens.data(), tokens.size(), eos, boundary,
                         weight, scales, biases)) {
            throw std::runtime_error("could not gather mapped PLE rows");
        }
        history = {boundary[0], boundary[1]};
        ++mapped_calls;
    };

    if (source.gguf_encoding) {
        const auto encoding = *source.gguf_encoding;
        if (encoding == gguf::Encoding::bf16 || encoding == gguf::Encoding::f16) {
            const bool f16 = encoding == gguf::Encoding::f16;
            const bool cpu_convert = f16 && tokens.size() <= 2;
            const size_t elements = size_t(positions) * head_width;
            Array out(mx::allocator::malloc(elements * sizeof(uint16_t)),
                      {static_cast<int>(tokens.size()), heads * head_width},
                      f16 && !cpu_convert ? mx::float16 : mx::bfloat16);
            auto* values = out.data<uint16_t>();
            pack(reinterpret_cast<uint8_t*>(values), nullptr, nullptr);
            if (cpu_convert) {
                std::transform(values, values + elements, values, f16_to_bf16_rne);
            }
            return f16 && !cpu_convert ? mx::astype(out, mx::bfloat16) : out;
        }
        const auto format = gguf::layout(encoding);
        const bool nonlinear = encoding == gguf::Encoding::iq4_nl;
        if (format.columns != 32 || (!nonlinear && format.bits == 0) ||
            positions > std::numeric_limits<int32_t>::max() / head_width) {
            throw std::runtime_error("unsupported GGUF PLE row encoding or token count");
        }
        const int row_bytes = head_width / format.columns * format.bytes;
        Array packed(mx::allocator::malloc(size_t(positions) * row_bytes),
                     {positions, row_bytes}, mx::uint8);
        pack(packed.data<uint8_t>(), nullptr, nullptr);
        if (!nonlinear) {
            const auto parts = gguf::affine(packed, positions * head_width / format.columns,
                                            encoding, format);
            const int groups = head_width / format.columns;
            auto values = mx::dequantize(mx::reshape(parts[0], {positions, groups * format.bits}),
                                         mx::reshape(parts[1], {positions, groups}),
                                         mx::reshape(parts[2], {positions, groups}),
                                         format.columns, format.bits);
            return mx::reshape(values, {static_cast<int>(tokens.size()), heads * head_width});
        }
        if (tokens.size() <= 2) {
            Array out(mx::allocator::malloc(size_t(positions) * head_width * sizeof(mx::bfloat16_t)),
                      {static_cast<int>(tokens.size()), heads * head_width}, mx::bfloat16);
            for (int row = 0; row < positions; ++row) {
                iq4_nl::dequantize_row_cpu(packed.data<uint8_t>() + size_t(row) * row_bytes,
                                          head_width,
                                          out.data<mx::bfloat16_t>() + size_t(row) * head_width);
            }
            return out;
        }
        return mx::reshape(iq4_nl::dequantize_rows(packed),
                           {static_cast<int>(tokens.size()), heads * head_width});
    }
    if ((bits < 2 || bits > 6) && bits != 8) {
        throw std::runtime_error("unsupported mapped PLE affine bit width");
    }
    if ((group_size != 32 && group_size != 64 && group_size != 128) ||
        head_width % group_size != 0 || head_width * bits % 32 != 0) {
        throw std::runtime_error("unsupported mapped PLE affine layout");
    }
    const int packed_width = head_width * bits / 32;
    const int groups = head_width / group_size;
    // Decode rounds the few FP16 values on the CPU in place. Prefill casts them on the GPU.
    const bool host_round = source.f16_scales && tokens.size() <= 2;
    const auto group_dtype = source.f16_scales && !host_round ? mx::float16 : mx::bfloat16;

    Array packed(mx::allocator::malloc(size_t(positions) * packed_width * sizeof(uint32_t)),
                 {positions, packed_width}, mx::uint32);
    Array scales(mx::allocator::malloc(size_t(positions) * groups * sizeof(uint16_t)),
                 {positions, groups}, group_dtype);
    Array biases(mx::allocator::malloc(size_t(positions) * groups * sizeof(uint16_t)),
                 {positions, groups}, group_dtype);
    pack(packed.data<uint8_t>(), scales.data<uint8_t>(), biases.data<uint8_t>());
    if (host_round) {
        for (auto* values : {scales.data<uint16_t>(), biases.data<uint16_t>()}) {
            std::transform(values, values + size_t(positions) * groups, values, f16_to_bf16_rne);
        }
    } else if (source.f16_scales) {
        scales = mx::astype(scales, mx::bfloat16);
        biases = mx::astype(biases, mx::bfloat16);
    }
    return mx::reshape(mx::dequantize(packed, scales, biases, group_size, bits),
                       {static_cast<int>(tokens.size()), heads * head_width});
}

inline Array grouped_rms_stock(const Array& x, const Array& weight,
                               mx::StreamOrDevice stream = {}) {
    const int hidden_size = x.shape(-1) / streams;
    auto y = mx::reshape(mx::astype(x, mx::float32, stream), {-1, streams, hidden_size}, stream);
    y = mx::multiply(
        y,
        mx::rsqrt(mx::add(mx::mean(mx::square(y, stream), -1, true, stream), Array(norm_eps), stream),
                  stream),
        stream);
    auto scale = mx::add(
        Array(1.0f),
        mx::reshape(mx::astype(weight, mx::float32, stream), {streams, hidden_size}, stream),
        stream);
    return mx::astype(mx::reshape(mx::multiply(y, scale, stream), x.shape(), stream), x.dtype(),
                      stream);
}

inline Array grouped_rms(const Array& x, const Array& weight) {
    static const bool enabled = [] {
        const auto* flag = std::getenv("VESPERFORGE_PLE_FUSED_RMS");
        return !flag || std::string_view(flag) != "0";
    }();
    if (enabled && mx::default_device() == mx::Device::gpu &&
        x.ndim() == 2 && x.shape(0) >= 8 && x.dtype() == mx::bfloat16 &&
        x.flags().row_contiguous && weight.ndim() == 1 && weight.flags().row_contiguous &&
        flash_hc_bulk::valid_weight(weight) &&
        x.shape(1) == static_cast<int>(weight.size()) &&
        flash_hc_bulk::qualified(x.shape(1) / streams)) {
        return flash_hc_bulk::fused_norm(x, weight);
    }
    return grouped_rms_stock(x, weight);
}

}  // namespace ple_detail

// One cache per PLE layer and unpadded request.
struct PleCache {
    std::optional<ple_detail::HashTables> hash_tables;
    std::array<uint32_t, 2> token_history{};
    std::optional<Array> conv_tail;
    std::optional<ple_detail::HostShardCache> host_shards;
};

namespace ple_detail {

inline bool can_pack_pair(const Weights& weights, const std::string& embedding_prefix,
                          PleCache& cache) {
    return packed_row_enabled() &&
           ensure_host_shards(weights, embedding_prefix + ".ngram_embedding.shards.",
                              cache.host_shards) != nullptr;
}

struct Step {
    Array embedded;
    std::array<uint32_t, 2> token_history;
};

inline void ensure_hash_tables(const Weights& weights, const std::string& embedding_prefix,
                               uint32_t eos_id, PleCache& cache, const MappedSource& source) {
    if (!cache.hash_tables) {
        cache.hash_tables = read_hash_tables(weights, embedding_prefix, source.shard_rows);
        cache.token_history = {eos_id, eos_id};
    }
}

// Set VESPERFORGE_PLE_PREFETCH_EARLY=0 to disable cross-step and two-stage PLE prefetching.
inline bool early_prefetch_enabled() {
    const auto* flag = std::getenv("VESPERFORGE_PLE_PREFETCH_EARLY");
    return !flag || std::string_view(flag) != "0";
}

inline void prefetch_at(const Weights& weights, const std::string& layer_prefix,
                        std::span<const uint32_t> tokens, uint32_t eos_id, PleCache& cache,
                        const MappedSource& source, std::array<uint32_t, 2> history) {
    if (!source || !source.prefetch || tokens.empty() || tokens.size() > 16) {
        return;
    }
    ensure_hash_tables(weights, layer_prefix + ".ple.ple_embedding", eos_id, cache, source);
    source.prefetch(source.tables, &*cache.hash_tables, tokens.data(), tokens.size(), eos_id,
                    history.data());
}

inline constexpr size_t max_chunk_prefetch_tokens = 8192;

inline void prefetch(const Weights& weights, const std::string& layer_prefix,
                     std::span<const uint32_t> tokens, uint32_t eos_id, PleCache& cache,
                     const MappedSource& source) {
    if (!source || !source.prefetch || tokens.empty() || tokens.size() > 16) {
        return;
    }
    ensure_hash_tables(weights, layer_prefix + ".ple.ple_embedding", eos_id, cache, source);
    prefetch_at(weights, layer_prefix, tokens, eos_id, cache, source, cache.token_history);
}

inline void prefetch_chunk(const Weights& weights, const std::string& layer_prefix,
                           std::span<const uint32_t> tokens, uint32_t eos_id, PleCache& cache,
                           const MappedSource& source) {
    if (!source || !source.prefetch || tokens.size() <= 16 ||
        tokens.size() > max_chunk_prefetch_tokens) {
        return;
    }
    ensure_hash_tables(weights, layer_prefix + ".ple.ple_embedding", eos_id, cache, source);
    source.prefetch(source.tables, &*cache.hash_tables, tokens.data(), tokens.size(), eos_id,
                    cache.token_history.data());
}

inline Step prepare(const Weights& weights, const std::string& prefix,
                    std::span<const uint32_t> token_ids, uint32_t eos_id, PleCache& cache,
                    const MappedSource& source, bool decoding) {
    const auto embedding_prefix = prefix + "ple_embedding";
    ensure_hash_tables(weights, embedding_prefix, eos_id, cache, source);
    auto token_history = cache.token_history;
    auto embedded = source
        ? mapped_embeddings(source, token_ids, eos_id, *cache.hash_tables, token_history)
        : embeddings(weights, embedding_prefix + ".ngram_embedding.shards.",
                     token_ids, eos_id, *cache.hash_tables, token_history, decoding,
                     &cache.host_shards);
    return {std::move(embedded), token_history};
}

inline thread_local uint64_t prefill_fuse_calls = 0;
inline std::atomic<uint64_t> short_single_pass_calls{0};

// Set VESPERFORGE_PLE_PREFILL_FUSE=0 to select the unfused eager PLE prefill path.
inline bool prefill_fuse_enabled() {
    const auto* flag = std::getenv("VESPERFORGE_PLE_PREFILL_FUSE");
    return (!flag || std::string_view(flag) != "0") &&
           mx::default_device() == mx::Device::gpu;
}

// Set VESPERFORGE_PLE_SHORT_SINGLE_PASS=0 to fall back to the two-pass fused PLE path.
inline bool short_single_pass_enabled() {
    const auto* flag = std::getenv("VESPERFORGE_PLE_SHORT_SINGLE_PASS");
    return (!flag || std::string_view(flag) != "0") && prefill_fuse_enabled();
}

inline bool is_fresh_contiguous_op(std::string_view op) {
    return op == "Concatenate" || op == "CustomKernel" ||
           op == "Matmul" || op == "QuantizedMatmul" || op == "GatherQMM";
}

inline std::vector<int64_t> row_major_strides_for_shape(const mx::Shape& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int d = static_cast<int>(shape.size()) - 2; d >= 0; --d) {
        strides[static_cast<size_t>(d)] =
            strides[static_cast<size_t>(d + 1)] * static_cast<int64_t>(shape[d + 1]);
    }
    return strides;
}

inline bool is_row_major_strides(const Array& a, const std::vector<int64_t>& strides) {
    if (strides.size() != static_cast<size_t>(a.ndim()) || strides.empty()) {
        return false;
    }
    int64_t expected = 1;
    for (int d = a.ndim() - 1; d >= 0; --d) {
        const int64_t st = strides[static_cast<size_t>(d)];
        if (st < 0) {
            return false;
        }
        if (a.shape(d) > 1 && st != expected) {
            return false;
        }
        expected *= a.shape(d);
    }
    return true;
}

inline bool is_scalar_source(const Array& x, int depth = 0) {
    if (x.size() == 1) {
        return true;
    }
    if (depth >= 4 || x.status() != Array::unscheduled || !x.has_primitive() ||
        x.inputs().size() != 1) {
        return false;
    }
    const std::string_view op = x.primitive().name();
    if (op == "Broadcast" || op == "AsType") {
        return is_scalar_source(x.inputs()[0], depth + 1);
    }
    return false;
}

inline bool is_broadcast_3d_smaller(const Array& x, const mx::Shape& out_shape) {
    if (x.ndim() != 3) {
        return false;
    }
    if (x.shape() != out_shape) {
        return true;
    }
    if (x.status() == Array::unscheduled && x.has_primitive() &&
        std::string_view(x.primitive().name()) == "Broadcast" && x.inputs().size() == 1) {
        const auto& src = x.inputs()[0];
        return src.ndim() == 3 && src.shape() != out_shape;
    }
    return false;
}

inline bool is_hc_broadcast_reshape_2d(const Array& r) {
    if (r.ndim() != 2 || (r.shape(1) % streams) != 0 ||
        r.status() != Array::unscheduled || !r.has_primitive() ||
        std::string_view(r.primitive().name()) != "Reshape") {
        return false;
    }
    const auto& ins = r.inputs();
    if (ins.size() != 1 || ins[0].status() != Array::unscheduled || !ins[0].has_primitive()) {
        return false;
    }
    const auto& u = ins[0];
    const std::string_view uop = u.primitive().name();
    if ((uop == "Multiply" || uop == "Add") && u.ndim() == 3 &&
        u.shape(0) == r.shape(0) && u.shape(1) == streams &&
        u.shape(2) == r.shape(1) / streams && u.inputs().size() == 2) {
        return is_broadcast_3d_smaller(u.inputs()[0], u.shape()) &&
               is_broadcast_3d_smaller(u.inputs()[1], u.shape());
    }
    return false;
}

// Synthesize bottom-up strides for evaluated arrays and lazy views so row-contiguous
// slices pass while strided, negative-step, or non-contiguous views fall back safely.
inline bool is_row_contiguous_any(const Array& a, int depth = 0);

inline bool synthesize_ple_strides(const Array& a, std::vector<int64_t>& out_strides, int depth = 0) {
    if (depth > 8 || a.ndim() < 1 || a.size() == 0) {
        return false;
    }
    if (a.status() != Array::unscheduled && a.data_shared_ptr() != nullptr) {
        const auto& strides = a.strides();
        if (strides.size() != static_cast<size_t>(a.ndim()) || strides.empty()) {
            return false;
        }
        for (const auto st : strides) {
            if (st < 0) {
                return false;
            }
        }
        out_strides.assign(strides.begin(), strides.end());
        return true;
    }
    if (!a.has_primitive()) {
        return false;
    }
    const std::string_view op = a.primitive().name();
    if (is_fresh_contiguous_op(op)) {
        out_strides = row_major_strides_for_shape(a.shape());
        return true;
    }
    const auto& ins = a.inputs();
    if (op == "Slice") {
        if (ins.size() != 1) {
            return false;
        }
        const auto* sl = static_cast<const mx::Slice*>(&a.primitive());
        const auto [starts, ends, step] = sl->state();
        (void)starts;
        (void)ends;
        if (step.size() != static_cast<size_t>(a.ndim()) || step.empty()) {
            return false;
        }
        for (const auto s : step) {
            if (s <= 0) {
                return false;
            }
        }
        std::vector<int64_t> base_strides;
        if (!synthesize_ple_strides(ins[0], base_strides, depth + 1) ||
            base_strides.size() != step.size()) {
            return false;
        }
        out_strides.resize(step.size());
        for (size_t i = 0; i < step.size(); ++i) {
            out_strides[i] = base_strides[i] * static_cast<int64_t>(step[i]);
        }
        return true;
    }
    if (op == "Full") {
        if (ins.size() != 1) {
            return false;
        }
        if (is_scalar_source(ins[0]) ||
            (ins[0].shape() == a.shape() && is_row_contiguous_any(ins[0], depth + 1))) {
            out_strides = row_major_strides_for_shape(a.shape());
            return true;
        }
        return false;
    }
    if (op == "SliceUpdate" || op == "Contiguous" || op == "Copy") {
        if (!ins.empty() && ins[0].shape() == a.shape() && is_row_contiguous_any(ins[0], depth + 1)) {
            out_strides = row_major_strides_for_shape(a.shape());
            return true;
        }
        return false;
    }
    if (op == "AsType") {
        if (ins.size() == 1 && ins[0].shape() == a.shape() && is_row_contiguous_any(ins[0], depth + 1)) {
            out_strides = row_major_strides_for_shape(a.shape());
            return true;
        }
        return false;
    }
    if (op == "Add" || op == "Multiply") {
        if (ins.size() != 2) {
            return false;
        }
        const bool ok0 = ins[0].shape() == a.shape() && is_row_contiguous_any(ins[0], depth + 1);
        const bool ok1 = ins[1].shape() == a.shape() && is_row_contiguous_any(ins[1], depth + 1);
        if ((ok0 && ok1) || (ok0 && ins[1].size() == 1) || (ok1 && ins[0].size() == 1)) {
            out_strides = row_major_strides_for_shape(a.shape());
            return true;
        }
        if (op == "Add" && a.ndim() == 2 && a.shape(0) >= 1 && a.shape(1) > 1) {
            if ((ok0 && ins[1].shape() == a.shape() && is_hc_broadcast_reshape_2d(ins[1])) ||
                (ok1 && ins[0].shape() == a.shape() && is_hc_broadcast_reshape_2d(ins[0]))) {
                out_strides = row_major_strides_for_shape(a.shape());
                return true;
            }
        }
        return false;
    }
    if (op == "AddMM") {
        if (ins.size() < 3) {
            return false;
        }
        if (ins[2].size() < a.size() ||
            (ins[2].shape() == a.shape() && is_row_contiguous_any(ins[2], depth + 1))) {
            out_strides = row_major_strides_for_shape(a.shape());
            return true;
        }
        return false;
    }
    return false;
}

inline bool is_row_contiguous_any(const Array& a, int depth) {
    std::vector<int64_t> strides;
    return synthesize_ple_strides(a, strides, depth) && is_row_major_strides(a, strides);
}

inline bool is_bf16_vec4_aligned_2d(const Array& a, int expected_cols) {
    return a.ndim() == 2 && a.dtype() == mx::bfloat16 && a.shape(0) > 0 &&
           a.shape(1) == expected_cols && expected_cols > 0 && (expected_cols % 4) == 0 &&
           a.size() >= 8 && is_row_contiguous_any(a);
}

inline bool is_vec4_aligned_1d(const Array& a, int expected_len) {
    return a.ndim() == 1 && a.shape(0) == expected_len && expected_len > 0 &&
           (expected_len % 4) == 0 && (a.dtype() == mx::bfloat16 || a.dtype() == mx::float32) &&
           a.size() >= 8 && is_row_contiguous_any(a);
}

inline bool is_conv_weight_vec4_aligned(const Array& a, int expected_channels) {
    return a.ndim() == 3 && a.dtype() == mx::bfloat16 &&
           a.shape(0) == expected_channels && a.shape(1) == 4 && a.shape(2) == 1 &&
           expected_channels > 0 && (expected_channels % 4) == 0 &&
           a.size() >= 8 && is_row_contiguous_any(a);
}

inline std::vector<Array> ple_gate_norm_fused(const Array& hidden, const Array& key_proj,
                                              const Array& values, const Array& nk,
                                              const Array& nq, const Array& nc,
                                              mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_ple_prefill_gate_norm",
        {"hidden", "key_proj", "values", "nk", "nq", "nc", "constants"},
        {"normed", "sig_gate"}, R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        const uint row = threadgroup_position_in_grid.y;
        const uint token = row / 4;
        const uint stream = row % 4;
        const uint lid = thread_index_in_threadgroup;
        const uint col = lid * 4;
        const size_t off = size_t(row) * uint(H) + col;
        const size_t w_off = size_t(stream) * uint(H) + col;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        constexpr uint simds = H / 128;

        const vec<T, 4> hv = vec<T, 4>(*(const device packed_vec<T, 4>*)(hidden + off));
        const vec<T, 4> kv = vec<T, 4>(*(const device packed_vec<T, 4>*)(key_proj + off));
        const vec<W, 4> nkv = vec<W, 4>(*(const device packed_vec<W, 4>*)(nk + w_off));
        const vec<W, 4> nqv = vec<W, 4>(*(const device packed_vec<W, 4>*)(nq + w_off));

        float pk = 0.0f;
        float pq = 0.0f;
        for (uint n = 0; n < 4; ++n) {
            const float fk = float(kv[n]);
            const float fq = float(hv[n]);
            pk = fk * fk + pk;
            pq = fq * fq + pq;
        }
        pk = simd_sum(pk);
        pq = simd_sum(pq);
        threadgroup float s_pk[simds];
        threadgroup float s_pq[simds];
        if (lane == 0) {
            s_pk[sg] = pk;
            s_pq[sg] = pq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float sum_k = simd_sum(lane < simds ? s_pk[lane] : 0.0f);
        const float sum_q = simd_sum(lane < simds ? s_pq[lane] : 0.0f);
        volatile float mean_k = sum_k * constants[0];
        volatile float mean_q = sum_q * constants[0];
        const float inv_k = metal::precise::rsqrt(mean_k + constants[1]);
        const float inv_q = metal::precise::rsqrt(mean_q + constants[1]);

        T acc = T(0);
        for (uint n = 0; n < 4; ++n) {
            const T kn = T((float(kv[n]) * inv_k) * (1.0f + float(nkv[n])));
            const T qn = T((float(hv[n]) * inv_q) * (1.0f + float(nqv[n])));
            const T p = kn * qn;
            acc = p + acc;
        }
        acc = T(simd_sum(float(acc)));
        threadgroup T s_dot[simds];
        if (lane == 0) {
            s_dot[sg] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const T dot_t = T(simd_sum(lane < simds ? float(s_dot[lane]) : 0.0f));

        const T g0 = dot_t / T(constants[2]);
        const T abs_g = metal::abs(g0);
        const T clamped = metal::max(abs_g, T(1e-6f));
        const T sq = T(metal::sqrt(float(clamped)));
        const T sgn = g0 > T(0) ? T(1) : (g0 < T(0) ? T(-1) : (g0 == T(0) ? T(0) : g0));
        const T g1 = sgn * sq;
        const T tail = T(1) / (T(1) + metal::precise::exp(metal::abs(g1)));
        const T sig = g1 < T(0) ? tail : (T(1) - tail);

        if (lid == 0) {
            sig_gate[row] = sig;
        }

        const vec<T, 4> vv = vec<T, 4>(*(const device packed_vec<T, 4>*)(values + size_t(token) * uint(H) + col));
        const vec<W, 4> ncv = vec<W, 4>(*(const device packed_vec<W, 4>*)(nc + w_off));
        vec<T, 4> gv;
        float pg = 0.0f;
        for (uint n = 0; n < 4; ++n) {
            gv[n] = sig * vv[n];
            const float fg = float(gv[n]);
            pg = fg * fg + pg;
        }
        pg = simd_sum(pg);
        if (lane == 0) {
            s_pk[sg] = pg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float sum_g = simd_sum(lane < simds ? s_pk[lane] : 0.0f);
        volatile float mean_g = sum_g * constants[0];
        const float inv_g = metal::precise::rsqrt(mean_g + constants[1]);
        vec<T, 4> out_n;
        for (uint n = 0; n < 4; ++n) {
            out_n[n] = T((float(gv[n]) * inv_g) * (1.0f + float(ncv[n])));
        }
        *(device packed_vec<T, 4>*)(normed + off) = packed_vec<T, 4>(out_n);
        )metal", "", false);
    const int rows = hidden.shape(0);
    const int h = hidden.shape(1) / streams;
    const int tg = h / 4;
    const Array constants({1.0f / static_cast<float>(h), norm_eps, std::sqrt(static_cast<float>(h)),
                           0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
    return kernel({hidden, key_proj, values, nk, nq, nc, constants},
                  {hidden.shape(), {rows, streams}}, {hidden.dtype(), hidden.dtype()},
                  {tg, rows * streams, 1}, {tg, 1, 1},
                  {{"T", hidden.dtype()}, {"W", nk.dtype()}, {"H", h}},
                  std::nullopt, false, stream);
}

inline std::vector<Array> ple_conv_silu_add_fused(const Array& hidden, const Array& normed,
                                                  const Array& history, const Array& cw,
                                                  const Array& values, const Array& sig_gate,
                                                  bool add_residual, mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_ple_prefill_conv_silu_add",
        {"hidden", "normed", "history", "cw", "values", "sig_gate", "n_rows"},
        {"out_x", "next_tail"}, R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        const uint col_vec = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        const uint c0 = col_vec * 4;
        const uint nr = uint(n_rows);
        if (nr < 9u && row < 9u - nr) {
            *(device packed_vec<T, 4>*)(next_tail + size_t(row) * size_t(uint(C)) + size_t(c0)) =
                *(const device packed_vec<T, 4>*)(history + size_t(row + nr) * size_t(uint(C)) + size_t(c0));
        }
        if (row >= nr) return;
        const uint stream = c0 / uint(H);
        const uint h_col = c0 % uint(H);
        const size_t off = size_t(row) * size_t(uint(C)) + size_t(c0);

        vec<T, 4> x_taps[4];
        for (uint tap = 0; tap < 4; ++tap) {
            const uint wr = row + tap * 3;
            const device T* src = wr < 9 ? (history + size_t(wr) * uint(C) + c0)
                                         : (normed + size_t(wr - 9) * uint(C) + c0);
            x_taps[tap] = vec<T, 4>(*(const device packed_vec<T, 4>*)src);
        }
        const vec<T, 4> vv = vec<T, 4>(*(const device packed_vec<T, 4>*)(values + size_t(row) * uint(H) + h_col));
        const T sig = sig_gate[size_t(row) * 4 + stream];

        vec<T, 4> ov;
        if constexpr (ADD_RESIDUAL == 1) {
            const vec<T, 4> hv = vec<T, 4>(*(const device packed_vec<T, 4>*)(hidden + off));
            for (uint i = 0; i < 4; ++i) {
                const uint c = c0 + i;
                const vec<T, 4> w = vec<T, 4>(*(const device packed_vec<T, 4>*)(cw + size_t(c) * 4));
                float acc = 0.0f;
                for (uint tap = 0; tap < 4; ++tap) {
                    acc += float(x_taps[tap][i]) * float(w[tap]);
                }
                const T conv = T(acc);
                const T tail_s = T(1) / (T(1) + metal::precise::exp(metal::abs(conv)));
                const T s = conv < T(0) ? tail_s : (T(1) - tail_s);
                const T silu_v = conv * s;
                const T gated = sig * vv[i];
                const T res = gated + silu_v;
                ov[i] = hv[i] + res;
            }
        } else {
            for (uint i = 0; i < 4; ++i) {
                const uint c = c0 + i;
                const vec<T, 4> w = vec<T, 4>(*(const device packed_vec<T, 4>*)(cw + size_t(c) * 4));
                float acc = 0.0f;
                for (uint tap = 0; tap < 4; ++tap) {
                    acc += float(x_taps[tap][i]) * float(w[tap]);
                }
                const T conv = T(acc);
                const T tail_s = T(1) / (T(1) + metal::precise::exp(metal::abs(conv)));
                const T s = conv < T(0) ? tail_s : (T(1) - tail_s);
                const T silu_v = conv * s;
                const T gated = sig * vv[i];
                ov[i] = gated + silu_v;
            }
        }
        *(device packed_vec<T, 4>*)(out_x + off) = packed_vec<T, 4>(ov);

        if (row + 9u >= nr) {
            const uint tail_r = row + 9u - nr;
            *(device packed_vec<T, 4>*)(next_tail + size_t(tail_r) * size_t(uint(C)) + size_t(c0)) =
                packed_vec<T, 4>(x_taps[3]);
        }
        )metal", "", true);
    const int rows = hidden.shape(0);
    const int c = hidden.shape(1);
    const int h = c / streams;
    const int vec_cols = c / 4;
    const int grid_y = std::max(rows, conv_history);
    return kernel({hidden, normed, history, cw, values, sig_gate, Array(rows)},
                  {hidden.shape(), history.shape()}, {hidden.dtype(), hidden.dtype()},
                  {vec_cols, grid_y, 1}, {std::min(vec_cols, 256), 1, 1},
                  {{"T", hidden.dtype()}, {"H", h}, {"C", c},
                   {"ADD_RESIDUAL", add_residual ? 1 : 0}},
                  std::nullopt, false, stream);
}

// Single-pass fused PLE for up to 3 rows where all prior conv taps stay inside history.
inline std::vector<Array> ple_short_single_pass(const Array& hidden, const Array& key_proj,
                                                const Array& values, const Array& history,
                                                const Array& nk, const Array& nq,
                                                const Array& nc, const Array& cw,
                                                bool add_residual,
                                                mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_ple_short_single_pass",
        {"hidden", "key_proj", "values", "history", "nk", "nq", "nc", "cw", "constants"},
        {"out_x", "next_tail"}, R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        const uint row = threadgroup_position_in_grid.y;
        const uint token = row / 4;
        const uint stream = row % 4;
        const uint lid = thread_index_in_threadgroup;
        const uint col = lid * 4;
        const uint c0 = stream * uint(H) + col;
        const size_t off = size_t(token) * size_t(uint(4 * H)) + size_t(c0);
        const size_t w_off = size_t(c0);
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        constexpr uint simds = H / 128;

        const vec<T, 4> hv = vec<T, 4>(*(const device packed_vec<T, 4>*)(hidden + off));
        const vec<T, 4> kv = vec<T, 4>(*(const device packed_vec<T, 4>*)(key_proj + off));
        const vec<W, 4> nkv = vec<W, 4>(*(const device packed_vec<W, 4>*)(nk + w_off));
        const vec<W, 4> nqv = vec<W, 4>(*(const device packed_vec<W, 4>*)(nq + w_off));

        float pk = 0.0f;
        float pq = 0.0f;
        for (uint n = 0; n < 4; ++n) {
            const float fk = float(kv[n]);
            const float fq = float(hv[n]);
            pk = fk * fk + pk;
            pq = fq * fq + pq;
        }
        pk = simd_sum(pk);
        pq = simd_sum(pq);
        threadgroup float s_pk[simds];
        threadgroup float s_pq[simds];
        if (lane == 0) {
            s_pk[sg] = pk;
            s_pq[sg] = pq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float sum_k = simd_sum(lane < simds ? s_pk[lane] : 0.0f);
        const float sum_q = simd_sum(lane < simds ? s_pq[lane] : 0.0f);
        volatile float mean_k = sum_k * constants[0];
        volatile float mean_q = sum_q * constants[0];
        const float inv_k = metal::precise::rsqrt(mean_k + constants[1]);
        const float inv_q = metal::precise::rsqrt(mean_q + constants[1]);

        T acc = T(0);
        for (uint n = 0; n < 4; ++n) {
            const T kn = T((float(kv[n]) * inv_k) * (1.0f + float(nkv[n])));
            const T qn = T((float(hv[n]) * inv_q) * (1.0f + float(nqv[n])));
            const T p = kn * qn;
            acc = p + acc;
        }
        acc = T(simd_sum(float(acc)));
        threadgroup T s_dot[simds];
        if (lane == 0) {
            s_dot[sg] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const T dot_t = T(simd_sum(lane < simds ? float(s_dot[lane]) : 0.0f));

        const T g0 = dot_t / T(constants[2]);
        const T abs_g = metal::abs(g0);
        const T clamped = metal::max(abs_g, T(1e-6f));
        const T sq = T(metal::sqrt(float(clamped)));
        const T sgn = g0 > T(0) ? T(1) : (g0 < T(0) ? T(-1) : (g0 == T(0) ? T(0) : g0));
        const T g1 = sgn * sq;
        const T tail = T(1) / (T(1) + metal::precise::exp(metal::abs(g1)));
        const T sig = g1 < T(0) ? tail : (T(1) - tail);

        const vec<T, 4> vv = vec<T, 4>(*(const device packed_vec<T, 4>*)(values + size_t(token) * uint(H) + col));
        const vec<W, 4> ncv = vec<W, 4>(*(const device packed_vec<W, 4>*)(nc + w_off));
        vec<T, 4> gv;
        float pg = 0.0f;
        for (uint n = 0; n < 4; ++n) {
            gv[n] = sig * vv[n];
            const float fg = float(gv[n]);
            pg = fg * fg + pg;
        }
        pg = simd_sum(pg);
        if (lane == 0) {
            s_pk[sg] = pg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float sum_g = simd_sum(lane < simds ? s_pk[lane] : 0.0f);
        volatile float mean_g = sum_g * constants[0];
        const float inv_g = metal::precise::rsqrt(mean_g + constants[1]);
        vec<T, 4> out_n;
        for (uint n = 0; n < 4; ++n) {
            out_n[n] = T((float(gv[n]) * inv_g) * (1.0f + float(ncv[n])));
        }

        vec<T, 4> x_taps[4];
        for (uint tap = 0; tap < 3; ++tap) {
            const uint wr = token + tap * 3;
            x_taps[tap] = vec<T, 4>(*(const device packed_vec<T, 4>*)(
                history + size_t(wr) * size_t(uint(4 * H)) + size_t(c0)));
        }
        x_taps[3] = out_n;

        vec<T, 4> ov;
        for (uint i = 0; i < 4; ++i) {
            const uint c = c0 + i;
            const vec<T, 4> w = vec<T, 4>(*(const device packed_vec<T, 4>*)(cw + size_t(c) * 4));
            float cacc = 0.0f;
            for (uint tap = 0; tap < 4; ++tap) {
                cacc += float(x_taps[tap][i]) * float(w[tap]);
            }
            const T conv = T(cacc);
            const T tail_s = T(1) / (T(1) + metal::precise::exp(metal::abs(conv)));
            const T s = conv < T(0) ? tail_s : (T(1) - tail_s);
            const T silu_v = conv * s;
            const T res = gv[i] + silu_v;
            ov[i] = (ADD_RESIDUAL == 1) ? (hv[i] + res) : res;
        }
        *(device packed_vec<T, 4>*)(out_x + off) = packed_vec<T, 4>(ov);

        const uint tail_r = token + 9u - uint(NR);
        *(device packed_vec<T, 4>*)(next_tail + size_t(tail_r) * size_t(uint(4 * H)) + size_t(c0)) =
            packed_vec<T, 4>(out_n);
        if (token == 0u) {
            for (uint r = 0; r < 9u - uint(NR); ++r) {
                *(device packed_vec<T, 4>*)(next_tail + size_t(r) * size_t(uint(4 * H)) + size_t(c0)) =
                    *(const device packed_vec<T, 4>*)(
                        history + size_t(r + uint(NR)) * size_t(uint(4 * H)) + size_t(c0));
            }
        }
        )metal", "", false);
    const int rows = hidden.shape(0);
    const int h = hidden.shape(1) / streams;
    const int tg = h / 4;
    const Array constants({1.0f / static_cast<float>(h), norm_eps, std::sqrt(static_cast<float>(h)),
                           0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
    return kernel({hidden, key_proj, values, history, nk, nq, nc, cw, constants},
                  {hidden.shape(), history.shape()}, {hidden.dtype(), hidden.dtype()},
                  {tg, rows * streams, 1}, {tg, 1, 1},
                  {{"T", hidden.dtype()}, {"W", nk.dtype()}, {"H", h}, {"NR", rows},
                   {"ADD_RESIDUAL", add_residual ? 1 : 0}},
                  std::nullopt, false, stream);
}

inline bool prefill_fuse_probe(int h, mx::Dtype weight_dtype) {
    try {
        const auto stream = vf::new_stream(mx::Device::gpu);
        const int width = h * streams;
        auto sample = [&](const mx::Shape& shape, uint32_t seed, float scale, mx::Dtype dtype) {
            return mx::astype(
                mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed), stream),
                dtype, stream);
        };
        const auto nk = sample({width}, 6104u + h, 0.25f, weight_dtype);
        const auto nq = sample({width}, 6105u + h, 0.25f, weight_dtype);
        const auto nc = sample({width}, 6106u + h, 0.25f, weight_dtype);
        const auto hist = sample({conv_history, width}, 6107u + h, 0.5f, mx::bfloat16);
        const auto cw = sample({width, 4, 1}, 6108u + h, 0.25f, mx::bfloat16);

        auto same = [&](const Array& a, const Array& b) {
            return mx::array_equal(mx::view(a, mx::uint16, stream),
                                   mx::view(b, mx::uint16, stream), false, stream).item<bool>();
        };

        for (int rows : {1, 16}) {
            const uint32_t row_seed = static_cast<uint32_t>(rows * 31);
            const auto hidden = sample({rows, width}, 6101u + h + row_seed, 1.5f, mx::bfloat16);
            const auto key_proj = sample({rows, width}, 6102u + h + row_seed, 1.5f, mx::bfloat16);
            const auto values = sample({rows, h}, 6103u + h + row_seed, 1.2f, mx::bfloat16);

            auto keys = grouped_rms_stock(key_proj, nk, stream);
            auto queries = grouped_rms_stock(hidden, nq, stream);
            auto sim = mx::reshape(mx::multiply(keys, queries, stream), {rows, streams, h}, stream);
            auto gate = mx::sum(sim, -1, true, stream);
            gate = mx::divide(gate, Array(std::sqrt(static_cast<float>(h)), gate.dtype()), stream);
            gate = mx::multiply(mx::sign(gate, stream),
                                mx::sqrt(mx::maximum(mx::abs(gate, stream), Array(1e-6f, gate.dtype()), stream),
                                         stream),
                                stream);
            auto gated = mx::reshape(mx::multiply(mx::sigmoid(gate, stream),
                                                  mx::expand_dims(values, 1, stream), stream),
                                     hidden.shape(), stream);
            auto normed_ref = grouped_rms_stock(gated, nc, stream);
            auto window = mx::concatenate({hist, normed_ref}, 0, stream);
            auto conv = mx::reshape(
                mx::conv1d(mx::expand_dims(window, 0, stream), cw, 1, 0, dilation, width, stream),
                hidden.shape(), stream);
            auto delta_ref = mx::add(gated, mx::multiply(conv, mx::sigmoid(conv, stream), stream), stream);
            auto sum_ref = mx::add(hidden, delta_ref, stream);
            auto tail_ref = mx::contiguous(mx::slice(window, {rows, 0}, {rows + conv_history, width}, stream),
                                           false, stream);

            auto s1 = ple_gate_norm_fused(hidden, key_proj, values, nk, nq, nc, stream);
            auto s2_delta = ple_conv_silu_add_fused(hidden, s1[0], hist, cw, values, s1[1], false, stream);
            auto s2_sum = ple_conv_silu_add_fused(hidden, s1[0], hist, cw, values, s1[1], true, stream);
            if (!same(s2_delta[0], delta_ref) || !same(s2_delta[1], tail_ref) ||
                !same(s2_sum[0], sum_ref) || !same(s2_sum[1], tail_ref)) {
                return false;
            }
        }
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

inline bool short_single_pass_probe(int h, mx::Dtype weight_dtype) {
    try {
        const auto stream = vf::new_stream(mx::Device::gpu);
        const int width = h * streams;
        auto sample = [&](const mx::Shape& shape, uint32_t seed, float scale, mx::Dtype dtype) {
            return mx::astype(
                mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed), stream),
                dtype, stream);
        };
        const auto nk = sample({width}, 6204u + h, 0.25f, weight_dtype);
        const auto nq = sample({width}, 6205u + h, 0.25f, weight_dtype);
        const auto nc = sample({width}, 6206u + h, 0.25f, weight_dtype);
        const auto hist = sample({conv_history, width}, 6207u + h, 0.5f, mx::bfloat16);
        const auto cw = sample({width, 4, 1}, 6208u + h, 0.25f, mx::bfloat16);

        auto same = [&](const Array& a, const Array& b) {
            return mx::array_equal(mx::view(a, mx::uint16, stream),
                                   mx::view(b, mx::uint16, stream), false, stream).item<bool>();
        };

        for (int rows : {1, 2, 3}) {
            const uint32_t row_seed = static_cast<uint32_t>(rows * 31);
            const auto hidden = sample({rows, width}, 6201u + h + row_seed, 1.5f, mx::bfloat16);
            const auto key_proj = sample({rows, width}, 6202u + h + row_seed, 1.5f, mx::bfloat16);
            const auto values = sample({rows, h}, 6203u + h + row_seed, 1.2f, mx::bfloat16);

            auto keys = grouped_rms_stock(key_proj, nk, stream);
            auto queries = grouped_rms_stock(hidden, nq, stream);
            auto sim = mx::reshape(mx::multiply(keys, queries, stream), {rows, streams, h}, stream);
            auto gate = mx::sum(sim, -1, true, stream);
            gate = mx::divide(gate, Array(std::sqrt(static_cast<float>(h)), gate.dtype()), stream);
            gate = mx::multiply(mx::sign(gate, stream),
                                mx::sqrt(mx::maximum(mx::abs(gate, stream), Array(1e-6f, gate.dtype()), stream),
                                         stream),
                                stream);
            auto gated = mx::reshape(mx::multiply(mx::sigmoid(gate, stream),
                                                  mx::expand_dims(values, 1, stream), stream),
                                     hidden.shape(), stream);
            auto normed_ref = grouped_rms_stock(gated, nc, stream);
            auto window = mx::concatenate({hist, normed_ref}, 0, stream);
            auto conv = mx::reshape(
                mx::conv1d(mx::expand_dims(window, 0, stream), cw, 1, 0, dilation, width, stream),
                hidden.shape(), stream);
            auto delta_ref = mx::add(gated, mx::multiply(conv, mx::sigmoid(conv, stream), stream), stream);
            auto sum_ref = mx::add(hidden, delta_ref, stream);
            auto tail_ref = mx::contiguous(mx::slice(window, {rows, 0}, {rows + conv_history, width}, stream),
                                           false, stream);

            auto sp_delta = ple_short_single_pass(hidden, key_proj, values, hist, nk, nq, nc, cw,
                                                  false, stream);
            auto sp_sum = ple_short_single_pass(hidden, key_proj, values, hist, nk, nq, nc, cw,
                                                true, stream);
            if (!same(sp_delta[0], delta_ref) || !same(sp_delta[1], tail_ref) ||
                !same(sp_sum[0], sum_ref) || !same(sp_sum[1], tail_ref)) {
                return false;
            }
        }
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

inline bool short_single_pass_qualified(int h, mx::Dtype weight_dtype) {
    if (h == 2048) {
        if (weight_dtype == mx::float32) {
            static const bool ok = short_single_pass_probe(2048, mx::float32);
            return ok;
        }
        if (weight_dtype == mx::bfloat16) {
            static const bool ok = short_single_pass_probe(2048, mx::bfloat16);
            return ok;
        }
        return false;
    }
    if (h == 2560) {
        if (weight_dtype == mx::float32) {
            static const bool ok = short_single_pass_probe(2560, mx::float32);
            return ok;
        }
        if (weight_dtype == mx::bfloat16) {
            static const bool ok = short_single_pass_probe(2560, mx::bfloat16);
            return ok;
        }
    }
    return false;
}

inline bool prefill_fuse_qualified(int h, mx::Dtype weight_dtype) {
    if (h == 2048) {
        if (weight_dtype == mx::float32) {
            static const bool ok = prefill_fuse_probe(2048, mx::float32);
            return ok;
        }
        if (weight_dtype == mx::bfloat16) {
            static const bool ok = prefill_fuse_probe(2048, mx::bfloat16);
            return ok;
        }
        return false;
    }
    if (h == 2560) {
        if (weight_dtype == mx::float32) {
            static const bool ok = prefill_fuse_probe(2560, mx::float32);
            return ok;
        }
        if (weight_dtype == mx::bfloat16) {
            static const bool ok = prefill_fuse_probe(2560, mx::bfloat16);
            return ok;
        }
    }
    return false;
}

inline Array apply(const Weights& weights, const std::string& prefix, const Array& hidden,
                   const Array& key_proj, const Array& values, PleCache& cache,
                   const std::array<uint32_t, 2>& token_history, bool add_residual = false) {
    const int tokens = hidden.shape(0);
    const int channels = hidden.shape(1);
    const int hidden_size = channels / streams;
    const auto& norm_key = weights.get(prefix + "norm_key.weight");
    const auto& norm_query = weights.get(prefix + "norm_query.weight");
    const auto& norm_conv = weights.get(prefix + "norm_conv.weight");
    const auto& conv_weight = weights.get(prefix + "conv1d.weight");

    if (tokens >= 1 && (hidden_size == 2048 || hidden_size == 2560) &&
        channels == hidden_size * streams && prefill_fuse_enabled() &&
        key_proj.ndim() == 2 && key_proj.shape(0) == tokens &&
        values.ndim() == 2 && values.shape(0) == tokens &&
        norm_key.dtype() == norm_query.dtype() && norm_key.dtype() == norm_conv.dtype() &&
        is_bf16_vec4_aligned_2d(hidden, channels) &&
        is_bf16_vec4_aligned_2d(key_proj, channels) &&
        is_bf16_vec4_aligned_2d(values, hidden_size) &&
        is_vec4_aligned_1d(norm_key, channels) &&
        is_vec4_aligned_1d(norm_query, channels) &&
        is_vec4_aligned_1d(norm_conv, channels) &&
        is_conv_weight_vec4_aligned(conv_weight, channels) &&
        (!cache.conv_tail ||
         (cache.conv_tail->shape() == mx::Shape{conv_history, channels} &&
          is_bf16_vec4_aligned_2d(*cache.conv_tail, channels)))) {
        const bool use_short = tokens <= 3 && short_single_pass_enabled() &&
                               short_single_pass_qualified(hidden_size, norm_key.dtype());
        if (use_short || prefill_fuse_qualified(hidden_size, norm_key.dtype())) {
            auto history = cache.conv_tail ? *cache.conv_tail
                                           : mx::zeros({conv_history, channels}, hidden.dtype());
            if (use_short) {
                auto sp = ple_short_single_pass(hidden, key_proj, values, history, norm_key, norm_query,
                                                norm_conv, conv_weight, add_residual);
                cache.conv_tail = std::move(sp[1]);
                cache.token_history = token_history;
                ++prefill_fuse_calls;
                short_single_pass_calls.fetch_add(1, std::memory_order_relaxed);
                return std::move(sp[0]);
            }
            auto s1 = ple_gate_norm_fused(hidden, key_proj, values, norm_key, norm_query, norm_conv);
            auto s2 = ple_conv_silu_add_fused(hidden, s1[0], history, conv_weight, values, s1[1],
                                              add_residual);
            cache.conv_tail = std::move(s2[1]);
            cache.token_history = token_history;
            ++prefill_fuse_calls;
            return std::move(s2[0]);
        }
    }

    auto [gated, normed] = [&] {
        if (flash_compile_island::enabled() &&
            flash_compile_island::supported(hidden, key_proj, values, norm_key, norm_query, norm_conv)) {
            return flash_compile_island::ple_gate(hidden, key_proj, values, norm_key, norm_query, norm_conv);
        }
        auto keys = grouped_rms(key_proj, norm_key);
        auto queries = grouped_rms(hidden, norm_query);
        auto similarity = mx::reshape(keys * queries, {tokens, streams, hidden_size});
        auto gate = mx::sum(similarity, -1, true);
        // Keep the gate scalars in the activation dtype, as in the MLX reference.
        gate = gate / Array(std::sqrt(static_cast<float>(hidden_size)), gate.dtype());
        gate = mx::sign(gate) * mx::sqrt(mx::maximum(mx::abs(gate), Array(1e-6f, gate.dtype())));
        auto gated = mx::reshape(mx::sigmoid(gate) * mx::expand_dims(values, 1), hidden.shape());
        auto normed = grouped_rms(gated, norm_conv);
        return std::pair{std::move(gated), std::move(normed)};
    }();
    auto history = cache.conv_tail ? *cache.conv_tail
                                   : mx::zeros({conv_history, channels}, normed.dtype());
    auto window = mx::concatenate({history, normed}, 0);
    auto convolved = mx::conv1d(mx::expand_dims(window, 0), conv_weight,
                                1, 0, dilation, channels);
    convolved = mx::reshape(convolved, hidden.shape());
    auto result = gated + convolved * mx::sigmoid(convolved);
    cache.conv_tail = mx::contiguous(
        mx::slice(window, {tokens, 0}, {tokens + conv_history, channels}));
    cache.token_history = token_history;
    return add_residual ? hidden + result : result;
}

}  // namespace ple_detail

inline Array ple(const Weights& weights, const std::string& layer_prefix,
                 const Array& hidden, std::span<const uint32_t> token_ids,
                 uint32_t eos_id, PleCache& cache,
                 const ple_detail::MappedSource& source, bool decoding,
                 bool add_residual = false) {
    using namespace ple_detail;
    if (hidden.ndim() != 2 ||
        (hidden.shape(1) != channels && hidden.shape(1) != 2048 * streams) ||
        static_cast<std::size_t>(hidden.shape(0)) != token_ids.size() ||
        token_ids.size() > std::numeric_limits<int32_t>::max() / heads) {
        throw std::invalid_argument("invalid PLE input shape or token count");
    }
    if (token_ids.empty()) {
        return hidden;
    }

    const auto prefix = layer_prefix + ".ple.";
    auto step = prepare(weights, prefix, token_ids, eos_id, cache, source, decoding);
    auto keys = weights.linear(step.embedded, prefix + "key_proj");
    auto values = weights.linear(step.embedded, prefix + "value_proj");
    return apply(weights, prefix, hidden, keys, values, cache, step.token_history, add_residual);
}

}  // namespace vf
