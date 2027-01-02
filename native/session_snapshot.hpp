#pragma once

// Session snapshots for the context store.
//
// A snapshot of a session at token length L is a chain of block records and one anchor
// record. Block k holds the rows that tokens [256 k, 256 k + 256) added to every
// append-only buffer: attention K/V, the pooled index bank, GLM latent rows and pools, and
// the MTP head caches, which trail the trunk by one row. The anchor holds everything else
// at L: recurrent states, convolution tails, unfinished index and pool blocks, PLE token
// history, Q/K scales, logical lengths and the MTP head inputs. A block depends only on
// its token prefix, so sessions that share a prefix share its blocks.
//
// Import rebuilds every buffer from these bytes into a reset session. The restored session
// then holds the same bits as the session that wrote the snapshot, so later chunks give the
// same outputs when they run at the same boundaries. Buffers keep their capacity up to
// the importing session's lease when one applies. Derived state (the FP32 index mirror, PLE
// hash tables, fused expert bindings) is rebuilt on demand and is not stored.
//
// Record layout (little endian):
//   block   u32 magic, u32 version, u64 end, then one entry per row field:
//           u8 present [u8 dtype, u8 rank, i32 shape[rank], row bytes]
//           QSA blocks add u32 hot bytes and u32 cell count after the end.
//           The hot fields end with zero padding to 16 KiB. Then each trunk layer
//           stores eight consecutive 64 KiB cells in token order, K then V.
//   anchor  u32 magic, u32 version, u64 length, then the walk in order:
//           'R' u8 present, i32 rows, i32 capacity, i32 mode   (row field)
//           'S' u8 present [u8 dtype, u8 rank, i32 shape[rank], bytes]   (state array)
//           'V' i64 value
//           One i32 saved row capacity per trunk QSA layer follows the walk.

#include "attention.hpp"
#include "bailing_snapshot.hpp"
#include "deepseek41.hpp"
#include "glm53.hpp"
#include "inkling2_snapshot.hpp"
#include "ple.hpp"
#include "qwen35.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <cstdint>
#include <cstring>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace vf::snapshot {

using Dtype = mx::Dtype;

inline constexpr int64_t block_tokens = 256;
inline constexpr uint32_t block_magic = 0x42534656;   // "VFSB"
inline constexpr uint32_t anchor_magic = 0x41534656;  // "VFSA"
inline constexpr uint32_t version = 3;
inline constexpr size_t hot_alignment = 16384;
static_assert(block_tokens == qsa_paged::pages_per_block * qsa_paged::page_rows);
static_assert(qsa_paged::cell_bytes == 65536);

template<class Sink>
void export_deepseek(dsv41::Session& state, const dsv41::Model& model,
                     const dsv41::SnapshotIdentity& identity, uint64_t length,
                     std::span<const uint64_t> ends, bool anchor, Sink&& sink) {
    if (state.is_multimodal()) {
        throw std::invalid_argument("DeepSeek multimodal sessions cannot export snapshots");
    }
    if (static_cast<uint64_t>(state.cursor) != length) {
        throw std::invalid_argument("DeepSeek snapshot length mismatch");
    }
    if (anchor && state.cone.active) {
        dsv41::flush_cone_tail(model, state, precision::exact);
    }
    dsv41::prepare_export_eval(state);
    for (uint64_t end : ends) {
        if (!end || end > length || end % dsv41::kSnapshotBlockTokens) {
            throw std::invalid_argument("invalid DeepSeek snapshot block end");
        }
        auto record = dsv41::export_block(state, identity, static_cast<int>(end));
        if (!sink(false, end, record, 0)) {
            return;
        }
    }
    if (anchor) {
        auto record = dsv41::export_anchor(state, identity);
        sink(true, length, record, 0);
    }
}

template<class Sink>
void export_bailing(const bailing::BailingSession& state,
                    const bailing::SnapshotIdentity& identity, uint64_t length,
                    std::span<const uint64_t> ends, bool anchor, Sink&& sink) {
    if (static_cast<uint64_t>(state.position()) != length) {
        throw std::invalid_argument("Bailing snapshot length mismatch");
    }
    for (uint64_t end : ends) {
        if (!end || end > length || end % bailing::kSnapshotBlockTokens) {
            throw std::invalid_argument("invalid Bailing snapshot block end");
        }
        auto record = bailing::export_block(state, identity, static_cast<int>(end));
        if (!sink(false, end, record, 0)) {
            return;
        }
    }
    if (anchor) {
        auto record = bailing::export_anchor(state, identity);
        sink(true, length, record, 0);
    }
}

template<class Sink>
void export_inkling2(const inkling2::Inkling2Session& state,
                     const inkling2::SnapshotIdentity& identity, uint64_t length,
                     std::span<const uint64_t> ends, bool anchor, Sink&& sink) {
    if (static_cast<uint64_t>(state.position()) != length) {
        throw std::invalid_argument("Inkling2 snapshot length mismatch");
    }
    for (uint64_t end : ends) {
        if (!end || end > length || end % inkling2::kSnapshotBlockTokens) {
            throw std::invalid_argument("invalid Inkling2 snapshot block end");
        }
        auto record = inkling2::export_block(state, identity, static_cast<int>(end));
        if (!sink(false, end, record, 0)) {
            return;
        }
    }
    if (anchor) {
        auto record = inkling2::export_anchor(state, identity);
        sink(true, length, record, 0);
    }
}

inline void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::invalid_argument("session snapshot: " + message);
    }
}

// Token count t maps to floor((t + offset) / stride) rows, and never below zero.
struct RowMap {
    int stride = 1;
    int offset = 0;

    int rows(int64_t tokens) const {
        const int64_t shifted = tokens + offset;
        return shifted <= 0 ? 0 : static_cast<int>(shifted / stride);
    }

    RowMap pooled(int width) const { return {stride * width, offset}; }
};

// One append-only buffer. `storage` holds `count` logical rows along `axis` and may hold
// spare capacity past them. `install` rebuilds the buffer from its logical rows at the
// recorded capacity. `mode` is a storage choice the anchor keeps for it.
struct Rows {
    std::optional<Array> storage;
    int count = 0;
    int axis = 0;
    RowMap map;
    int mode = 0;
    std::function<void(std::optional<Array>, int count, int capacity, int mode)> install;
};

inline const std::array<Dtype, 14>& dtypes() {
    static const std::array<Dtype, 14> table{
        mx::bool_, mx::uint8, mx::uint16, mx::uint32, mx::uint64, mx::int8, mx::int16,
        mx::int32, mx::int64, mx::float16, mx::float32, mx::float64, mx::bfloat16, mx::complex64};
    return table;
}

inline uint8_t dtype_code(Dtype dtype) {
    for (size_t i = 0; i < dtypes().size(); ++i) {
        if (dtypes()[i] == dtype) {
            return static_cast<uint8_t>(i);
        }
    }
    throw std::invalid_argument("session snapshot: unknown dtype");
}

inline Dtype dtype_from(uint8_t code) {
    require(code < dtypes().size(), "unknown dtype code");
    return dtypes()[code];
}

inline size_t elements(const mx::Shape& shape) {
    size_t total = 1;
    for (const auto dim : shape) {
        total *= static_cast<size_t>(dim);
    }
    return total;
}

// Product of the dimensions before and after `axis`.
inline std::pair<size_t, size_t> split(const mx::Shape& shape, int axis) {
    size_t outer = 1;
    size_t inner = 1;
    for (int i = 0; i < static_cast<int>(shape.size()); ++i) {
        if (i < axis) {
            outer *= static_cast<size_t>(shape[i]);
        } else if (i > axis) {
            inner *= static_cast<size_t>(shape[i]);
        }
    }
    return {outer, inner};
}

// An evaluated row-contiguous array, so its rows can be read through its data pointer.
inline Array readable(const Array& value) {
    if (value.is_available() && value.flags().row_contiguous) {
        return value;
    }
    auto out = mx::contiguous(value);
    mx::eval(out);
    if (!out.flags().row_contiguous) {
        out = mx::contiguous(out);
        mx::eval(out);
        require(out.flags().row_contiguous, "snapshot array is not row contiguous");
    }
    return out;
}

// A new array of `shape` whose bytes are written by the caller before first use.
inline Array host_array(const mx::Shape& shape, Dtype dtype, const std::function<void(uint8_t*)>& fill) {
    const size_t bytes = elements(shape) * dtype.size();
    auto data = mx::allocator::malloc(std::max<size_t>(bytes, 1));
    fill(static_cast<uint8_t*>(data.buffer().raw_ptr()));
    return Array(std::move(data), shape, dtype);
}

// A buffer of `capacity` rows along `axis` whose first rows are `rows` and the rest zero,
// as the append paths grow their buffers.
inline Array grown(const Array& rows, int axis, int capacity) {
    auto shape = rows.shape();
    if (shape[axis] == capacity) {
        return rows;
    }
    shape[axis] = capacity;
    mx::Shape start(shape.size(), 0);
    return mx::slice_update(mx::zeros(shape, rows.dtype()), rows, start, rows.shape());
}

class Writer {
public:
    template<class T>
    void put(T value) {
        const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
        out_.insert(out_.end(), bytes, bytes + sizeof(T));
    }

    void reserve(size_t capacity) { out_.reserve(capacity); }

    void bytes(const uint8_t* data, size_t size) { out_.insert(out_.end(), data, data + size); }

    void header(Dtype dtype, const mx::Shape& shape) {
        put<uint8_t>(dtype_code(dtype));
        put<uint8_t>(static_cast<uint8_t>(shape.size()));
        for (const auto dim : shape) {
            put<int32_t>(dim);
        }
    }

    void array(const Array& value) {
        const auto ready = readable(value);
        header(ready.dtype(), ready.shape());
        bytes(ready.data<uint8_t>(), ready.nbytes());
    }

    std::vector<uint8_t>& data() { return out_; }

private:
    std::vector<uint8_t> out_;
};

class Reader {
public:
    explicit Reader(std::span<const uint8_t> data) : data_(data) {}

    template<class T>
    T get() {
        T value;
        std::memcpy(&value, take(sizeof(T)), sizeof(T));
        return value;
    }

    const uint8_t* take(size_t size) {
        require(size <= data_.size() - at_, "record is truncated");
        const auto* out = data_.data() + at_;
        at_ += size;
        return out;
    }

    std::pair<Dtype, mx::Shape> header() {
        const auto dtype = dtype_from(get<uint8_t>());
        const int rank = get<uint8_t>();
        mx::Shape shape;
        for (int i = 0; i < rank; ++i) {
            const auto dim = get<int32_t>();
            require(dim >= 0, "negative dimension");
            shape.push_back(dim);
        }
        return {dtype, shape};
    }

    Array array() {
        const auto [dtype, shape] = header();
        const size_t size = elements(shape) * dtype.size();
        const auto* source = take(size);
        return host_array(shape, dtype, [&](uint8_t* out) { std::memcpy(out, source, size); });
    }

    size_t remaining() const { return data_.size() - at_; }
    bool done() const { return remaining() == 0; }

private:
    std::span<const uint8_t> data_;
    size_t at_ = 0;
};

// ---------------------------------------------------------------------------------------
// The walk lists every field of a session in one fixed order. Export, layout and import
// all use it, so the three always agree.

template<class Op>
void scalar(Op& op, auto& field) {
    int64_t value = static_cast<int64_t>(field);
    op.value(value);
    field = static_cast<std::remove_reference_t<decltype(field)>>(value);
}

template<class Op>
void optional_token(Op& op, std::optional<uint32_t>& field) {
    int64_t value = field ? static_cast<int64_t>(*field) : -1;
    op.value(value);
    field = value < 0 ? std::nullopt : std::optional<uint32_t>(static_cast<uint32_t>(value));
}

// K/V buffers whose logical rows sit along axis 1 ([heads, rows, dim]).
inline Rows kv_rows(std::optional<Array>& buffer, int length, RowMap map) {
    return {buffer, length, 1, map, 0, [&buffer](std::optional<Array> rows, int, int capacity, int) {
                buffer = rows ? std::optional(grown(*rows, 1, capacity)) : std::nullopt;
            }};
}

template<class Op>
void attention(Op& op, AttentionCache& cache, RowMap map, bool cold = false) {
    if (!cold) {
        op.rows(kv_rows(cache.keys, cache.kv_length, map));
        op.rows(kv_rows(cache.values, cache.kv_length, map));
    }
    scalar(op, cache.kv_length);

    // The index bank is either padded (index_bank_rows active rows) or exact (zero).
    using attention_detail::block_size;
    const int index_rows = cache.index_keys
        ? (cache.index_bank_rows ? cache.index_bank_rows : static_cast<int>(cache.index_keys->shape(0)))
        : 0;
    op.rows({cache.index_keys, index_rows, 0, map.pooled(block_size), cache.index_bank_rows != 0 ? 1 : 0,
             [&cache](std::optional<Array> rows, int count, int capacity, int padded) {
                 cache.index_keys_f32.reset();
                 cache.index_f32_rows = 0;
                 cache.index_keys = rows ? std::optional(grown(*rows, 0, capacity)) : std::nullopt;
                 cache.index_bank_rows = rows && padded ? count : 0;
             }});

    op.state(cache.conv_tail);
    op.state(cache.recurrent);
    op.state(cache.index_tail);
    op.state(cache.index_tail_positions);
    bool scales = cache.qk_scales.has_value();
    scalar(op, scales);
    std::array<std::optional<Array>, 3> parts;
    if (cache.qk_scales) {
        for (size_t i = 0; i < parts.size(); ++i) {
            parts[i] = (*cache.qk_scales)[i];
        }
    }
    for (auto& part : parts) {
        op.state(part);
    }
    if (!scales) {
        cache.qk_scales.reset();
    } else {
        require(parts[0] && parts[1] && parts[2], "incomplete Q/K scales");
        cache.qk_scales = flash_qk_prep::Scales{*parts[0], *parts[1], *parts[2]};
    }
}

// PLE reads its hash tables on first use and starts the token history at EOS then. A
// restored history needs the tables first, so the first use keeps it.
template<class Op>
void ple(Op& op, PleCache& cache, const std::function<ple_detail::HashTables()>& tables) {
    bool read = cache.hash_tables.has_value();
    scalar(op, read);
    if (read && !cache.hash_tables) {
        cache.hash_tables = tables();
    }
    scalar(op, cache.token_history[0]);
    scalar(op, cache.token_history[1]);
    op.state(cache.conv_tail);
}

template<class Op>
void dense(Op& op, qwen35::Cache& cache, RowMap map) {
    attention(op, cache.delta, map);
    bool rot4 = cache.rot4.has_value();
    scalar(op, rot4);
    if (rot4 && !cache.rot4) {
        cache.keys.reset();
        cache.values.reset();
        cache.rot4.emplace();
    } else if (!rot4 && cache.rot4) {
        cache.rot4.reset();
    }
    const int bf16_rows = rot4 ? 0 : cache.length;
    const int rot_rows = rot4 ? std::max(0, cache.length - qwen27_rot4_kv::kSinkTokens) : 0;
    const RowMap rot_map{map.stride, map.offset - qwen27_rot4_kv::kSinkTokens};
    op.rows(kv_rows(cache.keys, bf16_rows, map));
    op.rows(kv_rows(cache.values, bf16_rows, map));
    std::optional<Array> empty;
    auto& sink_k = cache.rot4 ? cache.rot4->sink_keys : empty;
    auto& sink_v = cache.rot4 ? cache.rot4->sink_values : empty;
    auto& kp = cache.rot4 ? cache.rot4->k_packed : empty;
    auto& ks = cache.rot4 ? cache.rot4->k_scale : empty;
    auto& vp = cache.rot4 ? cache.rot4->v_packed : empty;
    auto& vs = cache.rot4 ? cache.rot4->v_scale : empty;
    op.state(sink_k);
    op.state(sink_v);
    op.rows(kv_rows(kp, rot_rows, rot_map));
    op.rows(kv_rows(ks, rot_rows, rot_map));
    op.rows(kv_rows(vp, rot_rows, rot_map));
    op.rows(kv_rows(vs, rot_rows, rot_map));
    scalar(op, cache.length);
}

inline Rows glm_rows(glm53::Rows& rows, RowMap map) {
    return {rows.storage(), rows.size(), 0, map, rows.float32_backing() ? 1 : 0,
            [&rows](std::optional<Array> data, int count, int capacity, int float32) {
                rows.assign(data ? std::optional(grown(*data, 0, capacity)) : std::nullopt, count, float32 != 0);
            }};
}

template<class Op>
void glm(Op& op, glm53::Cache& cache, RowMap map) {
    op.rows(glm_rows(cache.latent, map));
    op.rows(glm_rows(cache.pools, map.pooled(glm53::pool_width)));
    op.state(cache.conv);
    op.state(cache.recurrent);
    op.state(cache.keys_tail);
    op.state(cache.gate_tail);
}

// MTP heads fold the pair (hidden[t], token[t + 1]), so their caches trail the trunk by
// one row and `pending` holds the newest trunk row. A head that left the timeline keeps
// nothing worth restoring.
inline constexpr RowMap head_map{1, -1};

template<class Op, class Head>
bool head_valid(Op& op, std::optional<Head>& head) {
    bool present = head.has_value();
    scalar(op, present);
    require(present == head.has_value(), "MTP head presence differs from the session");
    if (!head) {
        return false;
    }
    bool valid = head->valid;
    scalar(op, valid);
    if (!valid) {
        head->valid = false;
        head->pending.reset();
    }
    return valid;
}

template<class S>
bool trunk_qsa(const S& session, size_t layer) {
    return !session.model.dense_27b && !session.model.glm && !session.model.layers[layer].linear;
}

template<class S>
std::vector<AttentionCache*> cold_layers(S& session) {
    std::vector<AttentionCache*> layers;
    for (size_t i = 0; i < session.layers.size(); ++i) {
        if (trunk_qsa(session, i)) layers.push_back(&session.layers[i].attention);
    }
    return layers;
}

template<class Op, class S>
void walk(Op& op, S& session, bool split_qsa = false) {
    int64_t layers = static_cast<int64_t>(session.layers.size());
    int64_t glm_layers = static_cast<int64_t>(session.glm.size());
    op.value(layers);
    op.value(glm_layers);
    require(layers == static_cast<int64_t>(session.layers.size()) &&
            glm_layers == static_cast<int64_t>(session.glm.size()),
            "the record was written by another model layout");
    const auto& model = session.model;
    for (size_t i = 0; i < session.layers.size(); ++i) {
        auto& cache = session.layers[i];
        attention(op, cache.attention, {}, split_qsa && trunk_qsa(session, i));
        ple(op, cache.ple, [&] {
            return ple_detail::read_hash_tables(model.weights, model.layers[i].prefix + ".ple.ple_embedding",
                                                model.ple_source(i).shard_rows);
        });
        dense(op, cache.dense, {});
    }
    for (auto& cache : session.glm) {
        glm(op, cache, {});
    }
    if (head_valid(op, session.mtp)) {
        auto& head = *session.mtp;
        op.rows(kv_rows(head.kv.keys, head.kv.length, head_map));
        op.rows(kv_rows(head.kv.values, head.kv.length, head_map));
        scalar(op, head.kv.length);
        op.state(head.pending);
        scalar(op, head.pending_position);
        scalar(op, head.consumed);
    }
    if (head_valid(op, session.flash_mtp)) {
        auto& head = *session.flash_mtp;
        attention(op, head.attention, head_map);
        op.state(head.pending);
        scalar(op, head.pending_position);
        scalar(op, head.consumed);
    }
    if (head_valid(op, session.glm_mtp_state)) {
        auto& head = *session.glm_mtp_state;
        glm(op, head.cache, head_map);
        op.state(head.pending);
        optional_token(op, head.drafted_input);
    }
}

// ---------------------------------------------------------------------------------------
// Export.

struct Collected {
    Array storage;  // evaluated, row contiguous
    int axis;
    RowMap map;
};

// Records the anchor and keeps every row field for the block writer.
struct ExportOp {
    int64_t length = 0;
    bool record_anchor = true;
    Writer anchor;
    std::vector<std::optional<Collected>> fields;

    void rows(Rows rows) {
        if (record_anchor) {
            anchor.put<uint8_t>('R');
            anchor.put<uint8_t>(rows.storage ? 1 : 0);
            anchor.put<int32_t>(rows.count);
            anchor.put<int32_t>(rows.storage ? rows.storage->shape(rows.axis) : 0);
            anchor.put<int32_t>(rows.mode);
        }
        if (!rows.storage) {
            fields.emplace_back();
            return;
        }
        require(rows.count == rows.map.rows(length),
                "a buffer holds " + std::to_string(rows.count) + " rows at length " +
                    std::to_string(length) + ", expected " + std::to_string(rows.map.rows(length)));
        fields.push_back(Collected{*rows.storage, rows.axis, rows.map});
    }

    void state(std::optional<Array>& value) {
        if (!record_anchor) {
            return;
        }
        anchor.put<uint8_t>('S');
        anchor.put<uint8_t>(value ? 1 : 0);
        if (value) {
            anchor.array(*value);
        }
    }

    void value(int64_t& value) {
        if (record_anchor) {
            anchor.put<uint8_t>('V');
            anchor.put<int64_t>(value);
        }
    }
};

struct ColdExport {
    qsa_paged::Pool* pool;
    Array keys, values;
};

inline size_t checked_add(size_t a, size_t b) {
    require(a <= std::numeric_limits<size_t>::max() - b, "snapshot block size overflow");
    return a + b;
}

inline size_t checked_mul(size_t a, size_t b) {
    require(b == 0 || a <= std::numeric_limits<size_t>::max() / b, "snapshot block size overflow");
    return a * b;
}

inline size_t checked_align_up(size_t value, size_t alignment) {
    const size_t rounded = checked_add(value, alignment - 1);
    return (rounded / alignment) * alignment;
}

inline void block_record_into(const std::vector<std::optional<Collected>>& fields, int64_t end,
                              std::span<const ColdExport> layers, std::vector<uint8_t>& out) {
    constexpr size_t layout_offset = 2 * sizeof(uint32_t) + sizeof(uint64_t);
    const size_t cell_count = checked_mul(layers.size(), static_cast<size_t>(qsa_paged::pages_per_block));
    require(cell_count <= std::numeric_limits<uint32_t>::max(), "cold cell count overflow");
    const auto cells = static_cast<uint32_t>(cell_count);

    // Precompute exact byte length so the buffer grows once and writes directly through a cursor.
    size_t hot_size = checked_add(layout_offset, cells ? 2 * sizeof(uint32_t) : 0);
    for (const auto& field : fields) {
        hot_size = checked_add(hot_size, sizeof(uint8_t));
        if (!field) {
            continue;
        }
        const auto& storage = field->storage;
        const int first = field->map.rows(end - block_tokens);
        const int last = field->map.rows(end);
        require(last >= first, "invalid block row range");
        auto shape = storage.shape();
        shape[field->axis] = last - first;
        const size_t header_bytes =
            checked_add(2 * sizeof(uint8_t), checked_mul(shape.size(), sizeof(int32_t)));
        hot_size = checked_add(hot_size, header_bytes);
        const auto [outer, inner] = split(shape, field->axis);
        const size_t row_bytes = checked_mul(inner, storage.dtype().size());
        const size_t slice_bytes = checked_mul(static_cast<size_t>(last - first), row_bytes);
        hot_size = checked_add(hot_size, checked_mul(outer, slice_bytes));
    }

    size_t padded = hot_size;
    size_t total_size = hot_size;
    if (cells) {
        padded = checked_align_up(hot_size, hot_alignment);
        require(padded <= std::numeric_limits<uint32_t>::max(), "hot block is too large");
        total_size = checked_add(padded, checked_mul(cell_count, qsa_paged::cell_bytes));
    }

    out.resize(total_size);
    uint8_t* p = out.data();
    auto put_val = [&](auto value) {
        std::memcpy(p, &value, sizeof(value));
        p += sizeof(value);
    };
    auto put_bytes = [&](const uint8_t* data, size_t size) {
        if (size != 0) {
            std::memcpy(p, data, size);
            p += size;
        }
    };

    put_val(block_magic);
    put_val(version);
    put_val(static_cast<uint64_t>(end));
    if (cells) {
        put_val(static_cast<uint32_t>(padded));
        put_val(cells);
    }
    for (const auto& field : fields) {
        put_val(static_cast<uint8_t>(field ? 1 : 0));
        if (!field) {
            continue;
        }
        const auto& storage = field->storage;
        const int first = field->map.rows(end - block_tokens);
        const int last = field->map.rows(end);
        auto shape = storage.shape();
        const int capacity = shape[field->axis];
        shape[field->axis] = last - first;
        put_val(dtype_code(storage.dtype()));
        put_val(static_cast<uint8_t>(shape.size()));
        for (const auto dim : shape) {
            put_val(static_cast<int32_t>(dim));
        }
        const auto [outer, inner] = split(shape, field->axis);
        const size_t row_bytes = inner * storage.dtype().size();
        const size_t slice_bytes = static_cast<size_t>(last - first) * row_bytes;
        const auto* base = storage.data<uint8_t>();
        for (size_t o = 0; o < outer; ++o) {
            put_bytes(base + (o * static_cast<size_t>(capacity) + static_cast<size_t>(first)) * row_bytes,
                      slice_bytes);
        }
    }
    if (cells) {
        const size_t pad_gap = padded - static_cast<size_t>(p - out.data());
        if (pad_gap != 0) {
            std::memset(p, 0, pad_gap);
            p += pad_gap;
        }
        auto append_plane = [&](const Array& arr, int row) {
            const auto* in = arr.data<uint8_t>();
            const int in_rows = arr.shape(1);
            constexpr size_t plane_bytes =
                static_cast<size_t>(qsa_paged::page_rows) * qsa_paged::row_bytes;
            for (int h = 0; h < qsa_paged::heads; ++h) {
                put_bytes(in + (size_t(h) * in_rows + row) * qsa_paged::row_bytes, plane_bytes);
            }
        };
        for (const auto& [pool, k, v] : layers) {
            const int batch = pool ? std::min(qsa_paged::pages_per_block, pool->slot_capacity())
                                   : qsa_paged::pages_per_block;
            const int first = static_cast<int>(end - block_tokens) / qsa_paged::page_rows;
            for (int sub = 0; sub < qsa_paged::pages_per_block; sub += batch) {
                const int stop = std::min(sub + batch, qsa_paged::pages_per_block);
                if (pool) {
                    std::vector<int> pages;
                    for (int i = sub; i < stop; ++i) pages.push_back(first + i);
                    pool->fault_pages(std::move(pages));
                }
                for (int i = sub; i < stop; ++i) {
                    const int token = (first + i) * qsa_paged::page_rows;
                    const int row = pool ? pool->physical_row(token) : token;
                    append_plane(pool ? pool->keys : k, row);
                    append_plane(pool ? pool->values : v, row);
                }
            }
        }
    }
    require(static_cast<size_t>(p - out.data()) == total_size, "cold block size mismatch");
}

inline std::vector<uint8_t> block_record(const std::vector<std::optional<Collected>>& fields, int64_t end,
                                         std::span<const ColdExport> layers) {
    std::vector<uint8_t> out;
    block_record_into(fields, end, layers, out);
    return out;
}

// Emit block records ending at `ends` and, when asked, the anchor at `length`. The sink
// returns false to stop early. The session must hold exactly `length` tokens.
template<class S, class Sink>
void export_session(S& session, int64_t length, std::span<const uint64_t> ends, bool anchor, Sink&& sink) {
    require(length > 0 && length <= std::numeric_limits<int>::max() && length % block_tokens == 0,
            "the length must be a positive multiple of 256 within the supported context");
    for (const auto end : ends) {
        require(end > 0 && end % block_tokens == 0 && end <= static_cast<uint64_t>(length),
                "a block must end at a multiple of 256 within the length");
    }
    if (ends.empty() && !anchor) {
        return;
    }
    ExportOp op;
    op.length = length;
    op.record_anchor = anchor;
    if (anchor) {
        op.anchor.put<uint32_t>(anchor_magic);
        op.anchor.put<uint32_t>(version);
        op.anchor.put<uint64_t>(static_cast<uint64_t>(length));
    }
    const auto layers = cold_layers(session);
    std::vector<ColdExport> cold;
    cold.reserve(layers.size());
    walk(op, session, true);
    for (auto* cache : layers) {
        require(cache->kv_length == length, "trunk QSA length differs from the snapshot");
        int capacity = cache->kv_length;
        if (cache->paged) {
            capacity = std::max(capacity, cache->paged->saved_capacity);
            if (!ends.empty()) cold.push_back({cache->paged.get(), cache->paged->keys, cache->paged->values});
        } else {
            require(cache->keys && cache->values && cache->keys->shape() == cache->values->shape() &&
                    cache->keys->ndim() == 3 && cache->keys->shape(0) == qsa_paged::heads &&
                    cache->keys->shape(1) >= length && cache->keys->shape(2) == qsa_paged::dim &&
                    cache->keys->dtype() == mx::bfloat16 && cache->values->dtype() == mx::bfloat16,
                    "trunk QSA cells require head-major BF16 K/V");
            capacity = cache->keys->shape(1);
            if (!ends.empty()) {
                cold.push_back({nullptr, *cache->keys, *cache->values});
            }
        }
        if (anchor) op.anchor.put<int32_t>(capacity);
    }
    if (!ends.empty()) {
        std::vector<Array> roots;
        for (const auto& field : op.fields) {
            if (field && !field->storage.is_available()) {
                roots.push_back(field->storage);
            }
        }
        for (const auto& layer : cold) {
            if (!layer.pool) {
                if (!layer.keys.is_available()) {
                    roots.push_back(layer.keys);
                }
                if (!layer.values.is_available()) {
                    roots.push_back(layer.values);
                }
            }
        }
        if (!roots.empty()) {
            mx::eval(roots);
        }
        for (auto& field : op.fields) {
            if (field) {
                field->storage = readable(field->storage);
            }
        }
        for (auto& layer : cold) {
            if (!layer.pool) {
                layer.keys = readable(layer.keys);
                layer.values = readable(layer.values);
            }
        }
        std::vector<uint8_t> record;
        const auto cells = static_cast<uint32_t>(layers.size() * qsa_paged::pages_per_block);
        for (const auto end : ends) {
            block_record_into(op.fields, static_cast<int64_t>(end), cold, record);
            if (!sink(false, end, std::span<const uint8_t>(record), cells)) {
                return;
            }
        }
    }
    if (anchor) {
        sink(true, static_cast<uint64_t>(length), std::span<const uint8_t>(op.anchor.data()), 0);
    }
}

// ---------------------------------------------------------------------------------------
// Import.

struct LayoutOp {
    std::vector<RowMap> maps;
    std::vector<int> axes;

    void rows(Rows rows) {
        maps.push_back(rows.map);
        axes.push_back(rows.axis);
    }
    void state(std::optional<Array>&) {}
    void value(int64_t&) {}
};

// Rows of one field gathered from every block directly into its final capacity.
struct Staged {
    std::optional<Dtype> dtype;
    mx::Shape shape;
    std::optional<mx::allocator::Data> data;
    int target_capacity = 0;
    int filled = 0;
};

struct ImportOp {
    Reader anchor;
    std::vector<Staged>& staged;
    int context_limit;
    size_t field = 0;

    void rows(Rows rows) {
        require(anchor.get<uint8_t>() == 'R', "the record lists another field");
        const bool present = anchor.get<uint8_t>() != 0;
        const int count = anchor.get<int32_t>();
        const int saved_capacity = anchor.get<int32_t>();
        const int mode = anchor.get<int32_t>();
        require(field < staged.size(), "the record has more fields than the session");
        auto& stage = staged[field++];
        if (!present) {
            require(!stage.data, "a block holds rows of an empty buffer");
            rows.install(std::nullopt, 0, 0, mode);
            return;
        }
        require(saved_capacity >= count, "a buffer is smaller than its rows");
        const int capacity = context_limit > 0
            ? std::min(saved_capacity, 1 + (context_limit - 1) / rows.map.stride)
            : saved_capacity;
        require(capacity >= count, "a buffer exceeds the session context");
        require(stage.data && stage.filled == count && stage.shape[rows.axis] == capacity,
                "the blocks do not cover the anchor rows");
        auto shape = stage.shape;
        Array value(std::move(*stage.data), shape, *stage.dtype);
        stage.data.reset();
        rows.install(std::move(value), count, capacity, mode);
    }

    void state(std::optional<Array>& value) {
        require(anchor.get<uint8_t>() == 'S', "the record lists another field");
        value = anchor.get<uint8_t>() ? std::optional(anchor.array()) : std::nullopt;
    }

    void value(int64_t& value) {
        require(anchor.get<uint8_t>() == 'V', "the record lists another field");
        value = anchor.get<int64_t>();
    }
};

struct BlockRecord {
    Reader hot;
    std::span<const uint8_t> cells;
};

inline BlockRecord open_block(std::span<const uint8_t> record, int64_t end, size_t cell_count, bool paged) {
    Reader in(record);
    require(in.get<uint32_t>() == block_magic && in.get<uint32_t>() == version, "not a block record");
    require(in.get<uint64_t>() == static_cast<uint64_t>(end), "the block ends elsewhere");
    if (!cell_count) return {in, {}};
    const size_t hot = in.get<uint32_t>();
    require(in.get<uint32_t>() == cell_count, "the block has another cell layout");
    require(hot > 0 && hot % hot_alignment == 0 && hot <= record.size(), "invalid hot block size");
    const size_t cold = record.size() - hot;
    require((paged && cold == 0) || cold == cell_count * qsa_paged::cell_bytes,
            "the block has the wrong number of cold bytes");
    Reader hot_record(record.first(hot));
    hot_record.take(2 * sizeof(uint64_t) + 2 * sizeof(uint32_t));
    return {hot_record, record.subspan(hot)};
}

inline void stage_block(Reader& in, int64_t end, int64_t length,
                        const LayoutOp& layout, std::vector<Staged>& staged, bool padded) {
    for (size_t i = 0; i < layout.maps.size(); ++i) {
        auto& stage = staged[i];
        if (!in.get<uint8_t>()) {
            require(!stage.dtype, "a block lost a buffer that earlier blocks hold");
            continue;
        }
        const auto [dtype, shape] = in.header();
        const int axis = layout.axes[i];
        const auto& map = layout.maps[i];
        const int first = map.rows(end - block_tokens);
        const int last = map.rows(end);
        require(axis < static_cast<int>(shape.size()) && shape[axis] == last - first,
                "the block has the wrong row count");
        if (!stage.dtype) {
            require(first == 0, "the first block of a buffer is missing");
            stage.dtype = dtype;
            stage.shape = shape;
            const int rows_total = map.rows(length);
            const int alloc_rows = std::max(rows_total, stage.target_capacity);
            stage.shape[axis] = alloc_rows;
            const size_t total_bytes = elements(stage.shape) * dtype.size();
            stage.data.emplace(mx::allocator::malloc(std::max<size_t>(total_bytes, 1)));
            if (alloc_rows > rows_total) {
                const auto [outer, inner] = split(stage.shape, axis);
                const size_t row_bytes = inner * dtype.size();
                const size_t tail_bytes = static_cast<size_t>(alloc_rows - rows_total) * row_bytes;
                auto* target = static_cast<uint8_t*>(stage.data->buffer().raw_ptr());
                for (size_t o = 0; o < outer; ++o) {
                    std::memset(target + (o * static_cast<size_t>(alloc_rows) + rows_total) * row_bytes,
                                0, tail_bytes);
                }
            }
        } else {
            auto expected = stage.shape;
            expected[axis] = last - first;
            require(dtype == *stage.dtype && shape == expected, "the block changes a buffer layout");
        }
        require(stage.filled == first, "blocks arrived out of order");
        const auto [outer, inner] = split(shape, axis);
        const size_t row_bytes = inner * dtype.size();
        const size_t rows = static_cast<size_t>(last - first);
        const auto* source = in.take(outer * rows * row_bytes);
        auto* target = static_cast<uint8_t*>(stage.data->buffer().raw_ptr());
        const size_t capacity = static_cast<size_t>(stage.shape[axis]);
        for (size_t o = 0; o < outer; ++o) {
            std::memcpy(target + (o * capacity + first) * row_bytes, source + o * rows * row_bytes,
                        rows * row_bytes);
        }
        stage.filled = last;
    }
    const size_t padding = in.remaining();
    require(padding == 0 || (padded && padding < hot_alignment), "the block has trailing bytes");
    const auto* bytes = in.take(padding);
    require(std::all_of(bytes, bytes + padding, [](uint8_t byte) { return byte == 0; }),
            "nonzero hot block padding");
}

struct Paging {
    qsa_paged::FaultCellsFn fault = nullptr;
    std::shared_ptr<void> context;
    int physical_pages = 0;
    int paged_threshold = 16384;
};

struct AnchorPlan {
    std::vector<int> row_capacities;
    std::vector<int> qsa_capacities;
};

// Pre-scan the self-describing anchor record for each buffer's final capacity without
// mutating the session or allocating state arrays.
inline AnchorPlan plan_anchor_capacities(std::span<const uint8_t> anchor, int64_t length,
                                         const LayoutOp& layout, size_t qsa_layers, int context_limit) {
    Reader in(anchor);
    require(in.get<uint32_t>() == anchor_magic && in.get<uint32_t>() == version, "not an anchor record");
    require(in.get<uint64_t>() == static_cast<uint64_t>(length), "the anchor has another length");
    AnchorPlan plan;
    plan.row_capacities.reserve(layout.maps.size());
    plan.qsa_capacities.reserve(qsa_layers);
    const size_t trailing = qsa_layers * sizeof(int32_t);
    while (in.remaining() > trailing) {
        const uint8_t tag = in.get<uint8_t>();
        if (tag == 'R') {
            require(plan.row_capacities.size() < layout.maps.size(),
                    "the record has more fields than the session");
            const bool present = in.get<uint8_t>() != 0;
            const int count = in.get<int32_t>();
            const int saved = in.get<int32_t>();
            (void)in.get<int32_t>();
            if (!present) {
                plan.row_capacities.push_back(0);
            } else {
                require(saved >= count, "a buffer is smaller than its rows");
                const int stride = layout.maps[plan.row_capacities.size()].stride;
                const int capacity = context_limit > 0
                    ? std::min(saved, 1 + (context_limit - 1) / stride)
                    : saved;
                require(capacity >= count, "a buffer exceeds the session context");
                plan.row_capacities.push_back(capacity);
            }
        } else if (tag == 'S') {
            if (in.get<uint8_t>()) {
                const auto [dtype, shape] = in.header();
                in.take(elements(shape) * dtype.size());
            }
        } else if (tag == 'V') {
            in.take(sizeof(int64_t));
        } else {
            throw std::invalid_argument("session snapshot: unknown anchor tag");
        }
    }
    require(plan.row_capacities.size() <= layout.maps.size() && in.remaining() == trailing,
            "the anchor does not match the session layout");
    plan.row_capacities.resize(layout.maps.size(), 0);
    for (size_t i = 0; i < qsa_layers; ++i) {
        const int saved = in.get<int32_t>();
        const int capacity = context_limit > 0 ? std::min(saved, context_limit) : saved;
        require(capacity >= length, "the trunk QSA layout differs from the snapshot");
        plan.qsa_capacities.push_back(capacity);
    }
    return plan;
}

// Incremental importer: stage one 256-token block at a time directly into target-capacity MLX
// buffers, then install the anchor on `finish()`. Dropping before `finish()` frees all staged
// buffers without leaving a partial session.
template<class S>
class Importer {
public:
    Importer(S& session, int64_t length, std::span<const uint8_t> anchor,
             int context_limit = 0, Paging paging = {})
        : session_(session),
          length_(length),
          context_limit_(context_limit),
          paging_(std::move(paging)),
          anchor_bytes_(anchor.begin(), anchor.end()) {
        require(context_limit_ == 0 || length_ <= context_limit_, "the snapshot exceeds the session context");
        require(length_ > 0 && length_ <= std::numeric_limits<int>::max() && length_ % block_tokens == 0,
                "the length must be a positive multiple of 256 within the supported context");
        expected_blocks_ = static_cast<size_t>(length_ / block_tokens);
        layers_ = cold_layers(session_);
        cell_count_ = layers_.size() * qsa_paged::pages_per_block;
        paged_ = cell_count_ && paging_.fault && length_ >= paging_.paged_threshold;
        walk(layout_, session_, true);
        const auto plan = plan_anchor_capacities(anchor_bytes_, length_, layout_, layers_.size(), context_limit_);
        staged_.resize(layout_.maps.size());
        for (size_t i = 0; i < staged_.size(); ++i) {
            staged_[i].target_capacity = plan.row_capacities[i];
        }
        if (!paged_) {
            resident_.reserve(layers_.size());
            for (size_t i = 0; i < layers_.size(); ++i) {
                const int cap = plan.qsa_capacities[i];
                auto keys = qsa_paged::storage(cap);
                auto values = qsa_paged::storage(cap);
                if (cap > length_) {
                    const size_t tail = static_cast<size_t>(cap - length_) * qsa_paged::row_bytes;
                    for (int h = 0; h < qsa_paged::heads; ++h) {
                        const size_t off = (static_cast<size_t>(h) * cap + static_cast<size_t>(length_))
                            * qsa_paged::row_bytes;
                        std::memset(keys.data<uint8_t>() + off, 0, tail);
                        std::memset(values.data<uint8_t>() + off, 0, tail);
                    }
                }
                resident_.emplace_back(std::move(keys), std::move(values));
            }
        }
    }

    size_t expected_blocks() const noexcept { return expected_blocks_; }

    void stage_block(size_t index, std::span<const uint8_t> block) {
        require(index == next_block_ && next_block_ < expected_blocks_, "blocks arrived out of order");
        const auto end = static_cast<int64_t>(index + 1) * block_tokens;
        auto record = open_block(block, end, cell_count_, paged_);
        vf::snapshot::stage_block(record.hot, end, length_, layout_, staged_, cell_count_ != 0);
        if (!paged_) {
            auto* cell = record.cells.data();
            for (auto& [keys, values] : resident_) {
                for (int sub = 0; sub < qsa_paged::pages_per_block; ++sub) {
                    const int token = static_cast<int>(end - block_tokens) + sub * qsa_paged::page_rows;
                    qsa_paged::write_cell(keys, values, token, cell);
                    cell += qsa_paged::cell_bytes;
                }
            }
        }
        ++next_block_;
    }

    void finish() {
        require(next_block_ == expected_blocks_, "every block up to the length is needed");
        ImportOp install{Reader(anchor_bytes_), staged_, context_limit_};
        require(install.anchor.get<uint32_t>() == anchor_magic && install.anchor.get<uint32_t>() == version,
                "not an anchor record");
        require(install.anchor.get<uint64_t>() == static_cast<uint64_t>(length_), "the anchor has another length");
        walk(install, session_, true);
        for (size_t i = 0; i < layers_.size(); ++i) {
            auto& cache = *layers_[i];
            const int saved = install.anchor.get<int32_t>();
            const int capacity = context_limit_ > 0 ? std::min(saved, context_limit_) : saved;
            require(cache.kv_length == length_ && capacity >= length_, "the trunk QSA layout differs from the snapshot");
            if (paged_) {
                cache.paged = std::make_shared<qsa_paged::Pool>(paging_.physical_pages, static_cast<int>(length_),
                                                               static_cast<uint32_t>(i), paging_.fault, paging_.context);
                cache.paged->saved_capacity = capacity;
            } else {
                cache.keys = grown(resident_[i].first, 1, capacity);
                cache.values = grown(resident_[i].second, 1, capacity);
            }
        }
        require(install.field == staged_.size() && install.anchor.done(), "the anchor does not match the session layout");
    }

private:
    S& session_;
    int64_t length_;
    int context_limit_;
    Paging paging_;
    std::vector<uint8_t> anchor_bytes_;
    size_t expected_blocks_ = 0;
    size_t next_block_ = 0;
    std::vector<AttentionCache*> layers_;
    size_t cell_count_ = 0;
    bool paged_ = false;
    LayoutOp layout_;
    std::vector<Staged> staged_;
    std::vector<std::pair<Array, Array>> resident_;
};

// Rebuild a reset session from ordered blocks and its anchor. Paged imports accept hot-only
// blocks. Each pool shares ownership of the provider and its snapshot leases.
template<class S>
void import_session(S& session, int64_t length, std::span<const std::span<const uint8_t>> blocks,
                    std::span<const uint8_t> anchor, int context_limit = 0, Paging paging = {}) {
    Importer<S> importer(session, length, anchor, context_limit, std::move(paging));
    require(blocks.size() == importer.expected_blocks(), "every block up to the length is needed");
    for (size_t k = 0; k < blocks.size(); ++k) {
        importer.stage_block(k, blocks[k]);
    }
    importer.finish();
}

}  // namespace vf::snapshot
