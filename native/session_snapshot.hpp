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
//   anchor  u32 magic, u32 version, u64 length, then the walk in order:
//           'R' u8 present, i32 rows, i32 capacity, i32 mode   (row field)
//           'S' u8 present [u8 dtype, u8 rank, i32 shape[rank], bytes]   (state array)
//           'V' i64 value

#include "attention.hpp"
#include "deepseek41.hpp"
#include "glm53.hpp"
#include "ple.hpp"
#include "qwen35.hpp"

#include <array>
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
inline constexpr uint32_t version = 1;

template<class Sink>
void export_deepseek(dsv41::Session& state, const dsv41::Model& model,
                     const dsv41::SnapshotIdentity& identity, uint64_t length,
                     std::span<const uint64_t> ends, bool anchor, Sink&& sink) {
    if (static_cast<uint64_t>(state.cursor) != length) {
        throw std::invalid_argument("DeepSeek snapshot length mismatch");
    }
    if (state.cone.active) {
        dsv41::flush_cone_tail(model, state, precision::exact);
    }
    for (uint64_t end : ends) {
        if (!end || end > length || end % dsv41::kSnapshotBlockTokens) {
            throw std::invalid_argument("invalid DeepSeek snapshot block end");
        }
        auto record = dsv41::export_block(state, identity, static_cast<int>(end));
        if (!sink(false, end, record)) {
            return;
        }
    }
    if (anchor) {
        auto record = dsv41::export_anchor(state, identity);
        sink(true, length, record);
    }
}

inline void import_deepseek(dsv41::Session& state, const dsv41::SnapshotIdentity& identity,
                            uint64_t length, std::span<const std::span<const uint8_t>> blocks,
                            std::span<const uint8_t> anchor) {
    if (state.active_turn || state.active_step || length > static_cast<uint64_t>(state.context_limit)) {
        throw std::invalid_argument("DeepSeek snapshot does not fit this session");
    }
    dsv41::import_snapshot(state, blocks, anchor, identity, static_cast<int>(length));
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
    std::function<void(std::optional<Array>, int capacity, int mode)> install;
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
    auto out = value.flags().row_contiguous ? value : mx::contiguous(value);
    mx::eval(out);
    if (!out.flags().row_contiguous) {
        out = mx::copy(out);
        mx::eval(out);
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

    bool done() const { return at_ == data_.size(); }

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
    return {buffer, length, 1, map, 0, [&buffer](std::optional<Array> rows, int capacity, int) {
                buffer = rows ? std::optional(grown(*rows, 1, capacity)) : std::nullopt;
            }};
}

template<class Op>
void attention(Op& op, AttentionCache& cache, RowMap map) {
    op.rows(kv_rows(cache.keys, cache.kv_length, map));
    op.rows(kv_rows(cache.values, cache.kv_length, map));
    scalar(op, cache.kv_length);

    // The index bank is either padded (index_bank_rows active rows) or exact (zero).
    using attention_detail::block_size;
    const int index_rows = cache.index_keys
        ? (cache.index_bank_rows ? cache.index_bank_rows : static_cast<int>(cache.index_keys->shape(0)))
        : 0;
    op.rows({cache.index_keys, index_rows, 0, map.pooled(block_size), cache.index_bank_rows != 0 ? 1 : 0,
             [&cache](std::optional<Array> rows, int capacity, int padded) {
                 cache.index_keys_f32.reset();
                 cache.index_f32_rows = 0;
                 cache.index_keys = rows ? std::optional(grown(*rows, 0, capacity)) : std::nullopt;
                 cache.index_bank_rows = rows && padded ? rows->shape(0) : 0;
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
    op.rows(kv_rows(cache.keys, cache.length, map));
    op.rows(kv_rows(cache.values, cache.length, map));
    scalar(op, cache.length);
}

inline Rows glm_rows(glm53::Rows& rows, RowMap map) {
    return {rows.storage(), rows.size(), 0, map, rows.float32_backing() ? 1 : 0,
            [&rows](std::optional<Array> data, int capacity, int float32) {
                const int count = data ? data->shape(0) : 0;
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

template<class Op, class S>
void walk(Op& op, S& session) {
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
        attention(op, cache.attention, {});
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
    std::vector<Array> pending;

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

inline std::vector<uint8_t> block_record(const std::vector<std::optional<Collected>>& fields, int64_t end) {
    Writer out;
    out.put<uint32_t>(block_magic);
    out.put<uint32_t>(version);
    out.put<uint64_t>(static_cast<uint64_t>(end));
    for (const auto& field : fields) {
        out.put<uint8_t>(field ? 1 : 0);
        if (!field) {
            continue;
        }
        const auto& storage = field->storage;
        const int first = field->map.rows(end - block_tokens);
        const int last = field->map.rows(end);
        auto shape = storage.shape();
        const int capacity = shape[field->axis];
        shape[field->axis] = last - first;
        out.header(storage.dtype(), shape);
        const auto [outer, inner] = split(shape, field->axis);
        const size_t row_bytes = inner * storage.dtype().size();
        const auto* base = storage.data<uint8_t>();
        for (size_t o = 0; o < outer; ++o) {
            out.bytes(base + (o * capacity + first) * row_bytes, (last - first) * row_bytes);
        }
    }
    return std::move(out.data());
}

// Emit block records ending at `ends` and, when asked, the anchor at `length`. The sink
// returns false to stop early. The session must hold exactly `length` tokens.
template<class S, class Sink>
void export_session(S& session, int64_t length, std::span<const uint64_t> ends, bool anchor, Sink&& sink) {
    require(length > 0 && length % block_tokens == 0, "the length must be a positive multiple of 256");
    for (const auto end : ends) {
        require(end > 0 && end % block_tokens == 0 && static_cast<int64_t>(end) <= length,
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
    walk(op, session);
    if (!ends.empty()) {
        std::vector<Array> roots;
        for (const auto& field : op.fields) {
            if (field) {
                roots.push_back(field->storage);
            }
        }
        mx::eval(roots);
        for (auto& field : op.fields) {
            if (field) {
                field->storage = readable(field->storage);
            }
        }
        for (const auto end : ends) {
            const auto record = block_record(op.fields, static_cast<int64_t>(end));
            if (!sink(false, end, std::span<const uint8_t>(record))) {
                return;
            }
        }
    }
    if (anchor) {
        sink(true, static_cast<uint64_t>(length), std::span<const uint8_t>(op.anchor.data()));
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

// Rows of one field gathered from every block into one array of the final row count.
struct Staged {
    std::optional<Dtype> dtype;
    mx::Shape shape;
    std::optional<mx::allocator::Data> data;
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
            rows.install(std::nullopt, 0, mode);
            return;
        }
        require(stage.data && stage.filled == count && stage.shape[rows.axis] == count,
                "the blocks do not cover the anchor rows");
        require(saved_capacity >= count, "a buffer is smaller than its rows");
        const int capacity = context_limit > 0
            ? std::min(saved_capacity, 1 + (context_limit - 1) / rows.map.stride)
            : saved_capacity;
        require(capacity >= count, "a buffer exceeds the session context");
        auto shape = stage.shape;
        Array value(std::move(*stage.data), shape, *stage.dtype);
        stage.data.reset();
        rows.install(std::move(value), capacity, mode);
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

inline void stage_block(std::span<const uint8_t> record, int64_t end, int64_t length,
                        const LayoutOp& layout, std::vector<Staged>& staged) {
    Reader in(record);
    require(in.get<uint32_t>() == block_magic && in.get<uint32_t>() == version, "not a block record");
    require(in.get<uint64_t>() == static_cast<uint64_t>(end), "the block ends elsewhere");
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
            stage.shape[axis] = map.rows(length);
            stage.data.emplace(mx::allocator::malloc(std::max<size_t>(elements(stage.shape) * dtype.size(), 1)));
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
    require(in.done(), "the block has trailing bytes");
}

// Rebuild a reset session at `length` tokens from its blocks (in order) and its anchor.
template<class S>
void import_session(S& session, int64_t length, std::span<const std::span<const uint8_t>> blocks,
                    std::span<const uint8_t> anchor, int context_limit = 0) {
    require(context_limit == 0 || length <= context_limit, "the snapshot exceeds the session context");
    require(length > 0 && length % block_tokens == 0, "the length must be a positive multiple of 256");
    require(static_cast<int64_t>(blocks.size()) * block_tokens == length, "every block up to the length is needed");
    LayoutOp layout;
    walk(layout, session);
    std::vector<Staged> staged(layout.maps.size());
    for (size_t k = 0; k < blocks.size(); ++k) {
        stage_block(blocks[k], static_cast<int64_t>(k + 1) * block_tokens, length, layout, staged);
    }
    ImportOp op{Reader(anchor), staged, context_limit};
    require(op.anchor.get<uint32_t>() == anchor_magic && op.anchor.get<uint32_t>() == version,
            "not an anchor record");
    require(op.anchor.get<uint64_t>() == static_cast<uint64_t>(length), "the anchor has another length");
    walk(op, session);
    require(op.field == staged.size() && op.anchor.done(), "the anchor does not match the session layout");
}

}  // namespace vf::snapshot
