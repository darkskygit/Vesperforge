#pragma once

// SessionTransaction: the single rollback primitive (savepoint / rollback / commit).
//
// Three rules keep it zero copy and bit exact:
//  1. Append-only buffers (Flash/Qwen27 K/V, the Flash index bank, GLM latent rows and
//     pools) are recorded by integer logical length only. A savepoint never holds an
//     mx::array handle of such a buffer, so MLX slice_update keeps donating the buffer and
//     writes stay in place instead of copying the whole cache on the next step.
//  2. Overwritten state (recurrent states, convolution tails, unfinished index or pool
//     blocks, PLE history, Q/K scales) is produced functionally (state_in -> state_out).
//     A savepoint holds the previous handles (0 bytes copied); rollback swaps them back.
//  3. Rollback only lowers logical lengths and swaps overwritten handles. It never touches
//     an append-only buffer object, so rows past the restored length are overwritten by
//     the next append and are never visible to attention (every reader slices a prefix).
//
// Two nested levels are supported: the prompt frontier and one step (MTP draft or rewind).

#include "attention.hpp"
#include "deepseek41.hpp"
#include "glm53.hpp"
#include "ple.hpp"
#include "qwen35.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace vf::transaction {

inline constexpr size_t max_depth = 2;

// Always-on integer checks. They cost a comparison and catch misuse in release builds.
inline void require(bool condition, const char* message) {
    if (!condition) {
        throw std::logic_error(message);
    }
}

// Rule 1: append-only marks are plain integers. The static_asserts below keep it that way.
struct AppendOnly {
    int length = 0;
    bool present = false;
};
static_assert(std::is_trivially_copyable_v<AppendOnly> && sizeof(AppendOnly) <= 8,
              "append-only savepoints must not hold array handles");

inline uintptr_t buffer_identity(const std::optional<Array>& buffer) {
    return buffer ? buffer->id() : 0;
}

struct AttentionMark {
    // Append-only: K/V rows and the pooled index bank.
    AppendOnly kv;
    AppendOnly index;
    int index_bank_rows = 0;
    // Overwritten state.
    std::optional<Array> conv_tail;
    std::optional<Array> recurrent;
    std::optional<Array> index_tail;
    std::optional<Array> index_tail_positions;
    std::optional<flash_qk_prep::Scales> qk_scales;
};

inline int index_rows(const AttentionCache& cache) {
    if (!cache.index_keys) {
        return 0;
    }
    return cache.index_bank_rows ? cache.index_bank_rows : static_cast<int>(cache.index_keys->shape(0));
}

inline AttentionMark capture(const AttentionCache& cache) {
    AttentionMark mark;
    mark.kv = {cache.kv_length, cache.keys.has_value() || cache.paged != nullptr};
    mark.index = {index_rows(cache), cache.index_keys.has_value()};
    mark.index_bank_rows = cache.index_bank_rows;
    mark.conv_tail = cache.conv_tail;
    mark.recurrent = cache.recurrent;
    mark.index_tail = cache.index_tail;
    mark.index_tail_positions = cache.index_tail_positions;
    mark.qk_scales = cache.qk_scales;
    return mark;
}

inline void restore(AttentionCache& cache, const AttentionMark& mark) {
    require(cache.kv_length >= mark.kv.length, "attention rollback past the current K/V length");
    require(!mark.kv.present || cache.keys.has_value() || cache.paged, "attention K/V buffer vanished after savepoint");
    const auto keys = buffer_identity(cache.keys);
    const auto values = buffer_identity(cache.values);
    if (cache.paged) cache.paged->truncate(mark.kv.length);
    cache.kv_length = mark.kv.length;

    const int rows = index_rows(cache);
    require(rows >= mark.index.length, "attention rollback past the current index length");
    if (!mark.index.present || mark.index.length == 0) {
        // Zero bank rows mean "the whole array is active", so an empty index must not keep
        // a later array. Dropping the handle copies nothing.
        cache.index_keys.reset();
        cache.index_bank_rows = 0;
    } else if (cache.index_keys->shape(0) > mark.index.length || mark.index_bank_rows != 0) {
        // Address the active prefix of the current array, padded bank or not.
        cache.index_bank_rows = mark.index.length;
    } else {
        cache.index_bank_rows = 0;
    }

    cache.conv_tail = mark.conv_tail;
    cache.recurrent = mark.recurrent;
    cache.index_tail = mark.index_tail;
    cache.index_tail_positions = mark.index_tail_positions;
    cache.qk_scales = mark.qk_scales;
    // Rule 3: append-only buffer objects are untouched by rollback.
    require(buffer_identity(cache.keys) == keys && buffer_identity(cache.values) == values,
            "attention rollback replaced an append-only K/V buffer");
}

struct PleMark {
    std::array<uint32_t, 2> token_history{};
    std::optional<Array> conv_tail;
    bool tables = false;
};

inline PleMark capture(const PleCache& cache) {
    return {cache.token_history, cache.conv_tail, cache.hash_tables.has_value()};
}

inline void restore(PleCache& cache, const PleMark& mark) {
    // Hash tables derive from the weights and never change once read.
    cache.token_history = mark.token_history;
    cache.conv_tail = mark.conv_tail;
    if (!mark.tables) {
        cache.hash_tables.reset();
    }
}

struct DenseMark {
    AttentionMark delta;
    AppendOnly kv;
    bool rot4 = false;
    std::array<uintptr_t, 6> rot4_ids{};
};

inline DenseMark capture(const qwen35::Cache& cache) {
    DenseMark mark{capture(cache.delta),
                   {cache.length, cache.keys.has_value() || cache.rot4.has_value()},
                   cache.rot4.has_value(),
                   {}};
    if (cache.rot4) {
        const auto& r = *cache.rot4;
        mark.rot4_ids = {
            buffer_identity(r.sink_keys), buffer_identity(r.sink_values),
            buffer_identity(r.k_packed), buffer_identity(r.k_scale),
            buffer_identity(r.v_packed), buffer_identity(r.v_scale),
        };
    }
    return mark;
}

inline void restore(qwen35::Cache& cache, const DenseMark& mark) {
    require(cache.length >= mark.kv.length, "Qwen27 rollback past the current K/V length");
    const auto keys = buffer_identity(cache.keys);
    const auto values = buffer_identity(cache.values);
    std::array<uintptr_t, 6> rot4_before{};
    if (cache.rot4) {
        const auto& r = *cache.rot4;
        rot4_before = {
            buffer_identity(r.sink_keys), buffer_identity(r.sink_values),
            buffer_identity(r.k_packed), buffer_identity(r.k_scale),
            buffer_identity(r.v_packed), buffer_identity(r.v_scale),
        };
    }
    if (mark.rot4) {
        require(cache.rot4.has_value(), "Qwen27 rot4 K/V buffer vanished after savepoint");
        const auto& r = *cache.rot4;
        const int old_sink = std::min(mark.kv.length, qwen27_rot4_kv::kSinkTokens);
        const int old_rot = std::max(0, mark.kv.length - qwen27_rot4_kv::kSinkTokens);
        if (old_sink > 0) {
            require(r.sink_keys && r.sink_values &&
                    r.sink_keys->shape(1) >= old_sink && r.sink_values->shape(1) >= old_sink,
                    "Qwen27 rot4 sink buffer shrank after savepoint");
        }
        if (old_rot > 0) {
            require(r.k_packed && r.k_scale && r.v_packed && r.v_scale &&
                    r.k_packed->shape(1) >= old_rot && r.k_scale->shape(1) >= old_rot &&
                    r.v_packed->shape(1) >= old_rot && r.v_scale->shape(1) >= old_rot,
                    "Qwen27 rot4 slab shrank after savepoint");
        }
    }
    restore(cache.delta, mark.delta);
    cache.length = mark.kv.length;
    require(buffer_identity(cache.keys) == keys && buffer_identity(cache.values) == values,
            "Qwen27 rollback replaced an append-only K/V buffer");
    if (cache.rot4) {
        const auto& r = *cache.rot4;
        const std::array<uintptr_t, 6> rot4_after{
            buffer_identity(r.sink_keys), buffer_identity(r.sink_values),
            buffer_identity(r.k_packed), buffer_identity(r.k_scale),
            buffer_identity(r.v_packed), buffer_identity(r.v_scale),
        };
        require(rot4_after == rot4_before, "Qwen27 rollback replaced a rot4 K/V buffer");
    }
}

struct GlmMark {
    // Append-only.
    AppendOnly latent;
    AppendOnly pools;
    // Overwritten state, including the unfinished pool block (fewer than 4 rows).
    std::optional<Array> conv;
    std::optional<Array> recurrent;
    std::optional<Array> keys_tail;
    std::optional<Array> gate_tail;
};

inline GlmMark capture(const glm53::Cache& cache) {
    return {{cache.latent.size(), cache.latent.storage().has_value()},
            {cache.pools.size(), cache.pools.storage().has_value()},
            cache.conv, cache.recurrent, cache.keys_tail, cache.gate_tail};
}

inline void restore(glm53::Cache& cache, const GlmMark& mark) {
    const auto latent = buffer_identity(cache.latent.storage());
    const auto pools = buffer_identity(cache.pools.storage());
    cache.latent.truncate(mark.latent.length);
    cache.pools.truncate(mark.pools.length);
    cache.conv = mark.conv;
    cache.recurrent = mark.recurrent;
    cache.keys_tail = mark.keys_tail;
    cache.gate_tail = mark.gate_tail;
    require(buffer_identity(cache.latent.storage()) == latent &&
            buffer_identity(cache.pools.storage()) == pools,
            "GLM rollback replaced an append-only latent or pool buffer");
}

// Savepoint stack with SQL semantics: rollback keeps the named savepoint active and drops
// newer ones; commit releases the named savepoint and newer ones without restoring.
template<class Snapshot>
class Stack {
public:
    uint64_t push(Snapshot snapshot) {
        require(frames_.size() < max_depth, "session transactions nest at most two levels");
        frames_.push_back({++next_id_, std::move(snapshot)});
        return frames_.back().id;
    }

    const Snapshot& rollback_to(uint64_t id) {
        const auto index = find(id);
        frames_.resize(index + 1);
        return frames_[index].snapshot;
    }

    void commit(uint64_t id) {
        frames_.resize(find(id));
    }

    void clear() { frames_.clear(); }
    size_t depth() const { return frames_.size(); }

    template<class Fn>
    void for_each(Fn&& fn) const {
        for (const auto& frame : frames_) {
            fn(frame.snapshot);
        }
    }

private:
    struct Frame {
        uint64_t id;
        Snapshot snapshot;
    };

    size_t find(uint64_t id) const {
        for (size_t index = 0; index < frames_.size(); ++index) {
            if (frames_[index].id == id) {
                return index;
            }
        }
        throw std::invalid_argument("unknown or released session savepoint");
    }

    std::vector<Frame> frames_;
    uint64_t next_id_ = 0;
};

inline uint64_t savepoint(dsv41::Session& state, const dsv41::Model& model, bool single_step) {
    if (state.cone.active) {
        dsv41::flush_cone_tail(model, state, precision::exact);
    }
    return (single_step || state.active_turn) ? state.save_step_mark() : state.save_turn_mark();
}

inline void rollback(dsv41::Session& state, uint64_t id) {
    if (state.active_turn && state.active_turn->id == id) {
        state.rollback_turn(id);
    } else {
        state.rollback_step(id);
    }
}

inline void commit(dsv41::Session& state, uint64_t id) {
    if (state.active_turn && state.active_turn->id == id) {
        state.commit_turn(id);
    } else {
        state.commit_step(id);
    }
}

}  // namespace vf::transaction
