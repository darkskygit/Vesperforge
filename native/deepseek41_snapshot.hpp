#pragma once

// Versioned planar attention-block (DB42) and anchor (DA42) snapshot serialization
// for GPU-paged DeepSeek-V4.1 sessions with direct-slab atomic import.
//
// Both 256-token blocks (DB42) and anchor tail rows (DA42) store each owner's
// CSA2 global KV rows in planar layout: the entire main plane (count * main_stride)
// followed by the entire index plane (count * index_stride). Payload integrity is
// verified by outer ContextStore SHA-256.

#include "deepseek41_state.hpp"

#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace vf::dsv41 {

inline constexpr int kSnapshotBlockTokens = 256;
inline constexpr uint32_t kBlockMagic = 0x32344244u;   // "DB42"
inline constexpr uint32_t kAnchorMagic = 0x32344144u;  // "DA42"
inline constexpr uint32_t kSnapshotVersion = 2;

struct SnapshotIdentity {
    uint64_t weight_digest = 0;
    uint64_t config_digest = 0;
    uint32_t plan_bits = 0;
    uint32_t format_version = kSnapshotVersion;

    bool operator==(const SnapshotIdentity&) const = default;
};

namespace detail {

inline uint64_t fnv1a_64(const uint8_t* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

class Writer {
public:
    void reserve(size_t n) { buf_.reserve(n); }
    void u8(uint8_t v) { buf_.push_back(v); }
    void u32(uint32_t v) { append_pod(v); }
    void i32(int32_t v) { append_pod(v); }
    void u64(uint64_t v) { append_pod(v); }
    void f32(float v) { append_pod(v); }
    void bytes(const uint8_t* p, size_t n) {
        if (n > 0) {
            buf_.insert(buf_.end(), p, p + n);
        }
    }

    void write_identity(const SnapshotIdentity& id) {
        u64(id.weight_digest);
        u64(id.config_digest);
        u32(id.plan_bits);
        u32(id.format_version);
    }

    std::vector<uint8_t> finish() { return std::move(buf_); }

private:
    template <typename T>
    void append_pod(T v) {
        const auto* raw = reinterpret_cast<const uint8_t*>(&v);
        buf_.insert(buf_.end(), raw, raw + sizeof(T));
    }

    std::vector<uint8_t> buf_;
};

class Reader {
public:
    explicit Reader(std::span<const uint8_t> data) : data_(data), payload_end_(data.size()) {}

    uint8_t u8() { return read_pod<uint8_t>(); }
    uint32_t u32() { return read_pod<uint32_t>(); }
    int32_t i32() { return read_pod<int32_t>(); }
    uint64_t u64() { return read_pod<uint64_t>(); }
    float f32() { return read_pod<float>(); }

    std::span<const uint8_t> bytes(size_t n) {
        if (n > payload_end_ - pos_) {
            throw std::invalid_argument("deepseek41 snapshot: unexpected end of payload");
        }
        auto out = data_.subspan(pos_, n);
        pos_ += n;
        return out;
    }

    SnapshotIdentity read_identity() {
        SnapshotIdentity id;
        id.weight_digest = u64();
        id.config_digest = u64();
        id.plan_bits = u32();
        id.format_version = u32();
        return id;
    }

    void require_eof() const {
        if (pos_ != payload_end_) {
            throw std::invalid_argument("deepseek41 snapshot: trailing bytes in record");
        }
    }

private:
    template <typename T>
    T read_pod() {
        if (sizeof(T) > payload_end_ - pos_) {
            throw std::invalid_argument("deepseek41 snapshot: unexpected end of payload");
        }
        T v{};
        std::memcpy(&v, data_.data() + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }

    std::span<const uint8_t> data_;
    size_t pos_ = 0;
    size_t payload_end_ = 0;
};

}  // namespace detail

inline uint64_t config_digest(const Config& cfg) {
    detail::Writer w;
    w.i32(cfg.vocab_size);
    w.i32(cfg.hidden_size);
    w.i32(cfg.num_layers);
    w.i32(cfg.num_heads);
    w.i32(cfg.head_dim);
    w.i32(cfg.rope_head_dim);
    w.i32(cfg.window_size);
    w.i32(cfg.index_n_heads);
    w.i32(cfg.index_head_dim);
    w.i32(cfg.index_topk);
    w.i32(cfg.candidate_source_layer);
    w.i32(cfg.candidate_topk_blocks);
    w.i32(cfg.candidate_block_size);
    w.i32(cfg.swa_main_group_size);
    w.i32(cfg.global_kv_group_size);
    w.i32(cfg.index_k_group_size);
    w.u32(static_cast<uint32_t>(cfg.kv_sources.size()));
    for (int s : cfg.kv_sources) {
        w.i32(s);
        w.i32(cfg.compress_ratio(s));
    }
    auto bytes = w.finish();
    return detail::fnv1a_64(bytes.data(), bytes.size());
}

// Batch-evaluate any unevaluated global KV slabs once before exporting blocks or anchor.
inline void prepare_export_eval(const Session& session) {
    session.check_not_paused();
    std::vector<Array> roots;
    roots.reserve(session.global_pools.size() * 2);
    for (const auto& pool : session.global_pools) {
        pool.collect_unevaluated_slab_roots(roots);
    }
    if (!roots.empty()) {
        mx::eval(roots);
    }
}

inline std::vector<uint8_t> export_block(const Session& session,
                                         const SnapshotIdentity& identity, int tok_end) {
    const int tok_start = tok_end - kSnapshotBlockTokens;
    constexpr size_t kBlockHeaderBytes = 4u + 4u + 24u + 4u + 4u + 4u;
    size_t exact_bytes = kBlockHeaderBytes;
    for (const auto& pool : session.global_pools) {
        const size_t count = static_cast<size_t>((tok_end - tok_start) / pool.ratio());
        exact_bytes += 16u + count * static_cast<size_t>(pool.main_stride() + pool.index_stride());
    }

    detail::Writer w;
    w.reserve(exact_bytes);
    w.u32(kBlockMagic);
    w.u32(kSnapshotVersion);
    w.write_identity(identity);
    w.i32(tok_start);
    w.i32(tok_end);
    w.u32(static_cast<uint32_t>(session.global_pools.size()));

    for (const auto& pool : session.global_pools) {
        const int ratio = pool.ratio();
        const int row_start = tok_start / ratio;
        const int count = (tok_end - tok_start) / ratio;
        w.i32(ratio);
        w.i32(count);
        w.i32(pool.main_stride());
        w.i32(pool.index_stride());
        pool.copy_planar_rows_into(row_start, count, w);
    }
    return w.finish();
}

inline std::vector<std::vector<uint8_t>> export_blocks(const Session& session,
                                                       const SnapshotIdentity& identity) {
    prepare_export_eval(session);
    const int count = session.cursor / kSnapshotBlockTokens;
    std::vector<std::vector<uint8_t>> blocks;
    blocks.reserve(static_cast<size_t>(count));
    for (int b = 1; b <= count; ++b) {
        blocks.push_back(export_block(session, identity, b * kSnapshotBlockTokens));
    }
    return blocks;
}

inline std::vector<uint8_t> export_anchor(const Session& session,
                                          const SnapshotIdentity& identity) {
    if (session.cone.active) {
        throw std::logic_error("flush the DeepSeek cone before exporting an anchor");
    }
    prepare_export_eval(session);
    const int block_end_tokens = (session.cursor / kSnapshotBlockTokens) * kSnapshotBlockTokens;

    size_t exact_bytes = (4u + 4u + 24u + 4u) + 4u;
    for (size_t i = 0; i < session.global_pools.size(); ++i) {
        const auto& pool = session.global_pools[i];
        const int tail_rows = pool.length() - (block_end_tokens / pool.ratio());
        exact_bytes += 20u;
        if (tail_rows > 0) {
            exact_bytes += static_cast<size_t>(tail_rows) *
                           static_cast<size_t>(pool.main_stride() + pool.index_stride());
        }
        const auto& pend = session.ratio2_pending[i];
        exact_bytes += 1u + 4u + 8u;
        if (pend.has_pending && pend.kv_f32 && pend.score_f32) {
            exact_bytes += (pend.kv_f32->size() + pend.score_f32->size()) * sizeof(float);
        }
    }
    exact_bytes += 4u;
    for (const auto& ring : session.swa_rings) {
        const int valid = std::min(ring.length(), ring.window_size());
        exact_bytes += 12u + static_cast<size_t>(valid) * static_cast<size_t>(ring.stride());
    }
    exact_bytes += static_cast<size_t>(kEngramHistoryLen) * 5u + 16u;

    detail::Writer w;
    w.reserve(exact_bytes);
    w.u32(kAnchorMagic);
    w.u32(kSnapshotVersion);
    w.write_identity(identity);
    w.i32(session.cursor);

    w.u32(static_cast<uint32_t>(session.global_pools.size()));
    for (size_t i = 0; i < session.global_pools.size(); ++i) {
        const auto& pool = session.global_pools[i];
        const int ratio = pool.ratio();
        const int tail_start = block_end_tokens / ratio;
        const int total_rows = pool.length();
        const int tail_rows = total_rows - tail_start;
        w.i32(ratio);
        w.i32(total_rows);
        w.i32(tail_rows);
        w.i32(pool.main_stride());
        w.i32(pool.index_stride());
        if (tail_rows > 0) {
            pool.copy_planar_rows_into(tail_start, tail_rows, w);
        }

        const auto& pend = session.ratio2_pending[i];
        w.u8(pend.has_pending ? 1 : 0);
        w.i32(pend.pending_pos);
        if (pend.has_pending && pend.kv_f32 && pend.score_f32) {
            auto kv_c = mx::contiguous(mx::astype(*pend.kv_f32, mx::float32));
            auto sc_c = mx::contiguous(mx::astype(*pend.score_f32, mx::float32));
            mx::eval({kv_c, sc_c});
            const uint32_t kv_len = static_cast<uint32_t>(kv_c.size());
            const uint32_t sc_len = static_cast<uint32_t>(sc_c.size());
            w.u32(kv_len);
            w.bytes(reinterpret_cast<const uint8_t*>(kv_c.data<float>()), kv_len * sizeof(float));
            w.u32(sc_len);
            w.bytes(reinterpret_cast<const uint8_t*>(sc_c.data<float>()), sc_len * sizeof(float));
        } else {
            w.u32(0);
            w.u32(0);
        }
    }

    w.u32(static_cast<uint32_t>(session.swa_rings.size()));
    for (const auto& ring : session.swa_rings) {
        const int valid = std::min(ring.length(), ring.window_size());
        w.i32(ring.length());
        w.i32(valid);
        w.i32(ring.stride());
        if (valid > 0) {
            auto chrono = ring.read_chronological_eval();
            w.bytes(chrono.data<uint8_t>(), static_cast<size_t>(valid) * ring.stride());
        }
    }

    for (int i = 0; i < kEngramHistoryLen; ++i) {
        w.i32(session.eng_hist[i]);
        w.u8(session.eng_hist_image[i]);
    }
    w.u64(session.rng.state);
    w.u64(session.rng.step_count);

    return w.finish();
}

class SnapshotImporter {
public:
    SnapshotImporter(Session& session,
                     std::span<const uint8_t> anchor_bytes,
                     const SnapshotIdentity& expected_identity,
                     int expected_cursor = -1)
        : session_(session),
          identity_(expected_identity),
          anchor_bytes_(anchor_bytes.begin(), anchor_bytes.end()),
          ar_(anchor_bytes_),
          staged_(session.config, session.context_limit, session.rng.state) {
        session.check_not_paused();
        staged_.bos_sink_guard = session.bos_sink_guard;
        if (ar_.u32() != kAnchorMagic) {
            throw std::invalid_argument("deepseek41 snapshot: invalid anchor magic");
        }
        if (ar_.u32() != kSnapshotVersion) {
            throw std::invalid_argument("deepseek41 snapshot: unsupported anchor version");
        }
        if (identity_.weight_digest == 0 || identity_.config_digest == 0) {
            throw std::invalid_argument("deepseek41 snapshot: unbound model identity");
        }
        if (!(ar_.read_identity() == identity_)) {
            throw std::invalid_argument("deepseek41 snapshot: anchor identity mismatch");
        }
        cursor_ = ar_.i32();
        if (cursor_ < 0 || cursor_ > session_.context_limit || (expected_cursor >= 0 && cursor_ != expected_cursor)) {
            throw std::invalid_argument("deepseek41 snapshot: anchor cursor out of bounds");
        }
        expected_blocks_ = cursor_ / kSnapshotBlockTokens;
        next_rows_.assign(staged_.global_pools.size(), 0);
        for (auto& pool : staged_.global_pools) {
            const int rows = cursor_ / pool.ratio();
            if (rows > 0) {
                pool.allocate_restored_slab(rows);
            }
        }
    }

    int expected_blocks() const noexcept { return expected_blocks_; }

    void stage_block(size_t index, std::span<const uint8_t> block) {
        if (index != static_cast<size_t>(next_block_) || next_block_ >= expected_blocks_) {
            throw std::invalid_argument("deepseek41 snapshot: block index out of order");
        }
        detail::Reader br(block);
        if (br.u32() != kBlockMagic) {
            throw std::invalid_argument("deepseek41 snapshot: invalid block magic");
        }
        if (br.u32() != kSnapshotVersion) {
            throw std::invalid_argument("deepseek41 snapshot: unsupported block version");
        }
        if (!(br.read_identity() == identity_)) {
            throw std::invalid_argument("deepseek41 snapshot: block identity mismatch");
        }
        const int tok_start = br.i32();
        const int tok_end = br.i32();
        if (tok_start != next_block_ * kSnapshotBlockTokens || tok_end != tok_start + kSnapshotBlockTokens) {
            throw std::invalid_argument("deepseek41 snapshot: non-contiguous block token range");
        }
        if (br.u32() != staged_.global_pools.size()) {
            throw std::invalid_argument("deepseek41 snapshot: block owner count mismatch");
        }
        for (size_t i = 0; i < staged_.global_pools.size(); ++i) {
            auto& pool = staged_.global_pools[i];
            const int ratio = br.i32();
            const int count = br.i32();
            const int main_stride = br.i32();
            const int index_stride = br.i32();
            if (ratio != pool.ratio() || count != kSnapshotBlockTokens / ratio ||
                main_stride != pool.main_stride() || index_stride != pool.index_stride()) {
                throw std::invalid_argument("deepseek41 snapshot: block geometry mismatch");
            }
            if (next_rows_[i] != tok_start / ratio) {
                throw std::invalid_argument("deepseek41 snapshot: non-contiguous pool row cursor");
            }
            auto mb = br.bytes(static_cast<size_t>(count) * static_cast<size_t>(main_stride));
            auto ib = br.bytes(static_cast<size_t>(count) * static_cast<size_t>(index_stride));
            pool.write_restored_rows(next_rows_[i], mb, ib, count);
            next_rows_[i] += count;
        }
        br.require_eof();
        ++next_block_;
    }

    void finish() {
        // The session can start and pause a prefill while the import runs.
        session_.check_not_paused();
        if (next_block_ != expected_blocks_) {
            throw std::invalid_argument("deepseek41 snapshot: block count does not match anchor cursor");
        }
        if (ar_.u32() != staged_.global_pools.size()) {
            throw std::invalid_argument("deepseek41 snapshot: anchor owner count mismatch");
        }
        for (size_t i = 0; i < staged_.global_pools.size(); ++i) {
            auto& pool = staged_.global_pools[i];
            const int ratio = ar_.i32();
            const int total_rows = ar_.i32();
            const int tail_rows = ar_.i32();
            const int main_stride = ar_.i32();
            const int index_stride = ar_.i32();
            if (ratio != pool.ratio() || main_stride != pool.main_stride() ||
                index_stride != pool.index_stride() || total_rows != cursor_ / ratio ||
                tail_rows < 0 || next_rows_[i] + tail_rows != total_rows) {
                throw std::invalid_argument("deepseek41 snapshot: anchor tail geometry mismatch");
            }
            if (tail_rows > 0) {
                auto mb = ar_.bytes(static_cast<size_t>(tail_rows) * static_cast<size_t>(main_stride));
                auto ib = ar_.bytes(static_cast<size_t>(tail_rows) * static_cast<size_t>(index_stride));
                pool.write_restored_rows(next_rows_[i], mb, ib, tail_rows);
                next_rows_[i] += tail_rows;
            }
            if (next_rows_[i] != total_rows) {
                throw std::invalid_argument("deepseek41 snapshot: total restored rows mismatch");
            }
            pool.set_restored_rows(total_rows);

            auto& pend = staged_.ratio2_pending[i];
            pend.has_pending = ar_.u8() != 0;
            pend.pending_pos = ar_.i32();
            const uint32_t kv_len = ar_.u32();
            const auto pending_width = pend.has_pending ? static_cast<uint32_t>(staged_.config.head_dim) : 0u;
            if (kv_len != pending_width) {
                throw std::invalid_argument("invalid DeepSeek snapshot pending KV width");
            }
            std::vector<float> kv_v(kv_len);
            for (uint32_t j = 0; j < kv_len; ++j) kv_v[j] = ar_.f32();
            const uint32_t sc_len = ar_.u32();
            if (sc_len != pending_width) {
                throw std::invalid_argument("invalid DeepSeek snapshot pending score width");
            }
            std::vector<float> sc_v(sc_len);
            for (uint32_t j = 0; j < sc_len; ++j) sc_v[j] = ar_.f32();
            if (pend.has_pending) {
                if (ratio != 2 || !(cursor_ % 2) || pend.pending_pos != cursor_ - 1) {
                    throw std::invalid_argument("deepseek41 snapshot: invalid ratio-2 pending state");
                }
                auto kb = mx::allocator::malloc(kv_len * sizeof(float));
                auto sb = mx::allocator::malloc(sc_len * sizeof(float));
                std::memcpy(kb.buffer().raw_ptr(), kv_v.data(), kv_len * sizeof(float));
                std::memcpy(sb.buffer().raw_ptr(), sc_v.data(), sc_len * sizeof(float));
                pend.kv_f32 = Array(std::move(kb), {1, static_cast<int>(kv_len)}, mx::float32);
                pend.score_f32 = Array(std::move(sb), {1, static_cast<int>(sc_len)}, mx::float32);
            }
        }

        if (ar_.u32() != staged_.swa_rings.size()) {
            throw std::invalid_argument("deepseek41 snapshot: SWA ring count mismatch");
        }
        for (size_t l = 0; l < staged_.swa_rings.size(); ++l) {
            auto& ring = staged_.swa_rings[l];
            const int rlen = ar_.i32();
            const int valid = ar_.i32();
            const int stride = ar_.i32();
            if (rlen != cursor_ || valid != std::min(cursor_, ring.window_size()) || stride != ring.stride()) {
                throw std::invalid_argument("deepseek41 snapshot: SWA ring geometry mismatch");
            }
            if (valid > 0) {
                auto sb = ar_.bytes(static_cast<size_t>(valid) * stride);
                ring.write_host_rows(rlen - valid, sb.data(), valid);
            }
            ring.set_length_unchecked(rlen);
        }

        for (int i = 0; i < kEngramHistoryLen; ++i) {
            staged_.eng_hist[i] = ar_.i32();
            staged_.eng_hist_image[i] = ar_.u8();
        }
        staged_.rng.state = ar_.u64();
        staged_.rng.step_count = ar_.u64();
        ar_.require_eof();

        staged_.cursor = cursor_;
        session_ = std::move(staged_);
    }

private:
    Session& session_;
    SnapshotIdentity identity_;
    std::vector<uint8_t> anchor_bytes_;
    detail::Reader ar_;
    Session staged_;
    int cursor_ = 0;
    int expected_blocks_ = 0;
    int next_block_ = 0;
    std::vector<int> next_rows_;
};

inline void import_snapshot(Session& session,
                            std::span<const std::span<const uint8_t>> blocks,
                            std::span<const uint8_t> anchor_bytes,
                            const SnapshotIdentity& expected_identity, int expected_cursor = -1) {
    SnapshotImporter importer(session, anchor_bytes, expected_identity, expected_cursor);
    if (static_cast<int>(blocks.size()) != importer.expected_blocks()) {
        throw std::invalid_argument("deepseek41 snapshot: block count does not match anchor cursor");
    }
    for (size_t b = 0; b < blocks.size(); ++b) {
        importer.stage_block(b, blocks[b]);
    }
    importer.finish();
}

inline void import_snapshot(Session& session,
                            const std::vector<std::vector<uint8_t>>& blocks,
                            std::span<const uint8_t> anchor,
                            const SnapshotIdentity& identity) {
    std::vector<std::span<const uint8_t>> records(blocks.begin(), blocks.end());
    import_snapshot(session, records, anchor, identity);
}

}  // namespace vf::dsv41
