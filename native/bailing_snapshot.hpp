#pragma once

// Versioned streaming block (256-token latent MLA KV) and anchor (KDA recurrent
// + short-conv + last_hidden) snapshot serialization for Bailing V3 sessions.
//
// Trunk MLA layers store rows [0, L). When NextN MTP is enabled, the MTP MLA
// layer trails the trunk by one row and stores [0, L - 1): block 0 carries rows
// [0, 255) and each block b >= 1 carries rows [256 * b - 1, 256 * (b + 1) - 1),
// so every block depends only on its token prefix. Both BF16 and Q8_0 modes
// serialize raw page bytes directly for bit-exact 0-ULP round trips.

#include "bailing.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace vf::bailing {

inline constexpr int kSnapshotBlockTokens = 256;
inline constexpr uint32_t kBlockMagic = 0x32424C42u;   // "BLB2"
inline constexpr uint32_t kAnchorMagic = 0x32414C42u;  // "BLA2"
inline constexpr uint32_t kSnapshotVersion = 1;

struct SnapshotIdentity {
    uint64_t weight_digest = 0;
    uint64_t config_digest = 0;
    uint8_t kv_mode = 0;
    uint8_t has_mtp = 0;
    uint32_t format_version = kSnapshotVersion;

    bool operator==(const SnapshotIdentity&) const = default;
};

namespace snap_detail {

inline uint64_t fnv1a_64(const uint8_t* data, size_t len, uint64_t seed = 14695981039346656037ULL) {
    uint64_t h = seed;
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
        u8(id.kv_mode);
        u8(id.has_mtp);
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

    std::span<const uint8_t> bytes(size_t n) {
        if (n > payload_end_ - pos_) {
            throw std::invalid_argument("bailing snapshot: unexpected end of payload");
        }
        auto out = data_.subspan(pos_, n);
        pos_ += n;
        return out;
    }

    SnapshotIdentity read_identity() {
        SnapshotIdentity id;
        id.weight_digest = u64();
        id.config_digest = u64();
        id.kv_mode = u8();
        id.has_mtp = u8();
        id.format_version = u32();
        return id;
    }

    void require_eof() const {
        if (pos_ != payload_end_) {
            throw std::invalid_argument("bailing snapshot: trailing bytes in record");
        }
    }

private:
    template <typename T>
    T read_pod() {
        if (sizeof(T) > payload_end_ - pos_) {
            throw std::invalid_argument("bailing snapshot: unexpected end of payload");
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

inline void hash_array_metadata(mx::Dtype dtype, const mx::Shape& shape, uint64_t& digest) {
    const int ndim = static_cast<int>(shape.size());
    digest = fnv1a_64(reinterpret_cast<const uint8_t*>(&ndim), sizeof(ndim), digest);
    const uint8_t dt = static_cast<uint8_t>(dtype.val());
    digest = fnv1a_64(&dt, sizeof(dt), digest);
    for (const int32_t dim : shape) {
        digest = fnv1a_64(reinterpret_cast<const uint8_t*>(&dim), sizeof(dim), digest);
    }
}

inline void hash_array_sample(const Array& arr, uint64_t& digest) {
    hash_array_metadata(arr.dtype(), arr.shape(), digest);
    const int ndim = arr.ndim();
    Array sample = arr;
    if (ndim == 2 && arr.shape(0) > 4) {
        sample = mx::slice(arr, {0, 0}, {4, arr.shape(1)});
    }
    Array c = mx::contiguous(sample);
    mx::eval(c);
    const size_t n = std::min<size_t>(c.nbytes(), 4096);
    if (n > 0) {
        digest = fnv1a_64(static_cast<const uint8_t*>(c.data<void>()), n, digest);
    }
}

inline std::vector<int> trunk_mla_layers(const BailingV3Config& cfg) {
    std::vector<int> out;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.is_mla_layer(l)) {
            out.push_back(l);
        }
    }
    return out;
}

inline std::vector<int> kda_layers(const BailingV3Config& cfg) {
    std::vector<int> out;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.is_kda_layer(l)) {
            out.push_back(l);
        }
    }
    return out;
}

inline Array array_from_bytes(std::span<const uint8_t> raw, mx::Shape shape, mx::Dtype dtype) {
    size_t expected = dtype.size();
    for (int dim : shape) {
        expected *= static_cast<size_t>(dim);
    }
    if (raw.size() != expected) {
        throw std::invalid_argument("bailing snapshot: tensor byte size mismatch");
    }
    if (dtype == mx::bfloat16) {
        return mx::array(reinterpret_cast<const mx::bfloat16_t*>(raw.data()), std::move(shape), dtype);
    }
    if (dtype == mx::float32) {
        return mx::array(reinterpret_cast<const float*>(raw.data()), std::move(shape), dtype);
    }
    if (dtype == mx::uint8) {
        return mx::array(raw.data(), std::move(shape), dtype);
    }
    throw std::invalid_argument("bailing snapshot: unsupported tensor dtype");
}

}  // namespace snap_detail

inline uint64_t config_digest(const BailingV3Config& cfg) {
    snap_detail::Writer w;
    w.i32(cfg.vocab_size);
    w.i32(cfg.hidden_size);
    w.i32(cfg.num_hidden_layers);
    w.i32(cfg.num_nextn_layers);
    w.i32(cfg.layer_group_size);
    w.i32(cfg.first_k_dense_replace);
    w.i32(cfg.num_heads);
    w.i32(cfg.head_dim);
    w.i32(cfg.dense_inter_size);
    w.i32(cfg.moe_inter_size);
    w.i32(cfg.num_experts);
    w.i32(cfg.top_k);
    w.i32(cfg.n_group);
    w.i32(cfg.topk_group);
    w.f32(cfg.routed_scaling_factor);
    w.i32(cfg.num_shared_experts);
    w.u8(cfg.q_lora_rank.has_value() ? 1 : 0);
    w.i32(cfg.q_lora_rank.value_or(0));
    w.i32(cfg.kv_lora_rank);
    w.i32(cfg.qk_nope_dim);
    w.i32(cfg.qk_rope_dim);
    w.i32(cfg.v_head_dim);
    w.i32(cfg.short_conv_kernel_size);
    w.f32(cfg.kda_lower_bound);
    w.i32(cfg.kda_chunk_size);
    w.f32(cfg.rms_norm_eps);
    w.f32(cfg.rope_theta);
    w.i32(cfg.max_position_embeddings);
    w.i32(cfg.original_max_position_embeddings);
    w.f32(cfg.yarn_factor);
    w.f32(cfg.yarn_mscale);
    w.f32(cfg.yarn_mscale_all_dim);
    w.f32(cfg.yarn_beta_fast);
    w.f32(cfg.yarn_beta_slow);
    w.u32(static_cast<uint32_t>(cfg.routed_swiglu_limits.size()));
    for (float v : cfg.routed_swiglu_limits) w.f32(v);
    w.u32(static_cast<uint32_t>(cfg.shared_swiglu_limits.size()));
    for (float v : cfg.shared_swiglu_limits) w.f32(v);
    auto bytes = w.finish();
    return snap_detail::fnv1a_64(bytes.data(), bytes.size());
}

inline SnapshotIdentity compute_identity(const BailingModel& model, LatentKvMode kv_mode) {
    SnapshotIdentity id;
    id.config_digest = config_digest(model.config);
    id.kv_mode = static_cast<uint8_t>(kv_mode);
    id.has_mtp = model.mtp.has_value() ? 1 : 0;
    id.format_version = kSnapshotVersion;

    uint64_t wd = 14695981039346656037ULL;
    // Exclude optional decode-only draft_lm_head so W=1 and W=2..4 share snapshots.
    uint64_t wb = model.weight_bytes() - (model.draft_lm_head ? model.draft_lm_head->nbytes() : 0u);
    const auto& cfg = model.config;
    if (model.word_embeddings.ndim() != 2 && model.streamed_embed) {
        wb += uint64_t(cfg.vocab_size) * cfg.hidden_size * sizeof(uint16_t);
    }
    const auto* head = std::get_if<PackedLmHead>(&model.lm_head);
    if (head) {
        wb -= head->nbytes();
        wb += size_t(head->weights.n) * head->weights.k * sizeof(uint16_t);
    }
    wd = snap_detail::fnv1a_64(reinterpret_cast<const uint8_t*>(&wb), sizeof(wb), wd);
    if (model.streamed_embed) {
        constexpr uint32_t rows[] = {0, 1, 2, 3};
        auto sample = glm_mmap_embed::lookup(model.streamed_embed,
            {rows, static_cast<size_t>(std::min(cfg.vocab_size, 4))}, cfg.vocab_size);
        mx::eval(sample);
        snap_detail::hash_array_metadata(mx::bfloat16, {cfg.vocab_size, cfg.hidden_size}, wd);
        wd = snap_detail::fnv1a_64(sample.data<uint8_t>(), std::min<size_t>(sample.nbytes(), 4096), wd);
    } else {
        snap_detail::hash_array_sample(model.word_embeddings, wd);
    }
    snap_detail::hash_array_sample(model.final_norm, wd);
    if (head) {
        snap_detail::hash_array_metadata(mx::bfloat16, {head->weights.n, head->weights.k}, wd);
        wd = snap_detail::fnv1a_64(head->snapshot_sample.data(), head->snapshot_sample.size(), wd);
    } else {
        snap_detail::hash_array_sample(std::get<LinearWeight>(model.lm_head).weight, wd);
    }
    if (!model.layers.empty()) {
        snap_detail::hash_array_sample(model.layers[0].input_layernorm, wd);
    }
    if (model.mtp) {
        snap_detail::hash_array_sample(model.mtp->eh_proj.weight, wd);
    }
    id.weight_digest = wd;
    return id;
}

inline std::vector<uint8_t> export_block(const BailingSession& session,
                                         const SnapshotIdentity& identity, int tok_end) {
    if (session.is_multimodal() || session.rope_pos() != session.position()) {
        throw std::invalid_argument("bailing snapshot: multimodal sessions cannot export snapshots");
    }
    if (tok_end <= 0 || tok_end % kSnapshotBlockTokens != 0 || tok_end > session.position()) {
        throw std::invalid_argument("bailing snapshot: invalid block end");
    }
    const auto& cfg = session.config();
    const int tok_start = tok_end - kSnapshotBlockTokens;
    const auto mla_layers = snap_detail::trunk_mla_layers(cfg);

    const bool has_mtp_kv = session.mtp_enabled && cfg.num_nextn_layers > 0;
    const int mtp_start = tok_start == 0 ? 0 : tok_start - 1;
    const int mtp_end = tok_end - 1;
    const int mtp_count = mtp_end - mtp_start;
    if (has_mtp_kv && mtp_end > session.mla_kv(cfg.num_hidden_layers).length()) {
        throw std::invalid_argument("bailing snapshot: MTP KV shorter than trunk position");
    }

    // Precompute exact serialized byte length so Writer allocates once.
    constexpr size_t kBlockHeaderBytes = 4u + 4u + 22u + 1u + 4u + 4u + 4u;
    size_t exact_bytes = kBlockHeaderBytes + 1u;
    for (int layer : mla_layers) {
        const size_t rb = static_cast<size_t>(session.mla_kv(layer).raw_row_bytes());
        exact_bytes += 8u + static_cast<size_t>(kSnapshotBlockTokens) * rb;
    }
    if (has_mtp_kv) {
        const size_t rb = static_cast<size_t>(session.mla_kv(cfg.num_hidden_layers).raw_row_bytes());
        exact_bytes += 12u + static_cast<size_t>(mtp_count) * rb;
    }

    snap_detail::Writer w;
    w.reserve(exact_bytes);
    w.u32(kBlockMagic);
    w.u32(kSnapshotVersion);
    w.write_identity(identity);
    w.u8(session.mtp_enabled ? 1 : 0);
    w.i32(tok_start);
    w.i32(tok_end);
    w.u32(static_cast<uint32_t>(mla_layers.size()));

    for (int layer : mla_layers) {
        const auto& pool = session.mla_kv(layer);
        const int row_bytes = pool.raw_row_bytes();
        w.i32(kSnapshotBlockTokens);
        w.i32(row_bytes);
        pool.copy_raw_rows_into(tok_start, kSnapshotBlockTokens, w);
    }

    w.u8(has_mtp_kv ? 1 : 0);
    if (has_mtp_kv) {
        const auto& pool = session.mla_kv(cfg.num_hidden_layers);
        const int row_bytes = pool.raw_row_bytes();
        w.i32(mtp_start);
        w.i32(mtp_count);
        w.i32(row_bytes);
        pool.copy_raw_rows_into(mtp_start, mtp_count, w);
    }
    return w.finish();
}

inline std::vector<uint8_t> export_anchor(const BailingSession& session,
                                          const SnapshotIdentity& identity) {
    if (session.is_multimodal() || session.rope_pos() != session.position()) {
        throw std::invalid_argument("bailing snapshot: multimodal sessions cannot export snapshots");
    }
    const auto& cfg = session.config();
    const int pos = session.position();
    if (pos < 0) {
        throw std::invalid_argument("bailing snapshot: negative session position");
    }
    const auto mla_layers = snap_detail::trunk_mla_layers(cfg);
    for (int layer : mla_layers) {
        if (session.mla_kv(layer).length() != pos) {
            throw std::invalid_argument("bailing snapshot: trunk MLA length does not match position");
        }
    }
    const bool has_mtp_kv = session.mtp_enabled && cfg.num_nextn_layers > 0;
    const int expected_mtp_len = (has_mtp_kv && pos > 0) ? (pos - 1) : 0;
    if (cfg.num_nextn_layers > 0 && session.mla_kv(cfg.num_hidden_layers).length() != expected_mtp_len) {
        throw std::invalid_argument("bailing snapshot: MTP MLA length does not match position");
    }

    const int block_end = (pos / kSnapshotBlockTokens) * kSnapshotBlockTokens;
    const int tail_rows = pos - block_end;

    // Batch-evaluate last_hidden and all KDA states once before reading host pointers.
    const auto kda_ids = snap_detail::kda_layers(cfg);
    std::vector<Array> eval_list;
    eval_list.reserve(1 + kda_ids.size() * 4);
    Array last_h(0.0f);
    if (session.has_last_hidden()) {
        last_h = mx::contiguous(mx::astype(session.last_hidden(), mx::bfloat16));
        eval_list.push_back(last_h);
    }
    struct KdaEval {
        Array cq, ck, cv, rec;
    };
    std::vector<KdaEval> kda_evals;
    kda_evals.reserve(kda_ids.size());
    for (int layer : kda_ids) {
        const auto& st = session.kda_state(layer);
        KdaEval ke{
            mx::contiguous(mx::astype(st.conv_q, mx::bfloat16)),
            mx::contiguous(mx::astype(st.conv_k, mx::bfloat16)),
            mx::contiguous(mx::astype(st.conv_v, mx::bfloat16)),
            mx::contiguous(mx::astype(st.recurrent, mx::float32)),
        };
        eval_list.push_back(ke.cq);
        eval_list.push_back(ke.ck);
        eval_list.push_back(ke.cv);
        eval_list.push_back(ke.rec);
        kda_evals.push_back(std::move(ke));
    }
    if (!eval_list.empty()) {
        mx::eval(eval_list);
    }

    const int mtp_tail_start = block_end == 0 ? 0 : block_end - 1;
    const int mtp_tail_end = pos > 0 ? pos - 1 : 0;
    const int mtp_tail_rows = mtp_tail_end - mtp_tail_start;

    size_t exact_bytes = (4u + 4u + 22u + 4u + 1u) + 4u;
    for (int layer : mla_layers) {
        const size_t rb = static_cast<size_t>(session.mla_kv(layer).raw_row_bytes());
        exact_bytes += 8u + static_cast<size_t>(tail_rows) * rb;
    }
    exact_bytes += 1u;
    if (has_mtp_kv) {
        const size_t rb = static_cast<size_t>(session.mla_kv(cfg.num_hidden_layers).raw_row_bytes());
        exact_bytes += 12u + static_cast<size_t>(mtp_tail_rows) * rb;
    }
    exact_bytes += 1u;
    if (session.has_last_hidden()) {
        exact_bytes += 4u + last_h.nbytes();
    }
    exact_bytes += 4u;
    for (const auto& ke : kda_evals) {
        exact_bytes += ke.cq.nbytes() + ke.ck.nbytes() + ke.cv.nbytes() + ke.rec.nbytes();
    }

    snap_detail::Writer w;
    w.reserve(exact_bytes);
    w.u32(kAnchorMagic);
    w.u32(kSnapshotVersion);
    w.write_identity(identity);
    w.i32(pos);
    w.u8(session.mtp_enabled ? 1 : 0);

    // Optional tail MLA rows when pos is not a multiple of 256.
    w.u32(static_cast<uint32_t>(mla_layers.size()));
    for (int layer : mla_layers) {
        const auto& pool = session.mla_kv(layer);
        const int row_bytes = pool.raw_row_bytes();
        w.i32(tail_rows);
        w.i32(row_bytes);
        if (tail_rows > 0) {
            pool.copy_raw_rows_into(block_end, tail_rows, w);
        }
    }

    w.u8(has_mtp_kv ? 1 : 0);
    if (has_mtp_kv) {
        const auto& pool = session.mla_kv(cfg.num_hidden_layers);
        const int row_bytes = pool.raw_row_bytes();
        w.i32(mtp_tail_start);
        w.i32(mtp_tail_rows);
        w.i32(row_bytes);
        if (mtp_tail_rows > 0) {
            pool.copy_raw_rows_into(mtp_tail_start, mtp_tail_rows, w);
        }
    }

    w.u8(session.has_last_hidden() ? 1 : 0);
    if (session.has_last_hidden()) {
        w.u32(static_cast<uint32_t>(cfg.hidden_size));
        w.bytes(static_cast<const uint8_t*>(last_h.data<void>()), last_h.nbytes());
    }

    w.u32(static_cast<uint32_t>(kda_ids.size()));
    for (const auto& ke : kda_evals) {
        w.bytes(static_cast<const uint8_t*>(ke.cq.data<void>()), ke.cq.nbytes());
        w.bytes(static_cast<const uint8_t*>(ke.ck.data<void>()), ke.ck.nbytes());
        w.bytes(static_cast<const uint8_t*>(ke.cv.data<void>()), ke.cv.nbytes());
        w.bytes(static_cast<const uint8_t*>(ke.rec.data<void>()), ke.rec.nbytes());
    }

    return w.finish();
}

// Streaming per-block importer that assembles each 4096-row latent KV page once
// directly from staged bytes (zero slice_update copies, O(page_rows) transient RAM).
class SnapshotImporter {
public:
    SnapshotImporter(BailingSession& target,
                     std::span<const uint8_t> anchor_record,
                     const SnapshotIdentity& expected_identity,
                     int expected_length)
        : target_(target),
          expected_identity_(expected_identity),
          expected_length_(expected_length),
          expected_blocks_(expected_length / kSnapshotBlockTokens),
          staged_(target.config(), target.kv_mode()),
          trunk_mla_(snap_detail::trunk_mla_layers(target.config())) {
        if (expected_length < 0 || expected_length > target.config().max_position_embeddings) {
            throw std::invalid_argument("bailing snapshot: length exceeds model max_position_embeddings");
        }
        staged_.mtp_enabled = target.mtp_enabled;

        snap_detail::Reader r(anchor_record);
        if (r.u32() != kAnchorMagic) {
            throw std::invalid_argument("bailing snapshot: bad anchor magic");
        }
        if (r.u32() != kSnapshotVersion) {
            throw std::invalid_argument("bailing snapshot: unsupported anchor version");
        }
        const auto id = r.read_identity();
        if (id != expected_identity_) {
            throw std::invalid_argument("bailing snapshot: anchor identity mismatch");
        }
        const int anchor_pos = r.i32();
        if (anchor_pos != expected_length_) {
            throw std::invalid_argument("bailing snapshot: anchor position mismatch");
        }
        const bool anchor_mtp = r.u8() != 0;
        if (anchor_mtp != target.mtp_enabled) {
            throw std::invalid_argument("bailing snapshot: anchor mtp_enabled mismatch");
        }

        const auto& cfg = target.config();
        const int block_end = expected_blocks_ * kSnapshotBlockTokens;
        const int expected_tail = expected_length_ - block_end;
        const int row_bytes = staged_.mla_kv(trunk_mla_.at(0)).raw_row_bytes();

        if (r.u32() != static_cast<uint32_t>(trunk_mla_.size())) {
            throw std::invalid_argument("bailing snapshot: anchor trunk MLA count mismatch");
        }
        trunk_tails_.resize(trunk_mla_.size());
        for (size_t i = 0; i < trunk_mla_.size(); ++i) {
            const int tr = r.i32();
            const int rb = r.i32();
            if (tr != expected_tail || rb != row_bytes) {
                throw std::invalid_argument("bailing snapshot: anchor trunk MLA geometry mismatch");
            }
            if (tr > 0) {
                auto span = r.bytes(static_cast<size_t>(tr) * static_cast<size_t>(rb));
                trunk_tails_[i].assign(span.begin(), span.end());
            }
        }

        const bool has_mtp_kv = staged_.mtp_enabled && cfg.num_nextn_layers > 0;
        if ((r.u8() != 0) != has_mtp_kv) {
            throw std::invalid_argument("bailing snapshot: anchor MTP KV presence mismatch");
        }
        if (has_mtp_kv) {
            const int expected_mtp_start = block_end == 0 ? 0 : block_end - 1;
            const int expected_mtp_end = expected_length_ > 0 ? expected_length_ - 1 : 0;
            const int expected_mtp_tail = expected_mtp_end - expected_mtp_start;
            const int ms = r.i32();
            const int mr = r.i32();
            const int rb = r.i32();
            if (ms != expected_mtp_start || mr != expected_mtp_tail || rb != row_bytes) {
                throw std::invalid_argument("bailing snapshot: anchor MTP MLA geometry mismatch");
            }
            mtp_tail_start_ = ms;
            mtp_tail_rows_ = mr;
            if (mr > 0) {
                auto span = r.bytes(static_cast<size_t>(mr) * static_cast<size_t>(rb));
                mtp_tail_.assign(span.begin(), span.end());
            }
        }

        const bool has_last_hidden = r.u8() != 0;
        if (expected_length_ > 0 && !has_last_hidden) {
            throw std::invalid_argument("bailing snapshot: missing last_hidden for non-empty session");
        }
        if (has_last_hidden) {
            const uint32_t hdim = r.u32();
            if (static_cast<int>(hdim) != cfg.hidden_size) {
                throw std::invalid_argument("bailing snapshot: last_hidden dimension mismatch");
            }
            auto span = r.bytes(static_cast<size_t>(cfg.hidden_size) * 2u);
            staged_.set_last_hidden(snap_detail::array_from_bytes(span, {1, cfg.hidden_size}, mx::bfloat16));
        }

        const auto kda_ids = snap_detail::kda_layers(cfg);
        if (r.u32() != static_cast<uint32_t>(kda_ids.size())) {
            throw std::invalid_argument("bailing snapshot: KDA layer count mismatch");
        }
        const int conv_h = cfg.conv_history_len();
        const int kda_d = cfg.kda_proj_dim();
        const size_t conv_bytes = static_cast<size_t>(conv_h) * static_cast<size_t>(kda_d) * 2u;
        const size_t rec_bytes = static_cast<size_t>(cfg.num_heads) * static_cast<size_t>(cfg.head_dim)
                                 * static_cast<size_t>(cfg.head_dim) * 4u;
        for (int layer : kda_ids) {
            auto& st = staged_.kda_state(layer);
            st.conv_q = snap_detail::array_from_bytes(r.bytes(conv_bytes), {conv_h, kda_d}, mx::bfloat16);
            st.conv_k = snap_detail::array_from_bytes(r.bytes(conv_bytes), {conv_h, kda_d}, mx::bfloat16);
            st.conv_v = snap_detail::array_from_bytes(r.bytes(conv_bytes), {conv_h, kda_d}, mx::bfloat16);
            st.recurrent = snap_detail::array_from_bytes(
                r.bytes(rec_bytes), {cfg.num_heads, cfg.head_dim, cfg.head_dim}, mx::float32);
        }
        r.require_eof();

        const size_t total_stages = trunk_mla_.size() + (has_mtp_kv ? 1u : 0u);
        stages_.resize(total_stages);
        for (size_t i = 0; i < trunk_mla_.size(); ++i) {
            stages_[i].layer = trunk_mla_[i];
            stages_[i].row_bytes = row_bytes;
        }
        if (has_mtp_kv) {
            stages_.back().layer = cfg.num_hidden_layers;
            stages_.back().row_bytes = row_bytes;
        }
    }

    void stage_block(size_t index, std::span<const uint8_t> block_record) {
        if (static_cast<int>(index) != next_block_ || next_block_ >= expected_blocks_) {
            throw std::invalid_argument("bailing snapshot: unexpected block index");
        }
        snap_detail::Reader r(block_record);
        if (r.u32() != kBlockMagic) {
            throw std::invalid_argument("bailing snapshot: bad block magic");
        }
        if (r.u32() != kSnapshotVersion) {
            throw std::invalid_argument("bailing snapshot: unsupported block version");
        }
        const auto id = r.read_identity();
        if (id != expected_identity_) {
            throw std::invalid_argument("bailing snapshot: block identity mismatch");
        }
        const bool block_mtp = r.u8() != 0;
        if (block_mtp != staged_.mtp_enabled) {
            throw std::invalid_argument("bailing snapshot: block mtp_enabled mismatch");
        }
        const int expected_start = next_block_ * kSnapshotBlockTokens;
        const int expected_end = expected_start + kSnapshotBlockTokens;
        const int tok_start = r.i32();
        const int tok_end = r.i32();
        if (tok_start != expected_start || tok_end != expected_end) {
            throw std::invalid_argument("bailing snapshot: block token range mismatch");
        }
        if (r.u32() != static_cast<uint32_t>(trunk_mla_.size())) {
            throw std::invalid_argument("bailing snapshot: block trunk MLA count mismatch");
        }
        const int row_bytes = stages_[0].row_bytes;
        for (size_t i = 0; i < trunk_mla_.size(); ++i) {
            const int rows = r.i32();
            const int rb = r.i32();
            if (rows != kSnapshotBlockTokens || rb != row_bytes) {
                throw std::invalid_argument("bailing snapshot: block trunk MLA geometry mismatch");
            }
            auto span = r.bytes(static_cast<size_t>(rows) * static_cast<size_t>(rb));
            write_stage_rows(stages_[i], tok_start, rows, span);
        }

        const bool has_mtp_kv = staged_.mtp_enabled && staged_.config().num_nextn_layers > 0;
        if ((r.u8() != 0) != has_mtp_kv) {
            throw std::invalid_argument("bailing snapshot: block MTP KV presence mismatch");
        }
        if (has_mtp_kv) {
            const int expected_mtp_start = tok_start == 0 ? 0 : tok_start - 1;
            const int expected_mtp_count = (tok_end - 1) - expected_mtp_start;
            const int ms = r.i32();
            const int mc = r.i32();
            const int rb = r.i32();
            if (ms != expected_mtp_start || mc != expected_mtp_count || rb != row_bytes) {
                throw std::invalid_argument("bailing snapshot: block MTP MLA geometry mismatch");
            }
            auto span = r.bytes(static_cast<size_t>(mc) * static_cast<size_t>(rb));
            write_stage_rows(stages_.back(), ms, mc, span);
        }
        r.require_eof();
        ++next_block_;
    }

    void finish() {
        if (next_block_ != expected_blocks_) {
            throw std::invalid_argument("bailing snapshot: missing blocks before finish");
        }
        const int block_end = expected_blocks_ * kSnapshotBlockTokens;
        const int tail_rows = expected_length_ - block_end;
        if (tail_rows > 0) {
            for (size_t i = 0; i < trunk_mla_.size(); ++i) {
                write_stage_rows(stages_[i], block_end, tail_rows, trunk_tails_[i]);
            }
        }
        const bool has_mtp_kv = staged_.mtp_enabled && staged_.config().num_nextn_layers > 0;
        if (has_mtp_kv && mtp_tail_rows_ > 0) {
            write_stage_rows(stages_.back(), mtp_tail_start_, mtp_tail_rows_, mtp_tail_);
        }

        std::vector<Array> pending;
        for (size_t i = 0; i < stages_.size(); ++i) {
            flush_stage(stages_[i], &pending);
            auto& pool = staged_.mla_kv(stages_[i].layer);
            const int target_len = (has_mtp_kv && i + 1 == stages_.size())
                                       ? (expected_length_ > 0 ? expected_length_ - 1 : 0)
                                       : expected_length_;
            if (stages_[i].expected_next_row != target_len) {
                throw std::invalid_argument("bailing snapshot: total imported rows mismatch");
            }
            pool.set_length(target_len);
        }
        staged_.set_position(expected_length_);
        staged_.collect_state_roots(pending);
        if (!pending.empty()) {
            mx::eval(pending);
        }
        target_ = std::move(staged_);
    }

private:
    struct PageStage {
        int layer = -1;
        int row_bytes = 0;
        int page_idx = -1;
        int page_rows = 0;
        int written_rows = 0;
        int expected_next_row = 0;
        std::optional<Array> arr;
    };

    void flush_stage(PageStage& st, std::vector<Array>* batch_eval = nullptr) {
        if (st.page_idx < 0 || !st.arr.has_value()) return;
        auto& pool = staged_.mla_kv(st.layer);
        const LatentKvMode mode = pool.mode();
        if (st.written_rows < st.page_rows) {
            const size_t written_bytes =
                static_cast<size_t>(st.written_rows) * static_cast<size_t>(st.row_bytes);
            const size_t total_bytes =
                static_cast<size_t>(st.page_rows) * static_cast<size_t>(st.row_bytes);
            if (total_bytes > st.arr->nbytes() || written_bytes > total_bytes) {
                throw std::runtime_error("bailing snapshot: page tail zero-fill out of bounds");
            }
            auto* dst = static_cast<uint8_t*>(st.arr->data<void>());
            if (!dst) {
                throw std::runtime_error("bailing snapshot: page buffer pointer is null");
            }
            std::memset(dst + written_bytes, 0, total_bytes - written_bytes);
        }
        Array data = std::move(*st.arr);
        st.arr.reset();
        if (batch_eval) {
            batch_eval->push_back(data);
        } else {
            mx::eval(data);
        }
        pool.install_page(static_cast<size_t>(st.page_idx),
                          std::make_shared<LatentKvPage>(st.page_rows, std::move(data), mode));
        st.page_idx = -1;
        st.page_rows = 0;
        st.written_rows = 0;
    }

    void write_stage_rows(PageStage& st, int row_start, int count, std::span<const uint8_t> src) {
        if (row_start < 0 || count < 0) {
            throw std::invalid_argument("bailing snapshot: negative row range");
        }
        if (row_start != st.expected_next_row) {
            throw std::invalid_argument("bailing snapshot: non-contiguous block row sequence");
        }
        const size_t expected_src =
            static_cast<size_t>(count) * static_cast<size_t>(st.row_bytes);
        if (src.size() != expected_src) {
            throw std::invalid_argument("bailing snapshot: source byte count mismatch");
        }
        const auto& pool = staged_.mla_kv(st.layer);
        const LatentKvMode mode = pool.mode();
        const mx::Dtype expected_dtype = mode == LatentKvMode::bf16 ? mx::bfloat16 : mx::uint8;
        const int expected_cols = mode == LatentKvMode::bf16 ? pool.latent_dim() : pool.q8_row_bytes();
        const int page_cap = pool.page_rows();
        const int max_rows = pool.max_rows();
        int off = 0;
        while (off < count) {
            const int pos = row_start + off;
            const int p_idx = pos / page_cap;
            const int p_off = pos % page_cap;
            const int p_rows = max_rows > 0 ? std::min(page_cap, max_rows - p_idx * page_cap) : page_cap;
            if (p_rows <= 0) {
                throw std::out_of_range("bailing snapshot: page exceeds max_position_embeddings");
            }
            if (st.page_idx != p_idx) {
                flush_stage(st);
                st.page_idx = p_idx;
                st.page_rows = p_rows;
                st.written_rows = 0;
                const size_t p_bytes =
                    static_cast<size_t>(p_rows) * static_cast<size_t>(st.row_bytes);
                auto buf = mx::allocator::malloc(std::max<size_t>(p_bytes, 1));
                st.arr.emplace(std::move(buf), mx::Shape{p_rows, expected_cols}, expected_dtype);
            }
            if (!st.arr.has_value() || st.arr->dtype() != expected_dtype ||
                !st.arr->flags().row_contiguous || st.arr->data<void>() == nullptr) {
                throw std::runtime_error("bailing snapshot: invalid staging page array");
            }
            const int take = std::min(count - off, st.page_rows - p_off);
            const size_t nbytes = static_cast<size_t>(take) * static_cast<size_t>(st.row_bytes);
            const size_t dst_off = static_cast<size_t>(p_off) * static_cast<size_t>(st.row_bytes);
            const size_t src_off = static_cast<size_t>(off) * static_cast<size_t>(st.row_bytes);
            if (dst_off + nbytes > st.arr->nbytes() || src_off + nbytes > src.size()) {
                throw std::runtime_error("bailing snapshot: staging copy out of bounds");
            }
            std::memcpy(static_cast<uint8_t*>(st.arr->data<void>()) + dst_off,
                        src.data() + src_off,
                        nbytes);
            st.written_rows = std::max(st.written_rows, p_off + take);
            off += take;
            if (p_off + take == st.page_rows) {
                flush_stage(st);
            }
        }
        st.expected_next_row += count;
    }

    BailingSession& target_;
    SnapshotIdentity expected_identity_;
    int expected_length_ = 0;
    int expected_blocks_ = 0;
    int next_block_ = 0;
    BailingSession staged_;
    std::vector<int> trunk_mla_;
    std::vector<std::vector<uint8_t>> trunk_tails_;
    int mtp_tail_start_ = 0;
    int mtp_tail_rows_ = 0;
    std::vector<uint8_t> mtp_tail_;
    std::vector<PageStage> stages_;
};

}  // namespace vf::bailing
