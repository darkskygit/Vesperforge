#pragma once

// Versioned streaming block (256-token paged global KV) and anchor (SWA ring KV,
// SConv history, DSpark MTP KV rings, and last target hiddens) snapshot
// serialization for Inkling-2 sessions.
//
// Global KV slots store rows [0, L) in 256-token prefix-shared blocks (VFB5).
// All O(1) recurrent/window states (40 SWA rings, 48 SConv histories, 3 DSpark
// MTP rings, 4 last target hiddens, and optional non-256 tail global rows) live
// in the anchor (VFA5). Payload integrity is verified by ContextStore SHA-256.
// SnapshotImporter assembles each 4096-row global page once directly into
// PagedKvPool with zero slice_update copies.

#include "inkling2.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace vf::inkling2 {

inline constexpr int kSnapshotBlockTokens = 256;
inline constexpr uint32_t kBlockMagic = 0x35424656u;   // "VFB5"
inline constexpr uint32_t kAnchorMagic = 0x35414656u;  // "VFA5"
inline constexpr uint32_t kSnapshotVersionV1 = 1;
inline constexpr uint32_t kSnapshotVersionV2 = 2;
inline constexpr uint32_t kSnapshotVersion = kSnapshotVersionV1;
inline constexpr uint8_t kSnapshotBlockEncodingBf16 = 0;
inline constexpr uint8_t kSnapshotBlockEncodingRot4Gs128 = 1;

struct SnapshotIdentity {
    uint64_t weight_digest = 0;
    uint64_t config_digest = 0;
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
            throw std::invalid_argument("inkling2 snapshot: unexpected end of payload");
        }
        auto out = data_.subspan(pos_, n);
        pos_ += n;
        return out;
    }

    SnapshotIdentity read_identity() {
        SnapshotIdentity id;
        id.weight_digest = u64();
        id.config_digest = u64();
        id.has_mtp = u8();
        id.format_version = u32();
        return id;
    }

    void require_eof() const {
        if (pos_ != payload_end_) {
            throw std::invalid_argument("inkling2 snapshot: trailing bytes in record");
        }
    }

private:
    template <typename T>
    T read_pod() {
        if (sizeof(T) > payload_end_ - pos_) {
            throw std::invalid_argument("inkling2 snapshot: unexpected end of payload");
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

inline void hash_array_shape(const mx::Shape& shape, mx::Dtype dtype, uint64_t& digest) {
    const int ndim = static_cast<int>(shape.size());
    digest = fnv1a_64(reinterpret_cast<const uint8_t*>(&ndim), sizeof(ndim), digest);
    const uint8_t dt = static_cast<uint8_t>(dtype.val());
    digest = fnv1a_64(&dt, sizeof(dt), digest);
    for (int d = 0; d < ndim; ++d) {
        const int32_t dim = shape[d];
        digest = fnv1a_64(reinterpret_cast<const uint8_t*>(&dim), sizeof(dim), digest);
    }
}

inline void hash_array_sample(const Array& arr, uint64_t& digest) {
    hash_array_shape(arr.shape(), arr.dtype(), digest);
    Array sample = arr;
    if (arr.ndim() == 2 && arr.shape(0) > 4) {
        sample = mx::slice(arr, {0, 0}, {4, arr.shape(1)});
    }
    Array c = mx::contiguous(sample);
    mx::eval(c);
    const size_t n = std::min<size_t>(c.nbytes(), 4096);
    if (n > 0) {
        digest = fnv1a_64(static_cast<const uint8_t*>(c.data<void>()), n, digest);
    }
}

inline std::vector<int> global_cache_ids(const Inkling2Config& cfg) {
    std::vector<int> out;
    for (int cid = 0; cid < cfg.num_visits(); ++cid) {
        if (cfg.is_global_cache_slot(cid)) {
            out.push_back(cid);
        }
    }
    return out;
}

inline std::vector<int> swa_cache_ids(const Inkling2Config& cfg) {
    std::vector<int> out;
    for (int cid = 0; cid < cfg.num_visits(); ++cid) {
        if (!cfg.is_global_cache_slot(cid)) {
            out.push_back(cid);
        }
    }
    return out;
}

inline Array bf16_array_from_bytes(std::span<const uint8_t> raw, mx::Shape shape) {
    size_t expected = 2u;
    for (int dim : shape) {
        expected *= static_cast<size_t>(dim);
    }
    if (raw.size() != expected) {
        throw std::invalid_argument("inkling2 snapshot: BF16 tensor byte size mismatch");
    }
    return mx::array(reinterpret_cast<const mx::bfloat16_t*>(raw.data()), std::move(shape), mx::bfloat16);
}

inline void write_swa_ring(Writer& w, const SwaRingKvCache& ring, const Array& k_eval, const Array& v_eval,
                           int stored_rows) {
    w.i32(ring.length());
    w.i32(ring.ring_capacity());
    w.u8(ring.allocated() ? 1 : 0);
    w.i32(stored_rows);
    if (ring.allocated() && stored_rows > 0) {
        w.bytes(static_cast<const uint8_t*>(k_eval.data<void>()), k_eval.nbytes());
        w.bytes(static_cast<const uint8_t*>(v_eval.data<void>()), v_eval.nbytes());
    }
}

inline void read_swa_ring(Reader& r, SwaRingKvCache& ring, int kv_heads, int head_dim) {
    const int len = r.i32();
    const int cap = r.i32();
    const bool alloc = r.u8() != 0;
    const int stored_rows = r.i32();
    if (len < 0 || cap != ring.ring_capacity() || stored_rows < 0 || stored_rows > cap) {
        throw std::invalid_argument("inkling2 snapshot: invalid SWA ring header");
    }
    const size_t row_bytes = static_cast<size_t>(kv_heads) * static_cast<size_t>(head_dim) * 2u;
    if (!alloc) {
        if (stored_rows != 0 || len != 0) {
            throw std::invalid_argument("inkling2 snapshot: unallocated SWA ring has non-zero rows");
        }
        ring.restore_raw(0, std::nullopt, std::nullopt);
        return;
    }
    const size_t total_bytes = static_cast<size_t>(cap) * row_bytes;
    const size_t used_bytes = static_cast<size_t>(stored_rows) * row_bytes;
    std::vector<uint8_t> k_buf(total_bytes, 0);
    std::vector<uint8_t> v_buf(total_bytes, 0);
    if (stored_rows > 0) {
        auto k_span = r.bytes(used_bytes);
        auto v_span = r.bytes(used_bytes);
        std::memcpy(k_buf.data(), k_span.data(), used_bytes);
        std::memcpy(v_buf.data(), v_span.data(), used_bytes);
    }
    Array k_arr = bf16_array_from_bytes(k_buf, {cap, kv_heads, head_dim});
    Array v_arr = bf16_array_from_bytes(v_buf, {cap, kv_heads, head_dim});
    ring.restore_raw(len, std::move(k_arr), std::move(v_arr));
}

}  // namespace snap_detail

inline uint64_t config_digest(const Inkling2Config& cfg) {
    snap_detail::Writer w;
    w.i32(cfg.vocab_size);
    w.i32(cfg.unpadded_vocab_size);
    w.i32(cfg.hidden_size);
    w.i32(cfg.num_hidden_layers);
    w.i32(cfg.max_position_embeddings);
    w.f32(cfg.rms_norm_eps);
    w.f32(cfg.final_logit_softcapping);
    w.i32(cfg.num_attention_heads);
    w.i32(cfg.num_key_value_heads);
    w.i32(cfg.head_dim);
    w.i32(cfg.sliding_window_size);
    w.i32(cfg.swa_ring_slack);
    w.i32(cfg.sconv_kernel_size);
    w.i32(cfg.d_rel);
    w.i32(cfg.rel_extent);
    w.f32(cfg.qk_l2_clip_threshold);
    w.f32(cfg.rel_l2_clip_threshold);
    w.i32(cfg.log_scaling_n_floor);
    w.f32(cfg.log_scaling_alpha);
    w.i32(cfg.n_layers_per_attn_res_block);
    w.i32(cfg.core_start);
    w.i32(cfg.core_end);
    w.i32(cfg.num_passes);
    w.i32(cfg.gate_rank);
    w.i32(cfg.n_routed_experts);
    w.i32(cfg.num_experts_per_tok);
    w.i32(cfg.intermediate_size);
    w.f32(cfg.route_scale);
    w.f32(cfg.mlp_gate_softcap);
    w.f32(cfg.mlp_up_softcap);
    w.i32(cfg.nvfp4_layer_count);
    w.u8(cfg.has_mtp ? 1 : 0);
    w.i32(cfg.mtp_num_layers);
    w.i32(cfg.mtp_intermediate_size);
    w.f32(cfg.mtp_rope_theta);
    w.i32(cfg.mtp_block_size);
    w.i32(cfg.mtp_markov_rank);
    for (int id : cfg.mtp_target_layer_ids) w.i32(id);
    auto bytes = w.finish();
    return snap_detail::fnv1a_64(bytes.data(), bytes.size());
}

inline SnapshotIdentity compute_identity(const Inkling2Model& model) {
    SnapshotIdentity id;
    id.config_digest = config_digest(model.config);
    id.has_mtp = model.mtp.has_value() ? 1 : 0;
    id.format_version = kSnapshotVersion;

    uint64_t wd = 14695981039346656037ULL;
    uint64_t wb = model.weight_bytes();
    if (model.packed_unembed) {
        wb -= model.packed_unembed->nbytes();
        wb += model.packed_unembed->dense_nbytes();
    }
    wd = snap_detail::fnv1a_64(reinterpret_cast<const uint8_t*>(&wb), sizeof(wb), wd);
    snap_detail::hash_array_sample(model.embed, wd);
    snap_detail::hash_array_sample(model.embed_norm, wd);
    snap_detail::hash_array_sample(model.norm, wd);
    if (const auto& head = model.packed_unembed) {
        snap_detail::hash_array_shape({head->rows(), head->weights.k}, mx::bfloat16, wd);
        wd = snap_detail::fnv1a_64(head->snapshot_sample.data(), head->snapshot_sample.size(), wd);
    } else {
        snap_detail::hash_array_sample(model.unembed, wd);
    }
    if (!model.layers.empty()) {
        snap_detail::hash_array_sample(model.layers[0].mlp_norm, wd);
    }
    if (model.mtp) {
        snap_detail::hash_array_sample(model.mtp->fuse_weight, wd);
        snap_detail::hash_array_sample(model.mtp->norm, wd);
        if (!model.mtp->layers.empty()) {
            snap_detail::hash_array_sample(model.mtp->layers[0].q_proj, wd);
        }
        snap_detail::hash_array_sample(model.mtp->markov_w1, wd);
    }
    id.weight_digest = wd;
    return id;
}

inline std::vector<uint8_t> export_block(const Inkling2Session& session,
                                         const SnapshotIdentity& identity, int tok_end) {
    if (session.is_multimodal()) {
        throw std::invalid_argument("inkling2 snapshot: multimodal sessions cannot be snapshotted");
    }
    if (tok_end <= 0 || tok_end % kSnapshotBlockTokens != 0 || tok_end > session.position()) {
        throw std::invalid_argument("inkling2 snapshot: invalid block end");
    }
    const auto& cfg = session.config();
    const int tok_start = tok_end - kSnapshotBlockTokens;
    const auto global_ids = snap_detail::global_cache_ids(cfg);
    const int row_bytes = cfg.num_key_value_heads * cfg.head_dim * 2;
    const size_t slot_bytes = static_cast<size_t>(kSnapshotBlockTokens) * static_cast<size_t>(row_bytes);
    const bool use_v2 = session.has_rot4_pages();
    const uint32_t version = use_v2 ? kSnapshotVersionV2 : kSnapshotVersionV1;
    SnapshotIdentity out_id = identity;
    out_id.format_version = version;

    snap_detail::Writer w;
    constexpr size_t kBlockHeaderBytes = 4u + 4u + 21u + 4u + 4u + 4u;
    const size_t exact_bytes = kBlockHeaderBytes + global_ids.size() * (13u + 2u * slot_bytes);
    w.reserve(exact_bytes);
    w.u32(kBlockMagic);
    w.u32(version);
    w.write_identity(out_id);
    w.i32(tok_start);
    w.i32(tok_end);
    w.u32(static_cast<uint32_t>(global_ids.size()));

    for (int cid : global_ids) {
        const auto& pool = session.kv_slot(cid).global_pool;
        w.i32(cid);
        w.i32(kSnapshotBlockTokens);
        w.i32(row_bytes);
        if (!use_v2) {
            pool.copy_raw_rows_into(tok_start, kSnapshotBlockTokens, w);
        } else {
            const size_t page_idx = static_cast<size_t>(tok_start / pool.page_rows());
            const bool is_rot4 = pool.raw_page(page_idx).is_rot4();
            w.u8(is_rot4 ? kSnapshotBlockEncodingRot4Gs128 : kSnapshotBlockEncodingBf16);
            if (is_rot4) {
                pool.copy_rot4_rows_into(tok_start, kSnapshotBlockTokens, w);
            } else {
                pool.copy_raw_rows_into(tok_start, kSnapshotBlockTokens, w);
            }
        }
    }
    return w.finish();
}

inline std::vector<uint8_t> export_anchor(const Inkling2Session& session,
                                          const SnapshotIdentity& identity) {
    if (session.is_multimodal()) {
        throw std::invalid_argument("inkling2 snapshot: multimodal sessions cannot be snapshotted");
    }
    const auto& cfg = session.config();
    const int pos = session.position();
    if (pos < 0) {
        throw std::invalid_argument("inkling2 snapshot: negative session position");
    }
    const auto global_ids = snap_detail::global_cache_ids(cfg);
    const auto swa_ids = snap_detail::swa_cache_ids(cfg);
    for (int cid : global_ids) {
        if (session.kv_slot(cid).length() != pos) {
            throw std::invalid_argument("inkling2 snapshot: global KV length does not match position");
        }
    }
    for (int cid : swa_ids) {
        if (session.kv_slot(cid).length() != pos) {
            throw std::invalid_argument("inkling2 snapshot: SWA KV length does not match position");
        }
    }

    const int block_end = (pos / kSnapshotBlockTokens) * kSnapshotBlockTokens;
    const int tail_rows = pos - block_end;
    const int row_bytes = cfg.num_key_value_heads * cfg.head_dim * 2;
    const bool has_mtp_state = cfg.has_mtp && identity.has_mtp != 0 && !session.dspark_disabled();
    if (has_mtp_state) {
        for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
            const auto& ring = session.mtp_kv(ml).swa_ring;
            if (ring.length() != pos) {
                throw std::invalid_argument("inkling2 snapshot: MTP KV length does not match position");
            }
            if (pos > 0 && !ring.allocated()) {
                throw std::invalid_argument(
                    "inkling2 snapshot: MTP KV ring unallocated at non-zero position");
            }
            if (ring.valid_rows() < std::min(pos, ring.ring_capacity())) {
                throw std::invalid_argument(
                    "inkling2 snapshot: MTP KV ring has pruned tail gap at non-zero position");
            }
        }
        if (pos > 0 && !session.has_last_target_hiddens()) {
            throw std::invalid_argument(
                "inkling2 snapshot: missing last target hiddens at non-zero position");
        }
    }

    // Batch-evaluate SWA rings, SConv states, MTP rings, and last target hiddens once.
    std::vector<Array> eval_list;
    struct RingEval {
        int cid = 0;
        int stored_rows = 0;
        Array k{0.0f};
        Array v{0.0f};
    };
    std::vector<RingEval> swa_evals;
    swa_evals.reserve(swa_ids.size());
    for (int cid : swa_ids) {
        const auto& ring = session.kv_slot(cid).swa_ring;
        RingEval re;
        re.cid = cid;
        if (ring.allocated() && ring.length() > 0) {
            re.stored_rows = std::min(ring.length(), ring.ring_capacity());
            re.k = mx::contiguous(mx::slice(
                ring.raw_k(), {0, 0, 0}, {re.stored_rows, cfg.num_key_value_heads, cfg.head_dim}));
            re.v = mx::contiguous(mx::slice(
                ring.raw_v(), {0, 0, 0}, {re.stored_rows, cfg.num_key_value_heads, cfg.head_dim}));
            eval_list.push_back(re.k);
            eval_list.push_back(re.v);
        }
        swa_evals.push_back(std::move(re));
    }

    struct SconvEval {
        Array kc{0.0f}, vc{0.0f}, ac{0.0f}, mc{0.0f};
    };
    const int visits = cfg.num_visits();
    std::vector<SconvEval> sconv_evals;
    sconv_evals.reserve(static_cast<size_t>(visits));
    for (int cid = 0; cid < visits; ++cid) {
        const auto& sc = session.sconv_state(cid);
        SconvEval se{
            mx::contiguous(mx::astype(sc.k_conv, mx::bfloat16)),
            mx::contiguous(mx::astype(sc.v_conv, mx::bfloat16)),
            mx::contiguous(mx::astype(sc.attn_conv, mx::bfloat16)),
            mx::contiguous(mx::astype(sc.mlp_conv, mx::bfloat16)),
        };
        eval_list.push_back(se.kc);
        eval_list.push_back(se.vc);
        eval_list.push_back(se.ac);
        eval_list.push_back(se.mc);
        sconv_evals.push_back(std::move(se));
    }

    std::vector<RingEval> mtp_evals;
    std::vector<Array> last_h_evals;
    if (has_mtp_state) {
        mtp_evals.reserve(static_cast<size_t>(cfg.mtp_num_layers));
        for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
            const auto& ring = session.mtp_kv(ml).swa_ring;
            RingEval re;
            re.cid = ml;
            if (ring.allocated() && ring.length() > 0) {
                re.stored_rows = std::min(ring.length(), ring.ring_capacity());
                re.k = mx::contiguous(mx::slice(
                    ring.raw_k(), {0, 0, 0}, {re.stored_rows, cfg.num_key_value_heads, cfg.head_dim}));
                re.v = mx::contiguous(mx::slice(
                    ring.raw_v(), {0, 0, 0}, {re.stored_rows, cfg.num_key_value_heads, cfg.head_dim}));
                eval_list.push_back(re.k);
                eval_list.push_back(re.v);
            }
            mtp_evals.push_back(std::move(re));
        }
        if (session.has_last_target_hiddens()) {
            last_h_evals.reserve(session.last_target_hiddens().size());
            for (const auto& h : session.last_target_hiddens()) {
                Array hc = mx::contiguous(mx::astype(h, mx::bfloat16));
                eval_list.push_back(hc);
                last_h_evals.push_back(std::move(hc));
            }
        }
    }
    if (!eval_list.empty()) {
        mx::eval(eval_list);
    }

    // Precompute exact serialized byte length so Writer allocates once.
    const size_t tail_bytes = static_cast<size_t>(tail_rows) * static_cast<size_t>(row_bytes);
    size_t exact_bytes = (4u + 4u + 21u + 4u + 1u)
        + 4u + global_ids.size() * (12u + 2u * tail_bytes)
        + 4u;
    for (const auto& re : swa_evals) {
        const auto& ring = session.kv_slot(re.cid).swa_ring;
        exact_bytes += 4u + 13u;
        if (ring.allocated() && re.stored_rows > 0) {
            exact_bytes += re.k.nbytes() + re.v.nbytes();
        }
    }
    exact_bytes += 4u;
    for (const auto& se : sconv_evals) {
        exact_bytes += se.kc.nbytes() + se.vc.nbytes() + se.ac.nbytes() + se.mc.nbytes();
    }
    exact_bytes += 1u;
    if (has_mtp_state) {
        exact_bytes += 4u;
        for (const auto& re : mtp_evals) {
            const auto& ring = session.mtp_kv(re.cid).swa_ring;
            exact_bytes += 13u;
            if (ring.allocated() && re.stored_rows > 0) {
                exact_bytes += re.k.nbytes() + re.v.nbytes();
            }
        }
        exact_bytes += 4u;
        for (const auto& h : last_h_evals) {
            exact_bytes += 4u + h.nbytes();
        }
    }

    const bool use_v2 = session.has_rot4_pages();
    const uint32_t version = use_v2 ? kSnapshotVersionV2 : kSnapshotVersionV1;
    SnapshotIdentity out_id = identity;
    out_id.format_version = version;

    snap_detail::Writer w;
    w.reserve(exact_bytes);
    w.u32(kAnchorMagic);
    w.u32(version);
    w.write_identity(out_id);
    w.i32(pos);
    w.u8(session.dspark_disabled() ? 1 : 0);

    // 1. Optional non-256 tail rows for the global KV slots.
    w.u32(static_cast<uint32_t>(global_ids.size()));
    for (int cid : global_ids) {
        w.i32(cid);
        w.i32(tail_rows);
        w.i32(row_bytes);
        if (tail_rows > 0) {
            session.kv_slot(cid).global_pool.copy_raw_rows_into(block_end, tail_rows, w);
        }
    }

    // 2. 40 SWA rings.
    w.u32(static_cast<uint32_t>(swa_evals.size()));
    for (const auto& re : swa_evals) {
        w.i32(re.cid);
        snap_detail::write_swa_ring(w, session.kv_slot(re.cid).swa_ring, re.k, re.v, re.stored_rows);
    }

    // 3. 48 SConv states.
    w.u32(static_cast<uint32_t>(sconv_evals.size()));
    for (const auto& se : sconv_evals) {
        w.bytes(static_cast<const uint8_t*>(se.kc.data<void>()), se.kc.nbytes());
        w.bytes(static_cast<const uint8_t*>(se.vc.data<void>()), se.vc.nbytes());
        w.bytes(static_cast<const uint8_t*>(se.ac.data<void>()), se.ac.nbytes());
        w.bytes(static_cast<const uint8_t*>(se.mc.data<void>()), se.mc.nbytes());
    }

    // 4. DSpark MTP rings + last_target_hiddens.
    w.u8(has_mtp_state ? 1 : 0);
    if (has_mtp_state) {
        w.u32(static_cast<uint32_t>(mtp_evals.size()));
        for (const auto& re : mtp_evals) {
            snap_detail::write_swa_ring(w, session.mtp_kv(re.cid).swa_ring, re.k, re.v, re.stored_rows);
        }
        w.u32(static_cast<uint32_t>(last_h_evals.size()));
        for (const auto& h : last_h_evals) {
            w.u32(static_cast<uint32_t>(cfg.hidden_size));
            w.bytes(static_cast<const uint8_t*>(h.data<void>()), h.nbytes());
        }
    }

    return w.finish();
}

// Streaming per-block importer that copies global KV rows into their final MLX pages.
class SnapshotImporter {
public:
    SnapshotImporter(Inkling2Session& target,
                     std::span<const uint8_t> anchor_record,
                     const SnapshotIdentity& expected_identity,
                     int expected_length)
        : target_(target),
          expected_identity_(expected_identity),
          expected_length_(expected_length),
          expected_blocks_(expected_length / kSnapshotBlockTokens),
          staged_(target.config()),
          global_ids_(snap_detail::global_cache_ids(target.config())) {
        const auto& cfg = target.config();
        if (expected_length < 0 || expected_length > cfg.max_position_embeddings) {
            throw std::invalid_argument("inkling2 snapshot: length exceeds model max_position_embeddings");
        }

        snap_detail::Reader r(anchor_record);
        if (r.u32() != kAnchorMagic) {
            throw std::invalid_argument("inkling2 snapshot: bad anchor magic");
        }
        anchor_version_ = r.u32();
        if (anchor_version_ != kSnapshotVersionV1 && anchor_version_ != kSnapshotVersionV2) {
            throw std::invalid_argument("inkling2 snapshot: unsupported anchor version");
        }
        const auto id = r.read_identity();
        if (id.weight_digest != expected_identity_.weight_digest ||
            id.config_digest != expected_identity_.config_digest ||
            id.has_mtp != expected_identity_.has_mtp ||
            id.format_version != anchor_version_) {
            throw std::invalid_argument("inkling2 snapshot: anchor identity mismatch");
        }
        expected_identity_.format_version = anchor_version_;
        if (r.i32() != expected_length_) {
            throw std::invalid_argument("inkling2 snapshot: anchor position mismatch");
        }
        const bool anchor_dspark_disabled = r.u8() != 0;
        if (anchor_dspark_disabled) {
            staged_.disable_dspark();
        }

        const int block_end = expected_blocks_ * kSnapshotBlockTokens;
        const int expected_tail = expected_length_ - block_end;
        const int row_bytes = cfg.num_key_value_heads * cfg.head_dim * 2;

        // 1. Optional tail global KV rows.
        if (r.u32() != static_cast<uint32_t>(global_ids_.size())) {
            throw std::invalid_argument("inkling2 snapshot: anchor global KV slot count mismatch");
        }
        tail_k_.resize(global_ids_.size());
        tail_v_.resize(global_ids_.size());
        for (size_t i = 0; i < global_ids_.size(); ++i) {
            const int cid = r.i32();
            const int tr = r.i32();
            const int rb = r.i32();
            if (cid != global_ids_[i] || tr != expected_tail || rb != row_bytes) {
                throw std::invalid_argument("inkling2 snapshot: anchor global KV geometry mismatch");
            }
            if (tr > 0) {
                const size_t total = static_cast<size_t>(tr) * static_cast<size_t>(rb);
                auto ks = r.bytes(total);
                auto vs = r.bytes(total);
                tail_k_[i].assign(ks.begin(), ks.end());
                tail_v_[i].assign(vs.begin(), vs.end());
            }
        }

        // 2. SWA rings.
        const auto swa_ids = snap_detail::swa_cache_ids(cfg);
        if (r.u32() != static_cast<uint32_t>(swa_ids.size())) {
            throw std::invalid_argument("inkling2 snapshot: SWA slot count mismatch");
        }
        for (int expected_cid : swa_ids) {
            if (r.i32() != expected_cid) {
                throw std::invalid_argument("inkling2 snapshot: SWA slot id mismatch");
            }
            snap_detail::read_swa_ring(
                r, staged_.kv_slot(expected_cid).swa_ring, cfg.num_key_value_heads, cfg.head_dim);
            if (staged_.kv_slot(expected_cid).length() != expected_length_) {
                throw std::invalid_argument("inkling2 snapshot: SWA ring length mismatch");
            }
        }

        // 3. SConv states.
        const int visits = cfg.num_visits();
        if (r.u32() != static_cast<uint32_t>(visits)) {
            throw std::invalid_argument("inkling2 snapshot: SConv slot count mismatch");
        }
        const int hist = cfg.conv_history_len();
        const size_t kv_conv_bytes = static_cast<size_t>(hist) * static_cast<size_t>(cfg.kv_dim()) * 2u;
        const size_t h_conv_bytes = static_cast<size_t>(hist) * static_cast<size_t>(cfg.hidden_size) * 2u;
        for (int cid = 0; cid < visits; ++cid) {
            auto& sc = staged_.sconv_state(cid);
            sc.k_conv = snap_detail::bf16_array_from_bytes(r.bytes(kv_conv_bytes), {hist, cfg.kv_dim()});
            sc.v_conv = snap_detail::bf16_array_from_bytes(r.bytes(kv_conv_bytes), {hist, cfg.kv_dim()});
            sc.attn_conv = snap_detail::bf16_array_from_bytes(r.bytes(h_conv_bytes), {hist, cfg.hidden_size});
            sc.mlp_conv = snap_detail::bf16_array_from_bytes(r.bytes(h_conv_bytes), {hist, cfg.hidden_size});
        }

        // 4. DSpark MTP rings + last_target_hiddens.
        const bool expected_mtp = cfg.has_mtp && expected_identity_.has_mtp != 0 && !anchor_dspark_disabled;
        const bool has_mtp_state = r.u8() != 0;
        if (has_mtp_state != expected_mtp) {
            throw std::invalid_argument("inkling2 snapshot: anchor MTP state presence mismatch");
        }
        if (has_mtp_state) {
            if (r.u32() != static_cast<uint32_t>(cfg.mtp_num_layers)) {
                throw std::invalid_argument("inkling2 snapshot: MTP layer count mismatch");
            }
            for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
                snap_detail::read_swa_ring(
                    r, staged_.mtp_kv(ml).swa_ring, cfg.num_key_value_heads, cfg.head_dim);
                if (staged_.mtp_kv(ml).length() != expected_length_) {
                    throw std::invalid_argument("inkling2 snapshot: MTP ring length mismatch");
                }
            }
            const uint32_t hcount = r.u32();
            if (expected_length_ > 0 && hcount != 4u) {
                throw std::invalid_argument("inkling2 snapshot: expected 4 last target hiddens");
            }
            std::vector<Array> last_h;
            last_h.reserve(hcount);
            for (uint32_t i = 0; i < hcount; ++i) {
                if (static_cast<int>(r.u32()) != cfg.hidden_size) {
                    throw std::invalid_argument("inkling2 snapshot: target hidden dimension mismatch");
                }
                auto span = r.bytes(static_cast<size_t>(cfg.hidden_size) * 2u);
                last_h.push_back(snap_detail::bf16_array_from_bytes(span, {1, cfg.hidden_size}));
            }
            staged_.set_last_target_hiddens(std::move(last_h));
        }
        r.require_eof();

        stages_.resize(global_ids_.size());
        for (size_t i = 0; i < global_ids_.size(); ++i) {
            stages_[i].cid = global_ids_[i];
            stages_[i].row_bytes = row_bytes;
        }
    }

    void stage_block(size_t index, std::span<const uint8_t> block_record) {
        if (static_cast<int>(index) != next_block_ || next_block_ >= expected_blocks_) {
            throw std::invalid_argument("inkling2 snapshot: unexpected block index");
        }
        snap_detail::Reader r(block_record);
        if (r.u32() != kBlockMagic) {
            throw std::invalid_argument("inkling2 snapshot: bad block magic");
        }
        if (r.u32() != anchor_version_) {
            throw std::invalid_argument("inkling2 snapshot: unsupported block version");
        }
        if (r.read_identity() != expected_identity_) {
            throw std::invalid_argument("inkling2 snapshot: block identity mismatch");
        }
        const int expected_start = next_block_ * kSnapshotBlockTokens;
        const int expected_end = expected_start + kSnapshotBlockTokens;
        if (r.i32() != expected_start || r.i32() != expected_end) {
            throw std::invalid_argument("inkling2 snapshot: block token range mismatch");
        }
        if (r.u32() != static_cast<uint32_t>(global_ids_.size())) {
            throw std::invalid_argument("inkling2 snapshot: block global slot count mismatch");
        }
        const int row_bytes = stages_[0].row_bytes;
        const int kv_heads = staged_.config().num_key_value_heads;
        for (size_t i = 0; i < global_ids_.size(); ++i) {
            const int cid = r.i32();
            const int rows = r.i32();
            const int rb = r.i32();
            if (cid != global_ids_[i] || rows != kSnapshotBlockTokens || rb != row_bytes) {
                throw std::invalid_argument("inkling2 snapshot: block global KV geometry mismatch");
            }
            uint8_t encoding = kSnapshotBlockEncodingBf16;
            if (anchor_version_ == kSnapshotVersionV2) {
                encoding = r.u8();
            }
            if (encoding == kSnapshotBlockEncodingBf16) {
                const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(rb);
                auto k_span = r.bytes(total);
                auto v_span = r.bytes(total);
                write_stage_rows(stages_[i], expected_start, rows, k_span, v_span);
            } else if (encoding == kSnapshotBlockEncodingRot4Gs128) {
                const size_t q_bytes = static_cast<size_t>(rows) * static_cast<size_t>(kv_heads) * 64u;
                const size_t s_bytes = static_cast<size_t>(rows) * static_cast<size_t>(kv_heads) * 2u;
                auto kq_span = r.bytes(q_bytes);
                auto vq_span = r.bytes(q_bytes);
                auto ks_span = r.bytes(s_bytes);
                auto vs_span = r.bytes(s_bytes);
                write_stage_rot4_rows(stages_[i], expected_start, rows, kv_heads,
                                      kq_span, vq_span, ks_span, vs_span);
            } else {
                throw std::invalid_argument("inkling2 snapshot: unknown block encoding");
            }
        }
        r.require_eof();
        ++next_block_;
    }

    void finish() {
        if (next_block_ != expected_blocks_) {
            throw std::invalid_argument("inkling2 snapshot: missing blocks before finish");
        }
        const int block_end = expected_blocks_ * kSnapshotBlockTokens;
        const int tail_rows = expected_length_ - block_end;
        if (tail_rows > 0) {
            for (size_t i = 0; i < global_ids_.size(); ++i) {
                write_stage_rows(stages_[i], block_end, tail_rows, tail_k_[i], tail_v_[i]);
            }
        }
        std::vector<Array> pending;
        for (auto& st : stages_) {
            flush_stage(st);
            staged_.kv_slot(st.cid).global_pool.set_length(expected_length_);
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
        int cid = -1;
        int row_bytes = 0;
        int page_idx = -1;
        int filled_rows = 0;
        bool is_rot4 = false;
        std::shared_ptr<KvPage> page;
        std::optional<Array> rot4_blob;
        int rot4_page_rows = 0;
    };

    void flush_stage(PageStage& st) {
        if (st.is_rot4) {
            if (!st.rot4_blob.has_value()) return;
            if (st.filled_rows != st.rot4_page_rows) {
                throw std::invalid_argument("inkling2 snapshot: incomplete rot4 page in snapshot");
            }
            auto& pool = staged_.kv_slot(st.cid).global_pool;
            pool.install_rot4_chunk(Rot4Chunk{
                std::move(*st.rot4_blob), st.page_idx, 1, st.rot4_page_rows});
            st.rot4_blob.reset();
            st.is_rot4 = false;
            st.page_idx = -1;
            st.filled_rows = 0;
            st.rot4_page_rows = 0;
            return;
        }
        if (!st.page) return;
        if (st.filled_rows < st.page->capacity_rows) {
            const size_t filled = static_cast<size_t>(st.filled_rows) * st.row_bytes;
            const size_t tail = st.page->k.nbytes() - filled;
            std::memset(st.page->k.data<uint8_t>() + filled, 0, tail);
            std::memset(st.page->v.data<uint8_t>() + filled, 0, tail);
        }
        auto& pool = staged_.kv_slot(st.cid).global_pool;
        pool.install_page(static_cast<size_t>(st.page_idx), std::move(st.page));
        st.page_idx = -1;
        st.filled_rows = 0;
    }

    void write_stage_rot4_rows(PageStage& st, int row_start, int count, int kv_heads,
                               std::span<const uint8_t> kq, std::span<const uint8_t> vq,
                               std::span<const uint8_t> ks, std::span<const uint8_t> vs) {
        const auto& pool = staged_.kv_slot(st.cid).global_pool;
        const int page_cap = pool.page_rows();
        const int p_idx = row_start / page_cap;
        const int p_off = row_start % page_cap;
        if (p_idx < 1 || p_off + count > page_cap) {
            throw std::invalid_argument("inkling2 snapshot: invalid rot4 block page position");
        }
        if (st.page_idx != p_idx) {
            flush_stage(st);
            const size_t total_words = rot4_detail::chunk_blob_words(page_cap, kv_heads);
            Array blob(mx::allocator::malloc(total_words * sizeof(uint32_t)),
                       mx::Shape{static_cast<int>(total_words)}, mx::uint32);
            st.rot4_blob.emplace(std::move(blob));
            st.is_rot4 = true;
            st.page_idx = p_idx;
            st.rot4_page_rows = page_cap;
            st.filled_rows = 0;
        }
        if (!st.is_rot4 || p_off != st.filled_rows) {
            throw std::invalid_argument("inkling2 snapshot: mixed or non-contiguous rot4 page blocks");
        }
        auto* dst = static_cast<uint8_t*>(st.rot4_blob->data<void>());
        const size_t total_heads = static_cast<size_t>(page_cap) * static_cast<size_t>(kv_heads);
        const size_t head_base = static_cast<size_t>(p_off) * static_cast<size_t>(kv_heads);
        std::memcpy(dst + head_base * 64u, kq.data(), kq.size());
        std::memcpy(dst + total_heads * 64u + head_base * 64u, vq.data(), vq.size());
        std::memcpy(dst + total_heads * 128u + head_base * 2u, ks.data(), ks.size());
        std::memcpy(dst + total_heads * 130u + head_base * 2u, vs.data(), vs.size());
        st.filled_rows += count;
        if (st.filled_rows == page_cap) {
            flush_stage(st);
        }
    }

    void write_stage_rows(PageStage& st, int row_start, int count,
                          std::span<const uint8_t> src_k, std::span<const uint8_t> src_v) {
        const auto& pool = staged_.kv_slot(st.cid).global_pool;
        const int page_cap = pool.page_rows();
        const int max_rows = pool.max_rows();
        int off = 0;
        while (off < count) {
            const int pos = row_start + off;
            const int p_idx = pos / page_cap;
            const int p_off = pos % page_cap;
            const int p_rows = max_rows > 0 ? std::min(page_cap, max_rows - p_idx * page_cap) : page_cap;
            if (p_rows <= 0) {
                throw std::out_of_range("inkling2 snapshot: page exceeds max_position_embeddings");
            }
            if (st.page_idx != p_idx) {
                flush_stage(st);
                const mx::Shape shape{p_rows, pool.num_kv_heads(), pool.head_dim()};
                const size_t p_bytes = static_cast<size_t>(p_rows) * static_cast<size_t>(st.row_bytes);
                Array k(mx::allocator::malloc(p_bytes), shape, mx::bfloat16);
                Array v(mx::allocator::malloc(p_bytes), shape, mx::bfloat16);
                st.page = std::make_shared<KvPage>(p_rows, std::move(k), std::move(v));
                st.is_rot4 = false;
                st.page_idx = p_idx;
            }
            if (st.is_rot4 || p_off != st.filled_rows) {
                throw std::logic_error("inkling2 snapshot: non-contiguous page rows");
            }
            const int take = std::min(count - off, p_rows - p_off);
            const size_t nbytes = static_cast<size_t>(take) * static_cast<size_t>(st.row_bytes);
            const size_t dst_off = static_cast<size_t>(p_off) * static_cast<size_t>(st.row_bytes);
            const size_t src_off = static_cast<size_t>(off) * static_cast<size_t>(st.row_bytes);
            std::memcpy(st.page->k.data<uint8_t>() + dst_off, src_k.data() + src_off, nbytes);
            std::memcpy(st.page->v.data<uint8_t>() + dst_off, src_v.data() + src_off, nbytes);
            off += take;
            st.filled_rows += take;
            if (st.filled_rows == p_rows) {
                flush_stage(st);
            }
        }
    }

    Inkling2Session& target_;
    SnapshotIdentity expected_identity_;
    uint32_t anchor_version_ = kSnapshotVersionV1;
    int expected_length_ = 0;
    int expected_blocks_ = 0;
    int next_block_ = 0;
    Inkling2Session staged_;
    std::vector<int> global_ids_;
    std::vector<std::vector<uint8_t>> tail_k_;
    std::vector<std::vector<uint8_t>> tail_v_;
    std::vector<PageStage> stages_;
};

}  // namespace vf::inkling2
