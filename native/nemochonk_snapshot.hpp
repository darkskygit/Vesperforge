#pragma once

#include "nemochonk.hpp"
#include "session_snapshot.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace vf::nemochonk {

inline constexpr int kBlockTokens = static_cast<int>(snapshot::block_tokens);
inline constexpr uint32_t kBlockMagic = 0x3142434Eu;   // NCB1
inline constexpr uint32_t kAnchorMagic = 0x3141434Eu;  // NCA1
inline constexpr uint32_t kSnapshotVersion = 1;

struct SnapshotIdentity {
    uint64_t config_digest = 0;
    uint64_t weight_digest = 0;
    bool operator==(const SnapshotIdentity&) const = default;
};

namespace snap_detail {

struct GdpShapes {
    mx::Shape s_state;
    mx::Shape conv_q;
    mx::Shape conv_k;
    mx::Shape conv_v;
};

inline GdpShapes gdp_shapes(const NativeConfig& cfg) {
    const int h_v = cfg.gdp_n_v_heads;
    const int h_qk = cfg.gdp_n_qk_heads;
    const int dv = cfg.gdp_v_head_dim;
    const int dk = cfg.gdp_qk_head_dim;
    const int hh = cfg.gdp_num_householder;
    const int tail = cfg.gdp_conv_kernel_size - 1;
    snapshot::require(h_v > 0 && h_qk > 0 && dv > 0 && dk > 0 && hh > 0 && tail > 0,
                      "invalid NemoChonk GDP configuration");
    return {
        mx::Shape{1, h_v, dv, dk},
        mx::Shape{1, h_qk * dk, tail},
        mx::Shape{1, hh * h_qk * dk, tail},
        mx::Shape{1, hh * h_v * dv, tail},
    };
}

inline void hash_packed_head_sample(const dsv41::packed_head::PackedHead& head, uint64_t& digest) {
    bailing::snap_detail::hash_array_metadata(mx::bfloat16, {head.n, head.k}, digest);
    const int sample_rows = std::min(head.n, 4);
    const size_t sample_elems = std::min<size_t>(
        static_cast<size_t>(sample_rows) * static_cast<size_t>(head.k), 2048u);
    if (sample_elems == 0) {
        return;
    }
    Array blocks = snapshot::readable(head.blocks);
    Array rare_at = snapshot::readable(head.rare_at);
    Array rare_col = snapshot::readable(head.rare_col);
    Array rare_bits = snapshot::readable(head.rare_bits);
    const auto* packed = blocks.data<uint8_t>();
    const auto* at = rare_at.data<uint32_t>();
    const auto* rcol = rare_col.data<uint16_t>();
    const auto* rbits = rare_bits.data<uint16_t>();

    std::vector<uint16_t> out(sample_elems, 0);
    size_t written = 0;
    for (int row = 0; row < sample_rows && written < sample_elems; ++row) {
        const uint32_t r_begin = at[row];
        const uint32_t r_end = at[row + 1];
        uint32_t r_cursor = r_begin;
        for (int col = 0; col < head.k && written < sample_elems; ++col) {
            const int block_col = col & ~127;
            const int in_col = col & 127;
            const auto* block = packed + dsv41::packed_head::block_for(row, block_col, head.k);
            const uint8_t high = block[(row % 32) * 128 + in_col];
            const uint8_t pair = block[4096 + (row % 32) * 64 + (in_col / 2)];
            const uint8_t low = (in_col & 1) ? static_cast<uint8_t>(pair >> 4) : static_cast<uint8_t>(pair & 15);
            const int code = (static_cast<int>(high) << 4) | static_cast<int>(low);
            uint16_t val = 0;
            if (code != 0) {
                const uint16_t sign = static_cast<uint16_t>((code & 0x800) << 4);
                const uint16_t mag = static_cast<uint16_t>((code & 0x7ff) + head.base);
                val = static_cast<uint16_t>(sign | mag);
            } else {
                while (r_cursor < r_end && rcol[r_cursor] < static_cast<uint16_t>(col)) {
                    ++r_cursor;
                }
                if (r_cursor < r_end && rcol[r_cursor] == static_cast<uint16_t>(col)) {
                    val = rbits[r_cursor++];
                }
            }
            out[written++] = val;
        }
    }
    digest = bailing::snap_detail::fnv1a_64(
        reinterpret_cast<const uint8_t*>(out.data()), out.size() * sizeof(uint16_t), digest);
}

inline void write_header(snapshot::Writer& w, uint32_t magic, const SnapshotIdentity& id, int token_pos) {
    w.put(magic);
    w.put(kSnapshotVersion);
    w.put(id.config_digest);
    w.put(id.weight_digest);
    w.put<int32_t>(token_pos);
}

inline void read_header(snapshot::Reader& r, uint32_t magic, const SnapshotIdentity& id, int expected_pos) {
    snapshot::require(r.get<uint32_t>() == magic && r.get<uint32_t>() == kSnapshotVersion,
                      "invalid NemoChonk record format");
    const SnapshotIdentity actual{r.get<uint64_t>(), r.get<uint64_t>()};
    snapshot::require(actual == id && r.get<int32_t>() == expected_pos,
                      "NemoChonk identity or token range mismatch");
}

inline void write_dsa_rows(snapshot::Writer& w, const Array& arr, int begin, int end, int cols) {
    const int rows = end - begin;
    if (rows <= 0) return;
    snapshot::require(arr.ndim() == 2 && arr.dtype() == mx::uint8 &&
                      arr.shape(1) == cols && arr.shape(0) >= end,
                      "NemoChonk DSA cache geometry mismatch");
    const size_t nbytes = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (arr.is_available() && arr.flags().row_contiguous) {
        w.bytes(arr.data<uint8_t>() + static_cast<size_t>(begin) * static_cast<size_t>(cols), nbytes);
    } else {
        Array slice = mx::contiguous(mx::slice(arr, {begin, 0}, {end, cols}));
        mx::eval(slice);
        w.bytes(slice.data<uint8_t>(), nbytes);
    }
}

inline void write_checked_tensor(snapshot::Writer& w, const Array& arr, const mx::Shape& shape, mx::Dtype dtype) {
    snapshot::require(arr.dtype() == dtype && arr.shape() == shape, "NemoChonk GDP state geometry mismatch");
    const Array ready = snapshot::readable(arr);
    w.bytes(ready.data<uint8_t>(), ready.nbytes());
}

inline Array read_checked_tensor(snapshot::Reader& r, const mx::Shape& shape, mx::Dtype dtype) {
    const size_t nbytes = snapshot::elements(shape) * dtype.size();
    const uint8_t* raw = r.take(nbytes);
    return snapshot::host_array(shape, dtype, [&](uint8_t* out) { std::memcpy(out, raw, nbytes); });
}

inline Array allocate_dsa_slab(int cap, int cols, int zero_from) {
    const size_t total_bytes = static_cast<size_t>(cap) * static_cast<size_t>(cols);
    auto buf = mx::allocator::malloc(std::max<size_t>(total_bytes, 1));
    Array arr(std::move(buf), {cap, cols}, mx::uint8);
    if (zero_from < cap) {
        const size_t start = static_cast<size_t>(zero_from) * static_cast<size_t>(cols);
        std::memset(arr.data<uint8_t>() + start, 0, total_bytes - start);
    }
    return arr;
}

}  // namespace snap_detail

inline SnapshotIdentity compute_identity(const NemoChonkModel& model) {
    const auto& c = model.cfg;
    snapshot::Writer w;
    for (int32_t value : {
        c.vocab_size, c.dim, c.n_layers, c.num_blocks, c.max_position_embeddings,
        c.wide_n_streams, c.shortcut_moe_pos1, c.unemb_logits_in_fp32,
        c.dense_hidden_dim,
        c.gdp_n_qk_heads, c.gdp_n_v_heads, c.gdp_qk_head_dim, c.gdp_v_head_dim,
        c.gdp_num_householder, c.gdp_conv_kernel_size, c.gdp_has_decay_lower_bound,
        c.dsa_n_heads, c.dsa_head_dim, c.dsa_idx_n_heads, c.dsa_idx_head_dim, c.dsa_idx_topk,
        c.moe_num_experts, c.moe_top_k, c.moe_n_groups, c.moe_topk_groups,
        c.moe_norm_topk_prob, c.moe_router_bias_space, c.moe_unbiased_renorm,
        c.moe_latent_dim, c.moe_latent_rms_norm, c.moe_expert_hidden_dim,
        c.moe_num_shared_experts, c.moe_shared_hidden_dim,
        c.default_affine_bits, c.default_affine_group_size, c.oqh_rot_block_in,
    }) {
        w.put<int32_t>(value);
    }
    for (float value : {
        c.norm_eps, c.wide_max_forget, c.clamp_scale,
        c.gdp_l2_eps, c.gdp_beta_scale, c.gdp_decay_lower_bound,
        c.dsa_layernorm_eps, c.dsa_softmax_scale, c.moe_route_scale,
    }) {
        w.put(value);
    }
    w.put<uint32_t>(static_cast<uint32_t>(model.block_specs.size()));
    for (const auto& spec : model.block_specs) {
        w.put<int32_t>(spec.kind);
        w.put<int32_t>(spec.primary_sublayer);
        w.put<int32_t>(spec.secondary_sublayer);
    }

    // Never hash embed_tokens so resident and streamed mmap embeddings share one identity.
    uint64_t weights = 14695981039346656037ULL;
    const auto sample_opt = [&](const std::optional<Array>& opt) {
        if (opt.has_value()) {
            bailing::snap_detail::hash_array_sample(*opt, weights);
        }
    };
    sample_opt(model.final_norm);
    sample_opt(model.wide_residual_out_logit);
    for (const auto& blk : model.blocks) {
        sample_opt(blk.attn_norm);
        sample_opt(blk.ffn_norm);
        sample_opt(blk.shortcut_moe_norm);
    }
    for (const auto& blk : model.blocks) {
        if (blk.kind != BlockKind::DsaMoe) {
            sample_opt(blk.gdp.a_log);
            sample_opt(blk.gdp.dt_bias);
            sample_opt(blk.gdp.o_norm);
            sample_opt(blk.gdp.q_conv1d);
            break;
        }
    }
    for (const auto& blk : model.blocks) {
        if (blk.kind == BlockKind::DsaMoe) {
            sample_opt(blk.dsa.idx_k_norm_w);
            sample_opt(blk.dsa.idx_q_input_norm_w);
            break;
        }
    }
    if (model.packed_lm_head.has_value()) {
        snap_detail::hash_packed_head_sample(*model.packed_lm_head, weights);
    } else {
        sample_opt(model.lm_head);
    }
    return {bailing::snap_detail::fnv1a_64(w.data().data(), w.data().size()), weights};
}

inline void prepare_export_eval(const NemoChonkSession& session) {
    std::vector<Array> pending;
    session.visit_state_arrays([&](const Array& arr) {
        if (!arr.is_available()) {
            pending.push_back(arr);
        }
    });
    if (!pending.empty()) {
        mx::eval(pending);
    }
}

inline std::vector<uint8_t> export_block(const NemoChonkSession& session,
                                         const SnapshotIdentity& id, int end) {
    snapshot::require(end > 0 && end <= session.position && end % kBlockTokens == 0,
                      "invalid NemoChonk block end");
    for (const auto& d : session.dsa_caches) {
        snapshot::require(d.length >= end, "NemoChonk DSA cache shorter than block end");
    }
    const int begin = end - kBlockTokens;
    constexpr size_t kRowBytes = static_cast<size_t>(2 * dsa::kKvPlaneBytes + dsa::kIndexerKeyBytes);
    snapshot::Writer w;
    w.reserve(28u + session.dsa_caches.size() * static_cast<size_t>(kBlockTokens) * kRowBytes);
    snap_detail::write_header(w, kBlockMagic, id, end);
    for (const auto& d : session.dsa_caches) {
        snap_detail::write_dsa_rows(w, d.k_cache, begin, end, dsa::kKvPlaneBytes);
        snap_detail::write_dsa_rows(w, d.v_cache, begin, end, dsa::kKvPlaneBytes);
        snap_detail::write_dsa_rows(w, d.idx_k_cache, begin, end, dsa::kIndexerKeyBytes);
    }
    return std::move(w.data());
}

inline std::vector<uint8_t> export_anchor(const NemoChonkSession& session,
                                          const NemoChonkModel& model,
                                          const SnapshotIdentity& id) {
    const int length = session.position;
    snapshot::require(length >= 0, "negative NemoChonk session position");
    for (const auto& d : session.dsa_caches) {
        snapshot::require(d.length == length, "NemoChonk DSA cache length mismatch");
    }
    prepare_export_eval(session);
    const auto shapes = snap_detail::gdp_shapes(model.cfg);
    const int tail_begin = (length / kBlockTokens) * kBlockTokens;
    const int rem = length - tail_begin;

    snapshot::Writer w;
    snap_detail::write_header(w, kAnchorMagic, id, length);
    w.put<uint32_t>(static_cast<uint32_t>(session.dsa_caches.size()));
    w.put<uint32_t>(static_cast<uint32_t>(session.gdp_states.size()));
    if (rem > 0) {
        for (const auto& d : session.dsa_caches) {
            snap_detail::write_dsa_rows(w, d.k_cache, tail_begin, length, dsa::kKvPlaneBytes);
            snap_detail::write_dsa_rows(w, d.v_cache, tail_begin, length, dsa::kKvPlaneBytes);
            snap_detail::write_dsa_rows(w, d.idx_k_cache, tail_begin, length, dsa::kIndexerKeyBytes);
        }
    }
    for (const auto& g : session.gdp_states) {
        const bool all_present = g.s_state.has_value() && g.conv_q.has_value() &&
                                 g.conv_k.has_value() && g.conv_v.has_value();
        const bool any_present = g.s_state.has_value() || g.conv_q.has_value() ||
                                 g.conv_k.has_value() || g.conv_v.has_value();
        snapshot::require(all_present == any_present, "incomplete NemoChonk GDP block state");
        if (length > 0) {
            snapshot::require(all_present, "missing NemoChonk GDP state for non-empty session");
        }
        w.put<uint8_t>(all_present ? 1u : 0u);
        if (all_present) {
            snap_detail::write_checked_tensor(w, *g.s_state, shapes.s_state, mx::float32);
            snap_detail::write_checked_tensor(w, *g.conv_q, shapes.conv_q, mx::bfloat16);
            snap_detail::write_checked_tensor(w, *g.conv_k, shapes.conv_k, mx::bfloat16);
            snap_detail::write_checked_tensor(w, *g.conv_v, shapes.conv_v, mx::bfloat16);
        }
    }
    return std::move(w.data());
}

class SnapshotImporter {
public:
    SnapshotImporter(NemoChonkSession& target, const NemoChonkModel& model,
                     std::span<const uint8_t> anchor, const SnapshotIdentity& id, int length)
        : target_(target), identity_(id), length_(length), expected_blocks_(length / kBlockTokens) {
        snapshot::require(target_.position == 0, "NemoChonk snapshot import requires a reset session");
        const int limit = target_.max_context > 0
            ? std::min(target_.max_context, model.cfg.max_position_embeddings)
            : model.cfg.max_position_embeddings;
        if (length < 0 || length > limit) {
            throw std::invalid_argument("NemoChonk snapshot does not fit this session");
        }
        const auto shapes = snap_detail::gdp_shapes(model.cfg);
        snapshot::Reader r(anchor);
        snap_detail::read_header(r, kAnchorMagic, identity_, length_);

        const uint32_t num_dsa = r.get<uint32_t>();
        const uint32_t num_gdp = r.get<uint32_t>();
        snapshot::require(num_dsa == target_.dsa_caches.size() && num_gdp == target_.gdp_states.size(),
                          "NemoChonk layer count mismatch");

        const int tail_begin = expected_blocks_ * kBlockTokens;
        const int rem = length_ - tail_begin;
        const size_t tail_kv_bytes = static_cast<size_t>(rem) * dsa::kKvPlaneBytes;
        const size_t tail_ik_bytes = static_cast<size_t>(rem) * dsa::kIndexerKeyBytes;
        const size_t tail_layer_bytes = 2 * tail_kv_bytes + tail_ik_bytes;
        const uint8_t* tail_ptr = rem > 0 ? r.take(static_cast<size_t>(num_dsa) * tail_layer_bytes) : nullptr;

        staged_.max_context = target_.max_context;
        staged_.block_state_ordinal = target_.block_state_ordinal;
        staged_.gdp_states.resize(num_gdp);
        for (uint32_t i = 0; i < num_gdp; ++i) {
            const uint8_t present = r.get<uint8_t>();
            snapshot::require(present == 0u || present == 1u, "invalid NemoChonk GDP presence flag");
            if (length_ > 0) {
                snapshot::require(present == 1u, "missing NemoChonk GDP state in anchor");
            }
            if (present == 1u) {
                auto& g = staged_.gdp_states[i];
                g.s_state = snap_detail::read_checked_tensor(r, shapes.s_state, mx::float32);
                g.conv_q = snap_detail::read_checked_tensor(r, shapes.conv_q, mx::bfloat16);
                g.conv_k = snap_detail::read_checked_tensor(r, shapes.conv_k, mx::bfloat16);
                g.conv_v = snap_detail::read_checked_tensor(r, shapes.conv_v, mx::bfloat16);
            }
        }
        snapshot::require(r.done(), "trailing NemoChonk anchor bytes");

        // Allocate each DSA cache once in unified memory so block staging uses direct memcpy.
        cap_ = (length_ > 0) ? vf::kv_capacity(length_, limit) : 0;
        staged_.dsa_caches.resize(num_dsa);
        if (cap_ > 0) {
            for (uint32_t d = 0; d < num_dsa; ++d) {
                auto& cache = staged_.dsa_caches[d];
                cache.k_cache = snap_detail::allocate_dsa_slab(cap_, dsa::kKvPlaneBytes, length_);
                cache.v_cache = snap_detail::allocate_dsa_slab(cap_, dsa::kKvPlaneBytes, length_);
                cache.idx_k_cache = snap_detail::allocate_dsa_slab(cap_, dsa::kIndexerKeyBytes, length_);
                cache.capacity = cap_;
                cache.length = 0;
                if (rem > 0) {
                    const uint8_t* src = tail_ptr + static_cast<size_t>(d) * tail_layer_bytes;
                    std::memcpy(cache.k_cache.data<uint8_t>() + static_cast<size_t>(tail_begin) * dsa::kKvPlaneBytes,
                                src, tail_kv_bytes);
                    std::memcpy(cache.v_cache.data<uint8_t>() + static_cast<size_t>(tail_begin) * dsa::kKvPlaneBytes,
                                src + tail_kv_bytes, tail_kv_bytes);
                    std::memcpy(cache.idx_k_cache.data<uint8_t>() + static_cast<size_t>(tail_begin) * dsa::kIndexerKeyBytes,
                                src + 2 * tail_kv_bytes, tail_ik_bytes);
                }
            }
        }
        seen_blocks_.assign(static_cast<size_t>(expected_blocks_), 0u);
    }

    void stage_block(size_t index, std::span<const uint8_t> bytes) {
        snapshot::require(!poisoned_, "NemoChonk snapshot importer is poisoned");
        poisoned_ = true;
        snapshot::require(index < static_cast<size_t>(expected_blocks_),
                          "NemoChonk snapshot block index out of range");
        snapshot::require(!seen_blocks_[index], "duplicate NemoChonk snapshot block");
        const int begin = static_cast<int>(index) * kBlockTokens;
        const int end = begin + kBlockTokens;
        snapshot::Reader r(bytes);
        snap_detail::read_header(r, kBlockMagic, identity_, end);
        const size_t kv_bytes = static_cast<size_t>(kBlockTokens) * dsa::kKvPlaneBytes;
        const size_t ik_bytes = static_cast<size_t>(kBlockTokens) * dsa::kIndexerKeyBytes;
        const size_t expected_payload = staged_.dsa_caches.size() * (2 * kv_bytes + ik_bytes);
        snapshot::require(r.remaining() == expected_payload, "NemoChonk snapshot block size mismatch");
        for (auto& cache : staged_.dsa_caches) {
            std::memcpy(cache.k_cache.data<uint8_t>() + static_cast<size_t>(begin) * dsa::kKvPlaneBytes,
                        r.take(kv_bytes), kv_bytes);
            std::memcpy(cache.v_cache.data<uint8_t>() + static_cast<size_t>(begin) * dsa::kKvPlaneBytes,
                        r.take(kv_bytes), kv_bytes);
            std::memcpy(cache.idx_k_cache.data<uint8_t>() + static_cast<size_t>(begin) * dsa::kIndexerKeyBytes,
                        r.take(ik_bytes), ik_bytes);
        }
        snapshot::require(r.done(), "trailing NemoChonk block bytes");
        seen_blocks_[index] = 1u;
        ++received_blocks_;
        poisoned_ = false;
    }

    void finish() {
        snapshot::require(!poisoned_, "NemoChonk snapshot importer is poisoned");
        snapshot::require(received_blocks_ == expected_blocks_, "missing NemoChonk snapshot blocks");
        for (auto& cache : staged_.dsa_caches) {
            cache.length = length_;
            cache.capacity = cap_;
        }
        target_.gdp_states = std::move(staged_.gdp_states);
        target_.dsa_caches = std::move(staged_.dsa_caches);
        target_.position = length_;
        poisoned_ = true;
    }

private:
    NemoChonkSession& target_;
    NemoChonkSession staged_;
    SnapshotIdentity identity_;
    int length_ = 0;
    int cap_ = 0;
    int expected_blocks_ = 0;
    int received_blocks_ = 0;
    std::vector<uint8_t> seen_blocks_;
    bool poisoned_ = false;
};

}  // namespace vf::nemochonk

namespace vf::snapshot {

template<class Sink>
void export_nemochonk(const nemochonk::NemoChonkSession& state,
                      const nemochonk::NemoChonkModel& model,
                      const nemochonk::SnapshotIdentity& identity,
                      uint64_t length, std::span<const uint64_t> ends, bool anchor, Sink&& sink) {
    require(length == static_cast<uint64_t>(state.position), "NemoChonk snapshot length mismatch");
    if (!ends.empty() || anchor) {
        nemochonk::prepare_export_eval(state);
    }
    for (uint64_t end : ends) {
        require(end > 0 && end <= length && end % nemochonk::kBlockTokens == 0,
                "invalid NemoChonk snapshot block end");
        if (!sink(false, end, nemochonk::export_block(state, identity, static_cast<int>(end)), 0)) {
            return;
        }
    }
    if (anchor) {
        sink(true, length, nemochonk::export_anchor(state, model, identity), 0);
    }
}

}  // namespace vf::snapshot
