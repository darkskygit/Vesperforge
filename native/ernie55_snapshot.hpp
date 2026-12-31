#pragma once

#include "ernie55.hpp"
#include "session_snapshot.hpp"

namespace vf::ernie55 {

inline constexpr int kBlockTokens = static_cast<int>(snapshot::block_tokens);
inline constexpr uint32_t kBlockMagic = 0x31425245;   // ERB1
inline constexpr uint32_t kAnchorMagic = 0x31415245;  // ERA1
inline constexpr uint32_t kSnapshotVersion = 1;

struct SnapshotIdentity {
    uint64_t config_digest;
    uint64_t weight_digest;
    bool operator==(const SnapshotIdentity&) const = default;
};

inline SnapshotIdentity compute_identity(const Ernie55Model& model) {
    const auto& c = model.config;
    snapshot::Writer w;
    for (int value : {
        c.vocab_size, c.hidden_size, c.num_hidden_layers, c.first_k_dense_replace, c.intermediate_size,
        c.max_position_embeddings, c.bos_token_id, c.eos_token_id, c.pad_token_id, c.num_attention_heads,
        c.num_key_value_heads, c.head_dim, c.v_head_dim, c.q_lora_rank, c.kv_lora_rank, c.qk_nope_head_dim,
        c.qk_rope_head_dim, c.sliding_window, c.o_groups, c.o_lora_rank, c.vha_rank,
        c.yarn_original_max_position_embeddings, c.hybrid_mla_num_attention_heads,
        c.hybrid_mla_num_key_value_heads, c.hybrid_mla_q_lora_rank, c.hybrid_mla_kv_lora_rank,
        c.hybrid_mla_qk_nope_head_dim, c.hybrid_mla_qk_rope_head_dim, c.hybrid_mla_v_head_dim,
        c.index_n_heads, c.index_head_dim, c.index_topk, c.hc_mult, c.hc_sinkhorn_iters,
        c.moe_latent_size, c.moe_intermediate_size, c.n_routed_experts, c.n_shared_experts,
        c.num_experts_per_tok, c.moe_layer_freq, c.n_group, c.topk_group, c.num_nextn_predict_layers,
        c.dspark_num_stages, c.dspark_block_size, c.dspark_markov_rank, c.dspark_noise_token_id,
        c.fp8_block_size, c.mxfp4_group_size, c.mxfp4_bits,
    }) w.put<int32_t>(value);
    for (float value : {c.rms_norm_eps, c.compress_rope_theta, c.yarn_factor, c.yarn_beta_fast,
        c.yarn_beta_slow, c.rope_theta, c.hc_eps, c.activation_situ_beta, c.activation_situ_linear_beta,
        c.routed_scaling_factor}) w.put(value);
    for (bool value : {c.tie_word_embeddings, c.use_vha_attention, c.use_gated_attn, c.gated_attn_use_q_lora,
        c.use_qk_norm, c.rope_interleave, c.add_full_attention_sink_bias, c.use_fast_hadamard,
        c.enable_flashindexer, c.enable_hyper_connections, c.mhc_contract_eps_outside_sqrt, c.norm_topk_prob,
        c.latent_moe_use_norm, c.moe_split_feature_routing, c.moe_shared_expert_gate,
        c.routed_scaling_factor_learnable, c.use_multimax, model.dspark.has_value()}) w.put<uint8_t>(value);
    for (const auto* list : {&c.compress_ratios, &c.dspark_target_layer_ids}) {
        w.put<uint32_t>(list->size());
        for (int value : *list) w.put<int32_t>(value);
    }

    using namespace bailing::snap_detail;
    uint64_t weights = 14695981039346656037ULL;
    const auto sample = [&](const Array& array) { hash_array_sample(array, weights); };
    sample(model.contract.hc_head_fn_t ? *model.contract.hc_head_fn_t : model.contract.hc_head_fn);
    for (const auto* tensor : {&model.norm, &model.contract.hc_head_base,
                              &model.contract.hc_head_scale, &model.multimax.ranges, &model.multimax.ts}) {
        sample(*tensor);
    }
    for (const auto& layer : model.layers) {
        sample(layer.attention_norm);
        sample(layer.mlp_norm);
    }
    if (const auto layer = std::ranges::find(c.compress_ratios, -2); layer != c.compress_ratios.end()) {
        const auto& mla = std::get<Ernie55MlaDsaWeights>(model.layers[layer - c.compress_ratios.begin()].attention);
        sample(mla.kv_a_layernorm);
        sample(mla.indexer_k_norm_weight);
    }
    const auto hca_layer = std::ranges::find_if(c.compress_ratios, [](int ratio) { return ratio > 0; });
    if (hca_layer != c.compress_ratios.end()) {
        const auto& hca = std::get<Ernie55HcaWeights>(model.layers[hca_layer - c.compress_ratios.begin()].attention);
        sample(hca.kv_layernorm);
        sample(hca.compressor_ape);
    }
    if (model.dspark && !model.dspark->stages.empty()) sample(model.dspark->stages.front().input_layernorm);
    return {fnv1a_64(w.data().data(), w.data().size()), weights};
}

namespace snap_detail {

inline void header(snapshot::Writer& w, uint32_t magic, const SnapshotIdentity& id, int end) {
    w.put(magic);
    w.put(kSnapshotVersion);
    w.put(id.config_digest);
    w.put(id.weight_digest);
    w.put<int32_t>(end);
}
inline void header(snapshot::Reader& r, uint32_t magic, const SnapshotIdentity& id, int end) {
    snapshot::require(r.get<uint32_t>() == magic && r.get<uint32_t>() == kSnapshotVersion,
                      "invalid ERNIE 5.5 record format");
    const SnapshotIdentity actual{r.get<uint64_t>(), r.get<uint64_t>()};
    snapshot::require(actual == id && r.get<int32_t>() == end, "ERNIE 5.5 identity or token range mismatch");
}

// Both records walk the same append-only fields. HCA rows belong to the block that
// completes their compressor window, even when the window straddles a block boundary.
template<class Session, class Visit>
void visit_pools(Session& session, int begin, int end, Visit visit) {
    for (auto& layer : session.layers) {
        if (auto* mla = std::get_if<Ernie55MlaDsaState>(&layer)) {
            visit(mla->latent_pool, begin, end);
            visit(mla->index_k_pool, begin, end);
        } else {
            auto& hca = std::get<Ernie55HcaState>(layer);
            visit(hca.global_pool, begin / hca.compress_ratio, end / hca.compress_ratio);
        }
    }
}

struct Export {
    snapshot::Writer& w;
    void pool(const PagedBf16Pool& pool, int begin, int end) {
        pool.copy_raw_rows_into(begin, end - begin, w);
    }
    void tensor(const Array& a, int rows) {
        if (rows == 0) return;
        const auto ready = snapshot::readable(a);
        w.bytes(ready.data<uint8_t>(), size_t(rows) * a.shape(1) * a.dtype().size());
    }
    void ring(const HcaSwaRing& ring, int length) {
        snapshot::require(ring.length() == length, "ERNIE 5.5 ring length mismatch");
        tensor(ring.raw_rows(), std::min(length, ring.ring_size()));
    }
    void dspark(int tokens, int length) {
        snapshot::require(tokens == length, "invalid ERNIE 5.5 DSpark length");
        w.put<int32_t>(tokens);
    }
};
struct Import {
    snapshot::Reader& r;
    void pool(PagedBf16Pool& pool, int begin, int end) {
        const size_t bytes = size_t(end - begin) * pool.dim() * sizeof(uint16_t);
        pool.append_raw_bf16(end - begin, r.take(bytes));
    }
    void tensor(Array& a, int rows) {
        if (rows == 0) return;
        const size_t bytes = size_t(rows) * a.shape(1) * a.dtype().size();
        const auto* raw = r.take(bytes);
        a = snapshot::host_array(a.shape(), a.dtype(), [&](uint8_t* out) {
            std::memcpy(out, raw, bytes);
            std::memset(out + bytes, 0, a.nbytes() - bytes);
        });
    }
    void ring(HcaSwaRing& ring, int length) {
        auto a = ring.raw_rows();
        tensor(a, std::min(length, ring.ring_size()));
        ring.restore_raw(std::move(a), length);
    }
    void dspark(int, int length) {
        snapshot::require(r.get<int32_t>() == length, "invalid ERNIE 5.5 DSpark length");
    }
};

template<class Session, class IO>
void pools(Session& session, int begin, int end, IO io) {
    visit_pools(session, begin, end, [&](auto& pool, int first, int last) { io.pool(pool, first, last); });
}

template<class Session, class IO>
void anchor_state(Session& session, int length, IO io) {
    for (auto& layer : session.layers) {
        if (auto* hca = std::get_if<Ernie55HcaState>(&layer)) {
            io.ring(hca->swa_ring, length);
            if (const int rem = length % hca->compress_ratio; rem > 0) {
                snapshot::require(bool(hca->pending), "missing ERNIE 5.5 compressor state");
                io.tensor(hca->pending->kv_f32, rem);
                io.tensor(hca->pending->gate_f32, rem);
            }
        }
    }
    if (session.dspark_state) {
        io.dspark(session.dspark_state->total_tokens, length);
        if constexpr (!std::is_const_v<Session>) session.dspark_state->total_tokens = length;
        for (auto& ring : session.dspark_state->stage_rings) io.ring(ring, length);
    }
}
}  // namespace snap_detail

inline std::vector<uint8_t> export_block(const Ernie55Session& session, const SnapshotIdentity& id, int end) {
    snapshot::require(end > 0 && end <= session.position() && end % kBlockTokens == 0,
                      "invalid ERNIE 5.5 block end");
    snapshot::Writer w;
    snap_detail::header(w, kBlockMagic, id, end);
    snap_detail::pools(session, end - kBlockTokens, end, snap_detail::Export{w});
    return std::move(w.data());
}

inline std::vector<uint8_t> export_anchor(const Ernie55Session& session, const SnapshotIdentity& id) {
    const int length = session.position();
    snapshot::Writer w;
    snap_detail::header(w, kAnchorMagic, id, length);
    w.put<uint8_t>(session.dspark_state.has_value());
    snap_detail::pools(session, length / kBlockTokens * kBlockTokens, length, snap_detail::Export{w});
    snap_detail::anchor_state(session, length, snap_detail::Export{w});
    return std::move(w.data());
}

class SnapshotImporter {
public:
    SnapshotImporter(Ernie55Session& target, std::span<const uint8_t> anchor, const SnapshotIdentity& id, int length)
        : target_(target), staged_(target.model, target.capture_targets), identity_(id), length_(length) {
        snapshot::require(length >= 0 && length <= target.model.config.max_position_embeddings,
                          "ERNIE 5.5 snapshot exceeds model context");
        snapshot::Reader r(anchor);
        snap_detail::header(r, kAnchorMagic, id, length);
        snapshot::require(r.get<uint8_t>() == staged_.dspark_state.has_value(), "ERNIE 5.5 DSpark presence mismatch");
        const int end = length / kBlockTokens * kBlockTokens;
        const size_t offset = anchor.size() - r.remaining();
        snap_detail::visit_pools(staged_, end, length, [&](const auto& pool, int first, int last) {
            r.take(size_t(last - first) * pool.dim() * sizeof(uint16_t));
        });
        const size_t tail_end = anchor.size() - r.remaining();
        snap_detail::anchor_state(staged_, length, snap_detail::Import{r});
        snapshot::require(r.done(), "trailing ERNIE 5.5 anchor bytes");
        tail_.assign(anchor.begin() + offset, anchor.begin() + tail_end);
    }
    void stage_block(size_t index, std::span<const uint8_t> bytes) {
        const int begin = next_;
        next_ = -1;  // A rejected record poisons the import.
        snapshot::require(begin >= 0 && index == size_t(begin / kBlockTokens) && length_ - begin >= kBlockTokens,
                          "unexpected ERNIE 5.5 block index");
        snapshot::Reader r(bytes);
        snap_detail::header(r, kBlockMagic, identity_, begin + kBlockTokens);
        snap_detail::pools(staged_, begin, begin + kBlockTokens, snap_detail::Import{r});
        snapshot::require(r.done(), "trailing ERNIE 5.5 block bytes");
        next_ = begin + kBlockTokens;
    }
    void finish() {
        snapshot::require(next_ == length_ / kBlockTokens * kBlockTokens, "missing ERNIE 5.5 snapshot blocks");
        snapshot::Reader r(tail_);
        snap_detail::pools(staged_, next_, length_, snap_detail::Import{r});
        for (auto& layer : staged_.layers) std::visit([&](auto& s) { s.total_tokens = length_; }, layer);
        target_.layers = std::move(staged_.layers);
        target_.dspark_state = std::move(staged_.dspark_state);
        target_.capture.reset();
        target_.position_ = length_;
        next_ = -1;
    }

private:
    Ernie55Session& target_;
    Ernie55Session staged_;
    SnapshotIdentity identity_;
    int length_;
    int next_ = 0;
    std::vector<uint8_t> tail_;
};

}  // namespace vf::ernie55
namespace vf::snapshot {
template<class Sink>
void export_ernie55(const ernie55::Ernie55Session& state, const ernie55::SnapshotIdentity& identity,
                    uint64_t length, std::span<const uint64_t> ends, bool anchor, Sink&& sink) {
    require(length == static_cast<uint64_t>(state.position()), "ERNIE 5.5 snapshot length mismatch");
    for (uint64_t end : ends) {
        require(end <= length, "invalid ERNIE 5.5 snapshot block end");
        if (!sink(false, end, ernie55::export_block(state, identity, static_cast<int>(end)), 0)) return;
    }
    if (anchor) sink(true, length, ernie55::export_anchor(state, identity), 0);
}
}  // namespace vf::snapshot
