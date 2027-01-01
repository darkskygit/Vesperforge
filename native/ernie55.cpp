#include "stream_sync.hpp"
#include "ernie55.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <string_view>
#include <utility>

namespace vf::ernie55 {

namespace detail {
std::atomic<uint64_t> ernie55_collected_pool_pages{0};
}  // namespace detail

namespace {

Ernie55AttnConfig attention_config(const Ernie55Config& c, int ratio) {
    Ernie55AttnConfig a;
    a.hidden_size = c.hidden_size;
    a.num_hidden_layers = c.num_hidden_layers;
    a.max_position_embeddings = c.max_position_embeddings;
    a.rms_norm_eps = c.rms_norm_eps;
    a.compress_ratios = c.compress_ratios;
    a.num_attention_heads = c.num_attention_heads;
    a.num_key_value_heads = c.num_key_value_heads;
    a.head_dim = c.head_dim;
    a.qk_nope_head_dim = c.qk_nope_head_dim;
    a.qk_rope_head_dim = c.qk_rope_head_dim;
    a.v_head_dim = c.v_head_dim;
    a.q_lora_rank = c.q_lora_rank;
    a.o_groups = c.o_groups;
    a.o_lora_rank = c.o_lora_rank;
    a.sliding_window = c.sliding_window;
    a.compress_rope_theta = c.compress_rope_theta;
    a.yarn_factor = c.yarn_factor;
    a.vha_rank = c.vha_rank;
    a.index_n_heads = c.index_n_heads;
    a.index_head_dim = c.index_head_dim;
    a.index_topk = c.index_topk;
    a.mla_num_attention_heads = c.hybrid_mla_num_attention_heads;
    a.mla_q_lora_rank = c.hybrid_mla_q_lora_rank;
    a.mla_kv_lora_rank = c.hybrid_mla_kv_lora_rank;
    a.mla_qk_nope_head_dim = c.hybrid_mla_qk_nope_head_dim;
    a.mla_qk_rope_head_dim = c.hybrid_mla_qk_rope_head_dim;
    a.mla_v_head_dim = c.hybrid_mla_v_head_dim;
    a.original_max_position_embeddings = c.yarn_original_max_position_embeddings;
    a.mla_rope_theta = c.rope_theta;
    a.index_rope_dim = c.hybrid_mla_qk_rope_head_dim;
    a.mla_sliding_window = c.sliding_window;
    a.yarn_beta_fast = static_cast<int>(c.yarn_beta_fast);
    a.yarn_beta_slow = static_cast<int>(c.yarn_beta_slow);
    if (ratio > 0) a.compress_ratio = ratio;
    a.validate();
    return a;
}

template<class Load>
void load_mix(const Load& load, const std::string& prefix, MhcWeights& w) {
    load(prefix + "mapping_proj.weight", w.mapping_proj);
    load(prefix + "alpha_pre", w.alpha_pre);
    load(prefix + "alpha_post", w.alpha_post);
    load(prefix + "alpha_res", w.alpha_res);
    load(prefix + "bias", w.bias);
}

}  // namespace

Ernie55Model::Ernie55Model(Ernie55Config cfg, bool with_dspark) : config(std::move(cfg)) {
    config.validate();
    layers.resize(config.num_hidden_layers);
    attention_configs.reserve(layers.size());
    for (int l = 0; l < config.num_hidden_layers; ++l) {
        attention_configs.push_back(attention_config(config, config.compress_ratios[l]));
        if (config.is_mla_layer(l)) layers[l].attention.emplace<Ernie55MlaDsaWeights>();
        if (config.is_moe_layer(l)) layers[l].mlp.emplace<LatentMoeWeights>();
    }
    if (with_dspark) {
        if (config.dspark_num_stages <= 0) {
            throw std::invalid_argument("ERNIE 5.5 DSpark requires positive stage count");
        }
        dspark.emplace();
        dspark->stages.resize(static_cast<size_t>(config.dspark_num_stages));
    }
}

void Ernie55Model::check_lm_head_unloaded() const {
    const auto* dense = std::get_if<LinearWeight>(&lm_head);
    if (!dense || dense->weight.ndim() != 0 || tensors_.contains("lm_head.weight")) {
        throw std::invalid_argument("duplicate ERNIE 5.5 tensor lm_head.weight");
    }
}

bool Ernie55Model::try_load_packed_lm_head(int fd, uint64_t byte_offset) {
    namespace head = dsv41::packed_head;
    check_lm_head_unloaded();
    if (config.tie_word_embeddings || !head::vocabulary_packing_enabled()) return false;
    auto packed = head::pack_from_fd(fd, byte_offset, config.vocab_size, config.hidden_size, "lm_head.weight");
    if (!packed) return false;
    loaded_bytes_ += packed->nbytes();
    lm_head = std::move(*packed);
    return true;
}

void Ernie55Model::load_tensor(std::string name, Array tensor) {
    if (name == "lm_head.weight") {
        check_lm_head_unloaded();
        if (!config.tie_word_embeddings &&
            tensor.ndim() == 2 && tensor.shape(0) == config.vocab_size &&
            tensor.shape(1) == config.hidden_size &&
            dsv41::packed_head::vocabulary_packing_enabled()) {
            if (auto packed = dsv41::packed_head::pack(tensor)) {
                loaded_bytes_ += packed->nbytes();
                lm_head = std::move(*packed);
                return;
            }
        }
    }
    const auto bytes = tensor.nbytes();
    if (!tensors_.try_emplace(std::move(name), std::move(tensor)).second) {
        throw std::invalid_argument("duplicate ERNIE 5.5 tensor");
    }
    loaded_bytes_ += bytes;
}

void Ernie55Model::load_expert_bank(int layer, int projection, const Array& packed, const Array& scales,
                                    bool draft) {
    if (projection < 0 || projection > 2) {
        throw std::invalid_argument("invalid ERNIE 5.5 expert bank projection");
    }
    LatentMoeWeights* moe = nullptr;
    if (draft) {
        if (!dspark || layer < 0 || layer >= static_cast<int>(dspark->stages.size())) {
            throw std::invalid_argument("invalid ERNIE 5.5 draft expert bank destination");
        }
        moe = &dspark->stages[static_cast<size_t>(layer)].moe;
    } else {
        if (!config.is_moe_layer(layer)) {
            throw std::invalid_argument("invalid ERNIE 5.5 expert bank destination");
        }
        moe = &std::get<LatentMoeWeights>(layers[layer].mlp);
    }
    const std::array banks{&moe->w1_bank, &moe->w2_bank, &moe->w3_bank};
    auto& dest = *banks[projection];
    auto bank = Mxfp4ExpertBank3D::make(packed, scales);
    const bool down = projection == 1;
    if (dest.num_experts || bank.num_experts != config.n_routed_experts ||
        bank.in_dim != (down ? config.moe_intermediate_size : config.moe_latent_size) ||
        bank.out_dim != (down ? config.moe_latent_size : config.moe_intermediate_size)) {
        throw std::invalid_argument("invalid ERNIE 5.5 expert bank geometry or duplicate bank");
    }
    loaded_bytes_ += bank.nbytes();
    dest = std::move(bank);
}

size_t Ernie55Model::evict_embedding() {
    if (!streamed_embed_standby || embed_tokens.ndim() != 2) return 0;
    streamed_embed = streamed_embed_standby;
    const auto bytes = embed_tokens.nbytes();
    embed_tokens = Array(0.0f);
    loaded_bytes_ -= bytes;
    return bytes;
}

void Ernie55Model::finish_weights() {
    const auto take = [&](const std::string& name) {
        auto node = tensors_.extract(name);
        if (node.empty()) throw std::invalid_argument("missing ERNIE 5.5 tensor " + name);
        return std::move(node.mapped());
    };
    const auto load = [&](const std::string& name, Array& dst) { dst = take(name); };
    const auto linear = [&](const std::string& name, LinearWeight& dst) {
        auto w = take(name);
        if (w.dtype() == mx::uint8) {
            dst = LinearWeight::make_fp8_block(w, take(name + "_scale_inv"));
        } else {
            dst = LinearWeight::make_dense(w);
        }
    };

    const auto load_moe = [&](const std::string& prefix, LatentMoeWeights& moe) {
        const auto name = prefix + "block_sparse_moe.";
        linear(name + "gate.weight", moe.gate);
        linear(name + "gate.weight_1", moe.gate_1);
        load(name + "e_score_correction_bias", moe.e_score_correction_bias);
        load(name + "gate.routed_scaling_factor_param", moe.routed_scaling_factor_param);
        linear(name + "fc1_latent_proj.weight", moe.fc1_latent_proj);
        linear(name + "fc2_latent_proj.weight", moe.fc2_latent_proj);
        load(name + "latent_norm.weight", moe.latent_norm);
        linear(name + "shared_experts.w1.weight", moe.shared_w1);
        linear(name + "shared_experts.w2.weight", moe.shared_w2);
        linear(name + "shared_experts.w3.weight", moe.shared_w3);
        if (!moe.w1_bank.num_experts || !moe.w2_bank.num_experts || !moe.w3_bank.num_experts) {
            throw std::invalid_argument("missing ERNIE 5.5 expert bank in " + prefix);
        }
    };

    if (!streamed_embed) {
        load("model.embed_tokens.weight", embed_tokens);
    } else if (streamed_embed.vocab_size != config.vocab_size ||
               streamed_embed.hidden_size != config.hidden_size) {
        throw std::invalid_argument("invalid streamed ERNIE 5.5 embedding shape");
    }
    load("model.mhc_contract.hc_head_fn", contract.hc_head_fn);
    load("model.mhc_contract.hc_head_base", contract.hc_head_base);
    load("model.mhc_contract.hc_head_scale", contract.hc_head_scale);
    load("model.norm.weight", norm);
    if (auto* dense = std::get_if<LinearWeight>(&lm_head)) {
        linear("lm_head.weight", *dense);
    }
    load("model.lm_head.multimax_ranges", multimax.ranges);
    load("model.lm_head.multimax_ts", multimax.ts);
    multimax.params_f32 = multimax.metal_params();
    mx::eval(*multimax.params_f32);

    std::optional<Array> prewarm_mla_uk;
    std::optional<Array> prewarm_mla_uv;
    const Ernie55HcaWeights* prewarm_hca_vha = nullptr;
    const Ernie55AttnConfig* prewarm_hca_cfg = nullptr;
    bool prewarm_fp8_o_dequant = false;
    for (size_t l = 0; l < layers.size(); ++l) {
        const auto prefix = "model.layers." + std::to_string(l) + ".";
        const auto attn = prefix + "self_attn.";
        const auto core = attn + "core_attention.";
        auto& block = layers[l];
        load_mix(load, prefix + "self_attention_hyper_connection.", block.attention_mix);
        load_mix(load, prefix + "mlp_hyper_connection.", block.mlp_mix);
        load(prefix + "input_layernorm.weight", block.attention_norm);
        load(prefix + "post_attention_layernorm.weight", block.mlp_norm);
        std::visit([&](auto& w) {
            load(attn + "vha_postmix_U", w.vha_postmix_U);
            load(attn + "vha_postmix_V", w.vha_postmix_V);
            linear(attn + "gate_proj.weight", w.gate_proj);
            linear(attn + "o_proj.weight", w.o_proj);
        }, block.attention);
        if (auto* w = std::get_if<Ernie55HcaWeights>(&block.attention)) {
            linear(attn + "linear_q_down_proj.weight", w->linear_q_down_proj);
            load(attn + "q_layernorm.weight", w->q_layernorm);
            linear(attn + "linear_q_up_proj.weight", w->linear_q_up_proj);
            linear(attn + "linear_kv_proj.weight", w->linear_kv_proj);
            load(attn + "kv_layernorm.weight", w->kv_layernorm);
            load(core + "attn_sink", w->attn_sink);
            load(core + "compressor.ape", w->compressor_ape);
            linear(core + "compressor.linear_wgate.weight", w->compressor_linear_wgate);
            linear(core + "compressor.linear_wkv.weight", w->compressor_linear_wkv);
            load(core + "compressor.norm.weight", w->compressor_norm);
            linear(attn + "linear_o_group_proj", w->linear_o_group_proj);
            vf::bailing::pack_fp8_parts(w->packed_qkv,
                                        std::array{&w->linear_q_down_proj, &w->linear_kv_proj}, false);
            vf::bailing::pack_fp8_parts(w->packed_compressor,
                                        std::array{&w->compressor_linear_wkv, &w->compressor_linear_wgate});
            w->pack_dense_compressor();
            w->linear_o_group_proj.weight = mx::contiguous(w->linear_o_group_proj.weight);
            w->linear_o_group_proj.scales = mx::contiguous(w->linear_o_group_proj.scales);
            if (w->linear_o_group_proj.format == WeightFormat::fp8_block_128) {
                prewarm_fp8_o_dequant = true;
            }
            if (!prewarm_hca_vha) {
                const auto& hcfg = attention_configs[l];
                if (hcfg.num_attention_heads == 64 &&
                    hcfg.head_dim >= 16 && (hcfg.head_dim % 16) == 0 &&
                    hcfg.vha_rank > 0 && hcfg.vha_rank <= 32 &&
                    hcfg.qk_nope_head_dim >= 0 && (hcfg.qk_nope_head_dim % 16) == 0 &&
                    hcfg.qk_rope_head_dim >= 16 && (hcfg.qk_rope_head_dim % 16) == 0 &&
                    hcfg.qk_nope_head_dim + hcfg.qk_rope_head_dim <= hcfg.head_dim) {
                    prewarm_hca_vha = w;
                    prewarm_hca_cfg = &hcfg;
                }
            }
            const auto& groups = w->o_group_weights(attention_configs[l]);
            std::vector<Array> group_views{w->linear_o_group_proj.weight, w->linear_o_group_proj.scales};
            group_views.reserve(2 + groups.size() * 2);
            for (const auto& g : groups) {
                group_views.push_back(g.weight);
                if (g.format == WeightFormat::fp8_block_128) {
                    group_views.push_back(g.scales);
                }
            }
            mx::eval(group_views);
        } else {
            auto& mla = std::get<Ernie55MlaDsaWeights>(block.attention);
            linear(attn + "q_a_proj.weight", mla.q_a_proj);
            load(attn + "q_a_layernorm.weight", mla.q_a_layernorm);
            linear(attn + "q_b_proj.weight", mla.q_b_proj);
            linear(attn + "kv_a_proj_with_mqa.weight", mla.kv_a_proj_with_mqa);
            load(attn + "kv_a_layernorm.weight", mla.kv_a_layernorm);
            linear(attn + "kv_b_proj.weight", mla.kv_b_proj);
            load(core + "softmax_offset", mla.softmax_offset);
            linear(core + "indexer.wq_b.weight", mla.indexer_wq_b);
            linear(core + "indexer.wk.weight", mla.indexer_wk);
            load(core + "indexer.k_norm.weight", mla.indexer_k_norm_weight);
            load(core + "indexer.k_norm.bias", mla.indexer_k_norm_bias);
            linear(core + "indexer.weights_proj.weight", mla.indexer_weights_proj);
            // The query and indexer key end on scale block boundaries. Keep the KV tail last.
            vf::bailing::pack_fp8_parts(
                mla.packed_qkv,
                std::array{&mla.q_a_proj, &mla.indexer_wk, &mla.kv_a_proj_with_mqa}, false);
            if (mla.packed_qkv.out_dim == 0) {
                vf::bailing::pack_fp8_parts(
                    mla.packed_qkv,
                    std::array{&mla.q_a_proj, &mla.kv_a_proj_with_mqa}, false);
            }
            vf::bailing::pack_fp8_parts(
                mla.packed_q_b_idx,
                std::array{&mla.q_b_proj, &mla.indexer_wq_b}, false);
            const auto [uk, uv] = mla.decompose_kv_b(attention_configs[l]);
            const auto sink = mla.softmax_offset_f32();
            mx::eval(uk, uv, sink);
            if (!prewarm_mla_uk && uk.ndim() == 3 && uk.shape(1) == 192 && uk.shape(2) == 512 &&
                uv.ndim() == 3 && uv.shape(1) == 512 && uv.shape(2) == 256) {
                prewarm_mla_uk = uk;
                prewarm_mla_uv = uv;
            }
            loaded_bytes_ += uk.nbytes() + uv.nbytes() + sink.nbytes();
            loaded_bytes_ -= mla.kv_b_proj.nbytes() + mla.softmax_offset.nbytes();
            mla.kv_b_proj = LinearWeight{};
            mla.softmax_offset = Array(0.0f);
        }
        if (auto* w = std::get_if<DenseSituMlpWeights>(&block.mlp)) {
            linear(prefix + "mlp.gate_proj.weight", w->gate_proj);
            linear(prefix + "mlp.up_proj.weight", w->up_proj);
            linear(prefix + "mlp.down_proj.weight", w->down_proj);
            vf::bailing::pack_fp8_parts(w->packed_gate_up, std::array{&w->gate_proj, &w->up_proj});
        } else {
            auto& moe = std::get<LatentMoeWeights>(block.mlp);
            load_moe(prefix, moe);
            moe.pack_shared_projections();
        }
        if ((l + 1) % 4 == 0) {
            mx::synchronize();
            mx::clear_cache();
        }
    }
    if (dspark) {
        linear("model.mtp.feature_projection.weight", dspark->feature_projection);
        load("model.mtp.feature_norm.weight", dspark->feature_norm);
        load("model.mtp.mhc_contract.hc_head_fn", dspark->mhc_contract.hc_head_fn);
        load("model.mtp.mhc_contract.hc_head_base", dspark->mhc_contract.hc_head_base);
        load("model.mtp.mhc_contract.hc_head_scale", dspark->mhc_contract.hc_head_scale);
        load("model.mtp.norm.weight", dspark->norm);
        load("model.mtp.markov_head.markov_w1.weight", dspark->markov_w1);
        linear("model.mtp.markov_head.markov_w2.weight", dspark->markov_w2);
        linear("model.mtp.confidence_head.projection.weight", dspark->confidence_proj);
        for (size_t s = 0; s < dspark->stages.size(); ++s) {
            const auto prefix = "model.mtp." + std::to_string(s) + ".";
            const auto attn = prefix + "self_attn.";
            const auto core = attn + "core_attention.";
            auto& st = dspark->stages[s];
            load_mix(load, prefix + "self_attention_hyper_connection.", st.attn_mhc);
            load_mix(load, prefix + "mlp_hyper_connection.", st.mlp_mhc);
            load(prefix + "input_layernorm.weight", st.input_layernorm);
            load(prefix + "post_attention_layernorm.weight", st.post_attention_layernorm);
            auto& sa = st.attn;
            linear(attn + "linear_q_down_proj.weight", sa.linear_q_down_proj);
            load(attn + "q_layernorm.weight", sa.q_layernorm);
            linear(attn + "linear_q_up_proj.weight", sa.linear_q_up_proj);
            linear(attn + "linear_kv_proj.weight", sa.linear_kv_proj);
            load(attn + "kv_layernorm.weight", sa.kv_layernorm);
            load(core + "attn_sink", sa.attn_sink);
            load(attn + "vha_postmix_U", sa.vha_postmix_U);
            load(attn + "vha_postmix_V", sa.vha_postmix_V);
            LinearWeight o_group_stacked;
            linear(attn + "linear_o_group_proj", o_group_stacked);
            o_group_stacked.weight = mx::contiguous(o_group_stacked.weight);
            o_group_stacked.scales = mx::contiguous(o_group_stacked.scales);
            mx::eval(o_group_stacked.weight, o_group_stacked.scales);
            sa.linear_o_group_proj =
                GroupedLinearWeight::make_from_stacked(o_group_stacked, config.o_groups);
            linear(attn + "gate_proj.weight", sa.gate_proj);
            linear(attn + "o_proj.weight", sa.o_proj);
            load_moe(prefix, st.moe);
        }
        dspark->finish_weights();
    }
    if (!tensors_.empty()) {
        throw std::invalid_argument("unexpected ERNIE 5.5 tensor " + tensors_.begin()->first);
    }

    std::vector<Array> mhc_transposed;
    mhc_transposed.reserve(layers.size() * 2 + 1);
    contract.pretranspose(mhc_transposed);
    for (auto& block : layers) {
        block.attention_mix.pretranspose(mhc_transposed);
        block.mlp_mix.pretranspose(mhc_transposed);
        if (config.hc_mult == 4) {
            for (auto* mix : {&block.attention_mix, &block.mlp_mix}) {
                mix->bias_f32 = mhc_coefficients(*mix);
                mhc_transposed.push_back(*mix->bias_f32);
            }
        }
    }
    if (config.hc_mult == 4) {
        contract.hc_head_base = mhc_contract_coefficients(contract);
        mhc_transposed.push_back(contract.hc_head_base);
    }
    mx::eval(mhc_transposed);
    mx::synchronize();
    contract.hc_head_fn = Array(0.0f);
    for (auto& block : layers) {
        block.attention_mix.mapping_proj = Array(0.0f);
        block.mlp_mix.mapping_proj = Array(0.0f);
    }
    mx::clear_cache();
    if (mx::default_device() == mx::Device::gpu && config.hc_mult == 4 && config.hidden_size == 4096 &&
        !layers.empty()) {
        prewarm_mhc_rows(layers.front().attention_mix, layers.front().attention_norm, contract, norm, config);
    }
    if (mx::default_device() == mx::Device::gpu &&
        std::holds_alternative<dsv41::packed_head::PackedHead>(lm_head)) {
        for (const int rows : {1, 2, 4, 7, 8, 12, 16, 28, 32}) {
            const auto x = mx::zeros({rows, config.hidden_size}, mx::bfloat16);
            mx::eval(ernie55_head_project(x, lm_head, true));
        }
        if (mx::metal::is_nax_available()) {
            const auto x = mx::zeros({16, config.hidden_size}, mx::bfloat16);
            mx::eval(ernie55_head_project(x, lm_head, false));
        }
        mx::synchronize();
    }
    bool warmed_moe = false;
    if (mx::default_device() == mx::Device::gpu) {
        for (const auto& block : layers) {
            if (const auto* moe = std::get_if<LatentMoeWeights>(&block.mlp);
                moe && prewarm_latent_moe_mxfp4(*moe, config)) {
                warmed_moe = true;
                break;
            }
        }
        if (!warmed_moe && dspark && !dspark->stages.empty()) {
            prewarm_latent_moe_mxfp4(dspark->stages.front().moe, config);
        }
    }
    if (prewarm_fp8_o_dequant && mx::default_device() == mx::Device::gpu) {
        const PauseStackedODequantDispatchCounter pause_o_dequant;
        Array pw_w = mx::zeros({128, 1024}, mx::uint8);
        Array pw_s = mx::ones({1, 8}, mx::float32);
        mx::eval(pw_w, pw_s);
        Array pw_out = vf::bailing::dequantize_fp8_block_128_bf16_metal(pw_w, pw_s);
        mx::eval(pw_out);
    }
    if (prewarm_mla_uk && prewarm_mla_uv && mx::default_device() == mx::Device::gpu) {
        const PauseMlaAbsorbRowsDispatchCounter pause_absorb;
        const int heads = prewarm_mla_uk->shape(0);
        for (const int r : {2, 3, 4, 5, 6, 7, 8, 9}) {
            Array qn_r = mx::zeros({r, heads, 192}, mx::bfloat16);
            Array ol_r = mx::zeros({r, heads, 512}, mx::bfloat16);
            mx::eval(qn_r, ol_r);
            if (auto ok = mla_absorb_uk_rows(qn_r, *prewarm_mla_uk)) {
                mx::eval(*ok);
            }
            if (auto ov = mla_absorb_uv_rows(ol_r, *prewarm_mla_uv)) {
                mx::eval(*ov);
            }
            const int r0 = r / 2;
            const int r1 = r - r0;
            Array ol_0 = mx::zeros({r0, heads, 512}, mx::bfloat16);
            Array ol_1 = mx::zeros({r1, heads, 512}, mx::bfloat16);
            mx::eval(ol_0, ol_1);
            if (auto ovl = mla_absorb_uv_rows_lanes({ol_0, ol_1}, *prewarm_mla_uv)) {
                mx::eval(*ovl);
            }
        }
    }
    if (prewarm_hca_vha && prewarm_hca_cfg && mx::default_device() == mx::Device::gpu) {
        const PauseVhaLanesDispatchCounter pause_vha_lanes;
        Array o0 = mx::zeros({4, prewarm_hca_cfg->num_attention_heads, prewarm_hca_cfg->head_dim}, mx::bfloat16);
        Array o1 = mx::zeros({4, prewarm_hca_cfg->num_attention_heads, prewarm_hca_cfg->head_dim}, mx::bfloat16);
        Array freqs = mx::ones({prewarm_hca_cfg->qk_rope_head_dim / 2}, mx::float32);
        const std::vector<int> pos(8, 0);
        mx::eval(o0, o1, freqs);
        Array pw_vha = apply_vha_coalesced_opt_rope_lanes(
            {o0, o1}, prewarm_hca_vha->vha_postmix_U, prewarm_hca_vha->vha_postmix_V,
            &freqs, &pos, prewarm_hca_cfg->qk_nope_head_dim, prewarm_hca_cfg->qk_rope_head_dim,
            true, true);
        mx::eval(pw_vha);
    }
    if (dspark && mx::default_device() == mx::Device::gpu && config.hidden_size >= 8 &&
        (config.hidden_size % 4) == 0) {
        const PauseDsparkPrewarmCounters pause_dspark;
        Array pw_x = mx::zeros({8, config.hc_mult, config.hidden_size}, mx::bfloat16);
        mx::eval(pw_x);
        const std::array<DsparkRowSpan, 2> pw_spans{{{0, 2}, {4, 2}}};
        Array pw_f = fold_target_streams_mean_spans(pw_x, pw_spans);
        Array pw_c = concat_target_taps_bf16(pw_f, pw_f, pw_f);
        mx::eval(pw_f, pw_c);
    }
    mx::synchronize();
    mx::clear_cache();
}

Ernie55Session::Ernie55Session(const Ernie55Model& m, bool capture_enabled)
    : model(m), capture_targets(capture_enabled) {
    layers.reserve(m.layers.size());
    for (size_t i = 0; i < m.layers.size(); ++i) {
        const auto& cfg = m.attention_configs[i];
        if (m.config.is_mla_layer(i)) layers.emplace_back(Ernie55MlaDsaState(cfg));
        else layers.emplace_back(Ernie55HcaState(cfg));
    }
    if (m.dspark) dspark_state.emplace(m.config);
}

bool Ernie55Session::dspark_ready() const {
    return model.dspark.has_value() && dspark_state.has_value() && dspark_state->is_warm() &&
           dspark_state->committed_length() == position_;
}

void Ernie55Session::reset() {
    for (auto& layer : layers) std::visit([](auto& state) { state.reset(); }, layer);
    capture.reset();
    if (dspark_state) dspark_state->reset();
    position_ = 0;
}

Ernie55Mark Ernie55Session::capture_mark() const {
    Ernie55Mark mark{position_, {}, capture,
                     dspark_state ? std::optional(dspark_state->capture_mark()) : std::nullopt};
    mark.layers.reserve(layers.size());
    for (const auto& state : layers) {
        mark.layers.push_back(std::visit([](const auto& layer) -> AttentionMark {
            return layer.capture_mark();
        }, state));
    }
    return mark;
}

void Ernie55Session::restore_mark(const Ernie55Mark& mark) {
    if (mark.layers.size() != layers.size() || mark.position > position_ ||
        dspark_state.has_value() != mark.dspark.has_value()) {
        throw std::invalid_argument("invalid ERNIE 5.5 savepoint");
    }
    for (size_t i = 0; i < layers.size(); ++i) {
        if (auto* hca = std::get_if<Ernie55HcaState>(&layers[i])) {
            hca->restore_mark(std::get<Ernie55HcaMark>(mark.layers[i]));
        } else {
            std::get<Ernie55MlaDsaState>(layers[i]).restore_mark(
                std::get<Ernie55MlaDsaMark>(mark.layers[i]));
        }
    }
    if (dspark_state) dspark_state->restore_mark(*mark.dspark);
    position_ = mark.position;
    capture = mark.capture;
}

void Ernie55Session::truncate(int new_length) {
    if (new_length < 0 || new_length > position_) {
        throw std::invalid_argument("invalid ERNIE 5.5 truncate length");
    }
    for (const auto& layer : layers) {
        if (const auto* hca = std::get_if<Ernie55HcaState>(&layer)) {
            const int target = new_length / hca->compress_ratio;
            const int current = position_ / hca->compress_ratio;
            if (position_ - new_length > hca->swa_slack ||
                (target != current && new_length % hca->compress_ratio != 0 &&
                 (target != current - 1 || !hca->prev_completed))) {
                throw std::invalid_argument("ERNIE 5.5 truncate exceeds HCA rollback window");
            }
        }
    }
    for (auto& layer : layers) {
        std::visit([&](auto& state) { state.truncate(new_length); }, layer);
    }
    if (dspark_state && dspark_state->committed_length() > new_length) {
        dspark_state->truncate(new_length);
    }
    if (capture) {
        const int rows = new_length - capture->start;
        if (rows <= 0) capture.reset();
        else if (rows < capture->rows.shape(0)) {
            capture->rows = mx::slice(capture->rows, {0, 0}, {rows, capture->rows.shape(1)});
        }
    }
    position_ = new_length;
}

void Ernie55Session::collect_roots(std::vector<Array>& roots) const {
    for (const auto& layer : layers) {
        std::visit([&](const auto& state) { state.collect_roots(roots); }, layer);
    }
    if (dspark_state) dspark_state->collect_roots(roots);
    if (capture) roots.push_back(capture->rows);
}

namespace {

// VESPERFORGE_ERNIE55_INCREMENTAL_ROOTS=0 falls back to scanning all history pages and stages.
bool ernie55_incremental_roots_enabled() {
    const char* env = std::getenv("VESPERFORGE_ERNIE55_INCREMENTAL_ROOTS");
    return !env || std::string_view(env) != "0";
}

void collect_pool_append_roots(const PagedBf16Pool& pool, int start_rows,
                               std::vector<Array>& out) {
    const int pr = pool.page_rows();
    const size_t first_page = (pr > 0 && start_rows > 0)
        ? static_cast<size_t>(start_rows / pr)
        : 0u;
    const size_t total_pages = pool.page_count();
    for (size_t idx = first_page; idx < total_pages; ++idx) {
        if (const auto* page = pool.page_ptr(idx)) {
            out.push_back(page->rows);
            detail::ernie55_collected_pool_pages.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

void collect_layer_append_roots(const AttentionState& layer, int start_pos,
                                std::vector<Array>& out, bool incremental) {
    if (!incremental) {
        std::visit([&](const auto& state) {
            if constexpr (std::is_same_v<std::decay_t<decltype(state)>, Ernie55MlaDsaState>) {
                detail::ernie55_collected_pool_pages.fetch_add(
                    state.latent_pool.page_count() + state.index_k_pool.page_count(),
                    std::memory_order_relaxed);
            } else {
                detail::ernie55_collected_pool_pages.fetch_add(
                    state.global_pool.page_count(), std::memory_order_relaxed);
            }
            state.collect_roots(out);
        }, layer);
        return;
    }
    if (const auto* mla = std::get_if<Ernie55MlaDsaState>(&layer)) {
        collect_pool_append_roots(mla->latent_pool, start_pos, out);
        collect_pool_append_roots(mla->index_k_pool, start_pos, out);
    } else {
        const auto& hca = std::get<Ernie55HcaState>(layer);
        const int ratio = std::max(1, hca.compress_ratio);
        const int start_global = start_pos > 0 ? (start_pos / ratio) : 0;
        collect_pool_append_roots(hca.global_pool, start_global, out);
        hca.swa_ring.collect_roots(out);
        if (hca.pending) {
            out.push_back(hca.pending->kv_f32);
            out.push_back(hca.pending->gate_f32);
        }
        if (hca.prev_completed) {
            out.push_back(hca.prev_completed->kv_f32);
            out.push_back(hca.prev_completed->gate_f32);
        }
    }
}

void collect_session_tail_roots(const Ernie55Session& session, int start_pos,
                                size_t tail_stage_start, std::vector<Array>& out,
                                bool incremental) {
    if (!incremental) {
        for (const auto& layer : session.layers) {
            collect_layer_append_roots(layer, 0, out, false);
        }
    } else {
        for (size_t l = tail_stage_start; l < session.layers.size(); ++l) {
            collect_layer_append_roots(session.layers[l], start_pos, out, true);
        }
    }
    if (session.dspark_state) session.dspark_state->collect_roots(out);
    if (session.capture) out.push_back(session.capture->rows);
}

Array join(const std::vector<Array>& rows) {
    return rows.size() == 1 ? rows.front() : mx::concatenate(rows, 0);
}

Array run_chunk(const Ernie55Model& model, std::span<const PrefillLane> lanes, bool full_logits,
                bool exact_prefill, bool draft_exact_lanes, bool defer_dspark_commit = false,
                Array* verify_capture = nullptr, std::span<const size_t> remaining_after = {},
                bool prune_readout = false, bool verify_readout_only = false,
                size_t* out_tail_stage_start = nullptr) {
    const auto& cfg = model.config;
    const bool inc_roots = ernie55_incremental_roots_enabled();
    std::vector<int32_t> tokens;
    std::vector<int> offsets{0};
    std::vector<int> positions;
    std::vector<int> row_counts;
    const bool trim_tail = ernie55_prefill_tail_dspark_enabled();
    std::vector<int> dspark_keep(lanes.size(), 0);
    std::vector<int> dspark_skip(lanes.size(), 0);
    bool need_full_capture = verify_capture != nullptr;
    int total_dspark_keep = 0;
    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        const int count_i = static_cast<int>(lane.tokens.size());
        tokens.insert(tokens.end(), lane.tokens.begin(), lane.tokens.end());
        offsets.push_back(static_cast<int>(tokens.size()));
        positions.push_back(lane.session->position());
        row_counts.push_back(count_i);
        const bool stream_dspark = model.dspark.has_value() &&
                                   lane.session->dspark_state.has_value() &&
                                   !defer_dspark_commit &&
                                   cfg.dspark_num_stages > 0;
        if (stream_dspark) {
            const size_t rem_i = (i < remaining_after.size()) ? remaining_after[i] : 0u;
            const int ring_cap = lane.session->dspark_state->stage_rings[0].ring_size();
            if (trim_tail) {
                int keep_i = (rem_i >= static_cast<size_t>(ring_cap))
                    ? 0
                    : std::min(count_i, ring_cap - static_cast<int>(rem_i));
                const int stock_keep = std::min(count_i, ring_cap);
                if (!draft_exact_lanes && keep_i > 0 && keep_i < stock_keep && stock_keep >= 16) {
                    keep_i = stock_keep;
                }
                dspark_keep[i] = keep_i;
                dspark_skip[i] = count_i - keep_i;
            } else {
                dspark_keep[i] = count_i;
                dspark_skip[i] = 0;
            }
        }
        need_full_capture |= lane.session->capture_targets;
        total_dspark_keep += dspark_keep[i];
    }
    const int rows = offsets.back();
    const bool use_compact_capture = trim_tail && !need_full_capture && (total_dspark_keep > 0);
    const bool capture_targets = need_full_capture || (total_dspark_keep > 0);
    std::vector<DsparkRowSpan> keep_spans;
    std::vector<DsparkPackedCommitLane> packed_commit_lanes;
    if (use_compact_capture) {
        keep_spans.reserve(lanes.size());
        packed_commit_lanes.reserve(lanes.size());
        for (size_t i = 0; i < lanes.size(); ++i) {
            if (dspark_keep[i] > 0) {
                keep_spans.push_back({offsets[i] + dspark_skip[i], dspark_keep[i]});
                packed_commit_lanes.push_back({
                    &*lanes[i].session->dspark_state,
                    positions[i] + dspark_skip[i],
                    dspark_keep[i],
                });
            }
        }
    }
    const bool exact_lanes = exact_prefill || (rows <= 16);
    const bool exact_mhc = exact_prefill || rows < 16;
    const bool head_exact = exact_lanes || !full_logits;
    std::vector<int> readout_rows;
    bool readout_pruned_empty = false;
    if (!full_logits) {
        readout_rows.reserve(lanes.size());
        if (prune_readout) {
            for (size_t i = 0; i < lanes.size(); ++i) {
                const size_t rem_i = (i < remaining_after.size()) ? remaining_after[i] : 0u;
                if (rem_i == 0u && lanes[i].want_readout) {
                    readout_rows.push_back(offsets[i + 1] - 1);
                }
            }
            if (!readout_rows.empty() && !head_exact && readout_rows.size() < lanes.size()) {
                readout_rows.clear();
                for (size_t i = 1; i < offsets.size(); ++i) readout_rows.push_back(offsets[i] - 1);
            }
            readout_pruned_empty = readout_rows.empty();
        } else {
            for (size_t i = 1; i < offsets.size(); ++i) readout_rows.push_back(offsets[i] - 1);
        }
    }
    const bool last_layer_captured = capture_targets && !model.layers.empty() &&
        std::find(cfg.dspark_target_layer_ids.begin(), cfg.dspark_target_layer_ids.end(),
                  static_cast<int>(model.layers.size() - 1)) != cfg.dspark_target_layer_ids.end();
    const bool defer_last_combine = !full_logits && !last_layer_captured && !exact_mhc &&
                                    ernie55_mhc_chain_enabled();

    auto emb = lookup_embed_tokens(model.embed_tokens, &model.streamed_embed, tokens, cfg.vocab_size);
    auto x = mhc_expand_streams(emb, cfg.hc_mult);
    std::optional<MhcBranch> attn_mix;
    std::vector<std::optional<Array>> captures(cfg.dspark_target_layer_ids.size());
    size_t stage_start = 0;
    for (size_t l = 0; l < model.layers.size(); ++l) {
        const auto& block = model.layers[l];
        const auto& attn = model.attention_configs[l];
        const auto mix = attn_mix
            ? std::move(*attn_mix)
            : mhc_branch(x, block.attention_mix, block.attention_norm, cfg, exact_mhc);
        attn_mix.reset();
        const auto run_attention = [&]<class State>(const auto& weights, auto cohort) {
            std::vector<State*> states;
            for (const auto& lane : lanes) states.push_back(&std::get<State>(lane.session->layers[l]));
            return cohort(attn, weights, states, mix.input, positions, row_counts, exact_lanes);
        };
        const auto attention = cfg.is_mla_layer(l)
            ? run_attention.template operator()<Ernie55MlaDsaState>(
                std::get<Ernie55MlaDsaWeights>(block.attention), mla_dsa_forward_cohort)
            : run_attention.template operator()<Ernie55HcaState>(
                std::get<Ernie55HcaWeights>(block.attention), hca_forward_cohort);
        auto [x_after_attn, mlp_mix] = mhc_post_branch(
            x, attention, std::nullopt, mix.post, mix.comb,
            block.mlp_mix, block.mlp_norm, cfg, exact_mhc);
        x = std::move(x_after_attn);

        const bool has_next_layer = l + 1 < model.layers.size();
        if (has_next_layer) {
            const auto& next_block = model.layers[l + 1];
            if (cfg.is_moe_layer(l)) {
                auto [routed_y, shared_y] = latent_moe_forward_split(
                    mlp_mix.input, std::get<LatentMoeWeights>(block.mlp), cfg, exact_lanes);
                auto [x_next, next_mix] = mhc_post_branch(
                    x, routed_y, shared_y, mlp_mix.post, mlp_mix.comb,
                    next_block.attention_mix, next_block.attention_norm, cfg, exact_mhc);
                x = std::move(x_next);
                attn_mix = std::move(next_mix);
            } else {
                const auto mlp = dense_situ_mlp_forward(
                    mlp_mix.input, std::get<DenseSituMlpWeights>(block.mlp), cfg, exact_lanes);
                auto [x_next, next_mix] = mhc_post_branch(
                    x, mlp, std::nullopt, mlp_mix.post, mlp_mix.comb,
                    next_block.attention_mix, next_block.attention_norm, cfg, exact_mhc);
                x = std::move(x_next);
                attn_mix = std::move(next_mix);
            }
        } else if (defer_last_combine) {
            if (!readout_pruned_empty) {
                const Array idx(readout_rows.data(), {static_cast<int>(readout_rows.size())}, mx::int32);
                const Array x_sel = mx::take(x, idx, 0);
                Array post_sel = mx::take(mlp_mix.post, idx, 0);
                if (readout_rows.size() == 1) {
                    post_sel = mx::concatenate(
                        {post_sel, mx::zeros({1, cfg.hc_mult}, post_sel.dtype())}, 0);
                }
                const Array comb_sel = mx::take(mlp_mix.comb, idx, 0);
                if (cfg.is_moe_layer(l)) {
                    auto [routed_y, shared_y] = latent_moe_forward_split(
                        mlp_mix.input, std::get<LatentMoeWeights>(block.mlp), cfg, exact_lanes);
                    x = mhc_post_combine_add2(
                        x_sel, mx::take(routed_y, idx, 0), mx::take(shared_y, idx, 0),
                        post_sel, comb_sel);
                } else {
                    const auto mlp = dense_situ_mlp_forward(
                        mlp_mix.input, std::get<DenseSituMlpWeights>(block.mlp), cfg, exact_lanes);
                    x = mhc_post_combine(x_sel, mx::take(mlp, idx, 0), post_sel, comb_sel);
                }
            }
        } else {
            if (cfg.is_moe_layer(l)) {
                auto [routed_y, shared_y] = latent_moe_forward_split(
                    mlp_mix.input, std::get<LatentMoeWeights>(block.mlp), cfg, exact_lanes);
                x = mhc_post_combine_add2(x, routed_y, shared_y, mlp_mix.post, mlp_mix.comb);
            } else {
                const auto mlp = dense_situ_mlp_forward(
                    mlp_mix.input, std::get<DenseSituMlpWeights>(block.mlp), cfg, exact_lanes);
                x = mhc_post_combine(x, mlp, mlp_mix.post, mlp_mix.comb);
            }
        }
        if (capture_targets) {
            for (size_t i = 0; i < captures.size(); ++i) {
                if (cfg.dspark_target_layer_ids[i] == static_cast<int>(l)) {
                    if (use_compact_capture && total_dspark_keep < rows) {
                        captures[i] = fold_target_streams_mean_spans(x, keep_spans);
                    } else {
                        captures[i] = fold_target_streams_mean(x);
                    }
                }
            }
        }
        const size_t stage_layers = rows >= 2048 ? 2 : (rows >= 64 ? 6 : 8);
        if ((l + 1) % stage_layers == 0 && has_next_layer) {
            std::vector<Array> stage;
            stage.push_back(x);
            if (attn_mix) {
                stage.push_back(attn_mix->input);
                stage.push_back(attn_mix->post);
                stage.push_back(attn_mix->comb);
            }
            for (size_t lane_idx = 0; lane_idx < lanes.size(); ++lane_idx) {
                for (size_t s = stage_start; s <= l; ++s) {
                    collect_layer_append_roots(lanes[lane_idx].session->layers[s],
                                               positions[lane_idx], stage, inc_roots);
                }
            }
            for (const auto& capture : captures) {
                if (capture) stage.push_back(*capture);
            }
            vf::async_eval(std::move(stage));
            stage_start = l + 1;
        }
    }
    for (size_t i = 0; i < lanes.size(); ++i) {
        if (dspark_skip[i] > 0) {
            lanes[i].session->dspark_state->advance_overwritten(dspark_skip[i]);
            dspark_detail::prefill_tail_skipped_rows.fetch_add(
                static_cast<uint64_t>(dspark_skip[i]), std::memory_order_relaxed);
        }
    }
    if (use_compact_capture) {
        Array all_tails(0.0f);
        if (captures.size() == 1) {
            all_tails = captures[0].value();
        } else if (captures.size() == 3) {
            all_tails = concat_target_taps_bf16(
                captures[0].value(), captures[1].value(), captures[2].value());
        } else {
            std::vector<Array> parts;
            parts.reserve(captures.size());
            for (const auto& capture : captures) parts.push_back(capture.value());
            all_tails = mx::concatenate(parts, 1);
        }
        commit_context_cohort_packed(
            cfg, *model.dspark, packed_commit_lanes, all_tails, draft_exact_lanes);
    } else if (capture_targets) {
        std::vector<Array> parts;
        parts.reserve(captures.size());
        for (const auto& capture : captures) parts.push_back(capture.value());
        const auto features = parts.size() == 1 ? parts.front() : mx::concatenate(parts, 1);
        if (verify_capture != nullptr) {
            *verify_capture = features;
        } else {
            std::vector<DsparkCommitLane> commit_lanes;
            commit_lanes.reserve(lanes.size());
            for (size_t i = 0; i < lanes.size(); ++i) {
                auto& sess = *lanes[i].session;
                if (dspark_keep[i] > 0) {
                    const int row_begin = offsets[i] + dspark_skip[i];
                    const int row_end = offsets[i + 1];
                    commit_lanes.push_back({
                        &*sess.dspark_state,
                        mx::slice(features, {row_begin, 0}, {row_end, features.shape(1)}),
                        positions[i] + dspark_skip[i]
                    });
                }
                if (sess.capture_targets) {
                    const auto next =
                        mx::slice(features, {offsets[i], 0}, {offsets[i + 1], features.shape(1)});
                    if (sess.dspark_state) {
                        sess.capture = Ernie55Capture{positions[i], next};
                    } else {
                        auto& prev = sess.capture;
                        prev = prev ? Ernie55Capture{prev->start, mx::concatenate({prev->rows, next}, 0)}
                                    : Ernie55Capture{positions[i], next};
                    }
                }
            }
            if (!commit_lanes.empty()) {
                commit_context_cohort(cfg, *model.dspark, commit_lanes, draft_exact_lanes);
            }
        }
    }

    if (!full_logits) {
        if (prune_readout && readout_rows.size() < lanes.size()) {
            detail::prefill_readout_pruned_rows.fetch_add(
                static_cast<uint64_t>(lanes.size() - readout_rows.size()),
                std::memory_order_relaxed);
        }
        if (readout_pruned_empty) {
            if (out_tail_stage_start) *out_tail_stage_start = stage_start;
            for (const auto& lane : lanes) {
                lane.session->position_ += static_cast<int>(lane.tokens.size());
            }
            return mx::zeros({0, model.config.vocab_size}, mx::float32);
        }
        if (!defer_last_combine) {
            x = mx::take(x, Array(readout_rows.data(), {static_cast<int>(readout_rows.size())}, mx::int32), 0);
        }
    }
    if (out_tail_stage_start) *out_tail_stage_start = stage_start;
    detail::prefill_lm_head_dispatches.fetch_add(1, std::memory_order_relaxed);
    const auto h = mhc_contract_norm(x, model.contract, model.norm, cfg, std::nullopt, head_exact);
    const auto raw_logits = ernie55_head_project(h, model.lm_head, head_exact);
    const auto logits = verify_readout_only ? multimax_verify_readout(raw_logits, model.multimax)
                                           : multimax_apply(raw_logits, model.multimax);
    for (const auto& lane : lanes) lane.session->position_ += static_cast<int>(lane.tokens.size());
    return logits;
}

Array run_prefill_cohort(const Ernie55Model& model, std::span<const PrefillLane> lanes,
                         precision::Plan plan, bool full_logits, bool exact_prefill,
                         bool draft_exact_lanes) {
    if (plan != precision::exact || lanes.empty() || lanes.size() > 4) {
        throw std::invalid_argument("invalid ERNIE 5.5 precision plan or cohort width");
    }
    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        if (!lane.session || &lane.session->model != &model || lane.tokens.empty() ||
            lane.tokens.size() > static_cast<size_t>(model.config.max_position_embeddings - lane.session->position()) ||
            std::any_of(lanes.begin(), lanes.begin() + i,
                        [&](const auto& other) { return other.session == lane.session; }) ||
            std::any_of(lane.tokens.begin(), lane.tokens.end(),
                        [&](int token) { return token < 0 || token >= model.config.vocab_size; })) {
            throw std::invalid_argument("invalid ERNIE 5.5 prefill lane");
        }
    }
    std::optional<mx::config::ScopedUpdate> tf32;
    if (exact_prefill) {
        tf32.emplace(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    }
    const size_t top_k = static_cast<size_t>(std::max(1, model.config.num_experts_per_tok));
    const size_t max_route_rows = 65535u / top_k;
    const size_t chunk_rows =
        std::min<size_t>(4096u, std::max<size_t>(lanes.size(), max_route_rows));
    const size_t per_lane = std::min<size_t>(1024u, std::max<size_t>(1u, chunk_rows / lanes.size()));
    const bool prune_readout = !full_logits && ernie55_prune_prefill_readout_enabled();
    const bool inc_roots = ernie55_incremental_roots_enabled();
    std::vector<Ernie55Mark> marks;
    marks.reserve(lanes.size());
    for (const auto& lane : lanes) marks.push_back(lane.session->capture_mark());
    std::vector<std::vector<Array>> outputs(lanes.size());
    try {
        for (const auto& lane : lanes) lane.session->capture.reset();
        for (size_t offset = 0;; offset += per_lane) {
            std::vector<PrefillLane> chunk;
            std::vector<size_t> active;
            std::vector<size_t> remaining_after;
            std::vector<int> chunk_start_pos;
            bool more = false;
            for (size_t i = 0; i < lanes.size(); ++i) {
                const auto& lane = lanes[i];
                if (offset >= lane.tokens.size()) continue;
                const size_t count = std::min(per_lane, lane.tokens.size() - offset);
                const size_t rem = lane.tokens.size() - (offset + count);
                more |= rem > 0;
                chunk.push_back({lane.session, lane.tokens.subspan(offset, count), lane.want_readout});
                active.push_back(i);
                remaining_after.push_back(rem);
                chunk_start_pos.push_back(lane.session->position());
            }
            size_t tail_stage_start = 0;
            const auto logits = run_chunk(model, chunk, full_logits, exact_prefill, draft_exact_lanes,
                                          false, nullptr, remaining_after, prune_readout, false,
                                          &tail_stage_start);
            int start = 0;
            std::vector<Array> roots;
            for (size_t i = 0; i < chunk.size(); ++i) {
                const int count = full_logits ? static_cast<int>(chunk[i].tokens.size()) : 1;
                const auto lane_index = active[i];
                const bool emit = full_logits ||
                                  (lanes[lane_index].want_readout &&
                                   offset + chunk[i].tokens.size() == lanes[lane_index].tokens.size());
                if (emit) {
                    auto scores = (start == 0 && logits.shape(0) == count)
                        ? logits
                        : mx::slice(logits, {start, 0}, {start + count, model.config.vocab_size});
                    outputs[lane_index].push_back(scores);
                    roots.push_back(scores);
                }
                if (!prune_readout || emit) {
                    start += count;
                }
                collect_session_tail_roots(*chunk[i].session, chunk_start_pos[i], tail_stage_start,
                                           roots, inc_roots);
            }
            if (!more) {
                vf::async_eval(roots);
                break;
            }
            mx::eval(roots);
        }
    } catch (...) {
        for (size_t i = 0; i < lanes.size(); ++i) {
            lanes[i].session->restore_mark(marks[i]);
        }
        throw;
    }
    const bool any_output = std::any_of(
        outputs.begin(), outputs.end(), [](const auto& lane) { return !lane.empty(); });
    if (!any_output) {
        return mx::zeros({0, model.config.vocab_size}, mx::float32);
    }
    std::vector<Array> result;
    result.reserve(outputs.size());
    std::optional<Array> zero_row;
    for (const auto& lane : outputs) {
        if (lane.empty()) {
            if (!zero_row) {
                zero_row = mx::zeros({1, model.config.vocab_size}, mx::float32);
            }
            result.push_back(*zero_row);
        } else {
            result.push_back(join(lane));
        }
    }
    return join(result);
}

}  // namespace

Array forward_prefill_cohort(const Ernie55Model& model, std::span<const PrefillLane> lanes,
                             precision::Plan plan, bool full_logits, bool exact_prefill) {
    return run_prefill_cohort(model, lanes, plan, full_logits, exact_prefill, exact_prefill);
}

Array forward_prefill(const Ernie55Model& model, Ernie55Session& session,
                      std::span<const int32_t> tokens, precision::Plan plan, bool full_logits,
                      bool exact_prefill, bool want_readout) {
    const PrefillLane lane{&session, tokens, want_readout};
    return forward_prefill_cohort(model, {&lane, 1}, plan, full_logits, exact_prefill);
}

Array forward_decode_batch(const Ernie55Model& model, std::span<Ernie55Session* const> sessions,
                           std::span<const int32_t> tokens, precision::Plan plan,
                           bool draft_exact_lanes) {
    if (sessions.size() != tokens.size()) throw std::invalid_argument("invalid ERNIE 5.5 decode width");
    std::vector<PrefillLane> lanes;
    for (size_t i = 0; i < sessions.size(); ++i) lanes.push_back({sessions[i], tokens.subspan(i, 1)});
    return run_prefill_cohort(model, lanes, plan, false, true, draft_exact_lanes);
}

std::vector<DsparkVerifyResult> forward_dspark_verify(const Ernie55Model& model,
                                                      std::span<const VerifyLane> lanes,
                                                      precision::Plan plan, bool draft_exact_lanes) {
    if (plan != precision::exact || !model.dspark || lanes.empty() || lanes.size() > 4) {
        throw std::invalid_argument("invalid ERNIE 5.5 DSpark verify request");
    }
    std::vector<PrefillLane> chunk;
    std::vector<int> verify_start_pos;
    verify_start_pos.reserve(lanes.size());
    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& [session, tokens, stop_ids] = lanes[i];
        if (!session || &session->model != &model || !session->dspark_ready() || tokens.empty() ||
            tokens.size() > static_cast<size_t>(model.config.dspark_block_size + 1) ||
            tokens.size() >
                static_cast<size_t>(model.config.max_position_embeddings - session->position()) ||
            std::any_of(chunk.begin(), chunk.end(),
                        [&](const auto& other) { return other.session == lanes[i].session; }) ||
            std::any_of(tokens.begin(), tokens.end(),
                        [&](int token) { return token < 0 || token >= model.config.vocab_size; })) {
            throw std::invalid_argument("invalid ERNIE 5.5 DSpark verify lane");
        }
        chunk.push_back({session, tokens});
        verify_start_pos.push_back(session->position());
    }
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    const bool inc_roots = ernie55_incremental_roots_enabled();
    Array captures(0.0f);
    size_t tail_stage_start = 0;
    const auto readout = run_chunk(model, chunk, true, true, draft_exact_lanes, true, &captures,
                                  {}, false, true, &tail_stage_start);
    mx::eval(readout);
    const auto* pairs = readout.data<uint32_t>();
    std::vector<uint32_t> targets(static_cast<size_t>(readout.shape(0)));
    for (size_t i = 0; i < targets.size(); ++i) {
        if (!pairs[2 * i]) throw std::runtime_error("non-finite ERNIE 5.5 verify logits");
        targets[i] = pairs[2 * i + 1];
    }
    std::vector<DsparkVerifyResult> results;
    std::vector<DsparkCommitLane> commit_lanes;
    commit_lanes.reserve(lanes.size());
    std::vector<Array> roots;
    int start = 0;
    for (const auto& [session, tokens, stop_ids] : lanes) {
        const int rows = static_cast<int>(tokens.size());
        const int base_pos = session->position() - rows;
        auto res = verify_dspark_greedy_ids({tokens.begin() + 1, tokens.end()},
                                            {targets.begin() + start, targets.begin() + start + rows}, base_pos);
        const auto stop = std::find_first_of(res.emitted_tokens.begin(), res.emitted_tokens.end(),
                                             stop_ids.begin(), stop_ids.end());
        if (stop != res.emitted_tokens.end()) {
            res.accepted_drafts = static_cast<int>(stop - res.emitted_tokens.begin());
            res.kept_verify_rows = res.accepted_drafts + 1;
            res.emitted_tokens.resize(static_cast<size_t>(res.kept_verify_rows));
            res.new_committed_len = base_pos + res.kept_verify_rows;
            res.next_anchor = res.emitted_tokens.back();
        }
        session->truncate(res.new_committed_len);
        if (res.kept_verify_rows > 0) {
            commit_lanes.push_back({
                &*session->dspark_state,
                mx::slice(captures, {start, 0}, {start + res.kept_verify_rows, captures.shape(1)}),
                base_pos
            });
        }
        results.push_back(std::move(res));
        start += rows;
    }
    if (!commit_lanes.empty()) {
        commit_context_cohort(model.config, *model.dspark, commit_lanes, draft_exact_lanes);
    }
    for (size_t i = 0; i < lanes.size(); ++i) {
        collect_session_tail_roots(*lanes[i].session, verify_start_pos[i], tail_stage_start,
                                   roots, inc_roots);
    }
    vf::async_eval(roots);
    return results;
}

}  // namespace vf::ernie55
