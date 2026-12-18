#pragma once

#include "deepseek41.hpp"

#include <cstring>

namespace vf::test {

inline Array synth_array(const mx::Shape& shape, mx::Dtype dtype, uint32_t seed, float scale) {
    size_t n = 1;
    for (auto d : shape) n *= static_cast<size_t>(d);
    std::vector<float> vals(n);
    uint32_t x = seed;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        float u = static_cast<float>(static_cast<int32_t>(x)) * (1.0f / 2147483648.0f);
        vals[i] = u * scale;
    }
    auto buf = mx::allocator::malloc(n * sizeof(float));
    std::memcpy(buf.buffer().raw_ptr(), vals.data(), n * sizeof(float));
    Array f32(std::move(buf), shape, mx::float32);
    return dtype == mx::float32 ? f32 : mx::astype(f32, dtype);
}

// Build a deterministic synthetic 4-layer mini DeepSeek-V4.1 model (CED 2+2 topology).
inline dsv41::Model build_mini_model(const dsv41::Config& cfg, uint32_t seed = 42u) {
    Weights w;
    uint32_t s = seed;
    auto add = [&](const std::string& name, const mx::Shape& shape, mx::Dtype dt, float scale = 0.08f) {
        insert_tensor(w, name, synth_array(shape, dt, s += 137u, scale));
    };
    auto add_ones = [&](const std::string& name, const mx::Shape& shape, mx::Dtype dt) {
        insert_tensor(w, name, mx::ones(shape, dt));
    };

    const std::string pfx = "language_model";
    add(pfx + ".embed.weight", {cfg.vocab_size, cfg.hidden_size}, mx::bfloat16, 0.15f);
    add_ones(pfx + ".norm.weight", {cfg.hidden_size}, mx::float32);
    add(pfx + ".head.weight", {cfg.vocab_size, cfg.hidden_size}, mx::float32, 0.12f);

    const int mix_hc = (2 + cfg.hc_mult) * cfg.hc_mult;
    const int hc_dim = cfg.hc_mult * cfg.hidden_size;
    const int heads_per_group = cfg.num_heads / cfg.o_groups;

    for (int l = 0; l < cfg.num_layers; ++l) {
        const std::string lp = pfx + ".layers." + std::to_string(l);
        add_ones(lp + ".attn_norm.weight", {cfg.hidden_size}, mx::float32);
        add_ones(lp + ".ffn_norm.weight", {cfg.hidden_size}, mx::float32);

        add(lp + ".hc_attn_fn", {mix_hc, hc_dim}, mx::float32, 0.05f);
        add(lp + ".hc_ffn_fn", {mix_hc, hc_dim}, mx::float32, 0.05f);
        add(lp + ".hc_attn_base", {mix_hc}, mx::float32, 0.1f);
        add(lp + ".hc_ffn_base", {mix_hc}, mx::float32, 0.1f);
        add(lp + ".hc_attn_scale", {3}, mx::float32, 0.25f);
        add(lp + ".hc_ffn_scale", {3}, mx::float32, 0.25f);

        // Attention weights
        const std::string ap = lp + ".attn";
        add(ap + ".attn_sink", {cfg.num_heads}, mx::float32, 0.5f);
        add(ap + ".wq_a.weight", {cfg.q_lora_rank, cfg.hidden_size}, mx::bfloat16);
        add_ones(ap + ".q_norm.weight", {cfg.q_lora_rank}, mx::float32);
        add(ap + ".wq_b.weight", {cfg.num_heads * cfg.head_dim, cfg.q_lora_rank}, mx::bfloat16);
        add(ap + ".wkv.weight", {cfg.head_dim, cfg.hidden_size}, mx::bfloat16);
        add_ones(ap + ".kv_norm.weight", {cfg.head_dim}, mx::float32);
        add(ap + ".wo_a.weight", {cfg.o_groups * cfg.o_lora_rank, heads_per_group * cfg.head_dim}, mx::bfloat16);
        add(ap + ".wo_b.weight", {cfg.hidden_size, cfg.o_groups * cfg.o_lora_rank}, mx::bfloat16);

        const int ratio = cfg.compress_ratio(l);
        if (ratio > 0 && cfg.is_kv_source(l)) {
            const std::string cp = ap + ".compressor";
            add_ones(cp + ".norm.weight", {cfg.head_dim}, mx::float32);
            if (ratio == 1) {
                add(cp + ".wkv.weight", {cfg.head_dim, cfg.hidden_size}, mx::bfloat16);
            } else {
                add(cp + ".wkv.weight", {cfg.head_dim, cfg.hidden_size}, mx::float32);
                add(cp + ".wgate.weight", {cfg.head_dim, cfg.hidden_size}, mx::float32);
            }
            const std::string ip = ap + ".indexer";
            add(ip + ".wk.weight", {cfg.index_head_dim, cfg.head_dim}, mx::bfloat16);
            add_ones(ip + ".k_norm.weight", {cfg.index_head_dim}, mx::float32);
        }
        if (ratio > 0 && cfg.is_index_source(l)) {
            const std::string ip = ap + ".indexer";
            add(ip + ".wq_b.weight", {cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank}, mx::bfloat16);
            add(ip + ".weights_proj.weight", {cfg.index_n_heads, cfg.hidden_size}, mx::bfloat16);
        }

        // Engram layer weights
        if (cfg.has_engram(l)) {
            const std::string ep = lp + ".engram";
            add(ep + ".wkv.weight",
                {(cfg.hc_mult + 1) * cfg.hidden_size, cfg.engram_n_cols * cfg.engram_head_dim},
                mx::bfloat16, 0.08f);
            add(ep + ".q_weight", {cfg.hc_mult, cfg.hidden_size}, mx::float32, 0.8f);
            add(ep + ".k_weight", {cfg.hc_mult, cfg.hidden_size}, mx::float32, 0.8f);
        }

        // MoE weights (3D stacked experts.{w1,w3,w2} + shared_experts + gate)
        const std::string fp = lp + ".ffn";
        add(fp + ".gate.weight", {cfg.moe_experts, cfg.hidden_size}, mx::float32, 0.1f);
        add(fp + ".gate.bias", {cfg.moe_experts}, mx::float32, 0.05f);
        add(fp + ".gate.bias_vl", {cfg.moe_experts}, mx::float32, 0.05f);

        const std::string ep = fp + ".experts";
        add(ep + ".w1.weight", {cfg.moe_experts, cfg.moe_inter_dim, cfg.hidden_size}, mx::bfloat16, 0.06f);
        add(ep + ".w3.weight", {cfg.moe_experts, cfg.moe_inter_dim, cfg.hidden_size}, mx::bfloat16, 0.06f);
        add(ep + ".w2.weight", {cfg.moe_experts, cfg.hidden_size, cfg.moe_inter_dim}, mx::bfloat16, 0.06f);

        const std::string shp = fp + ".shared_experts";
        add(shp + ".w1.weight", {cfg.moe_inter_dim, cfg.hidden_size}, mx::bfloat16, 0.06f);
        add(shp + ".w3.weight", {cfg.moe_inter_dim, cfg.hidden_size}, mx::bfloat16, 0.06f);
        add(shp + ".w2.weight", {cfg.hidden_size, cfg.moe_inter_dim}, mx::bfloat16, 0.06f);
    }

    return dsv41::Model(cfg, std::move(w), pfx);
}

} // namespace vf::test
