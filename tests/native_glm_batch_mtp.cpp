#include "glm_batch_mtp.hpp"
#include "metal_pipeline_counter.hpp"
#include "mlx/config.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace mx = mlx::core;
using namespace vf;
namespace glm = glm53;

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

Array random_bf16(const mx::Shape& shape, uint64_t seed, float scale = 0.25f) {
    return mx::astype(
        mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed)),
        mx::bfloat16);
}

Array random_fp32(const mx::Shape& shape, uint64_t seed, float scale = 0.25f) {
    return mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed));
}

std::tuple<Array, Array, Array> make_q4_tensors(
    std::mt19937& rng, const mx::Shape& weight_shape, int groups_per_row, int bits = 4) {
    const int64_t total_words = std::accumulate(
        weight_shape.begin(), weight_shape.end(), int64_t{1}, std::multiplies<int64_t>{});
    mx::Shape scale_shape = weight_shape;
    scale_shape.back() = groups_per_row;
    const int64_t total_groups = std::accumulate(
        scale_shape.begin(), scale_shape.end(), int64_t{1}, std::multiplies<int64_t>{});

    std::vector<uint32_t> packed(static_cast<size_t>(total_words));
    for (auto& word : packed) {
        word = rng();
    }
    const float denom = bits == 4 ? 16384.0f : 65536.0f;
    const float bias_mul = bits == 4 ? -7.5f : -127.5f;
    std::vector<float> scales(static_cast<size_t>(total_groups));
    std::vector<float> biases(static_cast<size_t>(total_groups));
    for (size_t i = 0; i < scales.size(); ++i) {
        const float s = static_cast<float>(16 + (rng() % 97)) / denom;
        scales[i] = s;
        biases[i] = bias_mul * s;
    }
    auto out_w = Array(packed.data(), weight_shape, mx::uint32);
    auto out_s = mx::astype(Array(scales.data(), scale_shape), mx::bfloat16);
    auto out_b = mx::astype(Array(biases.data(), scale_shape), mx::bfloat16);
    mx::eval(out_w, out_s, out_b);
    return {std::move(out_w), std::move(out_s), std::move(out_b)};
}

void add_q_proj(Weights& w, std::mt19937& rng, const std::string& name, int out_dim, int in_dim,
                int bits = 4, int group_size = 64) {
    const int words = in_dim * bits / 32;
    const int groups = in_dim / group_size;
    auto [weight, scales, biases] = make_q4_tensors(rng, {out_dim, words}, groups, bits);
    w.tensors.emplace(name + ".weight", std::move(weight));
    w.tensors.emplace(name + ".scales", std::move(scales));
    w.tensors.emplace(name + ".biases", std::move(biases));
    if (bits != w.defaults.bits || group_size != w.defaults.group_size) {
        w.overrides.emplace(name, Quant{group_size, bits});
    }
}

void clone_proj(Weights& w, const std::string& dst, const std::string& src) {
    w.tensors.emplace(dst + ".weight", w.get(src + ".weight"));
    w.tensors.emplace(dst + ".scales", w.get(src + ".scales"));
    w.tensors.emplace(dst + ".biases", w.get(src + ".biases"));
    if (auto it = w.overrides.find(src); it != w.overrides.end()) {
        w.overrides.emplace(dst, it->second);
    }
}

void add_switch_mlp(Weights& w, std::mt19937& rng, const std::string& prefix) {
    auto add_exp = [&](const char* proj, int out_dim, int in_dim) {
        const std::string key = prefix + ".switch_mlp." + proj;
        auto [weight, scales, biases] = make_q4_tensors(
            rng, {glm::routed, out_dim, in_dim * 4 / 32}, in_dim / 64, 4);
        w.tensors.emplace(key + ".weight", std::move(weight));
        w.tensors.emplace(key + ".scales", std::move(scales));
        w.tensors.emplace(key + ".biases", std::move(biases));
    };
    add_exp("gate_proj", glm_decode_moe::intermediate, glm::hidden);
    add_exp("up_proj", glm_decode_moe::intermediate, glm::hidden);
    add_exp("down_proj", glm::hidden, glm_decode_moe::intermediate);
}

void clone_switch_mlp(Weights& w, const std::string& dst, const std::string& src) {
    for (const char* proj : {"gate_proj", "up_proj", "down_proj"}) {
        clone_proj(w, dst + ".switch_mlp." + proj, src + ".switch_mlp." + proj);
    }
}

void add_kda_weights(Weights& w, std::mt19937& rng, const std::string& lp, uint64_t seed,
                     int gate_bits = 8) {
    const std::string ap = lp + ".self_attn.";
    add_q_proj(w, rng, ap + "q_proj", glm::heads * glm::kda_dim, glm::hidden, 4);
    add_q_proj(w, rng, ap + "k_proj", glm::heads * glm::kda_dim, glm::hidden, 4);
    add_q_proj(w, rng, ap + "v_proj", glm::heads * glm::kda_dim, glm::hidden, 4);
    add_q_proj(w, rng, ap + "f_a_proj", glm::kda_dim, glm::hidden, 8);
    add_q_proj(w, rng, ap + "g_a_proj", glm::kda_dim, glm::hidden, 8);
    add_q_proj(w, rng, ap + "b_proj", glm::heads, glm::hidden, 8);
    add_q_proj(w, rng, ap + "f_b_proj", glm::heads * glm::kda_dim, glm::kda_dim, gate_bits);
    add_q_proj(w, rng, ap + "g_b_proj", glm::heads * glm::kda_dim, glm::kda_dim, gate_bits);
    add_q_proj(w, rng, ap + "o_proj", glm::hidden, glm::heads * glm::kda_dim, 4);
    w.tensors.emplace(ap + "q_conv1d.weight",
                      random_bf16({glm::heads * glm::kda_dim, 1, 4}, seed, 0.05f));
    w.tensors.emplace(ap + "k_conv1d.weight",
                      random_bf16({glm::heads * glm::kda_dim, 1, 4}, seed + 1, 0.05f));
    w.tensors.emplace(ap + "v_conv1d.weight",
                      random_bf16({glm::heads * glm::kda_dim, 1, 4}, seed + 2, 0.05f));
    w.tensors.emplace(ap + "A_log", random_fp32({glm::heads}, seed + 3, 0.2f));
    w.tensors.emplace(ap + "dt_bias", random_fp32({glm::heads * glm::kda_dim}, seed + 4, 0.1f));
    w.tensors.emplace(ap + "o_norm.weight", mx::ones({glm::kda_dim}, mx::bfloat16));
}

void add_mla_weights(Weights& w, std::mt19937& rng, const std::string& lp, uint64_t seed) {
    const std::string ap = lp + ".self_attn.";
    const std::string ix = ap + "indexer";
    add_q_proj(w, rng, ap + "q_a_proj", 1536, glm::hidden, 4);
    w.tensors.emplace(ap + "q_a_layernorm.weight", mx::ones({1536}, mx::bfloat16));
    add_q_proj(w, rng, ap + "q_b_proj", glm::heads * glm::q_dim, 1536, 4);
    add_q_proj(w, rng, ap + "kv_a_proj_with_mqa", glm::rank, glm::hidden, 4);
    w.tensors.emplace(ap + "kv_a_layernorm.weight", mx::ones({glm::rank}, mx::bfloat16));
    add_q_proj(w, rng, ap + "kv_b_proj", glm::heads * 2 * glm::q_dim, glm::rank, 4);
    add_q_proj(w, rng, ap + "o_proj", glm::hidden, glm::heads * glm::q_dim, 4);
    add_q_proj(w, rng, ix + ".wk", glm::index_dim, glm::hidden, 8);
    add_q_proj(w, rng, ix + ".weights_proj", glm::index_heads, glm::hidden, 8);
    add_q_proj(w, rng, ix + ".wq_b", glm::index_heads * glm::index_dim, 1536, 4);
    w.tensors.emplace(ix + ".k_norm.weight", mx::ones({glm::index_dim}, mx::bfloat16));
    w.tensors.emplace(ix + ".k_norm.bias", mx::zeros({glm::index_dim}, mx::bfloat16));
    w.tensors.emplace(ix + ".index_kpool_compress_gate",
                      random_bf16({glm::index_dim, glm::hidden}, seed, 0.04f));
    w.tensors.emplace(ix + ".index_kpool_compress_ape",
                      random_bf16({glm::pool_width, glm::index_dim}, seed + 1, 0.05f));
}

struct SyntheticModel {
    Weights weights;
    glm::Parameters trunk;
    glm_mtp::Parameters nextn;
    std::optional<Array> embed_table;
};

SyntheticModel build_synthetic_model() {
    SyntheticModel model;
    auto& w = model.weights;
    w.defaults = {64, 4};
    std::mt19937 rng(20261205u);

    model.embed_table = random_bf16({glm::vocabulary, glm::hidden}, 1001, 0.08f);
    mx::eval(*model.embed_table);

    w.tensors.emplace(std::string(glm::trunk) + "norm.weight",
                      mx::ones({glm::hidden}, mx::bfloat16));
    add_q_proj(w, rng, "lm_head", glm::vocabulary, glm::hidden, 4, 64);

    // Template tensors for each layer family (shared across layers to keep memory compact).
    const std::string p0 = glm::layer_name(0);
    const std::string p1 = glm::layer_name(1);
    const std::string p3 = glm::layer_name(3);

    // Shared HC weights
    auto add_hc = [&](const std::string& hc_prefix, uint64_t seed) {
        w.tensors.emplace(hc_prefix + "fn",
                          random_bf16({glm_hc_decode::mixes, glm_hc_decode::width}, seed, 0.02f));
        w.tensors.emplace(hc_prefix + "scale", random_fp32({3}, seed + 1, 0.1f));
        w.tensors.emplace(hc_prefix + "base",
                          random_fp32({glm_hc_decode::mixes}, seed + 2, 0.1f));
    };

    // Layer 0 (KDA + dense MLP) and Layer 1 (KDA + MoE), Layer 3 (MLA + MoE)
    auto add_dense_mlp = [&](const std::string& mp) {
        add_q_proj(w, rng, mp + ".gate_proj", glm_decode_moe::intermediate, glm::hidden, 4);
        add_q_proj(w, rng, mp + ".up_proj", glm_decode_moe::intermediate, glm::hidden, 4);
        add_q_proj(w, rng, mp + ".down_proj", glm::hidden, glm_decode_moe::intermediate, 4);
    };

    auto add_moe_weights = [&](const std::string& mp, uint64_t seed, bool create_switch) {
        w.tensors.emplace(mp + ".gate.weight",
                          random_bf16({glm::routed, glm::hidden}, seed, 0.04f));
        w.tensors.emplace(mp + ".gate.e_score_correction_bias",
                          random_bf16({glm::routed}, seed + 1, 0.02f));
        add_q_proj(w, rng, mp + ".shared_experts.gate_proj",
                   glm_decode_moe::intermediate, glm::hidden, 8);
        add_q_proj(w, rng, mp + ".shared_experts.up_proj",
                   glm_decode_moe::intermediate, glm::hidden, 8);
        add_q_proj(w, rng, mp + ".shared_experts.down_proj",
                   glm::hidden, glm_decode_moe::intermediate, 8);
        if (create_switch) {
            add_switch_mlp(w, rng, mp);
        } else {
            clone_switch_mlp(w, mp, p3 + ".mlp");
        }
    };

    // Build layer 0 (dense KDA), layer 3 (MLA + MoE), and layer 45 (NextN).
    add_hc(p0 + ".hc_attn_", 2000);
    add_hc(p0 + ".hc_ffn_", 2010);
    w.tensors.emplace(p0 + ".input_layernorm.weight", mx::ones({glm::hidden}, mx::bfloat16));
    w.tensors.emplace(p0 + ".post_attention_layernorm.weight", mx::ones({glm::hidden}, mx::bfloat16));
    add_kda_weights(w, rng, p0, 2100);
    add_dense_mlp(p0 + ".mlp");

    add_hc(p3 + ".hc_attn_", 3000);
    add_hc(p3 + ".hc_ffn_", 3010);
    w.tensors.emplace(p3 + ".input_layernorm.weight", mx::ones({glm::hidden}, mx::bfloat16));
    w.tensors.emplace(p3 + ".post_attention_layernorm.weight", mx::ones({glm::hidden}, mx::bfloat16));
    add_mla_weights(w, rng, p3, 3100);
    add_moe_weights(p3 + ".mlp", 3200, true);

    for (int i = 0; i < glm::layers; ++i) {
        const auto lp = glm::layer_name(i);
        if (i != 0 && i != 3) {
            w.tensors.emplace(lp + ".input_layernorm.weight",
                              w.get(p0 + ".input_layernorm.weight"));
            w.tensors.emplace(lp + ".post_attention_layernorm.weight",
                              w.get(p0 + ".post_attention_layernorm.weight"));
            for (const auto* sfx : {"fn", "scale", "base"}) {
                w.tensors.emplace(lp + ".hc_attn_" + sfx, w.get(p0 + ".hc_attn_" + sfx));
                w.tensors.emplace(lp + ".hc_ffn_" + sfx, w.get(p0 + ".hc_ffn_" + sfx));
            }
            if (glm::sparse(i)) {
                const auto src_ap = p3 + ".self_attn.";
                const auto dst_ap = lp + ".self_attn.";
                for (const auto* proj : {"q_a_proj", "q_b_proj", "kv_a_proj_with_mqa",
                                         "kv_b_proj", "o_proj", "indexer.wk",
                                         "indexer.weights_proj", "indexer.wq_b"}) {
                    clone_proj(w, dst_ap + proj, src_ap + proj);
                }
                for (const auto* ten : {"q_a_layernorm.weight", "kv_a_layernorm.weight",
                                        "indexer.k_norm.weight", "indexer.k_norm.bias",
                                        "indexer.index_kpool_compress_gate",
                                        "indexer.index_kpool_compress_ape"}) {
                    w.tensors.emplace(dst_ap + ten, w.get(src_ap + ten));
                }
            } else {
                const auto src_ap = p0 + ".self_attn.";
                const auto dst_ap = lp + ".self_attn.";
                for (const auto* proj : {"q_proj", "k_proj", "v_proj", "f_a_proj", "g_a_proj",
                                         "b_proj", "f_b_proj", "g_b_proj", "o_proj"}) {
                    clone_proj(w, dst_ap + proj, src_ap + proj);
                }
                for (const auto* ten : {"q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight",
                                        "A_log", "dt_bias", "o_norm.weight"}) {
                    w.tensors.emplace(dst_ap + ten, w.get(src_ap + ten));
                }
            }
            if (i < 3) {
                for (const auto* proj : {"gate_proj", "up_proj", "down_proj"}) {
                    clone_proj(w, lp + ".mlp." + proj, p0 + ".mlp." + proj);
                }
            } else {
                const auto src_mp = p3 + ".mlp.";
                const auto dst_mp = lp + ".mlp.";
                w.tensors.emplace(dst_mp + "gate.weight", w.get(src_mp + "gate.weight"));
                w.tensors.emplace(dst_mp + "gate.e_score_correction_bias",
                                  w.get(src_mp + "gate.e_score_correction_bias"));
                for (const auto* proj : {"shared_experts.gate_proj", "shared_experts.up_proj",
                                         "shared_experts.down_proj", "switch_mlp.gate_proj",
                                         "switch_mlp.up_proj", "switch_mlp.down_proj"}) {
                    clone_proj(w, dst_mp + proj, src_mp + proj);
                }
            }
        }
        if (i >= 3) {
            model.trunk.experts_ready[i] = true;
        }
    }
    (void)p1;

    // Layer 45 NextN head (reuses MLA and MoE template tensors to stay compact)
    const std::string p45 = glm::layer_name(glm::layers);
    w.tensors.emplace(p45 + ".enorm.weight", mx::ones({glm::hidden}, mx::bfloat16));
    w.tensors.emplace(p45 + ".hnorm.weight", mx::ones({glm::hidden}, mx::bfloat16));
    add_q_proj(w, rng, p45 + ".eh_proj", glm::hidden, 2 * glm::hidden, 4);
    w.tensors.emplace(p45 + ".input_layernorm.weight", mx::ones({glm::hidden}, mx::bfloat16));
    w.tensors.emplace(p45 + ".post_attention_layernorm.weight", mx::ones({glm::hidden}, mx::bfloat16));
    w.tensors.emplace(p45 + ".shared_head.norm.weight", mx::ones({glm::hidden}, mx::bfloat16));
    {
        const auto src_ap = p3 + ".self_attn.";
        const auto dst_ap = p45 + ".self_attn.";
        for (const auto* proj : {"q_a_proj", "q_b_proj", "kv_a_proj_with_mqa",
                                 "kv_b_proj", "o_proj", "indexer.wk",
                                 "indexer.weights_proj", "indexer.wq_b"}) {
            clone_proj(w, dst_ap + proj, src_ap + proj);
        }
        for (const auto* ten : {"q_a_layernorm.weight", "kv_a_layernorm.weight",
                                "indexer.k_norm.weight", "indexer.k_norm.bias",
                                "indexer.index_kpool_compress_gate",
                                "indexer.index_kpool_compress_ape"}) {
            w.tensors.emplace(dst_ap + ten, w.get(src_ap + ten));
        }
        const auto src_mp = p3 + ".mlp.";
        const auto dst_mp = p45 + ".mlp.";
        w.tensors.emplace(dst_mp + "gate.weight", w.get(src_mp + "gate.weight"));
        w.tensors.emplace(dst_mp + "gate.e_score_correction_bias",
                          w.get(src_mp + "gate.e_score_correction_bias"));
        for (const auto* proj : {"shared_experts.gate_proj", "shared_experts.up_proj",
                                 "shared_experts.down_proj", "switch_mlp.gate_proj",
                                 "switch_mlp.up_proj", "switch_mlp.down_proj"}) {
            clone_proj(w, dst_mp + proj, src_mp + proj);
        }
    }

    // Prepare NextN weights and prewarm both pair and batch shapes.
    glm_mtp::prepare(model.weights, model.nextn);
    return model;
}

glm::Cache seed_layer_cache(int layer, int pos, int context, uint64_t seed_base, bool force_mla = false) {
    glm::Cache cache(context);
    const auto seed = seed_base + static_cast<uint64_t>(layer) * 17;
    if (force_mla || glm::sparse(layer)) {
        cache.latent.append(random_bf16({pos, glm::rank}, seed, 0.2f));
        const int pools = pos / glm::pool_width;
        if (pools > 0) {
            cache.pools.append(random_bf16({pools, glm::index_dim}, seed + 1, 0.2f));
        }
        if (const int tail = pos % glm::pool_width) {
            cache.keys_tail = random_bf16({tail, glm::index_dim}, seed + 2, 0.2f);
            cache.gate_tail = random_bf16({tail, glm::index_dim}, seed + 3, 0.2f);
        }
    } else {
        cache.conv = random_bf16({3, 3 * glm::heads * glm::kda_dim}, seed + 4, 0.2f);
        cache.recurrent = random_fp32({glm::heads, glm::kda_dim, glm::kda_dim}, seed + 5, 0.05f);
    }
    std::vector<Array> roots;
    glm::retain_cache(cache, roots, nullptr);
    mx::eval(std::move(roots));
    return cache;
}

struct LaneBundle {
    std::vector<glm::Cache> trunk;
    glm_mtp::State state;

    LaneBundle(int pos, int context, uint64_t seed_base, uint32_t tok0)
        : state(context) {
        trunk.reserve(glm::layers);
        for (int i = 0; i < glm::layers; ++i) {
            trunk.push_back(seed_layer_cache(i, pos, context, seed_base));
        }
        state.cache = seed_layer_cache(glm::layers, pos, context, seed_base + 900, true);
        state.pending = random_bf16({1, glm::hidden}, seed_base + 999, 0.2f);
        state.drafted_input = tok0;
        mx::eval(*state.pending);
    }
};

void compare_bits(const Array& a, const Array& b, const std::string& label) {
    check(glm_g6::same_bits(a, b), "bit mismatch: " + label);
}

void compare_opt_bits(const std::optional<Array>& a, const std::optional<Array>& b,
                      const std::string& label) {
    check(a.has_value() == b.has_value(), "presence mismatch: " + label);
    if (a) {
        compare_bits(*a, *b, label);
    }
}

void compare_lane_state(std::span<const glm::Cache> a_trunk, const glm_mtp::State& a_state,
                        std::span<const glm::Cache> b_trunk, const glm_mtp::State& b_state,
                        const std::string& tag) {
    for (int i = 0; i < glm::layers; ++i) {
        const auto name = tag + " L" + std::to_string(i);
        compare_opt_bits(a_trunk[i].conv, b_trunk[i].conv, name + " conv");
        compare_opt_bits(a_trunk[i].recurrent, b_trunk[i].recurrent, name + " recurrent");
        compare_opt_bits(a_trunk[i].keys_tail, b_trunk[i].keys_tail, name + " keys_tail");
        compare_opt_bits(a_trunk[i].gate_tail, b_trunk[i].gate_tail, name + " gate_tail");
        if (glm::sparse(i)) {
            check(a_trunk[i].latent.size() == b_trunk[i].latent.size(), name + " latent len");
            check(a_trunk[i].pools.size() == b_trunk[i].pools.size(), name + " pools len");
            compare_bits(a_trunk[i].latent.active(), b_trunk[i].latent.active(), name + " latent");
            if (a_trunk[i].pools.size() > 0) {
                compare_bits(a_trunk[i].pools.active(), b_trunk[i].pools.active(), name + " pools");
            }
        }
    }
    compare_opt_bits(a_state.pending, b_state.pending, tag + " head pending");
    check(a_state.drafted_input == b_state.drafted_input, tag + " drafted_input");
    check(a_state.valid == b_state.valid, tag + " valid");
    check(a_state.cache.latent.size() == b_state.cache.latent.size(), tag + " head latent len");
    check(a_state.cache.pools.size() == b_state.cache.pools.size(), tag + " head pools len");
    compare_bits(a_state.cache.latent.active(), b_state.cache.latent.active(), tag + " head latent");
    if (a_state.cache.pools.size() > 0) {
        compare_bits(a_state.cache.pools.active(), b_state.cache.pools.active(), tag + " head pools");
    }
    compare_opt_bits(a_state.cache.keys_tail, b_state.cache.keys_tail, tag + " head keys_tail");
    compare_opt_bits(a_state.cache.gate_tail, b_state.cache.gate_tail, tag + " head gate_tail");
    check(a_state.stats.drafts == b_state.stats.drafts &&
          a_state.stats.verify_steps == b_state.stats.verify_steps &&
          a_state.stats.accepted == b_state.stats.accepted &&
          a_state.stats.committed == b_state.stats.committed &&
          a_state.stats.folded_rows == b_state.stats.folded_rows &&
          a_state.stats.draft_rows == b_state.stats.draft_rows,
          tag + " stats mismatch");
}

constexpr uint32_t schedule_flags =
    1 | 2 | 8 | 32 | 64 | glm_schedule::Decode::early_eval_flag;

// One KDA layer verified for two to four lanes against the singleton steps of each lane.
// Every round accepts some drafts and rejects others, and the rounds also cover a savepoint
// taken on a deferred state, a direct read, a singleton step and a plain batched step.
void test_kda_lane_pairs() {
    namespace kda = glm_kda_decode;
    const auto prefix = glm::layer_name(0) + ".self_attn.";
    for (const int gate_bits : {4, 6, 8}) {
        Weights w;
        w.defaults = {64, 4};
        std::mt19937 rng(20261208u + gate_bits);
        add_kda_weights(w, rng, glm::layer_name(0), 2100, gate_bits);
        glm::Parameters params;
        for (int width = 2; width <= 4; ++width) {
            std::vector<std::vector<glm::Cache>> batch(width), serial(width);
            for (int n = 0; n < width; ++n) {
                batch[n].push_back(seed_layer_cache(0, 1, 64, 100 + n));
                serial[n].push_back(seed_layer_cache(0, 1, 64, 100 + n));
            }
            for (int round = 0; round < 8; ++round) {
                const auto tag = "kda gates=Q" + std::to_string(gate_bits) + " width=" +
                    std::to_string(width) + " round=" + std::to_string(round);
                glm_schedule::Decode schedule(schedule_flags, 8);
                const auto x = random_bf16({2 * width, glm::hidden}, 7000 + 10 * round + width, 1.f);
                std::vector<glm_mtp::BatchVerifyLane> lanes;
                std::vector<transaction::GlmMark> before;
                for (int n = 0; n < width; ++n) {
                    lanes.push_back({batch[n], nullptr, 0, 0, 1, 64, {}});
                    before.push_back(transaction::capture(batch[n][0]));
                }
                std::vector<glm_mtp::TrunkMark> first(width);
                const auto launches = kda::counts.layers;
                const auto run = [&] {
                    auto out = glm_mtp::detail::batch_kda_pairs(
                        w, params, 0, prefix, x, lanes, first, schedule);
                    std::vector<Array> roots{out};
                    for (int n = 0; n < width; ++n) {
                        glm::retain_cache(batch[n][0], roots, nullptr);
                    }
                    mx::eval(std::move(roots));
                    mx::synchronize();
                    for (int n = 0; n < width; ++n) {
                        const auto* record = kda::deferred_record(*batch[n][0].recurrent);
                        check(record && record->is_available(), tag + " wrote the second state");
                    }
                    return out;
                };
                auto out = run();
                check(kda::counts.layers == launches + 1, tag + " needs one step launch");
                if (round == 3) {
                    // Undo the whole verification and repeat it from the restored states.
                    for (int n = 0; n < width; ++n) {
                        transaction::restore(batch[n][0], before[n]);
                    }
                    out = run();
                }
                for (int n = 0; n < width; ++n) {
                    const auto lane = tag + " lane=" + std::to_string(n);
                    auto& cache = serial[n][0];
                    const auto row = [&](int r) { return glm::row_slice(x, 2 * n + r, 2 * n + r + 1); };
                    const auto out0 = glm::kda(w, params, 0, row(0), cache, &schedule);
                    const auto after_first = transaction::capture(cache);
                    const auto out1 = glm::kda(w, params, 0, row(1), cache, &schedule);
                    compare_bits(glm::row_slice(out, 2 * n, 2 * n + 2),
                                 mx::concatenate({out0, out1}, 0), lane + " output");
                    if ((round + n) % 3 == 1) {
                        transaction::restore(batch[n][0], first[n][0]);
                        transaction::restore(cache, after_first);
                    }
                    if (round % 2 == 1) {
                        // A direct read, as a snapshot does. It leaves a plain state behind.
                        compare_opt_bits(batch[n][0].recurrent, cache.recurrent, lane + " state");
                        check(!kda::deferred_record(*batch[n][0].recurrent), lane + " still deferred");
                    }
                    compare_opt_bits(batch[n][0].conv, cache.conv, lane + " conv");
                }
                if (round == 4) {
                    // One lane drains through a singleton step while the others stay deferred.
                    const auto next = random_bf16({1, glm::hidden}, 7900 + width, 1.f);
                    compare_bits(glm::kda(w, params, 0, next, batch[0][0], &schedule),
                                 glm::kda(w, params, 0, next, serial[0][0], &schedule),
                                 tag + " singleton step");
                }
                if (round == 6) {
                    // Batched decode without verification reads the deferred states too.
                    const auto next = random_bf16({width, glm::hidden}, 7950 + width, 1.f);
                    std::vector<std::span<glm::Cache>> views(batch.begin(), batch.end());
                    const auto joined = glm::batch_kda(w, params, 0, next, views, schedule);
                    for (int n = 0; n < width; ++n) {
                        compare_bits(glm::row_slice(joined, n, n + 1),
                                     glm::kda(w, params, 0, glm::row_slice(next, n, n + 1),
                                              serial[n][0], &schedule),
                                     tag + " batched step");
                    }
                }
            }
            for (int n = 0; n < width; ++n) {
                compare_opt_bits(batch[n][0].recurrent, serial[n][0].recurrent, "kda final state");
            }
            std::printf("PASS kda_lane_pairs gates=Q%d width=%d rounds=8 (0 ULP)\n", gate_bits, width);
        }
    }
}

// One MLA layer verified for two to four lanes (four to eight rows) against the singleton
// decode of each lane, on dense, boundary, heterogeneous long sparse and mixed short+long positions.
void test_mla_lane_pairs() {
    constexpr int layer = 3;
    const auto prefix = glm::layer_name(layer) + ".self_attn.";
    Weights w;
    w.defaults = {64, 4};
    std::mt19937 rng(20261209u);
    add_mla_weights(w, rng, glm::layer_name(layer), 3100);
    glm::Parameters params;
    struct Case {
        std::vector<int> positions;
        bool expect_batch_sparse;
    };
    const std::vector<Case> cases{
        {{2050, 2051}, true},
        {{2049, 4096}, true},
        {{2049, 4096, 16385}, true},
        {{128, 2047, 2053}, false},
        {{2050, 2051, 2052, 2053}, true},
        {{2049, 4096, 16385, 32768}, true},
        {{512, 4096, 8192, 2048}, true},
        {{128, 2047, 2051, 2060}, true},
    };
    for (const auto& c : cases) {
        const auto& positions = c.positions;
        const int width = static_cast<int>(positions.size());
        const int context = *std::max_element(positions.begin(), positions.end()) + 64;
        const auto x = random_bf16({2 * width, glm::hidden}, 8000 + width + positions.back(), 1.f);
        std::vector<std::vector<glm::Cache>> batch(width), serial(width);
        std::vector<glm_mtp::BatchVerifyLane> lanes;
        for (int n = 0; n < width; ++n) {
            for (int i = 0; i <= layer; ++i) {
                batch[n].emplace_back(context);
                serial[n].emplace_back(context);
            }
            batch[n][layer] = seed_layer_cache(layer, positions[n], context, 8100 + n);
            serial[n][layer] = seed_layer_cache(layer, positions[n], context, 8100 + n);
            lanes.push_back({batch[n], nullptr, 0, 0, positions[n], context, {}});
        }
        glm_schedule::Decode schedule(schedule_flags, 8);
        std::vector<glm_mtp::TrunkMark> first(width);
        const auto shared = glm_proj::counts.multi[2 * width];
        const auto sel_batch_before = glm::fast_select_counts.batch_calls;
        const auto sdpa_batch_before = glm_mla_decode_sdpa::counts.batch_calls;
        const auto out = glm_mtp::detail::batch_mla_pairs(
            w, params, layer, prefix, x, lanes, first, schedule);
        // q_a | kv_a, wk | weights_proj, and q_b | wq_b.
        check(glm_proj::counts.multi[2 * width] == shared + 3,
              "batched MLA pairs must share their projections at " + std::to_string(2 * width) + " rows");
        check(glm::fast_select_counts.batch_calls == sel_batch_before + (c.expect_batch_sparse ? 1u : 0u) &&
                  glm_mla_decode_sdpa::counts.batch_calls ==
                      sdpa_batch_before + (c.expect_batch_sparse ? 1u : 0u),
              "batched MLA pairs sparse batch counter mismatch for width=" + std::to_string(width));
        std::vector<Array> roots{out};
        for (int n = 0; n < width; ++n) {
            glm::retain_cache(batch[n][layer], roots, nullptr);
        }
        mx::eval(std::move(roots));
        for (int n = 0; n < width; ++n) {
            const auto tag = "mla width=" + std::to_string(width) + " lane=" + std::to_string(n);
            auto& a = batch[n][layer];
            auto& b = serial[n][layer];
            for (int r = 2 * n; r < 2 * n + 2; ++r) {
                compare_bits(glm::row_slice(out, r, r + 1),
                             glm::mla(w, params, layer, glm::row_slice(x, r, r + 1), b,
                                      schedule.defer_sparse(), 1, true),
                             tag + " output row " + std::to_string(r));
            }
            compare_bits(a.latent.active(), b.latent.active(), tag + " latent");
            compare_bits(a.pools.active(), b.pools.active(), tag + " pools");
            compare_opt_bits(a.keys_tail, b.keys_tail, tag + " keys_tail");
            compare_opt_bits(a.gate_tail, b.gate_tail, tag + " gate_tail");
        }
        std::printf("PASS mla_lane_pairs rows=%d max_pos=%d batch_sparse=%d (0 ULP)\n",
                    2 * width, positions.back(), int(c.expect_batch_sparse));
    }
}

// batch_router_rows takes BF16 or FP32 gate weights and bias and matches the stock router per row.
void test_router_rows_dtypes() {
    const std::string name = "router";
    for (auto weight_dtype : {mx::bfloat16, mx::float32}) {
        for (auto bias_dtype : {mx::bfloat16, mx::float32}) {
            Weights w;
            w.tensors.emplace(name + ".gate.weight",
                              mx::astype(random_fp32({glm_router::experts, glm_router::hidden}, 3101, 0.02f),
                                         weight_dtype));
            w.tensors.emplace(name + ".gate.e_score_correction_bias",
                              mx::astype(random_fp32({glm_router::experts}, 3102, 0.05f), bias_dtype));
            const auto& gate = w.get(name + ".gate.weight");
            const auto& bias = w.get(name + ".gate.e_score_correction_bias");
            mx::eval(gate, bias);
            const auto tag = std::string(" weight=") + (weight_dtype == mx::float32 ? "f32" : "bf16") +
                             " bias=" + (bias_dtype == mx::float32 ? "f32" : "bf16");
            for (int rows : {1, 2, 3, 4, 6, 8}) {
                const auto x = random_bf16({rows, glm_router::hidden}, 3200 + rows);
                const int profile_width = rows <= 4 ? rows : 4;
                const auto got = glm_mtp::detail::batch_router_rows(w, name, x, 0, profile_width);
                check(got.has_value(), "router rows declined rows=" + std::to_string(rows) + tag);
                for (int r = 0; r < rows; ++r) {
                    const auto ref = glm_router::stock(
                        mx::slice(x, {r, 0}, {r + 1, glm_router::hidden}), gate, bias).selected;
                    const auto ids = mx::slice(got->ids, {r, 0}, {r + 1, glm_router::top_k});
                    const auto weights = mx::slice(got->weights, {r, 0}, {r + 1, glm_router::top_k});
                    const auto diff = glm_router::differences(ids, ref.ids) +
                                      glm_router::differences(weights, ref.weights);
                    mx::eval(diff);
                    check(diff.item<int>() == 0, "router rows differ from stock rows=" +
                                                     std::to_string(rows) + " row=" + std::to_string(r) + tag);
                }
            }
        }
    }
    std::printf("PASS router rows bf16/f32 weight and bias bitwise vs stock at rows 1, 2, 3, 4, 6, 8\n");
}

void test_readout_rows() {
    const auto weight = random_bf16({glm::hidden}, 8500, 0.5f);
    for (int rows = 1; rows <= 8; ++rows) {
        const auto x = random_bf16({rows, glm::streams, glm::hidden}, 8510 + rows, 2.f);
        const auto [raw, normed] = glm_mtp::detail::hoisted_readout_rows(x, weight);
        for (int r = 0; r < rows; ++r) {
            const auto row = mx::slice(x, {r, 0, 0}, {r + 1, glm::streams, glm::hidden});
            const auto mean = mx::mean(row, 1);
            const auto tag = "readout rows=" + std::to_string(rows) + " row=" + std::to_string(r);
            compare_bits(glm::row_slice(raw, r, r + 1), mean, tag + " mean");
            compare_bits(glm::row_slice(normed, r, r + 1), mx::fast::rms_norm(mean, weight, glm::eps),
                         tag + " norm");
        }
    }
    std::printf("PASS readout_rows rows=1..8 (0 ULP)\n");
}

void test_batch_mtp_nonfinite(SyntheticModel& model) {
    constexpr int position = 31;
    constexpr int context = 128;
    constexpr uint32_t poison = glm::vocabulary - 1;
    const auto embed = [&](std::span<const uint32_t> ids) {
        return mx::take(*model.embed_table, Array(ids.data(), {static_cast<int>(ids.size())}, mx::uint32), 0);
    };
    for (const size_t width : {1, 4}) {
        const size_t bad_lane = width - 1;
        const float value = width == 1 ? std::numeric_limits<float>::quiet_NaN()
                                       : std::numeric_limits<float>::infinity();
        const auto failing_embed = [&](std::span<const uint32_t> ids) {
            auto rows = embed(ids);
            for (size_t n = 0; n < ids.size(); ++n) {
                if (ids[n] == poison) {
                    const int row = static_cast<int>(n);
                    rows = mx::slice_update(rows, mx::full({1, glm::hidden}, value, mx::bfloat16),
                                            {row, 0}, {row + 1, glm::hidden});
                }
            }
            return rows;
        };
        std::vector<LaneBundle> batch, serial;
        batch.reserve(width);
        serial.reserve(width);
        std::vector<glm_mtp::BatchVerifyLane> lanes;
        for (size_t n = 0; n < width; ++n) {
            const auto token = static_cast<uint32_t>(10 + n);
            batch.emplace_back(position, context, 4000 + n, token);
            serial.emplace_back(position, context, 4000 + n, token);
            const auto draft = n == bad_lane ? poison : token + 29;
            lanes.push_back({batch[n].trunk, &batch[n].state, token, draft, position, context, {}});
        }
        glm_schedule::Decode schedule(schedule_flags, 8);
        const auto steps = glm_mtp::verify_mtp2_batch(
            model.weights, model.trunk, model.nextn, lanes, schedule, failing_embed);
        check(steps.size() == width, "non-finite step count");
        for (size_t n = 0; n < width; ++n) {
            const auto& lane = lanes[n];
            const auto& actual = steps[n];
            auto& control = serial[n];
            const auto tag = "non-finite width=" + std::to_string(width) + " lane=" + std::to_string(n);
            if (n == bad_lane) {
                check(actual.count == 0 && actual.next_draft == glm_mtp::no_draft &&
                      !lane.state->valid, tag + " invalidated lane");
                glm_mtp::invalidate(control.state);
            } else {
                glm_schedule::Decode independent(schedule_flags, 8);
                const auto expected = glm_mtp::verify_mtp2(
                    model.weights, model.trunk, model.nextn, control.trunk, control.state,
                    lane.tok0, lane.draft1, position, context, {}, independent, embed);
                check(actual.tokens == expected.tokens && actual.count == expected.count &&
                      actual.next_draft == expected.next_draft, tag + " output");
            }
            compare_lane_state(lane.cache, *lane.state, control.trunk, control.state, tag);
        }
        std::printf("non-finite width=%zu rollback and healthy lanes match at 0 ULP\n", width);
    }
}

void test_batch_mtp_parity(SyntheticModel& model) {
    auto embed = [&](std::span<const uint32_t> ids) {
        Array idx(ids.data(), {static_cast<int>(ids.size())}, mx::uint32);
        return mx::take(*model.embed_table, idx, 0);
    };

    enum class Outcome { accept, reject, eos_row0, eos_row1 };

    struct Scenario {
        std::string name;
        std::vector<int> positions;
        std::vector<int> contexts;
        std::vector<Outcome> outcomes;
        int steps;
    };

    const std::vector<Scenario> scenarios{
        {"single_accept", {2052}, {2100}, {Outcome::accept}, 1},
        {"single_reject", {2052}, {2100}, {Outcome::reject}, 1},
        {"dual_all_accept", {2050, 2055}, {2100, 2100}, {Outcome::accept, Outcome::accept}, 2},
        {"dual_all_reject", {2051, 2056}, {2100, 2100}, {Outcome::reject, Outcome::reject}, 2},
        {"dual_mixed_and_eos_row1", {2047, 2052}, {2100, 2100}, {Outcome::accept, Outcome::eos_row1}, 1},
        {"triple_mixed_2accept_1reject", {2047, 2051, 2055}, {2100, 2100, 2100},
         {Outcome::accept, Outcome::reject, Outcome::accept}, 2},
        {"triple_all_accept_3draft", {128, 2048, 2053}, {2100, 2100, 2100},
         {Outcome::accept, Outcome::accept, Outcome::accept}, 2},
        {"quad_all_accept_multistep", {128, 2047, 2051, 2060}, {2100, 2100, 2100, 2100},
         {Outcome::accept, Outcome::accept, Outcome::accept, Outcome::accept}, 4},
        {"quad_all_reject", {2049, 2050, 2051, 2052}, {2100, 2100, 2100, 2100},
         {Outcome::reject, Outcome::reject, Outcome::reject, Outcome::reject}, 2},
        {"quad_mixed_and_eos_row0", {2050, 2051, 2052, 2053}, {2100, 2100, 2100, 2100},
         {Outcome::accept, Outcome::eos_row0, Outcome::reject, Outcome::accept}, 1},
        {"quad_context_limit", {2097, 2097, 2098, 2098}, {2100, 2100, 2100, 2100},
         {Outcome::accept, Outcome::reject, Outcome::reject, Outcome::accept}, 1},
    };

    setenv("VESPERFORGE_GLM_MTP_VERIFY_DONATION", "1", 1);

    for (const auto& sc : scenarios) {
        const size_t width = sc.positions.size();
        std::vector<LaneBundle> ref_lanes, batch_lanes;
        std::vector<uint32_t> tok0s(width);
        for (size_t n = 0; n < width; ++n) {
            tok0s[n] = static_cast<uint32_t>(10 + n * 31);
            const uint64_t seed = 5000 + static_cast<uint64_t>(n) * 1000 + sc.positions[n];
            ref_lanes.emplace_back(sc.positions[n], sc.contexts[n], seed, tok0s[n]);
            batch_lanes.emplace_back(sc.positions[n], sc.contexts[n], seed, tok0s[n]);
        }

        std::vector<int> cur_pos = sc.positions;
        for (int step = 0; step < sc.steps; ++step) {
            std::vector<uint32_t> draft1s(width);
            std::vector<std::vector<uint32_t>> eos_lists(width);

            for (size_t n = 0; n < width; ++n) {
                // Probe deterministic next tokens on a disposable copy on step 0.
                const uint64_t seed = 5000 + static_cast<uint64_t>(n) * 1000 + sc.positions[n];
                if (step == 0) {
                    LaneBundle probe(cur_pos[n], sc.contexts[n], seed, tok0s[n]);
                    // Copy current state into probe if needed (step 0 matches initial seed).
                    glm_schedule::Decode s_probe(schedule_flags, 8);
                    const auto res = glm_mtp::verify_mtp2(
                        model.weights, model.trunk, model.nextn, probe.trunk, probe.state,
                        tok0s[n], 0, cur_pos[n], sc.contexts[n], {}, s_probe, embed);
                    const uint32_t pred0 = res.tokens[0];
                    switch (sc.outcomes[n]) {
                        case Outcome::accept:
                            draft1s[n] = pred0;
                            break;
                        case Outcome::reject:
                            draft1s[n] = (pred0 + 1) % glm::vocabulary;
                            break;
                        case Outcome::eos_row0:
                            draft1s[n] = pred0;
                            eos_lists[n] = {pred0};
                            break;
                        case Outcome::eos_row1: {
                            draft1s[n] = pred0;
                            LaneBundle probe2(cur_pos[n], sc.contexts[n], seed, tok0s[n]);
                            glm_schedule::Decode s_probe2(schedule_flags, 8);
                            const auto res2 = glm_mtp::verify_mtp2(
                                model.weights, model.trunk, model.nextn, probe2.trunk, probe2.state,
                                tok0s[n], pred0, cur_pos[n], sc.contexts[n], {}, s_probe2, embed);
                            eos_lists[n] = {res2.tokens[1]};
                            break;
                        }
                    }
                } else {
                    // For subsequent steps, continue from the previous step's next_draft (or force
                    // reject on all_reject scenarios so rollback is tested repeatedly).
                    if (sc.outcomes[n] == Outcome::reject) {
                        draft1s[n] = (draft1s[n] + 1) % glm::vocabulary;
                    }
                }
            }

            // Record serial reference results.
            std::vector<glm_mtp::Step> ref_steps(width);
            for (size_t n = 0; n < width; ++n) {
                glm_schedule::Decode sched(schedule_flags, 8);
                ref_steps[n] = glm_mtp::verify_mtp2(
                    model.weights, model.trunk, model.nextn,
                    ref_lanes[n].trunk, ref_lanes[n].state,
                    tok0s[n], draft1s[n], cur_pos[n], sc.contexts[n],
                    eos_lists[n], sched, embed);
            }

            // Run batched verification.
            std::vector<glm_mtp::BatchVerifyLane> input_lanes;
            input_lanes.reserve(width);
            for (size_t n = 0; n < width; ++n) {
                input_lanes.push_back({
                    batch_lanes[n].trunk, &batch_lanes[n].state,
                    tok0s[n], draft1s[n], cur_pos[n], sc.contexts[n], eos_lists[n]});
            }
            glm_schedule::Decode batch_sched(schedule_flags, 8);
            const auto batch_steps = glm_mtp::verify_mtp2_batch(
                model.weights, model.trunk, model.nextn, input_lanes, batch_sched, embed);

            check(batch_steps.size() == width, sc.name + " step size");
            for (size_t n = 0; n < width; ++n) {
                const auto tag = sc.name + " step=" + std::to_string(step) +
                    " lane=" + std::to_string(n);
                check(batch_steps[n].tokens == ref_steps[n].tokens, tag + " tokens");
                check(batch_steps[n].count == ref_steps[n].count, tag + " count");
                check(batch_steps[n].next_draft == ref_steps[n].next_draft, tag + " next_draft");
                compare_lane_state(batch_lanes[n].trunk, batch_lanes[n].state,
                                   ref_lanes[n].trunk, ref_lanes[n].state, tag);

                cur_pos[n] += static_cast<int>(batch_steps[n].count);
                tok0s[n] = batch_steps[n].tokens[batch_steps[n].count - 1];
                if (step + 1 < sc.steps) {
                    check(batch_steps[n].next_draft != glm_mtp::no_draft, tag + " unexpected no_draft");
                    draft1s[n] = (sc.outcomes[n] == Outcome::reject)
                        ? (batch_steps[n].next_draft + 1) % glm::vocabulary
                        : batch_steps[n].next_draft;
                }
            }
        }
        std::printf("PASS scenario=%-28s width=%zu steps=%d (0 ULP)\n",
                    sc.name.c_str(), width, sc.steps);
    }
    unsetenv("VESPERFORGE_GLM_MTP_VERIFY_DONATION");
}

void test_grouped_decode_donation_stress(int steps = 200) {
    constexpr int num_layers = glm::layers;
    constexpr int context = 4096;
    constexpr int init_pos = 2050;

    std::vector<glm::Cache> caches;
    caches.reserve(num_layers);
    for (int i = 0; i < num_layers; ++i) {
        caches.emplace_back(context);
        if (glm::sparse(i)) {
            caches[i].latent.append(mx::zeros({init_pos, glm::rank}, mx::bfloat16));
            caches[i].pools.append(mx::zeros({init_pos / glm::pool_width, glm::index_dim}, mx::bfloat16));
        }
    }
    {
        std::vector<Array> init_roots;
        for (int i = 0; i < num_layers; ++i) {
            glm::retain_cache(caches[i], init_roots, nullptr);
        }
        mx::eval(std::move(init_roots));
        mx::synchronize();
    }

    const auto row2 = mx::ones({2, glm::rank}, mx::bfloat16);
    const auto pool1 = mx::ones({1, glm::index_dim}, mx::bfloat16);
    const auto w_dummy = mx::ones({64, 64}, mx::bfloat16);
    mx::eval(row2, pool1, w_dummy);

    int latent_copies = 0;
    int pool_copies = 0;
    int non_donatable = 0;
    for (int step = 0; step < steps; ++step) {
        std::array<const void*, num_layers> lat_ptrs{};
        std::array<const void*, num_layers> pool_ptrs{};
        for (int i = 0; i < num_layers; ++i) {
            if (!glm::sparse(i)) {
                continue;
            }
            caches[i].latent.truncate(init_pos);
            caches[i].pools.truncate(init_pos / glm::pool_width);
            const auto& lb = *caches[i].latent.storage();
            const auto& pb = *caches[i].pools.storage();
            lat_ptrs[i] = lb.buffer().raw_ptr();
            pool_ptrs[i] = pb.buffer().raw_ptr();
            if (!lb.is_donatable() || !pb.is_donatable()) {
                ++non_donatable;
            }
        }

        glm_schedule::Decode sched(schedule_flags, 8);
        auto hidden = mx::ones({2, 64}, mx::bfloat16);
        for (int i = 0; i < num_layers; ++i) {
            hidden = mx::matmul(hidden, w_dummy);
            if (glm::sparse(i)) {
                caches[i].latent.append(row2);
                auto lat_act = caches[i].latent.active();
                caches[i].pools.append(pool1);
                auto pool_act = caches[i].pools.active();
                if (i == 3 && step < 4) {
                    check(glm::probe_decode_pool_selection(2, pool_act.dtype(), true),
                          "probe_decode_pool_selection failed during donation stress");
                }
                hidden = hidden + mx::slice(lat_act, {0, 0}, {2, 64})
                                + mx::slice(pool_act, {0, 0}, {2, 64});
            }
            sched.start_layer(i, num_layers);
            glm::retain_cache(caches[i], sched.roots(), &sched);
            sched.submit(i + 1, num_layers, hidden);
        }
        auto out = mx::sum(hidden);
        sched.readout(out);

        for (int i = 0; i < num_layers; ++i) {
            if (!glm::sparse(i)) {
                continue;
            }
            if (caches[i].latent.storage()->buffer().raw_ptr() != lat_ptrs[i]) {
                ++latent_copies;
            }
            if (caches[i].pools.storage()->buffer().raw_ptr() != pool_ptrs[i]) {
                ++pool_copies;
            }
        }
    }
    check(non_donatable == 0 && latent_copies == 0 && pool_copies == 0,
          "grouped decode donation stress failed: non_donatable=" + std::to_string(non_donatable) +
              " latent_copies=" + std::to_string(latent_copies) +
              " pool_copies=" + std::to_string(pool_copies));
    std::printf("PASS grouped_decode_donation_stress (%d/%d zero-copy steps, peak_bytes=%zu)\n",
                steps, steps, mx::get_peak_memory());
}

void test_batch_decode_resumes_mtp(SyntheticModel& model) {
    auto embed = [&](std::span<const uint32_t> ids) {
        Array idx(ids.data(), {static_cast<int>(ids.size())}, mx::uint32);
        return mx::take(*model.embed_table, idx, 0);
    };
    constexpr int start_pos = 16;
    constexpr int context = 64;
    std::array<uint32_t, 2> bat_tok{11, 22};
    std::array<uint32_t, 2> ser_tok{11, 22};
    std::vector<LaneBundle> batch, serial;
    batch.reserve(2);
    serial.reserve(2);
    for (int n = 0; n < 2; ++n) {
        batch.emplace_back(start_pos, context, 6100 + n * 100, bat_tok[n]);
        serial.emplace_back(start_pos, context, 6100 + n * 100, ser_tok[n]);
    }

    // Run two plain batch_decode steps with raw_out so both drafted and undrafted states fold.
    for (int step = 0; step < 2; ++step) {
        std::array<std::span<glm::Cache>, 2> caches{batch[0].trunk, batch[1].trunk};
        auto emb = embed(bat_tok);
        glm_schedule::Decode bat_sched(schedule_flags, 8);
        std::optional<Array> raw_batch;
        auto scores_batch = glm::batch_decode(model.weights, model.trunk, caches, emb, bat_sched, &raw_batch);
        auto next_batch = mx::astype(mx::argmax(scores_batch, -1), mx::uint32);
        auto scores_batch_f32 = mx::contiguous(mx::astype(scores_batch, mx::float32));
        bat_sched.readout(next_batch);
        mx::eval(scores_batch_f32);
        check(raw_batch.has_value(), "batch_decode did not populate raw_out");
        std::vector<glm_mtp::ObserveView> views;
        views.reserve(2);
        for (int n = 0; n < 2; ++n) {
            views.push_back({&batch[n].state,
                             mx::slice(*raw_batch, {n, 0}, {n + 1, glm::hidden}),
                             mx::slice(emb, {n, 0}, {n + 1, glm::hidden}),
                             bat_tok[n]});
        }
        glm_mtp::observe_cohort(model.weights, views);

        const auto* bat_ids = next_batch.data<uint32_t>();
        const auto* bat_scores = scores_batch_f32.data<float>();
        for (int n = 0; n < 2; ++n) {
            auto ser_emb = embed({&ser_tok[n], 1});
            glm_schedule::Decode ser_sched(schedule_flags, 8);
            std::optional<Array> raw_serial;
            auto last = glm::forward(model.weights, model.trunk, serial[n].trunk, ser_emb,
                                     &ser_sched, true, &raw_serial);
            auto scores_serial = model.weights.linear(last, "lm_head");
            auto next_serial = mx::astype(mx::argmax(scores_serial, -1), mx::uint32);
            auto scores_serial_f32 = mx::contiguous(mx::astype(scores_serial, mx::float32));
            ser_sched.readout(next_serial);
            mx::eval(scores_serial_f32);
            check(raw_serial.has_value(), "serial forward did not populate raw_out");
            glm_mtp::observe(model.weights, serial[n].state, *raw_serial, ser_emb, ser_tok[n]);
            const uint32_t ser_id = next_serial.item<uint32_t>();
            check(bat_ids[n] == ser_id, "GLM plain batch decode token mismatch");
            check(std::memcmp(bat_scores + static_cast<size_t>(n) * glm::vocabulary,
                              scores_serial_f32.data<float>(),
                              static_cast<size_t>(glm::vocabulary) * sizeof(float)) == 0,
                  "GLM plain batch decode logits mismatch");
            check(batch[n].state.valid && batch[n].state.pending.has_value(),
                  "GLM batch decode must keep MTP ready");
            compare_lane_state(batch[n].trunk, batch[n].state, serial[n].trunk, serial[n].state,
                               "GLM plain batch step=" + std::to_string(step) + " lane=" + std::to_string(n));
            bat_tok[n] = bat_ids[n];
            ser_tok[n] = ser_id;
        }
    }

    // Drop back to W=1 on lane 0 and verify draft, verify_mtp2 and post-verify logits match at 0 ULP.
    const glm_schedule::Decode draft_sched(schedule_flags, 8);
    const uint32_t draft_bat = glm_mtp::draft(model.weights, model.nextn, batch[0].state,
                                              bat_tok[0], embed({&bat_tok[0], 1}), draft_sched);
    const uint32_t draft_ser = glm_mtp::draft(model.weights, model.nextn, serial[0].state,
                                              ser_tok[0], embed({&ser_tok[0], 1}), draft_sched);
    check(draft_bat == draft_ser, "GLM resumed W=1 draft mismatch");

    std::vector<float> verify_logits_bat(2 * static_cast<size_t>(glm::vocabulary));
    std::vector<float> verify_logits_ser(2 * static_cast<size_t>(glm::vocabulary));
    glm_schedule::Decode v_bat(schedule_flags, 8), v_ser(schedule_flags, 8);
    const auto res_bat = glm_mtp::verify_mtp2(
        model.weights, model.trunk, model.nextn, batch[0].trunk, batch[0].state,
        bat_tok[0], draft_bat, start_pos + 2, context, {}, v_bat, embed, verify_logits_bat);
    const auto res_ser = glm_mtp::verify_mtp2(
        model.weights, model.trunk, model.nextn, serial[0].trunk, serial[0].state,
        ser_tok[0], draft_ser, start_pos + 2, context, {}, v_ser, embed, verify_logits_ser);
    check(res_bat.count == res_ser.count && res_bat.tokens == res_ser.tokens &&
          res_bat.next_draft == res_ser.next_draft, "GLM resumed W=1 verify mismatch");
    check(std::memcmp(verify_logits_bat.data(), verify_logits_ser.data(),
                      verify_logits_bat.size() * sizeof(float)) == 0,
          "GLM resumed W=1 verify 2*vocab logits mismatch");
    compare_lane_state(batch[0].trunk, batch[0].state, serial[0].trunk, serial[0].state,
                       "GLM resumed W=1 post-verify");

    const uint32_t follow = res_bat.tokens[res_bat.count - 1];
    glm_schedule::Decode l_bat(schedule_flags, 8), l_ser(schedule_flags, 8);
    auto logits_bat = model.weights.linear(
        glm::forward(model.weights, model.trunk, batch[0].trunk, embed({&follow, 1}), &l_bat, true, nullptr),
        "lm_head");
    auto logits_ser = model.weights.linear(
        glm::forward(model.weights, model.trunk, serial[0].trunk, embed({&follow, 1}), &l_ser, true, nullptr),
        "lm_head");
    l_bat.readout(logits_bat);
    l_ser.readout(logits_ser);
    compare_bits(logits_bat, logits_ser, "GLM resumed W=1 post-verify logits");
    std::printf("PASS batch_decode_resumes_mtp (0 ULP)\n");
}

void compare_head_state(const glm_mtp::State& a, const glm_mtp::State& b,
                        const std::string& tag) {
    check(a.valid == b.valid && a.drafted_input == b.drafted_input, tag + " flags");
    check(a.cache.latent.size() == b.cache.latent.size(), tag + " latent len");
    check(a.cache.pools.size() == b.cache.pools.size(), tag + " pools len");
    compare_bits(a.cache.latent.active(), b.cache.latent.active(), tag + " latent");
    if (a.cache.pools.size() > 0) {
        compare_bits(a.cache.pools.active(), b.cache.pools.active(), tag + " pools");
    }
    compare_opt_bits(a.cache.keys_tail, b.cache.keys_tail, tag + " keys_tail");
    compare_opt_bits(a.cache.gate_tail, b.cache.gate_tail, tag + " gate_tail");
    compare_opt_bits(a.pending, b.pending, tag + " pending");
    check(a.stats.drafts == b.stats.drafts &&
          a.stats.verify_steps == b.stats.verify_steps &&
          a.stats.accepted == b.stats.accepted &&
          a.stats.committed == b.stats.committed &&
          a.stats.folded_rows == b.stats.folded_rows &&
          a.stats.draft_rows == b.stats.draft_rows,
          tag + " stats mismatch");
}

void test_inflight_draft(SyntheticModel& model) {
    auto embed = [&](uint32_t tok) {
        Array idx(&tok, {1}, mx::uint32);
        return mx::take(*model.embed_table, idx, 0);
    };
    auto embed_span = [&](std::span<const uint32_t> ids) {
        Array idx(ids.data(), {static_cast<int>(ids.size())}, mx::uint32);
        return mx::take(*model.embed_table, idx, 0);
    };
    constexpr int context = 4096;
    constexpr uint32_t token = 42;
    const glm_schedule::Decode sched(schedule_flags, 8);
    const glm_schedule::Decode sync_sched(0, 8);
    const auto emb = embed(token);
    const auto weight = mx::full({2048, 2048}, 1.0f / 2048.0f, mx::float32);
    mx::eval(emb, weight);
    mx::synchronize();

    auto make_head = [&](int past, uint64_t seed) {
        glm_mtp::State st(context);
        st.cache = seed_layer_cache(glm::layers, past, context, seed, true);
        st.pending = random_bf16({1, glm::hidden}, seed + 99, 0.2f);
        mx::eval(*st.pending);
        mx::synchronize();
        return st;
    };

    auto hold_buffers = [&](const glm_mtp::State& st, bool hold_latent, bool hold_pools) {
        auto prod = weight;
        for (int n = 0; n < 256; ++n) {
            prod = mx::matmul(prod, weight);
        }
        const auto scale = mx::astype(mx::max(prod), mx::bfloat16);
        std::optional<Array> read;
        if (hold_latent) {
            read = mx::sum(*st.cache.latent.storage() * scale);
        }
        if (hold_pools) {
            auto p = mx::sum(*st.cache.pools.storage() * scale);
            read = read ? (*read + p) : std::move(p);
        }
        vf::async_eval(*read);
        check(!read->is_available(), "in-flight probe command finished too early");
        check((st.cache.latent.storage()->data_shared_ptr().use_count() > 1) == hold_latent,
              "unexpected latent hold refcount");
        check((st.cache.pools.storage()->data_shared_ptr().use_count() > 1) == hold_pools,
              "unexpected pools hold refcount");
        return *read;
    };

    // Idle paths at both mod4 == 1 (pools unchanged, sliced by sparse attention) and mod4 == 3
    // (pools appended in place). Both must keep their buffers in place and match at 0 ULP.
    for (const int past : {2049, 2051}) {
        auto idle_a = make_head(past, 11000 + past);
        auto idle_b = make_head(past, 11000 + past);
        const void* const lat_ptr = idle_a.cache.latent.storage()->buffer().raw_ptr();
        const void* const pool_ptr = idle_a.cache.pools.storage()->buffer().raw_ptr();
        check(idle_a.cache.latent.storage()->data_shared_ptr().use_count() == 1 &&
              idle_a.cache.pools.storage()->data_shared_ptr().use_count() == 1,
              "idle head buffers must start unshared");
        const uint32_t tok_a = glm_mtp::draft(model.weights, model.nextn, idle_a, token, emb, sched);
        const uint32_t tok_b = glm_mtp::draft(model.weights, model.nextn, idle_b, token, emb, sched);
        check(idle_a.cache.latent.storage()->buffer().raw_ptr() == lat_ptr &&
              idle_a.cache.pools.storage()->buffer().raw_ptr() == pool_ptr,
              "idle draft copied a head buffer");
        check(tok_a == tok_b, "idle draft token mismatch");
        compare_head_state(idle_a, idle_b, "idle mod4=" + std::to_string(past % 4));
        std::printf("PASS inflight_draft_idle past=%d mod4=%d (copies=0/2, 0 ULP)\n",
                    past, past % 4);
    }

    struct InflightCase {
        const char* name;
        int past;
        bool hold_latent;
        bool hold_pools;
        bool clear_select_cache;
        bool defer_sparse;
        uint64_t seed;
    };
    const std::array cases{
        InflightCase{"latent_only_mod1", 2049, true, false, false, true, 12101},
        InflightCase{"latent_only_mod3", 2051, true, false, false, true, 12103},
        InflightCase{"pools_only_mod3", 2051, false, true, false, true, 12203},
        InflightCase{"pools_only_mod1", 2049, false, true, false, true, 12201},
        InflightCase{"cold_select_pools_mod3", 2051, false, true, true, true, 12303},
        InflightCase{"sync_sched_both_mod3", 2051, true, true, false, false, 12403},
    };
    for (const auto& c : cases) {
        const auto& active_sched = c.defer_sparse ? sched : sync_sched;
        auto idle = make_head(c.past, c.seed);
        auto busy = make_head(c.past, c.seed);
        const uint32_t expected = glm_mtp::draft(model.weights, model.nextn, idle, token, emb, active_sched);
        mx::synchronize();

        if (c.clear_select_cache) {
            glm::select_decode_qualified_cache().fill(std::nullopt);
        }
        const void* const latent_ptr = busy.cache.latent.storage()->buffer().raw_ptr();
        const void* const pools_ptr = busy.cache.pools.storage()->buffer().raw_ptr();
        check(busy.cache.latent.storage()->data_shared_ptr().use_count() == 1 &&
              busy.cache.pools.storage()->data_shared_ptr().use_count() == 1,
              std::string(c.name) + ": head buffers must start unshared");

        const auto read = hold_buffers(busy, c.hold_latent, c.hold_pools);
        const uint32_t actual = glm_mtp::draft(model.weights, model.nextn, busy, token, emb, active_sched);
        (void)read;
        const bool latent_copied = busy.cache.latent.storage()->buffer().raw_ptr() != latent_ptr;
        const bool pools_copied = busy.cache.pools.storage()->buffer().raw_ptr() != pools_ptr;
        const int copies = static_cast<int>(latent_copied) + static_cast<int>(pools_copied);
        check(copies == 0,
              std::string(c.name) + " copied " + std::to_string(copies) + "/2 head buffers (latent=" +
              std::to_string(latent_copied) + " pools=" + std::to_string(pools_copied) + ")");
        check(actual == expected, std::string(c.name) + " draft token mismatch");
        compare_head_state(busy, idle, c.name);
        std::printf("PASS inflight_draft_%s past=%d (copies=0/2, 0 ULP)\n", c.name, c.past);
    }

    // Verify full attention, MoE and lm_head logits at 0 ULP after an in-flight draft.
    constexpr int verify_pos = 2052;
    auto make_lane_before_draft = [&](uint64_t seed) {
        LaneBundle lane(verify_pos, context, seed, token);
        lane.state.cache = seed_layer_cache(glm::layers, verify_pos - 1, context, seed + 900, true);
        lane.state.drafted_input.reset();
        mx::synchronize();
        return lane;
    };
    auto idle_lane = make_lane_before_draft(13000);
    auto busy_lane = make_lane_before_draft(13000);
    const uint32_t idle_draft = glm_mtp::draft(model.weights, model.nextn, idle_lane.state, token, emb, sched);
    mx::synchronize();

    const void* const lane_lat_ptr = busy_lane.state.cache.latent.storage()->buffer().raw_ptr();
    const void* const lane_pool_ptr = busy_lane.state.cache.pools.storage()->buffer().raw_ptr();
    const auto lane_read = hold_buffers(busy_lane.state, true, true);
    const uint32_t busy_draft = glm_mtp::draft(model.weights, model.nextn, busy_lane.state, token, emb, sched);
    (void)lane_read;
    check(busy_lane.state.cache.latent.storage()->buffer().raw_ptr() == lane_lat_ptr &&
          busy_lane.state.cache.pools.storage()->buffer().raw_ptr() == lane_pool_ptr,
          "inflight-draft verify lane copied a head buffer");
    check(busy_draft == idle_draft, "inflight-draft verify lane draft mismatch");
    compare_head_state(busy_lane.state, idle_lane.state, "inflight-draft pre-verify");

    std::vector<float> logits_idle(2 * static_cast<size_t>(glm::vocabulary));
    std::vector<float> logits_busy(2 * static_cast<size_t>(glm::vocabulary));
    glm_schedule::Decode v_idle(schedule_flags, 8), v_busy(schedule_flags, 8);
    const auto res_idle = glm_mtp::verify_mtp2(
        model.weights, model.trunk, model.nextn, idle_lane.trunk, idle_lane.state,
        token, idle_draft, verify_pos, context, {}, v_idle, embed_span, logits_idle);
    const auto res_busy = glm_mtp::verify_mtp2(
        model.weights, model.trunk, model.nextn, busy_lane.trunk, busy_lane.state,
        token, busy_draft, verify_pos, context, {}, v_busy, embed_span, logits_busy);
    check(res_busy.count == res_idle.count && res_busy.tokens == res_idle.tokens &&
          res_busy.next_draft == res_idle.next_draft,
          "inflight-draft post-verify step mismatch");
    check(std::memcmp(logits_busy.data(), logits_idle.data(),
                      logits_busy.size() * sizeof(float)) == 0,
          "inflight-draft post-verify 2*vocab logits mismatch");
    compare_lane_state(busy_lane.trunk, busy_lane.state, idle_lane.trunk, idle_lane.state,
                       "inflight-draft post-verify");
    std::printf("PASS inflight_draft_verify_mtp2_logits (copies=0/2, 0 ULP)\n");
}

void bench_batch_vs_serial(SyntheticModel& model) {
    auto embed = [&](std::span<const uint32_t> ids) {
        Array idx(ids.data(), {static_cast<int>(ids.size())}, mx::uint32);
        return mx::take(*model.embed_table, idx, 0);
    };
    constexpr int start_pos = 4096;
    constexpr int context = 4200;
    constexpr int warmup = 2;
    constexpr int iters = 8;

    auto time_median_ms = [&](auto&& fn) {
        for (int i = 0; i < warmup; ++i) {
            fn(i);
        }
        mx::synchronize();
        std::vector<double> times;
        times.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            fn(warmup + i);
            mx::synchronize();
            times.push_back(std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(times.begin(), times.end());
        return times[times.size() / 2];
    };

    std::vector<LaneBundle> serial_lanes, batch_lanes;
    std::array<uint32_t, 4> ser_tok0{11, 22, 33, 44};
    std::array<uint32_t, 4> ser_draft1{12, 23, 34, 45};
    std::array<int, 4> ser_pos{start_pos, start_pos, start_pos, start_pos};
    std::array<uint32_t, 4> bat_tok0{11, 22, 33, 44};
    std::array<uint32_t, 4> bat_draft1{12, 23, 34, 45};
    std::array<int, 4> bat_pos{start_pos, start_pos, start_pos, start_pos};
    for (int n = 0; n < 4; ++n) {
        serial_lanes.emplace_back(start_pos, context, 9000 + n * 100, ser_tok0[n]);
        batch_lanes.emplace_back(start_pos, context, 9000 + n * 100, bat_tok0[n]);
    }

    const double serial_ms = time_median_ms([&](int) {
        for (int n = 0; n < 4; ++n) {
            glm_schedule::Decode sched(schedule_flags, 8);
            const auto res = glm_mtp::verify_mtp2(
                model.weights, model.trunk, model.nextn,
                serial_lanes[n].trunk, serial_lanes[n].state,
                ser_tok0[n], ser_draft1[n], ser_pos[n], context, {}, sched, embed);
            ser_pos[n] += static_cast<int>(res.count);
            ser_tok0[n] = res.tokens[res.count - 1];
            ser_draft1[n] = res.next_draft;
        }
    });

    const double batch_ms = time_median_ms([&](int) {
        std::vector<glm_mtp::BatchVerifyLane> lanes;
        lanes.reserve(4);
        for (int n = 0; n < 4; ++n) {
            lanes.push_back({
                batch_lanes[n].trunk, &batch_lanes[n].state,
                bat_tok0[n], bat_draft1[n], bat_pos[n], context, {}});
        }
        glm_schedule::Decode sched(schedule_flags, 8);
        const auto res = glm_mtp::verify_mtp2_batch(
            model.weights, model.trunk, model.nextn, lanes, sched, embed);
        for (int n = 0; n < 4; ++n) {
            bat_pos[n] += static_cast<int>(res[n].count);
            bat_tok0[n] = res[n].tokens[res[n].count - 1];
            bat_draft1[n] = res[n].next_draft;
        }
    });

    std::printf("BENCH pos=%d..%d 4x_serial=%.3f ms  quad_batch=%.3f ms  speedup=%.2fx\n",
                start_pos, start_pos + warmup + iters - 1,
                serial_ms, batch_ms, serial_ms / batch_ms);
}

void test_narrowing_batch_builds_no_pipeline() {
    pipeline_counter::install();
    const auto t_load_start = std::chrono::steady_clock::now();
    auto model = build_synthetic_model();
    mx::synchronize();
    const double load_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_load_start).count();
    const auto load_built = pipeline_counter::take();
    std::printf("INFO load_and_prewarm_ms=%.1f decode_prewarm_ms=%.1f load_pipelines=%zu\n",
                load_ms, glm::prewarm_counts.ms, load_built.size());
    check(!load_built.empty(), "load and prewarm must compile Metal pipelines");
    check(glm::prewarm_counts.runs == 1 && glm::prewarm_counts.failures == 0,
          "prewarm_decode must run once without failures");

    const auto check_zero_counters = [&](const char* phase) {
        check(glm::clamped_swiglu_kernel_calls == 0,
              std::string(phase) + ": clamped_swiglu_kernel_calls polluted");
        check(glm::pool_compress_fused_hits.load(std::memory_order_relaxed) == 0,
              std::string(phase) + ": pool_compress_fused_hits polluted");
        check(glm_mtp::fuse_kernel_calls == 0,
              std::string(phase) + ": fuse_kernel_calls polluted");
        check(fast_hot_weight_calls == 0,
              std::string(phase) + ": fast_hot_weight_calls polluted");
        check(std::all_of(nax_verify_qmv::calls.begin(), nax_verify_qmv::calls.end(),
                          [](uint64_t v) { return v == 0; }),
              std::string(phase) + ": nax_verify_qmv::calls polluted");
        check(std::all_of(row_exact_qmv::calls.begin(), row_exact_qmv::calls.end(),
                          [](uint64_t v) { return v == 0; }),
              std::string(phase) + ": row_exact_qmv::calls polluted");
        check(glm::fast_select_counts.calls == 0,
              std::string(phase) + ": fast_select_counts polluted");
        check(glm_mla_decode_sdpa::counts.calls == 0,
              std::string(phase) + ": glm_mla_decode_sdpa::counts polluted");
        check(glm::absorb_bf16_rows_counts.total_calls == 0 &&
              glm::absorb_bf16_rows_counts.key_calls == 0 &&
              glm::absorb_bf16_rows_counts.value_calls == 0,
              std::string(phase) + ": absorb_bf16_rows_counts polluted");
    };
    check_zero_counters("after load prewarm");

    // Second prewarm call must be idempotent and build zero new pipelines.
    glm::prewarm_decode(model.weights);
    glm_mtp::prewarm_pair(model.weights);
    mx::synchronize();
    check(glm::prewarm_counts.runs == 1 && glm::prewarm_counts.failures == 0,
          "second prewarm_decode must stay idempotent");
    check(pipeline_counter::take().empty(),
          "second prewarm call must build zero new pipelines");
    check_zero_counters("after second prewarm");

    auto embed = [&](std::span<const uint32_t> ids) {
        Array idx(ids.data(), {static_cast<int>(ids.size())}, mx::uint32);
        return mx::take(*model.embed_table, idx, 0);
    };

    std::vector<std::string> built;
    const auto collect = [&](const std::string& step) {
        for (const auto& name : pipeline_counter::take()) {
            built.push_back(step + " built " + name);
        }
    };

    // 0. Cover 6-bit and non-batched N=512 shapes at r=6 and r=8 in row_exact_qmv prewarm.
    {
        Weights w6;
        w6.defaults = {64, 4};
        std::mt19937 rng6(20261225u);
        const std::string p3 = glm::layer_name(3);
        add_q_proj(w6, rng6, p3 + ".self_attn.kv_a_proj_with_mqa", 512, glm::hidden, 4, 64);
        add_q_proj(w6, rng6, p3 + ".mlp.shared_experts.gate_proj", glm_decode_moe::intermediate,
                   glm::hidden, 6, 64);
        add_q_proj(w6, rng6, p3 + ".mlp.shared_experts.down_proj", 512,
                   glm_decode_moe::intermediate, 6, 64);
        glm_mtp::detail::prewarm_batch_shapes(w6);
        mx::synchronize();
        (void)pipeline_counter::take();
        const std::array<std::tuple<std::string, int, int, int>, 3> extra_shapes{{
            {p3 + ".self_attn.kv_a_proj_with_mqa", glm::hidden, 64, 4},
            {p3 + ".mlp.shared_experts.gate_proj", glm::hidden, 64, 6},
            {p3 + ".mlp.shared_experts.down_proj", glm_decode_moe::intermediate, 64, 6},
        }};
        for (int r : {2, 3, 4, 6, 8}) {
            for (const auto& [name, k, group, bits] : extra_shapes) {
                const auto x = glm_proj::random_rows({r, k}, 0x71000000u + r);
                mx::eval(x);
                (void)pipeline_counter::take();
                auto y = row_exact_qmv::project(
                    x, w6.get(name + ".weight"), w6.get(name + ".scales"),
                    w6.get(name + ".biases"), group, bits);
                check(y.has_value(), "row_exact_qmv must accept " + name);
                mx::eval(*y);
                mx::synchronize();
                collect("row_exact_qmv " + name + " b" + std::to_string(bits) +
                        " r=" + std::to_string(r));
            }
        }
    }

    // 1. Held Rows::append across <64K and >=64K element counts, BF16 and promoted FP32,
    //    appending 1 row and 2 rows.
    const auto test_held_append = [&](const std::string& label, int cols, int initial_rows,
                                      int max_cap, bool promote_f32, int append_rows) {
        glm::Rows rows(max_cap);
        const Array seed = mx::ones({initial_rows, cols}, mx::bfloat16);
        const Array add = mx::ones({append_rows, cols}, mx::bfloat16);
        mx::eval(seed, add);
        rows.append(seed);
        mx::eval(*rows.storage());
        if (promote_f32) {
            mx::eval(rows.float32_active(true));
        }
        mx::synchronize();
        (void)pipeline_counter::take();

        const Array held = *rows.storage();
        const void* const before_ptr = held.buffer().raw_ptr();
        rows.append(add);
        mx::eval(*rows.storage());
        mx::synchronize();
        check(rows.storage()->buffer().raw_ptr() != before_ptr,
              "append to held " + label + " must copy buffer");
        collect("held Rows::append " + label);
    };

    // latent (cols=512): cap 64 -> 32,768 (<65536), cap 256 -> 131,072 (>=65536).
    for (int add_rows : {1, 2}) {
        test_held_append("latent_small_bf16_r" + std::to_string(add_rows),
                         glm::rank, 16, 64, false, add_rows);
        test_held_append("latent_large_bf16_r" + std::to_string(add_rows),
                         glm::rank, 16, 256, false, add_rows);
        // pools (cols=128): cap 64 -> 8,192 (<=65536), cap 1024 -> 131,072 (>65536).
        test_held_append("pools_small_bf16_r" + std::to_string(add_rows),
                         glm::index_dim, 16, 64, false, add_rows);
        test_held_append("pools_large_bf16_r" + std::to_string(add_rows),
                         glm::index_dim, 16, 1024, false, add_rows);
        test_held_append("pools_small_fp32_r" + std::to_string(add_rows),
                         glm::index_dim, 16, 64, true, add_rows);
        test_held_append("pools_large_fp32_r" + std::to_string(add_rows),
                         glm::index_dim, 16, 1024, true, add_rows);
    }

    // 2. W=4 -> 3 -> 2 -> 1 narrowing for both dense (pos=128) and sparse (pos=2052, BF16 & FP32 pools),
    //    covering verify_mtp2_batch, plain batch_decode + observe_cohort, W=1 forward + draft, and held KV.
    constexpr int context = 4096;
    struct ContextCase {
        const char* name;
        int start_pos;
        bool promote_pools;
    };
    const std::array context_cases{
        ContextCase{"dense_bf16", 128, false},
        ContextCase{"sparse_bf16", 2052, false},
        ContextCase{"sparse_fp32", 2052, true},
    };

    for (const auto& cc : context_cases) {
        std::vector<LaneBundle> lanes;
        lanes.reserve(4);
        std::array<uint32_t, 4> tok0{11, 22, 33, 44};
        std::array<uint32_t, 4> draft1{12, 23, 34, 45};
        std::array<int, 4> pos{cc.start_pos, cc.start_pos, cc.start_pos, cc.start_pos};
        for (int n = 0; n < 4; ++n) {
            lanes.emplace_back(cc.start_pos, context, 20000 + n * 100 + cc.start_pos, tok0[n]);
            if (cc.promote_pools) {
                for (int i = 0; i < glm::layers; ++i) {
                    if (glm::sparse(i) && lanes[n].trunk[i].pools.size() > 0) {
                        mx::eval(lanes[n].trunk[i].pools.float32_active(true));
                    }
                }
                if (lanes[n].state.cache.pools.size() > 0) {
                    mx::eval(lanes[n].state.cache.pools.float32_active(true));
                }
            }
        }
        mx::synchronize();
        (void)pipeline_counter::take();

        auto run_verify = [&](size_t width, bool hold_kv) {
            std::vector<Array> held_refs;
            if (hold_kv) {
                for (size_t n = 0; n < width; ++n) {
                    for (int i = 0; i < glm::layers; ++i) {
                        if (glm::sparse(i)) {
                            if (lanes[n].trunk[i].latent.storage()) {
                                held_refs.push_back(*lanes[n].trunk[i].latent.storage());
                            }
                            if (lanes[n].trunk[i].pools.storage()) {
                                held_refs.push_back(*lanes[n].trunk[i].pools.storage());
                            }
                        }
                    }
                    if (lanes[n].state.cache.latent.storage()) {
                        held_refs.push_back(*lanes[n].state.cache.latent.storage());
                    }
                    if (lanes[n].state.cache.pools.storage()) {
                        held_refs.push_back(*lanes[n].state.cache.pools.storage());
                    }
                }
            }
            std::vector<glm_mtp::BatchVerifyLane> req;
            req.reserve(width);
            for (size_t n = 0; n < width; ++n) {
                req.push_back({lanes[n].trunk, &lanes[n].state, tok0[n], draft1[n],
                               pos[n], context, {}});
            }
            glm_schedule::Decode sched(schedule_flags, 8);
            const auto res = glm_mtp::verify_mtp2_batch(
                model.weights, model.trunk, model.nextn, req, sched, embed);
            mx::synchronize();
            for (size_t n = 0; n < width; ++n) {
                check(res[n].count >= 1,
                      std::string(cc.name) + " verify_mtp2_batch W=" + std::to_string(width) +
                      " lane=" + std::to_string(n) + " returned count=0");
                pos[n] += static_cast<int>(res[n].count);
                tok0[n] = res[n].tokens[res[n].count - 1];
                draft1[n] = res[n].next_draft;
            }
            collect(std::string(cc.name) + " verify_mtp2_batch W=" + std::to_string(width) +
                    (hold_kv ? " held" : ""));
        };

        // Cover accepted in {width, 1, 0} to exercise prime_batch (multi-lane, single-lane, empty)
        // without pre-warming pipelines before pipeline_counter::take().
        {
            const auto saved_lanes = lanes;
            auto probe_lanes = saved_lanes;
            std::vector<glm_mtp::BatchVerifyLane> probe_req;
            probe_req.reserve(4);
            for (size_t n = 0; n < 4; ++n) {
                probe_req.push_back({probe_lanes[n].trunk, &probe_lanes[n].state, tok0[n],
                                     draft1[n], pos[n], context, {}});
            }
            glm_schedule::Decode probe_sched(schedule_flags, 8);
            const auto probe_res = glm_mtp::verify_mtp2_batch(
                model.weights, model.trunk, model.nextn, probe_req, probe_sched, embed);
            mx::synchronize();
            collect(std::string(cc.name) + " prime_batch_probe W=4");
            std::array<uint32_t, 4> greedy{};
            for (size_t n = 0; n < 4; ++n) {
                check(probe_res[n].count >= 1,
                      std::string(cc.name) + " prime_batch probe returned count=0");
                greedy[n] = probe_res[n].tokens[0];
            }
            for (const size_t width : {4u, 3u, 2u}) {
                for (const size_t target_acc : {width, size_t{1}, size_t{0}}) {
                    auto case_lanes = saved_lanes;
                    std::vector<glm_mtp::BatchVerifyLane> req;
                    req.reserve(width);
                    for (size_t n = 0; n < width; ++n) {
                        const uint32_t d1 = n < target_acc
                            ? greedy[n]
                            : static_cast<uint32_t>((greedy[n] + 1) % glm::vocabulary);
                        req.push_back({case_lanes[n].trunk, &case_lanes[n].state, tok0[n],
                                       d1, pos[n], context, {}});
                    }
                    glm_schedule::Decode csched(schedule_flags, 8);
                    const auto res = glm_mtp::verify_mtp2_batch(
                        model.weights, model.trunk, model.nextn, req, csched, embed);
                    mx::synchronize();
                    size_t accepted = 0;
                    for (size_t n = 0; n < width; ++n) {
                        check(res[n].count >= 1,
                              std::string(cc.name) + " prime_batch case returned count=0");
                        if (res[n].count == 2) {
                            ++accepted;
                        }
                    }
                    check(accepted == target_acc,
                          std::string(cc.name) + " W=" + std::to_string(width) +
                          " expected accepted=" + std::to_string(target_acc) +
                          " got " + std::to_string(accepted));
                    collect(std::string(cc.name) + " prime_batch W=" + std::to_string(width) +
                            " acc=" + std::to_string(target_acc));
                }
            }
        }

        auto run_plain_decode = [&](size_t width) {
            if (width > 1) {
                std::vector<std::span<glm::Cache>> caches;
                caches.reserve(width);
                for (size_t n = 0; n < width; ++n) {
                    caches.push_back(lanes[n].trunk);
                }
                auto emb = embed(std::span<const uint32_t>(tok0.data(), width));
                glm_schedule::Decode sched(schedule_flags, 8);
                std::optional<Array> raw_out;
                auto scores = glm::batch_decode(
                    model.weights, model.trunk, caches, emb, sched, &raw_out);
                auto next_tok = mx::astype(mx::argmax(scores, -1), mx::uint32);
                sched.readout(next_tok);
                std::vector<glm_mtp::ObserveView> views;
                views.reserve(width);
                for (size_t n = 0; n < width; ++n) {
                    views.push_back({&lanes[n].state,
                                     mx::slice(*raw_out, {static_cast<int>(n), 0},
                                               {static_cast<int>(n) + 1, glm::hidden}),
                                     mx::slice(emb, {static_cast<int>(n), 0},
                                               {static_cast<int>(n) + 1, glm::hidden}),
                                     tok0[n]});
                }
                glm_mtp::observe_cohort(model.weights, views);
                mx::synchronize();
                const auto* ids = next_tok.data<uint32_t>();
                for (size_t n = 0; n < width; ++n) {
                    tok0[n] = ids[n];
                    pos[n] += 1;
                }
            } else {
                auto emb = embed(std::span<const uint32_t>(tok0.data(), 1));
                glm_schedule::Decode sched(schedule_flags, 8);
                std::optional<Array> raw_out;
                auto last = glm::forward(
                    model.weights, model.trunk, lanes[0].trunk, emb, &sched, true, &raw_out);
                auto scores = model.weights.linear(last, "lm_head");
                auto next_tok = mx::astype(mx::argmax(scores, -1), mx::uint32);
                sched.readout(next_tok);
                glm_mtp::observe(model.weights, lanes[0].state, *raw_out, emb, tok0[0]);
                const uint32_t id = next_tok.item<uint32_t>();
                const glm_schedule::Decode dsched(schedule_flags, 8);
                draft1[0] = glm_mtp::draft(
                    model.weights, model.nextn, lanes[0].state, id,
                    embed(std::span<const uint32_t>(&id, 1)), dsched);
                mx::synchronize();
                tok0[0] = id;
                pos[0] += 1;
            }
            collect(std::string(cc.name) + " plain_decode W=" + std::to_string(width));
        };

        for (const size_t width : {4u, 3u, 2u, 1u}) {
            run_verify(width, false);
            run_verify(width, true);
        }
        for (const size_t width : {4u, 3u, 2u, 1u}) {
            run_plain_decode(width);
        }
    }

    if (!built.empty()) {
        std::fprintf(stderr, "NEW PIPELINES BUILT AT RUNTIME (%zu):\n", built.size());
        for (const auto& entry : built) {
            std::fprintf(stderr, "  %s\n", entry.c_str());
        }
        throw std::runtime_error("narrowing batch or held append built " +
                                 std::to_string(built.size()) + " Metal pipelines");
    }
    std::printf("PASS narrowing_batch_builds_no_pipeline (new_pipelines=0)\n");
}

void test_rotated_shared_moe() {
    namespace gmoe = glm_decode_moe;
    constexpr int kExperts = 16;

    auto make_sign_words = [](int cols, uint32_t seed) {
        std::mt19937 rng(seed);
        std::vector<uint32_t> words(static_cast<size_t>(cols / 32));
        for (auto& w : words) {
            w = rng();
        }
        return words;
    };

    auto make_q = [](std::mt19937& rng, const mx::Shape& shape, int group_size, int bits) {
        mx::Shape wshape = shape;
        const int in_dim = wshape.back();
        wshape.back() = in_dim * bits / 32;
        mx::Shape sshape = shape;
        sshape.back() = in_dim / group_size;
        const int64_t total_words = std::accumulate(wshape.begin(), wshape.end(), int64_t{1},
                                                    std::multiplies<int64_t>{});
        const int64_t total_groups = std::accumulate(sshape.begin(), sshape.end(), int64_t{1},
                                                     std::multiplies<int64_t>{});
        std::vector<uint32_t> packed(static_cast<size_t>(total_words));
        for (auto& w : packed) {
            w = rng();
        }
        const float denom = bits == 4 ? 16384.0f : (bits == 5 ? 32768.0f : 65536.0f);
        const float bias_mul = bits == 4 ? -7.5f : (bits == 5 ? -15.5f : -127.5f);
        std::vector<float> scales(static_cast<size_t>(total_groups));
        std::vector<float> biases(static_cast<size_t>(total_groups));
        for (size_t i = 0; i < scales.size(); ++i) {
            const float s = static_cast<float>(16 + (rng() % 97)) / denom;
            scales[i] = s;
            biases[i] = bias_mul * s;
        }
        auto ow = Array(packed.data(), wshape, mx::uint32);
        auto os = mx::astype(Array(scales.data(), sshape), mx::bfloat16);
        auto ob = mx::astype(Array(biases.data(), sshape), mx::bfloat16);
        mx::eval(ow, os, ob);
        return std::tuple{std::move(ow), std::move(os), std::move(ob)};
    };

    auto add_q = [&](Weights& w, std::mt19937& rng, const std::string& name,
                     const mx::Shape& shape, int group_size, int bits) {
        auto [wt, sc, bi] = make_q(rng, shape, group_size, bits);
        w.tensors.insert_or_assign(name + ".weight", std::move(wt));
        w.tensors.insert_or_assign(name + ".scales", std::move(sc));
        w.tensors.insert_or_assign(name + ".biases", std::move(bi));
        w.overrides.insert_or_assign(name, Quant{group_size, bits});
    };

    struct Cfg {
        const char* tag;
        int gu_group, gu_bits, dn_group, dn_bits, block;
        bool rot_in, rot_dn;
    };
    const std::vector<Cfg> cfgs{
        {"oqh_both_b4b5g128", 128, 4, 128, 5, 256, true, true},
        {"oqh_both_b4b4g64",   64, 4,  64, 4,  64, true, true},
        {"oqh_in_only",       128, 4, 128, 5, 256, true, false},
        {"oqh_dn_only",       128, 4, 128, 5, 256, false, true},
        {"oq4e_plain",         64, 4,  64, 4,  64, false, false},
    };

    const std::string name = glm::layer_name(3) + ".mlp";
    for (size_t ci = 0; ci < cfgs.size(); ++ci) {
        const auto& c = cfgs[ci];
        Weights w;
        std::mt19937 rng(static_cast<uint32_t>(77000 + ci * 100));
        w.tensors.insert_or_assign(name + ".gate.weight",
                                   random_bf16({gmoe::experts, gmoe::width}, 77001 + ci * 100, 0.02f));
        auto bias = mx::astype(
            mx::concatenate({mx::full({kExperts}, 4.0f),
                             mx::zeros({gmoe::experts - kExperts})}, 0),
            mx::bfloat16);
        mx::eval(bias);
        w.tensors.insert_or_assign(name + ".gate.e_score_correction_bias", bias);

        const auto routed = name + ".switch_mlp.";
        const auto shared = name + ".shared_experts.";
        add_q(w, rng, routed + "gate_proj", {kExperts, gmoe::intermediate, gmoe::width},
              c.gu_group, c.gu_bits);
        add_q(w, rng, routed + "up_proj", {kExperts, gmoe::intermediate, gmoe::width},
              c.gu_group, c.gu_bits);
        add_q(w, rng, routed + "down_proj", {kExperts, gmoe::width, gmoe::intermediate},
              c.dn_group, c.dn_bits);
        add_q(w, rng, shared + "gate_proj", {gmoe::intermediate, gmoe::width}, 64, 8);
        add_q(w, rng, shared + "up_proj", {gmoe::intermediate, gmoe::width}, 64, 8);
        add_q(w, rng, shared + "down_proj", {gmoe::width, gmoe::intermediate}, 64, 8);

        const bool rotated = c.rot_in || c.rot_dn;
        if (rotated) {
            w.oqh = std::make_unique<oqh::Topology>();
            if (c.rot_in) {
                auto words = make_sign_words(gmoe::width, static_cast<uint32_t>(77010 + ci));
                w.oqh->add(routed + "gate_proj", c.block, gmoe::width, words.data(), words.size());
                w.oqh->add(routed + "up_proj", c.block, gmoe::width, words.data(), words.size());
            }
            if (c.rot_dn) {
                auto words = make_sign_words(gmoe::intermediate, static_cast<uint32_t>(77020 + ci));
                w.oqh->add(routed + "down_proj", c.block, gmoe::intermediate, words.data(), words.size());
            }
        }

        const auto rot = gmoe::fused_rotation(w, name);
        check(rot.has_value(), std::string(c.tag) + ": fused_rotation failed");
        using flash_decode_moe::projection;
        auto gate = projection(w, routed + "gate_proj", gmoe::width, gmoe::intermediate,
                               c.gu_bits, c.gu_group, kExperts, true);
        auto up = projection(w, routed + "up_proj", gmoe::width, gmoe::intermediate,
                             c.gu_bits, c.gu_group, kExperts, true);
        auto down = projection(w, routed + "down_proj", gmoe::intermediate, gmoe::width,
                               c.dn_bits, c.dn_group, kExperts, true);
        auto sg = projection(w, shared + "gate_proj", gmoe::width, gmoe::intermediate, 8, 64, 0, false);
        auto su = projection(w, shared + "up_proj", gmoe::width, gmoe::intermediate, 8, 64, 0, false);
        auto sd = projection(w, shared + "down_proj", gmoe::intermediate, gmoe::width, 8, 64, 0, false);
        check(gate && up && down && sg && su && sd, std::string(c.tag) + ": projection failed");
        gmoe::Plan plan{*gate, *up, *down, *sg, *su, *sd, c.gu_group, 64,
                        rot->first, rot->second, c.gu_bits, c.dn_bits, c.dn_group, 8, 8, 64};

        check(plan.rotated() == rotated, std::string(c.tag) + ": rotated() mismatch");
        setenv("VESPERFORGE_GLM_DECODE_MOE_ROTATED_SHARED", "0", 1);
        check(plan.fuses_shared(true) == !rotated, std::string(c.tag) + ": ENV=0 fuses_shared mismatch");
        unsetenv("VESPERFORGE_GLM_DECODE_MOE_ROTATED_SHARED");
        check(plan.fuses_shared(true) == true, std::string(c.tag) + ": default fuses_shared must be true");

        const auto& gw = w.get(name + ".gate.weight");
        const auto& bw = w.get(name + ".gate.e_score_correction_bias");

        for (int lanes : {1, 2, 4}) {
            const auto x = random_bf16({lanes, gmoe::width}, 78000 + ci * 10 + lanes);
            auto sc = glm_router::score(x, gw, bw, false);
            auto sel = glm_router::select(sc[0], sc[1]);
            mx::eval(sc[0], sc[1], sel.ids, sel.weights);

            const auto ref_act = gmoe::activate_rows(plan, x, &sel.ids, false).out;
            const auto ref_routed = gmoe::combine_rows(plan, ref_act, sel.ids, sel.weights, false, 2);
            const auto ref_shared = lanes == 1 ? glm::mlp(w, name + ".shared_experts", x)
                                               : glm::batch_shared_expert(w, name, x);
            const auto ref = ref_routed + ref_shared;
            mx::eval(ref);

            for (int dr : {2, 4}) {
                const uint64_t before = gmoe::counts.rotated_shared_layers;
                const auto act = gmoe::activate_rows(plan, x, &sel.ids, true).out;
                const auto out = gmoe::combine_rows(plan, act, sel.ids, sel.weights, true, dr);
                mx::eval(out);
                compare_bits(out, ref,
                             std::string(c.tag) + " W=" + std::to_string(lanes) +
                             " dr=" + std::to_string(dr));
                check(gmoe::counts.rotated_shared_layers == before + (rotated ? 1u : 0u),
                      std::string(c.tag) + ": rotated_shared_layers counter mismatch");
            }
            auto picked = gmoe::activate_rows(plan, x, nullptr, true, &sc[0], &sc[1]);
            const auto out = gmoe::combine_rows(plan, picked.out, *picked.ids, *picked.weights, true, 2);
            mx::eval(out);
            compare_bits(out, ref,
                         std::string(c.tag) + " W=" + std::to_string(lanes) +
                         " selected routes");
        }

        // Production entry points: glm::moe (W=1) and batch_moe_rows (W=2) with ENV=0 vs default.
        {
            const glm_schedule::Decode decode(8, 0);
            gmoe::State state;
            state.plans.get(precision::current().effective(),
                            [&] { return std::optional<gmoe::Plan>(plan); });
            const auto x1 = random_bf16({1, gmoe::width}, 79000 + ci);

            setenv("VESPERFORGE_GLM_DECODE_MOE_ROTATED_SHARED", "0", 1);
            const uint64_t c0 = gmoe::counts.rotated_shared_layers;
            const uint64_t l0 = gmoe::counts.layers;
            const auto out0 = glm::moe(w, name, x1, 3, false, state, &decode);
            mx::eval(out0);
            check(gmoe::counts.rotated_shared_layers == c0,
                  std::string(c.tag) + ": ENV=0 must not increment rotated_shared_layers");
            check(gmoe::counts.layers == l0 + 1u,
                  std::string(c.tag) + ": ENV=0 must still run fused routed MoE");

            unsetenv("VESPERFORGE_GLM_DECODE_MOE_ROTATED_SHARED");
            const uint64_t c1 = gmoe::counts.rotated_shared_layers;
            const uint64_t l1 = gmoe::counts.layers;
            const auto out1 = glm::moe(w, name, x1, 3, false, state, &decode);
            mx::eval(out1);
            check(gmoe::counts.rotated_shared_layers == c1 + (rotated ? 1u : 0u),
                  std::string(c.tag) + ": prod glm::moe counter mismatch");
            check(gmoe::counts.layers == l1 + 1u,
                  std::string(c.tag) + ": prod glm::moe layers counter mismatch");
            compare_bits(out0, out1, std::string(c.tag) + " prod glm::moe ENV=0 vs 1");

            const auto x2 = random_bf16({2, gmoe::width}, 79100 + ci);
            std::vector<gmoe::State> fb_states(2);
            std::vector<gmoe::State*> fb{&fb_states[0], &fb_states[1]};
            setenv("VESPERFORGE_GLM_DECODE_MOE_ROTATED_SHARED", "0", 1);
            const uint64_t bc0 = gmoe::counts.rotated_shared_layers;
            const uint64_t bl0 = gmoe::counts.batched_layers[2];
            const uint64_t sl0 = gmoe::counts.shared_layers[2];
            const auto b0 = glm_mtp::detail::batch_moe_rows(w, name, x2, state, fb, 3, decode);
            mx::eval(b0);
            check(gmoe::counts.rotated_shared_layers == bc0,
                  std::string(c.tag) + ": batch ENV=0 must not increment rotated_shared_layers");
            check(gmoe::counts.batched_layers[2] == bl0 + 1u,
                  std::string(c.tag) + ": batch ENV=0 must still run fused routed MoE");
            check(gmoe::counts.shared_layers[2] == sl0 + (rotated ? 0u : 1u),
                  std::string(c.tag) + ": batch ENV=0 shared_layers counter mismatch");

            unsetenv("VESPERFORGE_GLM_DECODE_MOE_ROTATED_SHARED");
            const uint64_t bc1 = gmoe::counts.rotated_shared_layers;
            const uint64_t bl1 = gmoe::counts.batched_layers[2];
            const uint64_t sl1 = gmoe::counts.shared_layers[2];
            const auto b1 = glm_mtp::detail::batch_moe_rows(w, name, x2, state, fb, 3, decode);
            mx::eval(b1);
            check(gmoe::counts.rotated_shared_layers == bc1 + (rotated ? 1u : 0u),
                  std::string(c.tag) + ": prod batch_moe_rows counter mismatch");
            check(gmoe::counts.batched_layers[2] == bl1 + 1u,
                  std::string(c.tag) + ": prod batch_moe_rows batched_layers counter mismatch");
            check(gmoe::counts.shared_layers[2] == sl1 + 1u,
                  std::string(c.tag) + ": prod batch_moe_rows shared_layers counter mismatch");
            compare_bits(b0, b1, std::string(c.tag) + " prod batch_moe_rows ENV=0 vs 1");

            // Negative fallback: non-BF16 dtype (float32) falls back to stock path.
            const auto xf = random_fp32({1, gmoe::width}, 79200 + ci);
            const uint64_t cf = gmoe::counts.rotated_shared_layers;
            const uint64_t lf = gmoe::counts.layers;
            const auto out_f = glm::moe(w, name, xf, 3, false, state, &decode);
            mx::eval(out_f);
            check(gmoe::counts.rotated_shared_layers == cf,
                  std::string(c.tag) + ": float32 fallback must not increment rotated_shared_layers");
            check(gmoe::counts.layers == lf,
                  std::string(c.tag) + ": float32 fallback must not increment layers");
            check(out_f.shape() == mx::Shape{1, gmoe::width},
                  std::string(c.tag) + ": float32 fallback shape mismatch");
            {
                const float* fp = out_f.data<float>();
                for (int col = 0; col < gmoe::width; ++col) {
                    check(std::isfinite(fp[col]),
                          std::string(c.tag) + ": float32 fallback output non-finite");
                }
            }

            // Negative fallback: CPU device falls back to stock path and matches GPU output at 0 ULP.
            if (ci == 0) {
                struct DeviceGuard {
                    mx::Device saved = mx::default_device();
                    ~DeviceGuard() { mx::set_default_device(saved); }
                } device_guard;
                mx::set_default_device(mx::Device::cpu);
                const glm_schedule::Decode cpu_decode(8, 0);
                const uint64_t cpu_rot_before = gmoe::counts.rotated_shared_layers;
                const uint64_t cpu_layers_before = gmoe::counts.layers;
                const uint64_t cpu_batch_before = gmoe::counts.batched_layers[2];
                const auto cpu_out1 = glm::moe(w, name, x1, 3, false, state, &cpu_decode);
                const auto cpu_ref1 = glm::moe(w, name, x1, 3, false, state, nullptr);
                const auto cpu_b1 =
                    glm_mtp::detail::batch_moe_rows(w, name, x2, state, fb, 3, cpu_decode);
                const auto cpu_ref_b1 =
                    mx::concatenate(
                        {glm::moe(w, name, glm::row_slice(x2, 0, 1), 3, false, state, nullptr, true),
                         glm::moe(w, name, glm::row_slice(x2, 1, 2), 3, false, state, nullptr, true)},
                        0) +
                    glm::batch_shared_expert(w, name, x2);
                mx::eval(cpu_out1, cpu_ref1, cpu_b1, cpu_ref_b1);
                check(gmoe::counts.rotated_shared_layers == cpu_rot_before,
                      "CPU fallback must not increment rotated_shared_layers");
                check(gmoe::counts.layers == cpu_layers_before,
                      "CPU fallback must not increment layers");
                check(gmoe::counts.batched_layers[2] == cpu_batch_before,
                      "CPU fallback must not increment batched_layers");
                compare_bits(cpu_out1, cpu_ref1, "CPU fallback glm::moe vs CPU stock");
                compare_bits(cpu_b1, cpu_ref_b1, "CPU fallback batch_moe_rows vs CPU stock");
                auto check_close = [](const Array& a, const Array& b, const std::string& tag) {
                    const auto af = mx::astype(a, mx::float32);
                    const auto bf = mx::astype(b, mx::float32);
                    const auto rel = mx::sqrt(mx::sum(mx::square(af - bf))) /
                                     mx::maximum(mx::sqrt(mx::sum(mx::square(bf))), Array(1e-6f));
                    mx::eval(rel);
                    check(std::isfinite(rel.item<float>()) && rel.item<float>() < 1e-2f,
                          tag + " relative L2 too large: " + std::to_string(rel.item<float>()));
                };
                check_close(cpu_out1, out1, "CPU fallback glm::moe vs GPU");
                check_close(cpu_b1, b1, "CPU fallback batch_moe_rows vs GPU");
            }
        }

        // Edge cases on the primary rotated b4/b5 g128 bank: lanes=0 (plain and select),
        // strided inputs to activate_rows and combine_rows, and isolated special values
        // (qNaN / +/-Inf / subnormal / +/-0.0) in the slot combine kernel.
        if (ci == 0) {
            const auto x0 = mx::zeros({0, gmoe::width}, mx::bfloat16);
            const auto ids0 = mx::zeros({0, gmoe::top_k}, mx::uint32);
            const auto sc0 = mx::zeros({0, gmoe::top_k}, mx::float32);
            const auto sg0 = mx::zeros({0, gmoe::experts}, mx::float32);
            const auto bi0 = mx::zeros({0, gmoe::experts}, mx::float32);
            const auto a0 = gmoe::activate_rows(plan, x0, &ids0, true);
            const auto a0_sel = gmoe::activate_rows(plan, x0, nullptr, true, &sg0, &bi0);
            const auto c0 = gmoe::combine_rows(plan, a0.out, ids0, sc0, true, 2);
            mx::eval(a0.out, a0_sel.out, *a0_sel.ids, *a0_sel.weights, c0);
            check(c0.shape(0) == 0 && c0.shape(1) == gmoe::width, "lanes=0 output shape mismatch");
            check(a0_sel.out.shape(0) == 0 && a0_sel.ids->shape(0) == 0 &&
                  a0_sel.weights->shape(0) == 0,
                  "lanes=0 select output shape mismatch");

            const auto x4 = random_bf16({4, gmoe::width}, 79300);
            const auto x_strided = mx::slice(x4, {0, 0}, {4, gmoe::width}, {2, 1});
            const auto x_contig = mx::contiguous(x_strided);
            auto s4 = glm_router::score(x4, gw, bw, false);
            auto sel4 = glm_router::select(s4[0], s4[1]);
            auto s_str = glm_router::score(x_contig, gw, bw, false);
            auto sel_str = glm_router::select(s_str[0], s_str[1]);
            mx::eval(sel4.ids, sel4.weights, sel_str.ids, sel_str.weights);
            const auto act_from_strided = gmoe::activate_rows(plan, x_strided, &sel_str.ids, true).out;
            const auto act_from_contig = gmoe::activate_rows(plan, x_contig, &sel_str.ids, true).out;
            const auto out_str = gmoe::combine_rows(plan, act_from_strided, sel_str.ids, sel_str.weights, true, 2);
            const auto out_ctg = gmoe::combine_rows(plan, act_from_contig, sel_str.ids, sel_str.weights, true, 2);
            mx::eval(out_str, out_ctg);
            compare_bits(out_str, out_ctg, "rotated shared strided x vs contiguous");

            // Non-contiguous activated tensor passed directly to combine_rows.
            const auto act4 = gmoe::activate_rows(plan, x4, &sel4.ids, true).out;
            const auto act_strided = mx::slice(act4, {0, 0, 0}, {4, gmoe::top_k + 1, gmoe::intermediate}, {2, 1, 1});
            const auto act_strided_ctg = mx::contiguous(act_strided);
            const auto ids_even = mx::contiguous(mx::slice(sel4.ids, {0, 0}, {4, gmoe::top_k}, {2, 1}));
            const auto wts_even = mx::contiguous(mx::slice(sel4.weights, {0, 0}, {4, gmoe::top_k}, {2, 1}));
            {
                constexpr int dr = 2;
                const auto c_str = gmoe::combine_rows(plan, act_strided, ids_even, wts_even, true, dr);
                const auto c_ctg = gmoe::combine_rows(plan, act_strided_ctg, ids_even, wts_even, true, dr);
                mx::eval(c_str, c_ctg);
                compare_bits(c_str, c_ctg, "rotated shared strided activated dr=" + std::to_string(dr));
            }

            std::vector<float> sp(4 * gmoe::width, 0.0f);
            for (int col = 0; col < gmoe::width; ++col) {
                sp[0 * gmoe::width + col] = std::numeric_limits<float>::quiet_NaN();
                sp[1 * gmoe::width + col] = (col % 2 == 0) ? std::numeric_limits<float>::infinity()
                                                           : -std::numeric_limits<float>::infinity();
                sp[2 * gmoe::width + col] = (col % 2 == 0) ? 1e-40f : -1e-40f;
                sp[3 * gmoe::width + col] = (col % 2 == 0) ? 0.0f : -0.0f;
            }
            const auto x_sp = mx::astype(Array(sp.data(), {4, gmoe::width}, mx::float32), mx::bfloat16);
            std::vector<uint32_t> id_vec(4 * gmoe::top_k);
            std::vector<float> wt_vec(4 * gmoe::top_k, 0.3125f);
            for (int r = 0; r < 4; ++r) {
                for (int k = 0; k < gmoe::top_k; ++k) {
                    id_vec[r * gmoe::top_k + k] = static_cast<uint32_t>((r + k) % kExperts);
                }
            }
            const Array ids_sp(id_vec.data(), {4, gmoe::top_k}, mx::uint32);
            const Array wts_sp(wt_vec.data(), {4, gmoe::top_k}, mx::float32);
            mx::eval(x_sp, ids_sp, wts_sp);

            const auto ref_sp = gmoe::combine_rows(
                                    plan, gmoe::activate_rows(plan, x_sp, &ids_sp, false).out,
                                    ids_sp, wts_sp, false, 2) +
                                glm::batch_shared_expert(w, name, x_sp);
            const auto act_sp = gmoe::activate_rows(plan, x_sp, &ids_sp, true).out;
            {
                constexpr int dr = 2;
                const auto fused_sp = gmoe::combine_rows(plan, act_sp, ids_sp, wts_sp, true, dr);
                mx::eval(ref_sp, fused_sp);
                compare_bits(fused_sp, ref_sp,
                             "rotated shared isolated special values dr=" + std::to_string(dr));
                for (int r : {2, 3}) {
                    auto rf = mx::astype(mx::slice(fused_sp, {r, 0}, {r + 1, gmoe::width}), mx::float32);
                    mx::eval(rf);
                    const float* p = rf.data<float>();
                    for (int col = 0; col < gmoe::width; ++col) {
                        check(std::isfinite(p[col]),
                              "rotated shared special row " + std::to_string(r) +
                              " dr=" + std::to_string(dr) + " non-finite");
                    }
                }
            }
        }
    }
    unsetenv("VESPERFORGE_GLM_DECODE_MOE_ROTATED_SHARED");
    mx::clear_cache();
    std::printf("PASS rotated_shared_moe (0 ULP, counters, special values, fallbacks)\n");
}

void test_mla_absorb_bf16_rows() {
    unsetenv("VESPERFORGE_GLM_ABSORB_BF16_ROWS");
    glm::purge_tls_caches();

    // (a) 1D flat slice with offset()==4u and uintptr_t%16u==4u + counter +1 + ENV=0 0-ULP.
    auto make_4b_aligned = [](mx::Shape shape, uint64_t seed) {
        int total = 1;
        for (int d : shape) {
            total *= d;
        }
        auto flat = mx::astype(
            mx::random::normal({total + 2}, mx::float32, 0.f, 1.f, mx::random::key(seed)),
            mx::bfloat16);
        auto view = mx::reshape(mx::slice(flat, {2}, {total + 2}), shape);
        mx::eval(view);
        const auto addr = reinterpret_cast<std::uintptr_t>(view.data<mx::bfloat16_t>());
        check(view.flags().row_contiguous && view.offset() == 4u && (addr % 16u) == 4u,
              "4B-aligned fixture must satisfy row_contiguous && offset()==4u && uintptr_t%16u==4u");
        return view;
    };

    const auto key_w_4b = make_4b_aligned({glm::heads, glm::q_dim, glm::rank}, 0x61627301u);
    const auto val_w_4b = make_4b_aligned({glm::heads, glm::q_dim, glm::rank}, 0x61627302u);
    for (int r : {2, 3, 4, 6, 8}) {
        const auto q_4b = make_4b_aligned({r, glm::heads, glm::q_dim}, 0x61627310u + r);
        const auto a_4b = make_4b_aligned({r, glm::heads, glm::rank}, 0x61627320u + r);

        const uint64_t k_before = glm::absorb_bf16_rows_counts.key_calls;
        const uint64_t v_before = glm::absorb_bf16_rows_counts.value_calls;
        const uint64_t t_before = glm::absorb_bf16_rows_counts.total_calls;
        auto opt_k = glm::mla_absorb_bf16_rows(q_4b, key_w_4b, false);
        check(opt_k.has_value(), "mla_absorb_bf16_rows key must accept 4B-aligned R=" + std::to_string(r));
        check(glm::absorb_bf16_rows_counts.key_calls == k_before + 1 &&
              glm::absorb_bf16_rows_counts.total_calls == t_before + 1,
              "mla_absorb_bf16_rows key counter must increment by 1");
        auto opt_v = glm::mla_absorb_bf16_rows(a_4b, val_w_4b, true);
        check(opt_v.has_value(), "mla_absorb_bf16_rows value must accept 4B-aligned R=" + std::to_string(r));
        check(glm::absorb_bf16_rows_counts.value_calls == v_before + 1 &&
              glm::absorb_bf16_rows_counts.total_calls == t_before + 2,
              "mla_absorb_bf16_rows value counter must increment by 1");

        setenv("VESPERFORGE_GLM_ABSORB_BF16_ROWS", "0", 1);
        check(!glm::mla_absorb_bf16_rows(q_4b, key_w_4b, false).has_value(),
              "ENV=0 must disable key mla_absorb_bf16_rows");
        check(!glm::mla_absorb_bf16_rows(a_4b, val_w_4b, true).has_value(),
              "ENV=0 must disable value mla_absorb_bf16_rows");
        check(glm::absorb_bf16_rows_counts.total_calls == t_before + 2,
              "ENV=0 must not increment counters");
        unsetenv("VESPERFORGE_GLM_ABSORB_BF16_ROWS");

        auto ref_k = mx::reshape(
            mx::matmul(mx::reshape(q_4b, {r, glm::heads, 1, glm::q_dim}), key_w_4b),
            {r, glm::heads, glm::rank});
        auto ref_v = mx::reshape(
            mx::matmul(mx::reshape(a_4b, {r, glm::heads, 1, glm::rank}),
                       mx::swapaxes(val_w_4b, -1, -2)),
            {r, glm::heads * glm::q_dim});
        mx::eval(*opt_k, *opt_v, ref_k, ref_v);
        compare_bits(*opt_k, ref_k, "mla_absorb_bf16_rows 4B-aligned key R=" + std::to_string(r));
        compare_bits(*opt_v, ref_v, "mla_absorb_bf16_rows 4B-aligned val R=" + std::to_string(r));
    }

    // (b) R==0, R==1, R==9, dtype and shape guards.
    const uint64_t guard_before = glm::absorb_bf16_rows_counts.total_calls;
    for (int bad_r : {0, 1, 9}) {
        auto q_bad = mx::zeros({bad_r, glm::heads, glm::q_dim}, mx::bfloat16);
        auto a_bad = mx::zeros({bad_r, glm::heads, glm::rank}, mx::bfloat16);
        check(!glm::mla_absorb_bf16_rows(q_bad, key_w_4b, false).has_value(),
              "key must reject R=" + std::to_string(bad_r));
        check(!glm::mla_absorb_bf16_rows(a_bad, val_w_4b, true).has_value(),
              "value must reject R=" + std::to_string(bad_r));
    }
    check(!glm::mla_absorb_bf16_rows(mx::zeros({4, glm::heads, glm::q_dim}, mx::float32),
                                     key_w_4b, false).has_value(),
          "must reject float32 input");
    check(!glm::mla_absorb_bf16_rows(mx::zeros({4, glm::heads, glm::q_dim}, mx::bfloat16),
                                     mx::zeros({glm::heads, glm::q_dim, 256}, mx::bfloat16),
                                     false).has_value(),
          "must reject non-512 rank weight");
    check(glm::absorb_bf16_rows_counts.total_calls == guard_before,
          "rejected calls must not increment counters");

    // (c) Row isolation with qNaN, +Inf, -Inf, 0x0001 (subnormal), -0.0, and finite row.
    auto fill_special_rows = [](int inner_dim, uint64_t seed) {
        constexpr int R = 6;
        auto base = mx::astype(
            mx::random::normal({R, glm::heads, inner_dim}, mx::float32, 0.f, 0.5f, mx::random::key(seed)),
            mx::bfloat16);
        mx::eval(base);
        std::vector<uint16_t> bits(base.size());
        std::memcpy(bits.data(), base.data<uint16_t>(), bits.size() * sizeof(uint16_t));
        const size_t row_elems = static_cast<size_t>(glm::heads) * static_cast<size_t>(inner_dim);
        std::fill_n(bits.data() + 0 * row_elems, row_elems, uint16_t{0x7fc0});  // qNaN
        std::fill_n(bits.data() + 1 * row_elems, row_elems, uint16_t{0x7f80});  // +Inf
        std::fill_n(bits.data() + 2 * row_elems, row_elems, uint16_t{0xff80});  // -Inf
        std::fill_n(bits.data() + 3 * row_elems, row_elems, uint16_t{0x0001});  // min subnormal
        std::fill_n(bits.data() + 4 * row_elems, row_elems, uint16_t{0x8000});  // -0.0
        auto raw = Array(bits.data(), {R, glm::heads, inner_dim}, mx::uint16);
        auto out = mx::view(raw, mx::bfloat16);
        mx::eval(out);
        return out;
    };
    const auto q_sp = fill_special_rows(glm::q_dim, 0x61627330u);
    const auto a_sp = fill_special_rows(glm::rank, 0x61627331u);
    auto opt_ksp = glm::mla_absorb_bf16_rows(q_sp, key_w_4b, false);
    auto opt_vsp = glm::mla_absorb_bf16_rows(a_sp, val_w_4b, true);
    check(opt_ksp.has_value() && opt_vsp.has_value(), "special-value rows must dispatch");
    auto ref_ksp = mx::reshape(
        mx::matmul(mx::reshape(q_sp, {6, glm::heads, 1, glm::q_dim}), key_w_4b),
        {6, glm::heads, glm::rank});
    auto ref_vsp = mx::reshape(
        mx::matmul(mx::reshape(a_sp, {6, glm::heads, 1, glm::rank}),
                   mx::swapaxes(val_w_4b, -1, -2)),
        {6, glm::heads * glm::q_dim});
    mx::eval(*opt_ksp, *opt_vsp, ref_ksp, ref_vsp);
    for (int r : {3, 4, 5}) {
        compare_bits(mx::slice(*opt_ksp, {r, 0, 0}, {r + 1, glm::heads, glm::rank}),
                     mx::slice(ref_ksp, {r, 0, 0}, {r + 1, glm::heads, glm::rank}),
                     "special key row " + std::to_string(r));
        compare_bits(mx::slice(*opt_vsp, {r, 0}, {r + 1, glm::heads * glm::q_dim}),
                     mx::slice(ref_vsp, {r, 0}, {r + 1, glm::heads * glm::q_dim}),
                     "special val row " + std::to_string(r));
    }
    auto k_row5 = mx::astype(mx::slice(*opt_ksp, {5, 0, 0}, {6, glm::heads, glm::rank}), mx::float32);
    auto v_row5 = mx::astype(mx::slice(*opt_vsp, {5, 0}, {6, glm::heads * glm::q_dim}), mx::float32);
    mx::eval(k_row5, v_row5);
    for (size_t i = 0; i < k_row5.size(); ++i) {
        check(std::isfinite(k_row5.data<float>()[i]), "key finite row 5 contaminated");
    }
    for (size_t i = 0; i < v_row5.size(); ++i) {
        check(std::isfinite(v_row5.data<float>()[i]), "val finite row 5 contaminated");
    }
    // Verify row 0 stays NaN.
    auto k_row0 = mx::astype(mx::slice(*opt_ksp, {0, 0, 0}, {1, glm::heads, glm::rank}), mx::float32);
    auto v_row0 = mx::astype(mx::slice(*opt_vsp, {0, 0}, {1, glm::heads * glm::q_dim}), mx::float32);
    mx::eval(k_row0, v_row0);
    for (size_t i = 0; i < k_row0.size(); ++i) {
        check(std::isnan(k_row0.data<float>()[i]), "key qNaN row 0 lost NaN");
    }
    for (size_t i = 0; i < v_row0.size(); ++i) {
        check(std::isnan(v_row0.data<float>()[i]), "val qNaN row 0 lost NaN");
    }

    // (d) CPU negative test + purge_tls_caches reset.
    glm::absorb_bf16_rows_qualified_cache()[0] = true;
    glm::absorb_bf16_rows_qualified_cache()[1] = true;
    glm::purge_tls_caches();
    check(!glm::absorb_bf16_rows_qualified_cache()[0].has_value() &&
          !glm::absorb_bf16_rows_qualified_cache()[1].has_value(),
          "purge_tls_caches must clear absorb_bf16_rows_qualified_cache");
    {
        mx::set_default_device(mx::Device::cpu);
        const uint64_t cpu_before = glm::absorb_bf16_rows_counts.total_calls;
        auto q_cpu = mx::zeros({4, glm::heads, glm::q_dim}, mx::bfloat16);
        auto a_cpu = mx::zeros({4, glm::heads, glm::rank}, mx::bfloat16);
        auto w_cpu = mx::zeros({glm::heads, glm::q_dim, glm::rank}, mx::bfloat16);
        check(!glm::mla_absorb_bf16_rows(q_cpu, w_cpu, false).has_value(),
              "CPU device must reject key mla_absorb_bf16_rows");
        check(!glm::mla_absorb_bf16_rows(a_cpu, w_cpu, true).has_value(),
              "CPU device must reject value mla_absorb_bf16_rows");
        check(glm::absorb_bf16_rows_counts.total_calls == cpu_before,
              "CPU fallback must not increment counters");
        mx::set_default_device(mx::Device::gpu);
    }

    mx::clear_cache();
    std::printf("PASS mla_absorb_bf16_rows (4B-aligned 0 ULP, guards, special-row isolation, CPU fallback)\n");
}

void test_router_and_hc_tiled_mechanical() {
    auto make_4b_aligned_bf16 = [](mx::Shape shape, uint64_t seed) {
        int total = 1;
        for (int d : shape) {
            total *= d;
        }
        auto flat = mx::astype(
            mx::random::normal({total + 2}, mx::float32, 0.f, 0.5f, mx::random::key(seed)),
            mx::bfloat16);
        auto view = mx::reshape(mx::slice(flat, {2}, {total + 2}), shape);
        mx::eval(view);
        const auto addr = reinterpret_cast<std::uintptr_t>(view.data<mx::bfloat16_t>());
        check(view.flags().row_contiguous && view.offset() == 4u && (addr % 16u) == 4u,
              "4B-aligned BF16 fixture must satisfy row_contiguous && offset()==4u && uintptr_t%16u==4u");
        return view;
    };
    auto make_4b_aligned_fp32 = [](mx::Shape shape, uint64_t seed) {
        int total = 1;
        for (int d : shape) {
            total *= d;
        }
        auto flat = mx::random::normal({total + 1}, mx::float32, 0.f, 0.05f, mx::random::key(seed));
        auto view = mx::reshape(mx::slice(flat, {1}, {total + 1}), shape);
        mx::eval(view);
        const auto addr = reinterpret_cast<std::uintptr_t>(view.data<float>());
        check(view.flags().row_contiguous && view.offset() == 4u && (addr % 16u) == 4u,
              "4B-aligned FP32 fixture must satisfy row_contiguous && offset()==4u && uintptr_t%16u==4u");
        return view;
    };

    // (a) Width-3 router default-enabled and supports rows 1..8, rejects 0 and 9.
    check(glm_router::enabled(3), "W=3 router must be enabled by default");
    const auto gate_f32_4b = make_4b_aligned_fp32({glm_router::experts, glm_router::hidden}, 0x63363901u);
    const auto gate_bf16_4b = make_4b_aligned_bf16({glm_router::experts, glm_router::hidden}, 0x63363902u);
    const auto bias_f32_4b = make_4b_aligned_fp32({glm_router::experts}, 0x63363903u);
    check(!glm_router::supports(mx::zeros({0, glm_router::hidden}, mx::bfloat16), gate_f32_4b, bias_f32_4b),
          "router must reject rows=0");
    check(!glm_router::supports(mx::zeros({9, glm_router::hidden}, mx::bfloat16), gate_f32_4b, bias_f32_4b),
          "router must reject rows=9");

    // (b) True 4B 1D-slice alignment + 0-ULP for router (rows 2,3,4,5,6,7,8) and mHC (rows 2,3,4,6,8).
    const auto fn_f32_4b = make_4b_aligned_fp32({glm_hc_decode::mixes, glm_hc_decode::width}, 0x63363910u);
    const auto fn_bf16_4b = make_4b_aligned_bf16({glm_hc_decode::mixes, glm_hc_decode::width}, 0x63363911u);
    for (int rows : {2, 3, 4, 5, 6, 7, 8}) {
        const auto x_4b = make_4b_aligned_bf16({rows, glm_router::hidden}, 0x63363920u + rows);
        check(glm_router::supports(x_4b, gate_f32_4b, bias_f32_4b),
              "router must support rows=" + std::to_string(rows));
        for (const auto& gate_w : {gate_f32_4b, gate_bf16_4b}) {
            auto scores = glm_router::score(x_4b, gate_w, bias_f32_4b, true);
            auto sel = glm_router::select(scores[0], scores[1]);
            const auto diffs = glm_router::compare(x_4b, gate_w, bias_f32_4b, scores, sel);
            uint64_t total = 0;
            for (auto d : diffs) total += d;
            check(total == 0, "4B-aligned router 0-ULP mismatch at rows=" + std::to_string(rows));
        }
    }
    for (int rows : {2, 3, 4, 6, 8}) {
        const auto res_4b = make_4b_aligned_bf16({rows, glm_hc_mix::streams, glm_hc_mix::hidden},
                                                 0x63363940u + rows);
        const auto y_4b = make_4b_aligned_bf16({rows, glm_hc_mix::hidden}, 0x63363950u + rows);
        const auto post_4b = make_4b_aligned_fp32({rows, glm_hc_mix::streams}, 0x63363960u + rows);
        const auto comb_4b = mx::abs(make_4b_aligned_fp32({rows, glm_hc_mix::streams, glm_hc_mix::streams},
                                                          0x63363970u + rows));
        mx::eval(comb_4b);
        for (const auto& fn_w : {fn_f32_4b, fn_bf16_4b}) {
            auto got_mix = glm_hc_mix::dispatch_project(res_4b, fn_w, glm::eps);
            std::vector<Array> ref_mix_rows;
            ref_mix_rows.reserve(rows);
            for (int r = 0; r < rows; ++r) {
                auto row = mx::slice(res_4b, {r, 0, 0}, {r + 1, glm_hc_mix::streams, glm_hc_mix::hidden});
                ref_mix_rows.push_back(glm_hc_mix::dispatch_project(row, fn_w, glm::eps));
            }
            auto ref_mix = mx::concatenate(std::move(ref_mix_rows), 0);
            mx::eval(got_mix, ref_mix);
            compare_bits(got_mix, ref_mix, "4B-aligned hc_mix 0-ULP rows=" + std::to_string(rows));

            glm_hc_decode::Pending p{y_4b, res_4b, post_4b, comb_4b};
            Array got_h = res_4b;
            auto got_fold = glm_hc_decode::fold_mix(p, fn_w, glm::eps, 0, 0,
                                                    glm_hc_decode::default_columns, &got_h);
            std::vector<Array> ref_f_rows, ref_h_rows;
            for (int r = 0; r < rows; ++r) {
                glm_hc_decode::Pending pr{
                    mx::slice(y_4b, {r, 0}, {r + 1, glm_hc_mix::hidden}),
                    mx::slice(res_4b, {r, 0, 0}, {r + 1, glm_hc_mix::streams, glm_hc_mix::hidden}),
                    mx::slice(post_4b, {r, 0}, {r + 1, glm_hc_mix::streams}),
                    mx::slice(comb_4b, {r, 0, 0}, {r + 1, glm_hc_mix::streams, glm_hc_mix::streams}),
                };
                Array rh = pr.residual;
                ref_f_rows.push_back(glm_hc_decode::fold_mix(pr, fn_w, glm::eps, 0, 0,
                                                             glm_hc_decode::default_columns, &rh));
                ref_h_rows.push_back(std::move(rh));
            }
            auto ref_fold = mx::concatenate(std::move(ref_f_rows), 0);
            auto ref_h = mx::concatenate(std::move(ref_h_rows), 0);
            mx::eval(got_fold, got_h, ref_fold, ref_h);
            compare_bits(got_fold, ref_fold, "4B-aligned fold_mix scores 0-ULP rows=" + std::to_string(rows));
            compare_bits(got_h, ref_h, "4B-aligned fold_mix residual 0-ULP rows=" + std::to_string(rows));
        }
    }

    // (c) Row isolation: poison row 0 with qNaN, row 1 with +Inf/-Inf, keep finite neighbor rows 0-ULP.
    for (int rows : {3, 4, 6, 8}) {
        auto x_iso = random_bf16({rows, glm_router::hidden}, 0x63363980u + rows);
        x_iso = mx::slice_update(
            x_iso, mx::view(mx::full({1, glm_router::hidden}, uint16_t(0x7fc0u), mx::uint16), mx::bfloat16),
            {0, 0}, {1, glm_router::hidden});
        x_iso = mx::slice_update(
            x_iso, mx::view(mx::full({1, glm_router::hidden}, uint16_t(0x7f80u), mx::uint16), mx::bfloat16),
            {1, 0}, {2, glm_router::hidden});
        mx::eval(x_iso);
        auto scores = glm_router::score(x_iso, gate_f32_4b, bias_f32_4b, true);
        mx::eval(scores);
        for (int r = 2; r < rows; ++r) {
            auto row_x = mx::slice(x_iso, {r, 0}, {r + 1, glm_router::hidden});
            auto ref = glm_router::stock(row_x, gate_f32_4b, bias_f32_4b);
            auto got_raw = mx::slice(scores[2], {r, 0}, {r + 1, glm_router::experts});
            auto got_sig = mx::slice(scores[0], {r, 0}, {r + 1, glm_router::experts});
            auto got_bia = mx::slice(scores[1], {r, 0}, {r + 1, glm_router::experts});
            mx::eval(got_raw, got_sig, got_bia, ref.raw, ref.sigmoid, ref.biased);
            check(mx::all(mx::isfinite(got_raw)).item<bool>() &&
                  mx::all(mx::isfinite(got_sig)).item<bool>(),
                  "router finite neighbor row contaminated by qNaN/Inf at rows=" + std::to_string(rows));
            compare_bits(got_raw, ref.raw, "router qNaN-isolated raw rows=" + std::to_string(rows));
            compare_bits(got_sig, ref.sigmoid, "router qNaN-isolated sig rows=" + std::to_string(rows));
            compare_bits(got_bia, ref.biased, "router qNaN-isolated biased rows=" + std::to_string(rows));
        }

        auto res_iso = random_bf16({rows, glm_hc_mix::streams, glm_hc_mix::hidden}, 0x63363990u + rows);
        res_iso = mx::slice_update(
            res_iso,
            mx::view(mx::full({1, glm_hc_mix::streams, glm_hc_mix::hidden}, uint16_t(0x7fc0u), mx::uint16),
                     mx::bfloat16),
            {0, 0, 0}, {1, glm_hc_mix::streams, glm_hc_mix::hidden});
        res_iso = mx::slice_update(
            res_iso,
            mx::view(mx::full({1, glm_hc_mix::streams, glm_hc_mix::hidden}, uint16_t(0xff80u), mx::uint16),
                     mx::bfloat16),
            {1, 0, 0}, {2, glm_hc_mix::streams, glm_hc_mix::hidden});
        mx::eval(res_iso);
        auto mix_iso = glm_hc_mix::dispatch_project(res_iso, fn_f32_4b, glm::eps);
        mx::eval(mix_iso);
        for (int r = 2; r < rows; ++r) {
            auto row_res = mx::slice(res_iso, {r, 0, 0}, {r + 1, glm_hc_mix::streams, glm_hc_mix::hidden});
            auto ref_m = glm_hc_mix::dispatch_project(row_res, fn_f32_4b, glm::eps);
            auto got_m = mx::slice(mix_iso, {r, 0}, {r + 1, glm_hc_mix::outputs});
            mx::eval(got_m, ref_m);
            check(mx::all(mx::isfinite(got_m)).item<bool>(),
                  "hc_mix finite neighbor row contaminated by qNaN/Inf at rows=" + std::to_string(rows));
            compare_bits(got_m, ref_m, "hc_mix qNaN-isolated rows=" + std::to_string(rows));
        }
    }

    // (d) Physical qNaN allocator pool reuse without clear_cache after release.
    {
        mx::synchronize();
        mx::clear_cache();
        {
            std::vector<Array> poison;
            for (int i = 0; i < 8; ++i) {
                auto p1 = mx::view(mx::full({8, glm_router::experts}, uint32_t(0x7fc00000u), mx::uint32),
                                   mx::float32);
                auto p2 = mx::view(mx::full({8, glm_hc_mix::outputs}, uint32_t(0x7fc00000u), mx::uint32),
                                   mx::float32);
                mx::eval(p1, p2);
                poison.push_back(std::move(p1));
                poison.push_back(std::move(p2));
            }
            mx::synchronize();
        }
        auto x8 = random_bf16({8, glm_router::hidden}, 0x633639a0u);
        auto res8 = random_bf16({8, glm_hc_mix::streams, glm_hc_mix::hidden}, 0x633639a1u);
        mx::eval(x8, res8);
        auto s8 = glm_router::score(x8, gate_f32_4b, bias_f32_4b, true);
        auto sel8 = glm_router::select(s8[0], s8[1]);
        const auto diffs = glm_router::compare(x8, gate_f32_4b, bias_f32_4b, s8, sel8);
        uint64_t total = 0;
        for (auto d : diffs) total += d;
        check(total == 0, "router qNaN pool reuse must match stock 0-ULP");
        auto m8 = glm_hc_mix::dispatch_project(res8, fn_f32_4b, glm::eps);
        std::vector<Array> ref_m8;
        for (int r = 0; r < 8; ++r) {
            ref_m8.push_back(glm_hc_mix::dispatch_project(
                mx::slice(res8, {r, 0, 0}, {r + 1, glm_hc_mix::streams, glm_hc_mix::hidden}),
                fn_f32_4b, glm::eps));
        }
        auto ref_m8_cat = mx::concatenate(std::move(ref_m8), 0);
        mx::eval(m8, ref_m8_cat);
        compare_bits(m8, ref_m8_cat, "hc_mix qNaN pool reuse must match 0-ULP");
    }

    mx::clear_cache();
    std::printf("PASS router_and_hc_tiled_mechanical (4B-aligned, W=3, qNaN isolation, qNaN pool)\n");
}

void test_append_pools_and_mixed_mla_mechanical() {
    auto make_4b_aligned_bf16 = [](mx::Shape shape, uint64_t seed) {
        int total = 1;
        for (int d : shape) {
            total *= d;
        }
        auto base = random_bf16({total + 4}, seed, 0.5f);
        mx::eval(base);
        auto sliced = mx::slice(base, {2}, {2 + total});
        auto reshaped = mx::reshape(sliced, shape);
        mx::eval(reshaped);
        check(reshaped.offset() == 4u && (reshaped.offset() % 16u) == 4u,
              "expected 4B-aligned BF16 slice (offset==4u && offset%16==4)");
        return reshaped;
    };

    constexpr int layer = 3;
    const auto prefix = glm::layer_name(layer) + ".self_attn.";
    const auto indexer = prefix + "indexer";
    Weights w;
    w.defaults = {64, 4};
    std::mt19937 rng(20261227u);
    add_mla_weights(w, rng, glm::layer_name(layer), 5100);
    // Replace ape with a 4B-aligned BF16 slice to test unaligned 16B pointer handling.
    w.tensors.insert_or_assign(
        indexer + ".index_kpool_compress_ape",
        make_4b_aligned_bf16({glm::pool_width, glm::index_dim}, 0x706f6f01u));

    // (a) 4B-aligned 1D slices across past%4 in {0,1,2,3}, W in {2,3,4}, rpl in {1,2},
    //     plus multi-step advancement and PoolFirstSnapshot rollback parity.
    for (int width : {2, 3, 4}) {
        for (int rpl : {1, 2}) {
            std::vector<glm::Cache> opt_c, ref_c;
            for (int n = 0; n < width; ++n) {
                const int pos = 16 + n;  // covers phases 0, 1, 2, 3
                glm::Cache ca(64), cb(64);
                ca.pools.append(make_4b_aligned_bf16({pos / glm::pool_width, glm::index_dim},
                                                     0x706f6f10u + n));
                cb.pools.append(ca.pools.active());
                if (const int t = pos % glm::pool_width) {
                    ca.keys_tail = make_4b_aligned_bf16({t, glm::index_dim}, 0x706f6f20u + n);
                    ca.gate_tail = make_4b_aligned_bf16({t, glm::index_dim}, 0x706f6f30u + n);
                    cb.keys_tail = ca.keys_tail;
                    cb.gate_tail = ca.gate_tail;
                }
                opt_c.push_back(std::move(ca));
                ref_c.push_back(std::move(cb));
            }
            for (int step = 0; step < 4; ++step) {
                const auto rk = make_4b_aligned_bf16(
                    {width * rpl, glm::index_dim}, 0x706f6f40u + width * 16 + rpl * 4 + step);
                const auto rg = make_4b_aligned_bf16(
                    {width * rpl, glm::index_dim}, 0x706f6f80u + width * 16 + rpl * 4 + step);
                std::vector<glm::Cache*> ptrs;
                for (int n = 0; n < width; ++n) {
                    ptrs.push_back(&opt_c[n]);
                }
                std::vector<glm::PoolFirstSnapshot> opt_snaps(rpl == 2 ? width : 0);
                std::vector<glm::PoolFirstSnapshot> ref_snaps(rpl == 2 ? width : 0);
                const uint64_t hits_before = glm::append_pools_batch_hits.load();
                glm::append_pools_lanes(w, indexer, rk, rg, ptrs, rpl, opt_snaps);
                check(glm::append_pools_batch_hits.load() == hits_before + 1,
                      "4B-aligned append_pools_lanes must hit batch kernel");
                for (int n = 0; n < width; ++n) {
                    const int r0 = n * rpl;
                    glm::append_pools(w, indexer, glm::row_slice(rk, r0, r0 + 1),
                                      glm::row_slice(rg, r0, r0 + 1), ref_c[n]);
                    if (rpl == 2) {
                        ref_snaps[n] = {ref_c[n].pools.size(), ref_c[n].pools.storage().has_value(),
                                        ref_c[n].keys_tail, ref_c[n].gate_tail};
                        glm::append_pools(w, indexer, glm::row_slice(rk, r0 + 1, r0 + 2),
                                          glm::row_slice(rg, r0 + 1, r0 + 2), ref_c[n]);
                    }
                }
                for (int n = 0; n < width; ++n) {
                    const auto tag = "4B pool W=" + std::to_string(width) +
                                     " rpl=" + std::to_string(rpl) +
                                     " step=" + std::to_string(step) +
                                     " lane=" + std::to_string(n);
                    compare_bits(opt_c[n].pools.active(), ref_c[n].pools.active(), tag + " pools");
                    compare_opt_bits(opt_c[n].keys_tail, ref_c[n].keys_tail, tag + " keys_tail");
                    compare_opt_bits(opt_c[n].gate_tail, ref_c[n].gate_tail, tag + " gate_tail");
                    if (rpl == 2) {
                        check(opt_snaps[n].pools_length == ref_snaps[n].pools_length,
                              tag + " first pools_length mismatch");
                        compare_opt_bits(opt_snaps[n].keys_tail, ref_snaps[n].keys_tail,
                                         tag + " first keys_tail");
                        compare_opt_bits(opt_snaps[n].gate_tail, ref_snaps[n].gate_tail,
                                         tag + " first gate_tail");
                    }
                }
            }
        }
    }

    // (b) Draft rejection rollback across all 4 phases past%4 in {0,1,2,3} in batch_mla_pairs,
    //     plus continuing one step after rollback at 0-ULP.
    {
        glm::Parameters params;
        const std::vector<int> positions{2052, 2053, 2054, 2055};
        constexpr int width = 4;
        const int context = 2120;
        const auto x0 = random_bf16({2 * width, glm::hidden}, 0x706f7001u, 0.5f);
        const auto x1 = random_bf16({2 * width, glm::hidden}, 0x706f7002u, 0.5f);
        std::vector<std::vector<glm::Cache>> batch(width), serial(width);
        std::vector<glm_mtp::BatchVerifyLane> lanes;
        for (int n = 0; n < width; ++n) {
            for (int i = 0; i <= layer; ++i) {
                batch[n].emplace_back(context);
                serial[n].emplace_back(context);
            }
            batch[n][layer] = seed_layer_cache(layer, positions[n], context, 0x706f7010u + n);
            serial[n][layer] = seed_layer_cache(layer, positions[n], context, 0x706f7010u + n);
            lanes.push_back({batch[n], nullptr, 0, 0, positions[n], context, {}});
        }
        glm_schedule::Decode schedule(schedule_flags, 8);
        std::vector<glm_mtp::TrunkMark> first(width);
        auto out0 = glm_mtp::detail::batch_mla_pairs(
            w, params, layer, prefix, x0, lanes, first, schedule);
        mx::eval(out0);
        // Roll back all 4 lanes to first[n][layer] (simulating draft rejection on every phase).
        for (int n = 0; n < width; ++n) {
            transaction::restore(batch[n][layer], first[n][layer]);
            // Advance serial by 1 row only (matching rejected draft).
            auto ref_out = glm::mla(w, params, layer, glm::row_slice(x0, 2 * n, 2 * n + 1),
                                    serial[n][layer], schedule.defer_sparse(), 1, true);
            mx::eval(ref_out);
            const auto tag = "rollback phase=" + std::to_string(positions[n] % 4);
            compare_bits(batch[n][layer].latent.active(), serial[n][layer].latent.active(),
                         tag + " latent");
            compare_bits(batch[n][layer].pools.active(), serial[n][layer].pools.active(),
                         tag + " pools");
            compare_opt_bits(batch[n][layer].keys_tail, serial[n][layer].keys_tail,
                             tag + " keys_tail");
            compare_opt_bits(batch[n][layer].gate_tail, serial[n][layer].gate_tail,
                             tag + " gate_tail");
        }
        // Advance one more batched pair step after rollback and verify 0-ULP continuity.
        auto out1 = glm_mtp::detail::batch_mla_pairs(
            w, params, layer, prefix, x1, lanes, first, schedule);
        mx::eval(out1);
        for (int n = 0; n < width; ++n) {
            for (int r = 2 * n; r < 2 * n + 2; ++r) {
                auto ref_r = glm::mla(w, params, layer, glm::row_slice(x1, r, r + 1),
                                      serial[n][layer], schedule.defer_sparse(), 1, true);
                compare_bits(glm::row_slice(out1, r, r + 1), ref_r,
                             "post-rollback out lane=" + std::to_string(n) +
                                 " r=" + std::to_string(r));
            }
            compare_bits(batch[n][layer].pools.active(), serial[n][layer].pools.active(),
                         "post-rollback pools lane=" + std::to_string(n));
            compare_opt_bits(batch[n][layer].keys_tail, serial[n][layer].keys_tail,
                             "post-rollback keys_tail lane=" + std::to_string(n));
            compare_opt_bits(batch[n][layer].gate_tail, serial[n][layer].gate_tail,
                             "post-rollback gate_tail lane=" + std::to_string(n));
        }
    }

    // (c) Mixed-length non-contiguous sparse subset routing ({4096, 512, 8192, 1024} and
    //     {4096, 2047, 8192, 16384}) + VESPERFORGE_GLM_SPARSE_SUBSET_BATCH=0 fallback.
    {
        glm::Parameters params;
        for (const std::vector<int>& positions : {
                 std::vector<int>{4096, 512, 8192, 1024},
                 std::vector<int>{4096, 2047, 8192, 16384},
             }) {
            const int width = static_cast<int>(positions.size());
            const int context = *std::max_element(positions.begin(), positions.end()) + 64;
            const auto x = random_bf16({2 * width, glm::hidden}, 0x706f7100u + positions[1], 0.5f);
            for (bool enable_subset : {true, false}) {
                setenv("VESPERFORGE_GLM_SPARSE_SUBSET_BATCH", enable_subset ? "1" : "0", 1);
                std::vector<std::vector<glm::Cache>> batch(width), serial(width);
                std::vector<glm_mtp::BatchVerifyLane> lanes;
                for (int n = 0; n < width; ++n) {
                    for (int i = 0; i <= layer; ++i) {
                        batch[n].emplace_back(context);
                        serial[n].emplace_back(context);
                    }
                    batch[n][layer] = seed_layer_cache(layer, positions[n], context, 0x706f7120u + n);
                    serial[n][layer] = seed_layer_cache(layer, positions[n], context, 0x706f7120u + n);
                    lanes.push_back({batch[n], nullptr, 0, 0, positions[n], context, {}});
                }
                glm_schedule::Decode schedule(schedule_flags, 8);
                std::vector<glm_mtp::TrunkMark> first(width);
                const uint64_t mixed_before = glm::mla_mixed_sparse_batch_calls;
                const uint64_t sel_before = glm::fast_select_counts.batch_calls;
                auto out = glm_mtp::detail::batch_mla_pairs(
                    w, params, layer, prefix, x, lanes, first, schedule);
                check(glm::mla_mixed_sparse_batch_calls == mixed_before + (enable_subset ? 1u : 0u),
                      "mixed-length sparse subset counter mismatch");
                check(glm::fast_select_counts.batch_calls == sel_before + (enable_subset ? 1u : 0u),
                      "mixed-length select_decode_batch counter mismatch");
                mx::eval(out);
                for (int n = 0; n < width; ++n) {
                    for (int r = 2 * n; r < 2 * n + 2; ++r) {
                        auto ref_r = glm::mla(w, params, layer, glm::row_slice(x, r, r + 1),
                                              serial[n][layer], schedule.defer_sparse(), 1, true);
                        compare_bits(glm::row_slice(out, r, r + 1), ref_r,
                                     "mixed-length out lane=" + std::to_string(n));
                    }
                }
            }
            unsetenv("VESPERFORGE_GLM_SPARSE_SUBSET_BATCH");
        }
    }

    // (d) Cross-lane qNaN / +/-Inf isolation + physical qNaN allocator pool reuse.
    {
        constexpr int width = 4;
        auto rk = random_bf16({width * 2, glm::index_dim}, 0x706f7201u, 0.5f);
        auto rg = random_bf16({width * 2, glm::index_dim}, 0x706f7202u, 0.5f);
        rk = mx::slice_update(
            rk, mx::view(mx::full({2, glm::index_dim}, uint16_t(0x7fc0u), mx::uint16), mx::bfloat16),
            {0, 0}, {2, glm::index_dim});
        rg = mx::slice_update(
            rg, mx::view(mx::full({2, glm::index_dim}, uint16_t(0x7f80u), mx::uint16), mx::bfloat16),
            {2, 0}, {4, glm::index_dim});
        mx::eval(rk, rg);

        std::vector<glm::Cache> opt_c, ref_c;
        for (int n = 0; n < width; ++n) {
            const int pos = 18 + n;  // phases 2, 3, 0, 1
            opt_c.push_back(seed_layer_cache(layer, pos, 64, 0x706f7210u + n));
            ref_c.push_back(seed_layer_cache(layer, pos, 64, 0x706f7210u + n));
        }
        std::array<glm::Cache*, width> ptrs{&opt_c[0], &opt_c[1], &opt_c[2], &opt_c[3]};
        std::array<glm::PoolFirstSnapshot, width> snaps{};
        glm::append_pools_lanes(w, indexer, rk, rg, ptrs, 2, snaps);
        for (int n = 0; n < width; ++n) {
            glm::append_pools(w, indexer, glm::row_slice(rk, 2 * n, 2 * n + 1),
                              glm::row_slice(rg, 2 * n, 2 * n + 1), ref_c[n]);
            glm::append_pools(w, indexer, glm::row_slice(rk, 2 * n + 1, 2 * n + 2),
                              glm::row_slice(rg, 2 * n + 1, 2 * n + 2), ref_c[n]);
        }
        for (int n : {2, 3}) {
            auto p = opt_c[n].pools.active();
            mx::eval(p);
            check(mx::all(mx::isfinite(p)).item<bool>(),
                  "finite neighbor lane pools contaminated by qNaN/Inf");
            compare_bits(p, ref_c[n].pools.active(), "qNaN-isolated pools lane=" + std::to_string(n));
            if (opt_c[n].keys_tail) {
                check(mx::all(mx::isfinite(*opt_c[n].keys_tail)).item<bool>(),
                      "finite neighbor lane keys_tail contaminated");
                compare_opt_bits(opt_c[n].keys_tail, ref_c[n].keys_tail,
                                 "qNaN-isolated keys_tail lane=" + std::to_string(n));
            }
        }

        // Physical qNaN allocator pool reuse without clear_cache after release.
        mx::synchronize();
        mx::clear_cache();
        {
            std::vector<Array> poison;
            for (int i = 0; i < 8; ++i) {
                auto p1 = mx::view(mx::full({12, glm::index_dim}, uint16_t(0x7fc0u), mx::uint16),
                                   mx::bfloat16);
                auto p2 = mx::view(mx::full({4, glm::index_dim}, uint16_t(0x7fc0u), mx::uint16),
                                   mx::bfloat16);
                mx::eval(p1, p2);
                poison.push_back(std::move(p1));
                poison.push_back(std::move(p2));
            }
            mx::synchronize();
        }
        auto rk_clean = random_bf16({width * 2, glm::index_dim}, 0x706f7230u, 0.5f);
        auto rg_clean = random_bf16({width * 2, glm::index_dim}, 0x706f7231u, 0.5f);
        std::vector<glm::Cache> p_opt, p_ref;
        for (int n = 0; n < width; ++n) {
            p_opt.push_back(seed_layer_cache(layer, 16 + n, 64, 0x706f7240u + n));
            p_ref.push_back(seed_layer_cache(layer, 16 + n, 64, 0x706f7240u + n));
        }
        std::array<glm::Cache*, width> p_ptrs{&p_opt[0], &p_opt[1], &p_opt[2], &p_opt[3]};
        glm::append_pools_lanes(w, indexer, rk_clean, rg_clean, p_ptrs, 2);
        for (int n = 0; n < width; ++n) {
            glm::append_pools(w, indexer, glm::row_slice(rk_clean, 2 * n, 2 * n + 1),
                              glm::row_slice(rg_clean, 2 * n, 2 * n + 1), p_ref[n]);
            glm::append_pools(w, indexer, glm::row_slice(rk_clean, 2 * n + 1, 2 * n + 2),
                              glm::row_slice(rg_clean, 2 * n + 1, 2 * n + 2), p_ref[n]);
            compare_bits(p_opt[n].pools.active(), p_ref[n].pools.active(),
                         "qNaN pool reuse pools lane=" + std::to_string(n));
            compare_opt_bits(p_opt[n].keys_tail, p_ref[n].keys_tail,
                             "qNaN pool reuse keys_tail lane=" + std::to_string(n));
            compare_opt_bits(p_opt[n].gate_tail, p_ref[n].gate_tail,
                             "qNaN pool reuse gate_tail lane=" + std::to_string(n));
        }
    }

    // (e) ENV=0, CPU fallback, and prewarm device + counter preservation.
    {
        constexpr int width = 2;
        const auto rk = random_bf16({width * 2, glm::index_dim}, 0x706f7301u, 0.5f);
        const auto rg = random_bf16({width * 2, glm::index_dim}, 0x706f7302u, 0.5f);
        auto make_pair = [&] {
            std::vector<glm::Cache> cs;
            cs.push_back(seed_layer_cache(layer, 18, 64, 0x706f7310u));
            cs.push_back(seed_layer_cache(layer, 19, 64, 0x706f7311u));
            return cs;
        };
        auto gpu_c = make_pair();
        std::array<glm::Cache*, width> gpu_ptrs{&gpu_c[0], &gpu_c[1]};
        glm::append_pools_lanes(w, indexer, rk, rg, gpu_ptrs, 2);

        for (const char* env_name :
             {"VESPERFORGE_GLM_BATCH_APPEND_POOLS", "VESPERFORGE_GLM_POOL_COMPRESS_FUSED"}) {
            setenv(env_name, "0", 1);
            auto env_c = make_pair();
            std::array<glm::Cache*, width> env_ptrs{&env_c[0], &env_c[1]};
            const uint64_t before = glm::append_pools_batch_hits.load();
            glm::append_pools_lanes(w, indexer, rk, rg, env_ptrs, 2);
            check(glm::append_pools_batch_hits.load() == before,
                  std::string(env_name) + "=0 must bypass append_pools_lanes kernel");
            for (int n = 0; n < width; ++n) {
                compare_bits(env_c[n].pools.active(), gpu_c[n].pools.active(),
                             std::string(env_name) + "=0 pools");
                compare_opt_bits(env_c[n].keys_tail, gpu_c[n].keys_tail,
                                 std::string(env_name) + "=0 keys_tail");
            }
            unsetenv(env_name);
        }

        // CPU fallback + prewarm device preservation.
        {
            struct DeviceGuard {
                mx::Device saved = mx::default_device();
                ~DeviceGuard() { mx::set_default_device(saved); }
            } guard;
            mx::set_default_device(mx::Device::cpu);
            const uint64_t before = glm::append_pools_batch_hits.load();
            glm_mtp::detail::prewarm_batch_shapes(w);
            check(mx::default_device() == mx::Device::cpu,
                  "prewarm_batch_shapes must preserve CPU default_device");
            auto cpu_c = make_pair();
            auto cpu_ref = make_pair();
            std::array<glm::Cache*, width> cpu_ptrs{&cpu_c[0], &cpu_c[1]};
            glm::append_pools_lanes(w, indexer, rk, rg, cpu_ptrs, 2);
            check(glm::append_pools_batch_hits.load() == before,
                  "CPU device must bypass append_pools_lanes kernel");
            for (int n = 0; n < width; ++n) {
                glm::append_pools(w, indexer, glm::row_slice(rk, 2 * n, 2 * n + 1),
                                  glm::row_slice(rg, 2 * n, 2 * n + 1), cpu_ref[n]);
                glm::append_pools(w, indexer, glm::row_slice(rk, 2 * n + 1, 2 * n + 2),
                                  glm::row_slice(rg, 2 * n + 1, 2 * n + 2), cpu_ref[n]);
                compare_bits(cpu_c[n].pools.active(), cpu_ref[n].pools.active(), "CPU fallback pools");
                compare_opt_bits(cpu_c[n].keys_tail, cpu_ref[n].keys_tail, "CPU fallback keys_tail");
                compare_opt_bits(cpu_c[n].gate_tail, cpu_ref[n].gate_tail, "CPU fallback gate_tail");
            }
        }

        // GPU prewarm restores append_pools_batch_hits and preserves GPU device.
        const uint64_t hits_before = glm::append_pools_batch_hits.load();
        glm_mtp::detail::prewarm_batch_shapes(w);
        check(mx::default_device() == mx::Device::gpu,
              "prewarm_batch_shapes must preserve GPU default_device");
        check(glm::append_pools_batch_hits.load() == hits_before,
              "prewarm_batch_shapes must restore append_pools_batch_hits");
    }

    mx::clear_cache();
    std::printf("PASS append_pools_and_mixed_mla_mechanical (4-phase, rollback, mixed, 4B, qNaN, prewarm, ENV=0/CPU)\n");
}

void bench_pool_and_mixed_mla() {
    constexpr int layer = 3;
    const auto prefix = glm::layer_name(layer) + ".self_attn.";
    const auto indexer = prefix + "indexer";
    Weights w;
    w.defaults = {64, 4};
    std::mt19937 rng(20261226u);
    add_mla_weights(w, rng, glm::layer_name(layer), 4100);
    glm::Parameters params;
    mx::eval(w.get(indexer + ".k_norm.weight"), w.get(indexer + ".k_norm.bias"),
             w.get(indexer + ".index_kpool_compress_ape"));

    auto run_abba = [](const char* label, const auto& run_a, const auto& run_b) {
        for (int i = 0; i < 3; ++i) {
            run_a();
            run_b();
        }
        mx::synchronize();
        mx::clear_cache();
        mx::reset_peak_memory();
        run_a();
        mx::synchronize();
        const size_t peak_a = mx::get_peak_memory();

        mx::clear_cache();
        mx::reset_peak_memory();
        run_b();
        mx::synchronize();
        const size_t peak_b = mx::get_peak_memory();
        const int64_t dpeak = static_cast<int64_t>(peak_b) - static_cast<int64_t>(peak_a);

        auto measure = [](const auto& fn) {
            const auto t0 = std::chrono::steady_clock::now();
            fn();
            mx::synchronize();
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        };
        std::vector<double> ta, tb;
        for (int round = 0; round < 8; ++round) {
            ta.push_back(measure(run_a));
            tb.push_back(measure(run_b));
            tb.push_back(measure(run_b));
            ta.push_back(measure(run_a));
        }
        std::sort(ta.begin(), ta.end());
        std::sort(tb.begin(), tb.end());
        const double med_a = 0.5 * (ta[ta.size() / 2 - 1] + ta[ta.size() / 2]);
        const double med_b = 0.5 * (tb[tb.size() / 2 - 1] + tb[tb.size() / 2]);
        const double speedup = med_a / med_b;
        const double pct = 100.0 * (med_a - med_b) / med_a;
        std::printf("ABBA %-42s base %.3f ms  opt %.3f ms  speedup %.2fx (%+.1f%%)  "
                    "peakA %.2f MiB  peakB %.2f MiB  dPeak %+lld B\n",
                    label, med_a, med_b, speedup, pct,
                    peak_a / (1024.0 * 1024.0), peak_b / (1024.0 * 1024.0),
                    static_cast<long long>(dpeak));
        std::fflush(stdout);
    };

    // 1) W=4 13L+NextN pool maintenance: 13 distinct layers (rpl=2) + 1 NextN (rpl=1),
    //    real in-place donation via truncate() across all 4 phases past%4 in {0..3}.
    {
        constexpr int W = 4;
        constexpr int NL = 14;
        const auto rk2 = random_bf16({W * 2, glm::index_dim}, 9101, 0.5f);
        const auto rg2 = random_bf16({W * 2, glm::index_dim}, 9102, 0.5f);
        const auto rk1 = random_bf16({W, glm::index_dim}, 9103, 0.5f);
        const auto rg1 = random_bf16({W, glm::index_dim}, 9104, 0.5f);
        mx::eval(rk2, rg2, rk1, rg1);
        std::vector<std::vector<glm::Cache>> caches_a(NL), caches_b(NL);
        std::vector<std::array<transaction::GlmMark, W>> marks_a(NL), marks_b(NL);
        for (int l = 0; l < NL; ++l) {
            caches_a[l].reserve(W);
            caches_b[l].reserve(W);
            for (int n = 0; n < W; ++n) {
                caches_a[l].push_back(seed_layer_cache(layer, 8192 + ((l + n) & 3), 8320, 9200 + l * 8 + n));
                caches_b[l].push_back(seed_layer_cache(layer, 8192 + ((l + n) & 3), 8320, 9200 + l * 8 + n));
                marks_a[l][n] = transaction::capture(caches_a[l][n]);
                marks_b[l][n] = transaction::capture(caches_b[l][n]);
            }
        }

        auto run_pools = [&](bool enable_batch, std::vector<std::vector<glm::Cache>>& caches,
                             const std::vector<std::array<transaction::GlmMark, W>>& marks) {
            setenv("VESPERFORGE_GLM_BATCH_APPEND_POOLS", enable_batch ? "1" : "0", 1);
            for (int l = 0; l < NL; ++l) {
                for (int n = 0; n < W; ++n) {
                    transaction::restore(caches[l][n], marks[l][n]);
                }
            }
            std::array<glm::PoolFirstSnapshot, W> snaps{};
            for (int l = 0; l < 13; ++l) {
                std::array<glm::Cache*, W> ptrs{&caches[l][0], &caches[l][1], &caches[l][2], &caches[l][3]};
                glm::append_pools_lanes(w, indexer, rk2, rg2, ptrs, 2, snaps);
            }
            {
                std::array<glm::Cache*, W> ptrs{&caches[13][0], &caches[13][1], &caches[13][2], &caches[13][3]};
                glm::append_pools_lanes(w, indexer, rk1, rg1, ptrs, 1);
            }
            std::vector<Array> roots;
            roots.reserve(NL * W * 3);
            for (int l = 0; l < NL; ++l) {
                for (int n = 0; n < W; ++n) {
                    glm::retain_cache(caches[l][n], roots, nullptr);
                }
            }
            mx::eval(std::move(roots));
        };
        const uint64_t hits_a0 = glm::append_pools_batch_hits.load();
        run_pools(false, caches_a, marks_a);
        const uint64_t hits_a1 = glm::append_pools_batch_hits.load();
        run_pools(true, caches_b, marks_b);
        const uint64_t hits_b1 = glm::append_pools_batch_hits.load();
        std::printf("INFO pool_batch_hits base=%llu opt=%llu\n",
                    static_cast<unsigned long long>(hits_a1 - hits_a0),
                    static_cast<unsigned long long>(hits_b1 - hits_a1));
        for (int l = 0; l < NL; ++l) {
            for (int n = 0; n < W; ++n) {
                compare_bits(caches_b[l][n].pools.active(), caches_a[l][n].pools.active(),
                             "ABBA pool_maint pools l=" + std::to_string(l) + " lane=" + std::to_string(n));
                compare_opt_bits(caches_b[l][n].keys_tail, caches_a[l][n].keys_tail,
                                 "ABBA pool_maint keys_tail l=" + std::to_string(l) + " lane=" + std::to_string(n));
                compare_opt_bits(caches_b[l][n].gate_tail, caches_a[l][n].gate_tail,
                                 "ABBA pool_maint gate_tail l=" + std::to_string(l) + " lane=" + std::to_string(n));
            }
        }
        run_abba("W4 13L+NextN append_pools_lanes",
                 [&] { run_pools(false, caches_a, marks_a); },
                 [&] { run_pools(true, caches_b, marks_b); });
    }

    // 2) W=4 13L batch_mla_pairs: 13 distinct MLA layer caches (all-sparse and mixed-length),
    //    real in-place donation via transaction::restore() between iterations.
    auto bench_mla_pairs_case = [&](const char* label, const std::vector<int>& positions) {
        constexpr int NL = 13;
        const int W = static_cast<int>(positions.size());
        const int context = *std::max_element(positions.begin(), positions.end()) + 128;
        const auto x = random_bf16({2 * W, glm::hidden}, 9300 + positions.back(), 0.5f);
        mx::eval(x);
        // 13 distinct caches per lane (indices 0..12), passed with layer = l.
        std::vector<std::vector<glm::Cache>> caches_a(W), caches_b(W);
        std::vector<std::array<transaction::GlmMark, NL>> marks_a(W), marks_b(W);
        for (int n = 0; n < W; ++n) {
            caches_a[n].reserve(NL);
            caches_b[n].reserve(NL);
            for (int l = 0; l < NL; ++l) {
                const int pos = positions[n];
                caches_a[n].push_back(seed_layer_cache(layer, pos, context, 9400 + l * 8 + n));
                caches_b[n].push_back(seed_layer_cache(layer, pos, context, 9400 + l * 8 + n));
                marks_a[n][l] = transaction::capture(caches_a[n][l]);
                marks_b[n][l] = transaction::capture(caches_b[n][l]);
            }
        }
        glm::Parameters local_params;
        glm::prepare_mla_weights(w, local_params.absorb_key[0], local_params.absorb_value[0], prefix);
        for (int l = 1; l < NL; ++l) {
            local_params.absorb_key[l] = local_params.absorb_key[0];
            local_params.absorb_value[l] = local_params.absorb_value[0];
        }
        auto run_case = [&](bool enable_opt, std::vector<std::vector<glm::Cache>>& caches,
                            const std::vector<std::array<transaction::GlmMark, NL>>& marks) {
            setenv("VESPERFORGE_GLM_BATCH_APPEND_POOLS", enable_opt ? "1" : "0", 1);
            setenv("VESPERFORGE_GLM_SPARSE_SUBSET_BATCH", enable_opt ? "1" : "0", 1);
            for (int n = 0; n < W; ++n) {
                for (int l = 0; l < NL; ++l) {
                    transaction::restore(caches[n][l], marks[n][l]);
                }
            }
            std::vector<glm_mtp::BatchVerifyLane> lanes;
            for (int n = 0; n < W; ++n) {
                lanes.push_back({caches[n], nullptr, 0, 0, positions[n], context, {}});
            }
            glm_schedule::Decode schedule(schedule_flags, 8);
            std::vector<glm_mtp::TrunkMark> first(W);
            Array out = x;
            for (int l = 0; l < NL; ++l) {
                out = glm_mtp::detail::batch_mla_pairs(
                    w, local_params, l, prefix, x, lanes, first, schedule);
            }
            std::vector<Array> roots{out};
            roots.reserve(1 + NL * W * 4);
            for (int n = 0; n < W; ++n) {
                for (int l = 0; l < NL; ++l) {
                    glm::retain_cache(caches[n][l], roots, nullptr);
                }
            }
            mx::eval(std::move(roots));
            return out;
        };
        const uint64_t ph0 = glm::append_pools_batch_hits.load();
        auto ref_out = run_case(false, caches_a, marks_a);
        const uint64_t ph1 = glm::append_pools_batch_hits.load();
        auto opt_out = run_case(true, caches_b, marks_b);
        const uint64_t ph2 = glm::append_pools_batch_hits.load();
        std::printf("INFO %s pool_batch_hits base=%llu opt=%llu\n",
                    label,
                    static_cast<unsigned long long>(ph1 - ph0),
                    static_cast<unsigned long long>(ph2 - ph1));
        compare_bits(opt_out, ref_out, std::string(label) + " 0-ULP");
        run_abba(label,
                 [&] { (void)run_case(false, caches_a, marks_a); },
                 [&] { (void)run_case(true, caches_b, marks_b); });
    };
    bench_mla_pairs_case("W4 13L batch_mla_pairs all-sparse", {8192, 8193, 8194, 8195});
    bench_mla_pairs_case("W4 13L batch_mla_pairs mixed-length", {512, 8192, 16384, 32768});
    unsetenv("VESPERFORGE_GLM_BATCH_APPEND_POOLS");
    unsetenv("VESPERFORGE_GLM_SPARSE_SUBSET_BATCH");
}

void test_draft_batch_fused_norms_mechanical() {
    auto offset4_bf16 = [](const Array& src) {
        const int n = static_cast<int>(src.size());
        auto flat = mx::concatenate({mx::zeros({2}, mx::bfloat16), mx::reshape(src, {n})}, 0);
        mx::eval(flat);
        auto view = mx::reshape(mx::slice(flat, {2}, {n + 2}), src.shape());
        mx::eval(view);
        check(view.flags().row_contiguous && view.offset() == 4u, "4-byte BF16 view");
        return view;
    };
    Weights w;
    w.tensors.emplace(glm_mtp::prefix + "enorm.weight", offset4_bf16(random_bf16({glm::hidden}, 9601, 0.5f)));
    w.tensors.emplace(glm_mtp::prefix + "hnorm.weight", offset4_bf16(random_bf16({glm::hidden}, 9602, 0.5f)));
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float inf = std::numeric_limits<float>::infinity();
    auto special4 = offset4_bf16(mx::concatenate({
        mx::full({1, glm::hidden}, nan, mx::bfloat16),
        mx::full({1, glm::hidden}, inf, mx::bfloat16),
        mx::full({1, glm::hidden}, -inf, mx::bfloat16),
        random_bf16({1, glm::hidden}, 9605, 0.4f),
    }, 0));
    std::array<Array, 4> pending4{
        offset4_bf16(mx::full({1, glm::hidden}, nan, mx::bfloat16)),
        offset4_bf16(mx::full({1, glm::hidden}, inf, mx::bfloat16)),
        offset4_bf16(mx::full({1, glm::hidden}, -inf, mx::bfloat16)),
        offset4_bf16(random_bf16({1, glm::hidden}, 9606, 0.4f)),
    };
    for (int count : {2, 3, 4}) {
        auto emb = glm::row_slice(special4, 0, count);
        std::span<const Array> pspan(pending4.data(), static_cast<size_t>(count));
        setenv("VESPERFORGE_GLM_MTP_FUSE_LANES", "0", 1);
        auto ref = glm_mtp::fuse_norms_lanes(w, pspan, emb);
        unsetenv("VESPERFORGE_GLM_MTP_FUSE_LANES");
        const uint64_t before = glm_mtp::fuse_lanes_calls;
        auto got = glm_mtp::fuse_norms_lanes(w, pspan, emb);
        check(glm_mtp::fuse_lanes_calls == before + 1, "fuse_norms_lanes launch count");
        compare_bits(got, ref, "fuse_norms_lanes count=" + std::to_string(count));
    }
    std::printf("PASS draft_batch fused norms mechanical (4-byte views, qNaN/Inf, 0-ULP)\n");
}

void test_mla_decode_sdpa_fast_mechanical() {
    namespace sdpa = vf::glm_mla_decode_sdpa;

    auto offset_bf16 = [](const Array& src, int pad_elems) {
        const int n = static_cast<int>(src.size());
        auto flat = mx::concatenate({mx::zeros({pad_elems}, mx::bfloat16), mx::reshape(src, {n})}, 0);
        mx::eval(flat);
        auto view = mx::reshape(mx::slice(flat, {pad_elems}, {n + pad_elems}), src.shape());
        mx::eval(view);
        check(view.flags().row_contiguous && view.offset() == static_cast<int64_t>(pad_elems * 2),
              "expected row_contiguous BF16 view with byte offset " + std::to_string(pad_elems * 2));
        return view;
    };

    // (a) Prewarm launches() / launches_batch() return true and preserve counts.
    {
        unsetenv("VESPERFORGE_GLM_MLA_DECODE_FAST");
        const auto saved = sdpa::counts;
        check(sdpa::launches(), "sdpa::launches() must succeed on GPU");
        check(sdpa::launches_batch(), "sdpa::launches_batch() must succeed on GPU");
        check(sdpa::counts.calls == saved.calls && sdpa::counts.rows == saved.rows &&
              sdpa::counts.stock_calls == saved.stock_calls &&
              sdpa::counts.batch_calls == saved.batch_calls &&
              sdpa::counts.batch_rows == saved.batch_rows &&
              sdpa::counts.batch_stock_calls == saved.batch_stock_calls,
              "sdpa::launches / launches_batch must not pollute counts");
    }

    // (b) Aligned (0B) and unaligned (+2B / +4B) latent slices, odd/even keys,
    //     negative/OOB ids, all-masked row, and VESPERFORGE_GLM_MLA_DECODE_FAST=0 parity.
    {
        constexpr int total = 128;
        auto base_lat = random_bf16({total, sdpa::width}, 9801, 0.25f);
        auto lat2 = offset_bf16(base_lat, 1);  // +2B
        auto lat4 = offset_bf16(base_lat, 2);  // +4B
        mx::eval(base_lat, lat2, lat4);

        for (int keys : {64, 67}) {
            std::vector<int32_t> id_data(4 * keys);
            for (int k = 0; k < keys; ++k) {
                // Row 0: mix of valid, negative, OOB (covers both-valid, single-valid, both-masked)
                id_data[0 * keys + k] = (k % 7 == 0) ? -1 : (k % 11 == 0) ? (total + 5) : (k % total);
                // Row 1: all-masked (negative + OOB)
                id_data[1 * keys + k] = (k & 1) ? -3 : (total + 9);
                // Row 2: valid keys with odd tail
                id_data[2 * keys + k] = (k * 3 + 1) % total;
                // Row 3: valid keys
                id_data[3 * keys + k] = (k * 5 + 2) % total;
            }
            Array ids(id_data.data(), {4, keys}, mx::int32);
            auto q = random_bf16({4, sdpa::heads, sdpa::width}, 9810 + keys, 0.25f);
            mx::eval(ids, q);

            for (const auto& [tag, lat] : std::array<std::pair<const char*, Array>, 3>{
                     {{"aligned0", base_lat}, {"offset2B", lat2}, {"offset4B", lat4}}}) {
                setenv("VESPERFORGE_GLM_MLA_DECODE_FAST", "0", 1);
                auto ref_s = sdpa::attention(q, lat, ids);
                mx::eval(ref_s);
                setenv("VESPERFORGE_GLM_MLA_DECODE_FAST", "1", 1);
                auto fast_s = sdpa::attention(q, lat, ids);
                mx::eval(fast_s);
                compare_bits(fast_s, ref_s, std::string("single ") + tag + " keys=" + std::to_string(keys));
            }

            // Batch W=4 rpl=1 with mixed aligned / +2B / +4B latents
            std::array<const Array*, 4> lptrs4{&base_lat, &lat2, &lat4, &lat2};
            setenv("VESPERFORGE_GLM_MLA_DECODE_FAST", "0", 1);
            auto ref_b = sdpa::attention_batch(q, lptrs4, ids, 1);
            mx::eval(ref_b);
            setenv("VESPERFORGE_GLM_MLA_DECODE_FAST", "1", 1);
            auto fast_b = sdpa::attention_batch(q, lptrs4, ids, 1);
            mx::eval(fast_b);
            compare_bits(fast_b, ref_b, "batch W4 mixed-offset keys=" + std::to_string(keys));

            // Batch W=2 rpl=2 with +2B and +4B latents
            std::array<const Array*, 2> lptrs2{&lat2, &lat4};
            setenv("VESPERFORGE_GLM_MLA_DECODE_FAST", "0", 1);
            auto ref_b2 = sdpa::attention_batch(q, lptrs2, ids, 2);
            mx::eval(ref_b2);
            setenv("VESPERFORGE_GLM_MLA_DECODE_FAST", "1", 1);
            auto fast_b2 = sdpa::attention_batch(q, lptrs2, ids, 2);
            mx::eval(fast_b2);
            compare_bits(fast_b2, ref_b2, "batch W2 rpl2 offset2B/4B keys=" + std::to_string(keys));
        }
        unsetenv("VESPERFORGE_GLM_MLA_DECODE_FAST");
    }

    // (c) qNaN / +/-Inf / -0.0 / subnormal row isolation (single & batch).
    {
        constexpr int total = 64;
        constexpr int keys = 65;
        constexpr float nan = std::numeric_limits<float>::quiet_NaN();
        constexpr float inf = std::numeric_limits<float>::infinity();
        const float subnormal = [] {
            const uint32_t bits = 0x00400000u;  // BF16 subnormal (2^-127)
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(f));
            return f;
        }();
        auto q_sub = mx::concatenate({
            mx::full({1, sdpa::heads, sdpa::width / 2}, -0.0f, mx::bfloat16),
            mx::full({1, sdpa::heads, sdpa::width / 2}, subnormal, mx::bfloat16),
        }, 2);
        auto q = mx::concatenate({
            mx::full({1, sdpa::heads, sdpa::width}, nan, mx::bfloat16),
            mx::concatenate({
                mx::full({1, sdpa::heads, sdpa::width / 2}, inf, mx::bfloat16),
                mx::full({1, sdpa::heads, sdpa::width / 2}, -inf, mx::bfloat16),
            }, 2),
            q_sub,
            random_bf16({1, sdpa::heads, sdpa::width}, 9850, 0.25f),
        }, 0);
        auto lat_sub_row = mx::concatenate({
            mx::full({1, sdpa::width / 2}, -0.0f, mx::bfloat16),
            mx::full({1, sdpa::width / 2}, subnormal, mx::bfloat16),
        }, 1);
        auto lat = mx::concatenate({
            lat_sub_row,
            random_bf16({total - 1, sdpa::width}, 9851, 0.25f),
        }, 0);
        std::vector<int32_t> id_data(4 * keys);
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < keys; ++k) {
                id_data[r * keys + k] = (r == 2 && (k & 1) == 0) ? 0 : (k % total);
            }
        }
        Array ids(id_data.data(), {4, keys}, mx::int32);
        mx::eval(q, lat, ids);

        setenv("VESPERFORGE_GLM_MLA_DECODE_FAST", "0", 1);
        auto ref_s = sdpa::attention(q, lat, ids);
        mx::eval(ref_s);
        setenv("VESPERFORGE_GLM_MLA_DECODE_FAST", "1", 1);
        auto fast_s = sdpa::attention(q, lat, ids);
        mx::eval(fast_s);
        for (int r : {2, 3}) {
            auto r_fast = mx::slice(fast_s, {r, 0, 0}, {r + 1, sdpa::heads, sdpa::width});
            auto r_ref = mx::slice(ref_s, {r, 0, 0}, {r + 1, sdpa::heads, sdpa::width});
            compare_bits(r_fast, r_ref, "single nonfinite isolation row=" + std::to_string(r));
            auto all_fin = mx::all(mx::isfinite(mx::astype(r_fast, mx::float32)));
            mx::eval(all_fin);
            check(all_fin.item<bool>(), "single healthy/subnormal row must stay finite");
        }

        std::array<const Array*, 4> lptrs4{&lat, &lat, &lat, &lat};
        setenv("VESPERFORGE_GLM_MLA_DECODE_FAST", "0", 1);
        auto ref_b = sdpa::attention_batch(q, lptrs4, ids, 1);
        mx::eval(ref_b);
        setenv("VESPERFORGE_GLM_MLA_DECODE_FAST", "1", 1);
        auto fast_b = sdpa::attention_batch(q, lptrs4, ids, 1);
        mx::eval(fast_b);
        for (int r : {2, 3}) {
            auto r_fast = mx::slice(fast_b, {r, 0, 0}, {r + 1, sdpa::heads, sdpa::width});
            auto r_ref = mx::slice(ref_b, {r, 0, 0}, {r + 1, sdpa::heads, sdpa::width});
            compare_bits(r_fast, r_ref, "batch nonfinite isolation row=" + std::to_string(r));
            auto all_fin = mx::all(mx::isfinite(mx::astype(r_fast, mx::float32)));
            mx::eval(all_fin);
            check(all_fin.item<bool>(), "batch healthy/subnormal row must stay finite");
        }
        unsetenv("VESPERFORGE_GLM_MLA_DECODE_FAST");
    }

    // (d) Small ids (ids.size() < 8, L_sel in {1, 4, 7} single and 2x3 batch) hit the fast path
    //     at 0-ULP vs FAST=0 because row_ids binds natively in constant/device address space.
    {
        auto q1 = random_bf16({1, sdpa::heads, sdpa::width}, 9860, 0.25f);
        auto lat = random_bf16({16, sdpa::width}, 9861, 0.25f);
        mx::eval(q1, lat);
        for (int lsel : {1, 4, 7}) {
            std::vector<int32_t> small_data(static_cast<size_t>(lsel));
            for (int k = 0; k < lsel; ++k) {
                small_data[static_cast<size_t>(k)] = (k == 2) ? -1 : (k * 2);
            }
            Array ids_s(small_data.data(), {1, lsel}, mx::int32);
            mx::eval(ids_s);
            check(sdpa::supports(q1, lat, ids_s),
                  "supports() must accept ids.size() < 8 (L_sel=" + std::to_string(lsel) + ")");
            setenv("VESPERFORGE_GLM_MLA_DECODE_FAST", "0", 1);
            auto ref = sdpa::run(q1, lat, ids_s);
            mx::eval(ref);
            unsetenv("VESPERFORGE_GLM_MLA_DECODE_FAST");
            const auto before = sdpa::counts;
            auto out = sdpa::run(q1, lat, ids_s);
            mx::eval(out);
            check(sdpa::counts.calls == before.calls + 1 &&
                  sdpa::counts.stock_calls == before.stock_calls,
                  "ids.size() < 8 must hit fast path (L_sel=" + std::to_string(lsel) + ")");
            compare_bits(out, ref, "ids.size() < 8 single L_sel=" + std::to_string(lsel));
        }

        auto q2 = random_bf16({2, sdpa::heads, sdpa::width}, 9862, 0.25f);
        std::array<int32_t, 6> small_b_data{0, 1, 2, 3, -1, 5};
        Array ids23(small_b_data.data(), {2, 3}, mx::int32);
        std::array<const Array*, 2> lptrs2{&lat, &lat};
        mx::eval(q2, ids23);
        check(sdpa::supports_batch(q2, lptrs2, ids23, 1),
              "supports_batch() must accept ids.size() < 8");
        setenv("VESPERFORGE_GLM_MLA_DECODE_FAST", "0", 1);
        auto ref_b = sdpa::run_batch(q2, lptrs2, ids23, 1);
        mx::eval(ref_b);
        unsetenv("VESPERFORGE_GLM_MLA_DECODE_FAST");
        const auto before_b = sdpa::counts;
        auto out_b = sdpa::run_batch(q2, lptrs2, ids23, 1);
        mx::eval(out_b);
        check(sdpa::counts.batch_calls == before_b.batch_calls + 1 &&
              sdpa::counts.batch_stock_calls == before_b.batch_stock_calls,
              "batch ids.size() < 8 must hit fast path");
        compare_bits(out_b, ref_b, "ids.size() < 8 batch 2x3");
    }

    std::printf("PASS mla_decode_sdpa_fast_mechanical (+2B/+4B, OOB/masked, qNaN/Inf/-0/subnormal, FAST=0, small-ids, prewarm)\n");
}

void bench_draft_batch_fused_norms() {
    Weights w;
    w.tensors.emplace(glm_mtp::prefix + "enorm.weight", random_bf16({glm::hidden}, 9701, 0.5f));
    w.tensors.emplace(glm_mtp::prefix + "hnorm.weight", random_bf16({glm::hidden}, 9702, 0.5f));
    auto norm_w = random_bf16({glm::hidden}, 9705, 0.5f);
    auto emb4 = random_bf16({4, glm::hidden}, 9706, 0.3f);
    std::array<Array, 4> p4{
        random_bf16({1, glm::hidden}, 9707, 0.3f),
        random_bf16({1, glm::hidden}, 9708, 0.3f),
        random_bf16({1, glm::hidden}, 9709, 0.3f),
        random_bf16({1, glm::hidden}, 9710, 0.3f),
    };
    auto res2 = random_bf16({2, glm::streams, glm::hidden}, 9713, 0.3f);
    mx::eval(norm_w, emb4, p4[0], p4[1], p4[2], p4[3], res2);

    auto run_abba = [&](const char* label, auto run_base, auto run_opt) {
        std::vector<double> tb, to;
        tb.reserve(16);
        to.reserve(16);
        run_base();
        run_opt();
        mx::synchronize();
        for (int cyc = 0; cyc < 8; ++cyc) {
            for (int v : {0, 1, 1, 0}) {
                mx::synchronize();
                const auto t0 = std::chrono::steady_clock::now();
                if (v == 0) run_base(); else run_opt();
                mx::synchronize();
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                (v == 0 ? tb : to).push_back(ms);
            }
        }
        std::sort(tb.begin(), tb.end());
        std::sort(to.begin(), to.end());
        const double mb = 0.5 * (tb[7] + tb[8]);
        const double mo = 0.5 * (to[7] + to[8]);
        std::printf("ABBA %-36s base=%.4f ms opt=%.4f ms speedup=%.3fx delta=%+.2f%%\n",
                    label, mb, mo, mb / mo, (mb - mo) / mb * 100.0);
    };

    constexpr int K = 32;
    for (int count : {2, 4}) {
        auto emb = glm::row_slice(emb4, 0, count);
        std::span<const Array> ps(p4.data(), static_cast<size_t>(count));
        const std::string label = "32x fuse_norms_lanes W=" + std::to_string(count);
        run_abba(label.c_str(),
                 [&] {
                     setenv("VESPERFORGE_GLM_MTP_FUSE_LANES", "0", 1);
                     std::vector<Array> out;
                     out.reserve(K);
                     for (int k = 0; k < K; ++k) out.push_back(glm_mtp::fuse_norms_lanes(w, ps, emb));
                     mx::eval(std::move(out));
                 },
                 [&] {
                     setenv("VESPERFORGE_GLM_MTP_FUSE_LANES", "1", 1);
                     std::vector<Array> out;
                     out.reserve(K);
                     for (int k = 0; k < K; ++k) out.push_back(glm_mtp::fuse_norms_lanes(w, ps, emb));
                     mx::eval(std::move(out));
                 });
    }
    run_abba("32x trunk_pair batch_readout W=2",
             [&] {
                 setenv("VESPERFORGE_GLM_BATCH_READOUT", "0", 1);
                 std::vector<Array> out;
                 out.reserve(K * 2);
                 for (int k = 0; k < K; ++k) {
                     std::optional<Array> raw_opt;
                     auto normed = glm::batch_readout(res2, norm_w, &raw_opt);
                     out.push_back(std::move(*raw_opt));
                     out.push_back(std::move(normed));
                 }
                 mx::eval(std::move(out));
             },
             [&] {
                 setenv("VESPERFORGE_GLM_BATCH_READOUT", "1", 1);
                 std::vector<Array> out;
                 out.reserve(K * 2);
                 for (int k = 0; k < K; ++k) {
                     std::optional<Array> raw_opt;
                     auto normed = glm::batch_readout(res2, norm_w, &raw_opt);
                     out.push_back(std::move(*raw_opt));
                     out.push_back(std::move(normed));
                 }
                 mx::eval(std::move(out));
             });
    unsetenv("VESPERFORGE_GLM_MTP_FUSE_LANES");
    unsetenv("VESPERFORGE_GLM_BATCH_READOUT");
}

void test_decode_pool_scores_heads_vec_mechanical() {
    auto compare_bf16_bits = [](const Array& got, const Array& ref, const std::string& label) {
        auto g = mx::view(got, mx::uint16);
        auto r = mx::view(ref, mx::uint16);
        mx::eval(g, r);
        check(mx::array_equal(g, r).item<bool>(), "bitwise mismatch in " + label);
    };

    auto make_offset_slice = [](const Array& src, int elem_shift, const mx::Shape& shape) {
        auto flat = mx::reshape(src, {static_cast<int>(src.size())});
        int total = 1;
        for (int d : shape) total *= d;
        auto sliced = mx::slice(flat, {elem_shift}, {elem_shift + total});
        auto out = mx::reshape(sliced, shape);
        mx::eval(out);
        check(out.offset() > 0, "expected non-zero byte offset on sliced tensor");
        return out;
    };

    // Single-lane matrix: ROWS in {1..4}, BF16 and FP32 bank, tail pools {513, 4099},
    // staged/unstaged, P in {0, 16, 32}, plus +2B/+4B offset slices.
    for (int rows : {1, 2, 3, 4}) {
        for (int pools : {513, 4099}) {
            auto q_raw = random_bf16({rows * glm::index_heads * glm::index_dim + 3}, 9901 + rows * 17 + pools, 0.5f);
            auto w_raw = random_bf16({rows * glm::index_heads + 3}, 9902 + rows * 17 + pools, 0.5f);
            auto q = make_offset_slice(q_raw, 1, {rows, glm::index_heads, glm::index_dim});
            auto w = make_offset_slice(w_raw, 1, {rows, glm::index_heads});
            for (bool bf16_bank : {true, false}) {
                Array bank_raw = bf16_bank
                    ? random_bf16({pools * glm::index_dim + 3}, 9903 + rows * 17 + pools, 0.5f)
                    : random_fp32({pools * glm::index_dim + 3}, 9904 + rows * 17 + pools, 0.5f);
                auto bank = make_offset_slice(bank_raw, 1, {pools, glm::index_dim});
                auto ref_row = glm::decode_pool_scores(q, w, glm::fp32(bank));
                mx::eval(ref_row);

                setenv("VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC", "0", 1);
                auto ref_scalar = glm::decode_pool_scores_heads(q, w, bank);
                mx::eval(ref_scalar);

                setenv("VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC", "1", 1);
                for (int stage : {0, 1}) {
                    for (int p : {0, 16, 32}) {
                        auto got = glm::decode_pool_scores_heads(q, w, bank, stage, p);
                        const std::string tag = "single rows=" + std::to_string(rows) +
                            " pools=" + std::to_string(pools) +
                            " bf16=" + std::to_string(bf16_bank) +
                            " stage=" + std::to_string(stage) +
                            " P=" + std::to_string(p);
                        compare_bf16_bits(got, ref_row, tag + " vs row");
                        compare_bf16_bits(got, ref_scalar, tag + " vs scalar");
                    }
                }
            }
        }
    }

    // Batch matrix: W=4 heterogeneous non-32-multiple pools, ROWS in {1..4}, BF16 and FP32 bank,
    // +2B/+4B offset slices, staged/unstaged, P in {0, 16, 32}.
    const std::array<std::array<int, 4>, 2> pool_sets{{
        {513, 520, 527, 535},
        {4099, 4105, 4111, 4117},
    }};
    for (int rows : {1, 2, 3, 4}) {
        for (const auto& pset : pool_sets) {
            constexpr int W = 4;
            const int total_rows = W * rows;
            const int max_pools = *std::max_element(pset.begin(), pset.end());
            auto q_raw = random_bf16({total_rows * glm::index_heads * glm::index_dim + 3}, 9931 + rows * 13 + max_pools, 0.5f);
            auto w_raw = random_bf16({total_rows * glm::index_heads + 3}, 9932 + rows * 13 + max_pools, 0.5f);
            auto q = make_offset_slice(q_raw, 1, {total_rows, glm::index_heads, glm::index_dim});
            auto w = make_offset_slice(w_raw, 1, {total_rows, glm::index_heads});
            std::array<int32_t, 16> bounds_host{};
            for (int l = 0; l < W; ++l) {
                bounds_host[l * 4 + 0] = pset[l] * glm::pool_width - 1;
                bounds_host[l * 4 + 1] = pset[l] * glm::pool_width;
                bounds_host[l * 4 + 2] = pset[l];
                bounds_host[l * 4 + 3] = max_pools;
            }
            Array bounds(bounds_host.data(), {16}, mx::int32);
            mx::eval(bounds);

            for (bool bf16_bank : {true, false}) {
                std::vector<Array> bank_storage;
                bank_storage.reserve(W);
                for (int l = 0; l < W; ++l) {
                    Array raw = bf16_bank
                        ? random_bf16({pset[l] * glm::index_dim + 3}, 9940 + l * 101 + rows * 7 + max_pools, 0.5f)
                        : random_fp32({pset[l] * glm::index_dim + 3}, 9941 + l * 101 + rows * 7 + max_pools, 0.5f);
                    bank_storage.push_back(make_offset_slice(raw, 1, {pset[l], glm::index_dim}));
                }
                std::array<const Array*, W> banks{
                    &bank_storage[0], &bank_storage[1], &bank_storage[2], &bank_storage[3]};

                std::vector<Array> ref_lanes;
                ref_lanes.reserve(W);
                for (int l = 0; l < W; ++l) {
                    const int r0 = l * rows, r1 = r0 + rows;
                    auto ql = mx::slice(q, {r0, 0, 0}, {r1, glm::index_heads, glm::index_dim});
                    auto wl = glm::row_slice(w, r0, r1);
                    auto r = glm::decode_pool_scores(ql, wl, glm::fp32(bank_storage[l]));
                    mx::eval(r);
                    ref_lanes.push_back(std::move(r));
                }

                setenv("VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC", "0", 1);
                auto ref_scalar = glm::decode_pool_scores_heads_batch(q, w, banks, bounds, rows, max_pools);
                mx::eval(ref_scalar);

                setenv("VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC", "1", 1);
                for (int stage : {0, 1}) {
                    for (int p : {0, 16, 32}) {
                        auto got = glm::decode_pool_scores_heads_batch(
                            q, w, banks, bounds, rows, max_pools, stage, p);
                        mx::eval(got);
                        for (int l = 0; l < W; ++l) {
                            const int r0 = l * rows, r1 = r0 + rows;
                            auto gl = mx::slice(got, {r0, 0}, {r1, pset[l]});
                            auto sl = mx::slice(ref_scalar, {r0, 0}, {r1, pset[l]});
                            const std::string tag = "batch lane=" + std::to_string(l) +
                                " rows=" + std::to_string(rows) +
                                " max_pools=" + std::to_string(max_pools) +
                                " bf16=" + std::to_string(bf16_bank) +
                                " stage=" + std::to_string(stage) +
                                " P=" + std::to_string(p);
                            compare_bf16_bits(gl, ref_lanes[l], tag + " vs row");
                            compare_bf16_bits(gl, sl, tag + " vs scalar");
                        }
                    }
                }
            }
        }
    }

    // Non-finite and signed-zero poison test: qNaN, +Inf, -Inf, -0.0f in bank, query, weights.
    {
        constexpr int rows = 2;
        constexpr int pools = 67;
        std::vector<float> q_host(static_cast<size_t>(rows * glm::index_heads * glm::index_dim), 0.125f);
        std::vector<float> w_host(static_cast<size_t>(rows * glm::index_heads), 0.5f);
        std::vector<float> b_host(static_cast<size_t>(pools * glm::index_dim), -0.25f);
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        b_host[0 * glm::index_dim + 0] = qnan;
        b_host[1 * glm::index_dim + 7] = inf;
        b_host[2 * glm::index_dim + 13] = -inf;
        b_host[3 * glm::index_dim + 31] = -0.0f;
        b_host[33 * glm::index_dim + 64] = qnan;
        b_host[66 * glm::index_dim + 127] = inf;
        q_host[0 * glm::index_heads * glm::index_dim + 5 * glm::index_dim + 3] = -0.0f;
        q_host[1 * glm::index_heads * glm::index_dim + 19 * glm::index_dim + 11] = -inf;
        w_host[0 * glm::index_heads + 7] = -0.0f;
        w_host[1 * glm::index_heads + 15] = qnan;
        auto q_bf16 = mx::astype(Array(q_host.data(), {rows, glm::index_heads, glm::index_dim}), mx::bfloat16);
        auto w_bf16 = mx::astype(Array(w_host.data(), {rows, glm::index_heads}), mx::bfloat16);
        auto b_bf16 = mx::astype(Array(b_host.data(), {pools, glm::index_dim}), mx::bfloat16);
        auto b_fp32 = Array(b_host.data(), {pools, glm::index_dim});
        mx::eval(q_bf16, w_bf16, b_bf16, b_fp32);

        for (bool bf16_bank : {true, false}) {
            const Array& bank = bf16_bank ? b_bf16 : b_fp32;
            auto ref_row = glm::decode_pool_scores(q_bf16, w_bf16, glm::fp32(bank));
            setenv("VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC", "0", 1);
            auto ref_scalar = glm::decode_pool_scores_heads(q_bf16, w_bf16, bank);
            setenv("VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC", "1", 1);
            auto got = glm::decode_pool_scores_heads(q_bf16, w_bf16, bank);
            compare_bf16_bits(got, ref_row, "poison single vs row");
            compare_bf16_bits(got, ref_scalar, "poison single vs scalar");

            // Batch poison check across W=2 lanes.
            auto q2 = mx::concatenate({q_bf16, q_bf16}, 0);
            auto w2 = mx::concatenate({w_bf16, w_bf16}, 0);
            std::array<const Array*, 2> banks2{&bank, &bank};
            std::array<int32_t, 16> bounds_host{};
            for (int l = 0; l < 2; ++l) {
                bounds_host[l * 4 + 0] = pools * glm::pool_width - 1;
                bounds_host[l * 4 + 1] = pools * glm::pool_width;
                bounds_host[l * 4 + 2] = pools;
                bounds_host[l * 4 + 3] = pools;
            }
            Array bounds(bounds_host.data(), {16}, mx::int32);
            setenv("VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC", "0", 1);
            auto ref_b = glm::decode_pool_scores_heads_batch(q2, w2, banks2, bounds, rows, pools);
            setenv("VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC", "1", 1);
            auto got_b = glm::decode_pool_scores_heads_batch(q2, w2, banks2, bounds, rows, pools);
            compare_bf16_bits(got_b, ref_b, "poison batch vs scalar");
        }
    }

    // Verify select_decode and select_decode_batch probes pass with zero disables.
    unsetenv("VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC");
    {
        const auto before = glm::fast_select_counts;
        constexpr int pools = glm::pool_budget + 1;
        constexpr int past = glm::pool_budget * glm::pool_width;
        constexpr int context = pools * glm::pool_width;
        auto q1 = random_bf16({1, glm::index_heads, glm::index_dim}, 9981, 0.5f);
        auto w1 = random_bf16({1, glm::index_heads}, 9982, 0.5f);
        auto b1 = random_bf16({pools, glm::index_dim}, 9983, 0.5f);
        mx::eval(q1, w1, b1);
        auto ids1 = glm::select_decode(q1, w1, b1, past, 1, context);
        mx::eval(ids1);
        check(glm::fast_select_counts.disabled == before.disabled,
              "select_decode probe unexpectedly disabled fast path");

        auto q2 = random_bf16({4, glm::index_heads, glm::index_dim}, 9984, 0.5f);
        auto w2 = random_bf16({4, glm::index_heads}, 9985, 0.5f);
        auto b2 = random_bf16({pools + 16, glm::index_dim}, 9986, 0.5f);
        mx::eval(q2, w2, b2);
        std::array<const Array*, 2> banks2{&b1, &b2};
        std::array<int, 2> pasts{past, past + 16 * glm::pool_width};
        std::array<int, 2> contexts{context, (pools + 16) * glm::pool_width};
        auto ids_b = glm::select_decode_batch(q2, w2, banks2, pasts, contexts, 2);
        check(ids_b.has_value(), "select_decode_batch must succeed");
        mx::eval(*ids_b);
        check(glm::fast_select_counts.batch_disabled == before.batch_disabled,
              "select_decode_batch probe unexpectedly disabled fast path");
    }

    std::printf("PASS decode_pool_scores_heads_vec_mechanical (+2B/+4B, tail pools, qNaN/Inf/-0, single/batch, probes)\n");
}

void bench_decode_pool_scores_heads() {
    auto verify_bits = [](const Array& a, const Array& b, const std::string& label) {
        auto va = mx::view(a, mx::uint16);
        auto vb = mx::view(b, mx::uint16);
        mx::eval(va, vb);
        check(mx::array_equal(va, vb).item<bool>(), "bench bitwise mismatch: " + label);
    };

    auto run_3arm_abba = [&](const std::string& cell, auto run_a, auto run_b1, auto run_b2) {
        auto measure_pair = [&](auto fn0, auto fn1) {
            std::vector<double> t0v, t1v;
            t0v.reserve(16);
            t1v.reserve(16);
            fn0();
            fn1();
            mx::synchronize();
            for (int cyc = 0; cyc < 8; ++cyc) {
                for (int arm : {0, 1, 1, 0}) {
                    mx::synchronize();
                    const auto t0 = std::chrono::steady_clock::now();
                    if (arm == 0) fn0(); else fn1();
                    mx::synchronize();
                    const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    (arm == 0 ? t0v : t1v).push_back(ms);
                }
            }
            std::sort(t0v.begin(), t0v.end());
            std::sort(t1v.begin(), t1v.end());
            return std::pair<double, double>{0.5 * (t0v[7] + t0v[8]), 0.5 * (t1v[7] + t1v[8])};
        };
        auto [base1, b1] = measure_pair(run_a, run_b1);
        auto [base2, b2] = measure_pair(run_a, run_b2);
        const double gain_b1 = (base1 - b1) / base1 * 100.0;
        const double gain_b2 = (base2 - b2) / base2 * 100.0;
        std::printf("CSV,%s,%.4f,%.4f,%+.2f%%,%.4f,%.4f,%+.2f%%\n",
                    cell.c_str(), base1, b1, gain_b1, base2, b2, gain_b2);
        std::fflush(stdout);
    };

    std::printf("CSV,cell,base_vs_b1_ms,b1_p16_ms,gain_b1,base_vs_b2_ms,b2_p32_ms,gain_b2\n");
    constexpr int layers = 12;

    // Single-lane cells: 64K (16,000 pools) and 200K (50,000 pools) x ROWS in {1, 2}.
    for (int pools : {16000, 50000}) {
        std::vector<Array> banks;
        banks.reserve(layers);
        for (int l = 0; l < layers; ++l) {
            banks.push_back(random_bf16({pools, glm::index_dim}, 12000 + pools + l, 0.5f));
        }
        mx::eval(banks);
        for (int rows : {1, 2}) {
            auto q = random_bf16({rows, glm::index_heads, glm::index_dim}, 12100 + pools + rows, 0.5f);
            auto w = random_bf16({rows, glm::index_heads}, 12200 + pools + rows, 0.5f);
            mx::eval(q, w);

            // Bitwise 0-ULP check on layer 0 before timing.
            setenv("VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC", "0", 1);
            auto ref_a = glm::decode_pool_scores_heads(q, w, banks[0], 1, 16);
            setenv("VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC", "1", 1);
            auto out_b1 = glm::decode_pool_scores_heads(q, w, banks[0], 1, 16);
            auto out_b2 = glm::decode_pool_scores_heads(q, w, banks[0], 1, 32);
            const std::string cell = "single_" + std::string(pools == 16000 ? "64k" : "200k") +
                "_r" + std::to_string(rows);
            verify_bits(out_b1, ref_a, cell + " b1");
            verify_bits(out_b2, ref_a, cell + " b2");

            run_3arm_abba(
                cell,
                [&] {
                    setenv("VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC", "0", 1);
                    std::vector<Array> outs;
                    outs.reserve(layers);
                    for (int l = 0; l < layers; ++l)
                        outs.push_back(glm::decode_pool_scores_heads(q, w, banks[l], 1, 16));
                    mx::eval(std::move(outs));
                },
                [&] {
                    setenv("VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC", "1", 1);
                    std::vector<Array> outs;
                    outs.reserve(layers);
                    for (int l = 0; l < layers; ++l)
                        outs.push_back(glm::decode_pool_scores_heads(q, w, banks[l], 1, 16));
                    mx::eval(std::move(outs));
                },
                [&] {
                    setenv("VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC", "1", 1);
                    std::vector<Array> outs;
                    outs.reserve(layers);
                    for (int l = 0; l < layers; ++l)
                        outs.push_back(glm::decode_pool_scores_heads(q, w, banks[l], 1, 32));
                    mx::eval(std::move(outs));
                });
        }
    }

    // Batch W=4 cells: 64K and 200K heterogeneous pool counts x ROWS in {1, 2}.
    const std::array<std::pair<const char*, std::array<int, 4>>, 2> batch_sets{{
        {"64k", {15500, 15700, 15900, 16000}},
        {"200k", {48500, 49200, 49800, 50000}},
    }};
    for (const auto& [name, pset] : batch_sets) {
        constexpr int W = 4;
        const int max_pools = *std::max_element(pset.begin(), pset.end());
        std::array<int32_t, 16> bounds_host{};
        for (int l = 0; l < W; ++l) {
            bounds_host[l * 4 + 0] = pset[l] * glm::pool_width - 1;
            bounds_host[l * 4 + 1] = pset[l] * glm::pool_width;
            bounds_host[l * 4 + 2] = pset[l];
            bounds_host[l * 4 + 3] = max_pools;
        }
        Array bounds(bounds_host.data(), {16}, mx::int32);
        mx::eval(bounds);

        std::vector<std::array<Array, W>> layer_banks;
        layer_banks.reserve(layers);
        for (int ly = 0; ly < layers; ++ly) {
            layer_banks.push_back({
                random_bf16({pset[0], glm::index_dim}, 13000 + max_pools + ly * 10 + 0, 0.5f),
                random_bf16({pset[1], glm::index_dim}, 13000 + max_pools + ly * 10 + 1, 0.5f),
                random_bf16({pset[2], glm::index_dim}, 13000 + max_pools + ly * 10 + 2, 0.5f),
                random_bf16({pset[3], glm::index_dim}, 13000 + max_pools + ly * 10 + 3, 0.5f),
            });
            mx::eval(layer_banks.back()[0], layer_banks.back()[1],
                     layer_banks.back()[2], layer_banks.back()[3]);
        }

        for (int rows : {1, 2}) {
            auto q = random_bf16({W * rows, glm::index_heads, glm::index_dim}, 13500 + max_pools + rows, 0.5f);
            auto w = random_bf16({W * rows, glm::index_heads}, 13600 + max_pools + rows, 0.5f);
            mx::eval(q, w);

            std::array<const Array*, W> b0_ptrs{
                &layer_banks[0][0], &layer_banks[0][1], &layer_banks[0][2], &layer_banks[0][3]};
            setenv("VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC", "0", 1);
            auto ref_a = glm::decode_pool_scores_heads_batch(q, w, b0_ptrs, bounds, rows, max_pools, 1, 16);
            setenv("VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC", "1", 1);
            auto out_b1 = glm::decode_pool_scores_heads_batch(q, w, b0_ptrs, bounds, rows, max_pools, 1, 16);
            auto out_b2 = glm::decode_pool_scores_heads_batch(q, w, b0_ptrs, bounds, rows, max_pools, 1, 32);
            mx::eval(ref_a, out_b1, out_b2);
            const std::string cell = "batch_w4_" + std::string(name) + "_r" + std::to_string(rows);
            for (int l = 0; l < W; ++l) {
                const int r0 = l * rows, r1 = r0 + rows;
                verify_bits(mx::slice(out_b1, {r0, 0}, {r1, pset[l]}),
                            mx::slice(ref_a, {r0, 0}, {r1, pset[l]}), cell + " b1");
                verify_bits(mx::slice(out_b2, {r0, 0}, {r1, pset[l]}),
                            mx::slice(ref_a, {r0, 0}, {r1, pset[l]}), cell + " b2");
            }

            run_3arm_abba(
                cell,
                [&] {
                    setenv("VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC", "0", 1);
                    std::vector<Array> outs;
                    outs.reserve(layers);
                    for (int ly = 0; ly < layers; ++ly) {
                        std::array<const Array*, W> ptrs{
                            &layer_banks[ly][0], &layer_banks[ly][1],
                            &layer_banks[ly][2], &layer_banks[ly][3]};
                        outs.push_back(glm::decode_pool_scores_heads_batch(
                            q, w, ptrs, bounds, rows, max_pools, 1, 16));
                    }
                    mx::eval(std::move(outs));
                },
                [&] {
                    setenv("VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC", "1", 1);
                    std::vector<Array> outs;
                    outs.reserve(layers);
                    for (int ly = 0; ly < layers; ++ly) {
                        std::array<const Array*, W> ptrs{
                            &layer_banks[ly][0], &layer_banks[ly][1],
                            &layer_banks[ly][2], &layer_banks[ly][3]};
                        outs.push_back(glm::decode_pool_scores_heads_batch(
                            q, w, ptrs, bounds, rows, max_pools, 1, 16));
                    }
                    mx::eval(std::move(outs));
                },
                [&] {
                    setenv("VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC", "1", 1);
                    std::vector<Array> outs;
                    outs.reserve(layers);
                    for (int ly = 0; ly < layers; ++ly) {
                        std::array<const Array*, W> ptrs{
                            &layer_banks[ly][0], &layer_banks[ly][1],
                            &layer_banks[ly][2], &layer_banks[ly][3]};
                        outs.push_back(glm::decode_pool_scores_heads_batch(
                            q, w, ptrs, bounds, rows, max_pools, 1, 32));
                    }
                    mx::eval(std::move(outs));
                });
        }
    }
    unsetenv("VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC");
}

void test_batch_sampled_mtp(SyntheticModel& model) {
    auto embed = [&](std::span<const uint32_t> ids) {
        Array idx(ids.data(), {static_cast<int>(ids.size())}, mx::uint32);
        return mx::take(*model.embed_table, idx, 0);
    };
    const size_t word_count = (static_cast<size_t>(glm::vocabulary) + 31u) / 32u;
    const uint32_t verify_flags = schedule_flags | 4u;

    auto make_params = [](uint64_t seed, uint64_t abs_pos, float temp, int top_k, float top_p,
                          float presence_penalty, bool has_seen) {
        sampling::Params p{};
        p.seed = seed;
        p.abs_pos = abs_pos;
        p.temperature = temp;
        p.top_p_q20 = static_cast<uint32_t>(std::lround(
            static_cast<double>(top_p) * static_cast<double>(sampling::top_p_one)));
        p.top_k = static_cast<uint32_t>(top_k);
        p.flags = has_seen ? sampling::flag_seen : 0u;
        p.presence_penalty = presence_penalty;
        return p;
    };
    auto set_bit = [](std::vector<uint32_t>& words, uint32_t token) {
        if ((token >> 5) < words.size()) {
            words[token >> 5] |= 1u << (token & 31u);
        }
    };
    auto compare_sampled_state = [&](const LaneBundle& a, const LaneBundle& b,
                                     const std::string& tag) {
        compare_lane_state(a.trunk, a.state, b.trunk, b.state, tag);
        check(a.state.sampled_draft.has_value() == b.state.sampled_draft.has_value(),
              tag + " sampled_draft presence");
        if (a.state.sampled_draft) {
            check(a.state.sampled_draft->token == b.state.sampled_draft->token &&
                  a.state.sampled_draft->abs_pos == b.state.sampled_draft->abs_pos,
                  tag + " sampled_draft meta");
            compare_bits(a.state.sampled_draft->q_probs, b.state.sampled_draft->q_probs,
                         tag + " sampled_draft q_probs");
        }
    };

    setenv("VESPERFORGE_GLM_MTP_VERIFY_DONATION", "1", 1);

    // 1. Multi-step bit-exact parity across W=2..4 with top_k, top_p, presence_penalty,
    // donation probe, and cache root audit enabled.
    for (const size_t width : {2u, 3u, 4u}) {
        mx::synchronize();
        mx::clear_cache();
        constexpr int context = 2120;
        const std::array<int, 4> base_positions{128, 2047, 2051, 2055};
        std::vector<LaneBundle> ref_lanes, batch_lanes;
        ref_lanes.reserve(width);
        batch_lanes.reserve(width);
        std::vector<int> cur_pos(width);
        std::vector<uint32_t> tok0s(width);
        std::vector<uint32_t> draft1s(width);
        std::vector<std::vector<uint32_t>> ref_seen(width, std::vector<uint32_t>(word_count, 0u));
        std::vector<std::vector<uint32_t>> bat_seen(width, std::vector<uint32_t>(word_count, 0u));
        for (size_t n = 0; n < width; ++n) {
            cur_pos[n] = base_positions[n];
            tok0s[n] = static_cast<uint32_t>(17 + n * 29);
            const uint64_t seed = 9100 + width * 500 + n * 97;
            ref_lanes.emplace_back(cur_pos[n], context, seed, tok0s[n]);
            batch_lanes.emplace_back(cur_pos[n], context, seed, tok0s[n]);
            ref_lanes[n].state.drafted_input.reset();
            batch_lanes[n].state.drafted_input.reset();
            ref_lanes[n].state.cache = seed_layer_cache(glm::layers, cur_pos[n] - 1, context, seed + 900, true);
            batch_lanes[n].state.cache = seed_layer_cache(glm::layers, cur_pos[n] - 1, context, seed + 900, true);

            set_bit(ref_seen[n], tok0s[n]);
            set_bit(bat_seen[n], tok0s[n]);
            const auto p0 = make_params(0x5a17u + n, static_cast<uint64_t>(cur_pos[n] + 1),
                                        0.8f, 32, 0.9f, 0.4f, true);
            const glm_schedule::Decode d_sched(verify_flags, 8);
            const uint32_t rd = glm_mtp::draft_sampled(
                model.weights, model.nextn, ref_lanes[n].state, tok0s[n],
                embed({&tok0s[n], 1}), p0, {}, ref_seen[n], d_sched);
            const uint32_t bd = glm_mtp::draft_sampled(
                model.weights, model.nextn, batch_lanes[n].state, tok0s[n],
                embed({&tok0s[n], 1}), p0, {}, bat_seen[n], d_sched);
            check(rd == bd, "initial sampled draft mismatch");
            draft1s[n] = rd;
        }

        for (int step = 0; step < 3; ++step) {
            std::vector<glm_mtp::Step> ref_steps(width);
            std::vector<glm_mtp::BatchSampledVerifyLane> batch_inputs;
            batch_inputs.reserve(width);
            for (size_t n = 0; n < width; ++n) {
                const auto p = make_params(0x5a17u + n, static_cast<uint64_t>(cur_pos[n] + 1),
                                           0.8f, 32, 0.9f, 0.4f, true);
                glm_schedule::Decode ref_sched(verify_flags, 8);
                ref_steps[n] = glm_mtp::verify_mtp2_sampled(
                    model.weights, model.trunk, model.nextn, ref_lanes[n].trunk, ref_lanes[n].state,
                    tok0s[n], draft1s[n], cur_pos[n], context, 8u, p, ref_seen[n], {}, ref_sched, embed);
                batch_inputs.push_back({batch_lanes[n].trunk, &batch_lanes[n].state,
                                        tok0s[n], draft1s[n], cur_pos[n], context, 8u, p,
                                        bat_seen[n], {}});
            }
            glm_schedule::Decode bat_sched(verify_flags, 8);
            size_t active_width = 0;
            const auto bat_steps = glm_mtp::verify_mtp2_sampled_batch(
                model.weights, model.trunk, model.nextn, batch_inputs, bat_sched, embed, &active_width);
            check(active_width == width && bat_steps.size() == width, "sampled batch active width");
            for (size_t n = 0; n < width; ++n) {
                const auto tag = "sampled parity W=" + std::to_string(width) +
                    " step=" + std::to_string(step) + " lane=" + std::to_string(n);
                check(bat_steps[n].tokens == ref_steps[n].tokens &&
                      bat_steps[n].count == ref_steps[n].count &&
                      bat_steps[n].next_draft == ref_steps[n].next_draft, tag + " step");
                check(bat_steps[n].count == 1u || bat_steps[n].count == 2u, tag + " count");
                check(bat_steps[n].next_draft != glm_mtp::no_draft, tag + " next_draft");
                compare_sampled_state(batch_lanes[n], ref_lanes[n], tag);
                if (bat_steps[n].count == 2u) {
                    set_bit(ref_seen[n], draft1s[n]);
                    set_bit(bat_seen[n], draft1s[n]);
                }
                cur_pos[n] += static_cast<int>(bat_steps[n].count);
                tok0s[n] = bat_steps[n].tokens[bat_steps[n].count - 1u];
                set_bit(ref_seen[n], tok0s[n]);
                set_bit(bat_seen[n], tok0s[n]);
                draft1s[n] = bat_steps[n].next_draft;
            }
        }
        std::printf("PASS sampled_mtp parity W=%zu (3 steps, donation+audit, 0 ULP)\n", width);
    }

    // 2. W=1 grammar constraint: row 1 mask depends on row 0 emitted token, and empty next-draft
    // mask preserves the committed trunk while clearing the next proposal.
    {
        mx::synchronize();
        mx::clear_cache();
        constexpr int pos = 40;
        constexpr int context = 128;
        constexpr uint32_t tok0 = 23;
        const auto make_drafted = [&](uint64_t seed, const std::vector<uint32_t>& init_mask) {
            LaneBundle b(pos, context, seed, tok0);
            b.state.drafted_input.reset();
            b.state.cache = seed_layer_cache(glm::layers, pos - 1, context, seed + 900, true);
            auto p = make_params(0x7711u, pos + 1, 0.7f, 0, 1.0f, 0.0f, false);
            p.flags |= sampling::flag_mask;
            const glm_schedule::Decode d_sched(verify_flags, 8);
            const uint32_t d1 = glm_mtp::draft_sampled(
                model.weights, model.nextn, b.state, tok0, embed({&tok0, 1}), p, init_mask, {}, d_sched);
            return std::pair{std::move(b), d1};
        };

        std::vector<uint32_t> row0_mask(word_count, 0u);
        set_bit(row0_mask, 5);
        set_bit(row0_mask, 7);
        set_bit(row0_mask, 9);

        struct GrammarCtx {
            std::vector<uint32_t> row0_mask;
            bool empty_next = false;
            std::vector<std::pair<int, uint32_t>> advanced;
            uint32_t row0_emitted = 0;
        };
        auto fill_mask_fn = [](void* raw_ctx, int row, uint32_t* out, size_t n) -> bool {
            auto& ctx = *static_cast<GrammarCtx*>(raw_ctx);
            std::fill_n(out, n, 0u);
            auto allow = [&](uint32_t t) {
                if ((t >> 5) < n) {
                    out[t >> 5] |= 1u << (t & 31u);
                }
            };
            if (row == 0) {
                std::copy_n(ctx.row0_mask.data(), n, out);
                return true;
            }
            if (row == 1) {
                const uint32_t base = (ctx.row0_emitted + 11u) % glm::vocabulary;
                allow(base);
                allow((base + 1u) % glm::vocabulary);
                return true;
            }
            if (ctx.empty_next) {
                return true;
            }
            allow(31);
            allow(33);
            return true;
        };
        auto advance_fn = [](void* raw_ctx, int row, uint32_t tok) -> bool {
            auto& ctx = *static_cast<GrammarCtx*>(raw_ctx);
            ctx.advanced.emplace_back(row, tok);
            if (row == 0) {
                ctx.row0_emitted = tok;
            }
            return true;
        };
        auto check_adv_fn = [](void*, int, uint32_t) -> bool { return false; };

        auto [g1, d1] = make_drafted(12345u, row0_mask);
        GrammarCtx ctx1{row0_mask, false, {}, 0};
        GreedyGrammarOracle oracle1{&ctx1, check_adv_fn, fill_mask_fn, advance_fn};
        const auto p = make_params(0x7711u, pos + 1, 0.7f, 0, 1.0f, 0.0f, false);
        glm_schedule::Decode s1(verify_flags, 8);
        const auto step1 = glm_mtp::verify_mtp2_sampled(
            model.weights, model.trunk, model.nextn, g1.trunk, g1.state,
            tok0, d1, pos, context, 8u, p, {}, {}, s1, embed, &oracle1);
        check(step1.count == 1u || step1.count == 2u, "grammar step1 count");
        check(step1.tokens[0] == 5u || step1.tokens[0] == 7u || step1.tokens[0] == 9u,
              "grammar row0 token outside mask");
        check(ctx1.advanced.size() == step1.count && ctx1.advanced[0] == std::pair{0, step1.tokens[0]},
              "grammar row0 advance");
        if (step1.count == 2u) {
            const uint32_t base = (step1.tokens[0] + 11u) % glm::vocabulary;
            check(step1.tokens[1] == base || step1.tokens[1] == (base + 1u) % glm::vocabulary,
                  "grammar row1 token outside dependent mask");
            check(ctx1.advanced[1] == std::pair{1, step1.tokens[1]}, "grammar row1 advance");
        }
        check(step1.next_draft == 31u || step1.next_draft == 33u,
              "grammar next_draft outside mask");

        auto [g2, d2] = make_drafted(12345u, row0_mask);
        GrammarCtx ctx2{row0_mask, true, {}, 0};
        GreedyGrammarOracle oracle2{&ctx2, check_adv_fn, fill_mask_fn, advance_fn};
        glm_schedule::Decode s2(verify_flags, 8);
        const auto step2 = glm_mtp::verify_mtp2_sampled(
            model.weights, model.trunk, model.nextn, g2.trunk, g2.state,
            tok0, d2, pos, context, 8u, p, {}, {}, s2, embed, &oracle2);
        check(step2.count == step1.count && step2.tokens == step1.tokens,
              "empty next-draft mask must preserve committed tokens");
        check(step2.next_draft == glm_mtp::no_draft && !g2.state.valid,
              "empty next-draft mask must clear proposal and invalidate head");
        for (int i = 0; i < glm::layers; ++i) {
            compare_opt_bits(g2.trunk[i].conv, g1.trunk[i].conv, "grammar trunk conv");
            compare_opt_bits(g2.trunk[i].recurrent, g1.trunk[i].recurrent, "grammar trunk recurrent");
            if (glm::sparse(i)) {
                check(g2.trunk[i].latent.size() == g1.trunk[i].latent.size(), "grammar trunk latent len");
                compare_bits(g2.trunk[i].latent.active(), g1.trunk[i].latent.active(), "grammar trunk latent");
            }
        }
        std::printf("PASS sampled_mtp W=1 grammar constraint and empty next-draft preservation\n");
    }

    // 3. S1 reject rollback and S1 stop_ids truncation rollback match unspeculated single-step
    // decode logits at 0 ULP with donation probe and cache root audit enabled.
    for (const bool test_stop_trunc : {false, true}) {
        mx::synchronize();
        mx::clear_cache();
        constexpr int pos = 2051;
        constexpr int context = 2100;
        constexpr uint32_t tok0 = 19;
        const uint64_t seed = test_stop_trunc ? 14200u : 14100u;
        LaneBundle spec(pos, context, seed, tok0);
        LaneBundle ctrl(pos, context, seed, tok0);
        mx::synchronize();
        spec.state.drafted_input.reset();
        spec.state.cache = seed_layer_cache(glm::layers, pos - 1, context, seed + 900, true);
        const auto p = test_stop_trunc
            ? make_params(0x9922u, pos + 1, 1.0f, 0, 1.0f, 0.0f, false)
            : make_params(0x9922u, pos + 1, 0.75f, 16, 0.95f, 0.0f, false);
        const glm_schedule::Decode d_sched(verify_flags, 8);
        const uint32_t drafted = glm_mtp::draft_sampled(
            model.weights, model.nextn, spec.state, tok0, embed({&tok0, 1}), p, {}, {}, d_sched);

        std::vector<uint32_t> eos;
        if (test_stop_trunc) {
            // Force S1 stop truncation by setting q_probs[drafted] tiny under full softmax
            // so p_d >= q_d accepts drafted and stop_ids truncates back to S1.
            std::vector<float> tiny_q(glm::vocabulary, 0.0f);
            tiny_q[drafted] = 1e-37f;
            spec.state.sampled_draft->q_probs = Array(tiny_q.data(), {glm::vocabulary}, mx::float32);
            mx::eval(spec.state.sampled_draft->q_probs);
            eos = {drafted};
        } else {
            // Force S1 rejection by picking a token with zero target mass relative to huge q[draft1].
            std::vector<float> high_q(glm::vocabulary, 0.0f);
            const uint32_t force_reject_tok = (drafted + 1u) % glm::vocabulary;
            high_q[force_reject_tok] = 1.0f;
            spec.state.sampled_draft->token = force_reject_tok;
            spec.state.sampled_draft->q_probs = Array(high_q.data(), {glm::vocabulary}, mx::float32);
            mx::eval(spec.state.sampled_draft->q_probs);
        }
        const uint32_t verify_draft = spec.state.sampled_draft->token;
        glm_schedule::Decode v_sched(verify_flags, 8);
        const auto step = glm_mtp::verify_mtp2_sampled(
            model.weights, model.trunk, model.nextn, spec.trunk, spec.state,
            tok0, verify_draft, pos, context, 8u, p, {}, eos, v_sched, embed);
        check(step.count == 1u, test_stop_trunc ? "stop trunc must commit 1" : "reject must commit 1");
        if (test_stop_trunc) {
            check(step.tokens[0] == drafted, "stop trunc must emit terminal drafted token");
            check(step.next_draft == glm_mtp::no_draft, "stop trunc must not draft next");
        }

        // Advance unspeculated control trunk by one plain decode step on tok0.
        {
            glm_schedule::Decode c_sched(verify_flags, 8);
            auto last = glm::forward(model.weights, model.trunk, ctrl.trunk, embed({&tok0, 1}),
                                     &c_sched, true);
            auto scores = model.weights.linear(last, "lm_head");
            c_sched.readout(scores);
        }
        // Now run one more plain decode step on both trunks with the same next token and compare logits bit-for-bit.
        const uint32_t probe_tok = step.tokens[0];
        glm_schedule::Decode s_next(verify_flags, 8);
        auto spec_last = glm::forward(model.weights, model.trunk, spec.trunk, embed({&probe_tok, 1}),
                                      &s_next, true);
        auto spec_scores = model.weights.linear(spec_last, "lm_head");
        s_next.readout(spec_scores);

        glm_schedule::Decode c_next(verify_flags, 8);
        auto ctrl_last = glm::forward(model.weights, model.trunk, ctrl.trunk, embed({&probe_tok, 1}),
                                      &c_next, true);
        auto ctrl_scores = model.weights.linear(ctrl_last, "lm_head");
        c_next.readout(ctrl_scores);

        compare_bits(spec_scores, ctrl_scores,
                     test_stop_trunc ? "S1 stop trunc next-step logits" : "S1 reject next-step logits");
        std::printf("PASS sampled_mtp %s rollback matches unspeculated decode at 0 ULP\n",
                    test_stop_trunc ? "S1 stop truncation" : "S1 reject");
    }

    // 4. Single-lane count==0 atomic rollback in a W=3 batch: pre-trunk mismatch and post-trunk non-finite.
    for (const bool post_trunk_nan : {false, true}) {
        mx::synchronize();
        mx::clear_cache();
        constexpr size_t width = 3;
        constexpr int pos = 35;
        constexpr int context = 128;
        constexpr uint32_t poison = glm::vocabulary - 2;
        std::vector<LaneBundle> bat, ctrl;
        bat.reserve(width);
        ctrl.reserve(width);
        std::vector<uint32_t> tok0s(width), draft1s(width);
        for (size_t n = 0; n < width; ++n) {
            tok0s[n] = static_cast<uint32_t>(30 + n * 7);
            const uint64_t seed = (post_trunk_nan ? 16200u : 16100u) + n * 100;
            bat.emplace_back(pos, context, seed, tok0s[n]);
            ctrl.emplace_back(pos, context, seed, tok0s[n]);
            mx::synchronize();
            bat[n].state.drafted_input.reset();
            ctrl[n].state.drafted_input.reset();
            bat[n].state.cache = seed_layer_cache(glm::layers, pos - 1, context, seed + 900, true);
            ctrl[n].state.cache = seed_layer_cache(glm::layers, pos - 1, context, seed + 900, true);
            const auto p = make_params(0x3344u + n, pos + 1, 0.8f, 16, 0.9f, 0.0f, false);
            const glm_schedule::Decode d_sched(verify_flags, 8);
            draft1s[n] = glm_mtp::draft_sampled(
                model.weights, model.nextn, bat[n].state, tok0s[n], embed({&tok0s[n], 1}), p, {}, {}, d_sched);
            const uint32_t cd = glm_mtp::draft_sampled(
                model.weights, model.nextn, ctrl[n].state, tok0s[n], embed({&tok0s[n], 1}), p, {}, {}, d_sched);
            check(draft1s[n] == cd, "rollback setup draft mismatch");
        }
        if (!post_trunk_nan) {
            bat[1].state.sampled_draft->abs_pos += 1u;
        } else {
            bat[1].state.drafted_input = poison;
            tok0s[1] = poison;
        }
        auto maybe_poison_embed = [&](std::span<const uint32_t> ids) {
            auto rows = embed(ids);
            if (!post_trunk_nan) {
                return rows;
            }
            for (size_t k = 0; k < ids.size(); ++k) {
                if (ids[k] == poison) {
                    const int r = static_cast<int>(k);
                    rows = mx::slice_update(
                        rows, mx::full({1, glm::hidden}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16),
                        {r, 0}, {r + 1, glm::hidden});
                }
            }
            return rows;
        };
        std::vector<glm_mtp::BatchSampledVerifyLane> inputs;
        for (size_t n = 0; n < width; ++n) {
            const auto p = make_params(0x3344u + n, pos + 1, 0.8f, 16, 0.9f, 0.0f, false);
            inputs.push_back({bat[n].trunk, &bat[n].state, tok0s[n], draft1s[n],
                              pos, context, 8u, p, {}, {}});
        }
        glm_schedule::Decode b_sched(verify_flags, 8);
        size_t active_width = 0;
        const auto steps = glm_mtp::verify_mtp2_sampled_batch(
            model.weights, model.trunk, model.nextn, inputs, b_sched, maybe_poison_embed, &active_width);
        check(active_width == (post_trunk_nan ? 3u : 2u), "rollback active_width");
        check(steps[1].count == 0u && steps[1].next_draft == glm_mtp::no_draft && !bat[1].state.valid,
              "faulty lane must return count=0 and invalidate head");
        glm_mtp::invalidate(ctrl[1].state);
        compare_lane_state(bat[1].trunk, bat[1].state, ctrl[1].trunk, ctrl[1].state,
                           post_trunk_nan ? "post-trunk NaN rollback" : "pre-trunk mismatch rollback");
        for (const size_t n : {0u, 2u}) {
            const auto p = make_params(0x3344u + n, pos + 1, 0.8f, 16, 0.9f, 0.0f, false);
            glm_schedule::Decode ref_sched(verify_flags, 8);
            const auto ref = glm_mtp::verify_mtp2_sampled(
                model.weights, model.trunk, model.nextn, ctrl[n].trunk, ctrl[n].state,
                tok0s[n], draft1s[n], pos, context, 8u, p, {}, {}, ref_sched, embed);
            check(steps[n].tokens == ref.tokens && steps[n].count == ref.count &&
                  steps[n].next_draft == ref.next_draft, "healthy neighbor step mismatch");
            compare_sampled_state(bat[n], ctrl[n], "healthy neighbor state");
        }
        std::printf("PASS sampled_mtp %s atomic rollback (neighbors 0 ULP)\n",
                    post_trunk_nan ? "post-trunk NaN" : "pre-trunk mismatch");
    }

    // 5. VESPERFORGE_GLM_MTP_ASYNC_OBSERVE=1 observe followed immediately by draft_sampled.
    {
        constexpr int past = 2051;
        constexpr int context = 2200;
        constexpr uint32_t tok = 55;
        auto make_head = [&] {
            glm_mtp::State st(context);
            st.cache = seed_layer_cache(glm::layers, past, context, 18100u, true);
            st.pending = random_bf16({1, glm::hidden}, 18200u, 0.2f);
            mx::eval(*st.pending);
            mx::synchronize();
            return st;
        };
        const auto raw = random_bf16({8, glm::hidden}, 18300u, 0.2f);
        const auto emb_seq = random_bf16({8, glm::hidden}, 18400u, 0.2f);
        mx::eval(raw, emb_seq);
        mx::synchronize();
        const auto p = make_params(0x8811u, past + 9, 0.8f, 32, 0.9f, 0.0f, false);
        const glm_schedule::Decode d_sched(verify_flags, 8);

        auto st_async = make_head();
        setenv("VESPERFORGE_GLM_MTP_ASYNC_OBSERVE", "1", 1);
        glm_mtp::observe(model.weights, st_async, raw, emb_seq, tok);
        const uint32_t d_async = glm_mtp::draft_sampled(
            model.weights, model.nextn, st_async, tok, embed({&tok, 1}), p, {}, {}, d_sched);

        auto st_sync = make_head();
        setenv("VESPERFORGE_GLM_MTP_ASYNC_OBSERVE", "0", 1);
        glm_mtp::observe(model.weights, st_sync, raw, emb_seq, tok);
        const uint32_t d_sync = glm_mtp::draft_sampled(
            model.weights, model.nextn, st_sync, tok, embed({&tok, 1}), p, {}, {}, d_sched);
        unsetenv("VESPERFORGE_GLM_MTP_ASYNC_OBSERVE");

        check(d_async == d_sync, "async observe draft_sampled token mismatch");
        check(st_async.sampled_draft.has_value() && st_sync.sampled_draft.has_value(),
              "async observe sampled_draft missing");
        compare_bits(st_async.sampled_draft->q_probs, st_sync.sampled_draft->q_probs,
                     "async observe draft_sampled q_probs");
        std::printf("PASS sampled_mtp ASYNC_OBSERVE=1 zero-race parity\n");
    }

    unsetenv("VESPERFORGE_GLM_MTP_VERIFY_DONATION");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        mx::set_default_device(mx::Device::gpu);
        if (mx::default_device() != mx::Device::gpu) {
            std::printf("SKIP requires Metal GPU\n");
            return 0;
        }
        mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
        if (argc == 2 && std::string_view(argv[1]) == "bench-pool-mla") {
            bench_pool_and_mixed_mla();
            std::printf("ALL PASSED\n");
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "bench-pool-scores") {
            test_decode_pool_scores_heads_vec_mechanical();
            bench_decode_pool_scores_heads();
            std::printf("ALL PASSED\n");
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "bench-draft-norms") {
            test_draft_batch_fused_norms_mechanical();
            bench_draft_batch_fused_norms();
            std::printf("ALL PASSED\n");
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "narrow-tail") {
            test_narrowing_batch_builds_no_pipeline();
            std::printf("ALL PASSED\n");
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "inflight-draft") {
            auto model = build_synthetic_model();
            test_inflight_draft(model);
            std::printf("ALL PASSED\n");
            return 0;
        }
        test_grouped_decode_donation_stress(200);
        if (argc == 2 && std::string_view(argv[1]) == "donation-stress") {
            std::printf("ALL PASSED\n");
            return 0;
        }
        // The layer tests hold a few hundred MiB. The full model below holds several GiB.
        test_router_rows_dtypes();
        test_kda_lane_pairs();
        test_mla_lane_pairs();
        test_readout_rows();
        test_rotated_shared_moe();
        test_mla_absorb_bf16_rows();
        test_router_and_hc_tiled_mechanical();
        test_append_pools_and_mixed_mla_mechanical();
        test_draft_batch_fused_norms_mechanical();
        test_mla_decode_sdpa_fast_mechanical();
        test_decode_pool_scores_heads_vec_mechanical();
        if (argc == 2 && std::string_view(argv[1]) == "layers") {
            std::printf("ALL PASSED peak_bytes=%zu\n", mx::get_peak_memory());
            return 0;
        }
        auto model = build_synthetic_model();
        test_batch_mtp_nonfinite(model);
        if (argc == 2 && std::string_view(argv[1]) == "mtp-nonfinite") {
            return 0;
        }
        test_batch_sampled_mtp(model);
        if (argc == 2 && std::string_view(argv[1]) == "sampled-mtp") {
            std::printf("ALL PASSED\n");
            return 0;
        }
        test_inflight_draft(model);
        const uint64_t prod_k_before = glm::absorb_bf16_rows_counts.key_calls;
        const uint64_t prod_v_before = glm::absorb_bf16_rows_counts.value_calls;
        test_batch_mtp_parity(model);
        check(glm::absorb_bf16_rows_counts.key_calls > prod_k_before &&
              glm::absorb_bf16_rows_counts.value_calls > prod_v_before,
              "production batch_mtp_parity must hit mla_absorb_bf16_rows for both key and value");
        test_batch_decode_resumes_mtp(model);
        bench_batch_vs_serial(model);
        std::printf("ALL PASSED\n");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
}
