// GLM NextN pair verification parity suite.
// Compile with the same MLX headers and library as build.rs:
// c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_glm_mtp_pair.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o native_glm_mtp_pair
// Run with no arguments for offline deterministic synthetic tests,
// or pass a checkpoint manifest path for full checkpoint parity.
#include "glm_mtp.hpp"
#include "mlx/config.h"
#include "precision_env.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {
using namespace vf;
namespace glm = glm53;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

Weights load_weights(const char* manifest) {
    std::ifstream input(manifest);
    if (!input) {
        throw std::runtime_error("cannot open checkpoint manifest");
    }
    Weights weights;
    for (std::string kind; input >> kind;) {
        if (kind == "shard") {
            std::string shard;
            if (!std::getline(input >> std::ws, shard)) {
                throw std::runtime_error("missing shard path");
            }
            auto [tensors, metadata] = mx::load_safetensors(shard, mx::Device::cpu);
            for (auto& [name, tensor] : tensors) {
                const auto trunk = std::string_view(name).starts_with(glm::trunk);
                const auto nextn = std::string_view(name).starts_with(glm_mtp::prefix);
                if ((trunk && !nextn) || std::string_view(name).starts_with("lm_head.")) {
                    if (!weights.tensors.emplace(name, std::move(tensor)).second) {
                        throw std::runtime_error("duplicate checkpoint tensor " + name);
                    }
                }
            }
        } else if (kind == "quant") {
            std::string name;
            int group, bits;
            if (!(input >> name >> group >> bits)) {
                throw std::runtime_error("invalid quantization entry");
            }
            if (name == "-") {
                weights.defaults = {group, bits};
            } else {
                weights.overrides.emplace(name, Quant{group, bits});
            }
        } else {
            throw std::runtime_error("invalid manifest entry " + kind);
        }
    }
    return weights;
}

Array values(const mx::Shape& shape, uint64_t seed, float scale, mx::Dtype dtype = mx::bfloat16) {
    return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed)),
                      dtype);
}

glm::Cache seed_cache(int layer, int past, int context = 0, uint64_t seed_base = 1300,
                      bool force_mla = false) {
    glm::Cache cache(context > 0 ? context : past + 32);
    const auto seed = seed_base + 8 * static_cast<uint64_t>(layer);
    if (force_mla || glm::sparse(layer)) {
        if (past > 0) {
            cache.latent.append(values({past, glm::rank}, seed, 0.2f));
        }
        const int pools = past / glm::pool_width;
        if (pools > 0) {
            cache.pools.append(values({pools, glm::index_dim}, seed + 1, 0.2f));
        }
        if (const int tail = past % glm::pool_width) {
            cache.keys_tail = values({tail, glm::index_dim}, seed + 2, 0.2f);
            cache.gate_tail = values({tail, glm::index_dim}, seed + 3, 0.2f);
        }
    } else {
        cache.conv = values({3, 3 * glm::heads * glm::kda_dim}, seed + 4, 0.2f);
        cache.recurrent = values({glm::heads, glm::kda_dim, glm::kda_dim}, seed + 5, 0.05f,
                                 mx::float32);
    }
    std::vector<Array> roots;
    glm::retain_cache(cache, roots, nullptr);
    mx::eval(std::move(roots));
    return cache;
}

void compare(const Array& actual, const Array& expected, const std::string& name) {
    if (!glm_g6::same_bits(actual, expected)) {
        throw std::runtime_error("bit mismatch: " + name);
    }
}

void compare(const std::optional<Array>& actual, const std::optional<Array>& expected,
             const std::string& name) {
    if (actual.has_value() != expected.has_value()) {
        throw std::runtime_error("presence mismatch: " + name);
    }
    if (actual) {
        compare(*actual, *expected, name);
    }
}

void compare_single_cache(const glm::Cache& a, const glm::Cache& b, const std::string& name,
                          bool is_sparse) {
    compare(a.conv, b.conv, name + " KDA conv");
    compare(a.recurrent, b.recurrent, name + " KDA recurrent");
    compare(a.keys_tail, b.keys_tail, name + " MLA keys tail");
    compare(a.gate_tail, b.gate_tail, name + " MLA gate tail");
    if (is_sparse) {
        if (a.latent.size() != b.latent.size() || a.pools.size() != b.pools.size()) {
            throw std::runtime_error("length mismatch: " + name);
        }
        if (a.latent.size() > 0) {
            compare(a.latent.active(), b.latent.active(), name + " MLA latent");
        }
        if (a.pools.size() > 0) {
            compare(a.pools.active(), b.pools.active(), name + " MLA pools");
        }
    }
}

void compare_caches(std::span<const glm::Cache> actual, std::span<const glm::Cache> expected,
                    const char* stage) {
    for (int layer = 0; layer < glm::layers; ++layer) {
        const auto name = std::string(stage) + " layer " + std::to_string(layer);
        compare_single_cache(actual[layer], expected[layer], name, glm::sparse(layer));
    }
}

void compare_head_state(const glm_mtp::State& a, const glm_mtp::State& b, const std::string& stage) {
    compare_single_cache(a.cache, b.cache, stage + " head", true);
    compare(a.pending, b.pending, stage + " head pending");
    require(a.drafted_input == b.drafted_input, stage + " head drafted_input mismatch");
    require(a.valid == b.valid, stage + " head valid mismatch");
}

constexpr uint32_t schedule_flags = 1 | 2 | 8 | 32 | 64 | glm_schedule::Decode::early_eval_flag;

std::pair<Array, Array> single(Weights& weights, glm::Parameters& params, std::span<glm::Cache> cache,
                               const Array& embedded) {
    glm_schedule::Decode schedule(schedule_flags, 8);
    std::optional<Array> raw;
    auto normed = glm::forward(weights, params, cache, embedded, &schedule, true, &raw);
    auto logits = weights.linear(normed, "lm_head");
    schedule.readout(logits, *raw);
    return {*raw, logits};
}

uint32_t greedy_pick(const Array& scores) {
    auto out = verify_readout(scores);
    mx::eval(out);
    const auto* words = out.data<uint32_t>();
    require(words[0] != 0u, "non-finite single-row logits");
    return words[1];
}

void parity(Weights& weights, glm::Parameters& params, int past) {
    std::vector<glm::Cache> reference, paired;
    for (int layer = 0; layer < glm::layers; ++layer) {
        // Independent backing buffers let both sides donate their caches.
        reference.push_back(seed_cache(layer, past));
        paired.push_back(seed_cache(layer, past));
    }
    auto inputs = values({3, glm::hidden}, 1200, 0.1f);
    mx::eval(inputs);
    auto [raw0, logits0] = single(weights, params, reference, glm::row_slice(inputs, 0, 1));
    glm_mtp::TrunkMark reference_first, pair_first;
    for (int layer = 0; layer < glm::layers; ++layer) {
        reference_first[layer] = transaction::capture(reference[layer]);
    }
    auto [raw1, logits1] = single(weights, params, reference, glm::row_slice(inputs, 1, 2));

    glm_schedule::Decode schedule(schedule_flags, 8);
    const auto hc_sites_before = glm_hc_decode::counts.sites_by_width[2];
    const auto kda_before = glm_kda_decode::counts.temporal_pairs;
    auto pair = glm_mtp::trunk_pair(weights, params, paired, glm::row_slice(inputs, 0, 2),
                                    schedule, pair_first);
    schedule.readout(pair.raw, pair.scores);
    const auto hc_sites = glm_hc_decode::counts.sites_by_width[2] - hc_sites_before;
    if (hc_sites != 2 * glm::layers) {
        throw std::runtime_error("GLM pair did not exercise all fused HC sites");
    }
    const auto kda_pairs = glm_kda_decode::counts.temporal_pairs - kda_before;
    if (kda_pairs == 0) {
        throw std::runtime_error("GLM pair did not exercise the temporal KDA kernel");
    }
    compare(glm::row_slice(pair.raw, 0, 1), raw0, "raw row 0");
    compare(glm::row_slice(pair.raw, 1, 2), raw1, "raw row 1");
    compare(glm::row_slice(pair.scores, 0, 1), logits0, "logits row 0");
    compare(glm::row_slice(pair.scores, 1, 2), logits1, "logits row 1");
    compare_caches(paired, reference, "accepted pair");

    for (int layer = 0; layer < glm::layers; ++layer) {
        transaction::restore(reference[layer], reference_first[layer]);
        transaction::restore(paired[layer], pair_first[layer]);
    }
    compare_caches(paired, reference, "rejected draft");
    auto alternate = glm::row_slice(inputs, 2, 3);
    auto [expected_raw, expected_scores] = single(weights, params, reference, alternate);
    auto [actual_raw, actual_scores] = single(weights, params, paired, alternate);
    compare(actual_raw, expected_raw, "post-rollback raw");
    compare(actual_scores, expected_scores, "post-rollback logits");
    compare_caches(paired, reference, "after replacement token");

    std::printf("past=%d hc_sites=%llu kda_pairs=%llu raw/logits/accepted/rejected/replacement 0 ULP\n",
                past, static_cast<unsigned long long>(hc_sites),
                static_cast<unsigned long long>(kda_pairs));
    std::fflush(stdout);
}

// Synthetic 45-layer plus NextN model sharing template tensors across layers.
std::tuple<Array, Array, Array> make_q_tensors(
    std::mt19937& rng, const mx::Shape& weight_shape, int groups_per_row, int bits) {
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
    auto [weight, scales, biases] = make_q_tensors(rng, {out_dim, words}, groups, bits);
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

struct SyntheticModel {
    Weights weights;
    glm::Parameters trunk;
    glm_mtp::Parameters nextn;
    std::string embed_name = std::string(glm::trunk) + "embed_tokens";

    Array embed(std::span<const uint32_t> ids) const {
        return weights.embedding(ids, embed_name);
    }
};

SyntheticModel build_synthetic_model() {
    SyntheticModel model;
    auto& w = model.weights;
    w.defaults = {64, 4};
    std::mt19937 rng(20261231u);

    auto embed_weight = values({glm::vocabulary, glm::hidden}, 1001, 0.08f);
    mx::eval(embed_weight);
    w.tensors.emplace(model.embed_name + ".weight", std::move(embed_weight));
    w.tensors.emplace(std::string(glm::trunk) + "norm.weight",
                      mx::ones({glm::hidden}, mx::bfloat16));
    add_q_proj(w, rng, "lm_head", glm::vocabulary, glm::hidden, 4, 64);

    const std::string p0 = glm::layer_name(0);
    const std::string p3 = glm::layer_name(3);
    auto add_hc = [&](const std::string& hc_prefix, uint64_t seed) {
        w.tensors.emplace(hc_prefix + "fn",
                          values({glm_hc_decode::mixes, glm_hc_decode::width}, seed, 0.02f));
        w.tensors.emplace(hc_prefix + "scale", values({3}, seed + 1, 0.1f, mx::float32));
        w.tensors.emplace(hc_prefix + "base",
                          values({glm_hc_decode::mixes}, seed + 2, 0.1f, mx::float32));
    };

    // Layer 0 template: KDA plus dense MLP.
    add_hc(p0 + ".hc_attn_", 2000);
    add_hc(p0 + ".hc_ffn_", 2010);
    w.tensors.emplace(p0 + ".input_layernorm.weight", mx::ones({glm::hidden}, mx::bfloat16));
    w.tensors.emplace(p0 + ".post_attention_layernorm.weight", mx::ones({glm::hidden}, mx::bfloat16));
    {
        const std::string ap = p0 + ".self_attn.";
        add_q_proj(w, rng, ap + "q_proj", glm::heads * glm::kda_dim, glm::hidden, 4);
        add_q_proj(w, rng, ap + "k_proj", glm::heads * glm::kda_dim, glm::hidden, 4);
        add_q_proj(w, rng, ap + "v_proj", glm::heads * glm::kda_dim, glm::hidden, 4);
        add_q_proj(w, rng, ap + "f_a_proj", glm::kda_dim, glm::hidden, 8);
        add_q_proj(w, rng, ap + "g_a_proj", glm::kda_dim, glm::hidden, 8);
        add_q_proj(w, rng, ap + "b_proj", glm::heads, glm::hidden, 8);
        add_q_proj(w, rng, ap + "f_b_proj", glm::heads * glm::kda_dim, glm::kda_dim, 8);
        add_q_proj(w, rng, ap + "g_b_proj", glm::heads * glm::kda_dim, glm::kda_dim, 8);
        add_q_proj(w, rng, ap + "o_proj", glm::hidden, glm::heads * glm::kda_dim, 4);
        w.tensors.emplace(ap + "q_conv1d.weight",
                          values({glm::heads * glm::kda_dim, 1, 4}, 2100, 0.05f));
        w.tensors.emplace(ap + "k_conv1d.weight",
                          values({glm::heads * glm::kda_dim, 1, 4}, 2101, 0.05f));
        w.tensors.emplace(ap + "v_conv1d.weight",
                          values({glm::heads * glm::kda_dim, 1, 4}, 2102, 0.05f));
        w.tensors.emplace(ap + "A_log", values({glm::heads}, 2103, 0.2f, mx::float32));
        w.tensors.emplace(ap + "dt_bias", values({glm::heads * glm::kda_dim}, 2104, 0.1f, mx::float32));
        w.tensors.emplace(ap + "o_norm.weight", mx::ones({glm::kda_dim}, mx::bfloat16));
    }
    add_q_proj(w, rng, p0 + ".mlp.gate_proj", glm_decode_moe::intermediate, glm::hidden, 4);
    add_q_proj(w, rng, p0 + ".mlp.up_proj", glm_decode_moe::intermediate, glm::hidden, 4);
    add_q_proj(w, rng, p0 + ".mlp.down_proj", glm::hidden, glm_decode_moe::intermediate, 4);

    // Layer 3 template: sparse MLA plus MoE.
    add_hc(p3 + ".hc_attn_", 3000);
    add_hc(p3 + ".hc_ffn_", 3010);
    w.tensors.emplace(p3 + ".input_layernorm.weight", mx::ones({glm::hidden}, mx::bfloat16));
    w.tensors.emplace(p3 + ".post_attention_layernorm.weight", mx::ones({glm::hidden}, mx::bfloat16));
    {
        const std::string ap = p3 + ".self_attn.";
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
                          values({glm::index_dim, glm::hidden}, 3100, 0.04f));
        w.tensors.emplace(ix + ".index_kpool_compress_ape",
                          values({glm::pool_width, glm::index_dim}, 3101, 0.05f));
    }
    {
        const std::string mp = p3 + ".mlp";
        w.tensors.emplace(mp + ".gate.weight", values({glm::routed, glm::hidden}, 3200, 0.04f));
        w.tensors.emplace(mp + ".gate.e_score_correction_bias", values({glm::routed}, 3201, 0.02f));
        add_q_proj(w, rng, mp + ".shared_experts.gate_proj", glm_decode_moe::intermediate, glm::hidden, 8);
        add_q_proj(w, rng, mp + ".shared_experts.up_proj", glm_decode_moe::intermediate, glm::hidden, 8);
        add_q_proj(w, rng, mp + ".shared_experts.down_proj", glm::hidden, glm_decode_moe::intermediate, 8);
        auto add_exp = [&](const char* proj, int out_dim, int in_dim) {
            const std::string key = mp + ".switch_mlp." + proj;
            auto [weight, scales, biases] = make_q_tensors(
                rng, {glm::routed, out_dim, in_dim * 4 / 32}, in_dim / 64, 4);
            w.tensors.emplace(key + ".weight", std::move(weight));
            w.tensors.emplace(key + ".scales", std::move(scales));
            w.tensors.emplace(key + ".biases", std::move(biases));
        };
        add_exp("gate_proj", glm_decode_moe::intermediate, glm::hidden);
        add_exp("up_proj", glm_decode_moe::intermediate, glm::hidden);
        add_exp("down_proj", glm::hidden, glm_decode_moe::intermediate);
    }

    for (int i = 0; i < glm::layers; ++i) {
        const auto lp = glm::layer_name(i);
        if (i != 0 && i != 3) {
            w.tensors.emplace(lp + ".input_layernorm.weight", w.get(p0 + ".input_layernorm.weight"));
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

    // Layer 45 NextN head.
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
    glm_mtp::prepare(model.weights, model.nextn);
    return model;
}

struct Frontier {
    std::vector<glm::Cache> trunk;
    glm_mtp::State head;

    Frontier(int pos, int context, uint64_t seed_base, uint32_t tok0)
        : head(context) {
        trunk.reserve(glm::layers);
        for (int i = 0; i < glm::layers; ++i) {
            trunk.push_back(seed_cache(i, pos, context, seed_base));
        }
        head.cache = seed_cache(glm::layers, pos, context, seed_base + 777, true);
        head.pending = values({1, glm::hidden}, seed_base + 999, 0.1f);
        mx::eval(*head.pending);
        head.drafted_input = tok0;
    }
};

struct EnvGuard {
    std::string name;
    std::optional<std::string> prev;
    explicit EnvGuard(std::string key, const char* val) : name(std::move(key)) {
        if (const char* old = std::getenv(name.c_str())) {
            prev = std::string(old);
        }
        if (val) {
            setenv(name.c_str(), val, 1);
        } else {
            unsetenv(name.c_str());
        }
    }
    ~EnvGuard() {
        if (prev) {
            setenv(name.c_str(), prev->c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

// Test 1: trunk_pair matches two sequential M=1 steps at 0 ULP.
void test_trunk_pair_parity(SyntheticModel& model) {
    for (const int past : {65, 2050}) {
        std::vector<glm::Cache> ref_cache, cand_cache;
        for (int i = 0; i < glm::layers; ++i) {
            ref_cache.push_back(seed_cache(i, past, past + 64, 4100 + past));
            cand_cache.push_back(seed_cache(i, past, past + 64, 4100 + past));
        }
        auto inputs = values({2, glm::hidden}, 5200 + past + 2, 0.1f);
        mx::eval(inputs);

        std::vector<Array> ref_raws, ref_scores;
        std::vector<uint32_t> ref_picks;
        for (int r = 0; r < 2; ++r) {
            auto [raw_r, scores_r] = single(
                model.weights, model.trunk, ref_cache, glm::row_slice(inputs, r, r + 1));
            ref_picks.push_back(greedy_pick(scores_r));
            ref_raws.push_back(std::move(raw_r));
            ref_scores.push_back(std::move(scores_r));
        }

        const auto pairs_before = glm_kda_decode::counts.temporal_pairs;
        const auto select_before = glm::fast_select_counts.calls;
        glm_schedule::Decode schedule(schedule_flags, 8);
        glm_mtp::TrunkMark first;
        auto out = glm_mtp::trunk_pair(
            model.weights, model.trunk, cand_cache, inputs, schedule, first);
        schedule.readout(out.raw, out.scores);
        const auto pairs_ran = glm_kda_decode::counts.temporal_pairs - pairs_before;
        require(pairs_ran == 34, "trunk_pair must run temporal KDA on all 34 KDA layers");
        if (past >= 2048) {
            const auto fast_sel = glm::fast_select_counts.calls - select_before;
            require(fast_sel == 11,
                    "sparse trunk_pair must keep fast_decode_select on all 11 MLA layers");
        }

        auto cand_readout = verify_readout(out.scores);
        mx::eval(cand_readout);
        const auto* words = cand_readout.data<uint32_t>();
        for (int r = 0; r < 2; ++r) {
            compare(glm::row_slice(out.raw, r, r + 1), ref_raws[static_cast<size_t>(r)],
                    "trunk_pair raw past=" + std::to_string(past) + " r=" + std::to_string(r));
            compare(glm::row_slice(out.scores, r, r + 1), ref_scores[static_cast<size_t>(r)],
                    "trunk_pair scores past=" + std::to_string(past) + " r=" + std::to_string(r));
            require(words[2 * r] != 0u && words[2 * r + 1] == ref_picks[static_cast<size_t>(r)],
                    "trunk_pair pick mismatch");
        }
        compare_caches(cand_cache, ref_cache, "trunk_pair final");
        std::printf("PASS test_trunk_pair_parity past=%d pairs=%llu 0 ULP\n",
                    past, static_cast<unsigned long long>(pairs_ran));
    }
}

// Test 2: accept and reject rollback for K=1 (M=2),
// followed by 8 plain M=1 decode steps verified at 0 bits against pure M=1.
void test_rollback_and_continue(SyntheticModel& model) {
    const auto embed_fn = [&](std::span<const uint32_t> ids) { return model.embed(ids); };
    const int past = 67;
    const int context = 256;
    const uint32_t tok0 = 42;
    const uint64_t seed_base = 6200;

    // Precompute 10 ground-truth tokens from tok0 via pure M=1 decoding.
    std::vector<uint32_t> gt_tokens{tok0};
    {
        Frontier gt(past, context, seed_base, tok0);
        for (int step = 0; step < 10; ++step) {
            const uint32_t t = gt_tokens.back();
            auto [raw, scores] = single(model.weights, model.trunk, gt.trunk,
                                        model.embed({&t, 1}));
            gt_tokens.push_back(greedy_pick(scores));
        }
    }

    for (const int want_accept : {0, 1}) {
        const int expected_commit = want_accept + 1;
        Frontier cand(past, context, seed_base, tok0);
        Frontier ref(past, context, seed_base, tok0);

        const uint32_t draft1 = want_accept
            ? gt_tokens[1]
            : ((gt_tokens[1] + 1u) % glm::vocabulary);

        glm_schedule::Decode sched(schedule_flags, 8);
        const auto step = glm_mtp::verify_mtp2(
            model.weights, model.trunk, model.nextn, cand.trunk, cand.head,
            tok0, draft1, past, context, {}, sched, embed_fn);

        require(step.count == static_cast<uint32_t>(expected_commit),
                "rollback committed count mismatch for accept=" + std::to_string(want_accept));
        for (int r = 0; r < expected_commit; ++r) {
            require(step.tokens[static_cast<size_t>(r)] == gt_tokens[static_cast<size_t>(r + 1)],
                    "rollback committed token mismatch");
        }
        require(cand.head.cache.latent.size() == past + expected_commit,
                "head cache latent size invariant violated after verify_mtp2");

        // Advance pure M=1 reference by expected_commit tokens and mirror NextN cache.
        for (int r = 0; r < expected_commit; ++r) {
            const uint32_t inp = gt_tokens[static_cast<size_t>(r)];
            auto emb = model.embed({&inp, 1});
            auto [raw, scores] = single(model.weights, model.trunk, ref.trunk, emb);
            const uint32_t picked = greedy_pick(scores);
            require(picked == gt_tokens[static_cast<size_t>(r + 1)], "ref token mismatch");
            glm_mtp::observe(model.weights, ref.head, raw, emb, inp);
        }
        {
            const uint32_t cur = gt_tokens[static_cast<size_t>(expected_commit)];
            glm_schedule::Decode dsched(schedule_flags, 8);
            const uint32_t ref_d1 = glm_mtp::draft(
                model.weights, model.nextn, ref.head, cur, model.embed({&cur, 1}), dsched);
            require(step.next_draft == ref_d1, "next_draft mismatch against serial M=1 reference");
        }

        compare_caches(cand.trunk, ref.trunk, "rollback trunk");
        compare_head_state(cand.head, ref.head, "rollback head");

        // Continue 8 plain M=1 steps after rollback and assert 0-bit parity.
        for (int cont = 0; cont < 8; ++cont) {
            const uint32_t inp = gt_tokens[static_cast<size_t>(expected_commit + cont)];
            auto emb = model.embed({&inp, 1});
            auto [c_raw, c_scores] = single(model.weights, model.trunk, cand.trunk, emb);
            auto [r_raw, r_scores] = single(model.weights, model.trunk, ref.trunk, emb);
            compare(c_raw, r_raw, "continue raw");
            compare(c_scores, r_scores, "continue scores");
            require(greedy_pick(c_scores) == greedy_pick(r_scores), "continue pick mismatch");
        }
        compare_caches(cand.trunk, ref.trunk, "post-8-step continue");
        std::printf("PASS test_rollback_and_continue K=1 accepted=%d committed=%d (+8 M=1 steps 0 ULP)\n",
                    want_accept, expected_commit);
    }
}

// Test 3: sparse MLA 2048 crossing and pool boundary rollback for M=2.
void test_sparse_mla_boundaries(SyntheticModel& model) {
    // Part A: past in {2046, 2047, 2048} with M=2 crossing the dense to sparse limit.
    for (const int past : {2046, 2047, 2048}) {
        std::vector<glm::Cache> ref_cache, cand_cache;
        for (int i = 0; i < glm::layers; ++i) {
            ref_cache.push_back(seed_cache(i, past, past + 32, 7100 + past));
            cand_cache.push_back(seed_cache(i, past, past + 32, 7100 + past));
        }
        auto inputs = values({2, glm::hidden}, 7300 + past + 2, 0.1f);
        mx::eval(inputs);

        std::vector<Array> ref_raws, ref_scores;
        for (int r = 0; r < 2; ++r) {
            auto [raw_r, scores_r] = single(
                model.weights, model.trunk, ref_cache, glm::row_slice(inputs, r, r + 1));
            ref_raws.push_back(std::move(raw_r));
            ref_scores.push_back(std::move(scores_r));
        }

        glm_schedule::Decode sched(schedule_flags, 8);
        glm_mtp::TrunkMark first;
        auto out = glm_mtp::trunk_pair(
            model.weights, model.trunk, cand_cache, inputs, sched, first);
        sched.readout(out.raw, out.scores);
        for (int r = 0; r < 2; ++r) {
            compare(glm::row_slice(out.raw, r, r + 1), ref_raws[static_cast<size_t>(r)],
                    "cross2048 raw");
            compare(glm::row_slice(out.scores, r, r + 1), ref_scores[static_cast<size_t>(r)],
                    "cross2048 scores");
        }
        compare_caches(cand_cache, ref_cache, "cross2048 caches");
    }
    std::printf("PASS test_sparse_mla_boundaries cross-2048 (past=2046..2048 M=2 0 ULP)\n");

    // Part B: past = 2050 and 2051 (pool completion boundaries) with verify_mtp2 donation check.
    const int context = 2120;
    const uint32_t tok0 = 77;
    const auto embed_fn = [&](std::span<const uint32_t> ids) { return model.embed(ids); };
    EnvGuard env_don("VESPERFORGE_GLM_MTP_VERIFY_DONATION", "1");

    for (const int past : {2050, 2051}) {
        std::vector<uint32_t> gt_tokens{tok0};
        {
            Frontier gt(past, context, 8200 + past, tok0);
            for (int s = 0; s < 6; ++s) {
                const uint32_t t = gt_tokens.back();
                auto [raw, scores] = single(model.weights, model.trunk, gt.trunk, model.embed({&t, 1}));
                gt_tokens.push_back(greedy_pick(scores));
            }
        }

        for (const int want_accept : {0, 1}) {
            const int expected_commit = want_accept + 1;
            Frontier cand(past, context, 8200 + past, tok0);
            Frontier ref(past, context, 8200 + past, tok0);
            const uint32_t draft1 = want_accept
                ? gt_tokens[1]
                : ((gt_tokens[1] + 1u) % glm::vocabulary);
            glm_schedule::Decode sched(schedule_flags, 8);
            const auto step = glm_mtp::verify_mtp2(
                model.weights, model.trunk, model.nextn, cand.trunk, cand.head,
                tok0, draft1, past, context, {}, sched, embed_fn);
            require(step.count == static_cast<uint32_t>(expected_commit),
                    "pool-boundary rollback count mismatch");

            for (int r = 0; r < expected_commit; ++r) {
                const uint32_t inp = gt_tokens[static_cast<size_t>(r)];
                single(model.weights, model.trunk, ref.trunk, model.embed({&inp, 1}));
            }
            compare_caches(cand.trunk, ref.trunk, "pool-boundary rollback");

            // Run 4 follow-up M=1 steps across another pool boundary.
            for (int cont = 0; cont < 4; ++cont) {
                const uint32_t inp = gt_tokens[static_cast<size_t>(expected_commit + cont)];
                auto emb = model.embed({&inp, 1});
                auto [c_raw, c_scores] = single(model.weights, model.trunk, cand.trunk, emb);
                auto [r_raw, r_scores] = single(model.weights, model.trunk, ref.trunk, emb);
                compare(c_raw, r_raw, "pool-boundary continue raw");
                compare(c_scores, r_scores, "pool-boundary continue scores");
            }
            compare_caches(cand.trunk, ref.trunk, "pool-boundary post-continue");
            std::printf("PASS test_sparse_mla_boundaries past=%d M=2 accepted=%d committed=%d 0 ULP\n",
                        past, want_accept, expected_commit);
        }
    }
}

// Test 4: EOS stopping, consecutive M=2 steps and NaN transaction rollback.
void test_control_flow_and_exceptions(SyntheticModel& model) {
    const auto embed_fn = [&](std::span<const uint32_t> ids) { return model.embed(ids); };
    const int past = 70;
    const int context = 256;
    const uint32_t tok0 = 19;

    // Precompute ground-truth tokens from past=70.
    std::vector<uint32_t> gt{tok0};
    {
        Frontier f(past, context, 9300, tok0);
        for (int s = 0; s < 8; ++s) {
            const uint32_t t = gt.back();
            auto [raw, scores] = single(model.weights, model.trunk, f.trunk, model.embed({&t, 1}));
            gt.push_back(greedy_pick(scores));
        }
    }

    // 4a. EOS on row 0 or row 1 commits through EOS and stops drafting.
    for (const int eos_row : {0, 1}) {
        Frontier cand(past, context, 9300, tok0);
        Frontier ref(past, context, 9300, tok0);
        const std::array<uint32_t, 1> eos{gt[static_cast<size_t>(eos_row + 1)]};
        const int expected_commit = (eos_row == 0 || gt[1] == eos[0]) ? 1 : 2;
        glm_schedule::Decode sched(schedule_flags, 8);
        const auto step = glm_mtp::verify_mtp2(
            model.weights, model.trunk, model.nextn, cand.trunk, cand.head,
            tok0, gt[1], past, context, eos, sched, embed_fn);
        require(step.count == static_cast<uint32_t>(expected_commit), "EOS commit count mismatch");
        require(step.next_draft == glm_mtp::no_draft, "EOS must not draft next");
        for (int r = 0; r < expected_commit; ++r) {
            const uint32_t inp = gt[static_cast<size_t>(r)];
            auto emb = model.embed({&inp, 1});
            auto [raw, scores] = single(model.weights, model.trunk, ref.trunk, emb);
            glm_mtp::observe(model.weights, ref.head, raw, emb, inp);
        }
        compare_caches(cand.trunk, ref.trunk, "EOS trunk");
        compare_head_state(cand.head, ref.head, "EOS head");
        std::printf("PASS test_control_flow EOS row=%d committed=%u next_draft=no_draft\n",
                    eos_row, step.count);
    }

    // 4b. Consecutive verify_mtp2 steps maintain 0-ULP state parity with serial M=1.
    {
        Frontier cand(past, context, 9300, tok0);
        Frontier ref(past, context, 9300, tok0);
        cand.head.cache = seed_cache(glm::layers, past - 1, context, 9300 + 777, true);
        ref.head.cache = seed_cache(glm::layers, past - 1, context, 9300 + 777, true);
        cand.head.drafted_input.reset();
        ref.head.drafted_input.reset();
        glm_schedule::Decode dsched(schedule_flags, 8);
        uint32_t cur = tok0;
        uint32_t cur_draft = glm_mtp::draft(
            model.weights, model.nextn, cand.head, cur, model.embed({&cur, 1}), dsched);
        int pos = past;
        int total_committed = 0;
        for (int step_idx = 0; step_idx < 3; ++step_idx) {
            glm_schedule::Decode sched(schedule_flags, 8);
            const auto step = glm_mtp::verify_mtp2(
                model.weights, model.trunk, model.nextn, cand.trunk, cand.head,
                cur, cur_draft, pos, context, {}, sched, embed_fn);
            require(step.count == 1u || step.count == 2u, "verify_mtp2 count must be 1 or 2");
            require(step.next_draft != glm_mtp::no_draft, "consecutive step must propose next draft");
            for (uint32_t r = 0; r < step.count; ++r) {
                const uint32_t inp = (r == 0) ? cur : step.tokens[0];
                auto emb = model.embed({&inp, 1});
                auto [raw, scores] = single(model.weights, model.trunk, ref.trunk, emb);
                require(greedy_pick(scores) == step.tokens[r], "consecutive token mismatch");
                glm_mtp::observe(model.weights, ref.head, raw, emb, inp);
            }
            cur = step.tokens[step.count - 1];
            cur_draft = step.next_draft;
            pos += static_cast<int>(step.count);
            total_committed += static_cast<int>(step.count);
        }
        glm_schedule::Decode ref_dsched(schedule_flags, 8);
        const uint32_t ref_draft = glm_mtp::draft(
            model.weights, model.nextn, ref.head, cur, model.embed({&cur, 1}), ref_dsched);
        require(cur_draft == ref_draft, "consecutive final draft mismatch");
        require(cand.head.stats.verify_steps == 3u, "consecutive verify_steps mismatch");
        require(cand.head.stats.committed == static_cast<uint64_t>(total_committed),
                "consecutive committed counter mismatch");
        compare_caches(cand.trunk, ref.trunk, "consecutive trunk");
        compare_head_state(cand.head, ref.head, "consecutive head");
        std::printf("PASS test_control_flow consecutive M=2 steps=3 committed=%d 0 ULP\n",
                    total_committed);
    }

    // 4c. NaN logits injection rolls back the entire transaction to before.
    {
        Frontier cand(past, context, 9300, tok0);
        Frontier ref(past, context, 9300, tok0);
        const std::string norm_key = std::string(glm::trunk) + "norm.weight";
        const Array saved_norm = model.weights.get(norm_key);
        model.weights.tensors.insert_or_assign(
            norm_key, mx::full({glm::hidden}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16));
        mx::eval(model.weights.get(norm_key));

        bool threw = false;
        try {
            glm_schedule::Decode sched(schedule_flags, 8);
            glm_mtp::verify_mtp2(
                model.weights, model.trunk, model.nextn, cand.trunk, cand.head,
                tok0, gt[1], past, context, {}, sched, embed_fn);
        } catch (const glm_mtp::NonFiniteLogits&) {
            threw = true;
        }
        model.weights.tensors.insert_or_assign(norm_key, saved_norm);
        require(threw, "NaN injection must throw NonFiniteLogits");
        require(cand.head.stats.verify_steps == 0u && cand.head.stats.committed == 0u,
                "NaN rollback must keep stats unchanged");
        compare_caches(cand.trunk, ref.trunk, "NaN rollback trunk");
        compare_head_state(cand.head, ref.head, "NaN rollback head");

        // Follow-up clean M=1 decode matches untouched reference at 0 bits.
        auto emb = model.embed({&tok0, 1});
        auto [c_raw, c_scores] = single(model.weights, model.trunk, cand.trunk, emb);
        auto [r_raw, r_scores] = single(model.weights, model.trunk, ref.trunk, emb);
        compare(c_raw, r_raw, "post-NaN raw");
        compare(c_scores, r_scores, "post-NaN scores");
        compare_caches(cand.trunk, ref.trunk, "post-NaN follow-up");
        std::printf("PASS test_control_flow NaN full transaction rollback 0 ULP\n");
    }
}

void run_synthetic_suite() {
    auto model = build_synthetic_model();
    mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    precision::Scope scope(precision::testing::context_from_env());
    test_trunk_pair_parity(model);
    test_rollback_and_continue(model);
    test_sparse_mla_boundaries(model);
    test_control_flow_and_exceptions(model);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 2) {
        std::cerr << "usage: native_glm_mtp_pair [--synthetic | CHECKPOINT_MANIFEST]\n";
        return 2;
    }
    try {
        mx::set_default_device(mx::Device::gpu);
        if (argc == 1 || std::string_view(argv[1]) == "--synthetic") {
            run_synthetic_suite();
            return 0;
        }
        auto weights = load_weights(argv[1]);
        // Exercise the load-time probes before setting the per-decode configuration.
        glm_mtp::prewarm_pair(weights);
        mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
        precision::Scope scope(precision::testing::context_from_env());
        glm::Parameters params;
        for (const int past : {65, 2047, 2050, 2051, 197774}) {
            parity(weights, params, past);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
