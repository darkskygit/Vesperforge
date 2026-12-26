#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// Shared synthetic Flash-Next and Qwen4-35B-A3B model builders and session helpers.
// Translation units include "text.cpp" before this header.

namespace vf::flash_test {
namespace mx = mlx::core;
using vf::Array;
using vf::Quant;
using vf::Weights;

inline int failures = 0;

#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            ++::vf::flash_test::failures;                                    \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                 \
            std::printf(__VA_ARGS__);                                        \
            std::printf("\n");                                               \
        }                                                                    \
    } while (0)

inline uint64_t mismatches(const Array& actual, const Array& expected) {
    if (actual.shape() != expected.shape() || actual.dtype() != expected.dtype()) {
        return ~uint64_t{0};
    }
    auto a = mx::contiguous(actual);
    auto b = mx::contiguous(expected);
    mx::eval(a, b);
    const auto item = a.itemsize();
    const auto* ap = a.data<uint8_t>();
    const auto* bp = b.data<uint8_t>();
    if (std::memcmp(ap, bp, a.nbytes()) == 0) {
        return 0;
    }
    uint64_t count = 0;
    for (size_t offset = 0; offset < a.nbytes(); offset += item) {
        count += std::memcmp(ap + offset, bp + offset, item) != 0;
    }
    return count;
}

inline Array normal(const mx::Shape& shape, uint64_t seed, float scale,
                    mx::Dtype dtype = mx::bfloat16) {
    auto x = mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed));
    x = mx::astype(x, dtype);
    mx::eval(x);
    return x;
}

inline void affine(Weights& w, const std::string& name, const mx::Shape& shape, int group, int bits,
                   uint64_t seed, float scale = 0.02f) {
    auto dense = mx::random::normal(shape, mx::bfloat16, 0.0f, scale, mx::random::key(seed));
    auto packed = mx::quantize(dense, group, bits);
    mx::eval(packed);
    w.overrides.insert_or_assign(name, Quant{group, bits});
    w.tensors.insert_or_assign(name + ".weight", packed[0]);
    w.tensors.insert_or_assign(name + ".scales", packed[1]);
    w.tensors.insert_or_assign(name + ".biases", packed[2]);
}

inline void dense(Weights& w, const std::string& name, Array value) {
    w.tensors.insert_or_assign(name, std::move(value));
}

struct Geo {
    int hidden, rank, q_heads, value_heads, experts, top_k, inner, ple_width;
    bool a3b;
};

inline Geo geometry(const std::string& name) {
    if (name == "80b") {
        return {2560, 320, 24, 48, 512, 10, 640, 160, false};
    }
    return {2048, 256, 16, 32, 256, 8, 512, 128, true};
}

// Tensors of one Flash layer, the mixer and the MTP head (oQ4e-mtp precision layout).

inline void hyper_connection(Weights& w, const std::string& prefix, const Geo& g, bool inject,
                             uint64_t seed) {
    const int width = 4 * g.hidden;
    dense(w, prefix + ".hc_norm.weight", normal({width}, seed, 0.1f));
    affine(w, prefix + ".input_mix_weight_down", {g.rank, width}, 64, 8, seed + 1, 0.02f);
    affine(w, prefix + ".input_mix_weight_up", {width, g.rank}, 64, 8, seed + 2, 0.05f);
    if (inject) {
        affine(w, prefix + ".block_inject_weight", {4, width}, 64, 8, seed + 3, 0.02f);
    }
}

inline void moe_layer(Weights& w, const std::string& prefix, const Geo& g, int shared_group,
                      uint64_t seed) {
    const auto mlp = prefix + ".mlp";
    dense(w, mlp + ".gate.weight", normal({g.experts, g.hidden}, seed, 0.03f));
    affine(w, mlp + ".switch_mlp.gate_proj", {g.experts, g.inner, g.hidden}, 64, 4, seed + 1);
    affine(w, mlp + ".switch_mlp.up_proj", {g.experts, g.inner, g.hidden}, 64, 4, seed + 2);
    affine(w, mlp + ".switch_mlp.down_proj", {g.experts, g.hidden, g.inner}, 64, 4, seed + 3);
    affine(w, mlp + ".shared_expert.gate_proj", {g.inner, g.hidden}, shared_group, 8, seed + 4);
    affine(w, mlp + ".shared_expert.up_proj", {g.inner, g.hidden}, shared_group, 8, seed + 5);
    affine(w, mlp + ".shared_expert.down_proj", {g.hidden, g.inner}, shared_group, 8, seed + 6);
    affine(w, mlp + ".shared_expert_gate", {1, g.hidden}, 64, 8, seed + 7, 0.05f);
}

inline void gdn_layer(Weights& w, const std::string& prefix, const Geo& g, uint64_t seed) {
    const auto name = prefix + ".linear_attn";
    const int value_width = g.value_heads * 128;
    const int channels = 2 * 16 * 128 + value_width;
    affine(w, name + ".in_proj_qkv", {channels, g.hidden}, 64, 8, seed);
    affine(w, name + ".in_proj_z", {value_width, g.hidden}, 64, 8, seed + 1);
    affine(w, name + ".in_proj_a", {g.value_heads, g.hidden}, 64, 8, seed + 2);
    affine(w, name + ".in_proj_b", {g.value_heads, g.hidden}, 64, 8, seed + 3);
    affine(w, name + ".out_proj", {g.hidden, value_width}, 64, 8, seed + 4);
    dense(w, name + ".conv1d.weight", normal({channels, 4, 1}, seed + 5, 0.3f));
    dense(w, name + ".A_log", normal({g.value_heads}, seed + 6, 0.5f, mx::float32));
    dense(w, name + ".dt_bias", normal({g.value_heads}, seed + 7, 0.5f));
    dense(w, name + ".norm.weight", mx::astype(mx::add(normal({128}, seed + 8, 0.1f), Array(1.0f)),
                                               mx::bfloat16));
}

inline void qsa_layer(Weights& w, const std::string& prefix, const Geo& g, uint64_t seed) {
    const auto name = prefix + ".self_attn";
    affine(w, name + ".q_proj", {2 * g.q_heads * 256, g.hidden}, 64, 8, seed);
    affine(w, name + ".k_proj", {512, g.hidden}, 64, 8, seed + 1);
    affine(w, name + ".v_proj", {512, g.hidden}, 64, 8, seed + 2);
    affine(w, name + ".o_proj", {g.hidden, g.q_heads * 256}, 64, 8, seed + 3);
    dense(w, name + ".q_norm.weight", normal({256}, seed + 4, 0.1f));
    dense(w, name + ".k_norm.weight", normal({256}, seed + 5, 0.1f));
    affine(w, name + ".indexer.index_qk_proj", {640, g.hidden}, 64, 8, seed + 6, 0.03f);
    dense(w, name + ".indexer.q_layernorm.weight", normal({128}, seed + 7, 0.1f));
    dense(w, name + ".indexer.k_layernorm.weight", normal({128}, seed + 8, 0.1f));
}

// PLE n-gram tables: 16 heads with small vocabularies (the shard layout of the checkpoint,
// [rows, head_width] Q4_g32 per shard, with fewer rows).
inline void ple_layer(Weights& w, const std::string& prefix, const Geo& g, uint64_t seed) {
    const auto ple = prefix + ".ple.";
    const int width = 4 * g.hidden;
    affine(w, ple + "key_proj", {width, g.hidden}, 64, 8, seed);
    affine(w, ple + "value_proj", {g.hidden, g.hidden}, 64, 8, seed + 1);
    for (const auto* leaf : {"norm_key.weight", "norm_query.weight", "norm_conv.weight"}) {
        dense(w, ple + leaf, normal({width}, seed + 2, 0.1f));
        ++seed;
    }
    dense(w, ple + "conv1d.weight", normal({width, 4, 1}, seed + 5, 0.3f));
    const auto embedding = ple + "ple_embedding";
    const int64_t multipliers[] = {1000003, 2000029, 3000017};
    std::vector<int64_t> sizes, offsets;
    int64_t rows = 0;
    for (int head = 0; head < 16; ++head) {
        sizes.push_back(997 + 13 * head);
        offsets.push_back(rows);
        rows += sizes.back();
    }
    dense(w, embedding + ".layer_multipliers", Array(multipliers, {3}, mx::int64));
    dense(w, embedding + ".ngram_heads_vocab_sizes", Array(sizes.data(), {16}, mx::int64));
    dense(w, embedding + ".ngram_heads_offsets", Array(offsets.data(), {16}, mx::int64));
    dense(w, embedding + ".weight_scale", Array(1.0f, mx::bfloat16));
    const int64_t div = g.ple_width == 128 ? 512 : 128;
    const int shard_rows = static_cast<int>(((rows + div - 1) / div * div) / 128);
    for (int shard = 0; shard < 128; ++shard) {
        affine(w, embedding + ".ngram_embedding.shards." + std::to_string(shard),
               {shard_rows, g.ple_width}, 32, 4, seed + 100 + shard, 0.5f);
    }
}

inline void mtp_head(Weights& w, const Geo& g, uint64_t seed) {
    affine(w, "mtp.fc_embedding", {g.hidden, g.hidden}, 64, 8, seed);
    affine(w, "mtp.fc_hidden", {g.hidden, g.hidden}, 64, 8, seed + 1);
    dense(w, "mtp.pre_fc_norm_embedding.weight", normal({g.hidden}, seed + 2, 0.1f));
    dense(w, "mtp.pre_fc_norm_hidden.weight", normal({4 * g.hidden}, seed + 3, 0.1f));
    hyper_connection(w, "mtp.hyper_connection_mixer", g, false, seed + 10);
    hyper_connection(w, "mtp.layers.0.attn_hyper_connection", g, true, seed + 20);
    hyper_connection(w, "mtp.layers.0.mlp_hyper_connection", g, true, seed + 30);
    qsa_layer(w, "mtp.layers.0", g, seed + 40);
    moe_layer(w, "mtp.layers.0", g, 128, seed + 60);
}

inline constexpr uint32_t eos_token = 248046;

inline void build_flash_model(vf::Model& model, const Geo& g, int layers,
                              std::string_view pattern = "GGGQ", int ple = 1) {
    auto& w = model.weights;
    affine(w, vf::embedding_name, {vf::vocabulary, g.hidden}, 64, 8, 11, 1.0f);
    affine(w, vf::head_name, {vf::vocabulary, g.hidden}, 64, 6, 12, 0.03f);
    hyper_connection(w, vf::mixer_name, g, false, 20);
    for (int i = 0; i < layers; ++i) {
        const auto prefix = "language_model.model.layers." + std::to_string(i);
        const uint64_t seed = 1000 + 100 * i;
        hyper_connection(w, prefix + ".attn_hyper_connection", g, true, seed);
        hyper_connection(w, prefix + ".mlp_hyper_connection", g, true, seed + 10);
        if (pattern[i % pattern.size()] == 'Q') {
            qsa_layer(w, prefix, g, seed + 20);
        } else {
            gdn_layer(w, prefix, g, seed + 20);
        }
        if (i == ple) {
            ple_layer(w, prefix, g, seed + 40);
        }
        moe_layer(w, prefix, g, 128, seed + 60);
    }
    mtp_head(w, g, 9000);
}

inline std::vector<uint32_t> prompt(int length, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint32_t> ids(length);
    for (auto& id : ids) {
        id = rng() % 248000;
    }
    ids[length / 3] = eos_token;  // PLE history resets inside the prompt.
    return ids;
}

inline std::vector<int32_t> positions(int first, int count) {
    std::vector<int32_t> p;
    for (int i = 0; i < count; ++i) {
        p.insert(p.end(), 3, first + i);
    }
    return p;
}

inline char error_buffer[1024]{};

inline void ok(int status, const char* what) {
    if (status != 0) {
        throw std::runtime_error(std::string(what) + ": " + error_buffer);
    }
}

// Prefill `ids` in 1,024-row chunks and return the seed token and its logits.
inline uint32_t prefill(void* session, const std::vector<uint32_t>& ids, std::vector<float>& logits) {
    uint32_t seed = 0;
    for (size_t start = 0; start < ids.size(); start += 1024) {
        const size_t count = std::min<size_t>(1024, ids.size() - start);
        const auto pos = positions(static_cast<int>(start), static_cast<int>(count));
        const bool last = start + count == ids.size();
        ok(vf_text_forward_p(session, ids.data() + start, pos.data(), count, nullptr, 0,
                             last ? logits.data() : nullptr, logits.size(), last ? &seed : nullptr,
                             vf::precision::exact, 0, nullptr, error_buffer, sizeof(error_buffer)),
           "prefill");
    }
    return seed;
}

inline uint32_t decode(void* session, uint32_t token, int position, std::vector<float>& logits) {
    uint32_t next = 0;
    const auto pos = positions(position, 1);
    ok(vf_text_decode_p(session, &token, pos.data(), 1, nullptr, 0, logits.data(), logits.size(), &next,
                        vf::precision::exact, nullptr, error_buffer, sizeof(error_buffer)),
       "decode");
    return next;
}

}  // namespace vf::flash_test
