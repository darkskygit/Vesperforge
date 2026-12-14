// GLM attention weights in the mlx-vlm layout against the canonical layout (GPU).
//
//   V1  a KDA layer with one joined conv1d.weight [3 * heads * kda_dim, 4, 1] equals the
//       separate q, k and v convolutions through kda_conv_weight and the prefill KDA, bit
//       for bit
//   V2  an MLA layer with split embed_q [heads, rank, q_dim] and unembed_out
//       [heads, q_dim, rank] equals kv_b_proj through prepare_mla_weights and batched MLA
//       decode, bit for bit (BF16), and packed 8-bit split heads dequantize in the absorbed
//       orientation
//   V3  the load check accepts either layout in every layer (and the NextN layer) and
//       refuses mixed, partial and misshapen ones. A layer that stores neither is left to
//       the forward pass
//
// c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_glm_mlx_vlm_layout.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o target/native_glm_mlx_vlm_layout
// target/native_glm_mlx_vlm_layout

#include "glm_batch.hpp"

#include <array>
#include <cstdio>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace mx = mlx::core;
namespace glm = vf::glm53;
using vf::Array;
using vf::Weights;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failures += !ok;
}

bool same(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    const auto bits = a.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return mx::array_equal(mx::view(a, bits), mx::view(b, bits)).item<bool>();
}

Array normal(mx::Shape shape, uint64_t seed, float scale = 1.f, mx::Dtype dtype = mx::bfloat16) {
    auto x = mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed)), dtype);
    mx::eval(x);
    return x;
}

void insert_packed(Weights& w, const std::string& prefix, int out, int in, int bits, uint64_t seed) {
    auto weight = mx::random::bits({out, in * bits / 32}, 4, mx::random::key(seed));
    auto scales = mx::astype(mx::random::uniform(Array(0.02f / (1 << bits)), Array(0.08f / (1 << bits)),
                                                 {out, in / 64}, mx::float32, mx::random::key(seed + 1)),
                             mx::bfloat16);
    auto biases = mx::astype(mx::astype(scales, mx::float32) * (-0.5f * ((1 << bits) - 1)), mx::bfloat16);
    mx::eval(weight, scales, biases);
    w.tensors.insert_or_assign(prefix + ".weight", weight);
    w.tensors.insert_or_assign(prefix + ".scales", scales);
    w.tensors.insert_or_assign(prefix + ".biases", biases);
    w.overrides.insert_or_assign(prefix, vf::Quant{64, bits});
}

// Layer 0 (KDA) and layer 3 (MLA) in the canonical layout, with a BF16 kv_b_proj.
void canonical(Weights& w) {
    w.defaults = {64, 4};
    const auto kda = glm::layer_name(0) + ".self_attn.";
    constexpr int width = glm::heads * glm::kda_dim;
    uint64_t seed = 10;
    for (const auto* conv : {"q_conv1d", "k_conv1d", "v_conv1d"}) {
        w.tensors.emplace(kda + conv + ".weight", normal({width, 1, 4}, seed++, 0.5f));
    }
    w.tensors.emplace(kda + "A_log", normal({glm::heads}, 13, 0.5f, mx::float32));
    w.tensors.emplace(kda + "dt_bias", normal({width}, 14, 0.5f, mx::float32));
    w.tensors.emplace(kda + "o_norm.weight", normal({glm::kda_dim}, 15, 0.5f));

    const auto mla = glm::layer_name(3) + ".self_attn.";
    constexpr int q_rank = 2048;
    insert_packed(w, mla + "q_a_proj", q_rank, glm::hidden, 8, 20);
    insert_packed(w, mla + "q_b_proj", glm::heads * glm::q_dim, q_rank, 8, 22);
    insert_packed(w, mla + "kv_a_proj_with_mqa", glm::rank, glm::hidden, 8, 24);
    w.tensors.emplace(mla + "kv_b_proj.weight", normal({glm::heads * 2 * glm::q_dim, glm::rank}, 26, 0.02f));
    insert_packed(w, mla + "o_proj", glm::hidden, glm::heads * glm::q_dim, 8, 28);
    insert_packed(w, mla + "indexer.wk", glm::index_dim, glm::hidden, 8, 30);
    insert_packed(w, mla + "indexer.wq_b", glm::index_heads * glm::index_dim, q_rank, 8, 32);
    insert_packed(w, mla + "indexer.weights_proj", glm::index_heads, glm::hidden, 8, 34);
    w.tensors.emplace(mla + "q_a_layernorm.weight", normal({q_rank}, 40, 0.1f));
    w.tensors.emplace(mla + "kv_a_layernorm.weight", normal({glm::rank}, 41, 0.1f));
    w.tensors.emplace(mla + "indexer.k_norm.weight", normal({glm::index_dim}, 42, 0.1f));
    w.tensors.emplace(mla + "indexer.k_norm.bias", normal({glm::index_dim}, 43, 0.1f));
    w.tensors.emplace(mla + "indexer.index_kpool_compress_gate", normal({glm::index_dim, glm::hidden}, 44, 0.02f));
    w.tensors.emplace(mla + "indexer.index_kpool_compress_ape", normal({glm::pool_width, glm::index_dim}, 45, 0.1f));
}

// The same weights as an mlx-vlm checkpoint stores them: the joined convolution in the
// model's [channels, 4, 1] order and kv_b_proj split into embed_q and unembed_out.
void mlx_vlm(const Weights& from, Weights& w) {
    w.defaults = from.defaults;
    w.tensors = from.tensors;
    w.overrides = from.overrides;
    const auto kda = glm::layer_name(0) + ".self_attn.";
    std::vector<Array> parts;
    for (const auto* conv : {"q_conv1d", "k_conv1d", "v_conv1d"}) {
        parts.push_back(mx::swapaxes(w.get(kda + conv + ".weight"), 1, 2));
        w.tensors.erase(kda + conv + ".weight");
    }
    auto joined = mx::contiguous(mx::concatenate(parts, 0));
    mx::eval(joined);
    w.tensors.emplace(kda + "conv1d.weight", joined);
    const auto mla = glm::layer_name(3) + ".self_attn.";
    auto dense = mx::reshape(w.get(mla + "kv_b_proj.weight"), {glm::heads, 2 * glm::q_dim, glm::rank});
    auto embed_q = mx::contiguous(mx::swapaxes(mx::slice(dense, {0, 0, 0}, {glm::heads, glm::q_dim, glm::rank}), -1, -2));
    auto unembed_out = mx::contiguous(mx::slice(dense, {0, glm::q_dim, 0}, {glm::heads, 2 * glm::q_dim, glm::rank}));
    mx::eval(embed_q, unembed_out);
    w.tensors.erase(mla + "kv_b_proj.weight");
    w.tensors.emplace(mla + "embed_q.weight", embed_q);
    w.tensors.emplace(mla + "unembed_out.weight", unembed_out);
}

struct Outputs {
    Array conv, kda, key, value, mla;
};

Outputs run(const Weights& w) {
    glm::Parameters params;
    params.kda_prefill_prework = true;
    const auto kda = glm::layer_name(0) + ".self_attn.";
    const auto conv = glm::kda_conv_weight(w, params, 0, kda);
    constexpr int rows = 64;
    constexpr int width = glm::heads * glm::kda_dim;
    glm::KdaInput input{normal({rows, 3 * width}, 9001, 0.5f), normal({rows, width}, 9002, 0.5f),
                        normal({rows, glm::heads}, 9003, 0.5f), normal({rows, width}, 9004, 0.5f)};
    glm::Cache kda_cache;
    auto kda_out = glm::advance_kda(w, params, 0, kda, input, mx::bfloat16, kda_cache, nullptr);

    const auto mla = glm::layer_name(3) + ".self_attn.";
    glm::prepare_mla_weights(w, params.absorb_key[3], params.absorb_value[3], mla);
    std::vector<std::vector<glm::Cache>> caches(2, std::vector<glm::Cache>(4));
    std::array<std::span<glm::Cache>, 2> spans{caches[0], caches[1]};
    vf::glm_schedule::Decode schedule(1 | 8 | 32 | 64, 8);
    auto mla_out = glm::batch_mla(w, params, 3, normal({2, glm::hidden}, 9030, 0.5f), spans, schedule);
    mx::eval(kda_out, mla_out);
    return {conv, kda_out, *params.absorb_key[3], *params.absorb_value[3], mla_out};
}

void equivalence() {
    Weights base;
    canonical(base);
    Weights split;
    mlx_vlm(base, split);
    const auto a = run(base);
    const auto b = run(split);
    check(same(a.conv, b.conv), "V1 joined conv1d equals the q/k/v convolutions");
    check(same(a.kda, b.kda), "V1 prefill KDA output bitwise across layouts");
    check(same(a.key, b.key) && same(a.value, b.value), "V2 embed_q/unembed_out equal the kv_b_proj heads");
    check(a.key.shape() == mx::Shape({glm::heads, glm::q_dim, glm::rank}) &&
              b.key.flags().row_contiguous && b.value.flags().row_contiguous,
          "V2 split heads give contiguous [heads, q_dim, rank]");
    check(same(a.mla, b.mla), "V2 batched MLA decode output bitwise across layouts");

    // Packed 8-bit split heads: each dequantizes in place, key transposed, value as stored.
    Weights packed;
    const auto p = glm::layer_name(3) + ".self_attn.";
    const auto embed = mx::quantize(mx::swapaxes(b.key, -1, -2), 64, 8);
    const auto unembed = mx::quantize(b.value, 64, 8);
    for (const auto& [name, q] : {std::pair{std::string("embed_q"), embed}, std::pair{std::string("unembed_out"), unembed}}) {
        packed.tensors.emplace(p + name + ".weight", q[0]);
        packed.tensors.emplace(p + name + ".scales", q[1]);
        packed.tensors.emplace(p + name + ".biases", q[2]);
        packed.overrides.emplace(p + name, vf::Quant{64, 8});
    }
    std::optional<Array> key, value;
    glm::prepare_mla_weights(packed, key, value, p);
    const auto expected_key = mx::swapaxes(mx::dequantize(embed[0], embed[1], embed[2], 64, 8), -1, -2);
    const auto expected_value = mx::dequantize(unembed[0], unembed[1], unembed[2], 64, 8);
    check(key && value && same(*key, mx::contiguous(expected_key)) && same(*value, mx::contiguous(expected_value)),
          "V2 packed embed_q/unembed_out dequantize in the absorbed orientation");
    const auto error = mx::max(mx::abs(mx::astype(*key, mx::float32) - mx::astype(b.key, mx::float32)));
    mx::eval(error);
    check(error.item<float>() < 1e-2f, "V2 packed split heads stay close to the BF16 heads");
}

void load_check() {
    using Make = std::function<void(Weights&, int)>;
    const auto conv = mx::zeros({3 * glm::heads * glm::kda_dim, 4, 1}, mx::bfloat16);
    const auto small = mx::zeros({1}, mx::bfloat16);
    const auto embed = mx::zeros({glm::heads, glm::rank, glm::q_dim}, mx::bfloat16);
    const auto unembed = mx::zeros({glm::heads, glm::q_dim, glm::rank}, mx::bfloat16);
    mx::eval(conv, small, embed, unembed);
    const auto build = [&](bool joined, bool split, bool nextn, const Make& edit) {
        Weights w;
        for (int layer = 0; layer <= glm::layers; ++layer) {
            const auto p = glm::layer_name(layer) + ".self_attn.";
            if (layer == glm::layers || glm::sparse(layer)) {
                if (split) {
                    w.tensors.emplace(p + "embed_q.weight", embed);
                    w.tensors.emplace(p + "unembed_out.weight", unembed);
                } else {
                    w.tensors.emplace(p + "kv_b_proj.weight", small);
                }
            } else if (joined) {
                w.tensors.emplace(p + "conv1d.weight", conv);
            } else {
                for (const auto* name : {"q_conv1d", "k_conv1d", "v_conv1d"}) {
                    w.tensors.emplace(p + name + ".weight", small);
                }
            }
            if (edit) {
                edit(w, layer);
            }
        }
        try {
            glm::check_layout(w, nextn);
        } catch (const std::runtime_error&) {
            return false;
        }
        return true;
    };
    for (bool joined : {false, true}) {
        for (bool split : {false, true}) {
            check(build(joined, split, true, {}), "V3 layout accepted joined=" + std::to_string(joined) +
                                                      " split=" + std::to_string(split));
        }
    }
    const auto at = [](int target, std::function<void(Weights&, const std::string&)> change) {
        return Make([target, change](Weights& w, int layer) {
            if (layer == target) {
                change(w, glm::layer_name(layer) + ".self_attn.");
            }
        });
    };
    struct Bad {
        const char* what;
        bool joined, split;
        Make edit;
    };
    const Bad bad[]{
        {"conv1d next to q_conv1d", true, false, at(0, [&](Weights& w, const std::string& p) {
             w.tensors.emplace(p + "q_conv1d.weight", small); })},
        {"two of three q/k/v convolutions", false, false, at(1, [&](Weights& w, const std::string& p) {
             w.tensors.erase(p + "v_conv1d.weight"); })},
        {"conv1d in [channels, 1, 4] order", true, false, at(0, [&](Weights& w, const std::string& p) {
             w.tensors.insert_or_assign(p + "conv1d.weight", mx::swapaxes(conv, 1, 2)); })},
        {"embed_q next to kv_b_proj", false, true, at(3, [&](Weights& w, const std::string& p) {
             w.tensors.emplace(p + "kv_b_proj.weight", small); })},
        {"embed_q without unembed_out", false, true, at(7, [&](Weights& w, const std::string& p) {
             w.tensors.erase(p + "unembed_out.weight"); })},
        {"unembed_out in the embed_q orientation", false, true, at(11, [&](Weights& w, const std::string& p) {
             w.tensors.insert_or_assign(p + "unembed_out.weight", embed); })},
        {"NextN unembed_out next to kv_b_proj", false, false, at(glm::layers, [&](Weights& w, const std::string& p) {
             w.tensors.emplace(p + "unembed_out.weight", unembed); })},
    };
    for (const auto& [what, joined, split, edit] : bad) {
        check(!build(joined, split, true, edit), std::string("V3 refuses ") + what);
    }
    check(build(false, false, false, at(glm::layers, [&](Weights& w, const std::string& p) {
              w.tensors.emplace(p + "embed_q.weight", embed); })),
          "V3 the NextN layer is not checked when NextN does not load");
    check(build(false, false, true, at(2, [&](Weights& w, const std::string& p) {
              for (const auto* name : {"q_conv1d", "k_conv1d", "v_conv1d"}) w.tensors.erase(p + name + ".weight"); })),
          "V3 a layer without attention tensors is left to the forward pass");
}

}  // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    try {
        equivalence();
        load_check();
    } catch (const std::exception& e) {
        check(false, std::string("exception: ") + e.what());
    }
    std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
