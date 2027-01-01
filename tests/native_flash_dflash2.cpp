// Synthetic GPU parity and unit suite for Flash DFlash2 verification, tap capture and sentinel.
// Build on macOS (Apple silicon) with MLX_ROOT set:
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -Itests \
//     -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//     native/deepseek41.cpp native/bailing.cpp native/inkling2.cpp native/ernie55.cpp \
//     tests/native_flash_dflash2.cpp -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" \
//     -lmlx -lobjc -framework Foundation -framework Metal -framework Accelerate \
//     -framework CoreFoundation -framework CoreGraphics -framework ImageIO \
//     -o target/native_flash_dflash2

#define VESPERFORGE_TEST_FLASH_HC_TAPS
#include "history_copy_fixture.hpp"
#include "text.cpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <sys/stat.h>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

const mlx::core::array& vf_vision_embedding_array(const void*) {
    throw std::logic_error("no vision embeddings in this test");
}

namespace {

namespace mx = mlx::core;
using vf::Array;
using vf::Quant;
using vf::Weights;
using namespace vf::dflash2;
using namespace vf::flash_dflash2;

int failures = 0;

#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            ++failures;                                                      \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                 \
            std::printf(__VA_ARGS__);                                        \
            std::printf("\n");                                               \
            throw std::runtime_error("test assertion failed");               \
        }                                                                    \
    } while (0)

uint64_t mismatches(const Array& actual, const Array& expected) {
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

Array normal(const mx::Shape& shape, uint64_t seed, float scale, mx::Dtype dtype = mx::bfloat16) {
    auto x = mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed));
    x = mx::astype(x, dtype);
    mx::eval(x);
    return x;
}

void affine(Weights& w, const std::string& name, const mx::Shape& shape, int group, int bits,
            uint64_t seed, float scale = 0.02f) {
    auto dense = mx::random::normal(shape, mx::bfloat16, 0.0f, scale, mx::random::key(seed));
    auto packed = mx::quantize(dense, group, bits);
    mx::eval(packed);
    w.overrides.insert_or_assign(name, Quant{group, bits});
    w.tensors.insert_or_assign(name + ".weight", packed[0]);
    w.tensors.insert_or_assign(name + ".scales", packed[1]);
    w.tensors.insert_or_assign(name + ".biases", packed[2]);
}

void dense(Weights& w, const std::string& name, Array value) {
    w.tensors.insert_or_assign(name, std::move(value));
}

struct Geo {
    int hidden, rank, q_heads, value_heads, experts, top_k, inner, ple_width;
};

constexpr Geo qwen4_geo{2048, 256, 16, 32, 256, 8, 512, 128};
constexpr Geo flash80_geo{2560, 320, 24, 48, 512, 10, 640, 160};
constexpr int trunk_layers = 4;
constexpr uint32_t eos_token = 248046;

void hyper_connection(Weights& w, const std::string& prefix, const Geo& g, bool inject, uint64_t seed) {
    const int width = 4 * g.hidden;
    dense(w, prefix + ".hc_norm.weight", normal({width}, seed, 0.1f));
    affine(w, prefix + ".input_mix_weight_down", {g.rank, width}, 64, 8, seed + 1, 0.02f);
    affine(w, prefix + ".input_mix_weight_up", {width, g.rank}, 64, 8, seed + 2, 0.05f);
    if (inject) {
        affine(w, prefix + ".block_inject_weight", {4, width}, 64, 8, seed + 3, 0.02f);
    }
}

void moe_layer(Weights& w, const std::string& prefix, const Geo& g, int shared_group, uint64_t seed,
               bool repeat_packed_experts = false) {
    const auto mlp = prefix + ".mlp";
    dense(w, mlp + ".gate.weight", normal({g.experts, g.hidden}, seed, 0.03f));
    const auto expert_bank = [&](const std::string& name, int rows, int cols, uint64_t key) {
        if (!repeat_packed_experts) {
            affine(w, name, {g.experts, rows, cols}, 64, 4, key);
            return;
        }
        // Quantize distinct fixture rows before replicating the packed bank.
        auto packed = mx::quantize(normal({rows, cols}, key, 0.02f), 64, 4);
        w.overrides.insert_or_assign(name, Quant{64, 4});
        constexpr std::array<const char*, 3> suffix{".weight", ".scales", ".biases"};
        for (size_t i = 0; i < packed.size(); ++i) {
            auto bank = mx::contiguous(mx::broadcast_to(packed[i], {g.experts, rows, packed[i].shape(1)}));
            mx::eval(bank);
            dense(w, name + suffix[i], std::move(bank));
        }
    };
    expert_bank(mlp + ".switch_mlp.gate_proj", g.inner, g.hidden, seed + 1);
    expert_bank(mlp + ".switch_mlp.up_proj", g.inner, g.hidden, seed + 2);
    expert_bank(mlp + ".switch_mlp.down_proj", g.hidden, g.inner, seed + 3);
    affine(w, mlp + ".shared_expert.gate_proj", {g.inner, g.hidden}, shared_group, 8, seed + 4);
    affine(w, mlp + ".shared_expert.up_proj", {g.inner, g.hidden}, shared_group, 8, seed + 5);
    affine(w, mlp + ".shared_expert.down_proj", {g.hidden, g.inner}, shared_group, 8, seed + 6);
    affine(w, mlp + ".shared_expert_gate", {1, g.hidden}, 64, 8, seed + 7, 0.05f);
}

void gdn_layer(Weights& w, const std::string& prefix, const Geo& g, uint64_t seed) {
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

void qsa_layer(Weights& w, const std::string& prefix, const Geo& g, uint64_t seed) {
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

void ple_layer(Weights& w, const std::string& prefix, const Geo& g, uint64_t seed) {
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
    const int shard_rows = static_cast<int>(((rows + 511) / 512 * 512) / 128);
    for (int shard = 0; shard < 128; ++shard) {
        affine(w, embedding + ".ngram_embedding.shards." + std::to_string(shard),
               {shard_rows, g.ple_width}, 32, 4, seed + 100 + shard, 0.5f);
    }
}

void build_qwen4_trunk_without_mtp(vf::Model& model, const Geo& g, bool repeat_packed_experts = false) {
    auto& w = model.weights;
    affine(w, vf::embedding_name, {vf::vocabulary, g.hidden}, 64, 8, 11, 0.5f);
    affine(w, vf::head_name, {vf::vocabulary, g.hidden}, 64, 4, 12, 0.03f);
    hyper_connection(w, vf::mixer_name, g, false, 20);
    for (size_t i = 0; i < model.layers.size(); ++i) {
        const auto& layer = model.layers[i];
        const auto& prefix = layer.prefix;
        const uint64_t seed = 1000 + 100 * i;
        hyper_connection(w, prefix + ".attn_hyper_connection", g, true, seed);
        hyper_connection(w, prefix + ".mlp_hyper_connection", g, true, seed + 10);
        if (!layer.linear) {
            qsa_layer(w, prefix, g, seed + 20);
        } else {
            gdn_layer(w, prefix, g, seed + 20);
        }
        if (layer.has_ple) {
            ple_layer(w, prefix, g, seed + 40);
        }
        moe_layer(w, prefix, g, 128, seed + 60, repeat_packed_experts);
        mx::synchronize();
        mx::clear_cache();
    }
}

std::unordered_map<std::string, Array> make_synthetic_dflash2_tensors(
    const DFlash2Config& cfg, uint64_t seed) {
    const int D = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    auto pos_bf16 = [&](int size, uint64_t s) {
        return mx::astype(mx::add(normal({size}, s, 0.1f, mx::float32), Array(1.0f)), mx::bfloat16);
    };
    std::unordered_map<std::string, Array> t;
    t.emplace("fc.weight", normal({D, cfg.tap_in_dim()}, seed + 1, 0.08f));
    t.emplace("hidden_norm.weight", pos_bf16(D, seed + 2));
    t.emplace("norm.weight", pos_bf16(D, seed + 3));
    t.emplace("candidate_selector.hidden_projection.weight", normal({cfg.selector_rank, D}, seed + 4, 0.1f));
    t.emplace("candidate_selector.predecessor_codebook", normal({cfg.vocab_size, cfg.selector_rank}, seed + 5, 0.1f));
    t.emplace("candidate_selector.successor_codebook", normal({cfg.vocab_size, cfg.selector_rank}, seed + 6, 0.1f));
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        const uint64_t sb = seed + 100ULL * static_cast<uint64_t>(l + 1);
        t.emplace(p + "input_layernorm.weight", pos_bf16(D, sb + 1));
        t.emplace(p + "attention_conv.base_kernel", normal({2, cfg.conv_kernel_size, D}, sb + 2, 0.15f));
        t.emplace(p + "attention_conv.kernel_projection.weight", normal({cfg.conv_proj_dim(), D}, sb + 3, 0.1f));
        t.emplace(p + "self_attn.q_proj.weight", normal({cfg.q_dim(), D}, sb + 4, 0.1f));
        t.emplace(p + "self_attn.k_proj.weight", normal({cfg.kv_dim(), D}, sb + 5, 0.1f));
        t.emplace(p + "self_attn.v_proj.weight", normal({cfg.kv_dim(), D}, sb + 6, 0.1f));
        t.emplace(p + "self_attn.o_proj.weight", normal({D, cfg.q_dim()}, sb + 7, 0.1f));
        t.emplace(p + "self_attn.q_norm.weight", pos_bf16(cfg.head_dim, sb + 8));
        t.emplace(p + "self_attn.k_norm.weight", pos_bf16(cfg.head_dim, sb + 9));
        t.emplace(p + "post_attention_layernorm.weight", pos_bf16(D, sb + 10));
        t.emplace(p + "mlp_conv.base_kernel", normal({2, cfg.conv_kernel_size, D}, sb + 11, 0.15f));
        t.emplace(p + "mlp_conv.kernel_projection.weight", normal({cfg.conv_proj_dim(), D}, sb + 12, 0.1f));
        t.emplace(p + "mlp.gate_proj.weight", normal({I, D}, sb + 13, 0.08f));
        t.emplace(p + "mlp.up_proj.weight", normal({I, D}, sb + 14, 0.08f));
        t.emplace(p + "mlp.down_proj.weight", normal({D, I}, sb + 15, 0.08f));
    }
    return t;
}

DFlash2Config make_synthetic_dflash2_config(
    int hidden_size, int num_layers, int block_size, int sliding_window,
    int vocab_size, std::vector<int> target_layers) {
    DFlash2Config cfg;
    cfg.num_hidden_layers = num_layers;
    cfg.block_size = block_size;
    cfg.hidden_size = hidden_size;
    cfg.intermediate_size = hidden_size;
    cfg.num_attention_heads = std::max(4, hidden_size / 128);
    cfg.num_key_value_heads = std::max(2, cfg.num_attention_heads / 4);
    cfg.head_dim = hidden_size / cfg.num_attention_heads;
    if (cfg.head_dim < 32 || (cfg.head_dim % 2) != 0) {
        cfg.head_dim = 64;
    }
    cfg.sliding_window = sliding_window;
    cfg.conv_kernel_size = 2;
    cfg.conv_group_size = 16;
    cfg.selector_rank = 32;
    cfg.selector_top_k = 16;
    cfg.vocab_size = vocab_size;
    cfg.valid_vocab_size = vocab_size;
    cfg.mask_token_id = 1;
    cfg.rope_theta = 10000000.0f;
    cfg.rms_norm_eps = 1e-6f;
    cfg.max_position_embeddings = 1048576;
    cfg.is_causal = true;
    cfg.target_layer_ids = std::move(target_layers);
    cfg.tap_adapter = TapAdapter::NextLayerHcAttnMixed;
    cfg.validate();
    return cfg;
}

std::shared_ptr<DFlash2Model> make_synthetic_dflash2_model(
    int hidden_size, int num_layers, int block_size, int sliding_window,
    int vocab_size, std::vector<int> target_layers, DraftQuant quant, uint64_t seed) {
    const auto cfg = make_synthetic_dflash2_config(
        hidden_size, num_layers, block_size, sliding_window, vocab_size, std::move(target_layers));
    const auto t = make_synthetic_dflash2_tensors(cfg, seed);
    return std::make_shared<DFlash2Model>(DFlash2Model::load(cfg, t, quant));
}

void check_array(const std::optional<Array>& a, const std::optional<Array>& b, const char* name) {
    if (a.has_value() != b.has_value()) {
        CHECK(false, "%s presence differs", name);
    }
    if (a && mismatches(*a, *b) != 0) {
        auto diff = mx::max(mx::abs(mx::subtract(mx::astype(*a, mx::float32),
                                                 mx::astype(*b, mx::float32))));
        mx::eval(diff);
        CHECK(false, "%s differs (max_abs=%g)", name, static_cast<double>(diff.item<float>()));
    }
}

void check_attention_cache(const vf::AttentionCache& a, const vf::AttentionCache& b) {
    CHECK(a.kv_length == b.kv_length && a.max_capacity == b.max_capacity, "K/V bounds differ");
    if (a.kv_length > 0) {
        const auto prefix = [](const Array& x, int length) {
            return mx::slice(x, {0, 0, 0}, {x.shape(0), length, x.shape(2)});
        };
        CHECK(mismatches(prefix(*a.keys, a.kv_length), prefix(*b.keys, b.kv_length)) == 0, "keys differ");
        CHECK(mismatches(prefix(*a.values, a.kv_length), prefix(*b.values, b.kv_length)) == 0, "values differ");
    }
    check_array(a.conv_tail, b.conv_tail, "conv_tail");
    check_array(a.recurrent, b.recurrent, "recurrent");
    check_array(a.index_tail, b.index_tail, "index_tail");
    check_array(a.index_tail_positions, b.index_tail_positions, "index_tail_positions");
    CHECK(a.index_keys.has_value() == b.index_keys.has_value(), "index bank presence differs");
    if (a.index_keys && b.index_keys) {
        CHECK(mismatches(vf::attention_detail::index_prefix(a),
                         vf::attention_detail::index_prefix(b)) == 0, "index bank differs");
    }
    CHECK(a.qk_scales.has_value() == b.qk_scales.has_value(), "Q/K scales presence differs");
    if (a.qk_scales && b.qk_scales) {
        CHECK(a.qk_scales->size() == b.qk_scales->size(), "Q/K scales size differs");
        for (size_t n = 0; n < a.qk_scales->size(); ++n) {
            check_array((*a.qk_scales)[n], (*b.qk_scales)[n], "qk_scale");
        }
    }
}

void check_trunk_state(const vf::Session& a, const vf::Session& b) {
    CHECK(a.layers.size() == b.layers.size(), "layer count mismatch");
    for (size_t i = 0; i < a.layers.size(); ++i) {
        check_attention_cache(a.layers[i].attention, b.layers[i].attention);
        const auto& pa = a.layers[i].ple;
        const auto& pb = b.layers[i].ple;
        CHECK(pa.token_history == pb.token_history &&
              pa.hash_tables.has_value() == pb.hash_tables.has_value(), "PLE state differs");
        check_array(pa.conv_tail, pb.conv_tail, "PLE conv_tail");
    }
}

void check_dflash_state_equal(const DFlash2State& a, const DFlash2State& b, const char* phase = "draft state") {
    CHECK(a.committed_length() == b.committed_length() && a.valid_count == b.valid_count &&
          a.write_cursor == b.write_cursor, "%s: DFlash2State cursors differ", phase);
    CHECK(a.recent_positions(a.valid_count) == b.recent_positions(b.valid_count),
          "%s: DFlash2State recent_positions differ", phase);
    for (int l = 0; l < a.num_layers; ++l) {
        if (mismatches(a.history(l, 0, a.valid_count), b.history(l, 0, b.valid_count)) != 0) {
            auto diff = mx::max(mx::abs(mx::subtract(mx::astype(a.history(l, 0, a.valid_count), mx::float32),
                                                     mx::astype(b.history(l, 0, b.valid_count), mx::float32))));
            mx::eval(diff);
            CHECK(false, "%s: DFlash2State ring keys differ at layer %d (max_abs=%g, valid=%d)",
                  phase, l, static_cast<double>(diff.item<float>()), a.valid_count);
        }
        CHECK(mismatches(a.history(l, 1, a.valid_count), b.history(l, 1, b.valid_count)) == 0,
              "%s: DFlash2State ring values differ at layer %d", phase, l);
    }
}

std::vector<int32_t> positions(int first, int count) {
    std::vector<int32_t> p;
    p.reserve(static_cast<size_t>(count) * 3u);
    for (int i = 0; i < count; ++i) {
        p.insert(p.end(), 3, first + i);
    }
    return p;
}

std::vector<uint32_t> make_prompt(int length, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint32_t> ids(static_cast<size_t>(length));
    for (auto& id : ids) {
        id = rng() % 248000u;
    }
    ids[static_cast<size_t>(length / 3)] = eos_token;
    return ids;
}

void test_clamp_even_verify_rows() {
    const std::array<int, 11> budgets{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 100};
    const std::array<int, 4> blocks{2, 4, 8, 16};
    for (int b : blocks) {
        for (int rem : budgets) {
            const int expected = (rem <= 1) ? 0 : (std::min({b, rem, 8}) & ~1);
            CHECK(clamp_even_verify_rows(b, rem) == expected,
                  "clamp_even_verify_rows(%d, %d) mismatch", b, rem);
        }
    }
    const std::array<int, 11> budgets16{0, 1, 2, 5, 8, 10, 12, 15, 16, 17, 100};
    const std::array<int, 6> blocks16{2, 4, 8, 12, 16, 20};
    for (int b : blocks16) {
        for (int rem : budgets16) {
            const int expected = (rem <= 1) ? 0 : (std::min({b, rem, 16}) & ~1);
            CHECK(clamp_even_verify_rows(b, rem, 16) == expected,
                  "clamp_even_verify_rows(%d, %d, 16) mismatch", b, rem);
        }
    }
    CHECK(clamp_even_verify_rows(0, 10) == 0, "block_size 0 must return 0");
    CHECK(clamp_even_verify_rows(1, 10) == 0, "block_size 1 must return 0");
    CHECK(clamp_even_verify_rows(3, 5) == 2, "odd block_size 3 with budget 5 must clamp to 2");
    CHECK(clamp_even_verify_rows(16, 16, 0) == 0, "max_rows 0 must return 0");
    CHECK(clamp_even_verify_rows(16, 16, 1) == 0, "max_rows 1 must return 0");
    CHECK(clamp_even_verify_rows(16, 16, -4) == 0, "negative max_rows must return 0");
    CHECK(clamp_even_verify_rows(16, 16, 15) == 14, "odd max_rows 15 must clamp to 14");
    std::cout << "[PASS] test_clamp_even_verify_rows\n";
}

void test_sentinel_ema_circuit_breaker_and_recovery() {
    FlashDFlash2Sentinel s;
    CHECK(std::abs(s.ema_accept_len - 2.0) < 1e-9 && !s.disabled && s.should_use_draft(),
          "initial sentinel state mismatch");

    // Warmup of 7 low steps must not disable.
    for (int i = 0; i < 7; ++i) {
        s.observe_step(1);
        CHECK(!s.disabled && s.should_use_draft(), "sentinel disabled before warmup completed");
    }
    // Step 8..10 build low streak 1..3 while EMA < 1.35, still enabled.
    for (int i = 0; i < 3; ++i) {
        s.observe_step(1);
        CHECK(s.ema_accept_len < s.disable_threshold && !s.disabled && s.low_streak == i + 1,
              "unexpected low_streak progression");
    }
    // High accept resets streak.
    s.observe_step(8);
    CHECK(s.ema_accept_len >= s.disable_threshold && s.low_streak == 0 && !s.disabled,
          "streak must reset when EMA recovers above threshold");

    // Drive EMA below threshold again and hit 4 consecutive low steps.
    for (int i = 0; i < 20 && !s.disabled; ++i) {
        s.observe_step(1);
    }
    CHECK(s.disabled && !s.should_use_draft(), "sentinel failed to trip after 4 low steps");

    // Cooldown of 64 plain decode tokens.
    for (int t = 1; t <= 63; ++t) {
        s.observe_plain_decode(1);
        CHECK(s.disabled && !s.should_use_draft(), "probe allowed before 64 cooldown tokens");
    }
    s.observe_plain_decode(1);
    CHECK(s.disabled && s.should_use_draft(), "probe must be allowed at 64 cooldown tokens");

    // Failed probe keeps disabled and resets cooldown.
    s.observe_step(1);
    CHECK(s.disabled && !s.should_use_draft() && s.cooldown_tokens == 0,
          "failed probe must reset cooldown and stay disabled");

    s.observe_plain_decode(64);
    CHECK(s.should_use_draft(), "second probe must open after 64 plain tokens");

    // A successful probe re-enables drafting at the threshold.
    s.observe_step(8);
    CHECK(!s.disabled && s.low_streak == 0 && s.should_use_draft() &&
          s.ema_accept_len == s.disable_threshold,
          "successful probe must re-enable sentinel");

    // Drive the EMA down again to test the minimum accepting probe.
    for (int i = 0; i < 30; ++i) {
        if (s.disabled) {
            s.observe_plain_decode(64);
        }
        s.observe_step(1);
    }
    CHECK(s.disabled && s.ema_accept_len < 1.1, "expected low EMA near 1.0");
    s.observe_plain_decode(64);
    s.observe_step(2);
    CHECK(s.disabled && !s.should_use_draft() && s.cooldown_tokens == 0,
          "one accepted draft must leave the sentinel disabled");
    s.observe_plain_decode(64);
    s.observe_step(3);
    CHECK(!s.disabled && s.low_streak == 0 && s.should_use_draft() &&
          s.ema_accept_len == s.disable_threshold,
          "two accepted drafts must re-enable at the threshold");
    for (int i = 0; i < s.low_streak_limit; ++i) {
        s.observe_step(1);
    }
    CHECK(s.disabled, "an isolated accepting probe must allow the sentinel to trip again");

    s.reset();
    CHECK(!s.disabled && s.steps_observed == 0 && std::abs(s.ema_accept_len - 2.0) < 1e-9,
          "sentinel reset failed");
    std::cout << "[PASS] test_sentinel_ema_circuit_breaker_and_recovery\n";
}

void test_tap_buffer_1m_window_and_hc_paths(vf::Model& shared_model,
                                           const std::shared_ptr<DFlash2Model>& dflash_q4) {
    // Part 1: 8-chunk simulated long prefill (total 20000, sliding_window 64).
    const int D = 64;
    const int win = 64;
    const int total = 20000;
    auto dmodel = make_synthetic_dflash2_model(D, 1, 8, win, 64, {1, 3, 5}, DraftQuant::Bf16, 700);
    FlashDFlash2TapBuffer buf(dmodel->config, 8);
    CHECK(buf.layer_to_slot.at(2) == 0 && buf.layer_to_slot.at(4) == 1 &&
          buf.layer_to_slot.at(6) == 2, "layer_to_slot mapping mismatch");

    // Out-of-bounds target_layer_id + 1 must be rejected.
    bool threw = false;
    try {
        auto bad_cfg = dmodel->config;
        bad_cfg.target_layer_ids = {1, 7};
        FlashDFlash2TapBuffer bad_buf(bad_cfg, 8);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw, "lid + 1 == num_model_layers must throw");

    const std::array<std::pair<int, int>, 8> chunks{{
        {0, 3000}, {3000, 3000}, {6000, 3000}, {9000, 3000},
        {12000, 3000}, {15000, 4900}, {19900, 64}, {19964, 36}
    }};
    std::vector<Array> ref_slots;
    for (int s = 0; s < 3; ++s) {
        ref_slots.push_back(normal({win, D}, 8100ULL + static_cast<uint64_t>(s), 0.25f));
    }

    const Array skipped_dummy = mx::zeros({3000, D}, mx::bfloat16);
    for (size_t c = 0; c < 6; ++c) {
        for (int lid : {2, 4, 6}) {
            buf.observe(lid, TapAdapter::NextLayerHcAttnMixed, skipped_dummy, chunks[c].first, total);
        }
        CHECK(buf.empty() && buf.buffered_rows(0) == 0,
              "early chunks before win_start must not allocate or buffer taps");
    }

    // Chunks 6 and 7 overlap [19936, 20000).
    for (int s = 0; s < 3; ++s) {
        const int lid = dmodel->config.target_layer_ids[static_cast<size_t>(s)] + 1;
        // Chunk 6: [19900, 19964), tail rows [36, 64) map to ref_slots[s][0..28).
        Array c6 = mx::concatenate({mx::zeros({36, D}, mx::bfloat16),
                                    mx::slice(ref_slots[static_cast<size_t>(s)], {0, 0}, {28, D})}, 0);
        buf.observe(lid, TapAdapter::NextLayerHcAttnMixed, c6, chunks[6].first, total);
        CHECK(buf.buffered_rows(s) == 28, "chunk 6 tail count mismatch");

        // Chunk 7: [19964, 20000), rows [0, 36) map to ref_slots[s][28..64).
        Array c7 = mx::slice(ref_slots[static_cast<size_t>(s)], {28, 0}, {64, D});
        buf.observe(lid, TapAdapter::NextLayerHcAttnMixed, c7, chunks[7].first, total);
        CHECK(buf.buffered_rows(s) == 64, "chunk 7 tail count mismatch");
    }

    auto st_buf = dmodel->create_state();
    auto st_ref = dmodel->create_state();
    buf.flush_to_state(*dmodel, st_buf);
    CHECK(buf.empty(), "flush_to_state must clear tap buffer");
    CHECK(st_buf.committed_length() == 20000 && st_buf.valid_count == 64,
          "flushed state length mismatch");
    const auto pos = st_buf.recent_positions(64);
    for (int i = 0; i < 64; ++i) {
        CHECK(pos[static_cast<size_t>(i)] == 19936 + i, "recent_positions mismatch");
    }
    Array ref_concat = mx::concatenate(ref_slots, -1);
    dmodel->commit_context(st_ref, ref_concat, 19936);
    check_dflash_state_equal(st_buf, st_ref);
    Array embed = normal({64, D}, 8200, 0.2f);
    Array lm_w = normal({64, D}, 8201, 0.2f);
    const auto p_full = dmodel->propose_block_with_weight(st_buf, 5u, embed, lm_w);
    CHECK(p_full.draft_tokens == dmodel->propose_block_with_weight(st_ref, 5u, embed, lm_w).draft_tokens,
          "1M tail tap proposal mismatch");
    std::vector<int32_t> blk_ids(static_cast<size_t>(dmodel->config.block_size), dmodel->config.mask_token_id);
    blk_ids[0] = 5;
    Array blk_embeds = mx::take(embed, Array(blk_ids.data(), {dmodel->config.block_size}, mx::int32), 0);
    const auto p_emb = dmodel->propose_block_with_embeddings(st_buf, 5u, blk_embeds, [&](const Array& h) {
        return mx::matmul(mx::astype(h, mx::float32), mx::transpose(mx::astype(lm_w, mx::float32)));
    });
    CHECK(p_emb.draft_tokens == p_full.draft_tokens, "propose_block_with_embeddings mismatch");

    // Part 2: 0-ULP NextLayerHcAttnMixed parity across hc_bulk_prefill_layer, flash_hc_v2 and hc_block.
    auto run_hc_path_check = [&](bool batch_defaults, bool decoding_step, int rows) {
        shared_model.scoped_batch_defaults = batch_defaults;
        vf::Session sess(shared_model, 256);
        sess.attach_flash_dflash2(dflash_q4);
        const auto ids = make_prompt(rows, 4242);
        const auto pos_ids = positions(0, rows);
        uint32_t tok = 0;

        // Run direct reference of the layer-by-layer HC path alongside forward().
        vf::Session ref_sess(shared_model, 256);
        auto rx = vf::embedding(shared_model.weights, ids, {}, vf::embedding_name, vf::streams);
        const Array rpos(pos_ids.data(), {rows, 3}, mx::int32);
        const bool use_bulk = !decoding_step && rows >= 64 &&
            vf::flash_hc_bulk::available(shared_model.scoped_batch_defaults, shared_model.width());
        const bool use_hv2 = decoding_step && rows == 1 &&
            vf::flash_hc_v2::enabled(shared_model.scoped_batch_defaults);
        const bool use_cross = use_hv2 && vf::flash_hc_v2::cross_write_enabled(shared_model.scoped_batch_defaults);
        vf::HcResidual carry;
        std::vector<Array> direct_taps;
        for (int i = 0; i < trunk_layers; ++i) {
            const auto& layer = shared_model.layers[static_cast<size_t>(i)];
            const auto& prefix = layer.prefix;
            if (layer.has_ple) {
                vf::flush_hc_residual(rx, carry);
                rx = rx + vf::ple(shared_model.weights, prefix, rx, ids, shared_model.eos,
                                  ref_sess.layers[static_cast<size_t>(i)].ple,
                                  shared_model.ple_source(static_cast<size_t>(i)), decoding_step);
            }
            const auto attn_p = prefix + ".attn_hyper_connection";
            const auto mlp_p = prefix + ".mlp_hyper_connection";
            const auto r_attn = [&](const Array& mixed) {
                if (i >= 1 && i <= 3) {
                    direct_taps.push_back(mixed);
                }
                return vf::attention(shared_model.weights, prefix, layer.linear, mixed, rpos,
                                     ref_sess.layers[static_cast<size_t>(i)].attention,
                                     shared_model.rotary, decoding_step && rows == 1);
            };
            const auto r_mlp = [&](const Array& mixed) {
                return vf::moe(shared_model, prefix + ".mlp", mixed,
                               (decoding_step && rows == 1) ? &ref_sess.layers[static_cast<size_t>(i)].decode_moe : nullptr);
            };
            if (use_bulk) {
                rx = vf::hc_bulk_prefill_layer(shared_model.weights, attn_p, mlp_p, std::move(rx),
                                               r_attn, r_mlp, &carry, true, i + 1 < trunk_layers);
            } else if (use_hv2) {
                std::optional<vf::flash_hc_v2::Result> fa;
                if (carry) {
                    const vf::flash_hc_v2::ResidualWrite aw{carry->first, carry->second};
                    fa = vf::flash_hc_v2::project(shared_model.weights, attn_p, rx, true, &aw);
                } else {
                    fa = vf::flash_hc_v2::project(shared_model.weights, attn_p, rx, true);
                }
                CHECK(fa.has_value(), "flash_hc_v2 attn project must succeed");
                if (carry) {
                    rx = fa->residual;
                    carry.reset();
                }
                auto br = r_attn(fa->mixed);
                const vf::flash_hc_v2::ResidualWrite mw{br, fa->injection};
                auto fm = vf::flash_hc_v2::project(shared_model.weights, mlp_p, rx, true, &mw);
                CHECK(fm.has_value(), "flash_hc_v2 mlp project must succeed");
                auto mo = r_mlp(fm->mixed);
                if (use_cross) {
                    rx = fm->residual;
                    carry.emplace(std::move(mo), fm->injection);
                } else {
                    rx = vf::hc_write(fm->residual, mo, fm->injection);
                }
            } else {
                vf::flush_hc_residual(rx, carry);
                rx = vf::hc_block(shared_model.weights, attn_p, rx, r_attn);
                rx = vf::hc_block(shared_model.weights, mlp_p, rx, r_mlp);
            }
            mx::eval(rx);
        }
        auto direct_state = dflash_q4->create_state();
        dflash_q4->commit_context(direct_state, mx::concatenate(direct_taps, -1), 0);

        vf::forward(sess, ids, pos_ids.data(), {}, {}, vf::vocabulary, &tok, decoding_step);
        check_dflash_state_equal(sess.flash_dflash2->state, direct_state);
    };

    run_hc_path_check(true, false, 64);
    run_hc_path_check(false, false, 64);
    run_hc_path_check(true, true, 1);
    run_hc_path_check(false, true, 1);

    // Part 3: prefill_flash_cohort tap capture parity (1-view 0-ULP vs forward, 2-view vs unattached cohort).
    {
        shared_model.scoped_batch_defaults = true;
        const auto ids0 = make_prompt(96, 5101);
        const auto ids1 = make_prompt(80, 5102);
        const auto pos0 = positions(0, 96);
        const auto pos1 = positions(0, 80);

        vf::Session single0(shared_model, 256);
        vf::Session single1(shared_model, 256);
        single0.attach_flash_dflash2(dflash_q4);
        single1.attach_flash_dflash2(dflash_q4);
        uint32_t s_seed0 = 0, s_seed1 = 0;
        vf::forward(single0, ids0, pos0.data(), {}, {}, vf::vocabulary, &s_seed0, false);
        vf::forward(single1, ids1, pos1.data(), {}, {}, vf::vocabulary, &s_seed1, false);

        // 1-view cohort must match single-session forward() 0-ULP in both trunk and DFlash2State.
        vf::Session solo0(shared_model, 256);
        solo0.attach_flash_dflash2(dflash_q4);
        solo0.flash_dflash2->set_expected_prompt_tokens(96);
        const std::array<VfCohortSegment, 1> solo_segs{{
            {&solo0, ids0.data(), pos0.data(), static_cast<uint32_t>(ids0.size()), vf_cohort_emit_seed},
        }};
        std::array<uint32_t, 1> solo_seeds{};
        vf::prefill_cohort(shared_model, solo_segs, solo_seeds);
        CHECK(solo_seeds[0] == s_seed0 && solo0.flash_dflash2->expected_prompt_tokens == 0,
              "1-view cohort seed/expected_prompt_tokens mismatch");
        check_trunk_state(solo0, single0);
        check_dflash_state_equal(solo0.flash_dflash2->state, single0.flash_dflash2->state);

        // 2-view cohort with flash_dflash2 attached must match unattached 2-view cohort 0-ULP.
        vf::Session coh0_ref(shared_model, 256);
        vf::Session coh1_ref(shared_model, 256);
        const std::array<VfCohortSegment, 2> ref_segs{{
            {&coh0_ref, ids0.data(), pos0.data(), static_cast<uint32_t>(ids0.size()), vf_cohort_emit_seed},
            {&coh1_ref, ids1.data(), pos1.data(), static_cast<uint32_t>(ids1.size()), vf_cohort_emit_seed},
        }};
        std::array<uint32_t, 2> ref_seeds{};
        vf::prefill_cohort(shared_model, ref_segs, ref_seeds);

        vf::Session coh0(shared_model, 256);
        vf::Session coh1(shared_model, 256);
        coh0.attach_flash_dflash2(dflash_q4);
        coh1.attach_flash_dflash2(dflash_q4);
        coh0.flash_dflash2->set_expected_prompt_tokens(96);
        coh1.flash_dflash2->set_expected_prompt_tokens(80);
        const std::array<VfCohortSegment, 2> segs{{
            {&coh0, ids0.data(), pos0.data(), static_cast<uint32_t>(ids0.size()), vf_cohort_emit_seed},
            {&coh1, ids1.data(), pos1.data(), static_cast<uint32_t>(ids1.size()), vf_cohort_emit_seed},
        }};
        std::array<uint32_t, 2> c_seeds{};
        vf::prefill_cohort(shared_model, segs, c_seeds);
        CHECK(c_seeds[0] == ref_seeds[0] && c_seeds[1] == ref_seeds[1] &&
              c_seeds[0] == s_seed0 && c_seeds[1] == s_seed1, "cohort seed mismatch");
        CHECK(coh0.flash_dflash2->expected_prompt_tokens == 0 &&
              coh1.flash_dflash2->expected_prompt_tokens == 0,
              "cohort prefill must clear completed expected_prompt_tokens");
        check_trunk_state(coh0, coh0_ref);
        check_trunk_state(coh1, coh1_ref);
        CHECK(coh0.flash_dflash2->state.committed_length() == 96 &&
              coh1.flash_dflash2->state.committed_length() == 80 &&
              coh0.flash_dflash2->state.recent_positions(coh0.flash_dflash2->state.valid_count) ==
                  single0.flash_dflash2->state.recent_positions(single0.flash_dflash2->state.valid_count) &&
              coh1.flash_dflash2->state.recent_positions(coh1.flash_dflash2->state.valid_count) ==
                  single1.flash_dflash2->state.recent_positions(single1.flash_dflash2->state.valid_count),
              "2-view cohort DFlash2State positions mismatch");
        CHECK(vf::propose_flash_dflash2(coh0, c_seeds[0], 96) &&
              vf::propose_flash_dflash2(coh1, c_seeds[1], 80),
              "propose after 2-view cohort prefill failed");
    }

    mx::synchronize();
    mx::clear_cache();
    std::cout << "[PASS] test_tap_buffer_1m_window_and_hc_paths\n";
}

Array reference_hc_mean(const Array& input, int hidden, const vf::HcResidual& carry = {},
                        std::optional<Array>* first_stream = nullptr) {
    auto residual = mx::contiguous(mx::astype(input, mx::float32));
    mx::eval(residual);
    std::optional<Array> branch;
    std::optional<Array> injection;
    if (carry) {
        branch = mx::contiguous(mx::astype(carry->first, mx::float32));
        injection = mx::contiguous(mx::astype(carry->second, mx::float32));
        mx::eval(*branch, *injection);
    }
    const auto* x = residual.data<float>();
    const auto* mlp = branch ? branch->data<float>() : nullptr;
    const auto* gates = injection ? injection->data<float>() : nullptr;
    const bool bf16 = input.dtype() == mx::bfloat16;
    const auto round = [bf16](float value) {
        return bf16 ? static_cast<float>(mx::bfloat16_t(value)) : value;
    };
    std::vector<mx::bfloat16_t> output(static_cast<size_t>(input.shape(0)) * hidden);
    std::vector<mx::bfloat16_t> stream_zero(first_stream ? output.size() : 0);
    for (int row = 0; row < input.shape(0); ++row) {
        for (int d = 0; d < hidden; ++d) {
            std::array<float, 4> streams{};
            for (int stream = 0; stream < 4; ++stream) {
                const float skip = x[(static_cast<size_t>(row) * 4 + stream) * hidden + d];
                streams[stream] = carry
                    ? round(skip + round(mlp[row * hidden + d] * gates[row * 4 + stream]))
                    : skip;
            }
            const size_t offset = static_cast<size_t>(row) * hidden + d;
            output[offset] = mx::bfloat16_t((streams[0] + streams[1] + streams[2] + streams[3]) * 0.25f);
            if (first_stream) {
                stream_zero[offset] = mx::bfloat16_t(streams[0]);
            }
        }
    }
    if (first_stream) {
        first_stream->emplace(stream_zero.data(), mx::Shape{input.shape(0), hidden}, mx::bfloat16);
    }
    return Array(output.data(), {input.shape(0), hidden}, mx::bfloat16);
}

void test_post_layer_tap_mapping_and_rounding() {
    constexpr int d = 64;
    auto cfg = make_synthetic_dflash2_config(d, 1, 8, 64, 128, {1, 3});
    cfg.tap_adapter = TapAdapter::PostLayerHcMean4;
    cfg.is_causal = false;
    FlashDFlash2TapBuffer buf(cfg, 4);
    const auto finished = mx::astype(mx::concatenate({
        mx::full({2, d}, 256.0f), mx::full({2, d}, 1.0f),
        mx::full({2, d}, -256.0f), mx::zeros({2, d})}, 1), mx::bfloat16);
    const auto mixed = mx::zeros({2, d}, mx::bfloat16);
    CHECK(buf.observe(2, TapAdapter::PostLayerHcMean4, finished, 17, 19) == nullptr,
          "capture must not shift completed layer IDs");
    CHECK(buf.observe(1, TapAdapter::NextLayerHcAttnMixed, mixed, 17, 19) == nullptr,
          "a learned mix cannot supply a completed layer tap");
    CHECK(buf.slot_for(3, TapAdapter::PostLayerHcMean4) == 1, "last completed layer is valid");
    const auto* tap = buf.observe(1, TapAdapter::PostLayerHcMean4, finished, 17, 19);
    CHECK(tap && buf.slot_positions[0] == std::vector<int>({17, 18}), "tap positions differ");
    CHECK(mismatches(*tap, reference_hc_mean(finished, d)) == 0 &&
          mismatches(*tap, mx::astype(mx::full({2, d}, 0.25f), mx::bfloat16)) == 0,
          "four HC streams must be reduced in FP32 and stored as BF16");
    CHECK(mismatches(*tap, mixed) != 0, "learned mix decoy matches completed layer mean");

    // This cancellation case distinguishes the fixed FP32 order from pairwise addition.
    constexpr int production_hidden = flash80_geo.hidden;
    constexpr int grouped_rows = 64;
    auto wide_cfg = make_synthetic_dflash2_config(production_hidden, 1, 8, 64, 128, {0});
    wide_cfg.tap_adapter = TapAdapter::PostLayerHcMean4;
    wide_cfg.is_causal = false;
    const FlashDFlash2TapBuffer wide(wide_cfg, 1);
    const auto input = mx::astype(mx::concatenate({
        mx::full({grouped_rows, production_hidden}, 16777216.0f),
        mx::ones({grouped_rows, production_hidden}), mx::ones({grouped_rows, production_hidden}),
        mx::full({grouped_rows, production_hidden}, -16777216.0f)}, 1), mx::bfloat16);
    const auto one = mx::slice(input, {0, 0}, {1, production_hidden * 4});
    const auto group_result = wide.feature(input);
    CHECK(mismatches(group_result, mx::zeros({grouped_rows, production_hidden}, mx::bfloat16)) == 0 &&
          mismatches(wide.feature(one), mx::slice(group_result, {0, 0}, {1, production_hidden})) == 0,
          "singleton and grouped FP32 tap reduction must use the same rounding order");
    std::cout << "[PASS] test_post_layer_tap_mapping_and_rounding\n";
}

struct DraftFixture {
    std::string path;

    explicit DraftFixture(const std::unordered_map<std::string, Array>& tensors) {
        const auto pattern =
            (std::filesystem::temp_directory_path() / "vf-flash-dflash2-XXXXXX.safetensors").string();
        std::vector<char> name(pattern.begin(), pattern.end());
        name.push_back('\0');
        const int fd = mkstemps(name.data(), 12);
        CHECK(fd >= 0, "mkstemps failed");
        close(fd);
        path = name.data();
        try {
            mx::save_safetensors(path, tensors);
        } catch (...) {
            std::remove(path.c_str());
            throw;
        }
    }

    ~DraftFixture() { std::remove(path.c_str()); }

    int load(void* model, const DFlash2Config& cfg, std::span<char> error) const {
        uint64_t resident_bytes = 0;
        return vf_text_model_load_dflash2(
            model, path.c_str(), cfg.num_hidden_layers, cfg.block_size, cfg.hidden_size, cfg.intermediate_size,
            cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.sliding_window,
            cfg.conv_kernel_size, cfg.conv_group_size, cfg.selector_rank, cfg.selector_top_k, cfg.vocab_size,
            cfg.valid_vocab_size, cfg.mask_token_id, cfg.max_position_embeddings, cfg.rope_theta,
            cfg.rms_norm_eps, cfg.final_logit_softcapping, cfg.is_causal, cfg.target_layer_ids.data(),
            cfg.target_layer_ids.size(), static_cast<uint8_t>(cfg.tap_adapter), static_cast<uint8_t>(DraftQuant::Q4),
            &resident_bytes, error.data(), error.size());
    }
};

struct HcTapTrace {
    struct Input {
        int start;
        Array residual;
        vf::HcResidual carry;
    };

    std::map<int, Input> completed;
    std::map<int, Array> mixed;
    std::map<int, std::pair<int, Array>> observed;

    void connect(vf::Session& session) {
        session.flash_hc_tap_context = this;
        session.flash_hc_tap_trace = [](void* context, int layer, int start, TapAdapter source,
                                       const Array& input, const Array* branch, const Array* gate) {
            auto& trace = *static_cast<HcTapTrace*>(context);
            if (source == TapAdapter::NextLayerHcAttnMixed) {
                trace.mixed.insert_or_assign(layer, input);
                return;
            }
            vf::HcResidual carry;
            if (branch && gate) carry.emplace(*branch, *gate);
            trace.completed.insert_or_assign(layer, Input{start, input, std::move(carry)});
        };
        session.flash_hc_feature_trace = [](void* context, int layer, int start, const Array& feature) {
            auto& trace = *static_cast<HcTapTrace*>(context);
            trace.observed.insert_or_assign(layer, std::pair{start, feature});
        };
    }

    Array check(int start, int rows, const char* phase, bool check_deferred = false) const {
        constexpr int hidden = flash80_geo.hidden;
        CHECK(completed.size() == 3 && mixed.size() == 3 && observed.size() == 2,
              "%s: wrong number of 80B trunk layers or captured slots", phase);
        std::vector<Array> expected;
        for (int layer : {0, 1}) {
            const auto& input = completed.at(layer);
            const auto [tap_start, tap] = observed.at(layer);
            const int begin = start - input.start;
            CHECK(begin >= 0 && tap_start == start && tap.shape(0) == rows,
                  "%s: incorrect positions for layer %d", phase, layer);
            const bool check_first_slot = check_deferred && layer == 0;
            std::optional<Array> completed_first_stream;
            const auto mean = reference_hc_mean(input.residual, hidden, input.carry,
                                                check_first_slot ? &completed_first_stream : nullptr);
            auto selected = mx::slice(mean, {begin, 0}, {begin + rows, hidden});
            CHECK(mismatches(tap, selected) == 0, "%s: wrong completed-layer tap at layer %d", phase, layer);
            if (check_first_slot) {
                CHECK(input.carry && mismatches(mean, reference_hc_mean(input.residual, hidden)) != 0,
                      "%s: first slot must include the deferred MLP write", phase);
                CHECK(completed_first_stream && mismatches(mean, *completed_first_stream) != 0,
                      "%s: first stream after the MLP write is an ineffective negative control", phase);
            }
            const auto& next = completed.at(layer + 1);
            CHECK(mismatches(mean, reference_hc_mean(next.residual, hidden, next.carry)) != 0,
                  "%s: the next completed layer must differ at layer %d", phase, layer);
            CHECK(mismatches(mean, mixed.at(layer + 1)) != 0,
                  "%s: the next learned mix must differ at layer %d", phase, layer);
            expected.push_back(std::move(selected));
        }
        return mx::concatenate(std::move(expected), -1);
    }
};

void test_post_layer_taps_across_flash_entry_points() {
    constexpr int prefix_rows = 64;
    constexpr int short_tail = 3;
    const std::array<uint8_t, 3> layers{1, 1, 1};
    char err[512]{};
    void* handle = nullptr;
    CHECK(vf_text_model_new(layers.data(), layers.size(), eos_token, flash80_geo.top_k, true,
                            64, 8, 0, false, false, &handle, err, sizeof(err)) == 0,
          "Flash-Next model creation failed: %s", err);
    const std::unique_ptr<void, decltype(&vf_text_model_free)> owner(handle, &vf_text_model_free);
    auto& model = *static_cast<vf::Model*>(handle);
    build_qwen4_trunk_without_mtp(model, flash80_geo, true);
    CHECK(vf_text_model_check(handle, err, sizeof(err)) == 0 && model.flash_geom.is_80b(),
          "invalid synthetic Flash-Next geometry: %s", err);
    model.scoped_batch_defaults = true;
    CHECK(vf::flash_hc_bulk::available(true, flash80_geo.hidden) && vf::flash_prefill_pipeline::enabled() &&
          vf::flash_prefill_pipeline::layers_per_group() > 1, "test requires the default deferred bulk path");

    auto cfg = make_synthetic_dflash2_config(flash80_geo.hidden, 1, 8, prefix_rows, vf::vocabulary, {0, 1});
    cfg.is_causal = false;
    cfg.tap_adapter = TapAdapter::PostLayerHcMean4;
    const DraftFixture fixture(make_synthetic_dflash2_tensors(cfg, 9201));
    auto wrong = cfg;
    wrong.is_causal = true;
    wrong.tap_adapter = TapAdapter::NextLayerHcAttnMixed;
    CHECK(fixture.load(handle, wrong, err) != 0, "80B must reject the 35B adapter through the FFI");
    CHECK(fixture.load(handle, cfg, err) == 0, "80B draft FFI load failed: %s", err);
    const auto& draft = *model.dflash2_model;
    const auto enable = [&](vf::Session& session, int expected) {
        CHECK(vf_text_session_dflash2_enable(&session, err, sizeof(err)) == 0 &&
              vf_text_session_dflash2_set_expected_prompt_tokens(&session, expected, err, sizeof(err)) == 0,
              "80B draft session setup failed: %s", err);
    };

    vf::Session active(model, 256), peer(model, 256), ordinary(model, 256), plain(model, 256);
    vf::Session peer_plain(model, 256), control_prefill(model, 256);
    enable(active, prefix_rows + 1);
    enable(peer, prefix_rows + short_tail);
    enable(ordinary, prefix_rows + 1);
    enable(control_prefill, prefix_rows + 1);
    HcTapTrace active_trace, peer_trace, decode_trace, control_trace;
    active_trace.connect(active);
    peer_trace.connect(peer);
    auto expected = draft.create_state();
    auto peer_expected = draft.create_state();
    const auto prefix = make_prompt(prefix_rows, 5101);
    const auto peer_prefix = make_prompt(prefix_rows, 5102);
    const auto pos = positions(0, prefix_rows);
    uint32_t seed = 0, ordinary_seed = 0, plain_seed = 0;
    const vf::precision::Scope exact(vf::call_context(&model, vf::precision::exact,
                                                       vf::precision::Phase::prefill, nullptr, 0));
    vf::forward(active, prefix, pos.data(), {}, {}, vf::vocabulary, &seed, false, true);
    vf::forward(ordinary, prefix, pos.data(), {}, {}, vf::vocabulary, &ordinary_seed, false, true);
    vf::forward(plain, prefix, pos.data(), {}, {}, vf::vocabulary, &plain_seed, false, true);
    vf::forward(control_prefill, prefix, pos.data(), {}, {}, vf::vocabulary, nullptr, false, true);
    vf::forward(peer, peer_prefix, pos.data(), {}, {}, vf::vocabulary, nullptr, false, true);
    vf::forward(peer_plain, peer_prefix, pos.data(), {}, {}, vf::vocabulary, nullptr, false, true);
    CHECK(seed == ordinary_seed && seed == plain_seed && !plain.stops(seed), "exact prefill seeds differ");
    draft.commit_context(expected, active_trace.check(1, prefix_rows - 1, "single prefill", true), 1);
    draft.commit_context(peer_expected,
                         peer_trace.check(short_tail, prefix_rows - short_tail, "peer single prefill", true),
                         short_tail);
    check_dflash_state_equal(active.flash_dflash2->state, expected, "single prefill");
    check_dflash_state_equal(peer.flash_dflash2->state, peer_expected, "peer single prefill");

    const auto tail = make_prompt(short_tail, 5103);
    const auto tail_pos = positions(prefix_rows, short_tail);
    const std::array<VfCohortSegment, 2> segments{{
        {&active, &seed, tail_pos.data(), 1, vf_cohort_emit_seed},
        {&peer, tail.data(), tail_pos.data(), short_tail, vf_cohort_emit_seed},
    }};
    auto plain_segments = segments;
    plain_segments[0].session = &plain;
    plain_segments[1].session = &peer_plain;
    std::array<uint32_t, 2> seeds{}, plain_seeds{};
    vf::prefill_cohort(model, segments, seeds);
    vf::prefill_cohort(model, plain_segments, plain_seeds);
    CHECK(seeds == plain_seeds && !plain.stops(seeds[0]), "tap capture changed exact cohort seeds");
    draft.commit_context(expected, active_trace.check(prefix_rows, 1, "cohort short tail"), prefix_rows);
    draft.commit_context(peer_expected, peer_trace.check(prefix_rows, short_tail, "cohort offset tail"), prefix_rows);
    check_dflash_state_equal(active.flash_dflash2->state, expected, "cohort short tail");
    check_dflash_state_equal(peer.flash_dflash2->state, peer_expected, "cohort offset tail");

    const vf::precision::Scope decode(vf::call_context(&model, vf::precision::exact,
                                                        vf::precision::Phase::decode, nullptr, 0));
    const uint32_t anchor = seeds[0];
    // One-row stock HC and MoE give both entries the same trunk arithmetic.
    model.scoped_batch_defaults = false;
    model.top_k = 17;
    control_trace.connect(control_prefill);
    decode_trace.connect(ordinary);
    uint32_t control_seed = 0, decoded_seed = 0;
    vf::forward(control_prefill, {&seed, 1}, tail_pos.data(), {}, {}, vf::vocabulary, &control_seed, false);
    vf::forward(ordinary, {&seed, 1}, tail_pos.data(), {}, {}, vf::vocabulary, &decoded_seed, true);
    CHECK(control_seed == decoded_seed &&
          mismatches(control_trace.check(prefix_rows, 1, "same-position prefill"),
                     decode_trace.check(prefix_rows, 1, "same-position decode")) == 0,
          "prefill and decode captured different taps at the same position");
    check_dflash_state_equal(ordinary.flash_dflash2->state, control_prefill.flash_dflash2->state,
                             "same-position prefill and decode");
    model.top_k = flash80_geo.top_k;
    model.scoped_batch_defaults = true;

    // Make the first draft correct and the second wrong so only two of four rows commit.
    const int verify_pos = prefix_rows + 1;
    std::array<uint32_t, 4> tokens{anchor};
    for (size_t row = 0; row + 1 < tokens.size(); ++row) {
        const int at = verify_pos + static_cast<int>(row);
        const auto row_pos = positions(at, 1);
        vf::forward(plain, {&tokens[row], 1}, row_pos.data(), {}, {}, vf::vocabulary, &tokens[row + 1], true);
        CHECK(!plain.stops(tokens[row + 1]), "synthetic continuation hit EOS");
    }
    auto& df = *active.flash_dflash2;
    const uint32_t rejected = (tokens[2] + 1u) % vf::vocabulary;
    const std::array<uint32_t, 4> verify_input{anchor, tokens[1], rejected, tokens[3]};
    df.pending_draft.assign(verify_input.begin() + 1, verify_input.end());
    df.pending_position = verify_pos;
    std::array<uint32_t, 8> committed{};
    size_t count = 0;
    const vf::sampling::Params greedy{17, verify_pos, 0.0f, vf::sampling::top_p_one, 0, 0};
    CHECK(vf_text_session_dflash2_verify_step(&active, anchor, verify_pos, 4, vf::precision::exact,
                                             &greedy, committed.data(), committed.size(), &count, nullptr,
                                             nullptr, err, sizeof(err)) == 0,
          "80B partial verify failed: %s", err);
    CHECK(count == 2 && committed[0] == tokens[1] && committed[1] == tokens[2] &&
          df.stats.verify_steps == 1 && df.stats.draft_tokens == 3 && df.stats.accepted == 1 &&
          df.state.committed_length() == verify_pos + 2,
          "80B partial verify changed exact tokens or retained rejected rows");
    const auto all_features = active_trace.check(verify_pos, static_cast<int>(verify_input.size()), "verify");
    draft.commit_context(expected, mx::slice(all_features, {0, 0}, {static_cast<int>(count), cfg.tap_in_dim()}),
                         verify_pos, nullptr, /*exact_lanes=*/true);
    check_dflash_state_equal(df.state, expected, "partial verify");

    const int continuation = verify_pos + 2;
    const auto continuation_pos = positions(continuation, 1);
    uint32_t next = 0;
    vf::forward(active, {&tokens[2], 1}, continuation_pos.data(), {}, {}, vf::vocabulary, &next, true);
    CHECK(next == tokens[3], "80B decode after partial rejection changed exact output");
    draft.commit_context(expected, active_trace.check(continuation, 1, "decode after rejection"), continuation);
    check_dflash_state_equal(df.state, expected, "decode after rejection");
    check_trunk_state(active, plain);
    std::cout << "[PASS] test_post_layer_taps_across_flash_entry_points\n";
}

void test_qwen4_e2e_verify_and_bit_exact_parity(vf::Model& model,
                                                 const std::shared_ptr<DFlash2Model>& dflash_model) {
    model.scoped_batch_defaults = true;
    CHECK(!model.flash_mtp.has_value(), "model must not carry built-in flash_mtp");

    // Verify attach_flash_dflash2 rejects vocab mismatch fail-fast.
    {
        auto bad_vocab = make_synthetic_dflash2_model(
            qwen4_geo.hidden, 1, 8, 2048, 128, {0, 1, 2}, DraftQuant::Q4, 9201);
        vf::Session tmp(model, 512);
        bool threw_vocab = false;
        try {
            tmp.attach_flash_dflash2(bad_vocab);
        } catch (const std::invalid_argument&) {
            threw_vocab = true;
        }
        CHECK(threw_vocab, "attach_flash_dflash2 must reject mismatched vocab_size");
    }

    // Verify attaching external flash_dflash2 invalidates built-in flash_mtp and reset() keeps it disabled.
    {
        vf::Session tmp(model, 4096);
        tmp.flash_mtp.emplace(4096);
        CHECK(tmp.flash_mtp->valid, "flash_mtp must start valid");
        tmp.attach_flash_dflash2(dflash_model);
        CHECK(!tmp.flash_mtp->valid && tmp.flash_dflash2 && tmp.flash_dflash2->valid,
              "attaching flash_dflash2 must invalidate built-in flash_mtp");
        tmp.reset();
        CHECK(!tmp.flash_mtp->valid && tmp.flash_dflash2->valid,
              "session.reset() must reset flash_dflash2 and keep flash_mtp invalidated");

        // Verify vf_text_mtp_enable invalidates flash_dflash2 (mutual exclusion).
        model.mtp_requested = true;
        model.flash_mtp.emplace(vf::flash_mtp::Layout{"mtp", "mtp.layers.0", "mtp.hyper_connection_mixer", qwen4_geo.top_k});
        char mtp_err[256]{};
        CHECK(vf_text_mtp_enable(&tmp, mtp_err, sizeof(mtp_err)) == 0, "vf_text_mtp_enable failed: %s", mtp_err);
        CHECK(!tmp.flash_dflash2->valid && tmp.flash_mtp && tmp.flash_mtp->valid,
              "vf_text_mtp_enable must invalidate flash_dflash2");
        model.flash_mtp.reset();
        model.mtp_requested = false;
    }

    const int prompt_len = 2100;
    const auto prompt_ids = make_prompt(prompt_len, 1);

    auto run_prefill = [&](vf::Session& s) {
        uint32_t seed = 0;
        for (int start = 0; start < prompt_len; start += 1024) {
            const int count = std::min(1024, prompt_len - start);
            const auto pos = positions(start, count);
            const bool last = start + count == prompt_len;
            vf::forward(s, {prompt_ids.data() + start, static_cast<size_t>(count)}, pos.data(),
                        {}, {}, vf::vocabulary, last ? &seed : nullptr, false);
        }
        return seed;
    };

    std::vector<uint32_t> greedy;
    {
        vf::Session oracle(model, 2560);
        const uint32_t oracle_seed = run_prefill(oracle);
        greedy.push_back(oracle_seed);
        for (int i = 0; i < 64; ++i) {
            const auto pos = positions(prompt_len + i, 1);
            uint32_t next = 0;
            vf::forward(oracle, {&greedy.back(), 1}, pos.data(), {}, {}, vf::vocabulary, &next, true);
            greedy.push_back(next);
        }
    }
    mx::synchronize();
    mx::clear_cache();

    vf::Session ref(model, 2560);
    vf::Session subj(model, 2560);
    subj.attach_flash_dflash2(dflash_model);
    subj.flash_dflash2->set_expected_prompt_tokens(prompt_len);

    const uint32_t ref_seed = run_prefill(ref);
    const uint32_t subj_seed = run_prefill(subj);
    CHECK(ref_seed == greedy[0] && ref_seed == subj_seed, "prefill seed mismatch");
    CHECK(subj.flash_dflash2->state.committed_length() == prompt_len &&
          subj.flash_dflash2->expected_prompt_tokens == 0,
          "DFlash2State committed_length mismatch or expected_prompt_tokens not cleared after prefill");
    check_trunk_state(subj, ref);

    auto advance_ref = [&](int start_idx, int count) {
        for (int k = 0; k < count; ++k) {
            const int idx = start_idx + k;
            const auto pos = positions(prompt_len + idx, 1);
            uint32_t next = 0;
            vf::forward(ref, {&greedy[static_cast<size_t>(idx)], 1}, pos.data(),
                        {}, {}, vf::vocabulary, &next, true);
            CHECK(next == greedy[static_cast<size_t>(idx + 1)], "ref diverged from oracle");
        }
    };

    int at = 0;
    std::vector<uint32_t> committed;

    // 1. Test first step with empty pending_draft (falls back to 1 plain decode and proposes next).
    vf::verify_flash_dflash2_step(subj, greedy[static_cast<size_t>(at)], prompt_len + at, 32, committed);
    CHECK(committed.size() == 1 && committed[0] == greedy[static_cast<size_t>(at + 1)],
          "initial fallback step mismatch");
    CHECK(subj.flash_dflash2->has_pending_draft(prompt_len + at + 1) &&
          subj.flash_dflash2->pending_draft.size() == 7,
          "propose_block did not generate B-1 = 7 draft tokens");
    advance_ref(at, 1);
    at += 1;
    check_trunk_state(subj, ref);

    // 2. Test rows = 2, 4, 6, 8 across full accept, partial accept, full reject (count = 1),
    //    and odd budgets (3, 5, 7 -> 2, 4, 6 rows) and budget = 1.
    struct VerifyCase {
        int draft_len;
        int match_count;
        int budget;
        int expected_rows;
        int expected_count;
    };
    const std::array<VerifyCase, 11> cases{{
        {1, 1, 32, 2, 2},   // rows=2 full accept
        {1, 0, 32, 2, 1},   // rows=2 full reject
        {3, 3, 32, 4, 4},   // rows=4 full accept
        {3, 1, 32, 4, 2},   // rows=4 partial accept
        {3, 0, 32, 4, 1},   // rows=4 full reject
        {5, 5, 32, 6, 6},   // rows=6 full accept
        {5, 2, 32, 6, 3},   // rows=6 partial accept
        {7, 7, 32, 8, 8},   // rows=8 full accept
        {7, 4, 32, 8, 5},   // rows=8 partial accept
        {7, 7, 5,  4, 4},   // odd budget 5 -> 4 rows
        {7, 7, 3,  2, 2},   // odd budget 3 -> 2 rows
    }};
    for (const auto& vc : cases) {
        auto& df = *subj.flash_dflash2;
        df.pending_draft.clear();
        for (int j = 0; j < vc.draft_len; ++j) {
            const uint32_t tok = (j < vc.match_count)
                ? greedy[static_cast<size_t>(at + 1 + j)]
                : (greedy[static_cast<size_t>(at + 1 + j)] + 1u) % vf::vocabulary;
            df.pending_draft.push_back(tok);
        }
        df.pending_position = prompt_len + at;
        const int prev_pos = df.state.committed_length();
        vf::verify_flash_dflash2_step(subj, greedy[static_cast<size_t>(at)],
                                      prompt_len + at, vc.budget, committed);
        CHECK(static_cast<int>(committed.size()) == vc.expected_count,
              "verify count mismatch: got %zu expected %d", committed.size(), vc.expected_count);
        for (int k = 0; k < vc.expected_count; ++k) {
            CHECK(committed[static_cast<size_t>(k)] == greedy[static_cast<size_t>(at + 1 + k)],
                  "verified token %d mismatch", k);
        }
        CHECK(df.state.committed_length() == prev_pos + vc.expected_count,
              "DFlash2State committed_length must advance only by accepted count");
        advance_ref(at, vc.expected_count);
        at += vc.expected_count;
        check_trunk_state(subj, ref);
    }

    // Odd budget = 7 -> 6 rows, and budget = 1 -> 1 row plain decode.
    {
        auto& df = *subj.flash_dflash2;
        df.pending_draft.clear();
        for (int j = 0; j < 7; ++j) {
            df.pending_draft.push_back(greedy[static_cast<size_t>(at + 1 + j)]);
        }
        df.pending_position = prompt_len + at;
        vf::verify_flash_dflash2_step(subj, greedy[static_cast<size_t>(at)],
                                      prompt_len + at, 7, committed);
        CHECK(committed.size() == 6, "odd budget 7 must verify 6 rows");
        advance_ref(at, 6);
        at += 6;
        check_trunk_state(subj, ref);

        vf::verify_flash_dflash2_step(subj, greedy[static_cast<size_t>(at)],
                                      prompt_len + at, 1, committed);
        CHECK(committed.size() == 1 && committed[0] == greedy[static_cast<size_t>(at + 1)],
              "budget 1 must fall back to 1-token decode");
        advance_ref(at, 1);
        at += 1;
        check_trunk_state(subj, ref);
    }

    // 3. In-block EOS truncation (row 1 hits stop_id in a 4-row verify, then row 0 hits stop_id).
    for (int stop_offset : {2, 1}) {
        auto& df = *subj.flash_dflash2;
        subj.stop_ids = {greedy[static_cast<size_t>(at + stop_offset)]};
        df.pending_draft = {
            greedy[static_cast<size_t>(at + 1)],
            greedy[static_cast<size_t>(at + 2)],
            greedy[static_cast<size_t>(at + 3)],
        };
        df.pending_position = prompt_len + at;
        const int prev_pos = df.state.committed_length();
        vf::verify_flash_dflash2_step(subj, greedy[static_cast<size_t>(at)],
                                      prompt_len + at, 16, committed);
        CHECK(static_cast<int>(committed.size()) == stop_offset,
              "EOS truncation expected %d tokens, got %zu", stop_offset, committed.size());
        CHECK(committed.back() == subj.stop_ids[0], "EOS token mismatch");
        CHECK(df.pending_draft.empty() && df.pending_position == -1,
              "must not draft past EOS");
        CHECK(df.state.committed_length() == prev_pos + stop_offset,
              "DFlash2State committed_length mismatch on EOS truncation");
        advance_ref(at, stop_offset);
        at += stop_offset;
        check_trunk_state(subj, ref);
        subj.stop_ids.clear();
    }

    // 4. Non-finite logits rollback (poison row 0 and row 2).
    {
        constexpr uint32_t poisoned = 248111;
        const auto scales_name = std::string(vf::embedding_name) + ".scales";
        const auto orig_scales = model.weights.get(scales_name);
        auto poison = mx::slice_update(
            orig_scales,
            mx::full({1, orig_scales.shape(1)}, std::numeric_limits<float>::quiet_NaN(), orig_scales.dtype()),
            {poisoned, 0}, {poisoned + 1, orig_scales.shape(1)});
        mx::eval(poison);
        model.weights.tensors.insert_or_assign(scales_name, poison);

        auto& df = *subj.flash_dflash2;
        const auto stats_before = df.stats;
        const int dpos_before = df.state.committed_length();
        const double ema_before = df.sentinel.ema_accept_len;
        for (bool poison_row0 : {true, false}) {
            df.pending_draft = {
                greedy[static_cast<size_t>(at + 1)],
                poison_row0 ? greedy[static_cast<size_t>(at + 2)] : poisoned,
                greedy[static_cast<size_t>(at + 3)],
            };
            df.pending_position = prompt_len + at;
            bool threw_nf = false;
            try {
                vf::verify_flash_dflash2_step(
                    subj, poison_row0 ? poisoned : greedy[static_cast<size_t>(at)],
                    prompt_len + at, 16, committed);
            } catch (const vf::NonFiniteMtpLogits&) {
                threw_nf = true;
            }
            CHECK(threw_nf && committed.empty(), "non-finite verify must throw and commit 0 tokens");
            CHECK(df.pending_draft.empty() && df.pending_position == -1,
                  "non-finite verify must clear pending draft");
            CHECK(df.state.committed_length() == dpos_before &&
                  df.stats.verify_steps == stats_before.verify_steps &&
                  df.stats.committed == stats_before.committed &&
                  std::abs(df.sentinel.ema_accept_len - ema_before) < 1e-12,
                  "non-finite verify polluted DFlash2State, Stats or Sentinel");
            check_trunk_state(subj, ref);
        }
        model.weights.tensors.insert_or_assign(scales_name, orig_scales);

        // Verify recovery step after non-finite rollback remains 0-ULP bit-identical.
        CHECK(vf::propose_flash_dflash2(subj, greedy[static_cast<size_t>(at)], prompt_len + at),
              "propose after non-finite rollback failed");
        df.pending_draft[0] = greedy[static_cast<size_t>(at + 1)];
        vf::verify_flash_dflash2_step(subj, greedy[static_cast<size_t>(at)],
                                      prompt_len + at, 16, committed);
        CHECK(!committed.empty() && committed[0] == greedy[static_cast<size_t>(at + 1)],
              "post-nonfinite recovery mismatch");
        advance_ref(at, static_cast<int>(committed.size()));
        at += static_cast<int>(committed.size());
        check_trunk_state(subj, ref);
    }

    // 5. Sentinel circuit breaker end-to-end check inside verify_flash_dflash2_step.
    {
        auto& df = *subj.flash_dflash2;
        df.sentinel.reset();
        df.sentinel.min_warmup_steps = 2;
        df.sentinel.low_streak_limit = 2;
        df.sentinel.probe_cooldown_tokens = 4;
        // Trip the sentinel with repeated full rejections (count = 1).
        for (int k = 0; k < 10 && !df.sentinel.disabled; ++k) {
            df.pending_draft = {(greedy[static_cast<size_t>(at + 1)] + 1u) % vf::vocabulary};
            df.pending_position = prompt_len + at;
            vf::verify_flash_dflash2_step(subj, greedy[static_cast<size_t>(at)],
                                          prompt_len + at, 16, committed);
            CHECK(committed.size() == 1 && committed[0] == greedy[static_cast<size_t>(at + 1)],
                  "rejection step mismatch");
            advance_ref(at, 1);
            at += 1;
        }
        CHECK(df.sentinel.disabled, "sentinel should disable after low-acceptance streak");
        const uint64_t dis_before = df.stats.sentinel_disabled_steps;
        for (int k = 0; k < 4; ++k) {
            vf::verify_flash_dflash2_step(subj, greedy[static_cast<size_t>(at)],
                                          prompt_len + at, 16, committed);
            CHECK(committed.size() == 1 && committed[0] == greedy[static_cast<size_t>(at + 1)],
                  "disabled fallback decode mismatch");
            advance_ref(at, 1);
            at += 1;
        }
        CHECK(df.stats.sentinel_disabled_steps == dis_before + 4,
              "sentinel_disabled_steps counter mismatch");
        CHECK(df.has_pending_draft(prompt_len + at),
              "probe draft must be armed after probe_cooldown_tokens plain decodes");
        check_trunk_state(subj, ref);
    }

    // 6. Multi-turn continuation (Turn 2), non-contiguous timeline defense and snapshot import.
    {
        // Turn 2 continuation with stale expected_prompt_tokens < chunk_start.
        vf::Session turn2(model, 512);
        turn2.attach_flash_dflash2(dflash_model);
        turn2.flash_dflash2->set_expected_prompt_tokens(64);
        const auto t1_ids = make_prompt(64, 6001);
        const auto t1_pos = positions(0, 64);
        uint32_t t_seed = 0;
        vf::forward(turn2, t1_ids, t1_pos.data(), {}, {}, vf::vocabulary, &t_seed, false);
        CHECK(turn2.flash_dflash2->state.committed_length() == 64 &&
              turn2.flash_dflash2->expected_prompt_tokens == 0,
              "Turn 1 must clear expected_prompt_tokens");

        // Stale expected_prompt_tokens from Turn 1 or partial Turn 1 must not drop Turn 2 taps.
        turn2.flash_dflash2->set_expected_prompt_tokens(50);
        const auto t2_ids = make_prompt(16, 6002);
        const auto t2_pos = positions(64, 16);
        vf::forward(turn2, t2_ids, t2_pos.data(), {}, {}, vf::vocabulary, &t_seed, false);
        CHECK(turn2.flash_dflash2->valid && turn2.flash_dflash2->state.committed_length() == 80 &&
              turn2.flash_dflash2->expected_prompt_tokens == 0,
              "Turn 2 continuation must capture taps and advance committed_length");

        // Non-contiguous positions must smoothly invalidate without throwing.
        std::vector<int32_t> non_contig_pos = positions(80, 4);
        non_contig_pos[3] = 85;
        vf::forward(turn2, {t2_ids.data(), 4}, non_contig_pos.data(), {}, {}, vf::vocabulary, &t_seed, false);
        CHECK(!turn2.flash_dflash2->valid, "non-contiguous positions must invalidate flash_dflash2 smoothly");

        // Backward/gap chunk_start must also smoothly invalidate without throwing.
        vf::Session gap_s(model, 512);
        gap_s.attach_flash_dflash2(dflash_model);
        vf::forward(gap_s, t1_ids, t1_pos.data(), {}, {}, vf::vocabulary, &t_seed, false);
        CHECK(gap_s.flash_dflash2->valid && gap_s.flash_dflash2->state.committed_length() == 64,
              "setup failed");
        const auto gap_pos = positions(70, 4);
        vf::forward(gap_s, {t2_ids.data(), 4}, gap_pos.data(), {}, {}, vf::vocabulary, &t_seed, false);
        CHECK(!gap_s.flash_dflash2->valid, "gapped chunk_start must invalidate flash_dflash2 smoothly");

        // Snapshot export / import alignment (session snapshot length must be a multiple of 256).
        const auto s_ids = make_prompt(256, 6003);
        const auto s_pos = positions(0, 256);
        vf::Session snap_src(model, 512);
        vf::forward(snap_src, s_ids, s_pos.data(), {}, {}, vf::vocabulary, nullptr, false);
        struct SnapBuf {
            std::vector<std::vector<uint8_t>> blocks;
            std::vector<uint8_t> anchor;
        } snap;
        auto sink = [](void* user, uint32_t kind, uint64_t, const uint8_t* data, size_t size, uint32_t) -> bool {
            auto* b = static_cast<SnapBuf*>(user);
            if (kind == 0) {
                b->blocks.emplace_back(data, data + size);
            } else {
                b->anchor.assign(data, data + size);
            }
            return true;
        };
        const uint64_t end256 = 256;
        char snap_err[256]{};
        CHECK(vf_text_session_snapshot_export(&snap_src, 256, &end256, 1, true, sink, &snap,
                                              snap_err, sizeof(snap_err)) == 0,
              "snapshot export failed: %s", snap_err);
        vf::Session snap_dst(model, 512);
        snap_dst.attach_flash_dflash2(dflash_model);
        void* importer = nullptr;
        CHECK(vf_text_session_snapshot_begin(&snap_dst, 256, snap.anchor.data(), snap.anchor.size(),
                                             0, nullptr, nullptr, nullptr, &importer,
                                             snap_err, sizeof(snap_err)) == 0,
              "snapshot begin failed: %s", snap_err);
        for (size_t i = 0; i < snap.blocks.size(); ++i) {
            CHECK(vf_text_session_snapshot_block(importer, i, snap.blocks[i].data(), snap.blocks[i].size(),
                                                 snap_err, sizeof(snap_err)) == 0,
                  "snapshot block failed: %s", snap_err);
        }
        CHECK(vf_text_session_snapshot_finish(importer, nullptr, snap_err, sizeof(snap_err)) == 0,
              "snapshot finish failed: %s", snap_err);
        CHECK(snap_dst.flash_dflash2->valid &&
              snap_dst.flash_dflash2->state.committed_length() == 256 &&
              snap_dst.flash_dflash2->state.valid_count == 0,
              "snapshot import must align DFlash2State next_pos to length");
        const auto p256 = positions(256, 1);
        uint32_t next256 = 0;
        vf::forward(snap_dst, {&t_seed, 1}, p256.data(), {}, {}, vf::vocabulary, &next256, true);
        CHECK(snap_dst.flash_dflash2->state.committed_length() == 257 &&
              vf::propose_flash_dflash2(snap_dst, next256, 257),
              "decode and propose after snapshot import failed");
    }

    // 7. Invalidate / reset checks.
    subj.leave_mtp();
    CHECK(!subj.flash_dflash2->valid && subj.flash_dflash2->pending_draft.empty(),
          "leave_mtp must invalidate flash_dflash2");
    subj.reset();
    CHECK(subj.flash_dflash2->valid && subj.flash_dflash2->state.committed_length() == 0 &&
          subj.flash_dflash2->stats.committed == 0,
          "session.reset() must reset flash_dflash2 cleanly");

    mx::synchronize();
    mx::clear_cache();
    std::cout << "[PASS] test_qwen4_e2e_verify_and_bit_exact_parity\n";
}

std::pair<dev_t, ino_t> stat_inode(const std::filesystem::path& p) {
    struct stat st {};
    CHECK(::stat(p.c_str(), &st) == 0, "stat failed for %s", p.c_str());
    return {st.st_dev, st.st_ino};
}

size_t count_open_fds_for_inode(dev_t dev, ino_t ino) {
#ifdef __APPLE__
    constexpr const char* kFdDir = "/dev/fd";
#else
    constexpr const char* kFdDir = "/proc/self/fd";
#endif
    DIR* raw_dir = ::opendir(kFdDir);
    CHECK(raw_dir != nullptr, "opendir failed for %s", kFdDir);
    std::unique_ptr<DIR, decltype(&::closedir)> dir(raw_dir, &::closedir);
    const int self_fd = ::dirfd(dir.get());
    size_t count = 0;
    while (struct dirent* ent = ::readdir(dir.get())) {
        if (ent->d_name[0] == '.') {
            continue;
        }
        char* end = nullptr;
        const long parsed = std::strtol(ent->d_name, &end, 10);
        if (!end || *end != '\0' || parsed < 0) {
            continue;
        }
        const int fd = static_cast<int>(parsed);
        if (fd == self_fd) {
            continue;
        }
        struct stat st {};
        if (::fstat(fd, &st) == 0 && st.st_dev == dev && st.st_ino == ino) {
            ++count;
        }
    }
    return count;
}

void check_linear_proj_bit_exact(const vf::dflash2::LinearProj& a, const vf::dflash2::LinearProj& b,
                                 const char* label) {
    CHECK(a.bits == b.bits && a.group_size == b.group_size &&
              a.in_dim == b.in_dim && a.out_dim == b.out_dim,
          "DFlash2 LinearProj metadata mismatch for %s", label);
    CHECK(mismatches(a.weight, b.weight) == 0, "DFlash2 weight 0-ULP mismatch for %s", label);
    if (a.bits != 16) {
        CHECK(mismatches(a.scales, b.scales) == 0, "DFlash2 scales 0-ULP mismatch for %s", label);
        CHECK(mismatches(a.biases, b.biases) == 0, "DFlash2 biases 0-ULP mismatch for %s", label);
    }
}

void check_dflash2_weights_bit_exact(const vf::dflash2::DFlash2Weights& a,
                                     const vf::dflash2::DFlash2Weights& b) {
    check_linear_proj_bit_exact(a.fc, b.fc, "fc");
    CHECK(mismatches(a.hidden_norm, b.hidden_norm) == 0, "hidden_norm 0-ULP mismatch");
    CHECK(mismatches(a.norm, b.norm) == 0, "norm 0-ULP mismatch");
    CHECK(mismatches(a.selector_hidden_proj, b.selector_hidden_proj) == 0,
          "selector_hidden_proj 0-ULP mismatch");
    CHECK(mismatches(a.predecessor_codebook, b.predecessor_codebook) == 0,
          "predecessor_codebook 0-ULP mismatch");
    CHECK(mismatches(a.successor_codebook, b.successor_codebook) == 0,
          "successor_codebook 0-ULP mismatch");
    CHECK(a.layers.size() == b.layers.size(), "DFlash2 layer count mismatch");
    for (size_t i = 0; i < a.layers.size(); ++i) {
        const auto& la = a.layers[i];
        const auto& lb = b.layers[i];
        CHECK(mismatches(la.input_layernorm, lb.input_layernorm) == 0, "layer %zu input_layernorm mismatch", i);
        CHECK(mismatches(la.attn_conv_base, lb.attn_conv_base) == 0, "layer %zu attn_conv_base mismatch", i);
        CHECK(mismatches(la.attn_conv_kproj, lb.attn_conv_kproj) == 0, "layer %zu attn_conv_kproj mismatch", i);
        check_linear_proj_bit_exact(la.q_proj, lb.q_proj, "q_proj");
        check_linear_proj_bit_exact(la.k_proj, lb.k_proj, "k_proj");
        check_linear_proj_bit_exact(la.v_proj, lb.v_proj, "v_proj");
        check_linear_proj_bit_exact(la.o_proj, lb.o_proj, "o_proj");
        CHECK(mismatches(la.q_norm, lb.q_norm) == 0, "layer %zu q_norm mismatch", i);
        CHECK(mismatches(la.k_norm, lb.k_norm) == 0, "layer %zu k_norm mismatch", i);
        CHECK(mismatches(la.post_attention_layernorm, lb.post_attention_layernorm) == 0,
              "layer %zu post_attention_layernorm mismatch", i);
        CHECK(mismatches(la.mlp_conv_base, lb.mlp_conv_base) == 0, "layer %zu mlp_conv_base mismatch", i);
        CHECK(mismatches(la.mlp_conv_kproj, lb.mlp_conv_kproj) == 0, "layer %zu mlp_conv_kproj mismatch", i);
        check_linear_proj_bit_exact(la.gate_proj, lb.gate_proj, "gate_proj");
        check_linear_proj_bit_exact(la.up_proj, lb.up_proj, "up_proj");
        check_linear_proj_bit_exact(la.down_proj, lb.down_proj, "down_proj");
    }
}

void test_dflash2_nocache_load_and_guards(void* model_handle) {
    auto& shared_model = *static_cast<vf::Model*>(model_handle);
    const auto cfg = make_synthetic_dflash2_config(
        qwen4_geo.hidden, 2, 8, 2048, vf::vocabulary, {0, 1, 2});
    const auto tensors = make_synthetic_dflash2_tensors(cfg, 9600);

    std::string dir_tmpl = (std::filesystem::temp_directory_path() / "vf-dflash2-nocache-XXXXXX").string();
    std::vector<char> dir_buf(dir_tmpl.begin(), dir_tmpl.end());
    dir_buf.push_back('\0');
    CHECK(mkdtemp(dir_buf.data()) != nullptr, "mkdtemp failed");
    const std::filesystem::path work_dir(dir_buf.data());
    const auto [work_dev, work_ino] = stat_inode(work_dir);
    struct DirCleanup {
        std::filesystem::path dir;
        ~DirCleanup() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } cleanup{work_dir};

    auto call_load = [&](const char* path, vf::dflash2::DraftQuant quant, uint64_t* out_bytes,
                         char* err, size_t err_cap) {
        return vf_text_model_load_dflash2(
            model_handle, path,
            cfg.num_hidden_layers, cfg.block_size, cfg.hidden_size, cfg.intermediate_size,
            cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
            cfg.sliding_window, cfg.conv_kernel_size, cfg.conv_group_size,
            cfg.selector_rank, cfg.selector_top_k, cfg.vocab_size, cfg.valid_vocab_size,
            cfg.mask_token_id, cfg.max_position_embeddings, cfg.rope_theta, cfg.rms_norm_eps,
            cfg.final_logit_softcapping, cfg.is_causal,
            cfg.target_layer_ids.data(), cfg.target_layer_ids.size(),
            static_cast<uint8_t>(cfg.tap_adapter), static_cast<uint8_t>(quant),
            out_bytes, err, err_cap);
    };

    char err[512]{};

    // Fail-closed checks: nullptr, empty string, directory, missing file.
    uint64_t ignored_bytes = 0;
    CHECK(call_load(nullptr, DraftQuant::Q4, &ignored_bytes, err, sizeof(err)) != 0,
          "nullptr safetensors path must fail");
    CHECK(call_load("", DraftQuant::Q4, &ignored_bytes, err, sizeof(err)) != 0,
          "empty safetensors path must fail");
    const std::string dir_str = work_dir.string();
    CHECK(call_load(dir_str.c_str(), DraftQuant::Q4, &ignored_bytes, err, sizeof(err)) != 0 &&
              std::string(err).find("not a regular file") != std::string::npos,
          "directory path must fail with 'not a regular file', got: %s", err);
    CHECK(count_open_fds_for_inode(work_dev, work_ino) == 0,
          "FD leak after directory rejection in dflash2");
    const std::string missing_str = (work_dir / "missing.safetensors").string();
    CHECK(call_load(missing_str.c_str(), DraftQuant::Q4, &ignored_bytes, err, sizeof(err)) != 0 &&
              std::string(err).find(std::strerror(ENOENT)) != std::string::npos,
          "missing file must fail with strerror(ENOENT), got: %s", err);

    // Direct tensor-by-tensor 0-ULP comparison between load_safetensors_nocache and mx::load_safetensors.
    {
        const auto raw_path = work_dir / "dflash2_raw_parity.safetensors";
        mx::save_safetensors(raw_path.string(), tensors);
        const auto [raw_dev, raw_ino] = stat_inode(raw_path);
        auto [stock_tensors, stock_meta] = mx::load_safetensors(raw_path.string());
        (void)stock_meta;
        {
            auto [nocache_tensors, nocache_meta] =
                vf::load_safetensors_nocache(raw_path, "DFlash2 raw parity");
            (void)nocache_meta;
            CHECK(nocache_tensors.size() == stock_tensors.size(),
                  "raw nocache tensor count mismatch");
            for (const auto& [name, stock_arr] : stock_tensors) {
                auto it = nocache_tensors.find(name);
                CHECK(it != nocache_tensors.end(), "missing tensor %s in nocache load", name.c_str());
                CHECK(mismatches(it->second, stock_arr) == 0,
                      "raw nocache tensor 0-ULP mismatch for %s", name.c_str());
            }
        }
        CHECK(count_open_fds_for_inode(raw_dev, raw_ino) == 0,
              "FD leak after raw dflash2 load_safetensors_nocache");
        std::filesystem::remove(raw_path);
    }

    // 0-ULP weight + draft parity across Bf16, Q4, Q8 for both direct file and symlink + unlink-after-load proof.
    const int prompt_len = 6;
    const auto prompt = make_prompt(prompt_len, 7801);
    const auto pos = positions(0, prompt_len);
    const std::array<DraftQuant, 3> quants{DraftQuant::Bf16, DraftQuant::Q4, DraftQuant::Q8};
    for (size_t qi = 0; qi < quants.size(); ++qi) {
        const auto quant = quants[qi];
        auto ref_tensors = tensors;
        auto ref_model = std::make_shared<const DFlash2Model>(
            DFlash2Model::load(cfg, std::move(ref_tensors), quant));
        vf::Session ref_sess(shared_model, 128);
        ref_sess.attach_flash_dflash2(ref_model);
        uint32_t ref_seed = 0;
        vf::forward(ref_sess, prompt, pos.data(), {}, {}, vf::vocabulary, &ref_seed, false);
        CHECK(vf::propose_flash_dflash2(ref_sess, ref_seed, prompt_len), "ref propose failed");

        for (int mode = 0; mode < 2; ++mode) {
            const auto file_path = work_dir / ("dflash2_q" + std::to_string(qi) + "_" + std::to_string(mode) + ".safetensors");
            const auto link_path = work_dir / ("dflash2_q" + std::to_string(qi) + "_" + std::to_string(mode) + "_link.safetensors");
            mx::save_safetensors(file_path.string(), tensors);
            const auto [file_dev, file_ino] = stat_inode(file_path);
            std::filesystem::path load_path = file_path;
            if (mode == 1) {
                std::filesystem::create_symlink(file_path.filename(), link_path);
                load_path = link_path;
            }
            uint64_t resident_bytes = 0;
            CHECK(call_load(load_path.c_str(), quant, &resident_bytes, err, sizeof(err)) == 0,
                  "vf_text_model_load_dflash2 failed (q=%zu mode=%d): %s", qi, mode, err);
            CHECK(resident_bytes == static_cast<uint64_t>(ref_model->weights.resident_bytes()),
                  "dflash2 resident_bytes mismatch");
            CHECK(count_open_fds_for_inode(file_dev, file_ino) == 0,
                  "FD leak after vf_text_model_load_dflash2");

            // Unlink temp files immediately after load before any tensor eval or forward pass.
            std::error_code ec;
            if (mode == 1) {
                std::filesystem::remove(link_path, ec);
            }
            CHECK(std::filesystem::remove(file_path), "failed to unlink dflash2 temp safetensors");

            check_dflash2_weights_bit_exact(shared_model.dflash2_model->weights, ref_model->weights);

            vf::Session subj_sess(shared_model, 128);
            subj_sess.attach_flash_dflash2(shared_model.dflash2_model);
            uint32_t subj_seed = 0;
            vf::forward(subj_sess, prompt, pos.data(), {}, {}, vf::vocabulary, &subj_seed, false);
            CHECK(subj_seed == ref_seed, "prefill seed mismatch after unlink");
            CHECK(vf::propose_flash_dflash2(subj_sess, subj_seed, prompt_len),
                  "draft propose after unlink failed");
            CHECK(subj_sess.flash_dflash2->pending_draft == ref_sess.flash_dflash2->pending_draft,
                  "0-ULP draft parity mismatch (q=%zu mode=%d)", qi, mode);
            shared_model.dflash2_model.reset();
            mx::synchronize();
            mx::clear_cache();
        }
    }
    std::cout << "[PASS] test_dflash2_nocache_load_and_guards\n";
}

void test_dflash2_c_ffi_smoke(void* model_handle) {
    auto& shared_model = *static_cast<vf::Model*>(model_handle);
    const auto cfg = make_synthetic_dflash2_config(
        qwen4_geo.hidden, 2, 8, 2048, vf::vocabulary, {0, 1, 2});
    const auto tensors = make_synthetic_dflash2_tensors(cfg, 9500);
    std::string temp_template =
        (std::filesystem::temp_directory_path() / "vf-flash-dflash2-ffi-XXXXXX.safetensors").string();
    // Create unique file via mkstemps semantics without holding the fd open while saving.
    std::vector<char> path_buf(temp_template.begin(), temp_template.end());
    path_buf.push_back('\0');
    const int fd = mkstemps(path_buf.data(), 12);
    CHECK(fd >= 0, "mkstemps failed");
    close(fd);
    const std::string safetensors_path(path_buf.data());
    struct UnlinkGuard {
        std::string path;
        ~UnlinkGuard() { std::remove(path.c_str()); }
    } cleanup{safetensors_path};

    mx::save_safetensors(safetensors_path, tensors);

    char err[512]{};
    // Unsupported model family rejection (GLM).
    {
        vf::Model bad_glm(false, false);
        bad_glm.glm.emplace();
        uint64_t ignored_bytes = 0;
        const int rc = vf_text_model_load_dflash2(
            &bad_glm, safetensors_path.c_str(),
            cfg.num_hidden_layers, cfg.block_size, cfg.hidden_size, cfg.intermediate_size,
            cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
            cfg.sliding_window, cfg.conv_kernel_size, cfg.conv_group_size,
            cfg.selector_rank, cfg.selector_top_k, cfg.vocab_size, cfg.valid_vocab_size,
            cfg.mask_token_id, cfg.max_position_embeddings, cfg.rope_theta, cfg.rms_norm_eps,
            cfg.final_logit_softcapping, cfg.is_causal,
            cfg.target_layer_ids.data(), cfg.target_layer_ids.size(),
            static_cast<uint8_t>(vf::dflash2::TapAdapter::NextLayerHcAttnMixed),
            static_cast<uint8_t>(vf::dflash2::DraftQuant::Q4),
            &ignored_bytes, err, sizeof(err));
        CHECK(rc != 0, "unsupported GLM family must fail vf_text_model_load_dflash2");
    }

    // Wrong adapter for Qwen4/Flash-Next must fail.
    {
        uint64_t ignored_bytes = 0;
        const int rc = vf_text_model_load_dflash2(
            model_handle, safetensors_path.c_str(),
            cfg.num_hidden_layers, cfg.block_size, cfg.hidden_size, cfg.intermediate_size,
            cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
            cfg.sliding_window, cfg.conv_kernel_size, cfg.conv_group_size,
            cfg.selector_rank, cfg.selector_top_k, cfg.vocab_size, cfg.valid_vocab_size,
            cfg.mask_token_id, cfg.max_position_embeddings, cfg.rope_theta, cfg.rms_norm_eps,
            cfg.final_logit_softcapping, cfg.is_causal,
            cfg.target_layer_ids.data(), cfg.target_layer_ids.size(),
            static_cast<uint8_t>(vf::dflash2::TapAdapter::SingleStreamPostLayer),
            static_cast<uint8_t>(vf::dflash2::DraftQuant::Q4),
            &ignored_bytes, err, sizeof(err));
        CHECK(rc != 0, "mismatched tap adapter must fail vf_text_model_load_dflash2");
    }

    const uint64_t base_weight_bytes = vf_text_model_weight_bytes(model_handle);
    uint64_t resident_bytes = 0;
    CHECK(vf_text_model_load_dflash2(
              model_handle, safetensors_path.c_str(),
              cfg.num_hidden_layers, cfg.block_size, cfg.hidden_size, cfg.intermediate_size,
              cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
              cfg.sliding_window, cfg.conv_kernel_size, cfg.conv_group_size,
              cfg.selector_rank, cfg.selector_top_k, cfg.vocab_size, cfg.valid_vocab_size,
              cfg.mask_token_id, cfg.max_position_embeddings, cfg.rope_theta, cfg.rms_norm_eps,
              cfg.final_logit_softcapping, cfg.is_causal,
              cfg.target_layer_ids.data(), cfg.target_layer_ids.size(),
              static_cast<uint8_t>(cfg.tap_adapter),
              static_cast<uint8_t>(vf::dflash2::DraftQuant::Q4),
              &resident_bytes, err, sizeof(err)) == 0,
          "vf_text_model_load_dflash2 failed: %s", err);
    CHECK(resident_bytes > 0 && shared_model.dflash2_model != nullptr &&
          vf_text_model_weight_bytes(model_handle) == base_weight_bytes + resident_bytes,
          "dflash2_model must be attached with resident_bytes included in vf_text_model_weight_bytes");
    {
        uint64_t dup_bytes = 0;
        const int rc = vf_text_model_load_dflash2(
            model_handle, safetensors_path.c_str(),
            cfg.num_hidden_layers, cfg.block_size, cfg.hidden_size, cfg.intermediate_size,
            cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
            cfg.sliding_window, cfg.conv_kernel_size, cfg.conv_group_size,
            cfg.selector_rank, cfg.selector_top_k, cfg.vocab_size, cfg.valid_vocab_size,
            cfg.mask_token_id, cfg.max_position_embeddings, cfg.rope_theta, cfg.rms_norm_eps,
            cfg.final_logit_softcapping, cfg.is_causal,
            cfg.target_layer_ids.data(), cfg.target_layer_ids.size(),
            static_cast<uint8_t>(cfg.tap_adapter),
            static_cast<uint8_t>(vf::dflash2::DraftQuant::Q4),
            &dup_bytes, err, sizeof(err));
        CHECK(rc != 0, "duplicate vf_text_model_load_dflash2 call must fail");
    }

    void* sess_handle = nullptr;
    CHECK(vf_text_session_new_bounded(model_handle, 256, &sess_handle, err, sizeof(err)) == 0,
          "vf_text_session_new_bounded failed: %s", err);
    CHECK(vf_text_session_dflash2_enable(sess_handle, err, sizeof(err)) == 0,
          "vf_text_session_dflash2_enable failed: %s", err);
    CHECK(vf_text_session_dflash2_active(sess_handle), "session dflash2 must be active");

    const int prompt_len = 8;
    const auto prompt = make_prompt(prompt_len, 7777);
    const auto pos = positions(0, prompt_len);
    CHECK(vf_text_session_dflash2_set_expected_prompt_tokens(
              sess_handle, static_cast<size_t>(prompt_len), err, sizeof(err)) == 0,
          "vf_text_session_dflash2_set_expected_prompt_tokens failed: %s", err);

    uint32_t seed_tok = 0;
    auto& sess = *static_cast<vf::Session*>(sess_handle);
    vf::forward(sess, prompt, pos.data(), {}, {}, vf::vocabulary, &seed_tok, false);

    // Baseline session without DFlash2 to cross-check greedy output parity.
    vf::Session ref_sess(shared_model, 256);
    uint32_t ref_seed = 0;
    vf::forward(ref_sess, prompt, pos.data(), {}, {}, vf::vocabulary, &ref_seed, false);
    CHECK(seed_tok == ref_seed, "prefill seed mismatch against baseline");

    const vf::sampling::Params greedy{42, prompt_len + 1, 0.0f, vf::sampling::top_p_one, 0, 0};
    bool armed = false;
    CHECK(vf_text_session_dflash2_propose(sess_handle, seed_tok, prompt_len, &greedy, &armed, err, sizeof(err)) == 0,
          "vf_text_session_dflash2_propose failed: %s", err);
    CHECK(armed && vf_text_session_dflash2_has_draft(sess_handle, prompt_len),
          "propose must arm draft at prompt_len");

    uint32_t out_toks[8]{};
    size_t out_count = 0;
    bool next_armed = false;
    CHECK(vf_text_session_dflash2_verify_step(
              sess_handle, seed_tok, prompt_len, 16, vf::precision::exact,
              &greedy, out_toks, 8, &out_count, &next_armed, nullptr, err, sizeof(err)) == 0,
          "vf_text_session_dflash2_verify_step failed: %s", err);
    CHECK(out_count >= 1 && out_count <= 8, "verify_step must commit 1..8 tokens");

    uint32_t ref_cur = ref_seed;
    for (size_t k = 0; k < out_count; ++k) {
        const auto p1 = positions(prompt_len + static_cast<int>(k), 1);
        uint32_t ref_next = 0;
        vf::forward(ref_sess, {&ref_cur, 1}, p1.data(), {}, {}, vf::vocabulary, &ref_next, true);
        CHECK(out_toks[k] == ref_next, "C FFI verify_step output diverged from baseline at step %zu", k);
        ref_cur = ref_next;
    }

    uint64_t stats[5]{};
    vf_text_session_dflash2_stats(sess_handle, stats);
    CHECK(stats[0] == 1 && stats[1] == 7 && stats[3] == out_count,
          "unexpected dflash2 stats after C FFI verify_step");

    vf_text_session_free(sess_handle);
    {
        vf::Session subject(shared_model, 256);
        vf::Session reference(shared_model, 256);
        CHECK(vf_text_session_dflash2_enable(&subject, err, sizeof(err)) == 0, "%s", err);
        vf::sampling::Params sample{71, prompt_len, 0.85f, 891290, 48, 0, 0.0f, 0};
        auto plain = [&](vf::Session& state, std::span<const uint32_t> tokens,
                         const int32_t* model_pos, bool decode) {
            uint32_t token = 0;
            vf_text_sampled_readout(&sample, nullptr, 0, nullptr, 0);
            const int rc = decode
                ? vf_text_decode_p(&state, tokens.data(), model_pos, tokens.size(), nullptr, 0, nullptr,
                                   vf::vocabulary, &token, vf::precision::exact, nullptr, err, sizeof(err))
                : vf_text_forward_p(&state, tokens.data(), model_pos, tokens.size(), nullptr, 0, nullptr,
                                    vf::vocabulary, &token, vf::precision::exact, 0, nullptr, err, sizeof(err));
            vf_text_sampled_readout(nullptr, nullptr, 0, nullptr, 0);
            CHECK(rc == 0, "sampled reference: %s", err);
            return token;
        };
        uint32_t anchor = plain(subject, prompt, pos.data(), false);
        uint32_t ref_anchor = plain(reference, prompt, pos.data(), false);
        CHECK(anchor == ref_anchor, "sampled prefill parity");
        int model_pos = prompt_len;
        ++sample.abs_pos;

        const auto step = [&](uint32_t budget, bool expect_armed, bool stop) {
            CHECK(vf_text_session_dflash2_has_draft(&subject, model_pos) == expect_armed,
                  "expected draft state at position %d", model_pos);
            bool stopped = false;
            CHECK(vf_text_session_dflash2_verify_step(
                      &subject, anchor, model_pos, budget, vf::precision::exact, &sample,
                      out_toks, 8, &out_count, &next_armed, &stopped, err, sizeof(err)) == 0,
                  "sampled Flash verify: %s", err);
            CHECK(out_count >= 1 && out_count <= budget && (expect_armed || out_count == 1),
                  "sampled Flash commit count");
            CHECK(stopped == stop && (!stop || (out_count == 1 && !next_armed)), "sampled Flash stop");
            for (size_t i = 0; i < out_count; ++i) {
                const auto row = positions(model_pos, 1);
                ref_anchor = plain(reference, {&ref_anchor, 1}, row.data(), true);
                CHECK(out_toks[i] == ref_anchor, "sampled Flash token at position %d", model_pos);
                ++model_pos;
                ++sample.abs_pos;
            }
            anchor = out_toks[out_count - 1];
            check_trunk_state(subject, reference);
        };

        auto masked = sample;
        masked.flags = vf::sampling::flag_mask;
        CHECK(vf_text_session_dflash2_propose(&subject, anchor, model_pos, &masked, &armed, err, sizeof(err)) != 0,
              "masked Flash proposal must fail");
        CHECK(vf_text_session_dflash2_propose(&subject, anchor, model_pos, &sample, &armed, err, sizeof(err)) == 0
              && armed, "sampled Flash proposal: %s", err);
        step(8, true, false);

        subject.flash_dflash2->pending_draft.clear();
        step(8, false, false);
        CHECK(next_armed, "sampled Flash unarmed step must propose the next block");

        {
            const auto save = reference.capture_trunk();
            const auto first = positions(model_pos, 1);
            const auto second = positions(model_pos + 1, 1);
            const uint32_t accepted = plain(reference, {&ref_anchor, 1}, first.data(), true);
            ++sample.abs_pos;
            const uint32_t rejected = plain(reference, {&accepted, 1}, second.data(), true);
            --sample.abs_pos;
            reference.restore_trunk(save);
            subject.flash_dflash2->pending_draft[0] = accepted;
            subject.flash_dflash2->pending_draft[1] = (rejected + 1) % vf::vocabulary;
            step(8, true, false);
            CHECK(out_count == 2 && next_armed, "sampled Flash acceptance and rejection tail");
        }

        const auto save = reference.capture_trunk();
        const auto row = positions(model_pos, 1);
        const uint32_t terminal = plain(reference, {&ref_anchor, 1}, row.data(), true);
        reference.restore_trunk(save);
        subject.flash_dflash2->pending_draft[0] = terminal;
        vf_text_session_set_stops(&subject, &terminal, 1);
        step(8, true, true);
    }
    vf_text_model_clear_weights(model_handle);
    CHECK(shared_model.dflash2_model == nullptr && shared_model.dflash2_qwen27_layers.empty() &&
          vf_text_model_weight_bytes(model_handle) == 0,
          "vf_text_model_clear_weights must release attached dflash2 state");
    mx::synchronize();
    mx::clear_cache();
    std::cout << "[PASS] test_dflash2_c_ffi_smoke\n";
}

void test_qwen4_dflash2_history_copy(vf::Model& model, const std::shared_ptr<DFlash2Model>& dflash_model) {
    struct CopyEnvGuard {
        std::optional<std::string> previous;
        CopyEnvGuard() {
            if (const char* value = std::getenv("VESPERFORGE_COPY_DRAFT")) {
                previous = value;
            }
        }
        ~CopyEnvGuard() {
            if (previous) {
                setenv("VESPERFORGE_COPY_DRAFT", previous->c_str(), 1);
            } else {
                unsetenv("VESPERFORGE_COPY_DRAFT");
            }
        }
    } env_guard;

    auto run_prefill = [](vf::Session& s, std::span<const uint32_t> prompt) {
        const auto pos = positions(0, static_cast<int>(prompt.size()));
        uint32_t seed = 0;
        vf::forward(s, prompt, pos.data(), {}, {}, vf::vocabulary, &seed, false);
        return seed;
    };

    auto run_plain = [](vf::Session& s, uint32_t tok, int pos_idx) {
        const auto pos = positions(pos_idx, 1);
        uint32_t next = 0;
        vf::forward(s, {&tok, 1}, pos.data(), {}, {}, vf::vocabulary, &next, true);
        return next;
    };

    // 1. Short context without a repeated span falls back to DFlash2 with zero copy steps.
    {
        setenv("VESPERFORGE_COPY_DRAFT", "1", 1);
        const std::vector<uint32_t> short_prompt{11, 22, 33, 44, 55, 66, 77, 88};
        vf::Session subj(model, 128);
        vf::Session ref(model, 128);
        subj.attach_flash_dflash2(dflash_model);
        const uint32_t s_seed = run_prefill(subj, short_prompt);
        const uint32_t r_seed = run_prefill(ref, short_prompt);
        CHECK(s_seed == r_seed, "short prompt seed mismatch");
        CHECK(vf::propose_flash_dflash2(subj, s_seed, static_cast<int32_t>(short_prompt.size())),
              "short prompt DFlash2 proposal failed");
        CHECK(!subj.flash_dflash2->pending_from_copy && subj.flash_dflash2->stats.propose_calls == 1,
              "short prompt should use DFlash2 instead of copy");
        std::vector<uint32_t> committed;
        vf::verify_flash_dflash2_step(subj, s_seed, static_cast<int32_t>(short_prompt.size()), 8, committed);
        CHECK(!committed.empty(), "short prompt verify emitted no tokens");
        uint64_t copy_stats[4]{};
        vf_history_copy_stats(&subj, copy_stats);
        CHECK(copy_stats[0] == 0 && subj.flash_dflash2->stats.verify_steps == 1,
              "short prompt should record zero copy steps");
        uint32_t cur = r_seed;
        for (size_t i = 0; i < committed.size(); ++i) {
            cur = run_plain(ref, cur, static_cast<int>(short_prompt.size() + i));
            CHECK(cur == committed[i], "short prompt token mismatch at %zu", i);
        }
        check_trunk_state(subj, ref);
    }

    // 2. Natural repeated prompt hits HistoryCopyDraft, skips DFlash2 proposal, matches
    //    VESPERFORGE_COPY_DRAFT=0 and plain decode at 0 ULP, and clears history on Session::reset.
    {
        const std::array<int32_t, 7> cont{301, 302, 303, 304, 305, 306, 307};
        const std::vector<uint32_t> prompt = repeated_history(cont);
        const int prompt_len = static_cast<int>(prompt.size());

        vf::Session plain(model, 256);
        std::vector<uint32_t> oracle;
        oracle.push_back(run_prefill(plain, prompt));
        for (int i = 0; i < 14; ++i) {
            oracle.push_back(run_plain(plain, oracle.back(), prompt_len + i));
        }

        setenv("VESPERFORGE_COPY_DRAFT", "0", 1);
        vf::Session copy_off(model, 256);
        copy_off.attach_flash_dflash2(dflash_model);
        CHECK(!copy_off.history_copy.has_value(), "VESPERFORGE_COPY_DRAFT=0 must disable history_copy");
        const uint32_t off_seed = run_prefill(copy_off, prompt);
        CHECK(off_seed == oracle[0], "copy_off seed mismatch");
        CHECK(vf::propose_flash_dflash2(copy_off, off_seed, prompt_len), "copy_off propose failed");
        CHECK(copy_off.flash_dflash2->stats.propose_calls == 1, "copy_off must run DFlash2 proposal");
        int off_pos = prompt_len;
        uint32_t off_tok = off_seed;
        std::vector<uint32_t> off_out;
        while (off_pos < prompt_len + 14) {
            std::vector<uint32_t> step;
            vf::verify_flash_dflash2_step(copy_off, off_tok, off_pos, prompt_len + 14 - off_pos, step);
            CHECK(!step.empty(), "copy_off emitted empty step");
            for (uint32_t tok : step) {
                off_out.push_back(tok);
                ++off_pos;
            }
            off_tok = step.back();
        }
        uint64_t off_copy_stats[4]{};
        vf_history_copy_stats(&copy_off, off_copy_stats);
        CHECK(off_copy_stats[0] == 0, "copy_off must report zero copy steps");

        setenv("VESPERFORGE_COPY_DRAFT", "1", 1);
        vf::Session copy_on(model, 256);
        copy_on.attach_flash_dflash2(dflash_model);
        CHECK(copy_on.history_copy.has_value(), "VESPERFORGE_COPY_DRAFT=1 must enable history_copy");
        const uint32_t on_seed = run_prefill(copy_on, prompt);
        CHECK(on_seed == oracle[0], "copy_on seed mismatch");
        CHECK(vf::propose_flash_dflash2(copy_on, on_seed, prompt_len), "copy_on propose failed");
        int on_pos = prompt_len;
        uint32_t on_tok = on_seed;
        std::vector<uint32_t> on_out;
        while (on_pos < prompt_len + 14) {
            std::vector<uint32_t> step;
            vf::verify_flash_dflash2_step(copy_on, on_tok, on_pos, prompt_len + 14 - on_pos, step);
            CHECK(!step.empty(), "copy_on emitted empty step");
            for (uint32_t tok : step) {
                on_out.push_back(tok);
                ++on_pos;
            }
            on_tok = step.back();
        }
        CHECK(on_out.size() == 14 && off_out.size() == 14, "expected 14 generated tokens");
        for (size_t i = 0; i < 14; ++i) {
            CHECK(off_out[i] == oracle[i + 1] && on_out[i] == oracle[i + 1],
                  "copy_on vs copy_off vs plain mismatch at %zu", i);
        }
        check_trunk_state(copy_on, plain);
        CHECK(copy_on.flash_dflash2->state.committed_length() == copy_off.flash_dflash2->state.committed_length() &&
              copy_on.flash_dflash2->state.valid_count == copy_off.flash_dflash2->state.valid_count &&
              copy_on.flash_dflash2->state.write_cursor == copy_off.flash_dflash2->state.write_cursor &&
              copy_on.flash_dflash2->state.recent_positions(copy_on.flash_dflash2->state.valid_count) ==
                  copy_off.flash_dflash2->state.recent_positions(copy_off.flash_dflash2->state.valid_count),
              "copy_on vs copy_off DFlash2State cursors or positions differ");

        // Reset must clear pending drafts, history_copy state and stats without leaking prior tokens.
        copy_on.reset();
        uint64_t reset_stats[4]{};
        vf_history_copy_stats(&copy_on, reset_stats);
        CHECK(reset_stats[0] == 0 && reset_stats[1] == 0 && reset_stats[2] == 0 && reset_stats[3] == 0,
              "Session::reset must clear history_copy stats");
        CHECK(copy_on.flash_dflash2->pending_draft.empty() &&
              !copy_on.flash_dflash2->pending_from_copy &&
              copy_on.flash_dflash2->pending_position == -1,
              "Session::reset must clear pending draft state");

        // Natural prefill hit via forward: feed repeated_history(cont) then query known anchor 301.
        vf::Session nat_plain(model, 256);
        setenv("VESPERFORGE_COPY_DRAFT", "0", 1);
        vf::Session nat_off(model, 256);
        nat_off.attach_flash_dflash2(dflash_model);
        setenv("VESPERFORGE_COPY_DRAFT", "1", 1);
        vf::Session nat_on(model, 256);
        nat_on.attach_flash_dflash2(dflash_model);
        CHECK(run_prefill(nat_plain, prompt) == oracle[0] &&
              run_prefill(nat_off, prompt) == oracle[0] &&
              run_prefill(nat_on, prompt) == oracle[0],
              "natural hit prefill seed mismatch");
        constexpr uint32_t known_anchor = 301u;
        const std::vector<uint32_t> expected_copy{
            302u, 303u, 304u, 305u, 306u, 307u, 2000u,
            1000u, 1001u, 1002u, 1003u, 1004u, 1005u, 1006u, 1007u};
        CHECK(vf::propose_flash_dflash2(nat_on, known_anchor, prompt_len),
              "natural prefill copy propose failed");
        CHECK(nat_on.flash_dflash2->pending_from_copy &&
              nat_on.flash_dflash2->pending_draft == expected_copy &&
              nat_on.flash_dflash2->stats.propose_calls == 0,
              "natural prefill must hit HistoryCopyDraft with expected continuation and skip DFlash2");
        CHECK(vf::propose_flash_dflash2(nat_off, known_anchor, prompt_len) &&
              !nat_off.flash_dflash2->pending_from_copy &&
              nat_off.flash_dflash2->stats.propose_calls == 1,
              "natural prefill with VESPERFORGE_COPY_DRAFT=0 must run DFlash2");
        std::vector<uint32_t> nat_on_step;
        vf::verify_flash_dflash2_step(nat_on, known_anchor, prompt_len, 8, nat_on_step);
        CHECK(!nat_on_step.empty(), "natural copy verify emitted no tokens");
        uint64_t nat_stats[4]{};
        vf_history_copy_stats(&nat_on, nat_stats);
        CHECK(nat_stats[0] == 1 && nat_stats[1] == 7,
              "natural copy verify must record one 7-draft copy step");
        std::vector<uint32_t> nat_off_out;
        int nat_off_pos = prompt_len;
        uint32_t nat_off_tok = known_anchor;
        while (nat_off_out.size() < nat_on_step.size()) {
            std::vector<uint32_t> s;
            vf::verify_flash_dflash2_step(nat_off, nat_off_tok, nat_off_pos,
                                          static_cast<int>(nat_on_step.size() - nat_off_out.size()), s);
            for (uint32_t tok : s) {
                nat_off_out.push_back(tok);
                ++nat_off_pos;
            }
            nat_off_tok = s.back();
        }
        uint32_t nat_plain_tok = known_anchor;
        for (size_t i = 0; i < nat_on_step.size(); ++i) {
            nat_plain_tok = run_plain(nat_plain, nat_plain_tok, prompt_len + static_cast<int>(i));
            CHECK(nat_on_step[i] == nat_plain_tok && nat_off_out[i] == nat_plain_tok,
                  "natural copy step parity mismatch at %zu", i);
        }
        check_trunk_state(nat_on, nat_plain);

        // Reset must stop old history from matching, and re-prefilling the repeated span must hit again.
        nat_on.reset();
        CHECK(nat_on.flash_dflash2->pending_draft.empty() && !nat_on.flash_dflash2->pending_from_copy,
              "reset must clear pending copy draft");
        std::vector<uint32_t> tail_only(prompt.end() - 24, prompt.end());
        run_prefill(nat_on, tail_only);
        CHECK(vf::propose_flash_dflash2(nat_on, known_anchor, 24) &&
              !nat_on.flash_dflash2->pending_from_copy &&
              nat_on.flash_dflash2->stats.propose_calls == 1,
              "reset session must not match prior history");
        nat_on.reset();
        run_prefill(nat_on, prompt);
        CHECK(vf::propose_flash_dflash2(nat_on, known_anchor, prompt_len) &&
              nat_on.flash_dflash2->pending_from_copy &&
              nat_on.flash_dflash2->pending_draft == expected_copy &&
              nat_on.flash_dflash2->stats.propose_calls == 0,
              "re-prefilled repeated prompt must hit HistoryCopyDraft again");
    }

    // 3. Deterministic copy hit with partial acceptance (accepted < proposed), skipped DFlash2
    //    proposal, exact DFlash2 KV/tap alignment on the following DFlash2 step, and cooldown.
    {
        setenv("VESPERFORGE_COPY_DRAFT", "1", 1);
        std::vector<uint32_t> prompt(40);
        for (size_t i = 0; i < prompt.size(); ++i) {
            prompt[i] = 100u + static_cast<uint32_t>(i);
        }
        const int prompt_len = static_cast<int>(prompt.size());

        vf::Session oracle(model, 256);
        std::vector<uint32_t> gold;
        gold.push_back(run_prefill(oracle, prompt));
        for (int i = 0; i < 24; ++i) {
            gold.push_back(run_plain(oracle, gold.back(), prompt_len + i));
        }

        setenv("VESPERFORGE_COPY_DRAFT", "0", 1);
        vf::Session ctrl(model, 256);
        ctrl.attach_flash_dflash2(dflash_model);
        const uint32_t ctrl_seed = run_prefill(ctrl, prompt);
        CHECK(ctrl_seed == gold.at(0), "ctrl seed mismatch");
        const uint32_t wrong1 = (gold.at(3) + 1u) % vf::vocabulary;
        const uint32_t wrong2 = (gold.at(4) + 2u) % vf::vocabulary;
        const uint32_t wrong3 = (gold.at(5) + 3u) % vf::vocabulary;
        const uint32_t wrong4 = (gold.at(6) + 4u) % vf::vocabulary;
        ctrl.flash_dflash2->clear_pending();
        ctrl.flash_dflash2->pending_draft = {gold.at(1), gold.at(2), wrong1, wrong2, wrong3, wrong4, 999u};
        ctrl.flash_dflash2->pending_position = prompt_len;
        std::vector<uint32_t> ctrl_step;
        vf::verify_flash_dflash2_step(ctrl, ctrl_seed, prompt_len, 12, ctrl_step);
        CHECK(ctrl_step.size() == 3, "ctrl should commit 3 tokens in one verify step");

        setenv("VESPERFORGE_COPY_DRAFT", "1", 1);
        vf::Session subj(model, 256);
        subj.attach_flash_dflash2(dflash_model);
        const uint32_t subj_seed = run_prefill(subj, prompt);
        CHECK(subj_seed == gold.at(0), "subj seed mismatch");

        // Build a 40-token history ending with a repeated 12-token span where the earlier
        // occurrence is followed by [gold[0], gold[1], gold[2], wrong, wrong, wrong, wrong, sep].
        std::vector<uint32_t> span12(12);
        for (size_t i = 0; i < 12; ++i) span12[i] = 400u + static_cast<uint32_t>(i);
        std::vector<uint32_t> hist{50, 51, 52, 53, 54, 55, 56};
        hist.insert(hist.end(), span12.begin(), span12.end());
        hist.push_back(gold.at(0));
        hist.push_back(gold.at(1));
        hist.push_back(gold.at(2));
        hist.push_back(wrong1);
        hist.push_back(wrong2);
        hist.push_back(wrong3);
        hist.push_back(wrong4);
        hist.push_back(999u);
        hist.insert(hist.end(), span12.begin(), span12.end());
        CHECK(hist.size() == 39, "expected 39-token history setup");
        hist.insert(hist.begin(), 49u);
        CHECK(hist.size() == static_cast<size_t>(prompt_len), "expected prompt_len history");
        subj.history_copy->restore(hist, prompt_len);

        // First proposal must hit HistoryCopyDraft and skip DFlash2 GPU proposal.
        CHECK(vf::propose_flash_dflash2(subj, subj_seed, prompt_len), "copy hit propose failed");
        CHECK(subj.flash_dflash2->pending_from_copy, "expected pending_from_copy on hit");
        CHECK(subj.flash_dflash2->pending_draft.size() == 15, "expected 15 copied drafts");
        CHECK(subj.flash_dflash2->stats.propose_calls == 0,
              "DFlash2 proposal must be skipped on copy hit");

        // Verify step accepts 2 of 7 copied drafts (3 committed tokens) and immediately runs
        // DFlash2 proposal for the next anchor at prompt_len + 3.
        std::vector<uint32_t> committed;
        vf::verify_flash_dflash2_step(subj, subj_seed, prompt_len, 12, committed);
        CHECK(committed.size() == 3 &&
              committed[0] == gold.at(1) && committed[1] == gold.at(2) && committed[2] == gold.at(3),
              "partial copy accept emitted wrong tokens");
        uint64_t copy_stats[4]{};
        vf_history_copy_stats(&subj, copy_stats);
        CHECK(copy_stats[0] == 1 && copy_stats[1] == 11 && copy_stats[2] == 2 && copy_stats[3] == 3,
              "unexpected copy stats after partial accept");
        CHECK(subj.flash_dflash2->stats.verify_steps == 0,
              "copy step must not count as a DFlash2 verify step");
        CHECK(subj.flash_dflash2->state.committed_length() == prompt_len + 3,
              "DFlash2 state committed_length misaligned after partial copy accept");
        CHECK(subj.flash_dflash2->stats.propose_calls == 1 &&
              !subj.flash_dflash2->pending_from_copy &&
              subj.flash_dflash2->pending_position == prompt_len + 3,
              "next step must arm DFlash2 proposal at prompt_len + 3");

        // DFlash2 KV ring state must match the VESPERFORGE_COPY_DRAFT=0 control bit for bit.
        check_dflash_state_equal(subj.flash_dflash2->state, ctrl.flash_dflash2->state);

        // Next step runs the armed DFlash2 draft and matches the plain oracle at 0 ULP.
        const int next_pos = prompt_len + 3;
        vf::verify_flash_dflash2_step(subj, gold.at(3), next_pos, 9, committed);
        CHECK(!committed.empty(), "post-copy DFlash2 step emitted no tokens");
        CHECK(subj.flash_dflash2->stats.verify_steps == 1,
              "post-copy step must count as a DFlash2 verify step");
        for (size_t i = 0; i < committed.size(); ++i) {
            CHECK(committed[i] == gold.at(4 + i), "post-copy DFlash2 token mismatch at %zu", i);
        }

        // Verify budget clamping on a copy hit (remaining_budget=4 clamps R=8 to R=4).
        const int clamp_pos = next_pos + static_cast<int>(committed.size());
        const uint32_t clamp_anchor = committed.back();
        std::vector<uint32_t> clamp_hist(static_cast<size_t>(clamp_pos), 70u);
        const size_t tail_start = static_cast<size_t>(clamp_pos) - 12;
        const size_t earlier_start = tail_start - 20;
        for (size_t i = 0; i < 12; ++i) {
            clamp_hist[earlier_start + i] = 600u + static_cast<uint32_t>(i);
            clamp_hist[tail_start + i] = 600u + static_cast<uint32_t>(i);
        }
        clamp_hist[earlier_start + 12] = clamp_anchor;
        const size_t clamp_gold_idx = static_cast<size_t>(clamp_pos - prompt_len + 1);
        for (size_t i = 0; i < 7; ++i) {
            clamp_hist[earlier_start + 13 + i] = (gold.at(clamp_gold_idx) + 10u + static_cast<uint32_t>(i)) % vf::vocabulary;
        }
        subj.history_copy->restore(clamp_hist, clamp_pos);
        subj.flash_dflash2->clear_pending();
        const uint64_t copy_steps_before = subj.history_copy->stats.steps;
        vf::verify_flash_dflash2_step(subj, clamp_anchor, clamp_pos, 4, committed);
        CHECK(subj.history_copy->stats.steps == copy_steps_before + 1 &&
              subj.history_copy->stats.draft_tokens == 11 + 3,
              "remaining_budget=4 must clamp copy verify to 3 drafts (4 rows)");
        CHECK(committed.size() == 1 && committed[0] == gold.at(clamp_gold_idx),
              "full-reject copy step must emit exact greedy token");

        // Cooldown: repeated 0-accept copy steps suppress copy proposals and fall back to DFlash2.
        const int cd_pos = clamp_pos + 1;
        const uint32_t cd_anchor = committed.back();
        std::vector<uint32_t> cd_hist(static_cast<size_t>(cd_pos), 71u);
        const size_t t0 = static_cast<size_t>(cd_pos) - 12;
        const size_t e0 = t0 - 20;
        for (size_t i = 0; i < 12; ++i) {
            cd_hist[e0 + i] = 700u + static_cast<uint32_t>(i);
            cd_hist[t0 + i] = 700u + static_cast<uint32_t>(i);
        }
        cd_hist[e0 + 12] = cd_anchor;
        for (size_t i = 0; i < 7; ++i) {
            cd_hist[e0 + 13 + i] = (gold.at(static_cast<size_t>(cd_pos - prompt_len + 1)) + 20u +
                                    static_cast<uint32_t>(i)) % vf::vocabulary;
        }
        subj.history_copy->restore(cd_hist, cd_pos);
        subj.flash_dflash2->clear_pending();
        CHECK(vf::propose_flash_dflash2(subj, cd_anchor, cd_pos) && subj.flash_dflash2->pending_from_copy,
              "expected copy proposal before cooldown");
        bool cooled_down = false;
        for (int attempt = 0; attempt < 8; ++attempt) {
            subj.history_copy->settle(7, 0, 0);
            subj.flash_dflash2->clear_pending();
            const uint64_t calls_before = subj.flash_dflash2->stats.propose_calls;
            const bool armed = vf::propose_flash_dflash2(subj, cd_anchor, cd_pos);
            if (armed && !subj.flash_dflash2->pending_from_copy &&
                subj.flash_dflash2->stats.propose_calls == calls_before + 1) {
                cooled_down = true;
                break;
            }
        }
        CHECK(cooled_down, "HistoryCopyDraft cooldown did not yield to DFlash2 after rejections");

        // 4. Sentinel expiry (63 -> 64) on a full-reject copy step must immediately arm DFlash2
        //    for the next anchor when copy misses, with bit-exact KV and pending draft parity.
        setenv("VESPERFORGE_COPY_DRAFT", "0", 1);
        vf::Session sent_ctrl(model, 256);
        sent_ctrl.attach_flash_dflash2(dflash_model);
        CHECK(run_prefill(sent_ctrl, prompt) == gold.at(0), "sent_ctrl seed mismatch");
        sent_ctrl.flash_dflash2->sentinel.disabled = true;
        sent_ctrl.flash_dflash2->sentinel.cooldown_tokens = 63;

        setenv("VESPERFORGE_COPY_DRAFT", "1", 1);
        vf::Session sent_subj(model, 256);
        sent_subj.attach_flash_dflash2(dflash_model);
        CHECK(run_prefill(sent_subj, prompt) == gold.at(0), "sent_subj seed mismatch");
        sent_subj.flash_dflash2->sentinel.disabled = true;
        sent_subj.flash_dflash2->sentinel.cooldown_tokens = 63;

        std::vector<uint32_t> rej_hist(static_cast<size_t>(prompt_len), 80u);
        const size_t rt = static_cast<size_t>(prompt_len) - 12;
        const size_t re = rt - 20;
        for (size_t i = 0; i < 12; ++i) {
            rej_hist[re + i] = 800u + static_cast<uint32_t>(i);
            rej_hist[rt + i] = 800u + static_cast<uint32_t>(i);
        }
        rej_hist[re + 12] = gold.at(0);
        for (size_t i = 0; i < 7; ++i) {
            rej_hist[re + 13 + i] = (gold.at(1) + 30u + static_cast<uint32_t>(i)) % vf::vocabulary;
        }
        sent_subj.history_copy->restore(rej_hist, prompt_len);

        CHECK(vf::propose_flash_dflash2(sent_subj, gold.at(0), prompt_len) &&
              sent_subj.flash_dflash2->pending_from_copy &&
              sent_subj.flash_dflash2->stats.propose_calls == 0,
              "copy proposal must still arm when DFlash2 sentinel is disabled");

        std::vector<uint32_t> sent_subj_out;
        std::vector<uint32_t> sent_ctrl_out;
        vf::verify_flash_dflash2_step(sent_subj, gold.at(0), prompt_len, 12, sent_subj_out);
        vf::verify_flash_dflash2_step(sent_ctrl, gold.at(0), prompt_len, 12, sent_ctrl_out);

        CHECK(sent_subj_out.size() == 1 && sent_subj_out[0] == gold.at(1) &&
              sent_ctrl_out == sent_subj_out,
              "full-reject sentinel expiry step must emit exact token");
        CHECK(sent_subj.flash_dflash2->sentinel.cooldown_tokens == 64 &&
              sent_subj.flash_dflash2->stats.propose_calls == 1 &&
              sent_subj.flash_dflash2->has_pending_draft(prompt_len + 1) &&
              !sent_subj.flash_dflash2->pending_from_copy,
              "sentinel expiry on copy step must immediately arm DFlash2 without extra plain step");
        check_dflash_state_equal(sent_subj.flash_dflash2->state, sent_ctrl.flash_dflash2->state,
                                 "full-reject sentinel 63->64");
        CHECK(sent_subj.flash_dflash2->pending_draft == sent_ctrl.flash_dflash2->pending_draft,
              "next DFlash2 pending draft must match control after full-reject copy step");
    }

    mx::synchronize();
    mx::clear_cache();
    std::cout << "[PASS] test_qwen4_dflash2_history_copy\n";
}

void test_post_layer_hc_mean4_fused_0ulp_and_guards() {
    auto stock_hc_mean4 = [](const Array& input, int h) {
        const auto fp32 = mx::astype(input, mx::float32);
        const int rows = input.shape(0);
        const auto stream = [&](int i) {
            return mx::slice(fp32, {0, i * h}, {rows, (i + 1) * h});
        };
        auto sum = ((stream(0) + stream(1)) + stream(2)) + stream(3);
        return mx::astype(sum * Array(0.25f), mx::bfloat16);
    };
    auto memcmp_equal = [](const Array& a, const Array& b) {
        if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
            return false;
        }
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval(ac, bc);
        mx::synchronize();
        return std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };
    struct ScopedEnv {
        const char* key;
        std::optional<std::string> prev;
        ScopedEnv(const char* k, const char* v) : key(k) {
            if (const char* cur = std::getenv(k)) {
                prev = std::string(cur);
            }
            ::setenv(k, v, 1);
        }
        ~ScopedEnv() {
            if (prev) {
                ::setenv(key, prev->c_str(), 1);
            } else {
                ::unsetenv(key);
            }
        }
    };
    auto make_buf = [](int h) {
        DFlash2Config cfg;
        cfg.num_hidden_layers = 1;
        cfg.block_size = 4;
        cfg.hidden_size = h;
        cfg.intermediate_size = h;
        cfg.num_attention_heads = 1;
        cfg.num_key_value_heads = 1;
        cfg.head_dim = 2;
        cfg.sliding_window = 16;
        cfg.max_position_embeddings = 1024;
        cfg.conv_kernel_size = 2;
        cfg.conv_group_size = 1;
        cfg.selector_rank = 4;
        cfg.selector_top_k = 2;
        cfg.vocab_size = 16;
        cfg.valid_vocab_size = 16;
        cfg.mask_token_id = 1;
        cfg.rope_theta = 10000.0f;
        cfg.rms_norm_eps = 1e-6f;
        cfg.is_causal = false;
        cfg.target_layer_ids = {0};
        cfg.tap_adapter = TapAdapter::PostLayerHcMean4;
        return FlashDFlash2TapBuffer(cfg, 4);
    };

    // 1. Bytewise 0-ULP parity across odd, non-multiple-of-4, aligned, and <8-element shapes,
    // including all-four-streams -0.0 (asserting output 0x8000) and qNaN entries, plus env=1 / env=0 hits.
    for (auto [rows, h, expect_hit] : std::vector<std::tuple<int, int, bool>>{
             {1, 1, false}, {5, 3, true}, {7, 7, true}, {13, 256, true}}) {
        std::vector<float> raw(static_cast<size_t>(rows) * static_cast<size_t>(4 * h));
        for (size_t i = 0; i < raw.size(); ++i) {
            if (i % 29 == 0) {
                raw[i] = std::numeric_limits<float>::quiet_NaN();
            } else {
                raw[i] = static_cast<float>(static_cast<int>((i * 37 + 11) % 257) - 128) * 0.0625f;
            }
        }
        // Set all 4 streams of row 0, col 0 to -0.0f so the mean must preserve -0.0 (0x8000).
        for (int s = 0; s < 4; ++s) {
            raw[static_cast<size_t>(s * h)] = -0.0f;
        }
        Array x = mx::astype(Array(raw.data(), {rows, 4 * h}, mx::float32), mx::bfloat16);
        mx::eval(x);
        auto buf = make_buf(h);
        Array ref = stock_hc_mean4(x, h);
        {
            ScopedEnv en("VESPERFORGE_FLASH_DFLASH2_HC_MEAN4_FUSED", "1");
            const uint64_t h0 = vf::flash_dflash2::hc_mean4_fused_hit_count();
            Array got = buf.feature(x);
            const uint64_t dh = vf::flash_dflash2::hc_mean4_fused_hit_count() - h0;
            CHECK(dh == (expect_hit ? 1ULL : 0ULL),
                  "PostLayerHcMean4 env=1 hit delta mismatch for rows=%d h=%d", rows, h);
            CHECK(memcmp_equal(got, ref),
                  "PostLayerHcMean4 env=1 memcmp mismatch for rows=%d h=%d", rows, h);
            Array got_c = mx::contiguous(got, false);
            mx::eval(got_c);
            mx::synchronize();
            CHECK(got_c.data<uint16_t>()[0] == 0x8000u,
                  "PostLayerHcMean4 env=1 did not preserve -0.0 (0x8000) for rows=%d h=%d", rows, h);
        }
        {
            ScopedEnv dis("VESPERFORGE_FLASH_DFLASH2_HC_MEAN4_FUSED", "0");
            const uint64_t h0 = vf::flash_dflash2::hc_mean4_fused_hit_count();
            Array got = buf.feature(x);
            const uint64_t dh = vf::flash_dflash2::hc_mean4_fused_hit_count() - h0;
            CHECK(dh == 0ULL, "PostLayerHcMean4 env=0 must not hit fused kernel");
            CHECK(memcmp_equal(got, ref), "PostLayerHcMean4 env=0 memcmp mismatch");
        }
    }

    // 2. Non-contiguous lazy transpose and lazy cos(transpose) inputs: ensure_row_contiguous = true
    // must materialize safely with hit == 1 and bytewise 0-ULP parity.
    {
        constexpr int rows = 6;
        constexpr int h = 10;
        Array base = mx::astype(
            mx::random::normal({4 * h, rows}, mx::float32, 0.f, 1.f, mx::random::key(4101)),
            mx::bfloat16);
        Array contig = mx::astype(
            mx::random::normal({rows, 4 * h}, mx::float32, 0.f, 1.f, mx::random::key(4102)),
            mx::bfloat16);
        mx::eval(base, contig);
        auto buf = make_buf(h);
        ScopedEnv en("VESPERFORGE_FLASH_DFLASH2_HC_MEAN4_FUSED", "1");

        const uint64_t h0 = vf::flash_dflash2::hc_mean4_fused_hit_count();
        Array pos_out = buf.feature(contig);
        CHECK(vf::flash_dflash2::hc_mean4_fused_hit_count() - h0 == 1ULL,
              "PostLayerHcMean4 contiguous positive witness must hit once");
        CHECK(memcmp_equal(pos_out, stock_hc_mean4(contig, h)),
              "PostLayerHcMean4 contiguous positive witness memcmp mismatch");

        Array lazy_t = mx::transpose(base, {1, 0});
        const uint64_t h1 = vf::flash_dflash2::hc_mean4_fused_hit_count();
        Array t_out = buf.feature(lazy_t);
        CHECK(vf::flash_dflash2::hc_mean4_fused_hit_count() - h1 == 1ULL,
              "PostLayerHcMean4 unevaluated lazy transpose must hit once via ensure_row_contiguous");
        CHECK(memcmp_equal(t_out, stock_hc_mean4(lazy_t, h)),
              "PostLayerHcMean4 unevaluated lazy transpose memcmp mismatch");

        Array lazy_cos_t = mx::astype(mx::cos(mx::astype(mx::transpose(base, {1, 0}), mx::float32)), mx::bfloat16);
        const uint64_t h2 = vf::flash_dflash2::hc_mean4_fused_hit_count();
        Array cos_out = buf.feature(lazy_cos_t);
        CHECK(vf::flash_dflash2::hc_mean4_fused_hit_count() - h2 == 1ULL,
              "PostLayerHcMean4 lazy cos of transpose must hit once via ensure_row_contiguous");
        CHECK(memcmp_equal(cos_out, stock_hc_mean4(lazy_cos_t, h)),
              "PostLayerHcMean4 lazy cos of transpose memcmp mismatch");
    }

    // 3. Real production lazy hc_write graph (with full-row observe slice) must hit fused kernel at 0-ULP.
    {
        constexpr int rows = 20;
        constexpr int h = 32;
        Array x_in = mx::astype(
            mx::random::normal({rows, 4 * h}, mx::float32, 0.f, 1.f, mx::random::key(4151)),
            mx::bfloat16);
        Array branch = mx::astype(
            mx::random::normal({rows, h}, mx::float32, 0.f, 1.f, mx::random::key(4152)),
            mx::bfloat16);
        Array injection = mx::astype(
            mx::random::normal({rows, 4}, mx::float32, 0.f, 1.f, mx::random::key(4153)),
            mx::bfloat16);
        mx::eval(x_in, branch, injection);

        Array lazy_hc = vf::hc_write(x_in, branch, injection);
        auto buf = make_buf(h);
        ScopedEnv en("VESPERFORGE_FLASH_DFLASH2_HC_MEAN4_FUSED", "1");
        const uint64_t h0 = vf::flash_dflash2::hc_mean4_fused_hit_count();
        // sliding_window is 16, total_prompt_tokens is 20 -> observes full-row slice [4:20, 4*h].
        const Array* observed = buf.observe(0, TapAdapter::PostLayerHcMean4, lazy_hc, 0, rows, false);
        const uint64_t dh = vf::flash_dflash2::hc_mean4_fused_hit_count() - h0;
        CHECK(observed != nullptr && dh == 1ULL,
              "PostLayerHcMean4 real lazy hc_write observe path must hit fused kernel once");
        Array ref_slice = stock_hc_mean4(mx::slice(lazy_hc, {4, 0}, {rows, 4 * h}), h);
        CHECK(memcmp_equal(*observed, ref_slice),
              "PostLayerHcMean4 real lazy hc_write observe memcmp mismatch");
    }

    // 4. Direct CPU negative test under env=1.
    {
        constexpr int rows = 5;
        constexpr int h = 7;
        const auto prev_dev = mx::default_device();
        mx::set_default_device(mx::Device::cpu);
        ScopedEnv en("VESPERFORGE_FLASH_DFLASH2_HC_MEAN4_FUSED", "1");
        Array x_cpu = mx::astype(
            mx::random::normal({rows, 4 * h}, mx::float32, 0.f, 1.f, mx::random::key(4201)),
            mx::bfloat16);
        mx::eval(x_cpu);
        auto buf = make_buf(h);
        const uint64_t h0 = vf::flash_dflash2::hc_mean4_fused_hit_count();
        Array got_cpu = buf.feature(x_cpu);
        const uint64_t dh = vf::flash_dflash2::hc_mean4_fused_hit_count() - h0;
        Array ref_cpu = stock_hc_mean4(x_cpu, h);
        const bool eq = memcmp_equal(got_cpu, ref_cpu);
        mx::set_default_device(prev_dev);
        CHECK(dh == 0ULL, "PostLayerHcMean4 CPU call must not hit Metal kernel");
        CHECK(eq, "PostLayerHcMean4 CPU call memcmp mismatch");
    }
}

void test_qwen4_dflash2_constrained_parity(vf::Model& model, const std::shared_ptr<DFlash2Model>& dflash) {
    constexpr size_t vocab = vf::vocabulary;
    constexpr size_t mask_words = (vocab + 31u) / 32u;
    model.dflash2_model = dflash;

    struct FlashGrammar {
        int step = 0;
        uint32_t forbidden = UINT32_MAX;
        uint64_t fills = 0;
        bool allows(uint32_t tok) const { return tok < vocab && tok != forbidden; }
        void write_mask(uint32_t* out, size_t n) {
            ++fills;
            std::fill_n(out, n, 0xffffffffu);
            if (forbidden < vocab && (forbidden / 32u) < n) {
                out[forbidden / 32u] &= ~(1u << (forbidden % 32u));
            }
        }
    };

    const std::vector<uint32_t> prompt{5, 11, 17, 23};
    const int32_t prompt_len = static_cast<int32_t>(prompt.size());
    std::vector<int32_t> pos3(static_cast<size_t>(prompt_len) * 3);
    for (int i = 0; i < prompt_len; ++i) {
        pos3[3 * i] = pos3[3 * i + 1] = pos3[3 * i + 2] = i;
    }

    auto run_plain = [&](uint32_t forbid_tok, int steps) {
        vf::Session ref(model, 64);
        uint32_t cur = 0;
        vf::forward(ref, prompt, pos3.data(), {}, {}, vocab, &cur, false);
        std::vector<uint32_t> seq{cur};
        FlashGrammar g{0, forbid_tok, 0};
        std::vector<uint32_t> mask(mask_words);
        for (int s = 0; s < steps; ++s) {
            g.write_mask(mask.data(), mask_words);
            vf::sampling::Params p{};
            p.temperature = 0.0f;
            p.flags = vf::sampling::flag_mask;
            vf::SampledReadout sr{p, mask, {}};
            const auto* prev = vf::sampled_readout;
            vf::sampled_readout = &sr;
            const int32_t p3[3] = {prompt_len + s, prompt_len + s, prompt_len + s};
            uint32_t next = 0;
            vf::forward(ref, {&cur, 1}, p3, {}, {}, vocab, &next, true);
            vf::sampled_readout = prev;
            seq.push_back(next);
            cur = next;
            ++g.step;
        }
        return seq;
    };

    constexpr int total_steps = 6;
    const auto unconstrained = run_plain(UINT32_MAX, total_steps);
    const uint32_t forbid_tok = unconstrained[2];
    const auto gold = run_plain(forbid_tok, total_steps);

    vf::Session spec(model, 64);
    spec.attach_flash_dflash2(dflash);
    uint32_t cur = 0;
    vf::forward(spec, prompt, pos3.data(), {}, {}, vocab, &cur, false);
    CHECK(cur == gold[0], "Flash-Next constrained DFlash2 prefill mismatch");

    vf::sampling::Params greedy{};
    greedy.temperature = 0.0f;
    bool armed = false;
    char err[256]{};
    CHECK(vf_text_session_dflash2_propose(&spec, cur, prompt_len, &greedy, &armed, err, sizeof(err)) == 0 && armed,
          "Flash-Next constrained DFlash2 propose failed: %s", err);

    FlashGrammar g{0, forbid_tok, 0};
    vf::GreedyGrammarOracle oracle{
        &g,
        [](void* ctx, int, uint32_t tok) -> bool {
            auto& s = *static_cast<FlashGrammar*>(ctx);
            if (!s.allows(tok)) return false;
            ++s.step;
            return true;
        },
        [](void* ctx, int, uint32_t* out, size_t n) -> bool {
            static_cast<FlashGrammar*>(ctx)->write_mask(out, n);
            return true;
        },
        [](void* ctx, int, uint32_t tok) -> bool {
            auto& s = *static_cast<FlashGrammar*>(ctx);
            if (!s.allows(tok)) return false;
            ++s.step;
            return true;
        },
    };

    std::vector<uint32_t> got{cur};
    while (static_cast<int>(got.size()) - 1 < total_steps) {
        const int done = static_cast<int>(got.size()) - 1;
        const int rem = total_steps - done;
        if (spec.flash_dflash2 && spec.flash_dflash2->has_pending_draft(prompt_len + done)) {
            auto& d = spec.flash_dflash2->pending_draft;
            for (size_t k = 0; k < d.size() && done + 1 + static_cast<int>(k) < static_cast<int>(gold.size()); ++k) {
                d[k] = gold[static_cast<size_t>(done + 1 + static_cast<int>(k))];
            }
        }
        uint32_t out_toks[8]{};
        size_t out_cnt = 0;
        bool next_armed = false;
        CHECK(vf_text_session_dflash2_verify_step_constrained(
                  &spec, got.back(), prompt_len + done, static_cast<uint32_t>(rem),
                  vf::precision::exact, &greedy, &oracle,
                  out_toks, 8, &out_cnt, &next_armed, nullptr, err, sizeof(err)) == 0,
              "Flash-Next constrained DFlash2 verify failed: %s", err);
        CHECK(out_cnt >= 1, "Flash-Next constrained DFlash2 committed 0 tokens");
        for (size_t i = 0; i < out_cnt; ++i) {
            got.push_back(out_toks[i]);
        }
    }
    CHECK(got == gold, "Flash-Next constrained DFlash2 must match plain masked forward 0-ULP");
    CHECK(g.fills >= 1, "Flash-Next constrained DFlash2 must exercise lazy mask fallback");
    model.dflash2_model.reset();
    std::cout << "[PASS] test_qwen4_dflash2_constrained_parity (tokens=" << total_steps
              << " fills=" << g.fills << ")\n";
}

void test_flash_dflash2_batch_driver_offset4_nan_and_rollback(
    vf::Model& model, const std::shared_ptr<DFlash2Model>& dflash) {
    const int D = dflash->config.hidden_size;
    const int B = dflash->config.block_size;
    const int T = static_cast<int>(dflash->config.target_layer_ids.size());
    constexpr int W = 4;
    const std::array<int, W> keep_ns = {1, 3, 5, 8};

    // 1. offset()==4u 1D-sliced taps & embeddings + variable keep_n + 0-ULP parity vs exact-row serial.
    {
        std::vector<DFlash2State> st_batch, st_ref;
        std::vector<std::vector<Array>> lane_taps(W);
        std::vector<Array> emb_views;
        for (int w = 0; w < W; ++w) {
            st_batch.push_back(dflash->create_state());
            st_ref.push_back(dflash->create_state());
            for (int t = 0; t < T; ++t) {
                const int total = 8 * D;
                Array flat = normal({total + 4}, 9500 + w * 10 + t, 0.1f);
                Array view = mx::reshape(mx::slice(flat, {2}, {2 + total}), {8, D});
                mx::eval(view);
                CHECK(view.flags().row_contiguous && view.offset() == 4u &&
                      reinterpret_cast<uintptr_t>(view.data<mx::bfloat16_t>()) % 16u == 4u,
                      "1D sliced tap view must be row_contiguous with offset()==4u and 4B mod 16 address");
                lane_taps[w].push_back(std::move(view));
            }
            const int total_emb = B * D;
            Array flat_emb = normal({total_emb + 4}, 9600 + w, 0.1f);
            Array emb = mx::reshape(mx::slice(flat_emb, {2}, {2 + total_emb}), {B, D});
            mx::eval(emb);
            CHECK(emb.flags().row_contiguous && emb.offset() == 4u &&
                  reinterpret_cast<uintptr_t>(emb.data<mx::bfloat16_t>()) % 16u == 4u,
                  "1D sliced emb view must be row_contiguous with offset()==4u and 4B mod 16 address");
            emb_views.push_back(std::move(emb));
        }

        // Row-by-row M=1 Q4 reference: 2D [1, K] QMV vs 3D [total_keep, 1, K] batched QMV
        // may differ by 1-2 ULP in BF16 on D=2048, checked below with <= 0.125f.
        for (int w = 0; w < W; ++w) {
            for (int r = 0; r < keep_ns[w]; ++r) {
                std::vector<Array> slices;
                for (int t = 0; t < T; ++t) {
                    slices.push_back(mx::slice(lane_taps[w][static_cast<size_t>(t)], {r, 0}, {r + 1, D}));
                }
                Array row_concat = mx::concatenate(std::move(slices), -1);
                dflash->commit_context(st_ref[w], row_concat, r);
            }
        }

        // Batch driver
        std::vector<FlashDFlash2BatchDriver::LaneInput> inputs(W);
        for (int w = 0; w < W; ++w) {
            inputs[w].state = &st_batch[w];
            inputs[w].captured_taps = lane_taps[w];
            inputs[w].verified_rows = 8;
            inputs[w].committed_count = keep_ns[w];
            inputs[w].position = 0;
            inputs[w].next_anchor = static_cast<uint32_t>(10 + w);
            inputs[w].remaining_budget = 32;
            inputs[w].stopped = false;
            inputs[w].nonfinite = false;
            inputs[w].allow_draft = true;
        }
        FlashDFlash2BatchDriver driver(*dflash);
        FlashDFlash2BatchDriver::BatchStats bstats{};
        std::vector<Array> def;
        const auto c_before = batch_commit_dispatch_count();
        const auto p_before = batch_propose_dispatch_count();
        auto outcomes = driver.commit_and_propose(
            inputs,
            [&](std::span<const uint32_t>) { return mx::concatenate(emb_views, 0); },
            [&](const Array& h) { return model.weights.linear(h, vf::head_name, true); },
            def, /*exact_lanes=*/true, &bstats);
        CHECK(batch_commit_dispatch_count() == c_before + 1 &&
              batch_propose_dispatch_count() == p_before + 1 &&
              bstats.lm_head_calls == 1,
              "batch driver must dispatch commit_batch once, propose_batch once, lm_head once");
        for (int w = 0; w < W; ++w) {
            CHECK(st_batch[w].committed_length() == st_ref[w].committed_length() &&
                  st_batch[w].valid_count == st_ref[w].valid_count &&
                  st_batch[w].write_cursor == st_ref[w].write_cursor &&
                  st_batch[w].recent_positions(st_batch[w].valid_count) ==
                      st_ref[w].recent_positions(st_ref[w].valid_count),
                  "batch driver offset4 metadata mismatch on lane %d", w);
            for (int l = 0; l < st_batch[w].num_layers; ++l) {
                for (int kv = 0; kv < 2; ++kv) {
                    Array diff = mx::abs(mx::subtract(
                        mx::astype(st_batch[w].history(l, kv, st_batch[w].valid_count), mx::float32),
                        mx::astype(st_ref[w].history(l, kv, st_ref[w].valid_count), mx::float32)));
                    const float max_err = mx::max(diff).item<float>();
                    CHECK(std::isfinite(max_err) && max_err <= 0.125f,
                          "batch driver offset4 ring mismatch lane=%d layer=%d kv=%d max_err=%g",
                          w, l, kv, static_cast<double>(max_err));
                }
            }
            CHECK(outcomes[w].proposed_by_dflash &&
                  outcomes[w].next_draft.size() == static_cast<size_t>(B - 1),
                  "batch driver offset4 draft length mismatch on lane %d", w);
        }

        // 2. NaN / +-Inf / subnormal / -0.0f isolation on lane 1 must not contaminate lanes 0, 2, 3.
        std::vector<DFlash2State> st_poison, st_clean;
        for (int w = 0; w < W; ++w) {
            st_poison.push_back(dflash->create_state());
            st_clean.push_back(dflash->create_state());
        }
        std::vector<std::vector<Array>> poison_taps = lane_taps;
        {
            std::vector<float> bad(static_cast<size_t>(8 * D), 0.1f);
            bad[0] = std::numeric_limits<float>::quiet_NaN();
            bad[1] = std::numeric_limits<float>::infinity();
            bad[2] = -std::numeric_limits<float>::infinity();
            bad[3] = -0.0f;
            bad[4] = std::ldexp(1.0f, -133); // BF16 subnormal / 0x0001
            Array bad_arr = mx::astype(Array(bad.data(), {8, D}, mx::float32), mx::bfloat16);
            mx::eval(bad_arr);
            poison_taps[1][0] = bad_arr;
        }
        std::vector<FlashDFlash2BatchDriver::LaneInput> p_in(W), c_in(W);
        // 2a. NaN / +-Inf / subnormal / -0.0f on lane 1 during commit_context_batch must not
        // contaminate sibling lanes 0, 2, 3 in either DFlash2State or propose_blocks_with_embeddings_batch.
        for (int w = 0; w < W; ++w) {
            p_in[w] = inputs[w];
            p_in[w].state = &st_poison[w];
            p_in[w].captured_taps = poison_taps[w];
            p_in[w].allow_draft = (w != 1);
            c_in[w] = inputs[w];
            c_in[w].state = &st_clean[w];
            c_in[w].captured_taps = lane_taps[w];
            c_in[w].allow_draft = (w != 1);
        }
        auto out_p = driver.commit_and_propose(
            p_in,
            [&](std::span<const uint32_t>) {
                return mx::concatenate({emb_views[0], emb_views[2], emb_views[3]}, 0);
            },
            [&](const Array& h) { return model.weights.linear(h, vf::head_name, true); },
            def, true);
        auto out_c = driver.commit_and_propose(
            c_in,
            [&](std::span<const uint32_t>) {
                return mx::concatenate({emb_views[0], emb_views[2], emb_views[3]}, 0);
            },
            [&](const Array& h) { return model.weights.linear(h, vf::head_name, true); },
            def, true);
        for (int w : {0, 2, 3}) {
            check_dflash_state_equal(st_poison[w], st_clean[w], "NaN/Inf sibling isolation");
            CHECK(out_p[w].next_draft == out_c[w].next_draft,
                  "NaN/Inf on lane 1 contaminated lane %d draft", w);
        }

        // 2b. If a poisoned lane attempts to propose, select_candidates_batch fails closed and
        // FlashDFlash2BatchDriver restores all lanes' DFlash2State cursors.
        {
            std::vector<DFlash2State> st_fail;
            for (int w = 0; w < W; ++w) st_fail.push_back(dflash->create_state());
            for (int w = 0; w < W; ++w) {
                p_in[w] = inputs[w];
                p_in[w].state = &st_fail[w];
                p_in[w].captured_taps = poison_taps[w];
                p_in[w].allow_draft = true;
            }
            bool threw_nan = false;
            try {
                (void)driver.commit_and_propose(
                    p_in,
                    [&](std::span<const uint32_t>) { return mx::concatenate(emb_views, 0); },
                    [&](const Array& h) { return model.weights.linear(h, vf::head_name, true); },
                    def, true);
            } catch (const std::runtime_error&) {
                threw_nan = true;
            }
            CHECK(threw_nan, "poisoned lane proposal must fail closed");
            for (int w = 0; w < W; ++w) {
                CHECK(st_fail[w].valid_count == 0 && st_fail[w].next_pos == 0 && st_fail[w].write_cursor == 0,
                      "failed NaN proposal must roll back lane %d cursors", w);
            }
        }

        // 3. Exception rollback restores all DFlash2State cursors identically.
        std::vector<int> saved_wc(W), saved_vc(W), saved_np(W);
        std::vector<std::vector<int>> saved_rp(W);
        for (int w = 0; w < W; ++w) {
            saved_wc[w] = st_clean[w].write_cursor;
            saved_vc[w] = st_clean[w].valid_count;
            saved_np[w] = st_clean[w].next_pos;
            saved_rp[w] = st_clean[w].ring_positions;
            c_in[w].position = st_clean[w].next_pos;
        }
        bool caught = false;
        try {
            (void)driver.commit_and_propose(
                c_in,
                [&](std::span<const uint32_t>) { return mx::concatenate(emb_views, 0); },
                [&](const Array&) -> Array { throw std::runtime_error("injected lm_head failure"); },
                def, true);
        } catch (const std::runtime_error&) {
            caught = true;
        }
        CHECK(caught, "injected lm_head exception must propagate");
        for (int w = 0; w < W; ++w) {
            CHECK(st_clean[w].write_cursor == saved_wc[w] &&
                  st_clean[w].valid_count == saved_vc[w] &&
                  st_clean[w].next_pos == saved_np[w] &&
                  st_clean[w].ring_positions == saved_rp[w],
                  "exception rollback failed to restore DFlash2State cursors on lane %d", w);
        }

        // 4. Empty lanes + VESPERFORGE_DFLASH2_BATCH_PROPOSE=0 fallback (0 batch dispatches).
        {
            auto empty_out = driver.commit_and_propose(
                {},
                [&](std::span<const uint32_t>) { return Array(0.0f); },
                [&](const Array& h) { return h; },
                def, true);
            CHECK(empty_out.empty(), "empty driver lanes must return empty outcomes");

            struct EnvRestore {
                std::optional<std::string> prev;
                EnvRestore() {
                    if (const char* v = std::getenv("VESPERFORGE_DFLASH2_BATCH_PROPOSE")) {
                        prev = std::string(v);
                    }
                }
                ~EnvRestore() {
                    if (prev) setenv("VESPERFORGE_DFLASH2_BATCH_PROPOSE", prev->c_str(), 1);
                    else unsetenv("VESPERFORGE_DFLASH2_BATCH_PROPOSE");
                }
            } env_guard;
            setenv("VESPERFORGE_DFLASH2_BATCH_PROPOSE", "0", 1);

            std::vector<DFlash2State> st_fb;
            for (int w = 0; w < W; ++w) st_fb.push_back(dflash->create_state());
            std::vector<FlashDFlash2BatchDriver::LaneInput> fb_in = inputs;
            for (int w = 0; w < W; ++w) fb_in[w].state = &st_fb[w];
            FlashDFlash2BatchDriver::BatchStats fb_stats{};
            const auto fb_c0 = batch_commit_dispatch_count();
            const auto fb_p0 = batch_propose_dispatch_count();
            auto fb_out = driver.commit_and_propose(
                fb_in,
                [&](std::span<const uint32_t> ids) {
                    const uint32_t anchor = ids[0];
                    const int idx = static_cast<int>(anchor - 10u);
                    return emb_views[static_cast<size_t>(idx)];
                },
                [&](const Array& h) { return model.weights.linear(h, vf::head_name, true); },
                def, true, &fb_stats);
            CHECK(batch_commit_dispatch_count() == fb_c0 &&
                  batch_propose_dispatch_count() == fb_p0 &&
                  fb_stats.commit_batch_calls == 0 &&
                  fb_stats.propose_batch_calls == 0 &&
                  fb_stats.lm_head_calls == static_cast<uint64_t>(W),
                  "VESPERFORGE_DFLASH2_BATCH_PROPOSE=0 must fall back with 0 batch dispatches");
            for (int w = 0; w < W; ++w) {
                CHECK(fb_out[w].proposed_by_dflash &&
                      fb_out[w].next_draft.size() == static_cast<size_t>(B - 1),
                      "fallback lane %d draft length mismatch", w);
            }
        }
    }
    std::cout << "[PASS] test_flash_dflash2_batch_driver_offset4_nan_and_rollback\n";
}

void test_flash_dflash2_lanes_e2e_parity_w1_to_w4(
    vf::Model& model, const std::shared_ptr<DFlash2Model>& dflash) {
    model.dflash2_model = dflash;
    model.scoped_batch_defaults = true;
    constexpr int prompt_len = 24;
    const auto pos3 = positions(0, prompt_len);

    // Helper: run W lanes in batch via C FFI vf_text_dflash2_verify_flash_batch vs serial W=1 plain decode
    // and verify 0-ULP parity on committed tokens, trunk KV/GDN/PLE caches, and W=1 zero-batch-dispatch.
    auto run_width = [&](int W, int steps_to_run, const std::vector<int>& budgets, bool sampled) {
        std::vector<std::unique_ptr<vf::Session>> bat_s, ref_s;
        std::vector<uint32_t> bat_cur(static_cast<size_t>(W)), ref_cur(static_cast<size_t>(W));
        std::vector<int32_t> bat_pos(static_cast<size_t>(W), prompt_len);
        std::vector<int> bat_rem = budgets;
        std::vector<std::vector<uint32_t>> bat_out(static_cast<size_t>(W)), ref_out(static_cast<size_t>(W));
        std::vector<vf::sampling::Params> samples(static_cast<size_t>(W));

        for (int w = 0; w < W; ++w) {
            const auto prompt = make_prompt(prompt_len, static_cast<uint32_t>(7100 + W * 100 + w));
            bat_s.push_back(std::make_unique<vf::Session>(model, 128));
            ref_s.push_back(std::make_unique<vf::Session>(model, 128));
            bat_s.back()->attach_flash_dflash2(dflash);
            ref_s.back()->attach_flash_dflash2(dflash);
            vf::forward(*bat_s.back(), prompt, pos3.data(), {}, {}, vf::vocabulary, &bat_cur[w], false);
            vf::forward(*ref_s.back(), prompt, pos3.data(), {}, {}, vf::vocabulary, &ref_cur[w], false);
            CHECK(bat_cur[w] == ref_cur[w], "prefill seed mismatch W=%d lane=%d", W, w);
            bat_out[w].push_back(bat_cur[w]);
            ref_out[w].push_back(ref_cur[w]);
            if (sampled) {
                samples[w].temperature = 0.7f;
                samples[w].top_k = 16;
                samples[w].seed = static_cast<uint64_t>(42 + w);
                samples[w].abs_pos = static_cast<uint64_t>(prompt_len + 1);
            }
            CHECK(vf::propose_flash_dflash2(*bat_s.back(), bat_cur[w], prompt_len, samples[w]),
                  "initial propose failed for batch lane %d", w);
            CHECK(vf::propose_flash_dflash2(*ref_s.back(), ref_cur[w], prompt_len, samples[w]),
                  "initial propose failed for ref lane %d", w);
        }

        const auto bc_before = batch_commit_dispatch_count();
        const auto bp_before = batch_propose_dispatch_count();
        for (int step = 0; step < steps_to_run; ++step) {
            std::vector<vf::DFlash2BatchLane> blanes;
            std::vector<int> active_idx;
            for (int w = 0; w < W; ++w) {
                if (bat_rem[w] >= 2 && bat_s[w]->flash_dflash2->has_pending_draft(bat_pos[w]) &&
                    !bat_s[w]->stops(bat_cur[w])) {
                    auto sp = samples[w];
                    sp.abs_pos = static_cast<uint64_t>(bat_pos[w] + 1);
                    blanes.push_back({bat_s[w].get(), bat_cur[w], bat_pos[w],
                                      static_cast<uint32_t>(bat_rem[w]), sp});
                    active_idx.push_back(w);
                }
            }
            if (blanes.empty()) break;
            std::vector<vf::DFlash2BatchStep> bsteps(blanes.size());
            char err[256]{};
            CHECK(vf_text_dflash2_verify_flash_batch(
                      blanes.data(), blanes.size(), vf::precision::exact,
                      bsteps.data(), err, sizeof(err)) == 0,
                  "vf_text_dflash2_verify_flash_batch W=%d failed: %s", W, err);
            for (size_t i = 0; i < blanes.size(); ++i) {
                const int w = active_idx[i];
                CHECK(!bsteps[i].nonfinite && bsteps[i].count >= 1,
                      "batch lane %d returned nonfinite or 0 tokens", w);
                for (uint32_t k = 0; k < bsteps[i].count; ++k) {
                    bat_out[w].push_back(bsteps[i].tokens[k]);
                }
                bat_cur[w] = bsteps[i].tokens[bsteps[i].count - 1];
                bat_pos[w] += static_cast<int32_t>(bsteps[i].count);
                bat_rem[w] -= static_cast<int>(bsteps[i].count);
            }
        }
        if (W == 1) {
            CHECK(batch_commit_dispatch_count() == bc_before &&
                  batch_propose_dispatch_count() == bp_before,
                  "W=1 must not dispatch batch commit/propose");
        } else {
            CHECK(batch_commit_dispatch_count() > bc_before,
                  "W=%d must dispatch commit_context_batch", W);
        }

        // Advance each reference session by the exact same number of tokens using plain decode
        // and verify 0-ULP parity on tokens and trunk KV/GDN/PLE state!
        for (int w = 0; w < W; ++w) {
            const int generated = static_cast<int>(bat_out[w].size()) - 1;
            int32_t pos = prompt_len;
            uint32_t cur = ref_cur[w];
            for (int t = 0; t < generated; ++t) {
                auto sp = samples[w];
                sp.abs_pos = static_cast<uint64_t>(pos + 1);
                uint32_t next_tok = 0;
                if (sampled) {
                    next_tok = vf::decode_dflash2_row(*ref_s[w], cur, pos, sp, vf::vocabulary);
                } else {
                    const int32_t p3[3] = {pos, pos, pos};
                    vf::forward(*ref_s[w], {&cur, 1}, p3, {}, {}, vf::vocabulary, &next_tok, true);
                }
                ref_out[w].push_back(next_tok);
                cur = next_tok;
                ++pos;
            }
            CHECK(bat_out[w] == ref_out[w], "W=%d lane=%d tokens differ from plain decode", W, w);
            check_trunk_state(*bat_s[w], *ref_s[w]);
        }
    };

    // W=1 (zero change), W=2 (batched trunk R=4 => 8 rows & R=8 => 16 rows), W=3, W=4 (uniform & heterogeneous budgets, greedy & sampled).
    run_width(1, 2, {16}, false);
    run_width(2, 2, {4, 4}, false);      // W*R = 8 -> exercises verify_flash_trunk_lanes!
    run_width(2, 2, {16, 16}, false);    // W*R = 16 -> exercises per-lane trunk + batched DFlash2!
    run_width(3, 2, {6, 10, 16}, false); // heterogeneous budgets!
    run_width(4, 2, {2, 2, 2, 2}, false);// W=4, R=2 -> W*R = 8 -> exercises verify_flash_trunk_lanes!
    run_width(4, 2, {16, 16, 16, 16}, false);
    run_width(4, 2, {16, 16, 16, 16}, true);  // sampled T>0!

    // Mixed sentinel (lane 1 disabled after step) & HistoryCopy coexistence on W=2.
    {
        std::vector<std::unique_ptr<vf::Session>> ss;
        std::vector<uint32_t> curs(2);
        for (int w = 0; w < 2; ++w) {
            const auto prompt = make_prompt(prompt_len, static_cast<uint32_t>(7900 + w));
            ss.push_back(std::make_unique<vf::Session>(model, 128));
            ss.back()->attach_flash_dflash2(dflash);
            vf::forward(*ss.back(), prompt, pos3.data(), {}, {}, vf::vocabulary, &curs[w], false);
            CHECK(vf::propose_flash_dflash2(*ss.back(), curs[w], prompt_len), "propose failed");
        }
        // Force lane 1's sentinel close to tripping so it disables after step 1 while lane 0 keeps drafting.
        auto& s1 = ss[1]->flash_dflash2->sentinel;
        s1.steps_observed = s1.min_warmup_steps;
        s1.ema_accept_len = 1.0;
        s1.low_streak = s1.low_streak_limit - 1;
        // Ensure lane 1 rejects draft token 0 so committed == 1 and sentinel trips.
        ss[1]->flash_dflash2->pending_draft[0] = (ss[1]->flash_dflash2->pending_draft[0] + 1) % vf::vocabulary;

        std::array<vf::DFlash2BatchLane, 2> blanes{{
            {ss[0].get(), curs[0], prompt_len, 16, {}},
            {ss[1].get(), curs[1], prompt_len, 16, {}},
        }};
        std::array<vf::DFlash2BatchStep, 2> bsteps{};
        char err[256]{};
        CHECK(vf_text_dflash2_verify_flash_batch(
                  blanes.data(), 2, vf::precision::exact, bsteps.data(), err, sizeof(err)) == 0,
              "mixed sentinel batch failed: %s", err);
        CHECK(bsteps[0].next_armed && ss[0]->flash_dflash2->sentinel.should_use_draft(),
              "lane 0 must stay armed");
        CHECK(ss[1]->flash_dflash2->sentinel.disabled && !bsteps[1].next_armed,
              "lane 1 sentinel must trip and disarm next draft");
        CHECK(!vf_text_session_dflash2_has_draft(ss[1].get(), prompt_len + static_cast<int32_t>(bsteps[1].count)),
              "vf_text_session_dflash2_has_draft must report false for disabled lane");
    }

    // Mixed greedy (lane 0) + sampled (lane 1) on batch_trunk (W=2, R=4 => 8 rows) matches plain 0-ULP.
    {
        std::vector<std::unique_ptr<vf::Session>> bat_s, ref_s;
        std::array<uint32_t, 2> bat_cur{}, ref_cur{};
        std::array<vf::sampling::Params, 2> sp{};
        sp[1].temperature = 0.7f;
        sp[1].top_k = 16;
        sp[1].seed = 777;
        sp[1].abs_pos = static_cast<uint64_t>(prompt_len + 1);
        for (int w = 0; w < 2; ++w) {
            const auto prompt = make_prompt(prompt_len, static_cast<uint32_t>(8100 + w));
            bat_s.push_back(std::make_unique<vf::Session>(model, 128));
            ref_s.push_back(std::make_unique<vf::Session>(model, 128));
            bat_s.back()->attach_flash_dflash2(dflash);
            ref_s.back()->attach_flash_dflash2(dflash);
            vf::forward(*bat_s.back(), prompt, pos3.data(), {}, {}, vf::vocabulary, &bat_cur[w], false);
            vf::forward(*ref_s.back(), prompt, pos3.data(), {}, {}, vf::vocabulary, &ref_cur[w], false);
            CHECK(vf::propose_flash_dflash2(*bat_s.back(), bat_cur[w], prompt_len, sp[w]),
                  "mixed greedy+sampled propose failed");
        }
        std::array<vf::DFlash2BatchLane, 2> blanes{{
            {bat_s[0].get(), bat_cur[0], prompt_len, 4, sp[0]},
            {bat_s[1].get(), bat_cur[1], prompt_len, 4, sp[1]},
        }};
        std::array<vf::DFlash2BatchStep, 2> bsteps{};
        char err[256]{};
        CHECK(vf_text_dflash2_verify_flash_batch(
                  blanes.data(), 2, vf::precision::exact, bsteps.data(), err, sizeof(err)) == 0,
              "mixed greedy+sampled batch_trunk failed: %s", err);
        for (int w = 0; w < 2; ++w) {
            CHECK(!bsteps[w].nonfinite && bsteps[w].count >= 1, "mixed batch_trunk lane %d failed", w);
            uint32_t cur = ref_cur[w];
            for (uint32_t t = 0; t < bsteps[w].count; ++t) {
                auto row_sp = sp[w];
                row_sp.abs_pos = static_cast<uint64_t>(prompt_len + static_cast<int>(t) + 1);
                uint32_t expected = 0;
                if (w == 1) {
                    expected = vf::decode_dflash2_row(*ref_s[w], cur, prompt_len + static_cast<int>(t),
                                                      row_sp, vf::vocabulary);
                } else {
                    const int32_t p3[3] = {prompt_len + static_cast<int>(t),
                                           prompt_len + static_cast<int>(t),
                                           prompt_len + static_cast<int>(t)};
                    vf::forward(*ref_s[w], {&cur, 1}, p3, {}, {}, vf::vocabulary, &expected, true);
                }
                CHECK(bsteps[w].tokens[t] == expected,
                      "mixed batch_trunk lane %d token %u differs from plain decode", w, t);
                cur = expected;
            }
            check_trunk_state(*bat_s[w], *ref_s[w]);
        }
    }

    // End-to-end single-lane non-finite isolation in verify_flash_dflash2_lanes (both batch_trunk R=4 and per-lane R=8).
    for (uint32_t budget : {4u, 16u}) {
        std::vector<std::unique_ptr<vf::Session>> bat_s;
        std::array<uint32_t, 2> curs{};
        vf::Session ref0(model, 128);
        uint32_t ref0_cur = 0;
        for (int w = 0; w < 2; ++w) {
            const auto prompt = make_prompt(prompt_len, static_cast<uint32_t>(8200 + budget + w));
            bat_s.push_back(std::make_unique<vf::Session>(model, 128));
            bat_s.back()->attach_flash_dflash2(dflash);
            vf::forward(*bat_s.back(), prompt, pos3.data(), {}, {}, vf::vocabulary, &curs[w], false);
            CHECK(vf::propose_flash_dflash2(*bat_s.back(), curs[w], prompt_len), "propose failed");
            if (w == 0) {
                vf::forward(ref0, prompt, pos3.data(), {}, {}, vf::vocabulary, &ref0_cur, false);
            }
        }
        // Poison lane 1's first linear layer recurrent state with qNaN to trigger non-finite logits.
        CHECK(bat_s[1]->layers[0].attention.recurrent.has_value(), "expected linear layer 0 recurrent state");
        bat_s[1]->layers[0].attention.recurrent = mx::full(
            bat_s[1]->layers[0].attention.recurrent->shape(),
            std::numeric_limits<float>::quiet_NaN(),
            bat_s[1]->layers[0].attention.recurrent->dtype());
        mx::eval(*bat_s[1]->layers[0].attention.recurrent);

        std::array<vf::DFlash2BatchLane, 2> blanes{{
            {bat_s[0].get(), curs[0], prompt_len, budget, {}},
            {bat_s[1].get(), curs[1], prompt_len, budget, {}},
        }};
        std::array<vf::DFlash2BatchStep, 2> bsteps{};
        char err[256]{};
        CHECK(vf_text_dflash2_verify_flash_batch(
                  blanes.data(), 2, vf::precision::exact, bsteps.data(), err, sizeof(err)) == 0,
              "non-finite isolation batch (budget=%u) failed: %s", budget, err);
        CHECK(!bsteps[0].nonfinite && bsteps[0].count >= 1,
              "clean lane 0 must commit cleanly alongside poisoned lane 1 (budget=%u)", budget);
        CHECK(bsteps[1].nonfinite && bsteps[1].count == 0 && !bat_s[1]->flash_dflash2->valid,
              "poisoned lane 1 must report nonfinite and invalidate (budget=%u)", budget);
        uint32_t cur = ref0_cur;
        for (uint32_t t = 0; t < bsteps[0].count; ++t) {
            const int32_t p3[3] = {prompt_len + static_cast<int>(t),
                                   prompt_len + static_cast<int>(t),
                                   prompt_len + static_cast<int>(t)};
            uint32_t expected = 0;
            vf::forward(ref0, {&cur, 1}, p3, {}, {}, vf::vocabulary, &expected, true);
            CHECK(bsteps[0].tokens[t] == expected,
                  "clean lane 0 token %u contaminated by lane 1 NaN (budget=%u)", t, budget);
            cur = expected;
        }
        check_trunk_state(*bat_s[0], ref0);
    }

    // Negative FFI checks: empty lanes, negative position on W=1, invalid sampling on W=1, CPU device.
    {
        vf::Session neg(model, 128);
        neg.attach_flash_dflash2(dflash);
        uint32_t cur = 0;
        const auto prompt = make_prompt(prompt_len, 8300);
        vf::forward(neg, prompt, pos3.data(), {}, {}, vf::vocabulary, &cur, false);
        CHECK(vf::propose_flash_dflash2(neg, cur, prompt_len), "propose failed");

        vf::DFlash2BatchStep step{};
        char err[256]{};
        CHECK(vf_text_dflash2_verify_flash_batch(nullptr, 0, vf::precision::exact, &step, err, sizeof(err)) != 0,
              "empty lanes must be rejected");

        vf::DFlash2BatchLane bad_pos{&neg, cur, -1, 8, {}};
        CHECK(vf_text_dflash2_verify_flash_batch(&bad_pos, 1, vf::precision::exact, &step, err, sizeof(err)) != 0,
              "negative position on W=1 must be rejected");

        vf::sampling::Params bad_sample{};
        bad_sample.temperature = -1.0f;
        vf::DFlash2BatchLane bad_sp{&neg, cur, prompt_len, 8, bad_sample};
        CHECK(vf_text_dflash2_verify_flash_batch(&bad_sp, 1, vf::precision::exact, &step, err, sizeof(err)) != 0,
              "invalid sampling on W=1 must be rejected");

        struct DeviceRestore {
            mx::Device prev = mx::default_device();
            ~DeviceRestore() { mx::set_default_device(prev); }
        } dev_guard;
        mx::set_default_device(mx::Device::cpu);
        vf::DFlash2BatchLane cpu_lane{&neg, cur, prompt_len, 8, {}};
        CHECK(vf_text_dflash2_verify_flash_batch(&cpu_lane, 1, vf::precision::exact, &step, err, sizeof(err)) != 0,
              "CPU device must be rejected by vf_text_dflash2_verify_flash_batch");
    }

    model.dflash2_model.reset();
    std::cout << "[PASS] test_flash_dflash2_lanes_e2e_parity_w1_to_w4\n";
}

void test_dflash2_batch_trunk_32row_and_16row_copy(
    vf::Model& model, const std::shared_ptr<DFlash2Model>& dflash) {
    struct CopyEnvGuard {
        std::optional<std::string> previous;
        CopyEnvGuard() {
            if (const char* value = std::getenv("VESPERFORGE_COPY_DRAFT")) {
                previous = value;
            }
            setenv("VESPERFORGE_COPY_DRAFT", "1", 1);
        }
        ~CopyEnvGuard() {
            if (previous) {
                setenv("VESPERFORGE_COPY_DRAFT", previous->c_str(), 1);
            } else {
                unsetenv("VESPERFORGE_COPY_DRAFT");
            }
        }
    } env_guard;

    model.dflash2_model = dflash;
    const auto run_prefill = [](vf::Session& s, std::span<const uint32_t> prompt) {
        const auto pos = positions(0, static_cast<int>(prompt.size()));
        uint32_t seed = 0;
        vf::forward(s, prompt, pos.data(), {}, {}, vf::vocabulary, &seed, false);
        return seed;
    };
    const auto run_plain = [](vf::Session& s, uint32_t tok, int pos_idx,
                              const vf::sampling::Params& sp = {}) {
        if (sp.temperature > 0.0f) {
            return vf::decode_dflash2_row(s, tok, pos_idx, sp, vf::vocabulary);
        }
        const auto pos = positions(pos_idx, 1);
        uint32_t next = 0;
        vf::forward(s, {&tok, 1}, pos.data(), {}, {}, vf::vocabulary, &next, true);
        return next;
    };

    // 1. HistoryCopyDraft::propose clamps to out.size()==7 without stack/buffer overflow.
    {
        const std::array<int32_t, 7> cont{301, 302, 303, 304, 305, 306, 307};
        const auto hist = repeated_history(cont);
        vf::HistoryCopyDraft copy;
        copy.restart(0);
        copy.append(hist);
        std::array<int32_t, 16> guarded{};
        guarded.fill(-999);
        const int n7 = copy.propose(301u, static_cast<int64_t>(hist.size()), 15,
                                    std::span<int32_t>(guarded.data(), 7),
                                    [](uint32_t) { return false; });
        CHECK(n7 == 7, "propose with out.size()==7 must return 7, got %d", n7);
        const std::array<int32_t, 7> exp7{302, 303, 304, 305, 306, 307, 2000};
        for (size_t i = 0; i < 7; ++i) {
            CHECK(guarded[i] == exp7[i], "clamped propose mismatch at %zu", i);
        }
        for (size_t i = 7; i < guarded.size(); ++i) {
            CHECK(guarded[i] == -999, "propose overwrote canary past out.size() at %zu", i);
        }
        std::array<int32_t, 15> full15{};
        const int n15 = copy.propose(301u, static_cast<int64_t>(hist.size()), 15, full15,
                                     [](uint32_t) { return false; });
        CHECK(n15 == 15, "propose with out.size()==15 must return 15, got %d", n15);
    }

    // 2. Invalid row counts in verify_flash_trunk_rows and verify_flash_trunk_lanes throw exact errors.
    {
        vf::Session s0(model, 128), s1(model, 128), s2(model, 128), s3(model, 128);
        const auto prompt = make_prompt(6, 9400);
        run_prefill(s0, prompt);
        run_prefill(s1, prompt);
        run_prefill(s2, prompt);
        run_prefill(s3, prompt);
        for (int bad_rows : {1, 3, 18}) {
            std::vector<uint32_t> bad_ids(static_cast<size_t>(bad_rows), 10u);
            bool threw = false;
            try {
                vf::verify_flash_trunk_rows(s0, bad_ids, 6, {});
            } catch (const std::invalid_argument& e) {
                threw = std::string_view(e.what()) ==
                    "Flash trunk verification needs an even row count in 2..16";
            }
            CHECK(threw, "verify_flash_trunk_rows(%d) must throw exact error", bad_rows);
        }
        FlashDFlash2TapBuffer taps(dflash->config, static_cast<int>(model.layers.size()));
        std::array<vf::Session*, 4> s4{&s0, &s1, &s2, &s3};
        std::array<int32_t, 4> p4{6, 6, 6, 6};
        std::array<vf::sampling::Params, 4> sp4{};
        for (auto [w, rpl] : std::array<std::pair<size_t, int>, 4>{{{1, 4}, {2, 3}, {2, 10}, {4, 10}}}) {
            std::vector<uint32_t> bad_ids(w * static_cast<size_t>(rpl), 10u);
            bool threw = false;
            try {
                vf::verify_flash_trunk_lanes(
                    std::span<vf::Session* const>(s4.data(), w), bad_ids,
                    std::span<const int32_t>(p4.data(), w), rpl, taps,
                    std::span<const vf::sampling::Params>(sp4.data(), w));
            } catch (const std::invalid_argument& e) {
                threw = std::string_view(e.what()) ==
                    "invalid Flash trunk batch verification dimensions";
            }
            CHECK(threw, "verify_flash_trunk_lanes(w=%zu, rpl=%d) must throw exact error", w, rpl);
        }
    }

    // 3. W=1 HistoryCopyDraft 16-row (plus rem=12, rem=10, all-accept & mid-mismatch rollback) 0-bit parity.
    {
        const std::array<int32_t, 7> cont{301, 302, 303, 304, 305, 306, 307};
        const auto prompt = repeated_history(cont);
        const int prompt_len = static_cast<int>(prompt.size());
        constexpr uint32_t known_anchor = 301u;

        // Precompute 16 oracle tokens starting from known_anchor at prompt_len.
        vf::Session oracle_sess(model, 256);
        run_prefill(oracle_sess, prompt);
        std::vector<uint32_t> oracle(16);
        uint32_t cur = known_anchor;
        for (int i = 0; i < 16; ++i) {
            cur = run_plain(oracle_sess, cur, prompt_len + i);
            oracle[static_cast<size_t>(i)] = cur;
        }

        // 3a. Dynamic budgets 16, 12, 10 from natural 15-draft HistoryCopyDraft proposal.
        for (int rem : {16, 12, 10}) {
            vf::Session subj(model, 256);
            vf::Session ref(model, 256);
            subj.attach_flash_dflash2(dflash);
            run_prefill(subj, prompt);
            run_prefill(ref, prompt);
            CHECK(vf::propose_flash_dflash2(subj, known_anchor, prompt_len),
                  "propose_flash_dflash2 failed for rem=%d", rem);
            CHECK(subj.flash_dflash2->pending_from_copy &&
                  subj.flash_dflash2->pending_draft.size() == 15,
                  "expected 15 copy drafts for rem=%d", rem);
            std::vector<uint32_t> committed;
            vf::verify_flash_dflash2_step(subj, known_anchor, prompt_len, rem, committed);
            CHECK(!committed.empty() && static_cast<int>(committed.size()) <= rem,
                  "invalid committed size for rem=%d", rem);
            uint64_t copy_stats[4]{};
            vf_history_copy_stats(&subj, copy_stats);
            CHECK(copy_stats[0] == 1 && copy_stats[1] == static_cast<uint64_t>(rem - 1),
                  "rem=%d must verify %d copy drafts, got %llu", rem, rem - 1,
                  static_cast<unsigned long long>(copy_stats[1]));
            uint32_t rtok = known_anchor;
            for (size_t i = 0; i < committed.size(); ++i) {
                rtok = run_plain(ref, rtok, prompt_len + static_cast<int>(i));
                CHECK(committed[i] == rtok, "rem=%d token %zu mismatch", rem, i);
            }
            check_trunk_state(subj, ref);
        }

        // 3b. Full 16-row accept and mid-mismatch rollback (5 matches + mismatch at slot 5 -> commit 6).
        for (bool mid_mismatch : {false, true}) {
            vf::Session subj(model, 256);
            vf::Session ref(model, 256);
            subj.attach_flash_dflash2(dflash);
            run_prefill(subj, prompt);
            run_prefill(ref, prompt);
            std::vector<uint32_t> draft(oracle.begin(), oracle.begin() + 15);
            if (mid_mismatch) {
                draft[5] = (draft[5] + 1u) % static_cast<uint32_t>(vf::vocabulary);
                if (draft[5] == eos_token) draft[5] = (draft[5] + 1u) % static_cast<uint32_t>(vf::vocabulary);
            }
            subj.flash_dflash2->pending_draft = draft;
            subj.flash_dflash2->pending_position = prompt_len;
            subj.flash_dflash2->pending_from_copy = true;
            std::vector<uint32_t> committed;
            vf::verify_flash_dflash2_step(subj, known_anchor, prompt_len, 16, committed);
            const size_t expected_count = mid_mismatch ? 6u : 16u;
            CHECK(committed.size() == expected_count,
                  "16-row copy (mid_mismatch=%d) expected %zu commits, got %zu",
                  int(mid_mismatch), expected_count, committed.size());
            uint32_t rtok = known_anchor;
            for (size_t i = 0; i < committed.size(); ++i) {
                rtok = run_plain(ref, rtok, prompt_len + static_cast<int>(i));
                CHECK(committed[i] == rtok,
                      "16-row copy (mid_mismatch=%d) token %zu mismatch", int(mid_mismatch), i);
            }
            check_trunk_state(subj, ref);
        }

        // 4. width==1 verify_flash_dflash2_lanes must cap budget to 8 (no silent truncation or KV desync).
        {
            vf::Session subj(model, 256);
            vf::Session ref(model, 256);
            subj.attach_flash_dflash2(dflash);
            run_prefill(subj, prompt);
            run_prefill(ref, prompt);
            subj.flash_dflash2->pending_draft.assign(oracle.begin(), oracle.begin() + 15);
            subj.flash_dflash2->pending_position = prompt_len;
            subj.flash_dflash2->pending_from_copy = true;
            vf::DFlash2BatchLane lane{&subj, known_anchor, prompt_len, 16u, {}};
            vf::DFlash2BatchStep step{};
            char err[256]{};
            CHECK(vf_text_dflash2_verify_flash_batch(
                      &lane, 1, vf::precision::exact, &step, err, sizeof(err)) == 0,
                  "W=1 lanes batch failed: %s", err);
            CHECK(!step.nonfinite && step.count == 8u,
                  "W=1 lanes batch must cap to 8 commits, got %u", step.count);
            uint32_t rtok = known_anchor;
            for (uint32_t i = 0; i < step.count; ++i) {
                rtok = run_plain(ref, rtok, prompt_len + static_cast<int>(i));
                CHECK(step.tokens[i] == rtok, "W=1 lanes token %u mismatch", i);
            }
            check_trunk_state(subj, ref);
        }
    }

    // 5. W=2/3/4 x R=8 (16/24/32 rows) batch_trunk end-to-end 0-bit parity:
    //    greedy, sampled, mid-block rollback, and non-finite isolation.
    {
        const int prompt_len = 8;
        for (int W : {2, 3, 4}) {
            for (bool sampled : {false, true}) {
                std::vector<std::unique_ptr<vf::Session>> bat_s, ref_s;
                std::vector<uint32_t> curs(static_cast<size_t>(W));
                std::vector<vf::sampling::Params> sps(static_cast<size_t>(W));
                for (int w = 0; w < W; ++w) {
                    const auto prompt = make_prompt(prompt_len, static_cast<uint32_t>(9500 + W * 20 + w));
                    bat_s.push_back(std::make_unique<vf::Session>(model, 128));
                    ref_s.push_back(std::make_unique<vf::Session>(model, 128));
                    bat_s.back()->attach_flash_dflash2(dflash);
                    curs[static_cast<size_t>(w)] = run_prefill(*bat_s.back(), prompt);
                    const uint32_t rseed = run_prefill(*ref_s.back(), prompt);
                    CHECK(curs[static_cast<size_t>(w)] == rseed, "seed mismatch W=%d w=%d", W, w);
                    if (sampled) {
                        sps[static_cast<size_t>(w)].temperature = 0.7f;
                        sps[static_cast<size_t>(w)].top_k = 16;
                        sps[static_cast<size_t>(w)].seed = static_cast<uint64_t>(100 + w);
                        sps[static_cast<size_t>(w)].abs_pos = static_cast<uint64_t>(prompt_len + 1);
                    }
                    // Precompute 7 oracle tokens for lane 0 (full accept) and force a rollback on lane 1.
                    vf::Session probe(model, 128);
                    uint32_t pcur = run_prefill(probe, prompt);
                    std::vector<uint32_t> draft(7);
                    for (int t = 0; t < 7; ++t) {
                        auto tsp = sps[static_cast<size_t>(w)];
                        tsp.abs_pos = static_cast<uint64_t>(prompt_len + t + 1);
                        pcur = run_plain(probe, pcur, prompt_len + t, tsp);
                        draft[static_cast<size_t>(t)] = pcur;
                    }
                    if (w == 1) {
                        draft[2] = (draft[2] + 1u) % static_cast<uint32_t>(vf::vocabulary);
                    }
                    bat_s.back()->flash_dflash2->pending_draft = std::move(draft);
                    bat_s.back()->flash_dflash2->pending_position = prompt_len;
                    bat_s.back()->flash_dflash2->pending_from_copy = false;
                }
                std::vector<vf::DFlash2BatchLane> blanes;
                for (int w = 0; w < W; ++w) {
                    blanes.push_back({bat_s[static_cast<size_t>(w)].get(), curs[static_cast<size_t>(w)],
                                      prompt_len, 8u, sps[static_cast<size_t>(w)]});
                }
                std::vector<vf::DFlash2BatchStep> bsteps(static_cast<size_t>(W));
                char err[256]{};
                const uint64_t readouts_before = vf::verify_device_readouts;
                CHECK(vf_text_dflash2_verify_flash_batch(
                          blanes.data(), blanes.size(), vf::precision::exact,
                          bsteps.data(), err, sizeof(err)) == 0,
                      "batch_trunk W=%d sampled=%d failed: %s", W, int(sampled), err);
                CHECK(vf::verify_device_readouts == readouts_before + 1,
                      "W=%d x R=8 must use single batch_trunk dispatch (delta=%llu)", W,
                      static_cast<unsigned long long>(vf::verify_device_readouts - readouts_before));
                CHECK(bsteps[0].count == 8u && bsteps[1].count == 3u,
                      "W=%d sampled=%d expected lane0=8 lane1=3, got %u and %u",
                      W, int(sampled), bsteps[0].count, bsteps[1].count);
                for (int w = 0; w < W; ++w) {
                    uint32_t rtok = curs[static_cast<size_t>(w)];
                    for (uint32_t t = 0; t < bsteps[static_cast<size_t>(w)].count; ++t) {
                        auto tsp = sps[static_cast<size_t>(w)];
                        tsp.abs_pos = static_cast<uint64_t>(prompt_len + static_cast<int>(t) + 1);
                        rtok = run_plain(*ref_s[static_cast<size_t>(w)], rtok,
                                         prompt_len + static_cast<int>(t), tsp);
                        CHECK(bsteps[static_cast<size_t>(w)].tokens[t] == rtok,
                              "batch_trunk W=%d sampled=%d lane=%d tok=%u mismatch",
                              W, int(sampled), w, t);
                    }
                    check_trunk_state(*bat_s[static_cast<size_t>(w)], *ref_s[static_cast<size_t>(w)]);
                }
            }
        }

        // Non-finite isolation at W=4 x R=8 (32 rows).
        {
            std::vector<std::unique_ptr<vf::Session>> bat_s, ref_s;
            std::array<uint32_t, 4> curs{};
            for (int w = 0; w < 4; ++w) {
                const auto prompt = make_prompt(prompt_len, static_cast<uint32_t>(9700 + w));
                bat_s.push_back(std::make_unique<vf::Session>(model, 128));
                ref_s.push_back(std::make_unique<vf::Session>(model, 128));
                bat_s.back()->attach_flash_dflash2(dflash);
                curs[static_cast<size_t>(w)] = run_prefill(*bat_s.back(), prompt);
                run_prefill(*ref_s.back(), prompt);
                CHECK(vf::propose_flash_dflash2(*bat_s.back(), curs[static_cast<size_t>(w)], prompt_len),
                      "non-finite 32-row propose failed");
            }
            bat_s[2]->layers[0].attention.recurrent = mx::full(
                bat_s[2]->layers[0].attention.recurrent->shape(),
                std::numeric_limits<float>::quiet_NaN(),
                bat_s[2]->layers[0].attention.recurrent->dtype());
            mx::eval(*bat_s[2]->layers[0].attention.recurrent);
            std::array<vf::DFlash2BatchLane, 4> blanes{{
                {bat_s[0].get(), curs[0], prompt_len, 8u, {}},
                {bat_s[1].get(), curs[1], prompt_len, 8u, {}},
                {bat_s[2].get(), curs[2], prompt_len, 8u, {}},
                {bat_s[3].get(), curs[3], prompt_len, 8u, {}},
            }};
            std::array<vf::DFlash2BatchStep, 4> bsteps{};
            char err[256]{};
            const uint64_t readouts_before = vf::verify_device_readouts;
            CHECK(vf_text_dflash2_verify_flash_batch(
                      blanes.data(), 4, vf::precision::exact, bsteps.data(), err, sizeof(err)) == 0,
                  "W=4 x R=8 non-finite isolation failed: %s", err);
            CHECK(vf::verify_device_readouts == readouts_before + 1,
                  "W=4 x R=8 non-finite isolation must use single batch_trunk dispatch");
            CHECK(bsteps[2].nonfinite && bsteps[2].count == 0 && !bat_s[2]->flash_dflash2->valid,
                  "poisoned lane 2 must report nonfinite");
            for (int w : {0, 1, 3}) {
                CHECK(!bsteps[static_cast<size_t>(w)].nonfinite && bsteps[static_cast<size_t>(w)].count >= 1,
                      "clean lane %d must succeed alongside poisoned lane 2", w);
                uint32_t rtok = curs[static_cast<size_t>(w)];
                for (uint32_t t = 0; t < bsteps[static_cast<size_t>(w)].count; ++t) {
                    rtok = run_plain(*ref_s[static_cast<size_t>(w)], rtok,
                                     prompt_len + static_cast<int>(t));
                    CHECK(bsteps[static_cast<size_t>(w)].tokens[t] == rtok,
                          "clean lane %d tok %u contaminated", w, t);
                }
                check_trunk_state(*bat_s[static_cast<size_t>(w)], *ref_s[static_cast<size_t>(w)]);
            }
        }
    }

    // 6. W=4 short-copy isolation:
    //    (a) Short copy (< 8 rows) falls back to DFlash2 keeping uniform 8 rows -> 32-row batch_trunk.
    //    (b) Long copy (15 tokens available) clamps to 7 drafts (8 rows) -> 32-row batch_trunk.
    for (bool short_copy : {true, false}) {
        std::vector<std::unique_ptr<vf::Session>> ss;
        std::array<uint32_t, 4> curs{};
        std::array<int32_t, 4> poss{};
        for (int w = 0; w < 4; ++w) {
            const auto prompt = make_prompt(8, static_cast<uint32_t>(9800 + (short_copy ? 0 : 10) + w));
            ss.push_back(std::make_unique<vf::Session>(model, 256));
            ss.back()->attach_flash_dflash2(dflash);
            curs[static_cast<size_t>(w)] = run_prefill(*ss.back(), prompt);
            poss[static_cast<size_t>(w)] = 8;
            CHECK(vf::propose_flash_dflash2(*ss.back(), curs[static_cast<size_t>(w)], 8),
                  "W=4 copy isolation initial propose failed");
        }
        // Compute what lane 0 will commit on step 1 (using a 1-token mismatch so count == 1).
        vf::Session probe(model, 256);
        const auto p0 = make_prompt(8, static_cast<uint32_t>(9800 + (short_copy ? 0 : 10)));
        const uint32_t p0_seed = run_prefill(probe, p0);
        const uint32_t next_anchor0 = run_plain(probe, p0_seed, 8);
        // Force mismatch on draft[0] so lane 0 commits exactly 1 token (next_anchor0 at next_pos = 9).
        ss[0]->flash_dflash2->pending_draft[0] = (next_anchor0 + 1u) % static_cast<uint32_t>(vf::vocabulary);
        // Construct lane 0's history_copy so that after appending {p0_seed} (length becomes next_pos=9),
        // querying next_anchor0 at position 9 finds either a 3-token match (followed by eos) or a 15-token match.
        std::vector<uint32_t> span(24);
        for (size_t i = 0; i < span.size(); ++i) span[i] = 1100u + static_cast<uint32_t>(i);
        std::vector<uint32_t> hist = span;
        hist.push_back(next_anchor0);
        if (short_copy) {
            ss[0]->stop_ids.push_back(eos_token);
            hist.insert(hist.end(), {401u, 402u, 403u, eos_token});
        } else {
            for (uint32_t k = 0; k < 15; ++k) hist.push_back(500u + k);
        }
        hist.insert(hist.end(), span.begin(), span.end());
        // `restore` sets base_ = position - kept.size(); next append adds 1 token (p0_seed)
        // which should be the last token of `span`, so pop the last element of `span` and let `p0_seed` be it!
        hist.pop_back();
        // Make sure the first occurrence also ends with p0_seed at the end of `span`.
        hist[23] = p0_seed;
        ss[0]->history_copy->restore(hist, 8);

        std::array<vf::DFlash2BatchLane, 4> blanes1{{
            {ss[0].get(), curs[0], 8, 16u, {}},
            {ss[1].get(), curs[1], 8, 16u, {}},
            {ss[2].get(), curs[2], 8, 16u, {}},
            {ss[3].get(), curs[3], 8, 16u, {}},
        }};
        std::array<vf::DFlash2BatchStep, 4> bsteps1{};
        char err[256]{};
        CHECK(vf_text_dflash2_verify_flash_batch(
                  blanes1.data(), 4, vf::precision::exact, bsteps1.data(), err, sizeof(err)) == 0,
              "W=4 copy isolation step 1 (short_copy=%d) failed: %s", int(short_copy), err);
        CHECK(bsteps1[0].count == 1u && bsteps1[0].tokens[0] == next_anchor0,
              "W=4 copy isolation step 1 lane 0 commit mismatch");
        if (short_copy) {
            CHECK(!ss[0]->flash_dflash2->pending_from_copy &&
                  ss[0]->flash_dflash2->pending_draft.size() == 7u,
                  "short-copy fallback must yield to 7-draft DFlash2 (from_copy=%d size=%zu stopped=%d armed=%d)",
                  int(ss[0]->flash_dflash2->pending_from_copy),
                  ss[0]->flash_dflash2->pending_draft.size(),
                  int(bsteps1[0].stopped), int(bsteps1[0].next_armed));
        } else {
            CHECK(ss[0]->flash_dflash2->pending_from_copy &&
                  ss[0]->flash_dflash2->pending_draft.size() == 7u,
                  "W=4 long copy must clamp to 7 drafts (8 rows) (from_copy=%d size=%zu stopped=%d armed=%d)",
                  int(ss[0]->flash_dflash2->pending_from_copy),
                  ss[0]->flash_dflash2->pending_draft.size(),
                  int(bsteps1[0].stopped), int(bsteps1[0].next_armed));
        }
        // Step 2 must hit single 32-row batch_trunk dispatch!
        std::array<vf::DFlash2BatchLane, 4> blanes2{};
        for (size_t w = 0; w < 4; ++w) {
            const uint32_t c = bsteps1[w].count;
            blanes2[w] = {ss[w].get(), bsteps1[w].tokens[c - 1], 8 + static_cast<int32_t>(c), 16u, {}};
        }
        std::array<vf::DFlash2BatchStep, 4> bsteps2{};
        const uint64_t readouts_before = vf::verify_device_readouts;
        CHECK(vf_text_dflash2_verify_flash_batch(
                  blanes2.data(), 4, vf::precision::exact, bsteps2.data(), err, sizeof(err)) == 0,
              "W=4 copy isolation step 2 (short_copy=%d) failed: %s", int(short_copy), err);
        CHECK(vf::verify_device_readouts == readouts_before + 1,
              "W=4 copy isolation step 2 (short_copy=%d) must hit single 32-row batch_trunk dispatch", int(short_copy));
    }

    // 7. Legacy C caller with 8-slot output buffer (remaining_budget=16, out_capacity=8)
    //    must clamp before committing (no post-commit error, no buffer overflow, resumable).
    {
        const std::array<int32_t, 7> cont{301, 302, 303, 304, 305, 306, 307};
        const auto prompt = repeated_history(cont);
        const int prompt_len = static_cast<int>(prompt.size());
        constexpr uint32_t known_anchor = 301u;

        vf::Session oracle_sess(model, 256);
        run_prefill(oracle_sess, prompt);
        std::vector<uint32_t> oracle(16);
        uint32_t cur = known_anchor;
        for (int i = 0; i < 16; ++i) {
            cur = run_plain(oracle_sess, cur, prompt_len + i);
            oracle[static_cast<size_t>(i)] = cur;
        }

        vf::Session subj(model, 256);
        vf::Session ref(model, 256);
        subj.attach_flash_dflash2(dflash);
        run_prefill(subj, prompt);
        run_prefill(ref, prompt);
        subj.flash_dflash2->pending_draft.assign(oracle.begin(), oracle.begin() + 15);
        subj.flash_dflash2->pending_position = prompt_len;
        subj.flash_dflash2->pending_from_copy = true;

        vf::sampling::Params sp{};
        char err[256]{};
        size_t out_count = 0;
        bool next_armed = false;
        bool stopped = false;

        // out_capacity == 0 must fail before any state change.
        std::array<uint32_t, 16> out_buf{};
        out_buf.fill(0xDEADBEEFu);
        CHECK(vf_text_session_dflash2_verify_step(
                  &subj, known_anchor, prompt_len, 16u, vf::precision::exact, &sp,
                  out_buf.data(), 0, &out_count, &next_armed, &stopped, err, sizeof(err)) != 0,
              "out_capacity=0 must be rejected before committing");
        check_trunk_state(subj, ref);

        // remaining_budget=16 with out_capacity=8 must succeed, commit <=8, and not touch canary slots.
        CHECK(vf_text_session_dflash2_verify_step(
                  &subj, known_anchor, prompt_len, 16u, vf::precision::exact, &sp,
                  out_buf.data(), 8, &out_count, &next_armed, &stopped, err, sizeof(err)) == 0,
              "8-slot C caller with 15 copy drafts failed: %s", err);
        CHECK(out_count == 8u, "8-slot C caller expected 8 commits, got %zu", out_count);
        for (size_t i = 8; i < out_buf.size(); ++i) {
            CHECK(out_buf[i] == 0xDEADBEEFu, "8-slot C caller overwrote canary at %zu", i);
        }
        uint32_t rtok = known_anchor;
        for (size_t i = 0; i < out_count; ++i) {
            rtok = run_plain(ref, rtok, prompt_len + static_cast<int>(i));
            CHECK(out_buf[i] == rtok, "8-slot C caller token %zu mismatch", i);
        }
        check_trunk_state(subj, ref);

        // Follow-up step must continue cleanly from prompt_len + 8.
        std::array<uint32_t, 8> out_buf2{};
        size_t out_count2 = 0;
        CHECK(vf_text_session_dflash2_verify_step(
                  &subj, out_buf[7], prompt_len + 8, 8u, vf::precision::exact, &sp,
                  out_buf2.data(), 8, &out_count2, &next_armed, &stopped, err, sizeof(err)) == 0,
              "8-slot C caller follow-up step failed: %s", err);
        CHECK(out_count2 >= 1u && out_count2 <= 8u, "follow-up commit count out of range: %zu", out_count2);
        for (size_t i = 0; i < out_count2; ++i) {
            rtok = run_plain(ref, rtok, prompt_len + 8 + static_cast<int>(i));
            CHECK(out_buf2[i] == rtok, "8-slot C caller follow-up token %zu mismatch", i);
        }
        check_trunk_state(subj, ref);
    }

    // 8. W=4 x 8 (M=32) batch_trunk exact 0-ULP logits+cache AND authorized c_verify_nax_qmv hit
    //    plus negative tests for unauthorized plans.
    {
        const int prompt_len = 8;
        std::vector<std::unique_ptr<vf::Session>> exact_s, ref_s, nax_s;
        std::array<uint32_t, 4> curs{};
        for (int w = 0; w < 4; ++w) {
            const auto prompt = make_prompt(prompt_len, static_cast<uint32_t>(9900 + w));
            exact_s.push_back(std::make_unique<vf::Session>(model, 128));
            ref_s.push_back(std::make_unique<vf::Session>(model, 128));
            nax_s.push_back(std::make_unique<vf::Session>(model, 128));
            exact_s.back()->attach_flash_dflash2(dflash);
            nax_s.back()->attach_flash_dflash2(dflash);
            curs[static_cast<size_t>(w)] = run_prefill(*exact_s.back(), prompt);
            CHECK(run_prefill(*ref_s.back(), prompt) == curs[static_cast<size_t>(w)], "exact/ref seed mismatch");
            CHECK(run_prefill(*nax_s.back(), prompt) == curs[static_cast<size_t>(w)], "nax seed mismatch");
            CHECK(vf::propose_flash_dflash2(*exact_s.back(), curs[static_cast<size_t>(w)], prompt_len),
                  "exact 32-row propose failed");
            nax_s.back()->flash_dflash2->pending_draft = exact_s.back()->flash_dflash2->pending_draft;
            nax_s.back()->flash_dflash2->pending_position = prompt_len;
            nax_s.back()->flash_dflash2->pending_from_copy = false;
        }

        // (a) Exact 32-row batch_trunk: 0-ULP post-step logits + trunk caches against plain decode,
        //     and zero nax_verify_qmv wide_calls.
        std::array<vf::DFlash2BatchLane, 4> exact_lanes{{
            {exact_s[0].get(), curs[0], prompt_len, 8u, {}},
            {exact_s[1].get(), curs[1], prompt_len, 8u, {}},
            {exact_s[2].get(), curs[2], prompt_len, 8u, {}},
            {exact_s[3].get(), curs[3], prompt_len, 8u, {}},
        }};
        std::array<vf::DFlash2BatchStep, 4> exact_steps{};
        char err[256]{};
        const uint64_t wide_before_exact = vf::nax_verify_qmv::wide_calls;
        const uint64_t readouts_before_exact = vf::verify_device_readouts;
        CHECK(vf_text_dflash2_verify_flash_batch(
                  exact_lanes.data(), 4, vf::precision::exact, exact_steps.data(), err, sizeof(err)) == 0,
              "exact W=4x8 batch_trunk failed: %s", err);
        CHECK(vf::verify_device_readouts == readouts_before_exact + 1,
              "exact W=4x8 must use single batch_trunk dispatch");
        CHECK(vf::nax_verify_qmv::wide_calls == wide_before_exact,
              "exact plan must not invoke nax_verify_qmv");
        for (int w = 0; w < 4; ++w) {
            uint32_t rtok = curs[static_cast<size_t>(w)];
            const uint32_t cnt = exact_steps[static_cast<size_t>(w)].count;
            CHECK(cnt >= 1u, "exact lane %d committed 0 tokens", w);
            for (uint32_t t = 0; t < cnt; ++t) {
                rtok = run_plain(*ref_s[static_cast<size_t>(w)], rtok, prompt_len + static_cast<int>(t));
                CHECK(exact_steps[static_cast<size_t>(w)].tokens[t] == rtok,
                      "exact W=4x8 lane %d token %u mismatch", w, t);
            }
            check_trunk_state(*exact_s[static_cast<size_t>(w)], *ref_s[static_cast<size_t>(w)]);
            // Compare full vocabulary logits on the next decode step at strict 0-ULP!
            const int32_t next_p = prompt_len + static_cast<int>(cnt);
            const auto next_pos = positions(next_p, 1);
            std::vector<float> exact_logits(static_cast<size_t>(vf::vocabulary), 0.0f);
            std::vector<float> ref_logits(static_cast<size_t>(vf::vocabulary), 0.0f);
            uint32_t etok = 0, ptok = 0;
            vf::forward(*exact_s[static_cast<size_t>(w)], {&rtok, 1}, next_pos.data(),
                        {}, exact_logits, vf::vocabulary, &etok, true);
            vf::forward(*ref_s[static_cast<size_t>(w)], {&rtok, 1}, next_pos.data(),
                        {}, ref_logits, vf::vocabulary, &ptok, true);
            CHECK(etok == ptok &&
                  std::memcmp(exact_logits.data(), ref_logits.data(),
                              exact_logits.size() * sizeof(float)) == 0,
                  "exact W=4x8 lane %d post-step logits differ from row-by-row reference", w);
        }

        // (b) Authorized c_verify_nax_qmv candidate plan on W=4x8 (M=32) hits nax_verify_qmv::wide_calls.
        std::array<vf::DFlash2BatchLane, 4> nax_lanes{{
            {nax_s[0].get(), curs[0], prompt_len, 8u, {}},
            {nax_s[1].get(), curs[1], prompt_len, 8u, {}},
            {nax_s[2].get(), curs[2], prompt_len, 8u, {}},
            {nax_s[3].get(), curs[3], prompt_len, 8u, {}},
        }};
        std::array<vf::DFlash2BatchStep, 4> nax_steps{};
        // Negative checks: unauthorized plans and sampled c_verify_nax_qmv must be rejected.
        for (uint32_t bad_plan : {vf::precision::c_verify_nax_sdpa,
                                  vf::precision::c_qwen_dflash_qmm,
                                  1u << 2}) {
            CHECK(vf_text_dflash2_verify_flash_batch(
                      nax_lanes.data(), 4, bad_plan, nax_steps.data(), err, sizeof(err)) != 0,
                  "unauthorized plan 0x%x must be rejected", bad_plan);
        }
        {
            auto sampled_lanes = nax_lanes;
            sampled_lanes[0].sample.temperature = 0.7f;
            CHECK(vf_text_dflash2_verify_flash_batch(
                      sampled_lanes.data(), 4, vf::precision::c_verify_nax_qmv,
                      nax_steps.data(), err, sizeof(err)) != 0,
                  "sampled c_verify_nax_qmv must be rejected");
        }
        const uint64_t wide_before_nax = vf::nax_verify_qmv::wide_calls;
        const uint64_t readouts_before_nax = vf::verify_device_readouts;
        CHECK(vf_text_dflash2_verify_flash_batch(
                  nax_lanes.data(), 4, vf::precision::c_verify_nax_qmv,
                  nax_steps.data(), err, sizeof(err)) == 0,
              "authorized c_verify_nax_qmv W=4x8 failed: %s", err);
        CHECK(vf::verify_device_readouts == readouts_before_nax + 1,
              "c_verify_nax_qmv W=4x8 must use single batch_trunk dispatch");
        if (vf::nax_verify_qmv::available()) {
            CHECK(vf::nax_verify_qmv::wide_calls > wide_before_nax,
                  "c_verify_nax_qmv W=4x8 must hit nax_verify_qmv::wide_calls on NAX GPU");
        }
        for (int w = 0; w < 4; ++w) {
            CHECK(!nax_steps[static_cast<size_t>(w)].nonfinite &&
                  nax_steps[static_cast<size_t>(w)].count >= 1u,
                  "c_verify_nax_qmv W=4x8 lane %d failed", w);
        }
    }

    // 9. W=2 near draft context limit (4 positions left, block=8, 3-token short copy):
    //    must preserve the 3 copy drafts and next_armed==true instead of dropping them.
    {
        // Build a synthetic draft model with small max_position_embeddings so next_pos + 8 > max_pos.
        constexpr int small_max_pos = 14;
        auto small_cfg = make_synthetic_dflash2_config(
            qwen4_geo.hidden, 2, 8, 2048, vf::vocabulary, {0, 1, 2});
        small_cfg.max_position_embeddings = small_max_pos;
        auto small_dflash = std::make_shared<DFlash2Model>(
            DFlash2Model::load(small_cfg, make_synthetic_dflash2_tensors(small_cfg, 9250), DraftQuant::Q4));
        model.dflash2_model = small_dflash;

        const int prompt_len = 8;
        std::vector<std::unique_ptr<vf::Session>> ss;
        std::array<uint32_t, 2> curs{};
        for (int w = 0; w < 2; ++w) {
            const auto prompt = make_prompt(prompt_len, static_cast<uint32_t>(9950 + w));
            ss.push_back(std::make_unique<vf::Session>(model, 128));
            ss.back()->attach_flash_dflash2(small_dflash);
            curs[static_cast<size_t>(w)] = run_prefill(*ss.back(), prompt);
            // Set 1-draft pending block so step verifies 2 rows per lane (W=2 x R=2).
            ss.back()->flash_dflash2->pending_draft = {123u};
            ss.back()->flash_dflash2->pending_position = prompt_len;
            ss.back()->flash_dflash2->pending_from_copy = false;
        }
        // Compute lane 0's 2-row full accept so next_pos = 8 + 2 = 10 -> 4 positions left before 14!
        vf::Session probe(model, 128);
        const auto p0 = make_prompt(prompt_len, 9950);
        const uint32_t p0_seed = run_prefill(probe, p0);
        const uint32_t tok1 = run_plain(probe, p0_seed, 8);
        const uint32_t tok2 = run_plain(probe, tok1, 9);
        ss[0]->flash_dflash2->pending_draft = {tok1};
        ss[0]->stop_ids.push_back(eos_token);
        // Build history_copy so that after appending {p0_seed, tok1} (pos becomes 10),
        // querying tok2 at pos=10 yields exactly 3 copy tokens {401, 402, 403} (stopped by eos).
        std::vector<uint32_t> span(24);
        for (size_t i = 0; i < span.size(); ++i) span[i] = 1200u + static_cast<uint32_t>(i);
        span[22] = p0_seed;
        span[23] = tok1;
        std::vector<uint32_t> hist = span;
        hist.push_back(tok2);
        hist.insert(hist.end(), {401u, 402u, 403u, eos_token});
        hist.insert(hist.end(), span.begin(), span.end() - 2);
        ss[0]->history_copy->restore(hist, prompt_len);

        std::array<vf::DFlash2BatchLane, 2> blanes{{
            {ss[0].get(), curs[0], prompt_len, 6u, {}},
            {ss[1].get(), curs[1], prompt_len, 6u, {}},
        }};
        std::array<vf::DFlash2BatchStep, 2> bsteps{};
        char err[256]{};
        CHECK(vf_text_dflash2_verify_flash_batch(
                  blanes.data(), 2, vf::precision::exact, bsteps.data(), err, sizeof(err)) == 0,
              "W=2 near-context-end short copy failed: %s", err);
        CHECK(bsteps[0].count == 2u && bsteps[0].tokens[1] == tok2,
              "W=2 near-context-end lane 0 commit mismatch");
        CHECK(bsteps[0].next_armed &&
              ss[0]->flash_dflash2->pending_from_copy &&
              ss[0]->flash_dflash2->pending_draft == std::vector<uint32_t>({401u, 402u, 403u}),
              "W=2 near-context-end must preserve 3-token short copy draft (armed=%d from_copy=%d size=%zu)",
              int(bsteps[0].next_armed), int(ss[0]->flash_dflash2->pending_from_copy),
              ss[0]->flash_dflash2->pending_draft.size());
    }

    // 10. Real model NAX QMV capability probe on Flash/Qwen4 (qualified vs CPU vs non-quantized vs no draft).
    {
        model.dflash2_model = dflash;
        CHECK(vf_text_model_has_qwen27_dflash2_nax_qmv(&model) == vf::nax_verify_qmv::available(),
              "qualified Flash/Qwen4 + Q4 DFlash2 must match nax_verify_qmv::available()");
        {
            struct DeviceRestore {
                mx::Device prev = mx::default_device();
                ~DeviceRestore() { mx::set_default_device(prev); }
            } dev_guard;
            mx::set_default_device(mx::Device::cpu);
            CHECK(!vf_text_model_has_qwen27_dflash2_nax_qmv(&model),
                  "CPU device must report false for NAX QMV capability");
        }
        model.dflash2_model.reset();
        CHECK(!vf_text_model_has_qwen27_dflash2_nax_qmv(&model),
              "model without external DFlash2 must report false for NAX QMV capability");
        // Model without any affine quantized projections must report false.
        vf::Model dense_only(false, false);
        dense_only.dflash2_model = dflash;
        dense_only.layers.push_back({"model.layers.0", true, false});
        CHECK(!vf_text_model_has_qwen27_dflash2_nax_qmv(&dense_only),
              "non-quantized Flash/Qwen4 model must report false for NAX QMV capability");
        // Split linear-attention layout with only in_proj_qkv affine Q4 (rest BF16) keeps qkv exact.
        vf::Model split_linear_qkv(false, false);
        split_linear_qkv.dflash2_model = dflash;
        split_linear_qkv.layers.push_back({"model.layers.0", true, false});
        affine(split_linear_qkv.weights, "model.layers.0.linear_attn.in_proj_qkv",
               {128, 128}, 64, 4, 9991);
        CHECK(!vf_text_model_has_qwen27_dflash2_nax_qmv(&split_linear_qkv),
              "split linear-attention affine Q4 in_proj_qkv alone must return false");
        // Split linear-attention layout with affine Q4 in_proj_z or out_proj admits NAX QMV.
        vf::Model split_linear_z(false, false);
        split_linear_z.dflash2_model = dflash;
        split_linear_z.layers.push_back({"model.layers.0", true, false});
        affine(split_linear_z.weights, "model.layers.0.linear_attn.in_proj_z",
               {128, 128}, 64, 4, 9992);
        CHECK(vf_text_model_has_qwen27_dflash2_nax_qmv(&split_linear_z) ==
                  vf::nax_verify_qmv::available(),
              "split linear-attention affine Q4 in_proj_z must match nax_verify_qmv::available()");
        vf::Model split_linear_out(false, false);
        split_linear_out.dflash2_model = dflash;
        split_linear_out.layers.push_back({"model.layers.0", true, false});
        affine(split_linear_out.weights, "model.layers.0.linear_attn.out_proj",
               {128, 128}, 64, 4, 9993);
        CHECK(vf_text_model_has_qwen27_dflash2_nax_qmv(&split_linear_out) ==
                  vf::nax_verify_qmv::available(),
              "split linear-attention affine Q4 out_proj must match nax_verify_qmv::available()");
        model.dflash2_model = dflash;
    }

    // 11. Single-row fallback (max_rows=1) under explicit c_verify_nax_qmv rolls back trunk state
    //     on NonFiniteTextLogits so an exact retry at the same position matches a clean reference at 0-ULP.
    {
        const int prompt_len = 8;
        const auto prompt = make_prompt(prompt_len, 9975);
        vf::Session subj(model, 128);
        vf::Session ref(model, 128);
        subj.attach_flash_dflash2(dflash);
        const uint32_t seed = run_prefill(subj, prompt);
        CHECK(run_prefill(ref, prompt) == seed, "single-row rollback seed mismatch");
        CHECK(vf::propose_flash_dflash2(subj, seed, prompt_len), "single-row rollback propose failed");

        // Temporarily poison lm_head scales with NaN so forward() mutates trunk caches and then throws NonFiniteTextLogits.
        const std::string scales_key = std::string(vf::head_name) + ".scales";
        const Array saved_scales = model.weights.get(scales_key);
        struct ScalesRestore {
            vf::Weights& w;
            std::string key;
            Array saved;
            ~ScalesRestore() { w.tensors.insert_or_assign(key, saved); }
        } scales_guard{model.weights, scales_key, saved_scales};
        Array poisoned = mx::full(saved_scales.shape(),
                                  std::numeric_limits<float>::quiet_NaN(),
                                  saved_scales.dtype());
        mx::eval(poisoned);
        model.weights.tensors.insert_or_assign(scales_key, poisoned);

        vf::sampling::Params sp{};
        std::array<uint32_t, 16> out_buf{};
        size_t out_count = 0;
        bool next_armed = false;
        bool stopped = false;
        char err[256]{};
        CHECK(vf_text_session_dflash2_verify_step(
                  &subj, seed, prompt_len, 1u, vf::precision::c_verify_nax_qmv, &sp,
                  out_buf.data(), out_buf.size(), &out_count, &next_armed, &stopped, err, sizeof(err)) != 0,
              "poisoned max_rows=1 QMV call must fail with non-finite text logits");
        // Trunk state must be rolled back to exact pre-step state before restoring weights.
        check_trunk_state(subj, ref);

        // Restore clean weights and retry at the exact same position with Plan::EXACT.
        model.weights.tensors.insert_or_assign(scales_key, saved_scales);
        CHECK(vf_text_session_dflash2_verify_step(
                  &subj, seed, prompt_len, 1u, vf::precision::exact, &sp,
                  out_buf.data(), out_buf.size(), &out_count, &next_armed, &stopped, err, sizeof(err)) == 0,
              "exact retry after single-row QMV rollback failed: %s", err);
        CHECK(out_count == 1u, "exact retry with max_rows=1 expected 1 commit, got %zu", out_count);
        const uint32_t expected_tok = run_plain(ref, seed, prompt_len);
        CHECK(out_buf[0] == expected_tok, "exact retry token mismatch after single-row QMV rollback");
        check_trunk_state(subj, ref);

        // Verify next-step full logits match the clean reference session at strict 0-ULP.
        const auto next_pos = positions(prompt_len + 1, 1);
        std::vector<float> subj_logits(static_cast<size_t>(vf::vocabulary), 0.0f);
        std::vector<float> ref_logits(static_cast<size_t>(vf::vocabulary), 0.0f);
        uint32_t stok = 0, rtok = 0;
        vf::forward(subj, {&expected_tok, 1}, next_pos.data(), {}, subj_logits, vf::vocabulary, &stok, true);
        vf::forward(ref, {&expected_tok, 1}, next_pos.data(), {}, ref_logits, vf::vocabulary, &rtok, true);
        CHECK(stok == rtok &&
              std::memcmp(subj_logits.data(), ref_logits.data(),
                          subj_logits.size() * sizeof(float)) == 0,
              "post-retry logits differ from clean reference after single-row QMV rollback");
    }

    // 12. Constrained grammar entry rejects c_verify_nax_qmv and accepts exact.
    {
        const int prompt_len = 8;
        const auto prompt = make_prompt(prompt_len, 9985);
        vf::Session subj(model, 128);
        vf::Session ref(model, 128);
        subj.attach_flash_dflash2(dflash);
        const uint32_t seed = run_prefill(subj, prompt);
        CHECK(run_prefill(ref, prompt) == seed, "constrained QMV guard seed mismatch");
        CHECK(vf::propose_flash_dflash2(subj, seed, prompt_len), "constrained QMV guard propose failed");

        auto accept_all = [](void*, int, uint32_t) -> bool { return true; };
        auto fill_all = [](void*, int, uint32_t* words, size_t count) -> bool {
            std::fill_n(words, count, ~uint32_t{0});
            return true;
        };
        int dummy_ctx = 0;
        vf::GreedyGrammarOracle oracle{&dummy_ctx, accept_all, fill_all, accept_all};
        vf::sampling::Params sp{};
        std::array<uint32_t, 16> out_buf{};
        size_t out_count = 0;
        bool next_armed = false;
        bool stopped = false;
        char err[256]{};
        CHECK(vf_text_session_dflash2_verify_step_constrained(
                  &subj, seed, prompt_len, 8u, vf::precision::c_verify_nax_qmv, &sp, &oracle,
                  out_buf.data(), out_buf.size(), &out_count, &next_armed, &stopped, err, sizeof(err)) != 0,
              "constrained DFlash2 verify must reject c_verify_nax_qmv");
        check_trunk_state(subj, ref);

        CHECK(vf_text_session_dflash2_verify_step_constrained(
                  &subj, seed, prompt_len, 8u, vf::precision::exact, &sp, &oracle,
                  out_buf.data(), out_buf.size(), &out_count, &next_armed, &stopped, err, sizeof(err)) == 0,
              "constrained DFlash2 verify with exact plan failed: %s", err);
        CHECK(out_count >= 1u, "constrained exact verify emitted 0 tokens");
        uint32_t rtok = seed;
        for (size_t i = 0; i < out_count; ++i) {
            rtok = run_plain(ref, rtok, prompt_len + static_cast<int>(i));
            CHECK(out_buf[i] == rtok, "constrained exact verify token %zu mismatch", i);
        }
        check_trunk_state(subj, ref);
    }

    model.dflash2_model.reset();
    std::cout << "[PASS] test_dflash2_batch_trunk_32row_and_16row_copy\n";
}

void test_flash_dflash2_dual_block_and_pending_inputs(vf::Model& model,
                                                      const std::shared_ptr<DFlash2Model>& dflash) {
    model.dflash2_model = dflash;
    const auto run_prefill = [](vf::Session& s, const std::vector<uint32_t>& prompt) {
        const auto pos = positions(0, static_cast<int>(prompt.size()));
        uint32_t tok = 0;
        vf::forward(s, prompt, pos.data(), {}, {}, vf::vocabulary, &tok, false);
        return tok;
    };
    const auto run_plain = [](vf::Session& s, uint32_t tok, int pos_val) {
        const auto pos = positions(pos_val, 1);
        uint32_t next = 0;
        vf::forward(s, {&tok, 1}, pos.data(), {}, {}, vf::vocabulary, &next, true);
        return next;
    };

    const int prompt_len = 8;
    const auto prompt = make_prompt(prompt_len, 9911);
    vf::Session subj(model, 128);
    vf::Session ref(model, 128);
    subj.attach_flash_dflash2(dflash);
    const uint32_t seed = run_prefill(subj, prompt);
    CHECK(run_prefill(ref, prompt) == seed, "dual_block fixture seed mismatch");

    // 1. bypass_backoff and pending_inputs C ABI on FlashDFlash2Session.
    CHECK(!subj.flash_dflash2->sentinel.bypass, "sentinel bypass should default to false");
    vf_text_session_qwen27_dflash2_bypass_backoff(&subj);
    CHECK(subj.flash_dflash2->sentinel.bypass, "bypass_backoff must enable sentinel bypass on FlashDFlash2Session");

    CHECK(vf::propose_flash_dflash2(subj, seed, prompt_len), "propose_flash_dflash2 failed");
    std::array<uint32_t, 8> pending_ids{};
    CHECK(vf_text_session_qwen27_dflash2_pending_inputs(&subj, seed, prompt_len, 8, pending_ids.data()),
          "pending_inputs must succeed at matching position");
    CHECK(pending_ids[0] == seed, "pending_inputs[0] must equal anchor");
    for (size_t i = 1; i < 8; ++i) {
        CHECK(pending_ids[i] == subj.flash_dflash2->pending_draft[i - 1],
              "pending_inputs[%zu] mismatch", i);
    }
    // Negative cases: position mismatch, rows < 2, insufficient draft length.
    CHECK(!vf_text_session_qwen27_dflash2_pending_inputs(&subj, seed, prompt_len + 1, 8, pending_ids.data()),
          "pending_inputs must fail on position mismatch");
    CHECK(!vf_text_session_qwen27_dflash2_pending_inputs(&subj, seed, prompt_len, 1, pending_ids.data()),
          "pending_inputs must fail when rows < 2");
    const auto saved_draft = subj.flash_dflash2->pending_draft;
    subj.flash_dflash2->pending_draft.resize(3);
    CHECK(!vf_text_session_qwen27_dflash2_pending_inputs(&subj, seed, prompt_len, 8, pending_ids.data()),
          "pending_inputs must fail when pending_draft has fewer than rows - 1 tokens");
    subj.flash_dflash2->pending_draft = saved_draft;

    // 2. Error paths: unsupported candidate plan and odd rows must fail without mutating state.
    {
        std::array<uint32_t, 8> targets = pending_ids;
        std::array<vf::plan_compare::DualStats, 8> stats{};
        std::array<uint32_t, 8> exact_tokens{};
        char err[256]{};
        CHECK(vf_text_session_qwen27_dflash2_dual_block(
                  &subj, pending_ids.data(), targets.data(), 8, 3, prompt_len,
                  vf::precision::c_qwen_dflash_qmm, stats.data(), exact_tokens.data(), err, sizeof(err)) != 0,
              "dual_block must reject c_qwen_dflash_qmm on Flash family");
        CHECK(err[0] != '\0', "dual_block unsupported plan error message must be non-empty");
        check_trunk_state(subj, ref);

        err[0] = '\0';
        CHECK(vf_text_session_qwen27_dflash2_dual_block(
                  &subj, pending_ids.data(), targets.data(), 3, 2, prompt_len,
                  vf::precision::exact, stats.data(), exact_tokens.data(), err, sizeof(err)) != 0,
              "dual_block must reject odd rows on Flash family");
        CHECK(err[0] != '\0', "dual_block odd rows error message must be non-empty");
        check_trunk_state(subj, ref);
    }

    // 3. Exact vs exact with rows=8, commit_rows=3: kl_full==0, exact_tokens match, and
    //    trunk state + subsequent decode logits match 3 plain decode steps at 0 ULP.
    {
        std::array<uint32_t, 8> block_ids = pending_ids;
        std::array<uint32_t, 3> ref_tokens{};
        uint32_t cur = seed;
        for (size_t r = 0; r < 3; ++r) {
            block_ids[r] = cur;
            cur = run_plain(ref, cur, prompt_len + static_cast<int>(r));
            ref_tokens[r] = cur;
        }
        std::array<vf::plan_compare::DualStats, 3> stats{};
        std::array<uint32_t, 3> exact_tokens{};
        char err[256]{};
        CHECK(vf_text_session_qwen27_dflash2_dual_block(
                  &subj, block_ids.data(), ref_tokens.data(), 8, 3, prompt_len,
                  vf::precision::exact, stats.data(), exact_tokens.data(), err, sizeof(err)) == 0,
              "dual_block exact vs exact failed: %s", err);
        for (size_t r = 0; r < 3; ++r) {
            CHECK(stats[r].finite == 1, "dual_block row %zu must be finite", r);
            CHECK(stats[r].kl_full == 0.0f, "dual_block exact vs exact row %zu kl_full=%g", r,
                  static_cast<double>(stats[r].kl_full));
            CHECK(exact_tokens[r] == ref_tokens[r], "dual_block exact_tokens[%zu] mismatch: %u vs %u",
                  r, exact_tokens[r], ref_tokens[r]);
        }
        check_trunk_state(subj, ref);

        // Continue decoding one more token and verify 0-ULP full-vocabulary logits parity.
        const auto next_pos = positions(prompt_len + 3, 1);
        std::vector<float> subj_logits(static_cast<size_t>(vf::vocabulary), 0.0f);
        std::vector<float> ref_logits(static_cast<size_t>(vf::vocabulary), 0.0f);
        uint32_t stok = 0, rtok = 0;
        vf::forward(subj, {&cur, 1}, next_pos.data(), {}, subj_logits, vf::vocabulary, &stok, true);
        vf::forward(ref, {&cur, 1}, next_pos.data(), {}, ref_logits, vf::vocabulary, &rtok, true);
        CHECK(stok == rtok &&
              std::memcmp(subj_logits.data(), ref_logits.data(),
                          subj_logits.size() * sizeof(float)) == 0,
              "post-dual_block decode logits differ from reference after partial commit");
    }

    // 4. Savepoint + rollback with preserve_dflash_on_savepoint keeps FlashDFlash2Session alive
    //    and reproduces identical propose + verify results at 0 ULP.
    {
        vf::Session sp_sess(model, 128);
        sp_sess.attach_flash_dflash2(dflash);
        vf_text_session_set_preserve_dflash_on_savepoint(&sp_sess, true);
        vf_text_session_qwen27_dflash2_bypass_backoff(&sp_sess);
        const uint32_t sp_seed = run_prefill(sp_sess, prompt);
        const uint64_t mark = sp_sess.savepoint(false);

        CHECK(vf::propose_flash_dflash2(sp_sess, sp_seed, prompt_len),
              "first propose before rollback failed");
        std::array<uint32_t, 8> first_inputs{};
        CHECK(vf_text_session_qwen27_dflash2_pending_inputs(
                  &sp_sess, sp_seed, prompt_len, 8, first_inputs.data()),
              "first pending_inputs before rollback failed");
        std::vector<uint32_t> first_commit;
        vf::verify_flash_dflash2_step(sp_sess, sp_seed, prompt_len, 8, first_commit);
        CHECK(!first_commit.empty(), "first verify_flash_dflash2_step committed 0 tokens");

        sp_sess.rollback(mark);
        CHECK(sp_sess.flash_dflash2 && sp_sess.flash_dflash2->valid,
              "rollback with preserve_dflash_on_savepoint must preserve FlashDFlash2Session validity");
        CHECK(vf::propose_flash_dflash2(sp_sess, sp_seed, prompt_len),
              "propose after rollback failed");
        std::array<uint32_t, 8> second_inputs{};
        CHECK(vf_text_session_qwen27_dflash2_pending_inputs(
                  &sp_sess, sp_seed, prompt_len, 8, second_inputs.data()),
              "pending_inputs after rollback failed");
        CHECK(second_inputs == first_inputs, "draft inputs after rollback diverged from pre-rollback pass");
        std::vector<uint32_t> second_commit;
        vf::verify_flash_dflash2_step(sp_sess, sp_seed, prompt_len, 8, second_commit);
        CHECK(second_commit == first_commit, "committed tokens after rollback diverged from pre-rollback pass");
    }

    // 5. Positive-control copy-draft test: repeated history hits HistoryCopyDraft without bypass,
    //    while bypass_backoff blocks pending_from_copy across W=1, W=2, try_copy_next_fn, and pre-armed drafts.
    {
        struct CopyDraftEnvGuard {
            std::optional<std::string> prior;
            CopyDraftEnvGuard() {
                if (const char* v = std::getenv("VESPERFORGE_COPY_DRAFT")) {
                    prior = std::string(v);
                }
                setenv("VESPERFORGE_COPY_DRAFT", "1", 1);
            }
            ~CopyDraftEnvGuard() {
                if (prior) {
                    setenv("VESPERFORGE_COPY_DRAFT", prior->c_str(), 1);
                } else {
                    unsetenv("VESPERFORGE_COPY_DRAFT");
                }
            }
        } env_guard;

        const std::array<int32_t, 7> cont{301, 302, 303, 304, 305, 306, 307};
        const auto rep_prompt = repeated_history(cont);
        const int rep_len = static_cast<int>(rep_prompt.size());
        constexpr uint32_t known_anchor = 301u;

        // 5a. Positive control (no bypass_backoff): propose_flash_dflash2 must arm pending_from_copy.
        vf::Session ctrl(model, 256);
        ctrl.attach_flash_dflash2(dflash);
        CHECK(ctrl.history_copy.has_value(), "VESPERFORGE_COPY_DRAFT=1 must enable history_copy");
        run_prefill(ctrl, rep_prompt);
        CHECK(vf::propose_flash_dflash2(ctrl, known_anchor, rep_len), "control propose failed");
        CHECK(ctrl.flash_dflash2->pending_from_copy && ctrl.flash_dflash2->stats.propose_calls == 0,
              "control without bypass_backoff must arm pending_from_copy and skip DFlash2");

        // 5b. Pre-armed copy draft cleanup guard: enabling bypass_backoff invalidates pre-armed copy draft
        //     for has_draft, pending_inputs, verify_flash_dflash2_step, and verify_flash_batch.
        vf_text_session_qwen27_dflash2_bypass_backoff(&ctrl);
        CHECK(!vf_text_session_dflash2_has_draft(&ctrl, rep_len),
              "has_draft must return false for pre-armed copy draft once bypass_backoff is set");
        std::array<uint32_t, 8> tmp_ids{};
        CHECK(!vf_text_session_qwen27_dflash2_pending_inputs(&ctrl, known_anchor, rep_len, 8, tmp_ids.data()),
              "pending_inputs must return false for pre-armed copy draft once bypass_backoff is set");
        std::vector<uint32_t> ctrl_commit;
        vf::verify_flash_dflash2_step(ctrl, known_anchor, rep_len, 8, ctrl_commit);
        CHECK(!ctrl_commit.empty() && !ctrl.flash_dflash2->pending_from_copy,
              "verify_flash_dflash2_step must clear pre-armed copy draft under bypass_backoff");
        uint64_t ctrl_copy_stats[4]{};
        vf_history_copy_stats(&ctrl, ctrl_copy_stats);
        CHECK(ctrl_copy_stats[0] == 0,
              "verify_flash_dflash2_step must not take copy path under bypass_backoff");

        // Pre-armed copy draft + bypass_backoff must also be cleared/rejected by verify_flash_batch.
        {
            vf::Session pre0(model, 256);
            vf::Session pre1(model, 256);
            pre0.attach_flash_dflash2(dflash);
            pre1.attach_flash_dflash2(dflash);
            run_prefill(pre0, rep_prompt);
            run_prefill(pre1, rep_prompt);
            CHECK(vf::propose_flash_dflash2(pre0, known_anchor, rep_len) && pre0.flash_dflash2->pending_from_copy,
                  "pre0 control copy arm failed");
            CHECK(vf::propose_flash_dflash2(pre1, known_anchor, rep_len) && pre1.flash_dflash2->pending_from_copy,
                  "pre1 control copy arm failed");
            vf_text_session_qwen27_dflash2_bypass_backoff(&pre0);
            vf_text_session_qwen27_dflash2_bypass_backoff(&pre1);
            vf::sampling::Params greedy{};
            std::array<vf::DFlash2BatchLane, 2> pre_lanes{{
                {&pre0, known_anchor, rep_len, 8u, greedy},
                {&pre1, known_anchor, rep_len, 8u, greedy},
            }};
            std::array<vf::DFlash2BatchStep, 2> pre_steps{};
            char err[256]{};
            CHECK(vf_text_dflash2_verify_flash_batch(
                      pre_lanes.data(), pre_lanes.size(), vf::precision::exact,
                      pre_steps.data(), err, sizeof(err)) != 0,
                  "verify_flash_batch must reject pre-armed copy draft once bypass_backoff is set");
            CHECK(!pre0.flash_dflash2->pending_from_copy,
                  "verify_flash_batch must clear pre-armed pending_from_copy under bypass_backoff");
        }

        // 5c. W=1 under bypass_backoff: skips copy, runs DFlash2 proposal and verify cleanly.
        vf::Session lane0(model, 256);
        lane0.attach_flash_dflash2(dflash);
        vf_text_session_qwen27_dflash2_bypass_backoff(&lane0);
        run_prefill(lane0, rep_prompt);
        CHECK(vf::propose_flash_dflash2(lane0, known_anchor, rep_len), "W=1 propose under bypass_backoff failed");
        CHECK(!lane0.flash_dflash2->pending_from_copy && lane0.flash_dflash2->stats.propose_calls == 1,
              "W=1 bypass_backoff must skip copy and run DFlash2 proposal");
        CHECK(vf_text_session_dflash2_has_draft(&lane0, rep_len), "W=1 has_draft must be true");
        std::array<uint32_t, 8> w1_ids{};
        CHECK(vf_text_session_qwen27_dflash2_pending_inputs(&lane0, known_anchor, rep_len, 8, w1_ids.data()),
              "W=1 pending_inputs under bypass_backoff failed");
        std::vector<uint32_t> w1_commit;
        vf::verify_flash_dflash2_step(lane0, known_anchor, rep_len, 8, w1_commit);
        CHECK(lane0.flash_dflash2->stats.verify_steps == 1 && !lane0.flash_dflash2->pending_from_copy,
              "W=1 verify under bypass_backoff must increment verify_steps and keep pending_from_copy false");
        uint64_t w1_copy_stats[4]{};
        vf_history_copy_stats(&lane0, w1_copy_stats);
        CHECK(w1_copy_stats[0] == 0, "W=1 bypass_backoff must record zero copy steps");

        // 5d. W=2 under bypass_backoff + try_copy_next_fn positive control:
        //     Build history whose confirmed 12-token suffix is followed by [committed_ids..., next_anchor, 701..707]
        //     so step 1's try_copy_next_fn re-arms pending_from_copy on the non-bypass control lane while
        //     staying false on the bypass lane.
        vf::Session b_ctrl(model, 256);
        vf::Session b_bypass(model, 256);
        b_ctrl.attach_flash_dflash2(dflash);
        b_bypass.attach_flash_dflash2(dflash);
        vf_text_session_qwen27_dflash2_bypass_backoff(&b_bypass);
        run_prefill(b_ctrl, rep_prompt);
        run_prefill(b_bypass, rep_prompt);
        CHECK(vf::propose_flash_dflash2(b_bypass, known_anchor, rep_len),
              "W=2 bypass lane propose failed");
        CHECK(!b_bypass.flash_dflash2->pending_from_copy && b_bypass.flash_dflash2->stats.propose_calls == 1,
              "W=2 bypass lane must skip copy and run DFlash2 proposal");
        // Arm b_ctrl with the exact same DFlash2 draft (not copy) so step 1 runs identical trunk rows,
        // then test whether try_copy_next_fn re-arms copy after step 1 commits.
        b_ctrl.flash_dflash2->pending_draft = b_bypass.flash_dflash2->pending_draft;
        b_ctrl.flash_dflash2->pending_position = rep_len;
        b_ctrl.flash_dflash2->pending_from_copy = false;

        // Compute the committed prefix and next_anchor from lane0's W=1 verification on identical inputs.
        const size_t expected_commit = w1_commit.size();
        const uint32_t expected_next_anchor = w1_commit.back();
        std::vector<uint32_t> span12(12);
        for (size_t i = 0; i < 12; ++i) span12[i] = 400u + static_cast<uint32_t>(i);
        std::vector<uint32_t> next_copy_hist{50, 51, 52, 53};
        next_copy_hist.insert(next_copy_hist.end(), span12.begin(), span12.end());
        for (size_t r = 0; r < expected_commit; ++r) {
            next_copy_hist.push_back(w1_ids[r]);
        }
        next_copy_hist.push_back(expected_next_anchor);
        for (uint32_t tok = 701u; tok <= 707u; ++tok) next_copy_hist.push_back(tok);
        next_copy_hist.push_back(999u);
        next_copy_hist.insert(next_copy_hist.end(), span12.begin(), span12.end());
        b_ctrl.history_copy->restore(next_copy_hist, rep_len);
        b_bypass.history_copy->restore(next_copy_hist, rep_len);

        vf::sampling::Params greedy{};
        std::array<vf::DFlash2BatchLane, 2> batch_lanes{{
            {&b_ctrl, known_anchor, rep_len, 8u, greedy},
            {&b_bypass, known_anchor, rep_len, 8u, greedy},
        }};
        std::array<vf::DFlash2BatchStep, 2> batch_steps{};
        char err[256]{};
        CHECK(vf_text_dflash2_verify_flash_batch(
                  batch_lanes.data(), batch_lanes.size(), vf::precision::exact,
                  batch_steps.data(), err, sizeof(err)) == 0,
              "W=2 vf_text_dflash2_verify_flash_batch failed: %s", err);
        CHECK(b_ctrl.flash_dflash2->stats.verify_steps == 1 && b_bypass.flash_dflash2->stats.verify_steps == 1,
              "W=2 verify_steps did not increment");
        CHECK(b_ctrl.flash_dflash2->pending_from_copy,
              "W=2 non-bypass control lane must re-arm pending_from_copy via try_copy_next_fn");
        CHECK(!b_bypass.flash_dflash2->pending_from_copy,
              "W=2 bypass lane must not re-arm pending_from_copy via try_copy_next_fn");
        if (batch_steps[1].next_armed && batch_steps[1].count > 0) {
            const int32_t next_p = rep_len + static_cast<int32_t>(batch_steps[1].count);
            const uint32_t next_a = batch_steps[1].tokens[batch_steps[1].count - 1];
            CHECK(vf_text_session_dflash2_has_draft(&b_bypass, next_p),
                  "W=2 bypass lane next has_draft must be true");
            std::array<uint32_t, 8> next_ids{};
            CHECK(vf_text_session_qwen27_dflash2_pending_inputs(&b_bypass, next_a, next_p, 8, next_ids.data()),
                  "W=2 bypass lane next pending_inputs must succeed");
        }
    }

    model.dflash2_model.reset();
    std::cout << "[PASS] test_flash_dflash2_dual_block_and_pending_inputs\n";
}

void test_moe_shared_expert_width_parity_under_nax_scope(vf::Model& model) {
    const auto prefix = model.layers[0].prefix + ".mlp";
    const int hidden = qwen4_geo.hidden;
    const Array x16 = normal({16, hidden}, 41001, 0.2f);
    const Array x8_lo = mx::slice(x16, {0, 0}, {8, hidden});
    const Array x8_hi = mx::slice(x16, {8, 0}, {16, hidden});
    vf::flash_decode_moe::State decode_state;

    // Ensure NAX verification tables are prevalidated so unguarded shared_expert
    // projections would dispatch to nax_verify_qmv under c_verify_nax_qmv.
    const bool nax_ready = model.weights.ensure_nax_verify_qmv_ready();

    // Baseline without an active precision scope must stay unchanged.
    CHECK(vf::precision::detail::active == nullptr, "expected no active precision scope");
    const Array y16_noscope = vf::moe(model, prefix, x16, &decode_state, true);
    mx::eval(y16_noscope);

    vf::precision::Context exact_ctx{};
    exact_ctx.plan = vf::precision::exact;
    exact_ctx.phase = vf::precision::Phase::decode;
    exact_ctx.default_row_exact_qmv = true;
    Array y16_exact = mx::zeros({1}, mx::bfloat16);
    Array y8_lo_exact = mx::zeros({1}, mx::bfloat16);
    Array y8_hi_exact = mx::zeros({1}, mx::bfloat16);
    {
        const vf::precision::Scope exact_scope(exact_ctx);
        y16_exact = vf::moe(model, prefix, x16, &decode_state, true);
        y8_lo_exact = vf::moe(model, prefix, x8_lo, &decode_state, true);
        y8_hi_exact = vf::moe(model, prefix, x8_hi, &decode_state, true);
        mx::eval(y16_exact, y8_lo_exact, y8_hi_exact);
    }
    CHECK(mismatches(y16_noscope, y16_exact) == 0,
          "no-scope moe rows=16 must match exact decode scope at 0 bits");

    // Under c_verify_nax_qmv, compute_shared must clear c_verify_nax_qmv without dropping
    // scores, health or routing from the outer context.
    std::optional<Array> captured_scores;
    vf::precision::Health health_slot{};
    vf::precision::Context nax_ctx{};
    nax_ctx.plan = vf::precision::c_verify_nax_qmv;
    nax_ctx.phase = vf::precision::Phase::decode;
    nax_ctx.default_row_exact_qmv = true;
    nax_ctx.scores = &captured_scores;
    nax_ctx.health = &health_slot;
    nax_ctx.health_lanes = 1;
    nax_ctx.routing.row_exact_qmv = vf::precision::Override::enabled;
    {
        const vf::precision::Scope nax_scope(nax_ctx);
        const uint64_t wide_before = vf::nax_verify_qmv::wide_calls;
        const auto calls_before = vf::nax_verify_qmv::calls;
        const Array y16_nax = vf::moe(model, prefix, x16, &decode_state, true);
        const Array y8_lo_nax = vf::moe(model, prefix, x8_lo, &decode_state, true);
        const Array y8_hi_nax = vf::moe(model, prefix, x8_hi, &decode_state, true);
        mx::eval(y16_nax, y8_lo_nax, y8_hi_nax);
        CHECK(vf::nax_verify_qmv::wide_calls == wide_before &&
              vf::nax_verify_qmv::calls == calls_before,
              "moe shared_expert must not invoke nax_verify_qmv under c_verify_nax_qmv");
        CHECK(mismatches(y16_nax, y16_exact) == 0,
              "c_verify_nax_qmv moe rows=16 must match exact rows=16 at 0 bits");
        CHECK(mismatches(mx::slice(y16_nax, {0, 0}, {8, hidden}), y8_lo_exact) == 0 &&
              mismatches(mx::slice(y16_nax, {8, 0}, {16, hidden}), y8_hi_exact) == 0,
              "c_verify_nax_qmv moe rows=16 must match exact rows=8 slice by slice at 0 bits");
        CHECK(mismatches(y8_lo_nax, y8_lo_exact) == 0 &&
              mismatches(y8_hi_nax, y8_hi_exact) == 0,
              "c_verify_nax_qmv moe rows=8 must match exact rows=8 at 0 bits");
        CHECK(vf::precision::current().plan == vf::precision::c_verify_nax_qmv &&
              vf::precision::current().scores == &captured_scores &&
              vf::precision::current().health == &health_slot &&
              vf::precision::current().health_lanes == 1 &&
              vf::precision::current().routing.row_exact_qmv == vf::precision::Override::enabled,
              "outer precision context fields must stay intact after moe");

        // Positive control: direct linear() on shared_expert.up_proj under c_verify_nax_qmv
        // uses nax_verify_qmv on a NAX GPU, confirming the guard in compute_shared is active.
        if (nax_ready) {
            const uint64_t ctrl_before = vf::nax_verify_qmv::wide_calls;
            const Array direct_up = model.weights.linear(x16, prefix + ".shared_expert.up_proj", true);
            mx::eval(direct_up);
            CHECK(vf::nax_verify_qmv::wide_calls > ctrl_before,
                  "positive control direct shared_expert linear must hit nax_verify_qmv");
        }
    }
    mx::synchronize();
    mx::clear_cache();
    std::cout << "[PASS] test_moe_shared_expert_width_parity_under_nax_scope\n";
}

void test_dflash2_repropose_exact_scope_and_width_parity(
    vf::Model& model, const std::shared_ptr<DFlash2Model>& dflash) {
    model.dflash2_model = dflash;
    const int prompt_len = 8;
    const auto prompt = make_prompt(prompt_len, 42001);
    const auto run_prefill = [](vf::Session& s, std::span<const uint32_t> ids) {
        const auto pos = positions(0, static_cast<int>(ids.size()));
        uint32_t tok = 0;
        vf::forward(s, ids, pos.data(), {}, {}, vf::vocabulary, &tok, false);
        return tok;
    };

    // 1. propose_flash_dflash2 under c_verify_nax_qmv runs draft forward and lm_head in exact scope
    //    (zero nax_verify_qmv calls) and matches exact scope bit for bit.
    vf::Session prop_exact(model, 128);
    vf::Session prop_nax(model, 128);
    prop_exact.attach_flash_dflash2(dflash);
    prop_nax.attach_flash_dflash2(dflash);
    const uint32_t seed = run_prefill(prop_exact, prompt);
    CHECK(run_prefill(prop_nax, prompt) == seed, "prefill seed mismatch");
    CHECK(model.weights.ensure_nax_verify_qmv_ready() || !vf::nax_verify_qmv::available(),
          "nax_verify_qmv prevalidation failed");

    vf::precision::Context exact_ctx{};
    exact_ctx.plan = vf::precision::exact;
    exact_ctx.phase = vf::precision::Phase::decode;
    exact_ctx.default_row_exact_qmv = true;
    {
        const vf::precision::Scope exact_scope(exact_ctx);
        CHECK(vf::propose_flash_dflash2(prop_exact, seed, prompt_len),
              "exact propose_flash_dflash2 failed");
    }

    vf::precision::Context nax_ctx{};
    nax_ctx.plan = vf::precision::c_verify_nax_qmv;
    nax_ctx.phase = vf::precision::Phase::decode;
    nax_ctx.default_row_exact_qmv = true;
    {
        const vf::precision::Scope nax_scope(nax_ctx);
        const auto calls_before = vf::nax_verify_qmv::calls;
        const uint64_t wide_before = vf::nax_verify_qmv::wide_calls;
        CHECK(vf::propose_flash_dflash2(prop_nax, seed, prompt_len),
              "nax-scoped propose_flash_dflash2 failed");
        CHECK(vf::nax_verify_qmv::calls == calls_before &&
              vf::nax_verify_qmv::wide_calls == wide_before,
              "propose_flash_dflash2 must isolate draft lm_head in exact precision scope");
        CHECK(vf::precision::current().plan == vf::precision::c_verify_nax_qmv,
              "propose_flash_dflash2 must restore outer precision scope");
    }
    CHECK(prop_nax.flash_dflash2->pending_draft == prop_exact.flash_dflash2->pending_draft,
          "propose_flash_dflash2 draft tokens diverged between c_verify_nax_qmv and exact");

    // 2. verify_flash_dflash2_lanes under c_verify_nax_qmv:
    //    - W=1 and W=2 with identical inputs produce bit-identical committed tokens, trunk caches,
    //      and DFlash2State, and W=2 lanes match each other and W=3 bit for bit.
    //    - Draft reproposal inside verify_flash_dflash2_lanes adds zero nax_verify_qmv calls
    //      compared to a verify-only call (remaining_budget=count), proving exact scope isolation.
    vf::Session s_w1(model, 128);
    vf::Session s_w1_noreprop(model, 128);
    vf::Session s_w2_a(model, 128);
    vf::Session s_w2_b(model, 128);
    vf::Session s_w2_nr_a(model, 128);
    vf::Session s_w2_nr_b(model, 128);
    for (vf::Session* s : {&s_w1, &s_w1_noreprop, &s_w2_a, &s_w2_b, &s_w2_nr_a, &s_w2_nr_b}) {
        s->attach_flash_dflash2(dflash);
        CHECK(run_prefill(*s, prompt) == seed, "W=1/W=2 prefill seed mismatch");
        s->flash_dflash2->pending_draft = prop_exact.flash_dflash2->pending_draft;
        s->flash_dflash2->pending_position = prompt_len;
        s->flash_dflash2->pending_from_copy = false;
    }

    std::array<vf::DFlash2BatchLane, 1> lanes_w1{{{&s_w1, seed, prompt_len, 8u, {}}}};
    std::array<vf::DFlash2BatchStep, 1> steps_w1{};
    std::array<vf::DFlash2BatchLane, 2> lanes_w2{{
        {&s_w2_a, seed, prompt_len, 8u, {}},
        {&s_w2_b, seed, prompt_len, 8u, {}},
    }};
    std::array<vf::DFlash2BatchStep, 2> steps_w2{};
    std::array<uint64_t, 9> w1_calls_delta{};
    uint64_t w1_wide_delta = 0;
    std::array<uint64_t, 9> w2_calls_delta{};
    uint64_t w2_wide_delta = 0;
    {
        const vf::precision::Scope nax_scope(nax_ctx);
        const auto c1_before = vf::nax_verify_qmv::calls;
        const uint64_t w1_before = vf::nax_verify_qmv::wide_calls;
        vf::verify_flash_dflash2_lanes(lanes_w1, steps_w1);
        for (size_t i = 0; i < w1_calls_delta.size(); ++i) {
            w1_calls_delta[i] = vf::nax_verify_qmv::calls[i] - c1_before[i];
        }
        w1_wide_delta = vf::nax_verify_qmv::wide_calls - w1_before;
        CHECK(vf::precision::current().plan == vf::precision::c_verify_nax_qmv,
              "W=1 verify_flash_dflash2_lanes must restore outer precision scope");

        const auto c2_before = vf::nax_verify_qmv::calls;
        const uint64_t w2_before = vf::nax_verify_qmv::wide_calls;
        vf::verify_flash_dflash2_lanes(lanes_w2, steps_w2);
        for (size_t i = 0; i < w2_calls_delta.size(); ++i) {
            w2_calls_delta[i] = vf::nax_verify_qmv::calls[i] - c2_before[i];
        }
        w2_wide_delta = vf::nax_verify_qmv::wide_calls - w2_before;
        CHECK(vf::precision::current().plan == vf::precision::c_verify_nax_qmv,
              "W=2 verify_flash_dflash2_lanes must restore outer precision scope");
    }
    CHECK(!steps_w1[0].nonfinite && steps_w1[0].count >= 1u && steps_w1[0].next_armed,
          "W=1 verify_flash_dflash2_lanes failed to commit and arm next draft");
    CHECK(!steps_w2[0].nonfinite && !steps_w2[1].nonfinite &&
          steps_w2[0].count == steps_w1[0].count && steps_w2[1].count == steps_w1[0].count &&
          steps_w2[0].next_armed && steps_w2[1].next_armed,
          "W=2 verify_flash_dflash2_lanes count or next_armed diverged from W=1");
    for (uint32_t i = 0; i < steps_w1[0].count; ++i) {
        CHECK(steps_w2[0].tokens[i] == steps_w1[0].tokens[i] &&
              steps_w2[1].tokens[i] == steps_w1[0].tokens[i],
              "W=1 vs W=2 committed token %u diverged under c_verify_nax_qmv", i);
    }
    check_trunk_state(s_w1, s_w2_a);
    check_trunk_state(s_w1, s_w2_b);
    check_dflash_state_equal(s_w1.flash_dflash2->state, s_w2_a.flash_dflash2->state, "W=1 vs W=2 lane0");
    check_dflash_state_equal(s_w1.flash_dflash2->state, s_w2_b.flash_dflash2->state, "W=1 vs W=2 lane1");
    CHECK(s_w2_a.flash_dflash2->pending_draft == s_w2_b.flash_dflash2->pending_draft,
          "W=2 identical lanes diverged in reproposed draft tokens");

    // Verify zero extra nax_verify_qmv calls from draft reproposal by running identical 8-row
    // trunk verification with a tight max_position_embeddings that skips only post-commit reproposal.
    {
        auto limited_cfg = dflash->config;
        limited_cfg.max_position_embeddings = prompt_len + static_cast<int>(steps_w1[0].count) + 1;
        auto limited_dflash = std::make_shared<DFlash2Model>(*dflash);
        limited_dflash->config = limited_cfg;
        model.dflash2_model = limited_dflash;
        s_w1_noreprop.flash_dflash2->model = limited_dflash;
        s_w2_nr_a.flash_dflash2->model = limited_dflash;
        s_w2_nr_b.flash_dflash2->model = limited_dflash;

        std::array<vf::DFlash2BatchLane, 1> nr_w1{{{&s_w1_noreprop, seed, prompt_len, 8u, {}}}};
        std::array<vf::DFlash2BatchStep, 1> nr_steps_w1{};
        std::array<vf::DFlash2BatchLane, 2> nr_w2{{
            {&s_w2_nr_a, seed, prompt_len, 8u, {}},
            {&s_w2_nr_b, seed, prompt_len, 8u, {}},
        }};
        std::array<vf::DFlash2BatchStep, 2> nr_steps_w2{};
        const vf::precision::Scope nax_scope(nax_ctx);
        const auto nr_c1_before = vf::nax_verify_qmv::calls;
        const uint64_t nr_w1_before = vf::nax_verify_qmv::wide_calls;
        vf::verify_flash_dflash2_lanes(nr_w1, nr_steps_w1);
        std::array<uint64_t, 9> nr_w1_calls_delta{};
        for (size_t i = 0; i < nr_w1_calls_delta.size(); ++i) {
            nr_w1_calls_delta[i] = vf::nax_verify_qmv::calls[i] - nr_c1_before[i];
        }
        const uint64_t nr_w1_wide_delta = vf::nax_verify_qmv::wide_calls - nr_w1_before;

        const auto nr_c2_before = vf::nax_verify_qmv::calls;
        const uint64_t nr_w2_before = vf::nax_verify_qmv::wide_calls;
        vf::verify_flash_dflash2_lanes(nr_w2, nr_steps_w2);
        std::array<uint64_t, 9> nr_w2_calls_delta{};
        for (size_t i = 0; i < nr_w2_calls_delta.size(); ++i) {
            nr_w2_calls_delta[i] = vf::nax_verify_qmv::calls[i] - nr_c2_before[i];
        }
        const uint64_t nr_w2_wide_delta = vf::nax_verify_qmv::wide_calls - nr_w2_before;
        model.dflash2_model = dflash;
        CHECK(!nr_steps_w1[0].next_armed && !nr_steps_w2[0].next_armed && !nr_steps_w2[1].next_armed,
              "control runs must skip post-commit draft reproposal");
        CHECK(w1_calls_delta == nr_w1_calls_delta && w1_wide_delta == nr_w1_wide_delta,
              "W=1 draft reproposal in verify_flash_dflash2_lanes must not call nax_verify_qmv");
        CHECK(w2_calls_delta == nr_w2_calls_delta && w2_wide_delta == nr_w2_wide_delta,
              "W=2 draft reproposal in verify_flash_dflash2_lanes must not call nax_verify_qmv");
    }

    // Verify directly that exact-scoped W=1 and W=2 draft lm_head projections on identical
    // draft hidden states match at 0 bits, and that reproposal observes precision::exact.
    const int block_size = dflash->config.block_size;
    const uint32_t next_anchor = steps_w1[0].tokens[steps_w1[0].count - 1];
    const int32_t next_pos = prompt_len + static_cast<int32_t>(steps_w1[0].count);
    std::vector<uint32_t> blk_ids(static_cast<size_t>(block_size),
                                  static_cast<uint32_t>(dflash->config.mask_token_id));
    blk_ids[0] = next_anchor;
    Array blk_embeds = model.weights.embedding(
        Array(blk_ids.data(), {block_size}, mx::uint32), vf::embedding_name);
    std::optional<Array> h_prop_w1;
    std::optional<Array> logits_w1;
    std::optional<Array> logits_w2_batched_head;
    {
        const vf::precision::Scope nax_scope(nax_ctx);
        auto inner_ctx = vf::precision::current();
        inner_ctx.plan = vf::precision::exact;
        const vf::precision::Scope inner_exact(inner_ctx);
        const auto calls_before = vf::nax_verify_qmv::calls;
        const uint64_t wide_before = vf::nax_verify_qmv::wide_calls;
        std::vector<Array> deferred;
        auto p1 = dflash->propose_block_with_embeddings(
            s_w1.flash_dflash2->state, next_anchor, blk_embeds,
            [&](const Array& h_prop) {
                CHECK(vf::precision::current().plan == vf::precision::exact,
                      "W=1 draft lm_head must observe precision::exact");
                h_prop_w1 = h_prop;
                Array out = model.weights.linear(h_prop, vf::head_name, true);
                logits_w1 = out;
                return out;
            },
            {}, next_pos, deferred, /*exact_lanes=*/true);
        CHECK(h_prop_w1.has_value() && logits_w1.has_value(), "expected captured W=1 draft hidden and logits");
        const Array h_prop_w2 = mx::concatenate({*h_prop_w1, *h_prop_w1}, 0);
        logits_w2_batched_head = model.weights.linear(h_prop_w2, vf::head_name, true);
        mx::eval(*logits_w1, *logits_w2_batched_head);
        std::array<DFlash2Model::ProposeItem, 2> items{{
            {&s_w2_a.flash_dflash2->state, next_anchor, blk_embeds, {}, next_pos},
            {&s_w2_b.flash_dflash2->state, next_anchor, blk_embeds, {}, next_pos},
        }};
        auto p2 = dflash->propose_blocks_with_embeddings_batch(
            items,
            [&](const Array& h_prop) {
                CHECK(vf::precision::current().plan == vf::precision::exact,
                      "W=2 draft lm_head must observe precision::exact");
                return model.weights.linear(h_prop, vf::head_name, true);
            },
            deferred, true);
        CHECK(vf::nax_verify_qmv::calls == calls_before &&
              vf::nax_verify_qmv::wide_calls == wide_before,
              "exact-scoped draft reproposal must not hit nax_verify_qmv");
        CHECK(p1.draft_tokens == s_w1.flash_dflash2->pending_draft,
              "exact-scoped W=1 draft tokens must match verify_flash_dflash2_lanes");
        CHECK(p2[0].draft_tokens == s_w2_a.flash_dflash2->pending_draft &&
              p2[1].draft_tokens == s_w2_b.flash_dflash2->pending_draft,
              "exact-scoped W=2 draft tokens must match verify_flash_dflash2_lanes");
        const int draft_rows = logits_w1->shape(0);
        const int vocab = logits_w1->shape(1);
        CHECK(mismatches(mx::slice(*logits_w2_batched_head, {0, 0}, {draft_rows, vocab}), *logits_w1) == 0 &&
              mismatches(mx::slice(*logits_w2_batched_head, {draft_rows, 0}, {2 * draft_rows, vocab}), *logits_w1) == 0,
              "W=1 vs W=2 draft lm_head logits on identical hidden states must be bit-identical");
    }

    model.dflash2_model.reset();
    mx::synchronize();
    mx::clear_cache();
    std::cout << "[PASS] test_dflash2_repropose_exact_scope_and_width_parity\n";
}

void test_has_flash_dflash2_nax_projections_cases() {
    constexpr int d = 128;
    auto make_model = [&](bool with_valid_core, bool with_ple,
                          const std::string& bad_projection = {},
                          bool only_shared_affine = false) {
        auto m = std::make_unique<vf::Model>(false, false);
        m->layers.push_back(vf::Layer{"model.layers.0", false, with_ple});
        m->layers.push_back(vf::Layer{"model.layers.1", true, false});
        auto& w = m->weights;
        auto add_proj = [&](const std::string& name, uint64_t seed) {
            if (name == bad_projection) {
                // 3-bit affine is unsupported by nax_verify_qmv::supported_bits.
                affine(w, name, {d, d}, 64, 3, seed);
                return;
            }
            if (with_valid_core && !only_shared_affine) {
                affine(w, name, {d, d}, 64, 4, seed);
            } else {
                dense(w, name + ".weight", normal({d, d}, seed, 0.02f));
            }
        };
        add_proj(vf::head_name, 51001);
        for (const char* suffix : {".self_attn.q_proj", ".self_attn.k_proj",
                                   ".self_attn.v_proj", ".self_attn.o_proj",
                                   ".self_attn.indexer.index_qk_proj"}) {
            add_proj("model.layers.0" + std::string(suffix), 51010);
        }
        if (with_ple) {
            add_proj("model.layers.0.ple.key_proj", 51020);
            add_proj("model.layers.0.ple.value_proj", 51021);
        }
        for (const char* suffix : {".linear_attn.in_proj_qkv", ".linear_attn.in_proj_z",
                                   ".linear_attn.in_proj_a", ".linear_attn.in_proj_b",
                                   ".linear_attn.out_proj"}) {
            add_proj("model.layers.1" + std::string(suffix), 51030);
        }
        if (only_shared_affine) {
            for (const char* suffix : {".mlp.shared_expert.gate_proj",
                                       ".mlp.shared_expert.up_proj",
                                       ".mlp.shared_expert.down_proj"}) {
                affine(w, "model.layers.0" + std::string(suffix), {d, d}, 64, 4, 51040);
                affine(w, "model.layers.1" + std::string(suffix), {d, d}, 64, 4, 51041);
            }
        } else {
            // Dense shared_expert must not reject an otherwise valid NAX model.
            for (const char* suffix : {".mlp.shared_expert.gate_proj",
                                       ".mlp.shared_expert.up_proj",
                                       ".mlp.shared_expert.down_proj"}) {
                dense(w, "model.layers.0" + std::string(suffix) + ".weight", normal({d, d}, 51050, 0.02f));
            }
        }
        return m;
    };

    const bool nax_hw = vf::nax_verify_qmv::available();
    // Valid full set (with dense shared_expert) -> true on NAX GPU.
    {
        auto m = make_model(true, true);
        CHECK(m->has_flash_dflash2_nax_projections() == nax_hw,
              "valid full NAX projection set returned unexpected result");
    }
    // Illegal .self_attn.indexer.index_qk_proj -> false.
    {
        auto m = make_model(true, true, "model.layers.0.self_attn.indexer.index_qk_proj");
        CHECK(!m->has_flash_dflash2_nax_projections(),
              "illegal indexer.index_qk_proj must return false");
    }
    // has_ple=true with illegal .ple.key_proj -> false.
    {
        auto m = make_model(true, true, "model.layers.0.ple.key_proj");
        CHECK(!m->has_flash_dflash2_nax_projections(),
              "illegal ple.key_proj must return false");
    }
    // has_ple=true with illegal .ple.value_proj -> false.
    {
        auto m = make_model(true, true, "model.layers.0.ple.value_proj");
        CHECK(!m->has_flash_dflash2_nax_projections(),
              "illegal ple.value_proj must return false");
    }
    // Only shared_expert is affine while all other checked projections are dense -> false.
    {
        auto m = make_model(false, true, {}, true);
        CHECK(!m->has_flash_dflash2_nax_projections(),
              "shared_expert-only affine model must return false");
    }
    // Unsupported affine linear_attn.in_proj_qkv stays on row-exact QMV and must not reject NAX.
    {
        auto m = make_model(true, true, "model.layers.1.linear_attn.in_proj_qkv");
        CHECK(m->has_flash_dflash2_nax_projections() == nax_hw,
              "unsupported linear_attn.in_proj_qkv must not reject has_flash_dflash2_nax_projections");
    }
    // Illegal linear_attn.out_proj must reject NAX now that out_proj uses nax_verify_qmv.
    {
        auto m = make_model(true, true, "model.layers.1.linear_attn.out_proj");
        CHECK(!m->has_flash_dflash2_nax_projections(),
              "illegal linear_attn.out_proj must reject has_flash_dflash2_nax_projections");
    }
    mx::synchronize();
    mx::clear_cache();
    std::cout << "[PASS] test_has_flash_dflash2_nax_projections_cases\n";
}

void test_multi_qmv_narrow_exact_and_wide_nax_yield() {
    using namespace vf::attention_detail;
    constexpr int k = 2048;
    constexpr int rows = 8;

    Weights w;
    affine(w, "narrow.k_proj", {512, k}, 64, 4, 52001);
    affine(w, "narrow.v_proj", {512, k}, 64, 4, 52002);
    affine(w, "narrow.indexer.index_qk_proj", {512, k}, 64, 4, 52003);

    affine(w, "qsa.q_proj", {4096, k}, 64, 4, 52010);
    affine(w, "qsa.k_proj", {512, k}, 64, 4, 52011);
    affine(w, "qsa.v_proj", {512, k}, 64, 4, 52012);
    affine(w, "qsa.indexer.index_qk_proj", {640, k}, 64, 4, 52013);

    affine(w, "wide1k.a", {1024, k}, 64, 4, 52020);
    affine(w, "wide1k.b", {512, k}, 64, 4, 52021);
    affine(w, "wide4k.a", {4096, k}, 64, 4, 52030);
    affine(w, "wide4k.b", {512, k}, 64, 4, 52031);

    const Array x8 = normal({rows, k}, 52100, 1.0f);
    const Array x16 = mx::concatenate({x8, x8}, 0);
    mx::eval(x16);
    CHECK(w.ensure_nax_verify_qmv_ready() || !vf::nax_verify_qmv::available(),
          "nax_verify_qmv prevalidation failed for synthetic multi_qmv weights");

    const std::array<std::string, 3> narrow_prefixes{
        "narrow.k_proj", "narrow.v_proj", "narrow.indexer.index_qk_proj"};
    const std::array<std::string, 2> wide1k_prefixes{"wide1k.a", "wide1k.b"};
    const std::array<std::string, 2> wide4k_prefixes{"wide4k.a", "wide4k.b"};

    vf::precision::Context nax_ctx{};
    nax_ctx.plan = vf::precision::c_verify_nax_qmv;
    nax_ctx.phase = vf::precision::Phase::decode;
    nax_ctx.default_row_exact_qmv = true;

    vf::precision::Context exact_ctx{};
    exact_ctx.plan = vf::precision::exact;
    exact_ctx.phase = vf::precision::Phase::decode;
    exact_ctx.default_row_exact_qmv = true;

    // Run cold under c_verify_nax_qmv before any exact call so qualification must stay NAX-free.
    std::optional<std::vector<Array>> narrow_nax;
    std::optional<FullInputs> qsa_nax8;
    std::optional<FullInputs> qsa_nax16;
    {
        const vf::precision::Scope nax_scope(nax_ctx);
        const uint64_t mq_before = multi_qmv::counts.calls[rows];
        const auto nax_before = vf::nax_verify_qmv::calls;
        const uint64_t wide_before = vf::nax_verify_qmv::wide_calls;
        narrow_nax = multi_qmv::try_affine(w, x8, true, narrow_prefixes);
        CHECK(narrow_nax.has_value() && narrow_nax->size() == 3,
              "narrow 512x3 group must stay on multi_qmv under c_verify_nax_qmv");
        mx::eval((*narrow_nax)[0], (*narrow_nax)[1], (*narrow_nax)[2]);
        CHECK(multi_qmv::counts.calls[rows] == mq_before + 1,
              "narrow 512x3 group must increment multi_qmv calls by 1");
        CHECK(vf::nax_verify_qmv::calls == nax_before &&
              vf::nax_verify_qmv::wide_calls == wide_before,
              "narrow 512x3 group must add zero nax_verify_qmv calls");

        const uint64_t qsa_mq_before = multi_qmv::counts.calls[rows];
        const uint64_t qsa_nax_before = vf::nax_verify_qmv::calls[rows];
        qsa_nax8.emplace(full_inputs(w, "qsa", x8, true));
        mx::eval(qsa_nax8->q, qsa_nax8->k, qsa_nax8->v, qsa_nax8->index);
        CHECK(multi_qmv::counts.calls[rows] == qsa_mq_before + 1,
              "QSA full_inputs rows=8 must fuse k/v/index_qk_proj via multi_qmv under c_verify_nax_qmv");
        if (vf::nax_verify_qmv::available()) {
            CHECK(vf::nax_verify_qmv::calls[rows] == qsa_nax_before + 1,
                  "QSA full_inputs rows=8 must dispatch nax_verify_qmv only for wide q_proj");
        }

        const uint64_t qsa_wide_before = vf::nax_verify_qmv::wide_calls;
        qsa_nax16.emplace(full_inputs(w, "qsa", x16, true));
        mx::eval(qsa_nax16->q, qsa_nax16->k, qsa_nax16->v, qsa_nax16->index);
        if (vf::nax_verify_qmv::available()) {
            CHECK(vf::nax_verify_qmv::wide_calls == qsa_wide_before + 1,
                  "QSA full_inputs rows=16 must dispatch nax_verify_qmv only for wide q_proj");
        }

        if (vf::nax_verify_qmv::available()) {
            const auto check_wide_yield = [&](std::span<const std::string> prefixes, const char* tag) {
                const uint64_t mq_w = multi_qmv::counts.calls[rows];
                const uint64_t nax_w = vf::nax_verify_qmv::calls[rows];
                auto fused = multi_qmv::try_affine(w, x8, true, prefixes);
                CHECK(!fused.has_value(), "%s must yield to nax_verify_qmv under c_verify_nax_qmv", tag);
                CHECK(multi_qmv::counts.calls[rows] == mq_w, "%s must not increment multi_qmv calls", tag);
                Array y0 = w.linear(x8, prefixes[0], true);
                Array y1 = w.linear(x8, prefixes[1], true);
                mx::eval(y0, y1);
                CHECK(vf::nax_verify_qmv::calls[rows] == nax_w + 2,
                      "%s fallback linear must dispatch nax_verify_qmv", tag);
            };
            check_wide_yield(wide1k_prefixes, "wide N=1024 group");
            check_wide_yield(wide4k_prefixes, "wide N=4096 group");
        }
    }

    {
        const vf::precision::Scope exact_scope(exact_ctx);
        for (size_t i = 0; i < narrow_prefixes.size(); ++i) {
            const Array ref = w.linear(x8, narrow_prefixes[i], true);
            CHECK(mismatches((*narrow_nax)[i], ref) == 0,
                  "narrow 512x3 multi_qmv output %zu diverged from Plan::EXACT", i);
        }
        const FullInputs qsa_exact8 = full_inputs(w, "qsa", x8, true);
        CHECK(mismatches(qsa_nax8->k, qsa_exact8.k) == 0 &&
              mismatches(qsa_nax8->v, qsa_exact8.v) == 0 &&
              mismatches(qsa_nax8->index, qsa_exact8.index) == 0,
              "QSA full_inputs rows=8 narrow outputs diverged from Plan::EXACT");
        CHECK(mismatches(mx::slice(qsa_nax16->k, {0, 0}, {rows, 512}), qsa_exact8.k) == 0 &&
              mismatches(mx::slice(qsa_nax16->k, {rows, 0}, {2 * rows, 512}), qsa_exact8.k) == 0 &&
              mismatches(mx::slice(qsa_nax16->v, {0, 0}, {rows, 512}), qsa_exact8.v) == 0 &&
              mismatches(mx::slice(qsa_nax16->v, {rows, 0}, {2 * rows, 512}), qsa_exact8.v) == 0 &&
              mismatches(mx::slice(qsa_nax16->index, {0, 0}, {rows, 640}), qsa_exact8.index) == 0 &&
              mismatches(mx::slice(qsa_nax16->index, {rows, 0}, {2 * rows, 640}), qsa_exact8.index) == 0,
              "QSA full_inputs rows=16 narrow outputs diverged from rows=8 Plan::EXACT");
    }

    mx::synchronize();
    mx::clear_cache();
    std::cout << "[PASS] test_multi_qmv_narrow_exact_and_wide_nax_yield\n";
}

void test_flash_gdn_in_proj_qkv_exact_under_nax_and_controls() {
    using namespace vf::attention_detail;
    constexpr int hidden = 2048;
    constexpr int value_heads = 32;
    constexpr int key_heads = 16;
    constexpr int head_dim = 128;
    constexpr int value_width = value_heads * head_dim;
    constexpr int channels = 2 * key_heads * head_dim + value_width;

    auto init_common = [&](Weights& w, uint64_t seed_base) {
        affine(w, "gdn.in_proj_qkv", {channels, hidden}, 64, 4, seed_base + 1);
        dense(w, "gdn.in_proj_a.weight", normal({value_heads, hidden}, seed_base + 3, 0.02f));
        dense(w, "gdn.in_proj_b.weight", normal({value_heads, hidden}, seed_base + 4, 0.02f));
        dense(w, "gdn.conv1d.weight", normal({channels, 4, 1}, seed_base + 6, 0.3f));
        dense(w, "gdn.A_log", normal({value_heads}, seed_base + 7, 0.5f, mx::float32));
        dense(w, "gdn.dt_bias", normal({value_heads}, seed_base + 8, 0.5f));
        dense(w, "gdn.norm.weight",
              mx::astype(mx::add(normal({head_dim}, seed_base + 9, 0.1f), Array(1.0f)), mx::bfloat16));
    };

    // Isolate in_proj_qkv with dense in_proj_z and out_proj so NAX counts track qkv alone.
    Weights w_qkv;
    init_common(w_qkv, 53000);
    dense(w_qkv, "gdn.in_proj_z.weight", normal({value_width, hidden}, 53002, 0.02f));
    dense(w_qkv, "gdn.out_proj.weight", normal({hidden, value_width}, 53005, 0.02f));

    // Full affine projection set confirms in_proj_z and out_proj keep using NAX while qkv stays exact.
    Weights w_full;
    init_common(w_full, 53000);
    affine(w_full, "gdn.in_proj_z", {value_width, hidden}, 64, 4, 53002);
    affine(w_full, "gdn.out_proj", {hidden, value_width}, 64, 4, 53005);

    const Array x1 = normal({1, hidden}, 53101, 0.5f);
    const Array x2 = normal({2, hidden}, 53102, 0.5f);
    const Array x8_lo = normal({8, hidden}, 53103, 0.5f);
    const Array x8_hi = normal({8, hidden}, 53104, 0.5f);
    const Array x16 = mx::concatenate({x8_lo, x8_hi}, 0);
    mx::eval(x1, x2, x16);

    const bool nax_ready_qkv = w_qkv.ensure_nax_verify_qmv_ready();
    const bool nax_ready_full = w_full.ensure_nax_verify_qmv_ready();
    CHECK((nax_ready_qkv && nax_ready_full) || !vf::nax_verify_qmv::available(),
          "nax_verify_qmv prevalidation failed for synthetic GDN weights");

    vf::precision::Context exact_ctx{};
    exact_ctx.plan = vf::precision::exact;
    exact_ctx.phase = vf::precision::Phase::decode;
    exact_ctx.default_row_exact_qmv = true;

    Array ref1 = mx::zeros({1}, mx::bfloat16);
    Array ref2 = mx::zeros({1}, mx::bfloat16);
    Array ref8_lo = mx::zeros({1}, mx::bfloat16);
    Array ref8_hi = mx::zeros({1}, mx::bfloat16);
    Array ref16 = mx::zeros({1}, mx::bfloat16);
    Array ref_gd1 = mx::zeros({1}, mx::bfloat16);
    Array ref_gd8 = mx::zeros({1}, mx::bfloat16);
    vf::AttentionCache c_ref_qkv1, c_ref_qkv8, c_ref_full1, c_ref_full8;
    {
        const vf::precision::Scope exact_scope(exact_ctx);
        ref1 = delta_inputs(w_qkv, "gdn", x1, false, true).qkv;
        ref2 = delta_inputs(w_qkv, "gdn", x2, true, true).qkv;
        ref8_lo = delta_inputs(w_qkv, "gdn", x8_lo, true, true).qkv;
        ref8_hi = delta_inputs(w_qkv, "gdn", x8_hi, true, true).qkv;
        ref16 = delta_inputs(w_qkv, "gdn", x16, true, true).qkv;
        ref_gd1 = gated_delta(w_qkv, "gdn", x1, c_ref_qkv1, DeltaVariant::FlashNext);
        ref_gd8 = gated_delta(w_qkv, "gdn", x8_lo, c_ref_qkv8, DeltaVariant::FlashNext);
        const Array full_gd1 = gated_delta(w_full, "gdn", x1, c_ref_full1, DeltaVariant::FlashNext);
        const Array full_gd8 = gated_delta(w_full, "gdn", x8_lo, c_ref_full8, DeltaVariant::FlashNext);
        mx::eval(ref1, ref2, ref8_lo, ref8_hi, ref16, ref_gd1, ref_gd8, full_gd1, full_gd8,
                 *c_ref_qkv1.conv_tail, *c_ref_qkv1.recurrent,
                 *c_ref_qkv8.conv_tail, *c_ref_qkv8.recurrent,
                 *c_ref_full1.conv_tail, *c_ref_full1.recurrent,
                 *c_ref_full8.conv_tail, *c_ref_full8.recurrent);
    }

    std::optional<Array> captured_scores;
    vf::precision::Health health_slot{};
    vf::precision::Context nax_ctx{};
    nax_ctx.plan = vf::precision::c_verify_nax_qmv | vf::precision::c_verify_nax_sdpa;
    nax_ctx.phase = vf::precision::Phase::decode;
    nax_ctx.default_row_exact_qmv = true;
    nax_ctx.scores = &captured_scores;
    nax_ctx.health = &health_slot;
    nax_ctx.health_lanes = 1;
    nax_ctx.routing.row_exact_qmv = vf::precision::Override::enabled;
    {
        const vf::precision::Scope nax_scope(nax_ctx);
        const auto calls_before = vf::nax_verify_qmv::calls;
        const uint64_t wide_before = vf::nax_verify_qmv::wide_calls;

        const Array got1 = delta_inputs(w_qkv, "gdn", x1, false, true).qkv;
        const Array got2 = delta_inputs(w_qkv, "gdn", x2, true, true).qkv;
        const Array got8_lo = delta_inputs(w_qkv, "gdn", x8_lo, true, true).qkv;
        const Array got8_hi = delta_inputs(w_qkv, "gdn", x8_hi, true, true).qkv;
        const Array got16 = delta_inputs(w_qkv, "gdn", x16, true, true).qkv;
        vf::AttentionCache c_flash1, c_flash8;
        const Array got_gd1 = gated_delta(w_qkv, "gdn", x1, c_flash1, DeltaVariant::FlashNext);
        const Array got_gd8 = gated_delta(w_qkv, "gdn", x8_lo, c_flash8, DeltaVariant::FlashNext);
        mx::eval(got1, got2, got8_lo, got8_hi, got16, got_gd1, got_gd8,
                 *c_flash1.conv_tail, *c_flash1.recurrent,
                 *c_flash8.conv_tail, *c_flash8.recurrent);

        CHECK(vf::nax_verify_qmv::calls == calls_before &&
              vf::nax_verify_qmv::wide_calls == wide_before,
              "delta_inputs exact_qkv and FlashNext gated_delta must add zero nax_verify_qmv calls for in_proj_qkv");
        CHECK(mismatches(got1, ref1) == 0, "delta_inputs exact_qkv rows=1 diverged from Plan::EXACT");
        CHECK(mismatches(got2, ref2) == 0, "delta_inputs exact_qkv rows=2 diverged from Plan::EXACT");
        CHECK(mismatches(got8_lo, ref8_lo) == 0 && mismatches(got8_hi, ref8_hi) == 0,
              "delta_inputs exact_qkv rows=8 diverged from Plan::EXACT");
        CHECK(mismatches(got16, ref16) == 0,
              "delta_inputs exact_qkv rows=16 diverged from Plan::EXACT");
        CHECK(mismatches(mx::slice(got16, {0, 0}, {8, channels}), ref8_lo) == 0 &&
              mismatches(mx::slice(got16, {8, 0}, {16, channels}), ref8_hi) == 0,
              "delta_inputs exact_qkv rows=16 diverged from rows=8 slice by slice");
        CHECK(mismatches(got_gd1, ref_gd1) == 0 && mismatches(got_gd8, ref_gd8) == 0,
              "FlashNext gated_delta diverged from Plan::EXACT under c_verify_nax_qmv");
        CHECK(mismatches(*c_flash1.conv_tail, *c_ref_qkv1.conv_tail) == 0 &&
              mismatches(*c_flash1.recurrent, *c_ref_qkv1.recurrent) == 0 &&
              mismatches(*c_flash8.conv_tail, *c_ref_qkv8.conv_tail) == 0 &&
              mismatches(*c_flash8.recurrent, *c_ref_qkv8.recurrent) == 0,
              "FlashNext gated_delta recurrent state diverged from Plan::EXACT");
        CHECK(vf::precision::current().plan ==
                  (vf::precision::c_verify_nax_qmv | vf::precision::c_verify_nax_sdpa) &&
              vf::precision::current().scores == &captured_scores &&
              vf::precision::current().health == &health_slot &&
              vf::precision::current().health_lanes == 1 &&
              vf::precision::current().routing.row_exact_qmv == vf::precision::Override::enabled,
              "outer precision context fields must stay intact after delta_inputs exact_qkv");

        if (nax_ready_qkv && nax_ready_full) {
            // Positive control: default delta_inputs (exact_qkv=false) dispatches in_proj_qkv on NAX.
            const uint64_t def8_before = vf::nax_verify_qmv::calls[8];
            const uint64_t def16_before = vf::nax_verify_qmv::wide_calls;
            const auto def8 = delta_inputs(w_qkv, "gdn", x8_lo, true, false);
            const auto def16 = delta_inputs(w_qkv, "gdn", x16, true, false);
            mx::eval(def8.qkv, def16.qkv);
            CHECK(vf::nax_verify_qmv::calls[8] == def8_before + 1 &&
                  vf::nax_verify_qmv::wide_calls == def16_before + 1,
                  "positive control default delta_inputs in_proj_qkv must hit nax_verify_qmv");

            // Positive control: exact_qkv keeps qkv exact while in_proj_z still hits NAX.
            const uint64_t full_z8_before = vf::nax_verify_qmv::calls[8];
            const uint64_t full_z16_before = vf::nax_verify_qmv::wide_calls;
            const auto full_d8 = delta_inputs(w_full, "gdn", x8_lo, true, true);
            const auto full_d16 = delta_inputs(w_full, "gdn", x16, true, true);
            mx::eval(full_d8.qkv, full_d8.z, full_d16.qkv, full_d16.z);
            CHECK(vf::nax_verify_qmv::calls[8] == full_z8_before + 1 &&
                  vf::nax_verify_qmv::wide_calls == full_z16_before + 1,
                  "delta_inputs exact_qkv must still dispatch in_proj_z on nax_verify_qmv");
            CHECK(mismatches(full_d8.qkv, ref8_lo) == 0 && mismatches(full_d16.qkv, ref16) == 0,
                  "delta_inputs exact_qkv qkv diverged when in_proj_z uses nax_verify_qmv");

            // Positive control: FlashNext gated_delta hits NAX on in_proj_z and out_proj (2 calls)
            // while keeping conv_tail and recurrent state bit-exact with Plan::EXACT.
            const uint64_t flash1_before = vf::nax_verify_qmv::calls[1];
            const uint64_t flash8_before = vf::nax_verify_qmv::calls[8];
            vf::AttentionCache c_full_flash1, c_full_flash8;
            const Array full_gd1 = gated_delta(w_full, "gdn", x1, c_full_flash1, DeltaVariant::FlashNext);
            const Array full_gd8 = gated_delta(w_full, "gdn", x8_lo, c_full_flash8, DeltaVariant::FlashNext);
            mx::eval(full_gd1, full_gd8,
                     *c_full_flash1.conv_tail, *c_full_flash1.recurrent,
                     *c_full_flash8.conv_tail, *c_full_flash8.recurrent);
            CHECK(vf::nax_verify_qmv::calls[1] == flash1_before + 2 &&
                  vf::nax_verify_qmv::calls[8] == flash8_before + 2,
                  "FlashNext gated_delta must dispatch in_proj_z and out_proj on nax_verify_qmv");
            CHECK(mismatches(*c_full_flash1.conv_tail, *c_ref_full1.conv_tail) == 0 &&
                  mismatches(*c_full_flash1.recurrent, *c_ref_full1.recurrent) == 0 &&
                  mismatches(*c_full_flash8.conv_tail, *c_ref_full8.conv_tail) == 0 &&
                  mismatches(*c_full_flash8.recurrent, *c_ref_full8.recurrent) == 0,
                  "FlashNext gated_delta state must stay bit-exact when in_proj_z and out_proj use NAX");

            // Positive control: DenseQwen gated_delta hits NAX on in_proj_qkv, in_proj_z and out_proj (3 calls).
            const uint64_t dense1_before = vf::nax_verify_qmv::calls[1];
            const uint64_t dense8_before = vf::nax_verify_qmv::calls[8];
            vf::AttentionCache c_dense1, c_dense8;
            const Array dense_gd1 = gated_delta(w_full, "gdn", x1, c_dense1, DeltaVariant::DenseQwen);
            const Array dense_gd8 = gated_delta(w_full, "gdn", x8_lo, c_dense8, DeltaVariant::DenseQwen);
            mx::eval(dense_gd1, dense_gd8);
            CHECK(vf::nax_verify_qmv::calls[1] == dense1_before + 3 &&
                  vf::nax_verify_qmv::calls[8] == dense8_before + 3,
                  "DenseQwen gated_delta must still dispatch in_proj_qkv, in_proj_z and out_proj on nax_verify_qmv");
        }
    }

    mx::synchronize();
    mx::clear_cache();
    std::cout << "[PASS] test_flash_gdn_in_proj_qkv_exact_under_nax_and_controls\n";
}

}  // namespace

int main() {
    const auto t0 = std::chrono::steady_clock::now();
    mx::set_default_device(mx::Device::gpu);
    mx::set_cache_limit(size_t{128} << 20);
    mx::reset_peak_memory();
    try {
        test_clamp_even_verify_rows();
        test_sentinel_ema_circuit_breaker_and_recovery();
        test_post_layer_tap_mapping_and_rounding();
        test_post_layer_hc_mean4_fused_0ulp_and_guards();
        const auto active_before_flash80 = mx::get_active_memory();
        test_post_layer_taps_across_flash_entry_points();
        mx::synchronize();
        mx::clear_cache();
        std::cout << "flash80 fixture memory bytes active_before=" << active_before_flash80
                  << " active_after=" << mx::get_active_memory()
                  << " peak=" << mx::get_peak_memory() << '\n';

        std::vector<uint8_t> plan;
        for (int i = 0; i < trunk_layers; ++i) {
            plan.push_back(static_cast<uint8_t>((i % 4 != 3 ? 1 : 0) | (i == 1 ? 2 : 0)));
        }
        void* handle = nullptr;
        char err[512]{};
        CHECK(vf_text_model_new(plan.data(), plan.size(), eos_token, qwen4_geo.top_k, true,
                                64, 8, 0, false, false, &handle, err, sizeof(err)) == 0,
              "vf_text_model_new failed: %s", err);
        auto& shared_model = *static_cast<vf::Model*>(handle);
        build_qwen4_trunk_without_mtp(shared_model, qwen4_geo);
        CHECK(vf_text_model_check(handle, err, sizeof(err)) == 0, "vf_text_model_check failed: %s", err);
        auto dflash_model = make_synthetic_dflash2_model(
            qwen4_geo.hidden, 2, 8, 2048, vf::vocabulary, {0, 1, 2}, DraftQuant::Q4, 9200);
        mx::synchronize();
        mx::clear_cache();

        test_tap_buffer_1m_window_and_hc_paths(shared_model, dflash_model);
        test_qwen4_e2e_verify_and_bit_exact_parity(shared_model, dflash_model);
        test_qwen4_dflash2_constrained_parity(shared_model, dflash_model);
        test_qwen4_dflash2_history_copy(shared_model, dflash_model);
        test_flash_dflash2_batch_driver_offset4_nan_and_rollback(shared_model, dflash_model);
        test_flash_dflash2_lanes_e2e_parity_w1_to_w4(shared_model, dflash_model);
        test_dflash2_batch_trunk_32row_and_16row_copy(shared_model, dflash_model);
        test_flash_dflash2_dual_block_and_pending_inputs(shared_model, dflash_model);
        test_moe_shared_expert_width_parity_under_nax_scope(shared_model);
        test_dflash2_repropose_exact_scope_and_width_parity(shared_model, dflash_model);
        test_has_flash_dflash2_nax_projections_cases();
        test_multi_qmv_narrow_exact_and_wide_nax_yield();
        test_flash_gdn_in_proj_qkv_exact_under_nax_and_controls();
        test_dflash2_nocache_load_and_guards(handle);
        test_dflash2_c_ffi_smoke(handle);

        dflash_model.reset();
        vf_text_model_free(handle);
        mx::synchronize();
        mx::clear_cache();
    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << '\n';
        return 1;
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double peak_mib = static_cast<double>(mx::get_peak_memory()) / (1024.0 * 1024.0);
    std::cout << "All native_flash_dflash2 tests passed in " << secs
              << "s (peak_metal_mib=" << peak_mib << ", failures=" << failures << ")\n";
    return failures == 0 ? 0 : 1;
}
