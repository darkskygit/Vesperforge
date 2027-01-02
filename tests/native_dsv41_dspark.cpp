// DeepSeek-V4.1 3-layer DSpark speculative draft parity suite (4L trunk + 3L DSpark).
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     native/deepseek41.cpp tests/native_dsv41_dspark.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_dsv41_dspark
//   /tmp/native_dsv41_dspark

#include "deepseek41.hpp"
#include "flash_mtp.hpp"
#include "sampling_readout.hpp"

#include <algorithm>
#include <array>
#include <barrier>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace vf;
using namespace vf::dsv41;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        throw std::runtime_error(msg);
    }
}

Array synth_array(const mx::Shape& shape, mx::Dtype dtype, uint32_t seed, float scale) {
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

void assert_exact_f32(const Array& a_in, const Array& b_in, const std::string& label) {
    auto a = mx::contiguous(mx::astype(a_in, mx::float32));
    auto b = mx::contiguous(mx::astype(b_in, mx::float32));
    mx::eval({a, b});
    require(a.shape() == b.shape(), label + ": shape mismatch");
    const float* pa = a.data<float>();
    const float* pb = b.data<float>();
    for (size_t i = 0; i < a.size(); ++i) {
        const uint32_t ba = std::bit_cast<uint32_t>(pa[i]);
        const uint32_t bb = std::bit_cast<uint32_t>(pb[i]);
        if (ba != bb) {
            std::fprintf(stderr, "FAIL [%s]: idx=%zu a=0x%08x b=0x%08x\n",
                         label.c_str(), i, ba, bb);
            throw std::runtime_error(label + ": f32 bit mismatch");
        }
    }
}

void assert_exact_bf16(const Array& a_in, const Array& b_in, const std::string& label) {
    auto a = mx::contiguous(mx::astype(a_in, mx::bfloat16));
    auto b = mx::contiguous(mx::astype(b_in, mx::bfloat16));
    mx::eval({a, b});
    require(a.shape() == b.shape(), label + ": shape mismatch");
    const auto* pa = reinterpret_cast<const uint16_t*>(a.data<mx::bfloat16_t>());
    const auto* pb = reinterpret_cast<const uint16_t*>(b.data<mx::bfloat16_t>());
    for (size_t i = 0; i < a.size(); ++i) {
        if (pa[i] != pb[i]) {
            std::fprintf(stderr, "FAIL [%s]: idx=%zu a=0x%04x b=0x%04x\n",
                         label.c_str(), i, pa[i], pb[i]);
            throw std::runtime_error(label + ": bf16 bit mismatch");
        }
    }
}

Config make_dspark_mini_config(std::vector<int> target_layers = {1, 2, 3}) {
    Config cfg = Config::mini_4();
    cfg.dspark_num_stages = 3;
    cfg.dspark_block_size = 5;
    cfg.dspark_noise_token_id = 250;
    cfg.dspark_target_layer_ids = std::move(target_layers);
    cfg.dspark_markov_rank = 16;
    cfg.dspark_n_routed_experts = 6;
    cfg.dspark_num_experts_per_tok = 2;
    cfg.dspark_ring_size = 32;
    cfg.validate();
    return cfg;
}

Model build_mini_dspark_model(const Config& cfg, uint32_t seed = 77u) {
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

        if (cfg.has_engram(l)) {
            const std::string ep = lp + ".engram";
            add(ep + ".wkv.weight",
                {(cfg.hc_mult + 1) * cfg.hidden_size, cfg.engram_n_cols * cfg.engram_head_dim},
                mx::bfloat16, 0.08f);
            add(ep + ".q_weight", {cfg.hc_mult, cfg.hidden_size}, mx::float32, 0.8f);
            add(ep + ".k_weight", {cfg.hc_mult, cfg.hidden_size}, mx::float32, 0.8f);
        }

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

    if (cfg.has_dspark()) {
        const std::string p0 = pfx + ".mtp.0";
        const int tap_in = static_cast<int>(cfg.dspark_target_layer_ids.size()) * cfg.hidden_size;
        add(p0 + ".main_proj.weight", {cfg.hidden_size, tap_in}, mx::bfloat16, 0.08f);
        add(p0 + ".main_norm.weight", {cfg.hidden_size}, mx::bfloat16, 0.9f);

        for (int st = 0; st < cfg.dspark_num_stages; ++st) {
            const std::string sp = pfx + ".mtp." + std::to_string(st);
            add_ones(sp + ".attn_norm.weight", {cfg.hidden_size}, mx::float32);
            add_ones(sp + ".ffn_norm.weight", {cfg.hidden_size}, mx::float32);
            add(sp + ".hc_attn_fn", {mix_hc, hc_dim}, mx::float32, 0.05f);
            add(sp + ".hc_ffn_fn", {mix_hc, hc_dim}, mx::float32, 0.05f);
            add(sp + ".hc_attn_base", {mix_hc}, mx::float32, 0.1f);
            add(sp + ".hc_ffn_base", {mix_hc}, mx::float32, 0.1f);
            add(sp + ".hc_attn_scale", {3}, mx::float32, 0.25f);
            add(sp + ".hc_ffn_scale", {3}, mx::float32, 0.25f);

            const std::string ap = sp + ".attn";
            add(ap + ".attn_sink", {cfg.num_heads}, mx::float32, 0.4f);
            add(ap + ".wq_a.weight", {cfg.q_lora_rank, cfg.hidden_size}, mx::bfloat16);
            add_ones(ap + ".q_norm.weight", {cfg.q_lora_rank}, mx::float32);
            add(ap + ".wq_b.weight", {cfg.num_heads * cfg.head_dim, cfg.q_lora_rank}, mx::bfloat16);
            add(ap + ".wkv.weight", {cfg.head_dim, cfg.hidden_size}, mx::bfloat16);
            add_ones(ap + ".kv_norm.weight", {cfg.head_dim}, mx::float32);
            add(ap + ".wo_a.weight", {cfg.o_groups * cfg.o_lora_rank, heads_per_group * cfg.head_dim}, mx::bfloat16);
            add(ap + ".wo_b.weight", {cfg.hidden_size, cfg.o_groups * cfg.o_lora_rank}, mx::bfloat16);

            const std::string fp = sp + ".ffn";
            add(fp + ".gate.weight", {cfg.dspark_n_routed_experts, cfg.hidden_size}, mx::float32, 0.1f);
            add(fp + ".gate.bias", {cfg.dspark_n_routed_experts}, mx::float32, 0.05f);
            add(fp + ".gate.bias_vl", {cfg.dspark_n_routed_experts}, mx::float32, 0.05f);
            const std::string ep = fp + ".experts";
            add(ep + ".w1.weight", {cfg.dspark_n_routed_experts, cfg.moe_inter_dim, cfg.hidden_size}, mx::bfloat16, 0.06f);
            add(ep + ".w3.weight", {cfg.dspark_n_routed_experts, cfg.moe_inter_dim, cfg.hidden_size}, mx::bfloat16, 0.06f);
            add(ep + ".w2.weight", {cfg.dspark_n_routed_experts, cfg.hidden_size, cfg.moe_inter_dim}, mx::bfloat16, 0.06f);
            const std::string shp = fp + ".shared_experts";
            add(shp + ".w1.weight", {cfg.moe_inter_dim, cfg.hidden_size}, mx::bfloat16, 0.06f);
            add(shp + ".w3.weight", {cfg.moe_inter_dim, cfg.hidden_size}, mx::bfloat16, 0.06f);
            add(shp + ".w2.weight", {cfg.hidden_size, cfg.moe_inter_dim}, mx::bfloat16, 0.06f);
        }

        const std::string lp = pfx + ".mtp." + std::to_string(cfg.dspark_num_stages - 1);
        add_ones(lp + ".norm.weight", {cfg.hidden_size}, mx::bfloat16);
        add(lp + ".markov_head.embed.weight", {cfg.vocab_size, cfg.dspark_markov_rank}, mx::bfloat16, 0.12f);
        add(lp + ".markov_head.head.weight", {cfg.vocab_size, cfg.dspark_markov_rank}, mx::bfloat16, 0.12f);
        add(lp + ".confidence_head.proj.weight", {1, cfg.hidden_size + cfg.dspark_markov_rank}, mx::bfloat16, 0.2f);
    }

    return Model(cfg, std::move(w), pfx);
}

void test_tap_mean_folding() {
    std::printf("[1/8] Tap 4-stream FP32 left-associative mean folding...\n");
    const int n = 7;
    const int hc = 4;
    const int dim = 64;
    auto h = synth_array({n, hc, dim}, mx::bfloat16, 101u, 1.3f);
    auto actual = fold_tap_mean_bf16(h);

    auto hf = mx::contiguous(mx::astype(h, mx::float32));
    mx::eval(hf);
    const float* hp = hf.data<float>();
    std::vector<float> expected(static_cast<size_t>(n * dim));
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < dim; ++c) {
            const float h0 = hp[(r * hc + 0) * dim + c];
            const float h1 = hp[(r * hc + 1) * dim + c];
            const float h2 = hp[(r * hc + 2) * dim + c];
            const float h3 = hp[(r * hc + 3) * dim + c];
            expected[static_cast<size_t>(r * dim + c)] = 0.25f * (((h0 + h1) + h2) + h3);
        }
    }
    Array exp_arr(expected.data(), {n, dim}, mx::float32);
    assert_exact_bf16(actual, mx::astype(exp_arr, mx::bfloat16), "fold_tap_mean_bf16");

    for (int rows : {1, 4, 6, 16}) {
        std::vector<Array> taps, expected_taps;
        for (int i = 0; i < 3; ++i) {
            taps.push_back(synth_array({rows, 4, 5120}, mx::bfloat16, 521 + i, 1.3f));
            expected_taps.push_back(fold_tap_mean_bf16(taps.back()));
        }
        const auto before = dspark_tap_concat_calls;
        const auto fused = fold_tap_mean_concat3_bf16_gpu(taps);
        require(dspark_tap_concat_calls == before + 1 && fused.dtype() == mx::bfloat16,
                "expected a single three-tap BF16 dispatch");
        assert_exact_bf16(fused, mx::concatenate(expected_taps, -1), "three folded taps");
        taps.pop_back();
        expected_taps.pop_back();
        assert_exact_bf16(fold_tap_mean_concat3_bf16_gpu(taps), mx::concatenate(expected_taps, -1),
                          "two folded taps");
        require(dspark_tap_concat_calls == before + 1, "two taps must use the stock fold");
    }
}

void test_bidirectional_vs_causal_and_no_ring_mutation() {
    std::printf("[2/8] Bidirectional block attention vs causal contrast and ring immutability...\n");
    const int block_len = 5;
    const int hist_len = 6;
    const int num_heads = 8;
    const int head_dim = 64;

    auto q = synth_array({block_len, num_heads, head_dim}, mx::bfloat16, 201u, 0.4f);
    auto kv_hist = synth_array({hist_len, head_dim}, mx::bfloat16, 202u, 0.4f);
    auto kv_blk_a = synth_array({block_len, head_dim}, mx::bfloat16, 203u, 0.4f);
    auto kv_blk_b = mx::slice_update(
        kv_blk_a, synth_array({1, head_dim}, mx::bfloat16, 299u, 1.5f),
        {block_len - 1, 0}, {block_len, head_dim});
    auto sink = synth_array({num_heads}, mx::float32, 204u, 0.5f);

    auto out_bidir_a = dspark_block_attention(q, kv_hist, kv_blk_a, sink, head_dim, false);
    auto out_bidir_b = dspark_block_attention(q, kv_hist, kv_blk_b, sink, head_dim, false);
    auto out_causal_a = dspark_block_attention(q, kv_hist, kv_blk_a, sink, head_dim, true);
    auto out_causal_b = dspark_block_attention(q, kv_hist, kv_blk_b, sink, head_dim, true);

    // Causal row 0 must ignore block key B-1.
    auto c0_a = mx::slice(out_causal_a, {0, 0, 0}, {1, num_heads, head_dim});
    auto c0_b = mx::slice(out_causal_b, {0, 0, 0}, {1, num_heads, head_dim});
    assert_exact_bf16(c0_a, c0_b, "causal_row0_ignores_future");

    // Bidirectional row 0 must attend to block key B-1 and differ from causal row 0.
    auto b0_a = mx::contiguous(mx::astype(mx::slice(out_bidir_a, {0, 0, 0}, {1, num_heads, head_dim}), mx::float32));
    auto b0_b = mx::contiguous(mx::astype(mx::slice(out_bidir_b, {0, 0, 0}, {1, num_heads, head_dim}), mx::float32));
    auto c0_af = mx::contiguous(mx::astype(c0_a, mx::float32));
    mx::eval({b0_a, b0_b, c0_af});
    bool bidir_changed = false;
    bool bidir_differs_causal = false;
    for (size_t i = 0; i < b0_a.size(); ++i) {
        if (b0_a.data<float>()[i] != b0_b.data<float>()[i]) bidir_changed = true;
        if (b0_a.data<float>()[i] != c0_af.data<float>()[i]) bidir_differs_causal = true;
    }
    require(bidir_changed, "bidirectional row 0 did not attend to future block key");
    require(bidir_differs_causal, "bidirectional attention matched causal attention");

    // Verify propose_dspark_block never mutates session.dspark_rings.
    Config cfg = make_dspark_mini_config({1, 2, 3});
    Model model = build_mini_dspark_model(cfg, 301u);
    Session session(cfg);
    std::vector<Session*> sessions{&session};
    std::vector<Array> logits;
    PrefillSegment seg{.tokens = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}, .flush_cone = true, .emit_logits = true};
    forward_prefill_cohort(model, sessions, {seg}, nullptr, vf::precision::exact, false, logits);

    std::vector<Array> before_rings;
    for (const auto& ring : session.dspark_rings) {
        before_rings.push_back(mx::copy(ring.ring_array()));
    }
    mx::eval(before_rings);

    auto prop = forward_dspark_propose(model, session, 42u, 5, 0.0f, true);
    require(prop.draft_tokens.size() == 5, "expected 5 DSpark draft tokens");
    for (size_t s = 0; s < session.dspark_rings.size(); ++s) {
        require(session.dspark_rings[s].length() == 10, "dspark_ring length mutated during propose");
        assert_exact_bf16(session.dspark_rings[s].ring_array(), before_rings[s], "dspark_ring_immutable");
    }
}

void test_main_proj_norm_and_trailing_kv_proj_only() {
    std::printf("[3/8] main_proj -> main_norm order and trailing-window kv_proj_only with DS_CONE...\n");
    // Target layers {2, 3} all live >= candidate_source_layer (2), so DS_CONE runs cleanly.
    Config cfg = make_dspark_mini_config({2, 3});
    Model model = build_mini_dspark_model(cfg, 401u);

    // Prefill > dspark_ring_size (32) tokens in two chunks with DS_CONE vs without DS_CONE.
    std::vector<int32_t> prompt(44);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = static_cast<int32_t>((i * 17 + 5) % 200);
    }

    Session s_plain(cfg);
    std::vector<Session*> p_vec{&s_plain};
    std::vector<Array> p_logits;
    forward_prefill_cohort(model, p_vec, {{.tokens = prompt, .flush_cone = true, .emit_logits = true}},
                           nullptr, vf::precision::exact, false, p_logits);

    Session s_cone(cfg);
    std::vector<Session*> c_vec{&s_cone};
    std::vector<Array> c_logits;
    std::vector<int32_t> chunk1(prompt.begin(), prompt.begin() + 24);
    std::vector<int32_t> chunk2(prompt.begin() + 24, prompt.end());
    forward_prefill_cohort(model, c_vec, {{.tokens = chunk1, .flush_cone = false, .emit_logits = false}},
                           nullptr, vf::precision::exact, true, c_logits);
    forward_prefill_cohort(model, c_vec, {{.tokens = chunk2, .flush_cone = true, .emit_logits = true}},
                           nullptr, vf::precision::exact, true, c_logits);

    require(s_plain.dspark_warm() && s_cone.dspark_warm(), "DSpark rings must be warm after prefill");
    for (int st = 0; st < cfg.dspark_num_stages; ++st) {
        require(s_plain.dspark_rings[static_cast<size_t>(st)].length() == 44, "plain ring length");
        require(s_cone.dspark_rings[static_cast<size_t>(st)].length() == 44, "cone ring length");
        auto win_p = s_plain.dspark_rings[static_cast<size_t>(st)].read_window_gpu(44);
        auto win_c = s_cone.dspark_rings[static_cast<size_t>(st)].read_window_gpu(44);
        assert_exact_bf16(win_p, win_c, "cone_vs_plain_dspark_window");
    }

    // Verify main_norm is applied after main_proj by mutating main_norm.weight and checking output changes.
    Session s_direct(cfg);
    std::vector<Array> fake_taps{
        synth_array({4, cfg.hidden_size}, mx::bfloat16, 410u, 0.3f),
        synth_array({4, cfg.hidden_size}, mx::bfloat16, 411u, 0.3f),
    };
    inject_dspark_context_kv(model.weights, model.prefix, cfg, s_direct, fake_taps, 0, true);
    auto before_w = mx::copy(s_direct.dspark_rings[0].read_window_gpu(4));
    mx::eval(before_w);

    auto saved_norm = model.weights.get("language_model.mtp.0.main_norm.weight");
    model.weights.tensors.insert_or_assign(
        "language_model.mtp.0.main_norm.weight",
        mx::multiply(saved_norm, Array(2.5f, mx::bfloat16)));
    Session s_scaled(cfg);
    inject_dspark_context_kv(model.weights, model.prefix, cfg, s_scaled, fake_taps, 0, true);
    auto after_w = mx::contiguous(mx::astype(s_scaled.dspark_rings[0].read_window_gpu(4), mx::float32));
    auto before_f = mx::contiguous(mx::astype(before_w, mx::float32));
    mx::eval({after_w, before_f});
    bool norm_affected = false;
    for (size_t i = 0; i < after_w.size(); ++i) {
        if (after_w.data<float>()[i] != before_f.data<float>()[i]) {
            norm_affected = true;
            break;
        }
    }
    require(norm_affected, "main_norm.weight must affect injected context KV");
}

void test_switching_independent_cone_cohorts_releases_midpoints() {
    const auto cfg = make_dspark_mini_config({2, 3});
    const auto model = build_mini_dspark_model(cfg, 1618u);
    constexpr size_t width = MAX_PREFILL_LANES;
    std::array<std::vector<Session>, 2> deferred;
    std::array<std::vector<Session>, 2> reference;
    for (size_t group = 0; group < deferred.size(); ++group) {
        for (size_t lane = 0; lane < width; ++lane) {
            deferred[group].emplace_back(cfg);
            reference[group].emplace_back(cfg);
        }
    }
    const auto prefill = [&](size_t group, int chunk, bool final) {
        std::vector<Session*> lanes, serial;
        std::vector<PrefillSegment> segments;
        for (size_t i = 0; i < width; ++i) {
            lanes.push_back(&deferred[group][i]);
            serial.push_back(&reference[group][i]);
            std::vector<int32_t> ids(4 + i);
            for (size_t r = 0; r < ids.size(); ++r) {
                ids[r] = static_cast<int32_t>(1 + group * 61 + i * 13 + chunk * 3 + r);
            }
            segments.push_back({.tokens = std::move(ids), .flush_cone = final, .emit_logits = final});
        }
        std::vector<Array> actual, expected;
        forward_prefill_cohort(model, lanes, segments, nullptr, vf::precision::exact, true, actual);
        forward_prefill_cohort(model, serial, segments, nullptr, vf::precision::exact, false, expected);
        if (final) {
            for (size_t i = 0; i < width; ++i) {
                assert_exact_f32(actual[i], expected[i], "switched Cone final prefill");
            }
        }
    };
    const auto holds_midpoints = [&](size_t group, bool expected) {
        for (const auto& lane : deferred[group]) {
            require(cone_midpoint_resident(lane) == expected, "wrong deferred midpoint residency after cohort switch");
        }
    };

    prefill(0, 0, false);
    const auto first = cone_cohort_id(deferred[0].front());
    prefill(0, 1, false);
    require(first != 0 && cone_cohort_id(deferred[0].front()) == first, "second chunk lost cohort A");
    holds_midpoints(0, true);
    prefill(1, 0, false);
    const auto second = cone_cohort_id(deferred[1].front());
    prefill(1, 1, false);
    require(second != 0 && cone_cohort_id(deferred[1].front()) == second, "second chunk lost cohort B");
    holds_midpoints(0, false);
    holds_midpoints(1, true);
    prefill(0, 2, false);
    require(cone_cohort_id(deferred[0].front()) != first, "resumed A kept its retired cohort");
    holds_midpoints(0, true);
    holds_midpoints(1, false);
    prefill(0, 3, true);
    prefill(1, 2, true);
    for (size_t group = 0; group < deferred.size(); ++group) {
        holds_midpoints(group, false);
        for (size_t i = 0; i < width; ++i) {
            auto& lane = deferred[group][i];
            auto& ref = reference[group][i];
            std::vector<Session*> lane_arg{&lane}, ref_arg{&ref};
            Array actual(0.0f), expected(0.0f);
            forward_decode_batch(model, lane_arg, {17}, nullptr, nullptr, vf::precision::exact, actual, true);
            forward_decode_batch(model, ref_arg, {17}, nullptr, nullptr, vf::precision::exact, expected, true);
            assert_exact_f32(actual, expected, "switched Cone continuation logits");
            for (size_t stage = 0; stage < lane.dspark_rings.size(); ++stage) {
                const auto& actual_ring = lane.dspark_rings[stage];
                const auto& expected_ring = ref.dspark_rings[stage];
                require(actual_ring.length() == expected_ring.length() &&
                        actual_ring.valid_start() == expected_ring.valid_start(),
                        "switched Cone changed the DSpark ring frontier");
                assert_exact_bf16(actual_ring.read_window_gpu(lane.cursor), expected_ring.read_window_gpu(ref.cursor),
                                  "switched Cone DSpark window");
            }
        }
    }
    std::puts("[Cone] two four-lane cohorts release deferred midpoints and preserve DSpark across A/B/A");
}

void test_ring_zero_copy_rollback() {
    std::printf("[4/8] DSpark ring partial-rejection zero-copy rollback...\n");
    Config cfg = make_dspark_mini_config({1, 2, 3});
    const int init_len = 20;
    DsparkRing ring(cfg.dspark_ring_size, cfg.window_size, cfg.head_dim);
    auto init_kv = synth_array({init_len, cfg.head_dim}, mx::bfloat16, 501u, 0.5f);
    ring.write_rows_gpu(0, init_kv);
    auto expected_win = mx::copy(ring.read_window_gpu(init_len));
    mx::eval(expected_win);

    // Speculatively write 6 rows, then zero-copy rollback keeping only 2 rows.
    auto spec_kv = synth_array({6, cfg.head_dim}, mx::bfloat16, 502u, 0.9f);
    ring.write_rows_gpu(init_len, spec_kv);
    require(ring.length() == init_len + 6, "dspark ring length after speculative write");
    ring.truncate_zero_copy(init_len + 2);
    require(ring.length() == init_len + 2, "dspark ring length after partial rollback");

    // History window ending at init_len must still match bit-for-bit (zero-copy slack preserved).
    auto win_before = ring.read_window_gpu(init_len);
    assert_exact_bf16(win_before, expected_win, "zero_copy_rollback_preserves_history");
}

void test_markov_tie_break_and_confidence_truncation() {
    std::printf("[5/8] Sequential Markov head tie-break and confidence head truncation...\n");
    Config cfg = make_dspark_mini_config({1, 2, 3});
    Model model = build_mini_dspark_model(cfg, 601u);

    // Force base logits to zero and make Markov head drive exact deterministic chain:
    // anchor 10 -> 11 -> 12 -> 13 -> 14 -> 15, with tie at step 0 between token 11 and 20
    // (must pick lowest ID = 11).
    model.weights.tensors.insert_or_assign(
        "language_model.head.weight", mx::zeros({cfg.vocab_size, cfg.hidden_size}, mx::float32));

    std::vector<float> m_embed(static_cast<size_t>(cfg.vocab_size * cfg.dspark_markov_rank), 0.0f);
    std::vector<float> m_head(static_cast<size_t>(cfg.vocab_size * cfg.dspark_markov_rank), 0.0f);
    for (int step = 0; step < 5; ++step) {
        const int prev = 10 + step;
        const int next = 11 + step;
        m_embed[static_cast<size_t>(prev * cfg.dspark_markov_rank + step)] = 1.0f;
        m_head[static_cast<size_t>(next * cfg.dspark_markov_rank + step)] = 4.0f;
        if (step == 0) {
            // Exact tie at higher token ID 20 must lose to lowest ID 11.
            m_head[static_cast<size_t>(20 * cfg.dspark_markov_rank + step)] = 4.0f;
        }
    }
    const std::string lp = "language_model.mtp.2";
    model.weights.tensors.insert_or_assign(
        lp + ".markov_head.embed.weight",
        mx::astype(Array(m_embed.data(), {cfg.vocab_size, cfg.dspark_markov_rank}, mx::float32), mx::bfloat16));
    model.weights.tensors.insert_or_assign(
        lp + ".markov_head.head.weight",
        mx::astype(Array(m_head.data(), {cfg.vocab_size, cfg.dspark_markov_rank}, mx::float32), mx::bfloat16));

    // Confidence projection reads only the Markov latent slice [hidden_size .. hidden_size + rank):
    // give steps 0, 1 positive confidence (+3.0 -> prob ~0.953) and step 2 negative (-3.0 -> prob ~0.047).
    std::vector<float> conf_w(static_cast<size_t>(cfg.hidden_size + cfg.dspark_markov_rank), 0.0f);
    conf_w[static_cast<size_t>(cfg.hidden_size + 0)] = 3.0f;
    conf_w[static_cast<size_t>(cfg.hidden_size + 1)] = 3.0f;
    conf_w[static_cast<size_t>(cfg.hidden_size + 2)] = -3.0f;
    conf_w[static_cast<size_t>(cfg.hidden_size + 3)] = 3.0f;
    conf_w[static_cast<size_t>(cfg.hidden_size + 4)] = 3.0f;
    model.weights.tensors.insert_or_assign(
        lp + ".confidence_head.proj.weight",
        mx::astype(Array(conf_w.data(), {1, cfg.hidden_size + cfg.dspark_markov_rank}, mx::float32), mx::bfloat16));

    Session session(cfg);
    std::vector<Session*> sessions{&session};
    std::vector<Array> logits;
    forward_prefill_cohort(model, sessions, {{.tokens = {1, 2, 3, 4, 5}, .flush_cone = true, .emit_logits = true}},
                           nullptr, vf::precision::exact, false, logits);

    // Default threshold=0.0f with always_eval_confidence=false skips confidence_head.
    auto skipped_conf = forward_dspark_propose(model, session, 10u, 5, 0.0f, true, false, false);
    require(skipped_conf.draft_tokens == std::vector<uint32_t>({11, 12, 13, 14, 15}),
            "sequential Markov chain with lowest-ID tie-break mismatch");
    require(skipped_conf.confidence_probs.empty(),
            "confidence_head must be skipped when threshold=0 and always_eval_confidence=false");

    // Passing always_eval_confidence=true evaluates confidence_head without truncating.
    auto full_prop = forward_dspark_propose(model, session, 10u, 5, 0.0f, true, false, true);
    require(full_prop.draft_tokens == std::vector<uint32_t>({11, 12, 13, 14, 15}),
            "sequential Markov chain mismatch with confidence enabled");
    require(full_prop.confidence_probs.size() == 5, "confidence probs size");
    require(full_prop.confidence_probs[0] > 0.9f && full_prop.confidence_probs[1] > 0.9f &&
                full_prop.confidence_probs[2] < 0.1f,
            "confidence probabilities did not match [hidden_before_norm, markov_latent] layout");

    auto trunc_prop = forward_dspark_propose(model, session, 10u, 5, 0.5f, true, false, false);
    require(trunc_prop.draft_tokens == std::vector<uint32_t>({11, 12}),
            "confidence threshold truncation must stop at step 2");

    // Every step has confidence logit +1.0 (prob ~0.731 >= 0.5), but the survival product
    // falls to ~0.534 after two drafts and ~0.391 after three, so the block stops at step 2.
    for (int j = 0; j < 5; ++j) {
        conf_w[static_cast<size_t>(cfg.hidden_size + j)] = 1.0f;
    }
    model.weights.tensors.insert_or_assign(
        lp + ".confidence_head.proj.weight",
        mx::astype(Array(conf_w.data(), {1, cfg.hidden_size + cfg.dspark_markov_rank}, mx::float32), mx::bfloat16));
    auto cumulative_prop = forward_dspark_propose(model, session, 10u, 5, 0.5f, true, false, false);
    require(cumulative_prop.confidence_probs.size() == 5, "cumulative confidence probs size");
    for (float p : cumulative_prop.confidence_probs) {
        require(p >= 0.5f, "every per-step confidence must pass the threshold on its own");
    }
    require(cumulative_prop.draft_tokens == std::vector<uint32_t>({11, 12}),
            "confidence truncation must use the cumulative survival product");
    auto loose_prop = forward_dspark_propose(model, session, 10u, 5, 0.3f, true, false, false);
    require(loose_prop.draft_tokens == std::vector<uint32_t>({11, 12, 13}),
            "a lower threshold must keep drafts until the product drops below it");

    // Non-finite logit at a mid-chain Markov step must safely clamp the GPU token index
    // and return an empty proposal without crashing or emitting partial drafts.
    std::vector<float> bad_head = m_head;
    bad_head[static_cast<size_t>(12 * cfg.dspark_markov_rank + 1)] = std::numeric_limits<float>::quiet_NaN();
    model.weights.tensors.insert_or_assign(
        lp + ".markov_head.head.weight",
        Array(bad_head.data(), {cfg.vocab_size, cfg.dspark_markov_rank}, mx::float32));
    auto nan_prop = forward_dspark_propose(model, session, 10u, 5, 0.5f, true, false, false);
    require(nan_prop.draft_tokens.empty(),
            "non-finite Markov logit must abort single-graph proposal safely");
}

void test_confident_drafts_cumulative_product() {
    std::printf("[6/8] Confidence cutoff on the cumulative survival product...\n");
    const std::vector<float> probs{0.9f, 0.8f, 0.7f, 0.95f};
    // Products: 0.9, 0.72, 0.504, 0.4788.
    require(dspark_confident_drafts(probs, 0.0f) == 4, "threshold 0 keeps every draft");
    require(dspark_confident_drafts(probs, -1.0f) == 4, "negative threshold keeps every draft");
    require(dspark_confident_drafts(probs, 0.45f) == 4, "every product above the threshold keeps every draft");
    require(dspark_confident_drafts(probs, 0.49f) == 3, "the fourth product 0.4788 stops at draft 3");
    require(dspark_confident_drafts(probs, 0.55f) == 2, "the third product 0.504 stops at draft 2");
    require(dspark_confident_drafts(probs, 0.75f) == 1, "the second product 0.72 stops at draft 1");
    require(dspark_confident_drafts(probs, 0.95f) == 1, "low confidence keeps the first valid draft");
    require(dspark_confident_drafts({0.0f, 0.9f}, 0.5f) == 1, "zero confidence keeps the first valid draft");
    require(dspark_confident_drafts({}, 0.5f) == 0, "an empty block keeps no draft");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    require(dspark_confident_drafts({nan, 0.9f}, 0.5f) == 1, "a NaN first confidence keeps only the valid first draft");
    require(dspark_confident_drafts({0.9f, nan, 0.0f}, 0.5f) == 1, "a NaN confidence stops the block at its step");
    require(dspark_confident_drafts(probs, nan) == 4, "a NaN threshold keeps every draft");
}

void test_six_row_verify_zero_ulp_parity(bool bf16_head) {
    std::printf("[7/8] 6-row forward_verify_step (1 anchor + 5 drafts) 0-ULP parity...\n");
    Config cfg = make_dspark_mini_config({1, 2, 3});
    Model model = build_mini_dspark_model(cfg, 701u);
    auto& head = model.weights.tensors.at(model.key("head.weight"));
    if (bf16_head) head = mx::astype(head, mx::bfloat16);

    std::vector<int32_t> prompt = {5, 12, 23, 34, 45, 56, 67, 78, 89, 91, 102, 113};
    Session ref_sess(cfg);
    Session ver_sess(cfg);
    std::vector<Session*> ref_v{&ref_sess};
    std::vector<Session*> ver_v{&ver_sess};
    std::vector<Array> ref_pref, ver_pref;
    forward_prefill_cohort(model, ref_v, {{.tokens = prompt, .flush_cone = true, .emit_logits = true}},
                           nullptr, vf::precision::exact, false, ref_pref);
    forward_prefill_cohort(model, ver_v, {{.tokens = prompt, .flush_cone = true, .emit_logits = true}},
                           nullptr, vf::precision::exact, false, ver_pref);

    auto readout = vf::verify_readout(ref_pref[0]);
    mx::eval(readout);
    uint32_t anchor = readout.data<uint32_t>()[1];

    // Run 6 sequential 1-row decodes on ref_sess to get exact ground-truth tokens and logits.
    std::vector<uint32_t> ref_emitted;
    std::vector<Array> ref_logits;
    uint32_t cur = anchor;
    for (int step = 0; step < 6; ++step) {
        Array step_l(0.0f);
        forward_decode_batch(model, ref_v, {static_cast<int32_t>(cur)}, nullptr, nullptr,
                             vf::precision::exact, step_l);
        auto ro = vf::verify_readout(step_l);
        mx::eval({step_l, ro});
        ref_logits.push_back(step_l);
        cur = ro.data<uint32_t>()[1];
        ref_emitted.push_back(cur);
    }

    // Case A: Full acceptance of all 5 drafts (6 rows verified at once).
    std::vector<int32_t> full_verify_ids = {
        static_cast<int32_t>(anchor),
        static_cast<int32_t>(ref_emitted[0]),
        static_cast<int32_t>(ref_emitted[1]),
        static_cast<int32_t>(ref_emitted[2]),
        static_cast<int32_t>(ref_emitted[3]),
        static_cast<int32_t>(ref_emitted[4]),
    };
    Array ver_logits(0.0f);
    const auto before_taps = dspark_tap_concat_calls;
    const auto before_readout = verify_bf16_readout_calls;
    auto res_full = forward_verify_step(model, ver_sess, full_verify_ids, nullptr, nullptr,
                                        vf::precision::exact, 0, {}, &ver_logits);
    require(dspark_tap_concat_calls == before_taps + 1, "verify did not fuse the three taps");
    require(verify_bf16_readout_calls == before_readout && ver_logits.dtype() == mx::float32,
            "requested verify logits must stay FP32");
    require(res_full.accepted_drafts == 5, "expected all 5 drafts accepted");
    require(res_full.kept_inputs == 6, "expected 6 kept inputs");
    require(res_full.emitted == ref_emitted, "6-row full accept emitted mismatch");
    for (int r = 0; r < 6; ++r) {
        assert_exact_f32(mx::slice(ver_logits, {r, 0}, {r + 1, cfg.vocab_size}),
                         ref_logits[static_cast<size_t>(r)],
                         "verify_6row_logits_" + std::to_string(r));
    }

    // Next token after 6-row verify must also match ref_sess at 0 ULP.
    Array next_ref(0.0f), next_ver(0.0f);
    forward_decode_batch(model, ref_v, {static_cast<int32_t>(ref_emitted.back())}, nullptr, nullptr,
                         vf::precision::exact, next_ref);
    forward_decode_batch(model, ver_v, {static_cast<int32_t>(ref_emitted.back())}, nullptr, nullptr,
                         vf::precision::exact, next_ver);
    assert_exact_f32(next_ver, next_ref, "post_6row_verify_next_logits");

    // Case B: Partial acceptance (corrupt draft 2 out of 5 -> accepts 2 drafts, keeps 3 inputs).
    Session part_sess(cfg);
    std::vector<Session*> part_v{&part_sess};
    std::vector<Array> part_pref;
    forward_prefill_cohort(model, part_v, {{.tokens = prompt, .flush_cone = true, .emit_logits = true}},
                           nullptr, vf::precision::exact, false, part_pref);
    std::vector<int32_t> partial_ids = full_verify_ids;
    partial_ids[3] = static_cast<int32_t>((ref_emitted[2] + 17) % static_cast<uint32_t>(cfg.vocab_size));
    auto res_part = forward_verify_step(model, part_sess, partial_ids, nullptr, nullptr,
                                        vf::precision::exact, 0, {});
    require(verify_bf16_readout_calls == before_readout + bf16_head, "unexpected greedy verify dtype");
    require(res_part.accepted_drafts == 2, "expected 2 accepted drafts on mismatch at draft 2");
    require(res_part.kept_inputs == 3, "expected 3 kept inputs");
    require(part_sess.cursor == static_cast<int>(prompt.size()) + 3, "partial rollback cursor");
    require(part_sess.dspark_rings[0].length() == part_sess.cursor, "partial rollback dspark ring length");

    for (size_t i = 0; i < part_sess.dspark_rings.size(); ++i) {
        assert_exact_bf16(part_sess.dspark_rings[i].read_window_gpu(part_sess.cursor),
                          ref_sess.dspark_rings[i].read_window_gpu(part_sess.cursor), "partial verify taps");
    }

    // Next decode after partial rollback must match ref_logits[3] at 0 ULP.
    Array after_part(0.0f);
    forward_decode_batch(model, part_v, {static_cast<int32_t>(ref_emitted[2])}, nullptr, nullptr,
                         vf::precision::exact, after_part);
    assert_exact_f32(after_part, ref_logits[3], "post_partial_rollback_0ulp");
}

void test_dspark_draft_budget() {
    DsparkDraftBudget budget;
    require(budget.limit() == 5, "a cold session must start with five drafts");
    for (int i = 0; i < 5; ++i) budget.observe({}, budget.limit(), 0);
    require(budget.limit() == 3, "rejected drafts must shrink the next proposal to three");
    for (int i = 0; i < 2; ++i) budget.observe({}, budget.limit(), 0);
    require(budget.limit() == 2, "sustained rejection must shrink the next proposal to two");
    budget.observe({}, 0, 0);
    require(budget.limit() == 2, "copy-only ticks must leave the neural draft budget alone");
    budget.observe({}, 2, 1);
    require(budget.limit() == 3, "partial acceptance must restore three drafts");
    budget.observe({}, 3, 13);
    require(budget.limit() == 5, "full neural acceptance must restore five drafts");
    require(DsparkDraftBudget{}.limit() == 5, "a reset must discard the acceptance history");
}

void test_dspark_verify_tail_trim() {
    const std::vector<float> sure{0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
    const std::vector<float> dip{0.9f, 0.02f, 0.9f, 0.9f, 0.9f};
    DsparkDraftBudget budget;
    require(budget.verify_drafts(sure, 5) == 5, "confident drafts must all be verified");
    require(budget.verify_drafts(dip, 5) == 1, "a weak second draft must trim the tail behind the first");
    require(budget.verify_drafts({}, 4) == 4, "a proposal without confidence must keep every draft");
    require(budget.verify_drafts(sure, 1) == 1, "a single draft must stay");
    // Draft rows are priced at the low end of the GPU row cost, so steady mid-confidence
    // drafts and a moderate dip stay whole. A quarter-step price would keep 3, 2 and 1.
    for (const float p : {0.766f, 0.70f}) {
        const std::vector<float> steady(5, p);
        require(budget.verify_drafts(steady, 5) == 5, "steady mid-confidence drafts must all be verified");
    }
    const std::vector<float> moderate{0.9f, 0.3f, 0.9f, 0.9f, 0.9f};
    require(budget.verify_drafts(moderate, 5) == 5, "a moderate dip must not trim the tail");
    for (int i = 0; i < 16; ++i) budget.observe(sure, 5, 1);
    require(budget.verify_drafts(sure, 5) == 1,
            "drafts rejected at the second position must calibrate it down and trim the tail");
    // Each verified prefix passes, so the closed loop must grow back to the full block and stay.
    const auto recover = [&](const char* message) {
        for (int i = 0; i < 16; ++i) {
            const int k = budget.verify_drafts(sure, 5);
            budget.observe(sure, k, k);
        }
        for (int i = 0; i < 4; ++i) {
            const int k = budget.verify_drafts(sure, 5);
            require(k == 5, message);
            budget.observe(sure, k, k);
        }
    };
    recover("a tail trimmed behind the first draft must recover once every verified draft passes");
    for (int i = 0; i < 16; ++i) budget.observe(sure, 5, 4);
    require(budget.verify_drafts(sure, 5) == 4, "drafts rejected at the last position must trim it");
    recover("a tail trimmed behind the fourth draft must recover once every verified draft passes");
    require(DsparkDraftBudget{}.verify_drafts(dip, 5) == 1, "a reset must restore raw confidence");
}

void test_end_to_end_dspark_loop_zero_ulp() {
    std::printf("[8/8] End-to-end 4L+3L DSpark propose + verify loop 0-ULP parity...\n");
    Config cfg = make_dspark_mini_config({1, 2, 3});
    Model model = build_mini_dspark_model(cfg, 801u);

    std::vector<int32_t> prompt = {2, 9, 14, 27, 33, 41, 55, 62, 71, 84};
    Session ref_sess(cfg);
    Session spec_sess(cfg);
    ref_sess.profiling = false;
    spec_sess.profiling = true;
    std::vector<Session*> ref_v{&ref_sess};
    std::vector<Session*> spec_v{&spec_sess};
    std::vector<Array> ref_pref, spec_pref;
    forward_prefill_cohort(model, ref_v, {{.tokens = prompt, .flush_cone = true, .emit_logits = true}},
                           nullptr, vf::precision::exact, false, ref_pref);
    forward_prefill_cohort(model, spec_v, {{.tokens = prompt, .flush_cone = true, .emit_logits = true}},
                           nullptr, vf::precision::exact, false, spec_pref);

    auto ro = vf::verify_readout(ref_pref[0]);
    mx::eval(ro);
    const uint32_t seed_tok = ro.data<uint32_t>()[1];

    const int target_tokens = 24;
    std::vector<uint32_t> ref_out;
    uint32_t ref_cur = seed_tok;
    for (int i = 0; i < target_tokens; ++i) {
        Array l(0.0f);
        forward_decode_batch(model, ref_v, {static_cast<int32_t>(ref_cur)}, nullptr, nullptr,
                             vf::precision::exact, l);
        auto r = vf::verify_readout(l);
        mx::eval(r);
        ref_cur = r.data<uint32_t>()[1];
        ref_out.push_back(ref_cur);
    }

    // Run the speculative loop on `sess` with confidence cutoff `threshold` and return its tokens.
    auto spec_loop = [&](Session& sess, float threshold, uint32_t& cur) {
        std::vector<uint32_t> out;
        DsparkDraftBudget budget;
        cur = seed_tok;
        while (static_cast<int>(out.size()) < target_tokens) {
            const int rem = target_tokens - static_cast<int>(out.size());
            auto prop = forward_dspark_propose(model, sess, cur, std::min(budget.limit(), rem - 1),
                                               threshold, true);
            std::vector<int32_t> ids;
            ids.push_back(static_cast<int32_t>(cur));
            for (uint32_t dt : prop.draft_tokens) {
                if (static_cast<int>(ids.size()) >= rem) break;
                ids.push_back(static_cast<int32_t>(dt));
            }
            ids.resize(static_cast<size_t>(
                1 + budget.verify_drafts(prop.confidence_probs, static_cast<int>(ids.size()) - 1)));
            auto res = forward_verify_step(model, sess, ids, nullptr, nullptr,
                                           vf::precision::exact, rem);
            budget.observe(prop.confidence_probs, static_cast<int>(ids.size()) - 1, res.accepted_drafts);
            for (uint32_t tok : res.emitted) {
                out.push_back(tok);
                cur = tok;
            }
        }
        return out;
    };

    Array ref_next(0.0f), spec_next(0.0f);
    forward_decode_batch(model, ref_v, {static_cast<int32_t>(ref_cur)}, nullptr, nullptr,
                         vf::precision::exact, ref_next);
    uint32_t spec_cur = 0;
    std::vector<uint32_t> spec_out = spec_loop(spec_sess, 0.0f, spec_cur);
    require(spec_out == ref_out, "end-to-end DSpark speculative sequence diverged from 1-by-1 decode");
    for (float threshold : {0.15f, 0.4f, 0.75f, 1.0f}) {
        Session gated_sess(cfg);
        std::vector<Session*> gated_v{&gated_sess};
        std::vector<Array> gated_pref;
        forward_prefill_cohort(model, gated_v, {{.tokens = prompt, .flush_cone = true, .emit_logits = true}},
                               nullptr, vf::precision::exact, false, gated_pref);
        uint32_t gated_cur = 0;
        require(spec_loop(gated_sess, threshold, gated_cur) == ref_out,
                "end-to-end DSpark sequence with a cumulative confidence cutoff diverged from 1-by-1 decode");
        Array gated_next(0.0f);
        forward_decode_batch(model, gated_v, {static_cast<int32_t>(gated_cur)}, nullptr, nullptr,
                             vf::precision::exact, gated_next);
        assert_exact_f32(gated_next, ref_next, "end_to_end_trimmed_verify_final_logits_0ulp");
    }
    forward_decode_batch(model, spec_v, {static_cast<int32_t>(spec_cur)}, nullptr, nullptr,
                         vf::precision::exact, spec_next);
    assert_exact_f32(spec_next, ref_next, "end_to_end_final_logits_0ulp");

    // Verify batched W=2 decode DSpark KV injection matches W=1 at 0 ULP.
    Session b0(cfg), b1(cfg), s0(cfg), s1(cfg);
    std::vector<Session*> b_all{&b0, &b1};
    std::vector<Session*> s0_v{&s0}, s1_v{&s1};
    std::vector<Array> p_out;
    std::vector<int32_t> p0 = {3, 6, 9, 12, 15};
    std::vector<int32_t> p1 = {4, 8, 12, 16, 20, 24, 28};
    forward_prefill_cohort(model, s0_v, {{.tokens = p0, .flush_cone = true, .emit_logits = true}},
                           nullptr, vf::precision::exact, false, p_out);
    forward_prefill_cohort(model, s1_v, {{.tokens = p1, .flush_cone = true, .emit_logits = true}},
                           nullptr, vf::precision::exact, false, p_out);
    std::vector<Session*> b0_v{&b0}, b1_v{&b1};
    forward_prefill_cohort(model, b0_v, {{.tokens = p0, .flush_cone = true, .emit_logits = true}},
                           nullptr, vf::precision::exact, false, p_out);
    forward_prefill_cohort(model, b1_v, {{.tokens = p1, .flush_cone = true, .emit_logits = true}},
                           nullptr, vf::precision::exact, false, p_out);

    Array l_s0(0.0f), l_s1(0.0f), l_b(0.0f);
    forward_decode_batch(model, s0_v, {19}, nullptr, nullptr, vf::precision::exact, l_s0);
    forward_decode_batch(model, s1_v, {33}, nullptr, nullptr, vf::precision::exact, l_s1);
    forward_decode_batch(model, b_all, {19, 33}, nullptr, nullptr, vf::precision::exact, l_b);
    mx::eval({l_s0, l_s1, l_b});
    for (int st = 0; st < cfg.dspark_num_stages; ++st) {
        assert_exact_bf16(b0.dspark_rings[static_cast<size_t>(st)].read_window_gpu(b0.cursor),
                          s0.dspark_rings[static_cast<size_t>(st)].read_window_gpu(s0.cursor),
                          "batched_decode_dspark_ring_lane0_stage" + std::to_string(st));
        assert_exact_bf16(b1.dspark_rings[static_cast<size_t>(st)].read_window_gpu(b1.cursor),
                          s1.dspark_rings[static_cast<size_t>(st)].read_window_gpu(s1.cursor),
                          "batched_decode_dspark_ring_lane1_stage" + std::to_string(st));
    }

    // Verify snapshot-import gap guard: writing 1 row at pos=1000 to an empty ring
    // tracks valid_start=1000, exposes only the 1 valid row, and keeps dspark_warm false
    // until window_size contiguous rows accumulate.
    Session snap_s(cfg);
    snap_s.cursor = 1000;
    require(!snap_s.dspark_warm(), "snapshot_empty_ring_not_warm");
    auto one_row = mx::ones({1, cfg.head_dim}, mx::bfloat16);
    for (auto& ring : snap_s.dspark_rings) {
        ring.write_rows_gpu(1000, one_row);
    }
    snap_s.cursor = 1001;
    require(snap_s.dspark_rings[0].valid_start() == 1000, "snapshot_gap_valid_start");
    require(snap_s.dspark_rings[0].read_window_gpu(1001).shape(0) == 1, "snapshot_gap_window_len_1");
    require(!snap_s.dspark_warm(), "snapshot_gap_partial_ring_not_warm");
    auto rest_rows = mx::ones({cfg.window_size - 1, cfg.head_dim}, mx::bfloat16);
    for (auto& ring : snap_s.dspark_rings) {
        ring.write_rows_gpu(1001, rest_rows);
    }
    snap_s.cursor = 1000 + cfg.window_size;
    require(snap_s.dspark_warm(), "snapshot_gap_full_window_becomes_warm");
    require(snap_s.dspark_rings[0].read_window_gpu(snap_s.cursor).shape(0) == cfg.window_size,
            "snapshot_gap_full_window_len");

    // Verify maintain_dspark=false skips ring writes in batched decode and safely marks
    // the ring cold upon resumption until window_size contiguous rows accumulate again.
    Session skip0(cfg), skip1(cfg);
    std::vector<Session*> skip0_v{&skip0}, skip1_v{&skip1}, skip_all{&skip0, &skip1};
    forward_prefill_cohort(model, skip0_v, {{.tokens = p0, .flush_cone = true, .emit_logits = true}},
                           nullptr, vf::precision::exact, false, p_out);
    forward_prefill_cohort(model, skip1_v, {{.tokens = p1, .flush_cone = true, .emit_logits = true}},
                           nullptr, vf::precision::exact, false, p_out);
    const int before_len0 = skip0.dspark_rings[0].length();
    const int before_len1 = skip1.dspark_rings[0].length();
    Array l_skip(0.0f);
    forward_decode_batch(model, skip_all, {19, 33}, nullptr, nullptr, vf::precision::exact, l_skip, false);
    mx::eval(l_skip);
    assert_exact_f32(l_skip, l_b, "batched_decode_maintain_dspark_false_0ulp");
    require(skip0.dspark_rings[0].length() == before_len0, "skip_maintain_keeps_ring0_len");
    require(skip1.dspark_rings[0].length() == before_len1, "skip_maintain_keeps_ring1_len");
    // Resuming single-lane maintenance creates a gap -> valid_start jumps to cursor -> cold until warm.
    Array l_resume(0.0f);
    forward_decode_batch(model, skip0_v, {21}, nullptr, nullptr, vf::precision::exact, l_resume, true);
    mx::eval(l_resume);
    require(skip0.dspark_rings[0].valid_start() == before_len0 + 1, "resume_after_skip_advances_valid_start");
    require(!skip0.dspark_warm(), "resume_after_skip_stays_cold_until_full_window");
}

void test_batched_dspark_propose_zero_ulp() {
    std::printf("[9/10] Batched propose_dspark_block_batch (W=2 and W=4, ragged + 0-draft + 0.15 cutoff) 0-ULP parity...\n");
    Config cfg = make_dspark_mini_config({1, 2, 3});
    Model model = build_mini_dspark_model(cfg, 901u);

    const std::vector<std::vector<int32_t>> prompts = {
        {3, 7, 11, 15, 19, 23, 27, 31},
        {4, 9, 14, 19, 24, 29, 34, 39, 44, 49},
        {5, 11, 17, 23, 29, 35},
        {6, 13, 20, 27, 34, 41, 48, 55, 62, 69, 76, 83},
    };
    std::vector<Session> sessions;
    sessions.reserve(4);
    for (int i = 0; i < 4; ++i) {
        sessions.emplace_back(cfg);
        std::vector<Session*> sv{&sessions.back()};
        std::vector<Array> out;
        forward_prefill_cohort(model, sv, {{.tokens = prompts[static_cast<size_t>(i)], .flush_cone = true, .emit_logits = true}},
                               nullptr, vf::precision::exact, false, out);
    }

    const std::array<uint32_t, 4> anchors{12u, 37u, 64u, 91u};
    const std::array<int, 4> ragged_limits{3, 0, 2, 3};

    for (float threshold : {0.0f, 0.15f}) {
        // W = 2
        std::vector<DsparkProposeLane> w2_lanes{
            {&sessions[0], anchors[0], 4},
            {&sessions[1], anchors[1], 2},
        };
        auto w2_batch = forward_dspark_propose_batch(model, w2_lanes, threshold, true, false, true);
        require(w2_batch.size() == 2, "w2_batch size");
        for (size_t i = 0; i < 2; ++i) {
            auto solo = forward_dspark_propose(model, sessions[i], anchors[i], w2_lanes[i].max_drafts,
                                               threshold, true, false, true);
            require(w2_batch[i].draft_tokens == solo.draft_tokens, "w2 propose draft_tokens parity");
            require(w2_batch[i].confidence_logits.size() == solo.confidence_logits.size(), "w2 conf size");
            for (size_t j = 0; j < solo.confidence_logits.size(); ++j) {
                require(std::bit_cast<uint32_t>(w2_batch[i].confidence_logits[j]) ==
                            std::bit_cast<uint32_t>(solo.confidence_logits[j]),
                        "w2 propose confidence_logits 0-ULP parity");
            }
        }

        // W = 4 with ragged limits including a 0-draft lane.
        std::vector<DsparkProposeLane> w4_lanes;
        for (size_t i = 0; i < 4; ++i) {
            w4_lanes.push_back({&sessions[i], anchors[i], ragged_limits[i]});
        }
        auto w4_batch = forward_dspark_propose_batch(model, w4_lanes, threshold, true, false, true);
        require(w4_batch.size() == 4, "w4_batch size");
        require(w4_batch[1].draft_tokens.empty(), "0-draft lane must emit empty draft_tokens");
        for (size_t i = 0; i < 4; ++i) {
            auto solo = forward_dspark_propose(model, sessions[i], anchors[i], ragged_limits[i],
                                               threshold, true, false, true);
            require(w4_batch[i].draft_tokens == solo.draft_tokens, "w4 propose draft_tokens parity");
            require(w4_batch[i].confidence_logits.size() == solo.confidence_logits.size(), "w4 conf size");
            for (size_t j = 0; j < solo.confidence_logits.size(); ++j) {
                require(std::bit_cast<uint32_t>(w4_batch[i].confidence_logits[j]) ==
                            std::bit_cast<uint32_t>(solo.confidence_logits[j]),
                        "w4 propose confidence_logits 0-ULP parity");
            }
        }
    }

    // Quantized mtp.*.attn.wo_a and wo_b (MXFP8 with .scales) must also keep 0-ULP batch parity.
    Model qmodel = build_mini_dspark_model(cfg, 901u);
    auto quantize_mxfp8 = [&](const std::string& key) {
        auto q = mx::quantize(qmodel.weights.get(key + ".weight"), 32, 8, "mxfp8");
        auto packed = mx::contiguous(q[0]);
        auto scales = mx::contiguous(q[1]);
        mx::eval({packed, scales});
        qmodel.weights.tensors.insert_or_assign(key + ".weight", std::move(packed));
        qmodel.weights.tensors.insert_or_assign(key + ".scales", std::move(scales));
        qmodel.weights.overrides.insert_or_assign(key, vf::Quant{32, 8});
        qmodel.weights.modes.insert_or_assign(key, vf::QuantMode::mxfp8);
    };
    for (int st = 0; st < cfg.dspark_num_stages; ++st) {
        const std::string ap = "language_model.mtp." + std::to_string(st) + ".attn";
        quantize_mxfp8(ap + ".wo_a");
        quantize_mxfp8(ap + ".wo_b");
    }
    std::vector<DsparkProposeLane> q_lanes{
        {&sessions[0], anchors[0], 3},
        {&sessions[1], anchors[1], 2},
        {&sessions[2], anchors[2], 3},
        {&sessions[3], anchors[3], 3},
    };
    auto q_batch = forward_dspark_propose_batch(qmodel, q_lanes, 0.15f, true, false, true);
    for (size_t i = 0; i < 4; ++i) {
        auto q_solo = forward_dspark_propose(qmodel, sessions[i], anchors[i], q_lanes[i].max_drafts,
                                             0.15f, true, false, true);
        require(q_batch[i].draft_tokens == q_solo.draft_tokens, "quantized wo_a/wo_b draft_tokens parity");
        require(q_batch[i].confidence_logits.size() == q_solo.confidence_logits.size(),
                "quantized wo_a/wo_b conf size");
        for (size_t j = 0; j < q_solo.confidence_logits.size(); ++j) {
            require(std::bit_cast<uint32_t>(q_batch[i].confidence_logits[j]) ==
                        std::bit_cast<uint32_t>(q_solo.confidence_logits[j]),
                    "quantized wo_a/wo_b confidence_logits 0-ULP parity");
        }
    }
}

void test_batched_dspark_cohort_verify_and_rollback() {
    std::printf("[10/10] Batched DSpark verify cohort, rollback & multi-step loop 0-ULP parity...\n");
    Config cfg = make_dspark_mini_config({1, 2, 3});
    Model model = build_mini_dspark_model(cfg, 1001u);

    const std::vector<std::vector<int32_t>> prompts = {
        {2, 8, 14, 20, 26, 32, 38, 44, 50, 56},
        {5, 11, 17, 23, 29, 35, 41, 47, 53, 59, 65, 71},
        {7, 15, 23, 31, 39, 47, 55, 63},
        {9, 18, 27, 36, 45, 54, 63, 72, 81, 90, 99},
    };

    // Part A: W=4 explicit 13-row cohort covering full accept (lane 0: 3/3), partial accept (lane 1: 1/3),
    // 0 accept (lane 2: 0/3), and 0-draft lane (lane 3: 0/0), plus post-rollback multi-step state parity.
    {
        std::vector<Session> refs, batch;
        refs.reserve(4);
        batch.reserve(4);
        std::array<uint32_t, 4> seeds{};
        for (size_t i = 0; i < 4; ++i) {
            refs.emplace_back(cfg);
            batch.emplace_back(cfg);
            std::vector<Session*> rv{&refs.back()}, bv{&batch.back()};
            std::vector<Array> ro, bo;
            forward_prefill_cohort(model, rv, {{.tokens = prompts[i], .flush_cone = true, .emit_logits = true}},
                                   nullptr, vf::precision::exact, false, ro);
            forward_prefill_cohort(model, bv, {{.tokens = prompts[i], .flush_cone = true, .emit_logits = true}},
                                   nullptr, vf::precision::exact, false, bo);
            auto r0 = vf::verify_readout(ro[0]);
            mx::eval(r0);
            seeds[i] = r0.data<uint32_t>()[1];
        }

        // Collect 6 ground-truth tokens per lane on refs.
        std::array<std::vector<uint32_t>, 4> gt_tokens;
        std::array<std::vector<Array>, 4> gt_logits;
        for (size_t i = 0; i < 4; ++i) {
            uint32_t cur = seeds[i];
            std::vector<Session*> rv{&refs[i]};
            for (int step = 0; step < 6; ++step) {
                Array l(0.0f);
                forward_decode_batch(model, rv, {static_cast<int32_t>(cur)}, nullptr, nullptr,
                                     vf::precision::exact, l, true);
                auto r = vf::verify_readout(l);
                mx::eval({l, r});
                gt_logits[i].push_back(l);
                cur = r.data<uint32_t>()[1];
                gt_tokens[i].push_back(cur);
            }
        }

        auto corrupt = [&](uint32_t tok) {
            return static_cast<int32_t>((tok + 19u) % static_cast<uint32_t>(cfg.vocab_size));
        };

        // Lane 0: 4 rows (3 drafts, all accepted).
        std::vector<int32_t> t0{static_cast<int32_t>(seeds[0]), static_cast<int32_t>(gt_tokens[0][0]),
                                static_cast<int32_t>(gt_tokens[0][1]), static_cast<int32_t>(gt_tokens[0][2])};
        // Lane 1: 4 rows (3 drafts, draft 0 accepted, draft 1 mismatched -> partial accept 1).
        std::vector<int32_t> t1{static_cast<int32_t>(seeds[1]), static_cast<int32_t>(gt_tokens[1][0]),
                                corrupt(gt_tokens[1][1]), static_cast<int32_t>(gt_tokens[1][2])};
        // Lane 2: 4 rows (3 drafts, draft 0 mismatched -> 0 accepted).
        std::vector<int32_t> t2{static_cast<int32_t>(seeds[2]), corrupt(gt_tokens[2][0]),
                                static_cast<int32_t>(gt_tokens[2][1]), static_cast<int32_t>(gt_tokens[2][2])};
        // Lane 3: 1 row (0 drafts).
        std::vector<int32_t> t3{static_cast<int32_t>(seeds[3])};

        std::array<VerifyCohortLane, 4> vlanes{{
            {&batch[0], t0, {}, 4, {}},
            {&batch[1], t1, {}, 4, {}},
            {&batch[2], t2, {}, 4, {}},
            {&batch[3], t3, {}, 4, {}},
        }};
        auto steps = forward_verify_cohort(model, vlanes, nullptr, vf::precision::exact, nullptr, true);

        require(steps[0].drafted == 3 && steps[0].accepted == 3 && steps[0].count == 4, "lane0 full accept");
        require(steps[1].drafted == 3 && steps[1].accepted == 1 && steps[1].count == 2, "lane1 partial accept");
        require(steps[2].drafted == 3 && steps[2].accepted == 0 && steps[2].count == 1, "lane2 zero accept");
        require(steps[3].drafted == 0 && steps[3].accepted == 0 && steps[3].count == 1, "lane3 zero draft");

        for (size_t i = 0; i < 4; ++i) {
            require(batch[i].cursor == static_cast<int>(prompts[i].size()) + static_cast<int>(steps[i].count),
                    "cohort rollback cursor mismatch");
            require(batch[i].dspark_rings[0].length() == batch[i].cursor,
                    "cohort rollback dspark_ring length mismatch");
            for (uint32_t k = 0; k < steps[i].count; ++k) {
                require(steps[i].emitted[k] == gt_tokens[i][k], "cohort verify emitted token mismatch");
            }
            // Verify subsequent steps match gt_logits at 0 ULP (proves KV/SWA/Indexer/Engram clean).
            std::vector<Session*> bv{&batch[i]};
            uint32_t cur = steps[i].emitted[steps[i].count - 1];
            for (size_t pos = steps[i].count; pos < 6; ++pos) {
                Array l(0.0f);
                forward_decode_batch(model, bv, {static_cast<int32_t>(cur)}, nullptr, nullptr,
                                     vf::precision::exact, l, true);
                assert_exact_f32(l, gt_logits[i][pos],
                                 "post_cohort_rollback_lane" + std::to_string(i) + "_step" + std::to_string(pos));
                cur = gt_tokens[i][pos];
            }
            // Verify DSpark rings match refs bit-for-bit after catching up to the same cursor!
            for (int st = 0; st < cfg.dspark_num_stages; ++st) {
                assert_exact_bf16(
                    batch[i].dspark_rings[static_cast<size_t>(st)].read_window_gpu(batch[i].cursor),
                    refs[i].dspark_rings[static_cast<size_t>(st)].read_window_gpu(refs[i].cursor),
                    "post_cohort_dspark_ring_lane" + std::to_string(i) + "_stage" + std::to_string(st));
            }
        }

        // A 16-row cohort ({6, 6, 4}) must match the independent references at 0 ULP.
        std::vector<Session> ceiling_sess;
        ceiling_sess.reserve(3);
        for (size_t i = 0; i < 3; ++i) {
            ceiling_sess.emplace_back(cfg);
            std::vector<Session*> sv{&ceiling_sess.back()};
            std::vector<Array> out;
            forward_prefill_cohort(model, sv, {{.tokens = prompts[i], .flush_cone = true, .emit_logits = true}},
                                   nullptr, vf::precision::exact, false, out);
        }
        std::vector<int32_t> c0{static_cast<int32_t>(seeds[0]), static_cast<int32_t>(gt_tokens[0][0]),
                                static_cast<int32_t>(gt_tokens[0][1]), static_cast<int32_t>(gt_tokens[0][2]),
                                static_cast<int32_t>(gt_tokens[0][3]), static_cast<int32_t>(gt_tokens[0][4])};
        std::vector<int32_t> c1{static_cast<int32_t>(seeds[1]), static_cast<int32_t>(gt_tokens[1][0]),
                                static_cast<int32_t>(gt_tokens[1][1]), corrupt(gt_tokens[1][2]),
                                static_cast<int32_t>(gt_tokens[1][3]), static_cast<int32_t>(gt_tokens[1][4])};
        std::vector<int32_t> c2{static_cast<int32_t>(seeds[2]), static_cast<int32_t>(gt_tokens[2][0]),
                                static_cast<int32_t>(gt_tokens[2][1]), static_cast<int32_t>(gt_tokens[2][2])};
        std::array<VerifyCohortLane, 3> ceil_lanes{{
            {&ceiling_sess[0], c0, {}, 6, {}},
            {&ceiling_sess[1], c1, {}, 6, {}},
            {&ceiling_sess[2], c2, {}, 4, {}},
        }};
        Array ceil_logits(0.0f);
        auto ceil_steps = forward_verify_cohort(model, ceil_lanes, nullptr, vf::precision::exact, &ceil_logits, true);
        require(ceil_logits.shape() == mx::Shape({16, cfg.vocab_size}), "16-row ceiling logits shape");
        require(ceil_steps[0].drafted == 5 && ceil_steps[0].accepted == 5 && ceil_steps[0].count == 6,
                "16-row ceiling lane0 full accept");
        require(ceil_steps[1].drafted == 5 && ceil_steps[1].accepted == 2 && ceil_steps[1].count == 3,
                "16-row ceiling lane1 partial accept");
        require(ceil_steps[2].drafted == 3 && ceil_steps[2].accepted == 3 && ceil_steps[2].count == 4,
                "16-row ceiling lane2 full accept");
        const std::array<int, 3> ceil_offsets{0, 6, 12};
        for (size_t i = 0; i < 3; ++i) {
            for (uint32_t k = 0; k < ceil_steps[i].count; ++k) {
                require(ceil_steps[i].emitted[k] == gt_tokens[i][k], "16-row ceiling emitted token mismatch");
                const int row = ceil_offsets[i] + static_cast<int>(k);
                assert_exact_f32(mx::slice(ceil_logits, {row, 0}, {row + 1, cfg.vocab_size}),
                                 gt_logits[i][k],
                                 "16row_ceiling_logits_lane" + std::to_string(i) + "_row" + std::to_string(k));
            }
        }
        // Independently verify lane 1 rejected rows (zero-based rows 9, 10, 11) against single-lane decode.
        {
            Session lane1_ref(cfg);
            std::vector<Session*> sv{&lane1_ref};
            std::vector<Array> out;
            forward_prefill_cohort(model, sv, {{.tokens = prompts[1], .flush_cone = true, .emit_logits = true}},
                                   nullptr, vf::precision::exact, false, out);
            for (size_t k = 0; k < c1.size(); ++k) {
                Array ref_logit(0.0f);
                forward_decode_batch(model, sv, {c1[k]}, nullptr, nullptr,
                                     vf::precision::exact, ref_logit, true);
                if (k >= ceil_steps[1].count) {
                    const int row = ceil_offsets[1] + static_cast<int>(k);
                    assert_exact_f32(mx::slice(ceil_logits, {row, 0}, {row + 1, cfg.vocab_size}),
                                     ref_logit,
                                     "16row_ceiling_logits_lane1_rejected_row" + std::to_string(k));
                }
            }
        }

        // Late-stage DSpark injection failure (missing stage 2 kv_norm.weight after stages 0..1 write)
        // must atomically roll back both trunk state and DSpark rings across every lane.
        std::vector<Session> fail_sess;
        constexpr size_t fail_width = MAX_DECODE_LANES;
        fail_sess.reserve(fail_width);
        std::vector<int> before_cursors(fail_width);
        std::vector<std::vector<int>> before_ring_lens(fail_width), before_ring_vstarts(fail_width);
        std::vector<std::vector<Array>> before_ring_wins(fail_width);
        for (size_t i = 0; i < fail_width; ++i) {
            fail_sess.emplace_back(cfg);
            std::vector<Session*> sv{&fail_sess.back()};
            std::vector<Array> out;
            forward_prefill_cohort(model, sv, {{.tokens = prompts[i % 3], .flush_cone = true, .emit_logits = true}},
                                   nullptr, vf::precision::exact, false, out);
            before_cursors[i] = fail_sess[i].cursor;
            for (int st = 0; st < cfg.dspark_num_stages; ++st) {
                const auto& ring = fail_sess[i].dspark_rings[static_cast<size_t>(st)];
                before_ring_lens[i].push_back(ring.length());
                before_ring_vstarts[i].push_back(ring.valid_start());
                auto win = mx::copy(ring.read_window_gpu(fail_sess[i].cursor));
                mx::eval(win);
                before_ring_wins[i].push_back(std::move(win));
            }
        }
        Model broken_model = build_mini_dspark_model(cfg, 1001u);
        broken_model.weights.tensors.erase("language_model.mtp.2.attn.kv_norm.weight");
        {
            Session single(cfg);
            std::vector<Session*> lane{&single};
            std::vector<Array> out;
            forward_prefill_cohort(model, lane, {{.tokens = prompts[0], .flush_cone = true, .emit_logits = true}},
                                   nullptr, vf::precision::exact, false, out);
            const sampling::Params sample{31, static_cast<uint64_t>(single.cursor) + 1,
                                          0.9f, sampling::top_p_one * 3 / 4, 8, 0};
            bool failed_injection = false;
            try {
                (void)forward_verify_step(broken_model, single, c0, nullptr, nullptr,
                                          vf::precision::exact, 6, {}, nullptr, true, &sample);
            } catch (const std::runtime_error& err) {
                failed_injection = std::string(err.what()).find("mtp.2.attn.kv_norm.weight") != std::string::npos;
            }
            require(failed_injection, "sampled copy must fail during late-stage DSpark injection");
            require(!single.active_step && single.cursor == before_cursors[0],
                    "failed sampled copy must restore cursor and release its step mark");
            for (size_t st = 0; st < single.dspark_rings.size(); ++st) {
                const auto& ring = single.dspark_rings[st];
                require(ring.length() == before_ring_lens[0][st] && ring.valid_start() == before_ring_vstarts[0][st],
                        "failed sampled copy must restore DSpark ring lengths and valid starts");
                assert_exact_bf16(ring.read_window_gpu(single.cursor), before_ring_wins[0][st],
                                  "failed_sampled_copy_dspark_ring_" + std::to_string(st));
            }
            Array next(0.0f);
            forward_decode_batch(model, lane, {static_cast<int32_t>(seeds[0])}, nullptr, nullptr,
                                 vf::precision::exact, next, true);
            assert_exact_f32(next, gt_logits[0][0], "failed_sampled_copy_next_logits");
            std::puts("[sampled copy rollback] restored DSpark rings and next logits at 0 ULP");
        }
        const std::array<std::span<const int32_t>, 3> inputs{
            std::span{c0}.first(4), std::span{c1}.first(4), c2,
        };
        std::array<VerifyCohortLane, fail_width> fail_lanes{};
        for (size_t i = 0; i < fail_width; ++i) {
            fail_lanes[i] = {&fail_sess[i], inputs[i % inputs.size()], {}, 4, {}};
        }
        // The same batch with one more row must fail before touching any target state.
        auto over_lanes = fail_lanes;
        over_lanes.front().tokens = std::span{c0}.first(5);
        bool rejected = false;
        try {
            (void)forward_verify_cohort(model, over_lanes, nullptr, vf::precision::exact, nullptr, true);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "129-row verify must be rejected");
        const auto check_rollback = [&] {
            bool threw = false;
            try {
                (void)forward_verify_cohort(broken_model, fail_lanes, nullptr, vf::precision::exact, nullptr, true);
            } catch (const std::runtime_error& err) {
                threw = std::string_view(err.what()).find("mtp.2.attn.kv_norm.weight") != std::string_view::npos;
            }
            require(threw, "late-stage DSpark injection failure must throw");
            for (size_t i = 0; i < fail_width; ++i) {
                require(!fail_sess[i].active_step, "failed cohort leaked its step mark");
                require(fail_sess[i].cursor == before_cursors[i], "failed cohort changed its cursor");
                for (size_t stage = 0; stage < fail_sess[i].dspark_rings.size(); ++stage) {
                    const auto& ring = fail_sess[i].dspark_rings[stage];
                    require(ring.length() == before_ring_lens[i][stage] &&
                            ring.valid_start() == before_ring_vstarts[i][stage],
                            "failed cohort changed the DSpark ring frontier");
                    assert_exact_bf16(ring.read_window_gpu(fail_sess[i].cursor), before_ring_wins[i][stage],
                                      "failed cohort DSpark ring");
                }
            }
        };
        check_rollback();
        for (auto& lane : fail_lanes) {
            lane.tokens = lane.tokens.first(1);
            lane.max_emit = 1;
        }
        check_rollback();

        Array retry_logits(0.0f);
        const auto retry = forward_verify_cohort(model, fail_lanes, nullptr, vf::precision::exact, &retry_logits, true);
        for (size_t i = 0; i < fail_width; ++i) {
            const size_t pattern = i % inputs.size();
            const int row = static_cast<int>(i);
            require(retry[i].drafted == 0 && retry[i].count == 1 &&
                    retry[i].emitted[0] == gt_tokens[pattern][0], "zero-draft retry changed the token");
            assert_exact_f32(mx::slice(retry_logits, {row, 0}, {row + 1, cfg.vocab_size}),
                             gt_logits[pattern][0], "zero-draft retry logits");
            Session reference(cfg);
            std::vector<Session*> lane{&reference};
            std::vector<Array> prefill;
            forward_prefill_cohort(model, lane, {{.tokens = prompts[pattern], .emit_logits = false}},
                                   nullptr, vf::precision::exact, false, prefill);
            Array expected(0.0f);
            forward_decode_batch(model, lane, {static_cast<int32_t>(seeds[pattern])}, nullptr, nullptr,
                                 vf::precision::exact, expected, true);
            for (size_t stage = 0; stage < reference.dspark_rings.size(); ++stage) {
                const auto& actual_ring = fail_sess[i].dspark_rings[stage];
                const auto& expected_ring = reference.dspark_rings[stage];
                require(actual_ring.length() == expected_ring.length() &&
                        actual_ring.valid_start() == expected_ring.valid_start(),
                        "zero-draft retry changed the DSpark ring frontier");
                assert_exact_bf16(actual_ring.read_window_gpu(fail_sess[i].cursor),
                                  expected_ring.read_window_gpu(reference.cursor), "zero-draft retry DSpark ring");
            }
        }
        std::puts("[DSpark] 32-lane zero-draft exception and retry keep logits and rings at 0 ULP");
    }

    for (const auto& widths : {std::vector{13, 3}, std::vector{12, 3, 1}, std::vector{11, 3, 1, 1}}) {
        const size_t width = widths.size();
        std::vector<Session> batch;
        batch.reserve(width);
        std::vector<std::vector<int32_t>> inputs(width);
        std::vector<std::vector<uint32_t>> expected(width);
        std::vector<std::vector<Array>> expected_logits(width);
        std::vector<VerifyCohortLane> lanes(width);
        for (size_t i = 0; i < width; ++i) {
            Session serial(cfg);
            auto& actual = batch.emplace_back(cfg);
            std::vector<Array> serial_seed, batch_seed;
            const std::vector<PrefillSegment> prefill{{
                .tokens = prompts[i], .flush_cone = true, .emit_logits = true,
            }};
            std::vector<Session*> serial_lane{&serial}, batch_lane{&actual};
            forward_prefill_cohort(model, serial_lane, prefill, nullptr, vf::precision::exact, false, serial_seed);
            forward_prefill_cohort(model, batch_lane, prefill, nullptr, vf::precision::exact, false, batch_seed);
            auto readout = vf::verify_readout(serial_seed[0]);
            mx::eval(readout);
            uint32_t next = readout.data<uint32_t>()[1];
            for (int row = 0; row <= widths[i]; ++row) {
                if (row < widths[i]) inputs[i].push_back(static_cast<int32_t>(next));
                Array logits(0.0f);
                forward_decode_batch(model, serial_lane, {static_cast<int32_t>(next)}, nullptr, nullptr,
                                     vf::precision::exact, logits, true);
                readout = vf::verify_readout(logits);
                mx::eval(readout);
                next = readout.data<uint32_t>()[1];
                expected[i].push_back(next);
                expected_logits[i].push_back(logits);
            }
            if (i == 1) inputs[i][2] = (inputs[i][2] + 1) % cfg.vocab_size;
            lanes[i] = {&actual, inputs[i], {}, widths[i], {}};
        }
        Array logits(0.0f);
        const auto steps = forward_verify_cohort(model, lanes, nullptr, vf::precision::exact, &logits, true);
        int offset = 0;
        for (size_t i = 0; i < width; ++i) {
            const auto& step = steps[i];
            const uint32_t count = i == 1 ? 2 : static_cast<uint32_t>(widths[i]);
            require(step.count == count && step.accepted == count - 1, "expanded verify acceptance");
            require(batch[i].cursor == static_cast<int>(prompts[i].size() + count), "expanded verify cursor");
            for (uint32_t j = 0; j < count; ++j) {
                const int row = offset + static_cast<int>(j);
                require(step.emitted[j] == expected[i][j], "expanded verify token");
                assert_exact_f32(mx::slice(logits, {row, 0}, {row + 1, cfg.vocab_size}),
                                 expected_logits[i][j], "expanded verify retained logits");
            }
            Array after(0.0f);
            std::vector<Session*> batch_lane{&batch[i]};
            forward_decode_batch(model, batch_lane, {static_cast<int32_t>(step.emitted[count - 1])},
                                 nullptr, nullptr, vf::precision::exact, after, true);
            assert_exact_f32(after, expected_logits[i][count], "expanded verify rollback logits");
            offset += widths[i];
        }
    }

    // Part B: End-to-end W=2, 3, 4, 8, 16 and 32 batched DSpark propose + verify loop (including mixed
    // copy-style draft on lane 0 and neural DSpark on lanes 1..W-1) matches serial decode 100%.
    for (size_t width : {2u, 3u, 4u, 8u, 16u, 32u}) {
        std::vector<Session> refs, batch;
        refs.reserve(width);
        batch.reserve(width);
        std::vector<uint32_t> cur_ref(width), cur_batch(width);
        for (size_t i = 0; i < width; ++i) {
            refs.emplace_back(cfg);
            batch.emplace_back(cfg);
            std::vector<Session*> rv{&refs.back()}, bv{&batch.back()};
            std::vector<Array> ro, bo;
            forward_prefill_cohort(model, rv, {{.tokens = prompts[i % prompts.size()], .flush_cone = true, .emit_logits = true}},
                                   nullptr, vf::precision::exact, false, ro);
            forward_prefill_cohort(model, bv, {{.tokens = prompts[i % prompts.size()], .flush_cone = true, .emit_logits = true}},
                                   nullptr, vf::precision::exact, false, bo);
            auto r0 = vf::verify_readout(ro[0]);
            mx::eval(r0);
            cur_ref[i] = cur_batch[i] = r0.data<uint32_t>()[1];
        }

        const int target_tokens = width <= 4 ? 10 : 4;
        std::vector<std::vector<uint32_t>> ref_out(width), batch_out(width);
        std::vector<std::vector<Array>> ref_logits(width);
        for (size_t i = 0; i < width; ++i) {
            std::vector<Session*> rv{&refs[i]};
            for (int step = 0; step < target_tokens; ++step) {
                Array l(0.0f);
                forward_decode_batch(model, rv, {static_cast<int32_t>(cur_ref[i])}, nullptr, nullptr,
                                     vf::precision::exact, l, true);
                ref_logits[i].push_back(l);
                auto r = vf::verify_readout(l);
                mx::eval(r);
                cur_ref[i] = r.data<uint32_t>()[1];
                ref_out[i].push_back(cur_ref[i]);
            }
        }

        const int per_lane_draft_cap = std::min(3, MAX_COHORT_VERIFY_ROWS / static_cast<int>(width) - 1);
        int iter = 0;
        size_t total_dspark_drafts = 0;
        while (true) {
            bool any_left = false;
            for (size_t i = 0; i < width; ++i) {
                if (static_cast<int>(batch_out[i].size()) < target_tokens) any_left = true;
            }
            if (!any_left) break;

            std::vector<DsparkProposeLane> prop_lanes;
            std::vector<size_t> prop_indices;
            std::vector<std::vector<int32_t>> lane_tokens(width);
            std::vector<int> lane_max_emit(width, 1);

            for (size_t i = 0; i < width; ++i) {
                const int rem = target_tokens - static_cast<int>(batch_out[i].size());
                lane_tokens[i].push_back(static_cast<int32_t>(cur_batch[i]));
                if (rem <= 0) {
                    lane_max_emit[i] = 1;
                    continue;
                }
                lane_max_emit[i] = std::min(rem, per_lane_draft_cap + 1);
                const int dlimit = std::min(per_lane_draft_cap, rem - 1);
                if (dlimit > 0) {
                    if (i == 0 && (iter % 2 == 0)) {
                        // Simulate a copy short-circuit draft on lane 0 while other lanes use DSpark.
                        lane_tokens[i].push_back(static_cast<int32_t>((cur_batch[i] + 1u) % static_cast<uint32_t>(cfg.vocab_size)));
                    } else {
                        prop_indices.push_back(i);
                        prop_lanes.push_back({&batch[i], cur_batch[i], dlimit});
                    }
                }
            }
            if (!prop_lanes.empty()) {
                auto props = forward_dspark_propose_batch(model, prop_lanes, 0.15f, true);
                for (size_t p = 0; p < prop_indices.size(); ++p) {
                    const size_t i = prop_indices[p];
                    total_dspark_drafts += props[p].draft_tokens.size();
                    for (uint32_t dt : props[p].draft_tokens) {
                        lane_tokens[i].push_back(static_cast<int32_t>(dt));
                    }
                }
            }

            std::vector<VerifyCohortLane> vlanes(width);
            for (size_t i = 0; i < width; ++i) {
                vlanes[i] = {&batch[i], lane_tokens[i], {}, lane_max_emit[i], {}};
            }
            Array logits(0.0f);
            auto steps = forward_verify_cohort(model, vlanes, nullptr, vf::precision::exact, &logits, true);
            int row = 0;
            for (size_t i = 0; i < width; ++i) {
                const int offset = row;
                row += static_cast<int>(lane_tokens[i].size());
                for (uint32_t k = 0; k < steps[i].count; ++k) {
                    if (static_cast<int>(batch_out[i].size()) < target_tokens) {
                        const int r = offset + static_cast<int>(k);
                        assert_exact_f32(mx::slice(logits, {r, 0}, {r + 1, cfg.vocab_size}),
                                         ref_logits[i][batch_out[i].size()], "batched DSpark committed logits");
                        batch_out[i].push_back(steps[i].emitted[k]);
                        cur_batch[i] = steps[i].emitted[k];
                    }
                }
            }
            ++iter;
        }

        require(total_dspark_drafts > 0,
                "W=" + std::to_string(width) + " loop must propose non-empty DSpark drafts");
        for (size_t i = 0; i < width; ++i) {
            require(batch_out[i] == ref_out[i],
                    "W=" + std::to_string(width) + " lane " + std::to_string(i) + " diverged from serial decode");
        }
    }
}

void test_dspark_woa8_zero_ulp_parity() {
    std::printf("[11/12] DSpark mtp.{0..2}.attn.wo_a lossless WOA8 0-ULP parity...\n");
    Config cfg = make_dspark_mini_config();
    Model bf16_model = build_mini_dspark_model(cfg, 404u);

    const int rows = cfg.o_groups * cfg.o_lora_rank;
    const int cols = (cfg.num_heads / cfg.o_groups) * cfg.head_dim;

    // Replace each stage's wo_a.weight with exact MXFP8-representable BF16 values.
    std::vector<std::pair<Array, Array>> stage_packed;
    stage_packed.reserve(static_cast<size_t>(cfg.dspark_num_stages));
    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const std::string ap = bf16_model.dspark_stage_key(s) + ".attn.wo_a";
        auto raw = synth_array({rows, cols}, mx::bfloat16, 8000u + static_cast<uint32_t>(s), 0.125f);
        auto q = mx::quantize(raw, 32, 8, "mxfp8");
        auto exact_bf16 = mx::dequantize(q[0], q[1], std::nullopt, 32, 8, "mxfp8", std::nullopt, mx::bfloat16);
        mx::eval({q[0], q[1], exact_bf16});
        bf16_model.weights.tensors.insert_or_assign(ap + ".weight", exact_bf16);
        stage_packed.emplace_back(std::move(q[0]), std::move(q[1]));
    }

    Model woa8_model = build_mini_dspark_model(cfg, 404u);
    const auto make_probe = [&](int width) {
        auto pattern = mx::arange(cfg.o_groups * width * cols);
        auto phases = mx::multiply(mx::astype(pattern, mx::float32), Array(0.113f));
        auto probe = mx::astype(mx::reshape(mx::sin(phases), {width, cfg.o_groups, cols}), mx::bfloat16);
        return quant::act_quant_bf16_gpu(probe, cfg.swa_main_group_size);
    };
    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const std::string ap = woa8_model.dspark_stage_key(s) + ".attn.wo_a";
        const auto& src = bf16_model.weights.get(ap + ".weight");
        const auto policy = woa8_probe_policy(
            stage_packed[static_cast<size_t>(s)].first,
            stage_packed[static_cast<size_t>(s)].second,
            src, cfg.o_groups, cfg.o_lora_rank, cols, make_probe);
        require(policy.has_value(), "DSpark stage " + std::to_string(s) + " WOA8 probe must certify");
        woa8_model.weights.tensors.insert_or_assign(ap + ".weight", stage_packed[static_cast<size_t>(s)].first);
        woa8_model.weights.tensors.insert_or_assign(ap + ".scales", stage_packed[static_cast<size_t>(s)].second);
        woa8_model.weights.overrides.insert_or_assign(ap, Quant{32, 8});
        woa8_model.weights.modes.insert_or_assign(ap, quant_mode(3));
        woa8_model.set_dspark_woa8_policy(s, *policy);
    }

    std::vector<Session> sessions;
    for (int i = 0; i < 4; ++i) {
        sessions.emplace_back(cfg);
        std::vector<int32_t> prompt(6 + i);
        for (size_t j = 0; j < prompt.size(); ++j) {
            prompt[j] = static_cast<int32_t>((i * 19 + static_cast<int>(j) * 7 + 5) % cfg.vocab_size);
        }
        PrefillSegment seg{prompt, {}, true, false, false};
        std::vector<Session*> sess_ptrs{&sessions.back()};
        std::vector<Array> out_logits;
        forward_prefill_cohort(bf16_model, sess_ptrs, {seg}, nullptr, vf::precision::exact, false, out_logits);
    }

    for (int limit : {1, 4}) {
        const auto ref = forward_dspark_propose(bf16_model, sessions[0], 17u, limit, 0.0f, limit > 1, false, true);
        const auto got = forward_dspark_propose(woa8_model, sessions[0], 17u, limit, 0.0f, limit > 1, false, true);
        require(got.draft_tokens == ref.draft_tokens, "DSpark WOA8 W=1 draft_tokens mismatch");
        require(!ref.confidence_logits.empty(), "DSpark WOA8 W=1 confidence_logits must be non-empty");
        require(got.confidence_logits.size() == ref.confidence_logits.size(), "DSpark WOA8 conf size mismatch");
        for (size_t j = 0; j < ref.confidence_logits.size(); ++j) {
            require(std::bit_cast<uint32_t>(got.confidence_logits[j]) ==
                    std::bit_cast<uint32_t>(ref.confidence_logits[j]),
                    "DSpark WOA8 W=1 confidence_logits bit mismatch");
        }
    }

    std::vector<DsparkProposeLane> lanes{
        {&sessions[0], 11u, 4},
        {&sessions[1], 29u, 2},
        {&sessions[2], 43u, 3},
        {&sessions[3], 61u, 1},
    };
    const auto ref_batch = forward_dspark_propose_batch(bf16_model, lanes, 0.0f, true, false, true);
    const auto got_batch = forward_dspark_propose_batch(woa8_model, lanes, 0.0f, true, false, true);
    require(got_batch.size() == ref_batch.size(), "DSpark WOA8 W=4 batch size mismatch");
    for (size_t i = 0; i < ref_batch.size(); ++i) {
        require(got_batch[i].draft_tokens == ref_batch[i].draft_tokens,
                "DSpark WOA8 W=4 draft_tokens mismatch");
        require(!ref_batch[i].confidence_logits.empty(),
                "DSpark WOA8 W=4 confidence_logits must be non-empty");
        require(got_batch[i].confidence_logits.size() == ref_batch[i].confidence_logits.size(),
                "DSpark WOA8 W=4 confidence_logits size mismatch");
        for (size_t j = 0; j < ref_batch[i].confidence_logits.size(); ++j) {
            require(std::bit_cast<uint32_t>(got_batch[i].confidence_logits[j]) ==
                    std::bit_cast<uint32_t>(ref_batch[i].confidence_logits[j]),
                    "DSpark WOA8 W=4 confidence_logits bit mismatch");
        }
    }
}

void test_dspark_markov_fused_zero_ulp_parity() {
    std::printf("[12/12] Fused markov_head kernel (V=4096/4097, R=128/256, W=1/W=4, cancellation, tie + NaN) 0-ULP parity...\n");
    constexpr int steps = 4;
    constexpr int lanes = 4;

    auto verify_shape = [&](int vocab, int rank, uint32_t seed_base) {
        auto embed_w = synth_array({vocab, rank}, mx::bfloat16, seed_base + 1u, 0.25f);
        auto head_w = synth_array({vocab, rank}, mx::bfloat16, seed_base + 2u, 0.25f);
        auto base_w1 = synth_array({steps, vocab}, mx::float32, seed_base + 3u, 1.5f);
        auto base_w4 = synth_array({lanes * steps, vocab}, mx::float32, seed_base + 4u, 1.5f);
        mx::eval({embed_w, head_w, base_w1, base_w4});

        Weights head_weights;
        head_weights.tensors.emplace("markov_head.weight", head_w);

        // W=1 multi-step autoregressive 0-ULP parity against production decode_linear(..., false).
        {
            int32_t prev_ref_val = 37;
            int32_t prev_fus_val = 37;
            Array prev_ref(&prev_ref_val, {1}, mx::int32);
            Array prev_fus(&prev_fus_val, {1}, mx::int32);
            const uint64_t before = dspark_markov_fused_calls;
            for (int step = 0; step < steps; ++step) {
                auto lat_ref = mx::take(embed_w, prev_ref, 0);
                auto bias_ref = mx::astype(decode_linear(head_weights, lat_ref, "markov_head", false), mx::float32);
                auto row_base = mx::slice(base_w1, {step, 0}, {step + 1, vocab});
                auto readout_ref = vf::verify_readout(mx::add(row_base, bias_ref));

                int32_t ridx = step;
                auto res = dspark_markov_step_fused(
                    base_w1, embed_w, head_w, prev_fus, Array(&ridx, {1}, mx::int32));

                mx::eval({readout_ref, res.readout, res.next_tok});
                const uint32_t* r_ptr = readout_ref.data<uint32_t>();
                const uint32_t* f_ptr = res.readout.data<uint32_t>();
                require(r_ptr[0] == f_ptr[0] && r_ptr[1] == f_ptr[1],
                        "fused markov W=1 readout mismatch (V=" + std::to_string(vocab) +
                        " R=" + std::to_string(rank) + " step=" + std::to_string(step) + ")");
                const int32_t expected_next = r_ptr[0] ? static_cast<int32_t>(r_ptr[1]) : 0;
                require(res.next_tok.data<int32_t>()[0] == expected_next, "fused markov W=1 next_tok mismatch");
                prev_ref = Array(&expected_next, {1}, mx::int32);
                prev_fus = std::move(res.next_tok);
            }
            require(dspark_markov_fused_calls == before + steps, "fused markov call count mismatch");
        }

        // W=4 batched 0-ULP parity against production decode_linear(..., true).
        {
            std::vector<int32_t> init_toks{13, 511, 2047, vocab - 1};
            Array prev_fus(init_toks.data(), {lanes}, mx::int32);
            Array prev_ref(init_toks.data(), {lanes}, mx::int32);
            for (int step = 0; step < steps; ++step) {
                std::vector<int32_t> ridxs{step, steps + std::min(step, 1), 2 * steps + std::min(step, 2), 3 * steps};
                Array ridx_arr(ridxs.data(), {lanes}, mx::int32);
                auto lat_ref = mx::take(embed_w, prev_ref, 0);
                auto bias_ref = mx::astype(decode_linear(head_weights, lat_ref, "markov_head", true), mx::float32);
                auto row_base = mx::take(base_w4, ridx_arr, 0);
                auto readout_ref = vf::verify_readout(mx::add(row_base, bias_ref));

                auto res = dspark_markov_step_fused(base_w4, embed_w, head_w, prev_fus, ridx_arr);
                mx::eval({readout_ref, res.readout, res.next_tok});
                const uint32_t* r_ptr = readout_ref.data<uint32_t>();
                const uint32_t* f_ptr = res.readout.data<uint32_t>();
                std::vector<int32_t> next_ref_vec(lanes);
                for (int l = 0; l < lanes; ++l) {
                    require(r_ptr[2 * l] == f_ptr[2 * l] && r_ptr[2 * l + 1] == f_ptr[2 * l + 1],
                            "fused markov W=4 readout mismatch (V=" + std::to_string(vocab) +
                            " R=" + std::to_string(rank) + ")");
                    next_ref_vec[static_cast<size_t>(l)] = r_ptr[2 * l] ? static_cast<int32_t>(r_ptr[2 * l + 1]) : 0;
                    require(res.next_tok.data<int32_t>()[l] == next_ref_vec[static_cast<size_t>(l)],
                            "fused markov W=4 next_tok mismatch");
                }
                prev_ref = Array(next_ref_vec.data(), {lanes}, mx::int32);
                prev_fus = std::move(res.next_tok);
            }
        }
    };

    verify_shape(4096, 256, 9100u);
    verify_shape(4097, 256, 9200u);
    verify_shape(4097, 128, 9300u);

    // Reduction-order cancellation check at R=256:
    // Row 10 has values {2^26, -2^26, 1.0} in columns {0, 128, 129}. Row 20 has 0.5 in column 0.
    // Exact 32-lane strided reduction cancels 2^26 + (-2^26) on lane 0, preserving 1.0 > 0.5.
    {
        constexpr int vocab = 4097;
        constexpr int rank = 256;
        auto emb_f32 = mx::ones({vocab, rank}, mx::float32);
        auto emb_bf16 = mx::astype(emb_f32, mx::bfloat16);
        std::vector<float> head_vals(static_cast<size_t>(vocab) * static_cast<size_t>(rank), 0.0f);
        head_vals[static_cast<size_t>(10) * rank + 0] = 67108864.0f;   // +2^26
        head_vals[static_cast<size_t>(10) * rank + 128] = -67108864.0f; // -2^26
        head_vals[static_cast<size_t>(10) * rank + 129] = 1.0f;
        head_vals[static_cast<size_t>(20) * rank + 0] = 0.5f;
        auto head_bf16 = mx::astype(Array(head_vals.data(), {vocab, rank}, mx::float32), mx::bfloat16);
        auto zero_base = mx::zeros({1, vocab}, mx::float32);
        mx::eval({emb_bf16, head_bf16, zero_base});

        Weights w;
        w.tensors.emplace("markov_head.weight", head_bf16);
        int32_t zero_i32 = 0;
        Array prev(&zero_i32, {1}, mx::int32);
        auto ref_bias = mx::astype(decode_linear(w, mx::take(emb_bf16, prev, 0), "markov_head", false), mx::float32);
        auto ref_ro = vf::verify_readout(mx::add(zero_base, ref_bias));
        auto fus_res = dspark_markov_step_fused(zero_base, emb_bf16, head_bf16, prev, prev);
        mx::eval({ref_ro, fus_res.readout, fus_res.next_tok});
        const uint32_t* rp = ref_ro.data<uint32_t>();
        const uint32_t* fp = fus_res.readout.data<uint32_t>();
        require(rp[0] == 1u && fp[0] == 1u && rp[1] == fp[1] && fp[1] == 10u,
                "fused markov R=256 cancellation order must match stock decode_linear and pick row 10");
    }

    // Exact lowest-ID tie-break and NaN propagation checks (including non-16-divisible tail V=4097).
    constexpr int vocab = 4097;
    constexpr int rank = 256;
    auto zero_emb = mx::zeros({vocab, rank}, mx::bfloat16);
    auto zero_head = mx::zeros({vocab, rank}, mx::bfloat16);
    std::vector<float> tie_vals(vocab, -1.0f);
    tie_vals[777] = 5.0f;
    tie_vals[4096] = 5.0f;
    Array tie_base(tie_vals.data(), {1, vocab}, mx::float32);
    int32_t zero_i32 = 0;
    auto tie_res = dspark_markov_step_fused(
        tie_base, zero_emb, zero_head, Array(&zero_i32, {1}, mx::int32),
        Array(&zero_i32, {1}, mx::int32));
    mx::eval({tie_res.readout, tie_res.next_tok});
    require(tie_res.readout.data<uint32_t>()[0] == 1u &&
            tie_res.readout.data<uint32_t>()[1] == 777u &&
            tie_res.next_tok.data<int32_t>()[0] == 777,
            "fused markov tie-break must pick lowest ID");

    tie_vals[4096] = std::numeric_limits<float>::quiet_NaN();
    Array nan_base(tie_vals.data(), {1, vocab}, mx::float32);
    auto nan_res = dspark_markov_step_fused(
        nan_base, zero_emb, zero_head, Array(&zero_i32, {1}, mx::int32),
        Array(&zero_i32, {1}, mx::int32));
    mx::eval({nan_res.readout, nan_res.next_tok});
    require(nan_res.readout.data<uint32_t>()[0] == 0u &&
            nan_res.next_tok.data<int32_t>()[0] == 0,
            "fused markov NaN on tail row must clear ok flag and emit next_tok=0");
}

void test_dspark_markov_shortlist_fallback() {
    constexpr int vocab = 4097;
    constexpr int rank = 256;
    std::vector<float> embedding(vocab * rank);
    embedding[0] = 1.0f;
    const Array embed = mx::astype(Array(embedding.data(), {vocab, rank}, mx::float32), mx::bfloat16);
    const int32_t zero = 0;
    const Array prev(&zero, {1}, mx::int32);
    const Array idx(&zero, {1}, mx::int32);
    struct Case {
        const char* name;
        int leader;
        int other;
        float other_bias;
        float other_logit;
        uint32_t status;
        uint32_t expected;
        uint32_t valid;
    };
    for (const auto& test : {
            Case{"certified tie across intervals", 0, 16, 0.0f, 0.0f, 1, 0, 1},
            Case{"omitted winner inside the bound", 0, 15, 7.0f, -6.0f, 2, 15, 1},
            Case{"nonfinite base outside the shortlist", 0, 15, 1.0f, -INFINITY, 0, 0, 0},
            Case{"NaN in the final interval", 0, vocab - 1, 0.0f, NAN, 0, 0, 0},
            Case{"omitted lower ID wins a tie", 10, 5, 6.0f, -6.0f, 2, 5, 1},
            Case{"equal maxima in one interval", 10, 5, 0.0f, 0.0f, 2, 5, 1},
            Case{"winner at the uneven tail", vocab - 2, vocab - 1, 7.0f, -6.0f, 2, vocab - 1, 1},
        }) {
        std::vector<float> weights(vocab * rank);
        std::vector<float> logits(vocab, -7.0f);
        logits[test.leader] = 0.0f;
        weights[test.other * rank] = test.other_bias;
        logits[test.other] = test.other_logit;
        const Array head = mx::astype(Array(weights.data(), {vocab, rank}, mx::float32), mx::bfloat16);
        const Array base(logits.data(), {1, vocab}, mx::float32);
        const auto shortlist = dspark_markov_shortlist(base, head).value();
        const auto candidate = dspark_markov_shortlist_winner(base, embed, head, prev, idx, shortlist);
        const auto got = dspark_markov_step_fused(base, embed, head, prev, idx, &shortlist);
        const auto ref = dspark_markov_step_fused(base, embed, head, prev, idx);
        mx::eval({candidate, got.readout, ref.readout, got.next_tok, ref.next_tok});
        require(candidate.data<uint32_t>()[0] == test.status, test.name);
        require(got.readout.data<uint32_t>()[0] == test.valid &&
                got.readout.data<uint32_t>()[1] == test.expected, test.name);
        require(std::memcmp(got.readout.data<uint32_t>(), ref.readout.data<uint32_t>(),
                            2 * sizeof(uint32_t)) == 0 &&
                got.next_tok.data<int32_t>()[0] == ref.next_tok.data<int32_t>()[0], test.name);
        if (test.other_bias > 0.0f && test.valid) {
            require(candidate.data<uint32_t>()[1] == static_cast<uint32_t>(test.leader), test.name);
        }
    }
    const Array nan_head = mx::full({vocab, rank}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
    const Array base = mx::zeros({1, vocab}, mx::float32);
    require(!dspark_markov_shortlist(base, nan_head), "nonfinite head must keep the full fallback");
    std::puts("DSpark Markov shortlist, omitted winner, tie and nonfinite parity");
}

void test_dspark_markov_interval_bounds() {
    constexpr int rows = 5;
    for (int vocab : {256, 4097, Config::production_40().vocab_size}) {
        const auto head = mx::zeros({vocab, 256}, mx::bfloat16);
        std::vector<float> values(rows * vocab, -12.0f);
        for (int i = 0; i < vocab; ++i) {
            values[i] = -float(1 + (17 * i) % 113);
            values[vocab + i] = float(i);
            values[2 * vocab + i] = float(vocab - i);
        }
        // The runner-up and winner can belong to the same SIMD lane.
        values[3 * vocab] = 17.0f;
        values[3 * vocab + 32] = 16.0f;
        const Array base(values.data(), {rows, vocab}, mx::float32);
        mx::eval(head);
        mx::synchronize();
        mx::clear_cache();
        {
            const Array nan(std::numeric_limits<float>::quiet_NaN());
            const auto tokens = mx::contiguous(mx::full({rows, 256}, nan, mx::float32));
            const auto bounds = mx::contiguous(mx::full({rows, 512}, nan, mx::float32));
            const auto limits = mx::contiguous(mx::full({rows, 2}, nan, mx::float32));
            mx::eval({tokens, bounds, limits});
            mx::synchronize();
        }
        const auto selected = dspark_markov_shortlist(base, head).value();
        mx::eval({selected.tokens, selected.limits});
        for (int row = 0; row < rows; ++row) {
            const float* scores = values.data() + row * vocab;
            float omitted = -INFINITY, magnitude = 0.0f;
            for (int tile = 0; tile < 256; ++tile) {
                const int begin = tile * vocab / 256;
                const int end = (tile + 1) * vocab / 256;
                const auto best = std::max_element(scores + begin, scores + end) - scores;
                require(selected.tokens.data<uint32_t>()[row * 256 + tile] == uint32_t(best),
                        "Markov interval must select its first maximum");
                for (int i = begin; i < end; ++i) {
                    if (i != best) omitted = std::max(omitted, scores[i]);
                    magnitude = std::max(magnitude, std::abs(scores[i]));
                }
            }
            require(selected.limits.data<float>()[row * 2] == omitted &&
                    selected.limits.data<float>()[row * 2 + 1] == magnitude,
                    "Markov bounds must cover all omitted and all absolute logits");
        }
    }
}

void test_dspark_markov_shortlist_autoregressive_zero_ulp() {
    constexpr int vocab = 4097;
    constexpr int rank = 256;
    constexpr int steps = 5;
    const Array embed = synth_array({vocab, rank}, mx::bfloat16, 7223u, 0.25f);
    const Array head = synth_array({vocab, rank}, mx::bfloat16, 7224u, 0.25f);
    const Array random_base = synth_array({steps, vocab}, mx::float32, 7225u, 1.5f);
    std::vector<float> boost(steps * vocab, 0.0f);
    for (int step = 0; step < steps; ++step) {
        // A different favored token per row with a gap larger than twice the
        // maximum bias from these rank-256 weights and embeddings.
        boost[step * vocab + (step + 1) * 31] = 64.0f;
    }
    const Array separated_base = mx::add(random_base, Array(boost.data(), {steps, vocab}, mx::float32));
    Weights weights;
    weights.tensors.emplace("markov_head.weight", head);

    const auto verify = [&](const Array& base, uint32_t expected_status) {
        constexpr const char* control = "VESPERFORGE_DSV41_MARKOV_TOP256";
        const char* old_control = std::getenv(control);
        const std::string saved_control = old_control ? old_control : "";
        const bool restore_control = old_control != nullptr;
        setenv(control, "1", 1);
        const auto enabled = dspark_markov_shortlist(base, head);
        setenv(control, "0", 1);
        const auto disabled = dspark_markov_shortlist(base, head);
        if (restore_control) {
            setenv(control, saved_control.c_str(), 1);
        } else {
            unsetenv(control);
        }
        require(enabled.has_value() && !disabled.has_value(), "Markov shortlist stock control");

        const int32_t anchor = 37;
        Array prev_ref(&anchor, {1}, mx::int32);
        Array prev_enabled = prev_ref;
        Array prev_disabled = prev_ref;
        bool saw_expected_status = false;
        for (int32_t step = 0; step < steps; ++step) {
            const Array row_idx(&step, {1}, mx::int32);
            const auto latent = mx::take(embed, prev_ref, 0);
            const auto bias = mx::astype(decode_linear(weights, latent, "markov_head", false), mx::float32);
            const auto row = mx::slice(base, {step, 0}, {step + 1, vocab});
            const auto ref = vf::verify_readout(mx::add(row, bias));
            const auto candidate = dspark_markov_shortlist_winner(base, embed, head, prev_enabled, row_idx, *enabled);
            auto with_shortlist = dspark_markov_step_fused(base, embed, head, prev_enabled, row_idx, &*enabled);
            auto with_full_head = dspark_markov_step_fused(base, embed, head, prev_disabled, row_idx,
                                                         disabled ? &*disabled : nullptr);
            mx::eval({candidate, ref, with_shortlist.readout, with_shortlist.next_tok,
                      with_full_head.readout, with_full_head.next_tok});
            saw_expected_status |= candidate.data<uint32_t>()[0] == expected_status;
            const auto* expected = ref.data<uint32_t>();
            const int32_t next_ref = expected[0] ? static_cast<int32_t>(expected[1]) : 0;
            for (const auto* result : {&with_shortlist, &with_full_head}) {
                require(std::memcmp(expected, result->readout.data<uint32_t>(), 2 * sizeof(uint32_t)) == 0 &&
                        result->next_tok.data<int32_t>()[0] == next_ref,
                        "Markov shortlist autoregressive readout mismatch at row " + std::to_string(step));
            }
            prev_ref = Array(&next_ref, {1}, mx::int32);
            prev_enabled = std::move(with_shortlist.next_tok);
            prev_disabled = std::move(with_full_head.next_tok);
        }
        require(saw_expected_status, "Markov shortlist did not exercise status " + std::to_string(expected_status));
    };
    verify(random_base, 2);
    verify(separated_base, 1);
    std::puts("DSpark Markov shortlist multi-row autoregressive 0-ULP parity with certification and fallback");
}

void test_dspark_mxfp4_moe_zero_ulp_parity() {
    std::printf("[13/13] DSpark MXFP4 routed experts fused union (W=1..4, prewarm) 0-ULP parity...\n");
    Config cfg = make_dspark_mini_config();
    cfg.hidden_size = 512;
    cfg.moe_inter_dim = 256;
    cfg.dspark_n_routed_experts = 16;
    cfg.dspark_num_experts_per_tok = 3;
    cfg.vocab_size = 1024;
    cfg.dspark_markov_rank = 256;
    cfg.validate();

    Model model = build_mini_dspark_model(cfg, 913u);
    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const std::string ep = model.dspark_stage_key(s) + ".ffn.experts";
        for (const char* proj : {".w1", ".w3", ".w2"}) {
            const std::string key = ep + proj;
            const auto& bf = model.weights.get(key + ".weight");
            auto q = mx::quantize(bf, 32, 4, "mxfp4");
            mx::eval(q);
            model.weights.tensors.insert_or_assign(key + ".weight", mx::contiguous(q[0]));
            model.weights.tensors.insert_or_assign(key + ".scales", mx::contiguous(q[1]));
            model.weights.overrides.insert_or_assign(key, Quant{32, 4});
            model.weights.modes.insert_or_assign(key, QuantMode::mxfp4);
        }
    }

    // Verify prewarm_decode compiles MXFP4 fused MoE roots without leaking GPU memory or mutating counters.
    mx::synchronize();
    mx::clear_cache();
    setenv("VESPERFORGE_DSV41_MOE_FUSED", "0", 1);
    const auto off_stats = prewarm_decode(model);
    unsetenv("VESPERFORGE_DSV41_MOE_FUSED");
    mx::synchronize();
    mx::clear_cache();
    const size_t active_before = mx::get_active_memory();
    const uint64_t saved_calls = moe_fused::calls;
    moe_fused::calls = 41u;
    const auto stats = prewarm_decode(model);
    const size_t active_after = mx::get_active_memory();
    require(stats.dispatches > off_stats.dispatches,
            "DSpark MXFP4 prewarm_decode must add fused MXFP4 MoE dispatches over baseline");
    require(moe_fused::calls == 41u, "DSpark MXFP4 prewarm_decode must restore moe_fused::calls");
    require(active_after <= active_before, "DSpark MXFP4 prewarm_decode must not leak GPU memory");
    moe_fused::calls = saved_calls;

    std::vector<Session> sessions;
    for (int i = 0; i < 4; ++i) {
        sessions.emplace_back(cfg);
        std::vector<int32_t> prompt(6 + i);
        for (size_t j = 0; j < prompt.size(); ++j) {
            prompt[j] = static_cast<int32_t>((i * 23 + static_cast<int>(j) * 11 + 3) % cfg.vocab_size);
        }
        PrefillSegment seg{prompt, {}, true, false, false};
        std::vector<Session*> sess_ptrs{&sessions.back()};
        std::vector<Array> out_logits;
        forward_prefill_cohort(model, sess_ptrs, {seg}, nullptr, vf::precision::exact, false, out_logits);
    }

    auto assert_proposal_eq = [](const DsparkProposal& got, const DsparkProposal& ref, const std::string& label) {
        require(got.draft_tokens == ref.draft_tokens, label + " draft_tokens mismatch");
        require(!ref.confidence_logits.empty(), label + " confidence_logits empty");
        require(got.confidence_logits.size() == ref.confidence_logits.size(), label + " conf size mismatch");
        for (size_t j = 0; j < ref.confidence_logits.size(); ++j) {
            require(std::bit_cast<uint32_t>(got.confidence_logits[j]) ==
                    std::bit_cast<uint32_t>(ref.confidence_logits[j]),
                    label + " confidence_logits bit mismatch");
        }
    };

    // W=1 single-session propose (R=5: [anchor, 4x noise]).
    unsetenv("VESPERFORGE_DSV41_MOE_FUSED");
    const uint64_t w1_before = moe_fused::calls;
    const uint64_t markov_before = dspark_markov_fused_calls;
    const auto w1_fused = forward_dspark_propose(model, sessions[0], 19u, 5, 0.0f, true, false, true);
    require(dspark_markov_fused_calls == markov_before + 5, "DSpark must run all five Markov steps");
    require(w1_fused.raw_block_size == 5, "DSpark MXFP4 W=1 propose must run a 5-row block");
    require(moe_fused::calls == w1_before + static_cast<uint64_t>(cfg.dspark_num_stages),
            "DSpark MXFP4 W=1 propose must invoke fused MoE on all 3 stages");
    setenv("VESPERFORGE_DSV41_MOE_FUSED", "0", 1);
    const uint64_t w1_off = moe_fused::calls;
    setenv("VESPERFORGE_DSV41_MARKOV_TOP256", "0", 1);
    const auto w1_stock = forward_dspark_propose(model, sessions[0], 19u, 5, 0.0f, true, false, true);
    unsetenv("VESPERFORGE_DSV41_MARKOV_TOP256");
    unsetenv("VESPERFORGE_DSV41_MOE_FUSED");
    require(moe_fused::calls == w1_off, "VESPERFORGE_DSV41_MOE_FUSED=0 must bypass fused MoE");
    assert_proposal_eq(w1_fused, w1_stock, "DSpark MXFP4 W=1");

    auto check_batch_group = [&](const std::vector<DsparkProposeLane>& all_lanes,
                                 const std::array<int, 4>& expected_total_rows,
                                 const std::string& group_name) {
        for (int width = 1; width <= 4; ++width) {
            std::vector<DsparkProposeLane> lanes(all_lanes.begin(), all_lanes.begin() + width);
            unsetenv("VESPERFORGE_DSV41_MOE_FUSED");
            const uint64_t before = moe_fused::calls;
            const auto got_batch = forward_dspark_propose_batch(model, lanes, 0.0f, true, false, true);
            require(moe_fused::calls == before + static_cast<uint64_t>(cfg.dspark_num_stages),
                    group_name + " W=" + std::to_string(width) + " batch must invoke fused MoE on all 3 stages");
            setenv("VESPERFORGE_DSV41_MOE_FUSED", "0", 1);
            const auto ref_batch = forward_dspark_propose_batch(model, lanes, 0.0f, true, false, true);
            unsetenv("VESPERFORGE_DSV41_MOE_FUSED");
            require(got_batch.size() == ref_batch.size(), group_name + " batch size mismatch");
            int total_rows = 0;
            for (size_t i = 0; i < ref_batch.size(); ++i) {
                require(got_batch[i].raw_block_size == std::min(cfg.dspark_block_size, lanes[i].max_drafts),
                        group_name + " W=" + std::to_string(width) + " lane " + std::to_string(i) + " raw_block_size mismatch");
                total_rows += got_batch[i].raw_block_size;
                assert_proposal_eq(got_batch[i], ref_batch[i],
                                   group_name + " W=" + std::to_string(width) + " lane " + std::to_string(i));
            }
            require(total_rows == expected_total_rows[static_cast<size_t>(width - 1)],
                    group_name + " W=" + std::to_string(width) + " total_rows mismatch");
        }
    };

    // Ragged W=1..4 cohort propose_batch exercising R=4, 6, 9, 13 on the small union path.
    check_batch_group(
        {
            {&sessions[0], 11u, 4},
            {&sessions[1], 29u, 2},
            {&sessions[2], 43u, 3},
            {&sessions[3], 61u, 4},
        },
        {4, 6, 9, 13},
        "DSpark MXFP4 ragged");

    // Full-block W=1..4 cohort propose_batch exercising R=5, 10, 15, 20 including W=4 compact union.
    check_batch_group(
        {
            {&sessions[0], 11u, 5},
            {&sessions[1], 29u, 5},
            {&sessions[2], 43u, 5},
            {&sessions[3], 61u, 5},
        },
        {5, 10, 15, 20},
        "DSpark MXFP4 full");
}

void test_dspark_anchored_copy16_zero_ulp() {
    std::printf("[14/14] DSpark + anchored copy 16-row extension across physical 128 SWA ring (0-ULP vs K=0)...\n");
    // Use real production SWA geometry: window_size=128, swa_ring_size=144 (128 + 16),
    // and start at prompt_len=138 so a 16-row verify step wraps physical ring slots [138..143, 0..9].
    Config cfg = make_dspark_mini_config({1, 2, 3});
    cfg.window_size = 128;
    cfg.swa_ring_size = cfg.window_size + MAX_SINGLE_VERIFY_ROWS;
    cfg.dspark_ring_size = 256;
    cfg.cone_rows = cfg.default_cone_rows();
    cfg.validate();
    require(cfg.window_size == 128 && cfg.swa_ring_size == 144,
            "expected production 128/144 SWA ring geometry");
    Model model = build_mini_dspark_model(cfg, 1701u);

    std::vector<int32_t> prompt(138);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = static_cast<int32_t>((i * 19 + 7) % 200);
    }

    auto make_warm_session = [&]() {
        Session s(cfg);
        std::vector<Session*> sv{&s};
        std::vector<Array> lg;
        forward_prefill_cohort(model, sv, {{.tokens = prompt, .flush_cone = true, .emit_logits = true}},
                               nullptr, vf::precision::exact, false, lg);
        return std::pair{std::move(s), std::move(lg[0])};
    };

    // Build K=0 ground-truth sequence of 17 tokens from the frontier at pos=138.
    auto [oracle_sess, init_logits] = make_warm_session();
    auto init_ro = vf::verify_readout(init_logits);
    mx::eval(init_ro);
    const uint32_t anchor = init_ro.data<uint32_t>()[1];
    std::vector<uint32_t> k0_tokens;
    std::vector<Array> k0_logits;
    uint32_t cur = anchor;
    std::vector<Session*> ov{&oracle_sess};
    for (int step = 0; step < 17; ++step) {
        Array lg(0.0f);
        forward_decode_batch(model, ov, {static_cast<int32_t>(cur)}, nullptr, nullptr,
                             vf::precision::exact, lg, true);
        auto ro = vf::verify_readout(lg);
        mx::eval({lg, ro});
        k0_logits.push_back(lg);
        cur = ro.data<uint32_t>()[1];
        k0_tokens.push_back(cur);
    }

    // Exercise stock DSpark propose (0.15 cumulative cutoff) to get the live neural draft count.
    auto [probe_sess, _probe_lg] = make_warm_session();
    (void)_probe_lg;
    auto prop = forward_dspark_propose(model, probe_sess, anchor, 5, 0.15f, true);
    require(!prop.draft_tokens.empty(), "DSpark proposal must produce at least 1 draft");
    const int dspark_count = static_cast<int>(prop.draft_tokens.size());

    // Verify production DsparkCopyExtConfig clamping and stock control semantics.
    {
        const DsparkCopyExtConfig stock_cfg{15, 4, 5, false, 0};
        require(dspark_copy_ext_is_stock(stock_cfg) && dspark_copy_ext_ceiling(stock_cfg) == 4,
                "stock control (ext_max=0) must restore min(draft_limit, dspark_limit)");
        const DsparkCopyExtConfig fixed_clamped{15, 4, 5, true, 3};
        require(dspark_copy_ext_ceiling(fixed_clamped) == 3,
                "fixed COPY_DRAFT_K must also be clamped by COPY_EXT_MAX");
        const DsparkCopyExtConfig default_cfg{15, 4, 5, false, MAX_SINGLE_VERIFY_ROWS - 1};
        require(!dspark_copy_ext_is_stock(default_cfg) && dspark_copy_ext_ceiling(default_cfg) == 15,
                "default config must widen anchored copy extension to 15 drafts (16 verify rows)");
    }

    // Exercise the exact production splicing + settlement helpers used by vf_dsv41_copy_step.
    auto run_copy16_case = [&](const char* label,
                               const std::vector<uint32_t>& draft_seq,
                               std::span<const uint32_t> stops,
                               int ext_max,
                               int expected_total_drafts,
                               int expected_accepted,
                               int expected_kept,
                               int expected_window_after,
                               std::span<const uint32_t> neural = {},
                               int expected_neural_kept = -1) {
        require(static_cast<int>(draft_seq.size()) == MAX_SINGLE_VERIFY_ROWS - 1,
                std::string(label) + ": expected 15 draft entries");

        vf::flash_mtp::CopyHistory hist(3);
        const std::array<uint32_t, 5> hist_prefix{201u, 202u, 203u, 204u, 205u};
        hist.append(hist_prefix);
        hist.append(std::span{&anchor, 1});
        hist.append(draft_seq);
        hist.append(std::array<uint32_t, 4>{210u, 211u, 212u, 213u});
        hist.append(hist_prefix);

        const auto stop_fn = [&](uint32_t t) {
            return std::find(stops.begin(), stops.end(), t) != stops.end();
        };
        std::array<uint32_t, MAX_SINGLE_VERIFY_ROWS> buf{};
        buf[0] = anchor;
        const auto drafts = std::span{buf}.subspan(1);
        // The neural block repeats the history drafts unless a case supplies its own block.
        const int anchor_len = neural.empty() ? std::min(dspark_count, 5) : static_cast<int>(neural.size());
        for (int i = 0; i < anchor_len; ++i) {
            drafts[static_cast<size_t>(i)] =
                neural.empty() ? draft_seq[static_cast<size_t>(i)] : neural[static_cast<size_t>(i)];
        }

        CopyDraftWindow window;
        const DsparkCopyExtConfig ext_cfg{
            .single_draft_cap = MAX_SINGLE_VERIFY_ROWS - 1,
            .draft_limit = window.drafts(),
            .dspark_limit = 5,
            .fixed_copy_k = false,
            .ext_max = ext_max,
        };
        const auto splice = splice_and_extend(
            hist, anchor, drafts, anchor_len, static_cast<size_t>(anchor_len), ext_cfg, stop_fn);
        const int total_drafts = splice.kept + splice.copied;
        require(total_drafts == expected_total_drafts,
                std::string(label) + ": unexpected total draft count after copy splice");
        require(splice.kept == (expected_neural_kept < 0 ? anchor_len : expected_neural_kept),
                std::string(label) + ": unexpected kept neural draft count after copy splice");

        auto [s_ver, _vl] = make_warm_session();
        auto [s_ref, _rl] = make_warm_session();
        (void)_vl;
        (void)_rl;
        std::vector<int32_t> verify_ids(buf.begin(), buf.begin() + 1 + total_drafts);
        Array ver_logits(0.0f);
        auto res = forward_verify_step(model, s_ver, verify_ids, nullptr, nullptr,
                                       vf::precision::exact, MAX_SINGLE_VERIFY_ROWS, stops,
                                       &ver_logits, true);
        require(res.accepted_drafts == expected_accepted,
                std::string(label) + ": accepted_drafts mismatch");
        require(res.kept_inputs == expected_kept,
                std::string(label) + ": kept_inputs mismatch");
        require(static_cast<int>(res.emitted.size()) == expected_kept,
                std::string(label) + ": emitted count mismatch");

        settle_dspark_copy_window(window, total_drafts, splice.kept, res.accepted_drafts, ext_cfg);
        require(window.drafts() == expected_window_after,
                std::string(label) + ": CopyDraftWindow width after settle mismatch");

        // Compare emitted tokens and per-row logits against K=0 reference at 0-ULP.
        std::vector<Session*> rv{&s_ref};
        uint32_t ref_tok = anchor;
        for (int i = 0; i < expected_kept; ++i) {
            Array ref_lg(0.0f);
            forward_decode_batch(model, rv, {static_cast<int32_t>(ref_tok)}, nullptr, nullptr,
                                 vf::precision::exact, ref_lg, true);
            auto ro = vf::verify_readout(ref_lg);
            mx::eval({ref_lg, ro});
            const uint32_t want_tok = ro.data<uint32_t>()[1];
            require(res.emitted[static_cast<size_t>(i)] == want_tok,
                    std::string(label) + ": emitted token mismatch vs K=0");
            auto row_lg = mx::slice(ver_logits, {i, 0}, {i + 1, cfg.vocab_size});
            assert_exact_f32(row_lg, ref_lg, std::string(label) + "_row" + std::to_string(i));
            ref_tok = want_tok;
        }

        // Next 1-row decode after commit/rollback across wrapped 128/144 SWA ring must be 0-ULP identical.
        const int32_t next_in = static_cast<int32_t>(res.emitted.back());
        Array next_ver(0.0f), next_ref(0.0f);
        std::vector<Session*> vv{&s_ver};
        forward_decode_batch(model, vv, {next_in}, nullptr, nullptr, vf::precision::exact, next_ver, true);
        forward_decode_batch(model, rv, {next_in}, nullptr, nullptr, vf::precision::exact, next_ref, true);
        assert_exact_f32(next_ver, next_ref, std::string(label) + "_post_rollback_next");
    };

    // Case 1: Full 16-row acceptance across physical 128/144 SWA ring wrap (slots 138..143, 0..9).
    std::vector<uint32_t> full_oracle(k0_tokens.begin(), k0_tokens.begin() + (MAX_SINGLE_VERIFY_ROWS - 1));
    run_copy16_case("copy16_full_accept", full_oracle, {}, MAX_SINGLE_VERIFY_ROWS - 1,
                    MAX_SINGLE_VERIFY_ROWS - 1, MAX_SINGLE_VERIFY_ROWS - 1, MAX_SINGLE_VERIFY_ROWS, 15);

    // Case 2: Partial acceptance inside copy extension (accept 9 drafts, reject suffix).
    // The window keeps the accepted width.
    std::vector<uint32_t> partial_drafts = full_oracle;
    partial_drafts[9] = (partial_drafts[9] + 1u) % static_cast<uint32_t>(cfg.vocab_size);
    run_copy16_case("copy16_partial_accept", partial_drafts, {}, MAX_SINGLE_VERIFY_ROWS - 1,
                    MAX_SINGLE_VERIFY_ROWS - 1, 9, 10, 9);

    // Case 2b: The neural block diverges from history after two drafts. Five confirmed inputs
    // splice the history continuation after the two kept drafts, and every row stays 0-ULP.
    std::array<uint32_t, 5> diverged{full_oracle[0], full_oracle[1], 0u, 0u, 0u};
    for (size_t i = 2; i < diverged.size(); ++i) {
        diverged[i] = (full_oracle[i] + 7u) % static_cast<uint32_t>(cfg.vocab_size);
    }
    run_copy16_case("copy16_splice_partial_neural", full_oracle, {}, MAX_SINGLE_VERIFY_ROWS - 1,
                    MAX_SINGLE_VERIFY_ROWS - 1, MAX_SINGLE_VERIFY_ROWS - 1, MAX_SINGLE_VERIFY_ROWS, 15,
                    diverged, 2);

    // Case 3: Full rejection (0 accepted drafts -> rollback 15 rows across wrapped SWA ring).
    std::vector<uint32_t> reject_drafts = full_oracle;
    reject_drafts[0] = (reject_drafts[0] + 1u) % static_cast<uint32_t>(cfg.vocab_size);
    run_copy16_case("copy16_full_reject", reject_drafts, {}, MAX_SINGLE_VERIFY_ROWS - 1,
                    MAX_SINGLE_VERIFY_ROWS - 1, 0, 1, 4);

    // Case 4a: Stop token inside the copy-extended tail truncates extension cleanly before EOS.
    const int eos_pos = 8;
    uint32_t synthetic_eos = static_cast<uint32_t>(cfg.vocab_size - 1);
    while (std::find(full_oracle.begin(), full_oracle.begin() + eos_pos, synthetic_eos) !=
               full_oracle.begin() + eos_pos ||
           synthetic_eos == full_oracle[static_cast<size_t>(eos_pos)]) {
        --synthetic_eos;
    }
    std::vector<uint32_t> eos_tail_drafts = full_oracle;
    eos_tail_drafts[static_cast<size_t>(eos_pos)] = synthetic_eos;
    const std::array<uint32_t, 1> tail_stop{synthetic_eos};
    run_copy16_case("copy16_eos_copy_trunc", eos_tail_drafts, tail_stop, MAX_SINGLE_VERIFY_ROWS - 1,
                    eos_pos, eos_pos, eos_pos + 1, std::min(std::max(8, eos_pos), MAX_SINGLE_VERIFY_ROWS - 1));

    // Case 4b: Verifier EOS truncation when the first emitted token itself is a stop token.
    // Even if drafts do not contain the stop token, forward_verify_step commits only 1 row.
    const std::array<uint32_t, 1> emit_stop{full_oracle[0]};
    {
        auto [s_ver, _vl] = make_warm_session();
        auto [s_ref, _rl] = make_warm_session();
        (void)_vl;
        (void)_rl;
        std::vector<int32_t> verify_ids(MAX_SINGLE_VERIFY_ROWS);
        verify_ids[0] = static_cast<int32_t>(anchor);
        for (int i = 0; i < MAX_SINGLE_VERIFY_ROWS - 1; ++i) {
            verify_ids[static_cast<size_t>(i + 1)] = static_cast<int32_t>(full_oracle[static_cast<size_t>(i)]);
        }
        auto res = forward_verify_step(model, s_ver, verify_ids, nullptr, nullptr,
                                       vf::precision::exact, MAX_SINGLE_VERIFY_ROWS, emit_stop,
                                       nullptr, true);
        require(res.kept_inputs == 1 && res.emitted == std::vector<uint32_t>{full_oracle[0]},
                "copy16_eos_verify_trunc: verifier must stop on first emitted EOS token");
        Array ref_lg(0.0f);
        std::vector<Session*> rv{&s_ref};
        forward_decode_batch(model, rv, {static_cast<int32_t>(anchor)}, nullptr, nullptr,
                             vf::precision::exact, ref_lg, true);
        const int32_t next_in = static_cast<int32_t>(full_oracle[0]);
        Array next_ver(0.0f), next_ref(0.0f);
        std::vector<Session*> vv{&s_ver};
        forward_decode_batch(model, vv, {next_in}, nullptr, nullptr, vf::precision::exact, next_ver, true);
        forward_decode_batch(model, rv, {next_in}, nullptr, nullptr, vf::precision::exact, next_ref, true);
        assert_exact_f32(next_ver, next_ref, "copy16_eos_verify_trunc_next");
    }

    // Case 5: Stock control (ext_max=0) caps total drafts at max(dspark_count, 4) and resets window to 4.
    const int stock_expected_drafts = std::max(dspark_count, 4);
    run_copy16_case("copy16_stock_control", full_oracle, {}, 0,
                    stock_expected_drafts, stock_expected_drafts, stock_expected_drafts + 1, 4);
}

void test_dspark_multilane_shortlist_and_tap_vec4_checks() {
    std::printf("[15/15] Multi-lane W=2..4 Markov shortlist + vec4/size_t tap folding checks...\n");

    struct EnvGuard {
        const char* name;
        std::string saved;
        bool had = false;
        explicit EnvGuard(const char* n) : name(n) {
            if (const char* v = std::getenv(n)) {
                had = true;
                saved = v;
            }
        }
        ~EnvGuard() {
            if (had) setenv(name, saved.c_str(), 1);
            else unsetenv(name);
        }
    };

    // 1) 1D flat 4-byte offset slices (mx::eval + offset() == 4u) for Markov shortlist & tap folding.
    {
        constexpr int vocab = 4097;
        constexpr int rank = 256;
        constexpr int lanes = 4;
        constexpr int steps = 3;

        auto make_f32_off4 = [&](const mx::Shape& shape, uint32_t seed, float scale) {
            size_t n = 1;
            for (auto d : shape) n *= static_cast<size_t>(d);
            auto flat = synth_array({static_cast<int>(n + 1)}, mx::float32, seed, scale);
            mx::eval(flat);
            auto sliced = mx::reshape(mx::slice(flat, {1}, {static_cast<int>(n + 1)}), shape);
            mx::eval(sliced);
            require(sliced.offset() == 4u, "expected 4-byte offset on FP32 slice");
            return sliced;
        };
        auto make_bf16_off4 = [&](const mx::Shape& shape, uint32_t seed, float scale) {
            size_t n = 1;
            for (auto d : shape) n *= static_cast<size_t>(d);
            auto flat = synth_array({static_cast<int>(n + 2)}, mx::bfloat16, seed, scale);
            mx::eval(flat);
            auto sliced = mx::reshape(mx::slice(flat, {2}, {static_cast<int>(n + 2)}), shape);
            mx::eval(sliced);
            require(sliced.offset() == 4u, "expected 4-byte offset on BF16 slice");
            return sliced;
        };

        auto base_off4 = make_f32_off4({lanes * steps, vocab}, 8801u, 1.2f);
        auto emb_off4 = make_bf16_off4({vocab, rank}, 8802u, 0.1f);
        auto head_off4 = make_bf16_off4({vocab, rank}, 8803u, 0.1f);

        // Also build a separated base_logits with offset() == 4u to certify all 4 lanes.
        std::vector<float> sep_flat(static_cast<size_t>(lanes * steps * vocab + 1), -2.0f);
        for (int r = 0; r < lanes * steps; ++r) {
            sep_flat[1 + static_cast<size_t>(r) * vocab + static_cast<size_t>((r * 313 + 7) % vocab)] = 32.0f;
        }
        Array sep_raw(sep_flat.data(), {lanes * steps * vocab + 1}, mx::float32);
        mx::eval(sep_raw);
        auto sep_off4 = mx::reshape(mx::slice(sep_raw, {1}, {lanes * steps * vocab + 1}), {lanes * steps, vocab});
        mx::eval(sep_off4);
        require(sep_off4.offset() == 4u, "expected 4-byte offset on separated FP32 base_logits");

        Weights w_off4;
        w_off4.tensors.emplace("markov_head.weight", head_off4);

        for (const Array* base_ptr : {&sep_off4, &base_off4}) {
            const Array& base = *base_ptr;
            auto sl = dspark_markov_shortlist(base, head_off4);
            require(sl.has_value(), "shortlist must succeed on offset()==4u inputs");
            std::vector<int32_t> init_toks{11, 513, 2048, vocab - 1};
            Array prev_sl(init_toks.data(), {lanes}, mx::int32);
            Array prev_full = prev_sl;
            for (int step = 0; step < steps; ++step) {
                std::vector<int32_t> ridxs{step, steps + step, 2 * steps + step, 3 * steps + step};
                Array ridx_arr(ridxs.data(), {lanes}, mx::int32);
                const uint64_t sl_before = dspark_markov_shortlist_calls;
                auto res_sl = dspark_markov_step_fused(base, emb_off4, head_off4, prev_sl, ridx_arr, &*sl);
                require(dspark_markov_shortlist_calls == sl_before + 1,
                        "W=4 shortlist step must increment dspark_markov_shortlist_calls by +1");
                const uint64_t sl_mid = dspark_markov_shortlist_calls;
                auto res_full = dspark_markov_step_fused(base, emb_off4, head_off4, prev_full, ridx_arr, nullptr);
                require(dspark_markov_shortlist_calls == sl_mid,
                        "full-scan step without shortlist must not increment shortlist counter");
                auto lat_ref = mx::take(emb_off4, prev_full, 0);
                auto bias_ref = mx::astype(decode_linear(w_off4, lat_ref, "markov_head", true), mx::float32);
                auto ro_ref = vf::verify_readout(mx::add(mx::take(base, ridx_arr, 0), bias_ref));
                mx::eval({res_sl.readout, res_sl.next_tok, res_full.readout, res_full.next_tok, ro_ref});
                require(std::memcmp(res_sl.readout.data<uint32_t>(), res_full.readout.data<uint32_t>(),
                                    static_cast<size_t>(lanes) * 2u * sizeof(uint32_t)) == 0 &&
                        std::memcmp(res_sl.readout.data<uint32_t>(), ro_ref.data<uint32_t>(),
                                    static_cast<size_t>(lanes) * 2u * sizeof(uint32_t)) == 0 &&
                        std::memcmp(res_sl.next_tok.data<int32_t>(), res_full.next_tok.data<int32_t>(),
                                    static_cast<size_t>(lanes) * sizeof(int32_t)) == 0,
                        "W=4 offset()==4u shortlist readout 0-ULP mismatch");
                prev_sl = std::move(res_sl.next_tok);
                prev_full = std::move(res_full.next_tok);
            }
        }

        // Tap folding offset()==4u for both vec4 (dim % 4 == 0) and scalar size_t fallback (dim % 4 != 0).
        for (int dim : {64, 66}) {
            constexpr int rows = 5;
            std::vector<Array> taps_off4, expected;
            for (int i = 0; i < 3; ++i) {
                taps_off4.push_back(make_bf16_off4({rows, 4, dim}, 8900u + static_cast<uint32_t>(i), 1.4f));
                expected.push_back(fold_tap_mean_bf16(taps_off4.back()));
            }
            const uint64_t before = dspark_tap_concat_calls;
            auto got = fold_tap_mean_concat3_bf16_gpu(taps_off4);
            require(dspark_tap_concat_calls == before + 1, "tap concat counter must increment +1 on offset()==4u");
            assert_exact_bf16(got, mx::concatenate(expected, -1), "tap_fold_off4_dim_" + std::to_string(dim));
        }

        // Non-contiguous tap view must fall back to stock fold_tap_mean_bf16 at 0-ULP.
        {
            std::vector<Array> non_contig, expected;
            for (int i = 0; i < 3; ++i) {
                auto raw = synth_array({4, 3, 64}, mx::bfloat16, 8950u + static_cast<uint32_t>(i), 1.1f);
                auto t = mx::transpose(raw, {1, 0, 2});
                non_contig.push_back(t);
                expected.push_back(fold_tap_mean_bf16(t));
            }
            const uint64_t before = dspark_tap_concat_calls;
            auto got = fold_tap_mean_concat3_bf16_gpu(non_contig);
            require(dspark_tap_concat_calls == before, "non-contiguous tap must not hit fused tap kernel");
            assert_exact_bf16(got, mx::concatenate(expected, -1), "tap_fold_non_contig_fallback");
        }
    }

    // 2) Per-lane qNaN / +Inf / -Inf / -0.0f isolation & cross-interval / omitted-winner ties (W=4).
    {
        constexpr int vocab = 4097;
        constexpr int rank = 256;
        constexpr int lanes = 4;
        std::vector<float> emb_vals(static_cast<size_t>(vocab) * rank, 0.0f);
        for (int l = 0; l < lanes; ++l) {
            emb_vals[static_cast<size_t>(l) * rank + 0] = 1.0f;
        }
        std::vector<float> head_vals(static_cast<size_t>(vocab) * rank, 0.0f);
        // Omitted token 5 gets +6.0 bias so on lane 1 it ties/beats shortlist leader 10 (lowest ID = 5).
        head_vals[static_cast<size_t>(5) * rank + 0] = 6.0f;
        auto emb = mx::astype(Array(emb_vals.data(), {vocab, rank}, mx::float32), mx::bfloat16);
        auto head = mx::astype(Array(head_vals.data(), {vocab, rank}, mx::float32), mx::bfloat16);

        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        const float ninf = -std::numeric_limits<float>::infinity();

        for (float nonfinite_val : {qnan, pinf, ninf}) {
            std::vector<float> logits(static_cast<size_t>(lanes) * vocab, -10.0f);
            // Lane 0: certified cross-interval tie with -0.0f vs +0.0f (tokens 0 and 16 -> lowest ID 0, status 1).
            logits[0 * vocab + 0] = -0.0f;
            logits[0 * vocab + 16] = 0.0f;
            // Lane 1: omitted lower ID 5 (-6.0 + 6.0 = 0.0) ties shortlist leader 10 (0.0 + 0.0 = 0.0) -> status 2, wins 5.
            logits[1 * vocab + 10] = 0.0f;
            logits[1 * vocab + 5] = -6.0f;
            // Lane 2: non-finite injection on tail token -> status 0, ok=0, next_tok=0 (must not poison lanes 0,1,3).
            logits[2 * vocab + 0] = 8.0f;
            logits[2 * vocab + vocab - 1] = nonfinite_val;
            // Lane 3: clean certified winner at token 3000 -> status 1, ok=1, next_tok=3000.
            logits[3 * vocab + 3000] = 20.0f;

            Array base(logits.data(), {lanes, vocab}, mx::float32);
            std::vector<int32_t> prev_vec{0, 1, 2, 3};
            std::vector<int32_t> row_vec{0, 1, 2, 3};
            Array prev(prev_vec.data(), {lanes}, mx::int32);
            Array ridxs(row_vec.data(), {lanes}, mx::int32);

            auto sl = dspark_markov_shortlist(base, head).value();
            auto cand = dspark_markov_shortlist_winner(base, emb, head, prev, ridxs, sl);
            auto got = dspark_markov_step_fused(base, emb, head, prev, ridxs, &sl);
            auto ref = dspark_markov_step_fused(base, emb, head, prev, ridxs, nullptr);
            mx::eval({cand, got.readout, got.next_tok, ref.readout, ref.next_tok});

            const uint32_t* cp = cand.data<uint32_t>();
            require(cp[0 * 4] == 1u && cp[1 * 4] == 2u && cp[2 * 4] == 0u && cp[3 * 4] == 1u,
                    "W=4 mixed status (certified/prune/nonfinite/certified) mismatch");

            const uint32_t* gp = got.readout.data<uint32_t>();
            const uint32_t* rp = ref.readout.data<uint32_t>();
            require(std::memcmp(gp, rp, static_cast<size_t>(lanes) * 2u * sizeof(uint32_t)) == 0 &&
                    std::memcmp(got.next_tok.data<int32_t>(), ref.next_tok.data<int32_t>(),
                                static_cast<size_t>(lanes) * sizeof(int32_t)) == 0,
                    "W=4 mixed isolation & tie 0-ULP mismatch");
            require(gp[0] == 1u && gp[1] == 0u, "lane 0 certified cross-interval tie must pick lowest ID 0");
            require(gp[2] == 1u && gp[3] == 5u, "lane 1 omitted lower-ID tie must pick ID 5");
            require(gp[4] == 0u && got.next_tok.data<int32_t>()[2] == 0,
                    "lane 2 nonfinite must clear ok and emit next_tok=0");
            require(gp[6] == 1u && gp[7] == 3000u, "lane 3 certified winner must be unaffected by lane 2 nonfinite");
        }
    }

    // 3) Negative guards: lanes=0, CPU device, vocab < 512, ENV=0 fallbacks.
    {
        auto empty_prev = mx::zeros({0}, mx::int32);
        auto empty_rows = mx::zeros({0}, mx::int32);
        auto dummy_base = mx::zeros({1, 1024}, mx::float32);
        auto dummy_w = mx::zeros({1024, 256}, mx::bfloat16);
        auto sl_ok = dspark_markov_shortlist(dummy_base, dummy_w).value();
        auto empty_cand = dspark_markov_shortlist_winner(dummy_base, dummy_w, dummy_w, empty_prev, empty_rows, sl_ok);
        auto empty_step = dspark_markov_step_fused(dummy_base, dummy_w, dummy_w, empty_prev, empty_rows, &sl_ok);
        require(empty_cand.shape() == mx::Shape({0, 4}) &&
                empty_step.readout.shape() == mx::Shape({0, 2}) &&
                empty_step.next_tok.shape() == mx::Shape({0}),
                "lanes=0 guard must return empty tensors cleanly");

        Weights guard_w;
        guard_w.tensors.emplace("e.weight", dummy_w);
        guard_w.tensors.emplace("h.weight", dummy_w);
        require(!supports_dspark_markov_fused(guard_w, "e", "h", 1024, 0), "lanes=0 must be rejected");
        require(!supports_dspark_markov_fused(guard_w, "e", "h", 511, 2), "vocab < 512 must be rejected");
        require(!dspark_markov_shortlist(mx::zeros({1, 255}, mx::float32), mx::zeros({255, 256}, mx::bfloat16)),
                "shortlist must reject vocab < 256");

        // CPU device guard
        {
            mx::set_default_device(mx::Device::cpu);
            const bool sup_cpu = supports_dspark_markov_fused(guard_w, "e", "h", 1024, 2);
            const auto sl_cpu = dspark_markov_shortlist(dummy_base, dummy_w);
            std::vector<Array> cpu_taps{
                mx::zeros({2, 4, 16}, mx::bfloat16),
                mx::zeros({2, 4, 16}, mx::bfloat16),
                mx::zeros({2, 4, 16}, mx::bfloat16),
            };
            const uint64_t tap_before = dspark_tap_concat_calls;
            auto cpu_folded = fold_tap_mean_concat3_bf16_gpu(cpu_taps);
            const uint64_t tap_after = dspark_tap_concat_calls;
            mx::set_default_device(mx::Device::gpu);
            require(!sup_cpu && !sl_cpu.has_value() && tap_after == tap_before &&
                    cpu_folded.shape() == mx::Shape({2, 48}),
                    "CPU device guard must disable GPU shortlist/fused/tap kernels");
        }

        // ENV=0 guards (VESPERFORGE_DSV41_MARKOV_FUSED=0 and VESPERFORGE_DSV41_MARKOV_TOP256=0)
        {
            EnvGuard g_fused("VESPERFORGE_DSV41_MARKOV_FUSED");
            EnvGuard g_top("VESPERFORGE_DSV41_MARKOV_TOP256");
            setenv("VESPERFORGE_DSV41_MARKOV_FUSED", "0", 1);
            require(!supports_dspark_markov_fused(guard_w, "e", "h", 1024, 2),
                    "VESPERFORGE_DSV41_MARKOV_FUSED=0 must disable fused markov");
            setenv("VESPERFORGE_DSV41_MARKOV_FUSED", "1", 1);
            setenv("VESPERFORGE_DSV41_MARKOV_TOP256", "0", 1);
            require(!dspark_markov_shortlist(dummy_base, dummy_w).has_value(),
                    "VESPERFORGE_DSV41_MARKOV_TOP256=0 must disable shortlist");
        }
    }

    // 4) End-to-end W=4 propose_dspark_block_batch: shortlist counter +steps and ENV=0 0-ULP parity.
    {
        Config cfg = make_dspark_mini_config({1, 2, 3});
        cfg.vocab_size = 1024;
        cfg.dspark_markov_rank = 256;
        cfg.validate();
        Model model = build_mini_dspark_model(cfg, 1901u);

        std::vector<Session> sessions;
        for (int i = 0; i < 4; ++i) {
            sessions.emplace_back(cfg);
            std::vector<int32_t> prompt(6 + i);
            for (size_t j = 0; j < prompt.size(); ++j) {
                prompt[j] = static_cast<int32_t>((i * 29 + static_cast<int>(j) * 13 + 7) % cfg.vocab_size);
            }
            std::vector<Session*> sv{&sessions.back()};
            std::vector<Array> out;
            forward_prefill_cohort(model, sv, {{.tokens = prompt, .flush_cone = true, .emit_logits = true}},
                                   nullptr, vf::precision::exact, false, out);
        }

        std::vector<DsparkProposeLane> lanes{
            {&sessions[0], 17u, 4},
            {&sessions[1], 31u, 3},
            {&sessions[2], 47u, 4},
            {&sessions[3], 61u, 2},
        };
        EnvGuard g_fused("VESPERFORGE_DSV41_MARKOV_FUSED");
        EnvGuard g_top("VESPERFORGE_DSV41_MARKOV_TOP256");
        unsetenv("VESPERFORGE_DSV41_MARKOV_FUSED");
        unsetenv("VESPERFORGE_DSV41_MARKOV_TOP256");

        const uint64_t sl_before = dspark_markov_shortlist_calls;
        auto got_sl = forward_dspark_propose_batch(model, lanes, 0.15f, true, false, true);
        require(dspark_markov_shortlist_calls == sl_before + 4,
                "W=4 propose_dspark_block_batch must hit shortlist on all max_block=4 steps");

        setenv("VESPERFORGE_DSV41_MARKOV_TOP256", "0", 1);
        const uint64_t sl_off_before = dspark_markov_shortlist_calls;
        auto got_no_sl = forward_dspark_propose_batch(model, lanes, 0.15f, true, false, true);
        require(dspark_markov_shortlist_calls == sl_off_before,
                "VESPERFORGE_DSV41_MARKOV_TOP256=0 must bypass shortlist in propose_dspark_block_batch");

        setenv("VESPERFORGE_DSV41_MARKOV_FUSED", "0", 1);
        auto got_stock = forward_dspark_propose_batch(model, lanes, 0.15f, true, false, true);

        for (size_t i = 0; i < lanes.size(); ++i) {
            require(got_sl[i].draft_tokens == got_no_sl[i].draft_tokens &&
                    got_sl[i].draft_tokens == got_stock[i].draft_tokens,
                    "W=4 propose_dspark_block_batch ENV=0 draft_tokens 0-ULP mismatch");
            require(got_sl[i].confidence_logits.size() == got_stock[i].confidence_logits.size(),
                    "W=4 propose_dspark_block_batch confidence_logits size mismatch");
            for (size_t j = 0; j < got_stock[i].confidence_logits.size(); ++j) {
                require(std::bit_cast<uint32_t>(got_sl[i].confidence_logits[j]) ==
                            std::bit_cast<uint32_t>(got_no_sl[i].confidence_logits[j]) &&
                        std::bit_cast<uint32_t>(got_sl[i].confidence_logits[j]) ==
                            std::bit_cast<uint32_t>(got_stock[i].confidence_logits[j]),
                        "W=4 propose_dspark_block_batch ENV=0 confidence_logits 0-ULP mismatch");
            }
        }
    }
}

void test_dspark_batched_spans_and_attn_checks() {
    std::printf("[16/16] DSpark batched KV/Q/O span kernels + 4D block attention checks...\n");

    struct EnvGuard {
        std::string name;
        std::string prev;
        bool had = false;
        explicit EnvGuard(const char* n) : name(n) {
            if (const char* v = std::getenv(n)) {
                had = true;
                prev = v;
            }
        }
        ~EnvGuard() {
            if (had) setenv(name.c_str(), prev.c_str(), 1);
            else unsetenv(name.c_str());
        }
    };

    auto make_bf16_off4 = [&](const mx::Shape& shape, uint32_t seed, float scale) {
        size_t n = 1;
        for (auto d : shape) n *= static_cast<size_t>(d);
        auto flat = synth_array({static_cast<int>(n + 2)}, mx::bfloat16, seed, scale);
        mx::eval(flat);
        auto sliced = mx::reshape(mx::slice(flat, {2}, {static_cast<int>(n + 2)}), shape);
        mx::eval(sliced);
        require(sliced.flags().row_contiguous && sliced.offset() == 4u,
                "expected evaluated row-contiguous offset()==4u BF16 slice");
        return sliced;
    };
    auto make_f32_off4 = [&](const mx::Shape& shape, uint32_t seed, float scale) {
        size_t n = 1;
        for (auto d : shape) n *= static_cast<size_t>(d);
        auto flat = synth_array({static_cast<int>(n + 1)}, mx::float32, seed, scale);
        mx::eval(flat);
        auto sliced = mx::reshape(mx::slice(flat, {1}, {static_cast<int>(n + 1)}), shape);
        mx::eval(sliced);
        require(sliced.flags().row_contiguous && sliced.offset() == 4u,
                "expected evaluated row-contiguous offset()==4u FP32 slice");
        return sliced;
    };
    auto make_i32_off4 = [&](const std::vector<int32_t>& vals, const mx::Shape& shape) {
        std::vector<int32_t> padded(vals.size() + 1, 0);
        std::copy(vals.begin(), vals.end(), padded.begin() + 1);
        Array flat(padded.data(), {static_cast<int>(padded.size())}, mx::int32);
        mx::eval(flat);
        auto sliced = mx::reshape(mx::slice(flat, {1}, {static_cast<int>(padded.size())}), shape);
        mx::eval(sliced);
        require(sliced.flags().row_contiguous && sliced.offset() == 4u,
                "expected evaluated row-contiguous offset()==4u INT32 slice");
        return sliced;
    };

    EnvGuard g_batch("VESPERFORGE_DSV41_DSPARK_BATCH_ATTN");
    unsetenv("VESPERFORGE_DSV41_DSPARK_BATCH_ATTN");

    // 1) 1D flat 4-byte offset slices (mx::eval + offset()==4u) + counter +1 + ENV=0 0-ULP.
    {
        for (const auto& [dim, rope_dim, gs] : std::vector<std::tuple<int, int, int>>{
                 {512, 64, 32}, {512, 64, 128}, {64, 32, 32}}) {
            constexpr int in_rows = 14;
            constexpr int out_rows = 10;
            auto kv_off4 = make_bf16_off4({in_rows, dim}, 9101u + static_cast<uint32_t>(dim + gs), 1.3f);
            auto inv_off4 = make_f32_off4({rope_dim / 2}, 9102u, 0.25f);
            std::vector<int32_t> info_vals;
            info_vals.reserve(out_rows * 2);
            for (int r = 0; r < out_rows; ++r) {
                info_vals.push_back((r * 3 + 2) % in_rows);
                info_vals.push_back(120 + r * 7);
            }
            auto info_off4 = make_i32_off4(info_vals, {out_rows, 2});

            const uint64_t before = dspark_kv_rope_quant_spans_calls;
            auto got = dspark_kv_rope_act_quant_spans_gpu(kv_off4, inv_off4, info_off4, rope_dim, gs);
            require(dspark_kv_rope_quant_spans_calls == before + 1,
                    "kv_rope_act_quant_spans must increment call counter by +1 on offset()==4u");

            setenv("VESPERFORGE_DSV41_DSPARK_BATCH_ATTN", "0", 1);
            const uint64_t off_before = dspark_kv_rope_quant_spans_calls;
            auto want = dspark_kv_rope_act_quant_spans_gpu(kv_off4, inv_off4, info_off4, rope_dim, gs);
            require(dspark_kv_rope_quant_spans_calls == off_before,
                    "ENV=0 must bypass kv_rope_act_quant_spans kernel");
            unsetenv("VESPERFORGE_DSV41_DSPARK_BATCH_ATTN");

            assert_exact_bf16(got, want, "kv_rope_quant_off4_d" + std::to_string(dim) + "_gs" + std::to_string(gs));
        }

        for (bool inv_flag : {false, true}) {
            constexpr int rows = 12;
            constexpr int heads = 16;
            constexpr int dim = 512;
            constexpr int rope_dim = 64;
            auto x_off4 = make_bf16_off4({rows, heads, dim}, inv_flag ? 9201u : 9202u, 1.1f);
            auto inv_off4 = make_f32_off4({rope_dim / 2}, 9203u, 0.2f);
            std::vector<int32_t> pos_vals(rows);
            for (int r = 0; r < rows; ++r) pos_vals[static_cast<size_t>(r)] = 500 + r * 11;
            auto pos_off4 = make_i32_off4(pos_vals, {rows});

            const uint64_t before = dspark_q_o_rope_spans_calls;
            auto got = dspark_q_o_rope_spans_gpu(x_off4, inv_off4, pos_off4, rope_dim, inv_flag);
            require(dspark_q_o_rope_spans_calls == before + 1,
                    "q_o_rope_spans must increment call counter by +1 on offset()==4u");

            setenv("VESPERFORGE_DSV41_DSPARK_BATCH_ATTN", "0", 1);
            const uint64_t off_before = dspark_q_o_rope_spans_calls;
            auto want = dspark_q_o_rope_spans_gpu(x_off4, inv_off4, pos_off4, rope_dim, inv_flag);
            require(dspark_q_o_rope_spans_calls == off_before,
                    "ENV=0 must bypass q_o_rope_spans kernel");
            unsetenv("VESPERFORGE_DSV41_DSPARK_BATCH_ATTN");

            assert_exact_bf16(got, want, inv_flag ? "o_rope_off4" : "q_rope_off4");
        }

        for (bool causal : {false, true}) {
            constexpr int W = 4, B = 5, H = 16, D = 512, hist_len = 256;
            auto q_off4 = make_bf16_off4({W, B, H, D}, causal ? 9301u : 9302u, 0.6f);
            auto kv_off4 = make_bf16_off4({W, B, D}, 9303u, 0.6f);
            auto sink_off4 = make_f32_off4({H}, 9304u, 0.8f);
            std::vector<Array> hists_off4;
            for (int i = 0; i < W; ++i) {
                hists_off4.push_back(make_bf16_off4({hist_len, D}, 9310u + static_cast<uint32_t>(i), 0.6f));
            }
            const uint64_t before = dspark_batch_attn_calls;
            auto got = dspark_block_attention_batch_gpu(q_off4, hists_off4, kv_off4, sink_off4, D, causal);
            require(dspark_batch_attn_calls == before + 1,
                    "dspark_block_attention_batch_gpu must increment call counter by +1 on offset()==4u");

            setenv("VESPERFORGE_DSV41_DSPARK_BATCH_ATTN", "0", 1);
            const uint64_t off_before = dspark_batch_attn_calls;
            auto want = dspark_block_attention_batch_gpu(q_off4, hists_off4, kv_off4, sink_off4, D, causal);
            require(dspark_batch_attn_calls == off_before,
                    "ENV=0 must bypass dspark_block_attention_batch_gpu");
            unsetenv("VESPERFORGE_DSV41_DSPARK_BATCH_ATTN");

            assert_exact_bf16(got, want, causal ? "batch_attn_off4_causal" : "batch_attn_off4_bidir");
        }
        // Small total_k (hist_len=16, B=5) where MLX matmul dispatch differs must auto-fallback at 0-ULP.
        {
            constexpr int W = 4, B = 5, H = 16, D = 512, hist_len = 16;
            auto q_off4 = make_bf16_off4({W, B, H, D}, 9302u, 0.6f);
            auto kv_off4 = make_bf16_off4({W, B, D}, 9303u, 0.6f);
            auto sink_off4 = make_f32_off4({H}, 9304u, 0.8f);
            std::vector<Array> hists_off4;
            for (int i = 0; i < W; ++i) {
                hists_off4.push_back(make_bf16_off4({hist_len, D}, 9310u + static_cast<uint32_t>(i), 0.6f));
            }
            auto got = dspark_block_attention_batch_gpu(q_off4, hists_off4, kv_off4, sink_off4, D, false);
            setenv("VESPERFORGE_DSV41_DSPARK_BATCH_ATTN", "0", 1);
            auto want = dspark_block_attention_batch_gpu(q_off4, hists_off4, kv_off4, sink_off4, D, false);
            unsetenv("VESPERFORGE_DSV41_DSPARK_BATCH_ATTN");
            assert_exact_bf16(got, want, "batch_attn_off4_small_totalk_fallback");
        }
    }

    // 2) total_rows==0, W=1 zero-trigger, heterogeneous (B, H_len) mixed batch & ring wraparound.
    {
        auto inv_f = synth_array({32}, mx::float32, 9401u, 0.2f);
        const uint64_t kv_before = dspark_kv_rope_quant_spans_calls;
        const uint64_t qo_before = dspark_q_o_rope_spans_calls;
        auto empty_kv = dspark_kv_rope_act_quant_spans_gpu(
            mx::zeros({0, 512}, mx::bfloat16), inv_f, mx::zeros({0, 2}, mx::int32), 64, 32);
        auto empty_qo = dspark_q_o_rope_spans_gpu(
            mx::zeros({0, 16, 512}, mx::bfloat16), inv_f, mx::zeros({0}, mx::int32), 64, false);
        require(empty_kv.shape() == mx::Shape({0, 512}) && empty_qo.shape() == mx::Shape({0, 16, 512}),
                "total_rows==0 must return matching empty shapes");
        require(dspark_kv_rope_quant_spans_calls == kv_before &&
                dspark_q_o_rope_spans_calls == qo_before,
                "total_rows==0 must not launch span kernels");

        Config cfg = make_dspark_mini_config({1, 2, 3});
        Model model = build_mini_dspark_model(cfg, 9455u);
        std::vector<Session> sessions;
        const std::vector<int> prompt_lens{12, 45, 64, 50};  // unwrapped, wrapped, exact %32==0, wrapped
        for (int i = 0; i < 4; ++i) {
            sessions.emplace_back(cfg);
            std::vector<int32_t> prompt(static_cast<size_t>(prompt_lens[static_cast<size_t>(i)]));
            for (size_t j = 0; j < prompt.size(); ++j) {
                prompt[j] = static_cast<int32_t>((i * 31 + static_cast<int>(j) * 17 + 5) % cfg.vocab_size);
            }
            std::vector<Session*> sv{&sessions.back()};
            std::vector<Array> out;
            forward_prefill_cohort(model, sv, {{.tokens = prompt, .flush_cone = true, .emit_logits = true}},
                                   nullptr, vf::precision::exact, false, out);
        }

        // W=1 zero-trigger check on propose_dspark_block and inject_dspark_context_kv_cohort(w=1).
        {
            const uint64_t kv0 = dspark_kv_rope_quant_spans_calls;
            const uint64_t qo0 = dspark_q_o_rope_spans_calls;
            const uint64_t ba0 = dspark_batch_attn_calls;
            auto p1 = propose_dspark_block(model.weights, model.prefix, cfg, sessions[0], 19u, 5, 0.0f, true);
            require(!p1.draft_tokens.empty(), "W=1 propose_dspark_block must succeed");
            Session s_copy(cfg);
            std::vector<Session*> sv1{&s_copy};
            std::vector<Array> t1{
                synth_array({4, cfg.hidden_size}, mx::bfloat16, 9460u, 0.2f),
                synth_array({4, cfg.hidden_size}, mx::bfloat16, 9461u, 0.2f),
                synth_array({4, cfg.hidden_size}, mx::bfloat16, 9462u, 0.2f),
            };
            inject_dspark_context_kv_cohort(model.weights, model.prefix, cfg, sv1, t1, {0}, {4}, true);
            require(dspark_kv_rope_quant_spans_calls == kv0 &&
                    dspark_q_o_rope_spans_calls == qo0 &&
                    dspark_batch_attn_calls == ba0,
                    "W=1 propose/inject must never trigger batched span/attn kernels");
        }

        // Heterogeneous (B, H_len) mixed batch: lane 0 (B=5,H=12), lane 1&2 (B=5,H=32 grouped!), lane 3 (B=3,H=32).
        std::vector<DsparkProposeLane> het_lanes{
            {&sessions[0], 11u, 5},
            {&sessions[1], 23u, 5},
            {&sessions[2], 37u, 5},
            {&sessions[3], 53u, 3},
        };
        const uint64_t ba_before = dspark_batch_attn_calls;
        auto het_batched = forward_dspark_propose_batch(model, het_lanes, 0.15f, true, false, true);
        require(dspark_batch_attn_calls == ba_before + static_cast<uint64_t>(cfg.dspark_num_stages),
                "heterogeneous batch must group same-shape (B=5,H=32) pair across all 3 stages");

        setenv("VESPERFORGE_DSV41_DSPARK_BATCH_ATTN", "0", 1);
        auto het_stock = forward_dspark_propose_batch(model, het_lanes, 0.15f, true, false, true);
        unsetenv("VESPERFORGE_DSV41_DSPARK_BATCH_ATTN");

        for (size_t i = 0; i < het_lanes.size(); ++i) {
            auto single = propose_dspark_block(model.weights, model.prefix, cfg, *het_lanes[i].session,
                                               het_lanes[i].anchor_token, het_lanes[i].max_drafts,
                                               0.15f, true, false, true);
            require(het_batched[i].draft_tokens == het_stock[i].draft_tokens &&
                    het_batched[i].draft_tokens == single.draft_tokens,
                    "heterogeneous mixed batch draft_tokens 0-ULP mismatch");
            for (size_t j = 0; j < single.confidence_logits.size(); ++j) {
                require(std::bit_cast<uint32_t>(het_batched[i].confidence_logits[j]) ==
                            std::bit_cast<uint32_t>(het_stock[i].confidence_logits[j]) &&
                        std::bit_cast<uint32_t>(het_batched[i].confidence_logits[j]) ==
                            std::bit_cast<uint32_t>(single.confidence_logits[j]),
                        "heterogeneous mixed batch confidence_logits 0-ULP mismatch");
            }
        }

        // inject_dspark_context_kv_cohort with len > ring_size (truncation) + wraparound parity.
        {
            std::vector<Session> sa, sb;
            std::vector<Session*> pa, pb;
            for (int i = 0; i < 4; ++i) {
                sa.emplace_back(cfg);
                sb.emplace_back(cfg);
            }
            for (int i = 0; i < 4; ++i) {
                pa.push_back(&sa[static_cast<size_t>(i)]);
                pb.push_back(&sb[static_cast<size_t>(i)]);
            }
            const std::vector<int> lens{5, 40, 12, 33};  // lanes 1 & 3 exceed ring_size=32
            const std::vector<int> starts{0, 20, 28, 30};  // lanes 2 & 3 wrap across 32
            const int sum_len = 5 + 40 + 12 + 33;
            std::vector<Array> taps{
                synth_array({sum_len, cfg.hidden_size}, mx::bfloat16, 9470u, 0.25f),
                synth_array({sum_len, cfg.hidden_size}, mx::bfloat16, 9471u, 0.25f),
                synth_array({sum_len, cfg.hidden_size}, mx::bfloat16, 9472u, 0.25f),
            };
            const uint64_t kv_inj_before = dspark_kv_rope_quant_spans_calls;
            inject_dspark_context_kv_cohort(model.weights, model.prefix, cfg, pa, taps, starts, lens, true);
            require(dspark_kv_rope_quant_spans_calls == kv_inj_before + static_cast<uint64_t>(cfg.dspark_num_stages),
                    "inject_dspark_context_kv_cohort must hit kv_rope_quant_spans once per stage");

            setenv("VESPERFORGE_DSV41_DSPARK_BATCH_ATTN", "0", 1);
            inject_dspark_context_kv_cohort(model.weights, model.prefix, cfg, pb, taps, starts, lens, true);
            unsetenv("VESPERFORGE_DSV41_DSPARK_BATCH_ATTN");

            for (int i = 0; i < 4; ++i) {
                for (int s = 0; s < cfg.dspark_num_stages; ++s) {
                    assert_exact_bf16(
                        sa[static_cast<size_t>(i)].dspark_rings[static_cast<size_t>(s)].ring_array(),
                        sb[static_cast<size_t>(i)].dspark_rings[static_cast<size_t>(s)].ring_array(),
                        "inject_wrap_ring_lane" + std::to_string(i) + "_s" + std::to_string(s));
                }
            }
        }
    }

    // 3) Lane 1 poisoned with qNaN / +Inf / -Inf / BF16 subnormal 0x0001 / -0.0f:
    //    lanes 0, 2, 3 must remain bit-exact with zero cross-lane contamination.
    {
        constexpr int W = 4, B = 4, H = 8, D = 512, rope_dim = 64, gs = 32, hist_len = 8;
        const int total_rows = W * B;
        auto inv_f = synth_array({rope_dim / 2}, mx::float32, 9501u, 0.2f);
        auto sink = synth_array({H}, mx::float32, 9502u, 0.7f);

        auto poison_lane1_bf16 = [](const Array& src, size_t lane_elems) {
            auto c = mx::contiguous(src);
            mx::eval(c);
            std::vector<uint16_t> bits(c.size());
            std::memcpy(bits.data(), c.data<mx::bfloat16_t>(), bits.size() * sizeof(uint16_t));
            const uint16_t specials[5] = {
                0x7fc0u,  // qNaN
                0x7f80u,  // +Inf
                0xff80u,  // -Inf
                0x0001u,  // smallest positive BF16 subnormal
                0x8000u,  // -0.0f
            };
            for (size_t k = 0; k < lane_elems; ++k) {
                bits[lane_elems + k] = specials[k % 5u];
            }
            auto buf = mx::allocator::malloc(bits.size() * sizeof(uint16_t));
            std::memcpy(buf.buffer().raw_ptr(), bits.data(), bits.size() * sizeof(uint16_t));
            return Array(std::move(buf), c.shape(), mx::bfloat16);
        };

        auto kv_clean = synth_array({total_rows, D}, mx::bfloat16, 9510u, 1.2f);
        auto kv_bad = poison_lane1_bf16(kv_clean, static_cast<size_t>(B * D));
        std::vector<int32_t> info_vals, pos_vals;
        for (int p = 0; p < W; ++p) {
            for (int r = 0; r < B; ++r) {
                info_vals.push_back(p * B + r);
                info_vals.push_back(200 + p * 50 + r);
                pos_vals.push_back(200 + p * 50 + r);
            }
        }
        Array info_arr(info_vals.data(), {total_rows, 2}, mx::int32);
        Array pos_arr(pos_vals.data(), {total_rows}, mx::int32);

        auto kv_out_clean = dspark_kv_rope_act_quant_spans_gpu(kv_clean, inv_f, info_arr, rope_dim, gs);
        auto kv_out_bad = dspark_kv_rope_act_quant_spans_gpu(kv_bad, inv_f, info_arr, rope_dim, gs);

        auto q_clean = synth_array({total_rows, H, D}, mx::bfloat16, 9520u, 0.8f);
        auto q_bad = poison_lane1_bf16(q_clean, static_cast<size_t>(B * H * D));
        auto q_out_clean = dspark_q_o_rope_spans_gpu(q_clean, inv_f, pos_arr, rope_dim, false);
        auto q_out_bad = dspark_q_o_rope_spans_gpu(q_bad, inv_f, pos_arr, rope_dim, false);

        std::vector<Array> hists_clean, hists_bad;
        for (int p = 0; p < W; ++p) {
            auto h = synth_array({hist_len, D}, mx::bfloat16, 9530u + static_cast<uint32_t>(p), 0.7f);
            hists_clean.push_back(h);
            if (p == 1) {
                auto hb = poison_lane1_bf16(
                    mx::concatenate({h, h}, 0), static_cast<size_t>(hist_len * D));
                hists_bad.push_back(mx::slice(hb, {hist_len, 0}, {2 * hist_len, D}));
            } else {
                hists_bad.push_back(h);
            }
        }
        auto o_clean = dspark_block_attention_batch_gpu(
            mx::reshape(q_out_clean, {W, B, H, D}), hists_clean,
            mx::reshape(kv_out_clean, {W, B, D}), sink, D, false);
        auto o_bad = dspark_block_attention_batch_gpu(
            mx::reshape(q_out_bad, {W, B, H, D}), hists_bad,
            mx::reshape(kv_out_bad, {W, B, D}), sink, D, false);

        for (int p : {0, 2, 3}) {
            const int off = p * B;
            assert_exact_bf16(
                mx::slice(kv_out_bad, {off, 0}, {off + B, D}),
                mx::slice(kv_out_clean, {off, 0}, {off + B, D}),
                "poison_isolation_kv_lane" + std::to_string(p));
            assert_exact_bf16(
                mx::slice(q_out_bad, {off, 0, 0}, {off + B, H, D}),
                mx::slice(q_out_clean, {off, 0, 0}, {off + B, H, D}),
                "poison_isolation_q_lane" + std::to_string(p));
            assert_exact_bf16(
                mx::slice(o_bad, {p, 0, 0, 0}, {p + 1, B, H, D}),
                mx::slice(o_clean, {p, 0, 0, 0}, {p + 1, B, H, D}),
                "poison_isolation_attn_lane" + std::to_string(p));
        }
    }

    // 4) End-to-end steady-state W=4 propose_dspark_block_batch + inject_dspark_context_kv_cohort
    //    vs ENV=0 (0-ULP) + CPU fallback check.
    {
        Config cfg = make_dspark_mini_config({1, 2, 3});
        Model model = build_mini_dspark_model(cfg, 9601u);
        std::vector<Session> sessions;
        for (int i = 0; i < 4; ++i) {
            sessions.emplace_back(cfg);
            std::vector<int32_t> prompt(static_cast<size_t>(cfg.dspark_ring_size + 7 + i * 3));
            for (size_t j = 0; j < prompt.size(); ++j) {
                prompt[j] = static_cast<int32_t>((i * 41 + static_cast<int>(j) * 19 + 3) % cfg.vocab_size);
            }
            std::vector<Session*> sv{&sessions.back()};
            std::vector<Array> out;
            forward_prefill_cohort(model, sv, {{.tokens = prompt, .flush_cone = true, .emit_logits = true}},
                                   nullptr, vf::precision::exact, false, out);
        }
        std::vector<DsparkProposeLane> steady_lanes{
            {&sessions[0], 13u, 5},
            {&sessions[1], 29u, 5},
            {&sessions[2], 43u, 5},
            {&sessions[3], 59u, 5},
        };
        const uint64_t kv0 = dspark_kv_rope_quant_spans_calls;
        const uint64_t qo0 = dspark_q_o_rope_spans_calls;
        const uint64_t ba0 = dspark_batch_attn_calls;
        auto got = forward_dspark_propose_batch(model, steady_lanes, 0.15f, true, false, true);
        require(dspark_kv_rope_quant_spans_calls == kv0 + static_cast<uint64_t>(cfg.dspark_num_stages) &&
                dspark_q_o_rope_spans_calls == qo0 + static_cast<uint64_t>(2 * cfg.dspark_num_stages) &&
                dspark_batch_attn_calls == ba0 + static_cast<uint64_t>(cfg.dspark_num_stages),
                "steady-state W=4 propose must hit all 3 batched span/attn paths across all 3 stages");

        setenv("VESPERFORGE_DSV41_DSPARK_BATCH_ATTN", "0", 1);
        const uint64_t kv1 = dspark_kv_rope_quant_spans_calls;
        const uint64_t qo1 = dspark_q_o_rope_spans_calls;
        const uint64_t ba1 = dspark_batch_attn_calls;
        auto want = forward_dspark_propose_batch(model, steady_lanes, 0.15f, true, false, true);
        require(dspark_kv_rope_quant_spans_calls == kv1 &&
                dspark_q_o_rope_spans_calls == qo1 &&
                dspark_batch_attn_calls == ba1,
                "ENV=0 must bypass all 3 batched span/attn paths in propose_dspark_block_batch");
        unsetenv("VESPERFORGE_DSV41_DSPARK_BATCH_ATTN");

        for (size_t i = 0; i < steady_lanes.size(); ++i) {
            require(got[i].draft_tokens == want[i].draft_tokens,
                    "steady-state W=4 propose draft_tokens 0-ULP mismatch vs ENV=0");
            for (size_t j = 0; j < want[i].confidence_logits.size(); ++j) {
                require(std::bit_cast<uint32_t>(got[i].confidence_logits[j]) ==
                            std::bit_cast<uint32_t>(want[i].confidence_logits[j]),
                        "steady-state W=4 propose confidence_logits 0-ULP mismatch vs ENV=0");
            }
        }

        // CPU device fallback guard on dspark_block_attention_batch_gpu.
        {
            mx::set_default_device(mx::Device::cpu);
            require(!dspark_block_attention_batch_exact_ok(2, 8, 64, 4, 8, false),
                    "CPU device must reject GPU batched attention probe");
            auto q_cpu = synth_array({2, 4, 8, 64}, mx::bfloat16, 9701u, 0.5f);
            auto kv_cpu = synth_array({2, 4, 64}, mx::bfloat16, 9702u, 0.5f);
            auto sink_cpu = synth_array({8}, mx::float32, 9703u, 0.5f);
            std::vector<Array> hists_cpu{
                synth_array({8, 64}, mx::bfloat16, 9704u, 0.5f),
                synth_array({8, 64}, mx::bfloat16, 9705u, 0.5f),
            };
            const uint64_t ba_cpu = dspark_batch_attn_calls;
            auto got_cpu = dspark_block_attention_batch_gpu(q_cpu, hists_cpu, kv_cpu, sink_cpu, 64, false);
            require(dspark_batch_attn_calls == ba_cpu,
                    "CPU fallback must not increment dspark_batch_attn_calls");
            std::vector<Array> ref_cpu;
            for (int i = 0; i < 2; ++i) {
                auto qi = mx::squeeze(mx::slice(q_cpu, {i, 0, 0, 0}, {i + 1, 4, 8, 64}), 0);
                auto kvi = mx::squeeze(mx::slice(kv_cpu, {i, 0, 0}, {i + 1, 4, 64}), 0);
                ref_cpu.push_back(dspark_block_attention(qi, hists_cpu[static_cast<size_t>(i)], kvi, sink_cpu, 64, false));
            }
            assert_exact_bf16(got_cpu, mx::stack(std::move(ref_cpu), 0), "cpu_fallback_batch_attn");
            mx::set_default_device(mx::Device::gpu);
        }
    }
}

void test_dspark_fold_tap_and_cohort_preslice_checks() {
    std::printf("[23/23] Single-pass fold_tap_mean_bf16 and cohort tap ring-window pre-slicing...\n");

    auto make_bf16_off4 = [](const mx::Shape& shape, uint32_t seed, float scale) {
        size_t n = 1;
        for (auto d : shape) n *= static_cast<size_t>(d);
        auto flat = synth_array({static_cast<int>(n + 2)}, mx::bfloat16, seed, scale);
        mx::eval(flat);
        auto sliced = mx::reshape(mx::slice(flat, {2}, {static_cast<int>(n + 2)}), shape);
        mx::eval(sliced);
        require(sliced.offset() == 4u, "expected 4-byte offset on 1D BF16 slice");
        const auto addr = reinterpret_cast<uintptr_t>(sliced.data<mx::bfloat16_t>());
        require((addr % 16u) == 4u, "expected byte_addr % 16 == 4 on 1D BF16 slice");
        return sliced;
    };

    struct EnvGuard {
        const char* name;
        ~EnvGuard() noexcept { unsetenv(name); }
    };
    struct DeviceRestoreGuard {
        mx::Device prev;
        ~DeviceRestoreGuard() noexcept { mx::set_default_device(prev); }
    };

    // 1) 4-byte 1D flat slice (offset()==4u && byte_addr%16==4) on fold_tap_mean_bf16
    //    for both vec4 (dim%4==0) and scalar fallback (dim%4!=0), plus ENV=0 parity.
    for (int dim : {64, 66}) {
        auto h_off4 = make_bf16_off4({5, 4, dim}, 9801u + static_cast<uint32_t>(dim), 1.4f);
        const uint64_t before = dspark_fold_tap_fused_calls;
        auto got = fold_tap_mean_bf16(h_off4);
        require(dspark_fold_tap_fused_calls == before + 1u,
                "fold_tap_mean_bf16 must hit fused kernel on offset()==4u input");

        {
            EnvGuard g{"VESPERFORGE_DSV41_FOLD_TAP_FUSED"};
            setenv("VESPERFORGE_DSV41_FOLD_TAP_FUSED", "0", 1);
            const uint64_t off_before = dspark_fold_tap_fused_calls;
            auto ref = fold_tap_mean_bf16(h_off4);
            require(dspark_fold_tap_fused_calls == off_before,
                    "VESPERFORGE_DSV41_FOLD_TAP_FUSED=0 must bypass fused kernel");
            assert_exact_bf16(got, ref, "fold_tap_off4_dim_" + std::to_string(dim));
        }
    }

    // 2) Grid boundaries (rows in {0, 1, 17, 512, 4096}) + non-contiguous view fallback.
    for (int rows : {0, 1, 17, 512}) {
        auto h = rows == 0
            ? mx::zeros({0, 4, 64}, mx::bfloat16)
            : synth_array({rows, 4, 64}, mx::bfloat16, 9820u + static_cast<uint32_t>(rows), 1.2f);
        const uint64_t before = dspark_fold_tap_fused_calls;
        auto got = fold_tap_mean_bf16(h);
        if (rows == 0) {
            require(dspark_fold_tap_fused_calls == before, "rows==0 must not launch fused tap fold");
            require(got.shape() == mx::Shape{0, 64} && got.dtype() == mx::bfloat16,
                    "rows==0 tap fold shape/dtype mismatch");
        } else {
            require(dspark_fold_tap_fused_calls == before + 1u,
                    "rows>0 tap fold must hit fused kernel");
            EnvGuard g{"VESPERFORGE_DSV41_FOLD_TAP_FUSED"};
            setenv("VESPERFORGE_DSV41_FOLD_TAP_FUSED", "0", 1);
            auto ref = fold_tap_mean_bf16(h);
            assert_exact_bf16(got, ref, "fold_tap_rows_" + std::to_string(rows));
        }
    }
    {
        auto raw = synth_array({4, 3, 64}, mx::bfloat16, 9840u, 1.1f);
        auto non_contig = mx::transpose(raw, {1, 0, 2});
        const uint64_t before = dspark_fold_tap_fused_calls;
        auto got = fold_tap_mean_bf16(non_contig);
        require(dspark_fold_tap_fused_calls == before,
                "non-contiguous input must fall back to stock fold_tap_mean_bf16");
        EnvGuard g{"VESPERFORGE_DSV41_FOLD_TAP_FUSED"};
        setenv("VESPERFORGE_DSV41_FOLD_TAP_FUSED", "0", 1);
        assert_exact_bf16(got, fold_tap_mean_bf16(non_contig), "fold_tap_non_contig");
    }

    // 3) Row isolation with qNaN / +Inf / -Inf / -0.0f / subnormal in row 1 of fold_tap_mean_bf16.
    {
        auto clean = synth_array({4, 4, 64}, mx::bfloat16, 9850u, 1.0f);
        auto poisoned_src = mx::contiguous(clean);
        mx::eval(poisoned_src);
        std::vector<uint16_t> bits(poisoned_src.size());
        std::memcpy(bits.data(), poisoned_src.data<mx::bfloat16_t>(), bits.size() * sizeof(uint16_t));
        const uint16_t specials[5] = {0x7fc0u, 0x7f80u, 0xff80u, 0x8000u, 0x0001u};
        const size_t row_elems = 4u * 64u;
        for (size_t i = 0; i < row_elems; ++i) {
            bits[row_elems + i] = specials[i % 5u];
        }
        auto buf = mx::allocator::malloc(bits.size() * sizeof(uint16_t));
        std::memcpy(buf.buffer().raw_ptr(), bits.data(), bits.size() * sizeof(uint16_t));
        Array poisoned(std::move(buf), {4, 4, 64}, mx::bfloat16);

        auto out_clean = fold_tap_mean_bf16(clean);
        auto out_bad = fold_tap_mean_bf16(poisoned);
        for (int r : {0, 2, 3}) {
            assert_exact_bf16(mx::slice(out_bad, {r, 0}, {r + 1, 64}),
                              mx::slice(out_clean, {r, 0}, {r + 1, 64}),
                              "fold_tap_row_isolation_" + std::to_string(r));
        }
        EnvGuard g{"VESPERFORGE_DSV41_FOLD_TAP_FUSED"};
        setenv("VESPERFORGE_DSV41_FOLD_TAP_FUSED", "0", 1);
        assert_exact_bf16(out_bad, fold_tap_mean_bf16(poisoned), "fold_tap_poison_vs_stock");
    }

    // 4) Peak memory assertion on [4096, 4, 5120] BF16: peak_on + 250 MiB <= peak_off.
    {
        auto h = synth_array({4096, 4, 5120}, mx::bfloat16, 9860u, 0.8f);
        mx::eval(h);
        mx::synchronize();
        auto measure = [&](bool on, size_t& peak_out) {
            EnvGuard g{"VESPERFORGE_DSV41_FOLD_TAP_FUSED"};
            setenv("VESPERFORGE_DSV41_FOLD_TAP_FUSED", on ? "1" : "0", 1);
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            auto y = fold_tap_mean_bf16(h);
            mx::eval(y);
            mx::synchronize();
            peak_out = mx::get_peak_memory();
            return y;
        };
        size_t tmp = 0, peak_off = 0, peak_on = 0;
        (void)measure(false, tmp);
        (void)measure(true, tmp);
        auto y_off = measure(false, peak_off);
        auto y_on = measure(true, peak_on);
        assert_exact_bf16(y_on, y_off, "fold_tap_4096x5120_exact");
        constexpr size_t kMinSavings = 250u * 1024u * 1024u;
        require(peak_on + kMinSavings <= peak_off,
                "fold_tap_mean_bf16 [4096,4,5120] must save at least 250 MiB peak memory");
    }

    // 5) inject_dspark_context_kv_cohort ring-window pre-slicing:
    //    Trellis (oQ?h) + Affine (oQ?e) + BF16, offset()==4u taps, heterogeneous ring lengths,
    //    prefix qNaN/Inf isolation, ENV=0 bypass, and CPU fallback (+0 counters).
    auto add_trellis_proj = [](Weights& weights, const std::string& key, int out_dim, int in_dim,
                               TrellisCode code, uint32_t seed, int rot = 128, const Array* shared_sign = nullptr) {
        const int twidth = static_cast<int>(code);
        auto words = mx::random::randint(0, 1 << 30, {out_dim, (in_dim * twidth) / 256},
                                         mx::uint32, mx::random::key(seed));
        auto rscale = mx::random::uniform(0.01f, 0.03f, {out_dim}, mx::float32, mx::random::key(seed + 1));
        auto isign = shared_sign ? *shared_sign
            : mx::random::randint(0, 1 << 30, {in_dim / rot, rot / 32},
                                  mx::uint32, mx::random::key(seed + 2));
        auto osign = mx::random::randint(0, 1 << 30, {out_dim / 128, 4}, mx::uint32, mx::random::key(seed + 3));
        mx::eval({words, rscale, isign, osign});
        weights.tensors.insert_or_assign(key + ".tq_words", std::move(words));
        weights.tensors.insert_or_assign(key + ".tq_rscale", std::move(rscale));
        weights.tensors.insert_or_assign(key + ".tq_isign", std::move(isign));
        weights.tensors.insert_or_assign(key + ".tq_osign", std::move(osign));
        const std::array<const char*, 1> keys{key.c_str()};
        const std::array<uint32_t, 1> widths{static_cast<uint32_t>(twidth)};
        weights.register_trellis_codes(keys, widths);
    };
    auto add_affine_proj = [](Weights& weights, const std::string& key, int out_dim, int in_dim,
                              int bits, int group_size, uint32_t seed) {
        const int pack = 32 / bits;
        auto w = mx::random::randint(0, 1 << 30, {out_dim, in_dim / pack}, mx::uint32, mx::random::key(seed));
        auto s = mx::astype(mx::random::uniform(0.005f, 0.02f, {out_dim, in_dim / group_size},
                                                mx::float32, mx::random::key(seed + 1)), mx::bfloat16);
        auto b = mx::astype(mx::random::uniform(-0.02f, 0.02f, {out_dim, in_dim / group_size},
                                                mx::float32, mx::random::key(seed + 2)), mx::bfloat16);
        mx::eval({w, s, b});
        weights.tensors.insert_or_assign(key + ".weight", std::move(w));
        weights.tensors.insert_or_assign(key + ".scales", std::move(s));
        weights.tensors.insert_or_assign(key + ".biases", std::move(b));
        weights.overrides.insert_or_assign(key, Quant{group_size, bits});
    };

    Config cfg = Config::mini_4();
    cfg.hidden_size = 256;
    cfg.num_heads = 8;
    cfg.head_dim = 128;
    cfg.rope_head_dim = 64;
    cfg.swa_main_group_size = 32;
    cfg.dspark_num_stages = 3;
    cfg.dspark_block_size = 5;
    cfg.dspark_target_layer_ids = {1, 2, 3};
    cfg.dspark_ring_size = 64;
    cfg.dspark_noise_token_id = 0;
    cfg.dspark_markov_rank = 16;
    cfg.dspark_n_routed_experts = 6;
    cfg.dspark_num_experts_per_tok = 2;

    const std::string pfx = "language_model";
    const int tap_in = static_cast<int>(cfg.dspark_target_layer_ids.size()) * cfg.hidden_size;

    const auto shared_kv_sign = mx::random::randint(
        0, 1 << 30, {cfg.hidden_size / 128, 4}, mx::uint32, mx::random::key(9934u));
    auto build_dspark_only_weights = [&](int mode, uint32_t seed) {
        Weights w;
        const std::string p0 = pfx + ".mtp.0";
        if (mode == 0) {
            add_trellis_proj(w, p0 + ".main_proj", cfg.hidden_size, tap_in, TrellisCode::T3, seed + 1u);
        } else if (mode == 1) {
            add_affine_proj(w, p0 + ".main_proj", cfg.hidden_size, tap_in, 4, 64, seed + 1u);
        } else {
            insert_tensor(w, p0 + ".main_proj.weight",
                          synth_array({cfg.hidden_size, tap_in}, mx::bfloat16, seed + 1u, 0.08f));
        }
        insert_tensor(w, p0 + ".main_norm.weight", mx::ones({cfg.hidden_size}, mx::bfloat16));
        for (int s = 0; s < cfg.dspark_num_stages; ++s) {
            const std::string ap = pfx + ".mtp." + std::to_string(s) + ".attn";
            if (mode == 0) {
                add_trellis_proj(w, ap + ".wkv", cfg.head_dim, cfg.hidden_size, TrellisCode::T3,
                                 seed + 20u + static_cast<uint32_t>(s) * 10u, 128, &shared_kv_sign);
            } else if (mode == 1) {
                add_affine_proj(w, ap + ".wkv", cfg.head_dim, cfg.hidden_size, 4, 64,
                                seed + 20u + static_cast<uint32_t>(s) * 10u);
            } else {
                insert_tensor(w, ap + ".wkv.weight",
                              synth_array({cfg.head_dim, cfg.hidden_size}, mx::bfloat16,
                                          seed + 20u + static_cast<uint32_t>(s) * 10u, 0.08f));
            }
            insert_tensor(w, ap + ".kv_norm.weight", mx::ones({cfg.head_dim}, mx::float32));
        }
        if (mode == 0) {
            w.finalize_trellis();
        }
        return w;
    };

    {
        constexpr char stack_env[] = "VESPERFORGE_TRELLIS_SIBLING_STACK";
        EnvGuard stack_guard{stack_env};
        EnvGuard norm_guard{"VESPERFORGE_DSV41_FUSED_Q_NORM_ROT512"};
        unsetenv("VESPERFORGE_DSV41_FUSED_Q_NORM_ROT512");
        const auto grouped = [] { return trellis::nax_sibling_group_calls; };
        const auto shared = [] { return trellis::nax_shared_rotate_calls; };
        const auto fused = [] { return trellis::rms_norm_rot512_hits.load(); };
        const auto counters = [&] { return std::array{grouped(), shared(), fused()}; };
        const auto exercise = [&](Weights& weights, int mode) {
            for (const int rows : {4, 20, 32}) {
                const auto x = make_bf16_off4({rows, cfg.hidden_size}, 9910u, 0.3f);
                const auto ap = pfx + ".mtp.0.attn";
                const auto eval_draft = [&](const Array& input) {
                    auto [q, kv] = dspark_attention_project(weights, input, ap, cfg.norm_eps, true);
                    mx::eval({q, kv});
                    return std::array{std::move(q), std::move(kv)};
                };
                setenv(stack_env, "0", 1);
                const auto before = counters();
                const auto draft_ref = eval_draft(x);
                require(dspark_context_kv_siblings(weights, pfx, cfg, x).empty(),
                        "disabled DSpark sibling KV must fall back");
                require(counters() == before, "disabled DSpark projections must leave counters unchanged");
                unsetenv(stack_env);
                const auto draft = eval_draft(x);
                const bool use_nax = mode == 0 && mx::metal::is_nax_available();
                const bool wide = rows > trellis::nax_tile_rows;
                require(grouped() == before[0] + (use_nax && rows == 20 ? 1u : 0u) &&
                        shared() == before[1] + (use_nax && wide ? 1u : 0u) &&
                        fused() == before[2] + (use_nax && wide ? 1u : 0u),
                        "DSpark draft projection counters");
                for (size_t i = 0; i < draft.size(); ++i) {
                    assert_exact_bf16(draft[i], draft_ref[i], "DSpark draft stack offset 4");
                }

                const auto kv_before = counters();
                auto kv = dspark_context_kv_siblings(weights, pfx, cfg, x);
                if (mode != 0) {
                    require(kv.empty() && counters() == kv_before,
                            "affine and BF16 DSpark KV must retain separate projections");
                    continue;
                }
                require(kv.size() == 3, "DSpark must emit KV for all three stages in order");
                require(grouped() == kv_before[0] + (use_nax && rows < 32 ? 1u : 0u) &&
                        shared() == kv_before[1] + (use_nax && wide ? 1u : 0u),
                        "DSpark context projection counters at rows=" + std::to_string(rows));
                for (int s = 0; s < cfg.dspark_num_stages; ++s) {
                    auto ref = decode_linear(
                        weights, x, pfx + ".mtp." + std::to_string(s) + ".attn.wkv", true);
                    assert_exact_bf16(kv[static_cast<size_t>(s)], ref, "DSpark context stack offset 4");
                }
                if (rows != 20) continue;
                for (const float poison : {std::numeric_limits<float>::quiet_NaN(),
                                           std::numeric_limits<float>::infinity()}) {
                    const auto tail = mx::slice(x, {1, 0}, {rows, cfg.hidden_size});
                    const auto bad = mx::concatenate({
                        mx::full({1, cfg.hidden_size}, poison, mx::bfloat16), tail}, 0);
                    const auto bad_draft = eval_draft(bad);
                    const auto bad_kv = dspark_context_kv_siblings(weights, pfx, cfg, bad);
                    const auto check_tail = [&](const Array& actual, const Array& expected) {
                        const mx::Shape start{1, 0}, end{rows, actual.shape(1)};
                        assert_exact_bf16(mx::slice(actual, start, end), mx::slice(expected, start, end),
                                          "nonfinite DSpark row must not contaminate neighbors");
                    };
                    for (size_t i = 0; i < draft.size(); ++i) check_tail(bad_draft[i], draft[i]);
                    for (size_t i = 0; i < kv.size(); ++i) check_tail(bad_kv[i], kv[i]);
                }
            }
        };
        for (const int mode : {0, 1, 2}) {
            const auto ap = pfx + ".mtp.0.attn";
            constexpr int q_rank = 1536;
            Weights weights;
            for (int s = 0; s < cfg.dspark_num_stages; ++s) {
                const auto key = pfx + ".mtp." + std::to_string(s) + ".attn.wkv";
                if (mode == 0) {
                    add_trellis_proj(weights, key, cfg.head_dim, cfg.hidden_size,
                                     TrellisCode::T3, 9901u + s * 3u, 128, &shared_kv_sign);
                } else if (mode == 1) {
                    add_affine_proj(weights, key, cfg.head_dim, cfg.hidden_size, 4, 64, 9912u);
                } else {
                    insert_tensor(weights, key + ".weight",
                                  synth_array({cfg.head_dim, cfg.hidden_size}, mx::bfloat16, 9912u, 0.08f));
                }
            }
            if (mode == 0) {
                add_trellis_proj(weights, ap + ".wq_a", q_rank, cfg.hidden_size, TrellisCode::T3,
                                 9940u, 128, &shared_kv_sign);
                add_trellis_proj(weights, ap + ".wq_b", 256, q_rank, TrellisCode::T3, 9950u, 512);
                weights.finalize_trellis();
            } else if (mode == 1) {
                add_affine_proj(weights, ap + ".wq_a", q_rank, cfg.hidden_size, 4, 64, 9940u);
                add_affine_proj(weights, ap + ".wq_b", 256, q_rank, 4, 64, 9950u);
            } else {
                insert_tensor(weights, ap + ".wq_a.weight",
                              synth_array({q_rank, cfg.hidden_size}, mx::bfloat16, 9940u, 0.08f));
                insert_tensor(weights, ap + ".wq_b.weight",
                              synth_array({256, q_rank}, mx::bfloat16, 9950u, 0.08f));
            }
            auto norm = mx::ones({q_rank}, mx::bfloat16);
            mx::eval(norm);
            insert_tensor(weights, ap + ".q_norm.weight", std::move(norm));
            exercise(weights, mode);
        }
    }

    if (mx::metal::is_nax_available()) {
        Config wide = Config::production_40();
        wide.window_size = 56;
        wide.dspark_ring_size = 64;
        wide.dspark_num_stages = 3;
        wide.dspark_target_layer_ids = {1, 2, 3};
        Weights weights;
        const auto p0 = pfx + ".mtp.0";
        add_trellis_proj(weights, p0 + ".main_proj", wide.hidden_size, 3 * wide.hidden_size,
                         TrellisCode::T3, 912u, 1024);
        insert_tensor(weights, p0 + ".main_norm.weight", mx::ones({wide.hidden_size}, mx::bfloat16));
        const auto signs = mx::random::randint(0, 1 << 30, {5, 32}, mx::uint32, mx::random::key(914u));
        for (int stage = 0; stage < wide.dspark_num_stages; ++stage) {
            const auto ap = pfx + ".mtp." + std::to_string(stage) + ".attn";
            add_trellis_proj(weights, ap + ".wkv", wide.head_dim, wide.hidden_size, TrellisCode::T3,
                             920u + 10u * stage, 1024, &signs);
            insert_tensor(weights, ap + ".kv_norm.weight", mx::ones({wide.head_dim}, mx::float32));
        }
        weights.finalize_trellis();
        constexpr char preslice_env[] = "VESPERFORGE_DSV41_COHORT_TAP_PRESLICE";
        EnvGuard guard{preslice_env};
        for (const int rows : {1024, 2048}) {
            std::vector<Array> taps, poisoned;
            for (int tap = 0; tap < 3; ++tap) {
                taps.push_back(make_bf16_off4({rows, wide.hidden_size}, 930u + tap, 0.3f));
                auto tail = mx::slice(taps.back(), {rows - 64, 0}, {rows, wide.hidden_size});
                const float special = tap == 0 ? std::numeric_limits<float>::quiet_NaN()
                    : tap == 1 ? std::numeric_limits<float>::infinity()
                               : -std::numeric_limits<float>::infinity();
                poisoned.push_back(mx::concatenate({
                    mx::full({rows - 64, wide.hidden_size}, special, mx::bfloat16), tail}, 0));
            }
            Session full(wide), sliced(wide), poison(wide), empty(wide);
            const auto inject = [&](Session& session, const std::vector<Array>& input) {
                std::vector<Session*> lanes{&session, &empty};
                inject_dspark_context_kv_cohort(weights, pfx, wide, lanes, input, {0, 0}, {rows, 0}, true);
            };
            const uint64_t probes = dspark_cohort_tap_preslice_probes;
            const uint64_t calls = dspark_cohort_tap_preslice_calls;
            setenv(preslice_env, "0", 1);
            inject(full, taps);
            unsetenv(preslice_env);
            inject(sliced, taps);
            inject(poison, poisoned);
            require(dspark_cohort_tap_preslice_calls == calls + 2 &&
                    dspark_cohort_tap_preslice_probes == probes,
                    "aligned wide Trellis must preslice without running an exactness probe");
            for (int stage = 0; stage < wide.dspark_num_stages; ++stage) {
                const auto ref = full.dspark_rings[stage].ring_array();
                assert_exact_bf16(sliced.dspark_rings[stage].ring_array(), ref, "wide Trellis preslice");
                assert_exact_bf16(poison.dspark_rings[stage].ring_array(), ref, "wide Trellis prefix isolation");
            }
        }
    }

    // Race fresh workers on both types of cache miss.
    {
        const auto weights = build_dspark_only_weights(1, 11234u);
        std::barrier start(4);
        std::array<uint64_t, 4> attention_probes{}, preslice_probes{};
        std::array<bool, 4> attention_result{}, preslice_result{};
        {
            std::vector<std::jthread> workers;
            for (size_t worker = 0; worker < attention_probes.size(); ++worker) {
                workers.emplace_back([&, worker] {
                    start.arrive_and_wait();
                    attention_result[worker] = dspark_block_attention_batch_exact_ok(3, 7, 64, 3, 21, true);
                    preslice_result[worker] = dspark_cohort_tap_preslice_exact_ok(
                        weights, pfx, cfg, 128, 64, tap_in, false, true);
                    attention_probes[worker] = dspark_batch_attn_probes;
                    preslice_probes[worker] = dspark_cohort_tap_preslice_probes;
                });
            }
        }
        require(std::count(attention_probes.begin(), attention_probes.end(), 1u) == 1 &&
                std::count(preslice_probes.begin(), preslice_probes.end(), 1u) == 1,
                "each shared probe cache must run one probe across simultaneous misses");
        for (size_t worker = 1; worker < attention_result.size(); ++worker) {
            require(attention_result[worker] == attention_result[0] &&
                    preslice_result[worker] == preslice_result[0], "workers must share the cached probe result");
        }
    }

    // Exercise both context injection callers with the same shared-sign Trellis weights.
    {
        constexpr char stack_env[] = "VESPERFORGE_TRELLIS_SIBLING_STACK";
        EnvGuard stack_guard{stack_env};
        constexpr int rows = 4;
        Weights w = build_dspark_only_weights(0, 9960u);
        std::vector<Array> taps;
        for (size_t t = 0; t < cfg.dspark_target_layer_ids.size(); ++t) {
            taps.push_back(make_bf16_off4({rows, cfg.hidden_size}, 9965u + t, 0.3f));
        }
        for (const bool cohort : {false, true}) {
            std::array<Session, 2> a{Session(cfg), Session(cfg)}, b{Session(cfg), Session(cfg)};
            const auto inject = [&](std::array<Session, 2>& sessions) {
                if (cohort) {
                    std::vector<Session*> lanes{&sessions[0], &sessions[1]};
                    inject_dspark_context_kv_cohort(w, pfx, cfg, lanes, taps, {12, 19}, {2, 2}, true);
                } else {
                    inject_dspark_context_kv(w, pfx, cfg, sessions[0], taps, 12, true);
                }
            };
            const auto before = trellis::nax_sibling_group_calls;
            setenv(stack_env, "0", 1);
            inject(a);
            require(trellis::nax_sibling_group_calls == before, "disabled context KV stack");
            unsetenv(stack_env);
            inject(b);
            require(trellis::nax_sibling_group_calls == before + (mx::metal::is_nax_available() ? 1u : 0u),
                    "context injection must stack three sibling projections");
            for (int lane = 0; lane < (cohort ? 2 : 1); ++lane) {
                for (int stage = 0; stage < cfg.dspark_num_stages; ++stage) {
                    assert_exact_bf16(a[lane].dspark_rings[stage].ring_array(),
                                      b[lane].dspark_rings[stage].ring_array(), "DSpark KV ring stack");
                }
            }
        }
    }

    const std::vector<std::vector<int>> len_cases{
        {16, 128, 65, 256},
        {128, 128, 128, 128},
    };
    const std::vector<int> starts{0, 12, 50, 60};

    for (int mode = 0; mode < 3; ++mode) {
        Weights w = build_dspark_only_weights(mode, 9900u + static_cast<uint32_t>(mode) * 100u);
        for (const auto& lens : len_cases) {
            int total_rows = 0;
            for (int l : lens) total_rows += l;
            std::vector<Array> taps_off4;
            for (int t = 0; t < 3; ++t) {
                taps_off4.push_back(make_bf16_off4(
                    {total_rows, cfg.hidden_size},
                    9950u + static_cast<uint32_t>(mode * 10 + t), 0.3f));
            }
            for (bool exact_lanes : {false, true}) {
                std::vector<Session> sa, sb;
                std::vector<Session*> pa, pb;
                for (int i = 0; i < 4; ++i) {
                    sa.emplace_back(cfg);
                    sb.emplace_back(cfg);
                }
                for (int i = 0; i < 4; ++i) {
                    pa.push_back(&sa[static_cast<size_t>(i)]);
                    pb.push_back(&sb[static_cast<size_t>(i)]);
                }
                const uint64_t pre_before = dspark_cohort_tap_preslice_calls;
                inject_dspark_context_kv_cohort(w, pfx, cfg, pa, taps_off4, starts, lens, exact_lanes);
                if (exact_lanes && mode != 0) {
                    require(dspark_cohort_tap_preslice_calls == pre_before + 1u,
                            "exact_lanes non-trellis cohort inject must hit preslice path");
                }
                {
                    EnvGuard g{"VESPERFORGE_DSV41_COHORT_TAP_PRESLICE"};
                    setenv("VESPERFORGE_DSV41_COHORT_TAP_PRESLICE", "0", 1);
                    const uint64_t off_before = dspark_cohort_tap_preslice_calls;
                    inject_dspark_context_kv_cohort(w, pfx, cfg, pb, taps_off4, starts, lens, exact_lanes);
                    require(dspark_cohort_tap_preslice_calls == off_before,
                            "VESPERFORGE_DSV41_COHORT_TAP_PRESLICE=0 must bypass preslice path");
                }
                for (int i = 0; i < 4; ++i) {
                    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
                        assert_exact_bf16(
                            sa[static_cast<size_t>(i)].dspark_rings[static_cast<size_t>(s)].ring_array(),
                            sb[static_cast<size_t>(i)].dspark_rings[static_cast<size_t>(s)].ring_array(),
                            "preslice_mode" + std::to_string(mode) + "_ex" +
                                std::to_string(exact_lanes ? 1 : 0) + "_l" + std::to_string(i) +
                                "_s" + std::to_string(s));
                    }
                }
            }
        }
    }

    // 6) Dropped-prefix qNaN / ±Inf + kept -0.0f / subnormal isolation across lanes.
    {
        Weights w = build_dspark_only_weights(1, 10200u);  // Affine oQ4e
        const std::vector<int> lens{16, 128, 65, 192};
        int total_rows = 0;
        for (int l : lens) total_rows += l;
        std::vector<Array> clean_taps, poison_taps;
        const uint16_t prefix_specials[3] = {0x7fc0u, 0x7f80u, 0xff80u};
        const uint16_t kept_specials[2] = {0x8000u, 0x0001u};
        const int lane1_off = lens[0];
        const int lane1_drop = lens[1] - cfg.dspark_ring_size;
        for (int t = 0; t < 3; ++t) {
            auto ct = synth_array({total_rows, cfg.hidden_size}, mx::bfloat16,
                                  10250u + static_cast<uint32_t>(t), 0.3f);
            mx::eval(ct);
            std::vector<uint16_t> bits(ct.size());
            std::memcpy(bits.data(), ct.data<mx::bfloat16_t>(), bits.size() * sizeof(uint16_t));
            // Inject qNaN/±Inf into Lane 1's dropped prefix [lane1_off, lane1_off + lane1_drop).
            for (int r = 0; r < lane1_drop; ++r) {
                const size_t row_base = static_cast<size_t>(lane1_off + r) * static_cast<size_t>(cfg.hidden_size);
                for (int c = 0; c < cfg.hidden_size; ++c) {
                    bits[row_base + static_cast<size_t>(c)] = prefix_specials[(r + c) % 3];
                }
            }
            // Inject -0.0f / subnormal into first 2 kept rows of Lane 1 in both clean and poison taps.
            std::vector<uint16_t> clean_bits(ct.size());
            std::memcpy(clean_bits.data(), ct.data<mx::bfloat16_t>(), clean_bits.size() * sizeof(uint16_t));
            for (int r = 0; r < 2; ++r) {
                const size_t row_base =
                    static_cast<size_t>(lane1_off + lane1_drop + r) * static_cast<size_t>(cfg.hidden_size);
                for (int c = 0; c < cfg.hidden_size; ++c) {
                    const uint16_t v = kept_specials[(r + c) % 2];
                    bits[row_base + static_cast<size_t>(c)] = v;
                    clean_bits[row_base + static_cast<size_t>(c)] = v;
                }
            }
            auto cbuf = mx::allocator::malloc(clean_bits.size() * sizeof(uint16_t));
            std::memcpy(cbuf.buffer().raw_ptr(), clean_bits.data(), clean_bits.size() * sizeof(uint16_t));
            clean_taps.emplace_back(std::move(cbuf), mx::Shape{total_rows, cfg.hidden_size}, mx::bfloat16);
            auto pbuf = mx::allocator::malloc(bits.size() * sizeof(uint16_t));
            std::memcpy(pbuf.buffer().raw_ptr(), bits.data(), bits.size() * sizeof(uint16_t));
            poison_taps.emplace_back(std::move(pbuf), mx::Shape{total_rows, cfg.hidden_size}, mx::bfloat16);
        }

        std::vector<Session> s_clean, s_poison;
        std::vector<Session*> p_clean, p_poison;
        for (int i = 0; i < 4; ++i) {
            s_clean.emplace_back(cfg);
            s_poison.emplace_back(cfg);
        }
        for (int i = 0; i < 4; ++i) {
            p_clean.push_back(&s_clean[static_cast<size_t>(i)]);
            p_poison.push_back(&s_poison[static_cast<size_t>(i)]);
        }
        inject_dspark_context_kv_cohort(w, pfx, cfg, p_clean, clean_taps, starts, lens, true);
        inject_dspark_context_kv_cohort(w, pfx, cfg, p_poison, poison_taps, starts, lens, true);
        for (int i = 0; i < 4; ++i) {
            for (int s = 0; s < cfg.dspark_num_stages; ++s) {
                assert_exact_bf16(
                    s_poison[static_cast<size_t>(i)].dspark_rings[static_cast<size_t>(s)].ring_array(),
                    s_clean[static_cast<size_t>(i)].dspark_rings[static_cast<size_t>(s)].ring_array(),
                    "prefix_poison_isolation_lane" + std::to_string(i) + "_s" + std::to_string(s));
            }
        }
    }

    // 7) CPU device fallback: both fold_tap_mean_bf16 and inject_dspark_context_kv_cohort must
    //    leave fused/preslice dispatch counters untouched (+0) and match at 0-ULP.
    {
        Weights w_bf16 = build_dspark_only_weights(2, 10300u);
        mx::eval(w_bf16.get(pfx + ".mtp.0.main_proj.weight"));
        const DeviceRestoreGuard restore{mx::default_device()};
        mx::set_default_device(mx::Device::cpu);

        auto h_cpu = synth_array({6, 4, 64}, mx::bfloat16, 10310u, 1.1f);
        const uint64_t ft_before = dspark_fold_tap_fused_calls;
        auto y_cpu = fold_tap_mean_bf16(h_cpu);
        require(dspark_fold_tap_fused_calls == ft_before,
                "CPU fallback must not increment dspark_fold_tap_fused_calls");
        {
            EnvGuard g{"VESPERFORGE_DSV41_FOLD_TAP_FUSED"};
            setenv("VESPERFORGE_DSV41_FOLD_TAP_FUSED", "0", 1);
            assert_exact_bf16(y_cpu, fold_tap_mean_bf16(h_cpu), "cpu_fold_tap_exact");
        }

        const std::vector<int> lens{12, 80};
        const std::vector<int> st2{0, 10};
        std::vector<Array> taps_cpu{
            synth_array({92, cfg.hidden_size}, mx::bfloat16, 10320u, 0.25f),
            synth_array({92, cfg.hidden_size}, mx::bfloat16, 10321u, 0.25f),
            synth_array({92, cfg.hidden_size}, mx::bfloat16, 10322u, 0.25f),
        };
        std::vector<Session> sa, sb;
        sa.emplace_back(cfg);
        sa.emplace_back(cfg);
        sb.emplace_back(cfg);
        sb.emplace_back(cfg);
        std::vector<Session*> pa{&sa[0], &sa[1]}, pb{&sb[0], &sb[1]};
        const uint64_t ps_before = dspark_cohort_tap_preslice_calls;
        inject_dspark_context_kv_cohort(w_bf16, pfx, cfg, pa, taps_cpu, st2, lens, true);
        require(dspark_cohort_tap_preslice_calls == ps_before,
                "CPU fallback must not increment dspark_cohort_tap_preslice_calls");
        {
            EnvGuard g{"VESPERFORGE_DSV41_COHORT_TAP_PRESLICE"};
            setenv("VESPERFORGE_DSV41_COHORT_TAP_PRESLICE", "0", 1);
            inject_dspark_context_kv_cohort(w_bf16, pfx, cfg, pb, taps_cpu, st2, lens, true);
        }
        for (int i = 0; i < 2; ++i) {
            for (int s = 0; s < cfg.dspark_num_stages; ++s) {
                assert_exact_bf16(
                    sa[static_cast<size_t>(i)].dspark_rings[static_cast<size_t>(s)].ring_array(),
                    sb[static_cast<size_t>(i)].dspark_rings[static_cast<size_t>(s)].ring_array(),
                    "cpu_preslice_lane" + std::to_string(i) + "_s" + std::to_string(s));
            }
        }
    }

    // 8) Probe counter restoration (Trellis + Affine) and nax_verify_qmv decode-phase guard.
    {
        Weights w_tr = build_dspark_only_weights(0, 10400u);
        const uint64_t tr_prefill0 = trellis::nax_prefill_calls;
        const uint64_t tr_rows0 = trellis::nax_rows_calls;
        const auto rq0 = row_exact_qmv::calls;
        const uint64_t dm40 = dense_stock_m4_projection_calls;
        (void)dspark_cohort_tap_preslice_exact_ok(w_tr, pfx, cfg, 256, 128, tap_in, false, true);
        require(trellis::nax_prefill_calls == tr_prefill0 &&
                trellis::nax_rows_calls == tr_rows0 &&
                row_exact_qmv::calls == rq0 &&
                dense_stock_m4_projection_calls == dm40,
                "preslice probe must restore all Trellis and QMV dispatch counters");

        Weights w_aff = build_dspark_only_weights(1, 10500u);
        const precision::Scope decode_nax(
            precision::Context{.plan = precision::c_verify_nax_qmv, .phase = precision::Phase::decode});
        const auto rq1 = row_exact_qmv::calls;
        const uint64_t dm41 = dense_stock_m4_projection_calls;
        const uint64_t aff1 = affine_gemv::calls;
        // Crossing kept_rows <= 8 && total_rows > 8 under decode nax_verify_qmv must not skip the probe
        // and must leave all dispatch counters restored.
        (void)dspark_cohort_tap_preslice_exact_ok(w_aff, pfx, cfg, 16, 4, tap_in, true, false);
        require(row_exact_qmv::calls == rq1 &&
                dense_stock_m4_projection_calls == dm41 &&
                affine_gemv::calls == aff1,
                "decode nax_verify_qmv preslice probe must restore all affine/QMV counters");
    }
}

void test_dspark_sampled_rejection_gpu_suite() {
    Config cfg = make_dspark_mini_config();
    cfg.vocab_size = 32;
    cfg.dspark_noise_token_id = 30;
    cfg.validate();
    Model model = build_mini_dspark_model(cfg, 4123u);

    auto make_prefilled = [&](const std::vector<int32_t>& prompt) {
        Session s(cfg, 256);
        std::vector<Session*> sv{&s};
        std::vector<Array> lgs;
        forward_prefill_cohort(
            model, sv, {{.tokens = prompt, .flush_cone = true, .emit_logits = true}},
            nullptr, vf::precision::exact, false, lgs);
        mx::eval(lgs);
        return s;
    };

    const auto make_params = [](uint64_t seed, uint64_t abs_pos, float temp, float top_p, uint32_t top_k) {
        vf::sampling::Params p{};
        p.seed = seed;
        p.abs_pos = abs_pos;
        p.temperature = temp;
        p.top_p_q20 = (top_p < 1.0f)
            ? std::clamp(static_cast<uint32_t>(std::lround(top_p * 1048576.0f)), 1u, vf::sampling::top_p_one)
            : vf::sampling::top_p_one;
        p.top_k = top_k;
        return p;
    };

    // 1. Cross-width W=1 vs W=2..4 bit-exact parity for sampled DSpark propose + verify + post-decode.
    for (int width : {2, 3, 4}) {
        std::vector<Session> batch_s;
        std::vector<Session> single_s;
        std::vector<uint32_t> anchors(static_cast<size_t>(width));
        std::vector<vf::sampling::Params> params(static_cast<size_t>(width));
        batch_s.reserve(static_cast<size_t>(width));
        single_s.reserve(static_cast<size_t>(width));
        for (int i = 0; i < width; ++i) {
            std::vector<int32_t> prompt;
            const int plen = 7 + i * 3;
            for (int t = 0; t < plen; ++t) {
                prompt.push_back((t * 5 + i * 3 + 1) % (cfg.vocab_size - 2));
            }
            batch_s.push_back(make_prefilled(prompt));
            single_s.push_back(make_prefilled(prompt));
            anchors[static_cast<size_t>(i)] = static_cast<uint32_t>((i * 7 + 3) % (cfg.vocab_size - 2));
            params[static_cast<size_t>(i)] = make_params(
                0x1000u + static_cast<uint64_t>(i * 997),
                static_cast<uint64_t>(plen + 1),
                0.7f + 0.15f * static_cast<float>(i),
                0.85f + 0.03f * static_cast<float>(i),
                static_cast<uint32_t>(8 + i * 2));
        }

        std::vector<DsparkProposeLane> planes(static_cast<size_t>(width));
        std::vector<DsparkProposal> single_props(static_cast<size_t>(width));
        for (int i = 0; i < width; ++i) {
            planes[static_cast<size_t>(i)] = {
                &batch_s[static_cast<size_t>(i)], anchors[static_cast<size_t>(i)], 3,
                &params[static_cast<size_t>(i)]};
            single_props[static_cast<size_t>(i)] = forward_dspark_propose(
                model, single_s[static_cast<size_t>(i)], anchors[static_cast<size_t>(i)], 3,
                0.0f, true, false, false, &params[static_cast<size_t>(i)]);
        }
        auto batch_props = forward_dspark_propose_batch(model, planes, 0.0f, true, false, false);
        for (int i = 0; i < width; ++i) {
            const auto& bp = batch_props[static_cast<size_t>(i)];
            const auto& sp = single_props[static_cast<size_t>(i)];
            require(bp.draft_tokens == sp.draft_tokens && bp.draft_tokens.size() == 3,
                    "sampled DSpark batch vs single draft_tokens mismatch");
            require(bp.draft_q_probs.size() == 3 && sp.draft_q_probs.size() == 3,
                    "sampled DSpark batch vs single draft_q_probs count mismatch");
            for (size_t r = 0; r < 3; ++r) {
                assert_exact_f32(bp.draft_q_probs[r], sp.draft_q_probs[r],
                                 "sampled_q_probs_w" + std::to_string(width) + "_l" + std::to_string(i));
            }
        }

        std::vector<std::vector<int32_t>> lane_tokens(static_cast<size_t>(width));
        std::vector<VerifyCohortLane> vlanes(static_cast<size_t>(width));
        std::vector<VerifyStepResult> single_res(static_cast<size_t>(width));
        for (int i = 0; i < width; ++i) {
            lane_tokens[static_cast<size_t>(i)].push_back(static_cast<int32_t>(anchors[static_cast<size_t>(i)]));
            for (uint32_t dt : batch_props[static_cast<size_t>(i)].draft_tokens) {
                lane_tokens[static_cast<size_t>(i)].push_back(static_cast<int32_t>(dt));
            }
            vlanes[static_cast<size_t>(i)] = {
                &batch_s[static_cast<size_t>(i)], lane_tokens[static_cast<size_t>(i)], {}, 4, {},
                &params[static_cast<size_t>(i)], batch_props[static_cast<size_t>(i)].draft_q_probs};
            single_res[static_cast<size_t>(i)] = forward_verify_step(
                model, single_s[static_cast<size_t>(i)], lane_tokens[static_cast<size_t>(i)],
                nullptr, nullptr, vf::precision::exact, 4, {}, nullptr, true,
                &params[static_cast<size_t>(i)], single_props[static_cast<size_t>(i)].draft_q_probs);
        }
        auto cohort_res = forward_verify_cohort(model, vlanes, nullptr, vf::precision::exact, nullptr, true);
        for (int i = 0; i < width; ++i) {
            const auto& br = cohort_res[static_cast<size_t>(i)];
            const auto& sr = single_res[static_cast<size_t>(i)];
            require(!br.nonfinite && br.count == sr.emitted.size() &&
                    br.accepted == static_cast<uint32_t>(sr.accepted_drafts),
                    "sampled DSpark cohort vs single count/accepted mismatch");
            for (uint32_t j = 0; j < br.count; ++j) {
                require(br.emitted[j] == sr.emitted[j], "sampled DSpark cohort vs single emitted mismatch");
            }
            const int32_t next_tok = static_cast<int32_t>(sr.emitted.back());
            Array blg(0.0f), slg(0.0f);
            std::vector<Session*> bv{&batch_s[static_cast<size_t>(i)]};
            std::vector<Session*> sv{&single_s[static_cast<size_t>(i)]};
            forward_decode_batch(model, bv, {next_tok}, nullptr, nullptr, vf::precision::exact, blg, true);
            forward_decode_batch(model, sv, {next_tok}, nullptr, nullptr, vf::precision::exact, slg, true);
            assert_exact_f32(blg, slg, "sampled_post_decode_w" + std::to_string(width) + "_l" + std::to_string(i));
        }
    }

    // 2. Rollback parity across accepted=0, partial accept, full accept+bonus, stop truncation, max_emit truncation.
    {
        const std::vector<int32_t> prompt_even{1, 2, 3, 4, 5, 6, 7, 8};
        const std::vector<int32_t> prompt_odd{1, 2, 3, 4, 5, 6, 7, 8, 9};
        for (const auto& prompt : {prompt_even, prompt_odd}) {
            const uint32_t anchor = 4u;
            Session base = make_prefilled(prompt);
            const auto p0 = make_params(0x5555u, static_cast<uint64_t>(prompt.size() + 1), 0.9f, 0.95f, 16);
            auto prop = forward_dspark_propose(model, base, anchor, 3, 0.0f, true, false, false, &p0);
            require(prop.draft_tokens.size() == 3 && prop.draft_q_probs.size() == 3,
                    "rollback test requires 3 drafts");

            std::vector<int32_t> verify_ids{static_cast<int32_t>(anchor)};
            for (uint32_t dt : prop.draft_tokens) verify_ids.push_back(static_cast<int32_t>(dt));

            auto check_rollback_case = [&](const char* label,
                                           const vf::sampling::Params& sp,
                                           int max_emit,
                                           std::span<const uint32_t> stops,
                                           const std::vector<Array>& qs) {
                Session sv = make_prefilled(prompt);
                auto res = forward_verify_step(
                    model, sv, verify_ids, nullptr, nullptr, vf::precision::exact,
                    max_emit, stops, nullptr, true, &sp, qs);
                require(res.kept_inputs == static_cast<int>(res.emitted.size()) && res.kept_inputs >= 1,
                        std::string(label) + ": invalid kept_inputs");
                Session sref = make_prefilled(prompt);
                std::vector<Session*> rv{&sref};
                for (int r = 0; r < res.kept_inputs; ++r) {
                    Array lg(0.0f);
                    forward_decode_batch(model, rv, {verify_ids[static_cast<size_t>(r)]}, nullptr, nullptr,
                                         vf::precision::exact, lg, true);
                }
                const int32_t next_tok = static_cast<int32_t>(res.emitted.back());
                Array lg_v(0.0f), lg_r(0.0f);
                std::vector<Session*> vv{&sv};
                forward_decode_batch(model, vv, {next_tok}, nullptr, nullptr, vf::precision::exact, lg_v, true);
                forward_decode_batch(model, rv, {next_tok}, nullptr, nullptr, vf::precision::exact, lg_r, true);
                assert_exact_f32(lg_v, lg_r, std::string(label) + "_post_rollback");
                return res;
            };

            // Force accepted=0 via a degenerate q_probs putting mass 1 on an alternate token.
            std::vector<float> zero_match(static_cast<size_t>(cfg.vocab_size), 0.0f);
            zero_match[(prop.draft_tokens[0] + 1u) % static_cast<uint32_t>(cfg.vocab_size)] = 1.0f;
            std::vector<Array> reject0_q{
                mx::array(zero_match.data(), {cfg.vocab_size}, mx::float32),
                prop.draft_q_probs[1], prop.draft_q_probs[2]};
            auto r0 = check_rollback_case("reject0", p0, 4, {}, reject0_q);
            require(r0.accepted_drafts == 0 && r0.kept_inputs == 1, "expected accepted=0");

            // Prefix short-circuit: NaN in unreached q_probs[2] after r=0 rejects must not fail.
            std::vector<float> nan_q(static_cast<size_t>(cfg.vocab_size),
                                     std::numeric_limits<float>::quiet_NaN());
            std::vector<Array> unreached_nan_q{
                mx::array(zero_match.data(), {cfg.vocab_size}, mx::float32),
                prop.draft_q_probs[1],
                mx::array(nan_q.data(), {cfg.vocab_size}, mx::float32)};
            auto r_short = check_rollback_case("prefix_short_circuit_nan", p0, 4, {}, unreached_nan_q);
            require(r_short.accepted_drafts == 0 && r_short.emitted == r0.emitted,
                    "unreached NaN row must be ignored after earlier rejection");

            // Force full accept + bonus using tiny positive q_d without top_k/top_p truncation
            // so every token in the synthetic vocabulary has positive target probability p_d >= q_d.
            const auto p_full = make_params(0x5555u, static_cast<uint64_t>(prompt.size() + 1), 0.9f, 1.0f, 0);
            std::vector<float> tiny_q(static_cast<size_t>(cfg.vocab_size), 1e-12f);
            std::vector<Array> all_acc_q{
                mx::array(tiny_q.data(), {cfg.vocab_size}, mx::float32),
                mx::array(tiny_q.data(), {cfg.vocab_size}, mx::float32),
                mx::array(tiny_q.data(), {cfg.vocab_size}, mx::float32)};
            auto r_all = check_rollback_case("full_accept_bonus", p_full, 4, {}, all_acc_q);
            require(r_all.accepted_drafts == 3 && r_all.kept_inputs == 4, "expected full accept + bonus");

            // Partial accept: accept r=0, reject r=1.
            std::vector<Array> partial_q{
                mx::array(tiny_q.data(), {cfg.vocab_size}, mx::float32),
                mx::array(zero_match.data(), {cfg.vocab_size}, mx::float32),
                prop.draft_q_probs[2]};
            auto r_part = check_rollback_case("partial_accept", p_full, 4, {}, partial_q);
            require(r_part.accepted_drafts == 1 && r_part.kept_inputs == 2, "expected accepted=1");

            // Stop token truncation at r=1.
            const std::array<uint32_t, 1> stop_r1{prop.draft_tokens[1]};
            auto r_stop = check_rollback_case("stop_trunc_r1", p_full, 4, stop_r1, all_acc_q);
            require(r_stop.kept_inputs == 2 && r_stop.emitted.size() == 2, "expected stop truncation at 2");

            // max_emit truncation at 2.
            auto r_max = check_rollback_case("max_emit_2", p_full, 2, {}, all_acc_q);
            require(r_max.kept_inputs == 2 && r_max.emitted.size() == 2, "expected max_emit truncation at 2");

            // Active NaN row atomic rollback (single-lane and W=3 cohort).
            std::vector<Array> active_nan_q{
                mx::array(nan_q.data(), {cfg.vocab_size}, mx::float32),
                prop.draft_q_probs[1], prop.draft_q_probs[2]};
            {
                Session sn = make_prefilled(prompt);
                Session sclean = make_prefilled(prompt);
                bool threw = false;
                try {
                    (void)forward_verify_step(model, sn, verify_ids, nullptr, nullptr,
                                              vf::precision::exact, 4, {}, nullptr, true, &p0, active_nan_q);
                } catch (const vf::NonFiniteTextLogits&) {
                    threw = true;
                }
                require(threw, "active NaN draft distribution must throw NonFiniteTextLogits");
                require(sn.cursor == sclean.cursor, "single-lane nonfinite must restore cursor");
                Array ln(0.0f), lc(0.0f);
                std::vector<Session*> vn{&sn}, vc{&sclean};
                forward_decode_batch(model, vn, {static_cast<int32_t>(anchor)}, nullptr, nullptr,
                                     vf::precision::exact, ln, true);
                forward_decode_batch(model, vc, {static_cast<int32_t>(anchor)}, nullptr, nullptr,
                                     vf::precision::exact, lc, true);
                assert_exact_f32(ln, lc, "single_nonfinite_atomic_rollback");
            }
            {
                std::vector<Session> cs;
                std::vector<Session> clean;
                cs.reserve(3);
                clean.reserve(3);
                for (int i = 0; i < 3; ++i) {
                    cs.push_back(make_prefilled(prompt));
                    clean.push_back(make_prefilled(prompt));
                }
                std::array<VerifyCohortLane, 3> clanes{{
                    {&cs[0], verify_ids, {}, 4, {}, &p0, prop.draft_q_probs},
                    {&cs[1], verify_ids, {}, 4, {}, &p0, active_nan_q},
                    {&cs[2], verify_ids, {}, 4, {}, &p0, prop.draft_q_probs},
                }};
                auto cres = forward_verify_cohort(model, clanes, nullptr, vf::precision::exact, nullptr, true);
                require(cres[1].nonfinite && cres[0].count == 0 && cres[1].count == 0 && cres[2].count == 0,
                        "cohort nonfinite must zero all lane counts");
                for (int i = 0; i < 3; ++i) {
                    require(cs[static_cast<size_t>(i)].cursor == clean[static_cast<size_t>(i)].cursor,
                            "cohort nonfinite must restore every lane cursor");
                    Array la(0.0f), lb(0.0f);
                    std::vector<Session*> va{&cs[static_cast<size_t>(i)]}, vb{&clean[static_cast<size_t>(i)]};
                    forward_decode_batch(model, va, {static_cast<int32_t>(anchor)}, nullptr, nullptr,
                                         vf::precision::exact, la, true);
                    forward_decode_batch(model, vb, {static_cast<int32_t>(anchor)}, nullptr, nullptr,
                                         vf::precision::exact, lb, true);
                    assert_exact_f32(la, lb, "cohort_nonfinite_rollback_lane" + std::to_string(i));
                }
            }
        }
    }

    // 3. Mixed batch compatibility: W=4 mixing DsparkSampled, CopyPointMass, and K=0 hitchhiker.
    {
        const std::vector<int32_t> prompt{2, 4, 6, 8, 10, 12};
        std::vector<Session> bs, ss;
        for (int i = 0; i < 4; ++i) {
            bs.push_back(make_prefilled(prompt));
            ss.push_back(make_prefilled(prompt));
        }
        const auto p0 = make_params(0x9001u, 7, 0.8f, 0.9f, 12);
        const auto p1 = make_params(0x9002u, 7, 0.9f, 0.95f, 16);
        const auto p2 = make_params(0x9003u, 7, 1.0f, 1.0f, 0);
        const auto p3 = make_params(0x9004u, 7, 0.7f, 0.85f, 8);
        auto prop0 = forward_dspark_propose(model, bs[0], 5u, 3, 0.0f, true, false, false, &p0);
        auto prop3 = forward_dspark_propose(model, bs[3], 9u, 2, 0.0f, true, false, false, &p3);
        std::vector<int32_t> t0{5, static_cast<int32_t>(prop0.draft_tokens[0]),
                                static_cast<int32_t>(prop0.draft_tokens[1]),
                                static_cast<int32_t>(prop0.draft_tokens[2])};
        std::vector<int32_t> t1{7, 8, 9};
        std::vector<int32_t> t2{11};
        std::vector<int32_t> t3{9, static_cast<int32_t>(prop3.draft_tokens[0]),
                                static_cast<int32_t>(prop3.draft_tokens[1])};
        std::array<VerifyCohortLane, 4> mix_lanes{{
            {&bs[0], t0, {}, 4, {}, &p0, prop0.draft_q_probs},
            {&bs[1], t1, {}, 3, {}, &p1, {}},
            {&bs[2], t2, {}, 1, {}, &p2, {}},
            {&bs[3], t3, {}, 3, {}, &p3, prop3.draft_q_probs},
        }};
        auto mres = forward_verify_cohort(model, mix_lanes, nullptr, vf::precision::exact, nullptr, true);
        auto s0 = forward_verify_step(model, ss[0], t0, nullptr, nullptr, vf::precision::exact, 4, {}, nullptr, true, &p0, prop0.draft_q_probs);
        auto s1 = forward_verify_step(model, ss[1], t1, nullptr, nullptr, vf::precision::exact, 3, {}, nullptr, true, &p1, {});
        auto s2 = forward_verify_step(model, ss[2], t2, nullptr, nullptr, vf::precision::exact, 1, {}, nullptr, true, &p2, {});
        auto s3 = forward_verify_step(model, ss[3], t3, nullptr, nullptr, vf::precision::exact, 3, {}, nullptr, true, &p3, prop3.draft_q_probs);
        const std::array<const VerifyStepResult*, 4> sref{&s0, &s1, &s2, &s3};
        for (int i = 0; i < 4; ++i) {
            require(!mres[static_cast<size_t>(i)].nonfinite &&
                    mres[static_cast<size_t>(i)].count == sref[static_cast<size_t>(i)]->emitted.size(),
                    "mixed cohort count mismatch");
            for (uint32_t j = 0; j < mres[static_cast<size_t>(i)].count; ++j) {
                require(mres[static_cast<size_t>(i)].emitted[j] == sref[static_cast<size_t>(i)]->emitted[j],
                        "mixed cohort token mismatch");
            }
        }
        // Non-exact decode plan must be rejected by forward_verify_cohort.
        bool plan_rejected = false;
        try {
            (void)forward_verify_cohort(model, mix_lanes, nullptr, vf::precision::c_verify_nax_qmv, nullptr, true);
        } catch (const std::invalid_argument&) {
            plan_rejected = true;
        }
        require(plan_rejected, "forward_verify_cohort must reject non-exact decode plan");
    }

    // 4. Synthetic 4L+3L model chi-squared / TVD statistical equivalence on GPU (N = 4,000 seeds).
    {
        const std::vector<int32_t> prompt{1, 3, 5, 7, 9, 11};
        const uint32_t anchor = 6u;
        const int V = cfg.vocab_size;
        const auto base_p = make_params(1u, static_cast<uint64_t>(prompt.size() + 1), 0.85f, 0.9f, 4);

        // Compute exact target distributions p0 and p1(y0) from single-step trunk logits.
        Session s_base = make_prefilled(prompt);
        Array lg0(0.0f);
        {
            Session st = make_prefilled(prompt);
            std::vector<Session*> sv{&st};
            forward_decode_batch(model, sv, {static_cast<int32_t>(anchor)}, nullptr, nullptr,
                                 vf::precision::exact, lg0, true);
            mx::eval(lg0);
        }
        auto lg0_f32 = mx::astype(mx::reshape(lg0, {V}), mx::float32);
        mx::eval(lg0_f32);
        std::vector<float> p0_exact;
        require(vf::sampling::reference_distribution(
                    {lg0_f32.data<float>(), static_cast<size_t>(V)}, base_p, {}, {}, p0_exact),
                "reference_distribution p0 failed");

        std::vector<std::vector<float>> p1_given_y0(static_cast<size_t>(V));
        for (int y0 = 0; y0 < V; ++y0) {
            if (!(p0_exact[static_cast<size_t>(y0)] > 0.0f)) continue;
            Session st = make_prefilled(prompt);
            std::vector<Session*> sv{&st};
            Array tmp(0.0f), lg1(0.0f);
            forward_decode_batch(model, sv, {static_cast<int32_t>(anchor)}, nullptr, nullptr,
                                 vf::precision::exact, tmp, true);
            forward_decode_batch(model, sv, {y0}, nullptr, nullptr, vf::precision::exact, lg1, true);
            auto lg1_f32 = mx::astype(mx::reshape(lg1, {V}), mx::float32);
            mx::eval(lg1_f32);
            auto p1_params = base_p;
            p1_params.abs_pos += 1;
            require(vf::sampling::reference_distribution(
                        {lg1_f32.data<float>(), static_cast<size_t>(V)}, p1_params, {}, {},
                        p1_given_y0[static_cast<size_t>(y0)]),
                    "reference_distribution p1 failed");
        }

        // Compute base DSpark logits and trunk logits once, then sample N = 4,000 seeds on GPU.
        // We also run 32 full end-to-end propose+verify steps to confirm accepted_drafts > 0.
        uint64_t e2e_accepted = 0;
        for (uint64_t seed = 1; seed <= 64; ++seed) {
            Session sv = make_prefilled(prompt);
            auto sp = base_p;
            sp.seed = 0x777000u + seed;
            auto prop = forward_dspark_propose(model, sv, anchor, 2, 0.0f, true, false, false, &sp);
            std::vector<int32_t> vids{static_cast<int32_t>(anchor)};
            for (uint32_t dt : prop.draft_tokens) vids.push_back(static_cast<int32_t>(dt));
            auto vr = forward_verify_step(model, sv, vids, nullptr, nullptr, vf::precision::exact,
                                          3, {}, nullptr, true, &sp, prop.draft_q_probs);
            e2e_accepted += static_cast<uint64_t>(vr.accepted_drafts);
        }
        require(e2e_accepted > 0, "expected positive accepted_drafts on synthetic DSpark model");

        // Run N = 4,000 seeds using the real model's exact trunk logits + DSpark draft logits
        // through the GPU sample_draft_probs + rejection_verify_row0 + bonus sample_readout path.
        // Capture exact DSpark draft logits at r=0 and r=1(d0) from the model's draft head.
        constexpr uint64_t N = 12000;
        constexpr uint64_t B = 400;
        // Precompute exact model trunk logits for step 1 given each token y0.
        std::vector<Array> trunk_lg1;
        trunk_lg1.reserve(static_cast<size_t>(V));
        for (int y0 = 0; y0 < V; ++y0) {
            Session st = make_prefilled(prompt);
            std::vector<Session*> sv{&st};
            Array tmp(0.0f), lg1(0.0f);
            forward_decode_batch(model, sv, {static_cast<int32_t>(anchor)}, nullptr, nullptr,
                                 vf::precision::exact, tmp, true);
            forward_decode_batch(model, sv, {y0}, nullptr, nullptr, vf::precision::exact, lg1, true);
            auto r1 = mx::astype(mx::reshape(lg1, {1, V}), mx::float32);
            mx::eval(r1);
            trunk_lg1.push_back(std::move(r1));
        }
        // Extract q0 directly from propose_dspark_block on the real synthetic model.
        auto probe_prop = forward_dspark_propose(model, s_base, anchor, 2, 0.0f, true, false, false, &base_p);
        require(probe_prop.draft_q_probs.size() == 2, "probe proposal needs 2 draft distributions");
        const Array q0_arr = probe_prop.draft_q_probs[0];
        const Array trunk_lg0 = mx::reshape(lg0_f32, {1, V});
        // Use q0_arr's log probabilities as the draft row 0 logits so sample_draft_probs reproduces q0.
        auto q0_host = mx::contiguous(q0_arr);
        mx::eval(q0_host);
        std::vector<float> draft_lg0_vec(static_cast<size_t>(V), -1e9f);
        for (int i = 0; i < V; ++i) {
            const float qi = q0_host.data<float>()[i];
            if (qi > 0.0f) draft_lg0_vec[static_cast<size_t>(i)] = std::log(qi) * base_p.temperature;
        }
        const Array draft_lg0 = mx::array(draft_lg0_vec.data(), {1, V}, mx::float32);

        std::vector<uint64_t> y0_counts(static_cast<size_t>(V), 0);
        std::vector<uint64_t> y01_counts(static_cast<size_t>(V * V), 0);
        uint64_t stat_accepted = 0;
        for (uint64_t start = 0; start < N; start += B) {
            const uint64_t cur = std::min(B, N - start);
            std::vector<vf::sampling::SampleDraftResult> d0s;
            d0s.reserve(cur);
            std::vector<Array> roots;
            roots.reserve(cur * 2);
            for (uint64_t b = 0; b < cur; ++b) {
                auto dp = base_p;
                dp.seed = 0x12340000ull + start + b;
                d0s.push_back(vf::sampling::sample_draft_probs(
                    draft_lg0, dp, {}, {}, vf::sampling::no_extra_seen, 0u));
                roots.push_back(d0s.back().readout);
                roots.push_back(d0s.back().q_probs);
            }
            mx::eval(roots);

            std::vector<Array> v0s;
            v0s.reserve(cur);
            for (uint64_t b = 0; b < cur; ++b) {
                const uint32_t* dw = d0s[b].readout.data<uint32_t>();
                require(dw[0] == 1u, "stat draft 0 failed");
                auto vp = base_p;
                vp.seed = 0x12340000ull + start + b;
                v0s.push_back(vf::sampling::rejection_verify_row0(
                    trunk_lg0, d0s[b].q_probs, dw[1], vp, {}, {}, vf::sampling::no_extra_seen, 0u));
            }
            mx::eval(v0s);

            std::vector<Array> y1s;
            y1s.reserve(cur);
            std::vector<uint32_t> y0_batch(cur);
            for (uint64_t b = 0; b < cur; ++b) {
                const uint32_t* vw = v0s[b].data<uint32_t>();
                require(vw[0] == 1u, "stat verify 0 failed");
                const uint32_t y0 = vw[2];
                y0_batch[b] = y0;
                y0_counts[y0]++;
                if (vw[1]) ++stat_accepted;
                auto p1 = base_p;
                p1.seed = 0x12340000ull + start + b;
                p1.abs_pos += 1;
                y1s.push_back(vf::sampling::sample_readout(trunk_lg1[y0], {&p1, 1}, {}));
            }
            mx::eval(y1s);
            for (uint64_t b = 0; b < cur; ++b) {
                const uint32_t* w1 = y1s[b].data<uint32_t>();
                require(w1[0] == 1u, "stat step 1 readout failed");
                y01_counts[static_cast<size_t>(y0_batch[b] * static_cast<uint32_t>(V) + w1[1])]++;
            }
        }
        require(stat_accepted > 0, "stat suite must have positive accepted drafts");

        auto check_chi2_tvd = [&](const char* label, const std::vector<uint64_t>& counts,
                                  const std::vector<float>& expected) {
            const uint64_t total = std::accumulate(counts.begin(), counts.end(), uint64_t{0});
            double l1 = 0.0;
            double chi2 = 0.0;
            double tail_obs = 0.0;
            double tail_exp = 0.0;
            int bins = 0;
            for (size_t i = 0; i < counts.size(); ++i) {
                const double p = static_cast<double>(expected[i]);
                if (p <= 0.0) {
                    require(counts[i] == 0, std::string(label) + ": illegal token emitted");
                    continue;
                }
                l1 += std::fabs(static_cast<double>(counts[i]) / static_cast<double>(total) - p);
                const double exp_c = p * static_cast<double>(total);
                if (exp_c >= 5.0) {
                    const double diff = static_cast<double>(counts[i]) - exp_c;
                    chi2 += (diff * diff) / exp_c;
                    ++bins;
                } else {
                    tail_obs += static_cast<double>(counts[i]);
                    tail_exp += exp_c;
                }
            }
            if (tail_exp >= 5.0) {
                const double diff = tail_obs - tail_exp;
                chi2 += (diff * diff) / tail_exp;
                ++bins;
            }
            const double tvd = 0.5 * l1;
            const int df = std::max(1, bins - 1);
            // Wilson-Hilferty upper tail at p = 0.001 (z = 3.0902323).
            const double d = static_cast<double>(df);
            const double term = 1.0 - 2.0 / (9.0 * d) + 3.0902323 * std::sqrt(2.0 / (9.0 * d));
            const double limit = df == 1 ? 10.8276 : (df == 2 ? 13.8155 : d * term * term * term);
            require(tvd < 0.025, std::string(label) + ": TVD too large " + std::to_string(tvd));
            require(chi2 < limit, std::string(label) + ": chi2 " + std::to_string(chi2) +
                                      " exceeded p=0.001 limit " + std::to_string(limit));
        };

        check_chi2_tvd("dspark_y0_marginal", y0_counts, p0_exact);
        std::vector<float> p01_exact(static_cast<size_t>(V * V), 0.0f);
        for (int a = 0; a < V; ++a) {
            if (!(p0_exact[static_cast<size_t>(a)] > 0.0f)) continue;
            for (int b = 0; b < V; ++b) {
                p01_exact[static_cast<size_t>(a * V + b)] =
                    p0_exact[static_cast<size_t>(a)] * p1_given_y0[static_cast<size_t>(a)][static_cast<size_t>(b)];
            }
        }
        check_chi2_tvd("dspark_y01_joint", y01_counts, p01_exact);

        // 5. High-probability stop_ids / EOS 0-KL marginal regression for W=1 and W=4.
        // Verifies sampled DSpark retains a stop draft as the final verification row so
        // EOS emission probability stays at p(stop) rather than collapsing toward p(stop)^2.
        {
            const auto eos_base = make_params(1u, static_cast<uint64_t>(prompt.size() + 1), 1.0f, 1.0f, 0);
            std::vector<float> p0_eos;
            require(vf::sampling::reference_distribution(
                        {lg0_f32.data<float>(), static_cast<size_t>(V)}, eos_base, {}, {}, p0_eos),
                    "reference_distribution eos_base failed");
            Session s_eos_probe = make_prefilled(prompt);
            auto eos_probe = forward_dspark_propose(
                model, s_eos_probe, anchor, 2, 0.0f, true, false, false, &eos_base);
            auto q0_eos_arr = mx::contiguous(eos_probe.draft_q_probs[0]);
            mx::eval(q0_eos_arr);
            const float* q0_eos = q0_eos_arr.data<float>();

            std::vector<uint32_t> order(static_cast<size_t>(V));
            std::iota(order.begin(), order.end(), 0u);
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                return std::min(p0_eos[a], q0_eos[a]) > std::min(p0_eos[b], q0_eos[b]);
            });
            std::vector<uint32_t> stop_ids;
            double p_stop = 0.0;
            double q_stop = 0.0;
            for (uint32_t tok : order) {
                stop_ids.push_back(tok);
                p_stop += static_cast<double>(p0_eos[tok]);
                q_stop += static_cast<double>(q0_eos[tok]);
                if (p_stop >= 0.25) break;
            }
            require(p_stop >= 0.25 && p_stop <= 0.45 && q_stop >= 0.15,
                    "EOS regression requires high-probability stop set in both target and draft");
            auto is_stop = [&](uint32_t tok) {
                return std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end();
            };
            auto filter_sampled_drafts = [&](const DsparkProposal& prop, int limit,
                                             std::vector<int32_t>& verify_ids,
                                             std::vector<Array>& kept_q) {
                verify_ids.clear();
                kept_q.clear();
                verify_ids.push_back(static_cast<int32_t>(anchor));
                int kept = 0;
                for (size_t idx = 0; idx < prop.draft_tokens.size(); ++idx) {
                    const uint32_t dt = prop.draft_tokens[idx];
                    if (kept >= limit) break;
                    verify_ids.push_back(static_cast<int32_t>(dt));
                    kept_q.push_back(prop.draft_q_probs[idx]);
                    ++kept;
                    if (is_stop(dt)) break;
                }
                return kept;
            };

            auto check_eos_rate = [&](const char* label, uint64_t stop_emitted, uint64_t total) {
                const double rate = static_cast<double>(stop_emitted) / static_cast<double>(total);
                const double se = std::sqrt(p_stop * (1.0 - p_stop) / static_cast<double>(total));
                const double z = std::fabs(rate - p_stop) / se;
                require(z < 3.5, std::string(label) + ": EOS rate " + std::to_string(rate) +
                                     " diverged from p_stop " + std::to_string(p_stop) +
                                     " (z=" + std::to_string(z) + ")");
                require(rate > p_stop * p_stop + 0.08,
                        std::string(label) + ": EOS rate collapsed toward p_stop^2");
            };

            // W=1 single-lane EOS 0-KL regression.
            constexpr uint64_t N_W1 = 400;
            uint64_t w1_stop_drafted = 0;
            uint64_t w1_stop_emitted = 0;
            for (uint64_t s = 0; s < N_W1; ++s) {
                Session sv = make_prefilled(prompt);
                auto sp = eos_base;
                sp.seed = 0xE0510000ull + s;
                auto prop = forward_dspark_propose(model, sv, anchor, 3, 0.0f, true, false, false, &sp);
                std::vector<int32_t> vids;
                std::vector<Array> qs;
                const int kept = filter_sampled_drafts(prop, 3, vids, qs);
                if (!prop.draft_tokens.empty() && is_stop(prop.draft_tokens[0])) {
                    require(kept == 1, "W=1 sampled stop draft at step 0 must be retained as final draft");
                    ++w1_stop_drafted;
                }
                auto vr = forward_verify_step(model, sv, vids, nullptr, nullptr, vf::precision::exact,
                                              4, stop_ids, nullptr, true, &sp, qs);
                require(!vr.emitted.empty(), "W=1 EOS verify emitted empty");
                if (is_stop(vr.emitted[0])) {
                    require(vr.emitted.size() == 1, "W=1 EOS emission must truncate subsequent tokens");
                    ++w1_stop_emitted;
                }
            }
            require(w1_stop_drafted >= 30, "W=1 EOS regression did not draft enough stop tokens");
            check_eos_rate("dspark_eos_w1", w1_stop_emitted, N_W1);

            // W=4 batch EOS 0-KL regression + W=1 parity on stop-draft batch.
            constexpr uint64_t N_BATCHES = 100;
            uint64_t w4_stop_drafted = 0;
            uint64_t w4_stop_emitted = 0;
            bool checked_stop_parity = false;
            for (uint64_t b = 0; b < N_BATCHES; ++b) {
                std::vector<Session> bs;
                bs.reserve(4);
                std::array<vf::sampling::Params, 4> sps{};
                std::vector<DsparkProposeLane> planes(4);
                for (size_t i = 0; i < 4; ++i) {
                    bs.push_back(make_prefilled(prompt));
                    sps[i] = eos_base;
                    sps[i].seed = 0xE0540000ull + b * 4 + i;
                    planes[i] = {&bs[i], anchor, 3, &sps[i]};
                }
                auto props = forward_dspark_propose_batch(model, planes, 0.0f, true, false, false);
                std::array<std::vector<int32_t>, 4> vids{};
                std::array<std::vector<Array>, 4> qs{};
                std::array<VerifyCohortLane, 4> vlanes{};
                bool batch_has_stop_draft = false;
                for (size_t i = 0; i < 4; ++i) {
                    const int kept = filter_sampled_drafts(props[i], 3, vids[i], qs[i]);
                    if (!props[i].draft_tokens.empty() && is_stop(props[i].draft_tokens[0])) {
                        require(kept == 1, "W=4 sampled stop draft at step 0 must be retained as final draft");
                        ++w4_stop_drafted;
                        batch_has_stop_draft = true;
                    }
                    vlanes[i] = {&bs[i], vids[i], {}, 4, stop_ids, &sps[i], qs[i]};
                }
                auto cres = forward_verify_cohort(model, vlanes, nullptr, vf::precision::exact, nullptr, true);
                for (size_t i = 0; i < 4; ++i) {
                    require(!cres[i].nonfinite && cres[i].count >= 1, "W=4 EOS verify failed");
                    if (is_stop(cres[i].emitted[0])) {
                        require(cres[i].count == 1, "W=4 EOS emission must truncate subsequent tokens");
                        ++w4_stop_emitted;
                    }
                }
                if (batch_has_stop_draft && !checked_stop_parity) {
                    for (size_t i = 0; i < 4; ++i) {
                        Session ss = make_prefilled(prompt);
                        auto sp_prop = forward_dspark_propose(
                            model, ss, anchor, 3, 0.0f, true, false, false, &sps[i]);
                        std::vector<int32_t> svids;
                        std::vector<Array> sqs;
                        (void)filter_sampled_drafts(sp_prop, 3, svids, sqs);
                        auto sr = forward_verify_step(model, ss, svids, nullptr, nullptr, vf::precision::exact,
                                                      4, stop_ids, nullptr, true, &sps[i], sqs);
                        require(cres[i].count == sr.emitted.size(), "W=4 vs W=1 EOS count mismatch");
                        for (uint32_t j = 0; j < cres[i].count; ++j) {
                            require(cres[i].emitted[j] == sr.emitted[j], "W=4 vs W=1 EOS token mismatch");
                        }
                    }
                    checked_stop_parity = true;
                }
            }
            require(w4_stop_drafted >= 30 && checked_stop_parity,
                    "W=4 EOS regression did not draft enough stop tokens");
            check_eos_rate("dspark_eos_w4", w4_stop_emitted, N_BATCHES * 4);
        }
    }
}

}  // namespace

int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        test_tap_mean_folding();
        test_bidirectional_vs_causal_and_no_ring_mutation();
        test_main_proj_norm_and_trailing_kv_proj_only();
        test_switching_independent_cone_cohorts_releases_midpoints();
        test_ring_zero_copy_rollback();
        test_markov_tie_break_and_confidence_truncation();
        test_confident_drafts_cumulative_product();
        for (bool bf16_head : {false, true}) test_six_row_verify_zero_ulp_parity(bf16_head);
        test_dspark_draft_budget();
        test_dspark_verify_tail_trim();
        test_end_to_end_dspark_loop_zero_ulp();
        test_batched_dspark_propose_zero_ulp();
        test_batched_dspark_cohort_verify_and_rollback();
        test_dspark_woa8_zero_ulp_parity();
        test_dspark_markov_fused_zero_ulp_parity();
        test_dspark_markov_interval_bounds();
        test_dspark_markov_shortlist_fallback();
        test_dspark_markov_shortlist_autoregressive_zero_ulp();
        test_dspark_mxfp4_moe_zero_ulp_parity();
        test_dspark_anchored_copy16_zero_ulp();
        test_dspark_multilane_shortlist_and_tap_vec4_checks();
        test_dspark_batched_spans_and_attn_checks();
        test_dspark_fold_tap_and_cohort_preslice_checks();
        test_dspark_sampled_rejection_gpu_suite();
        std::printf("ALL native_dsv41_dspark TESTS PASSED (0 ULP)\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "native_dsv41_dspark FAILED: %s\n", e.what());
        return 1;
    }
}
