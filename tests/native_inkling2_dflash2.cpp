// Synthetic GPU 0-ULP parity, rollback, isolation, and ABBA benchmark suite
// for Inkling-2 external DFlash2 cross-lane batching.
//
// Build on macOS (Apple silicon) with MLX_ROOT set:
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -Itests \
//     -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//     native/deepseek41.cpp native/deepseek41_calib.cpp native/deepseek41_gptq.cpp \
//     native/bailing.cpp native/inkling2.cpp native/ernie55.cpp \
//     tests/native_inkling2_dflash2.cpp -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" \
//     -lmlx -lobjc -framework Foundation -framework Metal -framework Accelerate \
//     -framework CoreFoundation -framework CoreGraphics -framework ImageIO \
//     -o target/native_inkling2_dflash2
// Run:
//   ./target/native_inkling2_dflash2          # correctness + mechanical gates
//   ./target/native_inkling2_dflash2 --bench  # Stage 1 8-round ABBA W in {2, 4}

#include "text.cpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

const mlx::core::array& vf_vision_embedding_array(const void*) {
    throw std::logic_error("no vision embeddings in this test");
}

namespace {

namespace mx = mlx::core;
using vf::Array;
using namespace vf::inkling2;
using namespace vf::dflash2;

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

bool bits_equal(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    Array ac = mx::contiguous(a);
    Array bc = mx::contiguous(b);
    mx::eval({ac, bc});
    return std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0;
}

Array rand_f32(const mx::Shape& shape, std::mt19937& rng, float scale = 0.25f) {
    size_t count = 1;
    for (int d : shape) {
        count *= static_cast<size_t>(d);
    }
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> buf(count);
    for (size_t i = 0; i < count; ++i) {
        buf[i] = dist(rng);
    }
    return Array(buf.data(), shape, mx::float32);
}

Array rand_bf16(const mx::Shape& shape, std::mt19937& rng, float scale = 0.25f) {
    return mx::astype(rand_f32(shape, rng, scale), mx::bfloat16);
}

ExpertBank make_nvfp4_bank(int e, int out_dim, int in_dim, std::mt19937& rng, float scale = 0.2f) {
    std::vector<Array> w_list;
    std::vector<Array> s_list;
    std::vector<float> amax_vec(static_cast<size_t>(e), 2688.0f * 0.25f);
    for (int i = 0; i < e; ++i) {
        Array wf = rand_bf16({out_dim, in_dim}, rng, scale);
        auto q = mx::quantize(wf, 16, 4, "nvfp4");
        w_list.push_back(mx::view(mx::contiguous(q[0]), mx::uint8));
        s_list.push_back(mx::view(mx::contiguous(q[1]), mx::uint8));
    }
    Array w_u8 = mx::stack(w_list, 0);
    Array s_u8 = mx::stack(s_list, 0);
    Array amax(amax_vec.data(), {e}, mx::float32);
    mx::eval({w_u8, s_u8, amax});
    return ExpertBank::make_nvfp4(w_u8, s_u8, amax, 2688.0f);
}

ExpertBank make_mxfp8_bank(int e, int out_dim, int in_dim, std::mt19937& rng, float scale = 0.2f) {
    std::vector<Array> w_list;
    std::vector<Array> s_list;
    for (int i = 0; i < e; ++i) {
        Array wf = rand_bf16({out_dim, in_dim}, rng, scale);
        auto q = mx::quantize(wf, 32, 8, "mxfp8");
        w_list.push_back(mx::view(mx::contiguous(q[0]), mx::uint8));
        s_list.push_back(mx::view(mx::contiguous(q[1]), mx::uint8));
    }
    Array w_u8 = mx::stack(w_list, 0);
    Array s_u8 = mx::stack(s_list, 0);
    mx::eval({w_u8, s_u8});
    return ExpertBank::make_mxfp8(w_u8, s_u8);
}

Inkling2Config make_mini_inkling2_config(bool bench_scale = false) {
    Inkling2Config cfg;
    if (!bench_scale) {
        cfg.vocab_size = 128;
        cfg.unpadded_vocab_size = 96;
        cfg.hidden_size = 128;
        cfg.intermediate_size = 64;
        cfg.num_hidden_layers = 6;
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 32;
        cfg.d_rel = 16;
        cfg.rel_extent = 16;
        cfg.n_routed_experts = 8;
        cfg.num_experts_per_tok = 2;
        cfg.gate_rank = 32;
        cfg.n_layers_per_attn_res_block = 2;
        cfg.core_start = 2;
        cfg.core_end = 4;
        cfg.num_passes = 2;  // 6 + (2-1)*2 = 8 visits
        cfg.nvfp4_layer_count = 4;
        cfg.sliding_window_size = 32;
        cfg.swa_ring_slack = 16;
        cfg.kv_page_rows = 32;
        cfg.max_position_embeddings = 512;
        cfg.has_mtp = false;
        cfg.mtp_num_layers = 0;
    } else {
        // Production 48-visit topology scaled to fit M5 Pro with 0 swap and realistic DRAM weight volume.
        cfg.vocab_size = 4096;
        cfg.unpadded_vocab_size = 4000;
        cfg.hidden_size = 1024;
        cfg.intermediate_size = 512;
        cfg.num_hidden_layers = 24;
        cfg.num_attention_heads = 8;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 128;
        cfg.d_rel = 32;
        cfg.rel_extent = 64;
        cfg.n_routed_experts = 32;
        cfg.num_experts_per_tok = 4;
        cfg.gate_rank = 64;
        cfg.n_layers_per_attn_res_block = 6;
        cfg.core_start = 6;
        cfg.core_end = 18;
        cfg.num_passes = 3;  // 24 + 2*12 = 48 visits (exact production visit count)
        cfg.nvfp4_layer_count = 20;
        cfg.sliding_window_size = 128;
        cfg.swa_ring_slack = 16;
        cfg.kv_page_rows = 128;
        cfg.max_position_embeddings = 2048;
        cfg.has_mtp = false;
        cfg.mtp_num_layers = 0;
    }
    return cfg;
}

Inkling2Model build_synthetic_inkling2(const Inkling2Config& cfg, uint32_t seed) {
    std::mt19937 rng(seed);
    Inkling2Model m(cfg);
    const int d = cfg.hidden_size;

    m.embed = rand_bf16({cfg.vocab_size, d}, rng, 0.25f);
    m.embed_norm = rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
    m.norm = rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
    m.unembed = rand_bf16({cfg.unpadded_vocab_size, d}, rng, 0.15f);

    for (int l = 1; l < cfg.num_hidden_layers; ++l) {
        const mx::Shape sh = cfg.is_global_physical_layer(l) ? mx::Shape{3, d} : mx::Shape{d};
        m.attn_res_attn_queries[static_cast<size_t>(l - 1)] = rand_f32(sh, rng, 0.2f);
    }
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        m.attn_res_mlp_queries[static_cast<size_t>(l)] = rand_f32({d}, rng, 0.2f);
    }
    m.attn_res_output_query = rand_f32({d}, rng, 0.2f);
    m.middle_cycle_cross_pass_queries = rand_f32({2 * cfg.core_len(), d}, rng, 0.2f);
    m.middle_cycle_cross_pass_kv_queries = rand_f32({2 * cfg.core_len(), d}, rng, 0.2f);

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = m.layers[static_cast<size_t>(l)];
        const bool is_global = cfg.is_global_physical_layer(l);
        if (is_global) {
            lw.q_input_norm = rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
            lw.k_input_norm = rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
            lw.v_input_norm = rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
        } else {
            lw.attn_norm = rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
        }
        lw.mlp_norm = rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
        lw.attn_sconv.weight = rand_bf16({d, 1, cfg.sconv_kernel_size}, rng, 0.2f);
        lw.mlp_sconv.weight = rand_bf16({d, 1, cfg.sconv_kernel_size}, rng, 0.2f);

        lw.attn.wq_du = rand_bf16({cfg.q_dim(), d}, rng, 0.15f);
        lw.attn.wk_dv = rand_bf16({cfg.kv_dim(), d}, rng, 0.15f);
        lw.attn.wv_dv = rand_bf16({cfg.kv_dim(), d}, rng, 0.15f);
        lw.attn.wr_du = rand_bf16({cfg.rel_proj_in_dim(), d}, rng, 0.15f);
        lw.attn.gate_attn = rand_bf16({cfg.q_dim(), d}, rng, 0.15f);
        lw.attn.attn_sink_proj = rand_bf16({cfg.num_attention_heads, d}, rng, 0.2f);
        lw.attn.wo_ud = rand_bf16({d, cfg.q_dim()}, rng, 0.15f);
        lw.attn.q_l2_clip_scale = rand_bf16({cfg.num_attention_heads, cfg.head_dim}, rng, 0.2f) +
                                  Array(1.0f, mx::bfloat16);
        lw.attn.rel_l2_clip_scale = rand_bf16({cfg.num_attention_heads, cfg.d_rel}, rng, 0.2f) +
                                    Array(1.0f, mx::bfloat16);
        lw.attn.rel_logits_proj = rand_bf16({cfg.d_rel, cfg.rel_extent}, rng, 0.15f);

        if (is_global) {
            lw.attn.k_sconv_dynamic->static_w = rand_bf16({cfg.sconv_kernel_size, cfg.kv_dim()}, rng, 0.2f);
            lw.attn.k_sconv_dynamic->weight_proj = rand_bf16(
                {cfg.num_key_value_heads * cfg.sconv_kernel_size, d}, rng, 0.15f);
            lw.attn.v_sconv_dynamic->static_w = rand_bf16({cfg.sconv_kernel_size, cfg.kv_dim()}, rng, 0.2f);
            lw.attn.v_sconv_dynamic->weight_proj = rand_bf16(
                {cfg.num_key_value_heads * cfg.sconv_kernel_size, d}, rng, 0.15f);
        } else {
            lw.attn.k_sconv_static->weight = rand_bf16({cfg.kv_dim(), 1, cfg.sconv_kernel_size}, rng, 0.2f);
            lw.attn.v_sconv_static->weight = rand_bf16({cfg.kv_dim(), 1, cfg.sconv_kernel_size}, rng, 0.2f);
        }

        if (lw.controllers) {
            auto fill_mc = [&](MessageControllerWeights& mc) {
                mc.down_weight = rand_bf16({cfg.gate_rank, 2 * d}, rng, 0.15f);
                mc.gain_weight = rand_bf16({d, cfg.gate_rank}, rng, 0.15f);
                mc.forget_weight = rand_bf16({d, cfg.gate_rank}, rng, 0.15f);
            };
            fill_mc(lw.controllers->attn);
            fill_mc(lw.controllers->k);
            fill_mc(lw.controllers->v);
            fill_mc(lw.controllers->mlp);
        }

        lw.moe.gate_weight = rand_bf16({cfg.n_routed_experts, d}, rng, 0.2f);
        lw.moe.gate_bias = rand_f32({cfg.n_routed_experts}, rng, 0.1f);
        if (cfg.is_nvfp4_layer(l)) {
            lw.moe.w13 = make_nvfp4_bank(cfg.n_routed_experts, 2 * cfg.intermediate_size, d, rng);
            lw.moe.w2 = make_nvfp4_bank(cfg.n_routed_experts, d, cfg.intermediate_size, rng);
        } else {
            lw.moe.w13 = make_mxfp8_bank(cfg.n_routed_experts, 2 * cfg.intermediate_size, d, rng);
            lw.moe.w2 = make_mxfp8_bank(cfg.n_routed_experts, d, cfg.intermediate_size, rng);
        }
    }

    m.prepare_derived_weights();
    m.validate();
    return m;
}

std::shared_ptr<DFlash2Model> build_synthetic_dflash2(
    const Inkling2Config& ink_cfg, int num_layers, int block_size,
    std::vector<int> tap_ids, uint32_t seed, DraftQuant quant = DraftQuant::Bf16) {
    std::mt19937 rng(seed);
    DFlash2Config cfg;
    cfg.hidden_size = ink_cfg.hidden_size;
    cfg.num_hidden_layers = num_layers;
    cfg.num_attention_heads = ink_cfg.num_attention_heads;
    cfg.num_key_value_heads = ink_cfg.num_key_value_heads;
    cfg.head_dim = ink_cfg.head_dim;
    cfg.intermediate_size = ink_cfg.hidden_size * 2;
    cfg.vocab_size = ink_cfg.vocab_size;
    cfg.valid_vocab_size = ink_cfg.unpadded_vocab_size;
    cfg.max_position_embeddings = ink_cfg.max_position_embeddings;
    cfg.sliding_window = 64;
    cfg.block_size = block_size;
    cfg.mask_token_id = ink_cfg.unpadded_vocab_size - 1;
    cfg.conv_kernel_size = 2;
    cfg.conv_group_size = std::min(64, ink_cfg.hidden_size);
    cfg.selector_rank = 32;
    cfg.selector_top_k = std::min(32, ink_cfg.unpadded_vocab_size);
    cfg.target_layer_ids = std::move(tap_ids);
    cfg.tap_adapter = TapAdapter::InklingUnrolled;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 10000.0f;
    cfg.validate();

    const int d = cfg.hidden_size;
    const int inter = cfg.intermediate_size;
    std::unordered_map<std::string, Array> tensors;
    tensors.emplace("fc.weight", rand_bf16({d, cfg.tap_in_dim()}, rng, 0.1f));
    tensors.emplace("hidden_norm.weight", rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16));
    tensors.emplace("norm.weight", rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16));
    tensors.emplace("candidate_selector.hidden_projection.weight", rand_bf16({cfg.selector_rank, d}, rng, 0.1f));
    tensors.emplace("candidate_selector.predecessor_codebook", rand_bf16({cfg.vocab_size, cfg.selector_rank}, rng, 0.1f));
    tensors.emplace("candidate_selector.successor_codebook", rand_bf16({cfg.vocab_size, cfg.selector_rank}, rng, 0.1f));
    for (int l = 0; l < num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        tensors.emplace(p + "input_layernorm.weight", rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16));
        tensors.emplace(p + "attention_conv.base_kernel", rand_bf16({2, cfg.conv_kernel_size, d}, rng, 0.1f));
        tensors.emplace(p + "attention_conv.kernel_projection.weight", rand_bf16({cfg.conv_proj_dim(), d}, rng, 0.1f));
        tensors.emplace(p + "self_attn.q_proj.weight", rand_bf16({cfg.q_dim(), d}, rng, 0.1f));
        tensors.emplace(p + "self_attn.k_proj.weight", rand_bf16({cfg.kv_dim(), d}, rng, 0.1f));
        tensors.emplace(p + "self_attn.v_proj.weight", rand_bf16({cfg.kv_dim(), d}, rng, 0.1f));
        tensors.emplace(p + "self_attn.o_proj.weight", rand_bf16({d, cfg.q_dim()}, rng, 0.1f));
        tensors.emplace(p + "self_attn.q_norm.weight", rand_bf16({cfg.head_dim}, rng, 0.2f) + Array(1.0f, mx::bfloat16));
        tensors.emplace(p + "self_attn.k_norm.weight", rand_bf16({cfg.head_dim}, rng, 0.2f) + Array(1.0f, mx::bfloat16));
        tensors.emplace(p + "post_attention_layernorm.weight", rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16));
        tensors.emplace(p + "mlp_conv.base_kernel", rand_bf16({2, cfg.conv_kernel_size, d}, rng, 0.1f));
        tensors.emplace(p + "mlp_conv.kernel_projection.weight", rand_bf16({cfg.conv_proj_dim(), d}, rng, 0.1f));
        tensors.emplace(p + "mlp.gate_proj.weight", rand_bf16({inter, d}, rng, 0.1f));
        tensors.emplace(p + "mlp.up_proj.weight", rand_bf16({inter, d}, rng, 0.1f));
        tensors.emplace(p + "mlp.down_proj.weight", rand_bf16({d, inter}, rng, 0.1f));
    }
    return std::make_shared<DFlash2Model>(
        cfg, DFlash2Weights::load(cfg, std::move(tensors), quant));
}

std::unique_ptr<vf::Model> make_vf_inkling2_model(
    const Inkling2Config& cfg, std::shared_ptr<DFlash2Model> dflash, uint32_t seed) {
    auto m = std::make_unique<vf::Model>(false, false);
    m->eos = 0;
    m->inkling2.emplace(build_synthetic_inkling2(cfg, seed));
    m->inkling2_finished = true;
    m->dflash2_model = std::move(dflash);
    return m;
}

void check_dflash_state_equal(const DFlash2State& a, const DFlash2State& b, const char* tag) {
    CHECK(a.write_cursor == b.write_cursor, "%s: write_cursor %d != %d", tag, a.write_cursor, b.write_cursor);
    CHECK(a.valid_count == b.valid_count, "%s: valid_count %d != %d", tag, a.valid_count, b.valid_count);
    CHECK(a.next_pos == b.next_pos, "%s: next_pos %d != %d", tag, a.next_pos, b.next_pos);
    CHECK(a.ring_positions == b.ring_positions, "%s: ring_positions mismatch", tag);
    CHECK(bits_equal(a.ring, b.ring), "%s: ring 0-ULP mismatch", tag);
}

void prefill_session_single(vf::Session& sess, const std::vector<uint32_t>& prompt, uint32_t* seed_out) {
    std::vector<int32_t> pos3(prompt.size() * 3);
    for (size_t i = 0; i < prompt.size(); ++i) {
        pos3[3 * i] = pos3[3 * i + 1] = pos3[3 * i + 2] = static_cast<int32_t>(i);
    }
    VfCohortSegment seg{&sess, prompt.data(), pos3.data(), static_cast<uint32_t>(prompt.size()),
                        vf_cohort_emit_seed};
    uint32_t seed = 0;
    vf::prefill_cohort(sess.model, {&seg, 1}, {&seed, 1});
    if (seed_out) *seed_out = seed;
}

// 1. forward_mtp_verify_batch: mixed lanes with/without external_taps + heterogeneous kept slicing.
void test_forward_mtp_verify_batch_external_taps_mixed() {
    const auto cfg = make_mini_inkling2_config(false);
    auto model = build_synthetic_inkling2(cfg, 1001);
    const ExternalTapSpec spec{{0, 2, cfg.num_visits()}, 64};

    // Build 3 independent sessions: lane 0 (with taps, kept=1), lane 1 (NO taps), lane 2 (with taps, kept=3).
    std::vector<std::vector<int32_t>> prompts = {
        {3, 7, 11, 15, 19},
        {4, 8, 12, 16, 20, 24},
        {5, 9, 13, 17, 21, 25, 29},
    };
    std::vector<Inkling2Session> bat_s, ref_s;
    for (int i = 0; i < 3; ++i) {
        bat_s.emplace_back(cfg);
        ref_s.emplace_back(cfg);
        if (i != 1) {
            bat_s.back().set_external_taps(spec);
            ref_s.back().set_external_taps(spec);
        }
        (void)forward_prefill(model, bat_s.back(), prompts[static_cast<size_t>(i)], vf::precision::exact);
        (void)forward_prefill(model, ref_s.back(), prompts[static_cast<size_t>(i)], vf::precision::exact);
        (void)bat_s.back().take_external_taps();
        (void)ref_s.back().take_external_taps();
    }

    // Probe exact next tokens for lane 2 so lane 2 accepts 2 drafts (kept=3) while lane 0 rejects (kept=1).
    Inkling2Session probe0(cfg);
    (void)forward_prefill(model, probe0, prompts[0], vf::precision::exact);
    std::vector<Inkling2Session*> p0{&probe0};
    int32_t t0_0 = 2;
    Array l0 = forward_decode_batch(model, p0, {&t0_0, 1}, vf::precision::exact);
    uint32_t pred0 = mx::argmax(l0, -1).item<uint32_t>();
    int32_t wrong0 = static_cast<int32_t>((pred0 + 1) % static_cast<uint32_t>(cfg.unpadded_vocab_size));

    Inkling2Session probe2(cfg);
    (void)forward_prefill(model, probe2, prompts[2], vf::precision::exact);
    std::vector<Inkling2Session*> p2{&probe2};
    int32_t t2_0 = 6;
    Array l2a = forward_decode_batch(model, p2, {&t2_0, 1}, vf::precision::exact);
    int32_t t2_1 = static_cast<int32_t>(mx::argmax(l2a, -1).item<uint32_t>());
    Array l2b = forward_decode_batch(model, p2, {&t2_1, 1}, vf::precision::exact);
    int32_t t2_2 = static_cast<int32_t>(mx::argmax(l2b, -1).item<uint32_t>());
    Array l2c = forward_decode_batch(model, p2, {&t2_2, 1}, vf::precision::exact);
    int32_t wrong2 = static_cast<int32_t>((mx::argmax(l2c, -1).item<uint32_t>() + 1) %
                                          static_cast<uint32_t>(cfg.unpadded_vocab_size));

    std::vector<int32_t> vtok0 = {t0_0, wrong0, wrong0, wrong0};
    std::vector<int32_t> vtok1 = {10, 11, 12};
    std::vector<int32_t> vtok2 = {t2_0, t2_1, t2_2, wrong2};

    std::array<PrefillLane, 3> lanes{{
        {&bat_s[0], vtok0},
        {&bat_s[1], vtok1},
        {&bat_s[2], vtok2},
    }};
    auto bat_res = forward_mtp_verify_batch(model, lanes, vf::precision::exact);
    auto ref_res0 = forward_mtp_verify(model, ref_s[0], vtok0, vf::precision::exact);
    auto ref_res1 = forward_mtp_verify(model, ref_s[1], vtok1, vf::precision::exact);
    auto ref_res2 = forward_mtp_verify(model, ref_s[2], vtok2, vf::precision::exact);

    CHECK(bat_res[0].kept_inputs == 1 && ref_res0.kept_inputs == 1, "lane 0 must keep 1");
    CHECK(bat_res[2].kept_inputs == 3 && ref_res2.kept_inputs == 3, "lane 2 must keep 3");
    CHECK(bat_res[0].emitted == ref_res0.emitted, "lane 0 emitted mismatch");
    CHECK(bat_res[1].emitted == ref_res1.emitted, "lane 1 emitted mismatch");
    CHECK(bat_res[2].emitted == ref_res2.emitted, "lane 2 emitted mismatch");

    auto taps0_bat = bat_s[0].take_external_taps();
    auto taps0_ref = ref_s[0].take_external_taps();
    auto taps1_bat = bat_s[1].take_external_taps();
    auto taps2_bat = bat_s[2].take_external_taps();
    auto taps2_ref = ref_s[2].take_external_taps();

    CHECK(taps0_bat.size() == spec.layer_ids.size(), "lane 0 missing external taps");
    CHECK(taps1_bat.empty(), "lane 1 without external_taps must stay empty");
    CHECK(taps2_bat.size() == spec.layer_ids.size(), "lane 2 missing external taps");
    for (size_t t = 0; t < spec.layer_ids.size(); ++t) {
        CHECK(taps0_bat[t].shape(0) == 1 && bits_equal(taps0_bat[t], taps0_ref[t]),
              "lane 0 tap %zu 0-ULP mismatch", t);
        CHECK(taps2_bat[t].shape(0) == 3 && bits_equal(taps2_bat[t], taps2_ref[t]),
              "lane 2 tap %zu 0-ULP mismatch", t);
    }
    std::cout << "[PASS] test_forward_mtp_verify_batch_external_taps_mixed\n";
}

// 2. Multi-lane prefill_cohort & decode_inkling2_lanes keep DFlash2 active and commit taps at 0-ULP.
void test_multi_lane_prefill_and_decode_commit_taps() {
    const auto cfg = make_mini_inkling2_config(false);
    auto dflash = build_synthetic_dflash2(cfg, 2, 4, {0, 2, cfg.num_visits()}, 2002);
    auto model = make_vf_inkling2_model(cfg, dflash, 2001);

    std::vector<uint32_t> p0 = {3, 5, 7, 9, 11, 13};
    std::vector<uint32_t> p1 = {4, 6, 8, 10, 12, 14, 16, 18};
    std::vector<uint32_t> p2 = {2, 12, 22, 32};  // lane without DFlash2 attached

    auto make_pos3 = [](size_t n) {
        std::vector<int32_t> out(n * 3);
        for (size_t i = 0; i < n; ++i) {
            out[3 * i] = out[3 * i + 1] = out[3 * i + 2] = static_cast<int32_t>(i);
        }
        return out;
    };
    auto pos0 = make_pos3(p0.size());
    auto pos1 = make_pos3(p1.size());
    auto pos2 = make_pos3(p2.size());

    vf::Session b0(*model, 128), b1(*model, 128), b2(*model, 128);
    vf::Session r0(*model, 128), r1(*model, 128);
    b0.attach_inkling2_dflash2(dflash);
    b1.attach_inkling2_dflash2(dflash);
    r0.attach_inkling2_dflash2(dflash);
    r1.attach_inkling2_dflash2(dflash);

    std::array<VfCohortSegment, 3> segs{{
        {&b0, p0.data(), pos0.data(), static_cast<uint32_t>(p0.size()), vf_cohort_emit_seed},
        {&b1, p1.data(), pos1.data(), static_cast<uint32_t>(p1.size()), vf_cohort_emit_seed},
        {&b2, p2.data(), pos2.data(), static_cast<uint32_t>(p2.size()), vf_cohort_emit_seed},
    }};
    std::array<uint32_t, 3> bseeds{};
    vf::prefill_cohort(*model, segs, bseeds);

    uint32_t rseed0 = 0, rseed1 = 0;
    prefill_session_single(r0, p0, &rseed0);
    prefill_session_single(r1, p1, &rseed1);

    CHECK(b0.inkling2_dflash2->valid && b1.inkling2_dflash2->valid,
          "multi-lane prefill_cohort must keep inkling2_dflash2 valid");
    CHECK(bseeds[0] == rseed0 && bseeds[1] == rseed1, "multi-lane prefill seeds mismatch");
    check_dflash_state_equal(b0.inkling2_dflash2->state, r0.inkling2_dflash2->state, "prefill lane 0");
    check_dflash_state_equal(b1.inkling2_dflash2->state, r1.inkling2_dflash2->state, "prefill lane 1");

    // Multi-lane plain decode_inkling2_lanes also preserves DFlash2 and matches single-lane decode.
    std::array<vf::DecodeLane, 2> dlanes{{
        {&b0, bseeds[0], static_cast<int32_t>(p0.size())},
        {&b1, bseeds[1], static_cast<int32_t>(p1.size())},
    }};
    std::array<uint32_t, 2> dnext{};
    vf::decode_inkling2_lanes(dlanes, dnext, {}, *model);

    uint32_t rnext0 = 0, rnext1 = 0;
    vf::DecodeLane rl0{&r0, rseed0, static_cast<int32_t>(p0.size())};
    vf::DecodeLane rl1{&r1, rseed1, static_cast<int32_t>(p1.size())};
    vf::decode_inkling2_lanes({&rl0, 1}, {&rnext0, 1}, {}, *model);
    vf::decode_inkling2_lanes({&rl1, 1}, {&rnext1, 1}, {}, *model);

    CHECK(b0.inkling2_dflash2->valid && b1.inkling2_dflash2->valid,
          "multi-lane decode_inkling2_lanes must keep inkling2_dflash2 valid");
    CHECK(dnext[0] == rnext0 && dnext[1] == rnext1, "multi-lane decode tokens mismatch");
    check_dflash_state_equal(b0.inkling2_dflash2->state, r0.inkling2_dflash2->state, "decode lane 0");
    check_dflash_state_equal(b1.inkling2_dflash2->state, r1.inkling2_dflash2->state, "decode lane 1");

    std::cout << "[PASS] test_multi_lane_prefill_and_decode_commit_taps\n";
}

// 3. W=2..4 vs W=1 strict 0-ULP parity + heterogeneous accept lengths {1, 2, 3, 4} + HistoryCopy mix.
void test_w2_to_w4_parity_hetero_accept_and_history_copy() {
    const auto cfg = make_mini_inkling2_config(false);
    auto dflash = build_synthetic_dflash2(cfg, 2, 4, {0, 2, cfg.num_visits()}, 3002);
    auto model = make_vf_inkling2_model(cfg, dflash, 3001);

    // 3a. Multi-step W in {2, 3, 4} without HistoryCopy matches W=1 verify_step at 0-ULP.
    for (int W : {2, 3, 4}) {
        std::vector<std::unique_ptr<vf::Session>> bat_s, ref_s;
        std::vector<uint32_t> bat_cur(static_cast<size_t>(W)), ref_cur(static_cast<size_t>(W));
        std::vector<int32_t> bat_pos(static_cast<size_t>(W)), ref_pos(static_cast<size_t>(W));
        for (int w = 0; w < W; ++w) {
            std::vector<uint32_t> prompt;
            const int plen = 6 + w * 2;
            for (int i = 0; i < plen; ++i) {
                prompt.push_back(static_cast<uint32_t>((7 * w + 5 * i + 3) % (cfg.unpadded_vocab_size - 1) + 1));
            }
            bat_s.push_back(std::make_unique<vf::Session>(*model, 128));
            ref_s.push_back(std::make_unique<vf::Session>(*model, 128));
            bat_s.back()->history_copy.reset();
            ref_s.back()->history_copy.reset();
            bat_s.back()->attach_inkling2_dflash2(dflash);
            ref_s.back()->attach_inkling2_dflash2(dflash);
            prefill_session_single(*bat_s.back(), prompt, &bat_cur[static_cast<size_t>(w)]);
            prefill_session_single(*ref_s.back(), prompt, &ref_cur[static_cast<size_t>(w)]);
            bat_pos[static_cast<size_t>(w)] = plen;
            ref_pos[static_cast<size_t>(w)] = plen;
            bat_s.back()->inkling2_dflash2->maybe_prepropose(
                *model->inkling2, bat_s.back()->history_copy, bat_cur[static_cast<size_t>(w)], plen, {});
            ref_s.back()->inkling2_dflash2->maybe_prepropose(
                *model->inkling2, ref_s.back()->history_copy, ref_cur[static_cast<size_t>(w)], plen, {});
        }

        for (int step = 0; step < 3; ++step) {
            std::vector<vf::DFlash2BatchLane> blanes(static_cast<size_t>(W));
            std::vector<vf::DFlash2BatchStep> bsteps(static_cast<size_t>(W));
            for (int w = 0; w < W; ++w) {
                blanes[static_cast<size_t>(w)] = {
                    bat_s[static_cast<size_t>(w)].get(),
                    bat_cur[static_cast<size_t>(w)],
                    bat_pos[static_cast<size_t>(w)],
                    16,
                    {},
                };
            }
            const uint64_t commit_before = batch_commit_dispatch_counter().load(std::memory_order_relaxed);
            const uint64_t propose_before = batch_propose_dispatch_counter().load(std::memory_order_relaxed);
            char err[256]{};
            CHECK(vf_text_dflash2_verify_inkling2_batch(
                      blanes.data(), static_cast<size_t>(W), vf::precision::exact,
                      bsteps.data(), err, sizeof(err)) == 0,
                  "W=%d step=%d failed: %s", W, step, err);
            const uint64_t commit_after = batch_commit_dispatch_counter().load(std::memory_order_relaxed);
            const uint64_t propose_after = batch_propose_dispatch_counter().load(std::memory_order_relaxed);
            CHECK(commit_after > commit_before,
                  "W=%d step=%d must dispatch batch commit (delta=%llu)",
                  W, step, static_cast<unsigned long long>(commit_after - commit_before));
            CHECK(propose_after > propose_before,
                  "W=%d step=%d must dispatch batch propose (delta=%llu)",
                  W, step, static_cast<unsigned long long>(propose_after - propose_before));

            for (int w = 0; w < W; ++w) {
                std::vector<uint32_t> ref_committed;
                bool ref_armed = false;
                ref_s[static_cast<size_t>(w)]->inkling2_dflash2->verify_step(
                    *model->inkling2, *ref_s[static_cast<size_t>(w)]->inkling2,
                    ref_s[static_cast<size_t>(w)]->history_copy,
                    ref_cur[static_cast<size_t>(w)], ref_pos[static_cast<size_t>(w)],
                    16, ref_s[static_cast<size_t>(w)]->context_len, {}, ref_committed, &ref_armed);
                const auto& bs = bsteps[static_cast<size_t>(w)];
                CHECK(!bs.nonfinite && bs.count == ref_committed.size(),
                      "W=%d step=%d lane=%d count %u != %zu", W, step, w, bs.count, ref_committed.size());
                for (uint32_t k = 0; k < bs.count; ++k) {
                    CHECK(bs.tokens[k] == ref_committed[k],
                          "W=%d step=%d lane=%d token %u mismatch", W, step, w, k);
                }
                CHECK(bs.next_armed == ref_armed, "W=%d step=%d lane=%d next_armed mismatch", W, step, w);
                check_dflash_state_equal(bat_s[static_cast<size_t>(w)]->inkling2_dflash2->state,
                                         ref_s[static_cast<size_t>(w)]->inkling2_dflash2->state,
                                         "W2..4 parity");
                CHECK(bat_s[static_cast<size_t>(w)]->inkling2_dflash2->pending_draft.draft_tokens ==
                          ref_s[static_cast<size_t>(w)]->inkling2_dflash2->pending_draft.draft_tokens,
                      "W=%d step=%d lane=%d next draft tokens mismatch", W, step, w);
                bat_cur[static_cast<size_t>(w)] = bs.tokens[bs.count - 1];
                ref_cur[static_cast<size_t>(w)] = ref_committed.back();
                bat_pos[static_cast<size_t>(w)] += static_cast<int32_t>(bs.count);
                ref_pos[static_cast<size_t>(w)] += static_cast<int32_t>(ref_committed.size());
            }
        }
    }

    // 3b. Heterogeneous accept lengths {1, 2, 3, 4} in one W=4 step.
    {
        std::vector<std::unique_ptr<vf::Session>> bat_s, ref_s;
        std::array<uint32_t, 4> curs{};
        std::array<int32_t, 4> poss{};
        for (int w = 0; w < 4; ++w) {
            std::vector<uint32_t> prompt = {
                static_cast<uint32_t>(3 + w), static_cast<uint32_t>(10 + w),
                static_cast<uint32_t>(17 + w), static_cast<uint32_t>(24 + w),
                static_cast<uint32_t>(31 + w),
            };
            bat_s.push_back(std::make_unique<vf::Session>(*model, 128));
            ref_s.push_back(std::make_unique<vf::Session>(*model, 128));
            bat_s.back()->history_copy.reset();
            ref_s.back()->history_copy.reset();
            bat_s.back()->attach_inkling2_dflash2(dflash);
            ref_s.back()->attach_inkling2_dflash2(dflash);
            prefill_session_single(*bat_s.back(), prompt, &curs[static_cast<size_t>(w)]);
            uint32_t rcur = 0;
            prefill_session_single(*ref_s.back(), prompt, &rcur);
            CHECK(rcur == curs[static_cast<size_t>(w)], "hetero prefill seed mismatch");
            poss[static_cast<size_t>(w)] = static_cast<int32_t>(prompt.size());

            // Compute true greedy continuation of length 4 on a throwaway session.
            vf::Session oracle(*model, 128);
            uint32_t ocur = 0;
            prefill_session_single(oracle, prompt, &ocur);
            std::vector<uint32_t> truth;
            uint32_t tok = ocur;
            for (int k = 0; k < 4; ++k) {
                uint32_t nxt = 0;
                vf::DecodeLane dl{&oracle, tok, static_cast<int32_t>(prompt.size()) + k};
                vf::decode_inkling2_lanes({&dl, 1}, {&nxt, 1}, {}, *model);
                truth.push_back(nxt);
                tok = nxt;
            }
            // Craft draft tokens so lane w accepts exactly w drafts -> committed = w + 1 in {1, 2, 3, 4}!
            std::vector<uint32_t> crafted(3);
            for (int k = 0; k < 3; ++k) {
                if (k < w) {
                    crafted[static_cast<size_t>(k)] = truth[static_cast<size_t>(k)];
                } else {
                    crafted[static_cast<size_t>(k)] =
                        (truth[static_cast<size_t>(k)] + 1) % static_cast<uint32_t>(cfg.unpadded_vocab_size);
                }
            }
            bat_s.back()->inkling2_dflash2->pending_draft.draft_tokens = crafted;
            bat_s.back()->inkling2_dflash2->pending_position = poss[static_cast<size_t>(w)];
            ref_s.back()->inkling2_dflash2->pending_draft.draft_tokens = crafted;
            ref_s.back()->inkling2_dflash2->pending_position = poss[static_cast<size_t>(w)];
        }

        std::array<vf::DFlash2BatchLane, 4> blanes{};
        std::array<vf::DFlash2BatchStep, 4> bsteps{};
        for (int w = 0; w < 4; ++w) {
            blanes[static_cast<size_t>(w)] = {
                bat_s[static_cast<size_t>(w)].get(), curs[static_cast<size_t>(w)],
                poss[static_cast<size_t>(w)], 16, {},
            };
        }
        char err[256]{};
        CHECK(vf_text_dflash2_verify_inkling2_batch(
                  blanes.data(), 4, vf::precision::exact, bsteps.data(), err, sizeof(err)) == 0,
              "hetero {1,2,3,4} batch failed: %s", err);
        for (int w = 0; w < 4; ++w) {
            std::vector<uint32_t> rcom;
            bool rarm = false;
            ref_s[static_cast<size_t>(w)]->inkling2_dflash2->verify_step(
                *model->inkling2, *ref_s[static_cast<size_t>(w)]->inkling2,
                ref_s[static_cast<size_t>(w)]->history_copy,
                curs[static_cast<size_t>(w)], poss[static_cast<size_t>(w)], 16,
                ref_s[static_cast<size_t>(w)]->context_len, {}, rcom, &rarm);
            CHECK(bsteps[static_cast<size_t>(w)].count == static_cast<uint32_t>(w + 1),
                  "hetero lane %d expected count %d, got %u", w, w + 1, bsteps[static_cast<size_t>(w)].count);
            CHECK(rcom.size() == static_cast<size_t>(w + 1), "hetero ref count mismatch");
            for (int k = 0; k <= w; ++k) {
                CHECK(bsteps[static_cast<size_t>(w)].tokens[static_cast<size_t>(k)] ==
                          rcom[static_cast<size_t>(k)],
                      "hetero lane %d token %d mismatch", w, k);
            }
            check_dflash_state_equal(bat_s[static_cast<size_t>(w)]->inkling2_dflash2->state,
                                     ref_s[static_cast<size_t>(w)]->inkling2_dflash2->state,
                                     "hetero {1,2,3,4}");
        }
    }

    // 3c. Mixed HistoryCopyDraft hits (lanes 0, 2) + DFlash2 drafting (lanes 1, 3) in one W=4 batch.
    {
        std::vector<std::unique_ptr<vf::Session>> bat_s, ref_s;
        std::array<uint32_t, 4> curs{};
        std::array<int32_t, 4> poss{};
        for (int w = 0; w < 4; ++w) {
            std::vector<uint32_t> prompt;
            if (w % 2 == 0) {
                // Repeating 12-token prefix {10..21} followed by {22..25} so HistoryCopy (kConfirmedPrefix=12) hits on tok0=21.
                prompt = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
                          10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
            } else {
                prompt = {static_cast<uint32_t>(30 + w), static_cast<uint32_t>(35 + w),
                          static_cast<uint32_t>(40 + w), static_cast<uint32_t>(45 + w),
                          static_cast<uint32_t>(50 + w), static_cast<uint32_t>(55 + w)};
            }
            bat_s.push_back(std::make_unique<vf::Session>(*model, 128));
            ref_s.push_back(std::make_unique<vf::Session>(*model, 128));
            bat_s.back()->attach_inkling2_dflash2(dflash);
            ref_s.back()->attach_inkling2_dflash2(dflash);
            CHECK(bat_s.back()->history_copy.has_value(), "history_copy should be active");
            uint32_t seed_b = 0, seed_r = 0;
            prefill_session_single(*bat_s.back(), prompt, &seed_b);
            prefill_session_single(*ref_s.back(), prompt, &seed_r);
            // For copy lanes, feed tok0=21 to complete the 12-token prefix {10..21}.
            curs[static_cast<size_t>(w)] = (w % 2 == 0) ? 21u : seed_b;
            poss[static_cast<size_t>(w)] = static_cast<int32_t>(prompt.size());
        }

        std::array<vf::DFlash2BatchLane, 4> blanes{};
        std::array<vf::DFlash2BatchStep, 4> bsteps{};
        for (int w = 0; w < 4; ++w) {
            blanes[static_cast<size_t>(w)] = {
                bat_s[static_cast<size_t>(w)].get(), curs[static_cast<size_t>(w)],
                poss[static_cast<size_t>(w)], 16, {},
            };
        }
        const uint64_t mix_commit_before = batch_commit_dispatch_counter().load(std::memory_order_relaxed);
        const uint64_t mix_propose_before = batch_propose_dispatch_counter().load(std::memory_order_relaxed);
        char err[256]{};
        CHECK(vf_text_dflash2_verify_inkling2_batch(
                  blanes.data(), 4, vf::precision::exact, bsteps.data(), err, sizeof(err)) == 0,
              "mixed HistoryCopy+DFlash2 batch failed: %s", err);
        CHECK(batch_commit_dispatch_counter().load(std::memory_order_relaxed) > mix_commit_before,
              "mixed HistoryCopy+DFlash2 W=4 must dispatch batch commit");
        CHECK(batch_propose_dispatch_counter().load(std::memory_order_relaxed) > mix_propose_before,
              "mixed HistoryCopy+DFlash2 W=4 (2 DFlash2 lanes) must dispatch batch propose");

        // Verify copy lanes hit HistoryCopy (verify_steps == 0) while non-copy lanes ran DFlash2 (verify_steps == 1).
        CHECK(bat_s[0]->inkling2_dflash2->stats.verify_steps == 0 &&
                  bat_s[0]->history_copy->stats.steps >= 1,
              "lane 0 must have taken HistoryCopy path");
        CHECK(bat_s[2]->inkling2_dflash2->stats.verify_steps == 0 &&
                  bat_s[2]->history_copy->stats.steps >= 1,
              "lane 2 must have taken HistoryCopy path");
        CHECK(bat_s[1]->inkling2_dflash2->stats.verify_steps == 1 &&
                  bat_s[1]->inkling2_dflash2->stats.propose_calls == 1,
              "lane 1 must have taken DFlash2 propose+verify path");
        CHECK(bat_s[3]->inkling2_dflash2->stats.verify_steps == 1 &&
                  bat_s[3]->inkling2_dflash2->stats.propose_calls == 1,
              "lane 3 must have taken DFlash2 propose+verify path");

        // Compare every lane against plain single-token decode at 0-ULP!
        for (int w = 0; w < 4; ++w) {
            uint32_t tok = curs[static_cast<size_t>(w)];
            int32_t p = poss[static_cast<size_t>(w)];
            for (uint32_t k = 0; k < bsteps[static_cast<size_t>(w)].count; ++k) {
                uint32_t nxt = 0;
                vf::DecodeLane dl{ref_s[static_cast<size_t>(w)].get(), tok, p + static_cast<int32_t>(k)};
                vf::decode_inkling2_lanes({&dl, 1}, {&nxt, 1}, {}, *model);
                CHECK(bsteps[static_cast<size_t>(w)].tokens[k] == nxt,
                      "mixed HistoryCopy lane %d token %u mismatch vs plain decode", w, k);
                tok = nxt;
            }
            check_dflash_state_equal(bat_s[static_cast<size_t>(w)]->inkling2_dflash2->state,
                                     ref_s[static_cast<size_t>(w)]->inkling2_dflash2->state,
                                     "mixed HistoryCopy DFlash2 state");
        }
    }

    std::cout << "[PASS] test_w2_to_w4_parity_hetero_accept_and_history_copy\n";
}

// 4. Transactional rollback on exception + cross-lane qNaN isolation.
void test_rollback_and_cross_lane_qnan_isolation() {
    const auto cfg = make_mini_inkling2_config(false);
    auto dflash = build_synthetic_dflash2(cfg, 2, 4, {0, 2, cfg.num_visits()}, 4002);
    auto model = make_vf_inkling2_model(cfg, dflash, 4001);

    // 4a. Driver exception rollback: throw inside lm_head_fn and verify DFlash2State cursors restored.
    {
        vf::Session s0(*model, 128), s1(*model, 128);
        s0.history_copy.reset();
        s1.history_copy.reset();
        s0.attach_inkling2_dflash2(dflash);
        s1.attach_inkling2_dflash2(dflash);
        uint32_t c0 = 0, c1 = 0;
        prefill_session_single(s0, {3, 5, 7, 9}, &c0);
        prefill_session_single(s1, {4, 6, 8, 10}, &c1);

        const auto before0_wc = s0.inkling2_dflash2->state.write_cursor;
        const auto before0_vc = s0.inkling2_dflash2->state.valid_count;
        const auto before0_np = s0.inkling2_dflash2->state.next_pos;
        const auto before0_rp = s0.inkling2_dflash2->state.ring_positions;
        const auto before1_wc = s1.inkling2_dflash2->state.write_cursor;
        const auto before1_vc = s1.inkling2_dflash2->state.valid_count;
        const auto before1_np = s1.inkling2_dflash2->state.next_pos;
        const auto before1_rp = s1.inkling2_dflash2->state.ring_positions;

        std::mt19937 rng(4099);
        std::vector<Array> fake_taps0 = {
            rand_bf16({2, cfg.hidden_size}, rng, 0.1f),
            rand_bf16({2, cfg.hidden_size}, rng, 0.1f),
            rand_bf16({2, cfg.hidden_size}, rng, 0.1f),
        };
        std::vector<Array> fake_taps1 = {
            rand_bf16({2, cfg.hidden_size}, rng, 0.1f),
            rand_bf16({2, cfg.hidden_size}, rng, 0.1f),
            rand_bf16({2, cfg.hidden_size}, rng, 0.1f),
        };
        std::array<vf::Inkling2DFlash2BatchDriver::LaneInput, 2> ins{{
            {&s0.inkling2_dflash2->state, fake_taps0, 2, 0, 4, c0, 16, false, false, true, true},
            {&s1.inkling2_dflash2->state, fake_taps1, 2, 0, 4, c1, 16, false, false, true, true},
        }};
        vf::Inkling2DFlash2BatchDriver driver(*dflash);
        std::vector<Array> deferred;
        bool threw = false;
        try {
            (void)driver.commit_and_propose(
                ins,
                [&](std::span<const int32_t> ids) { return embed_tokens_norm(*model->inkling2, ids); },
                [&](const Array&) -> Array { throw std::runtime_error("injected lm_head failure"); },
                deferred, true);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "driver must propagate injected lm_head exception");
        CHECK(s0.inkling2_dflash2->state.write_cursor == before0_wc &&
                  s0.inkling2_dflash2->state.valid_count == before0_vc &&
                  s0.inkling2_dflash2->state.next_pos == before0_np &&
                  s0.inkling2_dflash2->state.ring_positions == before0_rp,
              "lane 0 DFlash2State cursor was not rolled back");
        CHECK(s1.inkling2_dflash2->state.write_cursor == before1_wc &&
                  s1.inkling2_dflash2->state.valid_count == before1_vc &&
                  s1.inkling2_dflash2->state.next_pos == before1_np &&
                  s1.inkling2_dflash2->state.ring_positions == before1_rp,
              "lane 1 DFlash2State cursor was not rolled back");

        // Also verify successful commit_and_propose increments BatchStats counters.
        vf::Inkling2DFlash2BatchDriver::BatchStats bstats{};
        auto ok_out = driver.commit_and_propose(
            ins,
            [&](std::span<const int32_t> ids) { return embed_tokens_norm(*model->inkling2, ids); },
            [&](const Array& h) { return compute_raw_logits(h, *model->inkling2, true); },
            deferred, true, &bstats);
        CHECK(bstats.commit_batch_calls == 1 && bstats.propose_batch_calls == 1 && bstats.lm_head_calls >= 1,
              "BatchStats must record commit/propose/lm_head batch dispatches");
        CHECK(ok_out[0].proposed_by_dflash && ok_out[1].proposed_by_dflash,
              "BatchDriver must propose for both lanes");
    }

    // 4a-2. verify_inkling2_dflash2_lanes rollback when !lane_keep_draft_active on lane 0:
    // lane 0 reaches max_position_embeddings (lane_keep_draft_active=false), while lane 1 triggers
    // an exception in driver.commit_and_propose (captured_taps slot count mismatch); verify lane 0's
    // external_taps_, valid flag, and position are all rolled back cleanly without half-committed teardown.
    {
        auto tight_cfg = make_mini_inkling2_config(false);
        tight_cfg.max_position_embeddings = 16;
        auto tight_df = build_synthetic_dflash2(tight_cfg, 2, 4, {0, 2, tight_cfg.num_visits()}, 4102);
        auto tight_model = make_vf_inkling2_model(tight_cfg, tight_df, 4101);
        vf::Session s0(*tight_model, 16), s1(*tight_model, 16);
        s0.history_copy.reset();
        s1.history_copy.reset();
        s0.attach_inkling2_dflash2(tight_df);
        s1.attach_inkling2_dflash2(tight_df);
        // Prefill s0 to position 14 so position + block_size (14+4=18 > 16) forces rows<2 and
        // lane_keep_draft_active[0] = false, while s0 still has valid external_taps_ before the call.
        std::vector<uint32_t> p0(14);
        for (size_t i = 0; i < p0.size(); ++i) p0[i] = static_cast<uint32_t>((i + 3) % 80 + 1);
        uint32_t c0 = 0, c1 = 0;
        prefill_session_single(s0, p0, &c0);
        prefill_session_single(s1, {3, 5, 7, 9}, &c1);
        // Corrupt s1's external tap spec so forward_mtp_verify_batch captures 1 tap while DFlash2 expects 3,
        // causing driver.commit_and_propose to throw after Phase 3 prep.
        s1.inkling2->set_external_taps({{0}, 64});
        s0.inkling2->set_external_taps({{0}, 64});
        const int32_t s0_pos_before = s0.inkling2->position();
        const int32_t s1_pos_before = s1.inkling2->position();

        std::array<vf::DFlash2BatchLane, 2> blanes{{{&s0, c0, s0_pos_before, 2, {}}, {&s1, c1, s1_pos_before, 4, {}}}};
        std::array<vf::DFlash2BatchStep, 2> bsteps{};
        char err[256]{};
        CHECK(vf_text_dflash2_verify_inkling2_batch(
                  blanes.data(), 2, vf::precision::exact, bsteps.data(), err, sizeof(err)) != 0,
              "mismatched tap count in commit_and_propose must fail and roll back");
        CHECK(s0.inkling2->has_external_taps(),
              "lane 0 external_taps_ must NOT be cleared when commit_and_propose throws");
        CHECK(s0.inkling2_dflash2->valid && s0.inkling2->position() == s0_pos_before,
              "lane 0 must roll back position and valid state cleanly");
        CHECK(s1.inkling2_dflash2->valid && s1.inkling2->position() == s1_pos_before,
              "lane 1 must roll back position and valid state cleanly");
    }

    // 4b. Cross-lane qNaN isolation: poison lane 1 SConv state, verify lanes 0, 2, 3 commit cleanly at 0-ULP.
    {
        std::vector<std::unique_ptr<vf::Session>> bat_s, ref_s;
        std::array<uint32_t, 4> curs{};
        for (int w = 0; w < 4; ++w) {
            std::vector<uint32_t> prompt = {
                static_cast<uint32_t>(5 + w), static_cast<uint32_t>(11 + w),
                static_cast<uint32_t>(17 + w), static_cast<uint32_t>(23 + w),
            };
            bat_s.push_back(std::make_unique<vf::Session>(*model, 128));
            ref_s.push_back(std::make_unique<vf::Session>(*model, 128));
            bat_s.back()->history_copy.reset();
            ref_s.back()->history_copy.reset();
            bat_s.back()->attach_inkling2_dflash2(dflash);
            ref_s.back()->attach_inkling2_dflash2(dflash);
            prefill_session_single(*bat_s.back(), prompt, &curs[static_cast<size_t>(w)]);
            uint32_t rc = 0;
            prefill_session_single(*ref_s.back(), prompt, &rc);
            bat_s.back()->inkling2_dflash2->maybe_prepropose(
                *model->inkling2, bat_s.back()->history_copy, curs[static_cast<size_t>(w)], 4, {});
            ref_s.back()->inkling2_dflash2->maybe_prepropose(
                *model->inkling2, ref_s.back()->history_copy, rc, 4, {});
        }
        // Poison lane 1's visit 0 SConv state with qNaN.
        auto& conv1 = bat_s[1]->inkling2->sconv_state(0);
        conv1.attn_conv = mx::full(conv1.attn_conv.shape(), std::numeric_limits<float>::quiet_NaN(),
                                   conv1.attn_conv.dtype());
        mx::eval(conv1.attn_conv);

        std::array<vf::DFlash2BatchLane, 4> blanes{};
        std::array<vf::DFlash2BatchStep, 4> bsteps{};
        for (int w = 0; w < 4; ++w) {
            blanes[static_cast<size_t>(w)] = {
                bat_s[static_cast<size_t>(w)].get(), curs[static_cast<size_t>(w)], 4, 16, {},
            };
        }
        char err[256]{};
        CHECK(vf_text_dflash2_verify_inkling2_batch(
                  blanes.data(), 4, vf::precision::exact, bsteps.data(), err, sizeof(err)) == 0,
              "qNaN isolation batch failed: %s", err);
        CHECK(bsteps[1].nonfinite && bsteps[1].count == 0 && !bat_s[1]->inkling2_dflash2->valid,
              "poisoned lane 1 must report nonfinite and invalidate");
        for (int w : {0, 2, 3}) {
            CHECK(!bsteps[static_cast<size_t>(w)].nonfinite && bsteps[static_cast<size_t>(w)].count >= 1,
                  "clean lane %d must commit cleanly alongside poisoned lane 1", w);
            std::vector<uint32_t> rcom;
            ref_s[static_cast<size_t>(w)]->inkling2_dflash2->verify_step(
                *model->inkling2, *ref_s[static_cast<size_t>(w)]->inkling2,
                ref_s[static_cast<size_t>(w)]->history_copy,
                curs[static_cast<size_t>(w)], 4, 16, ref_s[static_cast<size_t>(w)]->context_len, {}, rcom);
            CHECK(bsteps[static_cast<size_t>(w)].count == rcom.size(),
                  "clean lane %d count contaminated by lane 1 NaN", w);
            for (size_t k = 0; k < rcom.size(); ++k) {
                CHECK(bsteps[static_cast<size_t>(w)].tokens[k] == rcom[k],
                      "clean lane %d token %zu contaminated by lane 1 NaN", w, k);
            }
            check_dflash_state_equal(bat_s[static_cast<size_t>(w)]->inkling2_dflash2->state,
                                     ref_s[static_cast<size_t>(w)]->inkling2_dflash2->state,
                                     "qNaN clean lane");
        }
    }

    std::cout << "[PASS] test_rollback_and_cross_lane_qnan_isolation\n";
}

// 5. W=1, invalid args, ENV=0 control switch, and CPU device guard.
void test_w1_invalid_args_env0_and_cpu() {
    const auto cfg = make_mini_inkling2_config(false);
    auto dflash = build_synthetic_dflash2(cfg, 2, 4, {0, 2, cfg.num_visits()}, 5002);
    auto model = make_vf_inkling2_model(cfg, dflash, 5001);

    // 5a. W=1 via batch FFI matches verify_step at 0-ULP.
    {
        vf::Session s_bat(*model, 128), s_ref(*model, 128);
        s_bat.history_copy.reset();
        s_ref.history_copy.reset();
        s_bat.attach_inkling2_dflash2(dflash);
        s_ref.attach_inkling2_dflash2(dflash);
        uint32_t cb = 0, cr = 0;
        prefill_session_single(s_bat, {3, 7, 11, 15}, &cb);
        prefill_session_single(s_ref, {3, 7, 11, 15}, &cr);
        vf::DFlash2BatchLane lane{&s_bat, cb, 4, 16, {}};
        vf::DFlash2BatchStep step{};
        char err[256]{};
        const uint64_t w1_commit_before = batch_commit_dispatch_counter().load(std::memory_order_relaxed);
        const uint64_t w1_propose_before = batch_propose_dispatch_counter().load(std::memory_order_relaxed);
        CHECK(vf_text_dflash2_verify_inkling2_batch(&lane, 1, vf::precision::exact, &step, err, sizeof(err)) == 0,
              "W=1 batch FFI failed: %s", err);
        CHECK(batch_commit_dispatch_counter().load(std::memory_order_relaxed) == w1_commit_before,
              "W=1 must NOT dispatch batch commit");
        CHECK(batch_propose_dispatch_counter().load(std::memory_order_relaxed) == w1_propose_before,
              "W=1 must NOT dispatch batch propose");
        std::vector<uint32_t> rcom;
        s_ref.inkling2_dflash2->verify_step(
            *model->inkling2, *s_ref.inkling2, s_ref.history_copy, cr, 4, 16, s_ref.context_len, {}, rcom);
        CHECK(!step.nonfinite && step.count == rcom.size(), "W=1 count mismatch");
        for (size_t k = 0; k < rcom.size(); ++k) {
            CHECK(step.tokens[k] == rcom[k], "W=1 token %zu mismatch", k);
        }
        check_dflash_state_equal(s_bat.inkling2_dflash2->state, s_ref.inkling2_dflash2->state, "W=1");
    }

    // 5b. ENV=0 control switch (VESPERFORGE_INKLING2_DFLASH2_BATCH=0 & VESPERFORGE_DFLASH2_BATCH_PROPOSE=0).
    {
        struct EnvRestore {
            const char* key;
            std::string prev;
            bool had = false;
            EnvRestore(const char* k, const char* val) : key(k) {
                if (const char* old = std::getenv(k)) {
                    had = true;
                    prev = old;
                }
                setenv(k, val, 1);
            }
            ~EnvRestore() {
                if (had) setenv(key, prev.c_str(), 1);
                else unsetenv(key);
            }
        };
        for (const char* env_key : {"VESPERFORGE_INKLING2_DFLASH2_BATCH", "VESPERFORGE_DFLASH2_BATCH_PROPOSE"}) {
            vf::Session b0(*model, 128), b1(*model, 128), r0(*model, 128), r1(*model, 128);
            b0.history_copy.reset(); b1.history_copy.reset();
            r0.history_copy.reset(); r1.history_copy.reset();
            b0.attach_inkling2_dflash2(dflash); b1.attach_inkling2_dflash2(dflash);
            r0.attach_inkling2_dflash2(dflash); r1.attach_inkling2_dflash2(dflash);
            uint32_t cb0 = 0, cb1 = 0, cr0 = 0, cr1 = 0;
            prefill_session_single(b0, {5, 9, 13, 17}, &cb0);
            prefill_session_single(b1, {6, 10, 14, 18}, &cb1);
            prefill_session_single(r0, {5, 9, 13, 17}, &cr0);
            prefill_session_single(r1, {6, 10, 14, 18}, &cr1);

            std::array<vf::DFlash2BatchLane, 2> blanes{{{&b0, cb0, 4, 16, {}}, {&b1, cb1, 4, 16, {}}}};
            std::array<vf::DFlash2BatchStep, 2> bsteps{};
            std::array<vf::DFlash2BatchLane, 2> rlanes{{{&r0, cr0, 4, 16, {}}, {&r1, cr1, 4, 16, {}}}};
            std::array<vf::DFlash2BatchStep, 2> rsteps{};
            char err[256]{};
            const uint64_t env1_commit_before = batch_commit_dispatch_counter().load(std::memory_order_relaxed);
            const uint64_t env1_propose_before = batch_propose_dispatch_counter().load(std::memory_order_relaxed);
            CHECK(vf_text_dflash2_verify_inkling2_batch(
                      rlanes.data(), 2, vf::precision::exact, rsteps.data(), err, sizeof(err)) == 0,
                  "ENV=1 failed: %s", err);
            CHECK(batch_commit_dispatch_counter().load(std::memory_order_relaxed) > env1_commit_before,
                  "ENV=1 W=2 must dispatch batch commit");
            CHECK(batch_propose_dispatch_counter().load(std::memory_order_relaxed) > env1_propose_before,
                  "ENV=1 W=2 must dispatch batch propose");
            {
                EnvRestore guard(env_key, "0");
                const uint64_t env0_commit_before = batch_commit_dispatch_counter().load(std::memory_order_relaxed);
                const uint64_t env0_propose_before = batch_propose_dispatch_counter().load(std::memory_order_relaxed);
                CHECK(vf_text_dflash2_verify_inkling2_batch(
                          blanes.data(), 2, vf::precision::exact, bsteps.data(), err, sizeof(err)) == 0,
                      "%s=0 failed: %s", env_key, err);
                CHECK(batch_commit_dispatch_counter().load(std::memory_order_relaxed) == env0_commit_before,
                      "%s=0 must NOT dispatch batch commit", env_key);
                CHECK(batch_propose_dispatch_counter().load(std::memory_order_relaxed) == env0_propose_before,
                      "%s=0 must NOT dispatch batch propose", env_key);
            }
            for (int w = 0; w < 2; ++w) {
                CHECK(bsteps[static_cast<size_t>(w)].count == rsteps[static_cast<size_t>(w)].count,
                      "%s=0 lane %d count mismatch", env_key, w);
                for (uint32_t k = 0; k < bsteps[static_cast<size_t>(w)].count; ++k) {
                    CHECK(bsteps[static_cast<size_t>(w)].tokens[k] == rsteps[static_cast<size_t>(w)].tokens[k],
                          "%s=0 lane %d token %u mismatch", env_key, w, k);
                }
            }
            check_dflash_state_equal(b0.inkling2_dflash2->state, r0.inkling2_dflash2->state, env_key);
            check_dflash_state_equal(b1.inkling2_dflash2->state, r1.inkling2_dflash2->state, env_key);
        }
    }

    // 5c. Invalid arguments & CPU guard.
    {
        vf::Session neg(*model, 128);
        neg.attach_inkling2_dflash2(dflash);
        uint32_t cur = 0;
        prefill_session_single(neg, {3, 5, 7, 9}, &cur);
        vf::DFlash2BatchStep steps[5]{};
        char err[256]{};

        CHECK(vf_text_dflash2_verify_inkling2_batch(nullptr, 0, vf::precision::exact, steps, err, sizeof(err)) != 0,
              "count==0 must be rejected");
        vf::DFlash2BatchLane five[5] = {
            {&neg, cur, 4, 8, {}}, {&neg, cur, 4, 8, {}}, {&neg, cur, 4, 8, {}},
            {&neg, cur, 4, 8, {}}, {&neg, cur, 4, 8, {}},
        };
        CHECK(vf_text_dflash2_verify_inkling2_batch(five, 5, vf::precision::exact, steps, err, sizeof(err)) != 0,
              "count==5 must be rejected");
        vf::DFlash2BatchLane dup[2] = {{&neg, cur, 4, 8, {}}, {&neg, cur, 4, 8, {}}};
        CHECK(vf_text_dflash2_verify_inkling2_batch(dup, 2, vf::precision::exact, steps, err, sizeof(err)) != 0,
              "duplicate session must be rejected");
        vf::DFlash2BatchLane bad_pos{&neg, cur, -1, 8, {}};
        CHECK(vf_text_dflash2_verify_inkling2_batch(&bad_pos, 1, vf::precision::exact, steps, err, sizeof(err)) != 0,
              "negative position must be rejected");
        vf::DFlash2BatchLane wrong_pos{&neg, cur, 99, 8, {}};
        CHECK(vf_text_dflash2_verify_inkling2_batch(&wrong_pos, 1, vf::precision::exact, steps, err, sizeof(err)) != 0,
              "mismatched position must be rejected");
        vf::DFlash2BatchLane bad_tok{&neg, static_cast<uint32_t>(cfg.unpadded_vocab_size), 4, 8, {}};
        CHECK(vf_text_dflash2_verify_inkling2_batch(&bad_tok, 1, vf::precision::exact, steps, err, sizeof(err)) != 0,
              "tok0 >= valid_vocab must be rejected");
        vf::DFlash2BatchLane bad_bud{&neg, cur, 4, 1, {}};
        CHECK(vf_text_dflash2_verify_inkling2_batch(&bad_bud, 1, vf::precision::exact, steps, err, sizeof(err)) != 0,
              "remaining_budget < 2 must be rejected");
        vf::sampling::Params sampled{};
        sampled.temperature = 0.7f;
        vf::DFlash2BatchLane bad_temp{&neg, cur, 4, 8, sampled};
        CHECK(vf_text_dflash2_verify_inkling2_batch(&bad_temp, 1, vf::precision::exact, steps, err, sizeof(err)) != 0,
              "temperature > 0 must be rejected");
        vf::DFlash2BatchLane good{&neg, cur, 4, 8, {}};
        CHECK(vf_text_dflash2_verify_inkling2_batch(&good, 1, vf::precision::c_verify_nax_qmv, steps, err, sizeof(err)) != 0,
              "unsupported non-exact plan c_verify_nax_qmv must be rejected");
        CHECK(vf_text_dflash2_verify_inkling2_batch(&good, 1, vf::dflash2_nax_verify, steps, err, sizeof(err)) != 0,
              "unsupported non-exact plan dflash2_nax_verify must be rejected");

        // Non-Inkling model session must be rejected.
        auto non_ink_model = std::make_unique<vf::Model>(false, false);
        vf::Session non_ink_sess(*non_ink_model, 128);
        vf::DFlash2BatchLane non_ink_lane{&non_ink_sess, 1, 0, 8, {}};
        CHECK(vf_text_dflash2_verify_inkling2_batch(&non_ink_lane, 1, vf::precision::exact, steps, err, sizeof(err)) != 0,
              "non-Inkling model must be rejected");

        // Inkling-2 model without DFlash2 draft loaded must be rejected.
        auto no_draft_model = make_vf_inkling2_model(cfg, nullptr, 5099);
        vf::Session no_draft_sess(*no_draft_model, 128);
        vf::DFlash2BatchLane no_draft_lane{&no_draft_sess, 1, 0, 8, {}};
        CHECK(vf_text_dflash2_verify_inkling2_batch(&no_draft_lane, 1, vf::precision::exact, steps, err, sizeof(err)) != 0,
              "Inkling-2 without loaded DFlash2 draft must be rejected");

        // Invalidated Inkling-2 DFlash2 session must be rejected.
        vf::Session inv_sess(*model, 128);
        inv_sess.attach_inkling2_dflash2(dflash);
        uint32_t inv_cur = 0;
        prefill_session_single(inv_sess, {3, 5, 7, 9}, &inv_cur);
        inv_sess.inkling2_dflash2->invalidate();
        vf::DFlash2BatchLane inv_lane{&inv_sess, inv_cur, 4, 8, {}};
        CHECK(vf_text_dflash2_verify_inkling2_batch(&inv_lane, 1, vf::precision::exact, steps, err, sizeof(err)) != 0,
              "invalidated DFlash2 session must be rejected");

        struct DeviceRestore {
            mx::Device prev = mx::default_device();
            ~DeviceRestore() { mx::set_default_device(prev); }
        } dev_guard;
        mx::set_default_device(mx::Device::cpu);
        CHECK(vf_text_dflash2_verify_inkling2_batch(&good, 1, vf::precision::exact, steps, err, sizeof(err)) != 0,
              "CPU device must be rejected");
    }

    std::cout << "[PASS] test_w1_invalid_args_env0_and_cpu\n";
}

// 6. SWA verify batch mechanical gates: 4B-offset 1D slice, cross-lane qNaN isolation, ENV=0/CPU/prewarm,
// variable-length 0-ULP parity across split and ring-wrap boundaries, and invalid args.
void test_swa_verify_batch_mechanical_gates() {
    auto make_4b_offset_bf16 = [](const Array& src) -> Array {
        Array flat = mx::reshape(mx::contiguous(src), {static_cast<int>(src.size())});
        mx::eval(flat);
        Array pad = mx::zeros({2}, mx::bfloat16);
        Array backing = mx::concatenate({pad, flat}, 0);
        mx::eval(backing);
        Array sliced = mx::slice(backing, {2}, {2 + static_cast<int>(src.size())});
        mx::eval(sliced);
        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(backing.data<uint8_t>());
        const uintptr_t slice_addr = reinterpret_cast<uintptr_t>(sliced.data<uint8_t>());
        CHECK(slice_addr - base_addr == 4u && (slice_addr % 16u) == 4u,
              "4B 1D slice invariant violated: diff=%zu mod16=%zu",
              static_cast<size_t>(slice_addr - base_addr), static_cast<size_t>(slice_addr % 16u));
        Array view = mx::reshape(sliced, src.shape());
        mx::eval(view);
        CHECK(reinterpret_cast<uintptr_t>(view.data<uint8_t>()) == slice_addr,
              "reshaped 4B 1D slice must preserve 4B offset");
        return view;
    };

    // 6a. Variable-length 0-ULP parity (HEAD_DIM in {32, 128}, single-split & multi-split, ring wrap)
    //     + true 4B 1D slice alignment check (offset==4u && uintptr_t%16u==4u) on q/r/sink/rel/k/v.
    for (int head_dim : {32, 128}) {
        const int num_kv = 2;
        const int gqa = 3;
        const int num_q = num_kv * gqa;
        const int d_rel = 16;
        const int rel_extent = 32;
        const int window_size = 1040;
        const int ring_slack = 16;
        const int ring_cap = window_size + ring_slack;

        struct CaseSpec {
            const char* name;
            std::vector<int> lens;
            std::vector<int> starts;
            bool test_4b_slice;
        };
        const std::vector<CaseSpec> cases = {
            {"1split_w2_hetero", {1, 3}, {12, 40}, true},
            {"1split_w4_max16", {4, 4, 4, 4}, {8, 24, 60, 120}, false},
            {"multisplit_w3_cross256", {4, 1, 3}, {254, 511, 20}, true},
            {"multisplit_w4_wrap", {1, 2, 3, 4}, {10, 260, 600, 1100}, false},
            {"multisplit_w2_8plus8", {8, 8}, {252, 1080}, false},
        };

        std::mt19937 rng(static_cast<uint32_t>(8100 + head_dim));
        const Array rel_proj_t = rand_bf16({rel_extent, d_rel}, rng, 0.2f);
        mx::eval(rel_proj_t);

        for (const auto& cs : cases) {
            const int b = static_cast<int>(cs.lens.size());
            std::vector<int> ends{0};
            for (int len : cs.lens) ends.push_back(ends.back() + len);
            const int total_q = ends.back();

            std::vector<SwaRingKvCache> caches;
            caches.reserve(static_cast<size_t>(b));
            std::vector<const SwaRingKvCache*> ring_ptrs;
            ring_ptrs.reserve(static_cast<size_t>(b));

            const Array q_all = rand_bf16({total_q, num_q, head_dim}, rng, 0.25f);
            const Array r_all = rand_bf16({total_q, num_q, d_rel}, rng, 0.25f);
            const Array sink_all = rand_bf16({total_q, num_q}, rng, 0.25f);
            mx::eval({q_all, r_all, sink_all});

            std::vector<Array> refs;
            refs.reserve(static_cast<size_t>(b));
            for (int i = 0; i < b; ++i) {
                caches.emplace_back(num_kv, head_dim, window_size, ring_slack);
                auto& cache = caches.back();
                const int total_rows = cs.starts[static_cast<size_t>(i)] + cs.lens[static_cast<size_t>(i)];
                // Populate ring in chunks so wrap-around matches real session writes.
                int pos = 0;
                while (pos < total_rows) {
                    const int step = std::min(ring_cap, total_rows - pos);
                    cache.append(rand_bf16({step, num_kv, head_dim}, rng, 0.25f),
                                 rand_bf16({step, num_kv, head_dim}, rng, 0.25f));
                    pos += step;
                }
                mx::eval({cache.raw_k(), cache.raw_v()});
                ring_ptrs.push_back(&cache);

                const int s0 = ends[static_cast<size_t>(i)];
                const int s1 = ends[static_cast<size_t>(i + 1)];
                refs.push_back(inkling2_swa_attention_decode(
                    mx::slice(q_all, {s0, 0, 0}, {s1, num_q, head_dim}),
                    mx::slice(r_all, {s0, 0, 0}, {s1, num_q, d_rel}),
                    mx::slice(sink_all, {s0, 0}, {s1, num_q}),
                    rel_proj_t, cache, cs.starts[static_cast<size_t>(i)],
                    window_size, rel_extent, head_dim, d_rel));
            }
            const Array ref_all = mx::concatenate(refs, 0);
            const uint64_t before = swa_verify_batch_dispatch_counter().load(std::memory_order_relaxed);
            const Array got_all = inkling2_swa_attention_verify_batch(
                q_all, r_all, sink_all, rel_proj_t, ring_ptrs, cs.starts, ends,
                window_size, rel_extent, head_dim, d_rel);
            CHECK(swa_verify_batch_dispatch_counter().load(std::memory_order_relaxed) == before + 1,
                  "verify batch counter did not increment for %s hd=%d", cs.name, head_dim);
            CHECK(bits_equal(got_all, ref_all),
                  "0-ULP mismatch for %s hd=%d", cs.name, head_dim);

            if (cs.test_4b_slice) {
                const Array q_4b = make_4b_offset_bf16(q_all);
                const Array r_4b = make_4b_offset_bf16(r_all);
                const Array sink_4b = make_4b_offset_bf16(sink_all);
                const Array rel_4b = make_4b_offset_bf16(rel_proj_t);
                const Array got_4b_q = inkling2_swa_attention_verify_batch(
                    q_4b, r_4b, sink_4b, rel_4b, ring_ptrs, cs.starts, ends,
                    window_size, rel_extent, head_dim, d_rel);
                CHECK(bits_equal(got_4b_q, ref_all),
                      "4B 1D slice q/r/sink/rel 0-ULP mismatch for %s hd=%d", cs.name, head_dim);

                // Also exercise 4B-offset k0..k3 and v0..v3 directly through pass1 metal kernel.
                std::array<Array, 4> k_4b = {
                    make_4b_offset_bf16(caches[0].raw_k()), make_4b_offset_bf16(caches[0].raw_k()),
                    make_4b_offset_bf16(caches[0].raw_k()), make_4b_offset_bf16(caches[0].raw_k()),
                };
                std::array<Array, 4> v_4b = {
                    make_4b_offset_bf16(caches[0].raw_v()), make_4b_offset_bf16(caches[0].raw_v()),
                    make_4b_offset_bf16(caches[0].raw_v()), make_4b_offset_bf16(caches[0].raw_v()),
                };
                std::vector<int32_t> meta(static_cast<size_t>(total_q) * 4, 0);
                int max_splits = 1;
                for (int i = 0; i < b; ++i) {
                    k_4b[static_cast<size_t>(i)] = make_4b_offset_bf16(caches[static_cast<size_t>(i)].raw_k());
                    v_4b[static_cast<size_t>(i)] = make_4b_offset_bf16(caches[static_cast<size_t>(i)].raw_v());
                    for (int qr = ends[static_cast<size_t>(i)]; qr < ends[static_cast<size_t>(i + 1)]; ++qr) {
                        const int p_q = cs.starts[static_cast<size_t>(i)] + (qr - ends[static_cast<size_t>(i)]);
                        const int min_k = std::max(0, p_q - window_size + 1);
                        const int base_blk = min_k / kDecodeSplitBlockK;
                        const int end_blk = p_q / kDecodeSplitBlockK;
                        const int base_pos = base_blk * kDecodeSplitBlockK;
                        meta[static_cast<size_t>(qr) * 4 + 0] = i;
                        meta[static_cast<size_t>(qr) * 4 + 1] = p_q;
                        meta[static_cast<size_t>(qr) * 4 + 2] = base_pos;
                        meta[static_cast<size_t>(qr) * 4 + 3] = p_q - base_pos + 1;
                        max_splits = std::max(max_splits, end_blk - base_blk + 1);
                    }
                }
                Array row_meta(meta.data(), {total_q * 4}, mx::int32);
                Array got_4b_all(0.0f);
                if (max_splits == 1) {
                    got_4b_all = attn_decode_detail::decode_swa_verify_batch_pass1_metal(
                        q_4b, r_4b, sink_4b, rel_4b, k_4b, v_4b, row_meta, total_q,
                        ring_cap, window_size, rel_extent, 1, head_dim, d_rel, gqa, true)[3];
                } else {
                    auto p1 = attn_decode_detail::decode_swa_verify_batch_pass1_metal(
                        q_4b, r_4b, sink_4b, rel_4b, k_4b, v_4b, row_meta, total_q,
                        ring_cap, window_size, rel_extent, max_splits, head_dim, d_rel, gqa, false);
                    got_4b_all = attn_decode_detail::decode_split_pass2_metal(
                        p1[0], p1[1], p1[2], sink_4b, max_splits, total_q, num_q, head_dim, true);
                }
                CHECK(bits_equal(got_4b_all, ref_all),
                      "4B 1D slice k/v 0-ULP mismatch for %s hd=%d", cs.name, head_dim);
            }
        }
    }

    // 6b. Row/lane qNaN isolation on kernel directly (both 1-split and multi-split).
    for (int base_offset : {16, 600}) {
        const int num_kv = 2, num_q = 6, head_dim = 128, d_rel = 16, rel_extent = 32;
        const int window_size = 1040, ring_slack = 16;
        const std::vector<int> lens = {2, 4, 1, 3};
        const std::vector<int> ends = {0, 2, 6, 7, 10};
        const std::vector<int> starts = {base_offset, base_offset + 5, base_offset + 12, base_offset + 20};
        std::mt19937 rng(static_cast<uint32_t>(8300 + base_offset));
        const Array rel_proj_t = rand_bf16({rel_extent, d_rel}, rng, 0.2f);
        Array q_all = rand_bf16({10, num_q, head_dim}, rng, 0.25f);
        Array r_all = rand_bf16({10, num_q, d_rel}, rng, 0.25f);
        Array sink_all = rand_bf16({10, num_q}, rng, 0.25f);
        // Poison lane 1 rows [2..6) with qNaN.
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        q_all = mx::slice_update(q_all, mx::full({4, num_q, head_dim}, qnan, mx::bfloat16),
                                 {2, 0, 0}, {6, num_q, head_dim});
        r_all = mx::slice_update(r_all, mx::full({4, num_q, d_rel}, qnan, mx::bfloat16),
                                 {2, 0, 0}, {6, num_q, d_rel});
        sink_all = mx::slice_update(sink_all, mx::full({4, num_q}, qnan, mx::bfloat16),
                                    {2, 0}, {6, num_q});
        mx::eval({q_all, r_all, sink_all, rel_proj_t});

        std::vector<SwaRingKvCache> caches;
        caches.reserve(4);
        std::vector<const SwaRingKvCache*> ptrs;
        for (int i = 0; i < 4; ++i) {
            caches.emplace_back(num_kv, head_dim, window_size, ring_slack);
            const int n = starts[static_cast<size_t>(i)] + lens[static_cast<size_t>(i)];
            if (i == 1) {
                caches.back().append(mx::full({n, num_kv, head_dim}, qnan, mx::bfloat16),
                                     mx::full({n, num_kv, head_dim}, qnan, mx::bfloat16));
            } else {
                caches.back().append(rand_bf16({n, num_kv, head_dim}, rng, 0.25f),
                                     rand_bf16({n, num_kv, head_dim}, rng, 0.25f));
            }
            mx::eval({caches.back().raw_k(), caches.back().raw_v()});
            ptrs.push_back(&caches.back());
        }
        const Array got = inkling2_swa_attention_verify_batch(
            q_all, r_all, sink_all, rel_proj_t, ptrs, starts, ends,
            window_size, rel_extent, head_dim, d_rel);
        // Lane 1 must be nonfinite; lanes 0, 2, 3 must match single-lane decode at 0-ULP.
        const Array lane1_finite = mx::all(mx::isfinite(mx::slice(got, {2, 0, 0}, {6, num_q, head_dim})));
        mx::eval(lane1_finite);
        CHECK(!lane1_finite.item<bool>(), "poisoned lane 1 must contain NaN (base=%d)", base_offset);
        for (int i : {0, 2, 3}) {
            const int s0 = ends[static_cast<size_t>(i)];
            const int s1 = ends[static_cast<size_t>(i + 1)];
            const Array ref = inkling2_swa_attention_decode(
                mx::slice(q_all, {s0, 0, 0}, {s1, num_q, head_dim}),
                mx::slice(r_all, {s0, 0, 0}, {s1, num_q, d_rel}),
                mx::slice(sink_all, {s0, 0}, {s1, num_q}),
                rel_proj_t, caches[static_cast<size_t>(i)], starts[static_cast<size_t>(i)],
                window_size, rel_extent, head_dim, d_rel);
            CHECK(bits_equal(mx::slice(got, {s0, 0, 0}, {s1, num_q, head_dim}), ref),
                  "clean lane %d contaminated by lane 1 qNaN (base=%d)", i, base_offset);
        }
    }

    // 6c. ENV=0 control switch, CPU guard, prewarm, W=1 delegation, and invalid arguments.
    {
        const auto cfg = make_mini_inkling2_config(false);
        auto dflash = build_synthetic_dflash2(cfg, 2, 4, {0, 2, cfg.num_visits()}, 8402);
        auto model = make_vf_inkling2_model(cfg, dflash, 8401);

        // Prewarm restores dispatch counter cleanly.
        const uint64_t pw_before = swa_verify_batch_dispatch_counter().load(std::memory_order_relaxed);
        prewarm_decode(*model->inkling2);
        CHECK(swa_verify_batch_dispatch_counter().load(std::memory_order_relaxed) == pw_before,
              "prewarm_decode must restore swa_verify_batch_dispatch_counter");

        // ENV=1 vs VESPERFORGE_INKLING2_SWA_VERIFY_BATCH=0 end-to-end 0-ULP parity.
        struct EnvRestore {
            const char* key;
            std::string prev;
            bool had = false;
            EnvRestore(const char* k, const char* val) : key(k) {
                if (const char* old = std::getenv(k)) {
                    had = true;
                    prev = old;
                }
                setenv(k, val, 1);
            }
            ~EnvRestore() {
                if (had) setenv(key, prev.c_str(), 1);
                else unsetenv(key);
            }
        };

        vf::Session b0(*model, 128), b1(*model, 128), r0(*model, 128), r1(*model, 128);
        b0.history_copy.reset(); b1.history_copy.reset();
        r0.history_copy.reset(); r1.history_copy.reset();
        b0.attach_inkling2_dflash2(dflash); b1.attach_inkling2_dflash2(dflash);
        r0.attach_inkling2_dflash2(dflash); r1.attach_inkling2_dflash2(dflash);
        uint32_t cb0 = 0, cb1 = 0, cr0 = 0, cr1 = 0;
        prefill_session_single(b0, {3, 7, 11, 15}, &cb0);
        prefill_session_single(b1, {4, 8, 12, 16}, &cb1);
        prefill_session_single(r0, {3, 7, 11, 15}, &cr0);
        prefill_session_single(r1, {4, 8, 12, 16}, &cr1);
        b0.inkling2_dflash2->maybe_prepropose(*model->inkling2, b0.history_copy, cb0, 4, {});
        b1.inkling2_dflash2->maybe_prepropose(*model->inkling2, b1.history_copy, cb1, 4, {});
        r0.inkling2_dflash2->maybe_prepropose(*model->inkling2, r0.history_copy, cr0, 4, {});
        r1.inkling2_dflash2->maybe_prepropose(*model->inkling2, r1.history_copy, cr1, 4, {});

        std::array<vf::DFlash2BatchLane, 2> blanes{{{&b0, cb0, 4, 16, {}}, {&b1, cb1, 4, 16, {}}}};
        std::array<vf::DFlash2BatchStep, 2> bsteps{};
        std::array<vf::DFlash2BatchLane, 2> rlanes{{{&r0, cr0, 4, 16, {}}, {&r1, cr1, 4, 16, {}}}};
        std::array<vf::DFlash2BatchStep, 2> rsteps{};
        char err[256]{};

        const uint64_t on_before = swa_verify_batch_dispatch_counter().load(std::memory_order_relaxed);
        CHECK(vf_text_dflash2_verify_inkling2_batch(
                  blanes.data(), 2, vf::precision::exact, bsteps.data(), err, sizeof(err)) == 0,
              "SWA verify batch ENV=1 failed: %s", err);
        CHECK(swa_verify_batch_dispatch_counter().load(std::memory_order_relaxed) > on_before,
              "SWA verify batch ENV=1 must dispatch inkling2_swa_attention_verify_batch");

        {
            EnvRestore guard("VESPERFORGE_INKLING2_SWA_VERIFY_BATCH", "0");
            const uint64_t off_before = swa_verify_batch_dispatch_counter().load(std::memory_order_relaxed);
            CHECK(vf_text_dflash2_verify_inkling2_batch(
                      rlanes.data(), 2, vf::precision::exact, rsteps.data(), err, sizeof(err)) == 0,
                  "SWA verify batch ENV=0 failed: %s", err);
            CHECK(swa_verify_batch_dispatch_counter().load(std::memory_order_relaxed) == off_before,
                  "SWA verify batch ENV=0 must NOT dispatch inkling2_swa_attention_verify_batch");
        }
        for (int w = 0; w < 2; ++w) {
            CHECK(bsteps[static_cast<size_t>(w)].count == rsteps[static_cast<size_t>(w)].count,
                  "SWA verify batch ENV=0 lane %d count mismatch", w);
            for (uint32_t k = 0; k < bsteps[static_cast<size_t>(w)].count; ++k) {
                CHECK(bsteps[static_cast<size_t>(w)].tokens[k] == rsteps[static_cast<size_t>(w)].tokens[k],
                      "SWA verify batch ENV=0 lane %d token %u mismatch", w, k);
            }
        }
        check_dflash_state_equal(b0.inkling2_dflash2->state, r0.inkling2_dflash2->state, "SWA ENV=0 lane 0");
        check_dflash_state_equal(b1.inkling2_dflash2->state, r1.inkling2_dflash2->state, "SWA ENV=0 lane 1");

        // CPU device guard & invalid arguments.
        SwaRingKvCache ring_a(2, 32, 32, 16);
        SwaRingKvCache ring_b(2, 32, 32, 16);
        SwaRingKvCache ring_bad_cap(2, 32, 64, 16);
        ring_a.append(mx::zeros({4, 2, 32}, mx::bfloat16), mx::zeros({4, 2, 32}, mx::bfloat16));
        ring_b.append(mx::zeros({4, 2, 32}, mx::bfloat16), mx::zeros({4, 2, 32}, mx::bfloat16));
        ring_bad_cap.append(mx::zeros({4, 2, 32}, mx::bfloat16), mx::zeros({4, 2, 32}, mx::bfloat16));
        const Array q4 = mx::zeros({4, 4, 32}, mx::bfloat16);
        const Array r4 = mx::zeros({4, 4, 16}, mx::bfloat16);
        const Array s4 = mx::zeros({4, 4}, mx::bfloat16);
        const Array rel = mx::zeros({16, 16}, mx::bfloat16);

        // W=1 delegates to single-lane decode without incrementing batch counter.
        {
            const SwaRingKvCache* one[] = {&ring_a};
            const int sp[] = {0};
            const int en[] = {0, 4};
            const uint64_t w1_before = swa_verify_batch_dispatch_counter().load(std::memory_order_relaxed);
            const Array out_w1 = inkling2_swa_attention_verify_batch(q4, r4, s4, rel, one, sp, en, 32, 16, 32, 16);
            mx::eval(out_w1);
            CHECK(swa_verify_batch_dispatch_counter().load(std::memory_order_relaxed) == w1_before,
                  "W=1 must not increment swa_verify_batch_dispatch_counter");
        }

        auto expect_invalid = [&](auto&& fn, const char* msg) {
            bool threw = false;
            try {
                (void)fn();
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            CHECK(threw, "%s", msg);
        };
        const SwaRingKvCache* two[] = {&ring_a, &ring_b};
        const SwaRingKvCache* mismatch_cap[] = {&ring_a, &ring_bad_cap};
        const int sp2[] = {0, 0};
        const int bad_en[] = {0, 2, 2};
        expect_invalid([&] {
            return inkling2_swa_attention_verify_batch(q4, r4, s4, rel, two, sp2, bad_en, 32, 16, 32, 16);
        }, "zero-length lane must throw invalid_argument");
        const int ok_en[] = {0, 2, 4};
        expect_invalid([&] {
            return inkling2_swa_attention_verify_batch(q4, r4, s4, rel, mismatch_cap, sp2, ok_en, 32, 16, 32, 16);
        }, "mismatched ring capacity must throw invalid_argument");
        const Array q17 = mx::zeros({17, 4, 32}, mx::bfloat16);
        const Array r17 = mx::zeros({17, 4, 16}, mx::bfloat16);
        const Array s17 = mx::zeros({17, 4}, mx::bfloat16);
        const int en17[] = {0, 9, 17};
        expect_invalid([&] {
            return inkling2_swa_attention_verify_batch(q17, r17, s17, rel, two, sp2, en17, 32, 16, 32, 16);
        }, "total_q > 16 must throw invalid_argument");

        struct DeviceRestore {
            mx::Device prev = mx::default_device();
            ~DeviceRestore() { mx::set_default_device(prev); }
        } dev_guard;
        mx::set_default_device(mx::Device::cpu);
        CHECK(!swa_verify_batch_enabled(), "swa_verify_batch_enabled() must be false on CPU");
        bool cpu_threw = false;
        try {
            (void)inkling2_swa_attention_verify_batch(q4, r4, s4, rel, two, sp2, ok_en, 32, 16, 32, 16);
        } catch (const std::runtime_error&) {
            cpu_threw = true;
        }
        CHECK(cpu_threw, "inkling2_swa_attention_verify_batch must reject CPU device");
    }

    std::cout << "[PASS] test_swa_verify_batch_mechanical_gates\n";
}

// SWA verify batch ABBA: isolate VESPERFORGE_INKLING2_SWA_VERIFY_BATCH=1 vs 0 on 40-Visit SWA-1040
// (W in {2, 4}, both 1-split plen=32 and multi-split plen=512).
void run_swa_verify_abba_bench() {
    auto cfg = make_mini_inkling2_config(true);
    cfg.sliding_window_size = 1040;
    cfg.kv_page_rows = 256;
    cfg.max_position_embeddings = 2048;
    auto dflash = build_synthetic_dflash2(cfg, 8, 4, {0, 10, 22, 34, cfg.num_visits()}, 7102);
    auto model = make_vf_inkling2_model(cfg, dflash, 7101);
    prewarm_decode(*model->inkling2);

    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    for (int plen : {32, 512}) {
        for (int W : {2, 4}) {
            std::vector<std::unique_ptr<vf::Session>> ss;
            std::vector<uint32_t> curs(static_cast<size_t>(W));
            std::vector<StepMark> marks;
            struct DFlashSnap {
                int write_cursor, valid_count, next_pos;
                std::vector<int> ring_positions;
                DFlash2Proposal pending_draft;
                int32_t pending_position;
                Array ring{0.0f};
            };
            std::vector<DFlashSnap> dsnaps(static_cast<size_t>(W));
            for (int w = 0; w < W; ++w) {
                std::vector<uint32_t> prompt;
                prompt.reserve(static_cast<size_t>(plen));
                for (int i = 0; i < plen; ++i) {
                    prompt.push_back(static_cast<uint32_t>((13 * w + 7 * i + 5) % (cfg.unpadded_vocab_size - 1) + 1));
                }
                ss.push_back(std::make_unique<vf::Session>(*model, 1024));
                ss.back()->history_copy.reset();
                ss.back()->attach_inkling2_dflash2(dflash);
                prefill_session_single(*ss.back(), prompt, &curs[static_cast<size_t>(w)]);
                ss.back()->inkling2_dflash2->maybe_prepropose(
                    *model->inkling2, ss.back()->history_copy, curs[static_cast<size_t>(w)], plen, {});
                mx::synchronize();
                marks.push_back(ss.back()->inkling2->capture_step_mark(/*retain_rings=*/true));
                auto& df = *ss.back()->inkling2_dflash2;
                dsnaps[static_cast<size_t>(w)] = {
                    df.state.write_cursor, df.state.valid_count, df.state.next_pos,
                    df.state.ring_positions, df.pending_draft, df.pending_position, df.state.ring,
                };
            }

            auto restore_all = [&] {
                for (int w = 0; w < W; ++w) {
                    ss[static_cast<size_t>(w)]->inkling2->restore_step_mark(marks[static_cast<size_t>(w)]);
                    auto& df = *ss[static_cast<size_t>(w)]->inkling2_dflash2;
                    const auto& sn = dsnaps[static_cast<size_t>(w)];
                    df.state.write_cursor = sn.write_cursor;
                    df.state.valid_count = sn.valid_count;
                    df.state.next_pos = sn.next_pos;
                    df.state.ring_positions = sn.ring_positions;
                    df.state.ring = sn.ring;
                    df.pending_draft = sn.pending_draft;
                    df.pending_position = sn.pending_position;
                    df.sentinel.reset();
                    df.valid = true;
                }
            };

            auto run_mode = [&](bool enable_swa_batch, std::vector<vf::DFlash2BatchStep>& out,
                                uint64_t* swa_dispatches = nullptr) {
                restore_all();
                setenv("VESPERFORGE_INKLING2_SWA_VERIFY_BATCH", enable_swa_batch ? "1" : "0", 1);
                std::vector<vf::DFlash2BatchLane> blanes(static_cast<size_t>(W));
                out.assign(static_cast<size_t>(W), {});
                for (int w = 0; w < W; ++w) {
                    blanes[static_cast<size_t>(w)] = {
                        ss[static_cast<size_t>(w)].get(), curs[static_cast<size_t>(w)], plen, 16, {},
                    };
                }
                char err[256]{};
                mx::synchronize();
                const uint64_t c0 = swa_verify_batch_dispatch_counter().load(std::memory_order_relaxed);
                const auto t0 = std::chrono::steady_clock::now();
                CHECK(vf_text_dflash2_verify_inkling2_batch(
                          blanes.data(), static_cast<size_t>(W), vf::precision::exact,
                          out.data(), err, sizeof(err)) == 0,
                      "SWA verify bench mode=%d failed: %s", int(enable_swa_batch), err);
                mx::synchronize();
                const auto t1 = std::chrono::steady_clock::now();
                if (swa_dispatches) {
                    *swa_dispatches = swa_verify_batch_dispatch_counter().load(std::memory_order_relaxed) - c0;
                }
                return std::chrono::duration<double, std::milli>(t1 - t0).count();
            };

            std::vector<vf::DFlash2BatchStep> off_out, on_out;
            uint64_t off_disp = 0, on_disp = 0;
            for (int warm = 0; warm < 2; ++warm) {
                (void)run_mode(false, off_out, &off_disp);
                (void)run_mode(true, on_out, &on_disp);
            }
            CHECK(off_disp == 0 && on_disp == 40,
                  "expected 0 vs 40 SWA verify batch dispatches, got %llu vs %llu",
                  static_cast<unsigned long long>(off_disp), static_cast<unsigned long long>(on_disp));
            for (int w = 0; w < W; ++w) {
                CHECK(on_out[static_cast<size_t>(w)].count == off_out[static_cast<size_t>(w)].count,
                      "SWA verify bench plen=%d W=%d lane %d count mismatch", plen, W, w);
                for (uint32_t k = 0; k < on_out[static_cast<size_t>(w)].count; ++k) {
                    CHECK(on_out[static_cast<size_t>(w)].tokens[k] == off_out[static_cast<size_t>(w)].tokens[k],
                          "SWA verify bench plen=%d W=%d lane %d token %u mismatch", plen, W, w, k);
                }
            }

            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            (void)run_mode(false, off_out);
            const size_t peak_off = mx::get_peak_memory();

            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            (void)run_mode(true, on_out);
            const size_t peak_on = mx::get_peak_memory();

            std::vector<double> t_on, t_off;
            t_on.reserve(16);
            t_off.reserve(16);
            for (int r = 0; r < 8; ++r) {
                t_on.push_back(run_mode(true, on_out));
                t_off.push_back(run_mode(false, off_out));
                t_off.push_back(run_mode(false, off_out));
                t_on.push_back(run_mode(true, on_out));
            }
            unsetenv("VESPERFORGE_INKLING2_SWA_VERIFY_BATCH");

            const double med_off = median(t_off);
            const double med_on = median(t_on);
            const double pct = (med_off - med_on) / med_off * 100.0;
            const double peak_off_mib = static_cast<double>(peak_off) / (1024.0 * 1024.0);
            const double peak_on_mib = static_cast<double>(peak_on) / (1024.0 * 1024.0);
            const double delta_peak_mib = peak_on_mib - peak_off_mib;
            std::printf(
                "SWA-VERIFY ABBA plen=%d W=%d (40-Visit SWA-1040, 8 rounds 16+16): off_med=%.3f ms, on_med=%.3f ms, "
                "gain=%.2f%% (%.3fx), peak_off=%.2f MiB, peak_on=%.2f MiB, delta_peak=%.2f MiB, 0-ULP=PASS\n",
                plen, W, med_off, med_on, pct, med_off / med_on,
                peak_off_mib, peak_on_mib, delta_peak_mib);
            std::fflush(stdout);
        }
    }
}

// 7. NAX SDPA verification for external DFlash2: single-lane (DFlash2, HistoryCopy, plain row),
// batched W in {1, 2, 4} and serial ENV=0 dispatch, non-finite poisoning rollback, long-context
// draft caps, and negative plan/sampling/grammar rejections.
void test_nax_sdpa_single_and_batch_and_rollback() {
    // 7a. Long-context draft cap boundaries (exact vs NAX SDPA) keep total cohort rows <= 16.
    for (int width : {1, 2, 3, 4}) {
        const int exact_short = inkling2_dspark_pos_cap(262143, width, false);
        const int nax_short = inkling2_dspark_pos_cap(262143, width, true);
        const int exact_long = inkling2_dspark_pos_cap(262144, width, false);
        const int nax_long = inkling2_dspark_pos_cap(262144, width, true);
        const int expected_nax_long = std::min(4, 16 / width - 1);
        CHECK(exact_short == 7 && nax_short == 7,
              "below 256K cap must stay 7 for W=%d (got %d/%d)", width, exact_short, nax_short);
        CHECK(exact_long == 2, "exact 256K cap must be 2 for W=%d (got %d)", width, exact_long);
        CHECK(nax_long == expected_nax_long,
              "NAX SDPA 256K cap mismatch for W=%d: got %d expected %d", width, nax_long, expected_nax_long);
        CHECK(width * (exact_long + 1) <= 16 && width * (nax_long + 1) <= 16,
              "256K cohort total rows must stay <= 16 for W=%d", width);
    }

    const bool expect_nax = nax_sdpa_available();

    struct EnvRestore {
        const char* key;
        std::string prev;
        bool had = false;
        EnvRestore(const char* k, const char* val) : key(k) {
            if (const char* old = std::getenv(k)) {
                had = true;
                prev = old;
            }
            setenv(k, val, 1);
        }
        ~EnvRestore() {
            if (had) setenv(key, prev.c_str(), 1);
            else unsetenv(key);
        }
    };

    // Synthetic head_dim=128 topology with 256-row global pages so prefill >= 280 tokens produces
    // at least one full 256-row remote split that dispatches nax_remote_pass1.
    Inkling2Config cfg = make_mini_inkling2_config(false);
    cfg.hidden_size = 256;
    cfg.intermediate_size = 128;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 128;
    cfg.kv_page_rows = 256;
    cfg.rel_extent = 16;
    cfg.max_position_embeddings = 512;

    auto dflash = build_synthetic_dflash2(cfg, 2, 4, {0, 2, cfg.num_visits()}, 7702);
    auto model = make_vf_inkling2_model(cfg, dflash, 7701);

    const int plen = 280;
    auto make_prompt = [&](int seed_offset) {
        std::vector<uint32_t> p(static_cast<size_t>(plen));
        for (int i = 0; i < plen; ++i) {
            p[static_cast<size_t>(i)] = static_cast<uint32_t>((i * 7 + seed_offset * 13 + 3) % (cfg.unpadded_vocab_size - 2) + 1);
        }
        return p;
    };
    auto total_nax_calls = []() -> uint64_t {
        uint64_t sum = 0;
        for (uint64_t c : nax_sdpa_calls) sum += c;
        return sum;
    };

    // 7b. Single-lane verify_step and vf_text_session_dflash2_verify_step across DFlash2,
    // HistoryCopy, and run_plain_row paths.
    {
        const auto prompt = make_prompt(0);

        // (i) DFlash2 draft verify: verify_step(nax) vs vf_text_session_dflash2_verify_step(nax) vs exact.
        vf::Session s_step(*model, 512), s_ffi(*model, 512), s_exact(*model, 512);
        s_step.attach_inkling2_dflash2(dflash);
        s_ffi.attach_inkling2_dflash2(dflash);
        s_exact.attach_inkling2_dflash2(dflash);
        s_step.history_copy.reset();
        s_ffi.history_copy.reset();
        s_exact.history_copy.reset();
        uint32_t c_step = 0, c_ffi = 0, c_exact = 0;
        prefill_session_single(s_step, prompt, &c_step);
        prefill_session_single(s_ffi, prompt, &c_ffi);
        prefill_session_single(s_exact, prompt, &c_exact);
        s_step.inkling2_dflash2->maybe_prepropose(*model->inkling2, s_step.history_copy, c_step, plen, {});
        s_ffi.inkling2_dflash2->maybe_prepropose(*model->inkling2, s_ffi.history_copy, c_ffi, plen, {});
        s_exact.inkling2_dflash2->maybe_prepropose(*model->inkling2, s_exact.history_copy, c_exact, plen, {});
        const int expected_rows = std::min(
            dflash->config.block_size,
            static_cast<int>(s_step.inkling2_dflash2->pending_draft.draft_tokens.size()) + 1);
        CHECK(expected_rows >= 2, "DFlash2 preproposal must arm >= 2 rows");

        const uint64_t exact_before = total_nax_calls();
        std::vector<uint32_t> exact_out;
        s_exact.inkling2_dflash2->verify_step(
            *model->inkling2, *s_exact.inkling2, s_exact.history_copy,
            c_exact, plen, 16, s_exact.context_len, {}, exact_out, nullptr, vf::precision::exact);
        CHECK(total_nax_calls() == exact_before, "exact DFlash2 verify_step must not increment nax_sdpa_calls");

        const uint64_t step_before = nax_sdpa_calls[static_cast<size_t>(expected_rows)];
        std::vector<uint32_t> step_out;
        s_step.inkling2_dflash2->verify_step(
            *model->inkling2, *s_step.inkling2, s_step.history_copy,
            c_step, plen, 16, s_step.context_len, {}, step_out, nullptr, vf::precision::c_verify_nax_sdpa);
        CHECK(nax_sdpa_calls[static_cast<size_t>(expected_rows)] == step_before + (expect_nax ? 1u : 0u),
              "NAX SDPA DFlash2 verify_step nax_sdpa_calls[%d] mismatch", expected_rows);

        const uint64_t ffi_before = nax_sdpa_calls[static_cast<size_t>(expected_rows)];
        vf::sampling::Params greedy{};
        uint32_t ffi_tokens[16]{};
        size_t ffi_count = 0;
        bool ffi_armed = false;
        bool ffi_stopped = false;
        char err[256]{};
        CHECK(vf_text_session_dflash2_verify_step(
                  &s_ffi, c_ffi, plen, 16, vf::precision::c_verify_nax_sdpa, &greedy,
                  ffi_tokens, 16, &ffi_count, &ffi_armed, &ffi_stopped, err, sizeof(err)) == 0,
              "vf_text_session_dflash2_verify_step NAX SDPA failed: %s", err);
        CHECK(nax_sdpa_calls[static_cast<size_t>(expected_rows)] == ffi_before + (expect_nax ? 1u : 0u),
              "vf_text_session_dflash2_verify_step NAX SDPA nax_sdpa_calls[%d] mismatch", expected_rows);
        CHECK(ffi_count == step_out.size(), "single FFI vs verify_step NAX SDPA count mismatch");
        for (size_t k = 0; k < ffi_count; ++k) {
            CHECK(ffi_tokens[k] == step_out[k], "single FFI vs verify_step NAX SDPA token %zu mismatch", k);
        }
        check_dflash_state_equal(s_ffi.inkling2_dflash2->state, s_step.inkling2_dflash2->state,
                                 "single FFI vs verify_step NAX SDPA");

        // (ii) HistoryCopy verify path with NAX SDPA vs exact.
        std::vector<uint32_t> copy_prompt = make_prompt(1);
        // Repeat a 16-token span at offset 20 and its 12-token prefix at the prompt tail so
        // feeding token 32 as tok0 exceeds kConfirmedPrefix (12) and copies tokens 33..35.
        for (int k = 0; k < 16; ++k) {
            copy_prompt[static_cast<size_t>(20 + k)] = static_cast<uint32_t>(20 + k);
        }
        for (int k = 0; k < 12; ++k) {
            copy_prompt[static_cast<size_t>(plen - 12 + k)] = static_cast<uint32_t>(20 + k);
        }
        vf::Session hc_nax(*model, 512), hc_exact(*model, 512);
        hc_nax.attach_inkling2_dflash2(dflash);
        hc_exact.attach_inkling2_dflash2(dflash);
        uint32_t hc_tok_nax = 0, hc_tok_exact = 0;
        prefill_session_single(hc_nax, copy_prompt, &hc_tok_nax);
        prefill_session_single(hc_exact, copy_prompt, &hc_tok_exact);
        const uint32_t hc_anchor = 32;
        const uint64_t hc_exact_before = total_nax_calls();
        std::vector<uint32_t> hc_exact_out;
        hc_exact.inkling2_dflash2->verify_step(
            *model->inkling2, *hc_exact.inkling2, hc_exact.history_copy,
            hc_anchor, plen, 16, hc_exact.context_len, {}, hc_exact_out, nullptr, vf::precision::exact);
        CHECK(total_nax_calls() == hc_exact_before, "exact HistoryCopy verify must not increment nax_sdpa_calls");
        CHECK(hc_exact.history_copy->stats.committed >= 1, "HistoryCopy exact path must have executed");

        const uint64_t hc_nax_before = total_nax_calls();
        std::vector<uint32_t> hc_nax_out;
        hc_nax.inkling2_dflash2->verify_step(
            *model->inkling2, *hc_nax.inkling2, hc_nax.history_copy,
            hc_anchor, plen, 16, hc_nax.context_len, {}, hc_nax_out, nullptr, vf::precision::c_verify_nax_sdpa);
        CHECK(total_nax_calls() == hc_nax_before + (expect_nax ? 1u : 0u),
              "NAX SDPA HistoryCopy verify nax_sdpa_calls mismatch");
        CHECK(hc_nax.history_copy->stats.committed >= 1, "HistoryCopy NAX SDPA path must have executed");

        // (iii) run_plain_row path (remaining_budget == 1 forces rows < 2) with NAX SDPA vs exact.
        vf::Session pl_nax(*model, 512), pl_exact(*model, 512);
        pl_nax.attach_inkling2_dflash2(dflash);
        pl_exact.attach_inkling2_dflash2(dflash);
        pl_nax.history_copy.reset();
        pl_exact.history_copy.reset();
        uint32_t pl_c_nax = 0, pl_c_exact = 0;
        prefill_session_single(pl_nax, prompt, &pl_c_nax);
        prefill_session_single(pl_exact, prompt, &pl_c_exact);

        const uint64_t pl_exact_before = total_nax_calls();
        std::vector<uint32_t> pl_exact_out;
        pl_exact.inkling2_dflash2->verify_step(
            *model->inkling2, *pl_exact.inkling2, pl_exact.history_copy,
            pl_c_exact, plen, 1, pl_exact.context_len, {}, pl_exact_out, nullptr, vf::precision::exact);
        CHECK(total_nax_calls() == pl_exact_before, "exact run_plain_row must not increment nax_sdpa_calls");
        CHECK(pl_exact_out.size() == 1, "exact run_plain_row must emit 1 token");

        // Single-row decode (t_len=1 < 4) stays on the SIMT remote path and matches exact at 0-ULP.
        const uint64_t pl_nax_before = total_nax_calls();
        std::vector<uint32_t> pl_nax_out;
        pl_nax.inkling2_dflash2->verify_step(
            *model->inkling2, *pl_nax.inkling2, pl_nax.history_copy,
            pl_c_nax, plen, 1, pl_nax.context_len, {}, pl_nax_out, nullptr, vf::precision::c_verify_nax_sdpa);
        CHECK(total_nax_calls() == pl_nax_before,
              "single-row run_plain_row (t_len=1 < 4) must stay on SIMT remote path");
        CHECK(pl_nax_out == pl_exact_out, "NAX SDPA run_plain_row must match exact at 0-ULP");
        check_dflash_state_equal(pl_nax.inkling2_dflash2->state, pl_exact.inkling2_dflash2->state,
                                 "run_plain_row NAX SDPA vs exact");
    }

    // 7c. Batched W in {1, 2, 4} and VESPERFORGE_INKLING2_DFLASH2_BATCH=0 with NAX SDPA.
    {
        for (int W : {1, 2, 4}) {
            std::vector<std::unique_ptr<vf::Session>> bat_s, ref_s;
            std::vector<uint32_t> curs(static_cast<size_t>(W));
            int total_rows = 0;
            for (int w = 0; w < W; ++w) {
                const auto prompt = make_prompt(10 + w);
                bat_s.push_back(std::make_unique<vf::Session>(*model, 512));
                ref_s.push_back(std::make_unique<vf::Session>(*model, 512));
                bat_s.back()->attach_inkling2_dflash2(dflash);
                ref_s.back()->attach_inkling2_dflash2(dflash);
                bat_s.back()->history_copy.reset();
                ref_s.back()->history_copy.reset();
                uint32_t rc = 0;
                prefill_session_single(*bat_s.back(), prompt, &curs[static_cast<size_t>(w)]);
                prefill_session_single(*ref_s.back(), prompt, &rc);
                bat_s.back()->inkling2_dflash2->maybe_prepropose(
                    *model->inkling2, bat_s.back()->history_copy, curs[static_cast<size_t>(w)], plen, {});
                ref_s.back()->inkling2_dflash2->maybe_prepropose(
                    *model->inkling2, ref_s.back()->history_copy, rc, plen, {});
                total_rows += std::min(
                    dflash->config.block_size,
                    static_cast<int>(bat_s.back()->inkling2_dflash2->pending_draft.draft_tokens.size()) + 1);
            }

            std::vector<vf::DFlash2BatchLane> blanes(static_cast<size_t>(W));
            std::vector<vf::DFlash2BatchStep> bsteps(static_cast<size_t>(W));
            for (int w = 0; w < W; ++w) {
                blanes[static_cast<size_t>(w)] = {
                    bat_s[static_cast<size_t>(w)].get(), curs[static_cast<size_t>(w)], plen, 16, {},
                };
            }
            char err[256]{};
            const uint64_t calls_before = nax_sdpa_calls[static_cast<size_t>(total_rows)];
            CHECK(vf_text_dflash2_verify_inkling2_batch(
                      blanes.data(), static_cast<size_t>(W), vf::precision::c_verify_nax_sdpa,
                      bsteps.data(), err, sizeof(err)) == 0,
                  "W=%d NAX SDPA batch failed: %s", W, err);
            CHECK(nax_sdpa_calls[static_cast<size_t>(total_rows)] == calls_before + (expect_nax ? 1u : 0u),
                  "W=%d NAX SDPA nax_sdpa_calls[%d] mismatch", W, total_rows);

            for (int w = 0; w < W; ++w) {
                std::vector<uint32_t> rcom;
                ref_s[static_cast<size_t>(w)]->inkling2_dflash2->verify_step(
                    *model->inkling2, *ref_s[static_cast<size_t>(w)]->inkling2,
                    ref_s[static_cast<size_t>(w)]->history_copy,
                    curs[static_cast<size_t>(w)], plen, 16, ref_s[static_cast<size_t>(w)]->context_len,
                    {}, rcom, nullptr, vf::precision::c_verify_nax_sdpa);
                CHECK(!bsteps[static_cast<size_t>(w)].nonfinite &&
                          bsteps[static_cast<size_t>(w)].count == rcom.size(),
                      "W=%d lane %d NAX SDPA count mismatch", W, w);
                for (size_t k = 0; k < rcom.size(); ++k) {
                    CHECK(bsteps[static_cast<size_t>(w)].tokens[k] == rcom[k],
                          "W=%d lane %d NAX SDPA token %zu mismatch", W, w, k);
                }
                check_dflash_state_equal(bat_s[static_cast<size_t>(w)]->inkling2_dflash2->state,
                                         ref_s[static_cast<size_t>(w)]->inkling2_dflash2->state,
                                         "W NAX SDPA batch vs single");
            }
        }

        // Serial fallback via VESPERFORGE_INKLING2_DFLASH2_BATCH=0 must also forward NAX SDPA.
        vf::Session b0(*model, 512), b1(*model, 512);
        b0.attach_inkling2_dflash2(dflash);
        b1.attach_inkling2_dflash2(dflash);
        b0.history_copy.reset();
        b1.history_copy.reset();
        uint32_t c0 = 0, c1 = 0;
        prefill_session_single(b0, make_prompt(20), &c0);
        prefill_session_single(b1, make_prompt(21), &c1);
        std::array<vf::DFlash2BatchLane, 2> blanes{{{&b0, c0, plen, 16, {}}, {&b1, c1, plen, 16, {}}}};
        std::array<vf::DFlash2BatchStep, 2> bsteps{};
        char err[256]{};
        {
            EnvRestore guard("VESPERFORGE_INKLING2_DFLASH2_BATCH", "0");
            const uint64_t serial_before = total_nax_calls();
            CHECK(vf_text_dflash2_verify_inkling2_batch(
                      blanes.data(), 2, vf::precision::c_verify_nax_sdpa, bsteps.data(), err, sizeof(err)) == 0,
                  "BATCH=0 NAX SDPA failed: %s", err);
            CHECK(total_nax_calls() == serial_before + (expect_nax ? 2u : 0u),
                  "BATCH=0 W=2 NAX SDPA nax_sdpa_calls mismatch");
        }

        // Software/non-NAX fallback via VESPERFORGE_INKLING2_NAX_SDPA=0: single-lane verify_step and
        // batched W=2 succeed with zero NAX SDPA launches and match precision::exact at strict 0-ULP.
        {
            EnvRestore no_nax("VESPERFORGE_INKLING2_NAX_SDPA", "0");
            CHECK(!nax_sdpa_available(), "VESPERFORGE_INKLING2_NAX_SDPA=0 must disable nax_sdpa_available()");

            vf::Session sn_nax(*model, 512), sn_ref(*model, 512);
            sn_nax.attach_inkling2_dflash2(dflash);
            sn_ref.attach_inkling2_dflash2(dflash);
            sn_nax.history_copy.reset();
            sn_ref.history_copy.reset();
            uint32_t cn = 0, cr = 0;
            const auto sprompt = make_prompt(25);
            prefill_session_single(sn_nax, sprompt, &cn);
            prefill_session_single(sn_ref, sprompt, &cr);
            sn_nax.inkling2_dflash2->maybe_prepropose(*model->inkling2, sn_nax.history_copy, cn, plen, {});
            sn_ref.inkling2_dflash2->maybe_prepropose(*model->inkling2, sn_ref.history_copy, cr, plen, {});
            const uint64_t single_before = total_nax_calls();
            std::vector<uint32_t> out_nax, out_ref;
            sn_nax.inkling2_dflash2->verify_step(
                *model->inkling2, *sn_nax.inkling2, sn_nax.history_copy,
                cn, plen, 16, sn_nax.context_len, {}, out_nax, nullptr, vf::precision::c_verify_nax_sdpa);
            CHECK(total_nax_calls() == single_before,
                  "disabled NAX SDPA single verify_step must not increment nax_sdpa_calls");
            sn_ref.inkling2_dflash2->verify_step(
                *model->inkling2, *sn_ref.inkling2, sn_ref.history_copy,
                cr, plen, 16, sn_ref.context_len, {}, out_ref, nullptr, vf::precision::exact);
            CHECK(out_nax == out_ref, "disabled NAX SDPA single verify_step must match exact at 0-ULP");
            check_dflash_state_equal(sn_nax.inkling2_dflash2->state, sn_ref.inkling2_dflash2->state,
                                     "disabled NAX SDPA single vs exact");

            vf::Session bn0(*model, 512), bn1(*model, 512), br0(*model, 512), br1(*model, 512);
            bn0.attach_inkling2_dflash2(dflash); bn1.attach_inkling2_dflash2(dflash);
            br0.attach_inkling2_dflash2(dflash); br1.attach_inkling2_dflash2(dflash);
            bn0.history_copy.reset(); bn1.history_copy.reset();
            br0.history_copy.reset(); br1.history_copy.reset();
            uint32_t cbn0 = 0, cbn1 = 0, cbr0 = 0, cbr1 = 0;
            const auto bp0 = make_prompt(26), bp1 = make_prompt(27);
            prefill_session_single(bn0, bp0, &cbn0); prefill_session_single(bn1, bp1, &cbn1);
            prefill_session_single(br0, bp0, &cbr0); prefill_session_single(br1, bp1, &cbr1);
            bn0.inkling2_dflash2->maybe_prepropose(*model->inkling2, bn0.history_copy, cbn0, plen, {});
            bn1.inkling2_dflash2->maybe_prepropose(*model->inkling2, bn1.history_copy, cbn1, plen, {});
            br0.inkling2_dflash2->maybe_prepropose(*model->inkling2, br0.history_copy, cbr0, plen, {});
            br1.inkling2_dflash2->maybe_prepropose(*model->inkling2, br1.history_copy, cbr1, plen, {});
            std::array<vf::DFlash2BatchLane, 2> nlanes{{{&bn0, cbn0, plen, 16, {}}, {&bn1, cbn1, plen, 16, {}}}};
            std::array<vf::DFlash2BatchLane, 2> rlanes{{{&br0, cbr0, plen, 16, {}}, {&br1, cbr1, plen, 16, {}}}};
            std::array<vf::DFlash2BatchStep, 2> nsteps{}, rsteps{};
            char berr[256]{};
            const uint64_t batch_before = total_nax_calls();
            CHECK(vf_text_dflash2_verify_inkling2_batch(
                      nlanes.data(), 2, vf::precision::c_verify_nax_sdpa, nsteps.data(), berr, sizeof(berr)) == 0,
                  "disabled NAX SDPA W=2 batch failed: %s", berr);
            CHECK(total_nax_calls() == batch_before,
                  "disabled NAX SDPA W=2 batch must not increment nax_sdpa_calls");
            CHECK(vf_text_dflash2_verify_inkling2_batch(
                      rlanes.data(), 2, vf::precision::exact, rsteps.data(), berr, sizeof(berr)) == 0,
                  "exact W=2 batch reference failed: %s", berr);
            for (size_t w = 0; w < 2; ++w) {
                CHECK(!nsteps[w].nonfinite && nsteps[w].count == rsteps[w].count,
                      "disabled NAX SDPA W=2 lane %zu count mismatch", w);
                for (uint32_t k = 0; k < nsteps[w].count; ++k) {
                    CHECK(nsteps[w].tokens[k] == rsteps[w].tokens[k],
                          "disabled NAX SDPA W=2 lane %zu token %u mismatch", w, k);
                }
            }
            check_dflash_state_equal(bn0.inkling2_dflash2->state, br0.inkling2_dflash2->state,
                                     "disabled NAX SDPA W=2 lane 0 vs exact");
            check_dflash_state_equal(bn1.inkling2_dflash2->state, br1.inkling2_dflash2->state,
                                     "disabled NAX SDPA W=2 lane 1 vs exact");
        }
    }

    // 7d. Non-finite poisoning rollback:
    // (i) 4-lane NAX SDPA batch with lane 1 poisoned -> lane 1 reports nonfinite and invalidates,
    //     lanes 0, 2, 3 fall back to exact and match single-lane exact at strict 0-ULP.
    {
        std::vector<std::unique_ptr<vf::Session>> bat_s, ref_s;
        std::array<uint32_t, 4> curs{};
        for (int w = 0; w < 4; ++w) {
            const auto prompt = make_prompt(30 + w);
            bat_s.push_back(std::make_unique<vf::Session>(*model, 512));
            ref_s.push_back(std::make_unique<vf::Session>(*model, 512));
            bat_s.back()->history_copy.reset();
            ref_s.back()->history_copy.reset();
            bat_s.back()->attach_inkling2_dflash2(dflash);
            ref_s.back()->attach_inkling2_dflash2(dflash);
            uint32_t rc = 0;
            prefill_session_single(*bat_s.back(), prompt, &curs[static_cast<size_t>(w)]);
            prefill_session_single(*ref_s.back(), prompt, &rc);
            bat_s.back()->inkling2_dflash2->maybe_prepropose(
                *model->inkling2, bat_s.back()->history_copy, curs[static_cast<size_t>(w)], plen, {});
            ref_s.back()->inkling2_dflash2->maybe_prepropose(
                *model->inkling2, ref_s.back()->history_copy, rc, plen, {});
        }
        auto& conv1 = bat_s[1]->inkling2->sconv_state(0);
        conv1.attn_conv = mx::full(conv1.attn_conv.shape(), std::numeric_limits<float>::quiet_NaN(),
                                   conv1.attn_conv.dtype());
        mx::eval(conv1.attn_conv);

        std::array<vf::DFlash2BatchLane, 4> blanes{};
        std::array<vf::DFlash2BatchStep, 4> bsteps{};
        for (int w = 0; w < 4; ++w) {
            blanes[static_cast<size_t>(w)] = {
                bat_s[static_cast<size_t>(w)].get(), curs[static_cast<size_t>(w)], plen, 16, {},
            };
        }
        char err[256]{};
        CHECK(vf_text_dflash2_verify_inkling2_batch(
                  blanes.data(), 4, vf::precision::c_verify_nax_sdpa, bsteps.data(), err, sizeof(err)) == 0,
              "NAX SDPA qNaN isolation batch failed: %s", err);
        CHECK(bsteps[1].nonfinite && bsteps[1].count == 0 && !bat_s[1]->inkling2_dflash2->valid,
              "poisoned lane 1 under NAX SDPA must report nonfinite and invalidate");
        for (int w : {0, 2, 3}) {
            CHECK(!bsteps[static_cast<size_t>(w)].nonfinite && bsteps[static_cast<size_t>(w)].count >= 1,
                  "clean lane %d must commit cleanly on exact isolation fallback", w);
            std::vector<uint32_t> rcom;
            ref_s[static_cast<size_t>(w)]->inkling2_dflash2->verify_step(
                *model->inkling2, *ref_s[static_cast<size_t>(w)]->inkling2,
                ref_s[static_cast<size_t>(w)]->history_copy,
                curs[static_cast<size_t>(w)], plen, 16, ref_s[static_cast<size_t>(w)]->context_len,
                {}, rcom, nullptr, vf::precision::exact);
            CHECK(bsteps[static_cast<size_t>(w)].count == rcom.size(),
                  "clean lane %d count mismatch against single-lane exact", w);
            for (size_t k = 0; k < rcom.size(); ++k) {
                CHECK(bsteps[static_cast<size_t>(w)].tokens[k] == rcom[k],
                      "clean lane %d token %zu mismatch against single-lane exact", w, k);
            }
            check_dflash_state_equal(bat_s[static_cast<size_t>(w)]->inkling2_dflash2->state,
                                     ref_s[static_cast<size_t>(w)]->inkling2_dflash2->state,
                                     "NAX SDPA qNaN isolation vs exact");
        }

        // (ii) Single-lane run_plain_row poisoned under NAX SDPA: restores StepMark, replays exact,
        //      throws "non-finite Inkling2 DFlash2 decode logits", and leaves session state clean.
        vf::Session ps(*model, 512);
        ps.attach_inkling2_dflash2(dflash);
        ps.history_copy.reset();
        uint32_t pc = 0;
        prefill_session_single(ps, make_prompt(40), &pc);
        auto& pconv = ps.inkling2->sconv_state(0);
        pconv.attn_conv = mx::full(pconv.attn_conv.shape(), std::numeric_limits<float>::quiet_NaN(),
                                   pconv.attn_conv.dtype());
        mx::eval(pconv.attn_conv);
        const int32_t pos_before = ps.inkling2->position();
        const int wc_before = ps.inkling2_dflash2->state.write_cursor;
        const int vc_before = ps.inkling2_dflash2->state.valid_count;
        const int np_before = ps.inkling2_dflash2->state.next_pos;
        const uint64_t committed_before = ps.inkling2_dflash2->stats.committed;
        std::vector<uint32_t> pout;
        bool threw = false;
        std::string what;
        try {
            ps.inkling2_dflash2->verify_step(
                *model->inkling2, *ps.inkling2, ps.history_copy,
                pc, plen, 1, ps.context_len, {}, pout, nullptr, vf::precision::c_verify_nax_sdpa);
        } catch (const std::runtime_error& e) {
            threw = true;
            what = e.what();
        }
        CHECK(threw && what.find("non-finite Inkling2 DFlash2 decode logits") != std::string::npos,
              "poisoned run_plain_row must throw non-finite decode logits error (got '%s')", what.c_str());
        CHECK(ps.inkling2->position() == pos_before, "poisoned run_plain_row must restore position");
        CHECK(ps.inkling2_dflash2->state.write_cursor == wc_before &&
                  ps.inkling2_dflash2->state.valid_count == vc_before &&
                  ps.inkling2_dflash2->state.next_pos == np_before &&
                  ps.inkling2_dflash2->stats.committed == committed_before &&
                  ps.inkling2_dflash2->pending_position == -1 &&
                  ps.inkling2_dflash2->pending_draft.draft_tokens.empty(),
              "poisoned run_plain_row must leave DFlash2 session state clean");
    }

    // 7e. Negative assertions: unsupported plans, temperature > 0, and has_grammar = true
    //     must return non-zero with specific non-empty error messages.
    {
        vf::Session neg(*model, 512);
        neg.attach_inkling2_dflash2(dflash);
        neg.history_copy.reset();
        uint32_t nc = 0;
        prefill_session_single(neg, make_prompt(50), &nc);

        vf::sampling::Params greedy{};
        vf::sampling::Params sampled{};
        sampled.temperature = 0.7f;
        vf::GreedyGrammarOracle dummy_grammar{};
        dummy_grammar.check_and_advance = [](void*, int, uint32_t) { return true; };
        dummy_grammar.fill_mask = [](void*, int, uint32_t*, size_t) { return true; };
        dummy_grammar.advance_token = [](void*, int, uint32_t) { return true; };

        uint32_t out_toks[16]{};
        size_t out_count = 0;
        char err[256]{};

        for (uint32_t bad_plan : {vf::precision::c_verify_nax_qmv, vf::dflash2_nax_verify}) {
            std::memset(err, 0, sizeof(err));
            CHECK(vf_text_session_dflash2_verify_step_constrained(
                      &neg, nc, plen, 16, bad_plan, &greedy, nullptr,
                      out_toks, 16, &out_count, nullptr, nullptr, err, sizeof(err)) != 0,
                  "single FFI must reject unsupported plan 0x%x", bad_plan);
            CHECK(std::string_view(err).find("unsupported precision plan") != std::string_view::npos,
                  "single FFI bad plan error mismatch: '%s'", err);

            vf::DFlash2BatchLane lane{&neg, nc, plen, 16, greedy};
            vf::DFlash2BatchStep step{};
            std::memset(err, 0, sizeof(err));
            CHECK(vf_text_dflash2_verify_inkling2_batch(&lane, 1, bad_plan, &step, err, sizeof(err)) != 0,
                  "batch FFI must reject unsupported plan 0x%x", bad_plan);
            CHECK(std::string_view(err).find("unsupported precision plan") != std::string_view::npos,
                  "batch FFI bad plan error mismatch: '%s'", err);
        }

        std::memset(err, 0, sizeof(err));
        CHECK(vf_text_session_dflash2_verify_step_constrained(
                  &neg, nc, plen, 16, vf::precision::c_verify_nax_sdpa, &sampled, nullptr,
                  out_toks, 16, &out_count, nullptr, nullptr, err, sizeof(err)) != 0,
              "single FFI must reject temperature > 0 under NAX SDPA");
        CHECK(std::string_view(err).find("unsupported precision plan") != std::string_view::npos,
              "single FFI sampled NAX SDPA error mismatch: '%s'", err);

        std::memset(err, 0, sizeof(err));
        CHECK(vf_text_session_dflash2_verify_step_constrained(
                  &neg, nc, plen, 16, vf::precision::c_verify_nax_sdpa, &greedy, &dummy_grammar,
                  out_toks, 16, &out_count, nullptr, nullptr, err, sizeof(err)) != 0,
              "single FFI must reject grammar under NAX SDPA");
        CHECK(std::string_view(err).find("unsupported precision plan") != std::string_view::npos,
              "single FFI grammar NAX SDPA error mismatch: '%s'", err);

        vf::DFlash2BatchLane sampled_lane{&neg, nc, plen, 16, sampled};
        vf::DFlash2BatchStep step{};
        std::memset(err, 0, sizeof(err));
        CHECK(vf_text_dflash2_verify_inkling2_batch(
                  &sampled_lane, 1, vf::precision::c_verify_nax_sdpa, &step, err, sizeof(err)) != 0,
              "batch FFI must reject temperature > 0 under NAX SDPA");
        CHECK(std::string_view(err).find("unsupported precision plan") != std::string_view::npos,
              "batch FFI sampled NAX SDPA error mismatch: '%s'", err);
    }

    std::cout << "[PASS] test_nax_sdpa_single_and_batch_and_rollback\n";
}

// 8. Q4 W=1 (commit_taps(is_prefill=false) / propose) vs W=2 (commit_and_propose) bit-exact parity,
//    plus outer c_verify_nax_sdpa isolation on draft proposal.
void test_q4_exact_lanes_parity_and_nax_sdpa_scope() {
    const auto cfg = make_mini_inkling2_config(false);
    auto dflash = build_synthetic_dflash2(
        cfg, 2, 8, {0, 2, cfg.num_visits()}, 6102, DraftQuant::Q4);
    auto model = make_vf_inkling2_model(cfg, dflash, 6101);
    const int D = cfg.hidden_size;
    const size_t n_taps = dflash->config.target_layer_ids.size();

    auto total_nax_calls = []() -> uint64_t {
        uint64_t sum = 0;
        for (uint64_t c : nax_sdpa_calls) sum += c;
        return sum;
    };

    // 8a. Direct W=1 commit_taps(is_prefill=false) + propose vs W=2 commit_and_propose under Q4.
    {
        vf::Session w1_0(*model, 256), w1_1(*model, 256);
        vf::Session w2_0(*model, 256), w2_1(*model, 256);
        for (vf::Session* s : {&w1_0, &w1_1, &w2_0, &w2_1}) {
            s->history_copy.reset();
            s->attach_inkling2_dflash2(dflash);
        }

        std::mt19937 rng(6150);
        const std::array<int, 2> init_lens = {6, 11};
        const std::array<int, 2> step_lens = {3, 6};
        const std::array<uint32_t, 2> anchors = {13u, 29u};

        std::array<std::vector<Array>, 2> step_taps;
        for (int w = 0; w < 2; ++w) {
            std::vector<Array> init_taps;
            init_taps.reserve(n_taps);
            step_taps[static_cast<size_t>(w)].reserve(n_taps);
            for (size_t t = 0; t < n_taps; ++t) {
                init_taps.push_back(rand_bf16({init_lens[static_cast<size_t>(w)], D}, rng, 0.2f));
                step_taps[static_cast<size_t>(w)].push_back(
                    rand_bf16({step_lens[static_cast<size_t>(w)], D}, rng, 0.2f));
            }
            mx::eval(init_taps);
            mx::eval(step_taps[static_cast<size_t>(w)]);
            vf::Session* s1 = (w == 0) ? &w1_0 : &w1_1;
            vf::Session* s2 = (w == 0) ? &w2_0 : &w2_1;
            s1->inkling2_dflash2->commit_taps(init_taps, 0, init_lens[static_cast<size_t>(w)],
                                              /*is_prefill=*/false);
            s2->inkling2_dflash2->commit_taps(init_taps, 0, init_lens[static_cast<size_t>(w)],
                                              /*is_prefill=*/false);
        }

        // W=1 path: commit_taps(is_prefill=false) followed by propose.
        for (int w = 0; w < 2; ++w) {
            vf::Session* s1 = (w == 0) ? &w1_0 : &w1_1;
            s1->inkling2_dflash2->commit_taps(step_taps[static_cast<size_t>(w)],
                                              init_lens[static_cast<size_t>(w)],
                                              step_lens[static_cast<size_t>(w)],
                                              /*is_prefill=*/false);
            CHECK(s1->inkling2_dflash2->propose(
                      *model->inkling2, anchors[static_cast<size_t>(w)],
                      init_lens[static_cast<size_t>(w)] + step_lens[static_cast<size_t>(w)], {}),
                  "Q4 W=1 propose failed on lane %d", w);
        }

        // W=2 path: Inkling2DFlash2BatchDriver::commit_and_propose.
        vf::Inkling2DFlash2BatchDriver driver(*dflash);
        std::array<vf::Inkling2DFlash2BatchDriver::LaneInput, 2> inputs{};
        for (int w = 0; w < 2; ++w) {
            vf::Session* s2 = (w == 0) ? &w2_0 : &w2_1;
            auto& in = inputs[static_cast<size_t>(w)];
            in.state = &s2->inkling2_dflash2->state;
            in.captured_taps = step_taps[static_cast<size_t>(w)];
            in.committed_count = step_lens[static_cast<size_t>(w)];
            in.valid_tail_start = 0;
            in.position = init_lens[static_cast<size_t>(w)];
            in.next_anchor = anchors[static_cast<size_t>(w)];
            in.remaining_budget = 32;
            in.stopped = false;
            in.nonfinite = false;
            in.commit_taps = true;
            in.allow_draft = true;
        }
        std::vector<Array> deferred_eval;
        vf::Inkling2DFlash2BatchDriver::BatchStats bstats{};
        auto outcomes = driver.commit_and_propose(
            inputs,
            [&](std::span<const int32_t> blk_ids) {
                return embed_tokens_norm(*model->inkling2, blk_ids);
            },
            [&](const Array& h_prop) {
                return compute_raw_logits(h_prop, *model->inkling2, true);
            },
            deferred_eval, /*exact_lanes=*/true, &bstats);
        CHECK(bstats.commit_batch_calls == 1 && bstats.propose_batch_calls == 1,
              "Q4 W=2 commit_and_propose must dispatch both batch commit and batch propose");

        for (int w = 0; w < 2; ++w) {
            vf::Session* s1 = (w == 0) ? &w1_0 : &w1_1;
            vf::Session* s2 = (w == 0) ? &w2_0 : &w2_1;
            check_dflash_state_equal(s2->inkling2_dflash2->state, s1->inkling2_dflash2->state,
                                     "Q4 W=2 vs W=1 commit_taps");
            CHECK(outcomes[static_cast<size_t>(w)].proposed_by_dflash &&
                      outcomes[static_cast<size_t>(w)].next_draft ==
                          s1->inkling2_dflash2->pending_draft.draft_tokens,
                  "Q4 W=2 vs W=1 draft_tokens mismatch on lane %d", w);
        }
    }

    // 8b. End-to-end Q4 W=1 verify_step vs W=2 batch FFI, plus outer c_verify_nax_sdpa non-leakage.
    {
        std::vector<uint32_t> p0 = {4, 8, 12, 16, 20, 24, 28, 32};
        std::vector<uint32_t> p1 = {5, 9, 13, 17, 21, 25, 29, 33};
        const int plen = static_cast<int>(p0.size());

        vf::Session s_exact(*model, 256), s_outer_nax(*model, 256);
        for (vf::Session* s : {&s_exact, &s_outer_nax}) {
            s->history_copy.reset();
            s->attach_inkling2_dflash2(dflash);
        }
        uint32_t ce = 0, cn = 0;
        prefill_session_single(s_exact, p0, &ce);
        prefill_session_single(s_outer_nax, p0, &cn);

        // Outer c_verify_nax_sdpa must not leak into Inkling2DFlash2Session::propose.
        {
            vf::precision::Context exact_ctx;
            exact_ctx.plan = vf::precision::exact;
            const vf::precision::Scope scope(exact_ctx);
            CHECK(s_exact.inkling2_dflash2->propose(*model->inkling2, ce, plen, {}),
                  "Q4 exact propose failed");
        }
        {
            vf::precision::Context nax_ctx;
            nax_ctx.plan = vf::precision::c_verify_nax_sdpa;
            const vf::precision::Scope scope(nax_ctx);
            const uint64_t nax_before = total_nax_calls();
            CHECK(s_outer_nax.inkling2_dflash2->propose(*model->inkling2, cn, plen, {}),
                  "Q4 propose under outer c_verify_nax_sdpa failed");
            CHECK(total_nax_calls() == nax_before,
                  "outer c_verify_nax_sdpa leaked into Inkling2DFlash2Session::propose");
            CHECK(vf::precision::current().plan == vf::precision::c_verify_nax_sdpa,
                  "outer precision scope must remain intact after propose");
        }
        CHECK(s_outer_nax.inkling2_dflash2->pending_draft.draft_tokens ==
                  s_exact.inkling2_dflash2->pending_draft.draft_tokens,
              "propose draft_tokens diverged under outer c_verify_nax_sdpa");

        // Verify outer c_verify_nax_sdpa does not leak into batch driver pre-propose / commit_and_propose.
        for (vf::precision::Plan batch_plan : {vf::precision::exact, vf::precision::c_verify_nax_sdpa}) {
            vf::Session eb0(*model, 256), eb1(*model, 256);
            vf::Session er0(*model, 256), er1(*model, 256);
            for (vf::Session* s : {&eb0, &eb1, &er0, &er1}) {
                s->history_copy.reset();
                s->attach_inkling2_dflash2(dflash);
            }
            uint32_t ecb0 = 0, ecb1 = 0, ecr0 = 0, ecr1 = 0;
            prefill_session_single(eb0, p0, &ecb0);
            prefill_session_single(eb1, p1, &ecb1);
            prefill_session_single(er0, p0, &ecr0);
            prefill_session_single(er1, p1, &ecr1);

            std::array<vf::DFlash2BatchLane, 2> blanes{{{&eb0, ecb0, plen, 24, {}}, {&eb1, ecb1, plen, 24, {}}}};
            std::array<vf::DFlash2BatchStep, 2> bsteps{};
            char err[256]{};
            {
                vf::precision::Context nax_ctx;
                nax_ctx.plan = vf::precision::c_verify_nax_sdpa;
                const vf::precision::Scope scope(nax_ctx);
                const uint64_t nax_before = total_nax_calls();
                CHECK(vf_text_dflash2_verify_inkling2_batch(
                          blanes.data(), 2, batch_plan, bsteps.data(), err, sizeof(err)) == 0,
                      "Q4 W=2 batch failed: %s", err);
                if (batch_plan == vf::precision::exact) {
                    CHECK(total_nax_calls() == nax_before,
                          "outer c_verify_nax_sdpa leaked into exact verify_inkling2_dflash2_lanes");
                }
            }

            std::array<vf::Session*, 2> refs{&er0, &er1};
            std::array<vf::Session*, 2> bats{&eb0, &eb1};
            std::array<uint32_t, 2> rcurs{ecr0, ecr1};
            for (int w = 0; w < 2; ++w) {
                CHECK(refs[static_cast<size_t>(w)]->inkling2_dflash2->propose(
                          *model->inkling2, rcurs[static_cast<size_t>(w)], plen, {}),
                      "Q4 W=1 pre-propose failed on lane %d", w);
                std::vector<uint32_t> rcom;
                refs[static_cast<size_t>(w)]->inkling2_dflash2->verify_step(
                    *model->inkling2, *refs[static_cast<size_t>(w)]->inkling2,
                    refs[static_cast<size_t>(w)]->history_copy, rcurs[static_cast<size_t>(w)],
                    plen, 24, refs[static_cast<size_t>(w)]->context_len, {}, rcom, nullptr, batch_plan);
                CHECK(!bsteps[static_cast<size_t>(w)].nonfinite &&
                          bsteps[static_cast<size_t>(w)].count == rcom.size(),
                      "Q4 E2E W=2 vs W=1 committed count mismatch on lane %d", w);
                for (size_t k = 0; k < rcom.size(); ++k) {
                    CHECK(bsteps[static_cast<size_t>(w)].tokens[k] == rcom[k],
                          "Q4 E2E W=2 vs W=1 committed token %zu mismatch on lane %d", k, w);
                }
                check_dflash_state_equal(bats[static_cast<size_t>(w)]->inkling2_dflash2->state,
                                         refs[static_cast<size_t>(w)]->inkling2_dflash2->state,
                                         "Q4 E2E W=2 vs W=1 ring");
                CHECK(bats[static_cast<size_t>(w)]->inkling2_dflash2->pending_draft.draft_tokens ==
                          refs[static_cast<size_t>(w)]->inkling2_dflash2->pending_draft.draft_tokens,
                      "Q4 E2E W=2 vs W=1 next pending_draft mismatch on lane %d", w);
            }
        }
    }

    std::cout << "[PASS] test_q4_exact_lanes_parity_and_nax_sdpa_scope\n";
}

// Stage 1: 8-round ABBA benchmark for W in {2, 4}.
void run_abba_bench() {
    const auto cfg = make_mini_inkling2_config(true);
    auto dflash = build_synthetic_dflash2(cfg, 8, 4, {0, 10, 22, 34, cfg.num_visits()}, 7002);
    auto model = make_vf_inkling2_model(cfg, dflash, 7001);

    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    for (int W : {2, 4}) {
        // Prepare W prefilled sessions with armed drafts, snapshot their StepMarks and DFlash2 states
        // so every A/B round runs the EXACT same step at 0-ULP!
        std::vector<std::unique_ptr<vf::Session>> ss;
        std::vector<uint32_t> curs(static_cast<size_t>(W));
        std::vector<StepMark> marks;
        struct DFlashSnap {
            int write_cursor, valid_count, next_pos;
            std::vector<int> ring_positions;
            DFlash2Proposal pending_draft;
            int32_t pending_position;
            Array ring{0.0f};
        };
        std::vector<DFlashSnap> dsnaps(static_cast<size_t>(W));
        const int plen = 32;
        for (int w = 0; w < W; ++w) {
            std::vector<uint32_t> prompt;
            for (int i = 0; i < plen; ++i) {
                prompt.push_back(static_cast<uint32_t>((13 * w + 7 * i + 5) % (cfg.unpadded_vocab_size - 1) + 1));
            }
            ss.push_back(std::make_unique<vf::Session>(*model, 512));
            ss.back()->history_copy.reset();
            ss.back()->attach_inkling2_dflash2(dflash);
            prefill_session_single(*ss.back(), prompt, &curs[static_cast<size_t>(w)]);
            ss.back()->inkling2_dflash2->maybe_prepropose(
                *model->inkling2, ss.back()->history_copy, curs[static_cast<size_t>(w)], plen, {});
            mx::synchronize();
            marks.push_back(ss.back()->inkling2->capture_step_mark(/*retain_rings=*/true));
            auto& df = *ss.back()->inkling2_dflash2;
            dsnaps[static_cast<size_t>(w)] = {
                df.state.write_cursor, df.state.valid_count, df.state.next_pos,
                df.state.ring_positions, df.pending_draft, df.pending_position, df.state.ring,
            };
        }

        auto restore_all = [&] {
            for (int w = 0; w < W; ++w) {
                ss[static_cast<size_t>(w)]->inkling2->restore_step_mark(marks[static_cast<size_t>(w)]);
                auto& df = *ss[static_cast<size_t>(w)]->inkling2_dflash2;
                const auto& sn = dsnaps[static_cast<size_t>(w)];
                df.state.write_cursor = sn.write_cursor;
                df.state.valid_count = sn.valid_count;
                df.state.next_pos = sn.next_pos;
                df.state.ring_positions = sn.ring_positions;
                df.state.ring = sn.ring;
                df.pending_draft = sn.pending_draft;
                df.pending_position = sn.pending_position;
                df.sentinel.reset();
                df.valid = true;
            }
        };

        auto run_batched = [&](std::vector<vf::DFlash2BatchStep>& out) {
            restore_all();
            std::vector<vf::DFlash2BatchLane> blanes(static_cast<size_t>(W));
            out.assign(static_cast<size_t>(W), {});
            for (int w = 0; w < W; ++w) {
                blanes[static_cast<size_t>(w)] = {
                    ss[static_cast<size_t>(w)].get(), curs[static_cast<size_t>(w)], plen, 16, {},
                };
            }
            char err[256]{};
            mx::synchronize();
            const auto t0 = std::chrono::steady_clock::now();
            CHECK(vf_text_dflash2_verify_inkling2_batch(
                      blanes.data(), static_cast<size_t>(W), vf::precision::exact,
                      out.data(), err, sizeof(err)) == 0,
                  "bench batched failed: %s", err);
            mx::synchronize();
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };

        auto run_serial = [&](std::vector<vf::DFlash2BatchStep>& out) {
            restore_all();
            out.assign(static_cast<size_t>(W), {});
            char err[256]{};
            mx::synchronize();
            const auto t0 = std::chrono::steady_clock::now();
            for (int w = 0; w < W; ++w) {
                vf::DFlash2BatchLane lane{
                    ss[static_cast<size_t>(w)].get(), curs[static_cast<size_t>(w)], plen, 16, {},
                };
                CHECK(vf_text_dflash2_verify_inkling2_batch(
                          &lane, 1, vf::precision::exact, &out[static_cast<size_t>(w)],
                          err, sizeof(err)) == 0,
                      "bench serial failed: %s", err);
            }
            mx::synchronize();
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };

        // Warmup 2 rounds + verify 0-ULP parity between batched and serial.
        std::vector<vf::DFlash2BatchStep> ref_out, bat_out;
        for (int warm = 0; warm < 2; ++warm) {
            (void)run_serial(ref_out);
            (void)run_batched(bat_out);
        }
        for (int w = 0; w < W; ++w) {
            CHECK(bat_out[static_cast<size_t>(w)].count == ref_out[static_cast<size_t>(w)].count,
                  "bench W=%d lane %d count mismatch", W, w);
            for (uint32_t k = 0; k < bat_out[static_cast<size_t>(w)].count; ++k) {
                CHECK(bat_out[static_cast<size_t>(w)].tokens[k] == ref_out[static_cast<size_t>(w)].tokens[k],
                      "bench W=%d lane %d token %u mismatch", W, w, k);
            }
        }

        // Measure peak memory separately for serial vs batched.
        mx::synchronize();
        mx::clear_cache();
        mx::reset_peak_memory();
        (void)run_serial(ref_out);
        const size_t peak_serial = mx::get_peak_memory();

        mx::synchronize();
        mx::clear_cache();
        mx::reset_peak_memory();
        (void)run_batched(bat_out);
        const size_t peak_batched = mx::get_peak_memory();

        // 8 rounds ABBA (16 batched + 16 serial samples).
        std::vector<double> t_bat, t_ser;
        t_bat.reserve(16);
        t_ser.reserve(16);
        for (int r = 0; r < 8; ++r) {
            t_bat.push_back(run_batched(bat_out));
            t_ser.push_back(run_serial(ref_out));
            t_ser.push_back(run_serial(ref_out));
            t_bat.push_back(run_batched(bat_out));
        }

        const double med_ser = median(t_ser);
        const double med_bat = median(t_bat);
        const double speedup = med_ser / med_bat;
        const double peak_ser_mib = static_cast<double>(peak_serial) / (1024.0 * 1024.0);
        const double peak_bat_mib = static_cast<double>(peak_batched) / (1024.0 * 1024.0);
        const double delta_peak_mib = peak_bat_mib - peak_ser_mib;
        std::printf(
            "ABBA W=%d (8 rounds, 16+16 samples): serial_med=%.3f ms, batched_med=%.3f ms, "
            "speedup=%.2fx, peak_serial=%.2f MiB, peak_batched=%.2f MiB, delta_peak=%.2f MiB, 0-ULP=PASS\n",
            W, med_ser, med_bat, speedup, peak_ser_mib, peak_bat_mib, delta_peak_mib);
        std::fflush(stdout);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const auto t0 = std::chrono::steady_clock::now();
    mx::set_default_device(mx::Device::gpu);
    mx::set_cache_limit(size_t{128} << 20);
    mx::reset_peak_memory();

    bool bench_only = false;
    bool bench_swa_verify = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") {
            bench_only = true;
        } else if (std::string_view(argv[i]) == "--bench-swa-verify") {
            bench_swa_verify = true;
        }
    }

    try {
        if (bench_swa_verify) {
            run_swa_verify_abba_bench();
        } else if (bench_only) {
            run_abba_bench();
        } else {
            test_forward_mtp_verify_batch_external_taps_mixed();
            test_multi_lane_prefill_and_decode_commit_taps();
            test_w2_to_w4_parity_hetero_accept_and_history_copy();
            test_rollback_and_cross_lane_qnan_isolation();
            test_w1_invalid_args_env0_and_cpu();
            test_swa_verify_batch_mechanical_gates();
            test_nax_sdpa_single_and_batch_and_rollback();
            test_q4_exact_lanes_parity_and_nax_sdpa_scope();
        }
        mx::synchronize();
        mx::clear_cache();
    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << '\n';
        return 1;
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double peak_mib = static_cast<double>(mx::get_peak_memory()) / (1024.0 * 1024.0);
    std::cout << "All native_inkling2_dflash2 " << (bench_only ? "bench" : "tests")
              << " passed in " << secs << "s (peak_metal_mib=" << peak_mib
              << ", failures=" << failures << ")\n";
    return failures == 0 ? 0 : 1;
}
