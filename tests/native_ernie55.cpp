// clang++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -Itests -isystem "$MLX_ROOT/include" \
//   tests/native_ernie55.cpp native/ernie55.cpp -L"$MLX_ROOT/lib" \
//   -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -o /tmp/native_ernie55

#include "ernie55.hpp"
#include "ernie55_blocks.hpp"
#include "ernie55_snapshot.hpp"
#include "history_copy.hpp"
#include "history_copy_fixture.hpp"

#include <mlx/memory.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <string_view>
#include <utility>

namespace vf::ernie55::detail {
extern std::atomic<uint64_t> ernie55_collected_pool_pages;
}  // namespace vf::ernie55::detail

namespace {

using namespace vf::ernie55;

void check(bool condition, std::string_view description) {
    if (!condition) throw std::runtime_error(std::string(description));
}

Array random_array(const mx::Shape& shape, mx::Dtype dtype, std::mt19937& rng, float scale = 0.11f) {
    size_t count = 1;
    for (int dim : shape) count *= dim;
    std::vector<float> values(count);
    for (auto& value : values) value = (static_cast<int>(rng() % 1025) - 512) * (scale / 512.0f);
    return mx::astype(Array(values.data(), shape), dtype);
}

Ernie55Config fixture_config(bool with_dspark = false, int max_pos = 1100, int num_layers = 4,
                             int compress_ratio = 128) {
    Ernie55Config cfg;
    cfg.vocab_size = 96;
    cfg.hidden_size = 64;
    cfg.num_hidden_layers = num_layers;
    cfg.intermediate_size = 128;
    cfg.max_position_embeddings = max_pos;
    cfg.compress_ratios.clear();
    for (int l = 0; l < num_layers; ++l) {
        cfg.compress_ratios.push_back((l % 4 == 3) ? -2 : compress_ratio);
    }
    cfg.num_attention_heads = 4;
    cfg.head_dim = cfg.v_head_dim = 64;
    cfg.qk_nope_head_dim = cfg.qk_rope_head_dim = 32;
    cfg.q_lora_rank = 64;
    cfg.kv_lora_rank = 64;
    cfg.o_groups = 2;
    cfg.o_lora_rank = 128;
    cfg.vha_rank = 4;
    cfg.hybrid_mla_num_attention_heads = cfg.hybrid_mla_num_key_value_heads = 4;
    cfg.hybrid_mla_q_lora_rank = cfg.hybrid_mla_kv_lora_rank = 64;
    cfg.hybrid_mla_qk_nope_head_dim = cfg.hybrid_mla_qk_rope_head_dim = 32;
    cfg.hybrid_mla_v_head_dim = 32;
    cfg.index_n_heads = 4;
    cfg.index_head_dim = 64;
    cfg.index_topk = 4;
    cfg.sliding_window = 12;
    cfg.moe_latent_size = cfg.moe_intermediate_size = 64;
    cfg.n_routed_experts = 4;
    cfg.num_experts_per_tok = 2;
    cfg.dspark_num_stages = with_dspark ? 3 : 0;
    cfg.dspark_block_size = 7;
    cfg.dspark_markov_rank = 16;
    cfg.dspark_noise_token_id = 3;
    cfg.dspark_target_layer_ids = {num_layers - 3, num_layers - 2, num_layers - 1};
    return cfg;
}

Ernie55Model fixture(bool with_dspark = false, int max_pos = 1100, int num_layers = 4,
                     bool packable_head = false, bool tied_head = false, int compress_ratio = 128,
                     bool stream_head = false) {
    auto config = fixture_config(with_dspark, max_pos, num_layers, compress_ratio);
    if (packable_head) config.hidden_size = 128;
    config.tie_word_embeddings = tied_head;
    Ernie55Model model(std::move(config), with_dspark);
    const auto& cfg = model.config;
    std::mt19937 rng(81);
    const int d = cfg.hidden_size;
    const int m = cfg.mhc_proj_dim();
    const auto load = [&](std::string key, mx::Shape shape, mx::Dtype dtype = mx::bfloat16) {
        model.load_tensor(std::move(key), random_array(shape, dtype, rng));
    };
    const auto norm = [&](std::string key, int dim) {
        model.load_tensor(std::move(key), mx::ones({dim}, mx::bfloat16));
    };
    const auto fp8 = [&](std::string key, int out, int in) {
        std::vector<uint8_t> values(static_cast<size_t>(out) * in);
        const std::array<uint8_t, 8> codes = {0x14, 0x18, 0x20, 0x22, 0x94, 0x98, 0xA0, 0xA2};
        for (auto& value : values) value = codes[rng() % codes.size()];
        model.load_tensor(key + "_scale_inv", mx::full({(out + 127) / 128, (in + 127) / 128}, 0.3f));
        model.load_tensor(std::move(key), Array(values.data(), {out, in}, mx::uint8));
    };

    load("model.embed_tokens.weight", {cfg.vocab_size, d});
    if (packable_head) {
        Array head(mx::allocator::malloc(static_cast<size_t>(cfg.vocab_size) * d * sizeof(uint16_t)),
                   {cfg.vocab_size, d}, mx::bfloat16);
        auto* bits = head.data<uint16_t>();
        for (size_t i = 0; i < head.size(); ++i) {
            bits[i] = static_cast<uint16_t>(0x3d00 + rng() % 1024);
        }
        bits[13] = 0x8000;
        if (stream_head) {
            const std::unique_ptr<FILE, decltype(&std::fclose)> file(std::tmpfile(), std::fclose);
            check(bool(file), "create ERNIE head fixture file");
            const int fd = fileno(file.get());
            constexpr off_t offset = 37;
            check(pwrite(fd, bits, head.nbytes(), offset) == static_cast<ssize_t>(head.nbytes()),
                  "write ERNIE head fixture");
            const auto before = model.weight_bytes();
            check(model.try_load_packed_lm_head(fd, offset), "ERNIE load from fd must pack");
            const auto& packed = std::get<vf::dsv41::packed_head::PackedHead>(model.lm_head);
            check(model.weight_bytes() - before == packed.nbytes(), "ERNIE count actual packed bytes");
            bool duplicate = false;
            try {
                model.try_load_packed_lm_head(fd, offset);
            } catch (const std::invalid_argument&) {
                duplicate = true;
            }
            check(duplicate, "ERNIE fd loader rejects duplicate head");
        } else {
            model.load_tensor("lm_head.weight", std::move(head));
        }
    } else {
        load("lm_head.weight", {cfg.vocab_size, d});
    }
    load("model.mhc_contract.hc_head_fn", {cfg.mhc_flat_dim(), cfg.hc_mult}, mx::float32);
    load("model.mhc_contract.hc_head_base", {cfg.hc_mult}, mx::float32);
    model.load_tensor("model.mhc_contract.hc_head_scale", Array({0.8f}));
    norm("model.norm.weight", d);
    model.load_tensor("model.lm_head.multimax_ranges", mx::astype(Array({0.1f, 0.25f, 0.3f, 0.0f}), mx::bfloat16));
    model.load_tensor("model.lm_head.multimax_ts", mx::astype(Array({-0.13f, 0.28f, -0.10f, -0.03f}), mx::bfloat16));

    for (int layer = 0; layer < cfg.num_hidden_layers; ++layer) {
        const std::string prefix = "model.layers." + std::to_string(layer) + ".";
        const auto attn = prefix + "self_attn.";
        const auto core = attn + "core_attention.";
        for (const std::string_view branch : {"self_attention_hyper_connection.", "mlp_hyper_connection."}) {
            const auto mix = prefix + std::string(branch);
            load(mix + "mapping_proj.weight", {cfg.mhc_flat_dim(), m}, mx::float32);
            load(mix + "bias", {m}, mx::float32);
            for (const char* alpha : {"alpha_pre", "alpha_post", "alpha_res"}) {
                model.load_tensor(mix + alpha, Array({1.0f}));
            }
        }
        norm(prefix + "input_layernorm.weight", d);
        norm(prefix + "post_attention_layernorm.weight", d);
        load(attn + "vha_postmix_U", {4, 4});
        load(attn + "vha_postmix_V", {4, 4});
        if (cfg.is_hca_layer(layer)) {
            load(attn + "linear_q_down_proj.weight", {64, d});
            norm(attn + "q_layernorm.weight", 64);
            fp8(attn + "linear_q_up_proj.weight", 256, 64);
            load(attn + "linear_kv_proj.weight", {64, d});
            norm(attn + "kv_layernorm.weight", 64);
            load(core + "attn_sink", {4}, mx::float32);
            load(core + "compressor.ape", {cfg.compress_ratios[layer], 64}, mx::float32);
            load(core + "compressor.linear_wkv.weight", {64, d});
            load(core + "compressor.linear_wgate.weight", {64, d});
            norm(core + "compressor.norm.weight", 64);
            fp8(attn + "linear_o_group_proj", 256, 128);
            load(attn + "gate_proj.weight", {256, 64});
            load(attn + "o_proj.weight", {d, 256});
        } else {
            load(attn + "q_a_proj.weight", {64, d});
            norm(attn + "q_a_layernorm.weight", 64);
            load(attn + "q_b_proj.weight", {256, 64});
            fp8(attn + "kv_a_proj_with_mqa.weight", 96, d);
            norm(attn + "kv_a_layernorm.weight", 64);
            fp8(attn + "kv_b_proj.weight", 256, 64);
            load(core + "softmax_offset", {4});
            load(core + "indexer.wq_b.weight", {256, 64});
            load(core + "indexer.wk.weight", {64, d});
            norm(core + "indexer.k_norm.weight", 64);
            load(core + "indexer.k_norm.bias", {64});
            load(core + "indexer.weights_proj.weight", {4, d});
            load(attn + "gate_proj.weight", {128, 64});
            load(attn + "o_proj.weight", {d, 128});
        }
        if (cfg.is_moe_layer(layer)) {
            const auto moe = prefix + "block_sparse_moe.";
            load(moe + "gate.weight", {4, d});
            load(moe + "gate.weight_1", {4, d});
            load(moe + "e_score_correction_bias", {4}, mx::float32);
            model.load_tensor(moe + "gate.routed_scaling_factor_param", Array({1.0f, 1.7f, 2.1f, 3.0f}));
            load(moe + "fc1_latent_proj.weight", {64, d});
            load(moe + "fc2_latent_proj.weight", {d, 64});
            norm(moe + "latent_norm.weight", 64);
            load(moe + "shared_experts.w1.weight", {64, d});
            load(moe + "shared_experts.w2.weight", {d, 64});
            load(moe + "shared_experts.w3.weight", {64, d});
            for (int projection = 0; projection < 3; ++projection) {
                std::vector<uint32_t> packed(4 * 64 * 8);
                for (auto& word : packed) word = rng();
                const auto scales = mx::full({4, 64, 2}, Array(uint8_t{122}), mx::uint8);
                model.load_expert_bank(layer, projection, Array(packed.data(), {4, 64, 8}), scales);
            }
        } else {
            fp8(prefix + "mlp.gate_proj.weight", 128, d);
            load(prefix + "mlp.up_proj.weight", {128, d});
            load(prefix + "mlp.down_proj.weight", {d, 128});
        }
    }
    if (with_dspark) {
        const int cap_dim = static_cast<int>(cfg.dspark_target_layer_ids.size()) * d;
        fp8("model.mtp.feature_projection.weight", d, cap_dim);
        norm("model.mtp.feature_norm.weight", d);
        load("model.mtp.mhc_contract.hc_head_fn", {cfg.mhc_flat_dim(), cfg.hc_mult}, mx::float32);
        load("model.mtp.mhc_contract.hc_head_base", {cfg.hc_mult}, mx::float32);
        model.load_tensor("model.mtp.mhc_contract.hc_head_scale", Array({0.8f}));
        norm("model.mtp.norm.weight", d);
        load("model.mtp.markov_head.markov_w1.weight", {cfg.dspark_markov_rank, cfg.vocab_size});
        load("model.mtp.markov_head.markov_w2.weight", {cfg.vocab_size, cfg.dspark_markov_rank});
        load("model.mtp.confidence_head.projection.weight", {1, d + cfg.dspark_markov_rank});
        for (int s = 0; s < cfg.dspark_num_stages; ++s) {
            const std::string prefix = "model.mtp." + std::to_string(s) + ".";
            const auto attn = prefix + "self_attn.";
            const auto core = attn + "core_attention.";
            for (const std::string_view branch : {"self_attention_hyper_connection.", "mlp_hyper_connection."}) {
                const auto mix = prefix + std::string(branch);
                load(mix + "mapping_proj.weight", {cfg.mhc_flat_dim(), m}, mx::float32);
                load(mix + "bias", {m}, mx::float32);
                for (const char* alpha : {"alpha_pre", "alpha_post", "alpha_res"}) {
                    model.load_tensor(mix + alpha, Array({1.0f}));
                }
            }
            norm(prefix + "input_layernorm.weight", d);
            norm(prefix + "post_attention_layernorm.weight", d);
            load(attn + "vha_postmix_U", {4, 4});
            load(attn + "vha_postmix_V", {4, 4});
            load(attn + "linear_q_down_proj.weight", {64, d});
            norm(attn + "q_layernorm.weight", 64);
            fp8(attn + "linear_q_up_proj.weight", 256, 64);
            load(attn + "linear_kv_proj.weight", {64, d});
            norm(attn + "kv_layernorm.weight", 64);
            load(core + "attn_sink", {4}, mx::float32);
            fp8(attn + "linear_o_group_proj", 256, 128);
            load(attn + "gate_proj.weight", {256, 64});
            load(attn + "o_proj.weight", {d, 256});
            const auto moe = prefix + "block_sparse_moe.";
            load(moe + "gate.weight", {4, d});
            load(moe + "gate.weight_1", {4, d});
            load(moe + "e_score_correction_bias", {4}, mx::float32);
            model.load_tensor(moe + "gate.routed_scaling_factor_param", Array({1.0f, 1.7f, 2.1f, 3.0f}));
            load(moe + "fc1_latent_proj.weight", {64, d});
            load(moe + "fc2_latent_proj.weight", {d, 64});
            norm(moe + "latent_norm.weight", 64);
            load(moe + "shared_experts.w1.weight", {64, d});
            load(moe + "shared_experts.w2.weight", {d, 64});
            load(moe + "shared_experts.w3.weight", {64, d});
            for (int projection = 0; projection < 3; ++projection) {
                std::vector<uint32_t> packed(4 * 64 * 8);
                for (auto& word : packed) word = rng();
                const auto scales = mx::full({4, 64, 2}, Array(uint8_t{122}), mx::uint8);
                model.load_expert_bank(s, projection, Array(packed.data(), {4, 64, 8}), scales, true);
            }
        }
    }
    model.finish_weights();
    return model;
}

Array slice(const Array& a, int start, int end) {
    return mx::slice(a, {start, 0}, {end, a.shape(1)});
}

void identical(const Array& a, const Array& b, std::string_view label) {
    check(a.shape() == b.shape(), label);
    const auto x = mx::contiguous(mx::astype(a, mx::float32));
    const auto y = mx::contiguous(mx::astype(b, mx::float32));
    mx::eval(x, y);
    size_t different = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < x.size(); ++i) {
        const float lhs = x.data<float>()[i];
        const float rhs = y.data<float>()[i];
        check(std::isfinite(lhs) && std::isfinite(rhs), "nonfinite trunk output");
        different += std::bit_cast<uint32_t>(lhs) != std::bit_cast<uint32_t>(rhs);
        max_abs = std::max(max_abs, std::abs(lhs - rhs));
    }
    if (different) {
        std::cerr << label << ": " << different << '/' << x.size() << " values differ, max abs " << max_abs << '\n';
        throw std::runtime_error(std::string(label));
    }
    std::cout << label << ": " << x.size() << " values at 0 ULP\n";
}

void test_packed_head() {
    constexpr auto env = "VESPERFORGE_PACKED_HEAD";
    const char* current = std::getenv(env);
    const auto saved = current ? std::optional<std::string>(current) : std::nullopt;
    unsetenv(env);
    namespace head = vf::dsv41::packed_head;
    auto packed = fixture(false, 1100, 4, true);
    check(std::holds_alternative<head::PackedHead>(packed.lm_head), "eligible head packs by default");
    auto tied = fixture(false, 1100, 4, true, true);
    check(std::holds_alternative<LinearWeight>(tied.lm_head), "tied head must stay dense");
    setenv(env, "0", 1);
    auto stock = fixture(false, 1100, 4, true);
    check(std::holds_alternative<LinearWeight>(stock.lm_head), "packed head control must keep BF16 weights");
    unsetenv(env);
    check(stock.weight_bytes() - packed.weight_bytes() ==
              std::get<LinearWeight>(stock.lm_head).nbytes() -
                  std::get<head::PackedHead>(packed.lm_head).nbytes(),
          "model must account for exactly the packed head saving");

    const auto stock_bytes = stock.weight_bytes();
    const auto& stock_weight = std::get<LinearWeight>(stock.lm_head).weight;
    for (const bool from_fd : {false, true}) {
        bool rejected = false;
        try {
            if (from_fd) stock.try_load_packed_lm_head(-1, 0);
            else stock.load_tensor("lm_head.weight", stock_weight);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected && std::holds_alternative<LinearWeight>(stock.lm_head) &&
              stock.weight_bytes() == stock_bytes, "finished dense head cannot be replaced");
    }

    auto streamed = fixture(false, 1100, 4, true, false, 128, true);
    const auto identity = compute_identity(stock);
    check(compute_identity(packed) == identity && compute_identity(streamed) == identity,
          "snapshot identity across dense, packed and file-packed heads");
    streamed.streamed_embed_standby.stream_tables = &streamed;
    streamed.streamed_embed_standby.stream_lookup = +[](const void*, const uint32_t*, size_t, uint8_t*, uint8_t*, uint8_t*) {
        return false;
    };
    const int32_t prompt[]{1, 7, 18, 42};
    const int32_t next = 23;
    Ernie55Session streamed_session(streamed), stock_session(stock);
    identical(forward_prefill(streamed, streamed_session, prompt, vf::precision::exact, true),
              forward_prefill(stock, stock_session, prompt, vf::precision::exact, true),
              "streamed ERNIE prefill");
    Ernie55Session* streamed_lane = &streamed_session;
    Ernie55Session* stock_lane = &stock_session;
    identical(forward_decode_batch(streamed, {&streamed_lane, 1}, {&next, 1}),
              forward_decode_batch(stock, {&stock_lane, 1}, {&next, 1}),
              "streamed ERNIE decode");

    check(streamed.evict_embedding() > 0 && compute_identity(streamed) == identity,
          "snapshot identity after switching to streamed embeddings");

    const int k = packed.config.hidden_size;
    const int n = packed.config.vocab_size;
    for (int rows = 1; rows <= 33; ++rows) {
        std::mt19937 rng(191);
        std::vector<uint16_t> values(2 + size_t(rows) * k);
        for (auto& bits : values) {
            bits = static_cast<uint16_t>(0x3c00 + rng() % 768);
            if (rng() & 2) bits |= 0x8000;
        }
        const auto backing = mx::view(Array(values.data(), {static_cast<int>(values.size())},
                                                mx::uint16), mx::bfloat16);
        const auto x = mx::reshape(mx::slice(backing, {2}, {2 + rows * k}), {rows, k});
        mx::eval(x);
        check(x.offset() == 4, "packed head fixture must have a 4-byte offset");
        identical(ernie55_head_project(x, stock.lm_head, true),
                  ernie55_head_project(x, packed.lm_head, true), "packed head GPU parity");
        if (rows == 1) {
            mx::set_default_device(mx::Device::cpu);
            identical(ernie55_head_project(x, stock.lm_head, true),
                      ernie55_head_project(x, packed.lm_head, true), "packed head CPU parity");
            mx::set_default_device(mx::Device::gpu);
        }

        if (rows >= 16 && mx::metal::is_nax_available()) {
            const auto& w = std::get<head::PackedHead>(packed.lm_head);
            identical(head::nax(w, x), ernie55_head_project(x, packed.lm_head, false),
                      "packed head NAX dispatch");
        }
        if (rows != 4) continue;
        values[2] = 0x7fc0;
        values[2 + k] = 0x7f80;
        values[2 + 2 * k] = 0xff80;
        const auto poisoned = mx::view(
            Array(values.data() + 2, {rows, k}, mx::uint16), mx::bfloat16);
        const auto a = ernie55_head_project(poisoned, stock.lm_head, true);
        const auto b = ernie55_head_project(poisoned, packed.lm_head, true);
        mx::eval(a, b);
        for (int row = 0; row < 3; ++row) {
            const auto pair = mx::concatenate({slice(poisoned, row, row + 1), slice(x, 3, 4)}, 0);
            const auto narrow = ernie55_head_project(pair, packed.lm_head, true);
            mx::eval(narrow);
            for (int i = 0; i < n; ++i) {
                const float expected = a.data<float>()[row * n + i];
                const float actual = narrow.data<float>()[i];
                check(std::isnan(expected) ? std::isnan(actual) : actual == expected,
                      "narrow packed head must preserve nonfinite classification and sign");
            }
            identical(slice(narrow, 1, 2), slice(a, 3, 4), "packed head must isolate nonfinite rows");
        }
        for (int i = 0; i < 3 * n; ++i) {
            const float expected = a.data<float>()[i];
            const float actual = b.data<float>()[i];
            if (i < n) {
                check(std::isnan(expected) && std::isnan(actual), "packed head must preserve qNaN");
            } else {
                const auto inf = std::numeric_limits<float>::infinity();
                const float value = i < 2 * n ? inf : -inf;
                check(expected == value && actual == value, "packed head must preserve signed infinity");
            }
        }
        identical(slice(a, 3, rows), slice(b, 3, rows), "packed head nonfinite row isolation");
        identical(slice(b, 3, rows), ernie55_head_project(slice(x, 3, rows), stock.lm_head, true),
                  "nonfinite inputs must leave other rows unchanged");
    }
    if (saved) setenv(env, saved->c_str(), 1);
    else unsetenv(env);
}

void test_trunk() {
    auto model = fixture();
    const auto& hca0 = std::get<Ernie55HcaWeights>(model.layers[0].attention);
    check(hca0.linear_o_group_proj.out_dim == model.config.hca_o_group_total_out_dim() &&
          hca0.linear_o_group_proj.weight.flags().row_contiguous &&
          hca0.linear_o_group_proj.scales.flags().row_contiguous &&
          static_cast<int>(hca0.cached_o_groups.size()) == model.config.o_groups,
          "HCA keeps contiguous checkpoint buffers and per-group prefill views");
    check(model.contract.hc_head_fn_t.has_value() && model.contract.hc_head_fn.ndim() == 0 &&
          model.layers[0].attention_mix.mapping_proj_t.has_value() &&
          model.layers[0].attention_mix.mapping_proj.ndim() == 0 &&
          model.layers[0].mlp_mix.mapping_proj_t.has_value() &&
          model.layers[0].mlp_mix.mapping_proj.ndim() == 0,
          "finish_weights pretransposes mHC projections and releases raw weights");
    std::array<int32_t, 134> sequence{};
    for (size_t i = 0; i < sequence.size(); ++i) sequence[i] = (11 * i + 1) % model.config.vocab_size;
    const std::span<const int32_t> tokens = sequence;
    constexpr int split = 126;
    Ernie55Session whole(model, true);
    auto full = forward_prefill(model, whole, tokens, vf::precision::exact, true, true);
    check(whole.capture && whole.capture->start == 0 &&
          whole.capture->rows.shape() == mx::Shape{134, 192}, "capture geometry");
    Ernie55Session chunked(model, true);
    auto prefix = forward_prefill(model, chunked, tokens.first(split), vf::precision::exact, true, true);
    const auto mark = chunked.capture_mark();
    auto suffix = forward_prefill(model, chunked, tokens.subspan(split), vf::precision::exact, true, true);
    identical(mx::concatenate({prefix, suffix}, 0), full, "one segment vs split prefill");
    identical(chunked.capture->rows, slice(whole.capture->rows, split, 134), "capture suffix");
    chunked.truncate(split + 1);
    identical(chunked.capture->rows, slice(whole.capture->rows, split, split + 1), "capture after truncate");
    identical(forward_prefill(model, chunked, tokens.subspan(split + 1), vf::precision::exact, true, true),
              slice(full, split + 1, 134), "truncate across compression boundary");
    chunked.restore_mark(mark);
    check(chunked.position() == split && chunked.capture->start == 0, "restore position and capture");
    identical(chunked.capture->rows, slice(whole.capture->rows, 0, split), "capture after restore");
    std::vector<Array> decode;
    Ernie55Session* lane = &chunked;
    for (size_t i = split; i < tokens.size(); ++i) {
        decode.push_back(forward_decode_batch(model, {&lane, 1}, tokens.subspan(i, 1)));
    }
    identical(mx::concatenate(decode, 0), slice(full, split, 134), "token decode vs prefill");

    Ernie55Session first(model, true), second(model, true), third(model, true), fourth(model, true);
    std::array sessions{&first, &second, &third, &fourth};
    std::array<PrefillLane, 4> ragged;
    std::vector<Array> expected;
    for (int i = 0; i < 4; ++i) {
        const int end = 130 + i;
        const int start = 123 + 2 * i;
        forward_prefill(model, *sessions[i], tokens.first(start), vf::precision::exact, false, true);
        ragged[i] = {sessions[i], tokens.subspan(start, end - start)};
        expected.push_back(slice(full, start, end));
    }
    identical(forward_prefill_cohort(model, ragged, vf::precision::exact, true, true),
              mx::concatenate(expected, 0), "ragged W=4 prefill");
    std::array<int32_t, 4> next{};
    expected.clear();
    for (int i = 0; i < 4; ++i) {
        next[i] = tokens[130 + i];
        expected.push_back(slice(full, 130 + i, 131 + i));
    }
    identical(forward_decode_batch(model, sessions, next), mx::concatenate(expected, 0), "batched W=4 decode");

    std::vector<int32_t> long_tokens(1027);
    for (size_t i = 0; i < long_tokens.size(); ++i) long_tokens[i] = sequence[i % sequence.size()];
    Ernie55Session internal_chunks(model, true), external_chunks(model);
    const auto internal = forward_prefill(model, internal_chunks, long_tokens, vf::precision::exact, false, true);
    const std::span<const int32_t> long_input = long_tokens;
    forward_prefill(model, external_chunks, long_input.first(1024), vf::precision::exact, false, true);
    identical(internal, forward_prefill(model, external_chunks, long_input.subspan(1024),
                                        vf::precision::exact, false, true),
              "automatic 1024-row chunk boundary");
    check(internal_chunks.position() == static_cast<int>(long_tokens.size()) &&
          internal_chunks.capture->rows.shape() == mx::Shape{1027, 192}, "capture across chunk boundary");
}

uint32_t greedy_id(const Array& logits_row) {
    Array readout = vf::verify_readout(logits_row);
    mx::eval(readout);
    const uint32_t* ptr = readout.data<uint32_t>();
    check(ptr[0] != 0, "nonfinite greedy readout");
    return ptr[1];
}

void test_dspark_streamed_and_evicted_embedding() {
    const auto resident = fixture(true);
    const auto table = mx::contiguous(resident.embed_tokens);
    mx::eval(table);
    auto streamed = resident;
    vf::glm_mmap_embed::Source source;
    source.vocab_size = resident.config.vocab_size;
    source.hidden_size = resident.config.hidden_size;
    source.bits = 0;
    source.stream_tables = &table;
    source.stream_lookup = [](const void* context, const uint32_t* ids, size_t count,
                              uint8_t* weights, uint8_t*, uint8_t*) {
        const auto& table = *static_cast<const Array*>(context);
        const size_t row_bytes = table.shape(1) * sizeof(uint16_t);
        for (size_t i = 0; i < count; ++i) {
            std::memcpy(weights + i * row_bytes,
                        table.data<uint8_t>() + ids[i] * row_bytes, row_bytes);
        }
        return true;
    };
    streamed.streamed_embed = source;
    streamed.embed_tokens = Array(0.0f);

    const auto run = [&](auto& model, size_t width, float temperature, bool evict) {
        std::vector<Ernie55Session> sessions;
        sessions.reserve(width);
        std::vector<Array> logits;
        std::vector<DsparkProposeLane> drafts;
        std::vector<std::vector<int32_t>> inputs(width);
        DsparkProposeOptions opts;
        opts.gamma = 2;
        opts.return_step_logits = true;
        opts.eval_confidence = false;
        opts.temperature = temperature;
        opts.sample_seed = 81;
        for (size_t lane = 0; lane < width; ++lane) {
            auto& session = sessions.emplace_back(model);
            const int32_t prompt[]{1, 7, static_cast<int32_t>(18 + lane), 42};
            logits.push_back(forward_prefill(model, session, prompt, vf::precision::exact, false, true));
            drafts.push_back({&*session.dspark_state, greedy_id(logits.back()), opts});
        }
        if (evict) {
            model.streamed_embed_standby = source;
            check(model.evict_embedding() == table.nbytes(), "evict the resident embedding after prefill");
        }

        if (evict && width == 1) {
            bool rejected = false;
            try {
                (void)propose_dspark_block(
                    model.config, *model.dspark, model.embed_tokens, model.lm_head,
                    &model.multimax, *drafts[0].state, drafts[0].anchor_token, opts);
            } catch (const std::logic_error& error) {
                rejected = std::string_view(error.what()) == "ERNIE 5.5 embedding table is unavailable";
            }
            check(rejected, "missing embedding source must fail closed");
        }

        std::vector<DsparkProposal> proposals;
        const auto hits = dspark_batch_propose_hit_count();
        if (width == 1) {
            proposals.push_back(propose_dspark_block(
                model.config, *model.dspark, model.embed_tokens, model.lm_head, &model.multimax,
                *drafts[0].state, drafts[0].anchor_token, opts, &model.streamed_embed));
        } else {
            proposals = propose_dspark_block_batch(
                model.config, *model.dspark, model.embed_tokens, model.lm_head, &model.multimax,
                drafts, &model.streamed_embed);
            const bool batched = temperature == 0 && ernie55_batch_propose_enabled();
            check(dspark_batch_propose_hit_count() == hits + batched, "exercise batch and fallback dispatch");
        }

        std::vector<VerifyLane> verify;
        std::vector<std::vector<uint32_t>> tokens;
        for (size_t lane = 0; lane < width; ++lane) {
            const auto& proposal = proposals[lane];
            check(proposal.step_logits.has_value() && !proposal.draft_tokens.empty(), "DSpark produced drafts and logits");
            logits.push_back(*proposal.step_logits);
            tokens.push_back(proposal.draft_tokens);
            inputs[lane].push_back(static_cast<int32_t>(drafts[lane].anchor_token));
            inputs[lane].insert(inputs[lane].end(), proposal.draft_tokens.begin(), proposal.draft_tokens.end());
            verify.push_back({&sessions[lane], inputs[lane]});
        }
        const auto verified = forward_dspark_verify(model, verify);
        for (size_t lane = 0; lane < width; ++lane) {
            tokens.push_back(verified[lane].emitted_tokens);
            Ernie55Session* session = &sessions[lane];
            const auto next = static_cast<int32_t>(verified[lane].next_anchor);
            logits.push_back(forward_decode_batch(model, {&session, 1}, {&next, 1}));
        }
        return std::pair{std::move(tokens), std::move(logits)};
    };

    for (size_t width : {1, 2, 3}) {
        for (float temperature : {0.0f, 0.8f}) {
            auto reference = resident;
            const auto [tokens, logits] = run(reference, width, temperature, false);
            for (bool evict : {false, true}) {
                auto evicted = resident;
                const auto [got_tokens, got_logits] = run(evict ? evicted : streamed, width, temperature, evict);
                check(tokens == got_tokens, "streamed DSpark drafts and verify tokens match at 0 bit diff");
                for (size_t i = 0; i < logits.size(); ++i) {
                    identical(got_logits[i], logits[i], "streamed DSpark prefill, draft and decode logits");
                }
            }
        }
    }
}

void test_nax_prefill_parity() {
    auto model = fixture();
    std::array<int32_t, 134> sequence{};
    for (size_t i = 0; i < sequence.size(); ++i) sequence[i] = (11 * i + 1) % model.config.vocab_size;
    const std::span<const int32_t> tokens = sequence;

    Ernie55Session exact_sess(model);
    Ernie55Session nax_sess(model);
    auto exact_logits = forward_prefill(model, exact_sess, tokens, vf::precision::exact, true, true);
    auto nax_logits = forward_prefill(model, nax_sess, tokens, vf::precision::exact, true, false);
    auto ex = mx::contiguous(mx::astype(exact_logits, mx::float32));
    auto nx = mx::contiguous(mx::astype(nax_logits, mx::float32));
    mx::eval(ex, nx);
    check(ex.shape() == nx.shape(), "nax prefill shape");
    float max_abs = 0.0f;
    float max_val = 0.0f;
    double sum_abs = 0.0;
    int rows_gt_005 = 0;
    int argmax_matches = 0;
    const int n_rows = ex.shape(0);
    const int vocab = ex.shape(1);
    for (int r = 0; r < n_rows; ++r) {
        float row_diff = 0.0f;
        int best_e = 0, best_n = 0;
        float best_ev = -1e30f, best_nv = -1e30f;
        for (int c = 0; c < vocab; ++c) {
            const float lhs = ex.data<float>()[static_cast<size_t>(r) * vocab + c];
            const float rhs = nx.data<float>()[static_cast<size_t>(r) * vocab + c];
            check(std::isfinite(lhs) && std::isfinite(rhs), "nonfinite nax prefill output");
            const float diff = std::abs(lhs - rhs);
            max_abs = std::max(max_abs, diff);
            max_val = std::max(max_val, std::abs(lhs));
            row_diff = std::max(row_diff, diff);
            sum_abs += diff;
            if (lhs > best_ev) { best_ev = lhs; best_e = c; }
            if (rhs > best_nv) { best_nv = rhs; best_n = c; }
        }
        if (row_diff > 0.05f) ++rows_gt_005;
        if (best_e == best_n) ++argmax_matches;
    }
    const double mean_abs = sum_abs / static_cast<double>(ex.size());
    const uint32_t exact_last = greedy_id(slice(exact_logits, 133, 134));
    const uint32_t nax_last = greedy_id(slice(nax_logits, 133, 134));
    std::cout << "nax prefill parity: max_abs=" << max_abs << " max_val=" << max_val
              << " mean_abs=" << mean_abs << " rows_gt_005=" << rows_gt_005 << "/" << n_rows
              << " argmax_matches=" << argmax_matches << "/" << n_rows
              << " exact_argmax=" << exact_last << " nax_argmax=" << nax_last << '\n';
    check(mean_abs < 0.05 && exact_last == nax_last, "nax prefill parity");
}

void test_dspark_end_to_end() {
    auto model = fixture(true, 2200);
    check(model.dspark.has_value(), "dspark weights loaded");
    check(model.dspark->mhc_contract.hc_head_fn_t.has_value() &&
          model.dspark->mhc_contract.hc_head_fn.ndim() == 0 &&
          model.dspark->stages[0].attn_mhc.mapping_proj_t.has_value() &&
          model.dspark->stages[0].attn_mhc.mapping_proj.ndim() == 0,
          "finish_weights pretransposes DSpark mHC projections");
    check(model.layers[0].attention_mix.bias_f32->shape() == mx::Shape{32} &&
          model.layers[0].mlp_mix.bias_f32->shape() == mx::Shape{32} &&
          model.contract.hc_head_base.shape() == mx::Shape{8},
          "finish_weights packs trunk mHC coefficients");

    // 1. Greedy generation with 3-stage DSpark vs plain single-token decode across the 128 boundary.
    std::vector<int32_t> prompt(122);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>((7 * i + 5) % model.config.vocab_size);

    Ernie55Session plain_sess(model);
    Ernie55Session dspark_sess(model);
    const auto plain_seed_logits = forward_prefill(model, plain_sess, prompt, vf::precision::exact, false, true);
    const auto dspark_seed_logits = forward_prefill(model, dspark_sess, prompt, vf::precision::exact, false, true);
    identical(plain_seed_logits, dspark_seed_logits, "dspark prefill seed parity");
    check(dspark_sess.dspark_ready() && !dspark_sess.capture.has_value(), "dspark ready without capture bloat");

    const auto saved_mark = dspark_sess.capture_mark();
    uint32_t plain_tok = greedy_id(plain_seed_logits);
    uint32_t dspark_tok = greedy_id(dspark_seed_logits);
    check(plain_tok == dspark_tok, "initial seed token match");

    constexpr int gen_steps = 18;
    std::vector<uint32_t> plain_gen{plain_tok};
    Ernie55Session* plain_lane = &plain_sess;
    for (int step = 1; step < gen_steps; ++step) {
        int32_t inp = static_cast<int32_t>(plain_tok);
        plain_tok = greedy_id(forward_decode_batch(model, {&plain_lane, 1}, {&inp, 1}));
        plain_gen.push_back(plain_tok);
    }

    std::vector<uint32_t> dspark_gen{dspark_tok};
    while (static_cast<int>(dspark_gen.size()) < gen_steps) {
        const int remaining = gen_steps - static_cast<int>(dspark_gen.size());
        const int draft_limit = std::min({model.config.dspark_block_size, remaining - 1, kDefaultSwaSlack - 1});
        DsparkProposeOptions opts;
        opts.gamma = draft_limit;
        opts.exact_lanes = true;
        opts.eval_confidence = false;
        const auto proposal = draft_limit > 0
            ? propose_dspark_block(model.config, *model.dspark, model.embed_tokens, model.lm_head,
                                   &model.multimax, *dspark_sess.dspark_state, dspark_tok, opts)
            : DsparkProposal{};
        std::vector<int32_t> verify_ids;
        verify_ids.reserve(1 + proposal.draft_tokens.size());
        verify_ids.push_back(static_cast<int32_t>(dspark_tok));
        for (uint32_t dt : proposal.draft_tokens) {
            verify_ids.push_back(static_cast<int32_t>(dt));
        }
        const VerifyLane lane{&dspark_sess, verify_ids};
        const auto verify = forward_dspark_verify(model, {&lane, 1}).front();
        for (uint32_t emitted : verify.emitted_tokens) {
            if (static_cast<int>(dspark_gen.size()) < gen_steps) {
                dspark_gen.push_back(emitted);
            }
        }
        dspark_tok = verify.next_anchor;
    }

    check(plain_gen == dspark_gen, "dspark greedy 0-bit-diff vs plain decode");
    check(dspark_sess.position() == plain_sess.position(), "dspark committed position matches plain");
    check(dspark_sess.dspark_state->committed_length() == dspark_sess.position(),
          "dspark ring length matches trunk position");
    int32_t tail_plain = static_cast<int32_t>(plain_gen.back());
    int32_t tail_dspark = static_cast<int32_t>(dspark_gen.back());
    Ernie55Session* dspark_lane = &dspark_sess;
    identical(forward_decode_batch(model, {&plain_lane, 1}, {&tail_plain, 1}),
              forward_decode_batch(model, {&dspark_lane, 1}, {&tail_dspark, 1}),
              "post-dspark decode logits 0-ULP vs plain");

    // Exercise production draft options with the target still in exact decode mode.
    dspark_sess.restore_mark(saved_mark);
    std::vector<uint32_t> auto_gen{plain_gen[0]};
    bool ran_verify = false;
    bool ran_conf_fallback = false;
    setenv("VESPERFORGE_ERNIE55_DSPARK_CONF", "0", 1);
    setenv("VESPERFORGE_ERNIE55_DSPARK_K", "999999999999999999999999", 1);
    const auto tail_opts = dspark_probe_options(3, false);
    check(tail_opts.gamma == 3 && !tail_opts.eval_confidence && tail_opts.confidence_threshold == 0.0f,
          "DSpark clamps oversized K to the available tail and disables confidence at zero");
    setenv("VESPERFORGE_ERNIE55_DSPARK_CONF", "2", 1);
    const auto clamped_opts = dspark_probe_options(3, false);
    check(clamped_opts.eval_confidence && clamped_opts.confidence_threshold == 1.0f,
          "DSpark caps positive confidence thresholds at one");
    for (const char* threshold : {"0.0001", "1"}) {
        setenv("VESPERFORGE_ERNIE55_DSPARK_K", "4", 1);
        setenv("VESPERFORGE_ERNIE55_DSPARK_CONF", threshold, 1);
        const auto opts = dspark_probe_options(model.config.dspark_block_size, false);
        unsetenv("VESPERFORGE_ERNIE55_DSPARK_K");
        unsetenv("VESPERFORGE_ERNIE55_DSPARK_CONF");
        check(opts.gamma == 4 && opts.eval_confidence && !opts.exact_lanes &&
              opts.confidence_threshold == std::strtof(threshold, nullptr),
              "DSpark probe options select K and confidence independently of target precision");
        const auto proposal = propose_dspark_block(
            model.config, *model.dspark, model.embed_tokens, model.lm_head, &model.multimax,
            *dspark_sess.dspark_state, auto_gen.back(), opts);
        check(proposal.raw_block_size == 4, "DSpark honors the K override");
        const int32_t anchor = static_cast<int32_t>(auto_gen.back());
        if (proposal.draft_tokens.empty()) {
            check(opts.confidence_threshold == 1.0f, "low threshold keeps drafts for target verification");
            auto_gen.push_back(greedy_id(forward_decode_batch(
                model, {&dspark_lane, 1}, {&anchor, 1}, vf::precision::exact, opts.exact_lanes)));
            ran_conf_fallback = true;
        } else {
            std::vector<int32_t> ids{anchor};
            ids.insert(ids.end(), proposal.draft_tokens.begin(), proposal.draft_tokens.end());
            const VerifyLane lane{&dspark_sess, ids};
            const auto verify =
                forward_dspark_verify(model, {&lane, 1}, vf::precision::exact, opts.exact_lanes).front();
            auto_gen.insert(auto_gen.end(), verify.emitted_tokens.begin(), verify.emitted_tokens.end());
            ran_verify = true;
        }
    }
    check(ran_verify && ran_conf_fallback && std::equal(auto_gen.begin(), auto_gen.end(), plain_gen.begin()) &&
          dspark_sess.position() == static_cast<int>(prompt.size() + auto_gen.size() - 1) &&
          dspark_sess.dspark_state->committed_length() == dspark_sess.position(),
          "DSpark auto draft with K and confidence matches the plain W=1 greedy prefix at 0 bit diff");

    // 2. Restore savepoint and verify stop-token truncation leaves trunk and DSpark aligned.
    dspark_sess.restore_mark(saved_mark);
    check(dspark_sess.position() == static_cast<int>(prompt.size()), "dspark savepoint restore position");
    check(dspark_sess.dspark_state->committed_length() == static_cast<int>(prompt.size()),
          "dspark savepoint restore ring length");
    const uint32_t stop_tok = plain_gen[1];
    std::array<uint32_t, 1> stops{stop_tok};
    std::array<int32_t, 3> stop_verify{static_cast<int32_t>(plain_gen[0]),
                                       static_cast<int32_t>(plain_gen[1]),
                                       static_cast<int32_t>(plain_gen[2])};
    const VerifyLane stop_lane{&dspark_sess, stop_verify, stops};
    const auto stop_res = forward_dspark_verify(model, {&stop_lane, 1}).front();
    check(stop_res.emitted_tokens.size() == 1 && stop_res.emitted_tokens[0] == stop_tok,
          "stop token halts verified prefix");
    check(dspark_sess.position() == static_cast<int>(prompt.size()) + 1 &&
          dspark_sess.dspark_state->committed_length() == dspark_sess.position(),
          "stop token leaves only anchor committed");

    // 3. Long multi-chunk prefill streams into DSpark rings without capture bloat.
    std::vector<int32_t> long_prompt(2100);
    for (size_t i = 0; i < long_prompt.size(); ++i) {
        long_prompt[i] = static_cast<int32_t>((13 * i + 3) % model.config.vocab_size);
    }
    Ernie55Session long_sess(model);
    forward_prefill(model, long_sess, long_prompt, vf::precision::exact, false, false);
    check(!long_sess.capture.has_value(), "long prefill keeps capture empty when DSpark streams");
    check(long_sess.dspark_ready() && long_sess.dspark_state->committed_length() == 2100,
          "long prefill streams DSpark state across chunks");
    std::vector<Array> dspark_roots;
    long_sess.dspark_state->collect_roots(dspark_roots);
    size_t dspark_bytes = 0;
    for (const auto& r : dspark_roots) dspark_bytes += r.nbytes();
    check(dspark_bytes <= 4 * 1024 * 1024, "dspark ring state bounded under 4 MiB");
    std::cout << "dspark end-to-end: " << gen_steps << " tokens 0-bit-diff, long prefill ring="
              << dspark_bytes << " bytes\n";
}

void test_small_batch_async_eval_parity() {
    auto model = fixture(true, 1100, 10);
    std::array<int32_t, 24> tokens{};
    for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<int32_t>((5 * i + 3) % model.config.vocab_size);
    const std::span<const int32_t> span = tokens;

    Ernie55Session ref_sess(model);
    auto ref_logits = forward_prefill(model, ref_sess, span, vf::precision::exact, true, true);
    Ernie55Session dec_sess(model);
    forward_prefill(model, dec_sess, span.first(18), vf::precision::exact, false, true);
    std::vector<Array> dec_rows;
    Ernie55Session* lane = &dec_sess;
    for (size_t i = 18; i < tokens.size(); ++i) {
        dec_rows.push_back(forward_decode_batch(model, {&lane, 1}, span.subspan(i, 1)));
    }
    identical(mx::concatenate(dec_rows, 0), slice(ref_logits, 18, 24), "10L rows<64 async_eval decode 0-ULP");
    std::vector<Array> roots;
    dec_sess.collect_roots(roots);
    mx::synchronize();
    for (const auto& r : roots) check(r.is_available(), "no dangling lazy graph after async_eval decode");
}

void test_want_readout_parity() {
    auto model = fixture(false, 1200, 10);
    std::array<int32_t, 20> p0{};
    std::array<int32_t, 20> p1{};
    for (size_t i = 0; i < 20; ++i) {
        p0[i] = static_cast<int32_t>((3 * i + 1) % model.config.vocab_size);
        p1[i] = static_cast<int32_t>((7 * i + 2) % model.config.vocab_size);
    }
    const std::span<const int32_t> s0 = p0;
    const std::span<const int32_t> s1 = p1;

    // 1. Single-lane want_readout = false returns 0 rows and keeps state 0-ULP identical.
    Ernie55Session ref0(model);
    (void)forward_prefill(model, ref0, s0.first(16), vf::precision::exact, false, true, true);
    auto ref0_cont = forward_prefill(model, ref0, s0.subspan(16, 4), vf::precision::exact, false, true, true);

    Ernie55Session skip0(model);
    auto empty0 = forward_prefill(model, skip0, s0.first(16), vf::precision::exact, false, true, false);
    check(empty0.shape(0) == 0, "single-lane want_readout=false must return 0 rows");
    auto got0_cont = forward_prefill(model, skip0, s0.subspan(16, 4), vf::precision::exact, false, true, true);
    identical(got0_cont, ref0_cont, "ernie55 single-lane want_readout=false continuation 0-ULP");

    // 2. Cohort: all want_readout=false returns 0 rows.
    Ernie55Session all_a(model), all_b(model);
    std::array<PrefillLane, 2> all_skip{{{&all_a, s0.first(16), false}, {&all_b, s1.first(16), false}}};
    auto all_empty = forward_prefill_cohort(model, all_skip, vf::precision::exact, false, true);
    check(all_empty.shape(0) == 0, "all-skip cohort must return 0 rows");

    // 3. Cohort: mixed {false, true} returns 2 rows with lane 1 matching ref 0-ULP and lane 0 state intact.
    Ernie55Session ref1(model);
    auto ref1_logits = forward_prefill(model, ref1, s1.first(16), vf::precision::exact, false, true, true);

    Ernie55Session mix_a(model), mix_b(model);
    std::array<PrefillLane, 2> mixed{{{&mix_a, s0.first(16), false}, {&mix_b, s1.first(16), true}}};
    auto mixed_logits = forward_prefill_cohort(model, mixed, vf::precision::exact, false, true);
    check(mixed_logits.shape(0) == 2, "mixed cohort must keep lane-indexed rows");
    identical(slice(mixed_logits, 1, 2), ref1_logits, "mixed cohort emitted lane 0-ULP");
    auto mix_a_cont = forward_prefill(model, mix_a, s0.subspan(16, 4), vf::precision::exact, false, true, true);
    identical(mix_a_cont, ref0_cont, "mixed cohort skipped lane continuation 0-ULP");
}

bool bits_equal(const Array& a, const Array& b) {
    const auto x = mx::contiguous(a), y = mx::contiguous(b);
    mx::eval(x, y);
    return x.shape() == y.shape() && x.dtype() == y.dtype() &&
           std::memcmp(x.data<void>(), y.data<void>(), x.nbytes()) == 0;
}

void test_single_mxfp4_moe(LatentMoeWeights w, const Ernie55Config& cfg) {
    constexpr int width = 2048;
    constexpr int top_k = 10;
    constexpr int hidden = 64;
    std::mt19937 rng(381);
    const auto dense = [&](int out, int in) {
        return LinearWeight::make_dense(random_array({out, in}, mx::bfloat16, rng));
    };
    w.gate = dense(512, hidden);
    w.gate_1 = dense(512, hidden);
    w.fc1_latent_proj = dense(width, hidden);
    w.fc2_latent_proj = dense(hidden, width);
    w.shared_w1 = dense(hidden, hidden);
    w.shared_w2 = dense(hidden, hidden);
    w.shared_w3 = dense(hidden, hidden);
    w.e_score_correction_bias = mx::zeros({512}, mx::float32);
    w.routed_scaling_factor_param = mx::ones({512}, mx::float32);
    w.latent_norm = random_array({width}, mx::bfloat16, rng, 1.0f);
    const auto x = random_array({1, hidden}, mx::bfloat16, rng);
    constexpr char env[] = "VESPERFORGE_ERNIE55_MXFP4_DECODE";
    const char* value = std::getenv(env);
    const auto saved = value ? std::optional<std::string>(value) : std::nullopt;
    for (bool exact : {false, true}) {
        const auto before = latent_moe_mxfp4_single_dispatches;
        const auto [routed, shared] = latent_moe_forward_split(x, w, cfg, exact);
        check(latent_moe_mxfp4_single_dispatches == before + 1,
              "single-row Latent MoE forward must dispatch the fused gate and up kernel once");
        ::setenv(env, "0", 1);
        const auto [routed_stock, shared_stock] = latent_moe_forward_split(x, w, cfg, exact);
        if (saved) ::setenv(env, saved->c_str(), 1);
        else ::unsetenv(env);
        check(latent_moe_mxfp4_single_dispatches == before + 1,
              "stock single-row Latent MoE must bypass the fused gate and up kernel");
        check(bits_equal(routed, routed_stock) && bits_equal(shared, shared_stock),
              "single-row Latent MoE forward must match stock at 0 ULP");
    }

    const auto ids = mx::reshape(mx::arange(0, 7 * top_k, 7, mx::uint32), {1, top_k});
    const auto compare = [&](const Array& z, bool exceptional) {
        const auto before = latent_moe_mxfp4_single_dispatches;
        std::optional<Array> inverse;
        const auto actual = project_latent_moe_routes(z, ids, w, cfg, true, inverse);
        check(!inverse && latent_moe_mxfp4_single_dispatches == before + 1,
              "single-row exact MoE must dispatch the fused gate and up kernel once");
        const auto stock = project_latent_moe_stock(z, ids, w, cfg, true, inverse);
        if (!exceptional) {
            check(bits_equal(actual, stock), "4-byte-offset single-row MoE must match stock at 0 ULP");
            return;
        }
        const auto nan = mx::isnan(actual);
        check(bits_equal(nan, mx::isnan(stock)) && bits_equal(mx::isinf(actual), mx::isinf(stock)) &&
              bits_equal(mx::where(nan, mx::zeros_like(actual), actual),
                         mx::where(nan, mx::zeros_like(stock), stock)),
              "single-row MoE must preserve non-NaN bits and NaN classification");
    };
    const auto storage = random_array({width + 2}, mx::bfloat16, rng, 0.5f);
    const auto offset = mx::reshape(mx::slice(storage, {2}, {width + 2}), {1, width});
    mx::eval(offset);
    check(offset.offset() == 4 && reinterpret_cast<uintptr_t>(offset.data<mx::bfloat16_t>()) % 16 == 4,
          "single-row MoE must cover an address offset by 4 bytes");
    compare(offset, false);
    for (uint16_t bits : {0x7fc0, 0x7f80, 0xff80, 0x0001, 0x8001, 0x0000, 0x8000}) {
        const auto value = std::bit_cast<mx::bfloat16_t>(bits);
        compare(mx::broadcast_to(Array(&value, {1, 1}, mx::bfloat16), {1, width}), true);
    }
    std::cout << "single-row MXFP4 MoE matches stock at 0 ULP\n";
}

void test_wide_exact_mxfp4_moe() {
    constexpr int width = 2048;
    constexpr int top_k = 10;
    constexpr int first = 205;
    constexpr int last = 512;
    const Ernie55Config cfg;
    LatentMoeWeights w;
    const auto make_bank = [](unsigned seed) {
        auto packed = mx::random::bits({512, width, width / 8}, mx::random::key(seed));
        auto scales = mx::random::randint(121, 126, {512, width, width / 32}, mx::uint8,
                                          mx::random::key(seed + 1));
        mx::eval(packed, scales);
        return Mxfp4ExpertBank3D::make(packed, scales);
    };
    w.w1_bank = make_bank(801);
    w.w2_bank = make_bank(803);
    w.w3_bank = make_bank(805);
    test_single_mxfp4_moe(w, cfg);

    const auto compare_routes = [&](const Array& z, const Array& ids, bool fused_expected) {
        std::optional<Array> stock_inverse;
        auto stock = project_latent_moe_stock(z, ids, w, cfg, true, stock_inverse);
        std::optional<Array> inverse;
        auto actual = project_latent_moe_routes(z, ids, w, cfg, true, inverse);
        check(!fused_expected || !inverse, "wide exact union must preserve route order");
        if (stock_inverse) stock = mx::take(stock, *stock_inverse, 0);
        if (inverse) actual = mx::take(actual, *inverse, 0);
        return std::pair{std::move(actual), std::move(stock)};
    };

    check(!latent_moe_mxfp4_decode_supported(mx::zeros({205, width}, mx::bfloat16),
              mx::zeros({205, top_k}, mx::uint32), w, false),
          "non-exact MXFP4 must use stock at 205 rows");
    for (int rows : {224, last + 1}) {
        check(!latent_moe_mxfp4_decode_supported(mx::zeros({rows, width}, mx::bfloat16),
                  mx::zeros({rows, top_k}, mx::uint32), w, true),
              "exact MXFP4 must use stock outside the qualified wide rows");
    }

    std::mt19937 rng(381);
    for (int rows : {first, 216, 223, 225, 384, last}) {
        auto storage = random_array({rows * width + 2}, mx::bfloat16, rng, 0.5f);
        auto z = mx::reshape(mx::slice(storage, {2}, {rows * width + 2}), {rows, width});
        std::vector<uint32_t> data(rows * top_k + 1);
        for (int row = 0; row < rows; ++row) {
            for (int k = 0; k < top_k; ++k) {
                data[1 + row * top_k + k] = (row * 19 + k * 7) % 512;
            }
        }
        const Array route_storage(data.data(), {rows * top_k + 1}, mx::uint32);
        auto ids = mx::reshape(mx::slice(route_storage, {1}, {rows * top_k + 1}), {rows, top_k});
        mx::eval(z, ids);
        check(z.offset() == 4 && reinterpret_cast<uintptr_t>(z.data<mx::bfloat16_t>()) % 16 == 4 &&
              ids.offset() == 4 && reinterpret_cast<uintptr_t>(ids.data<uint32_t>()) % 16 == 4,
              "wide exact MXFP4 must cover 4-byte offsets");
        check(latent_moe_mxfp4_decode_supported(z, ids, w, true),
              "qualified wide exact MXFP4 must select union");
        const auto [actual, stock] = compare_routes(z, ids, true);
        check(bits_equal(actual, stock), "wide exact MXFP4 must match stock at 0 ULP");

        if (rows != first) continue;
        const auto nonfinite = mx::broadcast_to(mx::reshape(mx::astype(
            Array({std::numeric_limits<float>::quiet_NaN(),
                   std::numeric_limits<float>::infinity(),
                   -std::numeric_limits<float>::infinity()}), mx::bfloat16), {3, 1}), {3, width});
        const auto edge = mx::concatenate({nonfinite, mx::slice(z, {3, 0}, {rows, width})}, 0);
        const auto [edge_actual, edge_stock] = compare_routes(edge, ids, true);
        const auto actual_nan = mx::isnan(edge_actual);
        const auto stock_nan = mx::isnan(edge_stock);
        check(bits_equal(actual_nan, stock_nan) &&
              bits_equal(mx::isinf(edge_actual), mx::isinf(edge_stock)),
              "wide exact MXFP4 must preserve NaN and infinity classifications");
        check(bits_equal(mx::where(actual_nan, mx::zeros_like(edge_actual), edge_actual),
                         mx::where(stock_nan, mx::zeros_like(edge_stock), edge_stock)),
              "wide exact MXFP4 must preserve every non-NaN bit");
        check(bits_equal(mx::slice(edge_actual, {3 * top_k, 0}, {rows * top_k, width}),
                         mx::slice(actual, {3 * top_k, 0}, {rows * top_k, width})),
              "NaN and infinity in one row must not affect other rows");

        constexpr char env[] = "VESPERFORGE_ERNIE55_MXFP4_DECODE";
        const char* value = std::getenv(env);
        const auto saved = value ? std::optional<std::string>(value) : std::nullopt;
        ::setenv(env, "0", 1);
        const bool enabled_with_env_off = latent_moe_mxfp4_decode_supported(z, ids, w, true);
        const auto [fallback, reference] = compare_routes(z, ids, false);
        if (saved) ::setenv(env, saved->c_str(), 1);
        else ::unsetenv(env);
        check(!enabled_with_env_off && bits_equal(fallback, reference),
              "ENV=0 must use the wide stock projection at 0 ULP");

        const auto saved_device = mx::default_device();
        mx::set_default_device(mx::Device::cpu);
        const bool enabled_on_cpu = latent_moe_mxfp4_decode_supported(z, ids, w, true);
        mx::set_default_device(saved_device);
        check(!enabled_on_cpu, "CPU must use the wide stock projection");
    }
    std::cout << "wide exact MXFP4 MoE matches stock at 0 ULP\n";
}

Array decode_one(const Ernie55Model& model, Ernie55Session& session, int32_t token) {
    Ernie55Session* lane = &session;
    return forward_decode_batch(model, {&lane, 1}, {&token, 1});
}

std::vector<uint32_t> dspark_drafts(const Ernie55Model& model, const Ernie55Session& session, uint32_t token) {
    DsparkProposeOptions opts;
    opts.gamma = 7;
    opts.exact_lanes = true;
    opts.eval_confidence = false;
    return propose_dspark_block(model.config, *model.dspark, model.embed_tokens, model.lm_head,
                                &model.multimax, *session.dspark_state, token, opts).draft_tokens;
}

// The greedy tokens after a prompt, decoded one row at a time.
struct GreedyChain {
    GreedyChain(const Ernie55Model& model, std::vector<int32_t> prompt_ids, int count)
        : model(model), prompt(std::move(prompt_ids)) {
        Ernie55Session session(model);
        const auto seed = forward_prefill(model, session, prompt, vf::precision::exact, false, true);
        tokens.push_back(static_cast<int32_t>(greedy_id(seed)));
        for (int i = 0; i < count; ++i) {
            logits.push_back(decode_one(model, session, tokens.back()));
            tokens.push_back(static_cast<int32_t>(greedy_id(logits.back())));
        }
        drafts = dspark_drafts(model, session, static_cast<uint32_t>(tokens.back()));
    }

    Ernie55Session replay() const {
        Ernie55Session copy(model);
        (void)forward_prefill(model, copy, prompt, vf::precision::exact, false, true);
        return copy;
    }

    // Decode the rest of the chain after `done` inputs. Every row and the final DSpark proposal
    // must match the plain decode.
    void check_tail(Ernie55Session& lane, size_t done) const {
        check(lane.position() == static_cast<int>(prompt.size() + done) && lane.dspark_ready(),
              "a draft step must leave the trunk and DSpark at the accepted prefix");
        for (size_t i = done; i < logits.size(); ++i) {
            check(bits_equal(decode_one(model, lane, tokens[i]), logits[i]),
                  "logits after draft steps differ from single-row decode");
        }
        check(dspark_drafts(model, lane, static_cast<uint32_t>(tokens.back())) == drafts,
              "DSpark drafts after draft steps differ from single-row decode");
    }

    const Ernie55Model& model;
    std::vector<int32_t> prompt;
    std::vector<int32_t> tokens;  // tokens[0] is the first input after the prompt.
    std::vector<Array> logits;    // logits[i] follows tokens[i].
    std::vector<uint32_t> drafts;
};

std::vector<int32_t> copy_prompt(const Ernie55Model& model, int length, int seed) {
    std::vector<int32_t> prompt(static_cast<size_t>(length));
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = static_cast<int32_t>((5 * i + 11 * static_cast<size_t>(seed) + i / 7) % model.config.vocab_size);
    }
    return prompt;
}

struct CopyStep {
    int start;  // Trunk position of the first verified row.
    int rows;   // Rows verified, counting the current token.
    int kept;   // Rows that stay in the trunk.
};

struct CopyLane {
    const GreedyChain& chain;
    int corrupt = 0;             // Index of the history token that differs from the chain, or 0.
    uint32_t stop = UINT32_MAX;  // The copy must end before this token.
    vf::HistoryCopyDraft copy{};
    size_t done = 0;
    std::vector<CopyStep> steps{};
};

// Decode the lanes together with copy drafts until one of them nears the end of its chain.
void check_copy_lanes(const Ernie55Model& model, std::vector<CopyLane>& lanes) {
    std::vector<Ernie55Session> sessions;
    for (auto& lane : lanes) {
        sessions.push_back(lane.chain.replay());
        auto past = lane.chain.tokens;
        if (lane.corrupt) {
            auto& token = past[static_cast<size_t>(lane.corrupt)];
            token = (token + 1) % model.config.vocab_size;
        }
        lane.copy.restore(repeated_history(past), sessions.back().position());
    }
    const size_t last = lanes.front().chain.logits.size() - 2;
    while (std::all_of(lanes.begin(), lanes.end(), [&](const auto& lane) { return lane.done < last; })) {
        std::vector<std::array<int32_t, 8>> inputs(lanes.size());
        std::vector<int> copied;
        std::vector<VerifyLane> verify;
        for (size_t i = 0; i < lanes.size(); ++i) {
            auto& lane = lanes[i];
            inputs[i][0] = lane.chain.tokens[lane.done];
            const int limit = std::min(static_cast<int>(last - lane.done) - 1,
                                       ernie55_copy_cap(static_cast<int>(lanes.size())));
            copied.push_back(lane.copy.propose(static_cast<uint32_t>(inputs[i][0]), sessions[i].position(), limit,
                                               std::span{inputs[i]}.subspan(1), [&](uint32_t t) { return t == lane.stop; }));
            lane.steps.push_back({sessions[i].position(), copied[i] + 1, 0});
            verify.push_back({&sessions[i], {inputs[i].data(), static_cast<size_t>(copied[i]) + 1}});
        }
        const auto results = forward_dspark_verify(model, verify);
        for (size_t i = 0; i < lanes.size(); ++i) {
            auto& lane = lanes[i];
            const auto& emitted = results[i].emitted_tokens;
            auto& step = lane.steps.back();
            // The first draft that differs from the chain ends the prefix that the trunk keeps.
            step.kept = 1;
            while (step.kept < step.rows && inputs[i][static_cast<size_t>(step.kept)] ==
                                                lane.chain.tokens[lane.done + static_cast<size_t>(step.kept)]) {
                ++step.kept;
            }
            check(results[i].kept_verify_rows == step.kept && results[i].accepted_drafts == step.kept - 1 &&
                  static_cast<int>(emitted.size()) == step.kept,
                  "a copy step must stop at the first wrong draft");
            check(sessions[i].position() == step.start + step.kept &&
                  sessions[i].dspark_state->committed_length() == step.start + step.kept,
                  "a copy step must truncate the trunk and DSpark after the kept rows");
            check(std::equal(emitted.begin(), emitted.end(),
                             lane.chain.tokens.begin() + static_cast<std::ptrdiff_t>(lane.done) + 1),
                  "a copy step must emit the greedy tokens");
            lane.copy.settle(copied[i], copied[i], results[i].accepted_drafts);
            lane.copy.append(std::vector<uint32_t>(inputs[i].begin(), inputs[i].begin() + results[i].kept_verify_rows));
            lane.done += static_cast<size_t>(results[i].kept_verify_rows);
        }
    }
    for (size_t i = 0; i < lanes.size(); ++i) lanes[i].chain.check_tail(sessions[i], lanes[i].done);
}

void test_copy_drafts_match_single_row_decode() {
    const auto model = fixture(true);
    std::vector<std::unique_ptr<GreedyChain>> chains;
    for (int i = 0; i < 4; ++i) {
        chains.push_back(std::make_unique<GreedyChain>(model, copy_prompt(model, 17 + 6 * i, i), 20));
    }
    for (int width = 1; width <= 4; ++width) {
        const int cap = ernie55_copy_cap(width);
        // Full acceptance, a rejected third draft, a rejected first draft and a stop token.
        for (int first = 0; first < 4; ++first) {
            std::vector<CopyLane> lanes;
            for (int i = 0; i < width; ++i) {
                const auto& chain = *chains[static_cast<size_t>(i)];
                const int kind = (first + i) % 4;
                lanes.push_back({chain, kind == 1 ? 3 : kind == 2 ? 1 : 0});
                if (kind == 3) lanes.back().stop = static_cast<uint32_t>(chain.tokens[3]);
            }
            check_copy_lanes(model, lanes);
            for (int i = 0; i < width; ++i) {
                const auto& lane = lanes[static_cast<size_t>(i)];
                const auto& tokens = lane.chain.tokens;
                const auto& stats = lane.copy.stats;
                const int kind = (first + i) % 4;
                const auto stop = std::find(tokens.begin() + 1, tokens.end(), static_cast<int32_t>(lane.stop));
                const int until_stop = static_cast<int>(stop - tokens.begin()) - 1;
                check(lane.steps.front().rows - 1 == std::min(cap, until_stop),
                      "the first step must copy up to the cap or the stop token");
                if (kind == 0) {
                    check(stats.steps >= 2 && stats.accepted == stats.draft_tokens,
                          "a true continuation must keep every copied token");
                } else if (kind == 1) {
                    check(stats.accepted >= 1 && stats.accepted < stats.draft_tokens,
                          "a wrong third token must keep the copied tokens before it");
                } else if (kind == 2) {
                    check(stats.steps >= 1 && stats.accepted < stats.draft_tokens,
                          "a wrong first token must reject the copy");
                }
            }
        }
    }
    std::cout << "copy drafts match single-row decode at W=1..4\n";
}

void test_copy_rejection_across_ring_block_and_page_boundaries() {
    const auto model = fixture(true, 4200);
    const auto& cfg = model.attention_configs;
    const int block = cfg.front().compress_ratio;
    for (int boundary : {cfg.front().hca_swa_ring_size(), block, 2 * block, cfg.back().mla_page_rows}) {
        const GreedyChain chain(model, copy_prompt(model, boundary - 3, 1), 14);
        const GreedyChain other(model, copy_prompt(model, boundary - 1, 2), 14);
        for (int width : {1, 2}) {
            for (int corrupt : {0, 1, 2, 3, 6}) {
                std::vector<CopyLane> lanes{{chain, corrupt}};
                if (width == 2) lanes.push_back({other});
                check_copy_lanes(model, lanes);
                // The first step starts three rows before the boundary and verifies rows past it.
                const auto& step = lanes[0].steps.front();
                const int rows = ernie55_copy_cap(width) + 1;
                check(step.start == boundary - 3 && step.rows == rows && step.start + step.rows > boundary,
                      "the first copy must cross the boundary");
                check(step.kept == (corrupt > 0 && corrupt < rows ? corrupt : rows),
                      "the first copy must end at the requested rejection");
                const auto& stats = lanes[0].copy.stats;
                check((corrupt == 0) == (stats.accepted == stats.draft_tokens),
                      "only a wrong history token may reject a copy");
            }
        }
    }
    std::cout << "copy rejection across the SWA ring, compressor block and MLA page\n";
}

void test_verify_cohort_truncates_each_lane() {
    const auto model = fixture(true);
    // The compressor block at 128 completes inside each lane's drafts.
    const GreedyChain chain(model, copy_prompt(model, 126, 3), 12);
    struct Case { int rows, wrong, stop, kept; };
    constexpr std::array cases{Case{8, 0, 0, 8}, Case{8, 0, 3, 3}, Case{4, 1, 0, 1}, Case{1, 0, 0, 1}};
    std::vector<Ernie55Session> sessions;
    std::vector<std::vector<int32_t>> inputs;
    std::vector<uint32_t> stops;
    std::vector<int> kept;
    for (const auto& c : cases) {
        sessions.push_back(chain.replay());
        inputs.emplace_back(chain.tokens.begin(), chain.tokens.begin() + c.rows);
        if (c.wrong) inputs.back()[static_cast<size_t>(c.wrong)] = (chain.tokens[1] + 1) % model.config.vocab_size;
        const auto stop = std::find(chain.tokens.begin() + 1, chain.tokens.end(), chain.tokens[static_cast<size_t>(c.stop)]);
        kept.push_back(c.stop ? static_cast<int>(stop - chain.tokens.begin()) : c.kept);
        stops.push_back(c.stop ? static_cast<uint32_t>(*stop) : UINT32_MAX);
    }
    std::vector<VerifyLane> lanes;
    for (size_t i = 0; i < cases.size(); ++i) lanes.push_back({&sessions[i], inputs[i], {&stops[i], 1}});
    const auto results = forward_dspark_verify(model, lanes);
    for (size_t i = 0; i < cases.size(); ++i) {
        const auto& result = results[i];
        check(result.kept_verify_rows == kept[i] && result.accepted_drafts == kept[i] - 1 &&
              result.emitted_tokens.size() == static_cast<size_t>(kept[i]) &&
              std::equal(result.emitted_tokens.begin(), result.emitted_tokens.end(), chain.tokens.begin() + 1),
              "each lane must keep its own accepted prefix");
        chain.check_tail(sessions[i], static_cast<size_t>(kept[i]));
    }

    const auto rejects = [&](std::span<const VerifyLane> request) {
        try {
            (void)forward_dspark_verify(model, request);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    const int position = sessions[0].position();
    const std::array<VerifyLane, 2> twice{lanes[0], lanes[0]};
    const VerifyLane empty{&sessions[0], {}};
    check(rejects(twice) && rejects({&empty, 1}) && rejects({}) && sessions[0].position() == position,
          "an invalid cohort must not advance a session");
    std::cout << "verify cohort truncates each lane\n";
}

void test_copy_cap_keeps_a_cohort_within_eight_rows() {
    constexpr std::array caps{7, 3, 1, 1};
    for (int width = 1; width <= 4; ++width) {
        const int cap = ernie55_copy_cap(width);
        check(cap == caps[static_cast<size_t>(width - 1)] && width * (cap + 1) <= 8, "copy cap");
    }
}

void test_wide_cohort_exact_verify_parity() {
    const auto model = fixture(false);
    const std::vector<int32_t> prompt = copy_prompt(model, 18, 9);
    const auto bit_same = [](const Array& a, const Array& b) {
        if (a.shape() != b.shape() || a.dtype() != b.dtype()) return false;
        auto ac = mx::contiguous(a);
        auto bc = mx::contiguous(b);
        mx::eval(ac, bc);
        return std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };

    for (const auto [width, rows_per_lane] : std::array<std::pair<int, int>, 5>{
             {{3, 3}, {4, 3}, {3, 5}, {4, 4}, {1, 17}}}) {
        std::vector<Ernie55Session> cohort_sessions;
        std::vector<std::vector<int32_t>> step_tokens(static_cast<size_t>(width));
        std::vector<Array> single_refs;
        cohort_sessions.reserve(static_cast<size_t>(width));
        for (int w = 0; w < width; ++w) {
            cohort_sessions.emplace_back(model, false);
            Ernie55Session single(model, false);
            std::vector<int32_t> p = prompt;
            for (auto& tok : p) tok = (tok + w * 5) % model.config.vocab_size;
            mx::eval(forward_prefill(model, cohort_sessions.back(), p, vf::precision::exact, false, true));
            mx::eval(forward_prefill(model, single, p, vf::precision::exact, false, true));
            step_tokens[static_cast<size_t>(w)].resize(static_cast<size_t>(rows_per_lane));
            for (int r = 0; r < rows_per_lane; ++r) {
                step_tokens[static_cast<size_t>(w)][static_cast<size_t>(r)] =
                    (11 + w * 17 + r * 7) % model.config.vocab_size;
            }
            std::vector<Array> row_refs;
            for (int r = 0; r < rows_per_lane; ++r) {
                const int32_t tok = step_tokens[static_cast<size_t>(w)][static_cast<size_t>(r)];
                row_refs.push_back(forward_prefill(model, single, {&tok, 1}, vf::precision::exact, true, true));
            }
            single_refs.push_back(row_refs.size() == 1 ? row_refs.front() : mx::concatenate(row_refs, 0));
        }
        std::vector<PrefillLane> lanes;
        for (int w = 0; w < width; ++w) {
            lanes.push_back({&cohort_sessions[static_cast<size_t>(w)],
                             step_tokens[static_cast<size_t>(w)], true});
        }
        const Array got = forward_prefill_cohort(model, lanes, vf::precision::exact, true, true);
        const Array ref = single_refs.size() == 1 ? single_refs.front() : mx::concatenate(single_refs, 0);
        check(bit_same(got, ref), "wide exact verify cohort must match single-row decode at 0 ULP");
    }
    std::cout << "wide exact verify cohort 9..17 rows match single-row decode at 0 ULP\n";
}

void assert_session_state_equal(const Ernie55Session& a, const Ernie55Session& b, std::string_view label) {
    check(a.position() == b.position() && a.layers.size() == b.layers.size(), label);
    mx::synchronize();
    for (size_t l = 0; l < a.layers.size(); ++l) {
        if (const auto* ma = std::get_if<Ernie55MlaDsaState>(&a.layers[l])) {
            const auto& mb = std::get<Ernie55MlaDsaState>(b.layers[l]);
            check(ma->total_tokens == mb.total_tokens, label);
            check(bits_equal(ma->latent_pool.read_prefix_eval(ma->total_tokens),
                             mb.latent_pool.read_prefix_eval(mb.total_tokens)), label);
            check(bits_equal(ma->index_k_pool.read_prefix_eval(ma->total_tokens),
                             mb.index_k_pool.read_prefix_eval(mb.total_tokens)), label);
            for (size_t p = 0; p < mb.latent_pool.page_count(); ++p) {
                check(mb.latent_pool.page_ptr(p)->rows.is_available(), "MLA latent page available");
            }
            for (size_t p = 0; p < mb.index_k_pool.page_count(); ++p) {
                check(mb.index_k_pool.page_ptr(p)->rows.is_available(), "MLA index_k page available");
            }
        } else {
            const auto& ha = std::get<Ernie55HcaState>(a.layers[l]);
            const auto& hb = std::get<Ernie55HcaState>(b.layers[l]);
            check(ha.total_tokens == hb.total_tokens &&
                  ha.global_count() == hb.global_count() &&
                  ha.pending_count() == hb.pending_count(), label);
            if (ha.global_count() > 0) {
                check(bits_equal(ha.global_pool.read_prefix_eval(ha.global_count()),
                                 hb.global_pool.read_prefix_eval(hb.global_count())), label);
            }
            check(bits_equal(ha.swa_ring.read_recent_chronological(ha.swa_ring.window_size()),
                             hb.swa_ring.read_recent_chronological(hb.swa_ring.window_size())), label);
            check(static_cast<bool>(ha.pending) == static_cast<bool>(hb.pending), label);
            if (ha.pending) {
                check(bits_equal(ha.pending->kv_f32, hb.pending->kv_f32) &&
                      bits_equal(ha.pending->gate_f32, hb.pending->gate_f32), label);
            }
            for (size_t p = 0; p < hb.global_pool.page_count(); ++p) {
                check(hb.global_pool.page_ptr(p)->rows.is_available(), "HCA global page available");
            }
        }
    }
    check(a.dspark_state.has_value() == b.dspark_state.has_value(), label);
    if (a.dspark_state) {
        check(a.dspark_state->committed_length() == b.dspark_state->committed_length(), label);
        for (size_t s = 0; s < a.dspark_state->stage_rings.size(); ++s) {
            check(bits_equal(a.dspark_state->stage_rings[s].read_recent_chronological(
                                 a.dspark_state->stage_rings[s].window_size()),
                             b.dspark_state->stage_rings[s].read_recent_chronological(
                                 b.dspark_state->stage_rings[s].window_size())), label);
        }
    }
    check(a.capture.has_value() == b.capture.has_value(), label);
    if (a.capture) {
        check(a.capture->start == b.capture->start &&
              bits_equal(a.capture->rows, b.capture->rows), label);
    }
}

void test_incremental_roots_parity_and_rollback() {
    auto model = fixture(true, 1600, 14, false, false, 8);
    for (auto& ac : model.attention_configs) {
        ac.mla_page_rows = 16;
        ac.hca_global_page_rows = 4;
    }

    constexpr char env[] = "VESPERFORGE_ERNIE55_INCREMENTAL_ROOTS";
    const char* prev = std::getenv(env);
    const auto saved = prev ? std::optional<std::string>(prev) : std::nullopt;
    const auto restore_env = [&]() {
        if (saved) ::setenv(env, saved->c_str(), 1);
        else ::unsetenv(env);
    };

    // 1. Multi-chunk prefill (1040 tokens -> 2 chunks, 65 MLA pages/pool, 33 HCA global pages/pool)
    //    with capture_targets=true, followed by capture_mark/restore_mark and W=1..4 decode + verify rollback.
    std::vector<int32_t> long_prompt(1040);
    for (size_t i = 0; i < long_prompt.size(); ++i) {
        long_prompt[i] = static_cast<int32_t>((13 * i + 5) % model.config.vocab_size);
    }

    auto run_scenario = [&](const char* mode) {
        ::setenv(env, mode, 1);
        detail::ernie55_collected_pool_pages.store(0, std::memory_order_relaxed);
        Ernie55Session cap_sess(model, true);
        Array prefill_logits = forward_prefill(
            model, cap_sess, long_prompt, vf::precision::exact, false, true, true);
        const auto mark = cap_sess.capture_mark();

        // Advance past another MLA page boundary (1040 -> 1060) then restore_mark back to 1040.
        Ernie55Session* cap_ptr = &cap_sess;
        for (int i = 0; i < 20; ++i) {
            int32_t tok = (7 * i + 3) % model.config.vocab_size;
            (void)forward_decode_batch(model, {&cap_ptr, 1}, {&tok, 1});
        }
        cap_sess.restore_mark(mark);

        // Now measure pool page scans across W=4 decode + cross-boundary verify rollback.
        const uint64_t pages_before_steps =
            detail::ernie55_collected_pool_pages.load(std::memory_order_relaxed);
        std::vector<Ernie55Session> cohort;
        cohort.reserve(4);
        for (int w = 0; w < 4; ++w) {
            cohort.emplace_back(model, false);
            std::vector<int32_t> p(141 + w * 2);
            for (size_t i = 0; i < p.size(); ++i) {
                p[i] = static_cast<int32_t>((11 * i + w * 7 + 1) % model.config.vocab_size);
            }
            (void)forward_prefill(model, cohort.back(), p, vf::precision::exact, false, true, true);
        }
        std::array<Ernie55Session*, 4> ptrs{&cohort[0], &cohort[1], &cohort[2], &cohort[3]};
        const uint64_t pages_before_decode =
            detail::ernie55_collected_pool_pages.load(std::memory_order_relaxed);
        std::vector<Array> decode_outs;
        for (int step = 0; step < 6; ++step) {
            std::array<int32_t, 4> toks{
                (step * 5 + 1) % model.config.vocab_size,
                (step * 5 + 2) % model.config.vocab_size,
                (step * 5 + 3) % model.config.vocab_size,
                (step * 5 + 4) % model.config.vocab_size};
            decode_outs.push_back(forward_decode_batch(model, ptrs, toks));
        }
        // Cross compress_ratio=8 and mla_page_rows=16 boundaries with partial accept & full reject.
        std::vector<uint32_t> verify_emitted;
        for (int step = 0; step < 4; ++step) {
            std::array<std::array<int32_t, 5>, 4> ids;
            std::array<VerifyLane, 4> vlanes;
            for (int w = 0; w < 4; ++w) {
                for (int k = 0; k < 5; ++k) {
                    ids[w][static_cast<size_t>(k)] = (step * 9 + w * 13 + k * 3) % model.config.vocab_size;
                }
                vlanes[static_cast<size_t>(w)] = {&cohort[static_cast<size_t>(w)], ids[w]};
            }
            auto vres = forward_dspark_verify(model, vlanes);
            for (const auto& r : vres) {
                verify_emitted.insert(verify_emitted.end(), r.emitted_tokens.begin(), r.emitted_tokens.end());
            }
        }
        std::array<int32_t, 4> final_toks{11, 22, 33, 44};
        decode_outs.push_back(forward_decode_batch(model, ptrs, final_toks));
        const uint64_t pages_after_steps =
            detail::ernie55_collected_pool_pages.load(std::memory_order_relaxed);
        return std::tuple{
            std::move(cap_sess), std::move(prefill_logits), std::move(cohort),
            mx::concatenate(decode_outs, 0), std::move(verify_emitted),
            pages_before_steps, pages_after_steps - pages_before_decode};
    };

    try {
        auto [cap0, pre0, coh0, dec0, em0, pre_pages0, step_pages0] = run_scenario("0");
        auto [cap1, pre1, coh1, dec1, em1, pre_pages1, step_pages1] = run_scenario("1");
        restore_env();

        identical(pre0, pre1, "incremental roots multi-chunk prefill logits 0-ULP");
        identical(dec0, dec1, "incremental roots W=4 decode and post-verify logits 0-ULP");
        check(em0 == em1, "incremental roots verify emitted tokens 0-bit-diff");
        assert_session_state_equal(cap0, cap1, "incremental roots capture/restore session state 0-ULP");
        for (size_t w = 0; w < 4; ++w) {
            assert_session_state_equal(coh0[w], coh1[w], "incremental roots cohort state after rollback 0-ULP");
        }
        check(pre_pages1 * 5 < pre_pages0, "incremental roots must sharply reduce prefill pool page scans");
        check(step_pages1 * 5 < step_pages0, "incremental roots must sharply reduce decode/verify pool page scans");
        std::cout << "incremental roots parity & rollback 0-ULP: prefill pages "
                  << pre_pages0 << "->" << pre_pages1
                  << ", decode+verify pages " << step_pages0 << "->" << step_pages1 << '\n';
    } catch (...) {
        restore_env();
        throw;
    }
}

void test_snapshot_roundtrip_and_prefix_reuse() {
    std::vector<int32_t> prompt(650);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (i * 19 + 3) % 91;
    const std::span<const int32_t> tokens(prompt);
    for (const bool draft : {false, true}) {
        // A 127-token compressor window straddles the 256-token block boundary.
        auto model = fixture(draft, 1100, 4, false, false, draft ? 128 : 127);
        const auto id = compute_identity(model);
        Ernie55Session long_session(model);
        forward_prefill(model, long_session, tokens.first(256), vf::precision::exact, false, true);
        forward_prefill(model, long_session, tokens.subspan(256, 264), vf::precision::exact, false, true);
        const auto block0 = export_block(long_session, id, 256);
        const auto block1 = export_block(long_session, id, 512);
        check(!block1.empty(), "second complete block is exported");

        for (int length : {0, 256, 263, 520}) {
            Ernie55Session ref(model, true), restored(model, true);
            if (length > 0) {
                const int first = std::min(256, length);
                forward_prefill(model, ref, tokens.first(first), vf::precision::exact, false, true);
                if (length > first) {
                    auto suffix = std::vector<int32_t>(tokens.begin() + first, tokens.begin() + length);
                    if (length == 263) suffix.back() = (suffix.back() + 1) % 91;
                    forward_prefill(model, ref, suffix, vf::precision::exact, false, true);
                }
            }
            const auto anchor = export_anchor(ref, id);
            SnapshotImporter importer(restored, anchor, id, length);
            if (length >= 256) importer.stage_block(0, block0);
            if (length >= 512) importer.stage_block(1, block1);
            importer.finish();
            check(restored.position() == length && !restored.capture, "restored cursor and discarded capture");
            check(export_anchor(restored, id) == anchor, "anchor bytes round trip");
            for (int end = 256; end <= length; end += 256) {
                check(export_block(restored, id, end) == export_block(ref, id, end), "prefix block bytes round trip");
            }
            const int count = length == 520 ? 120 : 137;
            identical(forward_prefill(model, restored, tokens.subspan(length, count),
                                      vf::precision::exact, true, true),
                      forward_prefill(model, ref, tokens.subspan(length, count),
                                      vf::precision::exact, true, true),
                      "snapshot continuation across HCA boundary");
            check(restored.dspark_ready() == draft, "restored DSpark readiness");
        }
    }
}

void test_snapshot_rejects_corrupt_records() {
    auto model = fixture(true);
    const auto id = compute_identity(model);
    Ernie55Session source(model), target(model);
    std::vector<int32_t> prompt(263, 7);
    forward_prefill(model, source, prompt, vf::precision::exact, false, true);
    const auto anchor = export_anchor(source, id);
    const auto block = export_block(source, id, 256);
    const auto reject = [&](auto action) {
        bool rejected = false;
        try { action(); } catch (const std::invalid_argument&) { rejected = true; }
        check(rejected && target.position() == 0, "malformed snapshot must leave the target reset");
    };
    for (size_t offset : {0u, 4u, 8u, 16u, 24u, 28u}) {
        auto bad = anchor;
        bad[offset] ^= 1;
        reject([&] { SnapshotImporter importer(target, bad, id, 263); });
    }
    auto bad = anchor;
    const int32_t late_cursor = source.position() - 1;
    size_t ring_bytes = 0;
    for (const auto& ring : source.dspark_state->stage_rings) {
        ring_bytes += size_t(std::min(source.position(), ring.ring_size())) * ring.head_dim() * sizeof(uint16_t);
    }
    std::memcpy(bad.data() + bad.size() - ring_bytes - sizeof(late_cursor), &late_cursor, sizeof(late_cursor));
    reject([&] { SnapshotImporter importer(target, bad, id, 263); });
    source.dspark_state->total_tokens = late_cursor;
    reject([&] { (void)export_anchor(source, id); });
    bad = anchor;
    bad.push_back(0);
    reject([&] { SnapshotImporter importer(target, bad, id, 263); });
    bad.resize(anchor.size() - 1);
    reject([&] { SnapshotImporter importer(target, bad, id, 263); });
    {
        SnapshotImporter importer(target, anchor, id, 263);
        reject([&] { importer.finish(); });
        reject([&] { importer.stage_block(1, block); });
        reject([&] { importer.stage_block(0, block); });
    }
    {
        SnapshotImporter importer(target, anchor, id, 263);
        bad = block;
        bad.push_back(0);
        reject([&] { importer.stage_block(0, bad); });
        reject([&] { importer.finish(); });
    }
    {
        SnapshotImporter importer(target, anchor, id, 263);
        importer.stage_block(0, block);
    }
    check(target.position() == 0, "abandoned import leaves target reset");
}

void test_wide_4096_cohort_prefill_parity_and_rollback() {
    auto model = fixture(true, 4200, 8);

    // 1. Exact W=4 ragged cohort (1920 rows) and equal W=4 cohort (4096 rows) match W=1 at 0 ULP.
    for (const std::array<size_t, 4>& lens :
         {std::array<size_t, 4>{1024, 512, 256, 128},
          std::array<size_t, 4>{1024, 1024, 1024, 1024}}) {
        std::vector<std::vector<int32_t>> prompts(4);
        std::vector<Ernie55Session> cohort_sessions;
        std::vector<Ernie55Session> single_sessions;
        std::vector<Array> single_logits;
        cohort_sessions.reserve(4);
        single_sessions.reserve(4);
        for (size_t w = 0; w < 4; ++w) {
            prompts[w].resize(lens[w]);
            for (size_t i = 0; i < lens[w]; ++i) {
                prompts[w][i] = static_cast<int32_t>((17 * i + 23 * w + 5) % model.config.vocab_size);
            }
            cohort_sessions.emplace_back(model, false);
            single_sessions.emplace_back(model, false);
            single_logits.push_back(forward_prefill(
                model, single_sessions.back(), prompts[w], vf::precision::exact, false, true, true));
        }
        std::array<Ernie55Mark, 4> init_marks{
            cohort_sessions[0].capture_mark(), cohort_sessions[1].capture_mark(),
            cohort_sessions[2].capture_mark(), cohort_sessions[3].capture_mark()};
        std::array<PrefillLane, 4> lanes{
            PrefillLane{&cohort_sessions[0], prompts[0], true},
            PrefillLane{&cohort_sessions[1], prompts[1], true},
            PrefillLane{&cohort_sessions[2], prompts[2], true},
            PrefillLane{&cohort_sessions[3], prompts[3], true}};
        const Array cohort_out = forward_prefill_cohort(model, lanes, vf::precision::exact, false, true);
        const Array ref_out = mx::concatenate(single_logits, 0);
        identical(cohort_out, ref_out, "wide 4096 cohort exact prefill matches W=1 at 0 ULP");
        for (size_t w = 0; w < 4; ++w) {
            assert_session_state_equal(cohort_sessions[w], single_sessions[w],
                                       "wide 4096 cohort session state matches W=1 at 0 ULP");
        }
        // Roll back all four lanes to position 0 and replay once to verify lossless mark restore.
        for (size_t w = 0; w < 4; ++w) cohort_sessions[w].restore_mark(init_marks[w]);
        const Array replay_out = forward_prefill_cohort(model, lanes, vf::precision::exact, false, true);
        identical(replay_out, ref_out, "wide 4096 cohort replay after rollback matches at 0 ULP");
    }

    // 2. NAX prefill on W=4 4x512 (2048 rows) and 4x1024 (4096 rows) matches exact reference.
    auto nax_model = fixture(false, 4200, 4);
    for (const size_t len : {size_t{512}, size_t{1024}}) {
        std::vector<std::vector<int32_t>> prompts(4);
        std::vector<Ernie55Session> exact_sessions;
        std::vector<Ernie55Session> nax_sessions;
        exact_sessions.reserve(4);
        nax_sessions.reserve(4);
        for (size_t w = 0; w < 4; ++w) {
            prompts[w].resize(len);
            for (size_t i = 0; i < len; ++i) {
                prompts[w][i] = static_cast<int32_t>((13 * i + 19 * w + 3) % nax_model.config.vocab_size);
            }
            exact_sessions.emplace_back(nax_model, false);
            nax_sessions.emplace_back(nax_model, false);
        }
        std::array<PrefillLane, 4> exact_lanes{
            PrefillLane{&exact_sessions[0], prompts[0], true},
            PrefillLane{&exact_sessions[1], prompts[1], true},
            PrefillLane{&exact_sessions[2], prompts[2], true},
            PrefillLane{&exact_sessions[3], prompts[3], true}};
        std::array<PrefillLane, 4> nax_lanes{
            PrefillLane{&nax_sessions[0], prompts[0], true},
            PrefillLane{&nax_sessions[1], prompts[1], true},
            PrefillLane{&nax_sessions[2], prompts[2], true},
            PrefillLane{&nax_sessions[3], prompts[3], true}};
        const auto ex = mx::contiguous(mx::astype(
            forward_prefill_cohort(nax_model, exact_lanes, vf::precision::exact, false, true), mx::float32));
        const auto nx = mx::contiguous(mx::astype(
            forward_prefill_cohort(nax_model, nax_lanes, vf::precision::exact, false, false), mx::float32));
        mx::eval(ex, nx);
        check(ex.shape() == nx.shape(), "wide nax cohort shape");
        double sum_abs = 0.0;
        for (size_t i = 0; i < ex.size(); ++i) {
            const float a = ex.data<float>()[i];
            const float b = nx.data<float>()[i];
            check(std::isfinite(a) && std::isfinite(b), "wide nax cohort nonfinite output");
            sum_abs += std::abs(a - b);
        }
        const double mean_abs = sum_abs / static_cast<double>(ex.size());
        check(mean_abs < 0.05, "wide nax cohort mean abs within tolerance");
        for (int w = 0; w < 4; ++w) {
            check(greedy_id(slice(ex, w, w + 1)) == greedy_id(slice(nx, w, w + 1)),
                  "wide nax cohort greedy token matches exact");
        }
    }
    std::cout << "wide 4096 cohort prefill parity and rollback passed\n";
}

void test_finish_weights_cache_cleanup_and_0ulp() {
    auto make_cfg = []() {
        auto cfg = fixture_config(false, 1100, 12, 128);
        cfg.vocab_size = 256;
        cfg.hidden_size = 512;
        cfg.intermediate_size = 512;
        cfg.num_attention_heads = 8;
        cfg.head_dim = cfg.v_head_dim = 64;
        cfg.qk_nope_head_dim = cfg.qk_rope_head_dim = 32;
        cfg.q_lora_rank = 256;
        cfg.kv_lora_rank = 256;
        cfg.o_groups = 2;
        cfg.o_lora_rank = 128;
        cfg.vha_rank = 4;
        cfg.hybrid_mla_num_attention_heads = cfg.hybrid_mla_num_key_value_heads = 8;
        cfg.hybrid_mla_q_lora_rank = cfg.hybrid_mla_kv_lora_rank = 256;
        cfg.hybrid_mla_qk_nope_head_dim = cfg.hybrid_mla_qk_rope_head_dim = 32;
        cfg.hybrid_mla_v_head_dim = 32;
        cfg.index_n_heads = 4;
        cfg.index_head_dim = 64;
        cfg.index_topk = 4;
        cfg.moe_latent_size = cfg.moe_intermediate_size = 256;
        cfg.n_routed_experts = 4;
        cfg.num_experts_per_tok = 2;
        return cfg;
    };

    struct RefLayer {
        bool hca;
        bool moe;
        vf::bailing::LinearWeight a0, a1, a2;
        vf::bailing::LinearWeight b0, b1;
        vf::bailing::LinearWeight m0, m1, m2;
        vf::bailing::LinearWeight packed_a, packed_b, packed_m;
    };

    auto populate_unpacked = [&](uint32_t seed, std::vector<RefLayer>* out_refs) {
        Ernie55Model model(make_cfg(), false);
        const auto& cfg = model.config;
        std::mt19937 rng(seed);
        const int d = cfg.hidden_size;
        const int m = cfg.mhc_proj_dim();
        const auto load = [&](std::string key, mx::Shape shape, mx::Dtype dtype = mx::bfloat16) {
            model.load_tensor(std::move(key), random_array(shape, dtype, rng));
        };
        const auto norm = [&](std::string key, int dim) {
            model.load_tensor(std::move(key), mx::ones({dim}, mx::bfloat16));
        };
        const auto fp8 = [&](std::string key, int out, int in) {
            std::vector<uint8_t> values(static_cast<size_t>(out) * in);
            const std::array<uint8_t, 8> codes = {0x14, 0x18, 0x20, 0x22, 0x94, 0x98, 0xA0, 0xA2};
            for (auto& value : values) value = codes[rng() % codes.size()];
            Array s = mx::full({(out + 127) / 128, (in + 127) / 128}, 0.3f);
            Array w(values.data(), {out, in}, mx::uint8);
            model.load_tensor(key + "_scale_inv", s);
            model.load_tensor(std::move(key), w);
            return vf::bailing::LinearWeight::make_fp8_block(w, s);
        };

        load("model.embed_tokens.weight", {cfg.vocab_size, d});
        load("lm_head.weight", {cfg.vocab_size, d});
        load("model.mhc_contract.hc_head_fn", {cfg.mhc_flat_dim(), cfg.hc_mult}, mx::float32);
        load("model.mhc_contract.hc_head_base", {cfg.hc_mult}, mx::float32);
        model.load_tensor("model.mhc_contract.hc_head_scale", Array({0.8f}));
        norm("model.norm.weight", d);
        model.load_tensor("model.lm_head.multimax_ranges",
                          mx::astype(Array({0.1f, 0.25f, 0.3f, 0.0f}), mx::bfloat16));
        model.load_tensor("model.lm_head.multimax_ts",
                          mx::astype(Array({-0.13f, 0.28f, -0.10f, -0.03f}), mx::bfloat16));

        if (out_refs) out_refs->resize(static_cast<size_t>(cfg.num_hidden_layers));
        for (int layer = 0; layer < cfg.num_hidden_layers; ++layer) {
            const std::string prefix = "model.layers." + std::to_string(layer) + ".";
            const auto attn = prefix + "self_attn.";
            const auto core = attn + "core_attention.";
            for (const std::string_view branch : {"self_attention_hyper_connection.", "mlp_hyper_connection."}) {
                const auto mix = prefix + std::string(branch);
                load(mix + "mapping_proj.weight", {cfg.mhc_flat_dim(), m}, mx::float32);
                load(mix + "bias", {m}, mx::float32);
                for (const char* alpha : {"alpha_pre", "alpha_post", "alpha_res"}) {
                    model.load_tensor(mix + alpha, Array({1.0f}));
                }
            }
            norm(prefix + "input_layernorm.weight", d);
            norm(prefix + "post_attention_layernorm.weight", d);
            load(attn + "vha_postmix_U", {4, 4});
            load(attn + "vha_postmix_V", {4, 4});
            RefLayer* rl = out_refs ? &(*out_refs)[static_cast<size_t>(layer)] : nullptr;
            if (rl) {
                rl->hca = cfg.is_hca_layer(layer);
                rl->moe = cfg.is_moe_layer(layer);
            }
            if (cfg.is_hca_layer(layer)) {
                auto q_down = fp8(attn + "linear_q_down_proj.weight", 256, d);
                norm(attn + "q_layernorm.weight", 256);
                fp8(attn + "linear_q_up_proj.weight", 512, 256);
                auto kv_proj = fp8(attn + "linear_kv_proj.weight", 256, d);
                norm(attn + "kv_layernorm.weight", 256);
                load(core + "attn_sink", {8}, mx::float32);
                load(core + "compressor.ape", {cfg.compress_ratios[layer], 256}, mx::float32);
                auto wkv = fp8(core + "compressor.linear_wkv.weight", 256, d);
                auto wgate = fp8(core + "compressor.linear_wgate.weight", 256, d);
                norm(core + "compressor.norm.weight", 256);
                fp8(attn + "linear_o_group_proj", 256, 256);
                load(attn + "gate_proj.weight", {512, 256});
                load(attn + "o_proj.weight", {d, 512});
                if (rl) {
                    rl->a0 = std::move(q_down);
                    rl->a1 = std::move(kv_proj);
                    rl->b0 = std::move(wkv);
                    rl->b1 = std::move(wgate);
                }
            } else {
                auto q_a = fp8(attn + "q_a_proj.weight", 256, d);
                norm(attn + "q_a_layernorm.weight", 256);
                auto q_b = fp8(attn + "q_b_proj.weight", 512, 256);
                auto kv_a = fp8(attn + "kv_a_proj_with_mqa.weight", 288, d);
                norm(attn + "kv_a_layernorm.weight", 256);
                fp8(attn + "kv_b_proj.weight", 512, 256);
                load(core + "softmax_offset", {8});
                auto idx_q = fp8(core + "indexer.wq_b.weight", 256, 256);
                auto idx_k = fp8(core + "indexer.wk.weight", 256, d);
                norm(core + "indexer.k_norm.weight", 64);
                load(core + "indexer.k_norm.bias", {64});
                load(core + "indexer.weights_proj.weight", {4, d});
                load(attn + "gate_proj.weight", {256, 256});
                load(attn + "o_proj.weight", {d, 256});
                if (rl) {
                    rl->a0 = std::move(q_a);
                    rl->a1 = std::move(idx_k);
                    rl->a2 = std::move(kv_a);
                    rl->b0 = std::move(q_b);
                    rl->b1 = std::move(idx_q);
                }
            }
            if (cfg.is_moe_layer(layer)) {
                const auto moe = prefix + "block_sparse_moe.";
                load(moe + "gate.weight", {4, d});
                load(moe + "gate.weight_1", {4, d});
                load(moe + "e_score_correction_bias", {4}, mx::float32);
                model.load_tensor(moe + "gate.routed_scaling_factor_param", Array({1.0f, 1.7f, 2.1f, 3.0f}));
                auto fc1 = fp8(moe + "fc1_latent_proj.weight", 256, d);
                load(moe + "fc2_latent_proj.weight", {d, 256});
                norm(moe + "latent_norm.weight", 256);
                auto sw1 = fp8(moe + "shared_experts.w1.weight", 256, d);
                load(moe + "shared_experts.w2.weight", {d, 256});
                auto sw3 = fp8(moe + "shared_experts.w3.weight", 256, d);
                if (rl) {
                    rl->m0 = std::move(fc1);
                    rl->m1 = std::move(sw1);
                    rl->m2 = std::move(sw3);
                }
                for (int projection = 0; projection < 3; ++projection) {
                    std::vector<uint32_t> packed(4 * 256 * 32);
                    for (auto& word : packed) word = rng();
                    const auto scales = mx::full({4, 256, 8}, Array(uint8_t{122}), mx::uint8);
                    model.load_expert_bank(layer, projection, Array(packed.data(), {4, 256, 32}), scales);
                }
            } else {
                auto mg = fp8(prefix + "mlp.gate_proj.weight", 512, d);
                auto mu = fp8(prefix + "mlp.up_proj.weight", 512, d);
                load(prefix + "mlp.down_proj.weight", {d, 512});
                if (rl) {
                    rl->m0 = std::move(mg);
                    rl->m1 = std::move(mu);
                }
            }
        }
        return model;
    };

    const size_t saved_cache_limit = mx::set_cache_limit(size_t{1} << 30);
    struct CacheLimitGuard {
        size_t limit;
        ~CacheLimitGuard() { mx::set_cache_limit(limit); }
    } guard{saved_cache_limit};

    // Baseline: pack identical FP8 projections across 12 layers without clearing the MLX cache.
    std::vector<RefLayer> ref_layers;
    {
        auto discard_model = populate_unpacked(9191, &ref_layers);
    }
    mx::synchronize();
    mx::clear_cache();
    const size_t ref_before = mx::get_active_memory();
    for (auto& rl : ref_layers) {
        if (rl.hca) {
            vf::bailing::pack_fp8_parts(rl.packed_a, std::array{&rl.a0, &rl.a1}, false);
            vf::bailing::pack_fp8_parts(rl.packed_b, std::array{&rl.b0, &rl.b1});
        } else {
            vf::bailing::pack_fp8_parts(rl.packed_a, std::array{&rl.a0, &rl.a1, &rl.a2}, false);
            vf::bailing::pack_fp8_parts(rl.packed_b, std::array{&rl.b0, &rl.b1}, false);
        }
        if (rl.moe) {
            vf::bailing::pack_fp8_parts(rl.packed_m, std::array{&rl.m0, &rl.m1, &rl.m2});
        } else {
            vf::bailing::pack_fp8_parts(rl.packed_m, std::array{&rl.m0, &rl.m1});
        }
    }
    mx::synchronize();
    const size_t ref_cache = mx::get_cache_memory();
    const size_t ref_total = mx::get_active_memory() + ref_cache;
    const size_t ref_overhead = ref_total > ref_before ? ref_total - ref_before : 0;

    // Now run Ernie55Model::finish_weights() on the identical seed and verify cache cleanup and 0-ULP parity.
    auto model_a = populate_unpacked(9191, nullptr);
    mx::synchronize();
    mx::clear_cache();
    const size_t opt_before = mx::get_active_memory();
    model_a.finish_weights();
    const size_t opt_cache = mx::get_cache_memory();
    const size_t opt_total = mx::get_active_memory() + opt_cache;
    const size_t opt_overhead = opt_total > opt_before ? opt_total - opt_before : 0;

    std::cout << "  ERNIE 5.5 finish_weights cache: baseline_cache="
              << (double(ref_cache) / (1024.0 * 1024.0))
              << " MiB, baseline_overhead=" << (double(ref_overhead) / (1024.0 * 1024.0))
              << " MiB, opt_cache=" << opt_cache
              << " B, opt_overhead=" << (double(opt_overhead) / (1024.0 * 1024.0)) << " MiB\n";

    check(opt_cache == 0, "ERNIE 5.5 finish_weights must leave MLX cache memory at 0");
    check(ref_cache >= (8u << 20), "baseline packing must accumulate at least 8 MiB in MLX cache");
    check(opt_overhead * 2 < ref_overhead,
          "ERNIE 5.5 finish_weights memory overhead must be well below un-cleared baseline");

    const auto check_linear_exact = [](const vf::bailing::LinearWeight& x,
                                       const vf::bailing::LinearWeight& y,
                                       std::string_view label) {
        check(x.format == y.format && x.out_dim == y.out_dim && x.in_dim == y.in_dim, label);
        check(x.out_dim > 0, label);
        identical(x.weight, y.weight, label);
        if (x.format == vf::bailing::WeightFormat::fp8_block_128) {
            identical(x.scales, y.scales, label);
        }
    };
    for (size_t l = 0; l < model_a.layers.size(); ++l) {
        const auto& rl = ref_layers[l];
        if (auto* ha = std::get_if<Ernie55HcaWeights>(&model_a.layers[l].attention)) {
            check_linear_exact(ha->packed_qkv, rl.packed_a, "hca packed_qkv");
            check_linear_exact(ha->packed_compressor, rl.packed_b, "hca packed_compressor");
        } else {
            const auto& ma = std::get<Ernie55MlaDsaWeights>(model_a.layers[l].attention);
            check_linear_exact(ma.packed_qkv, rl.packed_a, "mla packed_qkv");
            check_linear_exact(ma.packed_q_b_idx, rl.packed_b, "mla packed_q_b_idx");
        }
        if (auto* da = std::get_if<DenseSituMlpWeights>(&model_a.layers[l].mlp)) {
            check_linear_exact(da->packed_gate_up, rl.packed_m, "dense packed_gate_up");
        } else {
            const auto& moa = std::get<LatentMoeWeights>(model_a.layers[l].mlp);
            check_linear_exact(moa.packed_latent_shared, rl.packed_m, "moe packed_latent_shared");
            check(moa.fc1_latent_proj.out_dim == 0 && moa.shared_w1.out_dim == 0 && moa.shared_w3.out_dim == 0,
                  "moe shared source projections must be released after packing");
        }
    }
    std::cout << "PASS test_finish_weights_cache_cleanup_and_0ulp\n";
}

}  // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    try {
        test_packed_head();
        test_snapshot_roundtrip_and_prefix_reuse();
        test_snapshot_rejects_corrupt_records();
        test_trunk();
        test_nax_prefill_parity();
        test_dspark_end_to_end();
        test_dspark_streamed_and_evicted_embedding();
        test_small_batch_async_eval_parity();
        test_want_readout_parity();
        test_copy_cap_keeps_a_cohort_within_eight_rows();
        test_wide_cohort_exact_verify_parity();
        test_wide_exact_mxfp4_moe();
        test_verify_cohort_truncates_each_lane();
        test_copy_drafts_match_single_row_decode();
        test_copy_rejection_across_ring_block_and_page_boundaries();
        test_incremental_roots_parity_and_rollback();
        test_wide_4096_cohort_prefill_parity_and_rollback();
        test_finish_weights_cache_cleanup_and_0ulp();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ERNIE 5.5 trunk test failed: " << error.what() << '\n';
        return 1;
    }
}
