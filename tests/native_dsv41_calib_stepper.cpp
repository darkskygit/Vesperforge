// DeepSeek-V4.1 layer by layer calibration forward against the chunk by chunk prefill.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     native/deepseek41.cpp native/deepseek41_calib.cpp tests/native_dsv41_calib_stepper.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_dsv41_calib_stepper
//   /tmp/native_dsv41_calib_stepper
//
// mini_4 topology (Engram layer 1, KV owners 1 and 2, candidate source 2, index sources 1 to
// 3, MXFP8 attention output on layers 0 and 2), two windows of 512 tokens in chunks of 256.
//
//   P1  forward_prefill_layer over every layer of a chunk, chunk after chunk, equals
//       forward_prefill_cohort with full logits: logits and compressed KV pools, bit for bit
//   P2  layer after layer over every chunk of both windows, with each window state written to
//       disk and read back after every layer and only that layer's tensors loaded, equals P1:
//       h, pre_mix and logits of every row and the pool bytes, bit for bit
//   T1  Hessian taps on layers 1 and 3: the expert inputs of a pass that stops after the
//       weighted activations equal those of the full pass bit for bit, the per expert Gram
//       matrices are symmetric and positive semidefinite, the sample counts sum to rows x
//       top_k, and the taps leave the forward unchanged (P2 runs tapped)

#include "deepseek41.hpp"
#include "deepseek41_calib.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <tuple>
#include <unistd.h>
#include <string>
#include <vector>

namespace {

using namespace vf;
using namespace vf::dsv41;
namespace cal = vf::dsv41::calib;

int failures = 0;

#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                       \
            std::printf("\n");                              \
            ++failures;                                     \
        }                                                   \
    } while (0)

constexpr int kChunk = 256;
constexpr int kWindow = 512;

Array synth(const mx::Shape& shape, mx::Dtype dtype, uint32_t seed, float scale) {
    size_t n = 1;
    for (auto d : shape) n *= size_t(d);
    std::vector<float> values(n);
    uint32_t x = seed;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        values[i] = float(int32_t(x)) * (1.0f / 2147483648.0f) * scale;
    }
    Array a(values.data(), shape, mx::float32);
    return dtype == mx::float32 ? a : mx::astype(a, dtype);
}

// The synthetic mini model of the main DeepSeek suite.
Model build_model(const Config& cfg) {
    Weights w;
    uint32_t s = 42u;
    auto add = [&](const std::string& name, const mx::Shape& shape, mx::Dtype dt, float scale = 0.08f) {
        insert_tensor(w, name, synth(shape, dt, s += 137u, scale));
    };
    auto ones = [&](const std::string& name, const mx::Shape& shape) {
        insert_tensor(w, name, mx::ones(shape, mx::float32));
    };
    const std::string pfx = "language_model";
    add(pfx + ".embed.weight", {cfg.vocab_size, cfg.hidden_size}, mx::bfloat16, 0.15f);
    ones(pfx + ".norm.weight", {cfg.hidden_size});
    add(pfx + ".head.weight", {cfg.vocab_size, cfg.hidden_size}, mx::float32, 0.12f);
    const int mix_hc = (2 + cfg.hc_mult) * cfg.hc_mult;
    const int hc_dim = cfg.hc_mult * cfg.hidden_size;
    const int heads_per_group = cfg.num_heads / cfg.o_groups;
    for (int l = 0; l < cfg.num_layers; ++l) {
        const std::string lp = pfx + ".layers." + std::to_string(l);
        ones(lp + ".attn_norm.weight", {cfg.hidden_size});
        ones(lp + ".ffn_norm.weight", {cfg.hidden_size});
        add(lp + ".hc_attn_fn", {mix_hc, hc_dim}, mx::float32, 0.05f);
        add(lp + ".hc_ffn_fn", {mix_hc, hc_dim}, mx::float32, 0.05f);
        add(lp + ".hc_attn_base", {mix_hc}, mx::float32, 0.1f);
        add(lp + ".hc_ffn_base", {mix_hc}, mx::float32, 0.1f);
        add(lp + ".hc_attn_scale", {3}, mx::float32, 0.25f);
        add(lp + ".hc_ffn_scale", {3}, mx::float32, 0.25f);
        const std::string ap = lp + ".attn";
        add(ap + ".attn_sink", {cfg.num_heads}, mx::float32, 0.5f);
        add(ap + ".wq_a.weight", {cfg.q_lora_rank, cfg.hidden_size}, mx::bfloat16);
        ones(ap + ".q_norm.weight", {cfg.q_lora_rank});
        add(ap + ".wq_b.weight", {cfg.num_heads * cfg.head_dim, cfg.q_lora_rank}, mx::bfloat16);
        add(ap + ".wkv.weight", {cfg.head_dim, cfg.hidden_size}, mx::bfloat16);
        ones(ap + ".kv_norm.weight", {cfg.head_dim});
        add(ap + ".wo_a.weight", {cfg.o_groups * cfg.o_lora_rank, heads_per_group * cfg.head_dim}, mx::bfloat16);
        add(ap + ".wo_b.weight", {cfg.hidden_size, cfg.o_groups * cfg.o_lora_rank}, mx::bfloat16);
        const int ratio = cfg.compress_ratio(l);
        if (ratio > 0 && cfg.is_kv_source(l)) {
            const std::string cp = ap + ".compressor";
            ones(cp + ".norm.weight", {cfg.head_dim});
            if (ratio == 1) {
                add(cp + ".wkv.weight", {cfg.head_dim, cfg.hidden_size}, mx::bfloat16);
            } else {
                add(cp + ".wkv.weight", {cfg.head_dim, cfg.hidden_size}, mx::float32);
                add(cp + ".wgate.weight", {cfg.head_dim, cfg.hidden_size}, mx::float32);
            }
            const std::string ip = ap + ".indexer";
            add(ip + ".wk.weight", {cfg.index_head_dim, cfg.head_dim}, mx::bfloat16);
            ones(ip + ".k_norm.weight", {cfg.index_head_dim});
        }
        if (ratio > 0 && cfg.is_index_source(l)) {
            const std::string ip = ap + ".indexer";
            add(ip + ".wq_b.weight", {cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank}, mx::bfloat16);
            add(ip + ".weights_proj.weight", {cfg.index_n_heads, cfg.hidden_size}, mx::bfloat16);
        }
        if (cfg.has_engram(l)) {
            const std::string ep = lp + ".engram";
            add(ep + ".wkv.weight", {(cfg.hc_mult + 1) * cfg.hidden_size, cfg.engram_n_cols * cfg.engram_head_dim},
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
    return Model(cfg, std::move(w), pfx);
}

// MXFP8 attention output weights with the engine's own adoption check, as a loaded checkpoint.
void adopt_woa8(Model& model, int layer) {
    const auto& cfg = model.config;
    const int cols = (cfg.num_heads / cfg.o_groups) * cfg.head_dim;
    const auto prefix = model.layer_key(layer) + ".attn.wo_a";
    auto q = mx::quantize(model.weights.get(prefix + ".weight"), 32, 8, "mxfp8");
    auto packed = mx::contiguous(q[0]);
    auto scales = mx::contiguous(q[1]);
    auto exact = mx::contiguous(mx::dequantize(packed, scales, std::nullopt, 32, 8, "mxfp8", std::nullopt, mx::bfloat16));
    mx::eval(packed, scales, exact);
    const auto probe = [&](int width) {
        auto pattern = mx::arange(cfg.o_groups * width * cols);
        auto phases = mx::multiply(mx::astype(pattern, mx::float32), Array(0.113f));
        auto x = mx::astype(mx::reshape(mx::sin(phases), {width, cfg.o_groups, cols}), mx::bfloat16);
        return quant::act_quant_bf16_gpu(x, cfg.swa_main_group_size);
    };
    const auto policy = woa8_probe_policy(packed, scales, exact, cfg.o_groups, cfg.o_lora_rank, cols, probe);
    CHECK(policy.has_value(), "woa8 probe refused layer %d", layer);
    model.weights.tensors.insert_or_assign(prefix + ".weight", packed);
    model.weights.tensors.insert_or_assign(prefix + ".scales", scales);
    model.weights.overrides.insert_or_assign(prefix, vf::Quant{32, 8});
    model.weights.modes.insert_or_assign(prefix, vf::QuantMode::mxfp8);
    if (policy) {
        model.set_woa8_policy(layer, *policy);
    }
}

// Engram inputs of the main suite: 2/3/4-gram hashes of the chunk and the three tokens before it.
EngramBatchInput engram_input(const Config& cfg, const std::vector<int32_t>& window, int start, int length) {
    EngramBatchInput batch;
    const int width = cfg.engram_n_cols * cfg.engram_head_dim;
    for (int layer : cfg.engram_layers) {
        std::array<int32_t, 3> h3{-1, -1, -1};
        for (int k = 0; k < 3; ++k) {
            const int pos = start - 3 + k;
            if (pos >= 0) h3[size_t(k)] = window[size_t(pos)];
        }
        std::vector<uint8_t> fp8(size_t(length) * width);
        std::vector<uint8_t> sc(size_t(length) * (width / 32));
        std::vector<uint8_t> mask(size_t(length), 1u);
        for (int r = 0; r < length; ++r) {
            const auto token = window[size_t(start + r)];
            const uint64_t t0 = uint64_t(token + 17);
            const uint64_t t1 = h3[2] < 0 ? 0u : uint64_t(h3[2] + 31);
            const uint64_t t2 = h3[1] < 0 ? 0u : uint64_t(h3[1] + 53);
            const uint64_t t3 = h3[0] < 0 ? 0u : uint64_t(h3[0] + 79);
            const uint64_t h2g = (t0 * 0x9E3779B185EBCA87ULL) ^ (t1 * 0xC2B2AE3D27D4EB4FULL);
            const uint64_t h3g = h2g ^ (t2 * 0x165667B19E3779F9ULL);
            const uint64_t h4g = h3g ^ (t3 * 0x85EBCA77C2B2AE63ULL) ^ uint64_t(layer * 131);
            for (int c = 0; c < width; ++c) {
                const uint64_t mix = (c < width / 3) ? h2g : ((c < 2 * width / 3) ? h3g : h4g);
                const uint32_t v = uint32_t((mix >> ((c % 7) * 8)) ^ uint64_t(c * 29));
                fp8[size_t(r) * width + c] = uint8_t((v & 0x3Fu) | ((v & 0x40u) << 1));
            }
            for (int g = 0; g < width / 32; ++g) {
                sc[size_t(r) * (width / 32) + g] = uint8_t(124 + ((h4g + g) % 5));
            }
            h3 = {h3[1], h3[2], token};
        }
        EngramLayerInput input;
        input.fp8_weights = mx::contiguous(Array(fp8.data(), {length, width}, mx::uint8));
        input.ue8m0_scales = mx::contiguous(Array(sc.data(), {length, width / 32}, mx::uint8));
        input.token_mask = mx::contiguous(Array(mask.data(), {length}, mx::bool_));
        batch.by_layer.emplace(layer, std::move(input));
    }
    return batch;
}

uint64_t bit_mismatches(const Array& a_in, const Array& b_in) {
    if (a_in.shape() != b_in.shape() || a_in.dtype() != b_in.dtype()) {
        return ~uint64_t(0);
    }
    auto a = mx::contiguous(a_in);
    auto b = mx::contiguous(b_in);
    mx::eval(a, b);
    const auto* pa = a.data<uint8_t>();
    const auto* pb = b.data<uint8_t>();
    uint64_t diff = 0;
    for (size_t i = 0; i < a.nbytes(); ++i) {
        diff += pa[i] != pb[i];
    }
    return diff;
}

std::vector<cal::PoolRows> pool_rows(const Session& session) {
    struct Sink {
        std::vector<uint8_t>* parts[2];
        int next = 0;
        void bytes(const uint8_t* data, size_t size) { parts[next++]->assign(data, data + size); }
    };
    std::vector<cal::PoolRows> out(session.global_pools.size());
    for (size_t i = 0; i < out.size(); ++i) {
        const auto& pool = session.global_pools[i];
        out[i].rows = pool.length();
        Sink sink{{&out[i].main, &out[i].index}};
        pool.copy_planar_rows_into(0, pool.length(), sink);
    }
    return out;
}

struct Expected {
    std::vector<Array> logits;  // per chunk
    std::vector<Array> h;
    std::vector<Array> pre_mix;
    std::vector<cal::PoolRows> pools;
};

std::vector<int32_t> window_tokens(const Config& cfg, int w) {
    std::vector<int32_t> tokens(kWindow);
    for (int i = 0; i < kWindow; ++i) {
        tokens[size_t(i)] = int32_t((i * (17 + 6 * w) + 3 + 11 * w + (i * i) % 7) % cfg.vocab_size);
    }
    return tokens;
}

}  // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    try {
        Config cfg = Config::mini_4();
        // The grouped attention output tiles of MXFP8 adoption need these widths.
        cfg.num_heads = 32;
        cfg.o_lora_rank = 1024;
        Model model = build_model(cfg);
        adopt_woa8(model, 0);
        adopt_woa8(model, 2);
        const auto plan = vf::precision::exact;
        const int windows = 2;
        const int chunks = kWindow / kChunk;

        std::vector<std::vector<int32_t>> tokens;
        std::vector<std::vector<EngramBatchInput>> engram(windows);
        for (int w = 0; w < windows; ++w) {
            tokens.push_back(window_tokens(cfg, w));
            for (int c = 0; c < chunks; ++c) {
                engram[size_t(w)].push_back(engram_input(cfg, tokens.back(), c * kChunk, kChunk));
            }
        }

        // P1: the chunk by chunk prefill, and the same through forward_prefill_layer.
        std::printf("== P1 forward_prefill_layer vs forward_prefill_cohort\n");
        std::vector<Expected> expected(windows);
        for (int w = 0; w < windows; ++w) {
            Session cohort_session(cfg);
            Session layer_session(cfg);
            for (int c = 0; c < chunks; ++c) {
                std::vector<int32_t> chunk_tokens(tokens[size_t(w)].begin() + c * kChunk,
                                                  tokens[size_t(w)].begin() + (c + 1) * kChunk);
                std::vector<Session*> sessions{&cohort_session};
                std::vector<PrefillSegment> segments{
                    {.tokens = chunk_tokens, .is_image = {}, .flush_cone = true, .full_logits = true, .emit_logits = true}};
                std::vector<Array> logits;
                forward_prefill_cohort(model, sessions, segments, &engram[size_t(w)][size_t(c)], plan, false, logits);
                mx::eval(logits);

                auto emb = embed_tokens(model, chunk_tokens);
                Array h = mx::broadcast_to(mx::expand_dims(emb, 1), {kChunk, cfg.hc_mult, cfg.hidden_size});
                Array pre_mix = make_identity_pre_mix(kChunk, cfg.hc_mult);
                LaneSharedAttn shared;
                layer_session.cursor = c * kChunk;
                for (int l = 0; l < cfg.num_layers; ++l) {
                    std::tie(h, pre_mix) = forward_prefill_layer(model, l, h, pre_mix, layer_session, shared,
                                                                 &engram[size_t(w)][size_t(c)], plan);
                }
                auto layer_logits = forward_readout(model, h, pre_mix);
                mx::eval(h, pre_mix, layer_logits);
                const auto diff = bit_mismatches(layer_logits, logits[0]);
                std::printf("   window %d chunk %d: logits [%d, %d] mismatches %llu\n", w, c, logits[0].shape(0),
                            logits[0].shape(1), (unsigned long long)diff);
                CHECK(diff == 0, "window %d chunk %d logits differ from forward_prefill_cohort", w, c);
                expected[size_t(w)].logits.push_back(logits[0]);
                expected[size_t(w)].h.push_back(h);
                expected[size_t(w)].pre_mix.push_back(pre_mix);
            }
            expected[size_t(w)].pools = pool_rows(cohort_session);
            const auto layer_pools = pool_rows(layer_session);
            for (size_t i = 0; i < layer_pools.size(); ++i) {
                CHECK(layer_pools[i].rows == expected[size_t(w)].pools[i].rows &&
                          layer_pools[i].main == expected[size_t(w)].pools[i].main &&
                          layer_pools[i].index == expected[size_t(w)].pools[i].index,
                      "window %d pool %zu differs", w, i);
            }
        }

        // P2 and T1: layer after layer, through disk, one layer resident.
        std::printf("== P2 layer by layer with disk round trips, T1 Hessian taps\n");
        const auto dir = std::filesystem::temp_directory_path() / ("vf-dsv41-calib-" + std::to_string(::getpid()));
        std::filesystem::create_directories(dir);
        auto file = [&](int w) { return (dir / ("window_" + std::to_string(w) + ".bin")).string(); };
        {
            auto embed = cal::subset(model, {model.key("embed.")}, -1);
            for (int w = 0; w < windows; ++w) {
                cal::write_window(cal::begin_window(embed, tokens[size_t(w)], kChunk), file(w));
            }
            mx::synchronize();
        }
        mx::clear_cache();
        for (int l = 0; l < cfg.num_layers; ++l) {
            auto layer_model = cal::subset(model, {model.layer_key(l) + "."}, l);
            CHECK(layer_model.woa8_policy(l).has_value() == model.woa8_policy(l).has_value(), "layer %d policy", l);
            const bool tapped = l == 1 || l == 3;
            for (int w = 0; w < windows; ++w) {
                auto state = cal::read_window(file(w));
                const auto engram_for = [&](size_t c) { return &engram[size_t(w)][c]; };
                std::vector<HessianTap> pass_a(chunks), full(chunks);
                if (tapped) {
                    for (auto& t : pass_a) t.pass_a_only = true;
                    auto before = state.chunks[0].h;
                    cal::run_layer(layer_model, l, state, engram_for, plan,
                                   [&](size_t c) { return &pass_a[c]; });
                    CHECK(state.next_layer == l && bit_mismatches(state.chunks[0].h, before) == 0,
                          "a pass A run changed the window state");
                }
                cal::run_layer(layer_model, l, state, engram_for, plan,
                               tapped ? cal::TapForChunk([&](size_t c) { return &full[c]; }) : cal::TapForChunk{});
                if (tapped) {
                    for (int c = 0; c < chunks; ++c) {
                        const auto& a = pass_a[size_t(c)];
                        const auto& f = full[size_t(c)];
                        uint64_t diff = bit_mismatches(*a.x_ffn, *f.x_ffn) + bit_mismatches(*a.indices, *f.indices) +
                                        bit_mismatches(*a.weighted_act, *f.weighted_act) +
                                        bit_mismatches(*a.expert_ids, *f.expert_ids);
                        CHECK(diff == 0, "layer %d window %d chunk %d pass A taps differ", l, w, c);
                        const auto grams = cal::expert_grams(f, cfg.moe_experts);
                        int64_t samples = 0;
                        double worst_asym = 0, worst_neg = 0;
                        for (int e = 0; e < cfg.moe_experts; ++e) {
                            samples += grams.samples[size_t(e)];
                            for (const auto* g : {&grams.h_in[size_t(e)], &grams.h_mid[size_t(e)]}) {
                                auto asym = mx::max(mx::abs(*g - mx::transpose(*g))).item<float>();
                                auto scale = std::max(1e-30f, mx::max(mx::abs(*g)).item<float>());
                                worst_asym = std::max(worst_asym, double(asym / scale));
                                auto sym = mx::multiply(*g + mx::transpose(*g), Array(0.5f));
                                auto eig = mx::linalg::eigvalsh(sym, "L", mx::Device::cpu);
                                const float lowest = mx::min(eig).item<float>();
                                worst_neg = std::max(worst_neg, double(-lowest / scale));
                            }
                        }
                        std::printf("   layer %d window %d chunk %d: samples %lld, max asymmetry %.2e, lowest "
                                    "eigenvalue %.2e of the largest entry, pass A taps %llu mismatches\n",
                                    l, w, c, (long long)samples, worst_asym, -worst_neg, (unsigned long long)diff);
                        CHECK(samples == int64_t(kChunk) * cfg.moe_topk, "layer %d sample count %lld", l,
                              (long long)samples);
                        CHECK(worst_asym <= 1e-6, "layer %d Gram asymmetry %g", l, worst_asym);
                        CHECK(worst_neg <= 1e-5, "layer %d Gram not positive semidefinite (%g)", l, worst_neg);
                    }
                }
                cal::write_window(state, file(w));
            }
            mx::synchronize();
        }
        mx::clear_cache();
        auto head = cal::subset(model, {model.key("norm."), model.key("head.")}, -1);
        for (int w = 0; w < windows; ++w) {
            const auto state = cal::read_window(file(w));
            const auto logits = cal::readout(head, state);
            for (int c = 0; c < chunks; ++c) {
                const auto& want = expected[size_t(w)];
                const auto dl = bit_mismatches(logits[size_t(c)], want.logits[size_t(c)]);
                const auto dh = bit_mismatches(state.chunks[size_t(c)].h, want.h[size_t(c)]);
                const auto dp = bit_mismatches(state.chunks[size_t(c)].pre_mix, want.pre_mix[size_t(c)]);
                std::printf("   window %d chunk %d: logits %llu, h %llu, pre_mix %llu mismatching bytes\n", w, c,
                            (unsigned long long)dl, (unsigned long long)dh, (unsigned long long)dp);
                CHECK(dl == 0 && dh == 0 && dp == 0, "window %d chunk %d differs from the chunk by chunk prefill", w, c);
            }
            for (size_t i = 0; i < state.pools.size(); ++i) {
                const auto& want = expected[size_t(w)].pools[i];
                std::printf("   window %d pool %zu: %d rows, %zu + %zu bytes, equal %d\n", w, i, state.pools[i].rows,
                            state.pools[i].main.size(), state.pools[i].index.size(),
                            int(state.pools[i].main == want.main && state.pools[i].index == want.index));
                CHECK(state.pools[i].rows == want.rows && state.pools[i].main == want.main &&
                          state.pools[i].index == want.index,
                      "window %d pool %zu differs", w, i);
            }
        }
        std::filesystem::remove_all(dir);
    } catch (const std::exception& error) {
        CHECK(false, "exception: %s", error.what());
    }
    std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
