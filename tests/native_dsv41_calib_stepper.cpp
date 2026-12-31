// DeepSeek-V4.1 layer by layer calibration forward against the chunk by chunk prefill.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     native/deepseek41.cpp native/deepseek41_gptq.cpp \
//     tests/native_dsv41_calib_stepper.cpp -framework Accelerate \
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
//   F1  window files: no `.part` file stays behind, and a truncated file, a file with extra
//       bytes and a file whose token count passes the end are refused
//   F2  aligned state and teacher writes match reference bytes across bounce boundaries,
//       and the aligned read refill handles interrupted reads, short reads and truncation
//   E1  an Engram layer without Engram inputs throws std::invalid_argument
//   G1  grouped Gram accumulation over two expert groups equals the per expert Gram
//       matrices of the same taps, with the same sample counts
//   Q1  the layer solve opens no MLX stream on its factor thread and gives 2-bit and 3-bit
//       gate and up banks and a 3-bit down bank of the teacher shapes, and the 3-bit gate and
//       up candidate is closer to the teacher's MoE output than the 2-bit one. The compared pass B advances the window as run_layer does,
//       bit for bit.
//   Q2  rotated experts at a width of 256 (block 256). The rotated Gram R^T H R equals the
//       Gram of the rotated inputs and differs from H R R by far. Rotated unquantized weights
//       with their masks through moe_forward_routed match the unrotated teacher. The rotated
//       layer solve opens no MLX stream, dequantizes to the values its sweep used bit for
//       bit, and its 3-bit gate and up candidate is closer to the teacher than its 2-bit one.
//       On heavy tailed weights and outlier input channels the rotated 2-bit solve has less
//       than half the output error of the unrotated one.
//   K1  teacher top 128 records hold 1,032 bytes per row. The teacher scored against itself
//       has zero divergence and full top 1 and top 5 agreement, and against another
//       window's records 0 <= bucket <= upper. A student tail far below the FP32 range of
//       its sum keeps both bounds finite and ordered.

#include "deepseek41.hpp"
#include "deepseek41_calib.cpp"  // Exercise the private reader with deterministic file changes.
#include "deepseek41_gptq.hpp"
#include "gguf_repack.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <functional>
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

namespace gq = vf::dsv41_gptq;

std::vector<uint32_t> signs(int cols, uint32_t seed) {
    std::vector<uint32_t> words(size_t(cols) / 32);
    uint32_t x = seed;
    for (auto& w : words) {
        x = x * 1664525u + 1013904223u;
        w = x;
    }
    return words;
}

double max_relative(const Array& got, const Array& want) {
    const float scale = std::max(1e-30f, mx::max(mx::abs(want)).item<float>());
    return double(mx::max(mx::abs(got - want)).item<float>() / scale);
}

double relative_l2(const Array& got, const Array& want) {
    auto g = mx::astype(got, mx::float32);
    auto w = mx::astype(want, mx::float32);
    return double(mx::sqrt(mx::sum(mx::square(g - w))).item<float>() / mx::sqrt(mx::sum(mx::square(w))).item<float>());
}

// Grams of `count` sample sets [rows, d]: X^T X each, FP32.
std::pair<Array, std::vector<float>> grams(const Array& x) {
    auto g = mx::matmul(mx::transpose(x, {0, 2, 1}), x);
    g = mx::contiguous(g);
    mx::eval(g);
    return {g, std::vector<float>(g.data<float>(), g.data<float>() + g.size())};
}

void rotation_checks() {
    std::printf("== Q2 rotated experts at width 256\n");
    constexpr int kWidth = 256;
    Config cfg = Config::mini_4();
    cfg.hidden_size = kWidth;
    cfg.moe_inter_dim = kWidth;
    const int experts = cfg.moe_experts;
    // Inputs with a few loud channels, so the rotation changes the Grams visibly.
    const auto inputs = [&](int sets, int rows, uint32_t seed) {
        auto x = synth({sets, rows, kWidth}, mx::float32, seed, 1.0f);
        std::vector<float> loud(kWidth, 1.0f);
        for (int c : {3, 70, 141, 222}) {
            loud[size_t(c)] = 12.0f;
        }
        x = mx::multiply(x, Array(loud.data(), {kWidth}, mx::float32));
        mx::eval(x);
        return x;
    };

    // Direction: R^T H R from the Gram equals the Gram of the rotated inputs.
    const auto gu_words = signs(kWidth, 7);
    const auto down_words = signs(kWidth, 9);
    oqh::Topology probe;
    probe.add("p.ffn.experts.w1", 256, kWidth, gu_words.data(), gu_words.size());
    const auto& mask = *probe.find("p.ffn.experts")->gate;
    {
        const auto x = inputs(2, 512, 11);
        const auto [h, unused] = grams(x);
        const auto [h_rot, unused2] = grams(oqh::fwht(x, mask));
        const double right = max_relative(cal::rotate_gram(h, mask), h_rot);
        const double wrong = max_relative(oqh::fwht(oqh::fwht(h, mask), mask), h_rot);
        std::printf("   R^T H R vs Gram(X R): %.2e, H R R vs Gram(X R): %.2e\n", right, wrong);
        // FP32 matmul rounding of the Grams differs by GPU (about 1e-4 on some), far below the
        // error of the wrong order.
        CHECK(right < 1e-3, "R^T H R misses the rotated Gram by %g", right);
        CHECK(wrong > 0.5, "H R R comes too close to the rotated Gram (%g)", wrong);
    }

    // A layer of unquantized experts and its rotated copy.
    Weights w;
    const std::string fp = "language_model.layers.0.ffn";
    const std::string ep = fp + ".experts";
    const auto put = [&](Weights& into, const std::string& name, const Array& a) { insert_tensor(into, name, a); };
    auto w1 = synth({experts, kWidth, kWidth}, mx::float32, 21, 0.06f);
    auto w3 = synth({experts, kWidth, kWidth}, mx::float32, 22, 0.06f);
    auto w2 = synth({experts, kWidth, kWidth}, mx::float32, 23, 0.06f);
    mx::eval(w1, w3, w2);
    put(w, ep + ".w1.weight", mx::astype(w1, mx::bfloat16));
    put(w, ep + ".w3.weight", mx::astype(w3, mx::bfloat16));
    put(w, ep + ".w2.weight", mx::astype(w2, mx::bfloat16));
    for (const char* name : {"w1", "w3"}) {
        put(w, fp + ".shared_experts." + name + ".weight", synth({kWidth, kWidth}, mx::bfloat16, 30, 0.06f));
    }
    put(w, fp + ".shared_experts.w2.weight", synth({kWidth, kWidth}, mx::bfloat16, 31, 0.06f));
    Model model(cfg, std::move(w));

    cal::LayerQuant quant;
    cal::set_layer_oqh(model, 0, quant, 256, gu_words, 256, down_words);
    const auto* bank = quant.oqh->find(ep);
    CHECK(bank && bank->gate == bank->up, "gate and up do not share their mask");

    const int rows = 256;
    auto x = mx::astype(inputs(1, rows, 41), mx::bfloat16);
    x = mx::reshape(x, {rows, kWidth});
    std::vector<uint32_t> routed(size_t(rows) * 2);
    std::vector<float> route_weights(routed.size());
    for (int r = 0; r < rows; ++r) {
        routed[size_t(r) * 2] = uint32_t((r * 5) % experts);
        routed[size_t(r) * 2 + 1] = uint32_t((r * 5 + 3) % experts);
        route_weights[size_t(r) * 2] = 0.6f;
        route_weights[size_t(r) * 2 + 1] = 0.4f;
    }
    GateSelection sel{Array(routed.data(), {rows, 2}, mx::uint32), Array(route_weights.data(), {rows, 2}, mx::float32)};
    const auto teacher = moe_forward_routed(x, sel, model.weights, fp, cfg, false, rows);
    {
        Weights r;
        for (const auto& [name, tensor] : model.weights.tensors) {
            if (!name.starts_with(ep + ".")) {
                insert_tensor(r, name, tensor);
            }
        }
        insert_tensor(r, ep + ".w1.weight", mx::astype(oqh::fwht(w1, *bank->gate), mx::bfloat16));
        insert_tensor(r, ep + ".w3.weight", mx::astype(oqh::fwht(w3, *bank->up), mx::bfloat16));
        insert_tensor(r, ep + ".w2.weight", mx::astype(oqh::fwht(w2, *bank->down), mx::bfloat16));
        r.oqh = std::make_unique<oqh::Topology>(*quant.oqh);
        const auto rotated = moe_forward_routed(x, sel, r, fp, cfg, false, rows);
        const double error = relative_l2(rotated, teacher);
        std::printf("   rotated unquantized forward vs teacher: relative L2 %.2e\n", error);
        CHECK(error < 2e-2, "the rotated forward misses the teacher by %g", error);
    }

    // The rotated layer solve from Grams of routed inputs.
    auto group = cal::gram_group(cfg, 0, experts);
    {
        const auto sets = inputs(experts, 96, 51);
        const auto [h_in, unused] = grams(sets);
        const auto [h_mid, unused2] = grams(mx::multiply(inputs(experts, 96, 52), Array(0.3f)));
        group.h_in = h_in;
        group.h_mid = h_mid;
        group.samples.assign(size_t(experts), 96);
    }
    const size_t streams_before = mx::get_streams().size();
    cal::solve_group(model, 0, group, quant, 3);
    cal::finish(quant);
    const size_t streams_after = mx::get_streams().size();
    std::printf("   MLX streams before the rotated solve %zu, after %zu\n", streams_before, streams_after);
    CHECK(streams_after == streams_before, "the rotated solve opened MLX streams");
    {
        std::vector<double> mse;
        for (const auto& [variant, bits] : {std::pair{std::string("gu2"), 2}, std::pair{std::string("gu3"), 3}}) {
            Weights c;
            for (const auto& [name, tensor] : model.weights.tensors) {
                if (!name.starts_with(ep + ".")) {
                    insert_tensor(c, name, tensor);
                }
            }
            for (const auto& [projection, from, b] :
                 {std::tuple{"w1", variant, bits}, std::tuple{"w3", variant, bits}, std::tuple{"w2", std::string("base"), 3}}) {
                const std::string prefix = ep + "." + projection;
                for (const char* part : {"weight", "scales", "biases"}) {
                    c.tensors.insert_or_assign(prefix + "." + part, quant.tensors.at(from + "/" + projection + "." + part));
                }
                c.overrides.insert_or_assign(prefix, Quant{64, b});
                c.modes.insert_or_assign(prefix, QuantMode::affine);
            }
            c.oqh = std::make_unique<oqh::Topology>(*quant.oqh);
            const auto y = moe_forward_routed(x, sel, c, fp, cfg, false, rows);
            auto d = mx::astype(y, mx::float32) - mx::astype(teacher, mx::float32);
            mse.push_back(double(mx::mean(mx::square(d)).item<float>()));
        }
        std::printf("   rotated candidates: MoE output MSE 2-bit %.3e, 3-bit %.3e\n", mse[0], mse[1]);
        CHECK(mse[1] < mse[0] && mse[1] > 0, "the rotated 3-bit candidate is not closer to the teacher");
    }
    {
        // The rotated sweep dequantizes to the values it used.
        const auto [h, host] = grams(inputs(2, 96, 61));
        auto h_rot = mx::contiguous(cal::rotate_gram(h, *bank->gate));
        mx::eval(h_rot);
        std::vector<float> rotated(h_rot.data<float>(), h_rot.data<float>() + h_rot.size());
        const auto prepared = gq::prepare(rotated, 2, kWidth, {96, 96}, false);
        auto weights = oqh::fwht(mx::slice(w1, {0, 0, 0}, {2, kWidth, kWidth}), *bank->gate);
        const auto result = gq::solve(weights, prepared, gq::Options{kWidth / 2, 2, 3, false, true, true});
        uint64_t miss = 0;
        for (const auto& part : result.parts) {
            auto recorded = mx::slice(result.recorded[0], {0, part.first_row, 0}, {2, part.first_row + part.rows, kWidth});
            miss += bit_mismatches(gq::dequantize(part), mx::contiguous(recorded));
        }
        std::printf("   rotated sweep: mx::dequantize vs sweep values, %llu bit mismatches\n", (unsigned long long)miss);
        CHECK(miss == 0, "the rotated sweep differs from mx::dequantize");
    }
    {
        // Heavy tailed weights and loud input channels: the rotation spreads both.
        auto heavy = synth({4, 64, kWidth}, mx::float32, 71, 1.0f);
        heavy = mx::multiply(mx::multiply(heavy, mx::multiply(heavy, heavy)), Array(0.05f));
        std::vector<float> spikes(size_t(kWidth), 1.0f);
        for (int c : {9, 100, 177}) {
            spikes[size_t(c)] = 25.0f;
        }
        heavy = mx::multiply(heavy, Array(spikes.data(), {kWidth}, mx::float32));
        mx::eval(heavy);
        const auto [h, host] = grams(inputs(4, 512, 81));
        auto h_rot = mx::contiguous(cal::rotate_gram(h, *bank->gate));
        mx::eval(h_rot);
        const std::vector<float> rotated(h_rot.data<float>(), h_rot.data<float>() + h_rot.size());
        const std::vector<int64_t> samples(4, 512);
        const gq::Options two{0, 2, 2, false, true, false};
        const auto plain = gq::solve(heavy, gq::prepare(host, 4, kWidth, samples, false), two);
        auto heavy_rot = oqh::fwht(heavy, *bank->gate);
        mx::eval(heavy_rot);
        const auto turned = gq::solve(heavy_rot, gq::prepare(rotated, 4, kWidth, samples, false), two);
        const auto e_plain = gq::output_error(heavy, gq::dequantize(plain.parts[0]), host);
        const auto e_turned = gq::output_error(heavy_rot, gq::dequantize(turned.parts[0]), rotated);
        double plain_sum = 0, turned_sum = 0;
        for (int e = 0; e < 4; ++e) {
            plain_sum += e_plain[size_t(e)];
            turned_sum += e_turned[size_t(e)];
        }
        std::printf("   heavy tails, 2 bits: output error unrotated %.4e, rotated %.4e (ratio %.3f)\n", plain_sum,
                    turned_sum, turned_sum / plain_sum);
        CHECK(turned_sum < 0.5 * plain_sum, "the rotation does not halve the error (%g of %g)", turned_sum, plain_sum);
    }
}

bool throws_invalid(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
    }
    return false;
}

bool throws_any(const std::function<void()>& f) {
    try {
        f();
    } catch (...) {
        return true;
    }
    return false;
}

std::vector<uint8_t> file_bytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read test file " + path);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void aligned_file_checks(const std::filesystem::path& dir) {
    std::printf("== F2 aligned calibration I/O\n");
    constexpr size_t page = 16u << 10;
    constexpr size_t bounce = 4u << 20;
    cal::CalibWindowState state;
    state.next_layer = 3;
    state.tokens = {1, 255, 17};
    auto& pool = state.pools.emplace_back();
    pool.rows = 4;
    pool.main.resize(2 * bounce + page + 113);
    pool.index = {0xfe, 0x15, 0xff, 0x7a, 0x55};
    for (size_t i = 0; i < pool.main.size(); ++i) {
        pool.main[i] = uint8_t(i ^ (i >> 13) ^ (i >> 22));
    }

    std::vector<uint8_t> reference{'V', 'F', 'D', 'S', 'C', 'A', 'L', '1'};
    const auto append = [&](auto value) {
        const auto* data = reinterpret_cast<const uint8_t*>(&value);
        reference.insert(reference.end(), data, data + sizeof(value));
    };
    append(int32_t(3));
    append(uint64_t(3));
    for (const auto token : state.tokens) append(token);
    append(uint64_t(0));  // No chunks.
    append(uint64_t(1));  // One pool.
    append(int32_t(4));
    append(uint64_t(pool.main.size()));
    const size_t payload_offset = reference.size();
    reference.insert(reference.end(), pool.main.begin(), pool.main.end());
    append(uint64_t(pool.index.size()));
    reference.insert(reference.end(), pool.index.begin(), pool.index.end());

    const auto window = (dir / "aligned-window.bin").string();
    cal::write_window(state, window);
    CHECK(file_bytes(window) == reference, "window differs from the reference byte stream");
    CHECK(!std::filesystem::exists(window + ".part"), "window left a temporary file");
    const auto actual = cal::read_window(window);
    CHECK(actual.next_layer == 3 && actual.tokens == state.tokens && actual.chunks.empty() &&
              actual.pools.size() == 1 && actual.pools.front().rows == pool.rows &&
              actual.pools.front().main == pool.main && actual.pools.front().index == pool.index,
          "window data changed across the aligned read and write");
    std::filesystem::resize_file(window, reference.size() - 1);
    CHECK(throws_any([&] { cal::read_window(window); }), "truncated final field was accepted");

    const auto top = (dir / "aligned-top.bin").string();
    cal::write_top_records(pool.main, top);
    CHECK(file_bytes(top) == pool.main, "teacher record bytes changed");
    cal::write_top_records(pool.index, top);
    CHECK(file_bytes(top) == pool.index, "shorter teacher output left an old file tail");
    const auto blocked = (dir / "blocked-top").string();
    std::filesystem::create_directory(blocked);
    CHECK(throws_any([&] { cal::write_top_records(pool.index, blocked); }), "failed rename succeeded");
    CHECK(std::filesystem::is_directory(blocked) && !std::filesystem::exists(blocked + ".part"),
          "failed rename damaged the destination or left a temporary file");

    // Drive the refill used by the sequential reader with reproducible syscall results.
    gguf::AlignedReadScratch scratch;
    int calls = 0;
    auto pread = [&](uint8_t* dst, size_t len, uint64_t at) -> ssize_t {
        CHECK(reinterpret_cast<uintptr_t>(dst) % page == 0 && at % page == 0 &&
                  (len % page == 0 || at + len == reference.size()) && len <= bounce,
              "unaligned read or a short request away from EOF");
        switch (++calls) {
        case 1: errno = EINTR; return -1;
        case 2: len = payload_offset; break;  // No progress. Retry one page.
        case 3:
            CHECK(len == page, "no-progress retry did not use one page");
            len = page - 11;
            break;
        }
        std::memcpy(dst, reference.data() + at, len);
        return ssize_t(len);
    };
    auto current_size = [&] { return std::optional<uint64_t>(reference.size()); };
    size_t at = payload_offset;
    while (at < reference.size()) {
        const auto block = gguf::read_aligned_block(at, reference.size() - at, reference.size(),
                                                    scratch, pread, current_size, "calibration state");
        CHECK(std::equal(block.begin(), block.end(), reference.begin() + at), "refill returned wrong bytes");
        at += block.size();
    }
    CHECK(calls >= 6, "refill missed interrupted, short or cross-boundary reads");

    int stalled = 0;
    auto no_progress = [&](uint8_t*, size_t, uint64_t) -> ssize_t { ++stalled; return payload_offset; };
    auto shrunk = [&] { return std::optional<uint64_t>(payload_offset); };
    CHECK(throws_any([&] {
        gguf::read_aligned_block(payload_offset, 1, reference.size(), scratch,
                                 no_progress, shrunk, "calibration state");
    }) && stalled == 1, "file that shrank after stat was accepted");
    stalled = 0;
    CHECK(throws_any([&] {
        gguf::read_aligned_block(payload_offset, 1, reference.size(), scratch,
                                 no_progress, current_size, "calibration state");
    }) && stalled == 2, "repeated short reads failed to stop after the one-page retry");
}

void file_lifecycle_checks(const std::filesystem::path& dir) {
    std::printf("== F3 calibration file lifecycle\n");
    const auto window = (dir / "empty-window.bin").string();
    constexpr size_t empty_size = 36;
    for (const size_t changed_size : {empty_size - 1, empty_size + 1}) {
        cal::write_window({}, window);
        CHECK(std::filesystem::file_size(window) == empty_size, "empty window has the wrong size");
        const auto empty = cal::read_window(window);
        CHECK(empty.tokens.empty() && empty.chunks.empty() && empty.pools.empty(), "empty window changed");
        cal::Reader in(window);
        std::array<uint8_t, empty_size> bytes{};
        in.bytes(bytes.data(), 8);
        std::filesystem::resize_file(window, changed_size);
        in.bytes(bytes.data() + 8, empty_size - 8);
        bool rejected = false;
        try {
            in.verify_size();
        } catch (const std::runtime_error& error) {
            rejected = error.what() == "calibration state changed while reading " + window;
        }
        CHECK(in.left() == 0 && rejected, "size change to %zu escaped the final size check", changed_size);
    }
    cal::write_window({}, window);
    {
        cal::Reader in(window);
        std::array<uint8_t, empty_size> bytes{};
        in.bytes(bytes.data(), 8);
        cal::CalibWindowState replacement;
        replacement.tokens = {7};
        cal::write_window(replacement, window);
        in.bytes(bytes.data() + 8, empty_size - 8);
        in.verify_size();
        CHECK(cal::read_window(window).tokens == replacement.tokens, "replacement window was not published");
    }

    using File = gguf::UncachedFileWriter;
    for (const char* path : {"", static_cast<const char*>(nullptr)}) {
        bool rejected = false;
        try {
            File out(path, File::Publish::atomic);
        } catch (const std::invalid_argument& error) {
            rejected = std::string_view(error.what()) == "empty atomic output path";
        }
        CHECK(rejected && !std::filesystem::exists(".part"), "empty target created a temporary file");
    }

    const auto top = (dir / "atomic-top.bin").string();
    const std::vector<uint8_t> old{'o', 'l', 'd'};
    const std::vector<uint8_t> replacement{'n', 'e', 'w'};
    cal::write_top_records(old, top);
    {
        File out(top.c_str(), File::Publish::atomic);
        out.write("new", 3);
        CHECK(file_bytes(top) == old, "staged bytes reached the old file before finish");
    }
    CHECK(file_bytes(top) == old && !std::filesystem::exists(top + ".part"),
          "abandoned write changed the old file or left a temporary file");
    {
        File out(top.c_str(), File::Publish::atomic);
        out.write("new", 3);
        out.finish();
    }
    CHECK(file_bytes(top) == replacement && !std::filesystem::exists(top + ".part"),
          "finished write did not replace the old file");
    cal::write_top_records({}, top);
    CHECK(file_bytes(top).empty() && !std::filesystem::exists(top + ".part"),
          "empty atomic write did not publish an empty file");
}

void calibration_checks(const Model& model, const std::vector<std::vector<int32_t>>& tokens,
                        const std::vector<std::vector<EngramBatchInput>>& engram, vf::precision::Plan plan,
                        const std::filesystem::path& dir) {
    const auto& cfg = model.config;
    const int windows = int(tokens.size());
    auto file = [&](const std::string& name) { return (dir / name).string(); };

    std::printf("== F1 window files\n");
    {
        const auto path = file("window_0.bin");
        CHECK(!std::filesystem::exists(path + ".part"), "a .part file stayed behind");
        const auto bytes = std::filesystem::file_size(path);
        std::filesystem::copy_file(path, file("cut.bin"));
        std::filesystem::resize_file(file("cut.bin"), bytes - 1);
        CHECK(throws_any([&] { cal::read_window(file("cut.bin")); }), "a truncated window file was read");
        std::filesystem::copy_file(path, file("long.bin"));
        std::filesystem::resize_file(file("long.bin"), bytes + 1);
        CHECK(throws_any([&] { cal::read_window(file("long.bin")); }), "a window file with extra bytes was read");
        std::filesystem::copy_file(path, file("count.bin"));
        {
            FILE* f = std::fopen(file("count.bin").c_str(), "r+b");
            const uint64_t huge = uint64_t(1) << 60;
            std::fseek(f, 8 + 4, SEEK_SET);
            std::fwrite(&huge, sizeof(huge), 1, f);
            std::fclose(f);
        }
        CHECK(throws_any([&] { cal::read_window(file("count.bin")); }), "a token count past the end was read");
        std::printf("   truncated, extended and oversized count files refused\n");
    }

    // Windows after layer 0, for layer 1 (Engram, KV owner).
    std::vector<cal::CalibWindowState> at1;
    for (int w = 0; w < windows; ++w) {
        auto state = cal::begin_window(model, tokens[size_t(w)], kChunk);
        cal::run_layer(model, 0, state, {}, plan);
        at1.push_back(std::move(state));
    }
    const auto engram_for = [&](int w) {
        return cal::EngramForChunk([&engram, w](size_t c) { return &engram[size_t(w)][c]; });
    };

    std::printf("== E1 Engram inputs required\n");
    {
        auto state = at1[0];
        const bool empty = throws_invalid([&] { cal::run_layer(model, 1, state, {}, plan); });
        const bool null = throws_invalid(
            [&] { cal::run_layer(model, 1, state, [](size_t) -> const EngramBatchInput* { return nullptr; }, plan); });
        std::printf("   no callback throws %d, null inputs throw %d\n", int(empty), int(null));
        CHECK(empty && null, "an Engram layer ran without Engram inputs");
    }

    std::printf("== G1 grouped Gram accumulation\n");
    const int half = cfg.moe_experts / 2;
    std::vector<cal::GramGroup> groups{cal::gram_group(cfg, 0, half), cal::gram_group(cfg, half, half)};
    {
        std::vector<Array> h_in(size_t(cfg.moe_experts), mx::zeros({cfg.hidden_size, cfg.hidden_size}));
        std::vector<Array> h_mid(size_t(cfg.moe_experts), mx::zeros({cfg.moe_inter_dim, cfg.moe_inter_dim}));
        std::vector<int64_t> samples(size_t(cfg.moe_experts), 0);
        for (int w = 0; w < windows; ++w) {
            auto state = at1[size_t(w)];
            std::vector<HessianTap> taps(state.chunks.size());
            for (auto& t : taps) t.pass_a_only = true;
            cal::run_layer(model, 1, state, engram_for(w), plan, [&](size_t c) { return &taps[c]; });
            for (const auto& t : taps) {
                const auto grams = cal::expert_grams(t, cfg.moe_experts);
                for (int e = 0; e < cfg.moe_experts; ++e) {
                    h_in[size_t(e)] = h_in[size_t(e)] + grams.h_in[size_t(e)];
                    h_mid[size_t(e)] = h_mid[size_t(e)] + grams.h_mid[size_t(e)];
                    samples[size_t(e)] += grams.samples[size_t(e)];
                }
            }
            for (auto& group : groups) {
                cal::gram_pass(model, 1, state, engram_for(w), plan, group);
            }
            CHECK(state.next_layer == 1, "a Gram pass advanced the window");
        }
        double worst = 0;
        bool same_samples = true;
        for (const auto& group : groups) {
            for (int i = 0; i < group.count; ++i) {
                const int e = group.first + i;
                same_samples = same_samples && group.samples[size_t(i)] == samples[size_t(e)];
                for (const auto& [got, want] :
                     {std::pair{mx::squeeze(mx::slice(group.h_in, {i, 0, 0}, {i + 1, cfg.hidden_size, cfg.hidden_size}), 0),
                                h_in[size_t(e)]},
                      std::pair{mx::squeeze(mx::slice(group.h_mid, {i, 0, 0},
                                                      {i + 1, cfg.moe_inter_dim, cfg.moe_inter_dim}), 0),
                                h_mid[size_t(e)]}}) {
                    const float scale = std::max(1e-30f, mx::max(mx::abs(want)).item<float>());
                    worst = std::max(worst, double(mx::max(mx::abs(got - want)).item<float>() / scale));
                }
            }
        }
        std::printf("   two groups of %d experts: max relative difference %.2e, samples equal %d\n", half, worst,
                    int(same_samples));
        CHECK(worst <= 1e-5 && same_samples, "grouped Gram matrices differ from the per expert ones");
    }

    std::printf("== Q1 layer solve and candidate comparison\n");
    cal::LayerQuant quant;
    const size_t streams_before = mx::get_streams().size();
    for (const auto& group : groups) {
        cal::solve_group(model, 1, group, quant, 3);
    }
    cal::finish(quant);
    const size_t streams_after = mx::get_streams().size();
    std::printf("   MLX streams before the solves %zu, after %zu\n", streams_before, streams_after);
    CHECK(streams_after == streams_before, "the solve opened MLX streams on another thread");
    {
        const int e = cfg.moe_experts;
        const int inter = cfg.moe_inter_dim;
        const int hidden = cfg.hidden_size;
        const std::vector<std::tuple<std::string, mx::Shape>> want{
            {"gu2/w1.weight", {e, inter, hidden * 2 / 32}}, {"gu2/w3.weight", {e, inter, hidden * 2 / 32}},
            {"gu3/w1.weight", {e, inter, hidden * 3 / 32}}, {"gu3/w3.weight", {e, inter, hidden * 3 / 32}},
            {"base/w2.weight", {e, hidden, inter * 3 / 32}}, {"base/w2.scales", {e, hidden, inter / 64}},
            {"gu2/w1.biases", {e, inter, hidden / 64}}};
        for (const auto& [name, shape] : want) {
            CHECK(quant.tensors.contains(name) && quant.tensors.at(name).shape() == shape, "%s shape", name.c_str());
        }
        CHECK(quant.tensors.size() == 15, "%zu layer tensors", quant.tensors.size());
        int64_t experts = 0;
        for (int i = 0; i < 3; ++i) experts += quant.paths[size_t(i)];
        CHECK(experts == e, "solver paths cover %lld experts", (long long)experts);
        std::printf("   15 tensors, gate/up paths %lld/%lld/%lld, down paths %lld/%lld/%lld\n",
                    (long long)quant.paths[0], (long long)quant.paths[1], (long long)quant.paths[2],
                    (long long)quant.paths[3], (long long)quant.paths[4], (long long)quant.paths[5]);

        auto plain = at1[1];
        cal::run_layer(model, 1, plain, engram_for(1), plan);
        auto compared = at1[1];
        cal::DeltaSums delta;
        cal::advance(model, 1, compared, engram_for(1), plan, &quant, &delta);
        uint64_t diff = 0;
        for (size_t c = 0; c < plain.chunks.size(); ++c) {
            diff += bit_mismatches(plain.chunks[c].h, compared.chunks[c].h) +
                    bit_mismatches(plain.chunks[c].pre_mix, compared.chunks[c].pre_mix);
        }
        for (size_t i = 0; i < plain.pools.size(); ++i) {
            diff += plain.pools[i].main != compared.pools[i].main || plain.pools[i].index != compared.pools[i].index;
        }
        const double mse2 = delta.gu2 / double(delta.values);
        const double mse3 = delta.gu3 / double(delta.values);
        std::printf("   MoE output MSE: 2-bit %.3e, 3-bit %.3e over %lld values, delta %.3e, state mismatches %llu\n",
                    mse2, mse3, (long long)delta.values, mse2 - mse3, (unsigned long long)diff);
        CHECK(delta.values == int64_t(kWindow) * hidden, "compared %lld values", (long long)delta.values);
        CHECK(mse2 > mse3 && mse3 > 0, "the 3-bit candidate is not closer to the teacher");
        CHECK(diff == 0 && compared.next_layer == 2, "the compared pass B changed the forward");
    }

    std::printf("== K1 top 128 records and student scores\n");
    {
        std::vector<cal::CalibWindowState> done;
        for (int w = 0; w < windows; ++w) {
            done.push_back(cal::read_window(file("window_" + std::to_string(w) + ".bin")));
        }
        const auto own = cal::top_records(model, done[0]);
        const auto other = cal::top_records(model, done[1]);
        CHECK(own.size() == size_t(kWindow) * 1032, "%zu record bytes", own.size());
        cal::StudentScores same;
        cal::score(model, done[0], own, same);
        cal::StudentScores cross;
        cal::score(model, done[0], other, cross);
        const double rows = double(same.rows);
        std::printf("   self: bucket %.3e, upper %.3e, top1 %.3f, top5 %.3f\n", same.bucket / rows, same.upper / rows,
                    same.top1 / rows, same.top5 / (5 * rows));
        std::printf("   other window: bucket %.3e, upper %.3e, top1 %.3f, top5 %.3f\n", cross.bucket / rows,
                    cross.upper / rows, cross.top1 / rows, cross.top5 / (5 * rows));
        CHECK(same.bucket / rows < 1e-6 && same.top1 == same.rows && same.top5 == 5 * same.rows,
              "the teacher does not match itself");
        CHECK(same.upper >= same.bucket, "self upper bound below the bucket bound");
        CHECK(cross.bucket > 0 && cross.upper >= cross.bucket && std::isfinite(cross.upper),
              "cross window bounds out of order");

        // A confident student whose tail log probabilities sit near -120, below the FP32
        // range of their sum: the tail bucket must stay finite.
        const int vocab = cfg.vocab_size;
        const int tail_rows = 2;
        std::vector<uint8_t> records;
        std::vector<float> logq(size_t(tail_rows) * size_t(vocab));
        const double tail_prob = 1e-3;
        const int tail = vocab - cal::kTopTokens;
        for (int r = 0; r < tail_rows; ++r) {
            const auto put = [&](const void* p) {
                const auto* b = static_cast<const uint8_t*>(p);
                records.insert(records.end(), b, b + 4);
            };
            for (uint32_t k = 0; k < uint32_t(cal::kTopTokens); ++k) {
                put(&k);
            }
            for (int k = 0; k < cal::kTopTokens; ++k) {
                const float lp = float(std::log((1.0 - tail_prob) / cal::kTopTokens));
                put(&lp);
            }
            const float tp = float(tail_prob);
            const float ne = float(tail_prob * std::log(tail_prob / tail));
            put(&tp);
            put(&ne);
            for (int v = 0; v < vocab; ++v) {
                logq[size_t(r) * vocab + v] =
                    v < cal::kTopTokens ? float(-std::log(double(cal::kTopTokens))) : -110.0f - float(v % 16);
            }
        }
        cal::StudentScores extreme;
        cal::score_log_probs(Array(logq.data(), {tail_rows, vocab}, mx::float32), records, extreme);
        std::printf("   tail near -120: bucket %.4e, upper %.4e per row\n", extreme.bucket / tail_rows, extreme.upper / tail_rows);
        CHECK(std::isfinite(extreme.bucket) && 0 <= extreme.bucket && extreme.bucket <= extreme.upper &&
                  std::isfinite(extreme.upper),
              "an underflowing student tail breaks the bounds");
    }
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
        aligned_file_checks(dir);
        file_lifecycle_checks(dir);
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
        calibration_checks(model, tokens, engram, plan, dir);
        std::filesystem::remove_all(dir);
        rotation_checks();
    } catch (const std::exception& error) {
        CHECK(false, "exception: %s", error.what());
    }
    std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
