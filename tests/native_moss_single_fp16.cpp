// Build on Apple silicon with MLX 0.32.5:
//   c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/native_moss_single_fp16.cpp native/moss_dit.cpp native/moss_vae.cpp \
//     native/image_projection.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework Metal -framework Foundation -framework Accelerate \
//     -o target/native_moss_single_fp16
//
// FP16 projections keep one FP16 copy of each block weight. These checks run the FP16 projection kernel
// directly, so they cover GPUs where the kernel runs without NAX acceleration too:
//   1. The single copy drops every source block weight, also without FP32 precast, and its forward pass is
//      bitwise identical to a pass that prescales the source weights on each call, with and without LoRA.
//   2. A single image run releases the DiT weights before its VAE decode, also when it may replay.
//   3. A stock replay, from a nonfinite step or from a nonfinite decoded image, restores the exact weights
//      from the host copy and matches an exact run bitwise, with Euler and UniPC, with and without LoRA. A
//      resident model serves a clean FP16 run after the replay.

#include "moss_dit.hpp"
#include "weights_fixture.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <memory>
#include <string>
#include <vector>

namespace mx = mlx::core;
using namespace vf;
using namespace vf::moss;

namespace {

constexpr int num_layers = 4;
constexpr int hidden = 256;
constexpr int head_dim = 128;
constexpr int ffn = 512;
constexpr int text_in = 256;
constexpr int latent_ch = 128;

uint16_t f32_to_bf16_bits(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

std::vector<float> deterministic(size_t len, uint64_t seed, float scale) {
    uint64_t x = seed ^ 0x9e3779b97f4a7c15ull;
    std::vector<float> out(len);
    for (auto& v : out) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        const float u = static_cast<float>(x >> 40) / static_cast<float>(1u << 24);
        v = (u * 2.0f - 1.0f) * scale;
    }
    return out;
}

// The host copy of a checkpoint stands in for the file a replay restores from.
struct HostTensor {
    std::vector<int> shape;
    std::vector<uint16_t> bf16;

    NativeTensorBytes bytes() const {
        return NativeTensorBytes{
            reinterpret_cast<const uint8_t*>(bf16.data()),
            bf16.size() * sizeof(uint16_t),
            NativeDType::bf16,
            shape.data(),
            shape.size(),
        };
    }
};

using HostCheckpoint = std::map<std::string, HostTensor>;

HostCheckpoint make_host_dit(bool wide_range_block) {
    HostCheckpoint ckpt;
    uint64_t seed = 100;
    auto add = [&](const std::string& name, std::vector<int> shape, float scale) {
        size_t len = 1;
        for (int d : shape) {
            len *= static_cast<size_t>(d);
        }
        const auto values = deterministic(len, ++seed, scale);
        HostTensor t{std::move(shape), std::vector<uint16_t>(len)};
        for (size_t i = 0; i < len; ++i) {
            t.bf16[i] = f32_to_bf16_bits(values[i]);
        }
        ckpt.emplace(name, std::move(t));
    };
    for (int l = 0; l < num_layers; ++l) {
        const auto p = "layers." + std::to_string(l);
        add(p + ".proj.qkv.weight", {3 * hidden, hidden}, 0.03f);
        add(p + ".proj.o.weight", {hidden, hidden}, 0.03f);
        add(p + ".proj.ffn_up_gate.weight", {2 * ffn, hidden}, 0.03f);
        add(p + ".proj.ffn_down.weight", {hidden, ffn}, 0.03f);
        add(p + ".norm1.weight", {hidden}, 1.0f);
        add(p + ".norm2.weight", {hidden}, 1.0f);
        add(p + ".q_norm.weight", {head_dim}, 1.0f);
        add(p + ".k_norm.weight", {head_dim}, 1.0f);
    }
    add("text_embedder.proj.weight", {hidden, text_in}, 0.03f);
    add("text_embedder.proj.bias", {hidden}, 0.01f);
    add("time_embedding.0.weight", {hidden, 256}, 0.03f);
    add("time_embedding.0.bias", {hidden}, 0.01f);
    add("time_embedding.2.weight", {hidden, hidden}, 0.03f);
    add("time_embedding.2.bias", {hidden}, 0.01f);
    add("shared_block_modulation.weight", {6 * hidden, hidden}, 0.02f);
    add("shared_block_modulation.bias", {6 * hidden}, 0.01f);
    add("video_embedder.weight", {hidden, latent_ch}, 0.03f);
    add("video_embedder.bias", {hidden}, 0.01f);
    add("video_head_modulation.weight", {2 * hidden, hidden}, 0.02f);
    add("video_head_modulation.bias", {2 * hidden}, 0.01f);
    add("final_norm_video.weight", {hidden}, 1.0f);
    add("final_linear_video.weight", {latent_ch, hidden}, 0.03f);
    if (wide_range_block) {
        // One row near 1e8 over a 1e-2 bulk does not fit FP16, so this weight keeps its source tensor.
        auto& t = ckpt.at("layers.1.proj.ffn_down.weight");
        for (int c = 0; c < ffn; ++c) {
            t.bf16[static_cast<size_t>(c)] = f32_to_bf16_bits(1.0e8f);
        }
    }
    return ckpt;
}

Weights weights_from_host(const HostCheckpoint& ckpt) {
    Weights w;
    for (const auto& [name, t] : ckpt) {
        auto arr = array_from_bytes_on_gpu(t.bytes());
        mx::eval(arr);
        w.tensors.emplace(name, std::move(arr));
    }
    return w;
}

Weights make_vae(bool nonfinite_red) {
    Weights w;
    uint64_t seed = 9000;
    auto add = [&](const std::string& name, const mx::Shape& shape, float scale, bool ones = false) {
        ++seed;
        auto arr = ones ? mx::ones(shape, mx::float32)
            : (scale == 0.0f ? mx::zeros(shape, mx::float32)
                             : mx::random::normal(shape, mx::float32, mx::random::key(seed)) * scale);
        mx::eval(arr);
        w.tensors.emplace(name, std::move(arr));
    };
    add("bn.running_mean", {128}, 0.0f);
    add("bn.running_var", {128}, 1.0f, true);
    add("decoder.post_quant_conv.weight", {32, 32, 1, 1}, 0.05f);
    add("decoder.post_quant_conv.bias", {32}, 0.0f);
    add("decoder.conv_in.weight", {32, 32, 3, 3}, 0.05f);
    add("decoder.conv_in.bias", {32}, 0.0f);
    auto add_res = [&](const std::string& p) {
        add(p + ".norm1.weight", {32}, 1.0f, true);
        add(p + ".norm1.bias", {32}, 0.0f);
        add(p + ".conv1.weight", {32, 32, 3, 3}, 0.04f);
        add(p + ".conv1.bias", {32}, 0.0f);
        add(p + ".norm2.weight", {32}, 1.0f, true);
        add(p + ".norm2.bias", {32}, 0.0f);
        add(p + ".conv2.weight", {32, 32, 3, 3}, 0.04f);
        add(p + ".conv2.bias", {32}, 0.0f);
    };
    add_res("decoder.mid.block_1");
    add("decoder.mid.attn_1.norm.weight", {32}, 1.0f, true);
    add("decoder.mid.attn_1.norm.bias", {32}, 0.0f);
    for (const char* p : {"q", "k", "v", "proj_out"}) {
        add(std::string("decoder.mid.attn_1.") + p + ".weight", {32, 32, 1, 1}, 0.05f);
        add(std::string("decoder.mid.attn_1.") + p + ".bias", {32}, 0.0f);
    }
    add_res("decoder.mid.block_2");
    for (int level = 0; level <= 3; ++level) {
        for (int b = 0; b < 3; ++b) {
            add_res("decoder.up." + std::to_string(level) + ".block." + std::to_string(b));
        }
        if (level != 0) {
            add("decoder.up." + std::to_string(level) + ".upsample.conv.weight", {32, 32, 3, 3}, 0.04f);
            add("decoder.up." + std::to_string(level) + ".upsample.conv.bias", {32}, 0.0f);
        }
    }
    add("decoder.norm_out.weight", {32}, 1.0f, true);
    add("decoder.norm_out.bias", {32}, 0.0f);
    add("decoder.conv_out.weight", {3, 32, 3, 3}, 0.05f);
    if (nonfinite_red) {
        const float bias[3] = {std::numeric_limits<float>::infinity(), 0.0f, 0.0f};
        auto arr = Array(bias, {3}, mx::float32);
        mx::eval(arr);
        w.tensors.emplace("decoder.conv_out.bias", std::move(arr));
    } else {
        add("decoder.conv_out.bias", {3}, 0.0f);
    }
    return w;
}

// A LoRA with a low-rank delta on rows of one QKV weight and a full delta on one O weight.
struct HostLora {
    std::vector<float> a_q = deterministic(4 * hidden, 81, 0.25f);
    std::vector<float> b_q = deterministic(hidden * 4, 82, 0.25f);
    std::vector<float> diff_o = deterministic(hidden * hidden, 83, 2.0e-3f);
    std::vector<int> a_shape{4, hidden};
    std::vector<int> b_shape{hidden, 4};
    std::vector<int> o_shape{hidden, hidden};

    static NativeTensorBytes f32_bytes(const std::vector<float>& v, const std::vector<int>& shape) {
        return NativeTensorBytes{
            reinterpret_cast<const uint8_t*>(v.data()), v.size() * 4, NativeDType::f32, shape.data(), shape.size()};
    }

    std::vector<std::pair<std::string, std::vector<NativeLoraTensorOp>>> ops() const {
        const NativeTensorBytes none{};
        return {
            {"layers.0.proj.qkv.weight",
             {NativeLoraTensorOp{
                 0, static_cast<uint32_t>(hidden), 0, NativeLoraOpKind::low_rank, 0.75f,
                 f32_bytes(a_q, a_shape), f32_bytes(b_q, b_shape), none}}},
            {"layers.1.proj.o.weight",
             {NativeLoraTensorOp{
                 0, static_cast<uint32_t>(hidden), 0, NativeLoraOpKind::full_weight, 0.5f,
                 none, none, f32_bytes(diff_o, o_shape)}}},
        };
    }
};

void apply_lora(MossModel& model, const HostCheckpoint& ckpt, const HostLora& lora) {
    for (const auto& [name, ops] : lora.ops()) {
        model.apply_lora_to_tensor(name, ckpt.at(name).bytes(), ops.data(), ops.size(), true);
    }
}

// Restore every DiT tensor in its exact form, the way the owner of a run does from disk.
void restore_from_host(MossModel& model, const HostCheckpoint& ckpt, const HostLora* lora) {
    if (!lora) {
        model.restore_exact_weights(weights_from_host(ckpt));
        return;
    }
    model.begin_exact_restore();
    const auto ops = lora->ops();
    for (const auto& [name, t] : ckpt) {
        bool fused = false;
        for (const auto& [target, target_ops] : ops) {
            if (target == name) {
                model.apply_lora_to_tensor(name, t.bytes(), target_ops.data(), target_ops.size(),
                                           is_block_weight_name(name));
                fused = true;
            }
        }
        if (!fused) {
            model.restore_pristine_tensor(name, t.bytes(), is_block_weight_name(name));
        }
    }
}

DenoiseOptions options(bool fp16_proj, bool keep_o = false) {
    DenoiseOptions o{true, true, true, false, true};
    o.fp16_proj = fp16_proj;
    o.fp16_keep_o_fp32 = keep_o;
    return o;
}

std::unique_ptr<MossModel> make_model(const HostCheckpoint& ckpt, const Weights& vae, DenoiseOptions opts,
                                      bool precast_f32, const HostLora* lora) {
    auto model = std::make_unique<MossModel>(weights_from_host(ckpt),
                                             std::make_optional(vf::test::make_weights_variant(vae)),
                                             "", opts, precast_f32, true);
    if (lora) {
        apply_lora(*model, ckpt, *lora);
    }
    return model;
}

struct Inputs {
    Array pos;
    Array neg;
    Array noise;
    int h_lat;
    int w_lat;
};

Inputs make_inputs(int h_lat, int w_lat) {
    Inputs in{
        mx::random::normal({4, text_in}, mx::float32, mx::random::key(301)) * 0.2f,
        mx::random::normal({3, text_in}, mx::float32, mx::random::key(302)) * 0.2f,
        mx::random::normal({1, latent_ch, h_lat, w_lat}, mx::float32, mx::random::key(303)),
        h_lat,
        w_lat,
    };
    mx::eval(in.pos, in.neg, in.noise);
    return in;
}

const std::vector<float> sigmas = {1.0f, 0.91f, 0.717f, 0.024f, 0.0f};
constexpr float guidance = 3.0f;

struct RunResult {
    Array latent;
    Array image;
    size_t nonfinite_fallbacks;
    size_t fp16_proj_steps;
    size_t restores;
};

using Hook = std::function<void(MossModel&, const MossRunStepProgress&)>;

RunResult run_model(MossModel& model, const Inputs& in, Sampler sampler, bool release, size_t max_blocks,
                    const std::function<void(MossModel&)>& restore, const Hook& hook = {}) {
    MossRun run(model, in.pos, &in.neg, in.noise, sigmas, in.h_lat, in.w_lat, guidance, -1, true, false, false, 0,
                -1.0f, false, release, false, sampler);
    size_t restores = 0;
    while (true) {
        const auto p = run.advance(max_blocks);
        if (p.done) {
            break;
        }
        if (run.awaits_exact_weights()) {
            if (!restore) {
                throw std::runtime_error("run asked for exact weights without a restore path");
            }
            restore(model);
            ++restores;
        }
        if (hook) {
            hook(model, p);
        }
    }
    return {run.latent(), run.image(), run.nonfinite_fallbacks(), run.fp16_proj_steps(), restores};
}

bool bitwise_equal(const std::string& label, const Array& actual, const Array& expected) {
    if (actual.shape() != expected.shape()) {
        std::fprintf(stderr, "FAIL %s: shape mismatch\n", label.c_str());
        return false;
    }
    const auto a = mx::contiguous(mx::astype(actual, mx::float32));
    const auto e = mx::contiguous(mx::astype(expected, mx::float32));
    mx::eval(a, e);
    const auto* ap = reinterpret_cast<const uint32_t*>(a.data<float>());
    const auto* ep = reinterpret_cast<const uint32_t*>(e.data<float>());
    size_t diffs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (ap[i] != ep[i]) {
            if (diffs == 0) {
                std::fprintf(stderr, "FAIL %s: first diff at %zu got=0x%08x want=0x%08x\n",
                             label.c_str(), i, ap[i], ep[i]);
            }
            ++diffs;
        }
    }
    if (diffs != 0) {
        std::fprintf(stderr, "FAIL %s: %zu of %zu elements differ\n", label.c_str(), diffs, a.size());
        return false;
    }
    std::printf("%s: 0 ULP (%zu elements)\n", label.c_str(), a.size());
    return true;
}

bool expect(bool condition, const std::string& what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
    }
    return condition;
}

std::vector<std::string> block_names() {
    std::vector<std::string> names;
    for (int l = 0; l < num_layers; ++l) {
        for (const char* s : {".proj.qkv.weight", ".proj.o.weight", ".proj.ffn_up_gate.weight",
                              ".proj.ffn_down.weight"}) {
            names.push_back("layers." + std::to_string(l) + s);
        }
    }
    return names;
}

size_t resident_dit_bytes(const MossModel& model) {
    size_t bytes = 0;
    for (const auto& [name, t] : model.dit_weights().tensors) {
        bytes += t.nbytes();
    }
    for (const auto& name : block_names()) {
        if (const auto* p = model.prescaled_weight(name)) {
            bytes += p->fp16.nbytes() + p->meta.nbytes();
        }
    }
    return bytes;
}

// The pass the dual-copy model ran without precast: each projection prescales its source weight.
Array prescale_each_call_latent(const Weights& w, const Inputs& in) {
    const auto cfg = DitConfig::from_weights(w);
    const auto opts = options(true);
    const int pixels = in.h_lat * in.w_lat;
    const auto pos = build_denoiser_context(w, cfg, in.pos, in.h_lat, in.w_lat);
    const auto neg = build_denoiser_context(w, cfg, in.neg, in.h_lat, in.w_lat);
    Array latent = mx::transpose(in.noise, {0, 2, 3, 1});
    for (size_t i = 0; i + 1 < sigmas.size(); ++i) {
        auto cursor = begin_dit_step(w, cfg, pos.text, &neg.text, pixels, opts, latent, sigmas[i], sigmas[i + 1],
                                     guidance, -1, ProjectionMode::fp16_nax, false, true, false, false);
        int executed = 0;
        std::vector<Array> flags;
        advance_dit_blocks(w, cfg, pos.cos, pos.sin, &neg.cos, &neg.sin, pixels, opts, nullptr, cursor,
                           std::numeric_limits<int>::max(), executed, nullptr, &flags, nullptr);
        latent = finish_dit_step(w, cfg, pixels, opts, nullptr, cursor).next_latent;
        mx::eval(latent);
    }
    return latent;
}

bool test_single_copy_matches_prescale_each_call() {
    const auto in = make_inputs(4, 4);
    const auto vae = make_vae(false);
    const HostLora lora;
    bool ok = true;
    for (const bool precast : {false, true}) {
        for (const bool with_lora : {false, true}) {
            const auto label = std::string("single_copy precast=") + (precast ? "1" : "0")
                + " lora=" + (with_lora ? "1" : "0");
            const auto ckpt = make_host_dit(true);
            auto model = make_model(ckpt, vae, options(true), precast, with_lora ? &lora : nullptr);

            // The weights the dual-copy model kept beside its FP16 copies.
            auto reference = weights_from_host(ckpt);
            if (with_lora) {
                for (const auto& [name, ops] : lora.ops()) {
                    const auto base = array_from_bytes_on_gpu(ckpt.at(name).bytes());
                    reference.tensors.insert_or_assign(
                        name, fuse_tensor_fp32_on_gpu(base, ops.data(), ops.size(),
                                                      precast ? mx::float32 : base.dtype()));
                }
            }

            for (const auto& name : block_names()) {
                const auto* cached = model->prescaled_weight(name);
                if (name == "layers.1.proj.ffn_down.weight") {
                    ok = expect(!cached && model->dit_weights().has(name),
                                label + " " + name + " keeps its source tensor when FP16 cannot hold its range")
                        && ok;
                    continue;
                }
                ok = expect(cached && !model->dit_weights().has(name),
                            label + " " + name + " is resident only as its FP16 copy") && ok;
                if (cached) {
                    const auto expected = fp16_nax::prescale_2d(reference.get(name));
                    ok = bitwise_equal(label + " " + name + " fp16", mx::view(cached->fp16, mx::int16),
                                       mx::view(expected.fp16, mx::int16))
                        && bitwise_equal(label + " " + name + " meta", cached->meta, expected.meta) && ok;
                }
            }
            ok = expect(!model->has_exact_dit_weights(), label + " reports missing exact weights") && ok;

            const auto expected_latent = prescale_each_call_latent(reference, in);
            const auto got = run_model(*model, in, Sampler::euler, false, 3, {});
            ok = bitwise_equal(label + " latent", got.latent, expected_latent)
                && bitwise_equal(label + " image", got.image, decode_image(vae, expected_latent).image)
                && expect(got.fp16_proj_steps == sigmas.size() - 1, label + " ran every step with FP16")
                && expect(got.nonfinite_fallbacks == 0 && got.restores == 0, label + " did not replay") && ok;
            mx::clear_cache();
        }
    }

    // The O weights stay in their source dtype when they keep FP32 projections.
    {
        const auto ckpt = make_host_dit(false);
        auto model = make_model(ckpt, vae, options(true, true), false, nullptr);
        for (const auto& name : block_names()) {
            const bool is_o = name.ends_with(".proj.o.weight");
            ok = expect((model->prescaled_weight(name) == nullptr) == is_o
                            && model->dit_weights().has(name) == is_o,
                        "keep_o " + name) && ok;
        }
    }

    // FP32 edge steps read source weights that the single copy no longer holds.
    {
        const auto ckpt = make_host_dit(false);
        auto model = make_model(ckpt, vae, options(true), false, nullptr);
        bool threw = false;
        try {
            MossRun run(*model, in.pos, &in.neg, in.noise, sigmas, in.h_lat, in.w_lat, guidance, -1, true, false,
                        false, 1, -1.0f, false, false, false);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        ok = expect(threw, "FP16 projections reject FP32 edge steps") && ok;
    }
    return ok;
}

// A model without VAE weights or a VAE path throws when its run reaches the decode. The DiT weights must be
// gone by then. Then a model with a VAE finishes the same run and keeps no DiT weights.
bool test_release_before_vae_decode() {
    const auto in = make_inputs(4, 4);
    const auto ckpt = make_host_dit(false);
    bool ok = true;
    for (const bool fp16 : {true, false}) {
        const auto label = std::string("release_before_vae fp16=") + (fp16 ? "1" : "0");
        auto model = std::make_unique<MossModel>(weights_from_host(ckpt), std::nullopt, "", options(fp16), false,
                                                 true);
        MossRun run(*model, in.pos, &in.neg, in.noise, sigmas, in.h_lat, in.w_lat, guidance, -1, true, false, false,
                    0, -1.0f, false, true, false, Sampler::euler);
        bool decode_failed = false;
        try {
            run.advance(std::numeric_limits<size_t>::max());
        } catch (const std::runtime_error&) {
            decode_failed = true;
        }
        ok = expect(decode_failed && run.fp16_proj_steps() == (fp16 ? sigmas.size() - 1 : 0),
                    label + " reached the decode")
            && expect(model->dit_weights().tensors.empty() && resident_dit_bytes(*model) == 0,
                      label + " released the DiT before the decode") && ok;
        // Synchronize after release_dit_weights(): if it missed its GPU fence, completion callbacks
        // drain here and spill freed weight buffers into MLX's cache.
        mx::synchronize();
        ok = expect(mx::get_cache_memory() == 0,
                    label + " drained MLX buffer cache before VAE decode") && ok;

        auto complete = make_model(ckpt, make_vae(false), options(fp16), false, nullptr);
        const auto done = run_model(*complete, in, Sampler::euler, true, 3, {});
        ok = expect(done.nonfinite_fallbacks == 0 && complete->dit_weights().tensors.empty()
                        && resident_dit_bytes(*complete) == 0,
                    label + " finishes without DiT weights") && ok;
        mx::clear_cache();
    }
    std::printf("release_before_vae checks %s\n", ok ? "PASSED" : "FAILED");
    return ok;
}

bool test_stock_replay_restores_exact_weights() {
    const auto in = make_inputs(4, 4);
    const HostLora lora;
    const auto ckpt = make_host_dit(false);
    bool ok = true;
    struct Case {
        const char* name;
        Sampler sampler;
        bool with_lora;
        bool nonfinite_image;
    };
    const Case cases[] = {
        {"step_nan_euler", Sampler::euler, false, false},
        {"step_nan_euler_lora", Sampler::euler, true, false},
        {"step_nan_unipc", Sampler::unipc, false, false},
        {"step_nan_unipc_lora", Sampler::unipc, true, false},
        {"image_inf_euler", Sampler::euler, false, true},
        {"image_inf_euler_lora", Sampler::euler, true, true},
        {"image_inf_unipc", Sampler::unipc, false, true},
        {"image_inf_unipc_lora", Sampler::unipc, true, true},
    };
    for (const bool precast : {false, true}) {
        for (const auto& c : cases) {
            const std::string label = std::string(c.name) + (precast ? "_precast" : "");
            const auto* l = c.with_lora ? &lora : nullptr;
            const auto vae = make_vae(c.nonfinite_image);
            const auto restore = [&](MossModel& m) { restore_from_host(m, ckpt, l); };

            auto exact_model = make_model(ckpt, vae, options(false), precast, l);
            const auto exact = run_model(*exact_model, in, c.sampler, false, std::numeric_limits<size_t>::max(), {});
            exact_model.reset();

            // A nonfinite image replays after the decode of a single image run, which released the DiT first. A
            // NaN in one FP16 weight copy makes step 1 nonfinite, on a resident model that serves later runs.
            const bool release = c.nonfinite_image;
            auto model = make_model(ckpt, vae, options(true), precast, l);
            bool corrupted = false;
            const Hook corrupt = [&](MossModel& m, const MossRunStepProgress& p) {
                if (!c.nonfinite_image && !corrupted && p.current_step == 1) {
                    auto* copy = const_cast<fp16_nax::PrescaledTensor*>(m.prescaled_weight("layers.2.proj.qkv.weight"));
                    copy->fp16 = mx::full(copy->fp16.shape(), std::numeric_limits<float>::quiet_NaN(), mx::float16);
                    corrupted = true;
                }
            };
            const auto replayed = run_model(*model, in, c.sampler, release, 2, restore, corrupt);
            ok = expect(replayed.nonfinite_fallbacks == 1 && replayed.restores == 1, label + " replays once from disk")
                && expect(model->active_exact_replays() == 0, label + " released exact replay pin")
                && bitwise_equal(label + " latent vs exact", replayed.latent, exact.latent)
                && bitwise_equal(label + " image vs exact", replayed.image, exact.image) && ok;
            if (release) {
                ok = expect(model->dit_weights().tensors.empty() && resident_dit_bytes(*model) == 0,
                            label + " releases the DiT after the replay") && ok;
            } else {
                // Restored block weights keep the checkpoint dtype. Precast LoRA targets stay fused in FP32.
                bool dtype_ok = model->has_exact_dit_weights();
                for (const auto& name : block_names()) {
                    const bool fused = c.with_lora
                        && (name == "layers.0.proj.qkv.weight" || name == "layers.1.proj.o.weight");
                    dtype_ok = dtype_ok && model->dit_weights().get(name).dtype()
                        == (precast && fused ? mx::float32 : mx::bfloat16);
                }
                ok = expect(dtype_ok, label + " restored exact block weight dtype") && ok;
                // The resident model returns to its single FP16 copy and serves a clean run bitwise.
                auto fresh = make_model(ckpt, vae, options(true), precast, l);
                const auto clean = run_model(*fresh, in, c.sampler, false, std::numeric_limits<size_t>::max(), {});
                const auto again = run_model(*model, in, c.sampler, false, 3, {});
                bool single = !model->has_exact_dit_weights();
                for (const auto& name : block_names()) {
                    single = single && model->prescaled_weight(name) && !model->dit_weights().has(name);
                }
                ok = expect(single, label + " returns to one FP16 copy")
                    && expect(again.nonfinite_fallbacks == 0 && again.fp16_proj_steps == sigmas.size() - 1,
                              label + " next run stays on FP16")
                    && bitwise_equal(label + " next run vs fresh model", again.latent, clean.latent) && ok;
            }
            mx::clear_cache();
        }
    }

    // Interleaved resident runs: while run A replays on exact weights, run B must not erase them back to FP16.
    {
        const auto vae = make_vae(false);
        auto exact_model = make_model(ckpt, vae, options(false), true, nullptr);
        const auto exact = run_model(*exact_model, in, Sampler::euler, false, std::numeric_limits<size_t>::max(), {});
        exact_model.reset();

        auto fresh_fp16 = make_model(ckpt, vae, options(true), true, nullptr);
        const auto clean = run_model(*fresh_fp16, in, Sampler::euler, false, std::numeric_limits<size_t>::max(), {});
        fresh_fp16.reset();

        auto model = make_model(ckpt, vae, options(true), true, nullptr);
        MossRun run_a(*model, in.pos, &in.neg, in.noise, sigmas, in.h_lat, in.w_lat, guidance, -1, true, false,
                      false, 0, -1.0f, false, false, false, Sampler::euler);
        MossRun run_b(*model, in.pos, &in.neg, in.noise, sigmas, in.h_lat, in.w_lat, guidance, -1, true, false,
                      false, 0, -1.0f, false, false, false, Sampler::euler);

        // Step 0 succeeds on FP16 for run A.
        const size_t blocks_per_step = static_cast<size_t>(model->config().num_layers);
        run_a.advance(blocks_per_step);
        // Corrupt one FP16 weight before run_a finishes step 1 so run_a enters stock replay.
        auto* copy = const_cast<fp16_nax::PrescaledTensor*>(model->prescaled_weight("layers.2.proj.qkv.weight"));
        copy->fp16 = mx::full(copy->fp16.shape(), std::numeric_limits<float>::quiet_NaN(), mx::float16);
        while (!run_a.is_done() && !run_a.awaits_exact_weights()) {
            run_a.advance(blocks_per_step);
        }
        ok = expect(run_a.awaits_exact_weights() && model->active_exact_replays() == 1,
                    "interleaved run A acquired exact replay pin") && ok;
        restore_from_host(*model, ckpt, nullptr);
        ok = expect(model->has_exact_dit_weights(), "interleaved restore populated exact weights") && ok;

        // Interleave run_b (FP16) with run_a (exact replay) until both finish.
        while (!run_a.is_done() || !run_b.is_done()) {
            if (!run_b.is_done()) {
                run_b.advance(2);
                if (!run_a.is_done()) {
                    ok = expect(model->has_exact_dit_weights(),
                                "interleaved run B kept exact weights while run A replays") && ok;
                }
            }
            if (!run_a.is_done()) {
                run_a.advance(2);
            }
        }
        ok = expect(model->active_exact_replays() == 0, "interleaved replay pin cleared after run A")
            && bitwise_equal("interleaved run A vs exact", run_a.latent(), exact.latent)
            && bitwise_equal("interleaved run B vs fresh FP16", run_b.latent(), clean.latent) && ok;

        // After run A finishes, the next FP16 run returns the resident model to a single FP16 copy.
        const auto after = run_model(*model, in, Sampler::euler, false, 3, {});
        ok = expect(!model->has_exact_dit_weights() && after.nonfinite_fallbacks == 0,
                    "interleaved model returned to single FP16 copy after replay")
            && bitwise_equal("interleaved run C vs fresh FP16", after.latent, clean.latent) && ok;
        mx::clear_cache();
    }

    // Advancing past a replay without restoring the weights fails closed.
    {
        const auto vae = make_vae(true);
        auto model = make_model(ckpt, vae, options(true), false, nullptr);
        MossRun run(*model, in.pos, &in.neg, in.noise, sigmas, in.h_lat, in.w_lat, guidance, -1, true, false,
                    false, 0, -1.0f, false, true, false, Sampler::euler);
        while (!run.advance(std::numeric_limits<size_t>::max()).done && !run.awaits_exact_weights()) {
        }
        bool threw = false;
        try {
            run.advance(1);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        ok = expect(run.awaits_exact_weights() && threw, "advance without restored weights throws") && ok;
    }
    return ok;
}

bool fp16_projection_kernel_runs() {
    try {
        const auto x = mx::random::normal({64, 128}, mx::float32, mx::random::key(1));
        const auto w = mx::random::normal({64, 128}, mx::float32, mx::random::key(2));
        const auto y = fp16_nax::project_fp16_nax(x, w);
        mx::eval(y);
        return true;
    } catch (const std::exception& e) {
        std::printf("FP16 projection kernel unavailable: %s\n", e.what());
        return false;
    }
}

} // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    if (!fp16_projection_kernel_runs()) {
        std::printf("SKIP: the FP16 projection kernel does not run on this GPU\n");
        return 0;
    }
    bool ok = true;
    ok = test_single_copy_matches_prescale_each_call() && ok;
    ok = test_release_before_vae_decode() && ok;
    ok = test_stock_replay_restores_exact_weights() && ok;
    if (!ok) {
        return 1;
    }
    std::printf("ALL native_moss_single_fp16 checks PASSED\n");
    return 0;
}
