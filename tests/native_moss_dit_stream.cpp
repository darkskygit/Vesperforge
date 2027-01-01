// Build on Apple silicon with MLX 0.32.5:
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/native_moss_dit_stream.cpp native/moss_dit.cpp native/moss_vae.cpp \
//     native/image_projection.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework Metal -framework Foundation -framework Accelerate \
//     -o target/native_moss_dit_stream

#include "image_projection.hpp"
#include "moss_dit.hpp"
#include "moss_norm_residual.hpp"
#include "pinned_fd_reader.hpp"

#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mx = mlx::core;
using namespace vf;
using namespace vf::moss;

namespace {

struct ScopedEnv {
    std::string name;
    std::optional<std::string> prev;

    ScopedEnv(const char* env_name, const char* value) : name(env_name) {
        if (const char* cur = std::getenv(env_name)) {
            prev = cur;
        }
        if (value) {
            ::setenv(env_name, value, 1);
        } else {
            ::unsetenv(env_name);
        }
    }

    ~ScopedEnv() {
        if (prev) {
            ::setenv(name.c_str(), prev->c_str(), 1);
        } else {
            ::unsetenv(name.c_str());
        }
    }
};

struct ScopedDevice {
    mx::Device prev;
    explicit ScopedDevice(mx::Device d) : prev(mx::default_device()) { mx::set_default_device(d); }
    ~ScopedDevice() { mx::set_default_device(prev); }
};

struct ScopedTempDir {
    std::filesystem::path path;

    ScopedTempDir() {
        std::string tmpl = (std::filesystem::temp_directory_path() / "vf_moss_stream_XXXXXX").string();
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char* created = ::mkdtemp(buf.data());
        if (!created) {
            throw std::runtime_error("mkdtemp failed for native_moss_dit_stream");
        }
        path = created;
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

bool fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return false;
}

bool assert_bitwise_equal(const char* label, const Array& actual, const Array& expected) {
    if (actual.shape() != expected.shape() || actual.dtype() != expected.dtype()) {
        std::fprintf(stderr, "FAIL %s: shape/dtype mismatch\n", label);
        return false;
    }
    const auto a = mx::contiguous(actual);
    const auto e = mx::contiguous(expected);
    mx::eval(a, e);
    mx::synchronize();
    const auto* ap = a.data<unsigned char>();
    const auto* ep = e.data<unsigned char>();
    const size_t n = a.size();
    const size_t bytes = a.itemsize();
    size_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(ap + i * bytes, ep + i * bytes, bytes) != 0) {
            if (diffs == 0) {
                std::fprintf(stderr, "FAIL %s: first bit diff at idx=%zu\n", label, i);
            }
            ++diffs;
        }
    }
    if (diffs != 0) {
        std::fprintf(stderr, "FAIL %s: %zu bit diffs out of %zu\n", label, diffs, n);
        return false;
    }
    std::printf("PASS %s: 0-ULP bitwise exact (%zu elements)\n", label, n);
    return true;
}

Array make_bf16_weight(const mx::Shape& shape, uint64_t seed, float scale) {
    const auto f32 = mx::random::normal(shape, mx::float32, mx::random::key(seed)) * scale;
    const auto bf16 = mx::astype(f32, mx::bfloat16);
    mx::eval(bf16);
    return bf16;
}

Weights make_synthetic_dit_weights(
    int num_layers, int hidden, int head_dim, int ffn, int text_in, int latent_ch) {
    Weights w;
    uint64_t seed = 200;
    auto add = [&](const std::string& name, const mx::Shape& shape, float scale) {
        ++seed;
        w.tensors.emplace(name, make_bf16_weight(shape, seed, scale));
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
    return w;
}

void save_weights_safetensors(const Weights& w, const std::filesystem::path& path) {
    std::unordered_map<std::string, Array> map;
    map.reserve(w.tensors.size());
    for (const auto& [k, v] : w.tensors) {
        map.emplace(k, v);
    }
    mx::save_safetensors(path.string(), map);
}

Weights load_lazy_weights(const std::filesystem::path& path) {
    auto [tensors, metadata] = vf::load_safetensors_nocache(path, "synthetic MOSS DiT");
    (void)metadata;
    Weights w;
    for (auto& [k, v] : tensors) {
        w.tensors.emplace(k, std::move(v));
    }
    return w;
}

bool verify_sources_unevaluated(const char* label, const MossDitLayerStream& stream) {
    for (size_t l = 0; l < stream.sources.size(); ++l) {
        for (const auto& [key, arr] : stream.sources[l]) {
            if (arr.is_available()) {
                std::fprintf(stderr, "FAIL %s: stream source %s became evaluated\n", label, key.c_str());
                return false;
            }
        }
    }
    return true;
}

Array run_steps_with_stream(
    const Weights& w,
    const DitConfig& cfg,
    const MossDitLayerStream* stream,
    const DenoiserContext& pos_ctx,
    const DenoiserContext* neg_ctx,
    int pixels,
    Array latent,
    int skip_layer,
    ProjectionMode proj_mode,
    bool paired,
    const DenoiseOptions& options,
    int max_blocks_per_call,
    int num_steps = 2) {
    for (int step = 0; step < num_steps; ++step) {
        const float sigma = 1.0f - static_cast<float>(step) / static_cast<float>(num_steps);
        const float next_sigma = 1.0f - static_cast<float>(step + 1) / static_cast<float>(num_steps);
        DitStepCursor cur = begin_dit_step(
            w, cfg, pos_ctx.text, paired ? &neg_ctx->text : nullptr,
            pixels, latent, sigma, next_sigma, 3.5f, skip_layer, proj_mode, paired, false);
        int total_exec = 0;
        while (true) {
            int executed = 0;
            const bool done = advance_dit_blocks(
                w, cfg, pos_ctx.cos, pos_ctx.sin,
                paired ? &neg_ctx->cos : nullptr,
                paired ? &neg_ctx->sin : nullptr,
                pixels, options, nullptr, cur, max_blocks_per_call, executed, stream);
            total_exec += executed;
            if (done) {
                break;
            }
        }
        const int expected_exec = (!paired && skip_layer >= 0 && skip_layer < cfg.num_layers)
            ? (cfg.num_layers - 1)
            : cfg.num_layers;
        if (total_exec != expected_exec) {
            throw std::runtime_error("unexpected executed block count");
        }
        auto out = finish_dit_step(w, cfg, pixels, options, nullptr, cur);
        mx::eval(out.next_latent);
        latent = std::move(out.next_latent);
    }
    return latent;
}

bool test_bf16_stream_parity(const std::filesystem::path& dir) {
    constexpr int num_layers = 4;
    constexpr int hidden = 256;
    constexpr int head_dim = 128;
    constexpr int ffn = 256;
    constexpr int text_in = 64;
    constexpr int latent_ch = 128;
    constexpr int h_lat = 2;
    constexpr int w_lat = 2;
    constexpr int pixels = h_lat * w_lat;

    const auto st_path = dir / "moss_bf16.safetensors";
    {
        auto synth = make_synthetic_dit_weights(num_layers, hidden, head_dim, ffn, text_in, latent_ch);
        save_weights_safetensors(synth, st_path);
    }

    auto ref_w = load_lazy_weights(st_path);
    const auto cfg = DitConfig::from_weights(ref_w);
    if (!has_streamable_moss_blocks(ref_w, cfg)) {
        return fail("expected lazy bf16 weights to be streamable");
    }

    const auto pos_enc = mx::random::normal({4, text_in}, mx::float32, mx::random::key(11));
    const auto neg_enc = mx::random::normal({4, text_in}, mx::float32, mx::random::key(12));
    const auto latent = mx::random::normal({1, h_lat, w_lat, latent_ch}, mx::float32, mx::random::key(13));
    mx::eval(pos_enc, neg_enc, latent);

    const auto pos_ctx = build_denoiser_context(ref_w, cfg, pos_enc, h_lat, w_lat);
    const auto neg_ctx = build_denoiser_context(ref_w, cfg, neg_enc, h_lat, w_lat);

    DenoiseOptions opts{true, true, true, false, true};

    for (bool paired : {false, true}) {
        for (int skip_layer : {-1, 1, 2}) {
            const auto ref_out = run_steps_with_stream(
                ref_w, cfg, nullptr, pos_ctx, &neg_ctx, pixels, latent,
                skip_layer, ProjectionMode::bf16_fused, paired, opts, 100, 2);

            for (int r : {4, 2, 0}) {
                for (int max_blocks : {100, 1}) {
                    auto w = load_lazy_weights(st_path);
                    auto stream = split_moss_streamed_layers(w, cfg, r, false);
                    if ((r < num_layers) != stream.active()) {
                        return fail("unexpected stream.active() state for bf16");
                    }
                    const auto got = run_steps_with_stream(
                        w, cfg, &stream, pos_ctx, &neg_ctx, pixels, latent,
                        skip_layer, ProjectionMode::bf16_fused, paired, opts, max_blocks, 2);
                    const std::string label = "bf16_paired=" + std::to_string(paired)
                        + "_skip=" + std::to_string(skip_layer)
                        + "_r=" + std::to_string(r)
                        + "_mb=" + std::to_string(max_blocks);
                    if (!assert_bitwise_equal(label.c_str(), got, ref_out)) {
                        return false;
                    }
                    if (!verify_sources_unevaluated(label.c_str(), stream)) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

bool test_exact_fp32_stream_parity(const std::filesystem::path& dir) {
    constexpr int num_layers = 4;
    constexpr int hidden = 256;
    constexpr int head_dim = 128;
    constexpr int ffn = 256;
    constexpr int text_in = 64;
    constexpr int latent_ch = 128;
    constexpr int h_lat = 2;
    constexpr int w_lat = 2;
    constexpr int pixels = h_lat * w_lat;

    const auto st_path = dir / "moss_exact.safetensors";
    {
        auto synth = make_synthetic_dit_weights(num_layers, hidden, head_dim, ffn, text_in, latent_ch);
        save_weights_safetensors(synth, st_path);
    }

    auto ref_w = load_lazy_weights(st_path);
    const auto cfg = DitConfig::from_weights(ref_w);
    materialize_dit_weights_for_config(ref_w, cfg, false);

    // Unsplit weights must fail materialize_dit_weights_for_config with resident_layers=0.
    {
        auto bad_w = load_lazy_weights(st_path);
        bool threw = false;
        try {
            materialize_dit_weights_for_config(bad_w, cfg, false, 0);
        } catch (const std::exception&) {
            threw = true;
        }
        if (!threw) {
            return fail("materialize_dit_weights_for_config(limit=0) should reject unsplit weights");
        }
    }

    const auto pos_enc = mx::random::normal({4, text_in}, mx::float32, mx::random::key(21));
    const auto neg_enc = mx::random::normal({4, text_in}, mx::float32, mx::random::key(22));
    const auto latent = mx::random::normal({1, h_lat, w_lat, latent_ch}, mx::float32, mx::random::key(23));
    mx::eval(pos_enc, neg_enc, latent);

    const auto pos_ctx = build_denoiser_context(ref_w, cfg, pos_enc, h_lat, w_lat);
    const auto neg_ctx = build_denoiser_context(ref_w, cfg, neg_enc, h_lat, w_lat);
    DenoiseOptions opts{true, true, true, false, false};

    const auto ref_out = run_steps_with_stream(
        ref_w, cfg, nullptr, pos_ctx, &neg_ctx, pixels, latent,
        -1, ProjectionMode::fp32, true, opts, 100, 2);

    for (int r : {2, 0}) {
        auto w = load_lazy_weights(st_path);
        auto stream = split_moss_streamed_layers(w, cfg, r, true);
        materialize_dit_weights_for_config(w, cfg, false, r);

        auto stream_ptr = std::make_shared<MossDitLayerStream>(std::move(stream));
        MossModel model(std::move(w), cfg, stream_ptr, std::nullopt, "", opts, true, true, false);
        if (!model.has_exact_dit_weights()) {
            return fail("streamed Exact FP32 model must report has_exact_dit_weights() == true");
        }
        if (model.resident_dit_layers() != r) {
            return fail("streamed Exact FP32 model resident_dit_layers mismatch");
        }

        const auto got = run_steps_with_stream(
            model.dit_weights(), cfg, model.dit_stream_snapshot().get(),
            pos_ctx, &neg_ctx, pixels, latent,
            -1, ProjectionMode::fp32, true, opts, 1, 2);
        const std::string label = "exact_fp32_r=" + std::to_string(r);
        if (!assert_bitwise_equal(label.c_str(), got, ref_out)) {
            return false;
        }
        if (!verify_sources_unevaluated(label.c_str(), *model.dit_stream_snapshot())) {
            return false;
        }
    }
    return true;
}

bool test_prequant_convrot_stream_parity(const std::filesystem::path& dir) {
    constexpr int num_layers = 4;
    constexpr int hidden = 256;
    constexpr int head_dim = 128;
    constexpr int ffn = 256;
    constexpr int text_in = 64;
    constexpr int latent_ch = 128;
    constexpr int h_lat = 2;
    constexpr int w_lat = 2;
    constexpr int pixels = h_lat * w_lat;

    const auto st_path = dir / "moss_convrot.safetensors";
    {
        auto synth = make_synthetic_dit_weights(num_layers, hidden, head_dim, ffn, text_in, latent_ch);
        const auto cfg = DitConfig::from_weights(synth);
        quantize_dit_blocks_to_convrot_in_place(synth, cfg);
        save_weights_safetensors(synth, st_path);
    }

    auto ref_w = load_lazy_weights(st_path);
    const auto cfg = DitConfig::from_weights(ref_w);
    vf::image_proj::prepare_convrot_weights(ref_w);

    const auto pos_enc = mx::random::normal({4, text_in}, mx::float32, mx::random::key(31));
    const auto neg_enc = mx::random::normal({4, text_in}, mx::float32, mx::random::key(32));
    const auto latent = mx::random::normal({1, h_lat, w_lat, latent_ch}, mx::float32, mx::random::key(33));
    mx::eval(pos_enc, neg_enc, latent);

    const auto pos_ctx = build_denoiser_context(ref_w, cfg, pos_enc, h_lat, w_lat);
    const auto neg_ctx = build_denoiser_context(ref_w, cfg, neg_enc, h_lat, w_lat);
    DenoiseOptions opts{true, true, true, false, true};

    for (bool paired : {false, true}) {
        const auto ref_out = run_steps_with_stream(
            ref_w, cfg, nullptr, pos_ctx, &neg_ctx, pixels, latent,
            -1, ProjectionMode::bf16_fused, paired, opts, 100, 2);

        for (int r : {2, 0}) {
            auto w = load_lazy_weights(st_path);
            auto stream = split_moss_streamed_layers(w, cfg, r, false);
            if (!stream.active()) {
                return fail("expected active stream for prequant int8_convrot");
            }
            if (!w.validated_convrot_prefixes.contains("layers.2.proj.qkv")) {
                return fail("split_moss_streamed_layers must preserve validated_convrot_prefixes");
            }
            auto stream_ptr = std::make_shared<MossDitLayerStream>(std::move(stream));
            MossModel model(std::move(w), cfg, stream_ptr, std::nullopt, "", opts, false, false, false);
            if (!model.has_exact_dit_weights()) {
                return fail("prequant int8_convrot streamed model must match full-resident has_exact_dit_weights()");
            }
            const auto got = run_steps_with_stream(
                model.dit_weights(), cfg, model.dit_stream_snapshot().get(),
                pos_ctx, &neg_ctx, pixels, latent,
                -1, ProjectionMode::bf16_fused, paired, opts, 1, 2);
            const std::string label = "convrot_paired=" + std::to_string(paired)
                + "_r=" + std::to_string(r);
            if (!assert_bitwise_equal(label.c_str(), got, ref_out)) {
                return false;
            }
            if (!verify_sources_unevaluated(label.c_str(), *model.dit_stream_snapshot())) {
                return false;
            }
        }
    }

    // Verify stock replay (exact=true MossRun) matches between full-resident and r=0 streamed
    // on a native pre-quantized checkpoint without misreporting missing exact weights.
    {
        auto w_full = load_lazy_weights(st_path);
        MossModel full_model(std::move(w_full), std::nullopt, "", opts, false, false, false);
        auto w_stream = load_lazy_weights(st_path);
        auto stream0 = split_moss_streamed_layers(w_stream, cfg, 0, false);
        MossModel stream_model(
            std::move(w_stream), cfg, std::make_shared<MossDitLayerStream>(std::move(stream0)),
            std::nullopt, "", opts, false, false, false);
        if (!full_model.has_exact_dit_weights() || !stream_model.has_exact_dit_weights()) {
            return fail("prequant checkpoint full and r=0 streamed must both report has_exact_dit_weights()");
        }
        const auto noise = mx::random::normal({1, latent_ch, h_lat, w_lat}, mx::float32, mx::random::key(34));
        mx::eval(noise);
        const std::vector<float> sigmas{1.0f, 0.5f, 0.0f};
        MossRun full_run(
            full_model, pos_enc, &neg_enc, noise, sigmas, h_lat, w_lat,
            3.5f, true, false, false, false, Sampler::euler, true);
        MossRun stream_run(
            stream_model, pos_enc, &neg_enc, noise, sigmas, h_lat, w_lat,
            3.5f, true, false, false, false, Sampler::euler, true);
        if (full_run.awaits_exact_weights() || stream_run.awaits_exact_weights()) {
            return fail("prequant exact replay must not stall awaiting exact weights");
        }
        full_run.pause_before_decode();
        stream_run.pause_before_decode();
        while (!full_run.awaits_decode()) {
            full_run.advance(2);
        }
        while (!stream_run.awaits_decode()) {
            stream_run.advance(1);
        }
        if (!assert_bitwise_equal("convrot_exact_replay_r0_vs_full", stream_run.latent(), full_run.latent())) {
            return false;
        }
        if (!verify_sources_unevaluated("convrot_exact_replay_r0", *stream_model.dit_stream_snapshot())) {
            return false;
        }
    }
    return true;
}

bool test_stage3_w8a8_h3072_parity(const std::filesystem::path& dir) {
    constexpr int num_layers = 3;
    constexpr int hidden = 3072;
    constexpr int head_dim = 128;
    constexpr int ffn = 256;
    constexpr int text_in = 64;
    constexpr int latent_ch = 128;
    constexpr int h_lat = 1;
    constexpr int w_lat = 2;
    constexpr int pixels = h_lat * w_lat;

    const auto st_path = dir / "moss_convrot_h3072.safetensors";
    {
        auto synth = make_synthetic_dit_weights(num_layers, hidden, head_dim, ffn, text_in, latent_ch);
        const auto cfg = DitConfig::from_weights(synth);
        quantize_dit_blocks_to_convrot_in_place(synth, cfg);
        save_weights_safetensors(synth, st_path);
    }

    auto ref_w = load_lazy_weights(st_path);
    const auto cfg = DitConfig::from_weights(ref_w);
    vf::image_proj::prepare_convrot_weights(ref_w);

    const auto pos_enc = mx::random::normal({2, text_in}, mx::float32, mx::random::key(41));
    const auto neg_enc = mx::random::normal({2, text_in}, mx::float32, mx::random::key(42));
    const auto latent = mx::random::normal({1, h_lat, w_lat, latent_ch}, mx::float32, mx::random::key(43));
    mx::eval(pos_enc, neg_enc, latent);

    const auto pos_ctx = build_denoiser_context(ref_w, cfg, pos_enc, h_lat, w_lat);
    const auto neg_ctx = build_denoiser_context(ref_w, cfg, neg_enc, h_lat, w_lat);
    DenoiseOptions opts{true, true, true, false, true};

    for (bool paired : {false, true}) {
        const auto ref_out = run_steps_with_stream(
            ref_w, cfg, nullptr, pos_ctx, &neg_ctx, pixels, latent,
            -1, ProjectionMode::bf16_fused, paired, opts, 100, 1);

        for (int r : {1, 0}) {
            auto w = load_lazy_weights(st_path);
            auto stream = split_moss_streamed_layers(w, cfg, r, false);

            DitStepCursor cur = begin_dit_step(
                w, cfg, pos_ctx.text, paired ? &neg_ctx.text : nullptr,
                pixels, latent, 1.0f, 0.0f, 3.5f, -1, ProjectionMode::bf16_fused, paired, false);
            int executed = 0;
            // Step block 0 (resident when r=1) -> block 1 (streamed): must hit Stage 3 W8A8 override.
            if (advance_dit_blocks(
                    w, cfg, pos_ctx.cos, pos_ctx.sin,
                    paired ? &neg_ctx.cos : nullptr, paired ? &neg_ctx.sin : nullptr,
                    pixels, opts, nullptr, cur, 1, executed, &stream)) {
                return fail("h3072 step 0 should not finish all 3 layers");
            }
            if (!cur.pre_norm1 || !cur.pre_norm1->w8a8) {
                return fail("h3072 Stage 3 W8A8 did not trigger across block 0 -> 1 boundary");
            }
            // Step block 1 (streamed) -> block 2 (streamed): must hit Stage 3 W8A8 override.
            if (advance_dit_blocks(
                    w, cfg, pos_ctx.cos, pos_ctx.sin,
                    paired ? &neg_ctx.cos : nullptr, paired ? &neg_ctx.sin : nullptr,
                    pixels, opts, nullptr, cur, 1, executed, &stream)) {
                return fail("h3072 step 1 should not finish all 3 layers");
            }
            if (!cur.pre_norm1 || !cur.pre_norm1->w8a8) {
                return fail("h3072 Stage 3 W8A8 did not trigger across block 1 -> 2 boundary");
            }
            // Finish block 2.
            if (!advance_dit_blocks(
                    w, cfg, pos_ctx.cos, pos_ctx.sin,
                    paired ? &neg_ctx.cos : nullptr, paired ? &neg_ctx.sin : nullptr,
                    pixels, opts, nullptr, cur, 1, executed, &stream)) {
                return fail("h3072 step 2 should finish all 3 layers");
            }
            auto out = finish_dit_step(w, cfg, pixels, opts, nullptr, cur);
            mx::eval(out.next_latent);
            const std::string label = "convrot_h3072_stage3_w8a8_paired=" + std::to_string(paired)
                + "_r=" + std::to_string(r);
            if (!assert_bitwise_equal(label.c_str(), out.next_latent, ref_out)) {
                return false;
            }
            if (!verify_sources_unevaluated(label.c_str(), stream)) {
                return false;
            }
        }

        // Streamed layer 1 followed by fully eager pre-quantized layer 2
        // (is_streamed(1) == true, is_streamed(2) == false): must still hit Stage 3 W8A8
        // via next_qkv_override and match 0-ULP.
        {
            auto w = load_lazy_weights(st_path);
            for (const char* suffix : {".proj.qkv.weight", ".proj.o.weight",
                                       ".proj.ffn_up_gate.weight", ".proj.ffn_down.weight"}) {
                mx::eval(w.get(std::string("layers.2") + suffix));
            }
            auto stream = split_moss_streamed_layers(w, cfg, 0, false);
            if (!stream.is_streamed(1) || stream.is_streamed(2)) {
                return fail("h3072 streamed->eager fixture setup mismatch");
            }
            DitStepCursor cur = begin_dit_step(
                w, cfg, pos_ctx.text, paired ? &neg_ctx.text : nullptr,
                pixels, latent, 1.0f, 0.0f, 3.5f, -1, ProjectionMode::bf16_fused, paired, false);
            int executed = 0;
            if (advance_dit_blocks(
                    w, cfg, pos_ctx.cos, pos_ctx.sin,
                    paired ? &neg_ctx.cos : nullptr, paired ? &neg_ctx.sin : nullptr,
                    pixels, opts, nullptr, cur, 2, executed, &stream)) {
                return fail("h3072 streamed->eager should stop before layer 2");
            }
            if (!cur.pre_norm1 || !cur.pre_norm1->w8a8) {
                return fail("h3072 Stage 3 W8A8 did not trigger across streamed layer 1 -> eager layer 2");
            }
            if (!advance_dit_blocks(
                    w, cfg, pos_ctx.cos, pos_ctx.sin,
                    paired ? &neg_ctx.cos : nullptr, paired ? &neg_ctx.sin : nullptr,
                    pixels, opts, nullptr, cur, 1, executed, &stream)) {
                return fail("h3072 streamed->eager should finish layer 2");
            }
            auto out = finish_dit_step(w, cfg, pixels, opts, nullptr, cur);
            mx::eval(out.next_latent);
            const std::string label = "convrot_h3072_streamed_to_eager_paired=" + std::to_string(paired);
            if (!assert_bitwise_equal(label.c_str(), out.next_latent, ref_out)) {
                return false;
            }
            if (!verify_sources_unevaluated(label.c_str(), stream)) {
                return false;
            }
        }
    }
    return true;
}

bool test_lifecycle_and_lora_reattach(const std::filesystem::path& dir) {
    constexpr int num_layers = 4;
    constexpr int hidden = 256;
    constexpr int head_dim = 128;
    constexpr int ffn = 256;
    constexpr int text_in = 64;
    constexpr int latent_ch = 128;

    const auto st_path = dir / "moss_lifecycle.safetensors";
    auto eager_w = make_synthetic_dit_weights(num_layers, hidden, head_dim, ffn, text_in, latent_ch);
    save_weights_safetensors(eager_w, st_path);

    auto w = load_lazy_weights(st_path);
    const auto cfg = DitConfig::from_weights(w);
    auto stream = split_moss_streamed_layers(w, cfg, 2, true);
    materialize_dit_weights_for_config(w, cfg, false, 2);
    DenoiseOptions opts{true, true, true, false, false};

    MossModel model(
        std::move(w), cfg, std::make_shared<MossDitLayerStream>(std::move(stream)),
        std::nullopt, "", opts, true, true, false);
    if (!model.has_exact_dit_weights() || model.resident_dit_layers() != 2) {
        return fail("initial streamed model state invalid");
    }

    model.release_dit_weights();
    if (model.has_exact_dit_weights() || model.dit_stream_snapshot() != nullptr) {
        return fail("release_dit_weights must clear weights and dit_stream_");
    }

    {
        ScopedEnv env("VESPERFORGE_MOSS_RESIDENT_LAYERS", "1");
        model.restore_exact_weights(load_lazy_weights(st_path));
    }
    if (!model.has_exact_dit_weights() || model.resident_dit_layers() != 1
        || !model.dit_stream_snapshot() || !model.dit_stream_snapshot()->active()) {
        return fail("restore_exact_weights with lazy weights must re-enable streaming");
    }
    if (!verify_sources_unevaluated("restore_exact_weights_lazy", *model.dit_stream_snapshot())) {
        return false;
    }

    // Begin/abort LoRA transaction preserves stream; empty LoRA commit preserves streaming
    // and keeps streamed sources unevaluated.
    model.begin_lora_transaction();
    model.abort_lora_transaction();
    if (!model.dit_stream_snapshot() || model.resident_dit_layers() != 1) {
        return fail("abort_lora_transaction must preserve dit_stream_");
    }
    {
        ScopedEnv env("VESPERFORGE_MOSS_RESIDENT_LAYERS", "1");
        model.begin_lora_transaction();
        model.commit_lora_transaction();
    }
    if (!model.dit_stream_snapshot() || !model.dit_stream_snapshot()->active()
        || model.resident_dit_layers() != 1 || !model.has_exact_dit_weights()) {
        return fail("empty commit_lora_transaction must preserve active dit_stream_");
    }
    if (!verify_sources_unevaluated("empty_lora_commit", *model.dit_stream_snapshot())) {
        return false;
    }

    // Invalid env during commit_lora_transaction must throw (propagated via fallible C boundary)
    // and leave pre-commit dit_weights_ and dit_stream_ completely unchanged.
    {
        ScopedEnv env("VESPERFORGE_MOSS_RESIDENT_LAYERS", "bad_env");
        model.begin_lora_transaction();
        bool threw = false;
        try {
            model.commit_lora_transaction();
        } catch (const std::exception&) {
            threw = true;
            model.abort_lora_transaction();
        }
        if (!threw) {
            return fail("commit_lora_transaction must throw on invalid env");
        }
    }
    if (!model.dit_stream_snapshot() || !model.dit_stream_snapshot()->active()
        || model.resident_dit_layers() != 1 || !model.has_exact_dit_weights()) {
        return fail("commit_lora_transaction error must preserve pre-commit dit_weights_ and dit_stream_");
    }

    // Mixed eager/lazy suffix: an eager block weight in [limit, num_layers) must not be rejected
    // by materialize_dit_weights_for_config.
    {
        auto w_mix = load_lazy_weights(st_path);
        const std::string eager_key = "layers.3.proj.o.weight";
        auto eager_arr = make_bf16_weight(w_mix.get(eager_key).shape(), 777, 0.03f);
        w_mix.tensors.insert_or_assign(eager_key, std::move(eager_arr));
        auto mix_stream = split_moss_streamed_layers(w_mix, cfg, 1, true);
        materialize_dit_weights_for_config(w_mix, cfg, false, 1);
        if (w_mix.get(eager_key).dtype() != mx::float32 || !mix_stream.active()) {
            return fail("mixed eager/lazy suffix materialization failed");
        }
    }

    // Non-lazy restore_exact_weights clears stream and materializes all layers.
    model.release_dit_weights();
    model.restore_exact_weights(make_synthetic_dit_weights(num_layers, hidden, head_dim, ffn, text_in, latent_ch));
    if (model.dit_stream_snapshot() != nullptr || model.resident_dit_layers() != num_layers
        || !model.has_exact_dit_weights()) {
        return fail("restore_exact_weights with eager weights must stay full resident");
    }

    std::printf("PASS lifecycle_and_lora_reattach\n");
    return true;
}

bool test_budget_and_env_parsing(const std::filesystem::path& dir) {
    constexpr size_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    if (moss_dit_resident_budget_bytes(0) != 0) {
        return fail("budget(0) must be 0");
    }
    if (moss_dit_resident_budget_bytes(1 * kGiB) != 512ULL * 1024ULL * 1024ULL) {
        return fail("budget(1 GiB) must be ws / 2");
    }
    if (moss_dit_resident_budget_bytes(4 * kGiB) != 2 * kGiB) {
        return fail("budget(4 GiB) must be ws - 2 GiB");
    }
    if (moss_dit_resident_budget_bytes(16 * kGiB) != (16 * kGiB * 70u) / 100u) {
        return fail("budget(16 GiB) must be 70%");
    }

    constexpr int num_layers = 4;
    constexpr int hidden = 256;
    constexpr int head_dim = 128;
    constexpr int ffn = 256;
    constexpr int text_in = 64;
    constexpr int latent_ch = 128;

    const auto st_path = dir / "moss_budget.safetensors";
    {
        auto synth = make_synthetic_dit_weights(num_layers, hidden, head_dim, ffn, text_in, latent_ch);
        save_weights_safetensors(synth, st_path);
    }

    auto w = load_lazy_weights(st_path);
    const auto cfg = DitConfig::from_weights(w);

    size_t non_block = 0;
    size_t one_layer_bf16 = 0;
    for (const auto& [k, v] : w.tensors) {
        if (is_block_weight_name(k)) {
            if (k.starts_with("layers.0.")) {
                one_layer_bf16 += v.nbytes();
            }
        } else {
            non_block += v.nbytes();
        }
    }
    const size_t total_bf16 = non_block + num_layers * one_layer_bf16;
    const size_t one_layer_f32 = one_layer_bf16 * 2u;

    // Budget fits all 4 BF16 layers, but under cast_fp32=true only fits 1 resident + 2-block window.
    const size_t tight_budget = non_block + 3 * one_layer_f32;
    if (tight_budget < total_bf16) {
        return fail("synthetic tight_budget setup invalid");
    }
    const int r_bf16 = moss_dit_resident_layers(w, cfg, false, 0, tight_budget);
    const int r_f32 = moss_dit_resident_layers(w, cfg, true, 0, tight_budget);
    if (r_bf16 != num_layers) {
        std::fprintf(stderr, "FAIL budget bf16: got %d want %d\n", r_bf16, num_layers);
        return false;
    }
    if (r_f32 != 1) {
        std::fprintf(stderr, "FAIL budget exact fp32 2x: got %d want 1\n", r_f32);
        return false;
    }
    // One byte tighter forces r=0 under cast_fp32=true.
    if (moss_dit_resident_layers(w, cfg, true, 0, tight_budget - 1) != 0) {
        return fail("budget exact fp32 2x off-by-one should drop to 0");
    }

    // Negative text longer than positive (B > A) for both paired and unpaired seq_rows.
    if (moss_dit_seq_rows(100, 10, 40, true) != 250) {
        return fail("moss_dit_seq_rows paired B > A mismatch");
    }
    if (moss_dit_seq_rows(100, 10, 40, false) != 140) {
        return fail("moss_dit_seq_rows unpaired B > A mismatch");
    }

    // 2-block window must take the top-2 largest streamable layers in [r, N) to cover
    // non-adjacent (i, i+2) pairs when a smaller middle layer is skipped via skip_layer.
    {
        Weights w_asym;
        auto add_lazy_pair = [&](int layer, int rows, int cols) {
            const auto p = "layers." + std::to_string(layer);
            const auto f = dir / ("asym_l" + std::to_string(layer) + ".safetensors");
            std::unordered_map<std::string, Array> m;
            m.emplace(p + ".proj.qkv.weight", make_bf16_weight({rows, cols}, 500 + layer, 0.01f));
            mx::save_safetensors(f.string(), m);
            auto [loaded, meta] = vf::load_safetensors_nocache(f, "asym");
            (void)meta;
            w_asym.tensors.emplace(p + ".proj.qkv.weight", std::move(loaded.at(p + ".proj.qkv.weight")));
        };
        // Layer 0: 64 KiB, Layer 1 (small middle): 4 KiB, Layer 2: 64 KiB.
        add_lazy_pair(0, 256, 128);
        add_lazy_pair(1, 16, 128);
        add_lazy_pair(2, 256, 128);
        DitConfig asym_cfg{};
        asym_cfg.num_layers = 3;
        const size_t l0 = w_asym.get("layers.0.proj.qkv.weight").nbytes();
        const size_t l1 = w_asym.get("layers.1.proj.qkv.weight").nbytes();
        const size_t l2 = w_asym.get("layers.2.proj.qkv.weight").nbytes();
        // Adjacent-only window for r=0 would be l0+l1 (68 KiB), whereas top-2 window is l0+l2 (128 KiB).
        // With budget = l0 + l1 + 1024 (69 KiB), r=1 gives resident=l0 (64 KiB) + window=l1+l2 (68 KiB) = 132 KiB > 69 KiB,
        // and r=0 gives resident=0 + window=l0+l2 (128 KiB) > 69 KiB -> returns 0;
        // whereas with budget = l0 + l2 - 1 (127 KiB), r=1 must NOT falsely pass if resident+window > budget.
        // Test exact boundary: r=1 has resident=l0 (64 KiB), window=l1+l2 (68 KiB), total=132 KiB;
        // for r=0: resident=0, top-2 window=l0+l2 (128 KiB).
        // Pick budget = l0 + l2 (128 KiB): r=1 needs 132 KiB (fails), r=0 needs 128 KiB (passes -> 0).
        // Now test 4 layers: L0=64K, L1=64K, L2=4K, L3=64K.
        // At r=1: resident=L0(64K). Adjacent window in [1..3] would be max(L1+L2, L2+L3)=68K (total 132K),
        // while true top-2 window in [1..3] is L1+L3=128K (total 192K)!
        // At budget = 160K: adjacent-only would wrongly return r=1, top-2 must return r=0!
        Weights w_skip;
        auto add_skip_layer = [&](int layer, int rows, int cols) {
            const auto p = "layers." + std::to_string(layer);
            const auto f = dir / ("skip_l" + std::to_string(layer) + ".safetensors");
            std::unordered_map<std::string, Array> m;
            m.emplace(p + ".proj.qkv.weight", make_bf16_weight({rows, cols}, 600 + layer, 0.01f));
            mx::save_safetensors(f.string(), m);
            auto [loaded, meta] = vf::load_safetensors_nocache(f, "skip");
            (void)meta;
            w_skip.tensors.emplace(p + ".proj.qkv.weight", std::move(loaded.at(p + ".proj.qkv.weight")));
        };
        add_skip_layer(0, 256, 128);
        add_skip_layer(1, 256, 128);
        add_skip_layer(2, 16, 128);
        add_skip_layer(3, 256, 128);
        DitConfig skip_cfg{};
        skip_cfg.num_layers = 4;
        const size_t budget_between_adj_and_top2 = l0 + l1 + l2 + 16384; // 64+4+64+16 = 148 KiB
        const int r_skip = moss_dit_resident_layers(w_skip, skip_cfg, false, 0, budget_between_adj_and_top2);
        if (r_skip != 0) {
            std::fprintf(stderr, "FAIL top-2 skip_layer window: got r=%d want 0\n", r_skip);
            return false;
        }
    }

    // Valid env overrides.
    for (const char* valid : {"0", "2", "4"}) {
        ScopedEnv env("VESPERFORGE_MOSS_RESIDENT_LAYERS", valid);
        const int got = resolve_moss_resident_layers(w, cfg, false, 0);
        if (got != std::atoi(valid)) {
            return fail("resolve_moss_resident_layers valid override mismatch");
        }
    }

    // Invalid env overrides (including empty string) must throw with VESPERFORGE_MOSS_RESIDENT_LAYERS in message.
    for (const char* bad : {"", "-1", "+1", "2x", " 2", "2 ", "1234567", "5", "abc"}) {
        ScopedEnv env("VESPERFORGE_MOSS_RESIDENT_LAYERS", bad);
        bool threw_expected = false;
        try {
            (void)resolve_moss_resident_layers(w, cfg, false, 0);
        } catch (const std::exception& e) {
            threw_expected = std::string_view(e.what()).find("VESPERFORGE_MOSS_RESIDENT_LAYERS")
                != std::string_view::npos;
        }
        if (!threw_expected) {
            std::fprintf(stderr, "FAIL env negative case '%s' did not throw expected error\n", bad);
            return false;
        }
    }

    std::printf("PASS budget_and_env_parsing\n");
    return true;
}

bool test_lazy_fd_and_weight_queries(const std::filesystem::path& dir) {
    constexpr int num_layers = 4;
    constexpr int hidden = 256;
    constexpr int head_dim = 128;
    constexpr int ffn = 256;
    constexpr int text_in = 64;
    constexpr int latent_ch = 128;
    constexpr int h_lat = 2;
    constexpr int w_lat = 2;

    const auto st_path = dir / "moss_lazy_fd.safetensors";
    {
        auto synth = make_synthetic_dit_weights(num_layers, hidden, head_dim, ffn, text_in, latent_ch);
        save_weights_safetensors(synth, st_path);
    }

    const auto bad_u8_path = dir / "moss_bad_u8.safetensors";
    {
        std::unordered_map<std::string, Array> bad_map;
        const uint8_t raw[4] = {1, 2, 3, 4};
        bad_map.emplace("layers.0.proj.qkv.weight", Array(raw, {2, 2}, mx::uint8));
        mx::save_safetensors(bad_u8_path.string(), bad_map);
    }

    const auto open_ro = [](const std::filesystem::path& p) {
        int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            throw std::runtime_error("open failed for " + p.string());
        }
        return fd;
    };

    DenoiseOptions opts_exact{true, true, true, false, false};

    // Full-resident model via load_lazy_dit_fd + finalize_dit_weights(precast_f32=true).
    MossModel full_model(std::nullopt, "", opts_exact, true);
    {
        ScopedEnv env("VESPERFORGE_MOSS_RESIDENT_LAYERS", "4");
        const int fd = open_ro(st_path);
        full_model.load_lazy_dit_fd(fd, st_path.string());
        ::close(fd);
        full_model.compute_config();
        full_model.finalize_dit_weights(false);
    }
    if (full_model.resident_dit_layers() != num_layers) {
        return fail("full lazy fd model expected resident_dit_layers == num_layers");
    }

    // Streamed r=0 model via load_lazy_dit_fd + finalize_dit_weights(precast_f32=true).
    MossModel stream_model(std::nullopt, "", opts_exact, true);
    {
        ScopedEnv env("VESPERFORGE_MOSS_RESIDENT_LAYERS", "0");
        const int fd = open_ro(st_path);
        stream_model.load_lazy_dit_fd(fd, st_path.string());
        ::close(fd);
        stream_model.compute_config();
        stream_model.finalize_dit_weights(false);
    }
    if (stream_model.resident_dit_layers() != 0 || !stream_model.dit_stream_snapshot()
        || !stream_model.dit_stream_snapshot()->active()) {
        return fail("streamed lazy fd model expected resident_dit_layers == 0 and active stream");
    }

    // query_dit_weight_dtype returns float32 for streamed cast_fp32 weights with 0 disk I/O.
    const std::string probe_key = "layers.2.proj.o.weight";
    if (stream_model.dit_weights().has(probe_key)) {
        return fail("streamed weight must not reside in dit_weights_");
    }
    if (stream_model.query_dit_weight_dtype(probe_key) != mx::float32) {
        return fail("query_dit_weight_dtype must report float32 for cast_fp32 streamed weight");
    }
    if (!verify_sources_unevaluated("query_dit_weight_dtype_cast_fp32", *stream_model.dit_stream_snapshot())) {
        return false;
    }

    // read_dit_weight_f32 reads exact values without inserting into dit_weights_ or evaluating source.
    const auto ref_w = full_model.read_dit_weight_f32(probe_key);
    const auto got_w = stream_model.read_dit_weight_f32(probe_key);
    if (!assert_bitwise_equal("read_dit_weight_f32_streamed", got_w, ref_w)) {
        return false;
    }
    if (stream_model.dit_weights().has(probe_key)) {
        return fail("read_dit_weight_f32 must not insert streamed weight into dit_weights_");
    }
    if (!verify_sources_unevaluated("read_dit_weight_f32_streamed", *stream_model.dit_stream_snapshot())) {
        return false;
    }

    // Error cases must throw without clobbering existing dit_weights_.
    const size_t prev_tensor_count = stream_model.dit_weights().tensors.size();
    {
        bool threw = false;
        try {
            stream_model.load_lazy_dit_fd(-1, "bad_fd");
        } catch (const std::exception&) {
            threw = true;
        }
        if (!threw || stream_model.dit_weights().tensors.size() != prev_tensor_count) {
            return fail("load_lazy_dit_fd(-1) must throw without clobbering dit_weights_");
        }
    }
    {
        bool threw = false;
        const int bad_fd = open_ro(bad_u8_path);
        try {
            stream_model.load_lazy_dit_fd(bad_fd, bad_u8_path.string());
        } catch (const std::exception&) {
            threw = true;
        }
        ::close(bad_fd);
        if (!threw || stream_model.dit_weights().tensors.size() != prev_tensor_count) {
            return fail("load_lazy_dit_fd(illegal U8) must throw without clobbering dit_weights_");
        }
    }
    if (vf::image_proj::w8a8_nax_available(mx::Device::gpu)) {
        DenoiseOptions opts_convrot{true, true, true, false, true};
        MossModel convrot_model(std::nullopt, "", opts_convrot, false);
        if (convrot_model.enable_streaming_online_convrot()) {
            bool threw = false;
            const int fd = open_ro(st_path);
            try {
                convrot_model.load_lazy_dit_fd(fd, st_path.string());
            } catch (const std::exception&) {
                threw = true;
            }
            ::close(fd);
            if (!threw) {
                return fail("load_lazy_dit_fd must throw when streaming_online_convrot is true");
            }
        }
    }

    // 2-step denoise: r=0 lazy-fd vs full-resident must be 0-bit identical.
    const auto pos_enc = mx::random::normal({4, text_in}, mx::float32, mx::random::key(71));
    const auto neg_enc = mx::random::normal({4, text_in}, mx::float32, mx::random::key(72));
    const auto noise = mx::random::normal({1, latent_ch, h_lat, w_lat}, mx::float32, mx::random::key(73));
    mx::eval(pos_enc, neg_enc, noise);
    const std::vector<float> sigmas{1.0f, 0.5f, 0.0f};

    MossRun full_run(
        full_model, pos_enc, &neg_enc, noise, sigmas, h_lat, w_lat,
        3.5f, true, false, false, false, Sampler::euler, true);
    MossRun stream_run(
        stream_model, pos_enc, &neg_enc, noise, sigmas, h_lat, w_lat,
        3.5f, true, false, false, false, Sampler::euler, true);
    full_run.pause_before_decode();
    stream_run.pause_before_decode();
    while (!full_run.awaits_decode()) {
        full_run.advance(2);
    }
    while (!stream_run.awaits_decode()) {
        stream_run.advance(1);
    }
    if (!assert_bitwise_equal("lazy_fd_2step_r0_vs_full", stream_run.latent(), full_run.latent())) {
        return false;
    }

    // finalize_dit_weights strong exception rollback: with pre-quantized I8 + FP16 row scales,
    // an invalid VESPERFORGE_MOSS_RESIDENT_LAYERS must throw without mutating the original FP16
    // weight_scale dtype to FP32 or emptying dit_weights_, and a retry with valid env must succeed.
    {
        const auto i8_fp16_path = dir / "moss_i8_fp16_rollback.safetensors";
        {
            auto synth = make_synthetic_dit_weights(num_layers, hidden, head_dim, ffn, text_in, latent_ch);
            const std::string cq_json = R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})";
            const Array cq_u8(
                reinterpret_cast<const uint8_t*>(cq_json.data()),
                {static_cast<int>(cq_json.size())},
                mx::uint8);
            for (int l = 0; l < num_layers; ++l) {
                for (const char* suf : {".proj.qkv", ".proj.o", ".proj.ffn_up_gate", ".proj.ffn_down"}) {
                    const std::string pfx = "layers." + std::to_string(l) + suf;
                    const auto w_shape = synth.get(pfx + ".weight").shape();
                    Array wi8 = mx::zeros(w_shape, mx::int8);
                    Array ws_f16 = mx::ones({w_shape[0]}, mx::float16);
                    mx::eval(wi8, ws_f16);
                    synth.tensors.insert_or_assign(pfx + ".weight", std::move(wi8));
                    synth.tensors.insert_or_assign(pfx + ".weight_scale", std::move(ws_f16));
                    synth.tensors.insert_or_assign(pfx + ".comfy_quant", cq_u8);
                }
            }
            save_weights_safetensors(synth, i8_fp16_path);
        }

        const std::string scale_key = "layers.0.proj.o.weight_scale";
        MossModel rollback_model(std::nullopt, "", opts_exact, false);
        const int fd = open_ro(i8_fp16_path);
        rollback_model.load_lazy_dit_fd(fd, i8_fp16_path.string());
        ::close(fd);
        rollback_model.compute_config();
        const size_t before_count = rollback_model.dit_weights().tensors.size();
        if (rollback_model.dit_weights().get(scale_key).dtype() != mx::float16) {
            return fail("expected FP16 weight_scale before finalize_dit_weights");
        }
        bool threw = false;
        {
            ScopedEnv bad_env("VESPERFORGE_MOSS_RESIDENT_LAYERS", "not_a_number");
            try {
                rollback_model.finalize_dit_weights(false);
            } catch (const std::exception&) {
                threw = true;
            }
        }
        if (!threw || rollback_model.dit_weights().tensors.size() != before_count) {
            return fail("finalize_dit_weights must preserve dit_weights_ on env parse error");
        }
        if (rollback_model.dit_weights().get(scale_key).dtype() != mx::float16) {
            return fail("finalize_dit_weights rollback must preserve original FP16 weight_scale dtype");
        }
        {
            ScopedEnv good_env("VESPERFORGE_MOSS_RESIDENT_LAYERS", "0");
            rollback_model.finalize_dit_weights(false);
        }
        if (rollback_model.resident_dit_layers() != 0
            || !rollback_model.dit_stream_snapshot()
            || !rollback_model.dit_stream_snapshot()->active()) {
            return fail("finalize_dit_weights recovery after failed env parse must enable streaming");
        }
        if (rollback_model.dit_weights().get(scale_key).dtype() != mx::float32) {
            return fail("expected normalized FP32 weight_scale after successful finalize_dit_weights");
        }
        std::printf("PASS finalize_strong_rollback_preserves_fp16_scale\n");
    }

    // release_dit_weights + restore_exact_lazy_fd re-enables streaming with r=0.
    stream_model.release_dit_weights();
    {
        ScopedEnv env("VESPERFORGE_MOSS_RESIDENT_LAYERS", "0");
        const int fd = open_ro(st_path);
        stream_model.restore_exact_lazy_fd(fd, st_path.string());
        ::close(fd);
    }
    if (stream_model.resident_dit_layers() != 0 || !stream_model.has_exact_dit_weights()) {
        return fail("restore_exact_lazy_fd must restore streamed exact weights");
    }
    if (!verify_sources_unevaluated("restore_exact_lazy_fd", *stream_model.dit_stream_snapshot())) {
        return false;
    }

    std::printf("PASS lazy_fd_and_weight_queries\n");
    return true;
}

bool test_finalize_peak_memory_and_zero_ulp(const std::filesystem::path& dir) {
    constexpr int num_layers = 12;
    constexpr int hidden = 512;
    constexpr int head_dim = 64;
    constexpr int ffn = 1536;
    constexpr int text_in = 128;
    constexpr int latent_ch = 32;

    const auto st_path = dir / "moss_finalize_peak.safetensors";
    size_t bf16_block_bytes = 0;
    {
        auto synth = make_synthetic_dit_weights(num_layers, hidden, head_dim, ffn, text_in, latent_ch);
        for (const auto& [name, arr] : synth.tensors) {
            if (name.starts_with("layers.") && name.ends_with(".weight")
                && name.find(".proj.") != std::string::npos) {
                bf16_block_bytes += arr.nbytes();
            }
        }
        save_weights_safetensors(synth, st_path);
    }
    mx::synchronize();
    mx::clear_cache();

    const size_t fp32_block_bytes = bf16_block_bytes * 2;
    const size_t int8_block_bytes = bf16_block_bytes / 2;
    const auto open_ro = [](const std::filesystem::path& p) {
        int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            throw std::runtime_error("open failed for " + p.string());
        }
        return fd;
    };

    // 1. Exact FP32 finalize_dit_weights peak memory and 0-ULP parity.
    {
        ScopedEnv env_res("VESPERFORGE_MOSS_RESIDENT_LAYERS", "12");
        DenoiseOptions opts_exact;
        opts_exact.bf16_fused = false;

        mx::synchronize();
        mx::clear_cache();
        mx::reset_peak_memory();
        const size_t base_active = mx::get_active_memory();

        MossModel model(std::nullopt, "", opts_exact, true);
        const int fd = open_ro(st_path);
        model.load_lazy_dit_fd(fd, st_path.string());
        ::close(fd);
        model.finalize_dit_weights(false);

        const size_t peak_delta = mx::get_peak_memory() > base_active
            ? mx::get_peak_memory() - base_active
            : 0;
        const size_t cache_after = mx::get_cache_memory();
        std::printf(
            "METRIC finalize_exact_fp32 bf16_mib=%.2f fp32_mib=%.2f peak_delta_mib=%.2f cache_mib=%.2f\n",
            static_cast<double>(bf16_block_bytes) / (1024.0 * 1024.0),
            static_cast<double>(fp32_block_bytes) / (1024.0 * 1024.0),
            static_cast<double>(peak_delta) / (1024.0 * 1024.0),
            static_cast<double>(cache_after) / (1024.0 * 1024.0));
        if (cache_after != 0) {
            return fail("finalize_exact_fp32 must leave MLX cache memory at 0");
        }
        if (peak_delta >= fp32_block_bytes + bf16_block_bytes / 2) {
            return fail("finalize_exact_fp32 peak must stay below FP32 + half BF16");
        }

        // Verify 0-ULP parity against reference BF16 -> FP32 cast on sampled layers.
        auto ref = make_synthetic_dit_weights(num_layers, hidden, head_dim, ffn, text_in, latent_ch);
        for (int l : {0, 5, num_layers - 1}) {
            for (const char* suf : {".proj.qkv.weight", ".proj.o.weight", ".proj.ffn_up_gate.weight", ".proj.ffn_down.weight"}) {
                const std::string key = "layers." + std::to_string(l) + suf;
                const Array expected = mx::astype(ref.get(key), mx::float32);
                const Array actual = model.dit_weights().get(key);
                if (!assert_bitwise_equal(("finalize_exact_fp32." + key).c_str(), actual, expected)) {
                    return false;
                }
            }
        }
    }

    // 2. Non-streaming online_convrot finalize_dit_weights peak memory and 0-ULP parity.
    if (vf::image_proj::w8a8_nax_available(mx::Device::gpu)) {
        ScopedEnv env_w8a8("VESPERFORGE_MOSS_W8A8", "1");
        DenoiseOptions opts_auto;
        opts_auto.bf16_fused = true;

        mx::synchronize();
        mx::clear_cache();
        mx::reset_peak_memory();
        const size_t base_active = mx::get_active_memory();

        MossModel model(std::nullopt, "", opts_auto, false);
        const int fd = open_ro(st_path);
        model.load_lazy_dit_fd(fd, st_path.string());
        ::close(fd);
        model.finalize_dit_weights(false);

        const size_t peak_delta = mx::get_peak_memory() > base_active
            ? mx::get_peak_memory() - base_active
            : 0;
        const size_t cache_after = mx::get_cache_memory();
        std::printf(
            "METRIC finalize_online_convrot bf16_mib=%.2f int8_mib=%.2f peak_delta_mib=%.2f cache_mib=%.2f\n",
            static_cast<double>(bf16_block_bytes) / (1024.0 * 1024.0),
            static_cast<double>(int8_block_bytes) / (1024.0 * 1024.0),
            static_cast<double>(peak_delta) / (1024.0 * 1024.0),
            static_cast<double>(cache_after) / (1024.0 * 1024.0));
        if (cache_after != 0) {
            return fail("finalize_online_convrot must leave MLX cache memory at 0");
        }
        if (peak_delta >= int8_block_bytes + (bf16_block_bytes * 3) / 4) {
            return fail("finalize_online_convrot peak must stay below INT8 + 3/4 BF16");
        }

        auto ref = make_synthetic_dit_weights(num_layers, hidden, head_dim, ffn, text_in, latent_ch);
        for (int l : {0, 5, num_layers - 1}) {
            for (const char* suf : {".proj.qkv", ".proj.o", ".proj.ffn_up_gate", ".proj.ffn_down"}) {
                const std::string pfx = "layers." + std::to_string(l) + suf;
                auto q = vf::image_proj::rotate_quantize_h256(ref.get(pfx + ".weight"));
                const Array expected_scale = mx::contiguous(mx::reshape(q.x_scale, {ref.get(pfx + ".weight").shape(0)}));
                if (!assert_bitwise_equal(("finalize_convrot_w." + pfx).c_str(), model.dit_weights().get(pfx + ".weight"), q.x_q)) {
                    return false;
                }
                if (!assert_bitwise_equal(("finalize_convrot_s." + pfx).c_str(), model.dit_weights().get(pfx + ".weight_scale"), expected_scale)) {
                    return false;
                }
            }
        }
    }

    // 3. commit_exact_restore peak memory and atomic rollback.
    {
        ScopedEnv env_res("VESPERFORGE_MOSS_RESIDENT_LAYERS", "12");
        DenoiseOptions opts_exact;
        opts_exact.bf16_fused = false;

        MossModel model(std::nullopt, "", opts_exact, true);
        {
            const int fd = open_ro(st_path);
            model.load_lazy_dit_fd(fd, st_path.string());
            ::close(fd);
            model.finalize_dit_weights(false);
        }
        model.release_dit_weights();

        mx::synchronize();
        mx::clear_cache();
        mx::reset_peak_memory();
        const size_t base_active = mx::get_active_memory();

        {
            const int fd = open_ro(st_path);
            model.begin_exact_restore_lazy_fd(fd, st_path.string());
            ::close(fd);
            model.commit_exact_restore();
        }

        const size_t peak_delta = mx::get_peak_memory() > base_active
            ? mx::get_peak_memory() - base_active
            : 0;
        const size_t cache_after = mx::get_cache_memory();
        std::printf(
            "METRIC commit_exact_restore bf16_mib=%.2f fp32_mib=%.2f peak_delta_mib=%.2f cache_mib=%.2f\n",
            static_cast<double>(bf16_block_bytes) / (1024.0 * 1024.0),
            static_cast<double>(fp32_block_bytes) / (1024.0 * 1024.0),
            static_cast<double>(peak_delta) / (1024.0 * 1024.0),
            static_cast<double>(cache_after) / (1024.0 * 1024.0));
        if (cache_after != 0) {
            return fail("commit_exact_restore must leave MLX cache memory at 0");
        }
        if (peak_delta >= fp32_block_bytes + bf16_block_bytes / 2) {
            return fail("commit_exact_restore peak must stay below FP32 + half BF16");
        }

        // Atomic rollback check: failed commit_exact_restore leaves published dit_weights_ intact.
        const size_t published_count = model.dit_weights().tensors.size();
        const Array before_w = model.dit_weights().get("layers.0.proj.o.weight");
        bool threw = false;
        {
            const int fd = open_ro(st_path);
            model.begin_exact_restore_lazy_fd(fd, st_path.string());
            ::close(fd);
            ScopedEnv bad_env("VESPERFORGE_MOSS_RESIDENT_LAYERS", "not_a_number");
            try {
                model.commit_exact_restore();
            } catch (const std::exception&) {
                threw = true;
            }
            model.abort_exact_restore();
        }
        if (!threw || model.dit_weights().tensors.size() != published_count) {
            return fail("commit_exact_restore rollback must keep published dit_weights_ intact");
        }
        if (!assert_bitwise_equal("commit_exact_restore_rollback", model.dit_weights().get("layers.0.proj.o.weight"), before_w)) {
            return false;
        }
    }

    // 4. exact -> auto MossRun requant peak memory and failure self-healing.
    if (vf::image_proj::w8a8_nax_available(mx::Device::gpu)) {
        ScopedEnv env_w8a8("VESPERFORGE_MOSS_W8A8", "1");
        DenoiseOptions opts_auto;
        opts_auto.bf16_fused = true;

        const auto pos_enc = mx::random::normal({4, text_in}, mx::float32, mx::random::key(91));
        const auto noise = mx::random::normal({1, latent_ch, 2, 2}, mx::float32, mx::random::key(92));
        mx::eval(pos_enc, noise);
        const std::vector<float> sigmas{1.0f, 0.0f};

        MossModel model(std::nullopt, "", opts_auto, false);
        {
            const int fd = open_ro(st_path);
            model.load_lazy_dit_fd(fd, st_path.string());
            ::close(fd);
            model.finalize_dit_weights(false);
        }
        model.release_dit_weights();

        mx::synchronize();
        mx::clear_cache();
        const size_t base_empty = mx::get_active_memory();

        {
            const int fd = open_ro(st_path);
            model.begin_exact_restore_lazy_fd(fd, st_path.string());
            ::close(fd);
            model.commit_exact_restore();
        }
        if (model.online_convrot_active() || !model.has_exact_dit_weights()) {
            return fail("exact restore on auto model must leave exact weights active");
        }

        mx::synchronize();
        mx::clear_cache();
        mx::reset_peak_memory();
        size_t peak_delta = 0;
        size_t cache_after = 0;
        {
            MossRun auto_run(
                model, pos_enc, nullptr, noise, sigmas, 2, 2,
                1.0f, false, false, false, false, Sampler::euler, false);
            (void)auto_run;
            peak_delta = mx::get_peak_memory() > base_empty
                ? mx::get_peak_memory() - base_empty
                : 0;
            cache_after = mx::get_cache_memory();
        }

        std::printf(
            "METRIC exact_to_auto_requant bf16_mib=%.2f int8_mib=%.2f peak_delta_mib=%.2f cache_mib=%.2f\n",
            static_cast<double>(bf16_block_bytes) / (1024.0 * 1024.0),
            static_cast<double>(int8_block_bytes) / (1024.0 * 1024.0),
            static_cast<double>(peak_delta) / (1024.0 * 1024.0),
            static_cast<double>(cache_after) / (1024.0 * 1024.0));
        if (!model.online_convrot_active()) {
            return fail("exact -> auto MossRun must activate online convrot");
        }
        if (cache_after != 0) {
            return fail("exact -> auto MossRun requant must leave MLX cache memory at 0");
        }
        if (peak_delta >= int8_block_bytes + (bf16_block_bytes * 3) / 4) {
            return fail("exact -> auto MossRun requant peak must stay below INT8 + 3/4 BF16");
        }

        // Quantization failure mid-way must flush cache, leave empty recoverable state,
        // and self-heal cleanly on a subsequent exact restore from pristine weights.
        const auto nan_path = dir / "moss_nan_convrot.safetensors";
        {
            auto corrupt = make_synthetic_dit_weights(num_layers, hidden, head_dim, ffn, text_in, latent_ch);
            const auto shape = corrupt.get("layers.4.proj.o.weight").shape();
            Array nan_w = mx::full(shape, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
            mx::eval(nan_w);
            corrupt.tensors.insert_or_assign("layers.4.proj.o.weight", std::move(nan_w));
            save_weights_safetensors(corrupt, nan_path);
        }
        model.release_dit_weights();
        {
            const int fd = open_ro(nan_path);
            model.begin_exact_restore_lazy_fd(fd, nan_path.string());
            ::close(fd);
            model.commit_exact_restore();
        }
        bool threw = false;
        try {
            model.ensure_online_convrot_weights(false);
        } catch (const std::exception&) {
            threw = true;
        }
        if (!threw) {
            return fail("NaN weight must throw during online convrot requant");
        }
        if (mx::get_cache_memory() != 0) {
            return fail("failed online convrot requant must flush MLX cache to 0");
        }
        if (model.online_convrot_active() || !model.dit_weights().tensors.empty()) {
            return fail("failed online convrot requant must leave clean empty dit_weights_");
        }
        {
            const int fd = open_ro(st_path);
            model.begin_exact_restore_lazy_fd(fd, st_path.string());
            ::close(fd);
            model.commit_exact_restore();
        }
        {
            MossRun recovered_run(
                model, pos_enc, nullptr, noise, sigmas, 2, 2,
                1.0f, false, false, false, false, Sampler::euler, false);
            (void)recovered_run;
            if (!model.online_convrot_active() || mx::get_cache_memory() != 0) {
                return fail("exact restore after failed requant must self-heal to active online convrot");
            }
        }
        std::printf("PASS exact_to_auto_requant_and_failure_recovery\n");
    }

    std::printf("PASS finalize_peak_memory_and_zero_ulp\n");
    return true;
}

} // namespace

int main() {
    ScopedDevice gpu(mx::Device::gpu);
    ScopedTempDir dir;
    if (!test_budget_and_env_parsing(dir.path)) return 1;
    if (!test_bf16_stream_parity(dir.path)) return 1;
    if (!test_exact_fp32_stream_parity(dir.path)) return 1;
    if (!test_prequant_convrot_stream_parity(dir.path)) return 1;
    if (!test_stage3_w8a8_h3072_parity(dir.path)) return 1;
    if (!test_lifecycle_and_lora_reattach(dir.path)) return 1;
    if (!test_lazy_fd_and_weight_queries(dir.path)) return 1;
    if (!test_finalize_peak_memory_and_zero_ulp(dir.path)) return 1;
    std::printf("ALL native_moss_dit_stream TESTS PASSED\n");
    return 0;
}
