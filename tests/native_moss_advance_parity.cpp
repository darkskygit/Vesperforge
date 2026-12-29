// Build on Apple silicon with MLX 0.32.5:
//   c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/native_moss_advance_parity.cpp native/moss_dit.cpp native/moss_vae.cpp \
//     native/moss_text.cpp native/image_projection.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework Metal -framework Foundation -framework Accelerate -framework CoreFoundation \
//     -framework CoreGraphics -framework ImageIO \
//     -o target/native_moss_advance_parity

#include "moss.cpp"
#include "moss_text_fixture.hpp"
#include "weights_fixture.hpp"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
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

    explicit ScopedDevice(mx::Device target) : prev(mx::default_device()) {
        mx::set_default_device(target);
    }

    ~ScopedDevice() {
        mx::set_default_device(prev);
    }
};

bool assert_all_finite(const char* label, const Array& arr) {
    const auto f = mx::contiguous(mx::astype(arr, mx::float32));
    mx::eval(f);
    const float* p = f.data<float>();
    for (size_t i = 0; i < f.size(); ++i) {
        if (!std::isfinite(p[i])) {
            std::fprintf(stderr, "%s non-finite value at idx=%zu: %f\n", label, i, p[i]);
            return false;
        }
    }
    return true;
}

uint16_t f32_to_bf16_bits(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

Array make_bf16_weight(const mx::Shape& shape, uint64_t seed, float scale) {
    const auto f32 = mx::random::normal(shape, mx::float32, mx::random::key(seed)) * scale;
    const auto bf16 = mx::astype(f32, mx::bfloat16);
    mx::eval(bf16);
    return bf16;
}

Weights make_synthetic_dit_weights(
    int num_layers,
    int hidden,
    int head_dim,
    int ffn,
    int text_in,
    int latent_ch,
    bool precast_f32,
    bool include_text_blocks = true) {
    Weights w;
    uint64_t seed = 100;
    auto add = [&](const std::string& name, const mx::Shape& shape, float scale, bool is_block) {
        ++seed;
        auto arr = make_bf16_weight(shape, seed, scale);
        if (is_block && precast_f32) {
            arr = mx::astype(arr, mx::float32);
            mx::eval(arr);
        }
        w.tensors.emplace(name, std::move(arr));
    };

    for (int l = 0; l < num_layers; ++l) {
        const auto p = "layers." + std::to_string(l);
        add(p + ".proj.qkv.weight", {3 * hidden, hidden}, 0.03f, true);
        add(p + ".proj.o.weight", {hidden, hidden}, 0.03f, true);
        add(p + ".proj.ffn_up_gate.weight", {2 * ffn, hidden}, 0.03f, true);
        add(p + ".proj.ffn_down.weight", {hidden, ffn}, 0.03f, true);
        add(p + ".norm1.weight", {hidden}, 1.0f, false);
        add(p + ".norm2.weight", {hidden}, 1.0f, false);
        add(p + ".q_norm.weight", {head_dim}, 1.0f, false);
        add(p + ".k_norm.weight", {head_dim}, 1.0f, false);
    }

    add("text_embedder.proj.weight", {hidden, text_in}, 0.03f, false);
    add("text_embedder.proj.bias", {hidden}, 0.01f, false);
    if (include_text_blocks) {
        for (int b = 0; b < 2; ++b) {
            const auto p = "text_embedder.blocks." + std::to_string(b);
            add(p + ".qkv.weight", {3 * hidden, hidden}, 0.03f, false);
            add(p + ".qkv.bias", {3 * hidden}, 0.01f, false);
            add(p + ".proj.weight", {hidden, hidden}, 0.03f, false);
            add(p + ".proj.bias", {hidden}, 0.01f, false);
            add(p + ".ffn_up.weight", {ffn, hidden}, 0.03f, false);
            add(p + ".ffn_up.bias", {ffn}, 0.01f, false);
            add(p + ".ffn_gate.weight", {ffn, hidden}, 0.03f, false);
            add(p + ".ffn_gate.bias", {ffn}, 0.01f, false);
            add(p + ".ffn_down.weight", {hidden, ffn}, 0.03f, false);
            add(p + ".ffn_down.bias", {hidden}, 0.01f, false);
            add(p + ".norm1.weight", {hidden}, 1.0f, false);
            add(p + ".norm2.weight", {hidden}, 1.0f, false);
            add(p + ".q_norm.weight", {head_dim}, 1.0f, false);
            add(p + ".k_norm.weight", {head_dim}, 1.0f, false);
        }
    }
    add("time_embedding.0.weight", {hidden, 256}, 0.03f, false);
    add("time_embedding.0.bias", {hidden}, 0.01f, false);
    add("time_embedding.2.weight", {hidden, hidden}, 0.03f, false);
    add("time_embedding.2.bias", {hidden}, 0.01f, false);
    add("shared_block_modulation.weight", {6 * hidden, hidden}, 0.02f, false);
    add("shared_block_modulation.bias", {6 * hidden}, 0.01f, false);
    add("video_embedder.weight", {hidden, latent_ch}, 0.03f, false);
    add("video_embedder.bias", {hidden}, 0.01f, false);
    add("video_head_modulation.weight", {2 * hidden, hidden}, 0.02f, false);
    add("video_head_modulation.bias", {2 * hidden}, 0.01f, false);
    add("final_norm_video.weight", {hidden}, 1.0f, false);
    add("final_linear_video.weight", {latent_ch, hidden}, 0.03f, false);
    return w;
}

Weights make_synthetic_vae_weights() {
    Weights w;
    uint64_t seed = 9000;
    auto add_f32 = [&](const std::string& name, const mx::Shape& shape, float scale, bool ones = false) {
        ++seed;
        auto arr = ones
            ? mx::ones(shape, mx::float32)
            : (scale == 0.0f ? mx::zeros(shape, mx::float32)
                             : mx::random::normal(shape, mx::float32, mx::random::key(seed)) * scale);
        mx::eval(arr);
        w.tensors.emplace(name, std::move(arr));
    };
    add_f32("bn.running_mean", {128}, 0.0f);
    add_f32("bn.running_var", {128}, 1.0f, true);
    add_f32("decoder.post_quant_conv.weight", {32, 32, 1, 1}, 0.05f);
    add_f32("decoder.post_quant_conv.bias", {32}, 0.0f);
    add_f32("decoder.conv_in.weight", {32, 32, 3, 3}, 0.05f);
    add_f32("decoder.conv_in.bias", {32}, 0.0f);

    auto add_res = [&](const std::string& prefix) {
        add_f32(prefix + ".norm1.weight", {32}, 1.0f, true);
        add_f32(prefix + ".norm1.bias", {32}, 0.0f);
        add_f32(prefix + ".conv1.weight", {32, 32, 3, 3}, 0.04f);
        add_f32(prefix + ".conv1.bias", {32}, 0.0f);
        add_f32(prefix + ".norm2.weight", {32}, 1.0f, true);
        add_f32(prefix + ".norm2.bias", {32}, 0.0f);
        add_f32(prefix + ".conv2.weight", {32, 32, 3, 3}, 0.04f);
        add_f32(prefix + ".conv2.bias", {32}, 0.0f);
    };
    add_res("decoder.mid.block_1");
    add_f32("decoder.mid.attn_1.norm.weight", {32}, 1.0f, true);
    add_f32("decoder.mid.attn_1.norm.bias", {32}, 0.0f);
    for (const char* p : {"q", "k", "v", "proj_out"}) {
        add_f32(std::string("decoder.mid.attn_1.") + p + ".weight", {32, 32, 1, 1}, 0.05f);
        add_f32(std::string("decoder.mid.attn_1.") + p + ".bias", {32}, 0.0f);
    }
    add_res("decoder.mid.block_2");
    for (int level = 0; level <= 3; ++level) {
        for (int b = 0; b < 3; ++b) {
            add_res("decoder.up." + std::to_string(level) + ".block." + std::to_string(b));
        }
        if (level != 0) {
            add_f32("decoder.up." + std::to_string(level) + ".upsample.conv.weight", {32, 32, 3, 3}, 0.04f);
            add_f32("decoder.up." + std::to_string(level) + ".upsample.conv.bias", {32}, 0.0f);
        }
    }
    add_f32("decoder.norm_out.weight", {32}, 1.0f, true);
    add_f32("decoder.norm_out.bias", {32}, 0.0f);
    add_f32("decoder.conv_out.weight", {3, 32, 3, 3}, 0.05f);
    add_f32("decoder.conv_out.bias", {3}, 0.0f);
    return w;
}

bool assert_bitwise_equal(const char* label, const Array& actual, const Array& expected) {
    if (actual.shape() != expected.shape() || actual.dtype() != expected.dtype()) {
        std::fprintf(stderr, "%s shape/dtype mismatch\n", label);
        return false;
    }
    const auto a = mx::contiguous(mx::astype(actual, mx::float32));
    const auto e = mx::contiguous(mx::astype(expected, mx::float32));
    mx::eval(a, e);
    const uint32_t* ap = reinterpret_cast<const uint32_t*>(a.data<float>());
    const uint32_t* ep = reinterpret_cast<const uint32_t*>(e.data<float>());
    const size_t n = a.size();
    size_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        if (ap[i] != ep[i]) {
            if (diffs == 0) {
                std::fprintf(stderr, "%s first bit diff at idx=%zu: got=0x%08x want=0x%08x\n",
                             label, i, ap[i], ep[i]);
            }
            ++diffs;
        }
    }
    if (diffs != 0) {
        std::fprintf(stderr, "%s had %zu bit diffs out of %zu\n", label, diffs, n);
        return false;
    }
    std::printf("%s: 0-ULP bitwise exact (%zu elements)\n", label, n);
    return true;
}

bool test_advance_parity_case(
    const char* name,
    int num_layers,
    int hidden,
    int head_dim,
    int ffn,
    int text_in,
    int latent_ch,
    bool paired,
    size_t max_blocks,
    const std::vector<float>& sigmas,
    bool include_text_blocks = true) {
    auto dit = make_synthetic_dit_weights(
        num_layers, hidden, head_dim, ffn, text_in, latent_ch, true, include_text_blocks);
    auto vae = make_synthetic_vae_weights();
    const DenoiseOptions opts{true, true, true, false, true};

    const int h_lat = 2;
    const int w_lat = 2;
    const auto pos = mx::random::normal({4, text_in}, mx::float32, mx::random::key(301)) * 0.2f;
    const auto neg = mx::random::normal({3, text_in}, mx::float32, mx::random::key(302)) * 0.2f;
    const auto noise = mx::random::normal({1, latent_ch, h_lat, w_lat}, mx::float32, mx::random::key(303));
    mx::eval(pos, neg, noise);

    const float guidance = 3.0f;

    // 1. Reference full blocking Denoiser loop + decode_image
    Array ref_latent = mx::transpose(noise, {0, 2, 3, 1});
    {
        Denoiser cond(dit, pos, h_lat, w_lat, opts);
        Denoiser uncond(dit, neg, h_lat, w_lat, opts);
        for (size_t i = 0; i + 1 < sigmas.size(); ++i) {
            const float sigma = sigmas[i];
            auto pair = paired
                ? cond.forward_pair(uncond, ref_latent, sigma, -1, nullptr, ProjectionMode::fp32, {})
                : std::pair{
                      cond.forward(ref_latent, sigma, -1, nullptr, ProjectionMode::fp32, {}),
                      uncond.forward(ref_latent, sigma, -1, nullptr, ProjectionMode::fp32, {})};
            const auto flow_cond = mx::astype(pair.first, mx::float32);
            const auto flow_uncond = mx::astype(pair.second, mx::float32);
            const auto flow = flow_uncond + guidance * (flow_cond - flow_uncond);
            ref_latent = ref_latent + (sigmas[i + 1] - sigma) * flow;
            mx::eval(ref_latent);
        }
    }
    const auto ref_image = decode_image(vae, ref_latent).image;
    mx::eval(ref_image);

    // 2. Chunked MossRun::advance(max_blocks)
    MossModel model(std::move(dit), std::move(vae), "", opts, true, true);
    MossRun chunked_run(
        model, pos, &neg, noise, sigmas, h_lat, w_lat, guidance, -1, paired, false, false, 0, -1.0f, false, false, false);
    size_t yields = 0;
    while (true) {
        const auto prog = chunked_run.advance(max_blocks);
        ++yields;
        if (prog.done) {
            if (!prog.vae_decoded) {
                std::fprintf(stderr, "%s done without vae_decoded\n", name);
                return false;
            }
            break;
        }
    }
    std::printf("%s: completed in %zu advance(%zu) calls\n", name, yields, max_blocks);

    // 3. Full advance(SIZE_MAX) compatibility wrapper
    MossRun full_run(
        model, pos, &neg, noise, sigmas, h_lat, w_lat, guidance, -1, paired, false, false, 0, -1.0f, false, false, false);
    const auto full_prog = full_run.advance(std::numeric_limits<size_t>::max());
    if (!full_prog.done || !full_prog.vae_decoded) {
        std::fprintf(stderr, "%s full advance(SIZE_MAX) did not complete\n", name);
        return false;
    }

    const bool ok = assert_bitwise_equal((std::string(name) + " [chunked vs ref latent]").c_str(), chunked_run.latent(), ref_latent)
        && assert_bitwise_equal((std::string(name) + " [chunked vs ref image]").c_str(), chunked_run.image(), ref_image)
        && assert_bitwise_equal((std::string(name) + " [full vs ref image]").c_str(), full_run.image(), ref_image);
    mx::clear_cache();
    return ok;
}

bool test_native_fp32_lora_fusion_and_restore() {
    constexpr int rows = 3 * 256;
    constexpr int cols = 256;
    constexpr int rank = 4;

    std::vector<float> base_vals(rows * cols);
    std::vector<uint16_t> base_bf16(rows * cols);
    for (size_t i = 0; i < base_vals.size(); ++i) {
        const float raw = 0.02f * std::sin(static_cast<float>(i) * 0.13f);
        base_bf16[i] = f32_to_bf16_bits(raw);
        uint32_t bits = static_cast<uint32_t>(base_bf16[i]) << 16;
        std::memcpy(&base_vals[i], &bits, 4);
    }

    std::vector<float> a_q(rank * cols), b_q(256 * rank);
    std::vector<float> a_k(rank * cols), b_k(256 * rank);
    std::vector<float> diff_all(rows * cols);
    for (size_t i = 0; i < a_q.size(); ++i) {
        a_q[i] = 0.01f * std::cos(static_cast<float>(i) * 0.17f);
        a_k[i] = 0.01f * std::sin(static_cast<float>(i) * 0.23f);
    }
    for (size_t i = 0; i < b_q.size(); ++i) {
        b_q[i] = 0.01f * std::sin(static_cast<float>(i) * 0.11f);
        b_k[i] = 0.01f * std::cos(static_cast<float>(i) * 0.19f);
    }
    for (size_t i = 0; i < diff_all.size(); ++i) {
        diff_all[i] = 0.0002f * std::cos(static_cast<float>(i) * 0.07f);
    }

    const int qkv_shape[2] = {rows, cols};
    const int a_shape[2] = {rank, cols};
    const int b_shape[2] = {256, rank};

    const NativeTensorBytes pristine_desc{
        reinterpret_cast<const uint8_t*>(base_bf16.data()),
        base_bf16.size() * sizeof(uint16_t),
        NativeDType::bf16,
        qkv_shape,
        2,
    };
    const NativeTensorBytes empty_desc{};
    const NativeLoraTensorOp ops[3] = {
        NativeLoraTensorOp{
            0, 256, 0, NativeLoraOpKind::low_rank, 0.75f,
            NativeTensorBytes{reinterpret_cast<const uint8_t*>(a_q.data()), a_q.size() * 4, NativeDType::f32, a_shape, 2},
            NativeTensorBytes{reinterpret_cast<const uint8_t*>(b_q.data()), b_q.size() * 4, NativeDType::f32, b_shape, 2},
            empty_desc,
        },
        NativeLoraTensorOp{
            256, 512, 0, NativeLoraOpKind::low_rank, 1.25f,
            NativeTensorBytes{reinterpret_cast<const uint8_t*>(a_k.data()), a_k.size() * 4, NativeDType::f32, a_shape, 2},
            NativeTensorBytes{reinterpret_cast<const uint8_t*>(b_k.data()), b_k.size() * 4, NativeDType::f32, b_shape, 2},
            empty_desc,
        },
        NativeLoraTensorOp{
            0, static_cast<uint32_t>(rows), 0, NativeLoraOpKind::full_weight, 0.5f,
            empty_desc,
            empty_desc,
            NativeTensorBytes{reinterpret_cast<const uint8_t*>(diff_all.data()), diff_all.size() * 4, NativeDType::f32, qkv_shape, 2},
        },
    };

    const Array base_arr = array_from_bytes_on_gpu(pristine_desc);
    const Array fused = fuse_tensor_fp32_on_gpu(base_arr, ops, 3);
    mx::eval(fused);

    std::vector<double> ref(base_vals.begin(), base_vals.end());
    for (int r = 0; r < 256; ++r) {
        for (int c = 0; c < cols; ++c) {
            double acc = 0.0;
            for (int k = 0; k < rank; ++k) {
                acc += static_cast<double>(b_q[r * rank + k]) * static_cast<double>(a_q[k * cols + c]);
            }
            ref[r * cols + c] += 0.75 * acc;
        }
    }
    for (int r = 0; r < 256; ++r) {
        for (int c = 0; c < cols; ++c) {
            double acc = 0.0;
            for (int k = 0; k < rank; ++k) {
                acc += static_cast<double>(b_k[r * rank + k]) * static_cast<double>(a_k[k * cols + c]);
            }
            ref[(256 + r) * cols + c] += 1.25 * acc;
        }
    }
    for (size_t i = 0; i < ref.size(); ++i) {
        ref[i] += 0.5 * static_cast<double>(diff_all[i]);
    }

    const float* got = fused.data<float>();
    double max_abs = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        max_abs = std::max(max_abs, std::abs(static_cast<double>(got[i]) - ref[i]));
    }
    std::printf("native_fp32_lora_fusion max_abs=%.3e\n", max_abs);
    if (max_abs > 9e-5) {
        std::fprintf(stderr, "FP32 fusion error %.3e exceeded 9e-5\n", max_abs);
        return false;
    }

    const Array restored = fuse_tensor_fp32_on_gpu(base_arr, nullptr, 0);
    const Array expected_base = mx::astype(base_arr, mx::float32);
    return assert_bitwise_equal("native_fp32_lora_restore", restored, expected_base);
}

// The finite flag reads the unclipped image. One +inf or -inf pixel must clear it, while finite values
// outside [0, 1] clip exactly as before and keep it set.
bool test_clip_decoded_image_flags_infinity_before_clip() {
    struct Case {
        const char* name;
        float pixel;
        float clipped;
        bool finite;
    };
    const float inf = std::numeric_limits<float>::infinity();
    const Case cases[] = {
        {"positive_infinity", inf, 1.0f, false},
        {"negative_infinity", -inf, 0.0f, false},
        {"finite_above_one", 1.5f, 1.0f, true},
        {"finite_below_zero", -0.2f, 0.0f, true},
    };
    bool ok = true;
    for (const auto& c : cases) {
        std::vector<float> values(2 * 2 * 3, 0.25f);
        values[4] = c.pixel;
        const Array unclipped(values.data(), {1, 2, 2, 3}, mx::float32);
        const auto decoded = clip_decoded_image(unclipped);
        mx::eval(decoded.image, decoded.finite);
        const bool finite = decoded.finite.item<bool>();
        std::vector<float> want = values;
        want[4] = c.clipped;
        const Array expected(want.data(), {1, 2, 2, 3}, mx::float32);
        if (finite != c.finite) {
            std::fprintf(stderr, "clip_decoded_image %s finite=%d want %d\n", c.name, finite, c.finite);
            ok = false;
        }
        const auto stock = mx::clip(unclipped, Array(0.0f), Array(1.0f));
        ok = assert_bitwise_equal((std::string("clip_decoded_image ") + c.name).c_str(), decoded.image, expected)
            && assert_bitwise_equal((std::string("clip_decoded_image stock ") + c.name).c_str(), decoded.image, stock)
            && ok;
    }
    return ok;
}

bool test_pipe_stage_parity_and_chunking(const char* label, ProjectionMode mode) {
    const bool precast_f32 = (mode == ProjectionMode::fp32);
    constexpr int num_layers = 6;
    constexpr int hidden = 256;
    constexpr int head_dim = 128;
    constexpr int ffn = 512;
    constexpr int text_in = 128;
    constexpr int latent_ch = 128;
    constexpr int h_lat = 2;
    constexpr int w_lat = 2;
    constexpr int pixels = h_lat * w_lat;

    auto dit = make_synthetic_dit_weights(
        num_layers, hidden, head_dim, ffn, text_in, latent_ch, precast_f32, false);
    const auto cfg = DitConfig::from_weights(dit);
    const DenoiseOptions opts{true, true, true, false, true};

    const auto pos = mx::random::normal({4, text_in}, mx::float32, mx::random::key(401)) * 0.2f;
    const auto neg = mx::random::normal({3, text_in}, mx::float32, mx::random::key(402)) * 0.2f;
    const auto latent = mx::random::normal({1, h_lat, w_lat, latent_ch}, mx::float32, mx::random::key(403));
    mx::eval(pos, neg, latent);

    const auto pos_ctx = build_denoiser_context(dit, cfg, pos, h_lat, w_lat);
    const auto neg_ctx = build_denoiser_context(dit, cfg, neg, h_lat, w_lat);
    mx::eval(pos_ctx.cos, pos_ctx.sin, pos_ctx.text, neg_ctx.cos, neg_ctx.sin, neg_ctx.text);

    auto run_step = [&](const char* env_val, int max_blocks, DenoiseStats& stats, bool& step_ok) -> Array {
        ScopedEnv env("VESPERFORGE_MOSS_PIPE_STAGE", env_val);
        stats = DenoiseStats{};
        step_ok = true;
        auto cursor = begin_dit_step(
            dit, cfg, pos_ctx.text, &neg_ctx.text, pixels, opts, latent,
            0.8f, 0.4f, 3.0f, -1, mode, true, false, false);
        int total_executed = 0;
        int safety = 0;
        while (true) {
            int executed = 0;
            const bool done = advance_dit_blocks(
                dit, cfg, pos_ctx.cos, pos_ctx.sin, &neg_ctx.cos, &neg_ctx.sin,
                pixels, opts, &stats, cursor, max_blocks, executed);
            total_executed += executed;
            if (done) {
                break;
            }
            if (++safety > num_layers + 2) {
                std::fprintf(stderr, "%s: advance_dit_blocks did not terminate\n", label);
                step_ok = false;
                break;
            }
        }
        if (total_executed != num_layers) {
            std::fprintf(stderr, "%s: executed %d blocks, expected %d\n", label, total_executed, num_layers);
            step_ok = false;
        }
        auto out = finish_dit_step(dit, cfg, pixels, opts, &stats, cursor);
        mx::eval(out.next_latent);
        mx::synchronize();
        return out.next_latent;
    };

    DenoiseStats stats{};
    bool step_ok = true;
    const Array ref_disabled = run_step("0", num_layers, stats, step_ok);
    if (!step_ok || !assert_all_finite((std::string(label) + " [disabled]").c_str(), ref_disabled)) {
        return false;
    }
    if (stats.async_evals != 0) {
        std::fprintf(stderr, "%s [disabled]: expected async_evals=0, got %zu\n", label, stats.async_evals);
        return false;
    }

    const Array full_default = run_step(nullptr, num_layers, stats, step_ok);
    const size_t expected_async = static_cast<size_t>(4 * num_layers);
    if (!step_ok
        || stats.async_evals != expected_async
        || !assert_all_finite((std::string(label) + " [default full]").c_str(), full_default)
        || !assert_bitwise_equal((std::string(label) + " [default full vs env=0]").c_str(), full_default, ref_disabled)) {
        if (stats.async_evals != expected_async) {
            std::fprintf(stderr, "%s [default full]: expected async_evals=%zu, got %zu\n",
                         label, expected_async, stats.async_evals);
        }
        return false;
    }

    for (int chunk : {1, 2, 3}) {
        DenoiseStats chunk_stats{};
        bool chunk_ok = true;
        const Array chunked = run_step(nullptr, chunk, chunk_stats, chunk_ok);
        const std::string tag = std::string(label) + " [chunk=" + std::to_string(chunk) + "]";
        if (!chunk_ok
            || chunk_stats.async_evals != expected_async
            || !assert_all_finite(tag.c_str(), chunked)
            || !assert_bitwise_equal(tag.c_str(), chunked, ref_disabled)) {
            if (chunk_stats.async_evals != expected_async) {
                std::fprintf(stderr, "%s: expected async_evals=%zu, got %zu\n",
                             tag.c_str(), expected_async, chunk_stats.async_evals);
            }
            return false;
        }
    }
    mx::clear_cache();
    return true;
}

bool test_pipe_stage_peak_memory_drop(const char* label, ProjectionMode mode) {
    const bool precast_f32 = (mode == ProjectionMode::fp32);
    constexpr int num_layers = 3;
    constexpr int hidden = 3072;
    constexpr int head_dim = 128;
    constexpr int ffn = 8192;
    constexpr int text_in = 128;
    constexpr int latent_ch = 128;
    constexpr int h_lat = 32;
    constexpr int w_lat = 32;
    constexpr int pixels = h_lat * w_lat;

    auto dit = make_synthetic_dit_weights(
        num_layers, hidden, head_dim, ffn, text_in, latent_ch, precast_f32, false);
    const auto cfg = DitConfig::from_weights(dit);
    const DenoiseOptions opts{true, true, true, false, true};

    const auto pos = mx::random::normal({32, text_in}, mx::float32, mx::random::key(501)) * 0.2f;
    const auto neg = mx::random::normal({32, text_in}, mx::float32, mx::random::key(502)) * 0.2f;
    const auto latent = mx::random::normal({1, h_lat, w_lat, latent_ch}, mx::float32, mx::random::key(503));
    mx::eval(pos, neg, latent);

    const auto pos_ctx = build_denoiser_context(dit, cfg, pos, h_lat, w_lat);
    const auto neg_ctx = build_denoiser_context(dit, cfg, neg, h_lat, w_lat);
    mx::eval(pos_ctx.cos, pos_ctx.sin, pos_ctx.text, neg_ctx.cos, neg_ctx.sin, neg_ctx.text);
    mx::synchronize();

    auto run_and_measure = [&](const char* env_val, size_t* out_net_peak, DenoiseStats* out_stats, bool& run_ok) -> Array {
        ScopedEnv env("VESPERFORGE_MOSS_PIPE_STAGE", env_val);
        run_ok = true;
        DenoiseStats local_stats{};
        mx::clear_cache();
        mx::reset_peak_memory();
        const size_t base_active = mx::get_active_memory();
        Array next_latent = [&]() {
            auto cursor = begin_dit_step(
                dit, cfg, pos_ctx.text, &neg_ctx.text, pixels, opts, latent,
                0.8f, 0.4f, 3.0f, -1, mode, true, false, false);
            int executed = 0;
            const bool done = advance_dit_blocks(
                dit, cfg, pos_ctx.cos, pos_ctx.sin, &neg_ctx.cos, &neg_ctx.sin,
                pixels, opts, &local_stats, cursor, num_layers, executed);
            if (!done || executed != num_layers) {
                std::fprintf(stderr, "%s: unexpected cursor state in peak check (done=%d executed=%d want=%d)\n",
                             label, done ? 1 : 0, executed, num_layers);
                run_ok = false;
            }
            auto out = finish_dit_step(dit, cfg, pixels, opts, &local_stats, cursor);
            mx::eval(out.next_latent);
            mx::synchronize();
            return out.next_latent;
        }();
        const size_t peak = mx::get_peak_memory();
        if (out_net_peak) {
            *out_net_peak = peak > base_active ? peak - base_active : 0;
        }
        if (out_stats) {
            *out_stats = local_stats;
        }
        return next_latent;
    };

    // Warm up kernels before measuring peak memory.
    bool warm_ok0 = false;
    bool warm_ok1 = false;
    (void)run_and_measure("0", nullptr, nullptr, warm_ok0);
    (void)run_and_measure(nullptr, nullptr, nullptr, warm_ok1);
    if (!warm_ok0 || !warm_ok1) {
        return false;
    }

    size_t stock_peak = 0;
    size_t pipe_peak = 0;
    DenoiseStats stock_stats{};
    DenoiseStats pipe_stats{};
    bool stock_ok = false;
    bool pipe_ok = false;
    const Array stock_out = run_and_measure("0", &stock_peak, &stock_stats, stock_ok);
    const Array pipe_out = run_and_measure(nullptr, &pipe_peak, &pipe_stats, pipe_ok);
    if (!stock_ok || !pipe_ok) {
        return false;
    }
    const size_t expected_async = static_cast<size_t>(4 * num_layers);
    if (stock_stats.async_evals != 0 || pipe_stats.async_evals != expected_async) {
        std::fprintf(stderr, "%s: unexpected async_evals (env=0 got %zu want 0, default got %zu want %zu)\n",
                     label, stock_stats.async_evals, pipe_stats.async_evals, expected_async);
        return false;
    }

    const double stock_mib = static_cast<double>(stock_peak) / (1024.0 * 1024.0);
    const double pipe_mib = static_cast<double>(pipe_peak) / (1024.0 * 1024.0);
    std::printf("%s net_peak: env=0 %.2f MiB vs default %.2f MiB (delta %.2f MiB)\n",
                label, stock_mib, pipe_mib, pipe_mib - stock_mib);

    if (!assert_all_finite((std::string(label) + " [pipe]").c_str(), pipe_out)
        || !assert_bitwise_equal((std::string(label) + " [peak parity]").c_str(), pipe_out, stock_out)) {
        return false;
    }
    if (!(pipe_peak < stock_peak && pipe_peak * 100 < stock_peak * 90)) {
        std::fprintf(stderr, "%s: expected pipelined net peak (%.2f MiB) to be >10%% below baseline (%.2f MiB)\n",
                     label, pipe_mib, stock_mib);
        return false;
    }
    mx::clear_cache();
    return true;
}

bool test_pipe_stage_cpu_fallback() {
    ScopedDevice cpu_guard(mx::Device::cpu);
    constexpr int num_layers = 2;
    constexpr int hidden = 128;
    constexpr int head_dim = 64;
    constexpr int ffn = 256;
    constexpr int text_in = 64;
    constexpr int latent_ch = 64;
    constexpr int h_lat = 2;
    constexpr int w_lat = 2;
    constexpr int pixels = h_lat * w_lat;

    auto dit = make_synthetic_dit_weights(
        num_layers, hidden, head_dim, ffn, text_in, latent_ch, true, false);
    const auto cfg = DitConfig::from_weights(dit);
    const DenoiseOptions opts{true, true, true, false, true};

    const auto pos = mx::random::normal({3, text_in}, mx::float32, mx::random::key(601)) * 0.2f;
    const auto latent = mx::random::normal({1, h_lat, w_lat, latent_ch}, mx::float32, mx::random::key(602));
    mx::eval(pos, latent);
    const auto pos_ctx = build_denoiser_context(dit, cfg, pos, h_lat, w_lat);
    mx::eval(pos_ctx.cos, pos_ctx.sin, pos_ctx.text);

    auto run_cpu = [&](const char* env_val, DenoiseStats& stats, bool& clean) -> Array {
        ScopedEnv env("VESPERFORGE_MOSS_PIPE_STAGE", env_val);
        stats = DenoiseStats{};
        auto cursor = begin_dit_step(
            dit, cfg, pos_ctx.text, nullptr, pixels, opts, latent,
            0.8f, 0.4f, 1.0f, -1, ProjectionMode::fp32, false, false, false);
        int executed = 0;
        const bool done = advance_dit_blocks(
            dit, cfg, pos_ctx.cos, pos_ctx.sin, nullptr, nullptr,
            pixels, opts, &stats, cursor, num_layers, executed);
        clean = done && executed == num_layers && stats.async_evals == 0;
        auto out = finish_dit_step(dit, cfg, pixels, opts, &stats, cursor);
        mx::eval(out.next_latent);
        return out.next_latent;
    };

    DenoiseStats stats0{};
    DenoiseStats stats1{};
    bool clean0 = false;
    bool clean1 = false;
    const Array out0 = run_cpu("0", stats0, clean0);
    const Array out1 = run_cpu(nullptr, stats1, clean1);
    if (!clean0 || !clean1) {
        std::fprintf(stderr, "cpu_fallback: unexpected cursor state or async_evals (%zu / %zu)\n",
                     stats0.async_evals, stats1.async_evals);
        return false;
    }
    return assert_all_finite("cpu_fallback", out1)
        && assert_bitwise_equal("cpu_fallback [default vs env=0]", out1, out0);
}

bool test_advance_exception_invalidates_cursor() {
    constexpr int num_layers = 4;
    constexpr int hidden = 128;
    constexpr int head_dim = 64;
    constexpr int ffn = 256;
    constexpr int text_in = 64;
    constexpr int latent_ch = 64;
    constexpr int h_lat = 2;
    constexpr int w_lat = 2;
    constexpr int pixels = h_lat * w_lat;

    auto dit = make_synthetic_dit_weights(
        num_layers, hidden, head_dim, ffn, text_in, latent_ch, false, false);
    const auto cfg = DitConfig::from_weights(dit);
    const DenoiseOptions opts{true, true, true, false, true};

    const auto pos = mx::random::normal({3, text_in}, mx::float32, mx::random::key(701)) * 0.2f;
    const auto neg = mx::random::normal({3, text_in}, mx::float32, mx::random::key(702)) * 0.2f;
    const auto latent = mx::random::normal({1, h_lat, w_lat, latent_ch}, mx::float32, mx::random::key(703));
    mx::eval(pos, neg, latent);
    const auto pos_ctx = build_denoiser_context(dit, cfg, pos, h_lat, w_lat);
    const auto neg_ctx = build_denoiser_context(dit, cfg, neg, h_lat, w_lat);
    mx::eval(pos_ctx.cos, pos_ctx.sin, pos_ctx.text, neg_ctx.cos, neg_ctx.sin, neg_ctx.text);

    // Remove a mid-layer weight so block() throws after cursor.x is moved in.
    dit.tensors.erase("layers.2.proj.qkv.weight");

    auto cursor = begin_dit_step(
        dit, cfg, pos_ctx.text, &neg_ctx.text, pixels, opts, latent,
        0.8f, 0.4f, 3.0f, -1, ProjectionMode::bf16_fused, true, false, false);

    bool threw_initial = false;
    try {
        int executed = 0;
        (void)advance_dit_blocks(
            dit, cfg, pos_ctx.cos, pos_ctx.sin, &neg_ctx.cos, &neg_ctx.sin,
            pixels, opts, nullptr, cursor, num_layers, executed);
    } catch (const std::exception&) {
        threw_initial = true;
    }
    if (!threw_initial || cursor.active || cursor.mod.has_value() || cursor.pre_norm1.has_value()) {
        std::fprintf(stderr, "exception_invalidation: initial throw=%d active=%d mod=%d pre_norm1=%d\n",
                     threw_initial ? 1 : 0, cursor.active ? 1 : 0,
                     cursor.mod.has_value() ? 1 : 0, cursor.pre_norm1.has_value() ? 1 : 0);
        return false;
    }

    bool threw_retry = false;
    try {
        int executed = 0;
        (void)advance_dit_blocks(
            dit, cfg, pos_ctx.cos, pos_ctx.sin, &neg_ctx.cos, &neg_ctx.sin,
            pixels, opts, nullptr, cursor, num_layers, executed);
    } catch (const std::runtime_error&) {
        threw_retry = true;
    }
    if (!threw_retry) {
        std::fprintf(stderr, "exception_invalidation: retry advance_dit_blocks was not rejected\n");
        return false;
    }

    bool threw_finish = false;
    try {
        (void)finish_dit_step(dit, cfg, pixels, opts, nullptr, cursor);
    } catch (const std::runtime_error&) {
        threw_finish = true;
    }
    if (!threw_finish) {
        std::fprintf(stderr, "exception_invalidation: finish_dit_step was not rejected\n");
        return false;
    }
    std::printf("advance_exception_invalidates_cursor: PASS\n");
    mx::clear_cache();
    return true;
}

size_t tensor_bytes(const Weights& w) {
    size_t bytes = 0;
    for (const auto& [name, tensor] : w.tensors) {
        bytes += tensor.nbytes();
    }
    return bytes;
}

// Queued runs denoise first and decode later. Every image must match a run that decodes at once, and the
// decode peak must drop by the DiT weights that the first decode releases.
bool test_queued_decode_matches_immediate_and_drops_dit(const char* label, bool bf16_fused, bool dump) {
    constexpr int text_in = 128;
    constexpr int latent_ch = 128;
    constexpr int lat = 8;
    constexpr size_t width = 4;
    const std::vector<float> sigmas = {1.0f, 0.7f, 0.3f, 0.0f};
    DenoiseOptions opts{true, true, true, false, true};
    opts.bf16_fused = bf16_fused;
    const auto pos = mx::random::normal({64, text_in}, mx::float32, mx::random::key(811)) * 0.2f;
    const auto neg = mx::random::normal({48, text_in}, mx::float32, mx::random::key(812)) * 0.2f;
    mx::eval(pos, neg);
    std::vector<Array> noises;
    for (size_t i = 0; i < width; ++i) {
        noises.push_back(mx::random::normal({1, latent_ch, lat, lat}, mx::float32, mx::random::key(820 + i)));
    }
    mx::eval(noises);
    size_t dit_bytes = 0;
    auto make_model = [&]() {
        auto dit = make_synthetic_dit_weights(2, 2048, 128, 4096, text_in, latent_ch, !bf16_fused, false);
        dit_bytes = tensor_bytes(dit);
        return std::make_unique<MossModel>(
            std::move(dit), make_synthetic_vae_weights(), "", opts, !bf16_fused, bf16_fused);
    };
    auto make_run = [&](MossModel& model, size_t i) {
        return std::make_unique<MossRun>(
            model, pos, &neg, noises[i], sigmas, lat, lat, 3.0f, -1, true, false, false, 0, -1.0f, dump,
            false, false);
    };
    constexpr size_t all = std::numeric_limits<size_t>::max();

    std::vector<Array> ref_latents;
    std::vector<Array> ref_images;
    {
        auto model = make_model();
        for (size_t i = 0; i < width; ++i) {
            auto run = make_run(*model, i);
            if (!run->advance(all).done || run->awaits_decode()) {
                std::fprintf(stderr, "%s: a run without a pause must decode at once\n", label);
                return false;
            }
            ref_latents.push_back(run->latent());
            ref_images.push_back(run->image());
        }
    }

    size_t decode_peak[2] = {0, 0};
    for (const bool paused : {false, true}) {
        auto model = make_model();
        std::vector<std::unique_ptr<MossRun>> runs;
        size_t estimate = 0;
        mx::synchronize();
        const size_t active = mx::get_active_memory();
        for (size_t i = 0; i < width; ++i) {
            runs.push_back(make_run(*model, i));
            estimate += runs.back()->paused_bytes(dump);
            if (!paused) {
                continue;
            }
            runs.back()->pause_before_decode();
            const auto progress = runs.back()->advance(all);
            if (progress.done || progress.vae_decoded || !runs.back()->awaits_decode()
                || progress.current_step != progress.total_steps || !model->has_exact_dit_weights()) {
                std::fprintf(stderr, "%s: image %zu must pause with the DiT resident\n", label, i);
                return false;
            }
        }
        mx::synchronize();
        if (paused) {
            // The noise arrays predate the baseline. Allocations round up to whole pages, at most one per array.
            const size_t held = mx::get_active_memory() - active + width * noises[0].nbytes();
            constexpr size_t rounding = width * 8 * 16384;
            std::printf("%s paused images hold %zu bytes, estimate %zu\n", label, held, estimate);
            if (held < estimate || held > estimate + rounding) {
                std::fprintf(stderr, "%s: paused_bytes must match the memory paused images hold\n", label);
                return false;
            }
        }
        mx::clear_cache();
        mx::reset_peak_memory();
        for (size_t i = 0; i < width; ++i) {
            const auto progress = runs[i]->advance(all);
            if (!progress.done || !progress.vae_decoded || runs[i]->awaits_decode()
                || model->has_exact_dit_weights() == paused) {
                std::fprintf(stderr, "%s: image %zu decode state (paused=%d)\n", label, i, paused ? 1 : 0);
                return false;
            }
        }
        mx::synchronize();
        decode_peak[paused ? 1 : 0] = mx::get_peak_memory();
        for (size_t i = 0; i < width; ++i) {
            const auto tag = std::string(label) + " [image " + std::to_string(i) + "]";
            if (!assert_bitwise_equal((tag + " latent").c_str(), runs[i]->latent(), ref_latents[i])
                || !assert_bitwise_equal((tag + " image").c_str(), runs[i]->image(), ref_images[i])) {
                return false;
            }
        }
    }
    std::printf("%s decode peak: DiT resident %zu, released %zu, DiT weights %zu bytes\n",
                label, decode_peak[0], decode_peak[1], dit_bytes);
    mx::clear_cache();
    if (decode_peak[1] + dit_bytes / 10 * 9 > decode_peak[0]) {
        std::fprintf(stderr, "%s: the decode peak must drop by the DiT weights\n", label);
        return false;
    }
    return true;
}

// A non-finite image from a mixed run replays on the stock path after the queue released the DiT.
bool test_queued_decode_replays_nonfinite_image() {
    constexpr int text_in = 128;
    constexpr int latent_ch = 128;
    constexpr int lat = 2;
    const std::vector<float> sigmas = {1.0f, 0.5f, 0.0f};
    DenoiseOptions mixed{true, true, true, false, true};
    mixed.bf16_fused = true;
    const auto pos = mx::random::normal({4, text_in}, mx::float32, mx::random::key(831)) * 0.2f;
    const auto noise = mx::random::normal({1, latent_ch, lat, lat}, mx::float32, mx::random::key(832));
    mx::eval(pos, noise);
    auto make_dit = [&]() {
        return make_synthetic_dit_weights(2, 256, 128, 512, text_in, latent_ch, false, false);
    };
    auto make_run = [&](MossModel& model) {
        return std::make_unique<MossRun>(
            model, pos, nullptr, noise, sigmas, lat, lat, 1.0f, -1, false, false, false, 0, -1.0f, false,
            true, false);
    };
    auto bad_vae = make_synthetic_vae_weights();
    bad_vae.tensors.insert_or_assign(
        "decoder.conv_out.bias", mx::full({3}, std::numeric_limits<float>::infinity(), mx::float32));
    constexpr size_t all = std::numeric_limits<size_t>::max();

    Array expected(0.0f);
    {
        MossModel model(make_dit(), vf::test::make_weights_variant(bad_vae), "", mixed, false, true);
        auto run = make_run(model);
        while (!run->advance(all).done) {
            if (!run->awaits_exact_weights()) {
                std::fprintf(stderr, "immediate replay did not ask for the exact weights\n");
                return false;
            }
            model.restore_exact_weights(make_dit());
        }
        expected = run->latent();
    }

    MossModel model(make_dit(), vf::test::make_weights_variant(bad_vae), "", mixed, false, true);
    std::vector<std::unique_ptr<MossRun>> runs;
    for (int i = 0; i < 2; ++i) {
        runs.push_back(make_run(model));
        runs.back()->pause_before_decode();
        if (runs.back()->advance(all).done || !runs.back()->awaits_decode()) {
            std::fprintf(stderr, "queued replay: run %d must pause before its decode\n", i);
            return false;
        }
    }
    for (auto& run : runs) {
        size_t restores = 0;
        while (!run->advance(all).done) {
            if (!run->awaits_exact_weights() || run->awaits_decode() || model.has_exact_dit_weights()) {
                std::fprintf(stderr, "queued replay: a non-finite image must wait for the exact weights\n");
                return false;
            }
            model.restore_exact_weights(make_dit());
            ++restores;
        }
        if (restores != 1 || run->nonfinite_fallbacks() != 1 || run->bf16_steps() != 0
            || model.active_exact_replays() != 0
            || !assert_bitwise_equal("queued replay latent", run->latent(), expected)) {
            std::fprintf(stderr, "queued replay: restores=%zu fallbacks=%zu\n", restores, run->nonfinite_fallbacks());
            return false;
        }
    }
    mx::clear_cache();
    return true;
}

// A model without VAE weights or a VAE path throws when its run reaches the decode. The DiT weights must be
// gone and MLX's buffer cache drained by then. A model with a VAE finishes the same run without DiT weights.
bool test_release_before_vae_decode() {
    constexpr int lat = 4;
    constexpr int text_in = 64;
    constexpr int latent_ch = 128;
    const std::vector<float> sigmas = {1.0f, 0.72f, 0.31f, 0.0f};
    const auto pos = mx::random::normal({4, text_in}, mx::float32, mx::random::key(7101)) * 0.25f;
    const auto neg = mx::random::normal({4, text_in}, mx::float32, mx::random::key(7102)) * 0.25f;
    const auto noise = mx::random::normal({1, latent_ch, lat, lat}, mx::float32, mx::random::key(7103));
    mx::eval(pos, neg, noise);
    auto make_dit = [&] {
        return make_synthetic_dit_weights(2, 256, 128, 512, text_in, latent_ch, false, false);
    };
    DenoiseOptions opts{true, true, true, false, true};
    constexpr size_t all = std::numeric_limits<size_t>::max();

    {
        MossModel model(make_dit(), std::nullopt, "", opts, false, true);
        MossRun run(model, pos, &neg, noise, sigmas, lat, lat, 3.0f, -1, true, false, false,
                    0, -1.0f, false, true, false, Sampler::euler);
        bool decode_failed = false;
        try {
            run.advance(all);
        } catch (const std::runtime_error&) {
            decode_failed = true;
        }
        if (!decode_failed) {
            std::fprintf(stderr, "release_before_vae: expected missing VAE decode to throw\n");
            return false;
        }
        if (!model.dit_weights().tensors.empty() || model.has_exact_dit_weights()) {
            std::fprintf(stderr, "release_before_vae: DiT weights were not released before decode\n");
            return false;
        }
        // Synchronize after release_dit_weights(): if it missed its GPU fence, completion callbacks
        // drain here and spill freed weight buffers into MLX's cache.
        mx::synchronize();
        if (mx::get_cache_memory() != 0) {
            std::fprintf(stderr, "release_before_vae: MLX cache not empty after sync (%zu bytes)\n",
                         mx::get_cache_memory());
            return false;
        }
    }

    {
        MossModel complete(make_dit(), make_synthetic_vae_weights(), "", opts, false, true);
        MossRun run(complete, pos, &neg, noise, sigmas, lat, lat, 3.0f, -1, true, false, false,
                    0, -1.0f, false, true, false, Sampler::euler);
        while (!run.advance(3).done) {}
        if (run.nonfinite_fallbacks() != 0 || !complete.dit_weights().tensors.empty()
            || complete.has_exact_dit_weights()) {
            std::fprintf(stderr, "release_before_vae: completed run kept DiT weights or replayed\n");
            return false;
        }
    }
    mx::clear_cache();
    return true;
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// Synthetic checkpoints and requests for `vf_moss_generate`.
struct GenerateFixture {
    std::filesystem::path dir;
    std::deque<std::string> names;
    const char* text;
    const char* dit;
    const char* vae;
    std::vector<uint32_t> positive;
    std::vector<uint32_t> negative;
    std::vector<float> sigmas = {1.0f, 0.6f, 0.0f};
    Precision precision;

    GenerateFixture(int hidden, size_t tokens, Precision used)
        : dir(std::filesystem::temp_directory_path() / ("vf_moss_queue_" + std::to_string(getpid()))),
          precision(used) {
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        text = path("text.safetensors");
        dit = path("dit.safetensors");
        vae = path("vae.safetensors");
        mx::save_safetensors(text, vf::test::make_moss_text_tensors());
        mx::save_safetensors(dit, make_synthetic_dit_weights(2, hidden, 128, 2 * hidden, 64, 128, false).tensors);
        mx::save_safetensors(vae, make_synthetic_vae_weights().tensors);
        for (size_t i = 0; i < tokens; ++i) {
            positive.push_back(static_cast<uint32_t>((5 * i + 1) % 32));
        }
        for (size_t i = 0; i + 2 < tokens; ++i) {
            negative.push_back(static_cast<uint32_t>((7 * i + 2) % 32));
        }
    }

    ~GenerateFixture() {
        std::filesystem::remove_all(dir);
        mx::clear_cache();
    }

    const char* path(const std::string& name) {
        return names.emplace_back((dir / name).string()).c_str();
    }

    // Uses the default budget for paused images unless `budget` is set. Returns the error text, empty on success.
    std::string generate(
        const std::vector<Output>& outputs, std::vector<Receipt>& receipts,
        std::optional<size_t> budget = std::nullopt) const {
        receipts.assign(outputs.size(), Receipt{});
        Request request{};
        request.text_encoder = text;
        request.transformer = dit;
        request.vae = vae;
        request.outputs = outputs.data();
        request.output_count = outputs.size();
        request.receipts = receipts.data();
        request.positive_ids = positive.data();
        request.positive_length = positive.size();
        request.negative_ids = negative.data();
        request.negative_length = negative.size();
        request.sigmas = sigmas.data();
        request.sigma_count = sigmas.size();
        request.width = 64;
        request.height = 64;
        request.guidance = 3.0f;
        request.skip_unconditional = -1;
        request.route = DenoiseRoute::environment;
        request.precision = precision;
        request.cache_delta = -1.0f;
        request.sampler = Sampler::euler;
        if (budget) {
            try {
                vf::moss::generate(request, *budget);
            } catch (const std::exception& e) {
                return e.what();
            }
            return {};
        }
        char error[512] = {};
        return vf_moss_generate(&request, error, sizeof(error)) == 0 ? "" : error;
    }
};

bool same_image(const std::string& label, const Output& actual, const Output& expected) {
    const auto png = read_file(expected.output);
    if (png.empty() || png != read_file(actual.output)) {
        std::fprintf(stderr, "%s: PNG mismatch\n", label.c_str());
        return false;
    }
    if (!actual.dump || !expected.dump) {
        return true;
    }
    const auto a = mx::load_safetensors(actual.dump).first;
    const auto e = mx::load_safetensors(expected.dump).first;
    for (const char* key : {"noise", "positive", "negative", "latent", "image"}) {
        if (!assert_bitwise_equal((label + " " + key).c_str(), a.at(key), e.at(key))) {
            return false;
        }
    }
    return true;
}

// `vf_moss_generate` must write the same PNG, latent and image for a queue as for single-image requests.
bool test_generate_queue_matches_single_images(const char* label, Precision precision) {
    GenerateFixture fixture(256, 5, precision);
    constexpr size_t count = 3;
    std::vector<Output> single;
    std::vector<Output> queue;
    for (size_t i = 0; i < count; ++i) {
        const auto n = std::to_string(i);
        single.push_back({fixture.path("single" + n + ".png"), nullptr,
                          fixture.path("single" + n + ".safetensors"), 42 + i});
        queue.push_back({fixture.path("queue" + n + ".png"), nullptr,
                         fixture.path("queue" + n + ".safetensors"), 42 + i});
    }
    const size_t bf16_steps = precision == Precision::auto_ ? fixture.sigmas.size() - 1 : 0;
    const auto valid = [&](const Receipt& receipt) {
        return receipt.full_steps == fixture.sigmas.size() - 1 && receipt.bf16_steps == bf16_steps
            && receipt.seconds > 0.0;
    };
    std::vector<Receipt> receipts;
    for (const auto& output : single) {
        const auto error = fixture.generate({output}, receipts);
        if (!error.empty() || !valid(receipts[0])) {
            std::fprintf(stderr, "%s: single image failed: %s\n", label, error.c_str());
            return false;
        }
    }
    const auto error = fixture.generate(queue, receipts);
    if (!error.empty() || !std::all_of(receipts.begin(), receipts.end(), valid)) {
        std::fprintf(stderr, "%s: queue failed: %s\n", label, error.c_str());
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        if (!same_image(label, queue[i], single[i])) {
            return false;
        }
    }
    return true;
}

// An image can read its noise from the dump of an earlier image, whether that file is missing or stale before
// the request.
bool test_generate_queue_reads_earlier_dump() {
    GenerateFixture fixture(256, 5, Precision::auto_);
    std::vector<Receipt> receipts;
    const auto pair = [&](const std::string& name) {
        const char* first_dump = fixture.path(name + "0.safetensors");
        return std::vector<Output>{
            {fixture.path(name + "0.png"), nullptr, first_dump, 42},
            {fixture.path(name + "1.png"), first_dump, fixture.path(name + "1.safetensors"), 43}};
    };
    const auto single = pair("single");
    for (const auto& output : single) {
        if (const auto error = fixture.generate({output}, receipts); !error.empty()) {
            std::fprintf(stderr, "dump chain: single image failed: %s\n", error.c_str());
            return false;
        }
    }
    for (const bool stale : {false, true}) {
        const std::string label = stale ? "dump_chain_stale" : "dump_chain_missing";
        const auto queue = pair(label);
        if (stale) {
            const auto old = mx::random::normal({1, 128, 4, 4}, mx::float32, mx::random::key(977));
            mx::save_safetensors(std::string(queue[0].dump), {{"noise", old}});
        }
        if (const auto error = fixture.generate(queue, receipts); !error.empty()) {
            std::fprintf(stderr, "%s: %s\n", label.c_str(), error.c_str());
            return false;
        }
        if (!same_image(label, queue[0], single[0]) || !same_image(label, queue[1], single[1])) {
            return false;
        }
    }
    return true;
}

// A queue whose paused images exceed the budget renders one image at a time, so its peak does not grow with the
// image count. Both orders write the same images.
bool test_generate_queue_respects_paused_budget() {
    GenerateFixture fixture(1024, 512, Precision::auto_);
    std::vector<Receipt> receipts;
    const Output reference{fixture.path("reference.png"), nullptr, fixture.path("reference.safetensors"), 42};
    if (const auto error = fixture.generate({reference}, receipts); !error.empty()) {
        std::fprintf(stderr, "paused budget: reference failed: %s\n", error.c_str());
        return false;
    }
    size_t paused = 0;
    {
        const auto dump = mx::load_safetensors(reference.dump).first;
        DenoiseOptions options{true, true, true, false, true};
        options.bf16_fused = true;
        MossModel model(load(fixture.dit), std::nullopt, fixture.vae, options, false, true);
        MossRun run(model, dump.at("positive"), &dump.at("negative"), dump.at("noise"), fixture.sigmas, 4, 4, 3.0f, -1,
                    true, false, false, 0, -1.0f, false, false, false);
        paused = run.paused_bytes(false);
    }

    // The second image has no noise file. Only the sequential order writes the first image before that error.
    for (const bool fits : {true, false}) {
        const auto name = std::string("order") + (fits ? "1" : "0");
        const std::vector<Output> outputs = {
            {fixture.path(name + "a.png"), nullptr, nullptr, 42},
            {fixture.path(name + "b.png"), fixture.path("absent.safetensors"), nullptr, 43}};
        const auto error = fixture.generate(outputs, receipts, 2 * paused - (fits ? 0 : 1));
        if (error.empty() || std::filesystem::exists(outputs[0].output) == fits) {
            std::fprintf(stderr, "paused budget: wrong order at the limit (fits=%d)\n", fits ? 1 : 0);
            return false;
        }
    }

    constexpr size_t long_count = 32;
    size_t peak[2] = {0, 0};
    std::vector<Output> images[2];
    for (const bool queued : {false, true}) {
        auto& outputs = images[queued ? 1 : 0];
        for (size_t i = 0; i < long_count; ++i) {
            outputs.push_back({fixture.path((queued ? "queue" : "sequential") + std::to_string(i) + ".png"),
                               nullptr, nullptr, 42 + i});
        }
        mx::synchronize();
        mx::clear_cache();
        mx::reset_peak_memory();
        const size_t needed = long_count * paused;
        if (const auto error = fixture.generate(outputs, receipts, queued ? needed : needed - 1); !error.empty()) {
            std::fprintf(stderr, "paused budget: long queue failed: %s\n", error.c_str());
            return false;
        }
        peak[queued ? 1 : 0] = mx::get_peak_memory();
    }
    std::printf("paused budget: %zu bytes per image, peak for %zu images: sequential %zu, queued %zu\n",
                paused, long_count, peak[0], peak[1]);
    if (peak[0] + long_count / 2 * paused > peak[1]) {
        std::fprintf(stderr, "paused budget: the sequential peak must not include the paused images\n");
        return false;
    }
    for (size_t i = 0; i < long_count; ++i) {
        if (!same_image("paused budget", images[0][i], images[1][i])) {
            return false;
        }
    }
    return same_image("paused budget reference", images[0][0], reference);
}

} // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    const std::vector<float> distill_sigmas = {1.0f, 0.91f, 0.717f, 0.024f, 0.0f};

    bool ok = true;
    ok = ok && test_advance_parity_case(
        "paired_12layer_advance6", 12, 256, 128, 512, 256, 128, true, 6, distill_sigmas);
    ok = ok && test_advance_parity_case(
        "sequential_12layer_advance6", 12, 256, 128, 512, 256, 128, false, 6, distill_sigmas);
    // Also exercise the stock hidden=3072 norm_residual kernel on a compact 2-layer model (<= 2.5 GiB).
    ok = ok && test_advance_parity_case(
        "paired_stock3072_2layer_advance1", 2, 3072, 128, 8192, 512, 128, true, 1, {1.0f, 0.5f, 0.0f}, false);
    ok = ok && test_queued_decode_matches_immediate_and_drops_dit("queued_decode_auto_bf16", true, false);
    ok = ok && test_queued_decode_matches_immediate_and_drops_dit("queued_decode_exact_fp32", false, true);
    ok = ok && test_queued_decode_replays_nonfinite_image();
    ok = ok && test_release_before_vae_decode();
    ok = ok && test_generate_queue_matches_single_images("generate_queue_auto", Precision::auto_);
    ok = ok && test_generate_queue_matches_single_images("generate_queue_exact", Precision::exact);
    ok = ok && test_generate_queue_reads_earlier_dump();
    ok = ok && test_generate_queue_respects_paused_budget();
    ok = ok && test_native_fp32_lora_fusion_and_restore();
    ok = ok && test_clip_decoded_image_flags_infinity_before_clip();
    ok = ok && test_pipe_stage_parity_and_chunking("pipe_stage_auto_bf16", ProjectionMode::bf16_fused);
    ok = ok && test_pipe_stage_parity_and_chunking("pipe_stage_exact_fp32", ProjectionMode::fp32);
    ok = ok && test_pipe_stage_peak_memory_drop("pipe_stage_peak_auto_bf16", ProjectionMode::bf16_fused);
    ok = ok && test_pipe_stage_peak_memory_drop("pipe_stage_peak_exact_fp32", ProjectionMode::fp32);
    ok = ok && test_pipe_stage_cpu_fallback();
    ok = ok && test_advance_exception_invalidates_cursor();

    if (!ok) {
        return 1;
    }
    std::printf("ALL native_moss_advance_parity checks PASSED\n");
    return 0;
}
