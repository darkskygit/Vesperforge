// Build on Apple silicon with MLX 0.32.5:
//   c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/native_moss_advance_parity.cpp native/moss_dit.cpp native/moss_vae.cpp \
//     native/image_projection.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework Metal -framework Foundation -framework Accelerate \
//     -o target/native_moss_advance_parity

#include "moss_dit.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <vector>

namespace mx = mlx::core;
using namespace vf;
using namespace vf::moss;

namespace {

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
    ok = ok && test_native_fp32_lora_fusion_and_restore();
    ok = ok && test_clip_decoded_image_flags_infinity_before_clip();

    if (!ok) {
        return 1;
    }
    std::printf("ALL native_moss_advance_parity checks PASSED\n");
    return 0;
}
