// Synthetic parity suite for the collapsed T=1 z16 AutoencoderKLQwenImage decoder.
//
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_image_vae_qwen16.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" \
//     -lmlx -lobjc -o target/native_image_vae_qwen16
//   target/native_image_vae_qwen16

#include "../native/image_vae_qwen16.cpp"

#include <mlx/primitives.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <set>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

using namespace vf;
using namespace vf::image_vae16;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    } else {
        std::printf("PASS %s\n", what);
    }
}

Array rand_tensor(mx::Shape shape, uint32_t& seed, mx::Dtype dtype, float scale = 0.08f) {
    auto arr = mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed++));
    return dtype == mx::float32 ? arr : mx::astype(arr, dtype);
}

Array rand_gamma(int c, uint32_t& seed, mx::Dtype dtype, mx::Shape shape) {
    auto arr = 1.0f + mx::random::normal({c}, mx::float32, 0.0f, 0.1f, mx::random::key(seed++));
    if (dtype != mx::float32) {
        arr = mx::astype(arr, dtype);
    }
    return mx::reshape(arr, shape);
}

struct DualSchemaMap {
    std::unordered_map<std::string, Array> diffusers;
    std::unordered_map<std::string, Array> wan;
};

void add_pair(DualSchemaMap& m, const std::string& dkey, const std::string& wkey, const Array& val) {
    m.diffusers.emplace(dkey, val);
    m.wan.emplace(wkey, val);
}

void add_resblock(DualSchemaMap& m, const std::string& dpre, const std::string& wpre,
                  int ic, int oc, uint32_t& seed, mx::Dtype dtype) {
    add_pair(m, dpre + ".norm1.gamma", wpre + ".residual.0.gamma",
             rand_gamma(ic, seed, dtype, {ic, 1, 1, 1}));
    add_pair(m, dpre + ".conv1.weight", wpre + ".residual.2.weight",
             rand_tensor({oc, ic, 3, 3, 3}, seed, dtype));
    add_pair(m, dpre + ".conv1.bias", wpre + ".residual.2.bias",
             rand_tensor({oc}, seed, dtype, 0.03f));
    add_pair(m, dpre + ".norm2.gamma", wpre + ".residual.3.gamma",
             rand_gamma(oc, seed, dtype, {oc, 1, 1, 1}));
    add_pair(m, dpre + ".conv2.weight", wpre + ".residual.6.weight",
             rand_tensor({oc, oc, 3, 3, 3}, seed, dtype));
    add_pair(m, dpre + ".conv2.bias", wpre + ".residual.6.bias",
             rand_tensor({oc}, seed, dtype, 0.03f));
    if (ic != oc) {
        add_pair(m, dpre + ".conv_shortcut.weight", wpre + ".shortcut.weight",
                 rand_tensor({oc, ic, 1, 1, 1}, seed, dtype));
        add_pair(m, dpre + ".conv_shortcut.bias", wpre + ".shortcut.bias",
                 rand_tensor({oc}, seed, dtype, 0.03f));
    }
}

DualSchemaMap build_synthetic_vae_maps(const Qwen16VaeConfig& cfg, uint32_t seed, mx::Dtype dtype) {
    DualSchemaMap m;
    std::vector<int> mults = {
        cfg.dim_mult[3], cfg.dim_mult[3], cfg.dim_mult[2], cfg.dim_mult[1], cfg.dim_mult[0]};
    const int d0 = cfg.base_dim * cfg.dim_mult[3];

    // Encoder and quant_conv tensors should be cleanly skipped on load.
    add_pair(m, "encoder.conv_in.weight", "encoder.conv1.weight",
             rand_tensor({cfg.base_dim, 3, 3, 3, 3}, seed, dtype));
    add_pair(m, "quant_conv.weight", "conv1.weight",
             rand_tensor({cfg.z_dim * 2, cfg.z_dim * 2, 1, 1, 1}, seed, dtype));

    add_pair(m, "post_quant_conv.weight", "conv2.weight",
             rand_tensor({cfg.z_dim, cfg.z_dim, 1, 1, 1}, seed, dtype));
    add_pair(m, "post_quant_conv.bias", "conv2.bias",
             rand_tensor({cfg.z_dim}, seed, dtype, 0.03f));

    add_pair(m, "decoder.conv_in.weight", "decoder.conv1.weight",
             rand_tensor({d0, cfg.z_dim, 3, 3, 3}, seed, dtype));
    add_pair(m, "decoder.conv_in.bias", "decoder.conv1.bias",
             rand_tensor({d0}, seed, dtype, 0.03f));

    add_resblock(m, "decoder.mid_block.resnets.0", "decoder.middle.0", d0, d0, seed, dtype);
    add_pair(m, "decoder.mid_block.attentions.0.norm.gamma", "decoder.middle.1.norm.gamma",
             rand_gamma(d0, seed, dtype, {d0, 1, 1}));
    add_pair(m, "decoder.mid_block.attentions.0.to_qkv.weight", "decoder.middle.1.to_qkv.weight",
             rand_tensor({3 * d0, d0, 1, 1}, seed, dtype));
    add_pair(m, "decoder.mid_block.attentions.0.to_qkv.bias", "decoder.middle.1.to_qkv.bias",
             rand_tensor({3 * d0}, seed, dtype, 0.03f));
    add_pair(m, "decoder.mid_block.attentions.0.proj.weight", "decoder.middle.1.proj.weight",
             rand_tensor({d0, d0, 1, 1}, seed, dtype));
    add_pair(m, "decoder.mid_block.attentions.0.proj.bias", "decoder.middle.1.proj.bias",
             rand_tensor({d0}, seed, dtype, 0.03f));
    add_resblock(m, "decoder.mid_block.resnets.1", "decoder.middle.2", d0, d0, seed, dtype);

    const std::array<bool, 3> temporal_up = {true, true, false};
    int flat_idx = 0;
    for (int b = 0; b < 4; ++b) {
        int in_c = cfg.base_dim * mults[static_cast<size_t>(b)];
        if (b > 0) {
            in_c /= 2;
        }
        const int out_c = cfg.base_dim * mults[static_cast<size_t>(b + 1)];
        for (int r = 0; r <= cfg.num_res_blocks; ++r) {
            const int r_in = (r == 0) ? in_c : out_c;
            add_resblock(m,
                         "decoder.up_blocks." + std::to_string(b) + ".resnets." + std::to_string(r),
                         "decoder.upsamples." + std::to_string(flat_idx++),
                         r_in, out_c, seed, dtype);
        }
        if (b < 3) {
            const std::string dup = "decoder.up_blocks." + std::to_string(b) + ".upsamplers.0";
            const std::string wup = "decoder.upsamples." + std::to_string(flat_idx++);
            add_pair(m, dup + ".resample.1.weight", wup + ".resample.1.weight",
                     rand_tensor({out_c / 2, out_c, 3, 3}, seed, dtype));
            add_pair(m, dup + ".resample.1.bias", wup + ".resample.1.bias",
                     rand_tensor({out_c / 2}, seed, dtype, 0.03f));
            if (temporal_up[static_cast<size_t>(b)]) {
                add_pair(m, dup + ".time_conv.weight", wup + ".time_conv.weight",
                         rand_tensor({out_c * 2, out_c, 3, 1, 1}, seed, dtype));
                add_pair(m, dup + ".time_conv.bias", wup + ".time_conv.bias",
                         rand_tensor({out_c * 2}, seed, dtype, 0.03f));
            }
        }
    }

    const int final_c = cfg.base_dim * mults[4];
    add_pair(m, "decoder.norm_out.gamma", "decoder.head.0.gamma",
             rand_gamma(final_c, seed, dtype, {final_c, 1, 1, 1}));
    add_pair(m, "decoder.conv_out.weight", "decoder.head.2.weight",
             rand_tensor({3, final_c, 3, 3, 3}, seed, dtype));
    add_pair(m, "decoder.conv_out.bias", "decoder.head.2.bias",
             rand_tensor({3}, seed, dtype, 0.03f));
    return m;
}

Array ref_causal_conv3d_nchw_t1(const Array& x_nchw, const std::unordered_map<std::string, Array>& w,
                                const std::string& prefix, int pad_hw) {
    const auto& wt = w.at(prefix + ".weight");
    const int kt = wt.shape(2);
    // Input as NDHWC [B, T=1, H, W, C].
    const int b = x_nchw.shape(0);
    const int c = x_nchw.shape(1);
    const int h = x_nchw.shape(2);
    const int width = x_nchw.shape(3);
    auto x_ndhwc = mx::expand_dims(mx::transpose(x_nchw, {0, 2, 3, 1}), 1);
    const int front_t = kt == 3 ? 2 : 0;
    if (front_t > 0 || pad_hw > 0) {
        x_ndhwc = mx::pad(x_ndhwc, {{0, 0}, {front_t, 0}, {pad_hw, pad_hw}, {pad_hw, pad_hw}, {0, 0}});
    }
    const auto wt_odhwc = mx::transpose(wt, {0, 2, 3, 4, 1});
    auto y = mx::conv3d(x_ndhwc, wt_odhwc, {1, 1, 1}, {0, 0, 0});
    if (w.contains(prefix + ".bias")) {
        y = y + w.at(prefix + ".bias");
    }
    (void)c;
    (void)b;
    (void)h;
    (void)width;
    return mx::transpose(mx::squeeze(y, 1), {0, 3, 1, 2});
}

Array ref_conv2d_nchw(const Array& x_nchw, const std::unordered_map<std::string, Array>& w,
                      const std::string& prefix, int pad_hw) {
    const auto& wt = w.at(prefix + ".weight");
    auto x_nhwc = mx::transpose(x_nchw, {0, 2, 3, 1});
    auto y = mx::conv2d(x_nhwc, mx::transpose(wt, {0, 2, 3, 1}), {1, 1}, {pad_hw, pad_hw});
    if (w.contains(prefix + ".bias")) {
        y = y + w.at(prefix + ".bias");
    }
    return mx::transpose(y, {0, 3, 1, 2});
}

Array ref_rms_norm_nchw(const Array& x_nchw, const std::unordered_map<std::string, Array>& w,
                        const std::string& gamma_key) {
    const auto g = mx::reshape(w.at(gamma_key), {w.at(gamma_key).shape(0)});
    const auto nhwc = mx::transpose(x_nchw, {0, 2, 3, 1});
    const auto normed = mx::fast::rms_norm(nhwc, g, 1e-12f);
    return mx::transpose(normed, {0, 3, 1, 2});
}

Array ref_silu(const Array& x) {
    return x * mx::sigmoid(x);
}

bool same_bits(const Array& a, const Array& b) {
    return a.shape() == b.shape() && a.dtype() == b.dtype() &&
           std::memcmp(a.data<uint8_t>(), b.data<uint8_t>(), a.nbytes()) == 0;
}

Array silu_input(int width, mx::Dtype dtype) {
    const mx::Shape shape{1, 5, 7, width};
    constexpr std::array<uint32_t, 8> bits{
        0x80000000, 0x00000000, 0x7fc01234, 0xffc03567, 0xbf800000, 0x40000000, 0x3e9abcde, 0xc0ab1234,
    };
    std::vector<uint32_t> words(5 * 7 * width);
    for (size_t i = 0; i < words.size(); ++i) {
        words[i] = bits[i % bits.size()];
    }
    if (dtype == mx::float32) {
        return mx::view(Array(words.data(), shape, mx::uint32), dtype);
    }
    std::vector<uint16_t> halves(words.size());
    std::transform(words.begin(), words.end(), halves.begin(),
                   [](uint32_t value) { return static_cast<uint16_t>(value >> 16); });
    return mx::view(Array(halves.data(), shape, mx::uint16), dtype);
}

bool test_silu_device_switch() {
    for (const auto dtype : {mx::float32, mx::bfloat16}) {
        for (const auto device : {mx::Device::gpu, mx::Device::cpu, mx::Device::gpu}) {
            mx::set_default_device(device);
            const auto input = silu_input(96, dtype);
            const auto stock = ref_silu(input);
            const auto actual = silu(input);
            if (device == mx::Device::cpu &&
                (!actual.has_primitive() || std::string_view(actual.primitive().name()) != stock.primitive().name())) {
                std::fputs("CPU SiLU must use the unfused graph\n", stderr);
                return false;
            }
            mx::eval(stock, actual);
            mx::synchronize();
            if (!same_bits(stock, actual)) {
                std::fprintf(stderr, "SiLU differs from stock after switching to %s for %s\n",
                             device == mx::Device::gpu ? "GPU" : "CPU", dtype == mx::float32 ? "FP32" : "BF16");
                return false;
            }
        }
        std::printf("SiLU GPU to CPU to GPU matches same-device stock at 0 ULP for %s\n",
                    dtype == mx::float32 ? "FP32" : "BF16");
    }
    return true;
}

bool test_silu_parity_and_reuse() {
    for (const auto dtype : {mx::float32, mx::bfloat16}) {
        for (int width : {96, 65}) {
            const auto input = silu_input(width, dtype);
            const auto stock = ref_silu(input);
            mx::eval(input, stock);
            mx::synchronize();
            mx::clear_cache();
            std::array<std::uintptr_t, 4> addresses{};
            {
                std::vector<Array> buffers;
                for (auto& address : addresses) {
                    auto buffer = mx::allocator::malloc(input.nbytes());
                    auto* data = buffer.buffer().raw_ptr();
                    if (dtype == mx::float32) {
                        std::fill_n(static_cast<uint32_t*>(data), input.size(), uint32_t{0x7fc05173});
                    } else {
                        std::fill_n(static_cast<uint16_t*>(data), input.size(), uint16_t{0x7fd1});
                    }
                    address = reinterpret_cast<std::uintptr_t>(data);
                    buffers.emplace_back(std::move(buffer), input.shape(), dtype);
                }
            }
            const auto bits = dtype == mx::float32 ? mx::uint32 : mx::uint16;
            const auto other = mx::bitwise_xor(mx::view(input, bits), Array(1, bits));
            const auto actual = silu(input);
            mx::eval(actual, other);
            const auto address = reinterpret_cast<std::uintptr_t>(actual.data<uint8_t>());
            check(std::find(addresses.begin(), addresses.end(), address) != addresses.end(),
                  "silu_reuses_nan_poisoned_output");
            check(same_bits(stock, actual), "silu_matches_stock_bits_for_signed_zero_and_qnan");
            const auto pristine = silu_input(width, dtype);
            const auto other_stock = mx::bitwise_xor(mx::view(pristine, bits), Array(1, bits));
            mx::eval(pristine, other_stock);
            check(same_bits(input, pristine) && same_bits(other, other_stock),
                  "silu_preserves_input_with_multiple_consumers");

            const mx::Shape rms_shape = width == 96 ? mx::Shape{1, 257, 257, width} : input.shape();
            const auto x = mx::astype(mx::random::normal(rms_shape, mx::float32, mx::random::key(38)), dtype);
            const auto gamma = mx::ones({width}, dtype);
            const auto rms_stock = ref_silu(mx::fast::rms_norm(x, gamma, 1e-12f));
            mx::eval(rms_stock);
            mx::synchronize();
            mx::clear_cache();
            // Materialize the candidate's independent RMS output before testing its last use.
            auto normed = mx::fast::rms_norm(x, gamma, 1e-12f);
            mx::eval(normed);
            mx::synchronize();
            const auto norm_address = reinterpret_cast<std::uintptr_t>(normed.data<uint8_t>());
            const auto donated = silu(normed);
            normed = Array(0.0f);
            mx::eval(donated);
            const bool reused = reinterpret_cast<std::uintptr_t>(donated.data<uint8_t>()) == norm_address;
            std::printf("SiLU RMS output %s width %d reused=%d\n", dtype == mx::float32 ? "FP32" : "BF16",
                        width, reused);
            if (!same_bits(rms_stock, donated)) {
                const auto* old_bits = rms_stock.data<uint8_t>();
                const auto* new_bits = donated.data<uint8_t>();
                for (size_t i = 0; i < donated.size(); ++i) {
                    const auto offset = i * donated.itemsize();
                    if (std::memcmp(old_bits + offset, new_bits + offset, donated.itemsize()) != 0) {
                        uint32_t old_word = 0;
                        uint32_t new_word = 0;
                        std::memcpy(&old_word, old_bits + offset, donated.itemsize());
                        std::memcpy(&new_word, new_bits + offset, donated.itemsize());
                        std::fprintf(stderr, "SiLU RMS bit mismatch at %zu: %08x != %08x\n", i, old_word, new_word);
                        break;
                    }
                }
                return false;
            }
            check(true, "silu_matches_stock_rms_output_bits");
            if (width == 96) {
                check(reused, "silu_reuses_unique_rms_output");
            }
        }
    }
    return true;
}

void test_silu_peak_memory() {
    constexpr int channels = 96;
    for (const auto dtype : {mx::float32, mx::bfloat16}) {
        const auto input = mx::astype(mx::random::normal({1, 257, 257, channels}, mx::float32,
                                                        mx::random::key(19)), dtype);
        const auto gamma = mx::ones({channels}, dtype);
        mx::eval(input, gamma);
        const auto peak = [&](bool fused) {
            const auto run = [&] {
                const auto normed = mx::fast::rms_norm(input, gamma, 1e-12f);
                return fused ? silu(normed) : ref_silu(normed);
            };
            mx::eval(run());
            mx::synchronize();
            mx::clear_cache();
            const auto active = mx::get_active_memory();
            mx::reset_peak_memory();
            mx::eval(run());
            mx::synchronize();
            return mx::get_peak_memory() - active;
        };
        const auto stock = peak(false);
        const auto fused = peak(true);
        std::printf("RMSNorm SiLU MLX peak above live input: %zu -> %zu bytes\n", stock, fused);
        check(stock >= fused + input.nbytes() / 2, "silu_reduces_peak_by_half_an_activation");
    }
    mx::clear_cache();
}

Array ref_resblock_3d(const Array& x, const std::unordered_map<std::string, Array>& w,
                      const std::string& prefix) {
    const std::string sc = prefix + ".conv_shortcut";
    const Array res = w.contains(sc + ".weight") ? ref_causal_conv3d_nchw_t1(x, w, sc, 0) : x;
    auto h = ref_silu(ref_rms_norm_nchw(x, w, prefix + ".norm1.gamma"));
    h = ref_causal_conv3d_nchw_t1(h, w, prefix + ".conv1", 1);
    h = ref_silu(ref_rms_norm_nchw(h, w, prefix + ".norm2.gamma"));
    h = ref_causal_conv3d_nchw_t1(h, w, prefix + ".conv2", 1);
    return h + res;
}

Array ref_decode_3d_causal(const std::unordered_map<std::string, Array>& w, const Array& latent_nchw,
                           const Qwen16VaeConfig& cfg) {
    const auto dtype = w.at("post_quant_conv.weight").dtype();
    const Array std_arr(cfg.latents_std.data(), {1, cfg.z_dim, 1, 1}, mx::float32);
    const Array mean_arr(cfg.latents_mean.data(), {1, cfg.z_dim, 1, 1}, mx::float32);
    auto z = mx::astype(latent_nchw, mx::float32) * std_arr + mean_arr;
    if (z.dtype() != dtype) {
        z = mx::astype(z, dtype);
    }

    auto x = ref_causal_conv3d_nchw_t1(z, w, "post_quant_conv", 0);
    x = ref_causal_conv3d_nchw_t1(x, w, "decoder.conv_in", 1);
    x = ref_resblock_3d(x, w, "decoder.mid_block.resnets.0");

    // Mid attention in NCHW.
    {
        const int b = x.shape(0);
        const int c = x.shape(1);
        const int h = x.shape(2);
        const int width = x.shape(3);
        const int n = h * width;
        const auto normed = ref_rms_norm_nchw(x, w, "decoder.mid_block.attentions.0.norm.gamma");
        const auto qkv = ref_conv2d_nchw(normed, w, "decoder.mid_block.attentions.0.to_qkv", 0);
        const auto qkv_seq = mx::transpose(mx::reshape(qkv, {b, 1, 3 * c, n}), {0, 1, 3, 2});
        const auto q = mx::slice(qkv_seq, {0, 0, 0, 0}, {b, 1, n, c});
        const auto k = mx::slice(qkv_seq, {0, 0, 0, c}, {b, 1, n, 2 * c});
        const auto v = mx::slice(qkv_seq, {0, 0, 0, 2 * c}, {b, 1, n, 3 * c});
        const auto attn = mx::fast::scaled_dot_product_attention(
            q, k, v, 1.0f / std::sqrt(static_cast<float>(c)), -1, "");
        const auto attn_nchw = mx::reshape(mx::transpose(attn, {0, 1, 3, 2}), {b, c, h, width});
        x = x + ref_conv2d_nchw(attn_nchw, w, "decoder.mid_block.attentions.0.proj", 0);
    }

    x = ref_resblock_3d(x, w, "decoder.mid_block.resnets.1");

    for (int b = 0; b < 4; ++b) {
        const std::string up = "decoder.up_blocks." + std::to_string(b);
        for (int r = 0; r <= cfg.num_res_blocks; ++r) {
            x = ref_resblock_3d(x, w, up + ".resnets." + std::to_string(r));
        }
        if (b < 3) {
            x = mx::repeat(mx::repeat(x, 2, 2), 2, 3);
            x = ref_conv2d_nchw(x, w, up + ".upsamplers.0.resample.1", 1);
        }
    }
    x = ref_silu(ref_rms_norm_nchw(x, w, "decoder.norm_out.gamma"));
    x = ref_causal_conv3d_nchw_t1(x, w, "decoder.conv_out", 1);
    mx::eval(x);
    return x;
}

void test_t1_collapse_and_dual_schema(mx::Dtype dtype, const char* tag) {
    Qwen16VaeConfig cfg;
    cfg.base_dim = 8;
    cfg.z_dim = 16;
    cfg.tile_size = 0;
    for (int i = 0; i < 16; ++i) {
        cfg.latents_mean[static_cast<size_t>(i)] = -0.3f + 0.05f * static_cast<float>(i);
        cfg.latents_std[static_cast<size_t>(i)] = 1.2f + 0.1f * static_cast<float>(i);
    }

    const DualSchemaMap maps = build_synthetic_vae_maps(cfg, 1234, dtype);
    Weights raw_diff;
    raw_diff.tensors = maps.diffusers;
    Weights raw_wan;
    raw_wan.tensors = maps.wan;

    const auto tmp_path = std::filesystem::temp_directory_path() /
        ("vf_test_qwen16_vae_" + std::string(tag) + "_" + std::to_string(static_cast<long>(getpid())) + ".safetensors");
    mx::save_safetensors(tmp_path.string(), maps.wan);
    const Qwen16VaeWeights vae_wan_file = load_qwen16_vae(tmp_path, cfg);
    std::filesystem::remove(tmp_path);

    const Qwen16VaeWeights vae_diff = load_qwen16_vae_from_weights(raw_diff, cfg);
    const Qwen16VaeWeights vae_wan_mem = load_qwen16_vae_from_weights(raw_wan, cfg);

    check(!vae_diff.weights.has("encoder.conv_in.weight"), "skip_encoder_diff");
    check(!vae_wan_file.weights.has("encoder.conv1.weight"), "skip_encoder_wan");
    check(!vae_diff.weights.has("decoder.up_blocks.0.upsamplers.0.time_conv.weight"), "skip_time_conv_diff");
    check(!vae_wan_file.weights.has("decoder.up_blocks.0.upsamplers.0.time_conv.weight"), "skip_time_conv_wan");
    check(vae_diff.weights.get("decoder.conv_in.weight").ndim() == 4, "conv_in_collapsed_to_4d");

    // Non-square 3x5 latent -> 24x40 output.
    const auto latent = mx::random::normal({1, 16, 3, 5}, mx::float32, 0.0f, 1.0f, mx::random::key(99));
    const uint64_t bias_norm_hits = qwen16_bias_rms_norm_silu_hits();
    const auto out_diff = decode_qwen16_latent(vae_diff, latent);
    const uint64_t decode_hits = qwen16_bias_rms_norm_silu_hits() - bias_norm_hits;
    check(dtype == mx::bfloat16 ? decode_hits > 0 : decode_hits == 0,
          "full_decode_uses_fused_bias_rms_norm_silu_only_for_bf16");
    const auto out_wan = decode_qwen16_latent(vae_wan_file, latent);
    const auto out_wan_mem = decode_qwen16_latent(vae_wan_mem, latent);
    const auto ref_3d = ref_decode_3d_causal(maps.diffusers, latent, cfg);
    mx::eval(out_diff, out_wan, out_wan_mem, ref_3d);

    check(out_diff.dtype() == dtype, "preserves_weight_dtype");
    check(out_diff.shape(2) == 24 && out_diff.shape(3) == 40, "non_square_3x5_output_24x40");

    const mx::Dtype view_type = (dtype == mx::float32) ? mx::uint32 : mx::uint16;
    const bool collapse_0ulp = mx::array_equal(
        mx::view(out_diff, view_type), mx::view(ref_3d, view_type)).item<bool>();
    const bool schema_0ulp = mx::array_equal(
        mx::view(out_diff, view_type), mx::view(out_wan, view_type)).item<bool>();
    const bool file_mem_0ulp = mx::array_equal(
        mx::view(out_wan, view_type), mx::view(out_wan_mem, view_type)).item<bool>();

    check(collapse_0ulp, "t1_2d_collapse_matches_3d_causal_conv3d_at_0_ulp");
    check(schema_0ulp, "diffusers_vs_wan_schema_0_ulp");
    check(file_mem_0ulp, "wan_file_vs_memory_0_ulp");
}

void test_large_resblocks_match_lazy_decode() {
    Qwen16VaeConfig cfg;
    cfg.base_dim = 8;
    cfg.tile_size = 0;
    Weights raw;
    raw.tensors = build_synthetic_vae_maps(cfg, 908, mx::float32).diffusers;
    const auto vae = load_qwen16_vae_from_weights(raw, cfg);
    uint32_t seed = 909;
    const auto latent = rand_tensor({1, 16, 65, 67}, seed, mx::float32);
    const auto staged = decode_qwen16_latent(vae, latent);
    const auto lazy = ref_decode_3d_causal(raw.tensors, latent, cfg);
    check(mx::array_equal(mx::view(mx::contiguous(staged), mx::uint32),
                          mx::view(mx::contiguous(lazy), mx::uint32)).item<bool>(),
          "large_resblock_evaluation_matches_lazy_decode_0_ulp");
}

void test_fail_closed_and_conv_norm_out_alias() {
    Qwen16VaeConfig cfg;
    cfg.base_dim = 4;
    DualSchemaMap maps = build_synthetic_vae_maps(cfg, 55, mx::float32);

    // Verify conv_norm_out alias works cleanly.
    Weights alias_raw;
    alias_raw.tensors = maps.diffusers;
    auto norm_w = alias_raw.tensors.at("decoder.norm_out.gamma");
    alias_raw.tensors.erase("decoder.norm_out.gamma");
    alias_raw.tensors.emplace("decoder.conv_norm_out.gamma", norm_w);
    const auto loaded_alias = load_qwen16_vae_from_weights(alias_raw, cfg);
    check(loaded_alias.weights.has("decoder.norm_out.gamma"), "conv_norm_out_alias_accepted");

    // Verify unknown non-encoder, non-time_conv key throws.
    Weights bad_raw;
    bad_raw.tensors = maps.diffusers;
    bad_raw.tensors.emplace("decoder.unexpected_mystery.weight",
                            mx::zeros({4, 4}, mx::float32));
    bool threw = false;
    try {
        (void)load_qwen16_vae_from_weights(bad_raw, cfg);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "unknown_key_fails_closed");
}

void test_tiled_256_consistency_and_rgb8() {
    Qwen16VaeConfig cfg_tiled;
    cfg_tiled.base_dim = 4;
    cfg_tiled.tile_size = 256;
    cfg_tiled.tile_overlap = 64;

    const DualSchemaMap maps = build_synthetic_vae_maps(cfg_tiled, 777, mx::bfloat16);
    Weights raw;
    raw.tensors = maps.diffusers;
    const auto vae_tiled = load_qwen16_vae_from_weights(raw, cfg_tiled);

    auto cfg_untiled = cfg_tiled;
    cfg_untiled.tile_size = 0;
    const auto vae_untiled = load_qwen16_vae_from_weights(raw, cfg_untiled);

    // 35x37 latent -> 280x296 px, exercises 2x2 tiled-256 with 64px overlap.
    const auto latent = mx::random::normal({1, 16, 35, 37}, mx::float32, 0.0f, 1.0f, mx::random::key(314));
    const auto out_tiled = decode_qwen16_latent(vae_tiled, latent);
    const auto out_untiled = decode_qwen16_latent(vae_untiled, latent);
    const auto rgb8 = decode_qwen16_rgb8(vae_tiled, latent);
    mx::eval(out_tiled, out_untiled, rgb8);

    check(out_tiled.shape(2) == 280 && out_tiled.shape(3) == 296, "tiled_256_shape_280x296");
    check(mx::all(mx::isfinite(out_tiled)).item<bool>(), "tiled_256_latent_finite");
    check(rgb8.dtype() == mx::uint8 && rgb8.shape(0) == 280 && rgb8.shape(1) == 296 && rgb8.shape(2) == 3,
          "rgb8_shape_and_dtype");

    // Verify rgb8 conversion matches independent host formula bit-for-bit on decoded float output.
    const auto out_f32 = mx::contiguous(mx::transpose(mx::squeeze(mx::astype(out_tiled, mx::float32), 0), {1, 2, 0}));
    const auto rgb8_host = mx::contiguous(rgb8);
    mx::eval(out_f32, rgb8_host);
    const float* src = out_f32.data<float>();
    const uint8_t* dst = rgb8_host.data<uint8_t>();
    const size_t n = static_cast<size_t>(280) * 296 * 3;
    int rgb_mismatches = 0;
    for (size_t i = 0; i < n; ++i) {
        const float v = std::clamp((src[i] + 1.0f) * 0.5f, 0.0f, 1.0f);
        const uint8_t ref = static_cast<uint8_t>(v * 255.0f + 0.5f);
        if (dst[i] != ref) {
            ++rgb_mismatches;
        }
    }
    check(rgb_mismatches == 0, "rgb8_gpu_matches_reference_0_ulp");

    // Verify Tiled-256 stitching reproduces explicit per-tile decoding + linear feathering at 0-ULP.
    {
        auto cfg_tile_off = cfg_tiled;
        cfg_tile_off.tile_size = 0;
        const auto vae_single = load_qwen16_vae_from_weights(raw, cfg_tile_off);

        const int stride_lat = 24;
        const int tile_lat = 32;
        const int stride_px = 192;
        const int overlap_px = 64;
        std::vector<std::vector<Array>> ref_rows;
        for (int i = 0; i < 35; i += stride_lat) {
            const int i_end = std::min(i + tile_lat, 35);
            std::vector<Array> row;
            for (int j = 0; j < 37; j += stride_lat) {
                const int j_end = std::min(j + tile_lat, 37);
                const auto tz = mx::slice(latent, {0, 0, i, j}, {1, 16, i_end, j_end});
                auto dec = decode_qwen16_latent(vae_single, tz);
                mx::eval(dec);
                row.push_back(std::move(dec));
                if (j_end == 37) break;
            }
            ref_rows.push_back(std::move(row));
            if (i_end == 35) break;
        }
        auto blend_axis_ref = [](const Array& a, const Array& b, int ov, int axis) {
            const int ext = std::min({a.shape(axis), b.shape(axis), ov});
            std::vector<float> wa(static_cast<size_t>(ext)), wb(static_cast<size_t>(ext));
            for (int k = 0; k < ext; ++k) {
                const float t = static_cast<float>(k) / static_cast<float>(ext);
                wa[static_cast<size_t>(k)] = 1.0f - t;
                wb[static_cast<size_t>(k)] = t;
            }
            const mx::Shape ws = axis == 2 ? mx::Shape{1, 1, ext, 1} : mx::Shape{1, 1, 1, ext};
            const auto sa = axis == 2 ? mx::slice(a, {0, 0, a.shape(2) - ext, 0}, a.shape())
                                      : mx::slice(a, {0, 0, 0, a.shape(3) - ext}, a.shape());
            const auto sb = axis == 2 ? mx::slice(b, {0, 0, 0, 0}, {1, 3, ext, b.shape(3)})
                                      : mx::slice(b, {0, 0, 0, 0}, {1, 3, b.shape(2), ext});
            auto bl = mx::astype(mx::astype(sa, mx::float32) * Array(wa.data(), ws, mx::float32) +
                                 mx::astype(sb, mx::float32) * Array(wb.data(), ws, mx::float32),
                                 b.dtype());
            if (ext == b.shape(axis)) {
                return bl;
            }
            const auto rest = axis == 2 ? mx::slice(b, {0, 0, ext, 0}, b.shape())
                                        : mx::slice(b, {0, 0, 0, ext}, b.shape());
            return mx::concatenate({bl, rest}, axis);
        };
        std::vector<Array> r_rows;
        for (size_t i = 0; i < ref_rows.size(); ++i) {
            const bool last_row = (i + 1 == ref_rows.size());
            std::vector<Array> r_cols;
            for (size_t j = 0; j < ref_rows[i].size(); ++j) {
                const bool last_col = (j + 1 == ref_rows[i].size());
                Array t = ref_rows[i][j];
                if (i > 0) t = blend_axis_ref(ref_rows[i - 1][j], t, overlap_px, 2);
                if (j > 0) t = blend_axis_ref(ref_rows[i][j - 1], t, overlap_px, 3);
                ref_rows[i][j] = t;
                const int kh = last_row ? t.shape(2) : std::min(t.shape(2), stride_px);
                const int kw = last_col ? t.shape(3) : std::min(t.shape(3), stride_px);
                r_cols.push_back(mx::slice(t, {0, 0, 0, 0}, {1, 3, kh, kw}));
            }
            r_rows.push_back(mx::concatenate(r_cols, 3));
        }
        const auto ref_stitched = mx::concatenate(r_rows, 2);
        mx::eval(ref_stitched);
        const bool stitch_0ulp = mx::array_equal(
            mx::view(out_tiled, mx::uint16), mx::view(ref_stitched, mx::uint16)).item<bool>();
        check(stitch_0ulp, "tiled_256_stitch_matches_reference_0_ulp");
    }

    // Verify QwenImageRMS_norm channel-only normalization has zero global-stats drift outside
    // the Conv receptive field (interior [0..64, 0..64] of 280x296 when attention proj is zeroed).
    DualSchemaMap local_maps = build_synthetic_vae_maps(cfg_tiled, 888, mx::float32);
    local_maps.diffusers.insert_or_assign("decoder.mid_block.attentions.0.proj.weight",
                                          mx::zeros({16, 16, 1, 1}, mx::float32));
    local_maps.diffusers.insert_or_assign("decoder.mid_block.attentions.0.proj.bias",
                                          mx::zeros({16}, mx::float32));
    Weights local_raw;
    local_raw.tensors = local_maps.diffusers;

    Qwen16VaeConfig local_untiled_cfg = cfg_tiled;
    local_untiled_cfg.tile_size = 0;

    const auto vae_lt = load_qwen16_vae_from_weights(local_raw, cfg_tiled);
    const auto vae_lu = load_qwen16_vae_from_weights(local_raw, local_untiled_cfg);
    const auto lt_out = decode_qwen16_latent(vae_lt, latent);
    const auto lu_out = decode_qwen16_latent(vae_lu, latent);
    mx::eval(lt_out, lu_out);

    const auto diff = mx::abs(lt_out - lu_out);
    const float max_interior_diff = mx::max(
        mx::slice(diff, {0, 0, 0, 0}, {1, 3, 64, 64})).item<float>();
    std::printf("tiled_256_local max_interior_diff=%.3e\n", max_interior_diff);
    check(max_interior_diff < 1e-5f, "tiled_256_interior_matches_untiled_rmsnorm_seam_free");
    check(mx::all(mx::isfinite(lt_out)).item<bool>(), "tiled_local_finite");

    // Verify zero tail-sliver regression on 50x50 latent (400x400 px) where naive
    // stepping without break on i_end==h_lat would spawn a 2-latent (16px) tail sliver.
    const auto lat_400 = mx::random::normal({1, 16, 50, 50}, mx::float32, 0.0f, 1.0f, mx::random::key(400));
    const auto out_400 = decode_qwen16_latent(vae_lt, lat_400);
    const auto out_400_untiled = decode_qwen16_latent(vae_lu, lat_400);
    mx::eval(out_400, out_400_untiled);
    check(out_400.shape(2) == 400 && out_400.shape(3) == 400, "tiled_400x400_no_tail_sliver_shape");
    const auto diff_400 = mx::abs(out_400 - out_400_untiled);
    // Bottom-right corner inside the last full 208px tile must stay close to untiled output.
    const float br_diff = mx::max(mx::slice(diff_400, {0, 0, 384, 384}, {1, 3, 400, 400})).item<float>();
    check(br_diff < 1e-4f, "tiled_400x400_bottom_right_no_sliver_drift");

    // Verify non-finite latents fail closed in both untiled and tiled paths.
    const auto nan_small = mx::full({1, 16, 4, 4}, std::numeric_limits<float>::quiet_NaN(), mx::float32);
    bool nan_untiled_threw = false;
    try {
        (void)decode_qwen16_latent(vae_lu, nan_small);
    } catch (const std::runtime_error&) {
        nan_untiled_threw = true;
    }
    check(nan_untiled_threw, "nan_latent_untiled_fails_closed");

    const auto nan_tiled = mx::full({1, 16, 35, 35}, std::numeric_limits<float>::quiet_NaN(), mx::float32);
    bool nan_tiled_threw = false;
    try {
        (void)decode_qwen16_rgb8(vae_lt, nan_tiled);
    } catch (const std::runtime_error&) {
        nan_tiled_threw = true;
    }
    check(nan_tiled_threw, "nan_latent_tiled_rgb8_fails_closed");
}

struct ScopedEnvVar {
    std::string name;
    std::optional<std::string> prev;

    ScopedEnvVar(const char* key, const char* value) : name(key) {
        if (const char* cur = std::getenv(key)) {
            prev = std::string(cur);
        }
        if (value) {
            setenv(name.c_str(), value, 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ~ScopedEnvVar() {
        if (prev) {
            setenv(name.c_str(), prev->c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;
};

struct ScopedDefaultDevice {
    mx::Device prev;

    explicit ScopedDefaultDevice(mx::Device target) : prev(mx::default_device()) {
        mx::set_default_device(target);
    }

    ~ScopedDefaultDevice() {
        mx::set_default_device(prev);
    }

    ScopedDefaultDevice(const ScopedDefaultDevice&) = delete;
    ScopedDefaultDevice& operator=(const ScopedDefaultDevice&) = delete;
};

bool poison_metal_pool_qnan_bf16(const mx::Shape& shape, int count = 4) {
    mx::synchronize();
    mx::clear_cache();

    size_t nelems = 1;
    for (int d : shape) {
        nelems *= static_cast<size_t>(d);
    }
    const size_t nbytes = nelems * sizeof(uint16_t);

    std::set<const void*> addrs;
    {
        std::vector<Array> junk;
        junk.reserve(static_cast<size_t>(count));
        for (int k = 0; k < count; ++k) {
            auto buffer = mx::allocator::malloc(nbytes);
            void* raw = buffer.buffer().raw_ptr();
            Array a(std::move(buffer), shape, mx::bfloat16);
            const uint16_t pattern = static_cast<uint16_t>(0x7fc1U + static_cast<uint16_t>(k));
            auto* dst = static_cast<uint16_t*>(raw);
            std::fill_n(dst, nelems, pattern);
            if (dst[0] != pattern || dst[nelems - 1] != pattern) {
                return false;
            }
            addrs.insert(raw);
            junk.push_back(std::move(a));
        }
        mx::synchronize();
    }
    if (addrs.size() != static_cast<size_t>(count)) {
        return false;
    }

    bool reused = false;
    {
        auto probe = mx::allocator::malloc(nbytes);
        void* raw = probe.buffer().raw_ptr();
        Array a(std::move(probe), shape, mx::bfloat16);
        reused = addrs.contains(raw);
        auto* dst = static_cast<uint16_t*>(raw);
        std::fill_n(dst, nelems, 0x7fc1U);
    }
    return reused;
}

void test_qwen16_vae_pipeline_modes() {
    Qwen16VaeConfig cfg_untiled{};
    cfg_untiled.base_dim = 4;
    cfg_untiled.dim_mult = {1, 2, 4, 4};
    cfg_untiled.num_res_blocks = 2;
    cfg_untiled.tile_size = 0;
    cfg_untiled.tile_overlap = 0;

    Qwen16VaeConfig cfg_tiled = cfg_untiled;
    cfg_tiled.tile_size = 256;
    cfg_tiled.tile_overlap = 64;

    const auto bf16_maps = build_synthetic_vae_maps(cfg_untiled, 515, mx::bfloat16);
    const auto f32_maps = build_synthetic_vae_maps(cfg_untiled, 616, mx::float32);
    Weights raw_bf16;
    raw_bf16.tensors = bf16_maps.diffusers;
    Weights raw_f32;
    raw_f32.tensors = f32_maps.diffusers;

    const auto vae_bf16_untiled = load_qwen16_vae_from_weights(raw_bf16, cfg_untiled);
    const auto vae_bf16_tiled = load_qwen16_vae_from_weights(raw_bf16, cfg_tiled);
    const auto vae_f32_untiled = load_qwen16_vae_from_weights(raw_f32, cfg_untiled);
    const auto vae_f32_tiled = load_qwen16_vae_from_weights(raw_f32, cfg_tiled);

    const auto lat_small = mx::random::normal({1, 16, 8, 8}, mx::float32, 0.0f, 1.0f, mx::random::key(701));
    const auto lat_512 = mx::random::normal({1, 16, 64, 64}, mx::float32, 0.0f, 1.0f, mx::random::key(702));
    const auto lat_tiled = mx::random::normal({1, 16, 35, 37}, mx::float32, 0.0f, 1.0f, mx::random::key(703));
    mx::eval(lat_small, lat_512, lat_tiled);

    auto run_sync_ref = [](const Qwen16VaeWeights& vae, const Array& lat) {
        ScopedEnvVar off("VESPERFORGE_QWEN16_VAE_PIPE", "0");
        auto out = mx::contiguous(decode_qwen16_latent(vae, lat));
        mx::eval(out);
        mx::synchronize();
        return out;
    };
    const auto ref_bf16_small = run_sync_ref(vae_bf16_untiled, lat_small);
    const auto ref_bf16_512 = run_sync_ref(vae_bf16_untiled, lat_512);
    const auto ref_bf16_tiled = run_sync_ref(vae_bf16_tiled, lat_tiled);
    const auto ref_f32_small = run_sync_ref(vae_f32_untiled, lat_small);
    const auto ref_f32_tiled = run_sync_ref(vae_f32_tiled, lat_tiled);

    struct Case {
        const char* name;
        mx::Device device;
        const char* env_value;
        const Qwen16VaeWeights* vae;
        const Array* latent;
        const Array* ref;
        uint64_t expected_steps;
        bool poison_bf16;
    };
    const Case cases[] = {
        {"gpu_bf16_untiled_small", mx::Device::gpu, nullptr, &vae_bf16_untiled, &lat_small, &ref_bf16_small, 16, true},
        {"gpu_bf16_untiled_512", mx::Device::gpu, nullptr, &vae_bf16_untiled, &lat_512, &ref_bf16_512, 19, true},
        {"gpu_bf16_tiled_2x2", mx::Device::gpu, nullptr, &vae_bf16_tiled, &lat_tiled, &ref_bf16_tiled, 4, true},
        {"gpu_bf16_untiled_off", mx::Device::gpu, "0", &vae_bf16_untiled, &lat_small, &ref_bf16_small, 0, false},
        {"gpu_bf16_tiled_off", mx::Device::gpu, "0", &vae_bf16_tiled, &lat_tiled, &ref_bf16_tiled, 0, false},
        {"gpu_f32_untiled_default", mx::Device::gpu, nullptr, &vae_f32_untiled, &lat_small, &ref_f32_small, 0, false},
        {"gpu_f32_tiled_default", mx::Device::gpu, nullptr, &vae_f32_tiled, &lat_tiled, &ref_f32_tiled, 0, false},
        {"cpu_bf16_untiled_default", mx::Device::cpu, nullptr, &vae_bf16_untiled, &lat_small, nullptr, 0, false},
    };

    for (const auto& c : cases) {
        ScopedDefaultDevice dev(c.device);
        ScopedEnvVar env("VESPERFORGE_QWEN16_VAE_PIPE", c.env_value);
        if (c.poison_bf16) {
            check(poison_metal_pool_qnan_bf16(c.ref->shape()),
                  (std::string(c.name) + "_poison_reuse").c_str());
        }
        const uint64_t before = vae_pipe_stage_step_count();
        const auto out = mx::contiguous(decode_qwen16_latent(*c.vae, *c.latent));
        mx::eval(out);
        mx::synchronize();
        const uint64_t delta = vae_pipe_stage_step_count() - before;
        check(delta == c.expected_steps, (std::string(c.name) + "_step_count").c_str());
        check(mx::all(mx::isfinite(out)).item<bool>(), (std::string(c.name) + "_finite").c_str());
        if (c.ref) {
            const bool eq = out.shape() == c.ref->shape() && out.dtype() == c.ref->dtype() &&
                            std::memcmp(out.data<void>(), c.ref->data<void>(), out.nbytes()) == 0;
            check(eq, (std::string(c.name) + "_0ulp_memcmp").c_str());
        }
        std::printf("Qwen16 VAE pipeline case %s: steps=%llu\n",
                    c.name, static_cast<unsigned long long>(delta));
    }
}

void test_qwen16_fused_upsample_and_rmsnorm_silu_guards() {
    auto memcmp_eq = [](const Array& a, const Array& b) {
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval(ac, bc);
        mx::synchronize();
        return ac.shape() == bc.shape() && ac.dtype() == bc.dtype() && ac.nbytes() == bc.nbytes() &&
               std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };

    // 1. Fused 2x upsample: BF16, FP32, FP16 with separate finite-extreme rows, isolated qNaN row,
    //    all -0.0, offset-by-1 unaligned reshape, lazy strided slice, small <8 fallback, env=0, CPU.
    for (const mx::Dtype dt : {mx::bfloat16, mx::float32, mx::float16}) {
        const mx::Shape sh{1, 4, 4, 8};
        std::vector<float> host(static_cast<size_t>(4 * 4 * 8), 0.0f);
        const float ext_vals[6] = {65024.0f, -65024.0f, 1e-4f, -1e-4f, 0.0f, -0.0f};
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) {
                for (int c = 0; c < 8; ++c) {
                    const size_t idx = static_cast<size_t>((y * 4 + x) * 8 + c);
                    if (y == 0) {
                        host[idx] = ext_vals[(x * 8 + c) % 6];
                    } else if (y == 1) {
                        host[idx] = -0.0f;
                    } else if (y == 2 && x == 1 && c == 3) {
                        host[idx] = std::numeric_limits<float>::quiet_NaN();
                    } else {
                        host[idx] = static_cast<float>(static_cast<int>(idx % 13u) - 6) * 0.25f;
                    }
                }
            }
        }
        Array src_f32(host.data(), sh, mx::float32);
        Array src = (dt == mx::float32) ? src_f32 : mx::astype(src_f32, dt);
        mx::eval(src);

        Array ref(0.0f), got(0.0f);
        {
            ScopedEnvVar off("VESPERFORGE_QWEN16_VAE_FUSED", "0");
            const uint64_t b = qwen16_upsample2x_hits();
            ref = qwen16_upsample2x(src);
            mx::eval(ref);
            check(qwen16_upsample2x_hits() == b, "qwen16_upsample2x env=0 must record 0 hits");
        }
        {
            ScopedEnvVar on("VESPERFORGE_QWEN16_VAE_FUSED", "1");
            const uint64_t b = qwen16_upsample2x_hits();
            got = qwen16_upsample2x(src);
            mx::eval(got);
            check(qwen16_upsample2x_hits() == b + 1u, "qwen16_upsample2x env=1 must increment hits");
            check(memcmp_eq(got, ref), "qwen16_upsample2x 0-ULP (ext+-0+qNaN)");
            // Separate finite-extreme rows (oy in 0..1) must stay 100% finite.
            Array finite_rows = mx::slice(got, {0, 0, 0, 0}, {1, 2, 8, 8});
            mx::eval(finite_rows);
            check(mx::all(mx::isfinite(finite_rows)).item<bool>(), "qwen16_upsample2x finite extreme rows");

            // 1D offset-by-1 unaligned reshape.
            const int nelem = static_cast<int>(src.size());
            Array cat = mx::concatenate({mx::zeros({1}, dt), mx::reshape(src, {nelem})}, 0);
            mx::eval(cat);
            Array unaligned = mx::reshape(mx::slice(cat, {1}, {1 + nelem}), sh);
            mx::eval(unaligned);
            const size_t align_mod = (dt == mx::float32) ? 16u : 8u;
            check(unaligned.flags().row_contiguous &&
                      (reinterpret_cast<uintptr_t>(unaligned.data<void>()) % align_mod) != 0u,
                  "qwen16_upsample2x offset-by-1 must be row_contiguous and unaligned");
            const uint64_t bu = qwen16_upsample2x_hits();
            Array got_u = qwen16_upsample2x(unaligned);
            mx::eval(got_u);
            check(qwen16_upsample2x_hits() == bu + 1u, "qwen16_upsample2x unaligned must increment hits");
            check(memcmp_eq(got_u, ref), "qwen16_upsample2x unaligned 0-ULP");

            // True lazy strided slice (!is_available() before call).
            Array wide = mx::concatenate({src, src}, 3);
            mx::eval(wide);
            Array lazy_strided = mx::slice(wide, {0, 0, 0, 0}, {1, 4, 4, 8});
            check(!lazy_strided.is_available(), "qwen16_upsample2x lazy_strided must be unevaluated");
            const uint64_t bl = qwen16_upsample2x_hits();
            Array got_lazy = qwen16_upsample2x(lazy_strided);
            mx::eval(got_lazy);
            check(qwen16_upsample2x_hits() == bl + 1u, "qwen16_upsample2x lazy strided must increment hits");
            check(memcmp_eq(got_lazy, ref), "qwen16_upsample2x lazy strided 0-ULP");
        }
    }

    // Small <8 elements fallback and CPU negative guard for fused 2x upsample.
    {
        ScopedEnvVar on("VESPERFORGE_QWEN16_VAE_FUSED", "1");
        Array tiny = mx::ones({1, 1, 1, 4}, mx::bfloat16);
        mx::eval(tiny);
        const uint64_t b_tiny = qwen16_upsample2x_hits();
        Array out_tiny = qwen16_upsample2x(tiny);
        mx::eval(out_tiny);
        check(qwen16_upsample2x_hits() == b_tiny, "qwen16_upsample2x <8 elements must record 0 hits");

        ScopedDefaultDevice cpu_dev(mx::Device::cpu);
        Array x_cpu = mx::ones({1, 2, 2, 8}, mx::bfloat16);
        mx::eval(x_cpu);
        const uint64_t b_cpu = qwen16_upsample2x_hits();
        Array out_cpu = qwen16_upsample2x(x_cpu);
        mx::eval(out_cpu);
        check(qwen16_upsample2x_hits() == b_cpu, "qwen16_upsample2x CPU must record 0 hits");
    }

    // 2. Fused BF16 RMSNorm + SiLU across single-SG and multi-SG widths including C=12 rounding boundary,
    //    strided/broadcast gamma, fallback widths, FP32 untouched (+0), env=0 (+0), CPU (+0).
    for (const int C : {8, 12, 96, 128, 132, 192, 384, 4096}) {
        const int rows_n = (C == 4096) ? 4 : 8;
        const mx::Shape sh{1, rows_n / 2, 2, C};
        std::vector<float> xh(static_cast<size_t>(rows_n * C), 0.0f);
        std::vector<float> gh(static_cast<size_t>(C), 1.0f);
        const float ext_vals[6] = {512.0f, -512.0f, 1e-3f, -1e-3f, 0.0f, -0.0f};
        for (int r = 0; r < rows_n; ++r) {
            for (int c = 0; c < C; ++c) {
                const size_t idx = static_cast<size_t>(r * C + c);
                if (r == 0) {
                    xh[idx] = ext_vals[c % 6];
                } else if (r == 1) {
                    xh[idx] = -0.0f;
                } else if (r == 2 && c == 5) {
                    xh[idx] = std::numeric_limits<float>::quiet_NaN();
                } else if (r == 3 && C == 12) {
                    // Sum of squares = 1^2 + 2^2 = 5 exercises 5 / 12 vs 5 * round32(1 / 12).
                    xh[idx] = (c == 0) ? 1.0f : ((c == 1) ? 2.0f : 0.0f);
                } else {
                    xh[idx] = static_cast<float>(static_cast<int>((r * 17 + c * 7) % 29) - 14) * 0.125f;
                }
            }
        }
        for (int c = 0; c < C; ++c) {
            gh[static_cast<size_t>(c)] = 0.5f + static_cast<float>(c % 11) * 0.1f;
        }
        Array x_bf16 = mx::astype(Array(xh.data(), sh, mx::float32), mx::bfloat16);
        Array g_bf16 = mx::astype(Array(gh.data(), {C}, mx::float32), mx::bfloat16);
        mx::eval(x_bf16, g_bf16);

        Array ref(0.0f), got(0.0f);
        {
            ScopedEnvVar off("VESPERFORGE_QWEN16_VAE_FUSED", "0");
            const uint64_t b = qwen16_rms_norm_silu_hits();
            ref = qwen16_rms_norm_silu(x_bf16, g_bf16);
            mx::eval(ref);
            check(qwen16_rms_norm_silu_hits() == b, "qwen16_rms_norm_silu env=0 must record 0 hits");
        }
        {
            ScopedEnvVar on("VESPERFORGE_QWEN16_VAE_FUSED", "1");
            const uint64_t b = qwen16_rms_norm_silu_hits();
            got = qwen16_rms_norm_silu(x_bf16, g_bf16);
            mx::eval(got);
            check(qwen16_rms_norm_silu_hits() == b + 1u, "qwen16_rms_norm_silu env=1 must increment hits");
            check(memcmp_eq(got, ref), "qwen16_rms_norm_silu BF16 0-ULP");
            Array finite_row0 = mx::slice(got, {0, 0, 0, 0}, {1, 1, 1, C});
            mx::eval(finite_row0);
            check(mx::all(mx::isfinite(finite_row0)).item<bool>(), "qwen16_rms_norm_silu finite extreme row");

            if (C == 96) {
                // 1D offset-by-1 unaligned reshape.
                const int nelem = static_cast<int>(x_bf16.size());
                Array cat = mx::concatenate({mx::zeros({1}, mx::bfloat16), mx::reshape(x_bf16, {nelem})}, 0);
                mx::eval(cat);
                Array unaligned = mx::reshape(mx::slice(cat, {1}, {1 + nelem}), sh);
                mx::eval(unaligned);
                check(unaligned.flags().row_contiguous &&
                          (reinterpret_cast<uintptr_t>(unaligned.data<void>()) % 8u) != 0u,
                      "qwen16_rms_norm_silu offset-by-1 must be row_contiguous and unaligned");
                const uint64_t bu = qwen16_rms_norm_silu_hits();
                Array got_u = qwen16_rms_norm_silu(unaligned, g_bf16);
                mx::eval(got_u);
                check(qwen16_rms_norm_silu_hits() == bu + 1u, "qwen16_rms_norm_silu unaligned must hit");
                check(memcmp_eq(got_u, ref), "qwen16_rms_norm_silu unaligned 0-ULP");

                // True lazy strided slice.
                Array wide = mx::concatenate({x_bf16, x_bf16}, 3);
                mx::eval(wide);
                Array lazy_strided = mx::slice(wide, {0, 0, 0, 0}, {1, rows_n / 2, 2, C});
                check(!lazy_strided.is_available(), "qwen16_rms_norm_silu lazy_strided must be unevaluated");
                const uint64_t bl = qwen16_rms_norm_silu_hits();
                Array got_lazy = qwen16_rms_norm_silu(lazy_strided, g_bf16);
                mx::eval(got_lazy);
                check(qwen16_rms_norm_silu_hits() == bl + 1u, "qwen16_rms_norm_silu lazy strided must hit");
                check(memcmp_eq(got_lazy, ref), "qwen16_rms_norm_silu lazy strided 0-ULP");

                // Stride-2 gamma and stride-0 broadcast gamma.
                Array g_pair = mx::reshape(mx::stack({g_bf16, g_bf16}, -1), {2 * C});
                mx::eval(g_pair);
                Array g_s2 = mx::slice(g_pair, {0}, {2 * C}, {2});
                Array g_bcast = mx::broadcast_to(mx::astype(Array(1.25f), mx::bfloat16), {C});
                mx::eval(g_s2, g_bcast);
                Array ref_bc(0.0f);
                {
                    ScopedEnvVar off2("VESPERFORGE_QWEN16_VAE_FUSED", "0");
                    ref_bc = qwen16_rms_norm_silu(x_bf16, g_bcast);
                    mx::eval(ref_bc);
                }
                const uint64_t bg = qwen16_rms_norm_silu_hits();
                Array got_s2 = qwen16_rms_norm_silu(x_bf16, g_s2);
                Array got_bc = qwen16_rms_norm_silu(x_bf16, g_bcast);
                mx::eval(got_s2, got_bc);
                check(qwen16_rms_norm_silu_hits() == bg + 2u, "qwen16_rms_norm_silu strided/bcast gamma must hit");
                check(memcmp_eq(got_s2, ref), "qwen16_rms_norm_silu stride-2 gamma 0-ULP");
                check(memcmp_eq(got_bc, ref_bc), "qwen16_rms_norm_silu stride-0 broadcast gamma 0-ULP");
            }
        }
    }

    // Unsupported widths (C in {4, 10, 4100}), FP32, and CPU must record 0 hits.
    {
        ScopedEnvVar on("VESPERFORGE_QWEN16_VAE_FUSED", "1");
        for (const int bad_c : {4, 10, 4100}) {
            Array xb = mx::ones({1, 2, 2, bad_c}, mx::bfloat16);
            Array gb = mx::ones({bad_c}, mx::bfloat16);
            mx::eval(xb, gb);
            const uint64_t b_bad = qwen16_rms_norm_silu_hits();
            Array out_bad = qwen16_rms_norm_silu(xb, gb);
            mx::eval(out_bad);
            check(qwen16_rms_norm_silu_hits() == b_bad, "qwen16_rms_norm_silu fallback width must record 0 hits");
        }

        Array x_f32 = mx::ones({1, 2, 2, 96}, mx::float32);
        Array g_f32 = mx::ones({96}, mx::float32);
        mx::eval(x_f32, g_f32);
        const uint64_t b_f32 = qwen16_rms_norm_silu_hits();
        Array out_f32 = qwen16_rms_norm_silu(x_f32, g_f32);
        mx::eval(out_f32);
        check(qwen16_rms_norm_silu_hits() == b_f32, "qwen16_rms_norm_silu FP32 must record 0 hits");

        ScopedDefaultDevice cpu_dev(mx::Device::cpu);
        Array x_cpu = mx::ones({1, 2, 2, 96}, mx::bfloat16);
        Array g_cpu = mx::ones({96}, mx::bfloat16);
        mx::eval(x_cpu, g_cpu);
        const uint64_t b_cpu = qwen16_rms_norm_silu_hits();
        Array out_cpu = qwen16_rms_norm_silu(x_cpu, g_cpu);
        mx::eval(out_cpu);
        check(qwen16_rms_norm_silu_hits() == b_cpu, "qwen16_rms_norm_silu CPU must record 0 hits");
    }
    std::puts("PASS test_qwen16_fused_upsample_and_rmsnorm_silu_guards");
}

void test_qwen16_bias_rmsnorm_silu_guards() {
    auto memcmp_eq = [](const Array& a, const Array& b) {
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval(ac, bc);
        return ac.shape() == bc.shape() && ac.dtype() == bc.dtype() && ac.nbytes() == bc.nbytes() &&
               std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };
    struct ScopedEnvVar {
        std::string name;
        std::optional<std::string> prev;
        ScopedEnvVar(std::string n, const char* v) : name(std::move(n)) {
            if (const char* p = std::getenv(name.c_str())) {
                prev = p;
            }
            ::setenv(name.c_str(), v, 1);
        }
        ~ScopedEnvVar() {
            if (prev) {
                ::setenv(name.c_str(), prev->c_str(), 1);
            } else {
                ::unsetenv(name.c_str());
            }
        }
    };
    struct ScopedDefaultDevice {
        mx::Device prev;
        explicit ScopedDefaultDevice(mx::Device d) : prev(mx::default_device()) {
            mx::set_default_device(d);
        }
        ~ScopedDefaultDevice() { mx::set_default_device(prev); }
    };

    // 1. Independent stock parity across widths that need one simdgroup (up to 128) and
    //    several (132 and up). Finite extremes (row 0), -0.0 with positive gamma (row 1) and
    //    qNaN (row 2) sit in separate rows, and four random rows follow them.
    uint32_t row_seed = 9001u;
    for (const int C : {8, 12, 96, 128, 132, 192, 384, 4096}) {
        const int rows_n = (C == 4096) ? 4 : 8;
        const mx::Shape sh{1, rows_n / 2, 2, C};
        std::vector<float> xh(static_cast<size_t>(rows_n * C), 0.0f);
        std::vector<float> bh(static_cast<size_t>(C), 0.0f);
        std::vector<float> gh(static_cast<size_t>(C), 1.0f);
        const float ext_vals[6] = {512.0f, -512.0f, 1e-3f, -1e-3f, 0.0f, -0.0f};
        for (int r = 0; r < rows_n; ++r) {
            for (int c = 0; c < C; ++c) {
                const size_t idx = static_cast<size_t>(r * C + c);
                if (r == 0) {
                    xh[idx] = ext_vals[c % 6];
                } else if (r == 1) {
                    xh[idx] = -0.0f;
                } else if (r == 2 && c == 5) {
                    xh[idx] = std::numeric_limits<float>::quiet_NaN();
                } else if (r == 3 && C == 12) {
                    xh[idx] = (c == 0) ? 1.0f : ((c == 1) ? 2.0f : 0.0f);
                } else {
                    xh[idx] = static_cast<float>(static_cast<int>((r * 19 + c * 7) % 29) - 14) * 0.125f;
                }
            }
        }
        for (int c = 0; c < C; ++c) {
            bh[static_cast<size_t>(c)] = static_cast<float>(static_cast<int>((c * 13) % 17) - 8) * 0.0625f;
            gh[static_cast<size_t>(c)] = 0.5f + static_cast<float>(c % 11) * 0.1f;
        }
        Array x_bf16 = mx::contiguous(mx::concatenate(
            {mx::astype(Array(xh.data(), sh, mx::float32), mx::bfloat16),
             rand_tensor({1, 2, 2, C}, row_seed, mx::bfloat16, 0.5f)}, 1));
        Array b_bf16 = mx::astype(Array(bh.data(), {C}, mx::float32), mx::bfloat16);
        Array g_bf16 = mx::astype(Array(gh.data(), {C}, mx::float32), mx::bfloat16);
        mx::eval(x_bf16, b_bf16, g_bf16);

        Array stock_ref = ref_silu(mx::fast::rms_norm(x_bf16 + b_bf16, g_bf16, 1e-12f));
        mx::eval(stock_ref);

        {
            ScopedEnvVar off("VESPERFORGE_QWEN16_VAE_FUSED", "0");
            const uint64_t b = qwen16_bias_rms_norm_silu_hits();
            Array out_off = qwen16_bias_rms_norm_silu(x_bf16, b_bf16, g_bf16);
            mx::eval(out_off);
            check(qwen16_bias_rms_norm_silu_hits() == b,
                  "qwen16_bias_rms_norm_silu env=0 must record 0 hits");
            check(memcmp_eq(out_off, stock_ref),
                  "qwen16_bias_rms_norm_silu env=0 must match independent stock");
        }
        {
            ScopedEnvVar on("VESPERFORGE_QWEN16_VAE_FUSED", "1");
            const uint64_t b = qwen16_bias_rms_norm_silu_hits();
            Array got = qwen16_bias_rms_norm_silu(x_bf16, b_bf16, g_bf16);
            mx::eval(got);
            check(qwen16_bias_rms_norm_silu_hits() == b + 1u,
                  "qwen16_bias_rms_norm_silu env=1 must increment hits by 1");
            check(memcmp_eq(got, stock_ref),
                  "qwen16_bias_rms_norm_silu BF16 0-ULP vs independent stock");

            Array finite_row0 = mx::slice(got, {0, 0, 0, 0}, {1, 1, 1, C});
            mx::eval(finite_row0);
            check(mx::all(mx::isfinite(finite_row0)).item<bool>(),
                  "qwen16_bias_rms_norm_silu finite extreme row must stay finite");
        }
    }

    // 2. Separate -0.0 row with -0.0 bias and positive gamma must preserve 0x8000 sign bit.
    {
        constexpr int C = 96;
        std::vector<uint16_t> x_bits(static_cast<size_t>(3 * C), 0x3f80u);
        for (int c = 0; c < C; ++c) {
            x_bits[static_cast<size_t>(C + c)] = 0x8000u;
        }
        x_bits[static_cast<size_t>(2 * C + 3)] = 0x7fc0u;
        std::vector<uint16_t> b_bits(static_cast<size_t>(C), 0x8000u);
        std::vector<float> g_pos(static_cast<size_t>(C), 1.25f);
        Array x_nz = mx::view(Array(x_bits.data(), {1, 3, 1, C}, mx::uint16), mx::bfloat16);
        Array b_nz = mx::view(Array(b_bits.data(), {C}, mx::uint16), mx::bfloat16);
        Array g_bf = mx::astype(Array(g_pos.data(), {C}, mx::float32), mx::bfloat16);
        mx::eval(x_nz, b_nz, g_bf);

        ScopedEnvVar on("VESPERFORGE_QWEN16_VAE_FUSED", "1");
        const uint64_t b0 = qwen16_bias_rms_norm_silu_hits();
        Array got = qwen16_bias_rms_norm_silu(x_nz, b_nz, g_bf);
        Array ref = ref_silu(mx::fast::rms_norm(x_nz + b_nz, g_bf, 1e-12f));
        mx::eval(got, ref);
        check(qwen16_bias_rms_norm_silu_hits() == b0 + 1u,
              "qwen16_bias_rms_norm_silu -0.0 parity must hit");
        check(memcmp_eq(got, ref), "qwen16_bias_rms_norm_silu -0.0 and qNaN 0-ULP");
        Array row1_bits = mx::contiguous(mx::view(mx::slice(got, {0, 1, 0, 0}, {1, 2, 1, C}), mx::uint16));
        mx::eval(row1_bits);
        const uint16_t* p = row1_bits.data<uint16_t>();
        bool all_neg_zero = true;
        for (int c = 0; c < C; ++c) {
            all_neg_zero &= (p[c] == 0x8000u);
        }
        check(all_neg_zero, "qwen16_bias_rms_norm_silu -0.0 row with positive weight must keep 0x8000");
    }

    // 3. Real production lazy mx::conv2d upstream hit count and 0-ULP parity.
    {
        constexpr int C = 96;
        uint32_t seed = 9101u;
        Array x_in = rand_tensor({1, 8, 8, C}, seed, mx::bfloat16, 0.5f);
        Array w_conv = rand_tensor({C, 3, 3, C}, seed, mx::bfloat16, 0.1f);
        Array b_conv = rand_tensor({C}, seed, mx::bfloat16, 0.05f);
        Array g_norm = rand_gamma(C, seed, mx::bfloat16, {C});
        mx::eval(x_in, w_conv, b_conv, g_norm);

        ScopedEnvVar on("VESPERFORGE_QWEN16_VAE_FUSED", "1");
        Array lazy_conv = mx::conv2d(x_in, w_conv, {1, 1}, {1, 1});
        check(!lazy_conv.is_available(), "qwen16_bias_rms_norm_silu lazy conv2d must be unevaluated");
        const uint64_t b0 = qwen16_bias_rms_norm_silu_hits();
        Array got = qwen16_bias_rms_norm_silu(lazy_conv, b_conv, g_norm);
        Array ref = ref_silu(mx::fast::rms_norm(lazy_conv + b_conv, g_norm, 1e-12f));
        mx::eval(got, ref);
        check(qwen16_bias_rms_norm_silu_hits() == b0 + 1u,
              "qwen16_bias_rms_norm_silu lazy conv2d upstream must increment hits by 1");
        check(memcmp_eq(got, ref), "qwen16_bias_rms_norm_silu lazy conv2d upstream 0-ULP");
    }

    // 4. True non-contiguous lazy transpose negative case (no length-1 axes).
    {
        constexpr int C = 96;
        uint32_t seed = 9201u;
        Array base = rand_tensor({2, 5, 4, C}, seed, mx::bfloat16, 0.5f);
        Array bias = rand_tensor({C}, seed, mx::bfloat16, 0.05f);
        Array gamma = rand_gamma(C, seed, mx::bfloat16, {C});
        mx::eval(base, bias, gamma);

        ScopedEnvVar on("VESPERFORGE_QWEN16_VAE_FUSED", "1");
        Array ctrl_t = mx::contiguous(mx::transpose(base, {0, 2, 1, 3}));
        mx::eval(ctrl_t);
        const uint64_t b_ctrl = qwen16_bias_rms_norm_silu_hits();
        Array got_ctrl = qwen16_bias_rms_norm_silu(ctrl_t, bias, gamma);
        mx::eval(got_ctrl);
        check(qwen16_bias_rms_norm_silu_hits() == b_ctrl + 1u,
              "qwen16_bias_rms_norm_silu contiguous control must increment hits by 1");

        Array lazy_t = mx::transpose(base, {0, 2, 1, 3});
        check(!lazy_t.is_available(), "qwen16_bias_rms_norm_silu lazy transpose must be unevaluated");
        const uint64_t b_t = qwen16_bias_rms_norm_silu_hits();
        Array got_t = qwen16_bias_rms_norm_silu(lazy_t, bias, gamma);
        Array ref_t = ref_silu(mx::fast::rms_norm(lazy_t + bias, gamma, 1e-12f));
        mx::eval(got_t, ref_t, lazy_t);
        check(qwen16_bias_rms_norm_silu_hits() == b_t,
              "qwen16_bias_rms_norm_silu lazy non-contiguous transpose must record 0 hits");
        check(!lazy_t.flags().row_contiguous,
              "qwen16_bias_rms_norm_silu lazy transpose must remain non-contiguous");
        check(memcmp_eq(got_t, ref_t),
              "qwen16_bias_rms_norm_silu lazy transpose fallback 0-ULP");

        // A lazy RMSNorm keeps the permuted strides of its input.
        Array norm_base = rand_tensor({2, 3, 4, C}, seed, mx::bfloat16, 0.5f);
        Array norm_gamma = rand_gamma(C, seed, mx::bfloat16, {C});
        mx::eval(norm_base, norm_gamma);
        for (const bool permuted : {false, true}) {
            Array lazy_norm = mx::fast::rms_norm(
                permuted ? mx::transpose(norm_base, {1, 0, 2, 3}) : norm_base, norm_gamma, 1e-6f);
            check(!lazy_norm.is_available(), "qwen16_bias_rms_norm_silu lazy rms_norm must be unevaluated");
            const uint64_t b_norm = qwen16_bias_rms_norm_silu_hits();
            Array got_norm = qwen16_bias_rms_norm_silu(lazy_norm, bias, gamma);
            check(qwen16_bias_rms_norm_silu_hits() == b_norm + (permuted ? 0u : 1u),
                  permuted ? "qwen16_bias_rms_norm_silu lazy permuted rms_norm must record 0 hits"
                           : "qwen16_bias_rms_norm_silu lazy contiguous rms_norm must increment hits by 1");
            Array ref_norm = ref_silu(mx::fast::rms_norm(lazy_norm + bias, gamma, 1e-12f));
            mx::eval(got_norm, ref_norm, lazy_norm);
            check(lazy_norm.flags().row_contiguous == !permuted,
                  "qwen16_bias_rms_norm_silu rms_norm output keeps the input layout");
            check(memcmp_eq(got_norm, ref_norm), "qwen16_bias_rms_norm_silu lazy rms_norm 0-ULP");
        }
    }

    // 5. Fallback widths, FP32, and direct CPU negative case (env=1, +0 hits, CPU stock parity).
    {
        ScopedEnvVar on("VESPERFORGE_QWEN16_VAE_FUSED", "1");
        for (const int bad_c : {4, 10, 4100}) {
            Array xb = mx::ones({1, 2, 2, bad_c}, mx::bfloat16);
            Array bb = mx::ones({bad_c}, mx::bfloat16);
            Array gb = mx::ones({bad_c}, mx::bfloat16);
            mx::eval(xb, bb, gb);
            const uint64_t b_bad = qwen16_bias_rms_norm_silu_hits();
            Array out_bad = qwen16_bias_rms_norm_silu(xb, bb, gb);
            mx::eval(out_bad);
            check(qwen16_bias_rms_norm_silu_hits() == b_bad,
                  "qwen16_bias_rms_norm_silu fallback width must record 0 hits");
        }
        {
            Array xf = mx::ones({1, 2, 2, 96}, mx::float32);
            Array bf = mx::ones({96}, mx::float32);
            Array gf = mx::ones({96}, mx::float32);
            mx::eval(xf, bf, gf);
            const uint64_t b_f32 = qwen16_bias_rms_norm_silu_hits();
            Array out_f32 = qwen16_bias_rms_norm_silu(xf, bf, gf);
            mx::eval(out_f32);
            check(qwen16_bias_rms_norm_silu_hits() == b_f32,
                  "qwen16_bias_rms_norm_silu FP32 must record 0 hits");
        }
        {
            ScopedDefaultDevice cpu_dev(mx::Device::cpu);
            uint32_t seed = 9301u;
            Array x_cpu = rand_tensor({1, 2, 2, 96}, seed, mx::bfloat16, 0.5f);
            Array b_cpu = rand_tensor({96}, seed, mx::bfloat16, 0.05f);
            Array g_cpu = rand_gamma(96, seed, mx::bfloat16, {96});
            mx::eval(x_cpu, b_cpu, g_cpu);
            const uint64_t hits_cpu = qwen16_bias_rms_norm_silu_hits();
            Array out_cpu = qwen16_bias_rms_norm_silu(x_cpu, b_cpu, g_cpu);
            Array ref_cpu = ref_silu(mx::fast::rms_norm(x_cpu + b_cpu, g_cpu, 1e-12f));
            mx::eval(out_cpu, ref_cpu);
            check(qwen16_bias_rms_norm_silu_hits() == hits_cpu,
                  "qwen16_bias_rms_norm_silu CPU must record 0 hits");
            check(memcmp_eq(out_cpu, ref_cpu),
                  "qwen16_bias_rms_norm_silu CPU must match independent CPU stock");
        }
    }
    std::puts("PASS test_qwen16_bias_rmsnorm_silu_guards");
}

void test_qwen16_bias_residual_guards() {
    constexpr const char* kEnv = "VESPERFORGE_QWEN16_VAE_FUSED_RESIDUAL";
    ScopedEnvVar default_env(kEnv, nullptr);
    const auto memcmp_eq = [](const Array& a, const Array& b) {
        const Array ac = mx::contiguous(a);
        const Array bc = mx::contiguous(b);
        mx::eval(ac, bc);
        mx::synchronize();
        return same_bits(ac, bc);
    };
    const auto is_compiled = [](const Array& a) {
        return a.has_primitive() && dynamic_cast<const mx::Compiled*>(&a.primitive()) != nullptr;
    };

    // A lazy convolution feeds the adds, as in a residual block.
    for (const auto dtype : {mx::bfloat16, mx::float32}) {
        const std::string tag = dtype == mx::float32 ? "f32" : "bf16";
        uint32_t seed = 9400u;
        const Array x = rand_tensor({1, 16, 16, 24}, seed, dtype, 0.5f);
        const Array kernel = rand_tensor({24, 3, 3, 24}, seed, dtype);
        const Array bias = rand_tensor({24}, seed, dtype, 0.05f);
        const Array residual = rand_tensor({1, 16, 16, 24}, seed, dtype, 0.5f);
        mx::eval(x, kernel, bias, residual);
        struct Case {
            const char* name;
            mx::Device device;
            const char* env;
            uint64_t hits;
        };
        for (const auto& c : {Case{"gpu", mx::Device::gpu, nullptr, 1},
                              Case{"gpu_env0", mx::Device::gpu, "0", 0},
                              Case{"cpu", mx::Device::cpu, nullptr, 0}}) {
            ScopedDefaultDevice device(c.device);
            ScopedEnvVar env(kEnv, c.env);
            const Array conv = mx::conv2d(x, kernel, {1, 1}, {1, 1});
            const uint64_t before = qwen16_bias_residual_hits();
            const Array got = qwen16_bias_residual(conv, bias, residual);
            const std::string label = "qwen16_bias_residual_" + tag + "_" + c.name;
            check(qwen16_bias_residual_hits() == before + c.hits, (label + "_hits").c_str());
            check(is_compiled(got) == (c.hits != 0), (label + "_compiled_primitive").c_str());
            check(memcmp_eq(got, (conv + bias) + residual), (label + "_0_ulp").c_str());
        }
    }

    // Every BF16 bit pattern passes through each operand against finite, signed zero and subnormal values.
    {
        constexpr int channels = 16;
        constexpr std::array<uint16_t, channels> edge{
            0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x807f, 0x0080, 0x8080,
            0x3f80, 0xbf80, 0x3eaa, 0xc2b1, 0x7f7f, 0xff7f, 0x4049, 0xb727,
        };
        const mx::Shape shape{1, 64, 64, channels};
        std::vector<uint16_t> all(65536);
        std::vector<uint16_t> other(65536);
        for (size_t i = 0; i < all.size(); ++i) {
            all[i] = static_cast<uint16_t>(i);
            other[i] = edge[(i / channels + i) % channels];
        }
        const Array patterns = mx::view(Array(all.data(), shape, mx::uint16), mx::bfloat16);
        const Array values = mx::view(Array(other.data(), shape, mx::uint16), mx::bfloat16);
        const Array bias = mx::view(Array(edge.data(), {channels}, mx::uint16), mx::bfloat16);
        mx::eval(patterns, values, bias);
        check(memcmp_eq(qwen16_bias_residual(patterns, bias, values), (patterns + bias) + values),
              "qwen16_bias_residual_all_bf16_conv_patterns_0_ulp");
        check(memcmp_eq(qwen16_bias_residual(values, bias, patterns), (values + bias) + patterns),
              "qwen16_bias_residual_all_bf16_residual_patterns_0_ulp");
    }

    // FP32 signed zero, subnormal, extreme and qNaN bits.
    {
        constexpr std::array<uint32_t, 12> edge{
            0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007fffff, 0x807fffff,
            0x00800000, 0x7f7fffff, 0xff7fffff, 0x3eaaaaab, 0xc2b10000, 0x7fc01234,
        };
        constexpr int n = static_cast<int>(edge.size());
        std::vector<uint32_t> xb;
        std::vector<uint32_t> rb;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                for (int k = 0; k < n; ++k) {
                    // Keep one NaN operand per element. The payload of a NaN pair is unspecified.
                    xb.push_back(edge[static_cast<size_t>(j == n - 1 ? 0 : i)]);
                    rb.push_back(edge[static_cast<size_t>(j)]);
                }
            }
        }
        auto bias_bits = edge;
        bias_bits[n - 1] = 0xbf800000;
        const Array x = mx::view(Array(xb.data(), {1, n, n, n}, mx::uint32), mx::float32);
        const Array r = mx::view(Array(rb.data(), {1, n, n, n}, mx::uint32), mx::float32);
        const Array b = mx::view(Array(bias_bits.data(), {n}, mx::uint32), mx::float32);
        mx::eval(x, r, b);
        check(memcmp_eq(qwen16_bias_residual(x, b, r), (x + b) + r), "qwen16_bias_residual_f32_edge_bits_0_ulp");
    }

    // Decoding fuses each of the 14 residual blocks when untiled and none when tiled.
    for (const auto dtype : {mx::bfloat16, mx::float32}) {
        const std::string tag = dtype == mx::float32 ? "f32" : "bf16";
        Qwen16VaeConfig cfg;
        cfg.base_dim = 8;
        Weights raw;
        raw.tensors = build_synthetic_vae_maps(cfg, 9500, dtype).diffusers;
        const auto tiled = load_qwen16_vae_from_weights(raw, cfg);
        cfg.tile_size = 0;
        const auto untiled = load_qwen16_vae_from_weights(raw, cfg);
        const Array latent = mx::random::normal({1, 16, 35, 37}, mx::float32, mx::random::key(9501));
        const Array small = mx::random::normal({1, 16, 8, 8}, mx::float32, mx::random::key(9502));
        mx::eval(latent, small);

        uint32_t seed = 9503u;
        const Array h = rand_tensor({1, 8, 8, 32}, seed, dtype);
        const std::string block = "decoder.mid_block.resnets.0";
        check(is_compiled(resblock_2d(h, untiled.weights, block, true)),
              ("qwen16_untiled_resblock_ends_in_compiled_" + tag).c_str());
        check(!is_compiled(resblock_2d(h, untiled.weights, block, false)),
              ("qwen16_tiled_resblock_keeps_stock_adds_" + tag).c_str());

        struct Case {
            const char* name;
            const Qwen16VaeWeights* vae;
            const Array* latent;
            mx::Device device;
            uint64_t hits;
        };
        for (const auto& c : {Case{"untiled", &untiled, &latent, mx::Device::gpu, 14},
                              Case{"single_tile", &tiled, &small, mx::Device::gpu, 14},
                              Case{"tiled", &tiled, &latent, mx::Device::gpu, 0},
                              Case{"cpu", &untiled, &small, mx::Device::cpu, 0}}) {
            ScopedDefaultDevice device(c.device);
            const std::string label = std::string("qwen16_decode_residual_") + c.name + "_" + tag;
            uint64_t before = qwen16_bias_residual_hits();
            const Array got = decode_qwen16_latent(*c.vae, *c.latent);
            check(qwen16_bias_residual_hits() == before + c.hits, (label + "_hits").c_str());
            ScopedEnvVar off(kEnv, "0");
            before = qwen16_bias_residual_hits();
            const Array stock = decode_qwen16_latent(*c.vae, *c.latent);
            check(qwen16_bias_residual_hits() == before, (label + "_env0_hits").c_str());
            check(memcmp_eq(got, stock), (label + "_0_ulp").c_str());
        }
    }
}

void test_qwen16_bias_residual_peak_memory() {
    constexpr const char* kEnv = "VESPERFORGE_QWEN16_VAE_FUSED_RESIDUAL";
    const auto peak = [](const char* env, const auto& run) {
        ScopedEnvVar scope(kEnv, env);
        mx::eval(run());
        mx::synchronize();
        mx::clear_cache();
        const size_t active = mx::get_active_memory();
        mx::reset_peak_memory();
        mx::eval(run());
        mx::synchronize();
        return mx::get_peak_memory() - active;
    };
    for (const auto dtype : {mx::bfloat16, mx::float32}) {
        const std::string tag = dtype == mx::float32 ? "f32" : "bf16";
        Qwen16VaeConfig cfg;
        cfg.base_dim = 32;
        cfg.tile_size = 0;
        Weights raw;
        raw.tensors = build_synthetic_vae_maps(cfg, 9600, dtype).diffusers;
        const auto vae = load_qwen16_vae_from_weights(raw, cfg);
        uint32_t seed = 9601u;
        const Array block_input = rand_tensor({1, 128, 128, 32}, seed, dtype);
        const Array latent = mx::random::normal({1, 16, 64, 64}, mx::float32, mx::random::key(9602));
        mx::eval(block_input, latent);
        const auto block = [&] {
            return resblock_2d(block_input, vae.weights, "decoder.up_blocks.3.resnets.1", true);
        };
        const auto decode = [&] { return decode_qwen16_latent(vae, latent); };
        const size_t block_stock = peak("0", block);
        const size_t block_fused = peak(nullptr, block);
        const size_t decode_stock = peak("0", decode);
        const size_t decode_fused = peak(nullptr, decode);
        std::printf("Qwen16 residual %s MLX peak: block %zu -> %zu, 512px decode %zu -> %zu bytes\n",
                    tag.c_str(), block_stock, block_fused, decode_stock, decode_fused);
        check(block_fused <= block_stock, ("qwen16_bias_residual_block_peak_" + tag).c_str());
        check(decode_fused <= decode_stock, ("qwen16_bias_residual_decode_peak_" + tag).c_str());
    }
    mx::clear_cache();
}

} // namespace

int main() {
    if (!mx::metal::is_available()) {
        std::fputs("Qwen16 VAE tests require a Metal GPU\n", stderr);
        return 1;
    }
    mx::set_default_device(mx::Device::gpu);
    if (!test_silu_device_switch()) return 1;
    if (!test_silu_parity_and_reuse()) return 1;
    test_silu_peak_memory();
    test_t1_collapse_and_dual_schema(mx::bfloat16, "bf16");
    test_t1_collapse_and_dual_schema(mx::float32, "f32");
    test_large_resblocks_match_lazy_decode();
    test_fail_closed_and_conv_norm_out_alias();
    test_tiled_256_consistency_and_rgb8();
    test_qwen16_vae_pipeline_modes();
    test_qwen16_fused_upsample_and_rmsnorm_silu_guards();
    test_qwen16_bias_rmsnorm_silu_guards();
    test_qwen16_bias_residual_guards();
    test_qwen16_bias_residual_peak_memory();
    return failures == 0 ? 0 : 1;
}
