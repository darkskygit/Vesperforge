// Native vision decoding and generalized QwenViT parity tests (GPU).
//
//   native_vision WORK_DIR
//     1. In-memory PNG, JPEG, and WebP decoding via vf_vision_read_rgb_bytes
//     2. Magic-byte whitelist rejection and header-first max_pixels bomb guard
//     3. Deterministic EXIF Orientation (1..8) transforms on RGB buffers
//     4. Multi-shard QwenVision loading for vision_tower. (out_hidden_size=4608)
//        and model.visual. (auto-detected prefix), plus exact vf_vision_weight_bytes
//     5. Block-diagonal temporal attention (grid_t=2) 0-ULP bit-exact parity
//        against two independent grid_t=1 encodings
//
// c++ -std=c++20 -O2 -Inative -Itests -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_vision.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//   -framework Foundation -framework Metal -framework CoreFoundation \
//   -framework CoreGraphics -framework ImageIO -o target/native_vision

#include "vision.cpp"

#include <mlx/primitives.h>

#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <tuple>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace mx = mlx::core;

namespace {

struct ScopedEnv {
    std::string name;
    std::optional<std::string> prev;

    ScopedEnv(const char* key, const char* value) : name(key) {
        if (const char* cur = std::getenv(key)) {
            prev = std::string(cur);
        }
        if (value) {
            setenv(name.c_str(), value, 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ~ScopedEnv() {
        if (prev) {
            setenv(name.c_str(), prev->c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
};

struct ScopedDevice {
    mx::Device prev;
    explicit ScopedDevice(mx::Device dev) : prev(mx::default_device()) {
        mx::set_default_device(dev);
    }
    ~ScopedDevice() {
        mx::set_default_device(prev);
    }
    ScopedDevice(const ScopedDevice&) = delete;
    ScopedDevice& operator=(const ScopedDevice&) = delete;
};

bool fill_patch_coordinates(
    uint32_t grid_h, uint32_t grid_w, int32_t* patch_y, int32_t* patch_x, size_t patch_count) {
    if (grid_h == 0 || grid_w == 0 || (grid_h % 2) != 0 || (grid_w % 2) != 0 ||
        static_cast<size_t>(grid_h) * static_cast<size_t>(grid_w) != patch_count ||
        !patch_y || !patch_x) {
        return false;
    }
    size_t idx = 0;
    for (uint32_t by = 0; by < grid_h; by += 2) {
        for (uint32_t bx = 0; bx < grid_w; bx += 2) {
            for (uint32_t dy = 0; dy < 2; ++dy) {
                for (uint32_t dx = 0; dx < 2; ++dx) {
                    patch_y[idx] = static_cast<int32_t>(by + dy);
                    patch_x[idx] = static_cast<int32_t>(bx + dx);
                    ++idx;
                }
            }
        }
    }
    return true;
}

template <typename T, auto Release>
using CfOwned = std::unique_ptr<std::remove_pointer_t<T>, decltype(Release)>;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

std::vector<uint8_t> encode_cg_image(
    int width, int height, const std::vector<uint8_t>& rgb, const char* uti, int orientation = 1) {
    std::vector<uint8_t> rgba(static_cast<size_t>(width) * height * 4);
    for (size_t i = 0; i < static_cast<size_t>(width) * height; ++i) {
        rgba[4 * i] = rgb[3 * i];
        rgba[4 * i + 1] = rgb[3 * i + 1];
        rgba[4 * i + 2] = rgb[3 * i + 2];
        rgba[4 * i + 3] = 255;
    }
    CfOwned<CGColorSpaceRef, CGColorSpaceRelease> cs(
        CGColorSpaceCreateWithName(kCGColorSpaceSRGB), CGColorSpaceRelease);
    CfOwned<CGContextRef, CGContextRelease> ctx(
        CGBitmapContextCreate(rgba.data(), width, height, 8, width * 4, cs.get(),
                              kCGBitmapByteOrder32Big |
                                  static_cast<CGBitmapInfo>(kCGImageAlphaPremultipliedLast)),
        CGContextRelease);
    require(ctx != nullptr, "Failed to create CGBitmapContext");
    CfOwned<CGImageRef, CGImageRelease> img(CGBitmapContextCreateImage(ctx.get()), CGImageRelease);
    require(img != nullptr, "Failed to create CGImage");

    CfOwned<CFMutableDataRef, CFRelease> data(CFDataCreateMutable(nullptr, 0), CFRelease);
    CfOwned<CFStringRef, CFRelease> type(
        CFStringCreateWithCString(nullptr, uti, kCFStringEncodingUTF8), CFRelease);
    CfOwned<CGImageDestinationRef, CFRelease> dest(
        CGImageDestinationCreateWithData(data.get(), type.get(), 1, nullptr), CFRelease);
    if (!dest) {
        return {};
    }
    CfOwned<CFMutableDictionaryRef, CFRelease> props(
        CFDictionaryCreateMutable(nullptr, 0, &kCFTypeDictionaryKeyCallBacks,
                                  &kCFTypeDictionaryValueCallBacks),
        CFRelease);
    const float quality = 1.0f;
    CfOwned<CFNumberRef, CFRelease> qnum(
        CFNumberCreate(nullptr, kCFNumberFloat32Type, &quality), CFRelease);
    CFDictionarySetValue(props.get(), kCGImageDestinationLossyCompressionQuality, qnum.get());
    if (orientation != 1) {
        CfOwned<CFNumberRef, CFRelease> onum(
            CFNumberCreate(nullptr, kCFNumberIntType, &orientation), CFRelease);
        CFDictionarySetValue(props.get(), kCGImagePropertyOrientation, onum.get());
    }
    CGImageDestinationAddImage(dest.get(), img.get(), props.get());
    if (!CGImageDestinationFinalize(dest.get())) {
        return {};
    }
    const auto* ptr = CFDataGetBytePtr(data.get());
    const auto len = static_cast<size_t>(CFDataGetLength(data.get()));
    return std::vector<uint8_t>(ptr, ptr + len);
}

void test_memory_decode_and_exif() {
    // 1. Valid PNG, JPEG, and WebP in-memory decoding.
    const int w = 4;
    const int h = 4;
    std::vector<uint8_t> solid(w * h * 3);
    for (int i = 0; i < w * h; ++i) {
        solid[3 * i] = 200;
        solid[3 * i + 1] = 80;
        solid[3 * i + 2] = 40;
    }

    auto png = encode_cg_image(w, h, solid, "public.png");
    require(!png.empty(), "Failed to synthesize PNG");
    auto jpeg = encode_cg_image(w, h, solid, "public.jpeg");
    require(!jpeg.empty(), "Failed to synthesize JPEG");
    // Minimal valid 1x1 lossless VP8L WebP (green pixel 0,255,0).
    const std::vector<uint8_t> webp = {
        'R',  'I',  'F',  'F',  0x24, 0x00, 0x00, 0x00, 'W',  'E',  'B',  'P',
        'V',  'P',  '8',  'L',  0x17, 0x00, 0x00, 0x00, 0x2f, 0x00, 0x00, 0x00,
        0x00, 0x07, 0x10, 0xfe, 0x8f, 0xfe, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    };

    char err[256]{};
    VfRgbView view{};
    {
        auto* img = vf_vision_read_rgb_bytes(png.data(), png.size(), 0, &view, err, sizeof(err));
        require(img != nullptr, std::string("PNG decode failed: ") + err);
        require(view.width == 4 && view.height == 4 && view.len == 4 * 4 * 3, "PNG dims mismatch");
        require(view.pixels[0] == 200 && view.pixels[1] == 80 && view.pixels[2] == 40,
                "PNG pixel mismatch");
        vf_vision_free_rgb(img);
    }
    {
        auto* img = vf_vision_read_rgb_bytes(jpeg.data(), jpeg.size(), 0, &view, err, sizeof(err));
        require(img != nullptr, std::string("JPEG decode failed: ") + err);
        require(view.width == 4 && view.height == 4 && view.len == 4 * 4 * 3, "JPEG dims mismatch");
        vf_vision_free_rgb(img);
    }
    {
        auto* img = vf_vision_read_rgb_bytes(webp.data(), webp.size(), 0, &view, err, sizeof(err));
        require(img != nullptr, std::string("WebP decode failed: ") + err);
        require(view.width == 1 && view.height == 1 && view.len == 3, "WebP dims mismatch");
        vf_vision_free_rgb(img);
    }

    // 2. Magic-byte whitelist rejection (GIF, BMP, TIFF, random).
    const std::vector<std::vector<uint8_t>> rejected = {
        {'G', 'I', 'F', '8', '9', 'a', 1, 0, 1, 0, 0, 0, 0},
        {'B', 'M', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {'I', 'I', '*', 0, 8, 0, 0, 0},
        {0x00, 0x01, 0x02, 0x03, 0x04, 0x05},
    };
    for (const auto& bad : rejected) {
        err[0] = '\0';
        auto* img = vf_vision_read_rgb_bytes(bad.data(), bad.size(), 0, &view, err, sizeof(err));
        require(img == nullptr, "Expected non-whitelisted format to be rejected");
    }

    // 3. Header-first decompression bomb guard (16x16 = 256 pixels > limit 100).
    std::vector<uint8_t> big(16 * 16 * 3, 128);
    auto big_png = encode_cg_image(16, 16, big, "public.png");
    require(!big_png.empty(), "Failed to synthesize 16x16 PNG");
    err[0] = '\0';
    auto* bomb = vf_vision_read_rgb_bytes(big_png.data(), big_png.size(), 100, &view, err, sizeof(err));
    require(bomb == nullptr, "Expected max_pixels bomb guard to reject 16x16 under limit=100");

    // 3b. Truncated PNG rejected by CGImageSourceGetStatusAtIndex != kCGImageStatusComplete.
    {
        std::vector<uint8_t> truncated(png.begin(), png.begin() + png.size() / 2);
        err[0] = '\0';
        auto* trunc_img =
            vf_vision_read_rgb_bytes(truncated.data(), truncated.size(), 0, &view, err, sizeof(err));
        require(trunc_img == nullptr, "Expected truncated PNG to be rejected");
    }

    // 4. Deterministic EXIF Orientation (1..8) on an asymmetric 2x3 PNG.
    const int ow = 2;
    const int oh = 3;
    const std::vector<uint8_t> asym = {
        10,  20,  30,   40,  50,  60,  // row 0: (0,0), (1,0)
        70,  80,  90,   100, 110, 120, // row 1: (0,1), (1,1)
        130, 140, 150,  160, 170, 180, // row 2: (0,2), (1,2)
    };
    for (int ori = 1; ori <= 8; ++ori) {
        auto oriented_png = encode_cg_image(ow, oh, asym, "public.png", ori);
        require(!oriented_png.empty(), "Failed to synthesize oriented PNG");
        auto* img = vf_vision_read_rgb_bytes(
            oriented_png.data(), oriented_png.size(), 0, &view, err, sizeof(err));
        require(img != nullptr, std::string("Oriented PNG decode failed: ") + err);
        const int exp_w = ori >= 5 ? oh : ow;
        const int exp_h = ori >= 5 ? ow : oh;
        require(static_cast<int>(view.width) == exp_w && static_cast<int>(view.height) == exp_h,
                "EXIF orientation output dimensions mismatch for ori=" + std::to_string(ori));
        for (int y = 0; y < oh; ++y) {
            for (int x = 0; x < ow; ++x) {
                int dx = x;
                int dy = y;
                switch (ori) {
                    case 2: dx = ow - 1 - x; dy = y; break;
                    case 3: dx = ow - 1 - x; dy = oh - 1 - y; break;
                    case 4: dx = x; dy = oh - 1 - y; break;
                    case 5: dx = y; dy = x; break;
                    case 6: dx = oh - 1 - y; dy = x; break;
                    case 7: dx = oh - 1 - y; dy = ow - 1 - x; break;
                    case 8: dx = y; dy = ow - 1 - x; break;
                    default: break;
                }
                const size_t src_off = static_cast<size_t>(3) * (y * ow + x);
                const size_t dst_off = static_cast<size_t>(3) * (dy * exp_w + dx);
                require(view.pixels[dst_off] == asym[src_off] &&
                            view.pixels[dst_off + 1] == asym[src_off + 1] &&
                            view.pixels[dst_off + 2] == asym[src_off + 2],
                        "EXIF orientation pixel mismatch for ori=" + std::to_string(ori));
            }
        }
        vf_vision_free_rgb(img);
    }
    std::printf("{\"case\":\"memory_decode_and_exif\",\"webp\":%s,\"pass\":true}\n",
                webp.empty() ? "false" : "true");
}

mx::array synth_bf16(const mx::Shape& shape, float scale, uint32_t seed) {
    size_t count = 1;
    for (int d : shape) {
        count *= static_cast<size_t>(d);
    }
    std::vector<float> vals(count);
    uint32_t s = seed;
    for (size_t i = 0; i < count; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = static_cast<float>((s >> 8) & 0xFFFF) / 32768.0f - 1.0f;
        vals[i] = u * scale;
    }
    auto arr = mx::astype(mx::array(vals.data(), shape, mx::float32), mx::bfloat16);
    mx::eval(arr);
    return arr;
}

uint64_t write_synthetic_qwen_shards(
    const std::filesystem::path& dir, const std::string& prefix, int out_hidden,
    std::string& shard1, std::string& shard2) {
    constexpr int hidden = 1152;
    constexpr int inter = 4304;
    constexpr int merged = hidden * 4;
    std::unordered_map<std::string, mx::array> s1;
    std::unordered_map<std::string, mx::array> s2;
    uint64_t expected_bytes = 0;
    uint32_t seed = 1001u + static_cast<uint32_t>(out_hidden);

    auto add = [&](std::unordered_map<std::string, mx::array>& dst, const std::string& name,
                   const mx::Shape& shape, float scale) {
        auto t = synth_bf16(shape, scale, seed++);
        expected_bytes += static_cast<uint64_t>(t.nbytes());
        dst.emplace(prefix + name, std::move(t));
    };

    add(s1, "patch_embed.proj.weight", {hidden, 2, 16, 16, 3}, 0.02f);
    add(s1, "patch_embed.proj.bias", {hidden}, 0.01f);
    add(s1, "pos_embed.weight", {48 * 48, hidden}, 0.02f);
    for (int i = 0; i < 27; ++i) {
        auto& dst = (i < 14) ? s1 : s2;
        const std::string p = "blocks." + std::to_string(i);
        add(dst, p + ".norm1.weight", {hidden}, 1.0f);
        add(dst, p + ".norm1.bias", {hidden}, 0.01f);
        add(dst, p + ".norm2.weight", {hidden}, 1.0f);
        add(dst, p + ".norm2.bias", {hidden}, 0.01f);
        add(dst, p + ".attn.qkv.weight", {hidden * 3, hidden}, 0.015f);
        add(dst, p + ".attn.qkv.bias", {hidden * 3}, 0.01f);
        add(dst, p + ".attn.proj.weight", {hidden, hidden}, 0.015f);
        add(dst, p + ".attn.proj.bias", {hidden}, 0.01f);
        add(dst, p + ".mlp.linear_fc1.weight", {inter, hidden}, 0.015f);
        add(dst, p + ".mlp.linear_fc1.bias", {inter}, 0.01f);
        add(dst, p + ".mlp.linear_fc2.weight", {hidden, inter}, 0.015f);
        add(dst, p + ".mlp.linear_fc2.bias", {hidden}, 0.01f);
    }
    add(s2, "merger.norm.weight", {hidden}, 1.0f);
    add(s2, "merger.norm.bias", {hidden}, 0.01f);
    add(s2, "merger.linear_fc1.weight", {merged, merged}, 0.01f);
    add(s2, "merger.linear_fc1.bias", {merged}, 0.01f);
    add(s2, "merger.linear_fc2.weight", {out_hidden, merged}, 0.01f);
    add(s2, "merger.linear_fc2.bias", {out_hidden}, 0.01f);

    shard1 = (dir / ("qwen_vis_" + std::to_string(out_hidden) + "_1.safetensors")).string();
    shard2 = (dir / ("qwen_vis_" + std::to_string(out_hidden) + "_2.safetensors")).string();
    mx::save_safetensors(shard1, s1, {{"format", "mlx"}});
    mx::save_safetensors(shard2, s2, {{"format", "mlx"}});
    return expected_bytes;
}

// Pre-refactor pure-2D QwenViT reference forward (2D addmm, [1, 16, rows, 80] SDPA, 2D RoPE/merger).
std::vector<float> run_qwen_vision_2d_ref(
    const std::string& shard1, const std::string& shard2, const std::string& prefix,
    const std::vector<float>& pixels, const std::vector<int32_t>& py, const std::vector<int32_t>& px,
    int gh, int gw) {
    constexpr int hidden = 1152;
    constexpr int heads = 16;
    constexpr int head_dim = hidden / heads;
    constexpr int attn_dim = 80;
    constexpr int pos_grid = 48;
    constexpr int merged = hidden * 4;

    std::unordered_map<std::string, mx::array> w;
    for (const auto& path : {shard1, shard2}) {
        auto [tensors, meta] = mx::load_safetensors(path);
        for (auto& [k, v] : tensors) {
            if (k.starts_with(prefix)) {
                w.emplace(k.substr(prefix.size()), std::move(v));
            }
        }
    }
    auto lin = [&](const mx::array& x, const std::string& name) {
        return mx::addmm(w.at(name + ".bias"), x, mx::transpose(w.at(name + ".weight")));
    };
    auto ln = [&](const mx::array& x, const std::string& name) {
        return mx::fast::layer_norm(x, w.at(name + ".weight"), w.at(name + ".bias"), 1e-6f);
    };
    auto rot_half = [](const mx::array& x) {
        auto h = mx::split(x, 2, -1);
        return mx::concatenate({-h[1], h[0]}, -1);
    };
    auto gelu_tanh_ref = [](const mx::array& x) {
        auto s = [&](float v) { return mx::array(v, x.dtype()); };
        auto t = mx::clip(x, s(-10), s(10));
        auto u = s(1) + mx::tanh(s(0.7978845608028654f) * (t + s(0.044715f) * mx::power(t, s(3))));
        auto v = mx::stop_gradient(u);
        return s(0.5f) * x * v + s(0.5f) * t * (u - v);
    };
    auto gelu_ref = [](const mx::array& x) {
        auto s = [&](float v) { return mx::array(v, x.dtype()); };
        return x * (s(1) + mx::erf(x / s(1.4142135623730951f))) / s(2);
    };

    const int rows = gh * gw;
    const mx::array ay(py.data(), {rows}, mx::int32);
    const mx::array ax(px.data(), {rows}, mx::int32);
    const auto h_idx = mx::take(mx::linspace(0.0f, pos_grid - 1.0f, gh), ay, 0);
    const auto w_idx = mx::take(mx::linspace(0.0f, pos_grid - 1.0f, gw), ax, 0);
    const auto lo_h = mx::astype(h_idx, mx::int32);
    const auto lo_w = mx::astype(w_idx, mx::int32);
    const auto hi_h = mx::minimum(lo_h + 1, mx::array(pos_grid - 1));
    const auto hi_w = mx::minimum(lo_w + 1, mx::array(pos_grid - 1));
    const auto dh = h_idx - mx::astype(lo_h, mx::float32);
    const auto dw = w_idx - mx::astype(lo_w, mx::float32);
    const auto& table = w.at("pos_embed.weight");
    auto interp = [&](const mx::array& r, const mx::array& c, const mx::array& coeff) {
        return mx::take(table, r * pos_grid + c, 0) *
               mx::expand_dims(mx::astype(coeff, table.dtype()), -1);
    };
    const auto learned = interp(lo_h, lo_w, (1 - dh) * (1 - dw)) +
                         interp(lo_h, hi_w, (1 - dh) * dw) +
                         interp(hi_h, lo_w, dh * (1 - dw)) +
                         interp(hi_h, hi_w, dh * dw);

    const auto& pw = w.at("patch_embed.proj.weight");
    const auto input = mx::astype(mx::array(pixels.data(), {rows, 2, 16, 16, 3}, mx::float32), pw.dtype());
    auto x = mx::reshape(mx::conv3d(input, pw, {2, 16, 16}) + w.at("patch_embed.proj.bias"),
                         {-1, hidden}) + learned;

    const auto inv_freq = 1.0f / mx::power(
        mx::array(10000.0f), mx::arange(0, head_dim / 2, 2, mx::float32) / (head_dim / 2));
    const auto phase = mx::concatenate({mx::outer(ay, inv_freq), mx::outer(ax, inv_freq)}, -1);
    const auto rotary = mx::reshape(mx::concatenate({phase, phase}, -1), {1, 1, -1, head_dim});
    const auto cosine = mx::cos(rotary);
    const auto sine = mx::sin(rotary);
    for (int i = 0; i < 27; ++i) {
        const std::string p = "blocks." + std::to_string(i);
        const auto qkv_states = mx::transpose(
            mx::reshape(lin(ln(x, p + ".norm1"), p + ".attn.qkv"), {rows, 3, heads, head_dim}),
            {1, 2, 0, 3});
        auto parts = mx::split(qkv_states, 3, 0);
        for (int k = 0; k < 2; ++k) {
            parts[k] = mx::astype(parts[k] * cosine + rot_half(parts[k]) * sine, parts[k].dtype());
        }
        for (auto& st : parts) {
            st = mx::pad(st, {-1}, {0}, {attn_dim - head_dim});
        }
        auto attn = mx::fast::scaled_dot_product_attention(
            parts[0], parts[1], parts[2], 1.0f / std::sqrt(float(head_dim)));
        attn = mx::slice(attn, {0, 0, 0, 0}, {1, heads, rows, head_dim});
        attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {rows, hidden});
        auto res = x + lin(attn, p + ".attn.proj");
        x = res + lin(gelu_tanh_ref(lin(ln(res, p + ".norm2"), p + ".mlp.linear_fc1")),
                      p + ".mlp.linear_fc2");
    }
    auto out = lin(gelu_ref(lin(mx::reshape(ln(x, "merger.norm"), {-1, merged}), "merger.linear_fc1")),
                   "merger.linear_fc2");
    auto out_f32 = mx::contiguous(mx::astype(out, mx::float32));
    mx::eval(out_f32);
    return std::vector<float>(out_f32.data<float>(), out_f32.data<float>() + out_f32.size());
}

void test_generalized_qwen_vision_and_grid_t_parity(const std::filesystem::path& work) {
    char err[512]{};

    // Case A: vision_tower. prefix + custom out_hidden_size=4608 (Ling-3.2-air width) across 2 shards.
    std::string s1_4608, s2_4608;
    const uint64_t expected_bytes_4608 =
        write_synthetic_qwen_shards(work, "vision_tower.", 4608, s1_4608, s2_4608);
    {
        const char* shards[2] = {s1_4608.c_str(), s2_4608.c_str()};
        VfVision* vision = vf_vision_load_shards(shards, 2, "vision_tower.", 4608, err, sizeof(err));
        require(vision != nullptr, std::string("Load vision_tower. 4608 failed: ") + err);
        const uint64_t reported_bytes = vf_vision_weight_bytes(vision);
        require(reported_bytes == expected_bytes_4608,
                "vf_vision_weight_bytes mismatch: got " + std::to_string(reported_bytes) +
                    " expected " + std::to_string(expected_bytes_4608));

        // Grid T=2 vs independent T=1 bit-exact 0-ULP parity on grid_h=4, grid_w=4.
        constexpr uint32_t gh = 4;
        constexpr uint32_t gw = 4;
        constexpr uint32_t pe = 16;
        constexpr size_t frame_patches = gh * gw;
        constexpr size_t patch_elems = 2 * pe * pe * 3;
        std::vector<int32_t> py1(frame_patches), px1(frame_patches);
        require(fill_patch_coordinates(gh, gw, py1.data(), px1.data(), frame_patches),
                "patch coordinates failed");

        std::vector<float> frame0(frame_patches * patch_elems);
        std::vector<float> frame1(frame_patches * patch_elems);
        for (size_t i = 0; i < frame0.size(); ++i) {
            frame0[i] = std::sin(static_cast<float>(i) * 0.013f);
            frame1[i] = std::cos(static_cast<float>(i) * 0.019f + 0.7f);
        }

        auto run_one = [&](const std::vector<float>& buf) {
            VfImageEmbedding* emb = vf_vision_encode_coords_thw(
                vision, buf.data(), buf.size(), py1.data(), px1.data(), frame_patches,
                1, gh, gw, pe, err, sizeof(err));
            require(emb != nullptr, std::string("grid_t=1 encode failed: ") + err);
            std::vector<float> out((gh / 2) * (gw / 2) * 4608);
            require(vf_vision_embedding_copy(emb, out.data(), out.size(), err, sizeof(err)),
                    std::string("copy failed: ") + err);
            vf_vision_embedding_free(emb);
            return out;
        };

        const auto out0 = run_one(frame0);
        const auto out1 = run_one(frame1);
        for (float v : out0) {
            require(std::isfinite(v), "Non-finite output in frame0");
        }

        // Strict 0-ULP baseline check against the pre-refactor pure-2D forward on grid_t=1.
        const auto ref0 = run_qwen_vision_2d_ref(s1_4608, s2_4608, "vision_tower.", frame0, py1, px1, gh, gw);
        require(ref0.size() == out0.size() &&
                    std::memcmp(ref0.data(), out0.data(), out0.size() * sizeof(float)) == 0,
                "grid_t=1 output diverged from pre-refactor pure-2D baseline");

        std::vector<float> both_frames;
        both_frames.reserve(frame0.size() + frame1.size());
        both_frames.insert(both_frames.end(), frame0.begin(), frame0.end());
        both_frames.insert(both_frames.end(), frame1.begin(), frame1.end());
        std::vector<int32_t> py2;
        std::vector<int32_t> px2;
        py2.insert(py2.end(), py1.begin(), py1.end());
        py2.insert(py2.end(), py1.begin(), py1.end());
        px2.insert(px2.end(), px1.begin(), px1.end());
        px2.insert(px2.end(), px1.begin(), px1.end());

        VfImageEmbedding* emb2 = vf_vision_encode_coords_thw(
            vision, both_frames.data(), both_frames.size(), py2.data(), px2.data(),
            frame_patches * 2, 2, gh, gw, pe, err, sizeof(err));
        require(emb2 != nullptr, std::string("grid_t=2 encode failed: ") + err);
        std::vector<float> out2(out0.size() + out1.size());
        require(vf_vision_embedding_copy(emb2, out2.data(), out2.size(), err, sizeof(err)),
                std::string("copy grid_t=2 failed: ") + err);
        vf_vision_embedding_free(emb2);

        const bool half0_exact = std::memcmp(out2.data(), out0.data(), out0.size() * sizeof(float)) == 0;
        const bool half1_exact =
            std::memcmp(out2.data() + out0.size(), out1.data(), out1.size() * sizeof(float)) == 0;
        if (!half0_exact || !half1_exact) {
            float m0 = 0.0f, m1 = 0.0f;
            size_t d0 = 0, d1 = 0;
            for (size_t i = 0; i < out0.size(); ++i) {
                if (out2[i] != out0[i]) { ++d0; m0 = std::max(m0, std::fabs(out2[i] - out0[i])); }
                if (out2[out0.size() + i] != out1[i]) { ++d1; m1 = std::max(m1, std::fabs(out2[out0.size() + i] - out1[i])); }
            }
            throw std::runtime_error("grid_t=2 diverged: d0=" + std::to_string(d0) + " m0=" + std::to_string(m0) + " d1=" + std::to_string(d1) + " m1=" + std::to_string(m1));
        }

        // Realistic non-4x4 frame size (8x8 patches = 128x128 RGB, 16 merged tokens/frame, grid_t=2).
        const uint32_t rgh = 8, rgw = 8;
        const size_t rpatches = static_cast<size_t>(rgh) * rgw;
        const size_t rmerged = (rgh / 2) * (rgw / 2);
        std::vector<int32_t> rpy1(rpatches), rpx1(rpatches);
        size_t ridx = 0;
        for (uint32_t by = 0; by < rgh; by += 2) {
            for (uint32_t bx = 0; bx < rgw; bx += 2) {
                for (uint32_t dy = 0; dy < 2; ++dy) {
                    for (uint32_t dx = 0; dx < 2; ++dx) {
                        rpy1[ridx] = static_cast<int32_t>(by + dy);
                        rpx1[ridx] = static_cast<int32_t>(bx + dx);
                        ++ridx;
                    }
                }
            }
        }
        std::vector<float> rframe0(rpatches * patch_elems);
        std::vector<float> rframe1(rpatches * patch_elems);
        for (size_t i = 0; i < rframe0.size(); ++i) {
            rframe0[i] = std::sin(static_cast<float>(i % 251) * 0.041f);
            rframe1[i] = std::cos(static_cast<float>((i + 19) % 257) * 0.037f);
        }
        VfImageEmbedding* remb0 = vf_vision_encode_coords_thw(
            vision, rframe0.data(), rframe0.size(), rpy1.data(), rpx1.data(),
            rpatches, 1, rgh, rgw, pe, err, sizeof(err));
        require(remb0 != nullptr, std::string("8x8 grid_t=1 frame0 failed: ") + err);
        VfImageEmbedding* remb1 = vf_vision_encode_coords_thw(
            vision, rframe1.data(), rframe1.size(), rpy1.data(), rpx1.data(),
            rpatches, 1, rgh, rgw, pe, err, sizeof(err));
        require(remb1 != nullptr, std::string("8x8 grid_t=1 frame1 failed: ") + err);
        std::vector<float> rout0(rmerged * 4608);
        std::vector<float> rout1(rmerged * 4608);
        require(vf_vision_embedding_copy(remb0, rout0.data(), rout0.size(), err, sizeof(err)),
                std::string("copy 8x8 frame0 failed: ") + err);
        require(vf_vision_embedding_copy(remb1, rout1.data(), rout1.size(), err, sizeof(err)),
                std::string("copy 8x8 frame1 failed: ") + err);
        vf_vision_embedding_free(remb0);
        vf_vision_embedding_free(remb1);

        std::vector<float> rboth;
        rboth.reserve(rframe0.size() + rframe1.size());
        rboth.insert(rboth.end(), rframe0.begin(), rframe0.end());
        rboth.insert(rboth.end(), rframe1.begin(), rframe1.end());
        std::vector<int32_t> rpy2, rpx2;
        rpy2.insert(rpy2.end(), rpy1.begin(), rpy1.end());
        rpy2.insert(rpy2.end(), rpy1.begin(), rpy1.end());
        rpx2.insert(rpx2.end(), rpx1.begin(), rpx1.end());
        rpx2.insert(rpx2.end(), rpx1.begin(), rpx1.end());
        VfImageEmbedding* remb2 = vf_vision_encode_coords_thw(
            vision, rboth.data(), rboth.size(), rpy2.data(), rpx2.data(),
            rpatches * 2, 2, rgh, rgw, pe, err, sizeof(err));
        require(remb2 != nullptr, std::string("8x8 grid_t=2 encode failed: ") + err);
        std::vector<float> rout2(rout0.size() + rout1.size());
        require(vf_vision_embedding_copy(remb2, rout2.data(), rout2.size(), err, sizeof(err)),
                std::string("copy 8x8 grid_t=2 failed: ") + err);
        vf_vision_embedding_free(remb2);
        require(std::memcmp(rout2.data(), rout0.data(), rout0.size() * sizeof(float)) == 0,
                "8x8 grid_t=2 slice 0 diverged from grid_t=1");
        require(std::memcmp(rout2.data() + rout0.size(), rout1.data(), rout1.size() * sizeof(float)) == 0,
                "8x8 grid_t=2 slice 1 diverged from grid_t=1");
        vf_vision_free(vision);
    }
    std::filesystem::remove(s1_4608);
    std::filesystem::remove(s2_4608);

    // Case B: model.visual. prefix with auto-detected prefix (nullptr) across 2 shards.
    std::string s1_2048, s2_2048;
    const uint64_t expected_bytes_2048 =
        write_synthetic_qwen_shards(work, "model.visual.", 2048, s1_2048, s2_2048);
    {
        const char* shards[2] = {s1_2048.c_str(), s2_2048.c_str()};
        VfVision* vision = vf_vision_load_shards(shards, 2, nullptr, 0, err, sizeof(err));
        require(vision != nullptr, std::string("Auto-detect model.visual. failed: ") + err);
        require(vf_vision_weight_bytes(vision) == expected_bytes_2048,
                "model.visual. weight_bytes mismatch");
        vf_vision_free(vision);
    }
    std::filesystem::remove(s1_2048);
    std::filesystem::remove(s2_2048);

    // Case C: Bailing/Ling-3.2 (model.visual.* + disable_merger_proj + linear_proj.0/2 [2560, 4608] -> [2560, 2560]).
    {
        constexpr int hidden = 1152;
        constexpr int inter = 4304;
        constexpr int merged = hidden * 4;
        constexpr int proj_dim = 2560;
        std::unordered_map<std::string, mx::array> s1, s2;
        uint64_t expected_bailing_bytes = 0;
        uint32_t seed = 40409u;
        auto add_raw = [&](std::unordered_map<std::string, mx::array>& dst,
                           const std::string& full_name, const mx::Shape& shape, float scale) {
            mx::array arr = synth_bf16(shape, scale, seed++);
            expected_bailing_bytes += static_cast<uint64_t>(arr.nbytes());
            dst.emplace(full_name, std::move(arr));
        };
        auto add_vis = [&](std::unordered_map<std::string, mx::array>& dst,
                           const std::string& suffix, const mx::Shape& shape, float scale) {
            add_raw(dst, "model.visual." + suffix, shape, scale);
        };
        add_vis(s1, "patch_embed.proj.weight", {hidden, 2, 16, 16, 3}, 0.02f);
        add_vis(s1, "patch_embed.proj.bias", {hidden}, 0.01f);
        add_vis(s1, "pos_embed.weight", {48 * 48, hidden}, 0.02f);
        for (int i = 0; i < 27; ++i) {
            auto& dst = (i < 14) ? s1 : s2;
            const std::string p = "blocks." + std::to_string(i);
            add_vis(dst, p + ".norm1.weight", {hidden}, 1.0f);
            add_vis(dst, p + ".norm1.bias", {hidden}, 0.01f);
            add_vis(dst, p + ".norm2.weight", {hidden}, 1.0f);
            add_vis(dst, p + ".norm2.bias", {hidden}, 0.01f);
            add_vis(dst, p + ".attn.qkv.weight", {hidden * 3, hidden}, 0.015f);
            add_vis(dst, p + ".attn.qkv.bias", {hidden * 3}, 0.01f);
            add_vis(dst, p + ".attn.proj.weight", {hidden, hidden}, 0.015f);
            add_vis(dst, p + ".attn.proj.bias", {hidden}, 0.01f);
            add_vis(dst, p + ".mlp.linear_fc1.weight", {inter, hidden}, 0.015f);
            add_vis(dst, p + ".mlp.linear_fc1.bias", {inter}, 0.01f);
            add_vis(dst, p + ".mlp.linear_fc2.weight", {hidden, inter}, 0.015f);
            add_vis(dst, p + ".mlp.linear_fc2.bias", {hidden}, 0.01f);
        }
        add_vis(s2, "merger.norm.weight", {hidden}, 1.0f);
        add_vis(s2, "merger.norm.bias", {hidden}, 0.01f);
        add_raw(s2, "linear_proj.0.weight", {proj_dim, merged}, 0.01f);
        add_raw(s2, "linear_proj.0.bias", {proj_dim}, 0.01f);
        add_raw(s2, "linear_proj.2.weight", {proj_dim, proj_dim}, 0.01f);
        add_raw(s2, "linear_proj.2.bias", {proj_dim}, 0.01f);

        const std::string bs1 = (work / "bailing_vis_1.safetensors").string();
        const std::string bs2 = (work / "bailing_vis_2.safetensors").string();
        mx::save_safetensors(bs1, s1, {{"format", "mlx"}});
        mx::save_safetensors(bs2, s2, {{"format", "mlx"}});

        const char* shards[2] = {bs1.c_str(), bs2.c_str()};
        VfVision* vision = vf_vision_load_shards(shards, 2, "model.visual.", proj_dim, err, sizeof(err));
        require(vision != nullptr, std::string("Load Bailing linear_proj vision failed: ") + err);
        require(vf_vision_weight_bytes(vision) == expected_bailing_bytes,
                "Bailing vision weight_bytes must include model.visual.* and linear_proj.*");

        constexpr uint32_t gh = 4;
        constexpr uint32_t gw = 4;
        constexpr uint32_t pe = 16;
        constexpr size_t frame_patches = gh * gw;
        constexpr size_t patch_elems = 2 * pe * pe * 3;
        std::vector<int32_t> py(frame_patches), px(frame_patches);
        require(fill_patch_coordinates(gh, gw, py.data(), px.data(), frame_patches),
                "Bailing patch coordinates failed");
        std::vector<float> f0(frame_patches * patch_elems);
        for (size_t i = 0; i < f0.size(); ++i) {
            f0[i] = std::sin(static_cast<float>(i) * 0.017f);
        }

        VfImageEmbedding* emb = vf_vision_encode_coords_thw(
            vision, f0.data(), f0.size(), py.data(), px.data(), frame_patches,
            1, gh, gw, pe, err, sizeof(err));
        require(emb != nullptr, std::string("Bailing vision encode failed: ") + err);
        std::vector<float> out((gh / 2) * (gw / 2) * proj_dim);
        require(vf_vision_embedding_copy(emb, out.data(), out.size(), err, sizeof(err)),
                std::string("Bailing vision copy failed: ") + err);
        vf_vision_embedding_free(emb);

        // Independent reference forward for Bailing (merger.norm -> linear_proj.0 -> gelu -> linear_proj.2).
        std::unordered_map<std::string, mx::array> w;
        for (const auto& path : {bs1, bs2}) {
            auto [tensors, meta] = mx::load_safetensors(path);
            for (auto& [k, v] : tensors) {
                if (k.starts_with("model.visual.")) {
                    w.emplace(k.substr(13), std::move(v));
                } else if (k.starts_with("linear_proj.")) {
                    w.emplace(k, std::move(v));
                }
            }
        }
        auto lin = [&](const mx::array& x, const std::string& name) {
            return mx::addmm(w.at(name + ".bias"), x, mx::transpose(w.at(name + ".weight")));
        };
        auto ln = [&](const mx::array& x, const std::string& name) {
            return mx::fast::layer_norm(x, w.at(name + ".weight"), w.at(name + ".bias"), 1e-6f);
        };
        auto rot_half = [](const mx::array& x) {
            auto h = mx::split(x, 2, -1);
            return mx::concatenate({-h[1], h[0]}, -1);
        };
        auto gelu_tanh_ref = [](const mx::array& x) {
            auto s = [&](float v) { return mx::array(v, x.dtype()); };
            auto t = mx::clip(x, s(-10), s(10));
            auto u = s(1) + mx::tanh(s(0.7978845608028654f) * (t + s(0.044715f) * mx::power(t, s(3))));
            auto v = mx::stop_gradient(u);
            return s(0.5f) * x * v + s(0.5f) * t * (u - v);
        };
        auto gelu_ref = [](const mx::array& x) {
            auto s = [&](float v) { return mx::array(v, x.dtype()); };
            return x * (s(1) + mx::erf(x / s(1.4142135623730951f))) / s(2);
        };
        const int rows = gh * gw;
        const mx::array ay(py.data(), {rows}, mx::int32);
        const mx::array ax(px.data(), {rows}, mx::int32);
        const auto h_idx = mx::take(mx::linspace(0.0f, 47.0f, gh), ay, 0);
        const auto w_idx = mx::take(mx::linspace(0.0f, 47.0f, gw), ax, 0);
        const auto lo_h = mx::astype(h_idx, mx::int32);
        const auto lo_w = mx::astype(w_idx, mx::int32);
        const auto hi_h = mx::minimum(lo_h + 1, mx::array(47));
        const auto hi_w = mx::minimum(lo_w + 1, mx::array(47));
        const auto dh = h_idx - mx::astype(lo_h, mx::float32);
        const auto dw = w_idx - mx::astype(lo_w, mx::float32);
        const auto& table = w.at("pos_embed.weight");
        auto interp = [&](const mx::array& r, const mx::array& c, const mx::array& coeff) {
            return mx::take(table, r * 48 + c, 0) * mx::expand_dims(mx::astype(coeff, table.dtype()), -1);
        };
        const auto learned = interp(lo_h, lo_w, (1 - dh) * (1 - dw)) +
                             interp(lo_h, hi_w, (1 - dh) * dw) +
                             interp(hi_h, lo_w, dh * (1 - dw)) +
                             interp(hi_h, hi_w, dh * dw);
        const auto& pw = w.at("patch_embed.proj.weight");
        auto x = mx::reshape(
            mx::conv3d(mx::astype(mx::array(f0.data(), {rows, 2, 16, 16, 3}, mx::float32), pw.dtype()),
                       pw, {2, 16, 16}) + w.at("patch_embed.proj.bias"),
            {-1, hidden}) + learned;
        const auto inv_freq = 1.0f / mx::power(
            mx::array(10000.0f), mx::arange(0, 36, 2, mx::float32) / 36.0f);
        const auto phase = mx::concatenate({mx::outer(ay, inv_freq), mx::outer(ax, inv_freq)}, -1);
        const auto rotary = mx::reshape(mx::concatenate({phase, phase}, -1), {1, 1, -1, 72});
        const auto cosine = mx::cos(rotary);
        const auto sine = mx::sin(rotary);
        for (int i = 0; i < 27; ++i) {
            const std::string p = "blocks." + std::to_string(i);
            const auto qkv_states = mx::transpose(
                mx::reshape(lin(ln(x, p + ".norm1"), p + ".attn.qkv"), {rows, 3, 16, 72}),
                {1, 2, 0, 3});
            auto parts = mx::split(qkv_states, 3, 0);
            for (int k = 0; k < 2; ++k) {
                parts[k] = mx::astype(parts[k] * cosine + rot_half(parts[k]) * sine, parts[k].dtype());
            }
            for (auto& st : parts) {
                st = mx::pad(st, {-1}, {0}, {8});
            }
            auto attn = mx::fast::scaled_dot_product_attention(
                parts[0], parts[1], parts[2], 1.0f / std::sqrt(72.0f));
            attn = mx::slice(attn, {0, 0, 0, 0}, {1, 16, rows, 72});
            attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {rows, hidden});
            auto res = x + lin(attn, p + ".attn.proj");
            x = res + lin(gelu_tanh_ref(lin(ln(res, p + ".norm2"), p + ".mlp.linear_fc1")),
                          p + ".mlp.linear_fc2");
        }
        auto ref_out = lin(gelu_ref(lin(mx::reshape(ln(x, "merger.norm"), {-1, merged}), "linear_proj.0")),
                           "linear_proj.2");
        auto ref_f32 = mx::contiguous(mx::astype(ref_out, mx::float32));
        mx::eval(ref_f32);
        require(ref_f32.size() == out.size() &&
                    std::memcmp(ref_f32.data<float>(), out.data(), out.size() * sizeof(float)) == 0,
                "Bailing linear_proj vision output diverged from independent reference");
        vf_vision_free(vision);

        // Verify PyTorch [O, C, T, H, W] Conv3d patch_embed.proj.weight layout matches MLX [O, T, H, W, C] at 0 ULP.
        {
            auto s1_torch = s1;
            mx::array pw_torch = mx::contiguous(
                mx::transpose(s1_torch.at("model.visual.patch_embed.proj.weight"), {0, 4, 1, 2, 3}));
            mx::eval(pw_torch);
            s1_torch.insert_or_assign("model.visual.patch_embed.proj.weight", std::move(pw_torch));
            const std::string bs1_torch = (work / "bailing_vis_torch_1.safetensors").string();
            mx::save_safetensors(bs1_torch, s1_torch, {{"format", "mlx"}});

            const char* torch_shards[2] = {bs1_torch.c_str(), bs2.c_str()};
            VfVision* vision_torch =
                vf_vision_load_shards(torch_shards, 2, "model.visual.", proj_dim, err, sizeof(err));
            require(vision_torch != nullptr,
                    std::string("Load PyTorch-layout Bailing vision failed: ") + err);
            require(vf_vision_weight_bytes(vision_torch) == expected_bailing_bytes,
                    "PyTorch-layout Bailing vision weight_bytes mismatch");
            VfImageEmbedding* emb_torch = vf_vision_encode_coords_thw(
                vision_torch, f0.data(), f0.size(), py.data(), px.data(), frame_patches,
                1, gh, gw, pe, err, sizeof(err));
            require(emb_torch != nullptr,
                    std::string("PyTorch-layout Bailing vision encode failed: ") + err);
            std::vector<float> out_torch(out.size());
            require(vf_vision_embedding_copy(emb_torch, out_torch.data(), out_torch.size(), err, sizeof(err)),
                    std::string("PyTorch-layout Bailing vision copy failed: ") + err);
            vf_vision_embedding_free(emb_torch);
            vf_vision_free(vision_torch);
            std::filesystem::remove(bs1_torch);
            require(std::memcmp(out_torch.data(), out.data(), out.size() * sizeof(float)) == 0,
                    "PyTorch [O, C, T, H, W] patch_embed layout diverged from MLX [O, T, H, W, C] layout");
        }

        std::filesystem::remove(bs1);
        std::filesystem::remove(bs2);
    }

    std::printf(
        "{\"case\":\"generalized_qwen_vision\",\"width_4608\":true,\"model_visual\":true,"
        "\"bailing_linear_proj_zero_ulp\":true,\"grid_t2_zero_ulp\":true,\"pass\":true}\n");
}

std::vector<uint8_t> encode_cg_rgba_png(int width, int height, const std::vector<uint8_t>& rgba_straight) {
    // Convert straight RGBA to premultiplied RGBA for CGBitmapContext.
    std::vector<uint8_t> premul(static_cast<size_t>(width) * height * 4);
    for (size_t i = 0; i < static_cast<size_t>(width) * height; ++i) {
        const uint32_t a = rgba_straight[4 * i + 3];
        premul[4 * i] = static_cast<uint8_t>((rgba_straight[4 * i] * a + 127) / 255);
        premul[4 * i + 1] = static_cast<uint8_t>((rgba_straight[4 * i + 1] * a + 127) / 255);
        premul[4 * i + 2] = static_cast<uint8_t>((rgba_straight[4 * i + 2] * a + 127) / 255);
        premul[4 * i + 3] = static_cast<uint8_t>(a);
    }
    CfOwned<CGColorSpaceRef, CGColorSpaceRelease> cs(
        CGColorSpaceCreateWithName(kCGColorSpaceSRGB), CGColorSpaceRelease);
    CfOwned<CGContextRef, CGContextRelease> ctx(
        CGBitmapContextCreate(premul.data(), width, height, 8, width * 4, cs.get(),
                              kCGBitmapByteOrder32Big |
                                  static_cast<CGBitmapInfo>(kCGImageAlphaPremultipliedLast)),
        CGContextRelease);
    require(ctx != nullptr, "Failed to create RGBA CGBitmapContext");
    CfOwned<CGImageRef, CGImageRelease> img(CGBitmapContextCreateImage(ctx.get()), CGImageRelease);
    require(img != nullptr, "Failed to create RGBA CGImage");
    CfOwned<CFMutableDataRef, CFRelease> data(CFDataCreateMutable(nullptr, 0), CFRelease);
    CfOwned<CFStringRef, CFRelease> type(
        CFStringCreateWithCString(nullptr, "public.png", kCFStringEncodingUTF8), CFRelease);
    CfOwned<CGImageDestinationRef, CFRelease> dest(
        CGImageDestinationCreateWithData(data.get(), type.get(), 1, nullptr), CFRelease);
    require(dest != nullptr, "Failed to create RGBA PNG destination");
    CGImageDestinationAddImage(dest.get(), img.get(), nullptr);
    require(CGImageDestinationFinalize(dest.get()), "Failed to finalize RGBA PNG");
    const auto* ptr = CFDataGetBytePtr(data.get());
    const auto len = static_cast<size_t>(CFDataGetLength(data.get()));
    return std::vector<uint8_t>(ptr, ptr + len);
}

void test_checkerboard_rgba_decode() {
    const int w = 16;
    const int h = 16;
    std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4, 0);
    // Opaque pixel at (2, 3) = (10, 200, 30, 255).
    const size_t opaque_idx = (static_cast<size_t>(3) * w + 2) * 4;
    rgba[opaque_idx] = 10;
    rgba[opaque_idx + 1] = 200;
    rgba[opaque_idx + 2] = 30;
    rgba[opaque_idx + 3] = 255;

    auto png = encode_cg_rgba_png(w, h, rgba);
    require(!png.empty(), "Failed to synthesize RGBA PNG");

    char err[256]{};
    VfRgbView view{};
    auto* img = vf_vision_read_rgb_bytes_checkerboard(png.data(), png.size(), 0, &view, err, sizeof(err));
    require(img != nullptr, std::string("Checkerboard RGBA decode failed: ") + err);
    require(view.width == 16 && view.height == 16 && view.len == 16 * 16 * 3,
            "Checkerboard output dimensions mismatch");

    auto pixel_at = [&](int x, int y) {
        const size_t off = (static_cast<size_t>(y) * w + x) * 3;
        return std::tuple<uint8_t, uint8_t, uint8_t>(
            view.pixels[off], view.pixels[off + 1], view.pixels[off + 2]);
    };
    require(pixel_at(0, 0) == std::make_tuple(uint8_t{204}, uint8_t{204}, uint8_t{204}),
            "Checkerboard (0,0) expected 204");
    require(pixel_at(8, 0) == std::make_tuple(uint8_t{153}, uint8_t{153}, uint8_t{153}),
            "Checkerboard (8,0) expected 153");
    require(pixel_at(0, 8) == std::make_tuple(uint8_t{153}, uint8_t{153}, uint8_t{153}),
            "Checkerboard (0,8) expected 153");
    require(pixel_at(8, 8) == std::make_tuple(uint8_t{204}, uint8_t{204}, uint8_t{204}),
            "Checkerboard (8,8) expected 204");
    require(pixel_at(2, 3) == std::make_tuple(uint8_t{10}, uint8_t{200}, uint8_t{30}),
            "Checkerboard opaque pixel (2,3) mismatch");
    vf_vision_free_rgb(img);

    std::printf("{\"case\":\"checkerboard_rgba\",\"pass\":true}\n");
}

mx::array stock_inkling_rope(const mx::array& x, const mx::array& cosine, const mx::array& sine) {
    return mx::astype(mx::astype(x, mx::float32) * cosine +
                          mx::astype(Inkling2Vision::Block::rotate_pairs(x), mx::float32) * sine,
                      x.dtype());
}

void require_vision_compile_device(const mx::array& output, mx::Device device) {
    bool compiled = false;
    std::vector<mx::array> stack{output};
    while (!stack.empty()) {
        auto node = std::move(stack.back());
        stack.pop_back();
        if (!node.has_primitive()) {
            continue;
        }
        if (std::string_view(node.primitive().name()).starts_with("Compiled")) {
            require(node.primitive().stream().device == device, "Vision compiled primitive uses the wrong device");
            compiled = true;
        }
        stack.insert(stack.end(), node.inputs().begin(), node.inputs().end());
    }
    require(compiled == (device == mx::Device::gpu), "Vision fusion must compile only on the GPU");
}

std::vector<const void*> poison_vision_pool(const mx::Shape& shape) {
    mx::synchronize();
    mx::clear_cache();
    size_t count = 1;
    for (int extent : shape) {
        count *= static_cast<size_t>(extent);
    }
    constexpr uint16_t qnan = 0x7fc5;
    std::vector<mx::array> buffers;
    std::vector<const void*> addresses;
    for (int i = 0; i < 12; ++i) {
        mx::array bits(mx::allocator::malloc(count * sizeof(uint16_t)), shape, mx::uint16);
        std::fill_n(bits.data<uint16_t>(), count, qnan);
        auto poisoned = mx::view(bits, mx::bfloat16);
        auto raw = mx::view(poisoned, mx::uint16);
        mx::eval(raw);
        require(raw.data<uint16_t>()[0] == qnan && raw.data<uint16_t>()[count - 1] == qnan,
                "Vision pool requires BF16 qNaN bits");
        addresses.push_back(raw.data<uint16_t>());
        buffers.push_back(std::move(raw));
    }
    mx::synchronize();
    return addresses;
}

void require_vision_bits(const mx::array& stock, const mx::array& fused, const std::string& label) {
    require(stock.shape() == fused.shape() && stock.dtype() == mx::bfloat16 &&
                fused.dtype() == mx::bfloat16 && stock.flags().row_contiguous && fused.flags().row_contiguous,
            label + " must produce contiguous BF16 outputs of the same shape");
    require(std::memcmp(stock.data<uint16_t>(), fused.data<uint16_t>(), stock.nbytes()) == 0,
            label + " must match stock bitwise");
}

template <typename Fused, typename Stock>
void check_vision_elementwise(const std::string& label, const std::vector<mx::array>& inputs,
                              Fused fused, Stock stock) {
    std::vector<mx::array> snapshots;
    for (const auto& input : inputs) {
        auto raw = mx::view(input, mx::uint16);
        mx::eval(raw);
        mx::synchronize();
        snapshots.push_back(mx::view(mx::array(raw.data<uint16_t>(), input.shape(), mx::uint16),
                                     mx::bfloat16));
    }
    mx::eval(snapshots);
    mx::synchronize();
    for (auto device : {mx::Device::gpu, mx::Device::cpu, mx::Device::gpu}) {
        mx::set_default_device(device);
        const auto expected = stock(snapshots);
        std::vector<mx::array> siblings_ref;
        for (const auto& snapshot : snapshots) {
            siblings_ref.push_back(mx::negative(snapshot));
        }
        mx::eval(expected);
        mx::eval(siblings_ref);
        mx::synchronize();
        auto addresses = device == mx::Device::gpu ? poison_vision_pool(expected.shape())
                                                   : std::vector<const void*>{};
        const mx::array result = fused(inputs);
        require_vision_compile_device(result, device);
        std::vector<mx::array> all_results{result};
        for (const auto& input : inputs) {
            all_results.push_back(mx::negative(input));
        }
        mx::eval(all_results);
        mx::synchronize();
        require_vision_bits(expected, result, label);
        require(result.data<uint16_t>()[0] == 0x8000, label + " must preserve output negative zero");
        for (size_t i = 0; i < inputs.size(); ++i) {
            require_vision_bits(snapshots[i], inputs[i], label + " shared input");
            require_vision_bits(siblings_ref[i], all_results[i + 1], label + " sibling output");
        }
        if (device == mx::Device::gpu) {
            require(std::find(addresses.begin(), addresses.end(), result.data<uint16_t>()) != addresses.end(),
                    label + " must reuse a poisoned pool address");
        }
    }
    std::printf("%s GPU/CPU/GPU routing, signed zero, shared inputs and qNaN pool reuse passed\n",
                label.c_str());
}

mx::array stock_qwen_rope(const mx::array& x, const mx::array& cosine, const mx::array& sine) {
    const auto halves = mx::split(x, 2, -1);
    return mx::astype(x * cosine + mx::concatenate({-halves[1], halves[0]}, -1) * sine, x.dtype());
}

void test_qwen_rope_dispatch() {
    constexpr int seq = 64;
    std::vector<uint16_t> bits(seq * heads * head_dim);
    for (size_t i = 0; i < bits.size(); ++i) {
        bits[i] = i % 3 == 0 ? 0xbe80 : 0x3e00;
    }
    bits[0] = 0x8000;
    bits[head_dim / 2] = 0x0000;
    const auto input = mx::view(mx::array(bits.data(), {1, heads, seq, head_dim}, mx::uint16), mx::bfloat16);
    const auto phase = mx::reshape(mx::arange(seq * head_dim, mx::float32) * 0.013f, {1, 1, seq, head_dim});
    const auto cosine = mx::cos(phase);
    const auto sine = mx::sin(phase);
    mx::eval(input, cosine, sine);
    check_vision_elementwise("Qwen RoPE", {input},
        [&](const auto& x) { return VisionBlock::apply_rope(x[0], cosine, sine); },
        [&](const auto& x) { return stock_qwen_rope(x[0], cosine, sine); });
}

void test_inkling_fusion_dispatch() {
    require(mx::default_device() == mx::Device::gpu, "Inkling fusion tests require a GPU");
    constexpr int count = 65536;
    std::vector<uint16_t> bits(count);
    for (int i = 0; i < count; ++i) {
        bits[i] = i % 3 == 0 ? 0xbe80 : 0x3e00;
    }
    bits[0] = 0x8000;
    bits[1] = 0;
    const mx::Shape q_shape{1, 16, 64, 64};
    const std::vector<float> ones(count, 1.0f);
    auto input = mx::view(mx::array(bits.data(), q_shape, mx::uint16), mx::bfloat16);
    auto cosine = mx::array(ones.data(), {1, 1, 64, 64}, mx::float32);
    auto sine = mx::array(ones.data(), {1, 1, 64, 64}, mx::float32);
    mx::eval(input, cosine, sine);
    check_vision_elementwise("Inkling RoPE", {input},
        [&](const auto& x) { return Inkling2Vision::Block::apply_rope(x[0], cosine, sine); },
        [&](const auto& x) { return stock_inkling_rope(x[0], cosine, sine); });

    auto residual = mx::reshape(input, {64, 1024});
    auto gamma = mx::astype(mx::array(ones.data(), {1024}, mx::float32), mx::bfloat16);
    auto projection = mx::copy(residual);
    mx::eval(residual, gamma, projection);
    check_vision_elementwise("Inkling residual", {residual, projection},
        [&](const auto& x) { return Inkling2Vision::Block::layer_scale_residual(x[0], gamma, x[1]); },
        [&](const auto& x) { return x[0] + gamma * x[1]; });
}

mx::array stock_glm_rope(const mx::array& x, const mx::array& c, const mx::array& s) {
    const int rows = x.shape(0);
    auto f = mx::astype(x, mx::float32);
    auto lo = mx::slice(f, {0, 0, 0}, {rows, 16, 32});
    auto hi = mx::slice(f, {0, 0, 32}, {rows, 16, 64});
    return mx::astype(f * c + mx::concatenate({-hi, lo}, -1) * s, x.dtype());
}

mx::array stock_deepseek_rope(const mx::array& x, const mx::array& c, const mx::array& s) {
    auto h = mx::split(mx::astype(x, mx::float32), 2, -1);
    return mx::astype(mx::concatenate({h[0] * c - h[1] * s, h[1] * c + h[0] * s}, -1), x.dtype());
}

mx::array stock_glm_swiglu(mx::array gate, mx::array up) {
    gate = mx::minimum(gate, mx::array(10.f, gate.dtype()));
    up = mx::clip(up, mx::array(-10.f, up.dtype()), mx::array(10.f, up.dtype()));
    return (gate * mx::sigmoid(gate)) * up;
}

void test_glm_deepseek_fusion_dispatch() {
    constexpr int seq = 64;
    constexpr size_t count = seq * 16 * 64;
    const std::vector<float> ones(seq * 64, 1.0f);
    const auto glm_trig = mx::array(ones.data(), {seq, 1, 64}, mx::float32);
    const auto ds_trig = mx::array(ones.data(), {1, 1, seq, 32}, mx::float32);
    const auto make_rope_input = [](const mx::Shape& shape) {
        std::vector<uint16_t> bits(count);
        for (size_t i = 0; i < count; ++i) {
            bits[i] = i % 3 == 0 ? 0xbe80 : 0x3e00;
        }
        bits[0] = 0x8000;
        bits[32] = 0;
        return mx::view(mx::array(bits.data(), shape, mx::uint16), mx::bfloat16);
    };
    mx::eval(glm_trig, ds_trig);
    check_vision_elementwise("GLM RoPE", {make_rope_input({seq, 16, 64})},
        [&](const auto& x) { return GlmVision::apply_rope(x[0], glm_trig, glm_trig); },
        [&](const auto& x) { return stock_glm_rope(x[0], glm_trig, glm_trig); });
    check_vision_elementwise("DeepSeek RoPE", {make_rope_input({1, 16, seq, 64})},
        [&](const auto& x) { return DeepSeekV41Vision::Block::apply_rope_half_split(x[0], ds_trig, ds_trig); },
        [&](const auto& x) { return stock_deepseek_rope(x[0], ds_trig, ds_trig); });

    constexpr std::array<uint16_t, 4> gates{0xbe80, 0x4160, 0x4180, 0x3f80};
    constexpr std::array<uint16_t, 4> ups{0x3f80, 0x4180, 0xc180, 0x3e00};
    for (const auto& shape : {mx::Shape{seq, 4096}, mx::Shape{2, seq / 2, 4096},
                              mx::Shape{seq / 4, 10240}}) {
        size_t size = 1;
        for (int dim : shape) {
            size *= static_cast<size_t>(dim);
        }
        std::vector<uint16_t> gate(size), up(size);
        for (size_t i = 0; i < size; ++i) {
            gate[i] = gates[i % gates.size()];
            up[i] = ups[i % ups.size()];
        }
        gate[0] = 0x8000;
        auto g = mx::view(mx::array(gate.data(), shape, mx::uint16), mx::bfloat16);
        auto u = mx::view(mx::array(up.data(), shape, mx::uint16), mx::bfloat16);
        const auto label = "GLM clamp/SwiGLU rank " + std::to_string(shape.size()) +
                           " width " + std::to_string(shape.back());
        check_vision_elementwise(label, {g, u},
            [](const auto& x) { return GlmVision::apply_swiglu(x[0], x[1]); },
            [](const auto& x) { return stock_glm_swiglu(x[0], x[1]); });
        const auto ds_label = "DeepSeek SwiGLU rank " + std::to_string(shape.size()) +
                              " width " + std::to_string(shape.back());
        check_vision_elementwise(ds_label, {g, u},
            [](const auto& x) { return DeepSeekV41Vision::Block::apply_swiglu(x[0], x[1]); },
            [](const auto& x) { return (x[0] * mx::sigmoid(x[0])) * x[1]; });
    }
}

mx::array stock_glm_block(const GlmVision& model, const mx::array& x, const mx::array& cos,
                          const mx::array& sin, int layer) {
    constexpr float eps = 1e-5f;
    const int rows = x.shape(0);
    const auto p = "blocks." + std::to_string(layer);
    auto norm = mx::fast::rms_norm(x, model.at(p + ".norm1.weight"), eps);
    auto qkv = mx::reshape(model.linear(norm, p + ".attn.qkv"), {rows, 3, 16, 64});
    const auto lane = [&](int part) {
        auto q = mx::squeeze(mx::slice(qkv, {0, part, 0, 0}, {rows, part + 1, 16, 64}), 1);
        if (part != 2) {
            q = mx::fast::rms_norm(q, model.at(p + (part == 0 ? ".attn.q_norm.weight" : ".attn.k_norm.weight")),
                                  eps);
            q = stock_glm_rope(q, cos, sin);
        }
        return mx::expand_dims(mx::transpose(q, {1, 0, 2}), 0);
    };
    auto a = mx::fast::scaled_dot_product_attention(lane(0), lane(1), lane(2), .125f);
    a = mx::reshape(mx::transpose(mx::squeeze(a, 0), {1, 0, 2}), {rows, 1024});
    const auto residual = x + model.linear(a, p + ".attn.proj");
    auto h = mx::fast::rms_norm(residual, model.at(p + ".norm2.weight"), eps);
    auto gate = model.linear(h, p + ".mlp.gate_proj");
    auto up = model.linear(h, p + ".mlp.up_proj");
    return residual + model.linear(stock_glm_swiglu(gate, up), p + ".mlp.down_proj");
}

mx::array stock_deepseek_block(const DeepSeekV41Vision::Block& block, const mx::array& x,
                               const mx::array& cos, const mx::array& sin) {
    const int rows = x.shape(0);
    auto h = mx::fast::rms_norm(x, block.norm1, 1e-6f);
    auto qkv = mx::split(block.wqkv(h), 3, -1);
    const auto lane = [&](int i) { return mx::transpose(mx::reshape(qkv[i], {1, rows, 16, 64}), {0, 2, 1, 3}); };
    auto q = stock_deepseek_rope(lane(0), cos, sin);
    auto k = stock_deepseek_rope(lane(1), cos, sin);
    auto a = mx::fast::scaled_dot_product_attention(q, k, lane(2), .125f);
    a = mx::reshape(mx::transpose(a, {0, 2, 1, 3}), {rows, 1024});
    const auto res = x + block.wo(a);
    auto h2 = mx::fast::rms_norm(res, block.norm2, 1e-6f);
    auto gu = mx::split(mx::matmul(h2, mx::transpose(block.w1_w)), 2, -1);
    return res + mx::matmul((gu[0] * mx::sigmoid(gu[0])) * gu[1], mx::transpose(block.w2_w));
}

template <typename Chain>
void check_vision_block_peak(const char* model, int seq, Chain chain, size_t minimum_drop = 1) {
    const auto run = [&](bool fused) {
        auto out = chain(fused);
        mx::eval(out);
        mx::synchronize();
        return out;
    };
    (void)run(false);
    (void)run(true);
    const auto measure = [&](bool fused) {
        mx::synchronize();
        mx::clear_cache();
        const size_t active = mx::get_active_memory();
        mx::reset_peak_memory();
        auto out = run(fused);
        const size_t peak = mx::get_peak_memory();
        require(peak >= active, std::string(model) + " MLX peak fell below active bytes");
        return std::pair{std::move(out), peak - active};
    };
    const auto [stock, stock_peak] = measure(false);
    const auto [fused, fused_peak] = measure(true);
    require_vision_bits(stock, fused, std::string(model) + " four layers");
    const mx::array finite = mx::all(mx::isfinite(mx::astype(fused, mx::float32)));
    mx::eval(finite);
    require(finite.item<bool>(), std::string(model) + " four-layer output must be finite");
    std::printf("%s four layers seq=%d stock peak=%zu fused peak=%zu bytes memcmp=0 finite=1\n",
                model, seq, stock_peak, fused_peak);
    require(stock_peak >= fused_peak && stock_peak - fused_peak >= minimum_drop,
            std::string(model) + " four layers did not reduce the MLX peak by the required bytes");
}

mx::array stock_qwen_block(const VisionBlock& block, const mx::array& x,
                          const mx::array& cosine, const mx::array& sine) {
    const int frames = x.shape(0);
    const int rows = x.shape(1);
    const auto qkv_states = mx::transpose(
        mx::reshape(block.qkv(block.norm1(x)), {frames, rows, 3, heads, head_dim}), {2, 0, 3, 1, 4});
    auto parts = mx::split(qkv_states, 3, 0);
    for (auto& state : parts) {
        state = mx::squeeze(state, 0);
    }
    for (int i = 0; i < 2; ++i) {
        parts[i] = stock_qwen_rope(parts[i], cosine, sine);
    }
    for (auto& state : parts) {
        state = mx::pad(state, {-1}, {0}, {attention_head_dim - head_dim});
    }
    auto attention = mx::fast::scaled_dot_product_attention(
        parts[0], parts[1], parts[2], 1.0f / std::sqrt(float(head_dim)));
    attention = mx::slice(attention, {0, 0, 0, 0}, {frames, heads, rows, head_dim});
    attention = mx::reshape(mx::transpose(attention, {0, 2, 1, 3}), {frames, rows, hidden_size});
    const auto residual = x + block.projection(attention);
    return residual + block.fc2(gelu_tanh({block.fc1(block.norm2(residual))})[0]);
}

std::vector<VisionBlock> synthetic_qwen_blocks() {
    Weights weights;
    uint32_t seed = 2048;
    const auto linear = [&](const std::string& name, int in, int out) {
        weights.emplace(name + ".weight", synth_bf16({out, in}, 0.9f / std::sqrt(float(in)), seed++));
        weights.emplace(name + ".bias", synth_bf16({out}, 0.01f, seed++));
    };
    std::vector<VisionBlock> blocks;
    for (int i = 0; i < 4; ++i) {
        const auto p = "blocks." + std::to_string(i);
        for (const auto* name : {".norm1", ".norm2"}) {
            auto scale = mx::array(1.f, mx::bfloat16) + synth_bf16({hidden_size}, 0.03f, seed++);
            mx::eval(scale);
            weights.emplace(p + name + ".weight", std::move(scale));
            weights.emplace(p + name + ".bias", synth_bf16({hidden_size}, 0.01f, seed++));
        }
        linear(p + ".attn.qkv", hidden_size, 3 * hidden_size);
        linear(p + ".attn.proj", hidden_size, hidden_size);
        linear(p + ".mlp.linear_fc1", hidden_size, intermediate_size);
        linear(p + ".mlp.linear_fc2", intermediate_size, hidden_size);
        blocks.emplace_back(weights, p);
    }
    return blocks;
}

void test_qwen_four_block_peak(const std::vector<VisionBlock>& blocks) {
    for (int seq : {4096, 8192}) {
        const auto input = synth_bf16({1, seq, hidden_size}, 1.f, 2048);
        const auto half_phase = mx::astype(synth_bf16({1, 1, seq, head_dim / 2}, 3.f, 71), mx::float32);
        const auto phase = mx::concatenate({half_phase, half_phase}, -1);
        const auto cosine = mx::cos(phase);
        const auto sine = mx::sin(phase);
        mx::eval(cosine, sine);
        mx::synchronize();
        check_vision_block_peak("Qwen", seq, [&](bool fused) {
            if (fused) {
                return QwenVision::forward_blocks(blocks, input, cosine, sine, 1);
            }
            auto x = input;
            for (const auto& block : blocks) {
                x = stock_qwen_block(block, x, cosine, sine);
            }
            return x;
        }, 64 * 1024 * 1024);
    }
}

void test_qwen_video_eval_schedule(const std::vector<VisionBlock>& blocks) {
    constexpr int frames = 2;
    struct Case {
        int rows;
        std::array<size_t, 3> lazy_blocks;
    };
    const std::array cases{Case{1024, {2, 1, 2}}, Case{3072, {1, 1, 1}}};
    for (const auto& [rows, lazy_blocks] : cases) {
        const auto input = synth_bf16({frames, rows, hidden_size}, 1.f, 2048);
        const auto half_phase = mx::astype(synth_bf16({frames, 1, rows, head_dim / 2}, 3.f, 71), mx::float32);
        const auto phase = mx::concatenate({half_phase, half_phase}, -1);
        const auto cosine = mx::cos(phase);
        const auto sine = mx::sin(phase);
        mx::eval(cosine, sine);

        const auto label = "Qwen video rows per frame " + std::to_string(rows);
        std::vector<VisionBlock> prefix;
        mx::array fused = input;
        for (const auto& block : blocks) {
            prefix.push_back(block);
            if (prefix.size() < 2) {
                continue;
            }
            fused = QwenVision::forward_blocks(prefix, input, cosine, sine, frames);
            auto state = fused;
            // Follow each block's two residual adds back to the previous hidden state.
            for (size_t i = 0; i < lazy_blocks[prefix.size() - 2]; ++i) {
                require(state.has_primitive() && state.inputs().size() == 2,
                        label + " expected a lazy block");
                auto residual = state.inputs()[0];
                require(residual.has_primitive() && residual.inputs().size() == 2,
                        label + " expected a lazy attention residual");
                state = residual.inputs()[0];
            }
            require(state.is_available(), label + " missing sync after the expected block");
        }

        auto stock = input;
        for (const auto& block : blocks) {
            stock = stock_qwen_block(block, stock, cosine, sine);
        }
        mx::eval(stock, fused);
        mx::synchronize();
        require_vision_bits(stock, fused, label);
        const auto finite = mx::all(mx::isfinite(fused));
        mx::eval(finite);
        require(finite.item<bool>(), label + " must produce finite outputs");
        std::printf("Qwen video frames=%d rows=%d lazy blocks after 2/3/4 layers=%zu/%zu/%zu memcmp=0 finite=1\n",
                    frames, rows, lazy_blocks[0], lazy_blocks[1], lazy_blocks[2]);
    }
}

Weights synthetic_glm_deepseek_blocks(bool glm) {
    Weights w;
    uint32_t seed = 3107;
    const auto weight = [&](const std::string& name, const mx::Shape& shape, float scale, float bias = 0.f) {
        auto tensor = synth_bf16(shape, scale, seed++);
        if (bias != 0.f) {
            tensor = tensor + mx::array(bias, mx::bfloat16);
            mx::eval(tensor);
        }
        w.emplace(name, std::move(tensor));
    };
    const auto linear = [&](const std::string& name, int in, int out, bool bias = true) {
        weight(name + ".weight", {out, in}, 0.9f / std::sqrt(float(in)));
        if (bias) {
            weight(name + ".bias", {out}, 0.01f);
        }
    };
    for (int i = 0; i < 4; ++i) {
        const auto p = "blocks." + std::to_string(i);
        weight(p + ".norm1.weight", {1024}, 0.03f, 1.f);
        weight(p + ".norm2.weight", {1024}, 0.03f, 1.f);
        if (glm) {
            linear(p + ".attn.qkv", 1024, 3072);
            linear(p + ".attn.proj", 1024, 1024);
            weight(p + ".attn.q_norm.weight", {64}, 0.03f, 1.f);
            weight(p + ".attn.k_norm.weight", {64}, 0.03f, 1.f);
            linear(p + ".mlp.gate_proj", 1024, 4096);
            linear(p + ".mlp.up_proj", 1024, 4096);
            linear(p + ".mlp.down_proj", 4096, 1024);
        } else {
            linear(p + ".attn.wqkv", 1024, 3072);
            linear(p + ".attn.wo", 1024, 1024);
            linear(p + ".ffn.w1", 1024, 5632, false);
            linear(p + ".ffn.w2", 2816, 1024, false);
        }
    }
    return w;
}

void test_glm_deepseek_four_block_peak() {
    const auto glm = GlmVision(synthetic_glm_deepseek_blocks(true));
    const auto weights = synthetic_glm_deepseek_blocks(false);
    std::vector<DeepSeekV41Vision::Block> blocks;
    for (int i = 0; i < 4; ++i) {
        blocks.emplace_back(weights, "blocks." + std::to_string(i));
    }
    for (int seq : {4096, 8192}) {
        const auto input = synth_bf16({seq, 1024}, 1.f, 2048);
        const auto phase = mx::astype(synth_bf16({seq, 32}, 3.0f, 71), mx::float32);
        const auto glm_phase = mx::expand_dims(mx::concatenate({phase, phase}, -1), 1);
        const auto ds_phase = mx::reshape(phase, {1, 1, seq, 32});
        const auto glm_cos = mx::cos(glm_phase), glm_sin = mx::sin(glm_phase);
        const auto ds_cos = mx::cos(ds_phase), ds_sin = mx::sin(ds_phase);
        mx::eval(glm_cos, glm_sin, ds_cos, ds_sin);
        mx::synchronize();
        check_vision_block_peak("GLM", seq, [&](bool fused) {
            auto x = input;
            for (int i = 0; i < 4; ++i) {
                x = fused ? glm.forward_block(x, glm_cos, glm_sin, i)
                          : stock_glm_block(glm, x, glm_cos, glm_sin, i);
                mx::eval(x);
            }
            return x;
        });
        check_vision_block_peak("DeepSeek", seq, [&](bool fused) {
            if (fused) {
                return DeepSeekV41Vision::forward_blocks(blocks, input, ds_cos, ds_sin);
            }
            auto x = input;
            for (const auto& block : blocks) {
                x = stock_deepseek_block(block, x, ds_cos, ds_sin);
            }
            return x;
        });
    }

    // Verify DeepSeekV41Vision::forward_blocks eval schedule: no mid-loop sync below 2048 rows,
    // and 2-block sync cadence at 2048+ rows with 0-ULP parity against stock.
    struct DsScheduleCase {
        int rows;
        std::array<size_t, 3> lazy_blocks;
    };
    const std::array ds_cases{DsScheduleCase{1024, {2, 3, 4}}, DsScheduleCase{2048, {2, 1, 2}}};
    for (const auto& [rows, lazy_blocks] : ds_cases) {
        const auto input = synth_bf16({rows, 1024}, 1.f, 2048);
        const auto phase = mx::astype(synth_bf16({rows, 32}, 3.0f, 71), mx::float32);
        const auto ds_phase = mx::reshape(phase, {1, 1, rows, 32});
        const auto ds_cos = mx::cos(ds_phase), ds_sin = mx::sin(ds_phase);
        mx::eval(ds_cos, ds_sin);
        mx::synchronize();

        const auto label = "DeepSeek rows " + std::to_string(rows);
        std::vector<DeepSeekV41Vision::Block> prefix;
        mx::array fused = input;
        for (const auto& block : blocks) {
            prefix.push_back(block);
            if (prefix.size() < 2) {
                continue;
            }
            fused = DeepSeekV41Vision::forward_blocks(prefix, input, ds_cos, ds_sin);
            auto state = fused;
            for (size_t i = 0; i < lazy_blocks[prefix.size() - 2]; ++i) {
                require(state.has_primitive() && state.inputs().size() == 2,
                        label + " expected a lazy block");
                auto residual = state.inputs()[0];
                require(residual.has_primitive() && residual.inputs().size() == 2,
                        label + " expected a lazy attention residual");
                state = residual.inputs()[0];
            }
            require(state.is_available(), label + " missing sync after the expected block");
        }

        auto stock = input;
        for (const auto& block : blocks) {
            stock = stock_deepseek_block(block, stock, ds_cos, ds_sin);
        }
        mx::eval(stock, fused);
        mx::synchronize();
        require_vision_bits(stock, fused, label);
        std::printf("DeepSeek rows=%d lazy blocks after 2/3/4 layers=%zu/%zu/%zu memcmp=0\n",
                    rows, lazy_blocks[0], lazy_blocks[1], lazy_blocks[2]);
    }
}

mx::array stock_inkling_block(const Inkling2Vision::Block& block, const mx::array& x,
                             const mx::array& cosine, const mx::array& sine) {
    const int seq = x.shape(0);
    const auto normalized = block.ln_1(x);
    const auto project = [&](const Linear& linear) {
        return mx::transpose(mx::reshape(linear(normalized), {1, seq, 16, 64}), {0, 2, 1, 3});
    };
    const auto q = stock_inkling_rope(project(block.q_proj), cosine, sine);
    const auto k = stock_inkling_rope(project(block.k_proj), cosine, sine);
    const auto v = project(block.v_proj);
    auto attn = mx::fast::scaled_dot_product_attention(q, k, v, 1.0f / std::sqrt(64.0f));
    attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {seq, 1024});
    const auto residual = x + block.ls_1_gamma * block.out_proj(attn);
    return residual + block.ls_2_gamma * block.c_proj(gelu({block.c_fc(block.ln_2(residual))})[0]);
}

void test_inkling_block_peak(const Weights& weights, int layers, float eps) {
    constexpr int seq = 4096;
    constexpr size_t mib = 1024 * 1024;
    std::vector<Inkling2Vision::Block> blocks;
    for (int i = 0; i < layers; ++i) {
        blocks.emplace_back(weights, "model.visual.backbone.layers." + std::to_string(i), eps);
    }
    const auto input = synth_bf16({seq, 1024}, 1.0f, 9187);
    const auto phase = synth_bf16({1, 1, seq, 64}, 1.0f, 376);
    const auto cosine = mx::cos(mx::astype(phase, mx::float32));
    const auto sine = mx::sin(mx::astype(phase, mx::float32));
    mx::eval(cosine, sine);

    auto run = [&](bool fused) {
        auto x = input;
        for (const auto& block : blocks) {
            x = fused ? block(x, cosine, sine) : stock_inkling_block(block, x, cosine, sine);
        }
        mx::eval(x);
        mx::synchronize();
        return x;
    };
    (void)run(false);
    (void)run(true);

    auto measure = [&](bool fused) {
        mx::synchronize();
        mx::clear_cache();
        const size_t active = mx::get_active_memory();
        mx::reset_peak_memory();
        auto out = run(fused);
        const size_t peak = mx::get_peak_memory();
        require(peak >= active, "Inkling MLX peak fell below active bytes");
        return std::pair{std::move(out), peak - active};
    };
    const auto [stock, stock_peak] = measure(false);
    const auto [fused, fused_peak] = measure(true);
    auto finite = mx::all(mx::isfinite(mx::astype(fused, mx::float32)));
    mx::eval(finite);
    require(finite.item<bool>() && stock.shape() == fused.shape() &&
                std::memcmp(stock.data<uint16_t>(), fused.data<uint16_t>(), stock.nbytes()) == 0,
            "Inkling full blocks must be finite and match stock bitwise");
    std::printf("Inkling full blocks stock peak=%zu fused peak=%zu bytes\n", stock_peak, fused_peak);
    require(stock_peak >= fused_peak + 64 * mib, "Inkling full blocks must save at least 64 MiB");
}

void test_inkling2_vision_zero_ulp(const std::filesystem::path& work) {
    constexpr int layers = 4;
    constexpr int hidden = 1024;
    constexpr int inter = 4096;
    constexpr int heads = 16;
    constexpr int head_dim = 64;
    constexpr int out_width = 2304;
    constexpr float ln_eps = 1e-5f;
    constexpr float rope_theta = 10000.0f;

    auto make_bf16 = [](mx::Shape shape, float scale, float offset) {
        size_t total = 1;
        for (int d : shape) {
            total *= static_cast<size_t>(d);
        }
        std::vector<float> vals(total);
        for (size_t i = 0; i < total; ++i) {
            vals[i] = offset + scale * std::sin(static_cast<float>(i % 251) * 0.13f + offset);
        }
        auto arr = mx::astype(mx::array(vals.data(), shape, mx::float32), mx::bfloat16);
        mx::eval(arr);
        return arr;
    };

    std::unordered_map<std::string, mx::array> weights;
    weights.emplace("model.visual.backbone.embeddings.class_embedding",
                    make_bf16({hidden}, 0.05f, 0.01f));
    weights.emplace("model.visual.backbone.embeddings.cls_position_embedding",
                    make_bf16({hidden}, 0.04f, -0.02f));
    weights.emplace("model.visual.backbone.embeddings.patch_embedding.weight",
                    make_bf16({hidden, 1200}, 0.02f, 0.005f));
    weights.emplace("model.visual.backbone.embeddings.position_embedding",
                    make_bf16({1024, hidden}, 0.03f, 0.01f));
    weights.emplace("model.visual.backbone.ln_pre.weight", make_bf16({hidden}, 0.05f, 1.0f));
    weights.emplace("model.visual.backbone.ln_pre.bias", make_bf16({hidden}, 0.02f, 0.0f));

    for (int i = 0; i < layers; ++i) {
        const std::string p = "model.visual.backbone.layers." + std::to_string(i);
        weights.emplace(p + ".ln_1.weight", make_bf16({hidden}, 0.05f, 1.0f));
        weights.emplace(p + ".ln_1.bias", make_bf16({hidden}, 0.02f, 0.0f));
        weights.emplace(p + ".ln_2.weight", make_bf16({hidden}, 0.05f, 1.0f));
        weights.emplace(p + ".ln_2.bias", make_bf16({hidden}, 0.02f, 0.0f));
        weights.emplace(p + ".ls_1.gamma", make_bf16({hidden}, 0.15f, 0.85f + 0.05f * i));
        weights.emplace(p + ".ls_2.gamma", make_bf16({hidden}, 0.12f, 0.90f - 0.04f * i));
        weights.emplace(p + ".self_attn.q_proj.weight", make_bf16({hidden, hidden}, 0.02f, 0.001f * i));
        weights.emplace(p + ".self_attn.q_proj.bias", make_bf16({hidden}, 0.01f, 0.0f));
        weights.emplace(p + ".self_attn.k_proj.weight", make_bf16({hidden, hidden}, 0.02f, -0.001f * i));
        weights.emplace(p + ".self_attn.k_proj.bias", make_bf16({hidden}, 0.01f, 0.0f));
        weights.emplace(p + ".self_attn.v_proj.weight", make_bf16({hidden, hidden}, 0.02f, 0.002f * i));
        weights.emplace(p + ".self_attn.v_proj.bias", make_bf16({hidden}, 0.01f, 0.0f));
        weights.emplace(p + ".self_attn.out_proj.weight", make_bf16({hidden, hidden}, 0.02f, 0.0f));
        weights.emplace(p + ".self_attn.out_proj.bias", make_bf16({hidden}, 0.01f, 0.0f));
        weights.emplace(p + ".mlp.c_fc.weight", make_bf16({inter, hidden}, 0.02f, 0.001f));
        weights.emplace(p + ".mlp.c_fc.bias", make_bf16({inter}, 0.01f, 0.0f));
        weights.emplace(p + ".mlp.c_proj.weight", make_bf16({hidden, inter}, 0.02f, -0.001f));
        weights.emplace(p + ".mlp.c_proj.bias", make_bf16({hidden}, 0.01f, 0.0f));
    }
    weights.emplace("model.visual.proj_in.weight", make_bf16({4096, 4096}, 0.015f, 0.002f));
    weights.emplace("model.visual.proj_out.weight", make_bf16({out_width, 4096}, 0.015f, -0.002f));

    uint64_t expected_bytes = 0;
    for (const auto& [k, v] : weights) {
        expected_bytes += static_cast<uint64_t>(v.nbytes());
    }

    test_inkling_block_peak(weights, layers, ln_eps);

    std::unordered_map<std::string, mx::array> s1;
    std::unordered_map<std::string, mx::array> s2;
    size_t idx = 0;
    for (const auto& [k, v] : weights) {
        if (idx % 2 == 0) {
            s1.emplace(k, v);
        } else {
            s2.emplace(k, v);
        }
        ++idx;
    }
    const std::string shard1 = (work / "inkling2_vis_1.safetensors").string();
    const std::string shard2 = (work / "inkling2_vis_2.safetensors").string();
    mx::save_safetensors(shard1, s1, {{"format", "mlx"}});
    mx::save_safetensors(shard2, s2, {{"format", "mlx"}});

    char err[256]{};
    const char* shards[2] = {shard1.c_str(), shard2.c_str()};
    VfVision* vision = vf_inkling2_vision_load(
        shards, 2, layers, out_width, ln_eps, rope_theta, false, err, sizeof(err));
    require(vision != nullptr, std::string("vf_inkling2_vision_load failed: ") + err);
    require(vf_vision_weight_bytes(vision) == expected_bytes,
            "Inkling2Vision weight_bytes mismatch");

    // Independent reference forward helper.
    auto gelu_ref = [](const mx::array& x) {
        auto s = [&](float v) { return mx::array(v, x.dtype()); };
        return x * (s(1.0f) + mx::erf(x / s(1.4142135623730951f))) / s(2.0f);
    };
    auto rot_pairs = [](const mx::array& x) {
        auto s = x.shape();
        mx::Shape ps = s;
        ps.back() = s.back() / 2;
        ps.push_back(2);
        auto p = mx::reshape(x, ps);
        auto a = mx::slice(p, {0, 0, 0, 0, 0}, {ps[0], ps[1], ps[2], ps[3], 1});
        auto b = mx::slice(p, {0, 0, 0, 0, 1}, {ps[0], ps[1], ps[2], ps[3], 2});
        return mx::reshape(mx::concatenate({-b, a}, -1), s);
    };

    auto run_ref = [&](const std::vector<float>& pv, int rows, int cols, bool direct_32x32_pos) {
        const int count = rows * cols;
        const int h_out = rows * 2;
        const int w_out = cols * 2;
        const int n_patches = count * 4;
        const auto& pw = weights.at("model.visual.backbone.embeddings.patch_embedding.weight");
        auto x = mx::astype(mx::array(pv.data(), {count, 40, 40, 3}, mx::float32), pw.dtype());
        x = mx::reshape(x, {count, 2, 20, 2, 20, 3});
        x = mx::transpose(x, {0, 1, 3, 2, 4, 5});
        x = mx::reshape(x, {n_patches, 1200});
        x = mx::matmul(x, mx::transpose(pw));

        const auto& pe = weights.at("model.visual.backbone.embeddings.position_embedding");
        mx::array pos = pe;
        if (direct_32x32_pos) {
            // Directly use raw 32x32 table without interpolation.
            pos = mx::reshape(pe, {32, 32, hidden});
        } else {
            auto grid = mx::reshape(mx::astype(pe, mx::float32), {32, 32, hidden});
            auto y = mx::clip((mx::arange(h_out, mx::float32) + 0.5f) * (32.0f / h_out) - 0.5f,
                              mx::array(0.0f), mx::array(31.0f));
            auto xc = mx::clip((mx::arange(w_out, mx::float32) + 0.5f) * (32.0f / w_out) - 0.5f,
                               mx::array(0.0f), mx::array(31.0f));
            auto y0 = mx::astype(mx::floor(y), mx::int32);
            auto x0 = mx::astype(mx::floor(xc), mx::int32);
            auto y1 = mx::minimum(y0 + 1, mx::array(31));
            auto x1 = mx::minimum(x0 + 1, mx::array(31));
            auto wy = mx::reshape(y - mx::astype(y0, mx::float32), {h_out, 1, 1});
            auto wx = mx::reshape(xc - mx::astype(x0, mx::float32), {1, w_out, 1});
            auto top = mx::take(grid, y0, 0);
            auto bot = mx::take(grid, y1, 0);
            auto tl = mx::take(top, x0, 1);
            auto tr = mx::take(top, x1, 1);
            auto bl = mx::take(bot, x0, 1);
            auto br = mx::take(bot, x1, 1);
            pos = mx::astype((tl * (1.0f - wx) + tr * wx) * (1.0f - wy) +
                                 (bl * (1.0f - wx) + br * wx) * wy,
                             pe.dtype());
        }
        pos = mx::reshape(pos, {rows, 2, cols, 2, hidden});
        pos = mx::transpose(pos, {0, 2, 1, 3, 4});
        pos = mx::reshape(pos, {n_patches, hidden});
        x = x + pos;

        auto cls = mx::reshape(
            weights.at("model.visual.backbone.embeddings.class_embedding") +
                weights.at("model.visual.backbone.embeddings.cls_position_embedding"),
            {1, hidden});
        x = mx::concatenate({cls, x}, 0);
        x = mx::fast::layer_norm(
            x, weights.at("model.visual.backbone.ln_pre.weight"),
            weights.at("model.visual.backbone.ln_pre.bias"), ln_eps);

        std::vector<float> coord_x(static_cast<size_t>(n_patches) + 1, 0.0f);
        std::vector<float> coord_y(static_cast<size_t>(n_patches) + 1, 0.0f);
        size_t idx = 1;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                for (int dr = 0; dr < 2; ++dr) {
                    for (int dc = 0; dc < 2; ++dc) {
                        coord_x[idx] = static_cast<float>(c * 2 + dc + 1);
                        coord_y[idx] = static_cast<float>(r * 2 + dr + 1);
                        ++idx;
                    }
                }
            }
        }
        const int seq = n_patches + 1;
        auto inv = 1.0f / mx::power(mx::array(rope_theta), mx::arange(0, 32, 2, mx::float32) / 32.0f);
        auto fx = mx::outer(mx::array(coord_x.data(), {seq}, mx::float32), inv);
        auto fy = mx::outer(mx::array(coord_y.data(), {seq}, mx::float32), inv);
        auto freqs = mx::concatenate({mx::repeat(fx, 2, -1), mx::repeat(fy, 2, -1)}, -1);
        auto cos_r = mx::reshape(mx::cos(freqs), {1, 1, seq, head_dim});
        auto sin_r = mx::reshape(mx::sin(freqs), {1, 1, seq, head_dim});

        auto lin_b = [&](const mx::array& in, const std::string& name) {
            return mx::addmm(weights.at(name + ".bias"), in, mx::transpose(weights.at(name + ".weight")));
        };
        for (int i = 0; i < layers; ++i) {
            const std::string p = "model.visual.backbone.layers." + std::to_string(i);
            auto h = mx::fast::layer_norm(
                x, weights.at(p + ".ln_1.weight"), weights.at(p + ".ln_1.bias"), ln_eps);
            auto q = mx::transpose(mx::reshape(lin_b(h, p + ".self_attn.q_proj"), {1, seq, heads, head_dim}),
                                   {0, 2, 1, 3});
            auto k = mx::transpose(mx::reshape(lin_b(h, p + ".self_attn.k_proj"), {1, seq, heads, head_dim}),
                                   {0, 2, 1, 3});
            auto v = mx::transpose(mx::reshape(lin_b(h, p + ".self_attn.v_proj"), {1, seq, heads, head_dim}),
                                   {0, 2, 1, 3});
            q = mx::astype(q * cos_r + rot_pairs(q) * sin_r, q.dtype());
            k = mx::astype(k * cos_r + rot_pairs(k) * sin_r, k.dtype());
            auto attn = mx::fast::scaled_dot_product_attention(q, k, v, 1.0f / std::sqrt(64.0f));
            attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {seq, hidden});
            x = x + lin_b(attn, p + ".self_attn.out_proj") * weights.at(p + ".ls_1.gamma");

            auto h2 = mx::fast::layer_norm(
                x, weights.at(p + ".ln_2.weight"), weights.at(p + ".ln_2.bias"), ln_eps);
            auto m = lin_b(gelu_ref(lin_b(h2, p + ".mlp.c_fc")), p + ".mlp.c_proj");
            x = x + m * weights.at(p + ".ls_2.gamma");
        }
        auto patch_toks = mx::slice(x, {1, 0}, {seq, hidden});
        auto merged = mx::reshape(patch_toks, {count, 4096});
        auto proj = mx::matmul(gelu_ref(mx::matmul(merged, mx::transpose(weights.at("model.visual.proj_in.weight")))),
                               mx::transpose(weights.at("model.visual.proj_out.weight")));
        auto f32 = mx::contiguous(mx::astype(proj, mx::float32));
        mx::eval(f32);
        return f32;
    };

    // Case A: Non-square grid (rows=2, cols=3) 0-ULP parity against independent reference.
    {
        ScopedEnv on("VESPERFORGE_INKLING2_VISION_FUSED", "1");
        reset_inkling2_vision_qk_rope_hit_count();
        const int rows = 2;
        const int cols = 3;
        const size_t n_floats = static_cast<size_t>(rows) * cols * 40 * 40 * 3;
        std::vector<float> pv(n_floats);
        for (size_t i = 0; i < n_floats; ++i) {
            pv[i] = std::sin(static_cast<float>(i) * 0.011f);
        }
        VfImageEmbedding* emb = vf_inkling2_vision_encode(
            vision, pv.data(), pv.size(), rows, cols, err, sizeof(err));
        require(emb != nullptr, std::string("Inkling2Vision encode (2x3) failed: ") + err);
        require(inkling2_vision_qk_rope_hit_count() == static_cast<uint64_t>(layers),
                "Inkling2Vision 2x3 FFI encode must hit fused kernel on every layer");
        std::vector<float> out(static_cast<size_t>(rows) * cols * out_width);
        require(vf_vision_embedding_copy(emb, out.data(), out.size(), err, sizeof(err)),
                std::string("Inkling2Vision copy (2x3) failed: ") + err);
        vf_vision_embedding_free(emb);

        auto ref = run_ref(pv, rows, cols, false);
        require(ref.size() == out.size() &&
                    std::memcmp(ref.data<float>(), out.data(), out.size() * sizeof(float)) == 0,
                "Inkling2Vision 2x3 output diverged from independent reference");
    }

    // Case B: Exact 32x32 position embedding grid (rows=16, cols=16) bit-identical to uninterpolated table.
    {
        ScopedEnv on("VESPERFORGE_INKLING2_VISION_FUSED", "1");
        reset_inkling2_vision_qk_rope_hit_count();
        const int rows = 16;
        const int cols = 16;
        const size_t n_floats = static_cast<size_t>(rows) * cols * 40 * 40 * 3;
        std::vector<float> pv(n_floats);
        for (size_t i = 0; i < n_floats; ++i) {
            pv[i] = std::cos(static_cast<float>(i % 997) * 0.019f);
        }
        VfImageEmbedding* emb = vf_inkling2_vision_encode(
            vision, pv.data(), pv.size(), rows, cols, err, sizeof(err));
        require(emb != nullptr, std::string("Inkling2Vision encode (16x16) failed: ") + err);
        require(inkling2_vision_qk_rope_hit_count() == static_cast<uint64_t>(layers),
                "Inkling2Vision 16x16 FFI encode must hit fused kernel on every layer");
        std::vector<float> out(static_cast<size_t>(rows) * cols * out_width);
        require(vf_vision_embedding_copy(emb, out.data(), out.size(), err, sizeof(err)),
                std::string("Inkling2Vision copy (16x16) failed: ") + err);
        vf_vision_embedding_free(emb);

        auto ref = run_ref(pv, rows, cols, true);
        require(ref.size() == out.size() &&
                    std::memcmp(ref.data<float>(), out.data(), out.size() * sizeof(float)) == 0,
                "Inkling2Vision 32x32 pos_embed diverged from uninterpolated table");
    }

    vf_vision_free(vision);
    std::filesystem::remove(shard1);
    std::filesystem::remove(shard2);

    std::printf(
        "{\"case\":\"inkling2_vision\",\"non_square_2x3_zero_ulp\":true,"
        "\"exact_32x32_pos_zero_ulp\":true,\"pass\":true}\n");
}

void test_deepseek41_vision_zero_ulp(const std::filesystem::path& work) {
    constexpr int layers = 2;
    constexpr int hidden = 1024;
    constexpr int inter = 2816;
    constexpr int heads = 16;
    constexpr int head_dim = 64;
    constexpr int out_width = 5120;
    constexpr float rms_eps = 1e-6f;
    constexpr float rope_theta = 10000.0f;

    auto make_bf16 = [](mx::Shape shape, float scale, float offset) {
        size_t total = 1;
        for (int d : shape) {
            total *= static_cast<size_t>(d);
        }
        std::vector<float> vals(total);
        for (size_t i = 0; i < total; ++i) {
            vals[i] = offset + scale * std::sin(static_cast<float>(i % 257) * 0.11f + offset);
        }
        auto arr = mx::astype(mx::array(vals.data(), shape, mx::float32), mx::bfloat16);
        mx::eval(arr);
        return arr;
    };

    std::unordered_map<std::string, mx::array> s1;
    std::unordered_map<std::string, mx::array> s2;
    s1.emplace("vision.patch_embed.proj.weight", make_bf16({hidden, 588}, 0.02f, 0.004f));
    s1.emplace("vision.patch_embed.proj.bias", make_bf16({hidden}, 0.01f, 0.0f));
    for (int i = 0; i < layers; ++i) {
        const std::string p = "vision.blocks." + std::to_string(i);
        s1.emplace(p + ".norm1.weight", make_bf16({hidden}, 0.05f, 1.0f));
        s1.emplace(p + ".norm2.weight", make_bf16({hidden}, 0.05f, 1.0f));
        s1.emplace(p + ".attn.wqkv.weight", make_bf16({hidden * 3, hidden}, 0.02f, 0.001f * i));
        s1.emplace(p + ".attn.wqkv.bias", make_bf16({hidden * 3}, 0.01f, 0.0f));
        s1.emplace(p + ".attn.wo.weight", make_bf16({hidden, hidden}, 0.02f, -0.001f * i));
        s1.emplace(p + ".attn.wo.bias", make_bf16({hidden}, 0.01f, 0.0f));
        s1.emplace(p + ".ffn.w1.weight", make_bf16({inter * 2, hidden}, 0.02f, 0.002f));
        s1.emplace(p + ".ffn.w2.weight", make_bf16({hidden, inter}, 0.02f, -0.002f));
    }
    s1.emplace("vision.norm.weight", make_bf16({hidden}, 0.05f, 1.0f));

    s2.emplace("aligner.w1.weight", make_bf16({out_width, 9216}, 0.01f, 0.001f));
    s2.emplace("aligner.w1.bias", make_bf16({out_width}, 0.01f, 0.0f));
    s2.emplace("aligner.w2.weight", make_bf16({out_width, out_width}, 0.01f, -0.001f));
    s2.emplace("aligner.w2.bias", make_bf16({out_width}, 0.01f, 0.0f));
    s2.emplace("image_start", make_bf16({out_width}, 0.08f, 0.1f));
    s2.emplace("image_newline", make_bf16({out_width}, 0.08f, -0.1f));
    s2.emplace("image_end", make_bf16({out_width}, 0.08f, 0.2f));

    uint64_t expected_bytes = 0;
    std::unordered_map<std::string, mx::array> w;
    for (const auto& [k, v] : s1) {
        expected_bytes += static_cast<uint64_t>(v.nbytes());
        w.emplace(k, v);
    }
    for (const auto& [k, v] : s2) {
        expected_bytes += static_cast<uint64_t>(v.nbytes());
        w.emplace(k, v);
    }

    const std::string p1 = (work / "ds41_vis_1.safetensors").string();
    const std::string p2 = (work / "ds41_vis_2.safetensors").string();
    mx::save_safetensors(p1, s1, {{"format", "mlx"}});
    mx::save_safetensors(p2, s2, {{"format", "mlx"}});

    char err[256]{};
    const char* shards[2] = {p1.c_str(), p2.c_str()};
    VfVision* vision = vf_deepseek41_vision_load(shards, 2, layers, out_width, err, sizeof(err));
    require(vision != nullptr, std::string("vf_deepseek41_vision_load failed: ") + err);
    require(vf_vision_weight_bytes(vision) == expected_bytes,
            "DeepSeekV41Vision weight_bytes mismatch");

    // Non-square grid with neither dimension divisible by 3: n_vit_h=4, n_vit_w=5 -> pad_h=2, pad_w=1 -> h_out=2, w_out=2 -> rows=8.
    constexpr int gh = 4;
    constexpr int gw = 5;
    constexpr int n_seq = gh * gw;
    constexpr int expected_rows = 1 + 2 * (2 + 1) + 1;
    std::vector<float> patches(static_cast<size_t>(n_seq) * 588);
    for (size_t i = 0; i < patches.size(); ++i) {
        patches[i] = std::sin(static_cast<float>(i) * 0.013f);
    }

    VfImageEmbedding* emb = vf_deepseek41_vision_encode(
        vision, patches.data(), patches.size(), gh, gw, err, sizeof(err));
    require(emb != nullptr, std::string("vf_deepseek41_vision_encode failed: ") + err);
    require(vf_vision_embedding_rows(emb) == static_cast<size_t>(expected_rows),
            "DeepSeekV41Vision output row count mismatch");
    std::vector<float> out(static_cast<size_t>(expected_rows) * out_width);
    require(vf_vision_embedding_copy(emb, out.data(), out.size(), err, sizeof(err)),
            std::string("DeepSeekV41Vision copy failed: ") + err);
    vf_vision_embedding_free(emb);

    // Independent reference forward.
    auto lin_b = [&](const mx::array& in, const std::string& name) {
        return mx::addmm(w.at(name + ".bias"), in, mx::transpose(w.at(name + ".weight")));
    };
    auto gelu_ref = [](const mx::array& x) {
        auto s = [&](float v) { return mx::array(v, x.dtype()); };
        return x * (s(1.0f) + mx::erf(x / s(1.4142135623730951f))) / s(2.0f);
    };
    auto x = lin_b(
        mx::astype(mx::array(patches.data(), {n_seq, 588}, mx::float32),
                   w.at("vision.patch_embed.proj.weight").dtype()),
        "vision.patch_embed.proj");
    std::vector<float> hp(n_seq), wp(n_seq);
    for (int r = 0; r < gh; ++r) {
        for (int c = 0; c < gw; ++c) {
            hp[static_cast<size_t>(r * gw + c)] = static_cast<float>(r);
            wp[static_cast<size_t>(r * gw + c)] = static_cast<float>(c);
        }
    }
    auto inv = 1.0f / mx::power(mx::array(rope_theta), mx::arange(0, 32, 2, mx::float32) / 32.0f);
    auto freqs = mx::concatenate({mx::outer(mx::array(hp.data(), {n_seq}, mx::float32), inv),
                                  mx::outer(mx::array(wp.data(), {n_seq}, mx::float32), inv)},
                                 -1);
    auto cos_r = mx::reshape(mx::cos(freqs), {1, 1, n_seq, 32});
    auto sin_r = mx::reshape(mx::sin(freqs), {1, 1, n_seq, 32});
    for (int i = 0; i < layers; ++i) {
        const std::string p = "vision.blocks." + std::to_string(i);
        auto h = mx::fast::rms_norm(x, w.at(p + ".norm1.weight"), rms_eps);
        auto qkv = mx::split(lin_b(h, p + ".attn.wqkv"), 3, -1);
        auto q = stock_deepseek_rope(mx::transpose(mx::reshape(qkv[0], {1, n_seq, heads, head_dim}), {0, 2, 1, 3}),
                         cos_r, sin_r);
        auto k = stock_deepseek_rope(mx::transpose(mx::reshape(qkv[1], {1, n_seq, heads, head_dim}), {0, 2, 1, 3}),
                         cos_r, sin_r);
        auto v = mx::transpose(mx::reshape(qkv[2], {1, n_seq, heads, head_dim}), {0, 2, 1, 3});
        auto a = mx::fast::scaled_dot_product_attention(q, k, v, 0.125f);
        a = mx::reshape(mx::transpose(a, {0, 2, 1, 3}), {n_seq, hidden});
        x = x + lin_b(a, p + ".attn.wo");
        auto h2 = mx::fast::rms_norm(x, w.at(p + ".norm2.weight"), rms_eps);
        auto gu = mx::split(mx::matmul(h2, mx::transpose(w.at(p + ".ffn.w1.weight"))), 2, -1);
        x = x + mx::matmul((gu[0] * mx::sigmoid(gu[0])) * gu[1],
                           mx::transpose(w.at(p + ".ffn.w2.weight")));
    }
    x = mx::fast::rms_norm(x, w.at("vision.norm.weight"), rms_eps);
    x = mx::reshape(x, {gh, gw, hidden});
    x = mx::pad(x, {{0, 2}, {0, 1}, {0, 0}}, mx::array(0.0f, x.dtype()));
    x = mx::reshape(mx::transpose(mx::reshape(x, {2, 3, 2, 3, hidden}), {0, 2, 4, 1, 3}), {4, 9216});
    x = lin_b(gelu_ref(lin_b(x, "aligner.w1")), "aligner.w2");
    auto grid = mx::reshape(x, {2, 2, out_width});
    auto nl = mx::broadcast_to(mx::reshape(w.at("image_newline"), {1, 1, out_width}), {2, 1, out_width});
    auto body = mx::reshape(mx::concatenate({grid, nl}, 1), {6, out_width});
    auto ref = mx::concatenate({mx::reshape(w.at("image_start"), {1, out_width}), body,
                                mx::reshape(w.at("image_end"), {1, out_width})},
                               0);
    auto ref_f32 = mx::contiguous(mx::astype(ref, mx::float32));
    mx::eval(ref_f32);
    require(ref_f32.size() == out.size() &&
                std::memcmp(ref_f32.data<float>(), out.data(), out.size() * sizeof(float)) == 0,
            "DeepSeekV41Vision 4x5 output diverged from independent reference");

    vf_vision_free(vision);
    std::filesystem::remove(p1);
    std::filesystem::remove(p2);

    std::printf("{\"case\":\"deepseek41_vision\",\"non_square_4x5_zero_ulp\":true,\"pass\":true}\n");
}

bool vision_memcmp_eq(const mx::array& a, const mx::array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    auto ac = mx::contiguous(a);
    auto bc = mx::contiguous(b);
    mx::eval(ac, bc);
    mx::synchronize();
    return std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
}

bool vision_has_neg0_bf16(const mx::array& a) {
    auto ac = mx::contiguous(mx::view(a, mx::uint16));
    mx::eval(ac);
    mx::synchronize();
    const auto* p = ac.data<uint16_t>();
    for (size_t i = 0; i < ac.size(); ++i) {
        if (p[i] == 0x8000u) {
            return true;
        }
    }
    return false;
}

void test_fused_vision_attention_prep_0_ulp_and_guards() {
    ScopedDevice gpu(mx::Device::gpu);
    const mx::Dtype dtypes[] = {mx::bfloat16, mx::float16, mx::float32};

    // 1. QwenVision qkv_split + rotate_half + rope + pad(72->80)
    {
        auto stock_qwen = [](const mx::array& qkv_in, const mx::array& c, const mx::array& s, int frames) {
            const int frame_rows = qkv_in.shape(1);
            const auto states = mx::transpose(
                mx::reshape(qkv_in, {frames, frame_rows, 3, heads, head_dim}), {2, 0, 3, 1, 4});
            auto parts = mx::split(states, 3, 0);
            for (auto& st : parts) {
                st = mx::squeeze(st, 0);
            }
            for (int i = 0; i < 2; ++i) {
                parts[i] = stock_qwen_rope(parts[i], c, s);
            }
            for (auto& st : parts) {
                st = mx::pad(st, {-1}, {0}, {attention_head_dim - head_dim});
            }
            return std::array<mx::array, 3>{parts[0], parts[1], parts[2]};
        };
        for (mx::Dtype dt : dtypes) {
            const int frames = 2, frame_rows = 11;
            const auto qkv = mx::astype(
                mx::random::normal({frames, frame_rows, 3 * heads * head_dim}, mx::float32, 0.0f, 0.75f,
                                   mx::random::key(1101 + static_cast<int>(dt.size()))),
                dt);
            const auto ang = mx::random::normal({frames, 1, frame_rows, head_dim}, mx::float32, 0.0f, 1.1f,
                                                mx::random::key(1102));
            const auto c = mx::cos(ang);
            const auto s = mx::sin(ang);
            mx::eval(qkv, c, s);
            const auto ref = stock_qwen(qkv, c, s, frames);

            std::array<mx::array, 3> fused{mx::array(0.0f), mx::array(0.0f), mx::array(0.0f)};
            {
                ScopedEnv on("VESPERFORGE_QWEN_VISION_FUSED", "1");
                reset_qwen_vision_qkv_rope_pad_hit_count();
                fused = VisionBlock::qkv_rope_pad(qkv, c, s, frames);
                require(qwen_vision_qkv_rope_pad_hit_count() == 1, "QwenVision fused hit +1");
            }
            for (int i = 0; i < 3; ++i) {
                require(vision_memcmp_eq(fused[static_cast<size_t>(i)], ref[static_cast<size_t>(i)]),
                        "QwenVision fused 0-ULP mismatch");
            }
            {
                ScopedEnv off("VESPERFORGE_QWEN_VISION_FUSED", "0");
                reset_qwen_vision_qkv_rope_pad_hit_count();
                auto stock_off = VisionBlock::qkv_rope_pad(qkv, c, s, frames);
                require(qwen_vision_qkv_rope_pad_hit_count() == 0, "QwenVision env=0 hit 0");
                for (int i = 0; i < 3; ++i) {
                    require(vision_memcmp_eq(stock_off[static_cast<size_t>(i)], ref[static_cast<size_t>(i)]),
                            "QwenVision env=0 parity mismatch");
                }
            }
        }
        // Negative-zero sign preservation, true lazy non-contiguous view, and CPU guard inside env=1.
        {
            ScopedEnv on("VESPERFORGE_QWEN_VISION_FUSED", "1");
            const int frames = 2, frame_rows = 4;
            std::vector<uint16_t> n0(static_cast<size_t>(frames * frame_rows * 3 * heads * head_dim), 0x8000u);
            const auto qkv_n0 = mx::view(
                mx::array(n0.data(), {frames, frame_rows, 3 * heads * head_dim}, mx::uint16), mx::bfloat16);
            const auto c1 = mx::ones({frames, 1, frame_rows, head_dim}, mx::float32);
            const auto s0 = mx::zeros({frames, 1, frame_rows, head_dim}, mx::float32);
            const auto qkv_ctl = mx::astype(
                mx::random::normal({frames, frame_rows, 3 * heads * head_dim}, mx::float32, 0.0f, 0.5f,
                                   mx::random::key(1108)),
                mx::bfloat16);
            const auto qkv_src = mx::astype(
                mx::random::normal({frame_rows, frames, 3 * heads * head_dim}, mx::float32, 0.0f, 0.5f,
                                   mx::random::key(1109)),
                mx::bfloat16);
            const auto qkv_f32 = mx::astype(qkv_ctl, mx::float32);
            mx::eval(qkv_n0, c1, s0, qkv_ctl, qkv_src, qkv_f32);
            mx::synchronize();

            reset_qwen_vision_qkv_rope_pad_hit_count();
            auto fn0 = VisionBlock::qkv_rope_pad(qkv_n0, c1, s0, frames);
            auto rn0 = stock_qwen(qkv_n0, c1, s0, frames);
            require(qwen_vision_qkv_rope_pad_hit_count() == 1 && vision_has_neg0_bf16(fn0[0]) &&
                        vision_memcmp_eq(fn0[0], rn0[0]) && vision_memcmp_eq(fn0[1], rn0[1]) &&
                        vision_memcmp_eq(fn0[2], rn0[2]),
                    "QwenVision neg0 parity");

            reset_qwen_vision_qkv_rope_pad_hit_count();
            auto fctl = VisionBlock::qkv_rope_pad(qkv_ctl, c1, s0, frames);
            auto rctl = stock_qwen(qkv_ctl, c1, s0, frames);
            require(qwen_vision_qkv_rope_pad_hit_count() == 1 &&
                        vision_memcmp_eq(fctl[0], rctl[0]) && vision_memcmp_eq(fctl[1], rctl[1]) &&
                        vision_memcmp_eq(fctl[2], rctl[2]),
                    "QwenVision contiguous control hit +1");

            const auto qkv_nc = mx::transpose(qkv_src, {1, 0, 2});
            reset_qwen_vision_qkv_rope_pad_hit_count();
            auto fnc = VisionBlock::qkv_rope_pad(qkv_nc, c1, s0, frames);
            auto rnc = stock_qwen(qkv_nc, c1, s0, frames);
            mx::eval(qkv_nc);
            require(qwen_vision_qkv_rope_pad_hit_count() == 0 && !qkv_nc.flags().row_contiguous &&
                        vision_memcmp_eq(fnc[0], rnc[0]) && vision_memcmp_eq(fnc[1], rnc[1]) &&
                        vision_memcmp_eq(fnc[2], rnc[2]),
                    "QwenVision lazy nc fallback");

            // LayerNorm and RMSNorm keep the broadcast row axis of their input.
            const auto qkv_repeat = mx::broadcast_to(
                mx::reshape(mx::slice(qkv_ctl, {0, 0, 0}, {1, frames, 3 * heads * head_dim}),
                            {frames, 1, 3 * heads * head_dim}),
                qkv_ctl.shape());
            const auto norm_w = mx::ones({3 * heads * head_dim}, mx::bfloat16);
            const auto norm_b = mx::zeros({3 * heads * head_dim}, mx::bfloat16);
            mx::eval(norm_w, norm_b);
            for (const auto& [src, hits] : {std::pair{qkv_ctl, 1}, std::pair{qkv_repeat, 0}}) {
                for (const bool rms : {false, true}) {
                    const auto normed = rms ? mx::fast::rms_norm(src, norm_w, 1e-6f)
                                            : mx::fast::layer_norm(src, norm_w, norm_b, 1e-6f);
                    reset_qwen_vision_qkv_rope_pad_hit_count();
                    auto got = VisionBlock::qkv_rope_pad(normed, c1, s0, frames);
                    auto want = stock_qwen(normed, c1, s0, frames);
                    mx::eval(normed);
                    require(qwen_vision_qkv_rope_pad_hit_count() == static_cast<uint64_t>(hits) &&
                                normed.flags().row_contiguous == (hits == 1) &&
                                vision_memcmp_eq(got[0], want[0]) && vision_memcmp_eq(got[1], want[1]) &&
                                vision_memcmp_eq(got[2], want[2]),
                            rms ? "QwenVision lazy RMSNorm layout" : "QwenVision lazy LayerNorm layout");
                }
            }

            {
                ScopedDevice cpu(mx::Device::cpu);
                reset_qwen_vision_qkv_rope_pad_hit_count();
                auto fcpu = VisionBlock::qkv_rope_pad(qkv_ctl, c1, s0, frames);
                auto rcpu = stock_qwen(qkv_ctl, c1, s0, frames);
                require(qwen_vision_qkv_rope_pad_hit_count() == 0 &&
                            vision_memcmp_eq(fcpu[0], rcpu[0]) && vision_memcmp_eq(fcpu[1], rcpu[1]) &&
                            vision_memcmp_eq(fcpu[2], rcpu[2]),
                        "QwenVision CPU bf16 fallback");

                reset_qwen_vision_qkv_rope_pad_hit_count();
                auto fcpu32 = VisionBlock::qkv_rope_pad(qkv_f32, c1, s0, frames);
                auto rcpu32 = stock_qwen(qkv_f32, c1, s0, frames);
                require(qwen_vision_qkv_rope_pad_hit_count() == 0 &&
                            vision_memcmp_eq(fcpu32[0], rcpu32[0]) && vision_memcmp_eq(fcpu32[1], rcpu32[1]) &&
                            vision_memcmp_eq(fcpu32[2], rcpu32[2]),
                        "QwenVision CPU fp32 fallback");
            }
        }
    }

    // 2. GlmVision qkv_split + qk_rms_norm + rope + transpose
    {
        auto stock_glm = [](const mx::array& qkv_lin, const mx::array& qnw, const mx::array& knw,
                            const mx::array& c, const mx::array& s, float eps) {
            const int rows = qkv_lin.shape(0);
            const auto qkv = mx::reshape(qkv_lin, {rows, 3, GlmVision::kHeads, GlmVision::kHeadDim});
            auto lane = [&](int part) {
                auto q = mx::squeeze(
                    mx::slice(qkv, {0, part, 0, 0}, {rows, part + 1, GlmVision::kHeads, GlmVision::kHeadDim}), 1);
                if (part != 2) {
                    q = mx::fast::rms_norm(q, part == 0 ? qnw : knw, eps);
                    q = stock_glm_rope(q, c, s);
                }
                return mx::expand_dims(mx::transpose(q, {1, 0, 2}), 0);
            };
            return std::array<mx::array, 3>{lane(0), lane(1), lane(2)};
        };
        for (mx::Dtype dt : dtypes) {
            const int rows = 13;
            const auto qkv = mx::astype(
                mx::random::normal({rows, 3 * GlmVision::kHeads * GlmVision::kHeadDim}, mx::float32, 0.0f, 0.75f,
                                   mx::random::key(1201 + static_cast<int>(dt.size()))),
                dt);
            const auto qnw = mx::astype(
                mx::abs(mx::random::normal({GlmVision::kHeadDim}, mx::float32, 0.0f, 0.4f, mx::random::key(1202))) +
                    mx::array(0.25f, mx::float32),
                dt);
            const auto knw = mx::astype(
                mx::abs(mx::random::normal({GlmVision::kHeadDim}, mx::float32, 0.0f, 0.4f, mx::random::key(1203))) +
                    mx::array(0.25f, mx::float32),
                dt);
            const auto ang = mx::random::normal({rows, 1, GlmVision::kHeadDim}, mx::float32, 0.0f, 1.1f,
                                                mx::random::key(1204));
            const auto c = mx::cos(ang);
            const auto s = mx::sin(ang);
            mx::eval(qkv, qnw, knw, c, s);
            const auto ref = stock_glm(qkv, qnw, knw, c, s, GlmVision::kRmsEps);

            std::array<mx::array, 3> fused{mx::array(0.0f), mx::array(0.0f), mx::array(0.0f)};
            {
                ScopedEnv on("VESPERFORGE_GLM_VISION_FUSED", "1");
                reset_glm_vision_qkv_norm_rope_hit_count();
                fused = GlmVision::qkv_norm_rope_pack(qkv, qnw, knw, c, s, GlmVision::kRmsEps);
                require(glm_vision_qkv_norm_rope_hit_count() == 1, "GlmVision fused hit +1");
            }
            for (int i = 0; i < 3; ++i) {
                require(vision_memcmp_eq(fused[static_cast<size_t>(i)], ref[static_cast<size_t>(i)]),
                        "GlmVision fused 0-ULP mismatch");
            }
            {
                ScopedEnv off("VESPERFORGE_GLM_VISION_FUSED", "0");
                reset_glm_vision_qkv_norm_rope_hit_count();
                auto off_out = GlmVision::qkv_norm_rope_pack(qkv, qnw, knw, c, s, GlmVision::kRmsEps);
                require(glm_vision_qkv_norm_rope_hit_count() == 0, "GlmVision env=0 hit 0");
                for (int i = 0; i < 3; ++i) {
                    require(vision_memcmp_eq(off_out[static_cast<size_t>(i)], ref[static_cast<size_t>(i)]),
                            "GlmVision env=0 parity mismatch");
                }
            }
        }
        // Negative-zero with positive norm weights, lazy non-contiguous view, and CPU guard inside env=1.
        {
            ScopedEnv on("VESPERFORGE_GLM_VISION_FUSED", "1");
            const int rows = 5;
            std::vector<uint16_t> n0(
                static_cast<size_t>(rows * 3 * GlmVision::kHeads * GlmVision::kHeadDim), 0x8000u);
            const auto qkv_n0 = mx::view(
                mx::array(n0.data(), {rows, 3 * GlmVision::kHeads * GlmVision::kHeadDim}, mx::uint16),
                mx::bfloat16);
            const auto pos_w = mx::full({GlmVision::kHeadDim}, 1.5f, mx::bfloat16);
            const auto pos_w_f32 = mx::full({GlmVision::kHeadDim}, 1.5f, mx::float32);
            const auto c1 = mx::ones({rows, 1, GlmVision::kHeadDim}, mx::float32);
            const auto s0 = mx::zeros({rows, 1, GlmVision::kHeadDim}, mx::float32);
            const auto qkv_ctl = mx::astype(
                mx::random::normal({rows, 3 * GlmVision::kHeads * GlmVision::kHeadDim},
                                   mx::float32, 0.0f, 0.5f, mx::random::key(1208)),
                mx::bfloat16);
            const auto qkv_src = mx::astype(
                mx::random::normal({3 * GlmVision::kHeads * GlmVision::kHeadDim, rows},
                                   mx::float32, 0.0f, 0.5f, mx::random::key(1209)),
                mx::bfloat16);
            const auto qkv_f32 = mx::astype(qkv_ctl, mx::float32);
            mx::eval(qkv_n0, pos_w, pos_w_f32, c1, s0, qkv_ctl, qkv_src, qkv_f32);
            mx::synchronize();

            reset_glm_vision_qkv_norm_rope_hit_count();
            auto fn0 = GlmVision::qkv_norm_rope_pack(qkv_n0, pos_w, pos_w, c1, s0, GlmVision::kRmsEps);
            auto rn0 = stock_glm(qkv_n0, pos_w, pos_w, c1, s0, GlmVision::kRmsEps);
            require(glm_vision_qkv_norm_rope_hit_count() == 1 &&
                        vision_has_neg0_bf16(fn0[0]) && vision_has_neg0_bf16(fn0[1]) &&
                        vision_memcmp_eq(fn0[0], rn0[0]) && vision_memcmp_eq(fn0[1], rn0[1]) &&
                        vision_memcmp_eq(fn0[2], rn0[2]),
                    "GlmVision neg0 parity");

            reset_glm_vision_qkv_norm_rope_hit_count();
            auto fctl = GlmVision::qkv_norm_rope_pack(qkv_ctl, pos_w, pos_w, c1, s0, GlmVision::kRmsEps);
            auto rctl = stock_glm(qkv_ctl, pos_w, pos_w, c1, s0, GlmVision::kRmsEps);
            require(glm_vision_qkv_norm_rope_hit_count() == 1 &&
                        vision_memcmp_eq(fctl[0], rctl[0]) && vision_memcmp_eq(fctl[1], rctl[1]) &&
                        vision_memcmp_eq(fctl[2], rctl[2]),
                    "GlmVision contiguous control hit +1");

            const auto qkv_nc = mx::transpose(qkv_src, {1, 0});
            reset_glm_vision_qkv_norm_rope_hit_count();
            auto fnc = GlmVision::qkv_norm_rope_pack(qkv_nc, pos_w, pos_w, c1, s0, GlmVision::kRmsEps);
            auto rnc = stock_glm(qkv_nc, pos_w, pos_w, c1, s0, GlmVision::kRmsEps);
            mx::eval(qkv_nc);
            require(glm_vision_qkv_norm_rope_hit_count() == 0 && !qkv_nc.flags().row_contiguous &&
                        vision_memcmp_eq(fnc[0], rnc[0]) && vision_memcmp_eq(fnc[1], rnc[1]) &&
                        vision_memcmp_eq(fnc[2], rnc[2]),
                    "GlmVision lazy nc fallback");

            {
                ScopedDevice cpu(mx::Device::cpu);
                reset_glm_vision_qkv_norm_rope_hit_count();
                auto fcpu = GlmVision::qkv_norm_rope_pack(qkv_ctl, pos_w, pos_w, c1, s0, GlmVision::kRmsEps);
                auto rcpu = stock_glm(qkv_ctl, pos_w, pos_w, c1, s0, GlmVision::kRmsEps);
                require(glm_vision_qkv_norm_rope_hit_count() == 0 &&
                            vision_memcmp_eq(fcpu[0], rcpu[0]) && vision_memcmp_eq(fcpu[1], rcpu[1]) &&
                            vision_memcmp_eq(fcpu[2], rcpu[2]),
                        "GlmVision CPU bf16 fallback");

                reset_glm_vision_qkv_norm_rope_hit_count();
                auto fcpu32 = GlmVision::qkv_norm_rope_pack(
                    qkv_f32, pos_w_f32, pos_w_f32, c1, s0, GlmVision::kRmsEps);
                auto rcpu32 = stock_glm(qkv_f32, pos_w_f32, pos_w_f32, c1, s0, GlmVision::kRmsEps);
                require(glm_vision_qkv_norm_rope_hit_count() == 0 &&
                            vision_memcmp_eq(fcpu32[0], rcpu32[0]) && vision_memcmp_eq(fcpu32[1], rcpu32[1]) &&
                            vision_memcmp_eq(fcpu32[2], rcpu32[2]),
                        "GlmVision CPU fp32 fallback");
            }
        }
    }

    // 3. DeepSeekV41Vision qkv_split + half_split_rope + transpose
    {
        auto stock_ds41 = [](const mx::array& qkv_lin, const mx::array& c, const mx::array& s) {
            const int n_seq = qkv_lin.shape(0);
            auto qkv = mx::split(qkv_lin, 3, -1);
            auto q = mx::transpose(
                mx::reshape(qkv[0], {1, n_seq, DeepSeekV41Vision::kHeads, DeepSeekV41Vision::kHeadDim}),
                {0, 2, 1, 3});
            auto k = mx::transpose(
                mx::reshape(qkv[1], {1, n_seq, DeepSeekV41Vision::kHeads, DeepSeekV41Vision::kHeadDim}),
                {0, 2, 1, 3});
            auto v = mx::transpose(
                mx::reshape(qkv[2], {1, n_seq, DeepSeekV41Vision::kHeads, DeepSeekV41Vision::kHeadDim}),
                {0, 2, 1, 3});
            return std::array<mx::array, 3>{
                stock_deepseek_rope(q, c, s), stock_deepseek_rope(k, c, s), v};
        };
        for (mx::Dtype dt : dtypes) {
            const int n_seq = 15;
            const auto qkv = mx::astype(
                mx::random::normal({n_seq, 3 * DeepSeekV41Vision::kHeads * DeepSeekV41Vision::kHeadDim},
                                   mx::float32, 0.0f, 0.75f,
                                   mx::random::key(1301 + static_cast<int>(dt.size()))),
                dt);
            const auto ang = mx::random::normal({1, 1, n_seq, DeepSeekV41Vision::kHeadDim / 2},
                                                mx::float32, 0.0f, 1.1f, mx::random::key(1302));
            const auto c = mx::cos(ang);
            const auto s = mx::sin(ang);
            mx::eval(qkv, c, s);
            const auto ref = stock_ds41(qkv, c, s);

            std::array<mx::array, 3> fused{mx::array(0.0f), mx::array(0.0f), mx::array(0.0f)};
            {
                ScopedEnv on("VESPERFORGE_DS41_VISION_FUSED", "1");
                reset_ds41_vision_qkv_rope_hit_count();
                fused = DeepSeekV41Vision::Block::qkv_rope_pack(qkv, c, s);
                require(ds41_vision_qkv_rope_hit_count() == 1, "DeepSeekV41Vision fused hit +1");
            }
            for (int i = 0; i < 3; ++i) {
                require(vision_memcmp_eq(fused[static_cast<size_t>(i)], ref[static_cast<size_t>(i)]),
                        "DeepSeekV41Vision fused 0-ULP mismatch");
            }
            {
                ScopedEnv off("VESPERFORGE_DS41_VISION_FUSED", "0");
                reset_ds41_vision_qkv_rope_hit_count();
                auto off_out = DeepSeekV41Vision::Block::qkv_rope_pack(qkv, c, s);
                require(ds41_vision_qkv_rope_hit_count() == 0, "DeepSeekV41Vision env=0 hit 0");
                for (int i = 0; i < 3; ++i) {
                    require(vision_memcmp_eq(off_out[static_cast<size_t>(i)], ref[static_cast<size_t>(i)]),
                            "DeepSeekV41Vision env=0 parity mismatch");
                }
            }
        }
        // Negative-zero, lazy non-contiguous view, and CPU guard inside env=1.
        {
            ScopedEnv on("VESPERFORGE_DS41_VISION_FUSED", "1");
            const int n_seq = 5;
            std::vector<uint16_t> n0(
                static_cast<size_t>(n_seq * 3 * DeepSeekV41Vision::kHeads * DeepSeekV41Vision::kHeadDim), 0x8000u);
            const auto qkv_n0 = mx::view(
                mx::array(n0.data(), {n_seq, 3 * DeepSeekV41Vision::kHeads * DeepSeekV41Vision::kHeadDim}, mx::uint16),
                mx::bfloat16);
            const auto c1 = mx::ones({1, 1, n_seq, DeepSeekV41Vision::kHeadDim / 2}, mx::float32);
            const auto s0 = mx::zeros({1, 1, n_seq, DeepSeekV41Vision::kHeadDim / 2}, mx::float32);
            const auto qkv_ctl = mx::astype(
                mx::random::normal({n_seq, 3 * DeepSeekV41Vision::kHeads * DeepSeekV41Vision::kHeadDim},
                                   mx::float32, 0.0f, 0.5f, mx::random::key(1308)),
                mx::bfloat16);
            const auto qkv_src = mx::astype(
                mx::random::normal({3 * DeepSeekV41Vision::kHeads * DeepSeekV41Vision::kHeadDim, n_seq},
                                   mx::float32, 0.0f, 0.5f, mx::random::key(1309)),
                mx::bfloat16);
            const auto qkv_f32 = mx::astype(qkv_ctl, mx::float32);
            mx::eval(qkv_n0, c1, s0, qkv_ctl, qkv_src, qkv_f32);
            mx::synchronize();

            reset_ds41_vision_qkv_rope_hit_count();
            auto fn0 = DeepSeekV41Vision::Block::qkv_rope_pack(qkv_n0, c1, s0);
            auto rn0 = stock_ds41(qkv_n0, c1, s0);
            require(ds41_vision_qkv_rope_hit_count() == 1 && vision_has_neg0_bf16(fn0[0]) &&
                        vision_memcmp_eq(fn0[0], rn0[0]) && vision_memcmp_eq(fn0[1], rn0[1]) &&
                        vision_memcmp_eq(fn0[2], rn0[2]),
                    "DeepSeekV41Vision neg0 parity");

            reset_ds41_vision_qkv_rope_hit_count();
            auto fctl = DeepSeekV41Vision::Block::qkv_rope_pack(qkv_ctl, c1, s0);
            auto rctl = stock_ds41(qkv_ctl, c1, s0);
            require(ds41_vision_qkv_rope_hit_count() == 1 &&
                        vision_memcmp_eq(fctl[0], rctl[0]) && vision_memcmp_eq(fctl[1], rctl[1]) &&
                        vision_memcmp_eq(fctl[2], rctl[2]),
                    "DeepSeekV41Vision contiguous control hit +1");

            const auto qkv_nc = mx::transpose(qkv_src, {1, 0});
            reset_ds41_vision_qkv_rope_hit_count();
            auto fnc = DeepSeekV41Vision::Block::qkv_rope_pack(qkv_nc, c1, s0);
            auto rnc = stock_ds41(qkv_nc, c1, s0);
            mx::eval(qkv_nc);
            require(ds41_vision_qkv_rope_hit_count() == 0 && !qkv_nc.flags().row_contiguous &&
                        vision_memcmp_eq(fnc[0], rnc[0]) && vision_memcmp_eq(fnc[1], rnc[1]) &&
                        vision_memcmp_eq(fnc[2], rnc[2]),
                    "DeepSeekV41Vision lazy nc fallback");

            {
                ScopedDevice cpu(mx::Device::cpu);
                reset_ds41_vision_qkv_rope_hit_count();
                auto fcpu = DeepSeekV41Vision::Block::qkv_rope_pack(qkv_ctl, c1, s0);
                auto rcpu = stock_ds41(qkv_ctl, c1, s0);
                require(ds41_vision_qkv_rope_hit_count() == 0 &&
                            vision_memcmp_eq(fcpu[0], rcpu[0]) && vision_memcmp_eq(fcpu[1], rcpu[1]) &&
                            vision_memcmp_eq(fcpu[2], rcpu[2]),
                        "DeepSeekV41Vision CPU bf16 fallback");

                reset_ds41_vision_qkv_rope_hit_count();
                auto fcpu32 = DeepSeekV41Vision::Block::qkv_rope_pack(qkv_f32, c1, s0);
                auto rcpu32 = stock_ds41(qkv_f32, c1, s0);
                require(ds41_vision_qkv_rope_hit_count() == 0 &&
                            vision_memcmp_eq(fcpu32[0], rcpu32[0]) && vision_memcmp_eq(fcpu32[1], rcpu32[1]) &&
                            vision_memcmp_eq(fcpu32[2], rcpu32[2]),
                        "DeepSeekV41Vision CPU fp32 fallback");
            }
        }
    }

    // 4. Inkling2Vision qk_transpose + rotate_pairs + 2D_rope
    {
        auto stock_inkling = [](const mx::array& q_lin, const mx::array& k_lin,
                                const mx::array& c, const mx::array& s) {
            const int n = q_lin.shape(0);
            auto q = mx::transpose(
                mx::reshape(q_lin, {1, n, Inkling2Vision::kHeads, Inkling2Vision::kHeadDim}), {0, 2, 1, 3});
            auto k = mx::transpose(
                mx::reshape(k_lin, {1, n, Inkling2Vision::kHeads, Inkling2Vision::kHeadDim}), {0, 2, 1, 3});
            return std::pair<mx::array, mx::array>{
                stock_inkling_rope(q, c, s), stock_inkling_rope(k, c, s)};
        };
        for (mx::Dtype dt : dtypes) {
            const int n = 17;
            const auto ql = mx::astype(
                mx::random::normal({n, Inkling2Vision::kHeads * Inkling2Vision::kHeadDim}, mx::float32, 0.0f, 0.75f,
                                   mx::random::key(1401 + static_cast<int>(dt.size()))),
                dt);
            const auto kl = mx::astype(
                mx::random::normal({n, Inkling2Vision::kHeads * Inkling2Vision::kHeadDim}, mx::float32, 0.0f, 0.75f,
                                   mx::random::key(1402 + static_cast<int>(dt.size()))),
                dt);
            const auto ang = mx::random::normal({1, 1, n, Inkling2Vision::kHeadDim}, mx::float32, 0.0f, 1.1f,
                                                mx::random::key(1403));
            const auto c = mx::cos(ang);
            const auto s = mx::sin(ang);
            mx::eval(ql, kl, c, s);
            const auto [rq, rk] = stock_inkling(ql, kl, c, s);

            mx::array fq(0.0f), fk(0.0f);
            {
                ScopedEnv on("VESPERFORGE_INKLING2_VISION_FUSED", "1");
                reset_inkling2_vision_qk_rope_hit_count();
                std::tie(fq, fk) = Inkling2Vision::Block::qk_rope_pack(ql, kl, c, s);
                require(inkling2_vision_qk_rope_hit_count() == 1, "Inkling2Vision fused hit +1");
            }
            require(vision_memcmp_eq(fq, rq) && vision_memcmp_eq(fk, rk),
                    "Inkling2Vision fused 0-ULP mismatch");
            {
                ScopedEnv off("VESPERFORGE_INKLING2_VISION_FUSED", "0");
                reset_inkling2_vision_qk_rope_hit_count();
                auto [oq, ok] = Inkling2Vision::Block::qk_rope_pack(ql, kl, c, s);
                require(inkling2_vision_qk_rope_hit_count() == 0 &&
                            vision_memcmp_eq(oq, rq) && vision_memcmp_eq(ok, rk),
                        "Inkling2Vision env=0 parity mismatch");
            }
        }
        // Negative-zero, lazy non-contiguous view, and CPU guard inside env=1.
        {
            ScopedEnv on("VESPERFORGE_INKLING2_VISION_FUSED", "1");
            const int n = 5;
            std::vector<uint16_t> n0(
                static_cast<size_t>(n * Inkling2Vision::kHeads * Inkling2Vision::kHeadDim), 0x8000u);
            const auto q_n0 = mx::view(
                mx::array(n0.data(), {n, Inkling2Vision::kHeads * Inkling2Vision::kHeadDim}, mx::uint16),
                mx::bfloat16);
            const auto c1 = mx::ones({1, 1, n, Inkling2Vision::kHeadDim}, mx::float32);
            const auto s0 = mx::zeros({1, 1, n, Inkling2Vision::kHeadDim}, mx::float32);
            const auto q_ctl = mx::astype(
                mx::random::normal({n, Inkling2Vision::kHeads * Inkling2Vision::kHeadDim},
                                   mx::float32, 0.0f, 0.5f, mx::random::key(1408)),
                mx::bfloat16);
            const auto q_src = mx::astype(
                mx::random::normal({Inkling2Vision::kHeads * Inkling2Vision::kHeadDim, n},
                                   mx::float32, 0.0f, 0.5f, mx::random::key(1409)),
                mx::bfloat16);
            const auto q_f32 = mx::astype(q_ctl, mx::float32);
            mx::eval(q_n0, c1, s0, q_ctl, q_src, q_f32);
            mx::synchronize();

            reset_inkling2_vision_qk_rope_hit_count();
            auto [fqn0, fkn0] = Inkling2Vision::Block::qk_rope_pack(q_n0, q_n0, c1, s0);
            auto [rqn0, rkn0] = stock_inkling(q_n0, q_n0, c1, s0);
            require(inkling2_vision_qk_rope_hit_count() == 1 && vision_has_neg0_bf16(fqn0) &&
                        vision_memcmp_eq(fqn0, rqn0) && vision_memcmp_eq(fkn0, rkn0),
                    "Inkling2Vision neg0 parity");

            reset_inkling2_vision_qk_rope_hit_count();
            auto [fqctl, fkctl] = Inkling2Vision::Block::qk_rope_pack(q_ctl, q_n0, c1, s0);
            auto [rqctl, rkctl] = stock_inkling(q_ctl, q_n0, c1, s0);
            require(inkling2_vision_qk_rope_hit_count() == 1 &&
                        vision_memcmp_eq(fqctl, rqctl) && vision_memcmp_eq(fkctl, rkctl),
                    "Inkling2Vision contiguous control hit +1");

            const auto q_nc = mx::transpose(q_src, {1, 0});
            reset_inkling2_vision_qk_rope_hit_count();
            auto [fqnc, fknc] = Inkling2Vision::Block::qk_rope_pack(q_nc, q_n0, c1, s0);
            auto [rqnc, rknc] = stock_inkling(q_nc, q_n0, c1, s0);
            mx::eval(q_nc);
            require(inkling2_vision_qk_rope_hit_count() == 0 && !q_nc.flags().row_contiguous &&
                        vision_memcmp_eq(fqnc, rqnc) && vision_memcmp_eq(fknc, rknc),
                    "Inkling2Vision lazy nc fallback");

            {
                ScopedDevice cpu(mx::Device::cpu);
                reset_inkling2_vision_qk_rope_hit_count();
                auto [fqcpu, fkcpu] = Inkling2Vision::Block::qk_rope_pack(q_ctl, q_n0, c1, s0);
                auto [rqcpu, rkcpu] = stock_inkling(q_ctl, q_n0, c1, s0);
                require(inkling2_vision_qk_rope_hit_count() == 0 &&
                            vision_memcmp_eq(fqcpu, rqcpu) && vision_memcmp_eq(fkcpu, rkcpu),
                        "Inkling2Vision CPU bf16 fallback");

                reset_inkling2_vision_qk_rope_hit_count();
                auto [fqcpu32, fkcpu32] = Inkling2Vision::Block::qk_rope_pack(q_f32, q_f32, c1, s0);
                auto [rqcpu32, rkcpu32] = stock_inkling(q_f32, q_f32, c1, s0);
                require(inkling2_vision_qk_rope_hit_count() == 0 &&
                            vision_memcmp_eq(fqcpu32, rqcpu32) && vision_memcmp_eq(fkcpu32, rkcpu32),
                        "Inkling2Vision CPU fp32 fallback");
            }
        }
    }
    std::printf("{\"case\":\"fused_vision_attention_prep\",\"zero_ulp\":true,\"pass\":true}\n");
}

std::pair<dev_t, ino_t> stat_inode(const std::filesystem::path& p) {
    struct stat st {};
    require(::stat(p.c_str(), &st) == 0, "stat failed for " + p.string());
    return {st.st_dev, st.st_ino};
}

size_t count_open_fds_for_inode(dev_t dev, ino_t ino) {
#ifdef __APPLE__
    constexpr const char* kFdDir = "/dev/fd";
#else
    constexpr const char* kFdDir = "/proc/self/fd";
#endif
    DIR* raw_dir = ::opendir(kFdDir);
    require(raw_dir != nullptr, std::string("opendir failed for ") + kFdDir);
    std::unique_ptr<DIR, decltype(&::closedir)> dir(raw_dir, &::closedir);
    const int self_fd = ::dirfd(dir.get());
    size_t count = 0;
    while (struct dirent* ent = ::readdir(dir.get())) {
        if (ent->d_name[0] == '.') {
            continue;
        }
        char* end = nullptr;
        const long parsed = std::strtol(ent->d_name, &end, 10);
        if (!end || *end != '\0' || parsed < 0) {
            continue;
        }
        const int fd = static_cast<int>(parsed);
        if (fd == self_fd) {
            continue;
        }
        struct stat st {};
        if (::fstat(fd, &st) == 0 && st.st_dev == dev && st.st_ino == ino) {
            ++count;
        }
    }
    return count;
}

void test_pinned_fd_reader_and_nocache_boundaries(const std::filesystem::path& work) {
    const auto valid_path = work / "nocache_valid.safetensors";
    const auto symlink_path = work / "nocache_symlink.safetensors";
    const auto missing_path = work / "nocache_missing.safetensors";
    const auto corrupt_path = work / "nocache_corrupt.safetensors";
    const auto unreadable_path = work / "nocache_unreadable.safetensors";
    const auto fifo_path = work / "nocache_fifo.pipe";

    std::unordered_map<std::string, mx::array> orig;
    orig.emplace("a_bf16", synth_bf16({37, 19}, 0.5f, 3001));
    orig.emplace("b_big", synth_bf16({256, 256}, 0.25f, 3002));
    {
        auto f32 = mx::random::normal({129, 17}, mx::float32, 0.0f, 1.0f, mx::random::key(3003));
        mx::eval(f32);
        orig.emplace("c_f32", std::move(f32));
    }
    mx::save_safetensors(valid_path.string(), orig, {{"format", "mlx"}});
    const auto [valid_dev, valid_ino] = stat_inode(valid_path);
    const auto [work_dev, work_ino] = stat_inode(work);
    std::error_code ec;
    std::filesystem::remove(symlink_path, ec);
    std::filesystem::create_symlink(valid_path.filename(), symlink_path);

    auto [ref_tensors, ref_meta] = mx::load_safetensors(valid_path.string());
    (void)ref_meta;
    for (auto& [k, v] : ref_tensors) {
        mx::eval(v);
    }

    // 1. Single valid file 0-ULP parity and zero retained inode FDs.
    {
        auto [got, meta] = vf::load_safetensors_nocache(valid_path, "test shard");
        (void)meta;
        require(got.size() == ref_tensors.size(), "nocache valid tensor count mismatch");
        for (auto& [k, v] : got) {
            mx::eval(v);
            require(vision_memcmp_eq(v, ref_tensors.at(k)), "nocache valid 0-ULP mismatch: " + k);
        }
    }
    require(count_open_fds_for_inode(valid_dev, valid_ino) == 0,
            "FD leak after valid load_safetensors_nocache");

    // 2. Symlink to regular file 0-ULP parity and zero retained inode FDs.
    {
        auto [got, meta] = vf::load_safetensors_nocache(symlink_path, "test symlink");
        (void)meta;
        require(got.size() == ref_tensors.size(), "nocache symlink tensor count mismatch");
        for (auto& [k, v] : got) {
            mx::eval(v);
            require(vision_memcmp_eq(v, ref_tensors.at(k)), "nocache symlink 0-ULP mismatch: " + k);
        }
    }
    require(count_open_fds_for_inode(valid_dev, valid_ino) == 0,
            "FD leak after symlink load_safetensors_nocache");

    // 3. Empty path rejection.
    {
        bool threw = false;
        try {
            (void)vf::load_safetensors_nocache(std::filesystem::path(), "test empty");
        } catch (const std::invalid_argument& ex) {
            threw = std::string(ex.what()).find("empty") != std::string::npos;
        }
        require(threw, "empty path must throw std::invalid_argument");
    }

    // 4. Directory path rejected with "not a regular file" and zero retained inode FDs.
    {
        bool threw = false;
        try {
            (void)vf::load_safetensors_nocache(work, "test dir");
        } catch (const std::runtime_error& ex) {
            threw = std::string(ex.what()).find("not a regular file") != std::string::npos;
        }
        require(threw, "directory path must be rejected with 'not a regular file'");
        require(count_open_fds_for_inode(work_dev, work_ino) == 0,
                "FD leak after directory rejection");
    }

    // 4b. Writerless FIFO rejected immediately without blocking and zero retained inode FDs.
    {
        std::filesystem::remove(fifo_path, ec);
        require(::mkfifo(fifo_path.c_str(), 0600) == 0, "mkfifo failed");
        const auto [fifo_dev, fifo_ino] = stat_inode(fifo_path);
        bool threw = false;
        try {
            (void)vf::load_safetensors_nocache(fifo_path, "test fifo");
        } catch (const std::runtime_error& ex) {
            threw = std::string(ex.what()).find("not a regular file") != std::string::npos;
        }
        require(threw, "writerless FIFO must be rejected immediately with 'not a regular file'");
        require(count_open_fds_for_inode(fifo_dev, fifo_ino) == 0,
                "FD leak after FIFO rejection");
        std::filesystem::remove(fifo_path, ec);
    }

    // 5. Missing file (ENOENT) includes strerror(ENOENT).
    {
        std::filesystem::remove(missing_path, ec);
        bool threw = false;
        try {
            (void)vf::load_safetensors_nocache(missing_path, "test missing");
        } catch (const std::runtime_error& ex) {
            threw = std::string(ex.what()).find(std::strerror(ENOENT)) != std::string::npos;
        }
        require(threw, "missing path error must include strerror(ENOENT)");
    }

    // 6. Truncated/corrupt safetensors rejected cleanly with zero retained inode FDs.
    {
        {
            std::ofstream ofs(corrupt_path, std::ios::binary | std::ios::trunc);
            const char junk[16] = {0x7f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                                   '{',  '"',  'x',  '"',  ':',  '1',  '}',  ' '};
            ofs.write(junk, sizeof(junk));
        }
        const auto [corrupt_dev, corrupt_ino] = stat_inode(corrupt_path);
        bool threw = false;
        try {
            auto [got, meta] = vf::load_safetensors_nocache(corrupt_path, "test corrupt");
            (void)meta;
            for (auto& [k, v] : got) {
                (void)k;
                mx::eval(v);
            }
        } catch (const std::exception&) {
            threw = true;
        }
        require(threw, "corrupt safetensors must throw");
        require(count_open_fds_for_inode(corrupt_dev, corrupt_ino) == 0,
                "FD leak after corrupt safetensors rejection");
        std::filesystem::remove(corrupt_path, ec);
    }

    // 7. Unreadable file (chmod 000 -> EACCES) includes strerror(EACCES) and zero retained inode FDs.
    if (::geteuid() != 0) {
        {
            std::ofstream ofs(unreadable_path, std::ios::binary | std::ios::trunc);
            ofs << "x";
        }
        const auto [unr_dev, unr_ino] = stat_inode(unreadable_path);
        require(::chmod(unreadable_path.c_str(), 0) == 0, "chmod 000 failed");
        bool threw = false;
        try {
            (void)vf::load_safetensors_nocache(unreadable_path, "test unreadable");
        } catch (const std::runtime_error& ex) {
            threw = std::string(ex.what()).find(std::strerror(EACCES)) != std::string::npos;
        }
        ::chmod(unreadable_path.c_str(), 0600);
        std::filesystem::remove(unreadable_path, ec);
        require(threw, "unreadable file error must include strerror(EACCES)");
        require(count_open_fds_for_inode(unr_dev, unr_ino) == 0,
                "FD leak after EACCES rejection");
    }

    std::filesystem::remove(symlink_path, ec);
    std::filesystem::remove(valid_path, ec);
    std::printf("{\"case\":\"pinned_fd_reader_nocache_boundaries\",\"pass\":true}\n");
}

void test_glm_vision_multishard_unlink_and_fail_closed(const std::filesystem::path& work) {
    constexpr int hidden = GlmVision::kHidden;
    constexpr int inter = 128;
    constexpr int out_width = 256;
    const std::string prefix = "model.visual.";

    std::unordered_map<std::string, mx::array> s1;
    std::unordered_map<std::string, mx::array> s2;
    Weights ref_weights;
    uint64_t expected_bytes = 0;
    uint32_t seed = 4100;

    auto add = [&](std::unordered_map<std::string, mx::array>& dst, const std::string& name,
                   const mx::Shape& shape, float scale) {
        auto t = synth_bf16(shape, scale, seed++);
        expected_bytes += static_cast<uint64_t>(t.nbytes());
        ref_weights.emplace(name, t);
        dst.emplace(prefix + name, std::move(t));
    };

    add(s1, "patch_embed.proj.weight", {hidden, 3, 2, 14, 14}, 0.02f);
    add(s1, "patch_embed.proj.bias", {hidden}, 0.01f);
    for (int i = 0; i < 24; ++i) {
        auto& dst = (i < 12) ? s1 : s2;
        const std::string p = "blocks." + std::to_string(i);
        add(dst, p + ".norm1.weight", {hidden}, 1.0f);
        add(dst, p + ".norm2.weight", {hidden}, 1.0f);
        add(dst, p + ".attn.qkv.weight", {hidden * 3, hidden}, 0.015f);
        add(dst, p + ".attn.qkv.bias", {hidden * 3}, 0.01f);
        add(dst, p + ".attn.q_norm.weight", {GlmVision::kHeadDim}, 1.0f);
        add(dst, p + ".attn.k_norm.weight", {GlmVision::kHeadDim}, 1.0f);
        add(dst, p + ".attn.proj.weight", {hidden, hidden}, 0.015f);
        add(dst, p + ".attn.proj.bias", {hidden}, 0.01f);
        add(dst, p + ".mlp.gate_proj.weight", {inter, hidden}, 0.015f);
        add(dst, p + ".mlp.up_proj.weight", {inter, hidden}, 0.015f);
        add(dst, p + ".mlp.down_proj.weight", {hidden, inter}, 0.015f);
    }
    add(s2, "post_layernorm.weight", {hidden}, 1.0f);
    add(s2, "downsample.weight", {4096, hidden, 2, 2}, 0.01f);
    add(s2, "downsample.bias", {4096}, 0.01f);
    add(s2, "merger.proj.weight", {4096, 4096}, 0.01f);
    add(s2, "merger.post_projection_norm.weight", {4096}, 1.0f);
    add(s2, "merger.post_projection_norm.bias", {4096}, 0.01f);
    add(s2, "merger.gate_proj.weight", {inter, 4096}, 0.01f);
    add(s2, "merger.up_proj.weight", {inter, 4096}, 0.01f);
    add(s2, "merger.down_proj.weight", {out_width, inter}, 0.01f);

    const auto p1 = work / "glm_vis_1.safetensors";
    const auto p2 = work / "glm_vis_2.safetensors";
    mx::save_safetensors(p1.string(), s1, {{"format", "mlx"}});
    mx::save_safetensors(p2.string(), s2, {{"format", "mlx"}});
    const auto [p1_dev, p1_ino] = stat_inode(p1);
    const auto [p2_dev, p2_ino] = stat_inode(p2);
    const auto [work_dev, work_ino] = stat_inode(work);
    s1.clear();
    s2.clear();

    char err[512]{};
    const std::string p1s = p1.string();
    const std::string p2s = p2.string();
    const char* shards[2] = {p1s.c_str(), p2s.c_str()};
    VfVision* vision = vf_glm_vision_load(shards, 2, err, sizeof(err));
    require(vision != nullptr, std::string("vf_glm_vision_load failed: ") + err);
    require(vf_vision_weight_bytes(vision) == expected_bytes, "GlmVision weight_bytes mismatch");
    require(count_open_fds_for_inode(p1_dev, p1_ino) == 0 &&
                count_open_fds_for_inode(p2_dev, p2_ino) == 0,
            "GlmVision must eagerly eval weights and close shard FDs before load returns");

    // Unlink both shard files immediately after load to prove zero lazy FD dependency.
    require(std::filesystem::remove(p1), "failed to unlink glm shard 1");
    require(std::filesystem::remove(p2), "failed to unlink glm shard 2");

    constexpr uint32_t gh = 2;
    constexpr uint32_t gw = 2;
    constexpr uint32_t pe = 14;
    constexpr size_t rows = gh * gw;
    constexpr size_t patch_elems = 2 * pe * pe * 3;
    std::vector<int32_t> py(rows), px(rows);
    require(fill_patch_coordinates(gh, gw, py.data(), px.data(), rows), "GLM coords failed");
    std::vector<float> pixels(rows * patch_elems);
    for (size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = std::sin(static_cast<float>(i) * 0.017f);
    }

    VfImageEmbedding* emb = vf_vision_encode_coords_thw(
        vision, pixels.data(), pixels.size(), py.data(), px.data(), rows, 1, gh, gw, pe,
        err, sizeof(err));
    require(emb != nullptr, std::string("GlmVision encode after unlink failed: ") + err);
    std::vector<float> actual((gh / 2) * (gw / 2) * out_width);
    require(vf_vision_embedding_copy(emb, actual.data(), actual.size(), err, sizeof(err)),
            std::string("GlmVision embedding copy failed: ") + err);
    vf_vision_embedding_free(emb);
    vf_vision_free(vision);

    // Compare 0-ULP against in-memory GlmVision reference.
    GlmVision ref_model(std::move(ref_weights));
    PreparedImage prep{
        mx::array(pixels.data(), {static_cast<int>(rows), 2, static_cast<int>(pe), static_cast<int>(pe), 3},
                  mx::float32),
        mx::array(py.data(), {static_cast<int>(rows)}, mx::int32),
        mx::array(px.data(), {static_cast<int>(rows)}, mx::int32),
        1, static_cast<int>(gh), static_cast<int>(gw),
    };
    auto ref_out = mx::contiguous(mx::astype(ref_model(prep), mx::float32));
    mx::eval(ref_out);
    require(ref_out.size() == actual.size(), "GlmVision output size mismatch");
    require(std::memcmp(ref_out.data<float>(), actual.data(), actual.size() * sizeof(float)) == 0,
            "GlmVision 0-ULP mismatch after shard unlink");

    // Fail-closed parameter checks across all vision loaders.
    const char* empty_shard[1] = {""};
    const char* null_shard[1] = {nullptr};
    const std::string dir_str = work.string();
    const char* dir_shard[1] = {dir_str.c_str()};

    require(vf_glm_vision_load(nullptr, 1, err, sizeof(err)) == nullptr, "GLM null shards must fail");
    require(vf_glm_vision_load(shards, 0, err, sizeof(err)) == nullptr, "GLM count=0 must fail");
    require(vf_glm_vision_load(empty_shard, 1, err, sizeof(err)) == nullptr, "GLM empty path must fail");
    require(vf_glm_vision_load(null_shard, 1, err, sizeof(err)) == nullptr, "GLM null element must fail");
    require(vf_glm_vision_load(dir_shard, 1, err, sizeof(err)) == nullptr, "GLM dir path must fail");

    require(vf_vision_load_shards(nullptr, 1, nullptr, 0, err, sizeof(err)) == nullptr,
            "Qwen null shards must fail");
    require(vf_vision_load_shards(empty_shard, 1, nullptr, 0, err, sizeof(err)) == nullptr,
            "Qwen empty path must fail");
    require(vf_vision_load_shards(dir_shard, 1, nullptr, 0, err, sizeof(err)) == nullptr,
            "Qwen dir path must fail");

    require(vf_inkling2_vision_load(nullptr, 1, 2, 0, 1e-5f, 10000.0f, false, err, sizeof(err)) == nullptr,
            "Inkling2 null shards must fail");
    require(vf_inkling2_vision_load(empty_shard, 1, 2, 0, 1e-5f, 10000.0f, false, err, sizeof(err)) == nullptr,
            "Inkling2 empty path must fail");
    require(vf_inkling2_vision_load(dir_shard, 1, 2, 0, 1e-5f, 10000.0f, false, err, sizeof(err)) == nullptr,
            "Inkling2 dir path must fail");

    require(vf_deepseek41_vision_load(nullptr, 1, 2, 0, err, sizeof(err)) == nullptr,
            "DS41 null shards must fail");
    require(vf_deepseek41_vision_load(empty_shard, 1, 2, 0, err, sizeof(err)) == nullptr,
            "DS41 empty path must fail");
    require(vf_deepseek41_vision_load(dir_shard, 1, 2, 0, err, sizeof(err)) == nullptr,
            "DS41 dir path must fail");

    require(count_open_fds_for_inode(work_dev, work_ino) == 0,
            "FD leak after vision fail-closed checks");
    std::printf("{\"case\":\"glm_vision_multishard_unlink_and_fail_closed\",\"zero_ulp\":true,\"pass\":true}\n");
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: native_vision WORK_DIR\n");
        return 2;
    }
    try {
        require(mx::is_available(mx::Device::gpu), "native vision tests require a GPU");
        mx::set_default_device(mx::Device::gpu);
        test_pinned_fd_reader_and_nocache_boundaries(std::filesystem::path(argv[1]));
        test_fused_vision_attention_prep_0_ulp_and_guards();
        reset_qwen_vision_qkv_rope_pad_hit_count();
        reset_glm_vision_qkv_norm_rope_hit_count();
        reset_ds41_vision_qkv_rope_hit_count();
        reset_inkling2_vision_qk_rope_hit_count();
        test_qwen_rope_dispatch();
        {
            const auto blocks = synthetic_qwen_blocks();
            test_qwen_four_block_peak(blocks);
            test_qwen_video_eval_schedule(blocks);
        }
        test_inkling_fusion_dispatch();
        test_glm_deepseek_fusion_dispatch();
        test_glm_deepseek_four_block_peak();
        test_memory_decode_and_exif();
        test_checkerboard_rgba_decode();
        test_generalized_qwen_vision_and_grid_t_parity(std::filesystem::path(argv[1]));
        test_glm_vision_multishard_unlink_and_fail_closed(std::filesystem::path(argv[1]));
        test_inkling2_vision_zero_ulp(std::filesystem::path(argv[1]));
        test_deepseek41_vision_zero_ulp(std::filesystem::path(argv[1]));
        require(qwen_vision_qkv_rope_pad_hit_count() > 0, "QwenVision production path hit");
        require(glm_vision_qkv_norm_rope_hit_count() > 0, "GlmVision production path hit");
        require(ds41_vision_qkv_rope_hit_count() > 0, "DeepSeekV41Vision production path hit");
        require(inkling2_vision_qk_rope_hit_count() > 0, "Inkling2Vision production path hit");
        std::printf("{\"status\":\"pass\"}\n");
        return 0;
    } catch (const std::exception& failure) {
        std::fprintf(stderr, "%s\n", failure.what());
        return 1;
    }
}
