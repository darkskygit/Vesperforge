#include "vision.h"

#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <unordered_map>
#include <vector>

namespace mx = mlx::core;

struct VfRgbImage {
    int width;
    int height;
    std::vector<uint8_t> pixels;
};

namespace {

constexpr int patch_size = 16;
constexpr int temporal_patch_size = 2;
constexpr int merge_size = 2;
constexpr int channels = 3;
constexpr int hidden_size = 1152;
constexpr int intermediate_size = 4304;
constexpr int layer_count = 27;
constexpr int heads = 16;
constexpr int head_dim = hidden_size / heads;
constexpr int attention_head_dim = 80;
constexpr int position_grid = 48;
constexpr int merged_size = hidden_size * merge_size * merge_size;
constexpr uint64_t default_max_image_pixels = 64ull * 1024ull * 1024ull;

template <typename T, auto Release>
using CfOwned = std::unique_ptr<std::remove_pointer_t<T>, decltype(Release)>;

bool has_allowed_image_magic(const uint8_t* data, size_t len) {
    if (len >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF) {
        return true; // JPEG
    }
    if (len >= 8 && std::memcmp(data, "\x89PNG\r\n\x1a\n", 8) == 0) {
        return true; // PNG
    }
    if (len >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0) {
        return true; // WebP
    }
    return false;
}

std::optional<int64_t> cf_dict_int64(CFDictionaryRef dict, CFStringRef key) {
    if (!dict || !key) {
        return std::nullopt;
    }
    const void* raw = CFDictionaryGetValue(dict, key);
    if (!raw || CFGetTypeID(raw) != CFNumberGetTypeID()) {
        return std::nullopt;
    }
    int64_t value = 0;
    if (!CFNumberGetValue(static_cast<CFNumberRef>(raw), kCFNumberSInt64Type, &value)) {
        return std::nullopt;
    }
    return value;
}

int read_exif_orientation(CFDictionaryRef props) {
    if (!props) {
        return 1;
    }
    if (auto top = cf_dict_int64(props, kCGImagePropertyOrientation)) {
        if (*top >= 1 && *top <= 8) {
            return static_cast<int>(*top);
        }
    }
    const void* tiff = CFDictionaryGetValue(props, kCGImagePropertyTIFFDictionary);
    if (tiff && CFGetTypeID(tiff) == CFDictionaryGetTypeID()) {
        if (auto nested = cf_dict_int64(static_cast<CFDictionaryRef>(tiff),
                                        kCGImagePropertyTIFFOrientation)) {
            if (*nested >= 1 && *nested <= 8) {
                return static_cast<int>(*nested);
            }
        }
    }
    return 1;
}

VfRgbImage apply_exif_orientation(VfRgbImage src, int orientation) {
    if (orientation <= 1 || orientation > 8) {
        return src;
    }
    const int w = src.width;
    const int h = src.height;
    const bool swapped = orientation >= 5;
    const int out_w = swapped ? h : w;
    const int out_h = swapped ? w : h;
    VfRgbImage dst{out_w, out_h, std::vector<uint8_t>(src.pixels.size())};
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int dx = x;
            int dy = y;
            switch (orientation) {
                case 2: dx = w - 1 - x; dy = y; break;
                case 3: dx = w - 1 - x; dy = h - 1 - y; break;
                case 4: dx = x; dy = h - 1 - y; break;
                case 5: dx = y; dy = x; break;
                case 6: dx = h - 1 - y; dy = x; break;
                case 7: dx = h - 1 - y; dy = w - 1 - x; break;
                case 8: dx = y; dy = w - 1 - x; break;
                default: break;
            }
            const size_t src_off = static_cast<size_t>(channels) * (static_cast<size_t>(y) * w + x);
            const size_t dst_off =
                static_cast<size_t>(channels) * (static_cast<size_t>(dy) * out_w + dx);
            dst.pixels[dst_off] = src.pixels[src_off];
            dst.pixels[dst_off + 1] = src.pixels[src_off + 1];
            dst.pixels[dst_off + 2] = src.pixels[src_off + 2];
        }
    }
    return dst;
}

std::optional<VfRgbImage> read_straight_rgb(CGImageRef image, int width, int height) {
    const auto color = CGImageGetColorSpace(image);
    const auto info = CGImageGetBitmapInfo(image);
    const auto order = info & kCGBitmapByteOrderMask;
    const auto alpha = CGImageGetAlphaInfo(image);
    const size_t pixel_bytes = CGImageGetBitsPerPixel(image) / 8;
    const size_t stride = CGImageGetBytesPerRow(image);
    if (!color || CGColorSpaceGetModel(color) != kCGColorSpaceModelRGB ||
        CGImageGetBitsPerComponent(image) != 8 || pixel_bytes == 0 ||
        stride / pixel_bytes < size_t(width) ||
        CGImageGetDecode(image) != nullptr) {
        return std::nullopt;
    }

    // Read straight RGB without premultiplication so transparent pixels retain their RGB.
    const bool first = alpha == kCGImageAlphaFirst || alpha == kCGImageAlphaNoneSkipFirst;
    const bool last = alpha == kCGImageAlphaLast || alpha == kCGImageAlphaNoneSkipLast;
    const bool reversed = order == kCGBitmapByteOrder32Little;
    if (!((pixel_bytes == 3 && alpha == kCGImageAlphaNone && order == kCGBitmapByteOrderDefault) ||
          (pixel_bytes == 4 && (first || last) &&
           (order == kCGBitmapByteOrderDefault || order == kCGBitmapByteOrder32Big || reversed)))) {
        return std::nullopt;
    }

    CfOwned<CFDataRef, CFRelease> data(
        CGDataProviderCopyData(CGImageGetDataProvider(image)), CFRelease);
    if (!data || size_t(CFDataGetLength(data.get())) / stride < size_t(height)) {
        return std::nullopt;
    }
    const auto bytes = CFDataGetBytePtr(data.get());
    VfRgbImage result{width, height, std::vector<uint8_t>(size_t(width) * height * channels)};
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const auto pixel = bytes + size_t(y) * stride + x * pixel_bytes;
            const size_t output = channels * (size_t(y) * width + x);
            for (int c = 0; c < channels; ++c) {
                const int component = c + first;
                result.pixels[output + c] = pixel[reversed ? 3 - component : component];
            }
        }
    }
    return result;
}

VfRgbImage decode_image_source(CGImageSourceRef source, std::optional<uint64_t> max_pixels,
                               bool orient) {
    if (CGImageSourceGetStatusAtIndex(source, 0) != kCGImageStatusComplete) {
        throw std::runtime_error("Truncated or corrupt image data");
    }
    CfOwned<CFDictionaryRef, CFRelease> props(
        CGImageSourceCopyPropertiesAtIndex(source, 0, nullptr), CFRelease);
    const int orientation = orient ? read_exif_orientation(props.get()) : 1;
    if (max_pixels && props) {
        const auto pw = cf_dict_int64(props.get(), kCGImagePropertyPixelWidth);
        const auto ph = cf_dict_int64(props.get(), kCGImagePropertyPixelHeight);
        if (pw && ph) {
            if (*pw <= 0 || *ph <= 0 || *pw > INT32_MAX || *ph > INT32_MAX ||
                static_cast<uint64_t>(*pw) > *max_pixels / static_cast<uint64_t>(*ph)) {
                throw std::runtime_error("Image dimensions exceed maximum allowed pixels");
            }
        }
    }

    CfOwned<CGImageRef, CGImageRelease> image(
        CGImageSourceCreateImageAtIndex(source, 0, nullptr), CGImageRelease);
    if (!image) {
        throw std::runtime_error("Cannot decode image");
    }
    const auto width = CGImageGetWidth(image.get());
    const auto height = CGImageGetHeight(image.get());
    if (width == 0 || height == 0 || width > INT32_MAX || height > INT32_MAX ||
        width > SIZE_MAX / height / 4) {
        throw std::runtime_error("Invalid image dimensions");
    }
    if (max_pixels && static_cast<uint64_t>(width) > *max_pixels / static_cast<uint64_t>(height)) {
        throw std::runtime_error("Image dimensions exceed maximum allowed pixels");
    }

    VfRgbImage result{};
    if (auto rgb = read_straight_rgb(image.get(), static_cast<int>(width), static_cast<int>(height))) {
        result = std::move(*rgb);
    } else {
        std::vector<uint8_t> rgba(width * height * 4);
        CfOwned<CGColorSpaceRef, CGColorSpaceRelease> color(
            CGColorSpaceCreateWithName(kCGColorSpaceSRGB), CGColorSpaceRelease);
        CfOwned<CGContextRef, CGContextRelease> bitmap(
            CGBitmapContextCreate(rgba.data(), width, height, 8, width * 4, color.get(),
                                  kCGBitmapByteOrder32Big |
                                      static_cast<CGBitmapInfo>(kCGImageAlphaPremultipliedLast)),
            CGContextRelease);
        if (!bitmap) {
            throw std::runtime_error("Cannot allocate image bitmap");
        }
        CGContextSetBlendMode(bitmap.get(), kCGBlendModeCopy);
        CGContextDrawImage(bitmap.get(), CGRectMake(0, 0, width, height), image.get());
        result = VfRgbImage{static_cast<int>(width), static_cast<int>(height),
                            std::vector<uint8_t>(width * height * channels)};
        for (size_t i = 0; i < width * height; ++i) {
            const int alpha = rgba[4 * i + 3];
            for (int c = 0; c < channels; ++c) {
                const int value = rgba[4 * i + c];
                result.pixels[channels * i + c] =
                    alpha ? std::min(255, (255 * value + alpha / 2) / alpha) : 0;
            }
        }
    }
    return orient ? apply_exif_orientation(std::move(result), orientation) : result;
}

VfRgbImage read_image(const char* path) {
    const auto length = static_cast<CFIndex>(std::strlen(path));
    CfOwned<CFURLRef, CFRelease> url(
        CFURLCreateFromFileSystemRepresentation(
            nullptr, reinterpret_cast<const UInt8*>(path), length, false),
        CFRelease);
    if (!url) {
        throw std::runtime_error("Cannot open image path");
    }
    CfOwned<CGImageSourceRef, CFRelease> source(
        CGImageSourceCreateWithURL(url.get(), nullptr), CFRelease);
    if (!source) {
        throw std::runtime_error("Cannot read image");
    }
    return decode_image_source(source.get(), std::nullopt, false);
}

VfRgbImage read_image_bytes(const uint8_t* data, size_t len, uint32_t max_pixels) {
    if (!data || len == 0) {
        throw std::invalid_argument("Image byte buffer is empty");
    }
    if (!has_allowed_image_magic(data, len)) {
        throw std::invalid_argument("Unsupported image format (expected JPEG, PNG, or WebP)");
    }
    const uint64_t limit = max_pixels == 0 ? default_max_image_pixels : static_cast<uint64_t>(max_pixels);
    CfOwned<CFDataRef, CFRelease> cf_data(
        CFDataCreateWithBytesNoCopy(nullptr, data, static_cast<CFIndex>(len), kCFAllocatorNull),
        CFRelease);
    if (!cf_data) {
        throw std::runtime_error("Cannot wrap image bytes");
    }
    CfOwned<CGImageSourceRef, CFRelease> source(
        CGImageSourceCreateWithData(cf_data.get(), nullptr), CFRelease);
    if (!source) {
        throw std::runtime_error("Cannot read image bytes");
    }
    return decode_image_source(source.get(), limit, true);
}

struct PreparedImage {
    mx::array patches;
    mx::array y;
    mx::array x;
    int grid_t;
    int grid_h;
    int grid_w;
};

using Weights = std::unordered_map<std::string, mx::array>;

const mx::array& weight(const Weights& weights, const std::string& name,
                        const mx::Shape& shape) {
    const auto match = weights.find(name);
    if (match == weights.end() || match->second.shape() != shape ||
        match->second.dtype() != mx::bfloat16) {
        throw std::runtime_error("Missing or incompatible vision tensor " + name);
    }
    return match->second;
}

mx::array load_patch_embed_weight(const Weights& weights) {
    const std::string name = "patch_embed.proj.weight";
    const auto match = weights.find(name);
    if (match == weights.end() || match->second.dtype() != mx::bfloat16) {
        throw std::runtime_error("Missing or incompatible vision tensor " + name);
    }
    const mx::Shape mlx_shape{hidden_size, temporal_patch_size, patch_size, patch_size, channels};
    const mx::Shape torch_shape{hidden_size, channels, temporal_patch_size, patch_size, patch_size};
    if (match->second.shape() == mlx_shape) {
        return match->second;
    }
    if (match->second.shape() == torch_shape) {
        return mx::contiguous(mx::transpose(match->second, {0, 2, 3, 4, 1}));
    }
    throw std::runtime_error("Missing or incompatible vision tensor " + name);
}

struct Linear {
    mx::array transposed_weight;
    mx::array bias;

    Linear(const Weights& weights, const std::string& prefix, int in, int out)
        : transposed_weight(mx::transpose(weight(weights, prefix + ".weight", {out, in}))),
          bias(weight(weights, prefix + ".bias", {out})) {}

    mx::array operator()(const mx::array& x) const {
        if (x.ndim() == 3) {
            const int frames = x.shape(0);
            if (frames == 1) {
                return mx::expand_dims(mx::addmm(bias, mx::squeeze(x, 0), transposed_weight), 0);
            }
            std::vector<mx::array> parts;
            parts.reserve(frames);
            for (int t = 0; t < frames; ++t) {
                auto slice = mx::squeeze(mx::slice(x, {t, 0, 0}, {t + 1, x.shape(1), x.shape(2)}), 0);
                parts.push_back(mx::expand_dims(mx::addmm(bias, slice, transposed_weight), 0));
            }
            return mx::concatenate(std::move(parts), 0);
        }
        return mx::addmm(bias, x, transposed_weight);
    }

    uint64_t nbytes() const {
        return static_cast<uint64_t>(transposed_weight.nbytes()) +
               static_cast<uint64_t>(bias.nbytes());
    }
};

struct LayerNorm {
    mx::array scale;
    mx::array bias;

    LayerNorm(const Weights& weights, const std::string& prefix)
        : scale(weight(weights, prefix + ".weight", {hidden_size})),
          bias(weight(weights, prefix + ".bias", {hidden_size})) {}

    mx::array operator()(const mx::array& x) const {
        return mx::fast::layer_norm(x, scale, bias, 1e-6f);
    }

    uint64_t nbytes() const {
        return static_cast<uint64_t>(scale.nbytes()) + static_cast<uint64_t>(bias.nbytes());
    }
};

const auto gelu_tanh = mx::compile([](const std::vector<mx::array>& input) {
    const auto& x = input[0];
    const auto scalar = [&](float value) { return mx::array(value, x.dtype()); };
    const auto t = mx::clip(x, scalar(-10), scalar(10));
    const auto u = scalar(1) + mx::tanh(
        scalar(0.7978845608028654f) * (t + scalar(0.044715f) * mx::power(t, scalar(3))));
    const auto v = mx::stop_gradient(u);
    return std::vector{scalar(0.5f) * x * v + scalar(0.5f) * t * (u - v)};
}, true);

const auto gelu = mx::compile([](const std::vector<mx::array>& input) {
    const auto& x = input[0];
    const auto scalar = [&](float value) { return mx::array(value, x.dtype()); };
    return std::vector{x * (scalar(1) + mx::erf(x / scalar(1.4142135623730951f))) / scalar(2)};
}, true);

mx::array rotate_half(const mx::array& x) {
    const auto halves = mx::split(x, 2, -1);
    return mx::concatenate({-halves[1], halves[0]}, -1);
}

struct VisionBlock {
    LayerNorm norm1;
    LayerNorm norm2;
    Linear qkv;
    Linear projection;
    Linear fc1;
    Linear fc2;

    VisionBlock(const Weights& weights, const std::string& prefix)
        : norm1(weights, prefix + ".norm1"),
          norm2(weights, prefix + ".norm2"),
          qkv(weights, prefix + ".attn.qkv", hidden_size, hidden_size * 3),
          projection(weights, prefix + ".attn.proj", hidden_size, hidden_size),
          fc1(weights, prefix + ".mlp.linear_fc1", hidden_size, intermediate_size),
          fc2(weights, prefix + ".mlp.linear_fc2", intermediate_size, hidden_size) {}

    mx::array operator()(const mx::array& x, const mx::array& cosine, const mx::array& sine,
                         int frames) const {
        const int frame_rows = x.shape(1);
        const auto qkv_states = mx::transpose(
            mx::reshape(qkv(norm1(x)), {frames, frame_rows, 3, heads, head_dim}), {2, 0, 3, 1, 4});
        auto parts = mx::split(qkv_states, 3, 0);
        for (auto& state : parts) {
            state = mx::squeeze(state, 0);
        }
        for (int i = 0; i < 2; ++i) {
            const auto& state = parts[i];
            parts[i] = mx::astype(state * cosine + rotate_half(state) * sine, state.dtype());
        }
        for (auto& state : parts) {
            state = mx::pad(state, {-1}, {0}, {attention_head_dim - head_dim});
        }
        auto attention = mx::fast::scaled_dot_product_attention(
            parts[0], parts[1], parts[2], 1.0f / std::sqrt(float(head_dim)));
        attention = mx::slice(attention, {0, 0, 0, 0}, {frames, heads, frame_rows, head_dim});
        attention = mx::reshape(mx::transpose(attention, {0, 2, 1, 3}), {frames, frame_rows, hidden_size});
        const auto residual = x + projection(attention);
        return residual + fc2(gelu_tanh({fc1(norm2(residual))})[0]);
    }

    uint64_t nbytes() const {
        return norm1.nbytes() + norm2.nbytes() + qkv.nbytes() + projection.nbytes() +
               fc1.nbytes() + fc2.nbytes();
    }
};

mx::array interpolate_positions(const mx::array& table, const mx::array& y,
                                const mx::array& x, int height, int width) {
    const auto h = mx::take(mx::linspace(0.0f, position_grid - 1.0f, height), y, 0);
    const auto w = mx::take(mx::linspace(0.0f, position_grid - 1.0f, width), x, 0);
    const auto low_h = mx::astype(h, mx::int32);
    const auto low_w = mx::astype(w, mx::int32);
    const auto high_h = mx::minimum(low_h + 1, mx::array(position_grid - 1));
    const auto high_w = mx::minimum(low_w + 1, mx::array(position_grid - 1));
    const auto dh = h - mx::astype(low_h, mx::float32);
    const auto dw = w - mx::astype(low_w, mx::float32);

    const auto interpolate = [&](const mx::array& row, const mx::array& col,
                                 const mx::array& coefficient) {
        return mx::take(table, row * position_grid + col, 0) *
            mx::expand_dims(mx::astype(coefficient, table.dtype()), -1);
    };
    return interpolate(low_h, low_w, (1 - dh) * (1 - dw)) +
        interpolate(low_h, high_w, (1 - dh) * dw) +
        interpolate(high_h, low_w, dh * (1 - dw)) +
        interpolate(high_h, high_w, dh * dw);
}

void set_error(char* error, size_t capacity, const std::exception& failure) {
    if (capacity != 0) {
        std::snprintf(error, capacity, "%s", failure.what());
    }
}

Weights load_prefixed_shards(const char* const* shards, size_t count, const char* prefix) {
    if (!shards || count == 0) {
        throw std::invalid_argument("Vision loader received no checkpoint shards");
    }
    std::string explicit_prefix;
    if (prefix && prefix[0] != '\0') {
        explicit_prefix = prefix;
        if (explicit_prefix.back() != '.') {
            explicit_prefix.push_back('.');
        }
    }

    Weights vision_tower_weights;
    Weights model_visual_weights;
    Weights custom_weights;
    Weights projector_weights;
    for (size_t i = 0; i < count; ++i) {
        if (!shards[i] || shards[i][0] == '\0') {
            throw std::invalid_argument("Vision loader received an empty shard path");
        }
        auto [tensors, metadata] = mx::load_safetensors(shards[i]);
        for (auto& [name, value] : tensors) {
            if (name.starts_with("linear_proj.")) {
                projector_weights.emplace(name, std::move(value));
                continue;
            }
            if (!explicit_prefix.empty()) {
                if (name.starts_with(explicit_prefix)) {
                    custom_weights.emplace(name.substr(explicit_prefix.size()), std::move(value));
                }
            } else if (name.starts_with("vision_tower.")) {
                vision_tower_weights.emplace(name.substr(13), std::move(value));
            } else if (name.starts_with("model.visual.")) {
                model_visual_weights.emplace(name.substr(13), std::move(value));
            }
        }
    }
    Weights selected = !explicit_prefix.empty()
        ? std::move(custom_weights)
        : (!vision_tower_weights.empty() ? std::move(vision_tower_weights)
                                         : std::move(model_visual_weights));
    for (auto& [name, value] : projector_weights) {
        selected.emplace(name, std::move(value));
    }
    return selected;
}
} // namespace

struct VfVision {
    virtual ~VfVision() = default;
    virtual mx::array operator()(const PreparedImage& image) const = 0;
    virtual uint64_t weight_bytes() const = 0;
};

struct QwenVision final : VfVision {
    mx::array patch_weight;
    mx::array patch_bias;
    mx::array positions;
    std::vector<VisionBlock> blocks;
    LayerNorm merge_norm;
    Linear merge_in;
    Linear merge_out;
    uint64_t total_weight_bytes = 0;

    QwenVision(const Weights& weights, const std::string& merge_in_prefix,
               const std::string& merge_out_prefix, int projector_hidden, int output_size)
        : patch_weight(load_patch_embed_weight(weights)),
          patch_bias(weight(weights, "patch_embed.proj.bias", {hidden_size})),
          positions(weight(weights, "pos_embed.weight", {position_grid * position_grid, hidden_size})),
          merge_norm(weights, "merger.norm"),
          merge_in(weights, merge_in_prefix, merged_size, projector_hidden),
          merge_out(weights, merge_out_prefix, projector_hidden, output_size) {
        blocks.reserve(layer_count);
        for (int i = 0; i < layer_count; ++i) {
            blocks.emplace_back(weights, "blocks." + std::to_string(i));
        }
        uint64_t bytes = static_cast<uint64_t>(patch_weight.nbytes()) +
                         static_cast<uint64_t>(patch_bias.nbytes()) +
                         static_cast<uint64_t>(positions.nbytes()) +
                         merge_norm.nbytes() + merge_in.nbytes() + merge_out.nbytes();
        std::vector<mx::array> eval_list = {
            patch_weight, patch_bias, positions,
            merge_norm.scale, merge_norm.bias,
            merge_in.transposed_weight, merge_in.bias,
            merge_out.transposed_weight, merge_out.bias,
        };
        for (const auto& block : blocks) {
            bytes += block.nbytes();
            eval_list.push_back(block.norm1.scale);
            eval_list.push_back(block.norm1.bias);
            eval_list.push_back(block.norm2.scale);
            eval_list.push_back(block.norm2.bias);
            eval_list.push_back(block.qkv.transposed_weight);
            eval_list.push_back(block.qkv.bias);
            eval_list.push_back(block.projection.transposed_weight);
            eval_list.push_back(block.projection.bias);
            eval_list.push_back(block.fc1.transposed_weight);
            eval_list.push_back(block.fc1.bias);
            eval_list.push_back(block.fc2.transposed_weight);
            eval_list.push_back(block.fc2.bias);
        }
        mx::eval(eval_list);
        total_weight_bytes = bytes;
    }

    uint64_t weight_bytes() const override {
        return total_weight_bytes;
    }

    mx::array operator()(const PreparedImage& image) const override {
        const int frames = image.grid_t;
        const int frame_rows = image.grid_h * image.grid_w;
        const auto learned = mx::reshape(
            interpolate_positions(positions, image.y, image.x, image.grid_h, image.grid_w),
            {frames, frame_rows, hidden_size});
        const auto input = mx::astype(image.patches, patch_weight.dtype());
        auto hidden = mx::reshape(
            mx::conv3d(input, patch_weight, {temporal_patch_size, patch_size, patch_size}) +
                patch_bias, {frames, frame_rows, hidden_size}) + learned;

        const auto inv_freq = 1.0f / mx::power(
            mx::array(10000.0f), mx::arange(0, head_dim / 2, 2, mx::float32) / (head_dim / 2));
        const auto phase = mx::concatenate({mx::outer(image.y, inv_freq), mx::outer(image.x, inv_freq)}, -1);
        const auto rotary = mx::reshape(
            mx::concatenate({phase, phase}, -1), {frames, 1, frame_rows, head_dim});
        const auto cosine = mx::cos(rotary);
        const auto sine = mx::sin(rotary);
        for (const auto& block : blocks) {
            hidden = block(hidden, cosine, sine, frames);
        }
        const int merged_rows = frame_rows / (merge_size * merge_size);
        auto merged = merge_out(
            gelu({merge_in(mx::reshape(merge_norm(hidden), {frames, merged_rows, merged_size}))})[0]);
        return mx::reshape(merged, {frames * merged_rows, merged.shape(-1)});
    }
};

struct GlmVision final : VfVision {
    Weights weights;
    uint64_t total_weight_bytes = 0;

    explicit GlmVision(Weights parameters) : weights(std::move(parameters)) {
        for (const auto& [name, tensor] : weights) {
            (void)name;
            total_weight_bytes += static_cast<uint64_t>(tensor.nbytes());
        }
    }

    uint64_t weight_bytes() const override {
        return total_weight_bytes;
    }

    const mx::array& at(const std::string& name) const {
        auto pos = weights.find(name);
        if (pos == weights.end()) {
            throw std::runtime_error("Missing GLM vision tensor " + name);
        }
        return pos->second;
    }

    mx::array linear(const mx::array& x, const std::string& name) const {
        const auto w = mx::transpose(at(name + ".weight"));
        const auto bias = weights.find(name + ".bias");
        return bias == weights.end() ? mx::matmul(x, w) : mx::addmm(bias->second, x, w);
    }

    mx::array mlp(const mx::array& x, const std::string& name) const {
        auto gate = linear(x, name + ".gate_proj");
        auto up = linear(x, name + ".up_proj");
        gate = mx::minimum(gate, mx::array(10.f, gate.dtype()));
        up = mx::clip(up, mx::array(-10.f, up.dtype()), mx::array(10.f, up.dtype()));
        return linear(gate * mx::sigmoid(gate) * up, name + ".down_proj");
    }

    mx::array operator()(const PreparedImage& image) const override {
        if (image.grid_t != 1) {
            throw std::invalid_argument("GLM vision requires grid_t == 1");
        }
        constexpr int width = 1024;
        constexpr int heads = 16;
        constexpr int dims = 64;
        constexpr float eps = 1e-5f;
        const int rows = image.grid_h * image.grid_w;
        auto patch = mx::transpose(at("patch_embed.proj.weight"), {0,2,3,4,1});
        auto input = mx::astype(image.patches, mx::bfloat16);
        auto x = mx::reshape(mx::conv3d(input, patch, {2,14,14}) +
                             at("patch_embed.proj.bias"), {rows,width});
        auto inv = mx::reciprocal(mx::power(mx::array(10000.f),
                           mx::arange(0,dims/2,2,mx::float32) / float(dims/2)));
        auto xy = mx::concatenate({mx::outer(image.y,inv),mx::outer(image.x,inv)},-1);
        auto phase = mx::expand_dims(mx::concatenate({xy,xy},-1),1);
        auto cosine = mx::cos(phase);
        auto sine = mx::sin(phase);
        for (int block = 0; block < 24; ++block) {
            const auto p = "blocks." + std::to_string(block);
            auto n = mx::fast::rms_norm(x,at(p+".norm1.weight"),eps);
            auto qkv = mx::reshape(linear(n,p+".attn.qkv"),{rows,3,heads,dims});
            auto lane = [&](int part) {
                auto q = mx::squeeze(mx::slice(qkv,{0,part,0,0},{rows,part+1,heads,dims}),1);
                if (part != 2) {
                    q = mx::fast::rms_norm(q, at(p+(part == 0 ? ".attn.q_norm.weight" : ".attn.k_norm.weight")),eps);
                    auto f = mx::astype(q,mx::float32);
                    auto lo = mx::slice(f,{0,0,0},{rows,heads,dims/2});
                    auto hi = mx::slice(f,{0,0,dims/2},{rows,heads,dims});
                    auto rotated = mx::concatenate({-hi,lo},-1);
                    q = mx::astype(f*cosine + rotated*sine,q.dtype());
                }
                return mx::expand_dims(mx::transpose(q,{1,0,2}),0);
            };
            auto attn = mx::fast::scaled_dot_product_attention(lane(0),lane(1),lane(2),.125f);
            attn = mx::reshape(mx::transpose(mx::squeeze(attn,0),{1,0,2}),{rows,width});
            x = x + linear(attn,p+".attn.proj");
            x = x + mlp(mx::fast::rms_norm(x,at(p+".norm2.weight"),eps),p+".mlp");
            mx::eval(x);
        }
        x = mx::fast::rms_norm(x,at("post_layernorm.weight"),eps);
        auto down = mx::transpose(at("downsample.weight"),{0,2,3,1});
        x = mx::reshape(mx::conv2d(mx::reshape(x,{-1,2,2,width}),down,{2,2}) +
                        at("downsample.bias"),{-1,4096});
        x = mx::fast::layer_norm(linear(x,"merger.proj"),at("merger.post_projection_norm.weight"),
                                 at("merger.post_projection_norm.bias"),eps);
        auto f = mx::astype(x,mx::float32);
        x = mx::astype(0.5f*f*(1.f+mx::erf(f*0.7071067811865475f)),x.dtype());
        return mlp(x,"merger");
    }
};

struct VfImageEmbedding {
    mx::array values;
};

VfVision* vf_vision_load_shards(
    const char* const* shards, size_t count, const char* prefix, uint32_t output_width,
    char* error, size_t error_capacity) {
    try {
        Weights weights = load_prefixed_shards(shards, count, prefix);
        std::string merge_in_prefix = "merger.linear_fc1";
        std::string merge_out_prefix = "merger.linear_fc2";
        int projector_hidden = merged_size;
        int actual = 0;

        if (const auto fc2 = weights.find("merger.linear_fc2.weight"); fc2 != weights.end()) {
            if (fc2->second.ndim() != 2) {
                throw std::runtime_error("Incompatible vision tensor merger.linear_fc2.weight");
            }
            actual = fc2->second.shape(0);
        } else if (const auto lp0 = weights.find("linear_proj.0.weight"),
                   lp2 = weights.find("linear_proj.2.weight");
                   lp0 != weights.end() && lp2 != weights.end()) {
            if (lp0->second.ndim() != 2 || lp2->second.ndim() != 2 ||
                lp0->second.shape(1) != merged_size ||
                lp0->second.shape(0) <= 0 ||
                lp2->second.shape(1) != lp0->second.shape(0)) {
                throw std::runtime_error("Incompatible Bailing vision linear_proj tensor shapes");
            }
            merge_in_prefix = "linear_proj.0";
            merge_out_prefix = "linear_proj.2";
            projector_hidden = lp0->second.shape(0);
            actual = lp2->second.shape(0);
        } else {
            throw std::runtime_error(
                "Missing or incompatible vision projector tensors (merger.linear_fc2.weight or linear_proj)");
        }
        if (actual <= 0 || (actual % 2) != 0) {
            throw std::runtime_error("Unsupported vision output width " + std::to_string(actual));
        }
        if (output_width != 0 && static_cast<int>(output_width) != actual) {
            throw std::runtime_error("Vision output width " + std::to_string(output_width) +
                                     " does not match the checkpoint projector width " +
                                     std::to_string(actual));
        }
        return new QwenVision(weights, merge_in_prefix, merge_out_prefix, projector_hidden, actual);
    } catch (const std::exception& failure) {
        set_error(error, error_capacity, failure);
        return nullptr;
    }
}

VfVision* vf_vision_load(const char* shard, uint32_t output_width, char* error, size_t error_capacity) {
    return vf_vision_load_shards(&shard, 1, nullptr, output_width, error, error_capacity);
}

VfVision* vf_glm_vision_load(const char* const* shards, size_t count, char* error, size_t capacity) {
    try {
        Weights weights;
        constexpr std::string_view prefix = "model.visual.";
        for (size_t i = 0; i < count; ++i) {
            auto [tensors, metadata] = mx::load_safetensors(shards[i], mx::Device::cpu);
            for (auto& [name, value] : tensors) {
                if (name.starts_with(prefix)) {
                    weights.emplace(name.substr(prefix.size()), std::move(value));
                }
            }
        }
        if (weights.empty()) {
            throw std::runtime_error("GLM vision tensors are missing");
        }
        return new GlmVision(std::move(weights));
    } catch (const std::exception& failure) {
        set_error(error, capacity, failure);
        return nullptr;
    }
}

uint64_t vf_vision_weight_bytes(const VfVision* vision) {
    return vision ? vision->weight_bytes() : 0;
}

void vf_vision_free(VfVision* vision) {
    delete vision;
}

VfRgbImage* vf_vision_read_rgb(
    const char* path, VfRgbView* view, char* error, size_t error_capacity) {
    try {
        if (!path || !view) {
            throw std::invalid_argument("Vision reader received a null pointer");
        }
        auto image = std::make_unique<VfRgbImage>(read_image(path));
        *view = {image->pixels.data(), image->pixels.size(),
                 static_cast<uint32_t>(image->width), static_cast<uint32_t>(image->height)};
        return image.release();
    } catch (const std::exception& failure) {
        set_error(error, error_capacity, failure);
        return nullptr;
    }
}

VfRgbImage* vf_vision_read_rgb_bytes(
    const uint8_t* data, size_t len, uint32_t max_pixels,
    VfRgbView* view, char* error, size_t error_capacity) {
    try {
        if (!view) {
            throw std::invalid_argument("Vision byte reader received a null view");
        }
        auto image = std::make_unique<VfRgbImage>(read_image_bytes(data, len, max_pixels));
        *view = {image->pixels.data(), image->pixels.size(),
                 static_cast<uint32_t>(image->width), static_cast<uint32_t>(image->height)};
        return image.release();
    } catch (const std::exception& failure) {
        set_error(error, error_capacity, failure);
        return nullptr;
    }
}

void vf_vision_free_rgb(VfRgbImage* image) {
    delete image;
}

VfImageEmbedding* vf_vision_encode_coords_thw(
    const VfVision* vision, const float* pixels, size_t pixel_count,
    const int32_t* patch_y, const int32_t* patch_x, size_t patch_count,
    uint32_t grid_t, uint32_t grid_h, uint32_t grid_w, uint32_t patch_extent,
    char* error, size_t error_capacity) {
    try {
        if (!vision || !pixels || !patch_y || !patch_x) {
            throw std::invalid_argument("Vision encode received a null buffer pointer");
        }
        if (grid_t == 0 || grid_h == 0 || grid_w == 0 || patch_extent == 0 ||
            grid_h % merge_size != 0 || grid_w % merge_size != 0) {
            throw std::invalid_argument("Invalid vision patch grid dimensions");
        }
        const size_t t_sz = static_cast<size_t>(grid_t);
        const size_t h_sz = static_cast<size_t>(grid_h);
        const size_t w_sz = static_cast<size_t>(grid_w);
        const size_t pe_sz = static_cast<size_t>(patch_extent);
        if (h_sz > SIZE_MAX / w_sz) {
            throw std::invalid_argument("Vision patch grid dimensions overflow");
        }
        const size_t frame_patches = h_sz * w_sz;
        if (t_sz > SIZE_MAX / frame_patches) {
            throw std::invalid_argument("Vision patch grid dimensions overflow");
        }
        const size_t expected_patches = t_sz * frame_patches;
        if (expected_patches > static_cast<size_t>(INT32_MAX)) {
            throw std::invalid_argument("Vision patch count exceeds supported limit");
        }
        if (pe_sz > SIZE_MAX / pe_sz ||
            pe_sz * pe_sz > SIZE_MAX / (static_cast<size_t>(temporal_patch_size) * static_cast<size_t>(channels))) {
            throw std::invalid_argument("Vision patch extent overflows");
        }
        const size_t patch_elems = static_cast<size_t>(temporal_patch_size) *
                                   pe_sz * pe_sz * static_cast<size_t>(channels);
        if (expected_patches > SIZE_MAX / patch_elems ||
            patch_count != expected_patches || pixel_count != expected_patches * patch_elems) {
            throw std::invalid_argument("Vision encode buffer length mismatch");
        }
        const int t = static_cast<int>(grid_t);
        const int h = static_cast<int>(grid_h);
        const int w = static_cast<int>(grid_w);
        const int patch = static_cast<int>(patch_extent);
        const PreparedImage image{
            mx::array(pixels, {t * h * w, temporal_patch_size, patch, patch, channels}, mx::float32),
            mx::array(patch_y, {t * h * w}, mx::int32),
            mx::array(patch_x, {t * h * w}, mx::int32),
            t, h, w};
        auto values = (*vision)(image);
        mx::eval(values);
        return new VfImageEmbedding{std::move(values)};
    } catch (const std::exception& failure) {
        set_error(error, error_capacity, failure);
        return nullptr;
    }
}

VfImageEmbedding* vf_vision_encode_coords(
    const VfVision* vision, const float* pixels, size_t pixel_count,
    const int32_t* patch_y, const int32_t* patch_x, size_t patch_count,
    uint32_t grid_h, uint32_t grid_w, uint32_t patch_extent,
    char* error, size_t error_capacity) {
    return vf_vision_encode_coords_thw(
        vision, pixels, pixel_count, patch_y, patch_x, patch_count,
        1, grid_h, grid_w, patch_extent, error, error_capacity);
}

VfImageEmbedding* vf_vision_encode(
    const VfVision* vision, const float* pixels, uint32_t grid_h, uint32_t grid_w,
    uint32_t patch_extent, char* error, size_t error_capacity) {
    try {
        if (!vision || !pixels) {
            throw std::invalid_argument("Vision encode received a null buffer pointer");
        }
        const size_t patch_count = static_cast<size_t>(grid_h) * static_cast<size_t>(grid_w);
        std::vector<int32_t> patch_y(patch_count);
        std::vector<int32_t> patch_x(patch_count);
        if (!vf_vision_patch_coordinates(grid_h, grid_w, patch_y.data(), patch_x.data(), patch_count)) {
            throw std::invalid_argument("Invalid vision patch grid dimensions");
        }
        const size_t pixel_count = patch_count *
                                   static_cast<size_t>(temporal_patch_size) *
                                   static_cast<size_t>(patch_extent) *
                                   static_cast<size_t>(patch_extent) *
                                   static_cast<size_t>(channels);
        return vf_vision_encode_coords(
            vision, pixels, pixel_count, patch_y.data(), patch_x.data(), patch_count,
            grid_h, grid_w, patch_extent, error, error_capacity);
    } catch (const std::exception& failure) {
        set_error(error, error_capacity, failure);
        return nullptr;
    }
}

void vf_vision_embedding_free(VfImageEmbedding* embedding) {
    delete embedding;
}

bool vf_vision_embedding_copy(
    const VfImageEmbedding* embedding, float* output, size_t count,
    char* error, size_t error_capacity) {
    try {
        const auto values = mx::contiguous(mx::astype(embedding->values, mx::float32));
        if (count != values.size()) {
            throw std::runtime_error("Vision embedding output size mismatch");
        }
        mx::eval(values);
        std::copy_n(values.data<float>(), count, output);
        return true;
    } catch (const std::exception& failure) {
        set_error(error, error_capacity, failure);
        return false;
    }
}

const mx::array& vf_vision_embedding_array(const void* embedding) {
    return static_cast<const VfImageEmbedding*>(embedding)->values;
}
