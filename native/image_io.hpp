#pragma once

#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace vf {

struct Rgb8ImageView {
    const uint8_t* data = nullptr;
    int width = 0;
    int height = 0;
};

inline void write_png_rgb8(const std::string& path, Rgb8ImageView image) {
    if (!image.data || image.width <= 0 || image.height <= 0) {
        throw std::invalid_argument("Invalid RGB8 image view for PNG output");
    }
    using CFDeleter = decltype(&CFRelease);
    const size_t width = static_cast<size_t>(image.width);
    const size_t height = static_cast<size_t>(image.height);
    const size_t pixels = width * height;
    std::vector<uint8_t> rgba(pixels * 4, 255);
    for (size_t i = 0; i < pixels; ++i) {
        std::memcpy(rgba.data() + 4 * i, image.data + 3 * i, 3);
    }

    std::unique_ptr<std::remove_pointer_t<CFDataRef>, CFDeleter> bytes(
        CFDataCreate(nullptr, rgba.data(), static_cast<CFIndex>(rgba.size())), CFRelease);
    if (!bytes) {
        throw std::runtime_error("Failed to allocate PNG image bytes");
    }
    std::unique_ptr<std::remove_pointer_t<CGDataProviderRef>, CFDeleter> provider(
        CGDataProviderCreateWithCFData(bytes.get()), CFRelease);
    std::unique_ptr<std::remove_pointer_t<CGColorSpaceRef>, CFDeleter> colors(
        CGColorSpaceCreateWithName(kCGColorSpaceSRGB), CFRelease);
    if (!provider || !colors) {
        throw std::runtime_error("Failed to initialize PNG color space");
    }
    std::unique_ptr<std::remove_pointer_t<CGImageRef>, CFDeleter> cg(
        CGImageCreate(width, height, 8, 32, width * 4, colors.get(),
                      static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast), provider.get(),
                      nullptr, false, kCGRenderingIntentDefault),
        CFRelease);
    std::unique_ptr<std::remove_pointer_t<CFURLRef>, CFDeleter> url(
        CFURLCreateFromFileSystemRepresentation(
            nullptr, reinterpret_cast<const UInt8*>(path.c_str()),
            static_cast<CFIndex>(path.size()), false),
        CFRelease);
    if (!cg || !url) {
        throw std::runtime_error("Failed to create PNG image destination");
    }
    std::unique_ptr<std::remove_pointer_t<CGImageDestinationRef>, CFDeleter> dest(
        CGImageDestinationCreateWithURL(url.get(), CFSTR("public.png"), 1, nullptr), CFRelease);
    if (!dest) {
        throw std::runtime_error("Failed to open PNG output file");
    }
    CGImageDestinationAddImage(dest.get(), cg.get(), nullptr);
    if (!CGImageDestinationFinalize(dest.get())) {
        throw std::runtime_error("Failed to finalize PNG output");
    }
}

}  // namespace vf
