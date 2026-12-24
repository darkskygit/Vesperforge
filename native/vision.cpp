#include "vision.h"
#include "metal_kernel.hpp"
#include "stream_sync.hpp"

#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <mlx/mlx.h>
#include <mlx/primitives.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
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

std::atomic<uint64_t> g_qwen_vision_qkv_rope_pad_hits{0};
std::atomic<uint64_t> g_glm_vision_qkv_norm_rope_hits{0};
std::atomic<uint64_t> g_ds41_vision_qkv_rope_hits{0};
std::atomic<uint64_t> g_inkling2_vision_qk_rope_hits{0};

[[maybe_unused]] uint64_t qwen_vision_qkv_rope_pad_hit_count() noexcept {
    return g_qwen_vision_qkv_rope_pad_hits.load(std::memory_order_relaxed);
}
[[maybe_unused]] void reset_qwen_vision_qkv_rope_pad_hit_count() noexcept {
    g_qwen_vision_qkv_rope_pad_hits.store(0, std::memory_order_relaxed);
}

[[maybe_unused]] uint64_t glm_vision_qkv_norm_rope_hit_count() noexcept {
    return g_glm_vision_qkv_norm_rope_hits.load(std::memory_order_relaxed);
}
[[maybe_unused]] void reset_glm_vision_qkv_norm_rope_hit_count() noexcept {
    g_glm_vision_qkv_norm_rope_hits.store(0, std::memory_order_relaxed);
}

[[maybe_unused]] uint64_t ds41_vision_qkv_rope_hit_count() noexcept {
    return g_ds41_vision_qkv_rope_hits.load(std::memory_order_relaxed);
}
[[maybe_unused]] void reset_ds41_vision_qkv_rope_hit_count() noexcept {
    g_ds41_vision_qkv_rope_hits.store(0, std::memory_order_relaxed);
}

[[maybe_unused]] uint64_t inkling2_vision_qk_rope_hit_count() noexcept {
    return g_inkling2_vision_qk_rope_hits.load(std::memory_order_relaxed);
}
[[maybe_unused]] void reset_inkling2_vision_qk_rope_hit_count() noexcept {
    g_inkling2_vision_qk_rope_hits.store(0, std::memory_order_relaxed);
}

// Set VESPERFORGE_QWEN_VISION_FUSED=0 to disable the fused QwenVision QKV split,
// RoPE, and head-dim padding Metal kernel for A/B runs.
bool qwen_vision_fused_enabled() {
    const char* value = std::getenv("VESPERFORGE_QWEN_VISION_FUSED");
    return !(value && value[0] == '0' && value[1] == '\0');
}

// Set VESPERFORGE_GLM_VISION_FUSED=0 to disable the fused GlmVision QKV split,
// Q/K RMSNorm, RoPE, and transpose Metal kernel for A/B runs.
bool glm_vision_fused_enabled() {
    const char* value = std::getenv("VESPERFORGE_GLM_VISION_FUSED");
    return !(value && value[0] == '0' && value[1] == '\0');
}

// Set VESPERFORGE_DS41_VISION_FUSED=0 to disable the fused DeepSeekV41Vision QKV
// split, half-split RoPE, and transpose Metal kernel for A/B runs.
bool ds41_vision_fused_enabled() {
    const char* value = std::getenv("VESPERFORGE_DS41_VISION_FUSED");
    return !(value && value[0] == '0' && value[1] == '\0');
}

// Set VESPERFORGE_INKLING2_VISION_FUSED=0 to disable the fused Inkling2Vision Q/K
// transpose, pair rotation, and 2D RoPE Metal kernel for A/B runs.
bool inkling2_vision_fused_enabled() {
    const char* value = std::getenv("VESPERFORGE_INKLING2_VISION_FUSED");
    return !(value && value[0] == '0' && value[1] == '\0');
}

bool vision_fused_dtype(mx::Dtype dt) noexcept {
    return dt == mx::bfloat16 || dt == mx::float16 || dt == mx::float32;
}

bool is_vision_row_contiguous(const mx::array& a, int depth = 0) {
    if (depth > 16) {
        return false;
    }
    if (a.status() != mx::array::Status::unscheduled) {
        return a.flags().row_contiguous;
    }
    if (!a.has_primitive()) {
        return false;
    }
    const std::string_view op = a.primitive().name();
    if (op == "Reshape" || op == "Squeeze" || op == "ExpandDims" || op == "AsType" ||
        op == "Copy" || op == "Abs" || op == "Sqrt" || op == "Cos" || op == "Sin") {
        return a.inputs().size() == 1 && is_vision_row_contiguous(a.inputs()[0], depth + 1);
    }
    if (op.starts_with("Compiled")) {
        if (a.inputs().empty()) {
            return false;
        }
        for (const auto& in : a.inputs()) {
            if (in.size() == 1) {
                continue;
            }
            if (!is_vision_row_contiguous(in, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    if (op == "Add" || op == "Subtract" || op == "Multiply" || op == "Divide" ||
        op == "Maximum" || op == "Minimum") {
        if (a.inputs().empty()) {
            return false;
        }
        for (const auto& raw_in : a.inputs()) {
            const mx::array& in = (raw_in.status() == mx::array::Status::unscheduled &&
                                   raw_in.has_primitive() &&
                                   std::string_view(raw_in.primitive().name()) == "Broadcast" &&
                                   raw_in.inputs().size() == 1)
                                      ? raw_in.inputs()[0]
                                      : raw_in;
            if (in.size() == 1) {
                continue;
            }
            if (in.shape() == a.shape()) {
                if (!is_vision_row_contiguous(in, depth + 1)) {
                    return false;
                }
            } else if (a.ndim() >= 1 && in.size() == static_cast<size_t>(a.shape(-1)) &&
                       in.shape(-1) == a.shape(-1)) {
                if (!is_vision_row_contiguous(in, depth + 1)) {
                    return false;
                }
            } else {
                return false;
            }
        }
        return true;
    }
    return op == "Matmul" || op == "QuantizedMatmul" || op == "GatherQMM" ||
           op == "CustomKernel" || op == "Concatenate" || op == "Load" ||
           op == "AddMM" || op == "Full" || op == "RandomBits" ||
           op == "RMSNorm" || op == "LayerNorm";
}

inline constexpr auto kQwenVisionQkvRopePadSrc = R"metal(
    #pragma clang fp contract(off)
    const size_t head = size_t(threadgroup_position_in_grid.x);
    const size_t row = size_t(threadgroup_position_in_grid.y);
    const size_t frame = size_t(threadgroup_position_in_grid.z);
    const uint tid = thread_position_in_threadgroup.x;
    constexpr size_t D4 = 18ul;
    constexpr size_t HALF4 = 9ul;
    constexpr size_t PAD4 = 20ul;
    const size_t out_base4 = ((frame * size_t(num_heads) + head) * size_t(frame_rows) + row) * PAD4;
    device packed_vec<T, 4>* qo4 = (device packed_vec<T, 4>*)q_out + out_base4;
    device packed_vec<T, 4>* ko4 = (device packed_vec<T, 4>*)k_out + out_base4;
    device packed_vec<T, 4>* vo4 = (device packed_vec<T, 4>*)v_out + out_base4;

    if (tid < 18u) {
        const size_t fr_base = frame * size_t(frame_rows) + row;
        const size_t q_base4 = ((fr_base * 3ul + 0ul) * size_t(num_heads) + head) * D4;
        const size_t k_base4 = ((fr_base * 3ul + 1ul) * size_t(num_heads) + head) * D4;
        const size_t v_base4 = ((fr_base * 3ul + 2ul) * size_t(num_heads) + head) * D4;
        const size_t cs_base4 = fr_base * D4;
        const device packed_vec<T, 4>* qkv4 = (const device packed_vec<T, 4>*)qkv;
        const device packed_float4* c4 = (const device packed_float4*)cosine + cs_base4;
        const device packed_float4* s4 = (const device packed_float4*)sine + cs_base4;

        const size_t idx = size_t(tid);
        const float4 cv = float4(c4[idx]);
        const float4 sv = float4(s4[idx]);
        if (tid < 9u) {
            const float4 q1 = float4(vec<T, 4>(qkv4[q_base4 + idx]));
            const float4 q2 = float4(vec<T, 4>(qkv4[q_base4 + idx + HALF4]));
            qo4[idx] = packed_vec<T, 4>(vec<T, 4>(q1 * cv + (-q2) * sv));
            const float4 k1 = float4(vec<T, 4>(qkv4[k_base4 + idx]));
            const float4 k2 = float4(vec<T, 4>(qkv4[k_base4 + idx + HALF4]));
            ko4[idx] = packed_vec<T, 4>(vec<T, 4>(k1 * cv + (-k2) * sv));
        } else {
            const float4 q2 = float4(vec<T, 4>(qkv4[q_base4 + idx]));
            const float4 q1 = float4(vec<T, 4>(qkv4[q_base4 + idx - HALF4]));
            qo4[idx] = packed_vec<T, 4>(vec<T, 4>(q2 * cv + q1 * sv));
            const float4 k2 = float4(vec<T, 4>(qkv4[k_base4 + idx]));
            const float4 k1 = float4(vec<T, 4>(qkv4[k_base4 + idx - HALF4]));
            ko4[idx] = packed_vec<T, 4>(vec<T, 4>(k2 * cv + k1 * sv));
        }
        vo4[idx] = qkv4[v_base4 + idx];
    } else if (tid < 20u) {
        const size_t idx = size_t(tid);
        const packed_vec<T, 4> zero4 = packed_vec<T, 4>(vec<T, 4>(T(0)));
        qo4[idx] = zero4;
        ko4[idx] = zero4;
        vo4[idx] = zero4;
    }
)metal";

inline constexpr auto kGlmVisionQkvNormRopeSrc = R"metal(
    #pragma clang fp contract(off)
    const size_t head = size_t(threadgroup_position_in_grid.x);
    const size_t row = size_t(threadgroup_position_in_grid.y);
    const uint lane = thread_index_in_simdgroup;
    constexpr size_t D4 = 16ul;
    constexpr size_t HALF4 = 8ul;
    const size_t q_base4 = ((row * 3ul + 0ul) * size_t(num_heads) + head) * D4;
    const size_t k_base4 = ((row * 3ul + 1ul) * size_t(num_heads) + head) * D4;
    const size_t v_base4 = ((row * 3ul + 2ul) * size_t(num_heads) + head) * D4;
    const size_t out_base4 = (head * size_t(rows) + row) * D4;
    const size_t cs_base4 = row * D4;

    const device packed_vec<T, 4>* qkv4 = (const device packed_vec<T, 4>*)qkv;
    const device packed_vec<T, 4>* qnw4 = (const device packed_vec<T, 4>*)q_norm_w;
    const device packed_vec<T, 4>* knw4 = (const device packed_vec<T, 4>*)k_norm_w;
    const device packed_float4* c4 = (const device packed_float4*)cosine + cs_base4;
    const device packed_float4* s4 = (const device packed_float4*)sine + cs_base4;
    device packed_vec<T, 4>* qo4 = (device packed_vec<T, 4>*)q_out + out_base4;
    device packed_vec<T, 4>* ko4 = (device packed_vec<T, 4>*)k_out + out_base4;
    device packed_vec<T, 4>* vo4 = (device packed_vec<T, 4>*)v_out + out_base4;

    float4 cv = float4(0.0f);
    float4 sv = float4(0.0f);
    if (lane < 16u) {
        cv = float4(c4[lane]);
        sv = float4(s4[lane]);
    }

    alignas(16) threadgroup packed_vec<T, 4> smem4[16];

    float4 qv = float4(0.0f);
    float qsq = 0.0f;
    if (lane < 16u) {
        qv = float4(vec<T, 4>(qkv4[q_base4 + size_t(lane)]));
        qsq = metal::fma(qv.x, qv.x, qsq);
        qsq = metal::fma(qv.y, qv.y, qsq);
        qsq = metal::fma(qv.z, qv.z, qsq);
        qsq = metal::fma(qv.w, qv.w, qsq);
    }
    const float q_inv_rms = metal::precise::rsqrt(simd_sum(qsq) / float(dim) + eps);
    if (lane < 16u) {
        const vec<T, 4> nw = vec<T, 4>(qnw4[lane]);
        smem4[lane] = packed_vec<T, 4>(nw * vec<T, 4>(qv * q_inv_rms));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 8u) {
        const float4 x1 = float4(vec<T, 4>(smem4[lane]));
        const float4 x2 = float4(vec<T, 4>(smem4[lane + HALF4]));
        qo4[lane] = packed_vec<T, 4>(vec<T, 4>(x1 * cv + (-x2) * sv));
    } else if (lane < 16u) {
        const float4 x2 = float4(vec<T, 4>(smem4[lane]));
        const float4 x1 = float4(vec<T, 4>(smem4[lane - HALF4]));
        qo4[lane] = packed_vec<T, 4>(vec<T, 4>(x2 * cv + x1 * sv));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float4 kv = float4(0.0f);
    float ksq = 0.0f;
    if (lane < 16u) {
        kv = float4(vec<T, 4>(qkv4[k_base4 + size_t(lane)]));
        ksq = metal::fma(kv.x, kv.x, ksq);
        ksq = metal::fma(kv.y, kv.y, ksq);
        ksq = metal::fma(kv.z, kv.z, ksq);
        ksq = metal::fma(kv.w, kv.w, ksq);
    }
    const float k_inv_rms = metal::precise::rsqrt(simd_sum(ksq) / float(dim) + eps);
    if (lane < 16u) {
        const vec<T, 4> nw = vec<T, 4>(knw4[lane]);
        smem4[lane] = packed_vec<T, 4>(nw * vec<T, 4>(kv * k_inv_rms));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 8u) {
        const float4 x1 = float4(vec<T, 4>(smem4[lane]));
        const float4 x2 = float4(vec<T, 4>(smem4[lane + HALF4]));
        ko4[lane] = packed_vec<T, 4>(vec<T, 4>(x1 * cv + (-x2) * sv));
    } else if (lane < 16u) {
        const float4 x2 = float4(vec<T, 4>(smem4[lane]));
        const float4 x1 = float4(vec<T, 4>(smem4[lane - HALF4]));
        ko4[lane] = packed_vec<T, 4>(vec<T, 4>(x2 * cv + x1 * sv));
    }

    if (lane < 16u) {
        vo4[lane] = qkv4[v_base4 + size_t(lane)];
    }
)metal";

inline constexpr auto kDs41VisionQkvRopeSrc = R"metal(
    #pragma clang fp contract(off)
    const size_t tid = size_t(thread_position_in_grid.x);
    const size_t row = size_t(thread_position_in_grid.y);
    constexpr size_t D4 = 16ul;
    constexpr size_t HALF4 = 8ul;
    const size_t head = tid >> 3;
    const size_t f4 = tid & 7ul;
    if (head >= size_t(num_heads) || row >= size_t(rows)) {
        return;
    }

    const size_t q_base4 = ((row * 3ul + 0ul) * size_t(num_heads) + head) * D4;
    const size_t k_base4 = ((row * 3ul + 1ul) * size_t(num_heads) + head) * D4;
    const size_t v_base4 = ((row * 3ul + 2ul) * size_t(num_heads) + head) * D4;
    const size_t out_base4 = (head * size_t(rows) + row) * D4;
    const size_t cs_base4 = row * HALF4;

    const device packed_vec<T, 4>* qkv4 = (const device packed_vec<T, 4>*)qkv;
    const device packed_float4* c4 = (const device packed_float4*)cos_r + cs_base4;
    const device packed_float4* s4 = (const device packed_float4*)sin_r + cs_base4;
    device packed_vec<T, 4>* qo4 = (device packed_vec<T, 4>*)q_out + out_base4;
    device packed_vec<T, 4>* ko4 = (device packed_vec<T, 4>*)k_out + out_base4;
    device packed_vec<T, 4>* vo4 = (device packed_vec<T, 4>*)v_out + out_base4;

    const float4 cv = float4(c4[f4]);
    const float4 sv = float4(s4[f4]);

    const float4 q1 = float4(vec<T, 4>(qkv4[q_base4 + f4]));
    const float4 q2 = float4(vec<T, 4>(qkv4[q_base4 + HALF4 + f4]));
    qo4[f4] = packed_vec<T, 4>(vec<T, 4>(q1 * cv - q2 * sv));
    qo4[HALF4 + f4] = packed_vec<T, 4>(vec<T, 4>(q2 * cv + q1 * sv));

    const float4 k1 = float4(vec<T, 4>(qkv4[k_base4 + f4]));
    const float4 k2 = float4(vec<T, 4>(qkv4[k_base4 + HALF4 + f4]));
    ko4[f4] = packed_vec<T, 4>(vec<T, 4>(k1 * cv - k2 * sv));
    ko4[HALF4 + f4] = packed_vec<T, 4>(vec<T, 4>(k2 * cv + k1 * sv));

    vo4[f4] = qkv4[v_base4 + f4];
    vo4[HALF4 + f4] = qkv4[v_base4 + HALF4 + f4];
)metal";

inline constexpr auto kInkling2VisionQkRopeSrc = R"metal(
    #pragma clang fp contract(off)
    const size_t tid = size_t(thread_position_in_grid.x);
    const size_t row = size_t(thread_position_in_grid.y);
    constexpr size_t D4 = 16ul;
    const size_t head = tid >> 4;
    const size_t d4 = tid & 15ul;
    if (head >= size_t(num_heads) || row >= size_t(rows)) {
        return;
    }

    const size_t in_base4 = (row * size_t(num_heads) + head) * D4;
    const size_t out_base4 = (head * size_t(rows) + row) * D4;
    const size_t cs_base4 = row * D4;

    const device packed_vec<T, 4>* q4 = (const device packed_vec<T, 4>*)q_in + in_base4;
    const device packed_vec<T, 4>* k4 = (const device packed_vec<T, 4>*)k_in + in_base4;
    const device packed_float4* c4 = (const device packed_float4*)cosine + cs_base4;
    const device packed_float4* s4 = (const device packed_float4*)sine + cs_base4;
    device packed_vec<T, 4>* qo4 = (device packed_vec<T, 4>*)q_out + out_base4;
    device packed_vec<T, 4>* ko4 = (device packed_vec<T, 4>*)k_out + out_base4;

    const float4 cv = float4(c4[d4]);
    const float4 sv = float4(s4[d4]);

    const float4 qv = float4(vec<T, 4>(q4[d4]));
    const float4 qr = float4(-qv.y, qv.x, -qv.w, qv.z);
    qo4[d4] = packed_vec<T, 4>(vec<T, 4>(qv * cv + qr * sv));

    const float4 kv = float4(vec<T, 4>(k4[d4]));
    const float4 kr = float4(-kv.y, kv.x, -kv.w, kv.z);
    ko4[d4] = packed_vec<T, 4>(vec<T, 4>(kv * cv + kr * sv));
)metal";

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

// Decode in-memory image bytes, apply EXIF orientation 1..8 on RGBA, and composite
// transparent pixels onto an 8x8 checkerboard (204 / 153) in oriented coordinates.
VfRgbImage read_image_bytes_checkerboard(const uint8_t* data, size_t len, uint32_t max_pixels) {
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
    if (CGImageSourceGetStatusAtIndex(source.get(), 0) != kCGImageStatusComplete) {
        throw std::runtime_error("Truncated or corrupt image data");
    }
    CfOwned<CFDictionaryRef, CFRelease> props(
        CGImageSourceCopyPropertiesAtIndex(source.get(), 0, nullptr), CFRelease);
    const int orientation = read_exif_orientation(props.get());
    if (props) {
        const auto pw = cf_dict_int64(props.get(), kCGImagePropertyPixelWidth);
        const auto ph = cf_dict_int64(props.get(), kCGImagePropertyPixelHeight);
        if (pw && ph) {
            if (*pw <= 0 || *ph <= 0 || *pw > INT32_MAX || *ph > INT32_MAX ||
                static_cast<uint64_t>(*pw) > limit / static_cast<uint64_t>(*ph)) {
                throw std::runtime_error("Image dimensions exceed maximum allowed pixels");
            }
        }
    }
    CfOwned<CGImageRef, CGImageRelease> image(
        CGImageSourceCreateImageAtIndex(source.get(), 0, nullptr), CGImageRelease);
    if (!image) {
        throw std::runtime_error("Cannot decode image");
    }
    const size_t width = CGImageGetWidth(image.get());
    const size_t height = CGImageGetHeight(image.get());
    if (width == 0 || height == 0 || width > INT32_MAX || height > INT32_MAX ||
        width > SIZE_MAX / height / 4) {
        throw std::runtime_error("Invalid image dimensions");
    }
    if (static_cast<uint64_t>(width) > limit / static_cast<uint64_t>(height)) {
        throw std::runtime_error("Image dimensions exceed maximum allowed pixels");
    }

    std::vector<uint8_t> rgba(width * height * 4, 0);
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

    const int w = static_cast<int>(width);
    const int h = static_cast<int>(height);
    const bool swapped = orientation >= 5 && orientation <= 8;
    const int out_w = swapped ? h : w;
    const int out_h = swapped ? w : h;
    VfRgbImage out{out_w, out_h, std::vector<uint8_t>(static_cast<size_t>(out_w) * out_h * channels)};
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
            const size_t src_off = (static_cast<size_t>(y) * width + static_cast<size_t>(x)) * 4;
            const size_t dst_off =
                (static_cast<size_t>(dy) * static_cast<size_t>(out_w) + static_cast<size_t>(dx)) *
                channels;
            const int alpha = rgba[src_off + 3];
            const int bg = (((dy / 8) + (dx / 8)) % 2 == 0) ? 204 : 153;
            const int inv_alpha = 255 - alpha;
            const int bg_term = (inv_alpha * bg + 127) / 255;
            for (int c = 0; c < channels; ++c) {
                out.pixels[dst_off + c] =
                    static_cast<uint8_t>(std::min(255, static_cast<int>(rgba[src_off + c]) + bg_term));
            }
        }
    }
    return out;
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

    static mx::array apply_rope(const mx::array& x, const mx::array& cosine, const mx::array& sine) {
        const auto rotated = rotate_half(x);
        if (mx::default_device() != mx::Device::gpu) {
            return mx::astype(x * cosine + rotated * sine, x.dtype());
        }
        static const auto compiled = mx::compile([](const std::vector<mx::array>& input) {
            return std::vector{mx::astype(input[0] * input[2] + input[1] * input[3], input[0].dtype())};
        }, true);
        return compiled({x, rotated, cosine, sine})[0];
    }

    static std::array<mx::array, 3> qkv_rope_pad(
        const mx::array& qkv_in, const mx::array& cosine, const mx::array& sine, int frames) {
        const bool shape_ok =
            mx::default_device() == mx::Device::gpu && frames > 0 &&
            vision_fused_dtype(qkv_in.dtype()) &&
            qkv_in.ndim() == 3 && qkv_in.shape(0) == frames && qkv_in.shape(1) > 0 &&
            qkv_in.shape(2) == 3 * heads * head_dim &&
            cosine.ndim() == 4 && sine.ndim() == 4 &&
            cosine.shape(0) == frames && cosine.shape(1) == 1 &&
            cosine.shape(2) == qkv_in.shape(1) && cosine.shape(3) == head_dim &&
            sine.shape() == cosine.shape() &&
            cosine.dtype() == mx::float32 && sine.dtype() == mx::float32 &&
            qkv_in.size() >= 8 && cosine.size() >= 8 && sine.size() >= 8 &&
            static_cast<int64_t>(heads) * 32 <= std::numeric_limits<int32_t>::max() &&
            is_vision_row_contiguous(qkv_in) &&
            is_vision_row_contiguous(cosine) && is_vision_row_contiguous(sine);
        if (shape_ok && qwen_vision_fused_enabled()) {
            g_qwen_vision_qkv_rope_pad_hits.fetch_add(1, std::memory_order_relaxed);
            const int frame_rows = qkv_in.shape(1);
            static const auto kernel = vf::metal_kernel(
                "vf_qwen_vision_qkv_rope_pad",
                {"qkv", "cosine", "sine", "frame_rows", "num_heads"},
                {"q_out", "k_out", "v_out"},
                kQwenVisionQkvRopePadSrc,
                "",
                true,
                false);
            const mx::Shape out_shape{frames, heads, frame_rows, attention_head_dim};
            auto outs = kernel(
                {mx::contiguous(qkv_in), mx::contiguous(cosine), mx::contiguous(sine),
                 mx::array(frame_rows, mx::int32), mx::array(heads, mx::int32)},
                {out_shape, out_shape, out_shape},
                {qkv_in.dtype(), qkv_in.dtype(), qkv_in.dtype()},
                {heads * 32, frame_rows, frames},
                {32, 1, 1},
                {{"T", qkv_in.dtype()}},
                std::nullopt,
                false,
                {});
            return {std::move(outs[0]), std::move(outs[1]), std::move(outs[2])};
        }
        const int frame_rows = qkv_in.shape(1);
        const auto qkv_states = mx::transpose(
            mx::reshape(qkv_in, {frames, frame_rows, 3, heads, head_dim}), {2, 0, 3, 1, 4});
        auto parts = mx::split(qkv_states, 3, 0);
        for (auto& state : parts) {
            state = mx::squeeze(state, 0);
        }
        for (int i = 0; i < 2; ++i) {
            parts[i] = apply_rope(parts[i], cosine, sine);
        }
        for (auto& state : parts) {
            state = mx::pad(state, {-1}, {0}, {attention_head_dim - head_dim});
        }
        return {std::move(parts[0]), std::move(parts[1]), std::move(parts[2])};
    }

    mx::array operator()(const mx::array& x, const mx::array& cosine, const mx::array& sine,
                         int frames) const {
        const int frame_rows = x.shape(1);
        auto parts = qkv_rope_pad(qkv(norm1(x)), cosine, sine, frames);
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
    virtual mx::array encode_inkling2(const mx::array&, int, int) const {
        throw std::invalid_argument("Vision tower is not an Inkling-2 vision encoder");
    }
    virtual mx::array encode_deepseek41(const mx::array&, int, int) const {
        throw std::invalid_argument("Vision tower is not a DeepSeek-V4.1 vision encoder");
    }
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

    static mx::array forward_blocks(const std::vector<VisionBlock>& blocks, mx::array hidden,
                                   const mx::array& cosine, const mx::array& sine, int frames) {
        const size_t rows = static_cast<size_t>(hidden.shape(0)) * static_cast<size_t>(hidden.shape(1));
        const size_t interval = rows >= 2048 && mx::default_device() == mx::Device::gpu
                              ? (rows >= 6144 ? 1 : 2) : 0;
        // Wait between groups of large blocks so earlier command buffers can release their inputs.
        for (size_t i = 0; i < blocks.size(); ++i) {
            hidden = blocks[i](hidden, cosine, sine, frames);
            const size_t completed = i + 1;
            if (interval && completed < blocks.size() && completed % interval == 0) {
                mx::eval(hidden);
            }
        }
        return hidden;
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
        hidden = forward_blocks(blocks, std::move(hidden), cosine, sine, frames);
        const int merged_rows = frame_rows / (merge_size * merge_size);
        auto merged = merge_out(
            gelu({merge_in(mx::reshape(merge_norm(hidden), {frames, merged_rows, merged_size}))})[0]);
        return mx::reshape(merged, {frames * merged_rows, merged.shape(-1)});
    }
};

struct GlmVision final : VfVision {
    static constexpr int kHidden = 1024;
    static constexpr int kHeads = 16;
    static constexpr int kHeadDim = 64;
    static constexpr float kRmsEps = 1e-5f;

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

    static mx::array clamp_swiglu(mx::array gate, mx::array up) {
        gate = mx::minimum(gate, mx::array(10.f, gate.dtype()));
        up = mx::clip(up, mx::array(-10.f, up.dtype()), mx::array(10.f, up.dtype()));
        return gate * mx::sigmoid(gate) * up;
    }

    static mx::array apply_swiglu(const mx::array& gate, const mx::array& up) {
        if (mx::default_device() != mx::Device::gpu) {
            return clamp_swiglu(gate, up);
        }
        static const auto compiled = mx::compile([](const std::vector<mx::array>& input) {
            return std::vector{clamp_swiglu(input[0], input[1])};
        }, true);
        return compiled({gate, up})[0];
    }

    mx::array mlp(const mx::array& x, const std::string& name) const {
        auto gate = linear(x, name + ".gate_proj");
        auto up = linear(x, name + ".up_proj");
        return linear(apply_swiglu(gate, up), name + ".down_proj");
    }

    static mx::array apply_rope(const mx::array& q, const mx::array& cosine, const mx::array& sine) {
        const int rows = q.shape(0);
        auto f = mx::astype(q, mx::float32);
        auto lo = mx::slice(f, {0, 0, 0}, {rows, kHeads, kHeadDim / 2});
        auto hi = mx::slice(f, {0, 0, kHeadDim / 2}, {rows, kHeads, kHeadDim});
        auto rotated = mx::concatenate({-hi, lo}, -1);
        if (mx::default_device() != mx::Device::gpu) {
            return mx::astype(f * cosine + rotated * sine, q.dtype());
        }
        static const auto compiled = mx::compile([](const std::vector<mx::array>& input) {
            const auto& q = input[0];
            return std::vector{mx::astype(mx::astype(q, mx::float32) * input[2] +
                                             input[1] * input[3],
                                         q.dtype())};
        }, true);
        return compiled({q, rotated, cosine, sine})[0];
    }

    static std::array<mx::array, 3> qkv_norm_rope_pack(
        const mx::array& qkv_lin, const mx::array& q_norm_w, const mx::array& k_norm_w,
        const mx::array& cosine, const mx::array& sine, float eps) {
        const bool shape_ok =
            mx::default_device() == mx::Device::gpu &&
            vision_fused_dtype(qkv_lin.dtype()) &&
            qkv_lin.ndim() == 2 && qkv_lin.shape(0) > 0 &&
            qkv_lin.shape(1) == 3 * kHeads * kHeadDim &&
            q_norm_w.ndim() == 1 && q_norm_w.shape(0) == kHeadDim &&
            k_norm_w.ndim() == 1 && k_norm_w.shape(0) == kHeadDim &&
            q_norm_w.dtype() == qkv_lin.dtype() && k_norm_w.dtype() == qkv_lin.dtype() &&
            cosine.ndim() == 3 && sine.ndim() == 3 &&
            cosine.shape(0) == qkv_lin.shape(0) && cosine.shape(1) == 1 &&
            cosine.shape(2) == kHeadDim && sine.shape() == cosine.shape() &&
            cosine.dtype() == mx::float32 && sine.dtype() == mx::float32 &&
            qkv_lin.size() >= 8 && q_norm_w.size() >= 8 && k_norm_w.size() >= 8 &&
            cosine.size() >= 8 && sine.size() >= 8 &&
            static_cast<int64_t>(kHeads) * 32 <= std::numeric_limits<int32_t>::max() &&
            is_vision_row_contiguous(qkv_lin) &&
            is_vision_row_contiguous(q_norm_w) && is_vision_row_contiguous(k_norm_w) &&
            is_vision_row_contiguous(cosine) && is_vision_row_contiguous(sine);
        if (shape_ok && glm_vision_fused_enabled()) {
            g_glm_vision_qkv_norm_rope_hits.fetch_add(1, std::memory_order_relaxed);
            const int rows = qkv_lin.shape(0);
            static const auto kernel = vf::metal_kernel(
                "vf_glm_vision_qkv_norm_rope",
                {"qkv", "q_norm_w", "k_norm_w", "cosine", "sine", "rows", "num_heads", "dim", "eps"},
                {"q_out", "k_out", "v_out"},
                kGlmVisionQkvNormRopeSrc,
                "",
                true,
                false);
            const mx::Shape out_shape{1, kHeads, rows, kHeadDim};
            auto outs = kernel(
                {mx::contiguous(qkv_lin), mx::contiguous(q_norm_w), mx::contiguous(k_norm_w),
                 mx::contiguous(cosine), mx::contiguous(sine),
                 mx::array(rows, mx::int32), mx::array(kHeads, mx::int32),
                 mx::array(kHeadDim, mx::int32), mx::array(eps, mx::float32)},
                {out_shape, out_shape, out_shape},
                {qkv_lin.dtype(), qkv_lin.dtype(), qkv_lin.dtype()},
                {kHeads * 32, rows, 1},
                {32, 1, 1},
                {{"T", qkv_lin.dtype()}},
                std::nullopt,
                false,
                {});
            return {std::move(outs[0]), std::move(outs[1]), std::move(outs[2])};
        }
        const int rows = qkv_lin.shape(0);
        const auto qkv = mx::reshape(qkv_lin, {rows, 3, kHeads, kHeadDim});
        const auto lane = [&](int part) {
            auto q = mx::squeeze(mx::slice(qkv, {0, part, 0, 0}, {rows, part + 1, kHeads, kHeadDim}), 1);
            if (part != 2) {
                q = mx::fast::rms_norm(q, part == 0 ? q_norm_w : k_norm_w, eps);
                q = apply_rope(q, cosine, sine);
            }
            return mx::expand_dims(mx::transpose(q, {1, 0, 2}), 0);
        };
        return {lane(0), lane(1), lane(2)};
    }

    mx::array forward_block(const mx::array& x, const mx::array& cosine, const mx::array& sine,
                            int block) const {
        const int rows = x.shape(0);
        const auto p = "blocks." + std::to_string(block);
        const auto n = mx::fast::rms_norm(x, at(p + ".norm1.weight"), kRmsEps);
        auto parts = qkv_norm_rope_pack(
            linear(n, p + ".attn.qkv"),
            at(p + ".attn.q_norm.weight"),
            at(p + ".attn.k_norm.weight"),
            cosine, sine, kRmsEps);
        auto attn = mx::fast::scaled_dot_product_attention(parts[0], parts[1], parts[2], .125f);
        attn = mx::reshape(mx::transpose(mx::squeeze(attn, 0), {1, 0, 2}), {rows, kHidden});
        const auto residual = x + linear(attn, p + ".attn.proj");
        return residual + mlp(mx::fast::rms_norm(residual, at(p + ".norm2.weight"), kRmsEps), p + ".mlp");
    }

    mx::array operator()(const PreparedImage& image) const override {
        if (image.grid_t != 1) {
            throw std::invalid_argument("GLM vision requires grid_t == 1");
        }
        const int rows = image.grid_h * image.grid_w;
        auto patch = mx::transpose(at("patch_embed.proj.weight"), {0,2,3,4,1});
        auto input = mx::astype(image.patches, mx::bfloat16);
        auto x = mx::reshape(mx::conv3d(input, patch, {2,14,14}) +
                             at("patch_embed.proj.bias"), {rows,kHidden});
        auto inv = mx::reciprocal(mx::power(mx::array(10000.f),
                           mx::arange(0,kHeadDim/2,2,mx::float32) / float(kHeadDim/2)));
        auto xy = mx::concatenate({mx::outer(image.y,inv),mx::outer(image.x,inv)},-1);
        auto phase = mx::expand_dims(mx::concatenate({xy,xy},-1),1);
        auto cosine = mx::cos(phase);
        auto sine = mx::sin(phase);
        for (int block = 0; block < 24; ++block) {
            x = forward_block(x, cosine, sine, block);
            mx::eval(x);
        }
        x = mx::fast::rms_norm(x,at("post_layernorm.weight"),kRmsEps);
        auto down = mx::transpose(at("downsample.weight"),{0,2,3,1});
        x = mx::reshape(mx::conv2d(mx::reshape(x,{-1,2,2,kHidden}),down,{2,2}) +
                        at("downsample.bias"),{-1,4096});
        x = mx::fast::layer_norm(linear(x,"merger.proj"),at("merger.post_projection_norm.weight"),
                                 at("merger.post_projection_norm.bias"),kRmsEps);
        auto f = mx::astype(x,mx::float32);
        x = mx::astype(0.5f*f*(1.f+mx::erf(f*0.7071067811865475f)),x.dtype());
        return mlp(x,"merger");
    }
};

struct Inkling2Vision final : VfVision {
    static constexpr int kHidden = 1024;
    static constexpr int kInter = 4096;
    static constexpr int kHeads = 16;
    static constexpr int kHeadDim = kHidden / kHeads;
    static constexpr int kPatchSize = 20;
    static constexpr int kMerge = 2;
    static constexpr int kPatchDim = kPatchSize * kPatchSize * channels;
    static constexpr int kBaseGrid = 32;
    static constexpr int kMergedDim = kHidden * kMerge * kMerge;

    struct LayerNormEps {
        mx::array scale;
        mx::array bias;
        float eps;

        LayerNormEps(const Weights& weights, const std::string& prefix, float e)
            : scale(weight(weights, prefix + ".weight", {kHidden})),
              bias(weight(weights, prefix + ".bias", {kHidden})),
              eps(e) {}

        mx::array operator()(const mx::array& x) const {
            return mx::fast::layer_norm(x, scale, bias, eps);
        }

        uint64_t nbytes() const {
            return static_cast<uint64_t>(scale.nbytes()) + static_cast<uint64_t>(bias.nbytes());
        }
    };

    struct OptionalBiasLinear {
        mx::array transposed_weight;
        std::optional<mx::array> bias;

        OptionalBiasLinear(const Weights& weights, const std::string& prefix, int in, int out,
                           bool load_bias)
            : transposed_weight(mx::transpose(weight(weights, prefix + ".weight", {out, in}))) {
            if (load_bias) {
                bias.emplace(weight(weights, prefix + ".bias", {out}));
            }
        }

        mx::array operator()(const mx::array& x) const {
            if (bias) {
                return mx::addmm(*bias, x, transposed_weight);
            }
            return mx::matmul(x, transposed_weight);
        }

        uint64_t nbytes() const {
            uint64_t total = static_cast<uint64_t>(transposed_weight.nbytes());
            if (bias) {
                total += static_cast<uint64_t>(bias->nbytes());
            }
            return total;
        }
    };

    struct Block {
        LayerNormEps ln_1;
        LayerNormEps ln_2;
        mx::array ls_1_gamma;
        mx::array ls_2_gamma;
        Linear q_proj;
        Linear k_proj;
        Linear v_proj;
        Linear out_proj;
        Linear c_fc;
        Linear c_proj;

        Block(const Weights& weights, const std::string& prefix, float eps)
            : ln_1(weights, prefix + ".ln_1", eps),
              ln_2(weights, prefix + ".ln_2", eps),
              ls_1_gamma(weight(weights, prefix + ".ls_1.gamma", {kHidden})),
              ls_2_gamma(weight(weights, prefix + ".ls_2.gamma", {kHidden})),
              q_proj(weights, prefix + ".self_attn.q_proj", kHidden, kHidden),
              k_proj(weights, prefix + ".self_attn.k_proj", kHidden, kHidden),
              v_proj(weights, prefix + ".self_attn.v_proj", kHidden, kHidden),
              out_proj(weights, prefix + ".self_attn.out_proj", kHidden, kHidden),
              c_fc(weights, prefix + ".mlp.c_fc", kHidden, kInter),
              c_proj(weights, prefix + ".mlp.c_proj", kInter, kHidden) {}

        static mx::array rotate_pairs(const mx::array& x) {
            const int n = x.shape(2);
            auto pairs = mx::reshape(x, {1, kHeads, n, kHeadDim / 2, 2});
            auto even = mx::squeeze(mx::slice(pairs, {0, 0, 0, 0, 0}, {1, kHeads, n, kHeadDim / 2, 1}), -1);
            auto odd = mx::squeeze(mx::slice(pairs, {0, 0, 0, 0, 1}, {1, kHeads, n, kHeadDim / 2, 2}), -1);
            return mx::reshape(mx::stack({-odd, even}, -1), {1, kHeads, n, kHeadDim});
        }

        static mx::array apply_rope(const mx::array& x, const mx::array& cosine, const mx::array& sine) {
            const auto rotated = rotate_pairs(x);
            if (mx::default_device() != mx::Device::gpu) {
                return mx::astype(mx::astype(x, mx::float32) * cosine +
                                      mx::astype(rotated, mx::float32) * sine,
                                  x.dtype());
            }
            static const auto compiled = mx::compile([](const std::vector<mx::array>& input) {
                const auto& x = input[0];
                return std::vector{mx::astype(mx::astype(x, mx::float32) * input[2] +
                                                 mx::astype(input[1], mx::float32) * input[3],
                                             x.dtype())};
            }, true);
            return compiled({x, rotated, cosine, sine})[0];
        }

        static mx::array layer_scale_residual(
            const mx::array& residual, const mx::array& gamma, const mx::array& projection) {
            if (mx::default_device() != mx::Device::gpu) {
                return residual + gamma * projection;
            }
            static const auto compiled = mx::compile([](const std::vector<mx::array>& input) {
                return std::vector{input[0] + input[1] * input[2]};
            }, true);
            return compiled({residual, gamma, projection})[0];
        }

        static std::pair<mx::array, mx::array> qk_rope_pack(
            const mx::array& q_lin, const mx::array& k_lin,
            const mx::array& cosine, const mx::array& sine) {
            const bool shape_ok =
                mx::default_device() == mx::Device::gpu &&
                vision_fused_dtype(q_lin.dtype()) && k_lin.dtype() == q_lin.dtype() &&
                q_lin.ndim() == 2 && k_lin.ndim() == 2 &&
                q_lin.shape(0) > 0 && q_lin.shape() == k_lin.shape() &&
                q_lin.shape(1) == kHeads * kHeadDim &&
                cosine.ndim() == 4 && sine.ndim() == 4 &&
                cosine.shape(0) == 1 && cosine.shape(1) == 1 &&
                cosine.shape(2) == q_lin.shape(0) && cosine.shape(3) == kHeadDim &&
                sine.shape() == cosine.shape() &&
                cosine.dtype() == mx::float32 && sine.dtype() == mx::float32 &&
                q_lin.size() >= 8 && k_lin.size() >= 8 &&
                cosine.size() >= 8 && sine.size() >= 8 &&
                static_cast<int64_t>(kHeads) * 16 <= std::numeric_limits<int32_t>::max() &&
                is_vision_row_contiguous(q_lin) && is_vision_row_contiguous(k_lin) &&
                is_vision_row_contiguous(cosine) && is_vision_row_contiguous(sine);
            if (shape_ok && inkling2_vision_fused_enabled()) {
                g_inkling2_vision_qk_rope_hits.fetch_add(1, std::memory_order_relaxed);
                const int n = q_lin.shape(0);
                static const auto kernel = vf::metal_kernel(
                    "vf_inkling2_vision_qk_rope",
                    {"q_in", "k_in", "cosine", "sine", "rows", "num_heads"},
                    {"q_out", "k_out"},
                    kInkling2VisionQkRopeSrc,
                    "",
                    true,
                    false);
                const mx::Shape out_shape{1, kHeads, n, kHeadDim};
                auto outs = kernel(
                    {mx::contiguous(q_lin), mx::contiguous(k_lin),
                     mx::contiguous(cosine), mx::contiguous(sine),
                     mx::array(n, mx::int32), mx::array(kHeads, mx::int32)},
                    {out_shape, out_shape},
                    {q_lin.dtype(), k_lin.dtype()},
                    {kHeads * 16, n, 1},
                    {kHeads * 16, 1, 1},
                    {{"T", q_lin.dtype()}},
                    std::nullopt,
                    false,
                    {});
                return {std::move(outs[0]), std::move(outs[1])};
            }
            const int n = q_lin.shape(0);
            auto q = mx::transpose(mx::reshape(q_lin, {1, n, kHeads, kHeadDim}), {0, 2, 1, 3});
            auto k = mx::transpose(mx::reshape(k_lin, {1, n, kHeads, kHeadDim}), {0, 2, 1, 3});
            return {apply_rope(q, cosine, sine), apply_rope(k, cosine, sine)};
        }

        mx::array operator()(const mx::array& x, const mx::array& cosine, const mx::array& sine) const {
            const int n = x.shape(0);
            const auto n1 = ln_1(x);
            auto [q, k] = qk_rope_pack(q_proj(n1), k_proj(n1), cosine, sine);
            auto v = mx::transpose(mx::reshape(v_proj(n1), {1, n, kHeads, kHeadDim}), {0, 2, 1, 3});
            auto attn = mx::fast::scaled_dot_product_attention(
                q, k, v, 1.0f / std::sqrt(static_cast<float>(kHeadDim)));
            attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {n, kHidden});
            const auto residual = x + ls_1_gamma * out_proj(attn);
            return layer_scale_residual(residual, ls_2_gamma, c_proj(gelu({c_fc(ln_2(residual))})[0]));
        }

        uint64_t nbytes() const {
            return ln_1.nbytes() + ln_2.nbytes() +
                   static_cast<uint64_t>(ls_1_gamma.nbytes()) +
                   static_cast<uint64_t>(ls_2_gamma.nbytes()) +
                   q_proj.nbytes() + k_proj.nbytes() + v_proj.nbytes() + out_proj.nbytes() +
                   c_fc.nbytes() + c_proj.nbytes();
        }
    };

    mx::array class_embedding;
    mx::array cls_position_embedding;
    mx::array patch_weight_t;
    mx::array position_embedding;
    LayerNormEps ln_pre;
    std::vector<Block> layers;
    OptionalBiasLinear proj_in;
    OptionalBiasLinear proj_out;
    float rope_theta;
    uint64_t total_weight_bytes = 0;

    Inkling2Vision(const Weights& weights, int num_layers, int output_size, float ln_eps,
                   float theta, bool projector_bias)
        : class_embedding(weight(weights, "backbone.embeddings.class_embedding", {kHidden})),
          cls_position_embedding(
              weight(weights, "backbone.embeddings.cls_position_embedding", {kHidden})),
          patch_weight_t(mx::transpose(
              weight(weights, "backbone.embeddings.patch_embedding.weight", {kHidden, kPatchDim}))),
          position_embedding(weight(weights, "backbone.embeddings.position_embedding",
                                    {kBaseGrid * kBaseGrid, kHidden})),
          ln_pre(weights, "backbone.ln_pre", ln_eps),
          proj_in(weights, "proj_in", kMergedDim, kMergedDim, projector_bias),
          proj_out(weights, "proj_out", kMergedDim, output_size, projector_bias),
          rope_theta(theta) {
        layers.reserve(static_cast<size_t>(num_layers));
        for (int i = 0; i < num_layers; ++i) {
            layers.emplace_back(weights, "backbone.layers." + std::to_string(i), ln_eps);
        }
        uint64_t bytes = static_cast<uint64_t>(class_embedding.nbytes()) +
                         static_cast<uint64_t>(cls_position_embedding.nbytes()) +
                         static_cast<uint64_t>(patch_weight_t.nbytes()) +
                         static_cast<uint64_t>(position_embedding.nbytes()) +
                         ln_pre.nbytes() + proj_in.nbytes() + proj_out.nbytes();
        std::vector<mx::array> eval_list = {
            class_embedding, cls_position_embedding, patch_weight_t, position_embedding,
            ln_pre.scale, ln_pre.bias, proj_in.transposed_weight, proj_out.transposed_weight,
        };
        if (proj_in.bias) eval_list.push_back(*proj_in.bias);
        if (proj_out.bias) eval_list.push_back(*proj_out.bias);
        for (const auto& block : layers) {
            bytes += block.nbytes();
            eval_list.push_back(block.ln_1.scale);
            eval_list.push_back(block.ln_1.bias);
            eval_list.push_back(block.ln_2.scale);
            eval_list.push_back(block.ln_2.bias);
            eval_list.push_back(block.ls_1_gamma);
            eval_list.push_back(block.ls_2_gamma);
            eval_list.push_back(block.q_proj.transposed_weight);
            eval_list.push_back(block.q_proj.bias);
            eval_list.push_back(block.k_proj.transposed_weight);
            eval_list.push_back(block.k_proj.bias);
            eval_list.push_back(block.v_proj.transposed_weight);
            eval_list.push_back(block.v_proj.bias);
            eval_list.push_back(block.out_proj.transposed_weight);
            eval_list.push_back(block.out_proj.bias);
            eval_list.push_back(block.c_fc.transposed_weight);
            eval_list.push_back(block.c_fc.bias);
            eval_list.push_back(block.c_proj.transposed_weight);
            eval_list.push_back(block.c_proj.bias);
        }
        mx::eval(eval_list);
        total_weight_bytes = bytes;
    }

    uint64_t weight_bytes() const override {
        return total_weight_bytes;
    }

    mx::array operator()(const PreparedImage&) const override {
        throw std::invalid_argument("Inkling-2 vision requires vf_inkling2_vision_encode");
    }

    static mx::array resize_bilinear_nhwc(const mx::array& table, int h_out, int w_out) {
        auto flat = mx::astype(table, mx::float32);
        const auto make_axis = [](int out_size) {
            auto src = (mx::arange(0, out_size, mx::float32) + mx::array(0.5f)) *
                           mx::array(static_cast<float>(kBaseGrid) / static_cast<float>(out_size)) -
                       mx::array(0.5f);
            auto clipped = mx::clip(src, mx::array(0.0f), mx::array(static_cast<float>(kBaseGrid - 1)));
            auto low = mx::astype(mx::floor(clipped), mx::int32);
            auto high = mx::minimum(low + 1, mx::array(kBaseGrid - 1));
            auto weight = clipped - mx::astype(low, mx::float32);
            return std::tuple{low, high, weight};
        };
        auto [y0, y1, wy] = make_axis(h_out);
        auto [x0, x1, wx] = make_axis(w_out);
        auto y0_2d = mx::expand_dims(y0, 1);
        auto y1_2d = mx::expand_dims(y1, 1);
        auto x0_2d = mx::expand_dims(x0, 0);
        auto x1_2d = mx::expand_dims(x1, 0);
        const int hw = h_out * w_out;
        auto p00 = mx::take(flat, mx::reshape(y0_2d * kBaseGrid + x0_2d, {hw}), 0);
        auto p01 = mx::take(flat, mx::reshape(y0_2d * kBaseGrid + x1_2d, {hw}), 0);
        auto p10 = mx::take(flat, mx::reshape(y1_2d * kBaseGrid + x0_2d, {hw}), 0);
        auto p11 = mx::take(flat, mx::reshape(y1_2d * kBaseGrid + x1_2d, {hw}), 0);
        auto wy_f = mx::reshape(mx::broadcast_to(mx::expand_dims(wy, 1), {h_out, w_out}), {hw, 1});
        auto wx_f = mx::reshape(mx::broadcast_to(mx::expand_dims(wx, 0), {h_out, w_out}), {hw, 1});
        auto top = p00 * (mx::array(1.0f) - wx_f) + p01 * wx_f;
        auto bot = p10 * (mx::array(1.0f) - wx_f) + p11 * wx_f;
        auto out = top * (mx::array(1.0f) - wy_f) + bot * wy_f;
        return mx::reshape(out, {h_out, w_out, kHidden});
    }

    mx::array encode_inkling2(const mx::array& pixel_values, int rows, int cols) const override {
        const int count = rows * cols;
        const int h_sub = rows * kMerge;
        const int w_sub = cols * kMerge;
        const int n_patches = count * kMerge * kMerge;
        const int n_total = n_patches + 1;
        const auto dtype = ln_pre.scale.dtype();

        auto patches = mx::astype(pixel_values, dtype);
        auto sub = mx::reshape(
            mx::transpose(mx::reshape(patches, {count, kMerge, kPatchSize, kMerge, kPatchSize, channels}),
                          {0, 1, 3, 2, 4, 5}),
            {n_patches, kPatchDim});
        auto x = mx::matmul(sub, patch_weight_t);

        auto pos_grid = mx::astype(resize_bilinear_nhwc(position_embedding, h_sub, w_sub), dtype);
        auto pos = mx::reshape(
            mx::transpose(mx::reshape(pos_grid, {rows, kMerge, cols, kMerge, kHidden}), {0, 2, 1, 3, 4}),
            {n_patches, kHidden});
        x = x + pos;

        auto cls = mx::reshape(mx::astype(class_embedding + cls_position_embedding, dtype), {1, kHidden});
        x = mx::concatenate({cls, x}, 0);
        x = ln_pre(x);

        // 2D RoPE positions: [0, 0] for CLS, then 1-indexed [x, y] in merged-cell sub-patch order.
        auto xx = mx::broadcast_to(mx::expand_dims(mx::arange(0, w_sub, mx::float32), 0), {h_sub, w_sub});
        auto yy = mx::broadcast_to(mx::expand_dims(mx::arange(0, h_sub, mx::float32), 1), {h_sub, w_sub});
        auto grid_xy = mx::reshape(
            mx::transpose(mx::reshape(mx::stack({xx, yy}, -1), {rows, kMerge, cols, kMerge, 2}),
                          {0, 2, 1, 3, 4}),
            {n_patches, 2}) + mx::array(1.0f);
        auto positions = mx::concatenate({mx::zeros({1, 2}, mx::float32), grid_xy}, 0);

        constexpr int spatial_dim = kHeadDim / 2;
        auto inv = mx::power(
            mx::array(rope_theta),
            -mx::arange(0, spatial_dim, 2, mx::float32) / static_cast<float>(spatial_dim));
        auto angles_half = mx::reshape(mx::expand_dims(positions, -1) * inv, {n_total, spatial_dim});
        auto angles = mx::reshape(mx::stack({angles_half, angles_half}, -1), {n_total, kHeadDim});
        auto cosine = mx::reshape(mx::cos(angles), {1, 1, n_total, kHeadDim});
        auto sine = mx::reshape(mx::sin(angles), {1, 1, n_total, kHeadDim});

        for (const auto& block : layers) {
            x = block(x, cosine, sine);
        }

        auto tokens = mx::reshape(mx::slice(x, {1, 0}, {n_total, kHidden}), {count, kMergedDim});
        return proj_out(gelu({proj_in(tokens)})[0]);
    }
};

struct DeepSeekV41Vision final : VfVision {
    static constexpr int kHidden = 1024;
    static constexpr int kHeads = 16;
    static constexpr int kHeadDim = 64;
    static constexpr int kInter = 2816;
    static constexpr int kPatchDim = 588;
    static constexpr int kDownsample = 3;
    static constexpr int kAlignerIn = 9216;
    static constexpr float kRmsEps = 1e-6f;
    static constexpr float kRopeTheta = 10000.0f;

    struct Block {
        mx::array norm1;
        mx::array norm2;
        Linear wqkv;
        Linear wo;
        mx::array w1_w;
        mx::array w2_w;

        Block(const Weights& weights, const std::string& prefix)
            : norm1(weight(weights, prefix + ".norm1.weight", {kHidden})),
              norm2(weight(weights, prefix + ".norm2.weight", {kHidden})),
              wqkv(weights, prefix + ".attn.wqkv", kHidden, kHidden * 3),
              wo(weights, prefix + ".attn.wo", kHidden, kHidden),
              w1_w(weight(weights, prefix + ".ffn.w1.weight", {kInter * 2, kHidden})),
              w2_w(weight(weights, prefix + ".ffn.w2.weight", {kHidden, kInter})) {}

        void collect(std::vector<mx::array>& out) const {
            out.push_back(norm1);
            out.push_back(norm2);
            out.push_back(wqkv.transposed_weight);
            out.push_back(wqkv.bias);
            out.push_back(wo.transposed_weight);
            out.push_back(wo.bias);
            out.push_back(w1_w);
            out.push_back(w2_w);
        }

        static mx::array apply_rope_half_split(
            const mx::array& t, const mx::array& cos_r, const mx::array& sin_r) {
            auto tf = mx::astype(t, mx::float32);
            auto halves = mx::split(tf, 2, -1);
            if (mx::default_device() != mx::Device::gpu) {
                auto r1 = halves[0] * cos_r - halves[1] * sin_r;
                auto r2 = halves[1] * cos_r + halves[0] * sin_r;
                return mx::astype(mx::concatenate({r1, r2}, -1), t.dtype());
            }
            static const auto compiled_first = mx::compile([](const std::vector<mx::array>& input) {
                return std::vector{input[0] * input[2] - input[1] * input[3]};
            }, true);
            static const auto compiled_second = mx::compile([](const std::vector<mx::array>& input) {
                return std::vector{input[1] * input[2] + input[0] * input[3]};
            }, true);
            const std::vector args{halves[0], halves[1], cos_r, sin_r};
            return mx::astype(mx::concatenate({compiled_first(args)[0], compiled_second(args)[0]}, -1),
                              t.dtype());
        }

        static mx::array apply_swiglu(const mx::array& gate, const mx::array& up) {
            if (mx::default_device() != mx::Device::gpu) {
                return (gate * mx::sigmoid(gate)) * up;
            }
            static const auto compiled = mx::compile([](const std::vector<mx::array>& input) {
                return std::vector{(input[0] * mx::sigmoid(input[0])) * input[1]};
            }, true);
            return compiled({gate, up})[0];
        }

        static std::array<mx::array, 3> qkv_rope_pack(
            const mx::array& qkv_lin, const mx::array& cos_r, const mx::array& sin_r) {
            const bool shape_ok =
                mx::default_device() == mx::Device::gpu &&
                vision_fused_dtype(qkv_lin.dtype()) &&
                qkv_lin.ndim() == 2 && qkv_lin.shape(0) > 0 &&
                qkv_lin.shape(1) == 3 * kHeads * kHeadDim &&
                cos_r.ndim() == 4 && sin_r.ndim() == 4 &&
                cos_r.shape(0) == 1 && cos_r.shape(1) == 1 &&
                cos_r.shape(2) == qkv_lin.shape(0) && cos_r.shape(3) == kHeadDim / 2 &&
                sin_r.shape() == cos_r.shape() &&
                cos_r.dtype() == mx::float32 && sin_r.dtype() == mx::float32 &&
                qkv_lin.size() >= 8 && cos_r.size() >= 8 && sin_r.size() >= 8 &&
                static_cast<int64_t>(kHeads) * 8 <= std::numeric_limits<int32_t>::max() &&
                is_vision_row_contiguous(qkv_lin) &&
                is_vision_row_contiguous(cos_r) && is_vision_row_contiguous(sin_r);
            if (shape_ok && ds41_vision_fused_enabled()) {
                g_ds41_vision_qkv_rope_hits.fetch_add(1, std::memory_order_relaxed);
                const int n_seq = qkv_lin.shape(0);
                static const auto kernel = vf::metal_kernel(
                    "vf_ds41_vision_qkv_rope",
                    {"qkv", "cos_r", "sin_r", "rows", "num_heads"},
                    {"q_out", "k_out", "v_out"},
                    kDs41VisionQkvRopeSrc,
                    "",
                    true,
                    false);
                const mx::Shape out_shape{1, kHeads, n_seq, kHeadDim};
                auto outs = kernel(
                    {mx::contiguous(qkv_lin), mx::contiguous(cos_r), mx::contiguous(sin_r),
                     mx::array(n_seq, mx::int32), mx::array(kHeads, mx::int32)},
                    {out_shape, out_shape, out_shape},
                    {qkv_lin.dtype(), qkv_lin.dtype(), qkv_lin.dtype()},
                    {kHeads * 8, n_seq, 1},
                    {kHeads * 8, 1, 1},
                    {{"T", qkv_lin.dtype()}},
                    std::nullopt,
                    false,
                    {});
                return {std::move(outs[0]), std::move(outs[1]), std::move(outs[2])};
            }
            const int n_seq = qkv_lin.shape(0);
            auto qkv = mx::split(qkv_lin, 3, -1);
            auto q = mx::transpose(mx::reshape(qkv[0], {1, n_seq, kHeads, kHeadDim}), {0, 2, 1, 3});
            auto k = mx::transpose(mx::reshape(qkv[1], {1, n_seq, kHeads, kHeadDim}), {0, 2, 1, 3});
            auto v = mx::transpose(mx::reshape(qkv[2], {1, n_seq, kHeads, kHeadDim}), {0, 2, 1, 3});
            q = apply_rope_half_split(q, cos_r, sin_r);
            k = apply_rope_half_split(k, cos_r, sin_r);
            return {std::move(q), std::move(k), std::move(v)};
        }

        mx::array operator()(
            const mx::array& x, const mx::array& cos_r, const mx::array& sin_r) const {
            const int n_seq = x.shape(0);
            auto h = mx::fast::rms_norm(x, norm1, kRmsEps);
            auto parts = qkv_rope_pack(wqkv(h), cos_r, sin_r);
            auto attn = mx::fast::scaled_dot_product_attention(parts[0], parts[1], parts[2], 0.125f);
            attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {n_seq, kHidden});
            auto res = x + wo(attn);

            auto h2 = mx::fast::rms_norm(res, norm2, kRmsEps);
            auto gu = mx::matmul(h2, mx::transpose(w1_w));
            auto split_gu = mx::split(gu, 2, -1);
            auto act = apply_swiglu(split_gu[0], split_gu[1]);
            return res + mx::matmul(act, mx::transpose(w2_w));
        }
    };

    static mx::array load_delim(const Weights& weights, const std::string& name, int out_w) {
        auto it = weights.find(name);
        if (it == weights.end()) {
            throw std::runtime_error("Missing DeepSeek-V4.1 vision tensor " + name);
        }
        const auto& a = it->second;
        if (a.shape() == mx::Shape{out_w}) {
            return a;
        }
        if (a.shape() == mx::Shape{1, out_w}) {
            return mx::reshape(a, {out_w});
        }
        throw std::runtime_error("Unexpected shape for DeepSeek-V4.1 vision tensor " + name);
    }

    int output_width;
    Linear patch_embed;
    std::vector<Block> blocks;
    mx::array norm_w;
    Linear aligner_w1;
    Linear aligner_w2;
    mx::array image_start;
    mx::array image_newline;
    mx::array image_end;
    uint64_t resident_bytes_ = 0;

    DeepSeekV41Vision(const Weights& weights, int num_layers, int out_w)
        : output_width(out_w),
          patch_embed(weights, "vision.patch_embed.proj", kPatchDim, kHidden),
          norm_w(weight(weights, "vision.norm.weight", {kHidden})),
          aligner_w1(weights, "aligner.w1", kAlignerIn, out_w),
          aligner_w2(weights, "aligner.w2", out_w, out_w),
          image_start(load_delim(weights, "image_start", out_w)),
          image_newline(load_delim(weights, "image_newline", out_w)),
          image_end(load_delim(weights, "image_end", out_w)) {
        blocks.reserve(static_cast<size_t>(num_layers));
        for (int i = 0; i < num_layers; ++i) {
            blocks.emplace_back(weights, "vision.blocks." + std::to_string(i));
        }
        std::vector<mx::array> all;
        all.push_back(patch_embed.transposed_weight);
        all.push_back(patch_embed.bias);
        for (const auto& blk : blocks) {
            blk.collect(all);
        }
        all.push_back(norm_w);
        all.push_back(aligner_w1.transposed_weight);
        all.push_back(aligner_w1.bias);
        all.push_back(aligner_w2.transposed_weight);
        all.push_back(aligner_w2.bias);
        all.push_back(image_start);
        all.push_back(image_newline);
        all.push_back(image_end);
        mx::eval(all);
        uint64_t total = 0;
        for (const auto& arr : all) {
            total += static_cast<uint64_t>(arr.nbytes());
        }
        resident_bytes_ = total;
    }

    uint64_t weight_bytes() const override { return resident_bytes_; }

    mx::array operator()(const PreparedImage&) const override {
        throw std::runtime_error("DeepSeek-V4.1 vision requires vf_deepseek41_vision_encode");
    }

    static mx::array forward_blocks(
        const std::vector<Block>& blocks, mx::array hidden,
        const mx::array& cos_r, const mx::array& sin_r) {
        const size_t rows = static_cast<size_t>(hidden.shape(0));
        const size_t interval =
            rows >= 2048 && mx::default_device() == mx::Device::gpu ? 2 : 0;
        for (size_t i = 0; i < blocks.size(); ++i) {
            hidden = blocks[i](hidden, cos_r, sin_r);
            const size_t completed = i + 1;
            if (interval && completed < blocks.size() && completed % interval == 0) {
                mx::eval(hidden);
            }
        }
        return hidden;
    }

    mx::array encode_deepseek41(const mx::array& input, int n_vit_h, int n_vit_w) const override {
        const int n_seq = n_vit_h * n_vit_w;
        auto x = patch_embed(mx::astype(input, patch_embed.transposed_weight.dtype()));

        // 2D half-split RoPE: dim=32 (16 H frequencies + 16 W frequencies), 0-indexed (y, x).
        std::vector<float> hpos(static_cast<size_t>(n_seq));
        std::vector<float> wpos(static_cast<size_t>(n_seq));
        size_t idx = 0;
        for (int r = 0; r < n_vit_h; ++r) {
            for (int c = 0; c < n_vit_w; ++c) {
                hpos[idx] = static_cast<float>(r);
                wpos[idx] = static_cast<float>(c);
                ++idx;
            }
        }
        constexpr int half_dim = kHeadDim / 2;
        auto inv_freq = 1.0f / mx::power(
            mx::array(kRopeTheta),
            mx::arange(0, half_dim, 2, mx::float32) / static_cast<float>(half_dim));
        auto fh = mx::outer(mx::array(hpos.data(), {n_seq}, mx::float32), inv_freq);
        auto fw = mx::outer(mx::array(wpos.data(), {n_seq}, mx::float32), inv_freq);
        auto freqs = mx::concatenate({fh, fw}, -1);
        auto cos_r = mx::reshape(mx::cos(freqs), {1, 1, n_seq, half_dim});
        auto sin_r = mx::reshape(mx::sin(freqs), {1, 1, n_seq, half_dim});

        x = forward_blocks(blocks, std::move(x), cos_r, sin_r);
        x = mx::fast::rms_norm(x, norm_w, kRmsEps);

        // Aligner: zero-pad right/bottom to multiple of 3, channel-major reshape -> w1 -> erf GELU -> w2.
        const int h_out = (n_vit_h + kDownsample - 1) / kDownsample;
        const int w_out = (n_vit_w + kDownsample - 1) / kDownsample;
        const int pad_h = h_out * kDownsample - n_vit_h;
        const int pad_w = w_out * kDownsample - n_vit_w;
        x = mx::reshape(x, {n_vit_h, n_vit_w, kHidden});
        if (pad_h > 0 || pad_w > 0) {
            x = mx::pad(x, {{0, pad_h}, {0, pad_w}, {0, 0}}, mx::array(0.0f, x.dtype()));
        }
        x = mx::reshape(x, {h_out, kDownsample, w_out, kDownsample, kHidden});
        x = mx::transpose(x, {0, 2, 4, 1, 3});
        x = mx::reshape(x, {h_out * w_out, kAlignerIn});
        x = aligner_w2(gelu({aligner_w1(x)})[0]);

        // Assemble full visual span: [image_start, row_0, image_newline, ..., row_{h-1}, image_newline, image_end].
        auto grid = mx::reshape(x, {h_out, w_out, output_width});
        auto nl = mx::broadcast_to(
            mx::reshape(mx::astype(image_newline, grid.dtype()), {1, 1, output_width}),
            {h_out, 1, output_width});
        auto rows_with_nl = mx::reshape(mx::concatenate({grid, nl}, 1), {h_out * (w_out + 1), output_width});
        auto start_row = mx::reshape(mx::astype(image_start, grid.dtype()), {1, output_width});
        auto end_row = mx::reshape(mx::astype(image_end, grid.dtype()), {1, output_width});
        return mx::concatenate({start_row, rows_with_nl, end_row}, 0);
    }
};

struct VfImageEmbedding {
    mx::array values;
};

VfVision* vf_vision_load_shards(
    const char* const* shards, size_t count, const char* prefix, uint32_t output_width,
    char* error, size_t error_capacity) {
    try {
        vf::track_default_gpu_stream();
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
        vf::track_default_gpu_stream();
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

VfVision* vf_inkling2_vision_load(
    const char* const* shards, size_t count, uint32_t num_hidden_layers, uint32_t output_width,
    float layer_norm_eps, float rope_theta, bool projector_bias, char* error, size_t error_capacity) {
    try {
        vf::track_default_gpu_stream();
        if (!shards || count == 0) {
            throw std::invalid_argument("Inkling-2 vision loader received no checkpoint shards");
        }
        if (num_hidden_layers == 0 || num_hidden_layers > 64) {
            throw std::invalid_argument("Unsupported Inkling-2 vision layer count");
        }
        if (!(layer_norm_eps > 0.0f) || !std::isfinite(layer_norm_eps) ||
            !(rope_theta > 0.0f) || !std::isfinite(rope_theta)) {
            throw std::invalid_argument("Invalid Inkling-2 vision norm eps or RoPE theta");
        }
        Weights weights = load_prefixed_shards(shards, count, "model.visual.");
        const auto proj_out = weights.find("proj_out.weight");
        if (proj_out == weights.end() || proj_out->second.ndim() != 2) {
            throw std::runtime_error("Missing or incompatible Inkling-2 tensor proj_out.weight");
        }
        const int actual = proj_out->second.shape(0);
        if (actual <= 0 || (actual % 2) != 0) {
            throw std::runtime_error("Unsupported Inkling-2 vision output width " +
                                     std::to_string(actual));
        }
        if (output_width != 0 && static_cast<int>(output_width) != actual) {
            throw std::runtime_error("Inkling-2 vision output width mismatch");
        }
        return new Inkling2Vision(
            weights, static_cast<int>(num_hidden_layers), actual, layer_norm_eps, rope_theta,
            projector_bias);
    } catch (const std::exception& failure) {
        set_error(error, error_capacity, failure);
        return nullptr;
    }
}

VfVision* vf_deepseek41_vision_load(
    const char* const* shards, size_t count, uint32_t num_hidden_layers, uint32_t output_width,
    char* error, size_t error_capacity) {
    try {
        vf::track_default_gpu_stream();
        if (!shards || count == 0) {
            throw std::invalid_argument("DeepSeek-V4.1 vision loader received no checkpoint shards");
        }
        if (num_hidden_layers == 0 || num_hidden_layers > 64) {
            throw std::invalid_argument("Unsupported DeepSeek-V4.1 vision layer count");
        }
        Weights weights;
        for (size_t i = 0; i < count; ++i) {
            if (!shards[i] || shards[i][0] == '\0') {
                throw std::invalid_argument("DeepSeek-V4.1 vision loader received an empty shard path");
            }
            auto [tensors, metadata] = mx::load_safetensors(shards[i], mx::Device::cpu);
            for (auto& [name, value] : tensors) {
                if (name.starts_with("vision.") || name.starts_with("aligner.") ||
                    name == "image_start" || name == "image_newline" || name == "image_end") {
                    weights.emplace(std::move(name), std::move(value));
                }
            }
        }
        if (weights.empty()) {
            throw std::runtime_error("DeepSeek-V4.1 vision tensors are missing");
        }
        const auto w2 = weights.find("aligner.w2.weight");
        if (w2 == weights.end() || w2->second.ndim() != 2) {
            throw std::runtime_error("Missing or incompatible DeepSeek-V4.1 tensor aligner.w2.weight");
        }
        const int actual = w2->second.shape(0);
        if (actual <= 0 || (actual % 2) != 0) {
            throw std::runtime_error("Unsupported DeepSeek-V4.1 vision output width " +
                                     std::to_string(actual));
        }
        if (output_width != 0 && static_cast<int>(output_width) != actual) {
            throw std::runtime_error("DeepSeek-V4.1 vision output width mismatch");
        }
        return new DeepSeekV41Vision(weights, static_cast<int>(num_hidden_layers), actual);
    } catch (const std::exception& failure) {
        set_error(error, error_capacity, failure);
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

VfRgbImage* vf_vision_read_rgb_bytes_checkerboard(
    const uint8_t* data, size_t len, uint32_t max_pixels,
    VfRgbView* view, char* error, size_t error_capacity) {
    try {
        if (!view) {
            throw std::invalid_argument("Vision checkerboard reader received a null view");
        }
        auto image = std::make_unique<VfRgbImage>(read_image_bytes_checkerboard(data, len, max_pixels));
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
        vf::track_default_gpu_stream();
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

VfImageEmbedding* vf_inkling2_vision_encode(
    const VfVision* vision, const float* pixels, size_t pixel_count,
    uint32_t grid_rows, uint32_t grid_cols, char* error, size_t error_capacity) {
    try {
        vf::track_default_gpu_stream();
        if (!vision || !pixels) {
            throw std::invalid_argument("Inkling-2 vision encode received a null buffer pointer");
        }
        if (grid_rows == 0 || grid_cols == 0) {
            throw std::invalid_argument("Invalid Inkling-2 vision grid dimensions");
        }
        const size_t r = static_cast<size_t>(grid_rows);
        const size_t c = static_cast<size_t>(grid_cols);
        constexpr size_t cell_elems = 40ull * 40ull * static_cast<size_t>(channels);
        if (r > SIZE_MAX / c || r * c > static_cast<size_t>(INT32_MAX) ||
            r * c > SIZE_MAX / cell_elems || pixel_count != r * c * cell_elems) {
            throw std::invalid_argument("Inkling-2 vision encode buffer length mismatch");
        }
        const int count = static_cast<int>(r * c);
        mx::array input(pixels, {count, 40, 40, channels}, mx::float32);
        auto values = vision->encode_inkling2(input, static_cast<int>(grid_rows), static_cast<int>(grid_cols));
        mx::eval(values);
        return new VfImageEmbedding{std::move(values)};
    } catch (const std::exception& failure) {
        set_error(error, error_capacity, failure);
        return nullptr;
    }
}

VfImageEmbedding* vf_deepseek41_vision_encode(
    const VfVision* vision, const float* pixels, size_t pixel_count,
    uint32_t grid_h, uint32_t grid_w, char* error, size_t error_capacity) {
    try {
        vf::track_default_gpu_stream();
        if (!vision || !pixels) {
            throw std::invalid_argument("DeepSeek-V4.1 vision encode received a null buffer pointer");
        }
        if (grid_h == 0 || grid_w == 0) {
            throw std::invalid_argument("Invalid DeepSeek-V4.1 vision grid dimensions");
        }
        const size_t h = static_cast<size_t>(grid_h);
        const size_t w = static_cast<size_t>(grid_w);
        constexpr size_t patch_elems = 3ull * 14ull * 14ull;
        if (h > SIZE_MAX / w || h * w > static_cast<size_t>(INT32_MAX) ||
            h * w > SIZE_MAX / patch_elems || pixel_count != h * w * patch_elems) {
            throw std::invalid_argument("DeepSeek-V4.1 vision encode buffer length mismatch");
        }
        const int count = static_cast<int>(h * w);
        mx::array input(pixels, {count, static_cast<int>(patch_elems)}, mx::float32);
        auto values = vision->encode_deepseek41(input, static_cast<int>(grid_h), static_cast<int>(grid_w));
        mx::eval(values);
        return new VfImageEmbedding{std::move(values)};
    } catch (const std::exception& failure) {
        set_error(error, error_capacity, failure);
        return nullptr;
    }
}

size_t vf_vision_embedding_rows(const VfImageEmbedding* embedding) {
    if (!embedding || embedding->values.ndim() < 1) {
        return 0;
    }
    return static_cast<size_t>(embedding->values.shape(0));
}

void vf_vision_embedding_free(VfImageEmbedding* embedding) {
    delete embedding;
}

bool vf_vision_embedding_copy(
    const VfImageEmbedding* embedding, float* output, size_t count,
    char* error, size_t error_capacity) {
    try {
        vf::track_default_gpu_stream();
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
