#pragma once

// The 5-bit and 6-bit byte-mask unpacking and prescaled dot-product order in
// narrow_row_qmv are adapted from Apple MLX 0.32.5 quantized.h (MIT).

#include "stream_sync.hpp"
#include "deepseek41_quant.hpp"
#include "dsv41_packed_head.hpp"
#include "device_verdicts.hpp"
#include "glm_mmap_embed.hpp"
#include "metal_kernel.hpp"
#include "nax_verify_qmv.hpp"
#include "oqh_fwht.hpp"
#include "precision.hpp"
#include "row_contiguous.hpp"
#include "row_exact_qmv.hpp"
#include "trellis_linear.hpp"

#include <mlx/mlx.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>
#include <cstdlib>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace vf {
namespace mx = mlx::core;
using Array = mx::array;

// Packed weight encodings. The codes match `quant_config::Mode` in Rust.
enum class QuantMode : int { affine = 0, mxfp4 = 1, nvfp4 = 2, mxfp8 = 3 };

inline const char* mode_name(QuantMode mode) {
    switch (mode) {
    case QuantMode::mxfp4: return "mxfp4";
    case QuantMode::nvfp4: return "nvfp4";
    case QuantMode::mxfp8: return "mxfp8";
    case QuantMode::affine: break;
    }
    return "affine";
}

inline QuantMode quant_mode(int code) {
    if (code < 0 || code > 3) {
        throw std::runtime_error("invalid quantization mode " + std::to_string(code));
    }
    return static_cast<QuantMode>(code);
}

struct Quant {
    int group_size;
    int bits;
};

inline thread_local uint64_t dense_stock_m4_projection_calls = 0;

struct Weights;
inline thread_local const Weights* decode_hot_weights = nullptr;
inline thread_local uint64_t fast_hot_weight_calls = 0;

struct AffineProjection {
    const Array& weight;
    const Array& scales;
    const Array& biases;
    Quant params;
};

namespace narrow_row_qmv {

inline thread_local uint64_t calls = 0;

// Set VESPERFORGE_NARROW_ROW_QMV=0 to select the stock gathered projection.
inline bool enabled() {
    const auto* value = std::getenv("VESPERFORGE_NARROW_ROW_QMV");
    return !value || std::string_view(value) != "0";
}

inline Array stock(const Array& x, const Array& weight, const Array& scales,
                   const std::optional<Array>& biases, Quant params,
                   QuantMode mode = QuantMode::affine,
                   const std::optional<Array>& global_scale = std::nullopt,
                   mx::StreamOrDevice stream = {}) {
    std::optional<Array> bias_rows;
    if (biases) {
        bias_rows = mx::expand_dims(*biases, 0, stream);
    }
    auto rows = mx::gather_qmm(mx::expand_dims(x, -2, stream),
                               mx::expand_dims(weight, 0, stream),
                               mx::expand_dims(scales, 0, stream), bias_rows,
                               std::nullopt, mx::zeros({x.shape(0)}, mx::uint32, stream),
                               true, params.group_size, params.bits, mode_name(mode),
                               global_scale, false, stream);
    return mx::squeeze(rows, -2, stream);
}

inline Array project(const Array& x, const Array& packed, const Array& scales, const Array& biases,
                     int bits, mx::StreamOrDevice stream = {}, int group = 64) {
    static const auto kernel = vf::metal_kernel(
        "vf_narrow_row_qmv", {"x", "packed", "scales", "biases", "rows"}, {"y"},
        R"metal(
        const uint lane = thread_index_in_simdgroup;
        const uint row = threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup;
        if (row >= uint(rows)) return;
        // Match the narrow gather QMV: one packed block per lane per K step.
        constexpr int values = (Bits == 4 || Bits == 5) ? 8 : 4;
        float accum[N] = {};
        for (uint k = lane * values; k < K; k += 32 * values) {
            const auto input = x + size_t(row) * size_t(K) + k;
            float a[values];
            float sum = 0;
            if constexpr (Bits == 4) {
                for (int i = 0; i < values; i += 4) {
                    sum += float(input[i]) + float(input[i + 1]) + float(input[i + 2]) + float(input[i + 3]);
                    a[i] = float(input[i]);
                    a[i + 1] = float(input[i + 1]) / 16.0f;
                    a[i + 2] = float(input[i + 2]) / 256.0f;
                    a[i + 3] = float(input[i + 3]) / 4096.0f;
                }
            } else if constexpr (Bits == 5) {
                sum += float(input[0]) + float(input[1]) + float(input[2]) + float(input[3]) +
                       float(input[4]) + float(input[5]) + float(input[6]) + float(input[7]);
                a[0] = float(input[0]);
                a[1] = float(input[1]) / 32.0f;
                a[2] = float(input[2]) / 4.0f;
                a[3] = float(input[3]) / 128.0f;
                a[4] = float(input[4]) / 16.0f;
                a[5] = float(input[5]) / 2.0f;
                a[6] = float(input[6]) / 64.0f;
                a[7] = float(input[7]) / 8.0f;
            } else if constexpr (Bits == 6) {
                sum += float(input[0]) + float(input[1]) + float(input[2]) + float(input[3]);
                a[0] = float(input[0]);
                a[1] = float(input[1]) / 64.0f;
                a[2] = float(input[2]) / 16.0f;
                a[3] = float(input[3]) / 4.0f;
            } else {
                for (int i = 0; i < values; ++i) {
                    a[i] = float(input[i]);
                    sum += a[i];
                }
            }
            for (int n = 0; n < N; ++n) {
                const size_t elem = size_t(n) * size_t(K) + k;
                const size_t group = elem / GS;
                float dot = 0;
                if constexpr (Bits == 4) {
                    const auto quad = reinterpret_cast<const device ushort*>(packed + elem / values);
                    for (int i = 0; i < values; i += 4) {
                        const ushort q = quad[i / 4];
                        dot += a[i] * (q & 0x000f) + a[i + 1] * (q & 0x00f0) +
                               a[i + 2] * (q & 0x0f00) + a[i + 3] * (q & 0xf000);
                    }
                } else if constexpr (Bits == 5) {
                    const auto bytes = reinterpret_cast<const device uchar*>(packed) + (elem / 8) * 5;
                    dot += (bytes[0] & 0x1f) * a[0];
                    dot += (bytes[0] & 0xe0) * a[1];
                    dot += (bytes[1] & 0x03) * (a[1] * 256.0f);
                    dot += (bytes[1] & 0x7c) * a[2];
                    dot += (bytes[1] & 0x80) * a[3];
                    dot += (bytes[2] & 0x0f) * (a[3] * 256.0f);
                    dot += (bytes[2] & 0xf0) * a[4];
                    dot += (bytes[3] & 0x01) * (a[4] * 256.0f);
                    dot += (bytes[3] & 0x3e) * a[5];
                    dot += (bytes[3] & 0xc0) * a[6];
                    dot += (bytes[4] & 0x07) * (a[6] * 256.0f);
                    dot += (bytes[4] & 0xf8) * a[7];
                } else if constexpr (Bits == 6) {
                    const auto bytes = reinterpret_cast<const device uchar*>(packed) + (elem / 4) * 3;
                    dot += (bytes[0] & 0x3f) * a[0];
                    dot += (bytes[0] & 0xc0) * a[1];
                    dot += (bytes[1] & 0x0f) * (a[1] * 256.0f);
                    dot += (bytes[1] & 0xf0) * a[2];
                    dot += (bytes[2] & 0x03) * (a[2] * 256.0f);
                    dot += (bytes[2] & 0xfc) * a[3];
                } else {
                    const auto bytes = reinterpret_cast<const device uchar*>(packed + elem / values);
                    for (int i = 0; i < values; ++i) {
                        dot += a[i] * bytes[i];
                    }
                }
                const float part = dot * float(scales[group]) + sum * float(biases[group]);
                accum[n] += part;
            }
        }
        for (int n = 0; n < N; ++n) {
            const float result = simd_sum(accum[n]);
            if (lane == 0) y[size_t(row) * size_t(N) + n] = T(result);
        }
        )metal",
        "", true);
    const int rows = x.shape(0);
    const int output = packed.shape(0);
    return kernel({x, packed, scales, biases, Array(rows)}, {{rows, output}}, {x.dtype()},
                  {128, (rows + 3) / 4, 1}, {128, 1, 1},
                  {{"T", x.dtype()}, {"Bits", bits}, {"GS", group}, {"K", x.shape(1)}, {"N", output}},
                  std::nullopt, false, stream)[0];
}

inline bool probe(int k, int n, int bits, mx::Dtype dtype, mx::Stream stream, int group = 64) {
    constexpr int rows = 67;
    const auto sequence = mx::arange(rows * k, mx::float32, stream);
    const auto signal = mx::sin(mx::multiply(sequence, Array(0.071f), stream), stream);
    const auto x = mx::reshape(mx::astype(signal, dtype, stream), {rows, k}, stream);
    const int packed_cols = static_cast<int>(int64_t(k) * bits / 32);
    auto packed = mx::arange(static_cast<int>(int64_t(n) * packed_cols), mx::uint32, stream);
    packed = mx::add(mx::multiply(packed, Array(1664525u), stream), Array(1013904223u), stream);
    packed = mx::reshape(packed, {n, packed_cols}, stream);
    auto groups = mx::arange(n * k / group, mx::float32, stream);
    auto scale = mx::multiply(mx::add(mx::remainder(groups, Array(29.0f), stream),
                                     Array(1.0f), stream), Array(0.002f), stream);
    const auto scales = mx::reshape(mx::astype(scale, dtype, stream), {n, k / group}, stream);
    const auto biases = mx::reshape(mx::astype(mx::multiply(scale, Array(-7.25f), stream),
                                              dtype, stream), {n, k / group}, stream);
    const auto ref = stock(x, packed, scales, biases, {group, bits}, QuantMode::affine, std::nullopt,
                           stream);
    const auto fast = project(x, packed, scales, biases, bits, stream, group);
    return mx::array_equal(mx::view(ref, mx::uint16, stream), mx::view(fast, mx::uint16, stream),
                           false, stream).item<bool>();
}

inline bool qualified(int k, int n, int bits, mx::Dtype dtype, int group = 64) {
    static DeviceVerdicts<std::tuple<int, int, int, int, int>, bool> verdicts;
    return verdicts.get({k, n, bits, group, static_cast<int>(dtype.val())}, [&] {
        try {
            return probe(k, n, bits, dtype, vf::new_stream(mx::default_device()), group);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "vesperforge: narrow row QMV probe failed: %s\n", error.what());
        }
        return false;
    });
}

} // namespace narrow_row_qmv

// Native GGML IQ4_NL (type 20) 16-entry non-linear LUT row decoder into BF16 for embedding tables.
// Keeps the 18-byte 32-weight block verbatim (zero re-quantization, zero memory bloat).
namespace iq4_nl {

inline constexpr int block_elements = 32;
inline constexpr int block_bytes = 18;
inline constexpr int8_t kvalues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

inline void dequantize_row_cpu(const uint8_t* raw, int cols, mx::bfloat16_t* dst) {
    const int blocks = cols / block_elements;
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* block = raw + size_t(b) * block_bytes;
        mx::float16_t half_d;
        std::memcpy(&half_d, block, sizeof(half_d));
        const float d = static_cast<float>(half_d);
        mx::bfloat16_t* out = dst + size_t(b) * block_elements;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = block[2 + j];
            out[j] = mx::bfloat16_t(d * float(kvalues[byte & 15u]));
            out[j + 16] = mx::bfloat16_t(d * float(kvalues[byte >> 4]));
        }
    }
}

inline std::atomic<uint64_t>& dequantize_vec4_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t dequantize_vec4_dispatch_count() {
    return dequantize_vec4_dispatch_counter().load(std::memory_order_relaxed);
}

// Set VESPERFORGE_IQ4_NL_VEC4=0 to select the stock scalar IQ4_NL Metal kernel.
inline bool dequantize_vec4_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const auto* value = std::getenv("VESPERFORGE_IQ4_NL_VEC4");
    return !value || std::string_view(value) != "0";
}

inline Array dequantize_rows(const Array& raw_rows) {
    if (raw_rows.ndim() < 1 || raw_rows.dtype() != mx::uint8) {
        throw std::runtime_error("invalid IQ4_NL raw row array");
    }
    const int row_bytes = raw_rows.shape(-1);
    if (row_bytes <= 0 || row_bytes % block_bytes != 0) {
        throw std::runtime_error("invalid IQ4_NL row byte width");
    }
    const int blocks_per_row = row_bytes / block_bytes;
    if (blocks_per_row > std::numeric_limits<int>::max() / block_elements) {
        throw std::runtime_error("IQ4_NL row exceeds 32-bit element limit");
    }
    const int cols = blocks_per_row * block_elements;
    auto out_shape = raw_rows.shape();
    out_shape.back() = cols;
    const size_t total_rows = raw_rows.size() / static_cast<size_t>(row_bytes);
    if (total_rows == 0) {
        return mx::zeros(out_shape, mx::bfloat16);
    }
    if (total_rows > static_cast<size_t>(std::numeric_limits<int>::max() / cols)) {
        throw std::runtime_error("IQ4_NL lookup batch exceeds 32-bit element limit");
    }
    const size_t total_elements = total_rows * static_cast<size_t>(cols);
    const bool input_contiguous = is_known_row_contiguous(raw_rows);
    auto contiguous = mx::contiguous(mx::reshape(raw_rows, {static_cast<int>(total_rows), row_bytes}));
    if (mx::default_device() == mx::Device::cpu) {
        mx::eval(contiguous);
        Array out(mx::allocator::malloc(total_elements * sizeof(mx::bfloat16_t)),
                  {static_cast<int>(total_rows), cols}, mx::bfloat16);
        const auto* src = contiguous.data<uint8_t>();
        auto* dst = out.data<mx::bfloat16_t>();
        for (size_t r = 0; r < total_rows; ++r) {
            dequantize_row_cpu(src + r * static_cast<size_t>(row_bytes), cols,
                               dst + r * static_cast<size_t>(cols));
        }
        return mx::reshape(std::move(out), out_shape);
    }
    const size_t total_blocks = total_rows * static_cast<size_t>(blocks_per_row);
    const size_t total_threads = total_blocks * 4u;
    const size_t grid_x = ((total_threads + 255u) / 256u) * 256u;
    if (dequantize_vec4_enabled() && input_contiguous && raw_rows.size() >= 8 &&
        total_blocks <= static_cast<size_t>(std::numeric_limits<uint32_t>::max()) &&
        grid_x <= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        static const auto vec4_kernel = vf::metal_kernel(
            "vf_iq4_nl_dequant_vec4", {"raw", "params"}, {"out"}, R"metal(
            const size_t gid = size_t(thread_position_in_grid.x);
            const size_t total_blocks = size_t(params[0]);
            const size_t block_idx = gid >> 2;
            if (block_idx >= total_blocks) return;
            const uint q = uint(gid & 3u);
            const device uchar* block = raw + block_idx * size_t(18);
            const float d = float(as_type<half>(ushort(uint(block[0]) | (uint(block[1]) << 8))));
            constexpr int8_t lut[16] = {
                -127, -104, -83, -65, -49, -35, -22, -10,
                   1,   13,  25,  38,  53,  69,  89, 113
            };
            const uint j0 = q * 4u;
            packed_bfloat4 lo_v;
            packed_bfloat4 hi_v;
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                const uchar byte = block[2u + j0 + k];
                lo_v[k] = bfloat(d * float(lut[byte & 15u]));
                hi_v[k] = bfloat(d * float(lut[byte >> 4]));
            }
            const size_t obase = block_idx * size_t(32) + size_t(j0);
            *(device packed_bfloat4*)(out + obase) = lo_v;
            *(device packed_bfloat4*)(out + obase + size_t(16)) = hi_v;
            )metal", "", true, false);
        const uint32_t params[8] = {static_cast<uint32_t>(total_blocks), 0, 0, 0, 0, 0, 0, 0};
        dequantize_vec4_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
        auto flat = vec4_kernel(
            {contiguous, Array(params, {8}, mx::uint32)},
            {{static_cast<int>(total_rows), cols}}, {mx::bfloat16},
            {static_cast<int>(grid_x), 1, 1}, {256, 1, 1},
            {}, std::nullopt, false, {})[0];
        return mx::reshape(std::move(flat), out_shape);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_iq4_nl_dequant", {"raw", "elements"}, {"out"}, R"metal(
        const uint i = thread_position_in_grid.x;
        if (i >= uint(elements)) return;
        const uint block_idx = i >> 5;
        const uint within = i & 31u;
        const auto block = raw + size_t(block_idx) * 18;
        const float d = float(as_type<half>(ushort(uint(block[0]) | (uint(block[1]) << 8))));
        const uchar byte = block[2 + (within & 15u)];
        const uint idx = (within < 16u) ? (byte & 15u) : (byte >> 4);
        constexpr int8_t lut[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10,
               1,   13,  25,  38,  53,  69,  89, 113
        };
        out[i] = bfloat(d * float(lut[idx]));
        )metal");
    const int elements = static_cast<int>(total_elements);
    auto flat = kernel({contiguous, Array(elements)}, {{static_cast<int>(total_rows), cols}},
                       {mx::bfloat16}, {elements, 1, 1}, {256, 1, 1}, {}, std::nullopt, false, {})[0];
    return mx::reshape(std::move(flat), out_shape);
}

} // namespace iq4_nl

inline uint64_t next_weights_generation() {
    static std::atomic<uint64_t> counter{1};
    return counter.fetch_add(1, std::memory_order_relaxed);
}

struct TrellisExpertBank {
    int num_experts;
    int hidden;
    int inter;
    int rot_gu;
    int rot_dn;
    bool shared_gu_isign;
    TrellisLinearEntry gu;
    TrellisLinearEntry dn;
};

struct Weights {
    uint64_t generation = next_weights_generation();
    std::unordered_map<std::string, Array> tensors;
    std::unordered_map<std::string, Quant> overrides;
    Quant defaults{64, 4};
    // Microscaling float modes store U8 scales and no biases. Absent entries are affine.
    std::unordered_map<std::string, QuantMode> modes;
    // Embedding lookup tables stored verbatim as raw GGML IQ4_NL bytes (`mx::uint8`).
    std::unordered_set<std::string> iq4_nl;
    // Prefixes whose .comfy_quant metadata and .weight_scale were validated by
    // prepare_convrot_weights, keyed to the validated .comfy_quant array id.
    std::unordered_map<std::string, uintptr_t> validated_convrot_prefixes;
    // Embedding prefixes validated as plain non-rotated int8_tensorwise by
    // prepare_convrot_weights, keyed to the validated .comfy_quant array id.
    std::unordered_map<std::string, uintptr_t> validated_int8_tensorwise_embeds;
    // Prefixes whose FP8 .comfy_quant metadata was validated by prepare_fp8_weights,
    // keyed to the validated .comfy_quant array id.
    std::unordered_map<std::string, uintptr_t> validated_fp8_prefixes;
    // Cached FP8 StorageKind per prefix, keyed to the normalized scale array id so
    // prepare_fp8_weights keeps classify_layer idempotent while failing closed on tamper.
    std::unordered_map<std::string, std::pair<uintptr_t, int>> validated_fp8_scales;
    // Prefixes whose FP4 .comfy_quant metadata was validated by prepare_fp4_weights,
    // keyed to the validated .comfy_quant array id.
    std::unordered_map<std::string, uintptr_t> validated_fp4_prefixes;
    // Cached FP4 scale validation per prefix, keyed to the validated weight_scale
    // array id so hot paths avoid synchronous mx::eval while failing closed on tamper.
    std::unordered_map<std::string, uintptr_t> validated_fp4_scales;
    // Prefixes whose NVFP4 cuBLAS-blocked weight_scale has already been unswizzled to
    // logical [N, K/16], keyed to the logical scale array id so prepare_fp4_weights stays idempotent.
    std::unordered_map<std::string, uintptr_t> unswizzled_nvfp4_scales;
    // Cached NVFP4 weight_scale_2 scalar validation per prefix, keyed to array id.
    std::unordered_map<std::string, std::pair<uintptr_t, float>> validated_nvfp4_scale2;
    // Cached NVFP4 AWQ pre_quant_scale validation per prefix, keyed to array id.
    std::unordered_map<std::string, uintptr_t> validated_nvfp4_pre_quant_scales;
    // Prefixes whose NVFP4 packed weights have already been nibble-swapped from ComfyUI
    // hi_first order to MLX lo_first order, keyed to the swapped weight array id.
    std::unordered_map<std::string, uintptr_t> swapped_nvfp4_weights;
    // Keep the once flag with the weight set when loading moves it into the model.
    std::unique_ptr<std::once_flag> nax_verify_once = std::make_unique<std::once_flag>();
    mutable std::unordered_set<std::uintptr_t> nax_finite_affine_scales;
    mutable bool nax_verify_ready = false;
    // Rotated routed expert banks of an `omlx_oqh` checkpoint. Other models keep it empty.
    std::unique_ptr<oqh::Topology> oqh;
    QuantMode default_mode = QuantMode::affine;
    bool pair_exact_four = false;
    bool has_fast_hot_weights = false;
    uint64_t resident_ple_epoch = 0;
    glm_mmap_embed::Source streamed_embed;
    glm_mmap_embed::Source streamed_embed_standby;

    bool has_streamed_embedding(std::string_view prefix) const {
        return streamed_embed && streamed_embed.prefix == prefix;
    }

    int embedding_vocab(const std::string& prefix) const {
        if (has_streamed_embedding(prefix)) {
            return streamed_embed.vocab_size;
        }
        return get(prefix + ".weight").shape(0);
    }

    std::optional<dsv41::packed_head::PackedHead> packed_head;
    std::string packed_head_key;

    // Generic text heads use the stock MLX GEMV arithmetic for exact lanes.
    bool text_packed_head = false;

    const dsv41::packed_head::PackedHead* packed_projection(const std::string& key) const {
        return packed_head && packed_head_key == key ? &*packed_head : nullptr;
    }

    int projection_rows(const std::string& key) const {
        if (const auto* head = packed_projection(key)) return head->n;
        return get(key + ".weight").shape(0);
    }

    void prepare_text_packed_head(const std::string& key) {
        // VESPERFORGE_PACKED_HEAD=0 keeps the stock text vocabulary projection.
        const auto* setting = std::getenv("VESPERFORGE_PACKED_HEAD");
        if (setting && std::string_view(setting) == "0") return;
        prepare_packed_head(key, true);
    }

    void prepare_packed_head(const std::string& key, bool text_head = false) {
        if (packed_head || !dsv41::packed_head::enabled() ||
            mx::default_device() != mx::Device::gpu || has(key + ".scales") ||
            has_trellis_projection(key) || has_fast(key) || is_iq4_nl(key)) {
            return;
        }
        const auto weight = tensors.find(key + ".weight");
        if (weight == tensors.end() || weight->second.dtype() != mx::bfloat16) return;
        const auto& head = weight->second;
        mx::eval(head);
        const auto storage = head.buffer().raw_ptr();
        // Erasing the head must release its buffer, including when a view aliases it.
        for (const auto& [name, other] : tensors) {
            if (name != weight->first && (other.id() == head.id() ||
                (storage && other.data_shared_ptr() && other.buffer().raw_ptr() == storage))) {
                return;
            }
        }
        if (auto packed = dsv41::packed_head::pack(head)) {
            install_packed_head(key, std::move(*packed), text_head);
            tensors.erase(weight);
        }
    }

    bool prepare_text_packed_head_from_fd(const std::string& key, int fd, uint64_t byte_offset,
                                         int n, int k, const std::string& label) {
        return dsv41::packed_head::vocabulary_packing_enabled() &&
            prepare_packed_head_from_fd(key, fd, byte_offset, n, k, label, true);
    }

    bool prepare_packed_head_from_fd(const std::string& key, int fd, uint64_t byte_offset,
                                    int n, int k, const std::string& label, bool text_head = false) {
        if (packed_head || mx::default_device() != mx::Device::gpu || has(key + ".weight") ||
            has(key + ".scales") || has_trellis_projection(key) || has(key + ".fast.weight") || is_iq4_nl(key)) {
            return false;
        }
        if (auto packed = dsv41::packed_head::pack_from_fd(fd, byte_offset, n, k, label)) {
            install_packed_head(key, std::move(*packed), text_head);
            return true;
        }
        return false;
    }

    const Array& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            throw std::runtime_error("missing text tensor " + name);
        }
        return it->second;
    }

    bool has(const std::string& name) const {
        return tensors.contains(name);
    }

    // The loader resolves every packed tensor to its own entry (longest prefix and
    // expert bank aliases included), so the lookup stays exact.
    Quant quant(const std::string& prefix) const {
        auto it = overrides.find(prefix);
        return it == overrides.end() ? defaults : it->second;
    }

    QuantMode mode(const std::string& prefix) const {
        auto it = modes.find(prefix);
        return it == modes.end() ? default_mode : it->second;
    }

    bool affine(const std::string& prefix) const {
        return mode(prefix) == QuantMode::affine;
    }

    bool is_iq4_nl(const std::string& prefix) const {
        return iq4_nl.contains(prefix);
    }

    std::optional<Array> biases(const std::string& prefix) const {
        if (affine(prefix)) {
            return get(prefix + ".biases");
        }
        return std::nullopt;
    }

    std::optional<Array> global_scale(const std::string& prefix) const {
        auto it = tensors.find(prefix + ".global_scale");
        if (it == tensors.end()) {
            return std::nullopt;
        }
        return it->second;
    }

    // The rotations of the routed expert bank `bank` (`<mlp>.switch_mlp`), or null when it
    // runs unrotated.
    const oqh::Bank* rotation(const std::string& bank) const {
        return oqh ? oqh->find(bank) : nullptr;
    }

    void register_trellis_codes(std::span<const char* const> prefixes, std::span<const uint32_t> widths) {
        if (prefixes.size() != widths.size()) {
            throw std::runtime_error("mismatched trellis code table");
        }
        for (size_t i = 0; i < prefixes.size(); ++i) {
            const auto code = static_cast<TrellisCode>(widths[i]);
            switch (code) {
                case TrellisCode::T2:
                case TrellisCode::T2p5:
                case TrellisCode::T3:
                case TrellisCode::T3p5:
                case TrellisCode::T4:
                case TrellisCode::T5:
                case TrellisCode::T6:
                    break;
                default:
                    throw std::runtime_error("unknown trellis code");
            }
            if (!trellis_codes_.emplace(prefixes[i], code).second) {
                throw std::runtime_error(std::string("duplicate trellis projection ") + prefixes[i]);
            }
        }
    }

    void finalize_trellis() {
        constexpr std::string_view gate_up = ".gate_up_proj";
        constexpr std::string_view down = ".down_proj";
        for (const auto& [prefix, code] : trellis_codes_) {
            const auto rank = get(prefix + ".tq_words").ndim();
            if (rank == 2) {
                trellis_linears_.emplace(prefix, validate_trellis(prefix, code, false));
                continue;
            }
            if (rank != 3 || (!prefix.ends_with(gate_up) && !prefix.ends_with(down))) {
                throw std::runtime_error("invalid trellis projection " + prefix);
            }
            if (prefix.ends_with(down)) {
                const auto bank = prefix.substr(0, prefix.size() - down.size());
                if (!trellis_codes_.contains(bank + std::string(gate_up)) ||
                    get(bank + std::string(gate_up) + ".tq_words").ndim() != 3) {
                    throw std::runtime_error("missing trellis gate and up for " + bank);
                }
                continue;
            }
            const auto bank = prefix.substr(0, prefix.size() - gate_up.size());
            const auto down_prefix = bank + std::string(down);
            const auto found = trellis_codes_.find(down_prefix);
            if (found == trellis_codes_.end()) {
                throw std::runtime_error("missing trellis down projection for " + bank);
            }
            auto gu = validate_trellis(prefix, code, true);
            auto dn = validate_trellis(down_prefix, found->second, true);
            const int experts = gu.words.shape(0);
            if (experts != dn.words.shape(0) || gu.n % 2 != 0 || gu.n / 2 != dn.k ||
                gu.k != dn.n || dn.isign.ndim() != 3) {
                throw std::runtime_error("invalid trellis expert geometry for " + bank);
            }
            if (trellis_banks_.contains(bank)) {
                continue;
            }
            make_trellis_words_writable(prefix, gu);
            make_trellis_words_writable(down_prefix, dn);
            const auto it = trellis_banks_.emplace(bank, TrellisExpertBank{
                experts, gu.k, dn.k, gu.rot_in, dn.rot_in, gu.isign.ndim() == 2,
                std::move(gu), std::move(dn)}).first;
            group_trellis_words(it->second.gu);
            group_trellis_words(it->second.dn);
        }
        trellis_codes_.clear();
    }

    const TrellisLinearEntry* trellis_linear(const std::string& prefix) const {
        const auto it = trellis_linears_.find(prefix);
        return it == trellis_linears_.end() ? nullptr : &it->second;
    }

    const TrellisExpertBank* trellis_experts(const std::string& prefix) const {
        const auto it = trellis_banks_.find(prefix);
        return it == trellis_banks_.end() ? nullptr : &it->second;
    }

    bool has_trellis_projection(const std::string& prefix) const {
        return trellis_linears_.contains(prefix);
    }

    bool has_trellis_experts(const std::string& prefix) const {
        return trellis_banks_.contains(prefix);
    }

    size_t trellis_expert_bank_count() const {
        return trellis_banks_.size();
    }

    bool has_trellis_weights() const {
        return !trellis_linears_.empty() || !trellis_banks_.empty();
    }

    bool has_fast(const std::string& prefix) const {
        return decode_hot_weights == this && has(prefix + ".fast.weight");
    }

    bool has_fast_mlp(const std::string& prefix) const {
        return decode_hot_weights == this &&
            (has_fast(prefix + ".gate_proj") || has_fast(prefix + ".up_proj") ||
             has_fast(prefix + ".down_proj"));
    }

    AffineProjection fast_projection(const std::string& prefix) const {
        const auto fast = prefix + ".fast";
        const auto& weight = get(fast + ".weight");
        const auto& scales = get(fast + ".scales");
        const auto& biases = get(fast + ".biases");
        const auto& original = get(prefix + ".scales");
        constexpr int group_size = 64;
        if (weight.ndim() != 2 || weight.dtype() != mx::uint32 || scales.ndim() != 2 ||
            scales.shape() != biases.shape() || scales.dtype() != biases.dtype() ||
            scales.dtype() != original.dtype() || original.ndim() != 2 ||
            weight.shape(0) != scales.shape(0) || scales.shape(0) != original.shape(0) ||
            scales.shape(1) <= 0 ||
            int64_t(scales.shape(1)) * group_size !=
                int64_t(original.shape(1)) * quant(prefix).group_size) {
            throw std::runtime_error("invalid affine companion for " + prefix);
        }
        const auto packed_bits = int64_t(weight.shape(-1)) * 32;
        const auto columns = int64_t(scales.shape(-1)) * group_size;
        const auto bits = static_cast<int>(packed_bits / columns);
        if (packed_bits % columns != 0 || (bits != 4 && bits != 5 && bits != 6)) {
            throw std::runtime_error("invalid packed companion bit width for " + prefix);
        }
        ++fast_hot_weight_calls;
        return {weight, scales, biases, {group_size, bits}};
    }

    // Validate and prewarm eligible affine weights once before readers use the scale set.
    // Return whether any of them qualifies.
    bool ensure_nax_verify_qmv_ready() const {
        if (!nax_verify_qmv::available()) {
            return false;
        }
        std::call_once(*nax_verify_once, [this] {
            const auto formats = prevalidate_nax_verify_qmv();
            for (const auto& [bits, group_size] : formats) {
                nax_verify_qmv::prewarm(bits, group_size);
            }
            nax_verify_ready = !formats.empty();
        });
        return nax_verify_ready;
    }

    static void group_trellis_words(TrellisLinearEntry& entry) {
        // Interleave packet planes in groups of four columns within each block.
        constexpr int block_cols = 32;
        constexpr int group_cols = 4;
        constexpr int packet_words = 4;
        const int word_count = static_cast<int>(entry.code);
        const int planes = word_count / packet_words;
        std::array<uint32_t, block_cols * static_cast<int>(TrellisCode::T6)> scratch;
        const int cols = entry.k / 16;
        assert(cols % group_cols == 0);
        const size_t row_words = size_t(cols) * word_count;
        auto* words = entry.words.data<uint32_t>();
        for (size_t row = 0; row < entry.words.size(); row += row_words) {
            for (int col = 0; col < cols; col += block_cols) {
                const int width = std::min(block_cols, cols - col);
                auto* block = words + row + size_t(col) * word_count;
                for (int group = 0; group < width / group_cols; ++group) {
                    for (int plane = 0; plane < planes; ++plane) {
                        const auto* src = block + (plane * width + group * group_cols) * packet_words;
                        auto* dst = scratch.data() + (group * planes + plane) * group_cols * packet_words;
                        std::memcpy(dst, src, group_cols * packet_words * sizeof(uint32_t));
                    }
                }
                std::memcpy(block, scratch.data(), size_t(width) * word_count * sizeof(uint32_t));
            }
        }
        entry.grouped_words = true;
    }

    static TrellisLinearEntry make_trellis_entry(
        std::string_view key,
        Array tq_words,
        const Array& tq_rscale,
        const Array& tq_isign,
        const Array& tq_osign,
        int expected_rank,
        int expected_experts,
        int expected_out,
        int expected_in,
        int rot_block_in,
        TrellisCode expected_code = TrellisCode::T3,
        bool group_words = true,
        bool donate_words = false) {
        const auto invalid = [&](std::string_view reason) {
            return std::runtime_error(
                "invalid trellis tensor layout for " + std::string(key) + ": " + std::string(reason));
        };
        if (expected_rank != 2 && expected_rank != 3) {
            throw invalid("expected rank must be 2 or 3");
        }
        const bool bank = expected_rank == 3;
        const int experts = bank ? expected_experts : 1;
        if (experts <= 0 || expected_out <= 0 || expected_out % 128 != 0 ||
            expected_in <= 0 || expected_in % 16 != 0 ||
            rot_block_in < 128 || rot_block_in > 8192 ||
            (rot_block_in & (rot_block_in - 1)) != 0 ||
            expected_in % rot_block_in != 0) {
            throw invalid("invalid geometry or rotation block");
        }
        if (tq_words.dtype() != mx::uint32 ||
            (tq_rscale.dtype() != mx::float32 && tq_rscale.dtype() != mx::bfloat16) ||
            tq_isign.dtype() != mx::uint32 || tq_osign.dtype() != mx::uint32) {
            throw invalid("unexpected tensor dtype");
        }
        const int words_per_tile = static_cast<int>(expected_code);
        const int64_t expected_cols_words = (int64_t(expected_in) * words_per_tile) / 256;
        const int64_t expected_words_per_mat = int64_t(expected_out) * expected_cols_words;
        const int64_t expected_total_words = int64_t(experts) * expected_words_per_mat;
        if (static_cast<int64_t>(tq_words.size()) != expected_total_words) {
            throw invalid("tq_words element count mismatch");
        }
        if (bank) {
            const bool ok_shape =
                tq_words.shape() == mx::Shape{experts, expected_out, static_cast<int>(expected_cols_words)} ||
                tq_words.shape() == mx::Shape{experts, expected_out / 16, expected_in / 16, words_per_tile} ||
                tq_words.shape() == mx::Shape{experts, static_cast<int>(expected_words_per_mat)};
            if (!ok_shape) {
                throw invalid("tq_words 3D shape mismatch");
            }
        } else {
            const bool ok_shape =
                tq_words.shape() == mx::Shape{expected_out, static_cast<int>(expected_cols_words)} ||
                tq_words.shape() == mx::Shape{expected_out / 16, expected_in / 16, words_per_tile} ||
                tq_words.shape() == mx::Shape{static_cast<int>(expected_words_per_mat)};
            if (!ok_shape) {
                throw invalid("tq_words 2D shape mismatch");
            }
        }
        const mx::Shape scale_shape = bank ? mx::Shape{experts, expected_out} : mx::Shape{expected_out};
        if (tq_rscale.shape() != scale_shape) {
            throw invalid("tq_rscale shape mismatch");
        }
        const int isign_words = expected_in / 32;
        const int osign_words = expected_out / 32;
        const bool shared_isign =
            tq_isign.shape() == mx::Shape{isign_words} ||
            tq_isign.shape() == mx::Shape{1, isign_words} ||
            tq_isign.shape() == mx::Shape{expected_in / rot_block_in, rot_block_in / 32} ||
            tq_isign.shape() == mx::Shape{1, expected_in / rot_block_in, rot_block_in / 32};
        const bool per_expert_isign = bank && (
            tq_isign.shape() == mx::Shape{experts, isign_words} ||
            tq_isign.shape() == mx::Shape{experts, expected_in / rot_block_in, rot_block_in / 32});
        if (!shared_isign && !per_expert_isign) {
            throw invalid("tq_isign shape mismatch");
        }
        const bool ok_osign = bank
            ? (tq_osign.shape() == mx::Shape{experts, osign_words} ||
               tq_osign.shape() == mx::Shape{experts, expected_out / 128, 4})
            : (tq_osign.shape() == mx::Shape{osign_words} ||
               tq_osign.shape() == mx::Shape{expected_out / 128, 4});
        if (!ok_osign) {
            throw invalid("tq_osign shape mismatch");
        }

        const mx::Shape words_shape = bank
            ? mx::Shape{experts, expected_out, static_cast<int>(expected_cols_words)}
            : mx::Shape{expected_out, static_cast<int>(expected_cols_words)};
        mx::eval(tq_words);
        Array words_contig = (tq_words.shape() == words_shape && tq_words.flags().row_contiguous)
            ? std::move(tq_words)
            : (tq_words.flags().row_contiguous
                   ? mx::reshape(tq_words, words_shape, mx::Device::cpu)
                   : mx::contiguous(mx::reshape(tq_words, words_shape)));
        if (donate_words) {
            // Release the parameter alias so an owned contiguous buffer can be reused in place.
            (void)Array(std::move(tq_words));
        }
        mx::eval(words_contig);
        if (donate_words && group_words && bank && !words_contig.is_donatable()) {
            mx::synchronize();
        }
        const bool can_reuse =
            donate_words &&
            words_contig.flags().row_contiguous &&
            words_contig.dtype() == mx::uint32 &&
            (!group_words || !bank || words_contig.is_donatable());
        Array words = can_reuse
            ? std::move(words_contig)
            : Array(words_contig.data<uint32_t>(), words_shape, mx::uint32);

        Array scale = mx::contiguous(
            tq_rscale.dtype() == mx::float32 ? tq_rscale : mx::astype(tq_rscale, mx::float32));
        Array isign_flat = mx::contiguous(mx::reshape(
            tq_isign,
            per_expert_isign ? mx::Shape{experts, isign_words} : mx::Shape{isign_words}));
        Array osign_flat = mx::contiguous(mx::reshape(
            tq_osign,
            bank ? mx::Shape{experts, osign_words} : mx::Shape{osign_words}));

        const Array is_cpu = mx::reshape(
            isign_flat,
            per_expert_isign ? mx::Shape{experts, isign_words} : mx::Shape{isign_words},
            mx::Device::cpu);
        const Array os_cpu = mx::reshape(
            osign_flat,
            bank ? mx::Shape{experts, osign_words} : mx::Shape{osign_words},
            mx::Device::cpu);
        const Array inputs_cpu = (bank && !per_expert_isign)
            ? mx::broadcast_to(is_cpu, {experts, isign_words}, mx::Device::cpu)
            : is_cpu;
        Array signs_concat = mx::concatenate({inputs_cpu, os_cpu}, -1, mx::Device::cpu);
        mx::eval({words, scale, isign_flat, osign_flat, signs_concat});

        TrellisLinearEntry entry{
            expected_code,
            expected_out,
            expected_in,
            rot_block_in,
            std::move(words),
            std::move(scale),
            std::move(isign_flat),
            std::move(osign_flat),
            std::move(signs_concat),
            false,
        };
        if (group_words && bank) {
            group_trellis_words(entry);
        }
        return entry;
    }

private:
    void install_packed_head(const std::string& key, dsv41::packed_head::PackedHead packed, bool text_head) {
        namespace packing = dsv41::packed_head;
        if (text_head) {
            mx::eval(packing::simt(packed, mx::zeros({1, packed.k}, mx::bfloat16)));
            if (mx::metal::is_nax_available()) {
                mx::eval(packing::nax(packed, mx::zeros({16, packed.k}, mx::bfloat16), mx::bfloat16));
                mx::eval(packing::nax(packed, mx::zeros({32, packed.k}, mx::bfloat16), mx::bfloat16));
            }
        }
        mx::synchronize();
        mx::clear_cache();
        packed_head_key = key;
        packed_head = std::move(packed);
        text_packed_head = text_head;
    }

    std::unordered_map<std::string, TrellisCode> trellis_codes_;
    std::unordered_map<std::string, TrellisLinearEntry> trellis_linears_;
    std::unordered_map<std::string, TrellisExpertBank> trellis_banks_;

    void make_trellis_words_writable(const std::string& prefix, TrellisLinearEntry& entry) {
        auto& stored = tensors.at(prefix + ".tq_words");
        mx::eval(stored);
        // Drop the map's alias so an owned checkpoint buffer can be rewritten in place.
        (void)Array(std::move(stored));
        try {
            if (!entry.words.is_donatable()) {
                entry.words = Array(entry.words.data<uint32_t>(), entry.words.shape(), mx::uint32);
            }
        } catch (...) {
            stored = entry.words;
            throw;
        }
        stored = entry.words;
    }

    TrellisLinearEntry validate_trellis(const std::string& prefix, TrellisCode code, bool bank) const {
        const auto& words = get(prefix + ".tq_words");
        const auto& scale = get(prefix + ".tq_rscale");
        const auto& isign = get(prefix + ".tq_isign");
        const auto& osign = get(prefix + ".tq_osign");
        const auto invalid = [&] {
            return std::runtime_error("invalid trellis tensor layout for " + prefix);
        };
        if (words.dtype() != mx::uint32 || words.ndim() != (bank ? 3u : 2u) ||
            scale.dtype() != mx::float32 || isign.dtype() != mx::uint32 || osign.dtype() != mx::uint32 ||
            (isign.ndim() != 2 && (!bank || isign.ndim() != 3)) ||
            !words.flags().row_contiguous || !scale.flags().row_contiguous ||
            !isign.flags().row_contiguous || !osign.flags().row_contiguous ||
            has(prefix + ".weight") || has(prefix + ".scales") || has(prefix + ".biases")) {
            throw invalid();
        }
        const int experts = bank ? words.shape(0) : 1;
        const int n = words.shape(-2);
        const int64_t rot = int64_t(isign.shape(-1)) * 32;
        if (rot < 128 || rot > 8192 || (rot & (rot - 1)) != 0) {
            throw invalid();
        }
        const int64_t k = int64_t(isign.shape(-2)) * rot;
        if (experts <= 0 || n <= 0 || n % 128 != 0 || k <= 0 || k > std::numeric_limits<int>::max() ||
            k % 16 != 0 ||
            k * static_cast<uint32_t>(code) != int64_t(words.shape(-1)) * 256 ||
            (isign.ndim() == 3 && isign.shape(0) != experts) ||
            scale.shape() != (bank ? mx::Shape{experts, n} : mx::Shape{n}) ||
            osign.shape() != (bank ? mx::Shape{experts, n / 128, 4} : mx::Shape{n / 128, 4})) {
            throw invalid();
        }
        const int cols = static_cast<int>(k);
        const auto is = mx::reshape(isign, isign.ndim() == 2 ? mx::Shape{cols / 32} : mx::Shape{experts, cols / 32}, mx::Device::cpu);
        const auto os = mx::reshape(osign, bank ? mx::Shape{experts, n / 32} : mx::Shape{n / 32}, mx::Device::cpu);
        const auto inputs = bank && isign.ndim() == 2 ? mx::broadcast_to(is, {experts, cols / 32}, mx::Device::cpu) : is;
        return {code, n, cols, static_cast<int>(rot), words, scale, isign, osign,
                mx::concatenate({inputs, os}, -1, mx::Device::cpu)};
    }

    std::set<std::pair<int, int>> prevalidate_nax_verify_qmv() const {
        nax_finite_affine_scales.clear();
        std::vector<std::pair<std::uintptr_t, Quant>> candidates;
        std::vector<Array> flags;
        constexpr std::string_view suffix = ".scales";
        for (const auto& [name, scales] : tensors) {
            if (!name.ends_with(suffix)) {
                continue;
            }
            const auto prefix = name.substr(0, name.size() - suffix.size());
            const auto weight = tensors.find(prefix + ".weight");
            const auto bias = tensors.find(prefix + ".biases");
            const auto params = quant(prefix);
            if (weight == tensors.end() || bias == tensors.end() || !affine(prefix) ||
                !nax_verify_qmv::supported_weights(weight->second, scales, bias->second,
                                                  params.group_size, params.bits)) {
                continue;
            }
            candidates.emplace_back(scales.id(), params);
            flags.push_back(nax_verify_qmv::finite_affine_expr(scales, bias->second, params.bits));
        }
        if (flags.empty()) {
            return {};
        }
        mx::eval(flags);
        std::vector<std::uintptr_t> rejected;
        for (size_t i = 0; i < flags.size(); ++i) {
            const auto id = candidates[i].first;
            if (flags[i].item<bool>()) {
                nax_finite_affine_scales.insert(id);
            } else {
                rejected.push_back(id);
            }
        }
        // Aliases that share a scale array must all pass with their own biases.
        for (const auto id : rejected) {
            nax_finite_affine_scales.erase(id);
        }
        std::set<std::pair<int, int>> formats;
        for (const auto& [id, params] : candidates) {
            if (nax_finite_affine_scales.contains(id)) {
                formats.emplace(params.bits, params.group_size);
            }
        }
        return formats;
    }

public:
    Array linear(const Array& x, const std::string& prefix, bool exact_lanes = false) const {
        if (const auto* head = packed_projection(prefix)) {
            namespace packed = dsv41::packed_head;
            if (text_packed_head && packed::supports_gpu(*head, x)) {
                if (!exact_lanes && x.shape(0) >= 16 && mx::metal::is_nax_available()) {
                    return packed::nax(*head, x, mx::bfloat16);
                }
                return packed::simt(*head, x);
            }
            return packed::project(*head, x, exact_lanes);
        }
        if (const auto* tr = trellis_linear(prefix)) {
            return trellis::project_linear(*tr, x);
        }
        if (is_iq4_nl(prefix)) {
            throw std::runtime_error("IQ4_NL tensor " + prefix + " only supports embedding lookup");
        }
        const bool fast = x.ndim() == 2 && x.shape(0) <= 4 && has_fast(prefix);
        if (!fast && !has(prefix + ".scales")) {
            const auto transposed = mx::transpose(get(prefix + ".weight"));
            return exact_lanes
                ? mx::squeeze(mx::matmul(mx::expand_dims(x, 1), mx::expand_dims(transposed, 0)), 1)
                : mx::matmul(x, transposed);
        }
        if (!fast && !affine(prefix)) {
            return float_linear(x, prefix, exact_lanes);
        }
        const auto [weight, scales, biases, params] = fast ? fast_projection(prefix)
            : AffineProjection{get(prefix + ".weight"), get(prefix + ".scales"),
                               get(prefix + ".biases"), quant(prefix)};
        const auto& context = precision::current();
        // Singleton decode projects with exact_lanes off. It must use the same
        // candidate arithmetic as the speculative and batched rows.
        if (context.phase == precision::Phase::decode &&
            context.has(precision::c_verify_nax_qmv) && nax_verify_qmv::supported_group(params.group_size) &&
            ensure_nax_verify_qmv_ready() && nax_finite_affine_scales.contains(scales.id())) {
            if (auto output = nax_verify_qmv::project(x, weight, scales, biases,
                                                      params.group_size, params.bits, true)) {
                return *output;
            }
        }
        if (!exact_lanes) {
            dense_stock_m4_projection_calls += pair_exact_four && x.ndim() == 2 && x.shape(0) == 4;
            return mx::quantized_matmul(x, weight, scales, biases, true,
                                        params.group_size, params.bits);
        }

        if (row_exact_qmv::enabled()) {
            if (auto shared = row_exact_qmv::project(x, weight, scales, biases,
                                                     params.group_size, params.bits, pair_exact_four)) {
                return *shared;
            }
        }

        // Keep the single-token M=1 QMV arithmetic while booking all
        // independent lanes on the batch dimension of one MLX dispatch.
        auto lanes = mx::quantized_matmul(mx::expand_dims(x, 1), mx::expand_dims(weight, 0),
                                         mx::expand_dims(scales, 0), mx::expand_dims(biases, 0),
                                         true, params.group_size, params.bits);
        return mx::squeeze(lanes, 1);
    }

    // Microscaling float projections: MLX applies an NVFP4 global scale only in
    // gather_qmm, so such a projection runs as a one-expert gather.
    Array float_linear(const Array& x, const std::string& prefix, bool exact_lanes) const {
        const auto params = quant(prefix);
        const auto& weight = get(prefix + ".weight");
        const auto& scales = get(prefix + ".scales");
        if (const auto global = global_scale(prefix)) {
            const auto rows = mx::reshape(x, {-1, x.shape(-1)});
            auto y = narrow_row_qmv::stock(rows, weight, scales, std::nullopt, params, mode(prefix),
                                           global);
            auto shape = x.shape();
            shape.back() = weight.shape(0);
            return mx::reshape(y, shape);
        }
        const auto* name = mode_name(mode(prefix));
        if (!exact_lanes) {
            return mx::quantized_matmul(x, weight, scales, std::nullopt, true,
                                        params.group_size, params.bits, name);
        }
        auto lanes = mx::quantized_matmul(mx::expand_dims(x, 1), mx::expand_dims(weight, 0),
                                         mx::expand_dims(scales, 0), std::nullopt, true,
                                         params.group_size, params.bits, name);
        return mx::squeeze(lanes, 1);
    }

    Array linear_rows(const Array& x, const std::string& prefix) const {
        if (is_iq4_nl(prefix)) {
            throw std::runtime_error("IQ4_NL tensor " + prefix + " only supports embedding lookup");
        }
        if (x.shape(0) == 1 || !has(prefix + ".scales")) {
            return linear(x, prefix);
        }
        if (!affine(prefix)) {
            return narrow_row_qmv::stock(x, get(prefix + ".weight"), get(prefix + ".scales"),
                                         std::nullopt, quant(prefix), mode(prefix),
                                         global_scale(prefix));
        }
        const auto& weight = get(prefix + ".weight");
        const auto& scales = get(prefix + ".scales");
        const auto& biases = get(prefix + ".biases");
        const auto params = quant(prefix);
        if (narrow_row_qmv::enabled() && mx::default_device() == mx::Device::gpu &&
            x.ndim() == 2 && x.shape(0) >= 16 &&
            (x.dtype() == mx::bfloat16 || x.dtype() == mx::float16) &&
            weight.ndim() == 2 && weight.dtype() == mx::uint32 && weight.size() >= 8 &&
            weight.shape(0) >= 1 && weight.shape(0) <= 4 &&
            (params.group_size == 32 || params.group_size == 64 || params.group_size == 128) &&
            (params.bits == 4 || params.bits == 5 || params.bits == 6 || params.bits == 8)) {
            const int k = x.shape(1), n = weight.shape(0);
            const mx::Shape affine{n, k / params.group_size};
            if (k > 0 && k % params.group_size == 0 && (int64_t(k) * params.bits) % 32 == 0 &&
                weight.shape(1) == int64_t(k) * params.bits / 32 &&
                scales.shape() == affine && biases.shape() == affine &&
                scales.dtype() == x.dtype() && biases.dtype() == x.dtype() &&
                narrow_row_qmv::qualified(k, n, params.bits, x.dtype(), params.group_size)) {
                ++narrow_row_qmv::calls;
                return narrow_row_qmv::project(x, weight, scales, biases, params.bits, {},
                                               params.group_size);
            }
        }
        return narrow_row_qmv::stock(x, weight, scales, biases, params);
    }

    Array expert(const Array& x, const Array& indices, const std::string& prefix,
                 bool sorted_indices = false) const {
        if (is_iq4_nl(prefix)) {
            throw std::runtime_error("IQ4_NL tensor " + prefix + " only supports embedding lookup");
        }
        const auto& weight = get(prefix + ".weight");
        if (!has(prefix + ".scales")) {
            return mx::gather_mm(x, mx::swapaxes(weight, -1, -2),
                                 std::nullopt, indices, sorted_indices);
        }
        auto params = quant(prefix);
        return mx::gather_qmm(x, weight, get(prefix + ".scales"),
                             biases(prefix), std::nullopt, indices, true,
                             params.group_size, params.bits, mode_name(mode(prefix)),
                             global_scale(prefix), sorted_indices);
    }

    Array embedding(std::span<const uint32_t> ids, const std::string& prefix) const {
        if (has_streamed_embedding(prefix)) {
            return glm_mmap_embed::lookup(streamed_embed, ids, streamed_embed.vocab_size);
        }
        return embedding(Array(ids.data(), {static_cast<int>(ids.size())}, mx::uint32), prefix);
    }

    Array embedding(const Array& ids, const std::string& prefix) const {
        if (has_streamed_embedding(prefix)) {
            auto flat = mx::reshape(ids, {-1});
            if (flat.dtype() != mx::uint32) {
                flat = mx::astype(flat, mx::uint32);
            }
            if (!flat.flags().row_contiguous) {
                flat = mx::contiguous(flat);
            }
            mx::eval(flat);
            auto out = glm_mmap_embed::lookup(
                streamed_embed,
                std::span<const uint32_t>(flat.data<uint32_t>(), flat.size()),
                streamed_embed.vocab_size);
            auto shape = ids.shape();
            shape.push_back(streamed_embed.hidden_size);
            return out.shape() == shape ? out : mx::reshape(out, shape);
        }
        auto rows = mx::take(get(prefix + ".weight"), ids, 0);
        if (is_iq4_nl(prefix)) {
            return iq4_nl::dequantize_rows(rows);
        }
        if (!has(prefix + ".scales")) {
            return rows;
        }
        auto params = quant(prefix);
        if (affine(prefix)) {
            return mx::dequantize(rows, mx::take(get(prefix + ".scales"), ids, 0),
                                  mx::take(get(prefix + ".biases"), ids, 0),
                                  params.group_size, params.bits);
        }
        // Float modes store U8 scales, so the rows take the activation dtype.
        return mx::dequantize(rows, mx::take(get(prefix + ".scales"), ids, 0), std::nullopt,
                              params.group_size, params.bits, mode_name(mode(prefix)),
                              global_scale(prefix), mx::bfloat16);
    }
};

// Tensors that the load-time converter hands to a model.
struct TensorBatch {
    std::unordered_map<std::string, Array> tensors;
};

// Every kernel reads BF16 activations, so FP16 tensors become BF16 once at load.
// The cast rounds each value to the nearest BF16. F32 tensors and packed words stay.
inline Array ingest_tensor(Array tensor) {
    if (tensor.dtype() == mx::float16) {
        tensor = mx::astype(tensor, mx::bfloat16);
        mx::eval(tensor);
    }
    return tensor;
}

inline void insert_tensor(Weights& weights, const std::string& name, Array tensor) {
    if (!weights.tensors.emplace(name, ingest_tensor(std::move(tensor))).second) {
        throw std::runtime_error("duplicate text tensor " + name);
    }
}

// Stack Hugging Face routed experts `<mlp>.experts.<e>.<proj>.<part>` into the
// `<mlp>.switch_mlp.<proj>.<part>` banks that MLX checkpoints store. Each bank is
// evaluated before its per-expert tensors are released, so one bank is the transient.
inline void stack_expert_banks(Weights& weights) {
    struct Bank {
        std::vector<std::pair<int, std::string>> experts;
    };
    std::unordered_map<std::string, Bank> banks;
    for (const auto& [name, tensor] : weights.tensors) {
        const auto at = name.find(".experts.");
        if (at == std::string::npos) {
            continue;
        }
        const auto index_begin = at + 9;
        const auto index_end = name.find('.', index_begin);
        if (index_end == std::string::npos || index_end == index_begin) {
            continue;
        }
        const auto index = std::string_view(name).substr(index_begin, index_end - index_begin);
        if (!std::all_of(index.begin(), index.end(), [](char c) { return c >= '0' && c <= '9'; })) {
            continue;
        }
        const auto tail = name.substr(index_end + 1);
        if (std::count(tail.begin(), tail.end(), '.') != 1) {
            continue;
        }
        banks[name.substr(0, at) + ".switch_mlp." + tail].experts.emplace_back(
            std::stoi(std::string(index)), name);
    }
    for (auto& [packed, bank] : banks) {
        std::sort(bank.experts.begin(), bank.experts.end());
        std::vector<Array> arrays;
        arrays.reserve(bank.experts.size());
        for (size_t i = 0; i < bank.experts.size(); ++i) {
            if (bank.experts[i].first != static_cast<int>(i)) {
                throw std::runtime_error("missing routed expert " + std::to_string(i) + " for " + packed);
            }
            arrays.push_back(weights.get(bank.experts[i].second));
        }
        auto stacked = mx::stack(arrays, 0);
        arrays.clear();
        mx::eval(stacked);
        for (const auto& [_, name] : bank.experts) {
            weights.tensors.erase(name);
        }
        if (!weights.tensors.emplace(packed, std::move(stacked)).second) {
            throw std::runtime_error("duplicate text tensor " + packed);
        }
        mx::synchronize();
        mx::clear_cache();
    }

    // Also unpack 3D Hugging Face fused expert tensors:
    //   `<mlp>.experts.gate_up_proj[.<part>]` [E, 2*I, ...] -> `switch_mlp.{gate_proj,up_proj}.<part>`
    //   `<mlp>.experts.down_proj[.<part>]`    [E, H, ...]   -> `switch_mlp.down_proj.<part>`
    struct FusedSplit {
        std::string source;
        std::string gate_out;
        std::string up_out;
    };
    struct FusedRename {
        std::string source;
        std::string target;
    };
    std::vector<FusedSplit> splits;
    std::vector<FusedRename> renames;
    for (const auto& [name, tensor] : weights.tensors) {
        if (tensor.ndim() != 3) {
            continue;
        }
        const auto at = name.find(".experts.");
        if (at == std::string::npos) {
            continue;
        }
        const auto head = name.substr(0, at);
        const auto rest = std::string_view(name).substr(at + 9);
        auto part_of = [](std::string_view suffix) -> std::optional<std::string> {
            if (suffix.empty()) return std::string("weight");
            if (suffix == ".weight" || suffix == ".scales" || suffix == ".biases") {
                return std::string(suffix.substr(1));
            }
            return std::nullopt;
        };
        if (rest.starts_with("gate_up_proj")) {
            if (auto part = part_of(rest.substr(12))) {
                splits.push_back({
                    name,
                    head + ".switch_mlp.gate_proj." + *part,
                    head + ".switch_mlp.up_proj." + *part,
                });
            }
        } else if (rest.starts_with("down_proj")) {
            if (auto part = part_of(rest.substr(9))) {
                renames.push_back({name, head + ".switch_mlp.down_proj." + *part});
            }
        }
    }
    for (const auto& op : splits) {
        const auto& src = weights.get(op.source);
        if (src.shape(1) % 2 != 0) {
            throw std::runtime_error("fused expert gate_up_proj has odd row count: " + op.source);
        }
        const int half = src.shape(1) / 2;
        auto gate = mx::contiguous(mx::slice(src, {0, 0, 0}, {src.shape(0), half, src.shape(2)}));
        auto up = mx::contiguous(mx::slice(src, {0, half, 0}, {src.shape(0), src.shape(1), src.shape(2)}));
        mx::eval({gate, up});
        weights.tensors.erase(op.source);
        if (!weights.tensors.emplace(op.gate_out, std::move(gate)).second) {
            throw std::runtime_error("duplicate text tensor " + op.gate_out);
        }
        if (!weights.tensors.emplace(op.up_out, std::move(up)).second) {
            throw std::runtime_error("duplicate text tensor " + op.up_out);
        }
        mx::synchronize();
        mx::clear_cache();
    }
    for (const auto& op : renames) {
        auto tensor = std::move(weights.tensors.at(op.source));
        weights.tensors.erase(op.source);
        if (!weights.tensors.emplace(op.target, std::move(tensor)).second) {
            throw std::runtime_error("duplicate text tensor " + op.target);
        }
    }
}

// Normalize non-GLM Hugging Face SafeTensors conventions into MLX layout:
// 1. Per-expert and 3D fused routed experts -> `switch_mlp.{gate_proj,up_proj,down_proj}`;
// 2. PyTorch depthwise `conv1d.weight` [C, 1, K] (K > 1) -> MLX [C, K, 1];
// 3. Zero-centered Hugging Face `Qwen3.8-27B` (`dense_27b`) RMSNorm weights (`mean < 0.5`)
//    -> MLX `1.0f + w` gamma convention (leaving GDN `.linear_attn.norm.weight` untouched).
inline void normalize_qwen_weights(Weights& weights, bool dense_27b) {
    stack_expert_banks(weights);
    for (auto& [name, tensor] : weights.tensors) {
        if (name.ends_with("conv1d.weight") && tensor.ndim() == 3 &&
            tensor.shape(1) == 1 && tensor.shape(2) > 1) {
            tensor = mx::contiguous(mx::transpose(tensor, {0, 2, 1}));
            mx::eval(tensor);
        }
    }
    if (!dense_27b) {
        return;
    }
    const auto probe_name = weights.has("language_model.model.layers.0.input_layernorm.weight")
        ? std::string("language_model.model.layers.0.input_layernorm.weight")
        : std::string("language_model.model.norm.weight");
    if (!weights.has(probe_name)) {
        return;
    }
    const float probe_mean = mx::mean(mx::astype(weights.get(probe_name), mx::float32)).item<float>();
    if (probe_mean >= 0.5f) {
        return;
    }
    static constexpr std::string_view dense_norm_suffixes[] = {
        ".input_layernorm.weight",
        ".post_attention_layernorm.weight",
        ".model.norm.weight",
        ".self_attn.q_norm.weight",
        ".self_attn.k_norm.weight",
        ".mtp.pre_fc_norm_embedding.weight",
        ".mtp.pre_fc_norm_hidden.weight",
        ".mtp.norm.weight",
    };
    for (auto& [name, tensor] : weights.tensors) {
        const bool unfold = std::any_of(
            std::begin(dense_norm_suffixes),
            std::end(dense_norm_suffixes),
            [&](std::string_view suffix) { return name.ends_with(suffix); });
        if (unfold) {
            tensor = mx::astype(mx::astype(tensor, mx::float32) + 1.0f, tensor.dtype());
            mx::eval(tensor);
        }
    }
}

// The API entry point sets the phase explicitly. A one-row prefill stays exact.
class DecodeHotWeightsScope {
public:
    DecodeHotWeightsScope(const Weights& weights, bool decoding, size_t rows,
                          bool allow_fast_weights)
        : previous(decode_hot_weights) {
        decode_hot_weights = nullptr;
        if (!decoding || !allow_fast_weights || rows == 0 || rows > 4 ||
            !weights.has_fast_hot_weights) {
            return;
        }
        if (precision::detail::active &&
            (precision::current().effective() & precision::w_mask) == 0) {
            return;
        }
        decode_hot_weights = &weights;
    }

    ~DecodeHotWeightsScope() { decode_hot_weights = previous; }
    DecodeHotWeightsScope(const DecodeHotWeightsScope&) = delete;
    DecodeHotWeightsScope& operator=(const DecodeHotWeightsScope&) = delete;

private:
    const Weights* previous;
};
}
