#pragma once

// Runtime Apple11 (MTLGPUFamilyApple11) and Metal 4.1 (MTLLanguageVersion4_1)
// kernel compilation and NAX matmul2d probe primitives.
//
// Pinned mlx-metal builds against the macOS 26 SDK, so mx::fast::metal_kernel
// caps languageVersion at 4.0. This header queries Apple11 and compiles MSL 4.1
// source through MTL::Device::newLibrary at runtime while keeping binary
// deployment compatibility at macOS 26.2.
//
// Environment override:
//   VESPERFORGE_APPLE11_NAX=0  disables Apple11 Metal 4.1 detection for A/B runs.

#include "metal_kernel.hpp"

#include <mlx/backend/metal/device.h>
#include <mlx/backend/metal/utils.h>
#include <mlx/mlx.h>
#include <mlx/primitives.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vf {

inline constexpr NS::Integer kMtlGpuFamilyApple11 = 1011;
inline constexpr NS::UInteger kMtlLanguageVersion4_1 = (4UL << 16) + 1;

namespace metal41 {

struct ScopedAutoreleasePool {
    NS::AutoreleasePool* pool;
    ScopedAutoreleasePool() : pool(NS::AutoreleasePool::alloc()->init()) {}
    ~ScopedAutoreleasePool() {
        if (pool) {
            pool->release();
        }
    }
    ScopedAutoreleasePool(const ScopedAutoreleasePool&) = delete;
    ScopedAutoreleasePool& operator=(const ScopedAutoreleasePool&) = delete;
};

inline bool apple11_gpu_family_supported(MTL::Device* device) noexcept {
    if (!device) {
        return false;
    }
    try {
        return device->supportsFamily(static_cast<MTL::GPUFamily>(kMtlGpuFamilyApple11));
    } catch (...) {
        return false;
    }
}

inline bool metal41_language_supported(MTL::Device* device) noexcept {
    if (!device) {
        return false;
    }
    try {
        ScopedAutoreleasePool pool;
        auto opts = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
        if (!opts) {
            return false;
        }
        opts->setLanguageVersion(static_cast<MTL::LanguageVersion>(kMtlLanguageVersion4_1));
        NS::Error* error = nullptr;
        auto* source = NS::String::string(
            "#include <metal_stdlib>\nusing namespace metal;\nkernel void vf_m41_probe() {}\n",
            NS::UTF8StringEncoding);
        auto lib = NS::TransferPtr(device->newLibrary(source, opts.get(), &error));
        return lib.get() != nullptr;
    } catch (...) {
        return false;
    }
}

template <class SourceBuilder>
inline MTL::Library* compile_metal41_library(
    mlx::core::metal::Device& d, const std::string& cache_key, SourceBuilder&& build_source) {
    using CacheKey = std::pair<MTL::Device*, std::string>;
    static std::mutex mu;
    static std::map<CacheKey, NS::SharedPtr<MTL::Library>> cache;

    auto* mtl_dev = d.mtl_device();
    if (!mtl_dev) {
        throw std::runtime_error("Metal device is null");
    }
    const CacheKey key{mtl_dev, cache_key};
    {
        std::lock_guard<std::mutex> lock(mu);
        if (const auto it = cache.find(key); it != cache.end()) {
            return it->second.get();
        }
    }

    const std::string source = build_source();
    ScopedAutoreleasePool pool;
    auto opts = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
    if (!opts) {
        throw std::runtime_error("failed to allocate MTL::CompileOptions for Metal 4.1");
    }
    opts->setLanguageVersion(static_cast<MTL::LanguageVersion>(kMtlLanguageVersion4_1));
    opts->setMathMode(MTL::MathModeSafe);
    NS::Error* error = nullptr;
    auto* ns_source = NS::String::string(source.c_str(), NS::UTF8StringEncoding);
    auto owned = NS::TransferPtr(mtl_dev->newLibrary(ns_source, opts.get(), &error));
    if (!owned) {
        std::string msg = "Metal 4.1 library compilation failed";
        if (error && error->localizedDescription()) {
            msg += ": ";
            msg += error->localizedDescription()->utf8String();
        }
        throw std::runtime_error(msg);
    }

    std::lock_guard<std::mutex> lock(mu);
    auto [it, _] = cache.emplace(key, owned);
    return it->second.get();
}

template <class SourceBuilder>
inline MTL::ComputePipelineState* get_metal41_kernel(
    mlx::core::metal::Device& d, const std::string& cache_key, const std::string& kernel_name,
    SourceBuilder&& build_source) {
    auto* lib = compile_metal41_library(d, cache_key, std::forward<SourceBuilder>(build_source));
    return d.get_kernel(kernel_name, lib);
}

// Decode OCP FP8 E4M3FN byte to float32.
inline float decode_fp8_e4m3fn(uint8_t bits) noexcept {
    const float sign = (bits & 0x80u) ? -1.0f : 1.0f;
    const uint32_t exp = (bits >> 3) & 0x0Fu;
    const uint32_t mant = bits & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    if (exp == 0u) {
        return sign * std::ldexp(static_cast<float>(mant), -9);
    }
    return sign * std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
}

// Encode float32 to OCP FP8 E4M3FN with round-to-nearest-even (RNE) and saturation at +/-448.0.
inline uint8_t encode_fp8_e4m3fn(float x) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) {
        return static_cast<uint8_t>(sign | 0x7Fu);
    }
    float ax = 0.0f;
    std::memcpy(&ax, &abs_bits, sizeof(ax));
    if (ax >= 448.0f) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (ax == 0.0f) {
        return sign;
    }
    if (ax < 0.015625f) {
        const float scaled = ax * 512.0f;
        const float fl = std::floor(scaled);
        const float frac = scaled - fl;
        int q = static_cast<int>(fl);
        if (frac > 0.5f || (frac == 0.5f && (q & 1) != 0)) {
            ++q;
        }
        if (q >= 8) {
            return static_cast<uint8_t>(sign | 0x08u);
        }
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q & 7));
    }
    const int f32_exp = static_cast<int>((abs_bits >> 23) & 0xFFu) - 127;
    const uint32_t f32_mant = abs_bits & 0x7FFFFFu;
    int e4_exp = f32_exp + 7;
    uint32_t top = f32_mant >> 20;
    const uint32_t rem = f32_mant & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (top & 1u) != 0u)) {
        ++top;
        if (top == 8u) {
            top = 0u;
            ++e4_exp;
        }
    }
    if (e4_exp > 15 || (e4_exp == 15 && top >= 7u)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e4_exp) << 3) | static_cast<uint8_t>(top));
}

// Decode OCP FP4 E2M1FN 4-bit nibble to float32.
inline float decode_fp4_e2m1fn(uint8_t nibble) noexcept {
    static constexpr float kTable[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float mag = kTable[nibble & 0x07u];
    return (nibble & 0x08u) ? -mag : mag;
}

// Encode float32 to OCP FP4 E2M1FN 4-bit nibble with round-to-nearest-even (RNE).
inline uint8_t encode_fp4_e2m1fn(float x) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint8_t sign = static_cast<uint8_t>((bits >> 28) & 0x08u);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) {
        return 0u;
    }
    float ax = 0.0f;
    std::memcpy(&ax, &abs_bits, sizeof(ax));
    uint8_t mag = 0u;
    if (!(ax > 0.25f)) {
        mag = 0u;
    } else if (ax < 0.75f) {
        mag = 1u;
    } else if (ax <= 1.25f) {
        mag = 2u;
    } else if (ax < 1.75f) {
        mag = 3u;
    } else if (ax <= 2.5f) {
        mag = 4u;
    } else if (ax < 3.5f) {
        mag = 5u;
    } else if (ax <= 5.0f) {
        mag = 6u;
    } else {
        mag = 7u;
    }
    return static_cast<uint8_t>(sign | mag);
}

// Decode OCP E8M0 unsigned exponent byte to float32 (0xFF -> NaN, 0..254 -> 2^(e - 127)).
inline float decode_e8m0(uint8_t bits) noexcept {
    if (bits == 0xFFu) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const uint32_t fbits = (bits == 0u) ? 0x00400000u : (static_cast<uint32_t>(bits) << 23);
    float out = 0.0f;
    std::memcpy(&out, &fbits, sizeof(out));
    return out;
}

// Encode a non-negative finite block amax into OCP E8M0 exponent so amax / scale <= 6.0.
// Prescales amax < 1.0 by 16x before dividing by 6.0 so tiny normal values never flush
// to zero under GPU FTZ.
inline uint8_t encode_e8m0_from_amax(float amax) noexcept {
    if (!std::isfinite(amax)) {
        return 0xFFu;
    }
    if (!(amax > 0.0f)) {
        return 0u;
    }
    const bool small = amax < 1.0f;
    const float req = (small ? (amax * 16.0f) : amax) / 6.0f;
    uint32_t bits = 0;
    std::memcpy(&bits, &req, sizeof(bits));
    const uint32_t be = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (be == 0u) {
        return 0u;
    }
    int exp = static_cast<int>(be) + (mant != 0u ? 1 : 0) - (small ? 4 : 0);
    if (exp < 0) {
        exp = 0;
    } else if (exp > 254) {
        exp = 254;
    }
    return static_cast<uint8_t>(exp);
}

enum class MatmulDtype : int {
    Int8 = 0,
    Fp8 = 1,
    Fp4 = 2,
    Uint8 = 3,
};

enum class MatmulLayout : int {
    TgSram = 0,
    TensorInline = 1,
};

struct MatmulConfig {
    MatmulDtype dtype = MatmulDtype::Int8;
    MatmulLayout layout = MatmulLayout::TgSram;
    int bk = 64;
    int num_sg = 4;
    int bm = 0;
    int bn = 0;
    int swizzle_log = 0;
};

struct MatmulParams {
    int M;
    int N;
    int K;
    int tiles_m;
    int tiles_n;
    int swizzle_log;
};

inline int effective_bm(const MatmulConfig& cfg) noexcept {
    return cfg.bm > 0 ? cfg.bm : (cfg.num_sg == 4 ? 64 : 32);
}

inline int effective_bn(const MatmulConfig& cfg) noexcept {
    return cfg.bn > 0 ? cfg.bn : (cfg.num_sg == 4 ? 64 : 32);
}

inline const char* matmul_dtype_tag(MatmulDtype dtype) {
    switch (dtype) {
    case MatmulDtype::Int8: return "i8";
    case MatmulDtype::Fp8: return "fp8";
    case MatmulDtype::Fp4: return "fp4";
    case MatmulDtype::Uint8: return "u8";
    }
    throw std::invalid_argument("unknown metal41 MatmulDtype");
}

inline const char* matmul_layout_tag(MatmulLayout layout) {
    switch (layout) {
    case MatmulLayout::TgSram: return "tgsram";
    case MatmulLayout::TensorInline: return "inline";
    }
    throw std::invalid_argument("unknown metal41 MatmulLayout");
}

inline std::string matmul_kernel_name(const MatmulConfig& cfg) {
    std::string name = std::string("vf_m41_mm_") + matmul_dtype_tag(cfg.dtype) + "_" +
                       matmul_layout_tag(cfg.layout) + "_sg" + std::to_string(cfg.num_sg) + "_bk" +
                       std::to_string(cfg.bk);
    const int def_tile = cfg.num_sg == 4 ? 64 : 32;
    const int bm = effective_bm(cfg);
    const int bn = effective_bn(cfg);
    if (bm != def_tile || bn != def_tile) {
        name += "_bm" + std::to_string(bm) + "_bn" + std::to_string(bn);
    }
    if (cfg.swizzle_log > 0) {
        name += "_swz" + std::to_string(cfg.swizzle_log);
    }
    return name;
}

inline std::string matmul_kernel_source(const MatmulConfig& cfg) {
    const char* elem_type = nullptr;
    const char* raw_type = nullptr;
    const char* out_type = nullptr;
    bool is_fp4 = false;
    bool is_fp_packed = false;
    switch (cfg.dtype) {
    case MatmulDtype::Int8:
        elem_type = "int8_t";
        raw_type = "int8_t";
        out_type = "int32_t";
        break;
    case MatmulDtype::Uint8:
        elem_type = "uint8_t";
        raw_type = "uint8_t";
        out_type = "int32_t";
        break;
    case MatmulDtype::Fp8:
        elem_type = "metal::metal_fp8_e4m3_format";
        raw_type = "uint8_t";
        out_type = "float";
        is_fp_packed = true;
        break;
    case MatmulDtype::Fp4:
        elem_type = "metal::metal_fp4_e2m1_format";
        raw_type = "uint8_t";
        out_type = "float";
        is_fp4 = true;
        is_fp_packed = true;
        break;
    default:
        throw std::invalid_argument("unknown metal41 MatmulDtype");
    }

    switch (cfg.layout) {
    case MatmulLayout::TgSram:
    case MatmulLayout::TensorInline:
        break;
    default:
        throw std::invalid_argument("unknown metal41 MatmulLayout");
    }

    const int bm = effective_bm(cfg);
    const int bn = effective_bn(cfg);
    const int bk = cfg.bk;
    const int threads = cfg.num_sg * 32;
    const std::string name = matmul_kernel_name(cfg);
    const std::string exec_scope = cfg.num_sg == 4 ? "metal::execution_simdgroups<4>" : "metal::execution_simdgroup";

    std::string src;
    src += "#include <metal_stdlib>\n";
    src += "#include <metal_tensor>\n";
    src += "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n";
    src += "using namespace metal;\n";
    src += "struct MatmulParams { int M; int N; int K; int tiles_m; int tiles_n; int swizzle_log; };\n";
    src += "kernel void " + name + "(\n";
    src += "    const device " + std::string(raw_type) + "* a [[buffer(0)]],\n";
    src += "    const device " + std::string(raw_type) + "* b [[buffer(1)]],\n";
    src += "    device " + std::string(out_type) + "* out [[buffer(2)]],\n";
    src += "    constant MatmulParams& p [[buffer(3)]],\n";
    src += "    uint2 tgid [[threadgroup_position_in_grid]],\n";
    src += "    uint tid [[thread_index_in_threadgroup]]) {\n";
    src += "    constexpr int BM = " + std::to_string(bm) + ";\n";
    src += "    constexpr int BN = " + std::to_string(bn) + ";\n";
    src += "    constexpr int BK = " + std::to_string(bk) + ";\n";
    src += "    constexpr int THREADS = " + std::to_string(threads) + ";\n";
    if (cfg.swizzle_log > 0) {
        src += "    const int gx = int(tgid.x);\n";
        src += "    const int gy = int(tgid.y);\n";
        src += "    const int tile_m = (gy << p.swizzle_log) + (gx & ((1 << p.swizzle_log) - 1));\n";
        src += "    const int tile_n = gx >> p.swizzle_log;\n";
    } else {
        src += "    const int tile_m = int(tgid.y);\n";
        src += "    const int tile_n = int(tgid.x);\n";
    }
    src += "    if (tile_m >= p.tiles_m || tile_n >= p.tiles_n) return;\n";
    src += "    const int m0 = tile_m * BM;\n";
    src += "    const int n0 = tile_n * BN;\n";
    src += "    using extents_t = metal::dextents<int32_t, 2>;\n";
    src += "    using strides_t = metal::array<int32_t, 2>;\n";
    src += "    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(\n";
    src += "        BM, BN, BK, false, true, false,\n";
    src += "        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n";
    src += "    mpp::tensor_ops::matmul2d<desc, " + exec_scope + "> op;\n";

    if (cfg.layout == MatmulLayout::TgSram) {
        const int row_bytes = is_fp4 ? (bk / 2) : bk;
        const int row_vecs = row_bytes / 4;
        // Metal 4.1 FP8/FP4 MTLTensor requires 128-byte aligned base and row stride in
        // threadgroup memory. Single-buffered 128B-strided tiles stay at 16 KiB (<= 32 KiB).
        // Int8/Uint8 have no 128B stride requirement and use double-buffered 64B/32B tiles.
        const int row_stride_bytes = is_fp_packed ? 128 : row_bytes;
        const int stride_elems = is_fp4 ? (row_stride_bytes * 2) : row_stride_bytes;
        const int align_bytes = is_fp_packed ? 128 : 16;

        src += "    constexpr int ROW_BYTES = " + std::to_string(row_bytes) + ";\n";
        src += "    constexpr int ROW_VECS = " + std::to_string(row_vecs) + ";\n";
        src += "    constexpr int ROW_STRIDE_BYTES = " + std::to_string(row_stride_bytes) + ";\n";
        src += "    constexpr int STRIDE_ELEMS = " + std::to_string(stride_elems) + ";\n";
        src += "    const int k_bytes = " + std::string(is_fp4 ? "(p.K >> 1)" : "p.K") + ";\n";

        if (is_fp_packed) {
            src += "    alignas(" + std::to_string(align_bytes) + ") threadgroup " + std::string(raw_type) +
                   " smem_a[BM * ROW_STRIDE_BYTES];\n";
            src += "    alignas(" + std::to_string(align_bytes) + ") threadgroup " + std::string(raw_type) +
                   " smem_b[BN * ROW_STRIDE_BYTES];\n";
        } else {
            src += "    alignas(" + std::to_string(align_bytes) + ") threadgroup " + std::string(raw_type) +
                   " smem_a[2][BM * ROW_STRIDE_BYTES];\n";
            src += "    alignas(" + std::to_string(align_bytes) + ") threadgroup " + std::string(raw_type) +
                   " smem_b[2][BN * ROW_STRIDE_BYTES];\n";
        }

        src += "    auto load_tile = [&](threadgroup " + std::string(raw_type) + "* dst, const device " +
               std::string(raw_type) + "* src_ptr, int row0, int max_rows, int rows, int k0) {\n";
        src += "        const int kb0 = " + std::string(is_fp4 ? "(k0 >> 1)" : "k0") + ";\n";
        src += "        const bool aligned4 = ((uintptr_t(src_ptr) & 3u) == 0u) && ((k_bytes & 3) == 0);\n";
        src += "        const int total_vecs = rows * ROW_VECS;\n";
        src += "        for (int idx = int(tid); idx < total_vecs; idx += THREADS) {\n";
        src += "            const int r = idx / ROW_VECS;\n";
        src += "            const int c = (idx % ROW_VECS) * 4;\n";
        src += "            const int gr = row0 + r;\n";
        src += "            const int gc = kb0 + c;\n";
        src += "            uint32_t v = 0;\n";
        src += "            if (gr < max_rows) {\n";
        src += "                if (aligned4 && gc + 4 <= k_bytes) {\n";
        src += "                    v = *(const device uint32_t*)(src_ptr + int64_t(gr) * k_bytes + gc);\n";
        src += "                } else {\n";
        src += "                    for (int b = 0; b < 4; ++b) {\n";
        src += "                        if (gc + b < k_bytes) {\n";
        src += "                            v |= uint32_t(uint8_t(src_ptr[int64_t(gr) * k_bytes + gc + b])) << (b * 8);\n";
        src += "                        }\n";
        src += "                    }\n";
        src += "                }\n";
        src += "            }\n";
        src += "            *(threadgroup uint32_t*)(dst + r * ROW_STRIDE_BYTES + c) = v;\n";
        src += "        }\n";
        src += "    };\n";

        src += "    using tg_tensor_t = metal::tensor<threadgroup " + std::string(elem_type) +
               ", extents_t, metal::tensor_inline>;\n";
        src += "    auto cT = op.template get_destination_cooperative_tensor<tg_tensor_t, tg_tensor_t, " +
               std::string(out_type) + ">();\n";
        src += "    #pragma clang loop unroll(full)\n";
        src += "    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {\n";
        src += "        cT[i] = " + std::string(out_type) + "(0);\n";
        src += "    }\n";

        if (is_fp_packed) {
            src += "    for (int k0 = 0; k0 < p.K; k0 += BK) {\n";
            src += "        load_tile(smem_a, a, m0, p.M, BM, k0);\n";
            src += "        load_tile(smem_b, b, n0, p.N, BN, k0);\n";
            src += "        threadgroup_barrier(mem_flags::mem_threadgroup);\n";
            src += "        tg_tensor_t tA(smem_a, extents_t(BK, BM), strides_t{1, STRIDE_ELEMS});\n";
            src += "        tg_tensor_t tB(smem_b, extents_t(BK, BN), strides_t{1, STRIDE_ELEMS});\n";
            src += "        op.run(tA, tB, cT);\n";
            src += "        if (k0 + BK < p.K) {\n";
            src += "            threadgroup_barrier(mem_flags::mem_threadgroup);\n";
            src += "        }\n";
            src += "    }\n";
        } else {
            src += "    load_tile(smem_a[0], a, m0, p.M, BM, 0);\n";
            src += "    load_tile(smem_b[0], b, n0, p.N, BN, 0);\n";
            src += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
            src += "    int cur = 0;\n";
            src += "    for (int k0 = 0; k0 < p.K; k0 += BK) {\n";
            src += "        const int nxt = cur ^ 1;\n";
            src += "        if (k0 + BK < p.K) {\n";
            src += "            load_tile(smem_a[nxt], a, m0, p.M, BM, k0 + BK);\n";
            src += "            load_tile(smem_b[nxt], b, n0, p.N, BN, k0 + BK);\n";
            src += "        }\n";
            src += "        tg_tensor_t tA(smem_a[cur], extents_t(BK, BM), strides_t{1, STRIDE_ELEMS});\n";
            src += "        tg_tensor_t tB(smem_b[cur], extents_t(BK, BN), strides_t{1, STRIDE_ELEMS});\n";
            src += "        op.run(tA, tB, cT);\n";
            src += "        if (k0 + BK < p.K) {\n";
            src += "            threadgroup_barrier(mem_flags::mem_threadgroup);\n";
            src += "        }\n";
            src += "        cur = nxt;\n";
            src += "    }\n";
        }
    } else {
        src += "    using dev_tensor_t = metal::tensor<device " + std::string(elem_type) +
               ", extents_t, metal::tensor_inline>;\n";
        src += "    dev_tensor_t tA((device " + std::string(raw_type) + "*)a, extents_t(p.K, p.M), strides_t{1, p.K});\n";
        src += "    dev_tensor_t tB((device " + std::string(raw_type) + "*)b, extents_t(p.K, p.N), strides_t{1, p.K});\n";
        src += "    auto a_slice = [&](int k0) { return tA.template slice<BK, BM>(k0, m0); };\n";
        src += "    auto b_slice = [&](int k0) { return tB.template slice<BK, BN>(k0, n0); };\n";
        src += "    using a_t = decltype(a_slice(0));\n";
        src += "    using b_t = decltype(b_slice(0));\n";
        src += "    auto cT = op.template get_destination_cooperative_tensor<a_t, b_t, " + std::string(out_type) +
               ">();\n";
        src += "    #pragma clang loop unroll(full)\n";
        src += "    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {\n";
        src += "        cT[i] = " + std::string(out_type) + "(0);\n";
        src += "    }\n";
        src += "    for (int k0 = 0; k0 < p.K; k0 += BK) {\n";
        src += "        auto a_tile = a_slice(k0);\n";
        src += "        auto b_tile = b_slice(k0);\n";
        src += "        op.run(a_tile, b_tile, cT);\n";
        src += "    }\n";
    }

    src += "    const bool interior = (m0 + BM <= p.M) && (n0 + BN <= p.N);\n";
    src += "    if (interior) {\n";
    src += "        using out_tensor_t = metal::tensor<device " + std::string(out_type) +
           ", extents_t, metal::tensor_inline>;\n";
    src += "        out_tensor_t tD(out, extents_t(p.N, p.M), strides_t{1, p.N});\n";
    src += "        auto d_tile = tD.template slice<BN, BM>(n0, m0);\n";
    src += "        cT.store(d_tile);\n";
    src += "    } else {\n";
    src += "        #pragma clang loop unroll(full)\n";
    src += "        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {\n";
    src += "            if (cT.is_valid_element(i)) {\n";
    src += "                const auto idx = cT.get_multidimensional_index(i);\n";
    src += "                const int gm = m0 + int(idx[1]);\n";
    src += "                const int gn = n0 + int(idx[0]);\n";
    src += "                if (gm < p.M && gn < p.N) {\n";
    src += "                    out[int64_t(gm) * p.N + gn] = cT[i];\n";
    src += "                }\n";
    src += "            }\n";
    src += "        }\n";
    src += "    }\n";
    src += "}\n";
    return src;
}

inline mlx::core::array ensure_aligned_128_gpu(
    const mlx::core::array& in, mlx::core::Stream s, mlx::core::metal::Device& d,
    std::vector<mlx::core::array>& temps) {
    if ((in.offset() * in.itemsize()) % 128 == 0) {
        return in;
    }
    mlx::core::array aligned(in.shape(), in.dtype(), nullptr, {});
    aligned.set_data(mlx::core::allocator::malloc(aligned.nbytes()));
    const uint64_t nbytes = static_cast<uint64_t>(aligned.nbytes());
    auto* copy_kernel = get_metal41_kernel(
        d, "vf_metal41_align_copy_u8", "vf_m41_align_copy_u8", [] {
            return std::string(
                "#include <metal_stdlib>\n"
                "using namespace metal;\n"
                "kernel void vf_m41_align_copy_u8(\n"
                "    const device uint8_t* src [[buffer(0)]],\n"
                "    device uint8_t* dst [[buffer(1)]],\n"
                "    constant uint64_t& nbytes [[buffer(2)]],\n"
                "    uint tid [[thread_position_in_grid]]) {\n"
                "    if (uint64_t(tid) < nbytes) { dst[tid] = src[tid]; }\n"
                "}\n");
        });
    auto& encoder = mlx::core::metal::get_command_encoder(s);
    encoder.set_compute_pipeline_state(copy_kernel);
    encoder.set_input_array(in, 0);
    encoder.set_output_array(aligned, 1);
    encoder.set_bytes(nbytes, 2);
    const size_t tg = nbytes < 256u ? static_cast<size_t>(nbytes) : 256u;
    encoder.dispatch_threads(MTL::Size(static_cast<size_t>(nbytes), 1, 1), MTL::Size(tg, 1, 1));
    temps.push_back(aligned);
    return aligned;
}

class Metal41MatmulPrimitive : public mlx::core::Primitive {
public:
    Metal41MatmulPrimitive(mlx::core::Stream stream, MatmulConfig cfg, int m, int n, int k)
        : mlx::core::Primitive(stream), cfg_(cfg), m_(m), n_(n), k_(k) {}

    void eval_cpu(
        const std::vector<mlx::core::array>&, std::vector<mlx::core::array>&) override {
        throw std::runtime_error("Metal41MatmulPrimitive has no CPU path.");
    }

    void eval_gpu(
        const std::vector<mlx::core::array>& inputs, std::vector<mlx::core::array>& outputs) override {
        auto& s = stream();
        auto& d = mlx::core::metal::device(s.device);
        const bool need_align_128 =
            cfg_.layout == MatmulLayout::TensorInline &&
            (cfg_.dtype == MatmulDtype::Fp8 || cfg_.dtype == MatmulDtype::Fp4);
        std::vector<mlx::core::array> temps;
        const mlx::core::array a = need_align_128 ? ensure_aligned_128_gpu(inputs[0], s, d, temps) : inputs[0];
        const mlx::core::array b = need_align_128 ? ensure_aligned_128_gpu(inputs[1], s, d, temps) : inputs[1];
        auto& out = outputs[0];
        out.set_data(mlx::core::allocator::malloc(out.nbytes()));

        const int bm = effective_bm(cfg_);
        const int bn = effective_bn(cfg_);
        const int tiles_m = (m_ + bm - 1) / bm;
        const int tiles_n = (n_ + bn - 1) / bn;
        const int swizzle_log = cfg_.swizzle_log;
        const int grid_y = swizzle_log > 0 ? ((tiles_m + (1 << swizzle_log) - 1) >> swizzle_log) : tiles_m;
        const int grid_x = swizzle_log > 0 ? (tiles_n << swizzle_log) : tiles_n;
        const MatmulParams params{m_, n_, k_, tiles_m, tiles_n, swizzle_log};

        const std::string kname = matmul_kernel_name(cfg_);
        auto* kernel = get_metal41_kernel(
            d, "vf_metal41_" + kname, kname, [&] { return matmul_kernel_source(cfg_); });
        const size_t req_threads = static_cast<size_t>(cfg_.num_sg * 32);
        if (kernel->maxTotalThreadsPerThreadgroup() < req_threads) {
            throw std::runtime_error("Metal 4.1 kernel threadgroup limit is below launch size.");
        }
        auto& encoder = mlx::core::metal::get_command_encoder(s);
        for (const auto& t : temps) {
            encoder.add_temporary(t);
        }
        encoder.set_compute_pipeline_state(kernel);
        encoder.set_input_array(a, 0);
        encoder.set_input_array(b, 1);
        encoder.set_output_array(out, 2);
        encoder.set_bytes(params, 3);
        encoder.dispatch_threadgroups(
            MTL::Size(grid_x, grid_y, 1), MTL::Size(req_threads, 1, 1));
    }

    DEFINE_NAME(Metal41NAXMatmul)

    std::vector<mlx::core::Shape> output_shapes(const std::vector<mlx::core::array>&) override {
        return {{m_, n_}};
    }

    bool is_equivalent(const mlx::core::Primitive& other) const override {
        const auto& rhs = static_cast<const Metal41MatmulPrimitive&>(other);
        return cfg_.dtype == rhs.cfg_.dtype && cfg_.layout == rhs.cfg_.layout &&
               cfg_.bk == rhs.cfg_.bk && cfg_.num_sg == rhs.cfg_.num_sg &&
               effective_bm(cfg_) == effective_bm(rhs.cfg_) &&
               effective_bn(cfg_) == effective_bn(rhs.cfg_) &&
               cfg_.swizzle_log == rhs.cfg_.swizzle_log &&
               m_ == rhs.m_ && n_ == rhs.n_ && k_ == rhs.k_;
    }

private:
    MatmulConfig cfg_;
    int m_;
    int n_;
    int k_;
};

} // namespace metal41

// True when the active Metal GPU supports Apple11 (MTLGPUFamilyApple11 = 1011)
// and reports 1 to 20 GPU cores.
inline bool is_small_apple11_gpu(mlx::core::Device device = mlx::core::Device::gpu) noexcept {
    if (device != mlx::core::Device::gpu) {
        return false;
    }
    static const bool matched = []() noexcept -> bool {
        try {
            if (!mlx::core::metal::is_available() || !mlx::core::metal::is_nax_available()) {
                return false;
            }
            auto* mtl_dev = mlx::core::metal::device(mlx::core::Device::gpu).mtl_device();
            if (!metal41::apple11_gpu_family_supported(mtl_dev)) {
                return false;
            }
            const int32_t cores = device_gpu_cores();
            return cores > 0 && cores <= 20;
        } catch (...) {
            return false;
        }
    }();
    return matched;
}

// True when the active Metal GPU is Apple11 (MTLGPUFamilyApple11 = 1011) and
// the driver compiles MTLLanguageVersion4_1 (0x40001) at runtime.
// Set VESPERFORGE_APPLE11_NAX=0 to disable for A/B runs.
inline bool apple11_nax_available() noexcept {
    static const bool available = []() noexcept -> bool {
        try {
            if (const auto* value = std::getenv("VESPERFORGE_APPLE11_NAX")) {
                if (std::string_view(value) == "0") {
                    return false;
                }
            }
            if (!mlx::core::metal::is_available() || !mlx::core::metal::is_nax_available()) {
                return false;
            }
            auto* device = mlx::core::metal::device(mlx::core::Device::gpu).mtl_device();
            return metal41::apple11_gpu_family_supported(device) &&
                   metal41::metal41_language_supported(device);
        } catch (...) {
            return false;
        }
    }();
    return available;
}

namespace metal41 {

inline mlx::core::array matmul(
    const mlx::core::array& a, const mlx::core::array& b, const MatmulConfig& cfg,
    mlx::core::StreamOrDevice s = {}) {
    (void)matmul_dtype_tag(cfg.dtype);
    (void)matmul_layout_tag(cfg.layout);
    if (cfg.num_sg != 1 && cfg.num_sg != 4) {
        throw std::invalid_argument("metal41::matmul supports 1 or 4 simdgroups only.");
    }
    if (cfg.swizzle_log < 0 || cfg.swizzle_log > 4) {
        throw std::invalid_argument("metal41::matmul swizzle_log must be in [0, 4].");
    }
    if (cfg.bm < 0 || cfg.bn < 0) {
        throw std::invalid_argument("metal41::matmul BM and BN must be non-negative.");
    }
    const int bm = effective_bm(cfg);
    const int bn = effective_bn(cfg);
    if ((bm != 32 && bm != 64 && bm != 128) || (bn != 32 && bn != 64 && bn != 128)) {
        throw std::invalid_argument("metal41::matmul supports BM/BN of 32, 64, or 128 only.");
    }
    if (cfg.layout == MatmulLayout::TgSram) {
        const int def_tile = cfg.num_sg == 4 ? 64 : 32;
        if (cfg.bk != 32 && cfg.bk != 64) {
            throw std::invalid_argument("metal41::matmul TgSram supports BK=32 or BK=64 only.");
        }
        if (bm != def_tile || bn != def_tile) {
            throw std::invalid_argument("metal41::matmul TgSram requires default BM/BN tile size.");
        }
    } else if (cfg.bk != 32 && cfg.bk != 64 && cfg.bk != 128) {
        throw std::invalid_argument("metal41::matmul tensor_inline supports BK=32, 64, or 128 only.");
    }
    auto stream = mlx::core::to_stream(s);
    if (stream.device != mlx::core::Device::gpu) {
        throw std::invalid_argument("metal41::matmul requires a GPU stream.");
    }
    if (a.ndim() != 2 || b.ndim() != 2) {
        throw std::invalid_argument("metal41::matmul requires 2D inputs A[M, K] and B[N, K].");
    }
    const auto expected_dtype = cfg.dtype == MatmulDtype::Int8 ? mlx::core::int8 : mlx::core::uint8;
    if (a.dtype() != expected_dtype || b.dtype() != expected_dtype) {
        throw std::invalid_argument("metal41::matmul input dtype mismatch.");
    }
    const int m = a.shape(0);
    const int n = b.shape(0);
    const int k_bytes = a.shape(1);
    const int k = cfg.dtype == MatmulDtype::Fp4 ? k_bytes * 2 : k_bytes;
    const int k_b = cfg.dtype == MatmulDtype::Fp4 ? b.shape(1) * 2 : b.shape(1);
    if (k != k_b || m <= 0 || n <= 0 || k <= 0) {
        throw std::invalid_argument("metal41::matmul shape mismatch.");
    }
    const bool is_fp_packed = cfg.dtype == MatmulDtype::Fp8 || cfg.dtype == MatmulDtype::Fp4;
    if (cfg.layout == MatmulLayout::TensorInline) {
        if (k % cfg.bk != 0 || m % bm != 0 || n % bn != 0) {
            throw std::invalid_argument("metal41::matmul tensor_inline requires aligned M, N, K.");
        }
        if (is_fp_packed && (k_bytes % 128 != 0)) {
            throw std::invalid_argument(
                "metal41::matmul tensor_inline requires 128-byte aligned row stride for FP8 and FP4.");
        }
    }
    if (!apple11_nax_available()) {
        throw std::runtime_error("Apple11 Metal 4.1 NAX is not available on this device.");
    }

    auto ac = mlx::core::contiguous(a, false, stream);
    auto bc = mlx::core::contiguous(b, false, stream);
    const auto out_dtype =
        (cfg.dtype == MatmulDtype::Int8 || cfg.dtype == MatmulDtype::Uint8) ? mlx::core::int32
                                                                           : mlx::core::float32;
    return mlx::core::array(
        {m, n}, out_dtype,
        std::make_shared<Metal41MatmulPrimitive>(stream, cfg, m, n, k), {ac, bc});
}

// Metal 4.0 tensor_inline INT8 matmul2d hardware ruler via vf::metal_kernel,
// matching metal41::matmul (TensorInline) for side-by-side MSL 4.0 vs 4.1 comparison.
inline mlx::core::array matmul_m40_int8_inline(
    const mlx::core::array& a, const mlx::core::array& b, int bm, int bn, int bk, int swizzle_log,
    mlx::core::StreamOrDevice s = {}) {
    if ((bm != 32 && bm != 64 && bm != 128) || (bn != 32 && bn != 64 && bn != 128)) {
        throw std::invalid_argument("metal41::matmul_m40_int8_inline supports BM/BN of 32, 64, or 128 only.");
    }
    if (bk != 32 && bk != 64 && bk != 128) {
        throw std::invalid_argument("metal41::matmul_m40_int8_inline supports BK of 32, 64, or 128 only.");
    }
    if (swizzle_log < 0 || swizzle_log > 4) {
        throw std::invalid_argument("metal41::matmul_m40_int8_inline swizzle_log must be in [0, 4].");
    }
    auto stream = mlx::core::to_stream(s);
    if (stream.device != mlx::core::Device::gpu) {
        throw std::invalid_argument("metal41::matmul_m40_int8_inline requires a GPU stream.");
    }
    if (a.ndim() != 2 || b.ndim() != 2) {
        throw std::invalid_argument("metal41::matmul_m40_int8_inline requires 2D inputs A[M, K] and B[N, K].");
    }
    if (a.dtype() != mlx::core::int8 || b.dtype() != mlx::core::int8) {
        throw std::invalid_argument("metal41::matmul_m40_int8_inline requires int8 inputs.");
    }
    const int m = a.shape(0);
    const int n = b.shape(0);
    const int k = a.shape(1);
    if (k != b.shape(1) || m <= 0 || n <= 0 || k <= 0) {
        throw std::invalid_argument("metal41::matmul_m40_int8_inline shape mismatch.");
    }
    if (m % bm != 0 || n % bn != 0 || k % bk != 0) {
        throw std::invalid_argument("metal41::matmul_m40_int8_inline requires aligned M, N, K.");
    }
    if (!mlx::core::metal::is_nax_available()) {
        throw std::runtime_error("Metal 4 NAX is not available on this device.");
    }

    static constexpr auto m40_header = R"metal(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
)metal";
    static constexpr auto m40_source = R"metal(
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using i8_tensor_t = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;
    using out_tensor_t = metal::tensor<device int32_t, extents_t, metal::tensor_inline>;

    const int M = params[0];
    const int N = params[1];
    const int K = params[2];
    const int tiles_m = params[3];
    const int tiles_n = params[4];
    const int swz = params[5];

    const int gx = int(threadgroup_position_in_grid.x);
    const int gy = int(threadgroup_position_in_grid.y);
    const int tile_m = swz > 0 ? ((gy << swz) + (gx & ((1 << swz) - 1))) : gy;
    const int tile_n = swz > 0 ? (gx >> swz) : gx;
    if (tile_m >= tiles_m || tile_n >= tiles_n) {
        return;
    }

    const int m0 = tile_m * BM;
    const int n0 = tile_n * BN;

    i8_tensor_t tA((device int8_t*)a, extents_t(K, M), strides_t{1, K});
    i8_tensor_t tB((device int8_t*)b, extents_t(K, N), strides_t{1, K});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;

    auto a_slice = [&](int k0) { return tA.template slice<BK, BM>(k0, m0); };
    auto b_slice = [&](int k0) { return tB.template slice<BK, BN>(k0, n0); };
    using a_t = decltype(a_slice(0));
    using b_t = decltype(b_slice(0));

    auto cT = op.template get_destination_cooperative_tensor<a_t, b_t, int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        cT[i] = 0;
    }

    for (int k0 = 0; k0 < K; k0 += BK) {
        auto a_tile = a_slice(k0);
        auto b_tile = b_slice(k0);
        op.run(a_tile, b_tile, cT);
    }

    out_tensor_t tD((device int32_t*)out, extents_t(N, M), strides_t{1, N});
    auto d_tile = tD.template slice<BN, BM>(n0, m0);
    cT.store(d_tile);
)metal";
    static const auto k_m40 = vf::metal_kernel(
        "vf_m40_mm_i8_inline", {"a", "b", "params"}, {"out"}, m40_source, m40_header, true);

    auto ac = mlx::core::contiguous(a, false, stream);
    auto bc = mlx::core::contiguous(b, false, stream);
    constexpr int threads = 128;
    const int tiles_m = m / bm;
    const int tiles_n = n / bn;
    const int grid_y = swizzle_log > 0 ? ((tiles_m + (1 << swizzle_log) - 1) >> swizzle_log) : tiles_m;
    const int grid_x = (swizzle_log > 0 ? (tiles_n << swizzle_log) : tiles_n) * threads;
    const mlx::core::array params({m, n, k, tiles_m, tiles_n, swizzle_log}, mlx::core::int32);
    return k_m40(
        {ac, bc, params}, {{m, n}}, {mlx::core::int32}, {grid_x, grid_y, 1}, {threads, 1, 1},
        {{"BM", bm}, {"BN", bn}, {"BK", bk}}, std::nullopt, false, stream)[0];
}

// Production Apple11 Metal 4.1 NAX W8A8-FP8 kernels.
// Both kernels use 0 KB threadgroup memory (`tensor_inline`), require 128-byte aligned
// base offsets and `K % 128 == 0` row strides, and use overlap-clamped edge tiles.

struct Fp8ScaledConfig {
    int bm = 64;
    int bn = 128;
    int bk = 128;
    int swizzle_log = 1;
    bool has_bias = false;
    mlx::core::Dtype out_dtype = mlx::core::bfloat16;
};

struct Fp8Block128Config {
    int bm = 64;
    int bn = 64;
    int bk = 128;
    int swizzle_log = 1;
    bool has_bias = false;
    mlx::core::Dtype out_dtype = mlx::core::bfloat16;
};

struct Fp8MatmulParams {
    int M;
    int N;
    int K;
    int tiles_m;
    int tiles_n;
    int swizzle_log;
    int k_blocks;
};

inline const char* fp8_out_dtype_tag(mlx::core::Dtype dt) {
    if (dt == mlx::core::float32) return "f32";
    if (dt == mlx::core::bfloat16) return "bf16";
    if (dt == mlx::core::float16) return "f16";
    throw std::invalid_argument("metal41 FP8 output dtype must be float32, bfloat16, or float16.");
}

inline const char* fp8_out_metal_type(mlx::core::Dtype dt) {
    if (dt == mlx::core::float32) return "float";
    if (dt == mlx::core::bfloat16) return "bfloat";
    if (dt == mlx::core::float16) return "half";
    throw std::invalid_argument("metal41 FP8 output dtype must be float32, bfloat16, or float16.");
}

inline std::string fp8_scaled_kernel_name(const Fp8ScaledConfig& cfg) {
    return std::string("vf_m41_fp8_scaled_") + fp8_out_dtype_tag(cfg.out_dtype) +
           "_bm" + std::to_string(cfg.bm) + "_bn" + std::to_string(cfg.bn) +
           "_bk" + std::to_string(cfg.bk) + "_swz" + std::to_string(cfg.swizzle_log) +
           (cfg.has_bias ? "_bias" : "_nobias");
}

inline std::string fp8_block128_kernel_name(const Fp8Block128Config& cfg) {
    return std::string("vf_m41_fp8_blk128_") + fp8_out_dtype_tag(cfg.out_dtype) +
           "_bm" + std::to_string(cfg.bm) + "_bn" + std::to_string(cfg.bn) +
           "_bk" + std::to_string(cfg.bk) + "_swz" + std::to_string(cfg.swizzle_log) +
           (cfg.has_bias ? "_bias" : "_nobias");
}

inline std::string fp8_scaled_kernel_source(const Fp8ScaledConfig& cfg) {
    const std::string name = fp8_scaled_kernel_name(cfg);
    const std::string out_t = fp8_out_metal_type(cfg.out_dtype);

    std::string src;
    src += "#include <metal_stdlib>\n";
    src += "#include <metal_tensor>\n";
    src += "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n";
    src += "using namespace metal;\n";
    src += "struct Fp8MatmulParams { int M; int N; int K; int tiles_m; int tiles_n; int swizzle_log; int k_blocks; };\n";
    src += "kernel void " + name + "(\n";
    src += "    const device uint8_t* a [[buffer(0)]],\n";
    src += "    const device float* x_scale [[buffer(1)]],\n";
    src += "    const device uint8_t* b [[buffer(2)]],\n";
    src += "    const device float* w_scale [[buffer(3)]],\n";
    src += "    const device float* bias [[buffer(4)]],\n";
    src += "    device " + out_t + "* out [[buffer(5)]],\n";
    src += "    constant Fp8MatmulParams& p [[buffer(6)]],\n";
    src += "    uint2 tgid [[threadgroup_position_in_grid]]) {\n";
    src += "    #pragma clang fp contract(off)\n";
    src += "    constexpr int BM = " + std::to_string(cfg.bm) + ";\n";
    src += "    constexpr int BN = " + std::to_string(cfg.bn) + ";\n";
    src += "    constexpr int BK = " + std::to_string(cfg.bk) + ";\n";
    if (cfg.swizzle_log > 0) {
        src += "    const int gx = int(tgid.x);\n";
        src += "    const int gy = int(tgid.y);\n";
        src += "    const int tile_m = (gy << p.swizzle_log) + (gx & ((1 << p.swizzle_log) - 1));\n";
        src += "    const int tile_n = gx >> p.swizzle_log;\n";
    } else {
        src += "    const int tile_m = int(tgid.y);\n";
        src += "    const int tile_n = int(tgid.x);\n";
    }
    src += "    if (tile_m >= p.tiles_m || tile_n >= p.tiles_n) return;\n";
    src += "    const int orig_m0 = tile_m * BM;\n";
    src += "    const int orig_n0 = tile_n * BN;\n";
    src += "    const int m0 = (orig_m0 + BM <= p.M) ? orig_m0 : (p.M - BM);\n";
    src += "    const int n0 = (orig_n0 + BN <= p.N) ? orig_n0 : (p.N - BN);\n";
    src += "    const bool interior = (m0 == orig_m0) && (n0 == orig_n0);\n";
    src += "    using extents_t = metal::dextents<int32_t, 2>;\n";
    src += "    using strides_t = metal::array<int32_t, 2>;\n";
    src += "    using fp8_tensor_t = metal::tensor<device metal::metal_fp8_e4m3_format, extents_t, metal::tensor_inline>;\n";
    src += "    using out_tensor_t = metal::tensor<device " + out_t + ", extents_t, metal::tensor_inline>;\n";
    src += "    fp8_tensor_t tA((device uint8_t*)a, extents_t(p.K, p.M), strides_t{1, p.K});\n";
    src += "    fp8_tensor_t tB((device uint8_t*)b, extents_t(p.K, p.N), strides_t{1, p.K});\n";
    src += "    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(\n";
    src += "        BM, BN, BK, false, true, false,\n";
    src += "        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n";
    src += "    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;\n";
    src += "    auto a_slice = [&](int k0) { return tA.template slice<BK, BM>(k0, m0); };\n";
    src += "    auto b_slice = [&](int k0) { return tB.template slice<BK, BN>(k0, n0); };\n";
    src += "    using a_t = decltype(a_slice(0));\n";
    src += "    using b_t = decltype(b_slice(0));\n";
    src += "    auto cT = op.template get_destination_cooperative_tensor<a_t, b_t, float>();\n";
    src += "    #pragma clang loop unroll(full)\n";
    src += "    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {\n";
    src += "        cT[i] = 0.0f;\n";
    src += "    }\n";
    src += "    for (int k0 = 0; k0 < p.K; k0 += BK) {\n";
    src += "        auto a_tile = a_slice(k0);\n";
    src += "        auto b_tile = b_slice(k0);\n";
    src += "        op.run(a_tile, b_tile, cT);\n";
    src += "    }\n";
    src += "    if (interior) {\n";
    src += "        auto dT = op.template get_destination_cooperative_tensor<a_t, b_t, " + out_t + ">();\n";
    src += "        #pragma clang loop unroll(full)\n";
    src += "        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {\n";
    src += "            if (cT.is_valid_element(i)) {\n";
    src += "                const auto idx = cT.get_multidimensional_index(i);\n";
    src += "                const int gm = m0 + int(idx[1]);\n";
    src += "                const int gn = n0 + int(idx[0]);\n";
    src += "                float v = (cT[i] * x_scale[gm]) * w_scale[gn];\n";
    if (cfg.has_bias) {
        src += "                v += bias[gn];\n";
    }
    src += "                dT[i] = " + out_t + "(v);\n";
    src += "            }\n";
    src += "        }\n";
    src += "        out_tensor_t tD(out, extents_t(p.N, p.M), strides_t{1, p.N});\n";
    src += "        auto d_tile = tD.template slice<BN, BM>(n0, m0);\n";
    src += "        dT.store(d_tile);\n";
    src += "    } else {\n";
    src += "        #pragma clang loop unroll(full)\n";
    src += "        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {\n";
    src += "            if (cT.is_valid_element(i)) {\n";
    src += "                const auto idx = cT.get_multidimensional_index(i);\n";
    src += "                const int gm = m0 + int(idx[1]);\n";
    src += "                const int gn = n0 + int(idx[0]);\n";
    src += "                if (gm >= orig_m0 && gn >= orig_n0 && gm < p.M && gn < p.N) {\n";
    src += "                    float v = (cT[i] * x_scale[gm]) * w_scale[gn];\n";
    if (cfg.has_bias) {
        src += "                    v += bias[gn];\n";
    }
    src += "                    out[int64_t(gm) * p.N + gn] = " + out_t + "(v);\n";
    src += "                }\n";
    src += "            }\n";
    src += "        }\n";
    src += "    }\n";
    src += "}\n";
    return src;
}

inline std::string fp8_block128_kernel_source(const Fp8Block128Config& cfg) {
    const std::string name = fp8_block128_kernel_name(cfg);
    const std::string out_t = fp8_out_metal_type(cfg.out_dtype);

    std::string src;
    src += "#include <metal_stdlib>\n";
    src += "#include <metal_tensor>\n";
    src += "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n";
    src += "using namespace metal;\n";
    src += "struct Fp8MatmulParams { int M; int N; int K; int tiles_m; int tiles_n; int swizzle_log; int k_blocks; };\n";
    src += "kernel void " + name + "(\n";
    src += "    const device uint8_t* a [[buffer(0)]],\n";
    src += "    const device float* x_scale [[buffer(1)]],\n";
    src += "    const device uint8_t* b [[buffer(2)]],\n";
    src += "    const device float* w_scale [[buffer(3)]],\n";
    src += "    const device float* bias [[buffer(4)]],\n";
    src += "    device " + out_t + "* out [[buffer(5)]],\n";
    src += "    constant Fp8MatmulParams& p [[buffer(6)]],\n";
    src += "    uint2 tgid [[threadgroup_position_in_grid]]) {\n";
    src += "    #pragma clang fp contract(off)\n";
    src += "    constexpr int BM = " + std::to_string(cfg.bm) + ";\n";
    src += "    constexpr int BN = " + std::to_string(cfg.bn) + ";\n";
    src += "    constexpr int BK = " + std::to_string(cfg.bk) + ";\n";
    if (cfg.swizzle_log > 0) {
        src += "    const int gx = int(tgid.x);\n";
        src += "    const int gy = int(tgid.y);\n";
        src += "    const int tile_m = (gy << p.swizzle_log) + (gx & ((1 << p.swizzle_log) - 1));\n";
        src += "    const int tile_n = gx >> p.swizzle_log;\n";
    } else {
        src += "    const int tile_m = int(tgid.y);\n";
        src += "    const int tile_n = int(tgid.x);\n";
    }
    src += "    if (tile_m >= p.tiles_m || tile_n >= p.tiles_n) return;\n";
    src += "    const int orig_m0 = tile_m * BM;\n";
    src += "    const int orig_n0 = tile_n * BN;\n";
    src += "    const int m0 = (orig_m0 + BM <= p.M) ? orig_m0 : (p.M - BM);\n";
    src += "    const int n0 = (orig_n0 + BN <= p.N) ? orig_n0 : (p.N - BN);\n";
    src += "    const bool interior = (m0 == orig_m0) && (n0 == orig_n0);\n";
    src += "    using extents_t = metal::dextents<int32_t, 2>;\n";
    src += "    using strides_t = metal::array<int32_t, 2>;\n";
    src += "    using fp8_tensor_t = metal::tensor<device metal::metal_fp8_e4m3_format, extents_t, metal::tensor_inline>;\n";
    src += "    using out_tensor_t = metal::tensor<device " + out_t + ", extents_t, metal::tensor_inline>;\n";
    src += "    fp8_tensor_t tA((device uint8_t*)a, extents_t(p.K, p.M), strides_t{1, p.K});\n";
    src += "    fp8_tensor_t tB((device uint8_t*)b, extents_t(p.K, p.N), strides_t{1, p.K});\n";
    // Dual-accumulator 64x64x128 uses mode::multiply to avoid zeroing cT_blk each K block
    // while keeping total accumulator VGPRs <= 64 per thread (32 cT_blk + 32 acc).
    src += "    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(\n";
    src += "        BM, BN, BK, false, true, false,\n";
    src += "        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);\n";
    src += "    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;\n";
    src += "    auto a_slice = [&](int k0) { return tA.template slice<BK, BM>(k0, m0); };\n";
    src += "    auto b_slice = [&](int k0) { return tB.template slice<BK, BN>(k0, n0); };\n";
    src += "    using a_t = decltype(a_slice(0));\n";
    src += "    using b_t = decltype(b_slice(0));\n";
    src += "    auto acc = op.template get_destination_cooperative_tensor<a_t, b_t, float>();\n";
    src += "    auto cT_blk = op.template get_destination_cooperative_tensor<a_t, b_t, float>();\n";
    src += "    #pragma clang loop unroll(full)\n";
    src += "    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {\n";
    src += "        acc[i] = 0.0f;\n";
    src += "    }\n";
    src += "    for (int kb = 0; kb < p.k_blocks; ++kb) {\n";
    src += "        const int k0 = kb * BK;\n";
    src += "        auto a_tile = a_slice(k0);\n";
    src += "        auto b_tile = b_slice(k0);\n";
    src += "        op.run(a_tile, b_tile, cT_blk);\n";
    src += "        #pragma clang loop unroll(full)\n";
    src += "        for (uint16_t i = 0; i < cT_blk.get_capacity(); ++i) {\n";
    src += "            if (cT_blk.is_valid_element(i)) {\n";
    src += "                const auto idx = cT_blk.get_multidimensional_index(i);\n";
    src += "                const int gm = m0 + int(idx[1]);\n";
    src += "                const int gn = n0 + int(idx[0]);\n";
    src += "                const float s = x_scale[int64_t(gm) * p.k_blocks + kb] *\n";
    src += "                                w_scale[int64_t(gn >> 7) * p.k_blocks + kb];\n";
    src += "                acc[i] = metal::fma(cT_blk[i], s, acc[i]);\n";
    src += "            }\n";
    src += "        }\n";
    src += "    }\n";
    src += "    if (interior) {\n";
    src += "        auto dT = op.template get_destination_cooperative_tensor<a_t, b_t, " + out_t + ">();\n";
    src += "        #pragma clang loop unroll(full)\n";
    src += "        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {\n";
    src += "            if (acc.is_valid_element(i)) {\n";
    src += "                float v = acc[i];\n";
    if (cfg.has_bias) {
        src += "                const auto idx = acc.get_multidimensional_index(i);\n";
        src += "                v += bias[n0 + int(idx[0])];\n";
    }
    src += "                dT[i] = " + out_t + "(v);\n";
    src += "            }\n";
    src += "        }\n";
    src += "        out_tensor_t tD(out, extents_t(p.N, p.M), strides_t{1, p.N});\n";
    src += "        auto d_tile = tD.template slice<BN, BM>(n0, m0);\n";
    src += "        dT.store(d_tile);\n";
    src += "    } else {\n";
    src += "        #pragma clang loop unroll(full)\n";
    src += "        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {\n";
    src += "            if (acc.is_valid_element(i)) {\n";
    src += "                const auto idx = acc.get_multidimensional_index(i);\n";
    src += "                const int gm = m0 + int(idx[1]);\n";
    src += "                const int gn = n0 + int(idx[0]);\n";
    src += "                if (gm >= orig_m0 && gn >= orig_n0 && gm < p.M && gn < p.N) {\n";
    src += "                    float v = acc[i];\n";
    if (cfg.has_bias) {
        src += "                    v += bias[gn];\n";
    }
    src += "                    out[int64_t(gm) * p.N + gn] = " + out_t + "(v);\n";
    src += "                }\n";
    src += "            }\n";
    src += "        }\n";
    src += "    }\n";
    src += "}\n";
    return src;
}

class Metal41Fp8ScaledPrimitive : public mlx::core::Primitive {
public:
    Metal41Fp8ScaledPrimitive(mlx::core::Stream stream, Fp8ScaledConfig cfg, int m, int n, int k)
        : mlx::core::Primitive(stream), cfg_(cfg), m_(m), n_(n), k_(k) {}

    void eval_cpu(
        const std::vector<mlx::core::array>&, std::vector<mlx::core::array>&) override {
        throw std::runtime_error("Metal41Fp8ScaledPrimitive has no CPU path.");
    }

    void eval_gpu(
        const std::vector<mlx::core::array>& inputs, std::vector<mlx::core::array>& outputs) override {
        auto& s = stream();
        auto& d = mlx::core::metal::device(s.device);
        std::vector<mlx::core::array> temps;
        const mlx::core::array a_in = ensure_aligned_128_gpu(inputs[0], s, d, temps);
        const mlx::core::array b_in = ensure_aligned_128_gpu(inputs[2], s, d, temps);
        auto& out = outputs[0];
        out.set_data(mlx::core::allocator::malloc(out.nbytes()));

        const int tiles_m = (m_ + cfg_.bm - 1) / cfg_.bm;
        const int tiles_n = (n_ + cfg_.bn - 1) / cfg_.bn;
        const int swz = cfg_.swizzle_log;
        const int grid_y = swz > 0 ? ((tiles_m + (1 << swz) - 1) >> swz) : tiles_m;
        const int grid_x = swz > 0 ? (tiles_n << swz) : tiles_n;
        const Fp8MatmulParams params{m_, n_, k_, tiles_m, tiles_n, swz, k_ / 128};

        const std::string kname = fp8_scaled_kernel_name(cfg_);
        auto* kernel = get_metal41_kernel(
            d, "vf_metal41_" + kname, kname, [&] { return fp8_scaled_kernel_source(cfg_); });
        constexpr size_t req_threads = 128;
        if (kernel->maxTotalThreadsPerThreadgroup() < req_threads) {
            throw std::runtime_error("Metal 4.1 FP8 kernel threadgroup limit is below launch size.");
        }
        auto& encoder = mlx::core::metal::get_command_encoder(s);
        for (const auto& t : temps) {
            encoder.add_temporary(t);
        }
        encoder.set_compute_pipeline_state(kernel);
        encoder.set_input_array(a_in, 0);
        encoder.set_input_array(inputs[1], 1);
        encoder.set_input_array(b_in, 2);
        encoder.set_input_array(inputs[3], 3);
        encoder.set_input_array(inputs[4], 4);
        encoder.set_output_array(out, 5);
        encoder.set_bytes(params, 6);
        encoder.dispatch_threadgroups(
            MTL::Size(grid_x, grid_y, 1), MTL::Size(req_threads, 1, 1));
    }

    DEFINE_NAME(Metal41NAXFp8Scaled)

    std::vector<mlx::core::Shape> output_shapes(const std::vector<mlx::core::array>&) override {
        return {{m_, n_}};
    }

    bool is_equivalent(const mlx::core::Primitive& other) const override {
        const auto& rhs = static_cast<const Metal41Fp8ScaledPrimitive&>(other);
        return cfg_.bm == rhs.cfg_.bm && cfg_.bn == rhs.cfg_.bn && cfg_.bk == rhs.cfg_.bk &&
               cfg_.swizzle_log == rhs.cfg_.swizzle_log && cfg_.has_bias == rhs.cfg_.has_bias &&
               cfg_.out_dtype == rhs.cfg_.out_dtype && m_ == rhs.m_ && n_ == rhs.n_ && k_ == rhs.k_;
    }

private:
    Fp8ScaledConfig cfg_;
    int m_;
    int n_;
    int k_;
};

class Metal41Fp8Block128Primitive : public mlx::core::Primitive {
public:
    Metal41Fp8Block128Primitive(mlx::core::Stream stream, Fp8Block128Config cfg, int m, int n, int k)
        : mlx::core::Primitive(stream), cfg_(cfg), m_(m), n_(n), k_(k) {}

    void eval_cpu(
        const std::vector<mlx::core::array>&, std::vector<mlx::core::array>&) override {
        throw std::runtime_error("Metal41Fp8Block128Primitive has no CPU path.");
    }

    void eval_gpu(
        const std::vector<mlx::core::array>& inputs, std::vector<mlx::core::array>& outputs) override {
        auto& s = stream();
        auto& d = mlx::core::metal::device(s.device);
        std::vector<mlx::core::array> temps;
        const mlx::core::array a_in = ensure_aligned_128_gpu(inputs[0], s, d, temps);
        const mlx::core::array b_in = ensure_aligned_128_gpu(inputs[2], s, d, temps);
        auto& out = outputs[0];
        out.set_data(mlx::core::allocator::malloc(out.nbytes()));

        const int tiles_m = (m_ + cfg_.bm - 1) / cfg_.bm;
        const int tiles_n = (n_ + cfg_.bn - 1) / cfg_.bn;
        const int swz = cfg_.swizzle_log;
        const int grid_y = swz > 0 ? ((tiles_m + (1 << swz) - 1) >> swz) : tiles_m;
        const int grid_x = swz > 0 ? (tiles_n << swz) : tiles_n;
        const Fp8MatmulParams params{m_, n_, k_, tiles_m, tiles_n, swz, k_ / 128};

        const std::string kname = fp8_block128_kernel_name(cfg_);
        auto* kernel = get_metal41_kernel(
            d, "vf_metal41_" + kname, kname, [&] { return fp8_block128_kernel_source(cfg_); });
        constexpr size_t req_threads = 128;
        if (kernel->maxTotalThreadsPerThreadgroup() < req_threads) {
            throw std::runtime_error("Metal 4.1 FP8 block128 kernel threadgroup limit is below launch size.");
        }
        auto& encoder = mlx::core::metal::get_command_encoder(s);
        for (const auto& t : temps) {
            encoder.add_temporary(t);
        }
        encoder.set_compute_pipeline_state(kernel);
        encoder.set_input_array(a_in, 0);
        encoder.set_input_array(inputs[1], 1);
        encoder.set_input_array(b_in, 2);
        encoder.set_input_array(inputs[3], 3);
        encoder.set_input_array(inputs[4], 4);
        encoder.set_output_array(out, 5);
        encoder.set_bytes(params, 6);
        encoder.dispatch_threadgroups(
            MTL::Size(grid_x, grid_y, 1), MTL::Size(req_threads, 1, 1));
    }

    DEFINE_NAME(Metal41NAXFp8Block128)

    std::vector<mlx::core::Shape> output_shapes(const std::vector<mlx::core::array>&) override {
        return {{m_, n_}};
    }

    bool is_equivalent(const mlx::core::Primitive& other) const override {
        const auto& rhs = static_cast<const Metal41Fp8Block128Primitive&>(other);
        return cfg_.bm == rhs.cfg_.bm && cfg_.bn == rhs.cfg_.bn && cfg_.bk == rhs.cfg_.bk &&
               cfg_.swizzle_log == rhs.cfg_.swizzle_log && cfg_.has_bias == rhs.cfg_.has_bias &&
               cfg_.out_dtype == rhs.cfg_.out_dtype && m_ == rhs.m_ && n_ == rhs.n_ && k_ == rhs.k_;
    }

private:
    Fp8Block128Config cfg_;
    int m_;
    int n_;
    int k_;
};

inline mlx::core::array matmul_fp8_scaled(
    const mlx::core::array& a_u8, const mlx::core::array& x_scale,
    const mlx::core::array& b_u8, const mlx::core::array& w_scale,
    const std::optional<mlx::core::array>& bias, mlx::core::Dtype out_dtype,
    int swizzle_log = -1, mlx::core::StreamOrDevice s = {}) {
    (void)fp8_out_dtype_tag(out_dtype);
    if (swizzle_log != -1 && (swizzle_log < 0 || swizzle_log > 4)) {
        throw std::invalid_argument("metal41::matmul_fp8_scaled swizzle_log must be -1 or in [0, 4].");
    }
    auto stream = mlx::core::to_stream(s);
    if (stream.device != mlx::core::Device::gpu) {
        throw std::invalid_argument("metal41::matmul_fp8_scaled requires a GPU stream.");
    }
    if (a_u8.ndim() != 2 || b_u8.ndim() != 2 || a_u8.dtype() != mlx::core::uint8 || b_u8.dtype() != mlx::core::uint8) {
        throw std::invalid_argument("metal41::matmul_fp8_scaled requires 2D uint8 inputs A[M, K] and B[N, K].");
    }
    const int m = a_u8.shape(0);
    const int k = a_u8.shape(1);
    const int n = b_u8.shape(0);
    if (k != b_u8.shape(1) || m < 64 || n < 64 || k <= 0 || (k % 128) != 0) {
        throw std::invalid_argument(
            "metal41::matmul_fp8_scaled requires M >= 64, N >= 64, and K > 0 divisible by 128.");
    }
    if (int64_t(m) * k > std::numeric_limits<int32_t>::max() ||
        int64_t(n) * k > std::numeric_limits<int32_t>::max() ||
        int64_t(m) * n > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("metal41::matmul_fp8_scaled matrix element count exceeds INT32_MAX.");
    }
    if (x_scale.ndim() != 1 || x_scale.shape(0) != m || x_scale.dtype() != mlx::core::float32) {
        throw std::invalid_argument("metal41::matmul_fp8_scaled requires float32 x_scale[M].");
    }
    if (w_scale.ndim() != 1 || w_scale.shape(0) != n || w_scale.dtype() != mlx::core::float32) {
        throw std::invalid_argument("metal41::matmul_fp8_scaled requires float32 w_scale[N].");
    }
    if (bias.has_value()) {
        if (bias->ndim() != 1 || bias->shape(0) != n ||
            (bias->dtype() != mlx::core::float32 && bias->dtype() != mlx::core::bfloat16 &&
             bias->dtype() != mlx::core::float16)) {
            throw std::invalid_argument("metal41::matmul_fp8_scaled bias must be 1D float[N].");
        }
    }
    if (!apple11_nax_available()) {
        throw std::runtime_error("Apple11 Metal 4.1 NAX is not available on this device.");
    }

    auto ac = mlx::core::contiguous(a_u8, false, stream);
    auto bc = mlx::core::contiguous(b_u8, false, stream);
    auto xs = mlx::core::contiguous(x_scale, false, stream);
    auto ws = mlx::core::contiguous(w_scale, false, stream);
    mlx::core::array bias_c = bias.has_value()
        ? mlx::core::contiguous(
              bias->dtype() == mlx::core::float32 ? *bias : mlx::core::astype(*bias, mlx::core::float32, stream),
              false, stream)
        : mlx::core::zeros({1}, mlx::core::float32, stream);

    const int bn = n >= 128 ? 128 : 64;
    const int tiles_m = (m + 63) / 64;
    const int tiles_n = (n + bn - 1) / bn;
    const int eff_swz = swizzle_log >= 0 ? swizzle_log : ((k >= 16384 && tiles_n >= 12) ? 0 : (tiles_m >= 2 ? 1 : 0));
    const Fp8ScaledConfig cfg{64, bn, 128, eff_swz, bias.has_value(), out_dtype};
    return mlx::core::array(
        {m, n}, out_dtype,
        std::make_shared<Metal41Fp8ScaledPrimitive>(stream, cfg, m, n, k),
        {ac, xs, bc, ws, bias_c});
}

inline mlx::core::array matmul_fp8_block128(
    const mlx::core::array& a_u8, const mlx::core::array& x_scale,
    const mlx::core::array& b_u8, const mlx::core::array& w_scale,
    const std::optional<mlx::core::array>& bias, mlx::core::Dtype out_dtype,
    int swizzle_log = -1, mlx::core::StreamOrDevice s = {}) {
    (void)fp8_out_dtype_tag(out_dtype);
    if (swizzle_log != -1 && (swizzle_log < 0 || swizzle_log > 4)) {
        throw std::invalid_argument("metal41::matmul_fp8_block128 swizzle_log must be -1 or in [0, 4].");
    }
    auto stream = mlx::core::to_stream(s);
    if (stream.device != mlx::core::Device::gpu) {
        throw std::invalid_argument("metal41::matmul_fp8_block128 requires a GPU stream.");
    }
    if (a_u8.ndim() != 2 || b_u8.ndim() != 2 || a_u8.dtype() != mlx::core::uint8 || b_u8.dtype() != mlx::core::uint8) {
        throw std::invalid_argument("metal41::matmul_fp8_block128 requires 2D uint8 inputs A[M, K] and B[N, K].");
    }
    const int m = a_u8.shape(0);
    const int k = a_u8.shape(1);
    const int n = b_u8.shape(0);
    if (k != b_u8.shape(1) || m < 64 || n < 64 || k <= 0 || (k % 128) != 0) {
        throw std::invalid_argument(
            "metal41::matmul_fp8_block128 requires M >= 64, N >= 64, and K > 0 divisible by 128.");
    }
    if (int64_t(m) * k > std::numeric_limits<int32_t>::max() ||
        int64_t(n) * k > std::numeric_limits<int32_t>::max() ||
        int64_t(m) * n > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("metal41::matmul_fp8_block128 matrix element count exceeds INT32_MAX.");
    }
    const int k_blocks = k / 128;
    const int n_blocks = (n + 127) / 128;
    if (x_scale.ndim() != 2 || x_scale.shape(0) != m || x_scale.shape(1) != k_blocks ||
        x_scale.dtype() != mlx::core::float32) {
        throw std::invalid_argument("metal41::matmul_fp8_block128 requires float32 x_scale[M, K/128].");
    }
    if (w_scale.ndim() != 2 || w_scale.shape(0) != n_blocks || w_scale.shape(1) != k_blocks ||
        w_scale.dtype() != mlx::core::float32) {
        throw std::invalid_argument(
            "metal41::matmul_fp8_block128 requires float32 w_scale[ceil(N/128), K/128].");
    }
    if (bias.has_value()) {
        if (bias->ndim() != 1 || bias->shape(0) != n ||
            (bias->dtype() != mlx::core::float32 && bias->dtype() != mlx::core::bfloat16 &&
             bias->dtype() != mlx::core::float16)) {
            throw std::invalid_argument("metal41::matmul_fp8_block128 bias must be 1D float[N].");
        }
    }
    if (!apple11_nax_available()) {
        throw std::runtime_error("Apple11 Metal 4.1 NAX is not available on this device.");
    }

    auto ac = mlx::core::contiguous(a_u8, false, stream);
    auto bc = mlx::core::contiguous(b_u8, false, stream);
    auto xs = mlx::core::contiguous(x_scale, false, stream);
    auto ws = mlx::core::contiguous(w_scale, false, stream);
    mlx::core::array bias_c = bias.has_value()
        ? mlx::core::contiguous(
              bias->dtype() == mlx::core::float32 ? *bias : mlx::core::astype(*bias, mlx::core::float32, stream),
              false, stream)
        : mlx::core::zeros({1}, mlx::core::float32, stream);

    const int tiles_m = (m + 63) / 64;
    const int eff_swz = swizzle_log >= 0 ? swizzle_log : (tiles_m >= 2 ? 1 : 0);
    const Fp8Block128Config cfg{64, 64, 128, eff_swz, bias.has_value(), out_dtype};
    return mlx::core::array(
        {m, n}, out_dtype,
        std::make_shared<Metal41Fp8Block128Primitive>(stream, cfg, m, n, k),
        {ac, xs, bc, ws, bias_c});
}

// Production Apple11 Metal 4.1 NAX W4A4 MXFP4 (G=32) kernel.
// Uses 0 KB threadgroup memory (`tensor_inline`), requires 128-byte aligned base
// offsets and `K % 256 == 0` row stride (`K / 2` packed bytes divisible by 128),
// and dual-accumulator 64x64x32 tiles (`mode::multiply`) to stay within 64 VGPRs/thread.

struct Mxfp4Block32Config {
    int bm = 64;
    int bn = 64;
    int bk = 32;
    int swizzle_log = 1;
    bool has_bias = false;
    mlx::core::Dtype out_dtype = mlx::core::bfloat16;
};

struct Mxfp4MatmulParams {
    int M;
    int N;
    int K;
    int tiles_m;
    int tiles_n;
    int swizzle_log;
    int k_blocks;
};

inline std::string mxfp4_block32_kernel_name(const Mxfp4Block32Config& cfg) {
    return std::string("vf_m41_mxfp4_g32_") + fp8_out_dtype_tag(cfg.out_dtype) +
           "_bm" + std::to_string(cfg.bm) + "_bn" + std::to_string(cfg.bn) +
           "_bk" + std::to_string(cfg.bk) + "_swz" + std::to_string(cfg.swizzle_log) +
           (cfg.has_bias ? "_bias" : "_nobias");
}

inline std::string mxfp4_block32_kernel_source(const Mxfp4Block32Config& cfg) {
    const std::string name = mxfp4_block32_kernel_name(cfg);
    const std::string out_t = fp8_out_metal_type(cfg.out_dtype);

    std::string src;
    src += "#include <metal_stdlib>\n";
    src += "#include <metal_tensor>\n";
    src += "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n";
    src += "using namespace metal;\n";
    src += "inline float vf_fma_e8m0_pair(float dot, uint ex, uint ew, float acc) {\n";
    src += "    if (ex == 0xFFu || ew == 0xFFu) return NAN;\n";
    src += "    if (dot == 0.0f) return acc;\n";
    src += "    const int biased = int(ex) + int(ew) - 127;\n";
    src += "    if (biased >= 1 && biased <= 254) {\n";
    src += "        return metal::fma(dot, as_type<float>(uint(biased) << 23), acc);\n";
    src += "    }\n";
    src += "    if (biased > 254) {\n";
    src += "        if (biased > 270) return acc + (dot > 0.0f ? INFINITY : -INFINITY);\n";
    src += "        const float pre = dot * as_type<float>(uint(biased - 127) << 23);\n";
    src += "        return metal::fma(pre, as_type<float>(254u << 23), acc);\n";
    src += "    }\n";
    src += "    if (biased <= -16) return acc;\n";
    src += "    const float pre = dot * as_type<float>(uint(biased + 16) << 23);\n";
    src += "    return metal::fma(pre, as_type<float>(111u << 23), acc);\n";
    src += "}\n";
    src += "struct Mxfp4MatmulParams { int M; int N; int K; int tiles_m; int tiles_n; int swizzle_log; int k_blocks; };\n";
    src += "kernel void " + name + "(\n";
    src += "    const device uint8_t* a [[buffer(0)]],\n";
    src += "    const device uint8_t* x_scale [[buffer(1)]],\n";
    src += "    const device uint8_t* b [[buffer(2)]],\n";
    src += "    const device uint8_t* w_scale [[buffer(3)]],\n";
    src += "    const device float* bias [[buffer(4)]],\n";
    src += "    device " + out_t + "* out [[buffer(5)]],\n";
    src += "    constant Mxfp4MatmulParams& p [[buffer(6)]],\n";
    src += "    uint2 tgid [[threadgroup_position_in_grid]]) {\n";
    src += "    #pragma clang fp contract(off)\n";
    src += "    constexpr int BM = " + std::to_string(cfg.bm) + ";\n";
    src += "    constexpr int BN = " + std::to_string(cfg.bn) + ";\n";
    src += "    constexpr int BK = " + std::to_string(cfg.bk) + ";\n";
    if (cfg.swizzle_log > 0) {
        src += "    const int gx = int(tgid.x);\n";
        src += "    const int gy = int(tgid.y);\n";
        src += "    const int tile_m = (gy << p.swizzle_log) + (gx & ((1 << p.swizzle_log) - 1));\n";
        src += "    const int tile_n = gx >> p.swizzle_log;\n";
    } else {
        src += "    const int tile_m = int(tgid.y);\n";
        src += "    const int tile_n = int(tgid.x);\n";
    }
    src += "    if (tile_m >= p.tiles_m || tile_n >= p.tiles_n) return;\n";
    src += "    const int orig_m0 = tile_m * BM;\n";
    src += "    const int orig_n0 = tile_n * BN;\n";
    src += "    const int m0 = (orig_m0 + BM <= p.M) ? orig_m0 : (p.M - BM);\n";
    src += "    const int n0 = (orig_n0 + BN <= p.N) ? orig_n0 : (p.N - BN);\n";
    src += "    const bool interior = (m0 == orig_m0) && (n0 == orig_n0);\n";
    src += "    using extents_t = metal::dextents<int32_t, 2>;\n";
    src += "    using strides_t = metal::array<int32_t, 2>;\n";
    src += "    using fp4_tensor_t = metal::tensor<device metal::metal_fp4_e2m1_format, extents_t, metal::tensor_inline>;\n";
    src += "    using out_tensor_t = metal::tensor<device " + out_t + ", extents_t, metal::tensor_inline>;\n";
    src += "    fp4_tensor_t tA((device uint8_t*)a, extents_t(p.K, p.M), strides_t{1, p.K});\n";
    src += "    fp4_tensor_t tB((device uint8_t*)b, extents_t(p.K, p.N), strides_t{1, p.K});\n";
    src += "    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(\n";
    src += "        BM, BN, BK, false, true, false,\n";
    src += "        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);\n";
    src += "    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;\n";
    src += "    auto a_slice = [&](int k0) { return tA.template slice<BK, BM>(k0, m0); };\n";
    src += "    auto b_slice = [&](int k0) { return tB.template slice<BK, BN>(k0, n0); };\n";
    src += "    using a_t = decltype(a_slice(0));\n";
    src += "    using b_t = decltype(b_slice(0));\n";
    src += "    auto acc = op.template get_destination_cooperative_tensor<a_t, b_t, float>();\n";
    src += "    auto cT_blk = op.template get_destination_cooperative_tensor<a_t, b_t, float>();\n";
    src += "    #pragma clang loop unroll(full)\n";
    src += "    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {\n";
    src += "        acc[i] = 0.0f;\n";
    src += "    }\n";
    src += "    for (int kb = 0; kb < p.k_blocks; ++kb) {\n";
    src += "        const int k0 = kb * BK;\n";
    src += "        auto a_tile = a_slice(k0);\n";
    src += "        auto b_tile = b_slice(k0);\n";
    src += "        op.run(a_tile, b_tile, cT_blk);\n";
    src += "        #pragma clang loop unroll(full)\n";
    src += "        for (uint16_t i = 0; i < cT_blk.get_capacity(); ++i) {\n";
    src += "            if (cT_blk.is_valid_element(i)) {\n";
    src += "                const auto idx = cT_blk.get_multidimensional_index(i);\n";
    src += "                const int gm = m0 + int(idx[1]);\n";
    src += "                const int gn = n0 + int(idx[0]);\n";
    src += "                const uint ex = uint(x_scale[int64_t(gm) * p.k_blocks + kb]);\n";
    src += "                const uint ew = uint(w_scale[int64_t(gn) * p.k_blocks + kb]);\n";
    src += "                acc[i] = vf_fma_e8m0_pair(cT_blk[i], ex, ew, acc[i]);\n";
    src += "            }\n";
    src += "        }\n";
    src += "    }\n";
    src += "    if (interior) {\n";
    src += "        auto dT = op.template get_destination_cooperative_tensor<a_t, b_t, " + out_t + ">();\n";
    src += "        #pragma clang loop unroll(full)\n";
    src += "        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {\n";
    src += "            if (acc.is_valid_element(i)) {\n";
    src += "                float v = acc[i];\n";
    if (cfg.has_bias) {
        src += "                const auto idx = acc.get_multidimensional_index(i);\n";
        src += "                v += bias[n0 + int(idx[0])];\n";
    }
    src += "                dT[i] = " + out_t + "(v);\n";
    src += "            }\n";
    src += "        }\n";
    src += "        out_tensor_t tD(out, extents_t(p.N, p.M), strides_t{1, p.N});\n";
    src += "        auto d_tile = tD.template slice<BN, BM>(n0, m0);\n";
    src += "        dT.store(d_tile);\n";
    src += "    } else {\n";
    src += "        #pragma clang loop unroll(full)\n";
    src += "        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {\n";
    src += "            if (acc.is_valid_element(i)) {\n";
    src += "                const auto idx = acc.get_multidimensional_index(i);\n";
    src += "                const int gm = m0 + int(idx[1]);\n";
    src += "                const int gn = n0 + int(idx[0]);\n";
    src += "                if (gm >= orig_m0 && gn >= orig_n0 && gm < p.M && gn < p.N) {\n";
    src += "                    float v = acc[i];\n";
    if (cfg.has_bias) {
        src += "                    v += bias[gn];\n";
    }
    src += "                    out[int64_t(gm) * p.N + gn] = " + out_t + "(v);\n";
    src += "                }\n";
    src += "            }\n";
    src += "        }\n";
    src += "    }\n";
    src += "}\n";
    return src;
}

class Metal41Mxfp4Block32Primitive : public mlx::core::Primitive {
public:
    Metal41Mxfp4Block32Primitive(mlx::core::Stream stream, Mxfp4Block32Config cfg, int m, int n, int k)
        : mlx::core::Primitive(stream), cfg_(cfg), m_(m), n_(n), k_(k) {}

    void eval_cpu(
        const std::vector<mlx::core::array>&, std::vector<mlx::core::array>&) override {
        throw std::runtime_error("Metal41Mxfp4Block32Primitive has no CPU path.");
    }

    void eval_gpu(
        const std::vector<mlx::core::array>& inputs, std::vector<mlx::core::array>& outputs) override {
        auto& s = stream();
        auto& d = mlx::core::metal::device(s.device);
        std::vector<mlx::core::array> temps;
        const mlx::core::array a_in = ensure_aligned_128_gpu(inputs[0], s, d, temps);
        const mlx::core::array b_in = ensure_aligned_128_gpu(inputs[2], s, d, temps);
        auto& out = outputs[0];
        out.set_data(mlx::core::allocator::malloc(out.nbytes()));

        const int tiles_m = (m_ + cfg_.bm - 1) / cfg_.bm;
        const int tiles_n = (n_ + cfg_.bn - 1) / cfg_.bn;
        const int swz = cfg_.swizzle_log;
        const int grid_y = swz > 0 ? ((tiles_m + (1 << swz) - 1) >> swz) : tiles_m;
        const int grid_x = swz > 0 ? (tiles_n << swz) : tiles_n;
        const Mxfp4MatmulParams params{m_, n_, k_, tiles_m, tiles_n, swz, k_ / 32};

        const std::string kname = mxfp4_block32_kernel_name(cfg_);
        auto* kernel = get_metal41_kernel(
            d, "vf_metal41_" + kname, kname, [&] { return mxfp4_block32_kernel_source(cfg_); });
        constexpr size_t req_threads = 128;
        if (kernel->maxTotalThreadsPerThreadgroup() < req_threads) {
            throw std::runtime_error("Metal 4.1 MXFP4 kernel threadgroup limit is below launch size.");
        }
        auto& encoder = mlx::core::metal::get_command_encoder(s);
        for (const auto& t : temps) {
            encoder.add_temporary(t);
        }
        encoder.set_compute_pipeline_state(kernel);
        encoder.set_input_array(a_in, 0);
        encoder.set_input_array(inputs[1], 1);
        encoder.set_input_array(b_in, 2);
        encoder.set_input_array(inputs[3], 3);
        encoder.set_input_array(inputs[4], 4);
        encoder.set_output_array(out, 5);
        encoder.set_bytes(params, 6);
        encoder.dispatch_threadgroups(
            MTL::Size(grid_x, grid_y, 1), MTL::Size(req_threads, 1, 1));
    }

    DEFINE_NAME(Metal41NAXMxfp4Block32)

    std::vector<mlx::core::Shape> output_shapes(const std::vector<mlx::core::array>&) override {
        return {{m_, n_}};
    }

    bool is_equivalent(const mlx::core::Primitive& other) const override {
        const auto& rhs = static_cast<const Metal41Mxfp4Block32Primitive&>(other);
        return cfg_.bm == rhs.cfg_.bm && cfg_.bn == rhs.cfg_.bn && cfg_.bk == rhs.cfg_.bk &&
               cfg_.swizzle_log == rhs.cfg_.swizzle_log && cfg_.has_bias == rhs.cfg_.has_bias &&
               cfg_.out_dtype == rhs.cfg_.out_dtype && m_ == rhs.m_ && n_ == rhs.n_ && k_ == rhs.k_;
    }

private:
    Mxfp4Block32Config cfg_;
    int m_;
    int n_;
    int k_;
};

inline mlx::core::array matmul_mxfp4_block32(
    const mlx::core::array& a_u8, const mlx::core::array& x_scale,
    const mlx::core::array& b_u8, const mlx::core::array& w_scale,
    const std::optional<mlx::core::array>& bias, mlx::core::Dtype out_dtype,
    int swizzle_log = -1, mlx::core::StreamOrDevice s = {}) {
    (void)fp8_out_dtype_tag(out_dtype);
    if (swizzle_log != -1 && (swizzle_log < 0 || swizzle_log > 4)) {
        throw std::invalid_argument("metal41::matmul_mxfp4_block32 swizzle_log must be -1 or in [0, 4].");
    }
    auto stream = mlx::core::to_stream(s);
    if (stream.device != mlx::core::Device::gpu) {
        throw std::invalid_argument("metal41::matmul_mxfp4_block32 requires a GPU stream.");
    }
    if (a_u8.ndim() != 2 || b_u8.ndim() != 2 || a_u8.dtype() != mlx::core::uint8 || b_u8.dtype() != mlx::core::uint8) {
        throw std::invalid_argument("metal41::matmul_mxfp4_block32 requires 2D packed uint8 A[M, K/2] and B[N, K/2].");
    }
    const int m = a_u8.shape(0);
    const int k_bytes = a_u8.shape(1);
    const int n = b_u8.shape(0);
    if (k_bytes != b_u8.shape(1) || m < 64 || n < 64 || k_bytes <= 0 || (k_bytes % 128) != 0) {
        throw std::invalid_argument(
            "metal41::matmul_mxfp4_block32 requires M >= 64, N >= 64, and K > 0 divisible by 256.");
    }
    if (k_bytes > std::numeric_limits<int32_t>::max() / 2) {
        throw std::invalid_argument("metal41::matmul_mxfp4_block32 K exceeds INT32_MAX.");
    }
    const int k = k_bytes * 2;
    if (int64_t(m) * k > std::numeric_limits<int32_t>::max() ||
        int64_t(n) * k > std::numeric_limits<int32_t>::max() ||
        int64_t(m) * n > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("metal41::matmul_mxfp4_block32 matrix element count exceeds INT32_MAX.");
    }
    const int k_blocks = k / 32;
    if (x_scale.ndim() != 2 || x_scale.shape(0) != m || x_scale.shape(1) != k_blocks ||
        x_scale.dtype() != mlx::core::uint8) {
        throw std::invalid_argument("metal41::matmul_mxfp4_block32 requires uint8 E8M0 x_scale[M, K/32].");
    }
    if (w_scale.ndim() != 2 || w_scale.shape(0) != n || w_scale.shape(1) != k_blocks ||
        w_scale.dtype() != mlx::core::uint8) {
        throw std::invalid_argument("metal41::matmul_mxfp4_block32 requires uint8 E8M0 w_scale[N, K/32].");
    }
    if (bias.has_value()) {
        if (bias->ndim() != 1 || bias->shape(0) != n ||
            (bias->dtype() != mlx::core::float32 && bias->dtype() != mlx::core::bfloat16 &&
             bias->dtype() != mlx::core::float16)) {
            throw std::invalid_argument("metal41::matmul_mxfp4_block32 bias must be 1D float[N].");
        }
    }
    if (!apple11_nax_available()) {
        throw std::runtime_error("Apple11 Metal 4.1 NAX is not available on this device.");
    }

    auto ac = mlx::core::contiguous(a_u8, false, stream);
    auto bc = mlx::core::contiguous(b_u8, false, stream);
    auto xs = mlx::core::contiguous(x_scale, false, stream);
    auto ws = mlx::core::contiguous(w_scale, false, stream);
    mlx::core::array bias_c = bias.has_value()
        ? mlx::core::contiguous(
              bias->dtype() == mlx::core::float32 ? *bias : mlx::core::astype(*bias, mlx::core::float32, stream),
              false, stream)
        : mlx::core::zeros({1}, mlx::core::float32, stream);

    const int tiles_m = (m + 63) / 64;
    const int eff_swz = swizzle_log >= 0 ? swizzle_log : (tiles_m >= 2 ? 1 : 0);
    const Mxfp4Block32Config cfg{64, 64, 32, eff_swz, bias.has_value(), out_dtype};
    return mlx::core::array(
        {m, n}, out_dtype,
        std::make_shared<Metal41Mxfp4Block32Primitive>(stream, cfg, m, n, k),
        {ac, xs, bc, ws, bias_c});
}

} // namespace metal41
} // namespace vf
