#include "stream_sync.hpp"
#include "image_projection.hpp"
#include "metal41_nax.hpp"
#include "metal_kernel.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vf::image_proj {

namespace {

// Set VESPERFORGE_W8A8_REF=1 to select the stock MLX float32 reference path
// in linear_w8a8 for A/B numerical parity checks.
bool w8a8_ref_enabled() {
    const char* v = std::getenv("VESPERFORGE_W8A8_REF");
    return v && v[0] == '1' && v[1] == '\0';
}

// Set VESPERFORGE_APPLE11_NAX=0 to disable the Apple11 Metal 4.1 TG-SRAM path
// for A/B runs against the Metal 4.0 tensor_inline path.
bool apple11_w8a8_enabled() noexcept {
    if (const char* v = std::getenv("VESPERFORGE_APPLE11_NAX"); v && std::string_view(v) == "0") {
        return false;
    }
    return vf::apple11_nax_available();
}

inline constexpr auto metal3_header = R"metal(
#include <metal_stdlib>
using namespace metal;
)metal";

inline constexpr auto metal4_nax_header = R"metal(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
)metal";

// Single-TG 256-thread 4-pass Radix-4 Conference-4 H_256 = (1/16) H_4^{\otimes 4}.
// H_4 = 1_{4x4} - 2 J_4 gives y_k = (x_0 + x_1 + x_2 + x_3) - 2 x_{3 - k}.
// Passes 0 (stride 1) and 1 (stride 4) run in registers via simd_shuffle_xor,
// followed by a bank-conflict-free padded 16x17 threadgroup transpose and
// register passes 2 (stride 16) and 3 (stride 64), scaled by 1/16.
inline constexpr auto conference_h256_source = R"metal(
    #pragma clang fp contract(off)
    const int groups = params[0];
    const int g = int(threadgroup_position_in_grid.x);
    const int row = int(threadgroup_position_in_grid.y);
    const uint tid = thread_position_in_threadgroup.x;
    const int64_t base = (int64_t(row) * groups + g) * 256;

    float v = float(x[base + tid]);

    // Pass 0 (stride 1)
    {
        const float s01 = v + simd_shuffle_xor(v, ushort(1u));
        const float sum4 = s01 + simd_shuffle_xor(s01, ushort(2u));
        const float opp = simd_shuffle_xor(v, ushort(3u));
        v = sum4 - 2.0f * opp;
    }
    // Pass 1 (stride 4)
    {
        const float s01 = v + simd_shuffle_xor(v, ushort(4u));
        const float sum4 = s01 + simd_shuffle_xor(s01, ushort(8u));
        const float opp = simd_shuffle_xor(v, ushort(12u));
        v = sum4 - 2.0f * opp;
    }

    threadgroup float buf[272];
    const uint hi = tid >> 4;
    const uint lo = tid & 15u;
    buf[hi * 17u + lo] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float u = buf[lo * 17u + hi];

    // Pass 2 (original stride 16, now stride 1 in transposed layout)
    {
        const float s01 = u + simd_shuffle_xor(u, ushort(1u));
        const float sum4 = s01 + simd_shuffle_xor(s01, ushort(2u));
        const float opp = simd_shuffle_xor(u, ushort(3u));
        u = sum4 - 2.0f * opp;
    }
    // Pass 3 (original stride 64, now stride 4 in transposed layout)
    {
        const float s01 = u + simd_shuffle_xor(u, ushort(4u));
        const float sum4 = s01 + simd_shuffle_xor(s01, ushort(8u));
        const float opp = simd_shuffle_xor(u, ushort(12u));
        u = (sum4 - 2.0f * opp) * 0.0625f;
    }

    buf[lo * 17u + hi] = u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    out[base + tid] = buf[hi * 17u + lo];
)metal";

// Single-TG 512-thread (2 parallel H_256 subgroups) per-row Conference-4 H_256
// rotation + row absmax reduction + symmetric int8 quantization in [-127, 127].
// For groups <= 32 (K <= 8192), ITERS is a compile-time constant <= 16 so
// `saved[ITERS]` stays in registers (1R+1W DRAM, zero stack spill).
inline constexpr auto rotate_quantize_h256_reg_source = R"metal(
    #pragma clang fp contract(off)
#ifdef VF_ADALN
    constexpr int wings = 4;
#else
    constexpr int wings = 2;
#endif
    constexpr int simdgroups = wings * 8;
    const int groups = params[0];
    const int row = int(threadgroup_position_in_grid.x);
    const uint tid = thread_position_in_threadgroup.x;
    const uint wing = tid >> 8;
    const uint ltid = tid & 255u;
    const uint hi = ltid >> 4;
    const uint lo = ltid & 15u;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int64_t row_base = int64_t(row) * int64_t(groups) * 256;

#ifdef VF_ADALN
    const uint width = uint(groups) * 256u;
    float squares = 0.0f;
    for (uint base = tid * 4u; base < width; base += 4096u) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4u; ++i) {
            const float xi = float(x[row_base + base + i]);
            squares = metal::fma(xi, xi, squares);
        }
    }
    const float sg_squares = simd_sum(squares);
    threadgroup float sums[32];
    if (lane == 0u) {
        sums[sg] = sg_squares;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sum = simd_sum(sums[lane]);
    const float inverse_rms = metal::precise::rsqrt(sum / float(width) + eps);
#endif

    threadgroup float buf[wings][272];
    threadgroup float tg_max[simdgroups];
    float saved[ITERS];
    float local_amax = 0.0f;
    bool local_nonfinite = false;

    #pragma clang loop unroll(full)
    for (int it = 0; it < ITERS; ++it) {
        const int g = int(wing) + it * wings;
        const bool valid = (g < groups);
        const int col = g * 256 + int(ltid);
#if defined(VF_SWIGLU)
        float v = 0.0f;
        if (valid) {
            const IN_T g = gate[row_base + col];
            const auto sy = 1 / (1 + metal::precise::exp(metal::abs(g)));
            const IN_T sig = (g < IN_T(0)) ? sy : (IN_T(1) - sy);
            const IN_T silu_g = g * sig;
            const IN_T prod = silu_g * up[row_base + col];
            v = float(OUT_T(prod));
        }
#elif defined(VF_MUL_GATE)
        float v = 0.0f;
        if (valid) {
            const IN_T prod = IN_T(float(attn[row_base + col]) * float(sig_gate[row_base + col]));
            v = float(OUT_T(prod));
        }
#else
        float v = valid ? float(x[row_base + col]) : 0.0f;
#ifdef VF_ADALN
        if (valid) {
            const float normed = (v * inverse_rms) * weight[col];
            v = float(OUT_T(float(gain[col]) * normed + float(shift[col])));
        }
#endif
#endif
        if (valid && !isfinite(v)) {
            local_nonfinite = true;
        }

        // Pass 0 (stride 1)
        {
            const float s01 = v + simd_shuffle_xor(v, ushort(1u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(2u));
            const float opp = simd_shuffle_xor(v, ushort(3u));
            v = sum4 - 2.0f * opp;
        }
        // Pass 1 (stride 4)
        {
            const float s01 = v + simd_shuffle_xor(v, ushort(4u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(8u));
            const float opp = simd_shuffle_xor(v, ushort(12u));
            v = sum4 - 2.0f * opp;
        }

        buf[wing][hi * 17u + lo] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float u = buf[wing][lo * 17u + hi];

        // Pass 2 (original stride 16)
        {
            const float s01 = u + simd_shuffle_xor(u, ushort(1u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(2u));
            const float opp = simd_shuffle_xor(u, ushort(3u));
            u = sum4 - 2.0f * opp;
        }
        // Pass 3 (original stride 64)
        {
            const float s01 = u + simd_shuffle_xor(u, ushort(4u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(8u));
            const float opp = simd_shuffle_xor(u, ushort(12u));
            u = (sum4 - 2.0f * opp) * 0.0625f;
        }

        // Bijection: only this thread read buf[wing][lo * 17u + hi].
        buf[wing][lo * 17u + hi] = u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float out_v = buf[wing][hi * 17u + lo];
        if (valid) {
            saved[it] = out_v;
            if (!isfinite(out_v)) {
                local_nonfinite = true;
            } else {
                local_amax = fmax(local_amax, fabs(out_v));
            }
        }
    }

    const float sg_max = simd_max(local_amax);
    const bool sg_nf = simd_any(local_nonfinite);
    if (lane == 0u) {
        tg_max[sg] = sg_nf ? INFINITY : sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float amax = 0.0f;
    #pragma clang loop unroll(full)
    for (int s = 0; s < simdgroups; ++s) {
        amax = fmax(amax, tg_max[s]);
    }
    const bool row_nonfinite = !isfinite(amax);
    const float scale = row_nonfinite ? NAN : fmax(amax / 127.0f, 1e-12f);
    const float inv_scale = row_nonfinite ? 0.0f : (1.0f / scale);

    #pragma clang loop unroll(full)
    for (int it = 0; it < ITERS; ++it) {
        const int g = int(wing) + it * wings;
        if (g < groups) {
            const float qf = row_nonfinite ? 0.0f : clamp(rint(saved[it] * inv_scale), -127.0f, 127.0f);
            out_q[row_base + int64_t(g) * 256 + ltid] = int8_t(int(qf));
        }
    }
    if (tid == 0u) {
        out_scale[row] = scale;
    }
)metal";

// Two-pass 512-thread per-row Conference-4 H_256 rotation + symmetric int8
// quantization for wide rows (groups > 32, K > 8192 such as 9728 / 16384).
// Avoids thread-local register/stack arrays while keeping each 16-32 KiB row
// resident in L1/L2 cache across the two passes.
inline constexpr auto rotate_quantize_h256_twopass_source = R"metal(
    #pragma clang fp contract(off)
    const int groups = params[0];
    const int row = int(threadgroup_position_in_grid.x);
    const uint tid = thread_position_in_threadgroup.x;
    const uint wing = tid >> 8;
    const uint ltid = tid & 255u;
    const uint hi = ltid >> 4;
    const uint lo = ltid & 15u;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int64_t row_base = int64_t(row) * int64_t(groups) * 256;
    const int iters = (groups + 1) >> 1;

    threadgroup float buf[2][272];
    threadgroup float tg_max[16];
    float local_amax = 0.0f;
    bool local_nonfinite = false;

    // Pass 1: find exact row absmax across all H_256 blocks
    for (int it = 0; it < iters; ++it) {
        const int g = int(wing) + (it << 1);
        const bool valid = (g < groups);
        const int64_t idx = row_base + int64_t(g) * 256 + ltid;
#if defined(VF_SWIGLU)
        float v = 0.0f;
        if (valid) {
            const IN_T g = gate[idx];
            const auto sy = 1 / (1 + metal::precise::exp(metal::abs(g)));
            const IN_T sig = (g < IN_T(0)) ? sy : (IN_T(1) - sy);
            const IN_T silu_g = g * sig;
            const IN_T prod = silu_g * up[idx];
            v = float(OUT_T(prod));
        }
#elif defined(VF_MUL_GATE)
        float v = 0.0f;
        if (valid) {
            const IN_T prod = IN_T(float(attn[idx]) * float(sig_gate[idx]));
            v = float(OUT_T(prod));
        }
#else
        float v = valid ? float(x[idx]) : 0.0f;
#endif
        if (valid && !isfinite(v)) {
            local_nonfinite = true;
        }
        {
            const float s01 = v + simd_shuffle_xor(v, ushort(1u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(2u));
            const float opp = simd_shuffle_xor(v, ushort(3u));
            v = sum4 - 2.0f * opp;
        }
        {
            const float s01 = v + simd_shuffle_xor(v, ushort(4u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(8u));
            const float opp = simd_shuffle_xor(v, ushort(12u));
            v = sum4 - 2.0f * opp;
        }
        buf[wing][hi * 17u + lo] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float u = buf[wing][lo * 17u + hi];
        {
            const float s01 = u + simd_shuffle_xor(u, ushort(1u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(2u));
            const float opp = simd_shuffle_xor(u, ushort(3u));
            u = sum4 - 2.0f * opp;
        }
        {
            const float s01 = u + simd_shuffle_xor(u, ushort(4u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(8u));
            const float opp = simd_shuffle_xor(u, ushort(12u));
            u = (sum4 - 2.0f * opp) * 0.0625f;
        }
        if (valid) {
            if (!isfinite(u)) {
                local_nonfinite = true;
            } else {
                local_amax = fmax(local_amax, fabs(u));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float sg_max = simd_max(local_amax);
    const bool sg_nf = simd_any(local_nonfinite);
    if (lane == 0u) {
        tg_max[sg] = sg_nf ? INFINITY : sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float amax = 0.0f;
    #pragma clang loop unroll(full)
    for (int s = 0; s < 16; ++s) {
        amax = fmax(amax, tg_max[s]);
    }
    const bool row_nonfinite = !isfinite(amax);
    const float scale = row_nonfinite ? NAN : fmax(amax / 127.0f, 1e-12f);
    const float inv_scale = row_nonfinite ? 0.0f : (1.0f / scale);

    // Pass 2: rotate from warm cache, un-transpose, quantize, coalesced store
    for (int it = 0; it < iters; ++it) {
        const int g = int(wing) + (it << 1);
        const bool valid = (g < groups);
        const int64_t idx = row_base + int64_t(g) * 256 + ltid;
#if defined(VF_SWIGLU)
        float v = 0.0f;
        if (valid && !row_nonfinite) {
            const IN_T g = gate[idx];
            const auto sy = 1 / (1 + metal::precise::exp(metal::abs(g)));
            const IN_T sig = (g < IN_T(0)) ? sy : (IN_T(1) - sy);
            const IN_T silu_g = g * sig;
            const IN_T prod = silu_g * up[idx];
            v = float(OUT_T(prod));
        }
#elif defined(VF_MUL_GATE)
        float v = 0.0f;
        if (valid && !row_nonfinite) {
            const IN_T prod = IN_T(float(attn[idx]) * float(sig_gate[idx]));
            v = float(OUT_T(prod));
        }
#else
        float v = (valid && !row_nonfinite) ? float(x[idx]) : 0.0f;
#endif
        {
            const float s01 = v + simd_shuffle_xor(v, ushort(1u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(2u));
            const float opp = simd_shuffle_xor(v, ushort(3u));
            v = sum4 - 2.0f * opp;
        }
        {
            const float s01 = v + simd_shuffle_xor(v, ushort(4u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(8u));
            const float opp = simd_shuffle_xor(v, ushort(12u));
            v = sum4 - 2.0f * opp;
        }
        buf[wing][hi * 17u + lo] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float u = buf[wing][lo * 17u + hi];
        {
            const float s01 = u + simd_shuffle_xor(u, ushort(1u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(2u));
            const float opp = simd_shuffle_xor(u, ushort(3u));
            u = sum4 - 2.0f * opp;
        }
        {
            const float s01 = u + simd_shuffle_xor(u, ushort(4u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(8u));
            const float opp = simd_shuffle_xor(u, ushort(12u));
            u = (sum4 - 2.0f * opp) * 0.0625f;
        }
        buf[wing][lo * 17u + hi] = u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            const float out_v = buf[wing][hi * 17u + lo];
            const float qf = row_nonfinite ? 0.0f : clamp(rint(out_v * inv_scale), -127.0f, 127.0f);
            out_q[row_base + int64_t(g) * 256 + ltid] = int8_t(int(qf));
        }
    }
    if (tid == 0u) {
        out_scale[row] = scale;
    }
)metal";

// Metal 3 deterministic SIMD W8A8 projection kernel for M < 32, N < 32,
// and Apple GPUs without NAX.
// Accumulates exact int32 dot products across the full row K (safe up to
// K = 130,816 even for arbitrary signed int8 inputs) and scales once by
// x_scale[m] * w_scale[n] in the epilogue.
inline constexpr auto w8a8_simd_source = R"metal(
    #pragma clang fp contract(off)
    const int M = params[0];
    const int N = params[1];
    const int G = params[2];
    const int K4 = G << 6;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int m0 = int(threadgroup_position_in_grid.y) * BM_SG;
    const int n0 = (int(threadgroup_position_in_grid.x) * 4 + int(sg)) * BN_SG;
    if (m0 >= M || n0 >= N) {
        return;
    }

    const bool a_aligned4 = (uintptr_t(a) & 3u) == 0u;
    const bool b_aligned4 = (uintptr_t(b) & 3u) == 0u;
    auto load_i8x4 = [](const device int8_t* ptr, int64_t off4, bool aligned4) -> vec<int8_t, 4> {
        if (aligned4) {
            return reinterpret_cast<const device vec<int8_t, 4>*>(ptr)[off4];
        }
        const int64_t base = off4 * 4;
        return vec<int8_t, 4>(ptr[base], ptr[base + 1], ptr[base + 2], ptr[base + 3]);
    };

    int32_t acc[BM_SG][BN_SG];
    #pragma clang loop unroll(full)
    for (int rm = 0; rm < BM_SG; ++rm) {
        #pragma clang loop unroll(full)
        for (int cn = 0; cn < BN_SG; ++cn) {
            acc[rm][cn] = 0;
        }
    }

    for (int g = 0; g < G; ++g) {
        const int col4 = (g << 6) + int(lane) * 2;
        vec<int8_t, 4> xv0[BM_SG];
        vec<int8_t, 4> xv1[BM_SG];
        #pragma clang loop unroll(full)
        for (int rm = 0; rm < BM_SG; ++rm) {
            const int gm = m0 + rm;
            if (gm < M) {
                const int64_t a_off = int64_t(gm) * K4 + col4;
                xv0[rm] = load_i8x4(a, a_off, a_aligned4);
                xv1[rm] = load_i8x4(a, a_off + 1, a_aligned4);
            } else {
                xv0[rm] = vec<int8_t, 4>(0);
                xv1[rm] = vec<int8_t, 4>(0);
            }
        }

        #pragma clang loop unroll(full)
        for (int cn = 0; cn < BN_SG; ++cn) {
            const int gn = n0 + cn;
            if (gn >= N) {
                continue;
            }
            const int64_t b_off = int64_t(gn) * K4 + col4;
            const vec<int8_t, 4> wv0 = load_i8x4(b, b_off, b_aligned4);
            const vec<int8_t, 4> wv1 = load_i8x4(b, b_off + 1, b_aligned4);

            #pragma clang loop unroll(full)
            for (int rm = 0; rm < BM_SG; ++rm) {
                if (m0 + rm < M) {
                    acc[rm][cn] +=
                        int32_t(xv0[rm].x) * int32_t(wv0.x) +
                        int32_t(xv0[rm].y) * int32_t(wv0.y) +
                        int32_t(xv0[rm].z) * int32_t(wv0.z) +
                        int32_t(xv0[rm].w) * int32_t(wv0.w) +
                        int32_t(xv1[rm].x) * int32_t(wv1.x) +
                        int32_t(xv1[rm].y) * int32_t(wv1.y) +
                        int32_t(xv1[rm].z) * int32_t(wv1.z) +
                        int32_t(xv1[rm].w) * int32_t(wv1.w);
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int rm = 0; rm < BM_SG; ++rm) {
        const int gm = m0 + rm;
        const float xs = (gm < M) ? x_scale[gm] : 0.0f;
        #pragma clang loop unroll(full)
        for (int cn = 0; cn < BN_SG; ++cn) {
            const int32_t dot = simd_sum(acc[rm][cn]);
            const int gn = n0 + cn;
            if (lane == 0u && gm < M && gn < N) {
                float v = (float(dot) * xs) * w_scale[gn];
                if constexpr (HAS_BIAS) {
                    v += float(bias[gn]);
                }
                out[int64_t(gm) * N + gn] = OUT_T(v);
            }
        }
    }
)metal";

// Metal 4 NAX int8 x int8 -> int32 execution_simdgroups<4> per-row projection
// kernel for M >= BM and N >= BN (e.g. 128x64x128/256 and 64x64x128).
// Uses a single int32 cooperative accumulator across full K (true 32-bit
// hardware accumulator on Apple M5 NAX, exact up to K = 130,816 for arbitrary
// signed int8 inputs), zero intra-loop drain/barriers, overlap-clamped edge
// tiles, and cooperative store on interior tiles.
inline constexpr auto w8a8_nax_sg4_source = R"metal(
    #pragma clang fp contract(off)
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using i8_tensor_t = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;
    using out_tensor_t = metal::tensor<device OUT_T, extents_t, metal::tensor_inline>;

    const int M = params[0];
    const int N = params[1];
    const int K = params[2];
    const int tiles_m = params[3];
    const int tiles_n = params[4];
    const int swizzle_log = params[5];

    const int gx = int(threadgroup_position_in_grid.x);
    const int gy = int(threadgroup_position_in_grid.y);
    int tile_m;
    int tile_n;
    if constexpr (COMPACT_SWIZZLE) {
        const int span = 1 << swizzle_log;
        const int slab_size = tiles_n * span;
        const int linear = gy * tiles_n + gx;
        const int row_start = (linear / slab_size) << swizzle_log;
        const int local = linear % slab_size;
        const int rows = min(span, tiles_m - row_start);
        const int local_n = rows == span ? local >> swizzle_log : local / rows;
        tile_m = row_start + local - local_n * rows;
        tile_n = local_n;
    } else {
        tile_m = (gy << swizzle_log) + (gx & ((1 << swizzle_log) - 1));
        tile_n = gx >> swizzle_log;
        if (tile_m >= tiles_m || tile_n >= tiles_n) {
            return;
        }
    }

    const int orig_m0 = tile_m * BM;
    const int orig_n0 = tile_n * BN;
    const int m0 = (orig_m0 + BM <= M) ? orig_m0 : (M - BM);
    const int n0 = (orig_n0 + BN <= N) ? orig_n0 : (N - BN);
    const bool interior = (m0 == orig_m0) && (n0 == orig_n0);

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

    if (interior) {
        auto dT = op.template get_destination_cooperative_tensor<a_t, b_t, OUT_T>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto idx = cT.get_multidimensional_index(i);
                const int gm = m0 + int(idx[1]);
                const int gn = n0 + int(idx[0]);
                float v = (float(cT[i]) * x_scale[gm]) * w_scale[gn];
                if constexpr (HAS_BIAS) {
                    v += float(bias[gn]);
                }
                dT[i] = OUT_T(v);
            }
        }
        out_tensor_t tD((device OUT_T*)out, extents_t(N, M), strides_t{1, N});
        auto d_tile = tD.template slice<BN, BM>(n0, m0);
        dT.store(d_tile);
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto idx = cT.get_multidimensional_index(i);
                const int gm = m0 + int(idx[1]);
                const int gn = n0 + int(idx[0]);
                if (gm >= orig_m0 && gn >= orig_n0 && gm < M && gn < N) {
                    float v = (float(cT[i]) * x_scale[gm]) * w_scale[gn];
                    if constexpr (HAS_BIAS) {
                        v += float(bias[gn]);
                    }
                    out[int64_t(gm) * N + gn] = OUT_T(v);
                }
            }
        }
    }
)metal";

// Metal 4 NAX int8 x int8 -> int32 execution_simdgroup per-row projection
// kernel for small-M or small-N regimes (M >= 32 && N >= 32, where M < 64 or
// N < 64, e.g. prompt text encoders with M = 39..63). 1x4 simdgroups compute
// a 32x128 tile (32x32 per simdgroup) with overlap-clamped in-bounds slices.
inline constexpr auto w8a8_nax_sg1_source = R"metal(
    #pragma clang fp contract(off)
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using i8_tensor_t = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;

    constexpr int TSM = 32;
    constexpr int TSN = 32;
    constexpr int BK = 64;

    const int M = params[0];
    const int N = params[1];
    const int K = params[2];
    const int tiles_m = params[3];
    const int tiles_n = params[4];

    const int tile_m = int(threadgroup_position_in_grid.y);
    const int tile_n = int(threadgroup_position_in_grid.x);
    if (tile_m >= tiles_m || tile_n >= tiles_n) {
        return;
    }

    const int sg = int(simdgroup_index_in_threadgroup);
    const int orig_m0 = tile_m * TSM;
    const int orig_n0 = (tile_n * 4 + sg) * TSN;
    if (orig_m0 >= M || orig_n0 >= N) {
        return;
    }
    const int m0 = (orig_m0 + TSM <= M) ? orig_m0 : (M - TSM);
    const int n0 = (orig_n0 + TSN <= N) ? orig_n0 : (N - TSN);

    i8_tensor_t tA((device int8_t*)a, extents_t(K, M), strides_t{1, K});
    i8_tensor_t tB((device int8_t*)b, extents_t(K, N), strides_t{1, K});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TSM, TSN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

    auto a_slice = [&](int k0) { return tA.template slice<BK, TSM>(k0, m0); };
    auto b_slice = [&](int k0) { return tB.template slice<BK, TSN>(k0, n0); };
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

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            const auto idx = cT.get_multidimensional_index(i);
            const int gm = m0 + int(idx[1]);
            const int gn = n0 + int(idx[0]);
            if (gm >= orig_m0 && gn >= orig_n0 && gm < M && gn < N) {
                float v = (float(cT[i]) * x_scale[gm]) * w_scale[gn];
                if constexpr (HAS_BIAS) {
                    v += float(bias[gn]);
                }
                out[int64_t(gm) * N + gn] = OUT_T(v);
            }
        }
    }
)metal";

void skip_ws(std::string_view s, size_t& pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) {
        ++pos;
    }
}

bool parse_json_string(std::string_view s, size_t& pos, std::string& out) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '"') {
        return false;
    }
    ++pos;
    out.clear();
    while (pos < s.size()) {
        const char c = s[pos++];
        if (c == '"') {
            return true;
        }
        if (c == '\\') {
            if (pos >= s.size()) {
                return false;
            }
            out.push_back(s[pos++]);
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool parse_json_bool(std::string_view s, size_t& pos, bool& out) {
    skip_ws(s, pos);
    if (s.substr(pos, 4) == "true") {
        pos += 4;
        out = true;
        return true;
    }
    if (s.substr(pos, 5) == "false") {
        pos += 5;
        out = false;
        return true;
    }
    return false;
}

bool parse_json_int(std::string_view s, size_t& pos, int& out) {
    skip_ws(s, pos);
    if (pos >= s.size()) {
        return false;
    }
    bool neg = false;
    if (s[pos] == '-') {
        neg = true;
        ++pos;
    }
    if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') {
        return false;
    }
    int64_t val = 0;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
        val = val * 10 + (s[pos] - '0');
        if (val > 1000000000LL) {
            return false;
        }
        ++pos;
    }
    out = static_cast<int>(neg ? -val : val);
    return true;
}

Array h4_half_matrix() {
    static const float data[16] = {
         0.5f,  0.5f,  0.5f, -0.5f,
         0.5f,  0.5f, -0.5f,  0.5f,
         0.5f, -0.5f,  0.5f,  0.5f,
        -0.5f,  0.5f,  0.5f,  0.5f,
    };
    return Array(data, {4, 4}, mx::float32);
}

Array apply_conference_h256_stock(const Array& x_f32) {
    const int k = x_f32.shape(-1);
    const Array xf = x_f32.dtype() == mx::float32 ? x_f32 : mx::astype(x_f32, mx::float32);
    const int groups = k / 256;
    const int rows = static_cast<int>(xf.size() / static_cast<size_t>(k));
    const Array h4 = h4_half_matrix();

    Array y = mx::reshape(xf, {rows * groups, 4, 4, 4, 4});
    for (int pass = 0; pass < 4; ++pass) {
        y = mx::matmul(y, h4);
        y = mx::transpose(y, {0, 4, 1, 2, 3});
    }
    return mx::reshape(y, x_f32.shape());
}

struct W8A8M41Params {
    int M;
    int N;
    int K;
    int tiles_m;
    int tiles_n;
    int swizzle_log;
};

const char* m41_out_dtype_tag(mx::Dtype dt) {
    if (dt == mx::float32) return "f32";
    if (dt == mx::bfloat16) return "bf16";
    if (dt == mx::float16) return "f16";
    throw std::invalid_argument("Unsupported output dtype for Metal 4.1 W8A8 kernel");
}

const char* m41_out_dtype_msl(mx::Dtype dt) {
    if (dt == mx::float32) return "float";
    if (dt == mx::bfloat16) return "bfloat";
    if (dt == mx::float16) return "half";
    throw std::invalid_argument("Unsupported output dtype for Metal 4.1 W8A8 kernel");
}

std::string w8a8_m41_kernel_name(mx::Dtype out_dtype, bool has_bias) {
    return std::string("vf_w8a8_m41_tgsram_sg4_") + m41_out_dtype_tag(out_dtype) +
           (has_bias ? "_bias" : "_nobias");
}

std::string w8a8_m41_kernel_source(mx::Dtype out_dtype, bool has_bias) {
    const std::string name = w8a8_m41_kernel_name(out_dtype, has_bias);
    const std::string out_t = m41_out_dtype_msl(out_dtype);

    std::string src;
    src += "#include <metal_stdlib>\n";
    src += "#include <metal_tensor>\n";
    src += "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n";
    src += "using namespace metal;\n";
    src += "struct W8A8M41Params { int M; int N; int K; int tiles_m; int tiles_n; int swizzle_log; };\n";
    src += "kernel void " + name + "(\n";
    src += "    const device int8_t* a [[buffer(0)]],\n";
    src += "    const device float* x_scale [[buffer(1)]],\n";
    src += "    const device int8_t* b [[buffer(2)]],\n";
    src += "    const device float* w_scale [[buffer(3)]],\n";
    src += "    const device float* bias [[buffer(4)]],\n";
    src += "    device " + out_t + "* out [[buffer(5)]],\n";
    src += "    constant W8A8M41Params& p [[buffer(6)]],\n";
    src += "    uint2 tgid [[threadgroup_position_in_grid]],\n";
    src += "    uint tid [[thread_index_in_threadgroup]]) {\n";
    src += "    #pragma clang fp contract(off)\n";
    src += "    constexpr int BM = 64;\n";
    src += "    constexpr int BN = 64;\n";
    src += "    constexpr int BK = 64;\n";
    src += "    constexpr int THREADS = 128;\n";
    src += "    constexpr int ROW_VECS = BK / 4;\n";
    src += "    const int gx = int(tgid.x);\n";
    src += "    const int gy = int(tgid.y);\n";
    src += "    const int tile_m = (gy << p.swizzle_log) + (gx & ((1 << p.swizzle_log) - 1));\n";
    src += "    const int tile_n = gx >> p.swizzle_log;\n";
    src += "    if (tile_m >= p.tiles_m || tile_n >= p.tiles_n) return;\n";
    src += "    const int m0 = tile_m * BM;\n";
    src += "    const int n0 = tile_n * BN;\n";
    src += "    alignas(16) threadgroup int8_t smem_a[2][BM * BK];\n";
    src += "    alignas(16) threadgroup int8_t smem_b[2][BN * BK];\n";
    src += "    auto load_tile = [&](threadgroup int8_t* dst, const device int8_t* src_ptr,\n";
    src += "                         int row0, int max_rows, int rows, int k0) {\n";
    src += "        const bool aligned4 = ((uintptr_t(src_ptr) & 3u) == 0u) && ((p.K & 3) == 0);\n";
    src += "        const int total_vecs = rows * ROW_VECS;\n";
    src += "        for (int idx = int(tid); idx < total_vecs; idx += THREADS) {\n";
    src += "            const int r = idx / ROW_VECS;\n";
    src += "            const int c = (idx % ROW_VECS) * 4;\n";
    src += "            const int gr = row0 + r;\n";
    src += "            const int gc = k0 + c;\n";
    src += "            uint32_t v = 0;\n";
    src += "            if (gr < max_rows) {\n";
    src += "                if (aligned4 && gc + 4 <= p.K) {\n";
    src += "                    v = *(const device uint32_t*)(src_ptr + int64_t(gr) * p.K + gc);\n";
    src += "                } else {\n";
    src += "                    for (int byte_i = 0; byte_i < 4; ++byte_i) {\n";
    src += "                        if (gc + byte_i < p.K) {\n";
    src += "                            v |= uint32_t(uint8_t(src_ptr[int64_t(gr) * p.K + gc + byte_i])) << (byte_i * 8);\n";
    src += "                        }\n";
    src += "                    }\n";
    src += "                }\n";
    src += "            }\n";
    src += "            *(threadgroup uint32_t*)(dst + r * BK + c) = v;\n";
    src += "        }\n";
    src += "    };\n";
    src += "    using extents_t = metal::dextents<int32_t, 2>;\n";
    src += "    using strides_t = metal::array<int32_t, 2>;\n";
    src += "    using tg_tensor_t = metal::tensor<threadgroup int8_t, extents_t, metal::tensor_inline>;\n";
    src += "    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(\n";
    src += "        BM, BN, BK, false, true, false,\n";
    src += "        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n";
    src += "    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;\n";
    src += "    auto cT = op.template get_destination_cooperative_tensor<tg_tensor_t, tg_tensor_t, int32_t>();\n";
    src += "    #pragma clang loop unroll(full)\n";
    src += "    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {\n";
    src += "        cT[i] = 0;\n";
    src += "    }\n";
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
    src += "        tg_tensor_t tA(smem_a[cur], extents_t(BK, BM), strides_t{1, BK});\n";
    src += "        tg_tensor_t tB(smem_b[cur], extents_t(BK, BN), strides_t{1, BK});\n";
    src += "        op.run(tA, tB, cT);\n";
    src += "        if (k0 + BK < p.K) {\n";
    src += "            threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    src += "        }\n";
    src += "        cur = nxt;\n";
    src += "    }\n";
    src += "    const bool interior = (m0 + BM <= p.M) && (n0 + BN <= p.N);\n";
    src += "    if (interior) {\n";
    src += "        auto dT = op.template get_destination_cooperative_tensor<tg_tensor_t, tg_tensor_t, " + out_t + ">();\n";
    src += "        #pragma clang loop unroll(full)\n";
    src += "        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {\n";
    src += "            if (cT.is_valid_element(i)) {\n";
    src += "                const auto idx = cT.get_multidimensional_index(i);\n";
    src += "                const int gm = m0 + int(idx[1]);\n";
    src += "                const int gn = n0 + int(idx[0]);\n";
    src += "                float v = (float(cT[i]) * x_scale[gm]) * w_scale[gn];\n";
    if (has_bias) {
        src += "                v += bias[gn];\n";
    }
    src += "                dT[i] = " + out_t + "(v);\n";
    src += "            }\n";
    src += "        }\n";
    src += "        using out_tensor_t = metal::tensor<device " + out_t + ", extents_t, metal::tensor_inline>;\n";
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
    src += "                if (gm < p.M && gn < p.N) {\n";
    src += "                    float v = (float(cT[i]) * x_scale[gm]) * w_scale[gn];\n";
    if (has_bias) {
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

class Metal41W8A8Primitive : public mx::Primitive {
public:
    Metal41W8A8Primitive(mx::Stream stream, int m, int n, int k, bool has_bias, mx::Dtype out_dtype)
        : mx::Primitive(stream), m_(m), n_(n), k_(k), has_bias_(has_bias), out_dtype_(out_dtype) {}

    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
        throw std::runtime_error("Metal41W8A8Primitive has no CPU path.");
    }

    void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
        auto& s = stream();
        auto& d = mx::metal::device(s.device);
        const auto& a = inputs[0];
        const auto& x_scale = inputs[1];
        const auto& b = inputs[2];
        const auto& w_scale = inputs[3];
        const auto& bias = inputs[4];
        auto& out = outputs[0];
        out.set_data(mx::allocator::malloc(out.nbytes()));

        constexpr int bm = 64;
        constexpr int bn = 64;
        constexpr size_t threads = 128;
        const int tiles_m = (m_ + bm - 1) / bm;
        const int tiles_n = (n_ + bn - 1) / bn;
        const int swizzle_log = tiles_m >= 4 ? 2 : 0;
        const int grid_y = (tiles_m + (1 << swizzle_log) - 1) >> swizzle_log;
        const int grid_x = tiles_n << swizzle_log;
        const W8A8M41Params params{m_, n_, k_, tiles_m, tiles_n, swizzle_log};

        const std::string kname = w8a8_m41_kernel_name(out_dtype_, has_bias_);
        auto* kernel = vf::metal41::get_metal41_kernel(
            d, "vf_metal41_" + kname, kname,
            [&] { return w8a8_m41_kernel_source(out_dtype_, has_bias_); });
        if (kernel->maxTotalThreadsPerThreadgroup() < threads) {
            throw std::runtime_error("Metal 4.1 W8A8 kernel threadgroup limit is below launch size.");
        }

        auto& encoder = mx::metal::get_command_encoder(s);
        encoder.set_compute_pipeline_state(kernel);
        encoder.set_input_array(a, 0);
        encoder.set_input_array(x_scale, 1);
        encoder.set_input_array(b, 2);
        encoder.set_input_array(w_scale, 3);
        encoder.set_input_array(bias, 4);
        encoder.set_output_array(out, 5);
        encoder.set_bytes(params, 6);
        encoder.dispatch_threadgroups(MTL::Size(grid_x, grid_y, 1), MTL::Size(threads, 1, 1));
    }

    DEFINE_NAME(Metal41W8A8)

    std::vector<mx::Shape> output_shapes(const std::vector<mx::array>&) override {
        return {{m_, n_}};
    }

    bool is_equivalent(const mx::Primitive& other) const override {
        const auto& rhs = static_cast<const Metal41W8A8Primitive&>(other);
        return m_ == rhs.m_ && n_ == rhs.n_ && k_ == rhs.k_ &&
               has_bias_ == rhs.has_bias_ && out_dtype_ == rhs.out_dtype_;
    }

private:
    int m_;
    int n_;
    int k_;
    bool has_bias_;
    mx::Dtype out_dtype_;
};

Array run_w8a8_nax_m41(const Array& a_i8, const Array& x_scale_1d, const Array& b_i8,
                       const Array& w_scale_1d, const std::optional<Array>& bias,
                       mx::Dtype out_dtype, mx::StreamOrDevice s = {}) {
    auto stream = mx::to_stream(s);
    const int M = a_i8.shape(0);
    const int K = a_i8.shape(1);
    const int N = b_i8.shape(0);
    const bool has_bias = bias.has_value();

    const Array ac = mx::contiguous(a_i8, false, stream);
    const Array xsc = mx::contiguous(x_scale_1d, false, stream);
    const Array bc = mx::contiguous(b_i8, false, stream);
    const Array wsc = mx::contiguous(w_scale_1d, false, stream);
    const Array bias_f32 = has_bias
        ? (bias->dtype() == mx::float32 ? *bias : mx::astype(*bias, mx::float32, stream))
        : Array({0.0f}, {1}, mx::float32);
    const Array biasc = mx::contiguous(bias_f32, false, stream);

    return Array(
        {M, N}, out_dtype,
        std::make_shared<Metal41W8A8Primitive>(stream, M, N, K, has_bias, out_dtype),
        {ac, xsc, bc, wsc, biasc});
}

Array run_w8a8_nax(const Array& a_i8, const Array& x_scale_1d, const Array& b_i8,
                   const Array& w_scale_1d, const std::optional<Array>& bias,
                   mx::Dtype out_dtype, mx::StreamOrDevice stream = {}) {
    const int M = a_i8.shape(0);
    const int K = a_i8.shape(1);
    const int N = b_i8.shape(0);
    if (apple11_w8a8_enabled() && K > 0 && (K % 256) == 0 &&
        (out_dtype == mx::float32 || out_dtype == mx::bfloat16 || out_dtype == mx::float16)) {
        return run_w8a8_nax_m41(a_i8, x_scale_1d, b_i8, w_scale_1d, bias, out_dtype, stream);
    }
    const bool has_bias = bias.has_value();
    const Array dummy_bias({0.0f}, {1}, mx::float32);
    const Array& bias_arg = has_bias ? *bias : dummy_bias;

    if (M >= 64 && N >= 64) {
        const int bm = (M >= 128) ? 128 : 64;
        const int bn = 64;
        const int bk = (M >= 128 && K >= 8192) ? 256 : 128;
        constexpr int threads = 128;
        const int tiles_m = (M + bm - 1) / bm;
        const int tiles_n = (N + bn - 1) / bn;
        // Group eight row tiles for weight reuse without padding the last group.
        const bool compact_swizzle = M >= 4096 && M <= 4608;
        const int swizzle_log = compact_swizzle ? 3 : (tiles_m >= 4 ? 2 : 0);
        const int grid_y = compact_swizzle ? tiles_m : (tiles_m + (1 << swizzle_log) - 1) >> swizzle_log;
        const int grid_x = (compact_swizzle ? tiles_n : tiles_n << swizzle_log) * threads;

        static const auto k_nax_sg4 = vf::metal_kernel(
            "vf_w8a8_nax_sg4",
            {"a", "x_scale", "b", "w_scale", "bias", "params"},
            {"out"},
            w8a8_nax_sg4_source,
            metal4_nax_header,
            true);

        const Array params({M, N, K, tiles_m, tiles_n, swizzle_log}, mx::int32);
        return k_nax_sg4(
            {a_i8, x_scale_1d, b_i8, w_scale_1d, bias_arg, params},
            {{M, N}},
            {out_dtype},
            {grid_x, grid_y, 1},
            {threads, 1, 1},
            {{"OUT_T", out_dtype}, {"HAS_BIAS", has_bias}, {"COMPACT_SWIZZLE", compact_swizzle}, {"BM", bm}, {"BN", bn}, {"BK", bk}},
            std::nullopt,
            false,
            stream)[0];
    }

    // Small-M or small-N NAX path (M >= 32 && N >= 32, M < 64 or N < 64)
    constexpr int threads = 128;
    const int tiles_m = (M + 31) / 32;
    const int tiles_n = (N + 127) / 128;
    static const auto k_nax_sg1 = vf::metal_kernel(
        "vf_w8a8_nax_sg1",
        {"a", "x_scale", "b", "w_scale", "bias", "params"},
        {"out"},
        w8a8_nax_sg1_source,
        metal4_nax_header,
        true);

    const Array params({M, N, K, tiles_m, tiles_n}, mx::int32);
    return k_nax_sg1(
        {a_i8, x_scale_1d, b_i8, w_scale_1d, bias_arg, params},
        {{M, N}},
        {out_dtype},
        {tiles_n * threads, tiles_m, 1},
        {threads, 1, 1},
        {{"OUT_T", out_dtype}, {"HAS_BIAS", has_bias}},
        std::nullopt,
        false,
        stream)[0];
}

Array run_w8a8_simd(const Array& a_i8, const Array& x_scale_1d, const Array& b_i8,
                    const Array& w_scale_1d, const std::optional<Array>& bias,
                    mx::Dtype out_dtype, mx::StreamOrDevice stream = {}) {
    const int M = a_i8.shape(0);
    const int K = a_i8.shape(1);
    const int N = b_i8.shape(0);
    const int G = K / 256;

    Array a_aligned = mx::contiguous(a_i8, false, stream);
    if ((a_aligned.offset() % 4) != 0) {
        a_aligned = mx::copy(a_aligned, stream);
    }
    Array b_aligned = mx::contiguous(b_i8, false, stream);
    if ((b_aligned.offset() % 4) != 0) {
        b_aligned = mx::copy(b_aligned, stream);
    }

    const int bm_sg = M < 4 ? 1 : 4;
    const int bn_sg = M < 4 ? 4 : 2;
    const int tile_n = 4 * bn_sg;
    const int grid_x = ((N + tile_n - 1) / tile_n) * 128;
    const int grid_y = (M + bm_sg - 1) / bm_sg;

    static const auto k_simd = vf::metal_kernel(
        "vf_w8a8_simd_row",
        {"a", "x_scale", "b", "w_scale", "bias", "params"},
        {"out"},
        w8a8_simd_source,
        metal3_header,
        true);

    const bool has_bias = bias.has_value();
    const Array dummy_bias({0.0f}, {1}, mx::float32);
    const Array& bias_arg = has_bias ? *bias : dummy_bias;
    const Array params({M, N, G}, mx::int32);

    return k_simd(
        {a_aligned, x_scale_1d, b_aligned, w_scale_1d, bias_arg, params},
        {{M, N}},
        {out_dtype},
        {grid_x, grid_y, 1},
        {128, 1, 1},
        {{"OUT_T", out_dtype}, {"HAS_BIAS", has_bias}, {"BM_SG", bm_sg}, {"BN_SG", bn_sg}},
        std::nullopt,
        false,
        stream)[0];
}

bool probe_w8a8_nax(mx::Device device) {
    try {
        const auto stream = vf::new_stream(device);
        struct StreamDrainGuard {
            mx::Stream stream;
            ~StreamDrainGuard() noexcept {
                try {
                    mx::synchronize(stream);
                } catch (...) {
                }
            }
        } drain_guard{stream};
        // Probe sg1 (M=35, N=33), sg4 boundary (M=129, N=65), sg4 16-bit BF16/FP16
        // interior cooperative store (M=128, N=64), and K=16384 full-scale int32
        // non-overflow (+127 x +127 x 16384 = 264,241,152).
        struct ProbeCase { int M; int N; int K; mx::Dtype dt; };
        for (const auto tc : std::vector<ProbeCase>{
                 {35, 33, 512, mx::float32},
                 {129, 65, 512, mx::float32},
                 {128, 64, 512, mx::bfloat16},
                 {128, 64, 512, mx::float16},
                 {128, 64, 16384, mx::float32}}) {
            const int8_t av = (tc.K == 16384) ? int8_t(127) : int8_t(2);
            const int8_t bv = (tc.K == 16384) ? int8_t(127) : int8_t(3);
            const Array a = mx::full({tc.M, tc.K}, av, mx::int8, stream);
            const Array b = mx::full({tc.N, tc.K}, bv, mx::int8, stream);
            const float xs_val = (tc.K == 16384) ? 0.0625f : 0.25f;
            const float ws_val = (tc.K == 16384) ? 0.0625f : 0.5f;
            const Array xs = mx::full({tc.M}, xs_val, mx::float32, stream);
            const Array ws = mx::full({tc.N}, ws_val, mx::float32, stream);
            const Array out = run_w8a8_nax(a, xs, b, ws, std::nullopt, tc.dt, stream);
            mx::eval(out);
            if (out.dtype() != tc.dt || out.shape() != mx::Shape{tc.M, tc.N}) {
                return false;
            }
            const float expected = (float(int32_t(tc.K) * int32_t(av) * int32_t(bv)) * xs_val) * ws_val;
            const Array out_f32 = tc.dt == mx::float32 ? out : mx::astype(out, mx::float32, stream);
            const Array err = mx::max(mx::abs(out_f32 - Array(expected, mx::float32)), stream);
            mx::eval(err);
            const float tol = (tc.dt == mx::bfloat16 || tc.dt == mx::float16)
                ? std::max(1.0f, std::fabs(expected) * 1e-2f)
                : std::max(1e-3f, std::fabs(expected) * 1e-6f);
            if (!(err.item<float>() <= tol)) {
                return false;
            }
        }
        return true;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: W8A8 NAX probe failed, using SIMD path: %s\n",
                     error.what());
        return false;
    }
}

Array apply_lora_bypasses(const Array& base_out, const Array& x_orig,
                          std::span<const LoraBypass> loras, mx::Dtype out_dtype) {
    if (loras.empty()) {
        return base_out.dtype() == out_dtype ? base_out : mx::astype(base_out, out_dtype);
    }
    Array acc = base_out.dtype() == mx::float32 ? base_out : mx::astype(base_out, mx::float32);
    const Array x32 = x_orig.dtype() == mx::float32 ? x_orig : mx::astype(x_orig, mx::float32);
    for (const auto& l : loras) {
        const Array down32 = l.down.dtype() == mx::float32 ? l.down : mx::astype(l.down, mx::float32);
        const Array up32 = l.up.dtype() == mx::float32 ? l.up : mx::astype(l.up, mx::float32);
        const Array mid = mx::matmul(x32, mx::transpose(down32));
        acc = acc + Array(l.coeff, mx::float32) * mx::matmul(mid, mx::transpose(up32));
    }
    return acc.dtype() == out_dtype ? acc : mx::astype(acc, out_dtype);
}

} // namespace

bool w8a8_nax_available(mx::Device device) {
    if (device != mx::Device::gpu || !mx::metal::is_nax_available()) {
        return false;
    }
    static std::mutex mutex;
    static std::map<mx::Device, bool> cache;
    std::lock_guard lock(mutex);
    auto [it, inserted] = cache.try_emplace(device, false);
    if (inserted) {
        it->second = probe_w8a8_nax(device);
    }
    return it->second;
}

ConvRotSpec parse_comfy_quant(const Array& comfy_quant_u8, const std::string& key_ctx) {
    if (comfy_quant_u8.dtype() != mx::uint8 || comfy_quant_u8.ndim() != 1 ||
        comfy_quant_u8.size() == 0) {
        throw std::runtime_error("Invalid .comfy_quant tensor dtype/shape for " + key_ctx);
    }
    Array host_owner(0);
    std::string_view sv;
    if (comfy_quant_u8.flags().row_contiguous && comfy_quant_u8.is_available()) {
        sv = std::string_view(
            reinterpret_cast<const char*>(comfy_quant_u8.data<uint8_t>()),
            comfy_quant_u8.size());
    } else {
        host_owner = mx::contiguous(comfy_quant_u8);
        mx::eval(host_owner);
        sv = std::string_view(
            reinterpret_cast<const char*>(host_owner.data<uint8_t>()),
            host_owner.size());
    }

    size_t pos = 0;
    skip_ws(sv, pos);
    if (pos >= sv.size() || sv[pos] != '{') {
        throw std::runtime_error("Malformed .comfy_quant JSON for " + key_ctx + ": " + std::string(sv));
    }
    ++pos;
    skip_ws(sv, pos);

    bool seen_format = false;
    bool seen_convrot = false;
    bool seen_groupsize = false;
    bool seen_per_row = false;
    std::string format_val;
    bool convrot_val = false;
    int groupsize_val = 0;
    bool per_row_val = true;

    bool first = true;
    while (pos < sv.size()) {
        skip_ws(sv, pos);
        if (pos < sv.size() && sv[pos] == '}') {
            ++pos;
            break;
        }
        if (!first) {
            if (pos >= sv.size() || sv[pos] != ',') {
                throw std::runtime_error("Malformed .comfy_quant JSON for " + key_ctx + ": " + std::string(sv));
            }
            ++pos;
        }
        first = false;

        std::string key;
        if (!parse_json_string(sv, pos, key)) {
            throw std::runtime_error("Malformed .comfy_quant key for " + key_ctx + ": " + std::string(sv));
        }
        skip_ws(sv, pos);
        if (pos >= sv.size() || sv[pos] != ':') {
            throw std::runtime_error("Malformed .comfy_quant colon for " + key_ctx + ": " + std::string(sv));
        }
        ++pos;

        if (key == "format") {
            if (seen_format || !parse_json_string(sv, pos, format_val)) {
                throw std::runtime_error("Invalid .comfy_quant format for " + key_ctx + ": " + std::string(sv));
            }
            seen_format = true;
        } else if (key == "convrot") {
            if (seen_convrot || !parse_json_bool(sv, pos, convrot_val)) {
                throw std::runtime_error("Invalid .comfy_quant convrot for " + key_ctx + ": " + std::string(sv));
            }
            seen_convrot = true;
        } else if (key == "convrot_groupsize") {
            if (seen_groupsize || !parse_json_int(sv, pos, groupsize_val)) {
                throw std::runtime_error("Invalid .comfy_quant convrot_groupsize for " + key_ctx + ": " + std::string(sv));
            }
            seen_groupsize = true;
        } else if (key == "per_row") {
            if (seen_per_row || !parse_json_bool(sv, pos, per_row_val)) {
                throw std::runtime_error("Invalid .comfy_quant per_row for " + key_ctx + ": " + std::string(sv));
            }
            seen_per_row = true;
        } else {
            throw std::runtime_error("Unsupported .comfy_quant key '" + key + "' for " + key_ctx);
        }
    }

    skip_ws(sv, pos);
    if (pos != sv.size()) {
        throw std::runtime_error("Trailing content in .comfy_quant JSON for " + key_ctx + ": " + std::string(sv));
    }
    if (!seen_format || format_val != "int8_tensorwise" ||
        !seen_convrot || !convrot_val ||
        !seen_groupsize || groupsize_val != 256 ||
        (seen_per_row && !per_row_val)) {
        throw std::runtime_error("Unsupported .comfy_quant spec for " + key_ctx + ": " + std::string(sv));
    }
    return ConvRotSpec{256};
}

Array normalize_weight_scale(const Array& raw_scale, int out_features, const std::string& key_ctx) {
    if (out_features <= 0) {
        throw std::runtime_error("Invalid out_features for .weight_scale in " + key_ctx);
    }
    const auto dt = raw_scale.dtype();
    if (dt != mx::float32 && dt != mx::float16 && dt != mx::bfloat16) {
        throw std::runtime_error("Unsupported .weight_scale dtype for " + key_ctx);
    }
    const Array f32 = dt == mx::float32 ? raw_scale : mx::astype(raw_scale, mx::float32);
    if (f32.ndim() == 0) {
        return mx::broadcast_to(mx::reshape(f32, {1}), {out_features});
    }
    if (f32.ndim() == 1 && f32.shape(0) == 1) {
        return mx::broadcast_to(f32, {out_features});
    }
    if (f32.ndim() == 1 && f32.shape(0) == out_features) {
        return f32;
    }
    if (f32.ndim() == 2 && f32.shape(0) == out_features && f32.shape(1) == 1) {
        return mx::reshape(f32, {out_features});
    }
    throw std::runtime_error("Unsupported .weight_scale shape for " + key_ctx);
}

bool is_int8_convrot_layer(const Weights& w, const std::string& prefix) {
    const std::string wkey = prefix + ".weight";
    return w.has(wkey) && w.get(wkey).dtype() == mx::int8 && w.has(prefix + ".comfy_quant");
}

int prepare_convrot_weights(Weights& w) {
    w.validated_convrot_prefixes.clear();
    std::vector<std::string> prefixes;
    std::vector<Array> cq_batch;
    for (const auto& [key, tensor] : w.tensors) {
        if (key.size() > 12 && key.compare(key.size() - 12, 12, ".comfy_quant") == 0) {
            const std::string prefix = key.substr(0, key.size() - 12);
            if (!w.has(prefix + ".weight") || w.get(prefix + ".weight").dtype() != mx::int8) {
                throw std::runtime_error("Orphan or non-int8 .comfy_quant tensor for " + prefix);
            }
            const auto& wt = w.get(prefix + ".weight");
            if (wt.ndim() != 2 || wt.shape(1) <= 0 || (wt.shape(1) % 256) != 0) {
                throw std::runtime_error("Invalid int8_convrot weight shape for " + prefix);
            }
            if (!w.has(prefix + ".weight_scale")) {
                throw std::runtime_error("Missing .weight_scale for int8_convrot layer " + prefix);
            }
            prefixes.push_back(prefix);
            if (!tensor.flags().row_contiguous || !tensor.is_available()) {
                Array contig = mx::contiguous(tensor);
                cq_batch.push_back(contig);
                w.tensors.insert_or_assign(key, std::move(contig));
            }
        } else if (key.size() > 7 && key.compare(key.size() - 7, 7, ".weight") == 0 &&
                   tensor.dtype() == mx::int8) {
            const std::string prefix = key.substr(0, key.size() - 7);
            if (!w.has(prefix + ".comfy_quant") || !w.has(prefix + ".weight_scale")) {
                throw std::runtime_error("Missing .comfy_quant or .weight_scale for int8 layer " + prefix);
            }
        }
    }
    if (!cq_batch.empty()) {
        mx::eval(cq_batch);
    }
    std::vector<Array> scale_batch;
    scale_batch.reserve(prefixes.size());
    for (const auto& prefix : prefixes) {
        const auto& cq = w.get(prefix + ".comfy_quant");
        parse_comfy_quant(cq, prefix);
        w.validated_convrot_prefixes.insert_or_assign(prefix, cq.id());
        const int n = w.get(prefix + ".weight").shape(0);
        const auto& raw_scale = w.get(prefix + ".weight_scale");
        if (raw_scale.dtype() == mx::float32 && raw_scale.ndim() == 1 && raw_scale.shape(0) == n &&
            raw_scale.flags().row_contiguous && raw_scale.is_available()) {
            continue;
        }
        Array norm = mx::contiguous(normalize_weight_scale(raw_scale, n, prefix));
        scale_batch.push_back(norm);
        w.tensors.insert_or_assign(prefix + ".weight_scale", std::move(norm));
    }
    if (!scale_batch.empty()) {
        mx::eval(scale_batch);
    }
    return static_cast<int>(prefixes.size());
}

mx::Dtype infer_activation_dtype(const Array& weight) {
    const auto dt = weight.dtype();
    if (dt == mx::int8 || dt == mx::uint8) {
        return mx::bfloat16;
    }
    return dt;
}

Array apply_conference_h256(const Array& x_f32) {
    if (x_f32.ndim() < 1) {
        throw std::runtime_error("apply_conference_h256 requires rank >= 1");
    }
    const int k = x_f32.shape(-1);
    if (k <= 0 || (k % 256) != 0) {
        throw std::runtime_error("apply_conference_h256 requires last dim divisible by 256");
    }
    const int groups = k / 256;
    const int rows = static_cast<int>(x_f32.size() / static_cast<size_t>(k));
    if (rows == 0) {
        return mx::zeros(x_f32.shape(), mx::float32);
    }
    if (mx::default_device() != mx::Device::gpu) {
        return apply_conference_h256_stock(x_f32);
    }

    static const auto k_h256 = vf::metal_kernel(
        "vf_conference_h256",
        {"x", "params"},
        {"out"},
        conference_h256_source,
        metal3_header,
        true);

    const Array x_2d = mx::reshape(x_f32, {rows, k});
    const Array params({groups}, mx::int32);
    const Array out_2d = k_h256(
        {x_2d, params},
        {{rows, k}},
        {mx::float32},
        {groups * 256, rows, 1},
        {256, 1, 1},
        {},
        std::nullopt,
        false,
        {})[0];
    return mx::reshape(out_2d, x_f32.shape());
}

RotatedQuantActivation rotate_quantize_h256(const Array& x) {
    if (x.ndim() < 1) {
        throw std::runtime_error("rotate_quantize_h256 requires rank >= 1");
    }
    const int k = x.shape(-1);
    if (k <= 0 || (k % 256) != 0) {
        throw std::runtime_error("rotate_quantize_h256 requires last dim divisible by 256");
    }
    const int groups = k / 256;
    const int rows = static_cast<int>(x.size() / static_cast<size_t>(k));
    mx::Shape sshape = x.shape();
    sshape.back() = 1;

    if (rows == 0) {
        RotatedQuantActivation out;
        out.x_q = mx::zeros(x.shape(), mx::int8);
        out.x_scale = mx::zeros(sshape, mx::float32);
        out.x_orig = x;
        return out;
    }

    if (mx::default_device() != mx::Device::gpu) {
        const Array x_rot = apply_conference_h256_stock(x);
        const Array amax = mx::max(mx::abs(x_rot), -1, true);
        const Array scale = mx::maximum(amax / Array(127.0f, mx::float32), Array(1e-12f, mx::float32));
        const Array q = mx::clip(mx::round(x_rot / scale), Array(-127.0f, mx::float32), Array(127.0f, mx::float32));
        RotatedQuantActivation out;
        out.x_q = mx::astype(q, mx::int8);
        out.x_scale = mx::reshape(scale, sshape);
        out.x_orig = x;
        return out;
    }

    const Array x_2d = mx::reshape(x, {rows, k});
    const Array params({groups}, mx::int32);
    std::vector<Array> outs;

    if (groups <= 32) {
        static const auto k_rot_reg = vf::metal_kernel(
            "vf_rotate_quantize_h256_row_reg",
            {"x", "params"},
            {"out_q", "out_scale"},
            rotate_quantize_h256_reg_source,
            metal3_header,
            true);
        const int iters = (groups + 1) >> 1;
        outs = k_rot_reg(
            {x_2d, params},
            {{rows, k}, {rows}},
            {mx::int8, mx::float32},
            {rows * 512, 1, 1},
            {512, 1, 1},
            {{"ITERS", iters}},
            std::nullopt,
            false,
            {});
    } else {
        static const auto k_rot_twopass = vf::metal_kernel(
            "vf_rotate_quantize_h256_row_2p",
            {"x", "params"},
            {"out_q", "out_scale"},
            rotate_quantize_h256_twopass_source,
            metal3_header,
            true);
        outs = k_rot_twopass(
            {x_2d, params},
            {{rows, k}, {rows}},
            {mx::int8, mx::float32},
            {rows * 512, 1, 1},
            {512, 1, 1},
            {},
            std::nullopt,
            false,
            {});
    }

    RotatedQuantActivation out;
    out.x_q = mx::reshape(outs[0], x.shape());
    out.x_scale = mx::reshape(outs[1], sshape);
    out.x_orig = x;
    return out;
}

RotatedQuantActivation rms_modulate_rotate_quantize_h256(
    const Array& x, const Array& weight, const Array& gain, const Array& shift, float eps,
    const Array& modulated) {
    if (mx::default_device() != mx::Device::gpu || x.ndim() != 2 ||
        x.shape() != modulated.shape() || x.size() == 0 || x.shape(1) % 256 != 0 ||
        x.shape(1) > 8192 || weight.shape() != mx::Shape{x.shape(1)} ||
        gain.size() != static_cast<size_t>(x.shape(1)) || shift.shape() != gain.shape() ||
        weight.dtype() != mx::float32 || gain.dtype() != mx::float32 || shift.dtype() != mx::float32) {
        return rotate_quantize_h256(modulated);
    }
    const int rows = x.shape(0);
    const int width = x.shape(1);
    const int groups = width / 256;
    constexpr int threads = 1024;
    static const auto kernel = vf::metal_kernel(
        "vf_rms_modulate_rotate_quantize_h256",
        {"x", "params", "weight", "gain", "shift", "eps"},
        {"out_q", "out_scale"},
        rotate_quantize_h256_reg_source,
        std::string(metal3_header) + "\n#define VF_ADALN 1\n",
        true);
    auto out = kernel(
        {x, Array({groups}, mx::int32), weight, gain, shift, Array(eps)},
        {{rows, width}, {rows, 1}},
        {mx::int8, mx::float32},
        {rows * threads, 1, 1},
        {threads, 1, 1},
        {{"ITERS", (groups + 3) / 4}, {"OUT_T", modulated.dtype()}},
        std::nullopt,
        false,
        {});
    RotatedQuantActivation result;
    result.x_q = std::move(out[0]);
    result.x_scale = std::move(out[1]);
    result.x_orig = modulated;
    return result;
}

RotatedQuantActivation swiglu_rotate_quantize_h256(
    const Array& gate, const Array& up, mx::Dtype out_dtype) {
    if (gate.ndim() < 1 || gate.shape() != up.shape()) {
        throw std::runtime_error("swiglu_rotate_quantize_h256 requires matching rank >= 1 shapes");
    }
    const int k = gate.shape(-1);
    if (k <= 0 || (k % 256) != 0) {
        throw std::runtime_error("swiglu_rotate_quantize_h256 requires last dim divisible by 256");
    }
    const int groups = k / 256;
    const int rows = static_cast<int>(gate.size() / static_cast<size_t>(k));
    mx::Shape sshape = gate.shape();
    sshape.back() = 1;

    if (rows == 0) {
        RotatedQuantActivation out;
        out.x_q = mx::zeros(gate.shape(), mx::int8);
        out.x_scale = mx::zeros(sshape, mx::float32);
        return out;
    }

    const bool supported_dtype =
        gate.dtype() == up.dtype() &&
        (gate.dtype() == mx::float32 || gate.dtype() == mx::bfloat16 || gate.dtype() == mx::float16) &&
        (out_dtype == mx::float32 || out_dtype == mx::bfloat16 || out_dtype == mx::float16);
    if (mx::default_device() != mx::Device::gpu || !supported_dtype) {
        Array act = (gate * mx::sigmoid(gate)) * up;
        if (act.dtype() != out_dtype) {
            act = mx::astype(act, out_dtype);
        }
        return rotate_quantize_h256(act);
    }

    const Array gate_2d = mx::reshape(gate, {rows, k});
    const Array up_2d = mx::reshape(up, {rows, k});
    const Array params({groups}, mx::int32);
    std::vector<Array> outs;

    if (groups <= 32) {
        static const auto k_swiglu_reg = vf::metal_kernel(
            "vf_swiglu_rotate_quantize_h256_row_reg",
            {"gate", "up", "params"},
            {"out_q", "out_scale"},
            rotate_quantize_h256_reg_source,
            std::string(metal3_header) + "\n#define VF_SWIGLU 1\n",
            true);
        const int iters = (groups + 1) >> 1;
        outs = k_swiglu_reg(
            {gate_2d, up_2d, params},
            {{rows, k}, {rows}},
            {mx::int8, mx::float32},
            {rows * 512, 1, 1},
            {512, 1, 1},
            {{"ITERS", iters}, {"IN_T", gate.dtype()}, {"OUT_T", out_dtype}},
            std::nullopt,
            false,
            {});
    } else {
        static const auto k_swiglu_twopass = vf::metal_kernel(
            "vf_swiglu_rotate_quantize_h256_row_2p",
            {"gate", "up", "params"},
            {"out_q", "out_scale"},
            rotate_quantize_h256_twopass_source,
            std::string(metal3_header) + "\n#define VF_SWIGLU 1\n",
            true);
        outs = k_swiglu_twopass(
            {gate_2d, up_2d, params},
            {{rows, k}, {rows}},
            {mx::int8, mx::float32},
            {rows * 512, 1, 1},
            {512, 1, 1},
            {{"IN_T", gate.dtype()}, {"OUT_T", out_dtype}},
            std::nullopt,
            false,
            {});
    }

    RotatedQuantActivation out;
    out.x_q = mx::reshape(outs[0], gate.shape());
    out.x_scale = mx::reshape(outs[1], sshape);
    return out;
}

RotatedQuantActivation mul_gate_rotate_quantize_h256(
    const Array& attn, const Array& sig_gate, mx::Dtype out_dtype) {
    if (attn.ndim() < 1 || attn.shape() != sig_gate.shape()) {
        throw std::runtime_error("mul_gate_rotate_quantize_h256 requires matching rank >= 1 shapes");
    }
    const int k = attn.shape(-1);
    if (k <= 0 || (k % 256) != 0) {
        throw std::runtime_error("mul_gate_rotate_quantize_h256 requires last dim divisible by 256");
    }
    const int groups = k / 256;
    const int rows = static_cast<int>(attn.size() / static_cast<size_t>(k));
    mx::Shape sshape = attn.shape();
    sshape.back() = 1;

    if (rows == 0) {
        RotatedQuantActivation out;
        out.x_q = mx::zeros(attn.shape(), mx::int8);
        out.x_scale = mx::zeros(sshape, mx::float32);
        return out;
    }

    const bool supported_dtype =
        attn.dtype() == sig_gate.dtype() &&
        (attn.dtype() == mx::float32 || attn.dtype() == mx::bfloat16 || attn.dtype() == mx::float16) &&
        (out_dtype == mx::float32 || out_dtype == mx::bfloat16 || out_dtype == mx::float16);
    if (mx::default_device() != mx::Device::gpu || !supported_dtype) {
        Array act = attn * sig_gate;
        if (act.dtype() != out_dtype) {
            act = mx::astype(act, out_dtype);
        }
        return rotate_quantize_h256(act);
    }

    const Array attn_2d = mx::reshape(attn, {rows, k});
    const Array sig_2d = mx::reshape(sig_gate, {rows, k});
    const Array params({groups}, mx::int32);
    std::vector<Array> outs;

    if (groups <= 32) {
        static const auto k_mul_reg = vf::metal_kernel(
            "vf_mul_gate_rotate_quantize_h256_row_reg",
            {"attn", "sig_gate", "params"},
            {"out_q", "out_scale"},
            rotate_quantize_h256_reg_source,
            std::string(metal3_header) + "\n#define VF_MUL_GATE 1\n",
            true);
        const int iters = (groups + 1) >> 1;
        outs = k_mul_reg(
            {attn_2d, sig_2d, params},
            {{rows, k}, {rows}},
            {mx::int8, mx::float32},
            {rows * 512, 1, 1},
            {512, 1, 1},
            {{"ITERS", iters}, {"IN_T", attn.dtype()}, {"OUT_T", out_dtype}},
            std::nullopt,
            false,
            {});
    } else {
        static const auto k_mul_twopass = vf::metal_kernel(
            "vf_mul_gate_rotate_quantize_h256_row_2p",
            {"attn", "sig_gate", "params"},
            {"out_q", "out_scale"},
            rotate_quantize_h256_twopass_source,
            std::string(metal3_header) + "\n#define VF_MUL_GATE 1\n",
            true);
        outs = k_mul_twopass(
            {attn_2d, sig_2d, params},
            {{rows, k}, {rows}},
            {mx::int8, mx::float32},
            {rows * 512, 1, 1},
            {512, 1, 1},
            {{"IN_T", attn.dtype()}, {"OUT_T", out_dtype}},
            std::nullopt,
            false,
            {});
    }

    RotatedQuantActivation out;
    out.x_q = mx::reshape(outs[0], attn.shape());
    out.x_scale = mx::reshape(outs[1], sshape);
    return out;
}

Array take_dequant_embed_h256(const Weights& w, const std::string& prefix,
                              const Array& token_ids, mx::Dtype out_dtype) {
    const auto& wt = w.get(prefix + ".weight");
    if (wt.dtype() != mx::int8 || wt.ndim() != 2 || wt.shape(1) <= 0 || (wt.shape(1) % 256) != 0) {
        throw std::runtime_error("Expected 2D int8 embedding table with width % 256 == 0 at " + prefix);
    }
    const auto& cq = w.get(prefix + ".comfy_quant");
    auto it = w.validated_convrot_prefixes.find(prefix);
    if (it == w.validated_convrot_prefixes.end() || it->second != cq.id()) {
        parse_comfy_quant(cq, prefix);
    }
    const int n = wt.shape(0);
    const auto& sc = w.get(prefix + ".weight_scale");
    const Array norm_sc =
        (sc.dtype() == mx::float32 && sc.ndim() == 1 && sc.shape(0) == n)
            ? sc
            : normalize_weight_scale(sc, n, prefix);
    const Array rows_i8 = mx::take(wt, token_ids, 0);
    const Array rows_sc = mx::take(norm_sc, token_ids, 0);
    const Array deq = mx::astype(rows_i8, mx::float32) * mx::expand_dims(rows_sc, -1);
    const Array unrot = apply_conference_h256(deq);
    return unrot.dtype() == out_dtype ? unrot : mx::astype(unrot, out_dtype);
}

Array linear_w8a8(const RotatedQuantActivation& qx, const Weights& w,
                  const std::string& prefix, mx::Dtype out_dtype,
                  std::span<const LoraBypass> loras) {
    const auto& w_i8 = w.get(prefix + ".weight");
    if (w_i8.dtype() != mx::int8 || w_i8.ndim() != 2) {
        throw std::runtime_error("Expected 2D int8 weight at " + prefix + ".weight");
    }
    const auto& cq = w.get(prefix + ".comfy_quant");
    auto it = w.validated_convrot_prefixes.find(prefix);
    if (it == w.validated_convrot_prefixes.end() || it->second != cq.id()) {
        parse_comfy_quant(cq, prefix);
    }
    const int n = w_i8.shape(0);
    const int k = w_i8.shape(1);
    if (n <= 0 || k <= 0 || (k % 256) != 0) {
        throw std::runtime_error("linear_w8a8 requires positive N and K divisible by 256 for " + prefix);
    }
    if (k > 130816) {
        throw std::runtime_error("linear_w8a8 K exceeds int32 accumulator safety ceiling (130816) for " + prefix);
    }
    const int groups = k / 256;
    if (qx.x_q.dtype() != mx::int8 || qx.x_q.ndim() < 1 || qx.x_q.shape(-1) != k) {
        throw std::runtime_error("linear_w8a8 x_q dtype/shape mismatch for " + prefix);
    }
    const int rows = static_cast<int>(qx.x_q.size() / static_cast<size_t>(k));
    if (qx.x_scale.dtype() != mx::float32 || qx.x_scale.ndim() < 1 ||
        qx.x_scale.size() != static_cast<size_t>(rows) ||
        (qx.x_scale.ndim() == qx.x_q.ndim() && qx.x_scale.shape(-1) != 1)) {
        throw std::runtime_error("linear_w8a8 x_scale dtype/shape mismatch for " + prefix);
    }
    if (!loras.empty() && qx.x_orig.shape() != qx.x_q.shape()) {
        throw std::runtime_error(
            "linear_w8a8 requires populated x_orig matching x_q shape when LoRA bypasses are present for " +
            prefix);
    }

    const auto& raw_w_scale = w.get(prefix + ".weight_scale");
    const Array w_scale =
        (raw_w_scale.dtype() == mx::float32 && raw_w_scale.ndim() == 1 && raw_w_scale.shape(0) == n)
            ? raw_w_scale
            : normalize_weight_scale(raw_w_scale, n, prefix);
    std::optional<Array> bias;
    if (w.has(prefix + ".bias")) {
        const auto& b = w.get(prefix + ".bias");
        if (b.ndim() != 1 || b.shape(0) != n) {
            throw std::runtime_error("linear_w8a8 bias shape mismatch for " + prefix);
        }
        bias = b;
    }

    mx::Shape out_shape = qx.x_q.shape();
    out_shape.back() = n;
    if (rows == 0) {
        return mx::zeros(out_shape, out_dtype);
    }

    const Array a_2d = mx::reshape(qx.x_q, {rows, k});
    const Array xs_1d = mx::reshape(qx.x_scale, {rows});
    const mx::Dtype kernel_dtype = loras.empty() ? out_dtype : mx::float32;

    Array y(0.0f);
    if (mx::default_device() != mx::Device::gpu || w8a8_ref_enabled()) {
        // Compute exact 256-element integer chunk dot products (<= 4,128,768 < 2^24
        // exact in FP32 even with TF32 enabled) and accumulate in int32 for 0-ULP
        // parity with both Metal 4 NAX and Metal 3 SIMD paths up to K = 131,072.
        Array acc_i32 = mx::zeros({rows, n}, mx::int32);
        for (int g = 0; g < groups; ++g) {
            const int k0 = g * 256;
            const Array a_g = mx::astype(mx::slice(a_2d, {0, k0}, {rows, k0 + 256}), mx::float32);
            const Array w_g = mx::astype(mx::slice(w_i8, {0, k0}, {n, k0 + 256}), mx::float32);
            const Array dot_g = mx::matmul(a_g, mx::transpose(w_g));
            acc_i32 = acc_i32 + mx::astype(dot_g, mx::int32);
        }
        const Array xs_col = mx::reshape(xs_1d, {rows, 1});
        y = (mx::astype(acc_i32, mx::float32) * xs_col) * w_scale;
        if (bias.has_value()) {
            const Array b32 = bias->dtype() == mx::float32 ? *bias : mx::astype(*bias, mx::float32);
            y = y + b32;
        }
    } else if (rows >= 32 && n >= 32 && w8a8_nax_available(mx::default_device())) {
        y = run_w8a8_nax(a_2d, xs_1d, w_i8, w_scale, bias, kernel_dtype);
    } else {
        y = run_w8a8_simd(a_2d, xs_1d, w_i8, w_scale, bias, kernel_dtype);
    }

    y = mx::reshape(y, out_shape);
    y = apply_lora_bypasses(y, qx.x_orig, loras, out_dtype);
    return y.dtype() == out_dtype ? y : mx::astype(y, out_dtype);
}

Array linear_auto(const Array& x, const Weights& w, const std::string& prefix,
                  std::span<const LoraBypass> loras) {
    return linear_auto_shared(x, nullptr, w, prefix, loras);
}

Array linear_auto_shared(const Array& x, const RotatedQuantActivation* shared_qx,
                         const Weights& w, const std::string& prefix,
                         std::span<const LoraBypass> loras) {
    if (is_int8_convrot_layer(w, prefix)) {
        if (shared_qx != nullptr) {
            return linear_w8a8(*shared_qx, w, prefix, x.dtype(), loras);
        }
        const auto qx = rotate_quantize_h256(x);
        return linear_w8a8(qx, w, prefix, x.dtype(), loras);
    }
    Array dense = w.linear(x, prefix);
    if (w.has(prefix + ".bias")) {
        const auto& b = w.get(prefix + ".bias");
        dense = dense + (b.dtype() == dense.dtype() ? b : mx::astype(b, dense.dtype()));
    }
    return apply_lora_bypasses(dense, x, loras, dense.dtype());
}

} // namespace vf::image_proj
