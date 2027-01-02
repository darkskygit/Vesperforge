#pragma once

// The projection follows FITQ FORMAT.md section 6 (Morrowmake, CC BY 4.0).
// SHA-256: 19607407e89c23f81713239608d48541d9a7e518cd27aed026bf7bdd011ec8a0
// Tile addressing and the decode and prefill conventions follow oMLX (Apache-2.0).
// codes.py: bf407591b5aaa5bdf6ca29cc621332d5b18d3fd1093b4bb540a13dea5fdf52fc
// gemv.py: 9a8de41a4ef56eab292900e3794e4a703b3280ba22d21ec4fa05c14b007b194a
// NAX row kernels adapt oMLX #6574 at d8c48494de3badf4d949cd89399e78819dc1545a
// (Apache-2.0, copyright oMLX contributors).
// nax_rows.py: a66903705033a289c7098ed5dc8a177c134dc84b1b28203d015a2c080e9e282d
// Adaptive split-K scheduling and sibling projection stacking adapt oMLX #7036
// (Apache-2.0, copyright oMLX contributors).

#include "metal_kernel.hpp"
#include "row_contiguous.hpp"

#include <mlx/backend/metal/device.h>
#include <mlx/primitives.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace vf {

// The numeric values are the number of U32 words in a 16 x 16 tile.
enum class TrellisCode : uint32_t {
    T2 = 16, T2p5 = 20, T3 = 24, T3p5 = 28, T4 = 32, T5 = 40, T6 = 48,
};

struct TrellisLinearEntry {
    TrellisCode code;
    int n;
    int k;
    int rot_in;
    mlx::core::array words;
    mlx::core::array rscale;
    mlx::core::array isign;
    mlx::core::array osign;
    mlx::core::array signs_concat;
    // Loaded routed weights store all packet planes together per four-column group.
    bool grouped_words = false;
};

namespace trellis {
namespace mx = mlx::core;
using mx::array;

// Fit a full verification batch in one weight pass and bound the per-thread accumulators.
inline constexpr int decode_tile_rows = 24;
inline constexpr int threads = 128;

// Set VESPERFORGE_TRELLIS_ROT2048_VEC=0 to select the 128-thread scalar reference kernel.
inline bool rotate_2048_vec_enabled() {
    const char* env = std::getenv("VESPERFORGE_TRELLIS_ROT2048_VEC");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline std::atomic<uint64_t> rotate_2048_vec_hits{0};

// Set VESPERFORGE_TRELLIS_ROT8192_VEC=0 to select the 128-thread scalar reference kernel.
inline bool rotate_8192_vec_enabled() {
    const char* env = std::getenv("VESPERFORGE_TRELLIS_ROT8192_VEC");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline std::atomic<uint64_t> rotate_8192_vec_hits{0};

inline int rotation_group(int rot) {
    return std::min(rot, 512);
}

inline float rscale_normalizer(int rot_in) {
    return static_cast<float>(1.0 / std::sqrt(double(rot_in) * 128.0));
}

inline constexpr auto signs_header = R"metal(
template <typename Signs>
inline float with_sign(float v, Signs signs, int i) {
    return as_type<float>(as_type<uint>(v) ^ (((signs[i / 32] >> (i % 32)) & 1u) << 31));
}

template <typename X>
inline vec<X, 4> trellis_load_in4(const device X* x, size_t m, size_t col, size_t k, size_t rows_n) {
#ifdef VF_TRELLIS_GROUPED_8X1024
    (void)k;
    const size_t off = (((col >> 10) * rows_n + m) << 10) + (col & 1023u);
#else
    (void)rows_n;
    const size_t off = m * k + col;
#endif
    return vec<X, 4>(*(const device packed_vec<X, 4>*)(x + off));
}

template <typename X>
inline float trellis_load_in1(const device X* x, size_t m, size_t col, size_t k, size_t rows_n) {
#ifdef VF_TRELLIS_GROUPED_8X1024
    (void)k;
    const size_t off = (((col >> 10) * rows_n + m) << 10) + (col & 1023u);
#else
    (void)rows_n;
    const size_t off = m * k + col;
#endif
    return float(x[off]);
}
)metal";

inline constexpr auto rotate_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int XG = ROT < 512 ? ROT : 512;
    constexpr int GROUPS = ROT / XG;
    if constexpr (ROT <= 256) {
        constexpr int VPL = ROT / 32;
        constexpr int NB = K / ROT;
        const uint lane = thread_index_in_simdgroup;
        const int sg = int(simdgroup_index_in_threadgroup);
        const size_t tg_idx = size_t(threadgroup_position_in_grid.y) * 32768u +
                              size_t(threadgroup_position_in_grid.x);
        const size_t blk = tg_idx * 8u + size_t(sg);
        if (blk >= size_t(rows) * size_t(NB)) return;
        const size_t m = blk / size_t(NB);
        const int b = int(blk % size_t(NB));
        const int first = b * ROT;
        device half* out = xh + m * K + first;
        device float* sums = xsum + m * NB + b;

        #ifdef VF_TRELLIS_MOE
        const size_t source = DN ? size_t(m) : (ORDERED_X ? size_t(order[m]) : size_t(m)) / size_t(TOPK);
        const device X* in = x + source * size_t(DN ? 2 * K : K) + size_t(first);
        const auto mask = signs + size_t(experts[m]) * SIGN_STRIDE;
        #else
        const auto mask = signs;
        #endif

        const int base = int(lane) * VPL;
        const uint s_word = mask[(first + base) >> 5];
        const uint bit0 = uint((first + base) & 31);
        float u[VPL];
        #pragma unroll
        for (int r = 0; r < VPL; r += 4) {
            #ifdef VF_TRELLIS_MOE
            const vec<X, 4> g4 = vec<X, 4>(*(const device packed_vec<X, 4>*)(in + base + r));
            vec<X, 4> u4 = vec<X, 4>(0);
            if constexpr (DN) u4 = vec<X, 4>(*(const device packed_vec<X, 4>*)(in + K + base + r));
            #else
            const vec<X, 4> g4 = trellis_load_in4(x, m, size_t(first + base + r), size_t(K), size_t(rows));
            #endif
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #ifdef VF_TRELLIS_MOE
                const float val = DN ? trellis_swiglu(float(g4[c]), float(u4[c]), limit) : float(g4[c]);
                #else
                const float val = float(g4[c]);
                #endif
                u[r + c] = as_type<float>(as_type<uint>(val) ^ (((s_word >> (bit0 + uint(r + c))) & 1u) << 31));
            }
        }
        if (lane == 0u) sums[0] = float(ROT) * u[0];
        #pragma unroll
        for (int h = 1; h < VPL; h <<= 1) {
            #pragma unroll
            for (int r = 0; r < VPL; ++r) {
                if ((r & h) == 0) {
                    const float a = u[r], b2 = u[r + h];
                    u[r] = a + b2;
                    u[r + h] = a - b2;
                }
            }
        }
        #pragma unroll
        for (uint dl = 1u; dl < 32u; dl <<= 1) {
            const bool up = (lane & dl) != 0u;
            #pragma unroll
            for (int r = 0; r < VPL; ++r) {
                const float peer = simd_shuffle_xor(u[r], dl);
                u[r] = up ? (peer - u[r]) : (u[r] + peer);
            }
        }
        #pragma unroll
        for (int r = 0; r < VPL; r += 4) {
            *(device packed_half4*)(out + base + r) = packed_half4(
                half(u[r] / 64.0f), half(u[r + 1] / 64.0f),
                half(u[r + 2] / 64.0f), half(u[r + 3] / 64.0f));
        }
    } else if constexpr (ROT == 512 || ROT == 1024) {
        const int tid = int(thread_position_in_threadgroup.x);
        const uint lane = thread_index_in_simdgroup;
        const int m = int(threadgroup_position_in_grid.y);
        const int first = int(threadgroup_position_in_grid.x) * ROT;
        device half* out = xh + size_t(m) * K + first;
        device float* sums = xsum + size_t(m) * (K / XG) + first / XG;

        #ifdef VF_TRELLIS_MOE
        const size_t source = DN ? size_t(m) : (ORDERED_X ? size_t(order[m]) : size_t(m)) / size_t(TOPK);
        const device X* in = x + source * size_t(DN ? 2 * K : K) + size_t(first);
        const auto mask = signs + size_t(experts[m]) * SIGN_STRIDE;
        #else
        const auto mask = signs;
        #endif

        constexpr int VPL = ROT / 128;
        constexpr int Q = ROT / 4;
        const int base = tid * VPL;
        const uint s_word = mask[(first + base) >> 5];
        const uint bit0 = uint((first + base) & 31);
        float u[VPL];
        #pragma unroll
        for (int r = 0; r < VPL; r += 4) {
            #ifdef VF_TRELLIS_MOE
            const vec<X, 4> g4 = vec<X, 4>(*(const device packed_vec<X, 4>*)(in + base + r));
            vec<X, 4> u4 = vec<X, 4>(0);
            if constexpr (DN) u4 = vec<X, 4>(*(const device packed_vec<X, 4>*)(in + K + base + r));
            #else
            const vec<X, 4> g4 = trellis_load_in4(x, size_t(m), size_t(first + base + r), size_t(K), size_t(rows));
            #endif
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #ifdef VF_TRELLIS_MOE
                const float val = DN ? trellis_swiglu(float(g4[c]), float(u4[c]), limit) : float(g4[c]);
                #else
                const float val = float(g4[c]);
                #endif
                u[r + c] = as_type<float>(as_type<uint>(val) ^ (((s_word >> (bit0 + uint(r + c))) & 1u) << 31));
            }
        }
        if constexpr (ROT == 512) {
            if (tid == 0) sums[0] = 512.0f * u[0];
        } else {
            if (tid < 2) {
                #ifdef VF_TRELLIS_MOE
                const float x0 = with_sign(DN ? trellis_swiglu(float(in[0]), float(in[K]), limit) : float(in[0]), mask, first);
                const float x1 = with_sign(DN ? trellis_swiglu(float(in[512]), float(in[K + 512]), limit) : float(in[512]), mask, first + 512);
                #else
                const float x0 = with_sign(trellis_load_in1(x, size_t(m), size_t(first), size_t(K), size_t(rows)), mask, first);
                const float x1 = with_sign(trellis_load_in1(x, size_t(m), size_t(first + 512), size_t(K), size_t(rows)), mask, first + 512);
                #endif
                sums[tid] = 512.0f * (tid == 0 ? (x0 + x1) : (x0 - x1));
            }
        }
        #pragma unroll
        for (int h = 1; h < VPL; h <<= 1) {
            #pragma unroll
            for (int r = 0; r < VPL; ++r) {
                if ((r & h) == 0) {
                    const float a = u[r], b2 = u[r + h];
                    u[r] = a + b2;
                    u[r + h] = a - b2;
                }
            }
        }
        #pragma unroll
        for (uint dl = 1u; dl < 32u; dl <<= 1) {
            const bool up = (lane & dl) != 0u;
            #pragma unroll
            for (int r = 0; r < VPL; ++r) {
                const float peer = simd_shuffle_xor(u[r], dl);
                u[r] = up ? (peer - u[r]) : (u[r] + peer);
            }
        }
        alignas(16) threadgroup float rot_tmp[ROT];
        #pragma unroll
        for (int r = 0; r < VPL; r += 4) {
            *(threadgroup float4*)(rot_tmp + base + r) = float4(u[r], u[r + 1], u[r + 2], u[r + 3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = tid; i < Q; i += 128) {
            const float o0 = rot_tmp[i];
            const float o1 = rot_tmp[i + Q];
            const float o2 = rot_tmp[i + 2 * Q];
            const float o3 = rot_tmp[i + 3 * Q];
            const float t0 = o0 + o1, t1 = o0 - o1;
            const float t2 = o2 + o3, t3 = o2 - o3;
            out[i] = half((t0 + t2) / 64.0f);
            out[i + Q] = half((t1 + t3) / 64.0f);
            out[i + 2 * Q] = half((t0 - t2) / 64.0f);
            out[i + 3 * Q] = half((t1 - t3) / 64.0f);
        }
    #ifndef VF_TRELLIS_ROT2048_SCALAR
    } else if constexpr (ROT == 2048) {
        constexpr int VPL = 8;
        const int tid = int(thread_position_in_threadgroup.x);
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const int m = int(threadgroup_position_in_grid.y);
        const int first = int(threadgroup_position_in_grid.x) * ROT;
        device half* out = xh + size_t(m) * size_t(K) + size_t(first);
        device float* sums = xsum + size_t(m) * size_t(K / XG) + size_t(first / XG);

        #ifdef VF_TRELLIS_MOE
        const size_t source = DN ? size_t(m) : (ORDERED_X ? size_t(order[m]) : size_t(m)) / size_t(TOPK);
        const device X* in = x + source * size_t(DN ? 2 * K : K) + size_t(first);
        const auto mask = signs + size_t(experts[m]) * SIGN_STRIDE;
        #else
        const auto mask = signs;
        #endif

        const int base = tid * VPL;
        const uint s_word = mask[(first + base) >> 5];
        const uint bit0 = uint((first + base) & 31);
        float u[VPL];
        #pragma unroll
        for (int r = 0; r < VPL; r += 4) {
            #ifdef VF_TRELLIS_MOE
            const vec<X, 4> g4 = vec<X, 4>(*(const device packed_vec<X, 4>*)(in + base + r));
            vec<X, 4> u4 = vec<X, 4>(0);
            if constexpr (DN) u4 = vec<X, 4>(*(const device packed_vec<X, 4>*)(in + K + base + r));
            #else
            const vec<X, 4> g4 = trellis_load_in4(x, size_t(m), size_t(first + base + r), size_t(K), size_t(rows));
            #endif
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #ifdef VF_TRELLIS_MOE
                const float val = DN ? trellis_swiglu(float(g4[c]), float(u4[c]), limit) : float(g4[c]);
                #else
                const float val = float(g4[c]);
                #endif
                u[r + c] = as_type<float>(as_type<uint>(val) ^ (((s_word >> (bit0 + uint(r + c))) & 1u) << 31));
            }
        }
        if (sg == 0u) {
            float g = 0.0f;
            if (lane < 4u) {
                const int idx = int(lane) * XG;
                #ifdef VF_TRELLIS_MOE
                const float raw = DN ? trellis_swiglu(float(in[idx]), float(in[K + idx]), limit) : float(in[idx]);
                #else
                const float raw = trellis_load_in1(x, size_t(m), size_t(first + idx), size_t(K), size_t(rows));
                #endif
                g = with_sign(raw, mask, first + idx);
            }
            #pragma unroll
            for (uint dl = 1u; dl < 4u; dl <<= 1) {
                const bool up = (lane & dl) != 0u;
                const float peer = simd_shuffle_xor(g, dl);
                g = up ? (peer - g) : (g + peer);
            }
            if (lane < 4u) sums[lane] = float(XG) * g;
        }
        #pragma unroll
        for (int h = 1; h < VPL; h <<= 1) {
            #pragma unroll
            for (int r = 0; r < VPL; ++r) {
                if ((r & h) == 0) {
                    const float a = u[r], b2 = u[r + h];
                    u[r] = a + b2;
                    u[r + h] = a - b2;
                }
            }
        }
        #pragma unroll
        for (uint dl = 1u; dl < 32u; dl <<= 1) {
            const bool up = (lane & dl) != 0u;
            #pragma unroll
            for (int r = 0; r < VPL; ++r) {
                const float peer = simd_shuffle_xor(u[r], dl);
                u[r] = up ? (peer - u[r]) : (u[r] + peer);
            }
        }
        alignas(16) threadgroup float rot_tmp[ROT];
        #pragma unroll
        for (int r = 0; r < VPL; r += 4) {
            *(threadgroup float4*)(rot_tmp + base + r) = float4(u[r], u[r + 1], u[r + 2], u[r + 3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int i = tid;
        const float v0 = rot_tmp[i + 0 * 256], v1 = rot_tmp[i + 1 * 256];
        const float v2 = rot_tmp[i + 2 * 256], v3 = rot_tmp[i + 3 * 256];
        const float v4 = rot_tmp[i + 4 * 256], v5 = rot_tmp[i + 5 * 256];
        const float v6 = rot_tmp[i + 6 * 256], v7 = rot_tmp[i + 7 * 256];
        const float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
        const float a4 = v4 + v5, a5 = v4 - v5, a6 = v6 + v7, a7 = v6 - v7;
        const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
        const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
        out[i + 0 * 256] = half((b0 + b4) / 64.0f);
        out[i + 1 * 256] = half((b1 + b5) / 64.0f);
        out[i + 2 * 256] = half((b2 + b6) / 64.0f);
        out[i + 3 * 256] = half((b3 + b7) / 64.0f);
        out[i + 4 * 256] = half((b0 - b4) / 64.0f);
        out[i + 5 * 256] = half((b1 - b5) / 64.0f);
        out[i + 6 * 256] = half((b2 - b6) / 64.0f);
        out[i + 7 * 256] = half((b3 - b7) / 64.0f);
    #endif
    } else if constexpr (ROT == 4096) {
        constexpr int VPL = 16;
        const int tid = int(thread_position_in_threadgroup.x);
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const int m = int(threadgroup_position_in_grid.y);
        const int first = int(threadgroup_position_in_grid.x) * ROT;
        device half* out = xh + size_t(m) * K + first;
        device float* sums = xsum + size_t(m) * (K / XG) + first / XG;

        #ifdef VF_TRELLIS_MOE
        const size_t source = DN ? size_t(m) : (ORDERED_X ? size_t(order[m]) : size_t(m)) / size_t(TOPK);
        const device X* in = x + source * size_t(DN ? 2 * K : K) + size_t(first);
        const auto mask = signs + size_t(experts[m]) * SIGN_STRIDE;
        #else
        const auto mask = signs;
        #endif

        const int base = tid * VPL;
        const uint s_word = mask[(first + base) >> 5];
        const uint bit0 = uint((first + base) & 31);
        float u[VPL];
        #pragma unroll
        for (int r = 0; r < VPL; r += 4) {
            #ifdef VF_TRELLIS_MOE
            const vec<X, 4> g4 = vec<X, 4>(*(const device packed_vec<X, 4>*)(in + base + r));
            vec<X, 4> u4 = vec<X, 4>(0);
            if constexpr (DN) u4 = vec<X, 4>(*(const device packed_vec<X, 4>*)(in + K + base + r));
            #else
            const vec<X, 4> g4 = trellis_load_in4(x, size_t(m), size_t(first + base + r), size_t(K), size_t(rows));
            #endif
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #ifdef VF_TRELLIS_MOE
                const float val = DN ? trellis_swiglu(float(g4[c]), float(u4[c]), limit) : float(g4[c]);
                #else
                const float val = float(g4[c]);
                #endif
                u[r + c] = as_type<float>(as_type<uint>(val) ^ (((s_word >> (bit0 + uint(r + c))) & 1u) << 31));
            }
        }
        if (sg == 0u) {
            float g = 0.0f;
            if (lane < 8u) {
                const int idx = int(lane) * XG;
                #ifdef VF_TRELLIS_MOE
                const float raw = DN ? trellis_swiglu(float(in[idx]), float(in[K + idx]), limit) : float(in[idx]);
                #else
                const float raw = trellis_load_in1(x, size_t(m), size_t(first + idx), size_t(K), size_t(rows));
                #endif
                g = with_sign(raw, mask, first + idx);
            }
            #pragma unroll
            for (uint dl = 1u; dl < 8u; dl <<= 1) {
                const bool up = (lane & dl) != 0u;
                const float peer = simd_shuffle_xor(g, dl);
                g = up ? (peer - g) : (g + peer);
            }
            if (lane < 8u) sums[lane] = float(XG) * g;
        }
        #pragma unroll
        for (int h = 1; h < VPL; h <<= 1) {
            #pragma unroll
            for (int r = 0; r < VPL; ++r) {
                if ((r & h) == 0) {
                    const float a = u[r], b2 = u[r + h];
                    u[r] = a + b2;
                    u[r + h] = a - b2;
                }
            }
        }
        #pragma unroll
        for (uint dl = 1u; dl < 32u; dl <<= 1) {
            const bool up = (lane & dl) != 0u;
            #pragma unroll
            for (int r = 0; r < VPL; ++r) {
                const float peer = simd_shuffle_xor(u[r], dl);
                u[r] = up ? (peer - u[r]) : (u[r] + peer);
            }
        }
        alignas(16) threadgroup float rot_tmp[ROT];
        #pragma unroll
        for (int r = 0; r < VPL; r += 4) {
            *(threadgroup float4*)(rot_tmp + base + r) = float4(u[r], u[r + 1], u[r + 2], u[r + 3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int i = tid + pass * 256;
            const float v0 = rot_tmp[i + 0 * 512], v1 = rot_tmp[i + 1 * 512];
            const float v2 = rot_tmp[i + 2 * 512], v3 = rot_tmp[i + 3 * 512];
            const float v4 = rot_tmp[i + 4 * 512], v5 = rot_tmp[i + 5 * 512];
            const float v6 = rot_tmp[i + 6 * 512], v7 = rot_tmp[i + 7 * 512];
            const float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
            const float a4 = v4 + v5, a5 = v4 - v5, a6 = v6 + v7, a7 = v6 - v7;
            const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
            const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
            out[i + 0 * 512] = half((b0 + b4) / 64.0f);
            out[i + 1 * 512] = half((b1 + b5) / 64.0f);
            out[i + 2 * 512] = half((b2 + b6) / 64.0f);
            out[i + 3 * 512] = half((b3 + b7) / 64.0f);
            out[i + 4 * 512] = half((b0 - b4) / 64.0f);
            out[i + 5 * 512] = half((b1 - b5) / 64.0f);
            out[i + 6 * 512] = half((b2 - b6) / 64.0f);
            out[i + 7 * 512] = half((b3 - b7) / 64.0f);
        }
    #ifndef VF_TRELLIS_ROT8192_SCALAR
    } else if constexpr (ROT == 8192) {
        constexpr int VPL = 32;
        const int tid = int(thread_position_in_threadgroup.x);
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const int m = int(threadgroup_position_in_grid.y);
        const int first = int(threadgroup_position_in_grid.x) * ROT;
        device half* out = xh + size_t(m) * size_t(K) + size_t(first);
        device float* sums = xsum + size_t(m) * size_t(K / XG) + size_t(first / XG);

        #ifdef VF_TRELLIS_MOE
        const size_t source = DN ? size_t(m) : (ORDERED_X ? size_t(order[m]) : size_t(m)) / size_t(TOPK);
        const device X* in = x + source * size_t(DN ? 2 * K : K) + size_t(first);
        const auto mask = signs + size_t(experts[m]) * SIGN_STRIDE;
        #else
        const auto mask = signs;
        #endif

        const int base = tid * VPL;
        const uint s_word = mask[(first + base) >> 5];
        float u[VPL];
        #pragma unroll
        for (int r = 0; r < VPL; r += 4) {
            #ifdef VF_TRELLIS_MOE
            const vec<X, 4> g4 = vec<X, 4>(*(const device packed_vec<X, 4>*)(in + base + r));
            vec<X, 4> u4 = vec<X, 4>(0);
            if constexpr (DN) u4 = vec<X, 4>(*(const device packed_vec<X, 4>*)(in + K + base + r));
            #else
            const vec<X, 4> g4 = trellis_load_in4(x, size_t(m), size_t(first + base + r), size_t(K), size_t(rows));
            #endif
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #ifdef VF_TRELLIS_MOE
                const float val = DN ? trellis_swiglu(float(g4[c]), float(u4[c]), limit) : float(g4[c]);
                #else
                const float val = float(g4[c]);
                #endif
                u[r + c] = as_type<float>(as_type<uint>(val) ^ (((s_word >> uint(r + c)) & 1u) << 31));
            }
        }
        if (sg == 0u) {
            float g = 0.0f;
            if (lane < 16u) {
                const int idx = int(lane) * XG;
                #ifdef VF_TRELLIS_MOE
                const float raw = DN ? trellis_swiglu(float(in[idx]), float(in[K + idx]), limit) : float(in[idx]);
                #else
                const float raw = trellis_load_in1(x, size_t(m), size_t(first + idx), size_t(K), size_t(rows));
                #endif
                g = with_sign(raw, mask, first + idx);
            }
            #pragma unroll
            for (uint dl = 1u; dl < 16u; dl <<= 1) {
                const bool up = (lane & dl) != 0u;
                const float peer = simd_shuffle_xor(g, dl);
                g = up ? (peer - g) : (g + peer);
            }
            if (lane < 16u) sums[lane] = float(XG) * g;
        }
        #pragma unroll
        for (int h = 1; h < VPL; h <<= 1) {
            #pragma unroll
            for (int r = 0; r < VPL; ++r) {
                if ((r & h) == 0) {
                    const float a = u[r], b2 = u[r + h];
                    u[r] = a + b2;
                    u[r + h] = a - b2;
                }
            }
        }
        #pragma unroll
        for (uint dl = 1u; dl < 32u; dl <<= 1) {
            const bool up = (lane & dl) != 0u;
            #pragma unroll
            for (int r = 0; r < VPL; ++r) {
                const float peer = simd_shuffle_xor(u[r], dl);
                u[r] = up ? (peer - u[r]) : (u[r] + peer);
            }
        }
        alignas(16) threadgroup float rot_tmp[ROT];
        #pragma unroll
        for (int r = 0; r < VPL; r += 4) {
            *(threadgroup float4*)(rot_tmp + base + r) = float4(u[r], u[r + 1], u[r + 2], u[r + 3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int i = tid + pass * 256;
            const float v0 = rot_tmp[i + 0 * 1024], v1 = rot_tmp[i + 1 * 1024];
            const float v2 = rot_tmp[i + 2 * 1024], v3 = rot_tmp[i + 3 * 1024];
            const float v4 = rot_tmp[i + 4 * 1024], v5 = rot_tmp[i + 5 * 1024];
            const float v6 = rot_tmp[i + 6 * 1024], v7 = rot_tmp[i + 7 * 1024];
            const float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
            const float a4 = v4 + v5, a5 = v4 - v5, a6 = v6 + v7, a7 = v6 - v7;
            const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
            const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
            out[i + 0 * 1024] = half((b0 + b4) / 64.0f);
            out[i + 1 * 1024] = half((b1 + b5) / 64.0f);
            out[i + 2 * 1024] = half((b2 + b6) / 64.0f);
            out[i + 3 * 1024] = half((b3 + b7) / 64.0f);
            out[i + 4 * 1024] = half((b0 - b4) / 64.0f);
            out[i + 5 * 1024] = half((b1 - b5) / 64.0f);
            out[i + 6 * 1024] = half((b2 - b6) / 64.0f);
            out[i + 7 * 1024] = half((b3 - b7) / 64.0f);
        }
    #endif
    } else {
        const int tid = int(thread_position_in_threadgroup.x);
        const int m = int(threadgroup_position_in_grid.y);
        const int first = int(threadgroup_position_in_grid.x) * ROT;
        device half* out = xh + size_t(m) * K + first;
        device float* sums = xsum + size_t(m) * (K / XG) + first / XG;

        #ifdef VF_TRELLIS_MOE
        const size_t source = DN ? size_t(m) : (ORDERED_X ? size_t(order[m]) : size_t(m)) / size_t(TOPK);
        const device X* in = x + source * size_t(DN ? 2 * K : K) + size_t(first);
        const auto mask = signs + size_t(experts[m]) * SIGN_STRIDE;
        auto read = [&](int i) {
            if constexpr (DN) return trellis_swiglu(float(in[i]), float(in[K + i]), limit);
            return float(in[i]);
        };
        #else
        const auto mask = signs;
        auto read = [&](int i) {
            return trellis_load_in1(x, size_t(m), size_t(first + i), size_t(K), size_t(rows));
        };
        #endif
        threadgroup float values[ROT];
        for (int i = tid; i < ROT; i += 128) values[i] = with_sign(read(i), mask, first + i);
        // Summing a split of the FWHT before rounding keeps only the first
        // column of its inner transform. Apply the remaining butterflies to it.
        if (tid < GROUPS) {
            float v[GROUPS];
            for (int i = 0; i < GROUPS; ++i) v[i] = with_sign(read(i * XG), mask, first + i * XG);
            for (int h = 1; h < GROUPS; h *= 2) {
                for (int j = 0; j < GROUPS; j += 2 * h) {
                    for (int i = j; i < j + h; ++i) {
                        const float a = v[i], b = v[i + h];
                        v[i] = a + b;
                        v[i + h] = a - b;
                    }
                }
            }
            sums[tid] = float(XG) * v[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int h = 1; h < ROT; h *= 2) {
            for (int p = tid; p < ROT / 2; p += 128) {
                const int i = (p / h) * (2 * h) + p % h;
                const float a = values[i], b = values[i + h];
                values[i] = a + b;
                values[i + h] = a - b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (int i = tid; i < ROT; i += 128) out[i] = half(values[i] / 64.0f);
    }
)metal";

inline constexpr auto codes_header = R"metal(
template <int STEP, int FINE, typename Words>
inline uchar4 decode_quad(Words words, int q);

template <int W, int STEP, int FINE>
struct Tile {
    const device uint* base;
    int stride;

    inline uint packet_word(int g, int w) const {
        constexpr int GW = W / 4;
        const int ordered = w < 4 ? 4 * g + w : 16 + g * (GW - 4) + w - 4;
        return base[(ordered / 4 * stride) * 4 + ordered % 4];
    }

    inline uint coarse(int w) const {
        constexpr int CW = STEP / 2;
        return packet_word(w / CW, FINE * 2 + w % CW);
    }

    inline uint fine(int w) const {
        constexpr int FW = FINE == 0 ? 1 : FINE * 2;
        return packet_word(w / FW, w % FW);
    }

    inline uchar4 quad(int q) const {
        return decode_quad<STEP, FINE>(*this, q);
    }
};

template <int STEP, int FINE, typename Words>
inline uchar4 decode_quad(Words words, int q) {
    constexpr uint syav[] = {0x229c08b7, 0x1721c301, 0x1cbe79b1, 0xef93fded};
    constexpr uint k0[] = {0xa4b0a0d3, 0x56a38bfb, 0x67bc822d, 0xed744423};
    constexpr uint k1[] = {0xca260199, 0xe0a3bae7, 0x30541ca5, 0x6764aa37};
    constexpr uint nibble = 0x0f0f0f0f;
    const int end = (q + 1) * STEP;
    const int hi = (end / 32 + 2 * STEP - 1) % (2 * STEP);
    const int shift = end % 32;
    uint state = words.coarse(hi);
    if (shift != 0) state = (state << shift) | (words.coarse((hi + 1) % (2 * STEP)) >> (32 - shift));
    const int phase = q % 4;
    if constexpr (FINE == 0) {
        const uint r = state * syav[phase];
        return as_type<uchar4>(r + (r & 0x87878787u) * 17u);
    } else {
        if constexpr (STEP == 6) state &= 0x00ffffffu;
        const uint a = state * k0[phase];
        uint c = (a & nibble) + ((a >> 4) & nibble);
        if constexpr (STEP != 6) c += (state * k1[phase]) & nibble;
        if constexpr (FINE == 2) {
            return as_type<uchar4>(c + 4u * ((words.fine(q / 4) >> (2 * phase)) & 0x03030303));
        } else if constexpr (FINE == 3) {
            const int start = 3 * (q / 8);
            const int t = q % 8;
            uint f;
            if (t < 6) {
                f = (words.fine(start + t / 2) >> (3 * (t % 2))) & 0x07070707u;
            } else if (t == 6) {
                f = ((words.fine(start) >> 6) & 0x03030303u) |
                    ((words.fine(start + 1) >> 4) & 0x04040404u);
            } else {
                f = ((words.fine(start + 1) >> 7) & 0x01010101u) |
                    ((words.fine(start + 2) >> 5) & 0x06060606u);
            }
            return as_type<uchar4>(4u * c + 7u * f);
        } else {
            return as_type<uchar4>(4u * c + 3u * ((words.fine(q / 2) >> (4 * (q % 2))) & nibble));
        }
    }
}

template <int K, int W, int STEP, int FINE, bool GROUPED = false>
inline Tile<W, STEP, FINE> open_tile(const device uint* w, int r, int c) {
    constexpr int KT = K / 16;
    if constexpr (GROUPED) {
        const size_t packet = (size_t(r) * KT + c / 4 * 4) * W + (c % 4) * 4;
        return {w + packet, 4};
    }
    constexpr int REM = KT % 32;
    const int g = c / 32;
    const int stride = REM != 0 && g == KT / 32 ? REM : 32;
    const size_t packet = (size_t(r) * KT + g * 32) * W + (c % 32) * 4;
    return {w + packet, stride};
}
)metal";

inline constexpr auto decode_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int S = K / XG;
    const int n = int(thread_position_in_grid.x);
    const int first_row = int(threadgroup_position_in_grid.y) * MT;
    const int split = int(threadgroup_position_in_grid.z);
    float acc[MT] = {};
    const int first = split * XG;
    #ifdef VF_TRELLIS_MOE
    const device uint* bank = w + size_t(experts[first_row]) * (size_t(N / 16) * (K / 16) * W);
    constexpr bool grouped = GROUPED;
    #else
    const device uint* bank = w;
    constexpr bool grouped = false;
    #endif
    for (int c = first; c < first + XG; c += 16) {
        const auto tile = open_tile<K, W, STEP, FINE, grouped>(bank, n / 16, c / 16);
        const int r4 = (n % 16) * 4;
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const float4 b0 = float4(tile.quad(r4 + pair));
            const float4 b1 = float4(tile.quad(r4 + pair + 2));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (first_row + m < rows) {
                    const device half* p0 = xh + size_t(first_row + m) * K + c + 4 * pair;
                    const device half* p1 = p0 + 8;
                    const float s0_0 = float(p0[0]) * b0[0] + float(p0[1]) * b0[1];
                    const float s1_0 = float(p1[0]) * b1[0] + float(p1[1]) * b1[1];
                    acc[m] = acc[m] + (s0_0 + s1_0);
                    const float s0_1 = float(p0[2]) * b0[2] + float(p0[3]) * b0[3];
                    const float s1_1 = float(p1[2]) * b1[2] + float(p1[3]) * b1[3];
                    acc[m] = acc[m] + (s0_1 + s1_1);
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int row = first_row + m;
        if (row < rows) {
            const float offset = centre * xsum[size_t(row) * S + split];
            partial[(size_t(row) * S + split) * N + n] = (acc[m] * 64.0f) - offset;
        }
    }
)metal";

inline constexpr auto finish_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    const int tid = int(thread_position_in_threadgroup.x);
    const int base = int(threadgroup_position_in_grid.x) * 128;
    const int m = int(threadgroup_position_in_grid.y);
    const int n = base + tid;
    const int lane = int(thread_index_in_simdgroup);
    threadgroup float vals[128];
    float sum = 0.0f;
    for (int s = 0; s < S; ++s) sum += partial[(size_t(m) * S + s) * N + n];
    #ifdef VF_TRELLIS_MOE
    const uint expert = experts[m];
    const auto mask = signs + size_t(expert) * (N / 32);
    const float normalized_scale = float(scale[size_t(expert) * N + n]) * rs_scale;
    #else
    const auto mask = signs + K / 32;
    const float normalized_scale = float(scale[n]) * rs_scale;
    #endif
    float v = sum * normalized_scale;
    for (uint bit = 1; bit < 32; bit *= 2) {
        const float p = simd_shuffle_xor(v, bit);
        v = (uint(lane) & bit) ? p - v : v + p;
    }
    vals[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int h = 32; h < 128; h *= 2) {
        if (tid < 64) {
            const int i = (tid / h) * (2 * h) + tid % h;
            const float a = vals[i], b = vals[i + h];
            vals[i] = a + b;
            vals[i + h] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #ifdef VF_TRELLIS_MOE
    const float result = with_sign(vals[tid], mask, n);
    if constexpr (DN) {
        y[size_t(m) * N + n] = Y(result * route_w[m]);
    } else {
        y[size_t(m) * N + n] = Y(result);
    }
    #else
    y[size_t(m) * N + n] = bfloat(with_sign(vals[tid], mask, n));
    #endif
)metal";

struct CodeParameters {
    int step;
    int fine;
    float centre;
};

inline CodeParameters parameters(TrellisCode code) {
    constexpr float syav_centre = 32347.0f / 256.0f;
    switch (code) {
        case TrellisCode::T2:   return {8, 0, syav_centre};
        case TrellisCode::T2p5: return {10, 0, syav_centre};
        case TrellisCode::T3:   return {12, 0, syav_centre};
        case TrellisCode::T3p5: return {6, 2, 21.0f};
        case TrellisCode::T4:   return {8, 2, 28.5f};
        case TrellisCode::T5:   return {8, 3, 114.5f};
        case TrellisCode::T6:   return {8, 4, 112.5f};
    }
    throw std::invalid_argument("unknown trellis code");
}

inline std::tuple<int, int, int> rotate_grid(int rows, int k, int rot,
                                             bool vec2048 = true, bool vec8192 = true) {
    if (rot <= 256) {
        const size_t total_blocks = size_t(rows) * size_t(k / rot);
        const size_t total_tgs = (total_blocks + 7u) / 8u;
        constexpr size_t max_x_tgs = 32768u;
        const int gx_tgs = total_tgs > max_x_tgs ? int(max_x_tgs) : int(total_tgs);
        const int gy_tgs = total_tgs > max_x_tgs ? int((total_tgs + max_x_tgs - 1u) / max_x_tgs) : 1;
        return {256 * gx_tgs, gy_tgs, 1};
    }
    const int tg = (rot == 4096 || (rot == 2048 && vec2048) || (rot == 8192 && vec8192)) ? 256 : threads;
    const int64_t gx = static_cast<int64_t>(tg) * static_cast<int64_t>(k / rot);
    if (gx > std::numeric_limits<int>::max() || rows > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("trellis rotate grid exceeds int32 range");
    }
    return {static_cast<int>(gx), rows, 1};
}

inline std::tuple<int, int, int> rotate_tgroup(int rot, bool vec2048 = true, bool vec8192 = true) {
    return {(rot <= 256 || rot == 4096 || (rot == 2048 && vec2048) || (rot == 8192 && vec8192)) ? 256 : threads, 1, 1};
}

inline std::atomic<uint64_t> grouped_rotate_8x1024_hits{0};

inline bool grouped_rotate_enabled() {
    // Set VESPERFORGE_TRELLIS_GROUPED_ROTATE=0 to materialize the [rows, 8192] transpose copy before rotation.
    const char* value = std::getenv("VESPERFORGE_TRELLIS_GROUPED_ROTATE");
    return !(value && std::string_view(value) == "0");
}

inline const array* peel_grouped_8x1024_input(const array& x, int rows, int k) {
    if (!grouped_rotate_enabled() || mx::default_device() != mx::Device::gpu ||
        k != 8192 || rows < 2 || x.ndim() != 2 || x.shape(0) != rows || x.shape(1) != 8192 ||
        x.dtype() != mx::bfloat16) {
        return nullptr;
    }
    const array* cur = &x;
    for (int depth = 0; depth < 8 && cur->status() == array::Status::unscheduled &&
                        cur->has_primitive() && cur->inputs().size() == 1; ++depth) {
        const std::string_view op = cur->primitive().name();
        if (op == "Reshape" || op == "Copy" || op == "Contiguous" ||
            (op == "AsType" && cur->inputs()[0].dtype() == mx::bfloat16)) {
            if (cur->size() != static_cast<size_t>(rows) * 8192u) return nullptr;
            cur = &cur->inputs()[0];
            continue;
        }
        if (op == "Transpose") {
            if (cur->ndim() != 3 || cur->shape(0) != rows || cur->shape(1) != 8 ||
                cur->shape(2) != 1024) {
                return nullptr;
            }
            if (static_cast<const mx::Transpose&>(cur->primitive()).state() !=
                std::vector<int>{1, 0, 2}) {
                return nullptr;
            }
            const array& src = cur->inputs()[0];
            if (src.ndim() == 3 && src.shape(0) == 8 && src.shape(1) == rows &&
                src.shape(2) == 1024 && src.dtype() == mx::bfloat16 &&
                is_known_row_contiguous(src)) {
                return &src;
            }
            return nullptr;
        }
        break;
    }
    return nullptr;
}

inline std::vector<array> rotate(const TrellisLinearEntry& tr, const array& x) {
    const int rows = x.shape(0);
    if (rows == 0) {
        return {mx::zeros({0, tr.k}, mx::float16),
                mx::zeros({0, tr.k / rotation_group(tr.rot_in)}, mx::float32)};
    }
    static const auto kernel = vf::metal_kernel(
        "trellis_rotate", {"x", "signs", "rows"}, {"xh", "xsum"}, rotate_source, signs_header);
    static const auto scalar_2048_kernel = vf::metal_kernel(
        "trellis_rotate_scalar2048", {"x", "signs", "rows"}, {"xh", "xsum"}, rotate_source,
        std::string("#define VF_TRELLIS_ROT2048_SCALAR\n") + signs_header);
    static const auto scalar_8192_kernel = vf::metal_kernel(
        "trellis_rotate_scalar8192", {"x", "signs", "rows"}, {"xh", "xsum"}, rotate_source,
        std::string("#define VF_TRELLIS_ROT8192_SCALAR\n") + signs_header);
    static const auto grouped_kernel = vf::metal_kernel(
        "trellis_rotate_grouped_8x1024", {"x", "signs", "rows"}, {"xh", "xsum"}, rotate_source,
        std::string("#define VF_TRELLIS_GROUPED_8X1024 1\n") + signs_header);
    static const auto grouped_scalar_2048_kernel = vf::metal_kernel(
        "trellis_rotate_scalar2048_grouped_8x1024", {"x", "signs", "rows"}, {"xh", "xsum"},
        rotate_source,
        std::string("#define VF_TRELLIS_GROUPED_8X1024 1\n#define VF_TRELLIS_ROT2048_SCALAR\n") +
            signs_header);
    static const auto grouped_scalar_8192_kernel = vf::metal_kernel(
        "trellis_rotate_scalar8192_grouped_8x1024", {"x", "signs", "rows"}, {"xh", "xsum"},
        rotate_source,
        std::string("#define VF_TRELLIS_GROUPED_8X1024 1\n#define VF_TRELLIS_ROT8192_SCALAR\n") +
            signs_header);
    const bool gpu_active = mx::default_device() == mx::Device::gpu;
    const bool use_vec2048 = tr.rot_in == 2048 && gpu_active && rotate_2048_vec_enabled();
    const bool use_vec8192 = tr.rot_in == 8192 && gpu_active && rotate_8192_vec_enabled();
    if (use_vec2048) {
        rotate_2048_vec_hits.fetch_add(1, std::memory_order_relaxed);
    }
    if (use_vec8192) {
        rotate_8192_vec_hits.fetch_add(1, std::memory_order_relaxed);
    }
    const array* grouped_src = peel_grouped_8x1024_input(x, rows, tr.k);
    const bool grouped = grouped_src != nullptr;
    if (grouped) {
        grouped_rotate_8x1024_hits.fetch_add(1, std::memory_order_relaxed);
    }
    const auto& kfn = grouped
        ? ((tr.rot_in == 2048 && !use_vec2048)
               ? grouped_scalar_2048_kernel
               : ((tr.rot_in == 8192 && !use_vec8192) ? grouped_scalar_8192_kernel : grouped_kernel))
        : ((tr.rot_in == 2048 && !use_vec2048)
               ? scalar_2048_kernel
               : ((tr.rot_in == 8192 && !use_vec8192) ? scalar_8192_kernel : kernel));
    const array& input = grouped ? *grouped_src : x;
    return kfn(
        {input, tr.signs_concat, array(rows)},
        {{rows, tr.k}, {rows, tr.k / rotation_group(tr.rot_in)}},
        {mx::float16, mx::float32}, rotate_grid(rows, tr.k, tr.rot_in, use_vec2048, use_vec8192),
        rotate_tgroup(tr.rot_in, use_vec2048, use_vec8192),
        {{"X", input.dtype()}, {"K", tr.k}, {"ROT", tr.rot_in}},
        std::nullopt, false, mx::Device::gpu);
}

inline array finish(const TrellisLinearEntry& tr, const array& partial) {
    static const auto kernel = vf::metal_kernel(
        "trellis_finish", {"partial", "scale", "signs", "rs_scale"},
        {"y"}, finish_source, signs_header);
    const int rows = partial.shape(0);
    return kernel({partial, tr.rscale, tr.signs_concat, array(rscale_normalizer(tr.rot_in))},
                  {{rows, tr.n}}, {mx::bfloat16}, {tr.n, rows, 1}, {threads, 1, 1},
                  {{"N", tr.n}, {"K", tr.k}, {"S", partial.shape(1)}},
                  std::nullopt, false, mx::Device::gpu)[0];
}

inline array dense_decode(const TrellisLinearEntry& tr, const array& x) {
    static const auto kernel = vf::metal_kernel(
        "trellis_dense_decode", {"w", "xh", "xsum", "rows", "centre"}, {"partial"},
        decode_source, codes_header);
    const int rows = x.shape(0);
    const int passes = (rows + decode_tile_rows - 1) / decode_tile_rows;
    const int mt = (rows + passes - 1) / passes;
    const int xg = rotation_group(tr.rot_in);
    const int splits = tr.k / xg;
    const auto spec = parameters(tr.code);
    const auto rotated = rotate(tr, x);
    const auto partial = kernel(
        {tr.words, rotated[0], rotated[1], array(rows), array(spec.centre)},
        {{rows, splits, tr.n}}, {mx::float32}, {tr.n, passes, splits}, {threads, 1, 1},
        {{"K", tr.k}, {"N", tr.n}, {"XG", xg}, {"MT", mt}, {"W", static_cast<int>(tr.code)},
         {"STEP", spec.step}, {"FINE", spec.fine}}, std::nullopt, false, mx::Device::gpu)[0];
    return finish(tr, partial);
}

inline constexpr auto nax_rotate_header = R"metal(
template <int K, int KR, int ROT, int XG, int XHS>
inline void trellis_rotate_rows(const device bfloat* x, const device uint* signs, int k0, int rows,
                                int g_count,
                                threadgroup float* xs, threadgroup half* xh, threadgroup float* xsum_t,
                                uint tid, uint lane, uint sg) {
    #pragma clang fp reassociate(off) contract(off)
    constexpr int T = 256;
    if constexpr (ROT <= 512) {
        constexpr int VPL = ROT / 32;
        const int nbk = g_count;
        for (int t = int(sg); t < rows * nbk; t += T / 32) {
            const int mt = t / nbk;
            const int b = t % nbk;
            const device uint16_t* xm = (const device uint16_t*)x + size_t(mt) * K;
            const int j = b * ROT + int(lane) * VPL;
            const int j0 = k0 + j;
            float u[VPL];
            #pragma unroll
            for (int r = 0; r < VPL; ++r) {
                const float v = as_type<float>(uint(xm[j0 + r]) << 16);
                u[r] = with_sign(v, signs, j0 + r);
            }
            if (lane == 0u) xsum_t[mt * nbk + b] = float(ROT) * u[0];
            #pragma unroll
            for (int h = 1; h < VPL; h <<= 1) {
                #pragma unroll
                for (int r = 0; r < VPL; ++r) {
                    if ((r & h) == 0) {
                        const float a = u[r], b2 = u[r + h];
                        u[r] = a + b2;
                        u[r + h] = a - b2;
                    }
                }
            }
            #pragma unroll
            for (uint dl = 1; dl < 32u; dl <<= 1) {
                const bool up = (lane & dl) != 0u;
                #pragma unroll
                for (int r = 0; r < VPL; ++r) {
                    const float yv = simd_shuffle_xor(u[r], dl);
                    u[r] = up ? yv - u[r] : u[r] + yv;
                }
            }
            #pragma unroll
            for (int r = 0; r < VPL; ++r) xh[mt * XHS + j + r] = half(u[r] * (1.0f / 64.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        // ROT == KR when ROT > 512. ROT > KR is routed to trellis::rotate.
        constexpr int G = KR / XG;
        constexpr int PPT = KR / T, M8 = KR / 8;
        constexpr int MPT = (M8 + T - 1) / T;
        for (int mt = 0; mt < rows; ++mt) {
            const device uint16_t* xm = (const device uint16_t*)x + size_t(mt) * K;
            if (tid < uint(G)) {
                float sv[G];
                #pragma unroll
                for (int i = 0; i < G; ++i) {
                    const int idx = k0 + i * XG;
                    sv[i] = with_sign(as_type<float>(uint(xm[idx]) << 16), signs, idx);
                }
                for (int h = 1; h < G; h <<= 1) {
                    for (int j = 0; j < G; j += 2 * h) {
                        for (int i = j; i < j + h; ++i) {
                            const float a = sv[i], b = sv[i + h];
                            sv[i] = a + b;
                            sv[i + h] = a - b;
                        }
                    }
                }
                xsum_t[mt * G + int(tid)] = float(XG) * sv[tid];
            }
            {
                float u[PPT];
                const int jl = (int(tid) >> 5) * M8 + int(lane) * PPT;
                const int j0 = k0 + jl;
                const device packed_ushort2* xp = (const device packed_ushort2*)(xm + j0);
                #pragma unroll
                for (int r2 = 0; r2 < PPT / 2; ++r2) {
                    const ushort2 pv = xp[r2];
                    const float v0 = as_type<float>(uint(pv.x) << 16), v1 = as_type<float>(uint(pv.y) << 16);
                    u[2 * r2] = with_sign(v0, signs, j0 + 2 * r2);
                    u[2 * r2 + 1] = with_sign(v1, signs, j0 + 2 * r2 + 1);
                }
                #pragma unroll
                for (int h = 1; h < PPT; h <<= 1) {
                    #pragma unroll
                    for (int r = 0; r < PPT; ++r) {
                        if ((r & h) == 0) {
                            const float a = u[r], b = u[r + h];
                            u[r] = a + b;
                            u[r + h] = a - b;
                        }
                    }
                }
                #pragma unroll
                for (uint dl = 1; dl < 32u; dl <<= 1) {
                    const bool up = (lane & dl) != 0u;
                    #pragma unroll
                    for (int r = 0; r < PPT; ++r) {
                        const float yv = simd_shuffle_xor(u[r], dl);
                        u[r] = up ? yv - u[r] : u[r] + yv;
                    }
                }
                #pragma unroll
                for (int r = 0; r < PPT; ++r) xs[jl + r] = u[r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int mi = 0; mi < MPT; ++mi) {
                const int m = int(tid) + mi * T;
                if (m < M8) {
                    float o[8];
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) o[g] = xs[g * M8 + m];
                    #pragma unroll
                    for (int h = 1; h < 8; h <<= 1) {
                        #pragma unroll
                        for (int g = 0; g < 8; ++g) {
                            if ((g & h) == 0) {
                                const float a = o[g], b = o[g + h];
                                o[g] = a + b;
                                o[g + h] = a - b;
                            }
                        }
                    }
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) xh[mt * XHS + g * M8 + m] = half(o[g] * (1.0f / 64.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
)metal";

inline constexpr auto nax_rows_header = R"metal(
// A lane holds one four-row group of the tile and the previous group's
// last word. The codebook decoder uses the same word windows as Tile.
template <int W, int STEP, int FINE>
struct TrellisRowGroup {
    uint4 first;
    uint previous;
    uint tail[W > 16 ? W / 4 - 4 : 1];

    inline uint coarse(int i) const {
        if (i == 2 * STEP - 1) return previous;
        if constexpr (FINE == 0) return i < 4 ? first[i] : tail[i - 4];
        return tail[2 * FINE - 4 + i];
    }

    inline uint fine(int i) const {
        return i < 4 ? first[i] : tail[i - 4];
    }
};

template <int K, int W, int STEP, int FINE, bool GROUPED = false>
inline TrellisRowGroup<W, STEP, FINE> trellis_load_row_group(const device uint4* row, int col, int group) {
    constexpr int NB = W / 4 - 4, REM = (K / 16) % 32;
    const int stride = GROUPED ? 4 : (REM > 0 && col / 32 == K / 512 ? REM : 32);
    constexpr int block_cols = GROUPED ? 4 : 32;
    const device uint4* tile = row + (col / block_cols) * (W / 4 * block_cols) + col % block_cols;
    TrellisRowGroup<W, STEP, FINE> words;
    words.first = tile[group * stride];
    if constexpr (NB > 0) {
        const int prev = ((group + 3) & 3) * NB + NB - 1;
        words.previous = tile[(4 + prev / 4) * stride][prev % 4];
        #pragma unroll
        for (int i = 0; i < NB; ++i) {
            const int j = group * NB + i;
            words.tail[i] = tile[(4 + j / 4) * stride][j % 4];
        }
    } else {
        words.previous = tile[((group + 3) & 3) * stride].w;
    }
    return words;
}

struct T6RegWords {
    uint4 f0, f1, c;
    uint prev;

    inline uint coarse(int i) const { return i == 15 ? prev : c[i]; }
    inline uint fine(int i) const { return i < 4 ? f0[i] : f1[i - 4]; }
};

template <int K, int W, int STEP, int FINE>
inline auto trellis_load_nax_row_group(const device uint4* row, int col, int group, uint lane) {
    if constexpr (W == 48 && STEP == 8 && FINE == 4) {
        constexpr int REM = (K / 16) % 32;
        const int stride = REM > 0 && col / 32 == K / 512 ? REM : 32;
        const device uint4* tile = row + (col / 32) * (12 * 32) + col % 32;
        const uint4 f0 = tile[group * stride];
        const uint4 f1 = tile[(4 + 2 * group) * stride];
        const uint4 c = tile[(5 + 2 * group) * stride];
        // Eight lanes share a four-row group. Read the last coarse word of the previous group.
        return T6RegWords{f0, f1, c, simd_shuffle(c.w, (lane + 24u) & 31u)};
    } else {
        return trellis_load_row_group<K, W, STEP, FINE>(row, col, group);
    }
}

inline uint f2bf(float f) {
    const uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u >> 16) | 0x40u;
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

inline void fwht128_simd(thread float* z, uint lane) {
    #pragma clang fp reassociate(off) contract(off)
    float a, b;
    a = z[0]; b = z[1]; z[0] = a + b; z[1] = a - b;
    a = z[2]; b = z[3]; z[2] = a + b; z[3] = a - b;
    a = z[0]; b = z[2]; z[0] = a + b; z[2] = a - b;
    a = z[1]; b = z[3]; z[1] = a + b; z[3] = a - b;
    #pragma unroll
    for (uint dl = 1; dl < 32u; dl <<= 1) {
        const bool up = (lane & dl) != 0u;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float y = simd_shuffle_xor(z[q], dl);
            z[q] = up ? y - z[q] : z[q] + y;
        }
    }
}
)metal";

inline constexpr auto nax_rows_setup = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int W4 = W / 4;
    constexpr int XG_STEPS = XG / 128;
    constexpr int S_TOTAL = K / XG;
    constexpr int BASE_B = S_TOTAL / NSPLIT;
    constexpr int REM_B = S_TOTAL % NSPLIT;
    constexpr int G_MAX = BASE_B + (REM_B > 0 ? 1 : 0);
    constexpr float norm = as_type<float>(uint(NORM_BITS));
    constexpr float centre = as_type<float>(uint(CENTRE_BITS));
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup uint4 stage[8 * 128];
    threadgroup float xsum_t[M_CAP * G_MAX];
    const int tg = int(threadgroup_position_in_grid.x);
    const int blk = NSPLIT > 1 ? (tg / NSPLIT) : tg;
    const int split = NSPLIT > 1 ? (tg % NSPLIT) : 0;
    const int b_begin = NSPLIT > 1 ? (split * BASE_B + min(split, REM_B)) : 0;
    const int b_end = NSPLIT > 1 ? (b_begin + BASE_B + (split < REM_B ? 1 : 0)) : S_TOTAL;
    const int g_count = b_end - b_begin;
    const int steps = g_count * XG_STEPS;
    const int k0 = b_begin * XG;
    threadgroup uchar* b_sg = (threadgroup uchar*)(stage + sg * 128);
    const int dg = int(lane) >> 3, dt = int(lane) & 7;
    const device uint4* wrow = (const device uint4*)w + size_t(blk * 8 + int(sg)) * (K / 16) * W4;

    auto words = trellis_load_nax_row_group<K, W, STEP, FINE>(wrow, k0 / 16 + dt, dg, lane);
)metal";

inline constexpr auto nax_rows_source = R"metal(
    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using InputB = metal::tensor<threadgroup uchar, Extents, metal::tensor_inline>;
    InputB tb(b_sg, Extents(128, 16), Strides{1, 128});
#ifdef TRELLIS_NAX_FUSED
    using InputA = metal::tensor<threadgroup half, Extents, metal::tensor_inline>;
    // One MMA covers a whole 128-column step. The fused route reads the rotated
    // rows in place, so its slice keeps the live row count as a dynamic extent.
    InputA ta(xh, Extents(KR, rows), Strides{1, XHS});
    using SliceA = decltype(ta.template slice<128, metal::dynamic_extent>(0, 0));
#else
    using InputA = metal::tensor<device half, Extents, metal::tensor_inline>;
    InputA ta((device half*)xd, Extents(K, rows), Strides{1, K});
    using SliceA = decltype(ta.template slice<128, metal::dynamic_extent>(0, 0));
#endif
    constexpr int TILE_M = M_CAP > 16 ? 32 : 16;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, 16, 128, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ct_c = op.template get_destination_cooperative_tensor<SliceA, InputB, float>();
    auto total_c = op.template get_destination_cooperative_tensor<SliceA, InputB, float>();
    if constexpr (NSPLIT == 1) {
        #pragma unroll
        for (uint16_t i = 0; i < total_c.get_capacity(); ++i) total_c[i] = 0.0f;
    }

    for (int g = 0; g < g_count; ++g) {
        #pragma unroll
        for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
        for (int s = 0; s < XG_STEPS; ++s) {
            const int step_idx = g * XG_STEPS + s;
            const int kb = step_idx * 128;
            #pragma unroll
            for (int rl = 0; rl < 4; ++rl) {
                threadgroup uchar4* dst = (threadgroup uchar4*)(b_sg + (dg * 4 + rl) * 128 + dt * 16);
                #pragma unroll
                for (int kq = 0; kq < 4; ++kq) {
                    dst[kq] = decode_quad<STEP, FINE>(words, rl * 4 + kq);
                }
            }
            if (step_idx + 1 < steps) {
                words = trellis_load_nax_row_group<K, W, STEP, FINE>(
                    wrow, (k0 + kb) / 16 + 8 + dt, dg, lane);
            }
            // The B tile is private to this SIMD group and A is read-only here.
            simdgroup_barrier(mem_flags::mem_threadgroup);
            {
#ifdef TRELLIS_NAX_FUSED
                auto a = ta.template slice<128, metal::dynamic_extent>(kb, 0);
#else
                auto a = ta.template slice<128, metal::dynamic_extent>(k0 + kb, 0);
#endif
                op.run(a, tb, ct_c);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if constexpr (NSPLIT == 1) {
            #pragma unroll
            for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
                const auto idx = ct_c.get_multidimensional_index(i);
                const int m = int(idx[1]);
                if (m < rows) {
                    const float partial_g = (ct_c[i] * 64.0f) - (centre * xsum_t[m * g_count + g]);
                    total_c[i] = total_c[i] + partial_g;
                }
            }
        }
#ifdef TRELLIS_NAX_MULTI_SPLIT
        else {
            device coherent(device) float* slc_f =
                (device coherent(device) float*)scratch + size_t(blk) * size_t(S_TOTAL) * size_t(rows) * 128u;
            const size_t seg_id = size_t(b_begin + g);
            #pragma unroll
            for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
                const auto idx = ct_c.get_multidimensional_index(i);
                const int m = int(idx[1]);
                if (m < rows) {
                    const float partial_g = (ct_c[i] * 64.0f) - (centre * xsum_t[m * g_count + g]);
                    slc_f[(seg_id * size_t(rows) + size_t(m)) * 128u + size_t(16 * int(sg) + int(idx[0]))] = partial_g;
                }
            }
        }
#endif
    }

    constexpr int MS = (M_CAP + 7) / 8;
    const int rb = 4 * int(lane);
    const int row0 = blk * 128 + rb;
    const auto osign = signs + K / 32;
    float z[MS][4];

    if constexpr (NSPLIT == 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* zs = (threadgroup float*)stage;
        #pragma unroll
        for (uint16_t i = 0; i < total_c.get_capacity(); ++i) {
            const auto idx = total_c.get_multidimensional_index(i);
            const int m = int(idx[1]);
            if (m < rows) {
                zs[m * 128 + 16 * int(sg) + int(idx[0])] = total_c[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) >= rows) return;
        #pragma unroll
        for (int r = 0; r < MS; ++r) {
            const int m = int(sg) + 8 * r;
            if (m >= rows) break;
            const float4 v = *(const threadgroup float4*)(zs + m * 128 + rb);
            z[r][0] = v.x; z[r][1] = v.y; z[r][2] = v.z; z[r][3] = v.w;
        }
    }
#ifdef TRELLIS_NAX_MULTI_SPLIT
    else {
        threadgroup uint tg_done;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (tid == 0u) {
            tg_done = atomic_fetch_add_explicit(counters + blk, 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_done != uint(NSPLIT - 1)) return;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        if (int(sg) >= rows) return;
        device coherent(device) float4* slc4 =
            (device coherent(device) float4*)scratch + size_t(blk) * size_t(S_TOTAL) * size_t(rows) * 32u + lane;
        #pragma unroll
        for (int r = 0; r < MS; ++r) {
            const int m = int(sg) + 8 * r;
            if (m >= rows) break;
            float4 acc = float4(0.0f);
            for (int s2 = 0; s2 < S_TOTAL; ++s2) {
                acc = acc + slc4[(size_t(s2) * size_t(rows) + size_t(m)) * 32u];
            }
            z[r][0] = acc.x; z[r][1] = acc.y; z[r][2] = acc.z; z[r][3] = acc.w;
        }
    }
#endif

    #pragma unroll
    for (int r = 0; r < MS; ++r) {
        const int m = int(sg) + 8 * r;
        if (m >= rows) break;
        float zz[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) zz[q] = z[r][q] * (float(rs[row0 + q]) * norm);
        fwht128_simd(zz, lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) zz[q] = with_sign(zz[q], osign, row0 + q);
        device uint* o = (device uint*)(y + size_t(m) * N + row0);
        o[0] = f2bf(zz[0]) | (f2bf(zz[1]) << 16);
        o[1] = f2bf(zz[2]) | (f2bf(zz[3]) << 16);
    }
#ifdef TRELLIS_NAX_FUSED
#undef TRELLIS_NAX_FUSED
#endif
)metal";

inline constexpr auto nax_fused_source = R"metal(
#define TRELLIS_NAX_FUSED 1
    alignas(16) threadgroup half xh[M_CAP * XHS];
    trellis_rotate_rows<K, KR, ROT, XG, XHS>(x, signs, k0, rows, g_count, (threadgroup float*)stage, xh, xsum_t, tid, lane, sg);
)metal";

inline constexpr auto nax_device_source = R"metal(
    for (int idx = int(tid); idx < rows * g_count; idx += 256) {
        const int m = idx / g_count;
        const int g = idx % g_count;
        xsum_t[idx] = xsd[size_t(m) * S_TOTAL + b_begin + g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
)metal";

inline thread_local uint64_t nax_rows_calls = 0;
inline thread_local uint64_t nax_sibling_group_calls = 0;
inline thread_local uint64_t nax_shared_rotate_calls = 0;
inline constexpr int nax_tile_rows = 16;
inline constexpr int nax_group_max_rows = 31;
inline constexpr int nax_threads = 256;
inline constexpr int nax_tg_bytes = 32512;
inline constexpr int nax_target_tgs = 192;
inline constexpr size_t nax_max_scratch_floats = 64u * 1024u * 1024u;

// Set VESPERFORGE_TRELLIS_ADAPTIVE_NSPLIT=0 to select the fixed split-K schedule.
inline bool nax_adaptive_nsplit_enabled() {
    const char* env = std::getenv("VESPERFORGE_TRELLIS_ADAPTIVE_NSPLIT");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_TRELLIS_SIBLING_STACK=0 to disable sibling rotation sharing and stacking.
inline bool nax_sibling_stacking_enabled() {
    const char* env = std::getenv("VESPERFORGE_TRELLIS_SIBLING_STACK");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_TRELLIS_T6_SIBLING_GROUP=0 to disable the 64-column two-pass T6 sibling group kernel.
inline bool nax_t6_sibling_group_enabled() {
    const char* env = std::getenv("VESPERFORGE_TRELLIS_T6_SIBLING_GROUP");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_TRELLIS_MID_UNFUSED_NSPLIT=0 to keep the legacy rot_in split-K cap on rows 17..31.
inline bool nax_mid_unfused_nsplit_enabled() {
    const char* env = std::getenv("VESPERFORGE_TRELLIS_MID_UNFUSED_NSPLIT");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline int nax_nsplit_for_target(int n, int k, int xg, int rot_in, int target_tgs) {
    if (n <= 0 || k <= 0 || xg <= 0 || n % 128 != 0 || k % xg != 0) return 1;
    const int nblk = n / 128;
    const int s_total = k / xg;
    // Preserve fused-rotation granularity when K is divisible by rot_in > 512.
    const int max_splits = (rot_in > 512 && k % rot_in == 0) ? (k / rot_in) : s_total;
    const int want = std::min(max_splits, std::max(1, (target_tgs + nblk - 1) / nblk));
    if (want == 1 || s_total % want == 0) return want;
    const int lo = std::max(2, want - 1);
    const int hi = std::min(max_splits, want + 2);
    int best = want;
    int best_dist = std::numeric_limits<int>::max();
    for (int s = lo; s <= hi; ++s) {
        if (s_total % s == 0) {
            const int dist = std::abs(s - want);
            if (dist < best_dist) {
                best_dist = dist;
                best = s;
            }
        }
    }
    return best;
}

inline int nax_nsplit_for(int n, int k, int xg, int rot_in = 0) {
    return nax_nsplit_for_target(n, k, xg, rot_in, nax_target_tgs);
}

inline bool prefill_tile_aligned(const TrellisLinearEntry& tr) {
    return tr.n % 128 == 0 && tr.k % 64 == 0;
}

inline array dense_prefill_nax(const TrellisLinearEntry& tr, const std::vector<array>& rotated,
                               int rows, bool force_long = false);
inline array dense_prefill_exact(const TrellisLinearEntry& tr, const array& x);

inline int nax_row_bucket(int rows) {
    if (rows <= 1) return 1;
    if (rows <= 3) return 3;
    if (rows <= 6) return 6;
    return nax_tile_rows;
}

inline int nax_group_row_bucket(int rows) {
    return rows <= nax_tile_rows ? nax_row_bucket(rows) : 32;
}

inline bool nax_fuses_rotation(int rows, int kr, int xg = 512) {
    constexpr int stage_bytes = 8 * 128 * 16;
    const int groups = kr / xg;
    return stage_bytes + nax_row_bucket(rows) * (2 * (kr + 8) + 4 * groups) <= nax_tg_bytes;
}

inline bool nax_can_fuse_rotation_nsplit(const TrellisLinearEntry& tr, int rows, int nsplit) {
    const int xg = rotation_group(tr.rot_in);
    if (xg <= 0 || tr.k % xg != 0 || nsplit <= 0) return false;
    const int s_total = tr.k / xg;
    const int g_max = (s_total + nsplit - 1) / nsplit;
    const int kr_max = g_max * xg;
    if (tr.rot_in <= 512) {
        return nax_fuses_rotation(rows, kr_max, xg);
    }
    return (s_total % nsplit == 0) && (kr_max == tr.rot_in) && nax_fuses_rotation(rows, kr_max, xg);
}

inline int nax_split_k_legacy(const TrellisLinearEntry& tr) {
    const int xg = rotation_group(tr.rot_in);
    if (tr.rot_in >= 2048 && tr.k % 2048 == 0 && 2048 % xg == 0) return 2048;
    if (tr.k % 1024 == 0 && tr.rot_in <= 1024 && 1024 % xg == 0) return 1024;
    return tr.k;
}

inline int nax_nsplit_legacy(const TrellisLinearEntry& tr) {
    const int kr = nax_split_k_legacy(tr);
    return (kr > 0 && tr.k % kr == 0) ? (tr.k / kr) : 1;
}

inline int nax_nsplit(const TrellisLinearEntry& tr) {
    const int xg = rotation_group(tr.rot_in);
    if (xg <= 0 || tr.k % xg != 0) return 1;
    const int legacy = nax_nsplit_legacy(tr);
    if (!nax_adaptive_nsplit_enabled()) return legacy;
    return std::max(legacy, nax_nsplit_for(tr.n, tr.k, xg, tr.rot_in));
}

inline int nax_split_k(const TrellisLinearEntry& tr) {
    const int xg = rotation_group(tr.rot_in);
    if (xg <= 0 || tr.k % xg != 0) return tr.k;
    const int splits = nax_nsplit(tr);
    const int s_total = tr.k / xg;
    return ((s_total + splits - 1) / splits) * xg;
}

inline std::optional<int> nax_scratch_size_checked(int n, int rows, int splits, int xgroups) {
    if (n <= 0 || rows <= 0 || splits <= 0 || xgroups <= 0) return std::nullopt;
    if (splits == 1) return 1;
    const size_t nr = size_t(n) * size_t(rows);
    if (nr / size_t(rows) != size_t(n)) return std::nullopt;
    const size_t body = nr * size_t(xgroups);
    if (body / size_t(xgroups) != nr) return std::nullopt;
    if (body > nax_max_scratch_floats || body > size_t(std::numeric_limits<int>::max())) return std::nullopt;
    return static_cast<int>(body);
}

// Choose split-K for rows 17..31 after device rotation, without fused-rotation rot_in caps.
inline int nax_mid_rows_unfused_nsplit_for(int n, int k, int xg, int rot_in, int cores) {
    if (!nax_mid_unfused_nsplit_enabled()) {
        return nax_nsplit_for_target(n, k, xg, rot_in, cores + cores / 2);
    }
    if (n <= 0 || k <= 0 || xg <= 0 || n % 128 != 0 || k % xg != 0) return 1;
    if (cores <= 32) {
        return nax_nsplit_for_target(n, k, xg, 0, cores + cores / 2);
    }
    const int nblk = n / 128;
    const int s_total = k / xg;
    const int target_tgs = cores * 2;
    if (nblk >= target_tgs) return 1;
    int best = 1;
    int best_dist = std::abs(nblk - target_tgs);
    for (int s = 2; s <= s_total; ++s) {
        if (s_total % s != 0) continue;
        const int dist = std::abs(nblk * s - target_tgs);
        if (dist < best_dist || (dist == best_dist && s > best)) {
            best_dist = dist;
            best = s;
        }
    }
    return best;
}

// A 32-row device tile pays for split K only when the output blocks underfill the GPU.
inline int nax_mid_rows_nsplit(const TrellisLinearEntry& tr, int rows) {
    if (rows <= nax_tile_rows || rows > nax_group_max_rows || !nax_adaptive_nsplit_enabled() ||
        tr.grouped_words || tr.n <= 0 || tr.n % 128 != 0 || tr.k <= 0 ||
        tr.rot_in < 128 || tr.rot_in > 8192) {
        return 1;
    }
    const int xg = rotation_group(tr.rot_in);
    if (xg <= 0 || xg % 128 != 0 || tr.k % xg != 0) return 1;
    const int cores = std::max(1, vf::device_gpu_cores());
    const int splits = nax_mid_rows_unfused_nsplit_for(tr.n, tr.k, xg, tr.rot_in, cores);
    const int groups = tr.k / xg;
    const int g_max = (groups + splits - 1) / splits;
    constexpr size_t stage_bytes = 8u * 128u * 16u;
    if (stage_bytes + size_t(nax_group_row_bucket(rows)) * 4u * size_t(g_max) > size_t(nax_tg_bytes) ||
        !nax_scratch_size_checked(tr.n, rows, splits, groups)) {
        return 1;
    }
    return splits;
}

inline int nax_scratch_size(int n, int rows, int splits, int xgroups) {
    // Per-block XG segment partial sums. Arrival counters live in a separate zeroed uint32 buffer.
    const auto checked = nax_scratch_size_checked(n, rows, splits, xgroups);
    if (!checked) throw std::overflow_error("trellis nax scratch size overflow");
    return *checked;
}

class NaxRowsSplitPrimitive : public mx::Primitive {
public:
    NaxRowsSplitPrimitive(mx::Stream stream, int n, int k, TrellisCode code, int nsplit, int rot_in,
                          int m_cap, bool fused, int rows, int scratch_size)
        : Primitive(stream), n_(n), k_(k), code_(code), nsplit_(nsplit), rot_in_(rot_in),
          m_cap_(m_cap), fused_(fused), rows_(rows), scratch_size_(scratch_size) {}

    void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
        throw std::runtime_error("trellis nax_rows split-K requires Metal");
    }

    void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
        auto& d = mx::metal::device(stream().device);
        auto& encoder = mx::metal::get_command_encoder(stream());
        auto* lib = library(d, n_, k_, code_, nsplit_, rot_in_, m_cap_, fused_);

        const int blocks = n_ / 128;
        outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));
        outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));
        array counters({blocks}, mx::uint32, nullptr, {});
        counters.set_data(mx::allocator::malloc(counters.nbytes()));
        encoder.add_temporary(counters);
        std::memset(counters.data<void>(), 0, counters.nbytes());

        auto* pso = d.get_kernel("trellis_nax_rows_split", lib);
        if (pso->maxTotalThreadsPerThreadgroup() < static_cast<size_t>(nax_threads)) {
            throw std::runtime_error("trellis_nax_rows_split: pipeline maxTotalThreadsPerThreadgroup is below 256");
        }
        encoder.set_compute_pipeline_state(pso);
        if (fused_) {
            encoder.set_input_array(inputs[0], 0);
            encoder.set_input_array(inputs[1], 1);
            encoder.set_input_array(inputs[2], 2);
            encoder.set_input_array(inputs[3], 3);
            encoder.set_bytes(rows_, 4);
            encoder.set_output_array(outputs[0], 5);
            encoder.set_output_array(outputs[1], 6);
            encoder.set_output_array(counters, 7);
        } else {
            encoder.set_input_array(inputs[0], 0);
            encoder.set_input_array(inputs[1], 1);
            encoder.set_input_array(inputs[2], 2);
            encoder.set_input_array(inputs[3], 3);
            encoder.set_input_array(inputs[4], 4);
            encoder.set_bytes(rows_, 5);
            encoder.set_output_array(outputs[0], 6);
            encoder.set_output_array(outputs[1], 7);
            encoder.set_output_array(counters, 8);
        }
        encoder.dispatch_threadgroups(MTL::Size(blocks * nsplit_, 1, 1), MTL::Size(nax_threads, 1, 1));
    }

    DEFINE_NAME(TrellisNaxRowsSplit)

    std::vector<mx::Shape> output_shapes(const std::vector<array>&) override {
        return {{rows_, n_}, {scratch_size_}};
    }

    bool is_equivalent(const Primitive& other) const override {
        const auto& rhs = static_cast<const NaxRowsSplitPrimitive&>(other);
        return n_ == rhs.n_ && k_ == rhs.k_ && code_ == rhs.code_ && nsplit_ == rhs.nsplit_ &&
               rot_in_ == rhs.rot_in_ && m_cap_ == rhs.m_cap_ && fused_ == rhs.fused_ &&
               rows_ == rhs.rows_ && scratch_size_ == rhs.scratch_size_;
    }

private:
    static MTL::Library* library(mx::metal::Device& device, int n, int k, TrellisCode code,
                                 int nsplit, int rot_in, int m_cap, bool fused) {
        const int w = static_cast<int>(code);
        const std::string name = std::string("vf_trellis_nax_rows_") + (fused ? "f" : "d") +
                                 "_n" + std::to_string(n) + "_k" + std::to_string(k) +
                                 "_w" + std::to_string(w) + "_ns" + std::to_string(nsplit) +
                                 "_r" + std::to_string(rot_in) + "_m" + std::to_string(m_cap);
        return device.get_library(name, [&] {
            const auto spec = parameters(code);
            const int xg = rotation_group(rot_in);
            const int s_total = k / xg;
            const int g_max = (s_total + nsplit - 1) / nsplit;
            const int kr_max = g_max * xg;
            const float norm = rscale_normalizer(rot_in);
            std::string src =
                "#include <metal_stdlib>\n"
                "#include <metal_tensor>\n"
                "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                "using namespace metal;\n"
                "#define TRELLIS_NAX_MULTI_SPLIT 1\n"
                "constexpr constant int N = " + std::to_string(n) + ";\n"
                "constexpr constant int K = " + std::to_string(k) + ";\n"
                "constexpr constant int W = " + std::to_string(w) + ";\n"
                "constexpr constant int STEP = " + std::to_string(spec.step) + ";\n"
                "constexpr constant int FINE = " + std::to_string(spec.fine) + ";\n"
                "constexpr constant int KR = " + std::to_string(kr_max) + ";\n"
                "constexpr constant int ROT = " + std::to_string(rot_in) + ";\n"
                "constexpr constant int XG = " + std::to_string(xg) + ";\n"
                "constexpr constant int XHS = " + std::to_string(kr_max + 8) + ";\n"
                "constexpr constant int NSPLIT = " + std::to_string(nsplit) + ";\n"
                "constexpr constant int M_CAP = " + std::to_string(m_cap) + ";\n"
                "constexpr constant int NORM_BITS = " + std::to_string(std::bit_cast<int>(norm)) + ";\n"
                "constexpr constant int CENTRE_BITS = " + std::to_string(std::bit_cast<int>(spec.centre)) + ";\n";
            src += signs_header;
            src += codes_header;
            src += nax_rows_header;
            if (fused) src += nax_rotate_header;
            if (fused) {
                src += R"metal(
kernel void trellis_nax_rows_split(
    const device uint* w [[buffer(0)]],
    const device bfloat* x [[buffer(1)]],
    const device uint* signs [[buffer(2)]],
    const device float* rs [[buffer(3)]],
    constant int& rows [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    device float* scratch [[buffer(6)]],
    device atomic_uint* counters [[buffer(7)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
)metal";
                src += nax_rows_setup;
                src += nax_fused_source;
            } else {
                src += R"metal(
kernel void trellis_nax_rows_split(
    const device uint* w [[buffer(0)]],
    const device half* xd [[buffer(1)]],
    const device float* xsd [[buffer(2)]],
    const device uint* signs [[buffer(3)]],
    const device float* rs [[buffer(4)]],
    constant int& rows [[buffer(5)]],
    device bfloat* y [[buffer(6)]],
    device float* scratch [[buffer(7)]],
    device atomic_uint* counters [[buffer(8)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
)metal";
                src += nax_rows_setup;
                src += nax_device_source;
            }
            src += nax_rows_source;
            src += "}\n";
            return src;
        });
    }

    int n_;
    int k_;
    TrellisCode code_;
    int nsplit_;
    int rot_in_;
    int m_cap_;
    bool fused_;
    int rows_;
    int scratch_size_;
};

inline std::vector<array> nax_rows_tile_nsplit(const TrellisLinearEntry& tr, const array& x, int splits,
                                               const std::vector<array>& rotated) {
    if (!mx::metal::is_nax_available()) {
        return {dense_decode(tr, x)};
    }
    const int rows = x.shape(0), m_cap = nax_group_row_bucket(rows);
    const int xg = rotation_group(tr.rot_in);
    const int xgroups = tr.k / xg;
    const int blocks = tr.n / 128;
    const bool fused = rotated.empty();
    const auto xc = fused ? mx::contiguous(x, false, mx::Device::gpu) : x;
    if (splits > 1) {
        const int scratch_size = nax_scratch_size(tr.n, rows, splits, xgroups);
        const std::vector<array> inputs = fused
            ? std::vector<array>{tr.words, xc, tr.signs_concat, tr.rscale}
            : std::vector<array>{tr.words, rotated[0], rotated[1], tr.signs_concat, tr.rscale};
        return array::make_arrays(
            {{rows, tr.n}, {scratch_size}},
            {mx::bfloat16, mx::float32},
            std::make_shared<NaxRowsSplitPrimitive>(
                mx::to_stream(mx::Device::gpu),
                tr.n, tr.k, tr.code, splits, tr.rot_in, m_cap, fused, rows, scratch_size),
            inputs);
    }

    static const std::string header = std::string(
        "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n") +
        signs_header + codes_header + nax_rows_header;
    static const auto fused_s1 = vf::metal_kernel(
        "trellis_nax_rows_fused_s1", {"w", "x", "signs", "rs", "rows"}, {"y"},
        std::string(nax_rows_setup) + nax_fused_source + nax_rows_source, header + nax_rotate_header);
    static const auto device_s1 = vf::metal_kernel(
        "trellis_nax_rows_device_s1", {"w", "xd", "xsd", "signs", "rs", "rows"}, {"y"},
        std::string(nax_rows_setup) + nax_device_source + nax_rows_source, header);

    const auto spec = parameters(tr.code);
    const auto norm = rscale_normalizer(tr.rot_in);
    const auto& kernel = fused ? fused_s1 : device_s1;
    const std::vector<array> inputs = fused
        ? std::vector<array>{tr.words, xc, tr.signs_concat, tr.rscale, array(rows)}
        : std::vector<array>{tr.words, rotated[0], rotated[1], tr.signs_concat, tr.rscale, array(rows)};
    return kernel(
        inputs, {{rows, tr.n}}, {mx::bfloat16},
        {blocks * nax_threads, 1, 1}, {nax_threads, 1, 1},
        {{"N", tr.n}, {"K", tr.k}, {"W", static_cast<int>(tr.code)}, {"STEP", spec.step}, {"FINE", spec.fine},
         {"KR", tr.k}, {"ROT", tr.rot_in}, {"XG", xg}, {"XHS", tr.k + 8}, {"NSPLIT", 1}, {"M_CAP", m_cap},
         {"NORM_BITS", std::bit_cast<int>(norm)}, {"CENTRE_BITS", std::bit_cast<int>(spec.centre)}},
        std::nullopt, false, mx::Device::gpu);
}

inline array nax_rows_with_nsplit(const TrellisLinearEntry& tr, const array& x, int splits,
                                  const std::vector<array>* shared_rotated = nullptr) {
    if (!mx::metal::is_nax_available()) return dense_decode(tr, x);
    const int rows = x.shape(0);
    const bool tile_aligned = prefill_tile_aligned(tr);
    if (rows > nax_tile_rows && tile_aligned) {
        return dense_prefill_nax(tr, shared_rotated ? *shared_rotated : rotate(tr, x), rows);
    }
    const int xg = rotation_group(tr.rot_in);
    if (xg <= 0 || tr.k <= 0 || tr.k % xg != 0) {
        throw std::invalid_argument("invalid trellis nax_rows rotation group");
    }
    const int xgroups = tr.k / xg;
    if (splits < 1 || splits > xgroups) {
        throw std::invalid_argument("invalid trellis nax_rows split count");
    }
    if (!nax_scratch_size_checked(tr.n, rows, splits, xgroups)) {
        if (tile_aligned) {
            return dense_prefill_nax(tr, shared_rotated ? *shared_rotated : rotate(tr, x), rows);
        }
        return dense_prefill_exact(tr, x);
    }
    ++nax_rows_calls;
    if (shared_rotated != nullptr) {
        return nax_rows_tile_nsplit(tr, x, splits, *shared_rotated)[0];
    }
    const auto rotated = nax_can_fuse_rotation_nsplit(tr, rows, splits)
        ? std::vector<array>{} : rotate(tr, x);
    return nax_rows_tile_nsplit(tr, x, splits, rotated)[0];
}

inline constexpr auto nax_swiglu_header = R"metal(
inline bfloat trellis_swiglu_bf16_elem(float a_raw, float b_raw, float limit) {
    #pragma clang fp reassociate(off) contract(off)
    float a = float(as_type<bfloat>(ushort(f2bf(a_raw))));
    float b = float(as_type<bfloat>(ushort(f2bf(b_raw))));
    if (limit > 0.0f) {
        if (!metal::isnan(a)) a = a < limit ? a : limit;
        if (!metal::isnan(b)) {
            b = b > -limit ? b : -limit;
            b = b < limit ? b : limit;
        }
    }
    const float yv = 1.0f / (1.0f + metal::precise::exp(fabs(a)));
    const float sig = a < 0.0f ? yv : 1.0f - yv;
    return bfloat((a * sig) * b);
}
)metal";

// Use one SIMD group per 16 columns. Each group preserves the original K order
// within a segment. A second kernel reduces segments in order then runs FWHT.
inline constexpr auto nax_t6_partial_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr float centre = as_type<float>(uint(CENTRE_BITS));
    constexpr int S = K / XG, G = KR / XG, P = K / KR;
    const uint lane = thread_index_in_simdgroup;
    const int t = int(threadgroup_position_in_grid.x);
    const int pass = t / ((N / 64) * P);
    const int tile = (t / P) % (N / 64) * 4 + int(simdgroup_index_in_threadgroup);
    const int split = t % P;
    const int k0 = split * KR;
    const int dg = lane >> 3, dt = lane & 7;
    const device uint4* wrow = (const device uint4*)(pass ? w3 : w1) + tile * ((K / 16) * 12);
    threadgroup uint4 stage[4 * 128];
    threadgroup uchar* b_sg = (threadgroup uchar*)(stage + 128 * int(simdgroup_index_in_threadgroup));
    auto words = trellis_load_nax_row_group<K, 48, 8, 4>(wrow, k0 / 16 + dt, dg, lane);
    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using InputB = metal::tensor<threadgroup uchar, Extents, metal::tensor_inline>;
    using InputA = metal::tensor<device half, Extents, metal::tensor_inline>;
    InputB tb(b_sg, Extents(128, 16), Strides{1, 128});
    InputA ta((device half*)xh, Extents(K, rows), Strides{1, K});
    using SliceA = decltype(ta.template slice<128, metal::dynamic_extent>(0, 0));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 16, 128, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto c = op.template get_destination_cooperative_tensor<SliceA, InputB, float>();
    for (int g = 0; g < G; ++g) {
        #pragma unroll
        for (uint16_t i = 0; i < c.get_capacity(); ++i) c[i] = 0.0f;
        for (int s = 0; s < XG / 128; ++s) {
            const int kb = g * XG + s * 128;
            #pragma unroll
            for (int rl = 0; rl < 4; ++rl) {
                uint4 v;
                #pragma unroll
                for (int q = 0; q < 4; ++q)
                    v[q] = as_type<uint>(decode_quad<8, 4>(words, rl * 4 + q));
                *(threadgroup uint4*)(b_sg + (dg * 4 + rl) * 128 + dt * 16) = v;
            }
            if (kb + 128 < KR) {
                words = trellis_load_nax_row_group<K, 48, 8, 4>(wrow, (k0 + kb) / 16 + 8 + dt, dg, lane);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto a = ta.template slice<128, metal::dynamic_extent>(k0 + kb, 0);
            op.run(a, tb, c);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        const int seg = split * G + g;
        #pragma unroll
        for (uint16_t i = 0; i < c.get_capacity(); ++i) {
            auto ij = c.get_multidimensional_index(i);
            const int m = int(ij[1]);
            if (m < rows) {
                const float v = (c[i] * 64.0f) - (centre * xs[m * S + seg]);
                partial[((pass * S + seg) * rows + m) * N + tile * 16 + int(ij[0])] = v;
            }
        }
    }
)metal";

inline constexpr auto nax_t6_finish_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    const uint lane = thread_index_in_simdgroup;
    const int group = int(thread_position_in_grid.x) / 32;
    const int m = group / (N / 128);
    if (m >= rows) return;
    const int n = (group % (N / 128)) * 128 + int(lane) * 4;
    const float norm = as_type<float>(uint(NORM_BITS));
    float v[NUM][4];
    #pragma unroll
    for (int a = 0; a < NUM; ++a) {
        const device float* rs = a ? r3 : r1;
        const device uint* signs = (a ? s3 : s1) + K / 32;
        float4 acc = float4(0.0f);
        for (int g = 0; g < S; ++g)
            acc = acc + *(const device float4*)(partial + (size_t(a * S + g) * rows + m) * N + n);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[a][i] = acc[i] * (rs[n + i] * norm);
        fwht128_simd(v[a], lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[a][i] = with_sign(v[a][i], signs, n + i);
    }
    bfloat4 out;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if constexpr (NUM == 2) out[i] = trellis_swiglu_bf16_elem(v[0][i], v[1][i], limit);
        else out[i] = as_type<bfloat>(ushort(f2bf(v[0][i])));
    }
    *(device packed_bfloat4*)(y + size_t(m) * N + n) = packed_bfloat4(out);
)metal";

// The 128-column grid leaves too few independent tiles on these projections.
// Keep the wide 32768 x 1280 projection on its single-pass kernel.
inline int nax_t6_split_k(const TrellisLinearEntry& tr, int rows, bool paired) {
    if (tr.code != TrellisCode::T6 || rows < 1 || rows > nax_tile_rows || tr.grouped_words) return 0;
    if (tr.k == 5120 && tr.rot_in == 1024) {
        if (paired ? tr.n == 2304 : (tr.n == 512 || tr.n == 1280)) return 512;
    }
    if (!paired && tr.n == 5120) {
        // The extra reduction pass costs more on smaller GPUs above ten rows.
        if (tr.k == 8192 && tr.rot_in == 4096) return rows > 10 && vf::device_gpu_cores() <= 32 ? 0 : 1024;
        if (tr.k == 2304 && tr.rot_in == 256) return 256;
    }
    return 0;
}

inline array nax_t6_rows(const TrellisLinearEntry& tr, const array& x, int kr,
                         const TrellisLinearEntry* up = nullptr, float limit = 0.0f) {
    static const auto project = vf::metal_kernel(
        "trellis_nax_t6_partial", {"w1", "w3", "xh", "xs", "rows"}, {"partial"}, nax_t6_partial_source,
        std::string("#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n") +
            codes_header + nax_rows_header);
    static const auto reduce = vf::metal_kernel(
        "trellis_nax_t6_finish", {"partial", "r1", "s1", "r3", "s3", "rows", "limit"}, {"y"},
        nax_t6_finish_source, std::string(signs_header) + codes_header + nax_rows_header + nax_swiglu_header);
    const int n = tr.n, k = tr.k, rows = x.shape(0), xg = rotation_group(tr.rot_in);
    // The largest partial holds 16 segments x 16 rows x 5120 columns (5 MiB).
    const int num = up ? 2 : 1, segments = k / xg;
    const auto& other = up ? *up : tr;
    const auto rotated = rotate(tr, x);
    const auto partial = project(
        {tr.words, other.words, rotated[0], rotated[1], array(rows)},
        {{num * segments, rows, n}}, {mx::float32}, {num * (n / 64) * (k / kr) * 128, 1, 1}, {128, 1, 1},
        {{"N", n}, {"K", k}, {"KR", kr}, {"XG", xg},
         {"CENTRE_BITS", std::bit_cast<int>(parameters(tr.code).centre)}},
        std::nullopt, false, mx::Device::gpu)[0];
    const int finish_tgs = (rows * (n / 128) + 7) / 8;
    return reduce(
        {partial, tr.rscale, tr.signs_concat, other.rscale, other.signs_concat, array(rows), array(limit)},
        {{rows, n}}, {mx::bfloat16}, {finish_tgs * 256, 1, 1}, {256, 1, 1},
        {{"N", n}, {"K", k}, {"S", segments}, {"NUM", num},
         {"NORM_BITS", std::bit_cast<int>(rscale_normalizer(tr.rot_in))}},
        std::nullopt, false, mx::Device::gpu)[0];
}

inline constexpr auto nax_t6_group_partial_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr float centre = as_type<float>(uint(CENTRE_BITS));
    constexpr int S = K / XG, G = KR / XG, P = K / KR;
    constexpr int N_TOTAL = N0 + N1 + N2 + N3;
    constexpr int T0 = N0 / 64, T1 = N1 / 64, T2 = N2 / 64;
    const uint lane = thread_index_in_simdgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int t = int(threadgroup_position_in_grid.x);
    const int tile64 = t / P;
    const int split = t % P;
    const int k0 = split * KR;
    const int dg = int(lane) >> 3, dt = int(lane) & 7;
    const device uint* w_p = w0;
    int local_tile64 = tile64;
    if constexpr (PARTS >= 2) {
        if (tile64 >= T0 && tile64 < T0 + T1) { w_p = w1; local_tile64 = tile64 - T0; }
    }
    if constexpr (PARTS >= 3) {
        if (tile64 >= T0 + T1 && tile64 < T0 + T1 + T2) { w_p = w2; local_tile64 = tile64 - T0 - T1; }
    }
    if constexpr (PARTS >= 4) {
        if (tile64 >= T0 + T1 + T2) { w_p = w3; local_tile64 = tile64 - T0 - T1 - T2; }
    }
    const int local_tile16 = local_tile64 * 4 + sg;
    const int global_col16 = (tile64 * 4 + sg) * 16;
    const device uint4* wrow = (const device uint4*)w_p + size_t(local_tile16) * size_t((K / 16) * 12);
    threadgroup uint4 stage[4 * 128];
    threadgroup uchar* b_sg = (threadgroup uchar*)(stage + 128 * sg);
    auto words = trellis_load_nax_row_group<K, 48, 8, 4>(wrow, k0 / 16 + dt, dg, lane);
    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using InputB = metal::tensor<threadgroup uchar, Extents, metal::tensor_inline>;
    using InputA = metal::tensor<device half, Extents, metal::tensor_inline>;
    InputB tb(b_sg, Extents(128, 16), Strides{1, 128});
    InputA ta((device half*)xh, Extents(K, rows), Strides{1, K});
    using SliceA = decltype(ta.template slice<128, metal::dynamic_extent>(0, 0));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 16, 128, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto c0 = op.template get_destination_cooperative_tensor<SliceA, InputB, float>();
    auto c1 = op.template get_destination_cooperative_tensor<SliceA, InputB, float>();
    for (int g = 0; g < G; ++g) {
        #pragma unroll
        for (uint16_t i = 0; i < c0.get_capacity(); ++i) c0[i] = 0.0f;
        if constexpr (TILE_M == 32) {
            #pragma unroll
            for (uint16_t i = 0; i < c1.get_capacity(); ++i) c1[i] = 0.0f;
        }
        for (int s = 0; s < XG / 128; ++s) {
            const int kb = g * XG + s * 128;
            #pragma unroll
            for (int rl = 0; rl < 4; ++rl) {
                uint4 v;
                #pragma unroll
                for (int q = 0; q < 4; ++q)
                    v[q] = as_type<uint>(decode_quad<8, 4>(words, rl * 4 + q));
                *(threadgroup uint4*)(b_sg + (dg * 4 + rl) * 128 + dt * 16) = v;
            }
            if (kb + 128 < KR) {
                words = trellis_load_nax_row_group<K, 48, 8, 4>(wrow, (k0 + kb) / 16 + 8 + dt, dg, lane);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto a0 = ta.template slice<128, metal::dynamic_extent>(k0 + kb, 0);
            op.run(a0, tb, c0);
            if constexpr (TILE_M == 32) {
                auto a1 = ta.template slice<128, metal::dynamic_extent>(k0 + kb, 16);
                op.run(a1, tb, c1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        const int seg = split * G + g;
        #pragma unroll
        for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
            auto ij = c0.get_multidimensional_index(i);
            const int m = int(ij[1]);
            if (m < rows) {
                const float v = (c0[i] * 64.0f) - (centre * xs[size_t(m) * size_t(S) + size_t(seg)]);
                partial[(size_t(seg) * size_t(rows) + size_t(m)) * size_t(N_TOTAL) + size_t(global_col16 + int(ij[0]))] = v;
            }
        }
        if constexpr (TILE_M == 32) {
            #pragma unroll
            for (uint16_t i = 0; i < c1.get_capacity(); ++i) {
                auto ij = c1.get_multidimensional_index(i);
                const int m = 16 + int(ij[1]);
                if (m < rows) {
                    const float v = (c1[i] * 64.0f) - (centre * xs[size_t(m) * size_t(S) + size_t(seg)]);
                    partial[(size_t(seg) * size_t(rows) + size_t(m)) * size_t(N_TOTAL) + size_t(global_col16 + int(ij[0]))] = v;
                }
            }
        }
    }
)metal";

inline std::string nax_t6_group_finish_source(int parts) {
    std::string src = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int N_TOTAL = N0 + N1 + N2 + N3;
    constexpr int B_TOTAL = N_TOTAL / 128;
    constexpr int B0 = N0 / 128, B1 = N1 / 128, B2 = N2 / 128;
    const uint lane = thread_index_in_simdgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int idx = int(threadgroup_position_in_grid.x) * 8 + sg;
    const int m = idx / B_TOTAL;
    if (m >= rows) return;
    const int blk128 = idx % B_TOTAL;
    const device float* rs_p = r0;
    const device uint* signs_p = s0 + K / 32;
    device bfloat* y_p = y0;
    int n_p = N0;
    int local_blk128 = blk128;
)metal";
    if (parts >= 2) {
        src += "    if (blk128 >= B0 && blk128 < B0 + B1) { rs_p = r1; signs_p = s1 + K / 32; y_p = y1; n_p = N1; local_blk128 = blk128 - B0; }\n";
    }
    if (parts >= 3) {
        src += "    else if (blk128 >= B0 + B1 && blk128 < B0 + B1 + B2) { rs_p = r2; signs_p = s2 + K / 32; y_p = y2; n_p = N2; local_blk128 = blk128 - B0 - B1; }\n";
    }
    if (parts >= 4) {
        src += "    else if (blk128 >= B0 + B1 + B2) { rs_p = r3; signs_p = s3 + K / 32; y_p = y3; n_p = N3; local_blk128 = blk128 - B0 - B1 - B2; }\n";
    }
    src += R"metal(
    const int global_n = blk128 * 128 + int(lane) * 4;
    const int local_n = local_blk128 * 128 + int(lane) * 4;
    const float norm = as_type<float>(uint(NORM_BITS));
    float4 acc = float4(0.0f);
    for (int g = 0; g < S; ++g) {
        acc = acc + *(const device float4*)(partial + (size_t(g) * size_t(rows) + size_t(m)) * size_t(N_TOTAL) + size_t(global_n));
    }
    float v[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) v[c] = acc[c] * (rs_p[local_n + c] * norm);
    fwht128_simd(v, lane);
    bfloat4 out;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        out[c] = as_type<bfloat>(ushort(f2bf(with_sign(v[c], signs_p, local_n + c))));
    }
    *(device packed_bfloat4*)(y_p + size_t(m) * size_t(n_p) + size_t(local_n)) = packed_bfloat4(out);
)metal";
    return src;
}

inline int nax_t6_group_split_k(const TrellisLinearEntry& first, int n_total, int rows) {
    if (!nax_t6_sibling_group_enabled() || first.code != TrellisCode::T6 ||
        first.grouped_words || rows < 1 || rows > nax_group_max_rows ||
        n_total <= 0 || n_total > 5120 || n_total % 128 != 0) {
        return 0;
    }
    if (first.k == 5120 && first.rot_in == 1024) return 512;
    if (first.k == 8192 && first.rot_in == 4096) {
        return rows > 10 && vf::device_gpu_cores() <= 32 ? 0 : 1024;
    }
    if (first.k == 2304 && first.rot_in == 256) return 256;
    return 0;
}

inline std::vector<array> nax_t6_rows_group(
    std::span<const TrellisLinearEntry* const> entries, const array& flat, int kr,
    const std::vector<array>* shared_rotated = nullptr) {
    static const auto project = vf::metal_kernel(
        "trellis_nax_t6_group_partial", {"w0", "w1", "w2", "w3", "xh", "xs", "rows"}, {"partial"},
        nax_t6_group_partial_source,
        std::string("#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n") +
            codes_header + nax_rows_header);
    static const std::string finish_header = std::string(signs_header) + codes_header + nax_rows_header;
    static const auto reduce2 = vf::metal_kernel(
        "trellis_nax_t6_group_finish2", {"partial", "r0", "s0", "r1", "s1", "r2", "s2", "r3", "s3", "rows"},
        {"y0", "y1"}, nax_t6_group_finish_source(2), finish_header);
    static const auto reduce3 = vf::metal_kernel(
        "trellis_nax_t6_group_finish3", {"partial", "r0", "s0", "r1", "s1", "r2", "s2", "r3", "s3", "rows"},
        {"y0", "y1", "y2"}, nax_t6_group_finish_source(3), finish_header);
    static const auto reduce4 = vf::metal_kernel(
        "trellis_nax_t6_group_finish4", {"partial", "r0", "s0", "r1", "s1", "r2", "s2", "r3", "s3", "rows"},
        {"y0", "y1", "y2", "y3"}, nax_t6_group_finish_source(4), finish_header);

    const int parts = static_cast<int>(entries.size());
    const auto& first = *entries[0];
    const int k = first.k;
    const int rows = flat.shape(0);
    const int xg = rotation_group(first.rot_in);
    const int segments = k / xg;
    const int tile_m = rows > nax_tile_rows ? 32 : 16;
    std::array<int, 4> ns{0, 0, 0, 0};
    int n_total = 0;
    for (int p = 0; p < parts; ++p) {
        ns[static_cast<size_t>(p)] = entries[static_cast<size_t>(p)]->n;
        n_total += ns[static_cast<size_t>(p)];
    }
    const auto& e0 = *entries[0];
    const auto& e1 = *entries[1];
    const auto& e2 = parts >= 3 ? *entries[2] : e0;
    const auto& e3 = parts >= 4 ? *entries[3] : e0;
    std::optional<std::vector<array>> local_rot;
    const auto& rot = shared_rotated != nullptr ? *shared_rotated : *(local_rot = rotate(first, flat));
    const auto partial = project(
        {e0.words, e1.words, e2.words, e3.words, rot[0], rot[1], array(rows)},
        {{segments, rows, n_total}}, {mx::float32},
        {(n_total / 64) * (k / kr) * 128, 1, 1}, {128, 1, 1},
        {{"PARTS", parts}, {"N0", ns[0]}, {"N1", ns[1]}, {"N2", ns[2]}, {"N3", ns[3]},
         {"K", k}, {"KR", kr}, {"XG", xg}, {"TILE_M", tile_m},
         {"CENTRE_BITS", std::bit_cast<int>(parameters(first.code).centre)}},
        std::nullopt, false, mx::Device::gpu)[0];

    std::vector<mx::Shape> out_shapes;
    std::vector<mx::Dtype> out_dtypes;
    out_shapes.reserve(static_cast<size_t>(parts));
    out_dtypes.reserve(static_cast<size_t>(parts));
    for (int p = 0; p < parts; ++p) {
        out_shapes.push_back({rows, ns[static_cast<size_t>(p)]});
        out_dtypes.push_back(mx::bfloat16);
    }
    const int finish_tgs = (rows * (n_total / 128) + 7) / 8;
    const auto& reduce = parts == 2 ? reduce2 : (parts == 3 ? reduce3 : reduce4);
    return reduce(
        {partial, e0.rscale, e0.signs_concat, e1.rscale, e1.signs_concat,
         e2.rscale, e2.signs_concat, e3.rscale, e3.signs_concat, array(rows)},
        out_shapes, out_dtypes, {finish_tgs * 256, 1, 1}, {256, 1, 1},
        {{"PARTS", parts}, {"N0", ns[0]}, {"N1", ns[1]}, {"N2", ns[2]}, {"N3", ns[3]},
         {"K", k}, {"S", segments},
         {"NORM_BITS", std::bit_cast<int>(rscale_normalizer(first.rot_in))}},
        std::nullopt, false, mx::Device::gpu);
}

inline array nax_rows(const TrellisLinearEntry& tr, const array& x,
                      const std::vector<array>* shared_rotated = nullptr) {
    if (!mx::metal::is_nax_available()) return dense_decode(tr, x);
    const int rows = x.shape(0);
    const bool tile_aligned = prefill_tile_aligned(tr);
    if (rows > nax_tile_rows && tile_aligned) {
        return dense_prefill_nax(tr, shared_rotated ? *shared_rotated : rotate(tr, x), rows);
    }
    if (shared_rotated == nullptr) {
        if (const int kr = nax_t6_split_k(tr, rows, false)) {
            ++nax_rows_calls;
            return nax_t6_rows(tr, x, kr);
        }
    }
    return nax_rows_with_nsplit(tr, x, nax_nsplit(tr), shared_rotated);
}

inline thread_local uint64_t nax_paired_swiglu_calls = 0;

inline bool same_input_signs(const TrellisLinearEntry& tr1, const TrellisLinearEntry& tr3) {
    if (tr1.k != tr3.k || tr1.rot_in != tr3.rot_in) return false;
    const size_t nwords = static_cast<size_t>(tr1.k / 32);
    auto check_arr = [&](const array& a, const array& b) -> std::optional<bool> {
        if (a.id() == b.id()) return true;
        if (a.status() == array::Status::available && b.status() == array::Status::available &&
            a.flags().row_contiguous && b.flags().row_contiguous &&
            a.dtype() == mx::uint32 && b.dtype() == mx::uint32 &&
            a.size() >= nwords && b.size() >= nwords) {
            return std::memcmp(a.data<uint32_t>(), b.data<uint32_t>(), nwords * sizeof(uint32_t)) == 0;
        }
        return std::nullopt;
    };
    if (auto r = check_arr(tr1.signs_concat, tr3.signs_concat)) return *r;
    if (auto r = check_arr(tr1.isign, tr3.isign)) return *r;
    return false;
}

class NaxPairedSwigluPrimitive : public mx::Primitive {
public:
    NaxPairedSwigluPrimitive(mx::Stream stream, int n, int k, TrellisCode code, int nsplit, int rot_in,
                             int m_cap, bool fused, bool same_isign, int rows, float swiglu_limit,
                             int scratch_size)
        : Primitive(stream), n_(n), k_(k), code_(code), nsplit_(nsplit), rot_in_(rot_in),
          m_cap_(m_cap), fused_(fused), same_isign_(same_isign), rows_(rows),
          swiglu_limit_(swiglu_limit), scratch_size_(scratch_size) {}

    void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
        throw std::runtime_error("trellis nax paired swiglu requires Metal");
    }

    void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
        auto& d = mx::metal::device(stream().device);
        auto& encoder = mx::metal::get_command_encoder(stream());
        auto* lib = library(d, n_, k_, code_, nsplit_, rot_in_, m_cap_, fused_, same_isign_);

        const int blocks = n_ / 128;
        const int splits = nsplit_;
        outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));

        array scratch({scratch_size_}, mx::float32, nullptr, {});
        array counters({blocks}, mx::uint32, nullptr, {});
        if (splits > 1) {
            scratch.set_data(mx::allocator::malloc(scratch.nbytes()));
            counters.set_data(mx::allocator::malloc(counters.nbytes()));
            encoder.add_temporary(scratch);
            encoder.add_temporary(counters);
            std::memset(counters.data<void>(), 0, counters.nbytes());
        }

        auto* pso = d.get_kernel("trellis_nax_paired_swiglu", lib);
        if (pso->maxTotalThreadsPerThreadgroup() < static_cast<size_t>(nax_threads)) {
            throw std::runtime_error("trellis_nax_paired_swiglu: pipeline maxTotalThreadsPerThreadgroup is below 256");
        }
        encoder.set_compute_pipeline_state(pso);
        int idx = 0;
        for (const auto& in : inputs) {
            encoder.set_input_array(in, idx++);
        }
        encoder.set_bytes(rows_, idx++);
        encoder.set_bytes(swiglu_limit_, idx++);
        encoder.set_output_array(outputs[0], idx++);
        if (splits > 1) {
            encoder.set_output_array(scratch, idx++);
            encoder.set_output_array(counters, idx++);
        }
        encoder.dispatch_threadgroups(MTL::Size(blocks * splits, 1, 1), MTL::Size(nax_threads, 1, 1));
    }

    DEFINE_NAME(TrellisNaxPairedSwiglu)

    std::vector<mx::Shape> output_shapes(const std::vector<array>&) override {
        return {{rows_, n_}};
    }

    bool is_equivalent(const Primitive& other) const override {
        const auto& rhs = static_cast<const NaxPairedSwigluPrimitive&>(other);
        return n_ == rhs.n_ && k_ == rhs.k_ && code_ == rhs.code_ && nsplit_ == rhs.nsplit_ &&
               rot_in_ == rhs.rot_in_ && m_cap_ == rhs.m_cap_ && fused_ == rhs.fused_ &&
               same_isign_ == rhs.same_isign_ && rows_ == rhs.rows_ &&
               swiglu_limit_ == rhs.swiglu_limit_ && scratch_size_ == rhs.scratch_size_;
    }

private:
    static MTL::Library* library(mx::metal::Device& device, int n, int k, TrellisCode code,
                                 int splits, int rot_in, int m_cap, bool fused, bool same_isign) {
        const int w = static_cast<int>(code);
        const std::string name = std::string("vf_trellis_nax_pswiglu_") +
                                 (fused ? "f" : "d") + (same_isign ? "s" : "u") +
                                 "_n" + std::to_string(n) + "_k" + std::to_string(k) +
                                 "_w" + std::to_string(w) + "_ns" + std::to_string(splits) +
                                 "_r" + std::to_string(rot_in) + "_m" + std::to_string(m_cap);
        return device.get_library(name, [&] {
            const auto spec = parameters(code);
            const int xg = rotation_group(rot_in);
            const int s_total = k / xg;
            const int g_max = (s_total + splits - 1) / splits;
            const int kr_max = g_max * xg;
            const float norm = rscale_normalizer(rot_in);
            std::string src =
                "#include <metal_stdlib>\n"
                "#include <metal_tensor>\n"
                "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                "using namespace metal;\n"
                "constexpr constant int N = " + std::to_string(n) + ";\n"
                "constexpr constant int K = " + std::to_string(k) + ";\n"
                "constexpr constant int W = " + std::to_string(w) + ";\n"
                "constexpr constant int STEP = " + std::to_string(spec.step) + ";\n"
                "constexpr constant int FINE = " + std::to_string(spec.fine) + ";\n"
                "constexpr constant int KR = " + std::to_string(kr_max) + ";\n"
                "constexpr constant int ROT = " + std::to_string(rot_in) + ";\n"
                "constexpr constant int XG = " + std::to_string(xg) + ";\n"
                "constexpr constant int XHS = " + std::to_string(kr_max + 8) + ";\n"
                "constexpr constant int NSPLIT = " + std::to_string(splits) + ";\n"
                "constexpr constant int M_CAP = " + std::to_string(m_cap) + ";\n"
                "constexpr constant bool SAME_ISIGN = " + std::string(same_isign ? "true" : "false") + ";\n"
                "constexpr constant int NORM_BITS = " + std::to_string(std::bit_cast<int>(norm)) + ";\n"
                "constexpr constant int CENTRE_BITS = " + std::to_string(std::bit_cast<int>(spec.centre)) + ";\n";
            src += signs_header;
            src += codes_header;
            src += nax_rows_header;
            if (fused) src += nax_rotate_header;
            src += nax_swiglu_header;
            if (fused) {
                if (splits > 1) {
                    src += R"metal(
kernel void trellis_nax_paired_swiglu(
    const device uint* w1 [[buffer(0)]],
    const device uint* signs1 [[buffer(1)]],
    const device float* rs1 [[buffer(2)]],
    const device uint* w3 [[buffer(3)]],
    const device uint* signs3 [[buffer(4)]],
    const device float* rs3 [[buffer(5)]],
    const device bfloat* x [[buffer(6)]],
    constant int& rows [[buffer(7)]],
    constant float& limit [[buffer(8)]],
    device bfloat* y [[buffer(9)]],
    device coherent(device) float* scratch [[buffer(10)]],
    device atomic_uint* counters [[buffer(11)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
)metal";
                } else {
                    src += R"metal(
kernel void trellis_nax_paired_swiglu(
    const device uint* w1 [[buffer(0)]],
    const device uint* signs1 [[buffer(1)]],
    const device float* rs1 [[buffer(2)]],
    const device uint* w3 [[buffer(3)]],
    const device uint* signs3 [[buffer(4)]],
    const device float* rs3 [[buffer(5)]],
    const device bfloat* x [[buffer(6)]],
    constant int& rows [[buffer(7)]],
    constant float& limit [[buffer(8)]],
    device bfloat* y [[buffer(9)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
)metal";
                }
            } else {
                if (splits > 1) {
                    src += R"metal(
kernel void trellis_nax_paired_swiglu(
    const device uint* w1 [[buffer(0)]],
    const device uint* signs1 [[buffer(1)]],
    const device float* rs1 [[buffer(2)]],
    const device uint* w3 [[buffer(3)]],
    const device uint* signs3 [[buffer(4)]],
    const device float* rs3 [[buffer(5)]],
    const device half* xd1 [[buffer(6)]],
    const device float* xsd1 [[buffer(7)]],
    const device half* xd3 [[buffer(8)]],
    const device float* xsd3 [[buffer(9)]],
    constant int& rows [[buffer(10)]],
    constant float& limit [[buffer(11)]],
    device bfloat* y [[buffer(12)]],
    device coherent(device) float* scratch [[buffer(13)]],
    device atomic_uint* counters [[buffer(14)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
)metal";
                } else {
                    src += R"metal(
kernel void trellis_nax_paired_swiglu(
    const device uint* w1 [[buffer(0)]],
    const device uint* signs1 [[buffer(1)]],
    const device float* rs1 [[buffer(2)]],
    const device uint* w3 [[buffer(3)]],
    const device uint* signs3 [[buffer(4)]],
    const device float* rs3 [[buffer(5)]],
    const device half* xd1 [[buffer(6)]],
    const device float* xsd1 [[buffer(7)]],
    const device half* xd3 [[buffer(8)]],
    const device float* xsd3 [[buffer(9)]],
    constant int& rows [[buffer(10)]],
    constant float& limit [[buffer(11)]],
    device bfloat* y [[buffer(12)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
)metal";
                }
            }
            src += R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int W4 = W / 4;
    constexpr int XG_STEPS = XG / 128;
    constexpr int S_TOTAL = K / XG;
    constexpr int BASE_B = S_TOTAL / NSPLIT;
    constexpr int REM_B = S_TOTAL % NSPLIT;
    constexpr int G_MAX = BASE_B + (REM_B > 0 ? 1 : 0);
    constexpr int MS = (M_CAP + 7) / 8;
    constexpr float norm = as_type<float>(uint(NORM_BITS));
    constexpr float centre = as_type<float>(uint(CENTRE_BITS));
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup uint4 stage[8 * 128];
    threadgroup float xsum_t[M_CAP * G_MAX];
    const int tg = int(threadgroup_position_in_grid.x);
    const int blk = NSPLIT > 1 ? (tg / NSPLIT) : tg;
    const int split = NSPLIT > 1 ? (tg % NSPLIT) : 0;
    const int b_begin = NSPLIT > 1 ? (split * BASE_B + min(split, REM_B)) : 0;
    const int b_end = NSPLIT > 1 ? (b_begin + BASE_B + (split < REM_B ? 1 : 0)) : S_TOTAL;
    const int g_count = b_end - b_begin;
    const int steps = g_count * XG_STEPS;
    const int k0 = b_begin * XG;
    threadgroup uchar* b_sg = (threadgroup uchar*)(stage + sg * 128);
    const int dg = int(lane) >> 3, dt = int(lane) & 7;
    const int rb = 4 * int(lane);
    const int row0 = blk * 128 + rb;
)metal";
            if (fused) {
                src += R"metal(
    alignas(16) threadgroup half xh[M_CAP * XHS];
    trellis_rotate_rows<K, KR, ROT, XG, XHS>(x, signs1, k0, rows, g_count, (threadgroup float*)stage, xh, xsum_t, tid, lane, sg);
)metal";
            } else {
                src += R"metal(
    for (int idx = int(tid); idx < rows * g_count; idx += 256) {
        const int m = idx / g_count;
        const int g = idx % g_count;
        xsum_t[idx] = xsd1[size_t(m) * S_TOTAL + b_begin + g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device half* xd_cur = xd1;
)metal";
            }
            src += R"metal(
    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using InputB = metal::tensor<threadgroup uchar, Extents, metal::tensor_inline>;
    InputB tb(b_sg, Extents(128, 16), Strides{1, 128});
)metal";
            if (fused) {
                src += R"metal(
    using InputA = metal::tensor<threadgroup half, Extents, metal::tensor_inline>;
    InputA ta(xh, Extents(KR, rows), Strides{1, XHS});
    using SliceA = decltype(ta.template slice<128, metal::dynamic_extent>(0, 0));
)metal";
            } else {
                src += R"metal(
    using InputA = metal::tensor<device half, Extents, metal::tensor_inline>;
    InputA ta((device half*)xd_cur, Extents(K, rows), Strides{1, K});
    using SliceA = decltype(ta.template slice<128, metal::dynamic_extent>(0, 0));
)metal";
            }
            src += R"metal(
    constexpr int TILE_M = M_CAP > 16 ? 32 : 16;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, 16, 128, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ct_c = op.template get_destination_cooperative_tensor<SliceA, InputB, float>();
    auto total_c = op.template get_destination_cooperative_tensor<SliceA, InputB, float>();

    float z1[MS][4];
    float z3[MS][4];
)metal";
            if (splits > 1) {
                src += R"metal(
    const size_t half_scratch = size_t(N / 128) * size_t(S_TOTAL) * size_t(rows) * 128u;
)metal";
            }
            // Emit pass for w1 and pass for w3.
            for (int pass = 0; pass < 2; ++pass) {
                const std::string wname = pass == 0 ? "w1" : "w3";
                if (pass == 1) {
                    if (fused) {
                        src += R"metal(
    if constexpr (!SAME_ISIGN) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        trellis_rotate_rows<K, KR, ROT, XG, XHS>(x, signs3, k0, rows, g_count, (threadgroup float*)stage, xh, xsum_t, tid, lane, sg);
    }
)metal";
                    } else {
                        src += R"metal(
    if constexpr (!SAME_ISIGN) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx = int(tid); idx < rows * g_count; idx += 256) {
            const int m = idx / g_count;
            const int g = idx % g_count;
            xsum_t[idx] = xsd3[size_t(m) * S_TOTAL + b_begin + g];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        xd_cur = xd3;
    }
)metal";
                    }
                }
                src += "    {\n";
                src += "        const device uint4* wrow = (const device uint4*)" + wname +
                       " + size_t(blk * 8 + int(sg)) * (K / 16) * W4;\n";
                src += "        auto words = trellis_load_nax_row_group<K, W, STEP, FINE>("
                       "wrow, k0 / 16 + dt, dg, lane);\n";
                if (splits == 1) {
                    src += R"metal(
        #pragma unroll
        for (uint16_t i = 0; i < total_c.get_capacity(); ++i) total_c[i] = 0.0f;
)metal";
                }
                src += R"metal(
        for (int g = 0; g < g_count; ++g) {
            #pragma unroll
            for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
            for (int s = 0; s < XG_STEPS; ++s) {
                const int step_idx = g * XG_STEPS + s;
                const int kb = step_idx * 128;
                #pragma unroll
                for (int rl = 0; rl < 4; ++rl) {
                    threadgroup uchar4* dst = (threadgroup uchar4*)(b_sg + (dg * 4 + rl) * 128 + dt * 16);
                    #pragma unroll
                    for (int kq = 0; kq < 4; ++kq) {
                        dst[kq] = decode_quad<STEP, FINE>(words, rl * 4 + kq);
                    }
                }
                if (step_idx + 1 < steps) {
                    words = trellis_load_nax_row_group<K, W, STEP, FINE>(
                    wrow, (k0 + kb) / 16 + 8 + dt, dg, lane);
                }
)metal";
                if (fused) {
                    src += R"metal(
                simdgroup_barrier(mem_flags::mem_threadgroup);
                {
                    auto a = ta.template slice<128, metal::dynamic_extent>(kb, 0);
                    op.run(a, tb, ct_c);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
)metal";
                } else {
                    src += R"metal(
                simdgroup_barrier(mem_flags::mem_threadgroup);
                {
                    InputA ta_cur((device half*)xd_cur, Extents(K, rows), Strides{1, K});
                    auto a = ta_cur.template slice<128, metal::dynamic_extent>(k0 + kb, 0);
                    op.run(a, tb, ct_c);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
)metal";
                }
                src += R"metal(
            }
)metal";
                if (splits == 1) {
                    src += R"metal(
            #pragma unroll
            for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
                const auto idx = ct_c.get_multidimensional_index(i);
                const int m = int(idx[1]);
                if (m < rows) {
                    const float partial_g = (ct_c[i] * 64.0f) - (centre * xsum_t[m * g_count + g]);
                    total_c[i] = total_c[i] + partial_g;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* zs = (threadgroup float*)stage;
        #pragma unroll
        for (uint16_t i = 0; i < total_c.get_capacity(); ++i) {
            const auto idx = total_c.get_multidimensional_index(i);
            const int m = int(idx[1]);
            if (m < rows) {
                zs[m * 128 + 16 * int(sg) + int(idx[0])] = total_c[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < rows) {
            #pragma unroll
            for (int r = 0; r < MS; ++r) {
                const int m = int(sg) + 8 * r;
                if (m >= rows) break;
                const float4 v = *(const threadgroup float4*)(zs + m * 128 + rb);
)metal";
                    const std::string zname = pass == 0 ? "z1" : "z3";
                    src += "                " + zname + "[r][0] = v.x; " + zname + "[r][1] = v.y; " +
                           zname + "[r][2] = v.z; " + zname + "[r][3] = v.w;\n";
                    src += "            }\n        }\n";
                    if (pass == 0) {
                        src += "        threadgroup_barrier(mem_flags::mem_threadgroup);\n";
                    }
                    src += "    }\n";
                } else {
                    const std::string base_off = pass == 0 ? "0u" : "half_scratch";
                    src += "            device coherent(device) float* slc_f = scratch + " + base_off +
                           " + size_t(blk) * size_t(S_TOTAL) * size_t(rows) * 128u;\n";
                    src += R"metal(
            const size_t seg_id = size_t(b_begin + g);
            #pragma unroll
            for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
                const auto idx = ct_c.get_multidimensional_index(i);
                const int m = int(idx[1]);
                if (m < rows) {
                    const float partial_g = (ct_c[i] * 64.0f) - (centre * xsum_t[m * g_count + g]);
                    slc_f[(seg_id * size_t(rows) + size_t(m)) * 128u + size_t(16 * int(sg) + int(idx[0]))] = partial_g;
                }
            }
        }
    }
)metal";
                }
            }
            if (splits > 1) {
                src += R"metal(
    threadgroup uint tg_done;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
        tg_done = atomic_fetch_add_explicit(counters + blk, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_done != uint(NSPLIT - 1)) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (int(sg) >= rows) return;
    const device coherent(device) float4* slc4_1 =
        (const device coherent(device) float4*)scratch + size_t(blk) * size_t(S_TOTAL) * size_t(rows) * 32u + lane;
    const device coherent(device) float4* slc4_3 =
        (const device coherent(device) float4*)(scratch + half_scratch) +
        size_t(blk) * size_t(S_TOTAL) * size_t(rows) * 32u + lane;
    #pragma unroll
    for (int r = 0; r < MS; ++r) {
        const int m = int(sg) + 8 * r;
        if (m >= rows) break;
        float4 acc1 = float4(0.0f);
        float4 acc3 = float4(0.0f);
        for (int s2 = 0; s2 < S_TOTAL; ++s2) {
            const size_t off = (size_t(s2) * size_t(rows) + size_t(m)) * 32u;
            acc1 = acc1 + slc4_1[off];
            acc3 = acc3 + slc4_3[off];
        }
        z1[r][0] = acc1.x; z1[r][1] = acc1.y; z1[r][2] = acc1.z; z1[r][3] = acc1.w;
        z3[r][0] = acc3.x; z3[r][1] = acc3.y; z3[r][2] = acc3.z; z3[r][3] = acc3.w;
    }
)metal";
            } else {
                src += "    if (int(sg) >= rows) return;\n";
            }
            src += R"metal(
    const auto osign1 = signs1 + K / 32;
    const auto osign3 = signs3 + K / 32;
    #pragma unroll
    for (int r = 0; r < MS; ++r) {
        const int m = int(sg) + 8 * r;
        if (m >= rows) break;
        float zz1[4], zz3[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            zz1[q] = z1[r][q] * (float(rs1[row0 + q]) * norm);
            zz3[q] = z3[r][q] * (float(rs3[row0 + q]) * norm);
        }
        fwht128_simd(zz1, lane);
        fwht128_simd(zz3, lane);
        bfloat4 act;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float g_val = with_sign(zz1[q], osign1, row0 + q);
            const float u_val = with_sign(zz3[q], osign3, row0 + q);
            act[q] = trellis_swiglu_bf16_elem(g_val, u_val, limit);
        }
        *(device packed_bfloat4*)(y + size_t(m) * N + row0) = packed_bfloat4(act);
    }
}
)metal";
            return src;
        });
    }

    int n_;
    int k_;
    TrellisCode code_;
    int nsplit_;
    int rot_in_;
    int m_cap_;
    bool fused_;
    bool same_isign_;
    int rows_;
    float swiglu_limit_;
    int scratch_size_;
};

inline bool nax_rows_supported(const TrellisLinearEntry& tr);
inline bool prefill_int8_should_run(const TrellisLinearEntry& tr);
inline std::vector<array> rotate_quant_g128(const TrellisLinearEntry& tr, const array& x);
inline array dense_prefill_int8_nax(const TrellisLinearEntry& tr,
                                    const std::vector<array>& quantized, int rows,
                                    bool force_long = false);
inline array swiglu_clamped_bf16_pair(const array& gate, const array& up, float limit);

inline std::array<array, 2> project_shared_int8_gate_up(
    const TrellisLinearEntry& tr1, const TrellisLinearEntry& tr3, const array& x) {
    const int rows = x.shape(0);
    const auto quantized = rotate_quant_g128(tr1, x);
    ++nax_shared_rotate_calls;
    return {dense_prefill_int8_nax(tr1, quantized, rows),
            dense_prefill_int8_nax(tr3, quantized, rows)};
}

// Set VESPERFORGE_TRELLIS_PREFILL_PAIRED_SWIGLU=0 to fall back to separate prefill gate and up projections.
inline bool prefill_paired_swiglu_enabled() {
    const char* env = std::getenv("VESPERFORGE_TRELLIS_PREFILL_PAIRED_SWIGLU");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline std::optional<array> project_paired_swiglu(const TrellisLinearEntry& tr1,
                                                  const TrellisLinearEntry& tr3,
                                                  const array& x,
                                                  float swiglu_limit) {
    if (mx::default_device() != mx::Device::gpu || !mx::metal::is_nax_available() ||
        x.ndim() != 2 || x.dtype() != mx::bfloat16) {
        return std::nullopt;
    }
    const int rows = x.shape(0);
    if (rows <= 0 || x.shape(1) != tr1.k ||
        tr1.n != tr3.n || tr1.k != tr3.k || tr1.rot_in != tr3.rot_in) {
        return std::nullopt;
    }
    const bool mid_rows = rows > nax_tile_rows;
    if (mid_rows) {
        const bool int8_gate = prefill_int8_should_run(tr1);
        const bool int8_up = prefill_int8_should_run(tr3);
        if (int8_gate || int8_up) {
            if (!int8_gate || !int8_up || !same_input_signs(tr1, tr3)) return std::nullopt;
            const auto [gate, up] = project_shared_int8_gate_up(tr1, tr3, x);
            return swiglu_clamped_bf16_pair(gate, up, swiglu_limit);
        }
        if (rows > nax_group_max_rows) {
            if (!prefill_paired_swiglu_enabled() || tr1.grouped_words || tr3.grouped_words ||
                !same_input_signs(tr1, tr3) ||
                !prefill_tile_aligned(tr1) || !prefill_tile_aligned(tr3)) {
                return std::nullopt;
            }
            const auto xc = mx::contiguous(x, false, mx::Device::gpu);
            const auto rot = rotate(tr1, xc);
            ++nax_shared_rotate_calls;
            return swiglu_clamped_bf16_pair(
                dense_prefill_nax(tr1, rot, rows),
                dense_prefill_nax(tr3, rot, rows),
                swiglu_limit);
        }
        if (tr3.grouped_words) return std::nullopt;
    }
    if (tr1.code != tr3.code || (!mid_rows && !nax_rows_supported(tr1))) {
        return std::nullopt;
    }
    const bool same_isign = same_input_signs(tr1, tr3);
    if (const int kr = nax_t6_split_k(tr1, rows, true); kr && same_isign && !tr3.grouped_words) {
        ++nax_paired_swiglu_calls;
        return nax_t6_rows(tr1, x, kr, &tr3, swiglu_limit);
    }
    const int splits = mid_rows ? nax_mid_rows_nsplit(tr1, rows) : nax_nsplit(tr1);
    if (mid_rows && splits == 1) return std::nullopt;
    const int xg = rotation_group(tr1.rot_in);
    const int xgroups = tr1.k / xg;
    int scratch_size = 1;
    if (splits > 1) {
        const auto half = nax_scratch_size_checked(tr1.n, rows, splits, xgroups);
        if (!half || static_cast<size_t>(*half) > nax_max_scratch_floats / 2) {
            return std::nullopt;
        }
        scratch_size = *half * 2;
    }
    const bool fused = !mid_rows && nax_can_fuse_rotation_nsplit(tr1, rows, splits);
    const int m_cap = nax_group_row_bucket(rows);
    const auto xc = mx::contiguous(x, false, mx::Device::gpu);
    std::vector<array> inputs;
    if (fused) {
        inputs = {tr1.words, tr1.signs_concat, tr1.rscale,
                  tr3.words, tr3.signs_concat, tr3.rscale, xc};
    } else {
        const auto rot1 = rotate(tr1, xc);
        const auto rot3 = same_isign ? rot1 : rotate(tr3, xc);
        inputs = {tr1.words, tr1.signs_concat, tr1.rscale,
                  tr3.words, tr3.signs_concat, tr3.rscale,
                  rot1[0], rot1[1], rot3[0], rot3[1]};
    }
    ++nax_paired_swiglu_calls;
    return array::make_arrays(
        {{rows, tr1.n}},
        {mx::bfloat16},
        std::make_shared<NaxPairedSwigluPrimitive>(
            mx::to_stream(mx::Device::gpu),
            tr1.n, tr1.k, tr1.code, splits, tr1.rot_in, m_cap, fused, same_isign,
            rows, swiglu_limit, scratch_size),
        inputs)[0];
}

inline constexpr auto exact_prefill_header = R"metal(
inline uint4 trellis_exact_load_half8(const device half* p) { return *(const device uint4*)p; }
inline uint4 trellis_exact_load_half8(const constant half* p) { return *(const constant uint4*)p; }

template <int K, int W, int STEP, int FINE, bool GROUPED = false>
inline void trellis_exact_load_b_tile(const device uint* bank, int col, int k, int tid,
                                      threadgroup uchar4 (*b_tg)[4][129]) {
    const int kc_tile = tid & 3;
    const int group = (tid >> 2) & 3;
    const int nr_tile = tid >> 4;
    const device uint4* wrow = (const device uint4*)bank + size_t(col / 16 + nr_tile) * (K / 16) * (W / 4);
    const auto words = trellis_load_row_group<K, W, STEP, FINE, GROUPED>(wrow, k / 16 + kc_tile, group);
    const int n_local_base = nr_tile * 16 + group * 4;
    #pragma unroll
    for (int rl = 0; rl < 4; ++rl) {
        const int n_col = n_local_base + rl;
        #pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
            b_tg[kq][kc_tile][n_col] = decode_quad<STEP, FINE>(words, rl * 4 + kq);
        }
    }
}

template <int BM, int K, typename Xh>
inline void trellis_exact_load_xh_tile(Xh xh, int row, int len, int c, int tid,
                                       threadgroup half (*xh_tg)[64]) {
    if constexpr (BM == 32) {
        const int a_tid = tid - 128;
        const int k_vec = a_tid & 7;
        const int m_base = a_tid >> 3;
        #pragma unroll
        for (int mr = m_base; mr < 32; mr += 16) {
            const uint4 val = (mr < len)
                ? trellis_exact_load_half8(xh + size_t(row + mr) * K + c + k_vec * 8)
                : uint4(0u);
            *(threadgroup uint4*)(xh_tg[mr] + k_vec * 8) = val;
        }
    } else {
        const int k_vec = tid & 7;
        const int mr = tid >> 3;
        const uint4 val = (mr < len)
            ? trellis_exact_load_half8(xh + size_t(row + mr) * K + c + k_vec * 8)
            : uint4(0u);
        *(threadgroup uint4*)(xh_tg[mr] + k_vec * 8) = val;
    }
}

template <int M_ACT>
inline void trellis_exact_fma_tile(const threadgroup uchar4 (*b_tg)[4][129],
                                   const threadgroup half (*xh_tg)[64],
                                   int m_off, int n0, int n1,
                                   thread float (*acc)[2]) {
    #pragma clang fp reassociate(off) contract(off)
    #pragma unroll
    for (int kc_tile = 0; kc_tile < 4; ++kc_tile) {
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const float4 b0_lo = float4(b_tg[pair][kc_tile][n0]);
            const float4 b0_hi = float4(b_tg[pair + 2][kc_tile][n0]);
            const float4 b1_lo = float4(b_tg[pair][kc_tile][n1]);
            const float4 b1_hi = float4(b_tg[pair + 2][kc_tile][n1]);
            const int k_lo = kc_tile * 16 + pair * 4;
            const int k_hi = k_lo + 8;
            #pragma unroll
            for (int r = 0; r < M_ACT; ++r) {
                const half4 x_lo = *(const threadgroup half4*)(xh_tg[m_off + r] + k_lo);
                const half4 x_hi = *(const threadgroup half4*)(xh_tg[m_off + r] + k_hi);
                const float s0_0 = float(x_lo[0]) * b0_lo[0] + float(x_lo[1]) * b0_lo[1];
                const float s1_0 = float(x_hi[0]) * b0_hi[0] + float(x_hi[1]) * b0_hi[1];
                acc[r][0] = acc[r][0] + (s0_0 + s1_0);
                const float s0_1 = float(x_lo[2]) * b0_lo[2] + float(x_lo[3]) * b0_lo[3];
                const float s1_1 = float(x_hi[2]) * b0_hi[2] + float(x_hi[3]) * b0_hi[3];
                acc[r][0] = acc[r][0] + (s0_1 + s1_1);

                const float t0_0 = float(x_lo[0]) * b1_lo[0] + float(x_lo[1]) * b1_lo[1];
                const float t1_0 = float(x_hi[0]) * b1_hi[0] + float(x_hi[1]) * b1_hi[1];
                acc[r][1] = acc[r][1] + (t0_0 + t1_0);
                const float t0_1 = float(x_lo[2]) * b1_lo[2] + float(x_lo[3]) * b1_lo[3];
                const float t1_1 = float(x_hi[2]) * b1_hi[2] + float(x_hi[3]) * b1_hi[3];
                acc[r][1] = acc[r][1] + (t0_1 + t1_1);
            }
        }
    }
}

template <typename Scale, typename Signs>
inline void trellis_exact_fwht128_row(const threadgroup float* smem_row,
                                      Scale rs, float rs_scale,
                                      Signs osign, int col, uint lane,
                                      thread float* zz) {
    #pragma clang fp reassociate(off) contract(off)
    const int rb = 4 * int(lane);
    const int col_n = col + rb;
    const float4 v = *(const threadgroup float4*)(smem_row + rb);
    zz[0] = v.x * (float(rs[col_n]) * rs_scale);
    zz[1] = v.y * (float(rs[col_n + 1]) * rs_scale);
    zz[2] = v.z * (float(rs[col_n + 2]) * rs_scale);
    zz[3] = v.w * (float(rs[col_n + 3]) * rs_scale);
    fwht128_simd(zz, lane);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        zz[q] = with_sign(zz[q], osign, col_n + q);
    }
}
)metal";

inline constexpr auto exact_prefill_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int S = K / XG;
    constexpr int SG_M = BM / 8;
    constexpr int NUM_SG = BM == 32 ? 8 : 4;
    constexpr float centre = as_type<float>(uint(CENTRE_BITS));
    constexpr float rs_scale = as_type<float>(uint(RS_SCALE_BITS));

    const int tid = int(thread_position_in_threadgroup.x);
    const uint lane = thread_index_in_simdgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int sg_m = tid >> 6;
    const int col_pair = tid & 63;
    const int m_off = sg_m * 8;
    const int n0 = 2 * col_pair;
    const int n1 = n0 + 1;
    const int col = int(threadgroup_position_in_grid.x) * BN;
    const int row = int(threadgroup_position_in_grid.y) * BM;
    const int len = min(BM, rows - row);
    const int m_act = min(8, max(0, len - m_off));

    union alignas(16) ExactPrefillSmem {
        struct {
            uchar4 b[4][4][129];
            half xh[BM][64];
        } tile;
        float epilogue[8][128];
    };
    threadgroup ExactPrefillSmem smem;

    float total[8][2];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        total[r][0] = 0.0f;
        total[r][1] = 0.0f;
    }

    for (int split = 0; split < S; ++split) {
        float acc[8][2];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            acc[r][0] = 0.0f;
            acc[r][1] = 0.0f;
        }
        const int first = split * XG;
        for (int c = first; c < first + XG; c += BK) {
            if constexpr (BM == 32) {
                if (tid < 128) {
                    trellis_exact_load_b_tile<K, W, STEP, FINE>(w, col, c, tid, smem.tile.b);
                } else {
                    trellis_exact_load_xh_tile<BM, K>(xh, row, len, c, tid, smem.tile.xh);
                }
            } else {
                trellis_exact_load_b_tile<K, W, STEP, FINE>(w, col, c, tid, smem.tile.b);
                trellis_exact_load_xh_tile<BM, K>(xh, row, len, c, tid, smem.tile.xh);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (m_act > 0) {
                if (m_act <= 4) {
                    trellis_exact_fma_tile<4>(smem.tile.b, smem.tile.xh, m_off, n0, n1, acc);
                } else {
                    trellis_exact_fma_tile<8>(smem.tile.b, smem.tile.xh, m_off, n0, n1, acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (m_act > 0) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < m_act) {
                    const float offset = centre * xsum[size_t(row + m_off + r) * S + split];
                    total[r][0] += (acc[r][0] * 64.0f) - offset;
                    total[r][1] += (acc[r][1] * 64.0f) - offset;
                }
            }
        }
    }

    const auto osign = signs + K / 32;
    const int rb = 4 * int(lane);
    #pragma unroll
    for (int g = 0; g < SG_M; ++g) {
        const int m_base_g = g * 8;
        const int m_act_g = min(8, max(0, len - m_base_g));
        if (m_act_g <= 0) break;
        if (sg_m == g) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < m_act_g) {
                    smem.epilogue[r][n0] = total[r][0];
                    smem.epilogue[r][n1] = total[r][1];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int r = sg; r < 8; r += NUM_SG) {
            if (r < m_act_g) {
                float zz[4];
                trellis_exact_fwht128_row(smem.epilogue[r], rs, rs_scale, osign, col, lane, zz);
                device bfloat* dst = y + size_t(row + m_base_g + r) * N + col + rb;
                dst[0] = bfloat(zz[0]);
                dst[1] = bfloat(zz[1]);
                dst[2] = bfloat(zz[2]);
                dst[3] = bfloat(zz[3]);
            }
        }
        if (g + 1 < SG_M) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
)metal";

inline thread_local uint64_t exact_prefill_calls = 0;
inline thread_local uint64_t nax_prefill_calls = 0;
inline thread_local uint64_t nax_prefill_preunpack_calls = 0;
inline thread_local uint64_t prefill_int8_calls = 0;
inline thread_local uint64_t prefill_int8_preunpack_calls = 0;
inline thread_local bool prefill_int8_active = false;
inline constexpr int nax_prefill_preunpack_min_rows = 1024;
inline constexpr size_t nax_prefill_preunpack_max_bytes = 84u * 1024u * 1024u;

// Set VESPERFORGE_TRELLIS_LINEAR_PREFILL_INT8=0 to fall back to the FP16xU8 NAX prefill kernel.
inline bool prefill_int8_enabled() {
    const char* env = std::getenv("VESPERFORGE_TRELLIS_LINEAR_PREFILL_INT8");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

struct PrefillInt8Scope {
    bool previous;
    explicit PrefillInt8Scope(bool enabled) noexcept : previous(prefill_int8_active) {
        prefill_int8_active = enabled;
    }
    PrefillInt8Scope(const PrefillInt8Scope&) = delete;
    PrefillInt8Scope& operator=(const PrefillInt8Scope&) = delete;
    ~PrefillInt8Scope() noexcept {
        prefill_int8_active = previous;
    }
};

inline bool valid_rot_int8(int rot) {
    return rot == 128 || rot == 256 || rot == 512 || rot == 1024 || rot == 2048 || rot == 4096;
}

inline bool prefill_int8_supported(const TrellisLinearEntry& tr) {
    return mx::default_device() == mx::Device::gpu &&
           mx::metal::is_nax_available() &&
           prefill_tile_aligned(tr) &&
           tr.k % 128 == 0 &&
           valid_rot_int8(tr.rot_in) &&
           tr.k % tr.rot_in == 0 &&
           !tr.grouped_words;
}

inline bool prefill_int8_should_run(const TrellisLinearEntry& tr) {
    return prefill_int8_active && prefill_int8_enabled() && prefill_int8_supported(tr);
}

inline array dense_prefill_exact(const TrellisLinearEntry& tr, const array& x) {
    static const std::string header =
        std::string(signs_header) + codes_header + nax_rows_header + exact_prefill_header;
    static const auto kernel = vf::metal_kernel(
        "trellis_dense_prefill_exact", {"w", "xh", "xsum", "rs", "signs", "rows"}, {"y"},
        exact_prefill_source, header);
    const int rows = x.shape(0);
    const int xg = rotation_group(tr.rot_in);
    const auto spec = parameters(tr.code);
    const float rs_scale = rscale_normalizer(tr.rot_in);
    const auto rotated = rotate(tr, x);
    constexpr int bn = 128;
    const int n_tiles = tr.n / bn;
    const int bm = size_t((rows + 31) / 32) * size_t(n_tiles) < 64 ? 16 : 32;
    const int m_tiles = (rows + bm - 1) / bm;
    const int tgroup = bm == 32 ? 256 : 128;
    ++exact_prefill_calls;
    return kernel(
        {tr.words, rotated[0], rotated[1], tr.rscale, tr.signs_concat, array(rows)},
        {{rows, tr.n}}, {mx::bfloat16}, {tgroup * n_tiles, m_tiles, 1}, {tgroup, 1, 1},
        {{"N", tr.n}, {"K", tr.k}, {"BM", bm}, {"XG", xg}, {"W", static_cast<int>(tr.code)},
         {"STEP", spec.step}, {"FINE", spec.fine},
         {"CENTRE_BITS", std::bit_cast<int>(spec.centre)},
         {"RS_SCALE_BITS", std::bit_cast<int>(rs_scale)}},
        std::nullopt, false, mx::Device::gpu)[0];
}

inline constexpr auto nax_prefill_header = R"metal(
inline uint4 trellis_load_half8_bits(const device half* p) { return *(const device uint4*)p; }
inline uint4 trellis_load_half8_bits(const constant half* p) { return *(const constant uint4*)p; }

template <int K, int W, int STEP, int FINE, int PAD_K, int K_TILES = 4, bool GROUPED = false>
inline void trellis_prefill_load_b_tile(const device uint* w, int col, int k, int tid,
                                        threadgroup uchar* b) {
    const int kc_tile = tid % K_TILES;
    const int group = (tid / K_TILES) & 3;
    const int nr_tile = tid / (K_TILES * 4);
    const device uint4* wrow = (const device uint4*)w + size_t(col / 16 + nr_tile) * (K / 16) * (W / 4);
    const auto words = trellis_load_row_group<K, W, STEP, FINE, GROUPED>(wrow, k / 16 + kc_tile, group);
    const int n_local_base = nr_tile * 16 + group * 4;
    const int k_local_base = kc_tile * 16;
    #pragma unroll
    for (int rl = 0; rl < 4; ++rl) {
        threadgroup uchar4* dst = (threadgroup uchar4*)(b + (n_local_base + rl) * PAD_K + k_local_base);
        #pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
            dst[kq] = decode_quad<STEP, FINE>(words, rl * 4 + kq);
        }
    }
}

// SWIZZLE 0 walks N tiles along x, 1 walks M tiles along x, and G > 1 visits G N tiles per M tile.
template <int SWIZZLE, int BM, int BN, int N>
inline int2 trellis_prefill_tile(uint3 tg, int rows) {
    if constexpr (SWIZZLE == 0) return int2(int(tg.x), int(tg.y));
    if constexpr (SWIZZLE == 1) return int2(int(tg.y), int(tg.x));
    const int n_tiles_total = N / BN;
    const int m_tiles_total = (rows + BM - 1) / BM;
    const int linear = int(tg.y) * n_tiles_total + int(tg.x);
    const int group_size = SWIZZLE * m_tiles_total;
    const int g_id = linear / group_size;
    const int rem = linear - g_id * group_size;
    const int n_start = g_id * SWIZZLE;
    const int gn_eff = min(SWIZZLE, n_tiles_total - n_start);
    const int m_tile = rem / gn_eff;
    return int2(n_start + (rem - m_tile * gn_eff), m_tile);
}

inline void trellis_store_bf16_quad(device bfloat* dst, const thread float* zz) {
    device uint* o = (device uint*)dst;
    o[0] = f2bf(zz[0]) | (f2bf(zz[1]) << 16);
    o[1] = f2bf(zz[2]) | (f2bf(zz[3]) << 16);
}
)metal";

inline constexpr auto nax_preunpack_source = R"metal(
    const int tid = int(thread_position_in_threadgroup.x);
    const int n_tile = int(threadgroup_position_in_grid.x);
    const int k_tile = int(threadgroup_position_in_grid.y);
    const int kc_tile = tid & 3;
    const int group = (tid >> 2) & 3;
    const int nr_tile = tid >> 4;
    const device uint4* wrow = (const device uint4*)w + size_t(n_tile * 8 + nr_tile) * (K / 16) * (W / 4);
    const auto words = trellis_load_row_group<K, W, STEP, FINE>(wrow, k_tile * 4 + kc_tile, group);
    const int n_local_base = nr_tile * 16 + group * 4;
    const int k_local_base = kc_tile * 16;
    device uchar* tile_dst = u + (size_t(n_tile) * size_t(K / 64) + size_t(k_tile)) * 8192u;
    #pragma unroll
    for (int rl = 0; rl < 4; ++rl) {
        const uchar4 q0 = decode_quad<STEP, FINE>(words, rl * 4 + 0);
        const uchar4 q1 = decode_quad<STEP, FINE>(words, rl * 4 + 1);
        const uchar4 q2 = decode_quad<STEP, FINE>(words, rl * 4 + 2);
        const uchar4 q3 = decode_quad<STEP, FINE>(words, rl * 4 + 3);
        *(device uint4*)(tile_dst + (n_local_base + rl) * 64 + k_local_base) =
            uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
    }
)metal";

inline constexpr auto nax_prefill_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int PAD_K_A = BK + 8;
    constexpr int PAD_K_B = BK + 16;
    constexpr int S = K / XG;
    constexpr int SM = BM / 2;
    constexpr int SN = 32;
    constexpr float centre = as_type<float>(uint(CENTRE_BITS));
    constexpr float rs_scale = as_type<float>(uint(RS_SCALE_BITS));

    const int tid = int(thread_position_in_threadgroup.x);
    const uint lane = thread_index_in_simdgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int sg_m = sg >> 2;
    const int sg_n = sg & 3;
    const int2 tile = trellis_prefill_tile<SWIZZLE, BM, BN, N>(threadgroup_position_in_grid, rows);
    const int col = tile.x * BN;
    const int row = tile.y * BM;

    union alignas(16) PrefillSmem {
        struct {
            half a[BM * PAD_K_A];
            uchar b[BN * PAD_K_B];
        } ab;
        float c[32 * BN];
    };
    threadgroup PrefillSmem smem;
    threadgroup float row_xsum[BM];

    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using InputA = metal::tensor<threadgroup half, Extents, metal::tensor_inline>;
    using InputB = metal::tensor<threadgroup uchar, Extents, metal::tensor_inline>;
    using Output = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;
    InputA ta(smem.ab.a, Extents(PAD_K_A, BM), Strides{1, PAD_K_A});
    InputB tb(smem.ab.b, Extents(PAD_K_B, BN), Strides{1, PAD_K_B});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        SM, SN, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    using SliceA = decltype(ta.template slice<32, SM>(0, 0));
    using SliceB = decltype(tb.template slice<32, SN>(0, 0));
    auto total = op.template get_destination_cooperative_tensor<SliceA, SliceB, float>();
    auto acc = op.template get_destination_cooperative_tensor<SliceA, SliceB, float>();
    for (uint16_t i = 0; i < total.get_capacity(); ++i) total[i] = 0.0f;

    const int a_tid = tid - 128;
    const int k_vec = a_tid & 7;
    const int m_base = a_tid >> 3;

    for (int split = 0; split < S; ++split) {
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
        if (tid < BM) {
            const int m_global = row + tid;
            row_xsum[tid] = (m_global < rows) ? xsum[size_t(m_global) * S + split] : 0.0f;
        }
        const int first = split * XG;
        for (int k = first; k < first + XG; k += BK) {
            if (tid < 128) {
                trellis_prefill_load_b_tile<K, W, STEP, FINE, PAD_K_B>(
                    (const device uint*)w, col, k, tid, smem.ab.b);
            } else {
                #pragma unroll
                for (int mr = m_base; mr < BM; mr += 16) {
                    const int m_global = row + mr;
                    const uint4 val = (m_global < rows)
                        ? trellis_load_half8_bits(xh + size_t(m_global) * K + k + k_vec * 8)
                        : uint4(0u);
                    *(threadgroup uint4*)(smem.ab.a + mr * PAD_K_A + k_vec * 8) = val;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto a0 = ta.template slice<32, SM>(0, sg_m * SM);
            auto b0 = tb.template slice<32, SN>(0, sg_n * SN);
            op.run(a0, b0, acc);
            auto a1 = ta.template slice<32, SM>(32, sg_m * SM);
            auto b1 = tb.template slice<32, SN>(32, sg_n * SN);
            op.run(a1, b1, acc);

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            const int m_loc = sg_m * SM + int(acc.get_multidimensional_index(i)[1]);
            const float partial_s = (acc[i] * 64.0f) - (centre * row_xsum[m_loc]);
            total[i] = total[i] + partial_s;
        }
        if (split + 1 < S) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const auto osign = signs + K / 32;
    const int rb = 4 * int(lane);
    if constexpr (BM == 64) {
        Output out(smem.c, Extents(BN, SM), Strides{1, BN});
        #pragma unroll
        for (int phase = 0; phase < 2; ++phase) {
            if (sg_m == phase) {
                total.store(out.template slice<SN, SM>(sg_n * SN, 0));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int mr = sg + 8 * r;
                const int m_global = row + phase * SM + mr;
                if (m_global < rows) {
                    float zz[4];
                    trellis_exact_fwht128_row(smem.c + mr * BN, rs, rs_scale, osign, col, lane, zz);
                    trellis_store_bf16_quad(y + size_t(m_global) * N + col + rb, zz);
                }
            }
            if (phase == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        Output out(smem.c, Extents(BN, BM), Strides{1, BN});
        total.store(out.template slice<SN, SM>(sg_n * SN, sg_m * SM));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int mr = sg + 8 * r;
            const int m_global = row + mr;
            if (m_global < rows) {
                float zz[4];
                trellis_exact_fwht128_row(smem.c + mr * BN, rs, rs_scale, osign, col, lane, zz);
                trellis_store_bf16_quad(y + size_t(m_global) * N + col + rb, zz);
            }
        }
    }
)metal";

// Each simdgroup owns 32 output columns of a 32 x 128 tile. A comes straight from the
// rotated activation and B from the pre-unpacked tiles, so the K loop has no threadgroup
// staging and no barrier. The last tile moves back to end at the last row, recomputes the
// rows of the tile before it and stores only its own rows. It needs at least 32 rows.
inline constexpr auto nax_prefill_preunpacked_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int BM = 32;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int SN = 32;
    constexpr int S = K / XG;
    constexpr float centre = as_type<float>(uint(CENTRE_BITS));
    constexpr float rs_scale = as_type<float>(uint(RS_SCALE_BITS));

    const uint lane = thread_index_in_simdgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int2 tile = trellis_prefill_tile<SWIZZLE, BM, BN, N>(threadgroup_position_in_grid, rows);
    const int col = tile.x * BN;
    const int row = min(tile.y * BM, rows - BM);
    const int own = tile.y * BM - row;

    threadgroup float c[BM * BN];

    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using InputA = metal::tensor<device half, Extents, metal::tensor_inline>;
    using InputB = metal::tensor<device uchar, Extents, metal::tensor_inline>;
    using Output = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;
    InputA ta((device half*)xh + size_t(row) * K, Extents(K, BM), Strides{1, K});
    InputB tb((device uchar*)w + size_t(tile.x) * size_t(K / BK) * size_t(BN * BK),
              Extents(BK, (K / BK) * BN), Strides{1, BK});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, SN, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    using SliceA = decltype(ta.template slice<32, BM>(0, 0));
    using SliceB = decltype(tb.template slice<32, SN>(0, 0));
    auto total = op.template get_destination_cooperative_tensor<SliceA, SliceB, float>();
    auto acc = op.template get_destination_cooperative_tensor<SliceA, SliceB, float>();
    for (uint16_t i = 0; i < total.get_capacity(); ++i) total[i] = 0.0f;

    for (int split = 0; split < S; ++split) {
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
        const int first = split * XG;
        for (int k = first; k < first + XG; k += BK) {
            const int b_row = (k / BK) * BN + sg * SN;
            auto a0 = ta.template slice<32, BM>(k, 0);
            auto b0 = tb.template slice<32, SN>(0, b_row);
            op.run(a0, b0, acc);
            auto a1 = ta.template slice<32, BM>(k + 32, 0);
            auto b1 = tb.template slice<32, SN>(32, b_row);
            op.run(a1, b1, acc);
        }
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            const int m_loc = int(acc.get_multidimensional_index(i)[1]);
            const float partial_s = (acc[i] * 64.0f) - (centre * xsum[size_t(row + m_loc) * S + split]);
            total[i] = total[i] + partial_s;
        }
    }

    Output out(c, Extents(BN, BM), Strides{1, BN});
    total.store(out.template slice<SN, BM>(sg * SN, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const auto osign = signs + K / 32;
    const int rb = 4 * int(lane);
    #pragma unroll
    for (int r = 0; r < BM / 4; ++r) {
        const int mr = sg + 4 * r;
        if (mr >= own) {
            float zz[4];
            trellis_exact_fwht128_row(c + mr * BN, rs, rs_scale, osign, col, lane, zz);
            trellis_store_bf16_quad(y + size_t(row + mr) * N + col + rb, zz);
        }
    }
)metal";

inline bool dense_prefill_uses_preunpack(const TrellisLinearEntry& tr, int rows) {
    if (rows < nax_prefill_preunpack_min_rows || tr.n <= 0 || tr.k <= 0) return false;
    return size_t(tr.n) <= nax_prefill_preunpack_max_bytes / size_t(tr.k);
}

inline array preunpack_b_tiles(const TrellisLinearEntry& tr) {
    static const std::string header = std::string(signs_header) + codes_header + nax_rows_header;
    static const auto kernel = vf::metal_kernel(
        "trellis_preunpack_b_tiles", {"w"}, {"u"}, nax_preunpack_source, header);
    const auto spec = parameters(tr.code);
    const int n_tiles = tr.n / 128;
    const int k_tiles = tr.k / 64;
    return kernel(
        {tr.words},
        {{n_tiles, k_tiles, 128, 64}}, {mx::uint8},
        {128 * n_tiles, k_tiles, 1}, {128, 1, 1},
        {{"K", tr.k}, {"W", static_cast<int>(tr.code)}, {"STEP", spec.step}, {"FINE", spec.fine}},
        std::nullopt, false, mx::Device::gpu)[0];
}

inline const std::string& nax_prefill_kernel_header() {
    static const std::string header = std::string(
        "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n") +
        signs_header + codes_header + nax_rows_header + exact_prefill_header + nax_prefill_header;
    return header;
}

inline array dense_prefill_preunpacked(const TrellisLinearEntry& tr, const std::vector<array>& rotated,
                                       int rows) {
    static const auto kernel = vf::metal_kernel(
        "trellis_dense_prefill_preunpacked", {"w", "xh", "xsum", "rs", "signs", "rows"}, {"y"},
        nax_prefill_preunpacked_source, nax_prefill_kernel_header());
    constexpr int bm = 32;
    constexpr int bn = 128;
    constexpr int threads = 128;
    const int m_tiles = (rows + bm - 1) / bm;
    const int n_tiles = tr.n / bn;
    const auto spec = parameters(tr.code);
    const float rs_scale = rscale_normalizer(tr.rot_in);
    const int swizzle = tr.k <= 2048 && n_tiles >= 16 ? 16 : 1;
    const int gx = swizzle == 1 ? threads * m_tiles : threads * n_tiles;
    const int gy = swizzle == 1 ? n_tiles : m_tiles;
    ++nax_prefill_preunpack_calls;
    return kernel(
        {preunpack_b_tiles(tr), rotated[0], rotated[1], tr.rscale, tr.signs_concat, array(rows)},
        {{rows, tr.n}}, {mx::bfloat16}, {gx, gy, 1}, {threads, 1, 1},
        {{"N", tr.n}, {"K", tr.k}, {"XG", rotation_group(tr.rot_in)},
         {"SWIZZLE", swizzle},
         {"CENTRE_BITS", std::bit_cast<int>(spec.centre)},
         {"RS_SCALE_BITS", std::bit_cast<int>(rs_scale)}},
        std::nullopt, false, mx::Device::gpu)[0];
}

inline array dense_prefill_nax(const TrellisLinearEntry& tr, const std::vector<array>& rotated,
                               int rows, bool force_long) {
    static const auto kernel = vf::metal_kernel(
        "trellis_dense_prefill_nax", {"w", "xh", "xsum", "rs", "signs", "rows"}, {"y"},
        nax_prefill_source, nax_prefill_kernel_header());
    const bool long_route = force_long || rows >= nax_prefill_preunpack_min_rows;
    ++nax_prefill_calls;
    if (long_route && rows >= 32 && dense_prefill_uses_preunpack(tr, nax_prefill_preunpack_min_rows)) {
        return dense_prefill_preunpacked(tr, rotated, rows);
    }
    const int bm = rows <= 32 ? 32 : 64;
    constexpr int bn = 128;
    const int m_tiles = (rows + bm - 1) / bm;
    const int n_tiles = tr.n / bn;
    const auto spec = parameters(tr.code);
    const float rs_scale = rscale_normalizer(tr.rot_in);
    const int swizzle = long_route ? 1 : 0;
    const int gx = swizzle == 1 ? nax_threads * m_tiles : nax_threads * n_tiles;
    const int gy = swizzle == 1 ? n_tiles : m_tiles;
    return kernel(
        {tr.words, rotated[0], rotated[1], tr.rscale, tr.signs_concat, array(rows)},
        {{rows, tr.n}}, {mx::bfloat16}, {gx, gy, 1}, {nax_threads, 1, 1},
        {{"N", tr.n}, {"K", tr.k}, {"BM", bm}, {"XG", rotation_group(tr.rot_in)},
         {"W", static_cast<int>(tr.code)}, {"STEP", spec.step}, {"FINE", spec.fine},
         {"SWIZZLE", swizzle},
         {"CENTRE_BITS", std::bit_cast<int>(spec.centre)},
         {"RS_SCALE_BITS", std::bit_cast<int>(rs_scale)}},
        std::nullopt, false, mx::Device::gpu)[0];
}

inline constexpr auto dense_rotate_quant_g128_header = R"metal(
inline void trellis_dense_fwht128_reg(thread float* u, uint lane) {
    #pragma clang fp reassociate(off) contract(off)
    #pragma unroll
    for (int h = 1; h < 4; h <<= 1) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if ((r & h) == 0) {
                const float a = u[r], b = u[r + h];
                u[r] = a + b;
                u[r + h] = a - b;
            }
        }
    }
    #pragma unroll
    for (uint dl = 1u; dl < 32u; dl <<= 1) {
        const bool up = (lane & dl) != 0u;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float peer = simd_shuffle_xor(u[r], dl);
            u[r] = up ? (peer - u[r]) : (u[r] + peer);
        }
    }
}

inline void trellis_dense_quant_g128_simd(float4 y4, uint lane,
                                          device int8_t* out_q,
                                          device float* out_s,
                                          device float* out_sum) {
    #pragma clang fp reassociate(off) contract(off)
    const bool lbad = !isfinite(y4.x) || !isfinite(y4.y) || !isfinite(y4.z) || !isfinite(y4.w);
    const float lmax = fmax(fmax(fabs(y4.x), fabs(y4.y)), fmax(fabs(y4.z), fabs(y4.w)));
    const float lsum = (y4.x + y4.y) + (y4.z + y4.w);
    const float absmax = simd_max(lmax);
    const float sum128 = simd_sum(lsum);
    const bool any_bad = simd_any(lbad) || !isfinite(absmax) || !isfinite(sum128);
    if (any_bad) {
        *(device uint*)(out_q + lane * 4u) = 0u;
        if (lane == 0u) {
            const float bad_val = isfinite(sum128) ? NAN : sum128;
            *out_s = bad_val;
            *out_sum = bad_val;
        }
        return;
    }
    const bool nonzero = (absmax > 1e-30f);
    const float scale = nonzero ? (absmax * (1.0f / 127.0f)) : 0.0f;
    const float inv_scale = nonzero ? (127.0f / absmax) : 0.0f;
    const int8_t q0 = int8_t(clamp(rint(y4.x * inv_scale), -127.0f, 127.0f));
    const int8_t q1 = int8_t(clamp(rint(y4.y * inv_scale), -127.0f, 127.0f));
    const int8_t q2 = int8_t(clamp(rint(y4.z * inv_scale), -127.0f, 127.0f));
    const int8_t q3 = int8_t(clamp(rint(y4.w * inv_scale), -127.0f, 127.0f));
    const uint packed = uint(uchar(q0)) | (uint(uchar(q1)) << 8) |
                        (uint(uchar(q2)) << 16) | (uint(uchar(q3)) << 24);
    *(device uint*)(out_q + lane * 4u) = packed;
    const int lqsum = int(q0) + int(q1) + int(q2) + int(q3);
    const float qsum128 = float(simd_sum(lqsum)) * scale;
    if (lane == 0u) {
        *out_s = scale;
        *out_sum = qsum128;
    }
}
)metal";

// Set VESPERFORGE_TRELLIS_DENSE_QUANT_WIDE_ROT_VEC=0 to select the scalar wide rotation fallback.
inline bool dense_quant_wide_rot_vec_enabled() {
    const char* env = std::getenv("VESPERFORGE_TRELLIS_DENSE_QUANT_WIDE_ROT_VEC");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline std::atomic<uint64_t> dense_quant_wide_rot_vec_hits{0};

inline constexpr auto dense_rotate_quant_g128_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int NG = K / 128;
    const int tid = int(thread_position_in_threadgroup.x);
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

#ifdef TRELLIS_DENSE_SWIGLU
    const float lim = limit_buf[0];
#define TRELLIS_DENSE_LOAD4(offset) trellis_dense_swiglu4(x + (offset), up + (offset), lim)
#elif defined(VF_TRELLIS_GROUPED_8X1024)
#define TRELLIS_DENSE_LOAD4(offset) \
    bfloat4(*(const device packed_bfloat4*)(x + \
        (((((size_t(offset) & 8191u) >> 10) * size_t(rows) + (size_t(offset) >> 13)) << 10) + \
         (size_t(offset) & 1023u))))
#else
#define TRELLIS_DENSE_LOAD4(offset) bfloat4(*(const device packed_bfloat4*)(x + (offset)))
#endif

    if constexpr (ROT == 128) {
        const size_t tg_idx = size_t(threadgroup_position_in_grid.y) * size_t(threadgroups_per_grid.x) +
                              size_t(threadgroup_position_in_grid.x);
        const size_t blk = tg_idx * 8u + size_t(sg);
        constexpr size_t nb = size_t(K / 128);
        if (blk >= size_t(rows) * nb) return;
        const size_t m = blk / nb;
        const size_t b = blk % nb;
        const size_t first = b * 128u;
        const size_t offset = m * size_t(K) + first;
        const size_t base = size_t(lane) * 4u;
        const uint s_word = signs[(first + base) >> 5];
        const uint bit0 = uint((first + base) & 31u);
        const bfloat4 g4 = TRELLIS_DENSE_LOAD4(offset + base);
        float u[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            u[c] = as_type<float>(as_type<uint>(float(g4[c])) ^ (((s_word >> (bit0 + uint(c))) & 1u) << 31));
        }
        trellis_dense_fwht128_reg(u, lane);
        trellis_dense_quant_g128_simd(
            float4(u[0], u[1], u[2], u[3]), lane,
            xq + m * size_t(K) + first,
            ascale + m * size_t(NG) + b,
            gsum + m * size_t(NG) + b);
    } else if constexpr (ROT == 256) {
        const size_t tg_idx = size_t(threadgroup_position_in_grid.y) * size_t(threadgroups_per_grid.x) +
                              size_t(threadgroup_position_in_grid.x);
        const size_t pair_id = sg >> 1;
        const size_t half_id = sg & 1u;
        const size_t blk = tg_idx * 4u + pair_id;
        constexpr size_t nb = size_t(K / 256);
        const bool valid = blk < size_t(rows) * nb;
        const size_t m = valid ? (blk / nb) : 0u;
        const size_t b = valid ? (blk % nb) : 0u;
        const size_t first = b * 256u;
        alignas(16) threadgroup float tmp[1024];
        if (valid) {
            const size_t offset = m * size_t(K) + first + half_id * 128u;
            const size_t base = size_t(lane) * 4u;
            const uint s_word = signs[(first + half_id * 128u + base) >> 5];
            const uint bit0 = uint((first + half_id * 128u + base) & 31u);
            const bfloat4 g4 = TRELLIS_DENSE_LOAD4(offset + base);
            float u[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                u[c] = as_type<float>(as_type<uint>(float(g4[c])) ^ (((s_word >> (bit0 + uint(c))) & 1u) << 31));
            }
            trellis_dense_fwht128_reg(u, lane);
            *(threadgroup float4*)(tmp + pair_id * 256u + half_id * 128u + base) =
                float4(u[0], u[1], u[2], u[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!valid) return;
        const float4 o0 = *(const threadgroup float4*)(tmp + pair_id * 256u + lane * 4u);
        const float4 o1 = *(const threadgroup float4*)(tmp + pair_id * 256u + 128u + lane * 4u);
        const float4 y4 = half_id ? (o0 - o1) : (o0 + o1);
        trellis_dense_quant_g128_simd(
            y4, lane,
            xq + m * size_t(K) + first + half_id * 128u,
            ascale + m * size_t(NG) + b * 2u + half_id,
            gsum + m * size_t(NG) + b * 2u + half_id);
    } else if constexpr (ROT == 512) {
        const size_t m = size_t(threadgroup_position_in_grid.z) * size_t(threadgroups_per_grid.y) +
                         size_t(threadgroup_position_in_grid.y);
        if (m >= size_t(rows)) return;
        const size_t b = size_t(threadgroup_position_in_grid.x);
        const size_t first = b * 512u;
        const size_t offset = m * size_t(K) + first;
        const size_t base = size_t(tid) * 4u;
        const uint s_word = signs[(first + base) >> 5];
        const uint bit0 = uint((first + base) & 31u);
        const bfloat4 g4 = TRELLIS_DENSE_LOAD4(offset + base);
        float u[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            u[c] = as_type<float>(as_type<uint>(float(g4[c])) ^ (((s_word >> (bit0 + uint(c))) & 1u) << 31));
        }
        trellis_dense_fwht128_reg(u, lane);
        alignas(16) threadgroup float tmp[512];
        *(threadgroup float4*)(tmp + base) = float4(u[0], u[1], u[2], u[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float4 o0 = *(const threadgroup float4*)(tmp + 0u * 128u + lane * 4u);
        const float4 o1 = *(const threadgroup float4*)(tmp + 1u * 128u + lane * 4u);
        const float4 o2 = *(const threadgroup float4*)(tmp + 2u * 128u + lane * 4u);
        const float4 o3 = *(const threadgroup float4*)(tmp + 3u * 128u + lane * 4u);
        const float4 t0 = (sg & 1u) ? (o0 - o1) : (o0 + o1);
        const float4 t1 = (sg & 1u) ? (o2 - o3) : (o2 + o3);
        const float4 y4 = (sg & 2u) ? (t0 - t1) : (t0 + t1);
        trellis_dense_quant_g128_simd(
            y4, lane,
            xq + m * size_t(K) + first + size_t(sg) * 128u,
            ascale + m * size_t(NG) + b * 4u + size_t(sg),
            gsum + m * size_t(NG) + b * 4u + size_t(sg));
    } else if constexpr (ROT == 1024) {
        const size_t m = size_t(threadgroup_position_in_grid.z) * size_t(threadgroups_per_grid.y) +
                         size_t(threadgroup_position_in_grid.y);
        if (m >= size_t(rows)) return;
        const size_t b = size_t(threadgroup_position_in_grid.x);
        const size_t first = b * 1024u;
        const size_t offset = m * size_t(K) + first;
        const size_t base = size_t(tid) * 4u;
        const uint s_word = signs[(first + base) >> 5];
        const uint bit0 = uint((first + base) & 31u);
        const bfloat4 g4 = TRELLIS_DENSE_LOAD4(offset + base);
        float u[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            u[c] = as_type<float>(as_type<uint>(float(g4[c])) ^ (((s_word >> (bit0 + uint(c))) & 1u) << 31));
        }
        trellis_dense_fwht128_reg(u, lane);
        alignas(16) threadgroup float tmp[1024];
        *(threadgroup float4*)(tmp + base) = float4(u[0], u[1], u[2], u[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float4 o0 = *(const threadgroup float4*)(tmp + 0u * 128u + lane * 4u);
        const float4 o1 = *(const threadgroup float4*)(tmp + 1u * 128u + lane * 4u);
        const float4 o2 = *(const threadgroup float4*)(tmp + 2u * 128u + lane * 4u);
        const float4 o3 = *(const threadgroup float4*)(tmp + 3u * 128u + lane * 4u);
        const float4 o4 = *(const threadgroup float4*)(tmp + 4u * 128u + lane * 4u);
        const float4 o5 = *(const threadgroup float4*)(tmp + 5u * 128u + lane * 4u);
        const float4 o6 = *(const threadgroup float4*)(tmp + 6u * 128u + lane * 4u);
        const float4 o7 = *(const threadgroup float4*)(tmp + 7u * 128u + lane * 4u);
        const float4 a0 = (sg & 1u) ? (o0 - o1) : (o0 + o1);
        const float4 a1 = (sg & 1u) ? (o2 - o3) : (o2 + o3);
        const float4 a2 = (sg & 1u) ? (o4 - o5) : (o4 + o5);
        const float4 a3 = (sg & 1u) ? (o6 - o7) : (o6 + o7);
        const float4 b0 = (sg & 2u) ? (a0 - a1) : (a0 + a1);
        const float4 b1 = (sg & 2u) ? (a2 - a3) : (a2 + a3);
        const float4 y4 = (sg & 4u) ? (b0 - b1) : (b0 + b1);
        trellis_dense_quant_g128_simd(
            y4, lane,
            xq + m * size_t(K) + first + size_t(sg) * 128u,
            ascale + m * size_t(NG) + b * 8u + size_t(sg),
            gsum + m * size_t(NG) + b * 8u + size_t(sg));
#if !defined(VF_TRELLIS_DENSE_QUANT_WIDE_ROT_SCALAR)
    } else if constexpr (ROT == 2048) {
        const size_t m = size_t(threadgroup_position_in_grid.z) * size_t(threadgroups_per_grid.y) +
                         size_t(threadgroup_position_in_grid.y);
        if (m >= size_t(rows)) return;
        const size_t b = size_t(threadgroup_position_in_grid.x);
        const size_t first = b * 2048u;
        const size_t offset = m * size_t(K) + first;
        const size_t lane4 = size_t(lane) * 4u;
        float4 v[2];
        #pragma unroll
        for (uint blk = 0u; blk < 2u; ++blk) {
            const size_t base = size_t(sg * 2u + blk) * 128u + lane4;
            const uint s_word = signs[(first + base) >> 5];
            const uint bit0 = uint((first + base) & 31u);
            const bfloat4 g4 = TRELLIS_DENSE_LOAD4(offset + base);
            float u[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                u[c] = as_type<float>(as_type<uint>(float(g4[c])) ^ (((s_word >> (bit0 + uint(c))) & 1u) << 31));
            }
            trellis_dense_fwht128_reg(u, lane);
            v[blk] = float4(u[0], u[1], u[2], u[3]);
        }
        alignas(16) threadgroup float tmp[2048];
        *(threadgroup float4*)(tmp + size_t(sg * 2u + 0u) * 128u + lane4) = v[0] + v[1];
        *(threadgroup float4*)(tmp + size_t(sg * 2u + 1u) * 128u + lane4) = v[0] - v[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint p = sg & 1u;
        const uint q = sg >> 1;
        const float4 o0 = *(const threadgroup float4*)(tmp + size_t(0u * 2u + p) * 128u + lane4);
        const float4 o1 = *(const threadgroup float4*)(tmp + size_t(1u * 2u + p) * 128u + lane4);
        const float4 o2 = *(const threadgroup float4*)(tmp + size_t(2u * 2u + p) * 128u + lane4);
        const float4 o3 = *(const threadgroup float4*)(tmp + size_t(3u * 2u + p) * 128u + lane4);
        const float4 o4 = *(const threadgroup float4*)(tmp + size_t(4u * 2u + p) * 128u + lane4);
        const float4 o5 = *(const threadgroup float4*)(tmp + size_t(5u * 2u + p) * 128u + lane4);
        const float4 o6 = *(const threadgroup float4*)(tmp + size_t(6u * 2u + p) * 128u + lane4);
        const float4 o7 = *(const threadgroup float4*)(tmp + size_t(7u * 2u + p) * 128u + lane4);
        const float4 a0 = (q & 1u) ? (o0 - o1) : (o0 + o1);
        const float4 a1 = (q & 1u) ? (o2 - o3) : (o2 + o3);
        const float4 a2 = (q & 1u) ? (o4 - o5) : (o4 + o5);
        const float4 a3 = (q & 1u) ? (o6 - o7) : (o6 + o7);
        const float4 b0 = (q & 2u) ? (a0 - a1) : (a0 + a1);
        const float4 b1 = (q & 2u) ? (a2 - a3) : (a2 + a3);
        const size_t g_lo = size_t(sg);
        const size_t g_hi = size_t(sg) + 8u;
        trellis_dense_quant_g128_simd(
            b0 + b1, lane,
            xq + m * size_t(K) + first + g_lo * 128u,
            ascale + m * size_t(NG) + b * 16u + g_lo,
            gsum + m * size_t(NG) + b * 16u + g_lo);
        trellis_dense_quant_g128_simd(
            b0 - b1, lane,
            xq + m * size_t(K) + first + g_hi * 128u,
            ascale + m * size_t(NG) + b * 16u + g_hi,
            gsum + m * size_t(NG) + b * 16u + g_hi);
    } else if constexpr (ROT == 4096) {
        const size_t m = size_t(threadgroup_position_in_grid.z) * size_t(threadgroups_per_grid.y) +
                         size_t(threadgroup_position_in_grid.y);
        if (m >= size_t(rows)) return;
        const size_t b = size_t(threadgroup_position_in_grid.x);
        const size_t first = b * 4096u;
        const size_t offset = m * size_t(K) + first;
        const size_t lane4 = size_t(lane) * 4u;
        float4 v[4];
        #pragma unroll
        for (uint blk = 0u; blk < 4u; ++blk) {
            const size_t base = size_t(sg * 4u + blk) * 128u + lane4;
            const uint s_word = signs[(first + base) >> 5];
            const uint bit0 = uint((first + base) & 31u);
            const bfloat4 g4 = TRELLIS_DENSE_LOAD4(offset + base);
            float u[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                u[c] = as_type<float>(as_type<uint>(float(g4[c])) ^ (((s_word >> (bit0 + uint(c))) & 1u) << 31));
            }
            trellis_dense_fwht128_reg(u, lane);
            v[blk] = float4(u[0], u[1], u[2], u[3]);
        }
        const float4 s0 = v[0] + v[1];
        const float4 s1 = v[0] - v[1];
        const float4 s2 = v[2] + v[3];
        const float4 s3 = v[2] - v[3];
        alignas(16) threadgroup float tmp[4096];
        *(threadgroup float4*)(tmp + size_t(sg * 4u + 0u) * 128u + lane4) = s0 + s2;
        *(threadgroup float4*)(tmp + size_t(sg * 4u + 1u) * 128u + lane4) = s1 + s3;
        *(threadgroup float4*)(tmp + size_t(sg * 4u + 2u) * 128u + lane4) = s0 - s2;
        *(threadgroup float4*)(tmp + size_t(sg * 4u + 3u) * 128u + lane4) = s1 - s3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint p = sg & 3u;
        const uint g2 = sg >> 2;
        const float4 o0 = *(const threadgroup float4*)(tmp + size_t(0u * 4u + p) * 128u + lane4);
        const float4 o1 = *(const threadgroup float4*)(tmp + size_t(1u * 4u + p) * 128u + lane4);
        const float4 o2 = *(const threadgroup float4*)(tmp + size_t(2u * 4u + p) * 128u + lane4);
        const float4 o3 = *(const threadgroup float4*)(tmp + size_t(3u * 4u + p) * 128u + lane4);
        const float4 o4 = *(const threadgroup float4*)(tmp + size_t(4u * 4u + p) * 128u + lane4);
        const float4 o5 = *(const threadgroup float4*)(tmp + size_t(5u * 4u + p) * 128u + lane4);
        const float4 o6 = *(const threadgroup float4*)(tmp + size_t(6u * 4u + p) * 128u + lane4);
        const float4 o7 = *(const threadgroup float4*)(tmp + size_t(7u * 4u + p) * 128u + lane4);
        const float4 a0 = g2 ? (o0 - o1) : (o0 + o1);
        const float4 a1 = g2 ? (o2 - o3) : (o2 + o3);
        const float4 a2 = g2 ? (o4 - o5) : (o4 + o5);
        const float4 a3 = g2 ? (o6 - o7) : (o6 + o7);
        const float4 b0 = a0 + a1;
        const float4 b1 = a2 + a3;
        const float4 b2 = a0 - a1;
        const float4 b3 = a2 - a3;
        const size_t g0 = size_t(sg);
        const size_t g1 = size_t(sg) + 8u;
        const size_t g2_out = size_t(sg) + 16u;
        const size_t g3_out = size_t(sg) + 24u;
        trellis_dense_quant_g128_simd(
            b0 + b1, lane,
            xq + m * size_t(K) + first + g0 * 128u,
            ascale + m * size_t(NG) + b * 32u + g0,
            gsum + m * size_t(NG) + b * 32u + g0);
        trellis_dense_quant_g128_simd(
            b2 + b3, lane,
            xq + m * size_t(K) + first + g1 * 128u,
            ascale + m * size_t(NG) + b * 32u + g1,
            gsum + m * size_t(NG) + b * 32u + g1);
        trellis_dense_quant_g128_simd(
            b0 - b1, lane,
            xq + m * size_t(K) + first + g2_out * 128u,
            ascale + m * size_t(NG) + b * 32u + g2_out,
            gsum + m * size_t(NG) + b * 32u + g2_out);
        trellis_dense_quant_g128_simd(
            b2 - b3, lane,
            xq + m * size_t(K) + first + g3_out * 128u,
            ascale + m * size_t(NG) + b * 32u + g3_out,
            gsum + m * size_t(NG) + b * 32u + g3_out);
#endif
    } else {
#ifdef TRELLIS_DENSE_SWIGLU
        static_assert(ROT <= 4096, "unsupported SwiGLU rotation");
#else
        const size_t m = size_t(threadgroup_position_in_grid.z) * size_t(threadgroups_per_grid.y) +
                         size_t(threadgroup_position_in_grid.y);
        if (m >= size_t(rows)) return;
        const size_t b = size_t(threadgroup_position_in_grid.x);
        const size_t first = b * size_t(ROT);
        alignas(16) threadgroup float tmp[ROT];
        for (int i = tid; i < ROT; i += 256) {
            tmp[i] = with_sign(
                trellis_load_in1(x, m, first + size_t(i), size_t(K), size_t(rows)),
                signs, int(first) + i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int h = 1; h < ROT; h <<= 1) {
            for (int p = tid; p < ROT / 2; p += 256) {
                const int i = (p / h) * (2 * h) + (p % h);
                const float a = tmp[i], b2 = tmp[i + h];
                tmp[i] = a + b2;
                tmp[i + h] = a - b2;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        constexpr int G_PER_ROT = ROT / 128;
        for (int g_loc = int(sg); g_loc < G_PER_ROT; g_loc += 8) {
            const float4 y4 = *(const threadgroup float4*)(tmp + g_loc * 128 + int(lane) * 4);
            trellis_dense_quant_g128_simd(
                y4, lane,
                xq + m * size_t(K) + first + size_t(g_loc) * 128u,
                ascale + m * size_t(NG) + b * size_t(G_PER_ROT) + size_t(g_loc),
                gsum + m * size_t(NG) + b * size_t(G_PER_ROT) + size_t(g_loc));
        }
#endif
    }
#undef TRELLIS_DENSE_LOAD4
)metal";

inline constexpr auto dense_swiglu_quant_g128_header = R"metal(
#define TRELLIS_DENSE_SWIGLU
inline bfloat4 trellis_dense_swiglu4(
    const device bfloat* gate, const device bfloat* up, float limit) {
    const bfloat4 g4 = bfloat4(*(const device packed_bfloat4*)gate);
    const bfloat4 u4 = bfloat4(*(const device packed_bfloat4*)up);
    bfloat4 out;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        out[c] = trellis_swiglu_bf16_elem(float(g4[c]), float(u4[c]), limit);
    }
    return out;
}
)metal";

inline thread_local uint64_t shared_swiglu_quant_calls = 0;

template <bool Swiglu>
inline std::vector<array> rotate_quant_g128_impl(
    const TrellisLinearEntry& tr, const array& x, const array* up = nullptr, float limit = 0.0f) {
    const int rows = x.shape(0);
    if (rows == 0 || x.size() == 0) {
        return {mx::zeros({0, tr.k}, mx::int8),
                mx::zeros({0, tr.k / 128}, mx::float32),
                mx::zeros({0, tr.k / 128}, mx::float32)};
    }
    static const auto kernel = vf::metal_kernel(
        Swiglu ? "trellis_dense_swiglu_rotate_quant_g128" : "trellis_dense_rotate_quant_g128",
        Swiglu ? std::vector<std::string>{"x", "signs", "rows", "up", "limit_buf"}
               : std::vector<std::string>{"x", "signs", "rows"},
        {"xq", "ascale", "gsum"},
        dense_rotate_quant_g128_source,
        std::string(signs_header) + dense_rotate_quant_g128_header +
            (Swiglu ? std::string(nax_rows_header) + nax_swiglu_header + dense_swiglu_quant_g128_header
                    : std::string{}));
    const auto* active_kernel = &kernel;
    const array* grouped_src = nullptr;
    if constexpr (!Swiglu) {
        grouped_src = peel_grouped_8x1024_input(x, rows, tr.k);
        const bool grouped = grouped_src != nullptr;
        if (grouped) {
            grouped_rotate_8x1024_hits.fetch_add(1, std::memory_order_relaxed);
        }
        bool use_scalar_wide = false;
        if (tr.rot_in == 2048 || tr.rot_in == 4096) {
            if (dense_quant_wide_rot_vec_enabled()) {
                dense_quant_wide_rot_vec_hits.fetch_add(1, std::memory_order_relaxed);
            } else {
                use_scalar_wide = true;
            }
        }
        if (grouped) {
            if (use_scalar_wide) {
                static const auto grouped_scalar_wide_kernel = vf::metal_kernel(
                    "trellis_dense_rotate_quant_g128_grouped_8x1024_scalar_wide",
                    {"x", "signs", "rows"}, {"xq", "ascale", "gsum"},
                    dense_rotate_quant_g128_source,
                    std::string("#define VF_TRELLIS_GROUPED_8X1024 1\n"
                                "#define VF_TRELLIS_DENSE_QUANT_WIDE_ROT_SCALAR\n") +
                        signs_header + dense_rotate_quant_g128_header);
                active_kernel = &grouped_scalar_wide_kernel;
            } else {
                static const auto grouped_kernel = vf::metal_kernel(
                    "trellis_dense_rotate_quant_g128_grouped_8x1024",
                    {"x", "signs", "rows"}, {"xq", "ascale", "gsum"},
                    dense_rotate_quant_g128_source,
                    std::string("#define VF_TRELLIS_GROUPED_8X1024 1\n") +
                        signs_header + dense_rotate_quant_g128_header);
                active_kernel = &grouped_kernel;
            }
        } else if (use_scalar_wide) {
            static const auto scalar_wide_kernel = vf::metal_kernel(
                "trellis_dense_rotate_quant_g128_scalar_wide",
                {"x", "signs", "rows"}, {"xq", "ascale", "gsum"},
                dense_rotate_quant_g128_source,
                std::string("#define VF_TRELLIS_DENSE_QUANT_WIDE_ROT_SCALAR\n") +
                    signs_header + dense_rotate_quant_g128_header);
            active_kernel = &scalar_wide_kernel;
        }
    }
    std::tuple<int, int, int> grid;
    std::tuple<int, int, int> tgroup;
    if (tr.rot_in == 128 || tr.rot_in == 256) {
        const size_t per_tg = tr.rot_in == 128 ? 8u : 4u;
        const size_t total_blocks = size_t(rows) * size_t(tr.k / tr.rot_in);
        const size_t total_tgs = (total_blocks + per_tg - 1u) / per_tg;
        constexpr size_t max_x_tgs = 32768u;
        const int gx_tgs = total_tgs > max_x_tgs ? int(max_x_tgs) : int(total_tgs);
        const int gy_tgs = total_tgs > max_x_tgs ? int((total_tgs + max_x_tgs - 1u) / max_x_tgs) : 1;
        grid = {256 * gx_tgs, gy_tgs, 1};
        tgroup = {256, 1, 1};
    } else {
        const int tg = tr.rot_in == 512 ? 128 : 256;
        constexpr int max_y = 32768;
        const int gy = std::min(rows, max_y);
        const int gz = (rows + gy - 1) / gy;
        grid = {tg * (tr.k / tr.rot_in), gy, gz};
        tgroup = {tg, 1, 1};
    }
    std::vector<array> inputs{grouped_src ? *grouped_src : x, tr.signs_concat, array(rows)};
    if constexpr (Swiglu) {
        const std::array<float, 4> lim_arr{limit, 0.0f, 0.0f, 0.0f};
        inputs.emplace_back(*up);
        inputs.emplace_back(lim_arr.data(), mx::Shape{4}, mx::float32);
        ++shared_swiglu_quant_calls;
    }
    return (*active_kernel)(
        inputs,
        {{rows, tr.k}, {rows, tr.k / 128}, {rows, tr.k / 128}},
        {mx::int8, mx::float32, mx::float32},
        grid, tgroup,
        {{"K", tr.k}, {"ROT", tr.rot_in}},
        std::nullopt, false, mx::Device::gpu);
}

inline std::vector<array> rotate_quant_g128(const TrellisLinearEntry& tr, const array& x) {
    return rotate_quant_g128_impl<false>(tr, x);
}

inline std::vector<array> swiglu_rotate_quant_g128(
    const TrellisLinearEntry& tr, const array& gate, const array& up, float limit) {
    return rotate_quant_g128_impl<true>(tr, gate, &up, limit);
}

// Set VESPERFORGE_TRELLIS_SHARED_SWIGLU_QUANT=0 to materialize the BF16 activation.
inline std::optional<array> try_project_shared_ffn_prefill_int8(
    const TrellisLinearEntry& tr1, const TrellisLinearEntry& tr3,
    const TrellisLinearEntry& tr2, const array& x, float limit) {
    const char* env = std::getenv("VESPERFORGE_TRELLIS_SHARED_SWIGLU_QUANT");
    if ((env && std::strcmp(env, "0") == 0) ||
        x.ndim() != 2 || x.dtype() != mx::bfloat16 || x.shape(0) <= nax_tile_rows ||
        x.shape(1) != tr1.k || tr1.k != tr3.k || tr1.n != tr3.n ||
        tr1.rot_in != tr3.rot_in || tr2.k != tr1.n ||
        tr2.rot_in > (dense_quant_wide_rot_vec_enabled() ? 4096 : 1024) ||
        !prefill_int8_should_run(tr1) || !prefill_int8_should_run(tr3) ||
        !prefill_int8_should_run(tr2) || !same_input_signs(tr1, tr3)) {
        return std::nullopt;
    }
    const auto [gate, up] = project_shared_int8_gate_up(tr1, tr3, x);
    return dense_prefill_int8_nax(tr2, swiglu_rotate_quant_g128(tr2, gate, up, limit), x.shape(0));
}

inline constexpr auto nax_prefill_int8_header = R"metal(
template <int K, int W, int STEP, int FINE, int PAD_K, bool GROUPED = false>
inline void trellis_prefill_load_b_tile_i8_k128(const device uint* w, int col, int k, int tid,
                                                threadgroup int8_t* b) {
    const int kc_tile = tid & 7;
    const int group = (tid >> 3) & 3;
    const int nr_tile = tid >> 5;
    const device uint4* wrow = (const device uint4*)w + size_t(col / 16 + nr_tile) * (K / 16) * (W / 4);
    const auto words = trellis_load_row_group<K, W, STEP, FINE, GROUPED>(wrow, k / 16 + kc_tile, group);
    const int n_local_base = nr_tile * 16 + group * 4;
    const int k_local_base = kc_tile * 16;
    #pragma unroll
    for (int rl = 0; rl < 4; ++rl) {
        threadgroup uint* dst = (threadgroup uint*)(b + (n_local_base + rl) * PAD_K + k_local_base);
        #pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
            dst[kq] = as_type<uint>(decode_quad<STEP, FINE>(words, rl * 4 + kq)) ^ 0x80808080u;
        }
    }
}
)metal";

inline constexpr auto nax_preunpack_i8_source = R"metal(
    const int tid = int(thread_position_in_threadgroup.x);
    const int n_tile = int(threadgroup_position_in_grid.x);
    const int k_tile = int(threadgroup_position_in_grid.y);
    const int kc_tile = tid & 3;
    const int group = (tid >> 2) & 3;
    const int nr_tile = tid >> 4;
    const device uint4* wrow = (const device uint4*)w + size_t(n_tile * 8 + nr_tile) * (K / 16) * (W / 4);
    const auto words = trellis_load_row_group<K, W, STEP, FINE>(wrow, k_tile * 4 + kc_tile, group);
    const int n_local_base = nr_tile * 16 + group * 4;
    const int k_local_base = kc_tile * 16;
    device int8_t* tile_dst = u + (size_t(n_tile) * size_t(K / 64) + size_t(k_tile)) * 8192u;
    #pragma unroll
    for (int rl = 0; rl < 4; ++rl) {
        const uchar4 q0 = decode_quad<STEP, FINE>(words, rl * 4 + 0);
        const uchar4 q1 = decode_quad<STEP, FINE>(words, rl * 4 + 1);
        const uchar4 q2 = decode_quad<STEP, FINE>(words, rl * 4 + 2);
        const uchar4 q3 = decode_quad<STEP, FINE>(words, rl * 4 + 3);
        *(device uint4*)(tile_dst + (n_local_base + rl) * 64 + k_local_base) =
            uint4(as_type<uint>(q0) ^ 0x80808080u,
                  as_type<uint>(q1) ^ 0x80808080u,
                  as_type<uint>(q2) ^ 0x80808080u,
                  as_type<uint>(q3) ^ 0x80808080u);
    }
)metal";

inline constexpr auto nax_prefill_int8_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int BN = 128;
    constexpr int BK_A = 64;
    constexpr int BK_B = 128;
    constexpr int PAD_K_A = BK_A + 16;
    constexpr int PAD_K_B = BK_B + 16;
    constexpr int NG = K / 128;
    constexpr int SM = BM / 2;
    constexpr int SN = 32;
    constexpr float centre_off = as_type<float>(uint(CENTRE_OFF_BITS));
    constexpr float rs_scale = as_type<float>(uint(RS_SCALE_BITS));

    const int tid = int(thread_position_in_threadgroup.x);
    const uint lane = thread_index_in_simdgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int sg_m = sg >> 2;
    const int sg_n = sg & 3;
    const int2 tile = trellis_prefill_tile<SWIZZLE, BM, BN, N>(threadgroup_position_in_grid, rows);
    const int col = tile.x * BN;
    const int row = tile.y * BM;

    union alignas(16) PrefillInt8Smem {
        struct {
            int8_t a[BM * PAD_K_A];
            int8_t b[BN * PAD_K_B];
            float row_scale[BM];
            float row_gsum[BM];
        } ab;
        float c[32 * BN];
    };
    static_assert(sizeof(PrefillInt8Smem) <= 24576);
    threadgroup PrefillInt8Smem smem;

    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using InputA = metal::tensor<threadgroup int8_t, Extents, metal::tensor_inline>;
    using InputB = metal::tensor<threadgroup int8_t, Extents, metal::tensor_inline>;
    using Output = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;
    InputA ta(smem.ab.a, Extents(PAD_K_A, BM), Strides{1, PAD_K_A});
    InputB tb(smem.ab.b, Extents(PAD_K_B, BN), Strides{1, PAD_K_B});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        SM, SN, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    using SliceA = decltype(ta.template slice<64, SM>(0, 0));
    using SliceB = decltype(tb.template slice<64, SN>(0, 0));
    auto total = op.template get_destination_cooperative_tensor<SliceA, SliceB, float>();
    auto acc = op.template get_destination_cooperative_tensor<SliceA, SliceB, int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < total.get_capacity(); ++i) total[i] = 0.0f;

    const int k_vec = tid & 3;
    const int mr_a = tid >> 2;

    for (int g = 0; g < NG; ++g) {
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;
        if (tid < BM) {
            const int m_global = row + tid;
            const size_t gidx = size_t(m_global) * size_t(NG) + size_t(g);
            smem.ab.row_scale[tid] = (m_global < rows) ? ascale[gidx] : 0.0f;
            smem.ab.row_gsum[tid] = (m_global < rows) ? gsum[gidx] : 0.0f;
        }
        const int k = g * BK_B;
        trellis_prefill_load_b_tile_i8_k128<K, W, STEP, FINE, PAD_K_B>(
            (const device uint*)w, col, k, tid, smem.ab.b);

        #pragma unroll
        for (int sub = 0; sub < BK_B; sub += BK_A) {
            if (mr_a < BM) {
                const int m_global = row + mr_a;
                const uint4 val = (m_global < rows)
                    ? *(const device uint4*)(xq + size_t(m_global) * size_t(K) + size_t(k + sub + k_vec * 16))
                    : uint4(0u);
                *(threadgroup uint4*)(smem.ab.a + mr_a * PAD_K_A + k_vec * 16) = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto a0 = ta.template slice<64, SM>(0, sg_m * SM);
            auto b0 = tb.template slice<64, SN>(sub, sg_n * SN);
            op.run(a0, b0, acc);

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            const int m_loc = sg_m * SM + int(acc.get_multidimensional_index(i)[1]);
            total[i] = total[i] + (float(acc[i]) * smem.ab.row_scale[m_loc] +
                                   centre_off * smem.ab.row_gsum[m_loc]);
        }
        if (g + 1 < NG) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const auto osign = signs + K / 32;
    const int rb = 4 * int(lane);
    if constexpr (BM == 64) {
        Output out(smem.c, Extents(BN, SM), Strides{1, BN});
        #pragma unroll
        for (int phase = 0; phase < 2; ++phase) {
            if (sg_m == phase) {
                total.store(out.template slice<SN, SM>(sg_n * SN, 0));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int mr = sg + 8 * r;
                const int m_global = row + phase * SM + mr;
                if (m_global < rows) {
                    float zz[4];
                    trellis_exact_fwht128_row(smem.c + mr * BN, rs, rs_scale, osign, col, lane, zz);
                    trellis_store_bf16_quad(y + size_t(m_global) * N + col + rb, zz);
                }
            }
            if (phase == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        Output out(smem.c, Extents(BN, BM), Strides{1, BN});
        total.store(out.template slice<SN, SM>(sg_n * SN, sg_m * SM));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int mr = sg + 8 * r;
            const int m_global = row + mr;
            if (m_global < rows) {
                float zz[4];
                trellis_exact_fwht128_row(smem.c + mr * BN, rs, rs_scale, osign, col, lane, zz);
                trellis_store_bf16_quad(y + size_t(m_global) * N + col + rb, zz);
            }
        }
    }
)metal";

inline constexpr auto nax_prefill_int8_preunpacked_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int BM = 32;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int SN = 32;
    constexpr int NG = K / 128;
    constexpr float centre_off = as_type<float>(uint(CENTRE_OFF_BITS));
    constexpr float rs_scale = as_type<float>(uint(RS_SCALE_BITS));

    const uint lane = thread_index_in_simdgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int2 tile = trellis_prefill_tile<SWIZZLE, BM, BN, N>(threadgroup_position_in_grid, rows);
    const int col = tile.x * BN;
    const int row = min(tile.y * BM, rows - BM);
    const int own = tile.y * BM - row;

    threadgroup float c[BM * BN];

    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using InputA = metal::tensor<device int8_t, Extents, metal::tensor_inline>;
    using InputB = metal::tensor<device int8_t, Extents, metal::tensor_inline>;
    using Output = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;
    InputA ta((device int8_t*)xq + size_t(row) * size_t(K), Extents(K, BM), Strides{1, K});
    InputB tb((device int8_t*)w + size_t(tile.x) * size_t(K / BK) * size_t(BN * BK),
              Extents(BK, (K / BK) * BN), Strides{1, BK});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, SN, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    using SliceA = decltype(ta.template slice<64, BM>(0, 0));
    using SliceB = decltype(tb.template slice<64, SN>(0, 0));
    auto total = op.template get_destination_cooperative_tensor<SliceA, SliceB, float>();
    auto acc = op.template get_destination_cooperative_tensor<SliceA, SliceB, int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < total.get_capacity(); ++i) total[i] = 0.0f;

    for (int g = 0; g < NG; ++g) {
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;
        const int b_row0 = (g * 2) * BN + sg * SN;
        const int b_row1 = (g * 2 + 1) * BN + sg * SN;
        auto a0 = ta.template slice<64, BM>(g * 128, 0);
        auto b0 = tb.template slice<64, SN>(0, b_row0);
        op.run(a0, b0, acc);
        auto a1 = ta.template slice<64, BM>(g * 128 + 64, 0);
        auto b1 = tb.template slice<64, SN>(0, b_row1);
        op.run(a1, b1, acc);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            const int m_loc = int(acc.get_multidimensional_index(i)[1]);
            const size_t gidx = size_t(row + m_loc) * size_t(NG) + size_t(g);
            total[i] = total[i] + (float(acc[i]) * ascale[gidx] + centre_off * gsum[gidx]);
        }
    }

    Output out(c, Extents(BN, BM), Strides{1, BN});
    total.store(out.template slice<SN, BM>(sg * SN, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const auto osign = signs + K / 32;
    const int rb = 4 * int(lane);
    #pragma unroll
    for (int r = 0; r < BM / 4; ++r) {
        const int mr = sg + 4 * r;
        if (mr >= own) {
            float zz[4];
            trellis_exact_fwht128_row(c + mr * BN, rs, rs_scale, osign, col, lane, zz);
            trellis_store_bf16_quad(y + size_t(row + mr) * N + col + rb, zz);
        }
    }
)metal";

inline const std::string& nax_prefill_int8_kernel_header() {
    static const std::string header = nax_prefill_kernel_header() + nax_prefill_int8_header;
    return header;
}

inline array preunpack_b_tiles_i8(const TrellisLinearEntry& tr) {
    static const std::string header = std::string(signs_header) + codes_header + nax_rows_header;
    static const auto kernel = vf::metal_kernel(
        "trellis_preunpack_b_tiles_i8", {"w"}, {"u"}, nax_preunpack_i8_source, header);
    const auto spec = parameters(tr.code);
    const int n_tiles = tr.n / 128;
    const int k_tiles = tr.k / 64;
    return kernel(
        {tr.words},
        {{n_tiles, k_tiles, 128, 64}}, {mx::int8},
        {128 * n_tiles, k_tiles, 1}, {128, 1, 1},
        {{"K", tr.k}, {"W", static_cast<int>(tr.code)}, {"STEP", spec.step}, {"FINE", spec.fine}},
        std::nullopt, false, mx::Device::gpu)[0];
}

inline array dense_prefill_int8_preunpacked(const TrellisLinearEntry& tr,
                                            const std::vector<array>& quantized, int rows) {
    static const auto kernel = vf::metal_kernel(
        "trellis_dense_prefill_int8_preunpacked",
        {"w", "xq", "ascale", "gsum", "rs", "signs", "rows"}, {"y"},
        nax_prefill_int8_preunpacked_source, nax_prefill_kernel_header());
    constexpr int bm = 32;
    constexpr int bn = 128;
    constexpr int threads = 128;
    const int m_tiles = (rows + bm - 1) / bm;
    const int n_tiles = tr.n / bn;
    const auto spec = parameters(tr.code);
    const float centre_off = 128.0f - spec.centre;
    const float rs_scale = rscale_normalizer(tr.rot_in);
    const int swizzle = tr.k <= 2048 && n_tiles >= 16 ? 16 : 1;
    const int gx = swizzle == 1 ? threads * m_tiles : threads * n_tiles;
    const int gy = swizzle == 1 ? n_tiles : m_tiles;
    ++prefill_int8_preunpack_calls;
    return kernel(
        {preunpack_b_tiles_i8(tr), quantized[0], quantized[1], quantized[2],
         tr.rscale, tr.signs_concat, array(rows)},
        {{rows, tr.n}}, {mx::bfloat16}, {gx, gy, 1}, {threads, 1, 1},
        {{"N", tr.n}, {"K", tr.k}, {"SWIZZLE", swizzle},
         {"CENTRE_OFF_BITS", std::bit_cast<int>(centre_off)},
         {"RS_SCALE_BITS", std::bit_cast<int>(rs_scale)}},
        std::nullopt, false, mx::Device::gpu)[0];
}

inline array dense_prefill_int8_nax(const TrellisLinearEntry& tr,
                                    const std::vector<array>& quantized, int rows,
                                    bool force_long) {
    static const auto kernel = vf::metal_kernel(
        "trellis_dense_prefill_int8_nax",
        {"w", "xq", "ascale", "gsum", "rs", "signs", "rows"}, {"y"},
        nax_prefill_int8_source, nax_prefill_int8_kernel_header());
    const bool long_route = force_long || rows >= nax_prefill_preunpack_min_rows;
    ++prefill_int8_calls;
    if (long_route && rows >= 32 && dense_prefill_uses_preunpack(tr, nax_prefill_preunpack_min_rows)) {
        return dense_prefill_int8_preunpacked(tr, quantized, rows);
    }
    const int bm = rows <= 32 ? 32 : 64;
    constexpr int bn = 128;
    const int m_tiles = (rows + bm - 1) / bm;
    const int n_tiles = tr.n / bn;
    const auto spec = parameters(tr.code);
    const float centre_off = 128.0f - spec.centre;
    const float rs_scale = rscale_normalizer(tr.rot_in);
    const int swizzle = long_route ? 1 : 0;
    const int gx = swizzle == 1 ? nax_threads * m_tiles : nax_threads * n_tiles;
    const int gy = swizzle == 1 ? n_tiles : m_tiles;
    return kernel(
        {tr.words, quantized[0], quantized[1], quantized[2],
         tr.rscale, tr.signs_concat, array(rows)},
        {{rows, tr.n}}, {mx::bfloat16}, {gx, gy, 1}, {nax_threads, 1, 1},
        {{"N", tr.n}, {"K", tr.k}, {"BM", bm},
         {"W", static_cast<int>(tr.code)}, {"STEP", spec.step}, {"FINE", spec.fine},
         {"SWIZZLE", swizzle},
         {"CENTRE_OFF_BITS", std::bit_cast<int>(centre_off)},
         {"RS_SCALE_BITS", std::bit_cast<int>(rs_scale)}},
        std::nullopt, false, mx::Device::gpu)[0];
}

inline array swiglu_clamped_bf16_pair(const array& gate, const array& up, float limit) {
    static const auto kernel = vf::metal_kernel(
        "vf_trellis_swiglu_bf16_pair",
        {"gate", "up", "total", "limit_buf"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint vec = thread_position_in_grid.x;
        const uint base = vec * 4u;
        if (base >= total) return;
        const float lim = limit_buf[0];
        if (base + 4u <= total) {
            const float4 g = float4(((const device packed_bfloat4*)gate)[vec]);
            const float4 u = float4(((const device packed_bfloat4*)up)[vec]);
            bfloat4 act;
            act.x = trellis_swiglu_bf16_elem(g.x, u.x, lim);
            act.y = trellis_swiglu_bf16_elem(g.y, u.y, lim);
            act.z = trellis_swiglu_bf16_elem(g.z, u.z, lim);
            act.w = trellis_swiglu_bf16_elem(g.w, u.w, lim);
            ((device packed_bfloat4*)out)[vec] = packed_bfloat4(act);
        } else {
            for (uint idx = base; idx < total; ++idx) {
                out[idx] = trellis_swiglu_bf16_elem(float(gate[idx]), float(up[idx]), lim);
            }
        }
        )metal",
        std::string(nax_rows_header) + nax_swiglu_header);
    const uint32_t total = static_cast<uint32_t>(gate.size());
    const uint32_t vecs = (total + 3u) / 4u;
    const uint32_t gx = ((vecs + 255u) / 256u) * 256u;
    const std::array<float, 4> lim_arr{limit, 0.0f, 0.0f, 0.0f};
    const array lim_buf(lim_arr.data(), {4}, mx::float32);
    return kernel(
        {gate, up, array(total, mx::uint32), lim_buf},
        {gate.shape()}, {mx::bfloat16},
        {gx, 1, 1}, {256, 1, 1},
        {}, std::nullopt, false, mx::Device::gpu)[0];
}

inline bool nax_rows_supported(const TrellisLinearEntry& tr) {
    if (tr.n <= 0 || tr.k <= 0 || tr.rot_in < 128 || tr.rot_in > 8192 ||
        tr.n % 128 != 0 || tr.k % 128 != 0) {
        return false;
    }
    const int xg = rotation_group(tr.rot_in);
    if (xg <= 0 || tr.k % xg != 0 || xg % 128 != 0) return false;
    const int s_total = tr.k / xg;
    const int splits = nax_nsplit(tr);
    if (splits <= 0 || splits > s_total) return false;
    const int g_max = (s_total + splits - 1) / splits;
    constexpr size_t stage_bytes = 8u * 128u * 16u;
    const size_t xsum_bytes = size_t(nax_tile_rows) * 4u * size_t(g_max);
    return stage_bytes + xsum_bytes <= size_t(nax_tg_bytes);
}

inline bool dense_prefill_nax_fallback(const TrellisLinearEntry& tr, int rows) {
    if (rows <= 0 || !prefill_tile_aligned(tr) || tr.rot_in <= 0) return false;
    const int xg = rotation_group(tr.rot_in);
    if (xg <= 0 || tr.k % xg != 0) return false;
    return !nax_scratch_size_checked(tr.n, rows, 2, tr.k / xg).has_value();
}

inline std::atomic<uint64_t> rms_norm_rot512_hits{0};

inline bool rms_norm_rot512_enabled() {
    // Select separate RMSNorm and rotation with VESPERFORGE_DSV41_FUSED_Q_NORM_ROT512=0.
    const char* value = std::getenv("VESPERFORGE_DSV41_FUSED_Q_NORM_ROT512");
    return !(value && std::string_view(value) == "0");
}

inline bool is_rms_norm_rot512_row_contiguous(const array& a) {
    if (is_known_row_contiguous(a)) return true;
    const array* cur = &a;
    for (int depth = 0; depth < 16 && cur->status() == array::Status::unscheduled &&
                        cur->has_primitive(); ++depth) {
        const std::string_view op = cur->primitive().name();
        if (op == "TrellisNaxRowsGroup") return true;
        if ((op == "Reshape" || op == "AsType") && cur->inputs().size() == 1) {
            cur = &cur->inputs()[0];
            continue;
        }
        break;
    }
    return false;
}

inline bool rms_norm_rotate_512_supported(const TrellisLinearEntry& tr, const array& x,
                                          const array& norm_weight) {
    if (!rms_norm_rot512_enabled() || mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const bool geom_1536 = (tr.k == 1536 && tr.rot_in == 512 && rotation_group(tr.rot_in) == 512);
    const bool geom_1280 = (tr.k == 1280 && tr.rot_in == 256 && rotation_group(tr.rot_in) == 256);
    if (!geom_1536 && !geom_1280) {
        return false;
    }
    if (x.ndim() != 2 || x.dtype() != mx::bfloat16 || x.shape(1) != tr.k ||
        x.size() < 8) {
        return false;
    }
    if (norm_weight.ndim() != 1 || norm_weight.shape(0) != tr.k || norm_weight.size() < 8 ||
        (norm_weight.dtype() != mx::bfloat16 && norm_weight.dtype() != mx::float32)) {
        return false;
    }
    const int tg_threads = tr.k / 4;
    if (x.shape(0) > std::numeric_limits<int>::max() / tg_threads ||
        tr.signs_concat.size() < static_cast<size_t>(tr.k / 32)) {
        return false;
    }
    return is_rms_norm_rot512_row_contiguous(x) && is_known_row_contiguous(norm_weight);
}

inline std::string rms_norm_rotate_512_source(bool emit_normed) {
    std::string src = R"metal(
        #pragma clang fp reassociate(off) contract(off)
        constexpr int K = 1536;
        constexpr int ROT = 512;
        constexpr int XG = 512;
        constexpr int VECTORS = K / 4;
        constexpr int THREADS = 384;
        constexpr int Q = ROT / 4;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const int m = int(threadgroup_position_in_grid.y);
        const size_t row_vec_base = size_t(m) * VECTORS;
        const auto input = (const device packed_bfloat4*)x + row_vec_base;

        const float4 values = float4(input[tid]);
        float sum = 0.0f;
        for (uint i = 0; i < 4; ++i) sum += values[i] * values[i];
        sum = simd_sum(sum);

        threadgroup float partials[32];
        threadgroup float shared_inv_rms;
        if (lane == 0) partials[group] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0) {
            const float row_sum = simd_sum(lane < THREADS / 32 ? partials[lane] : 0.0f);
            if (lane == 0) {
                shared_inv_rms = metal::precise::rsqrt(row_sum * (1.0f / float(K)) + eps_buf[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = shared_inv_rms;
        const float4 scales = float4(weight[tid * 4], weight[tid * 4 + 1],
                                     weight[tid * 4 + 2], weight[tid * 4 + 3]);
        const bfloat4 bf_norm = bfloat4(scales * (values * inv_rms));
)metal";
    if (emit_normed) {
        src += R"metal(
        auto nout = (device bfloat4*)normed + row_vec_base;
        nout[tid] = bf_norm;
)metal";
    }
    src += R"metal(
        const int blk = int(tid) / 128;
        const int ltid = int(tid) % 128;
        const int first = blk * ROT;
        const int base = ltid * 4;
        const uint s_word = signs[(first + base) >> 5];
        const uint bit0 = uint((first + base) & 31);
        float u[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float val = float(bf_norm[c]);
            u[c] = as_type<float>(as_type<uint>(val) ^ (((s_word >> (bit0 + uint(c))) & 1u) << 31));
        }
        if (ltid == 0) {
            xsum[size_t(m) * (K / XG) + blk] = 512.0f * u[0];
        }
        {
            float a = u[0], b = u[1]; u[0] = a + b; u[1] = a - b;
            a = u[2]; b = u[3]; u[2] = a + b; u[3] = a - b;
            a = u[0]; b = u[2]; u[0] = a + b; u[2] = a - b;
            a = u[1]; b = u[3]; u[1] = a + b; u[3] = a - b;
        }
        #pragma unroll
        for (uint dl = 1u; dl < 32u; dl <<= 1) {
            const bool up = (lane & dl) != 0u;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float peer = simd_shuffle_xor(u[r], dl);
                u[r] = up ? (peer - u[r]) : (u[r] + peer);
            }
        }
        alignas(16) threadgroup float rot_tmp[K];
        threadgroup float* blk_tmp = rot_tmp + first;
        *(threadgroup float4*)(blk_tmp + base) = float4(u[0], u[1], u[2], u[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device half* out = xh + size_t(m) * K + first;
        const float o0 = blk_tmp[ltid];
        const float o1 = blk_tmp[ltid + Q];
        const float o2 = blk_tmp[ltid + 2 * Q];
        const float o3 = blk_tmp[ltid + 3 * Q];
        const float t0 = o0 + o1, t1 = o0 - o1;
        const float t2 = o2 + o3, t3 = o2 - o3;
        out[ltid] = half((t0 + t2) / 64.0f);
        out[ltid + Q] = half((t1 + t3) / 64.0f);
        out[ltid + 2 * Q] = half((t0 - t2) / 64.0f);
        out[ltid + 3 * Q] = half((t1 - t3) / 64.0f);
)metal";
    return src;
}

inline std::string rms_norm_rotate_256_source(bool emit_normed) {
    std::string src = R"metal(
        #pragma clang fp reassociate(off) contract(off)
        constexpr int K = 1280;
        constexpr int ROT = 256;
        constexpr int XG = 256;
        constexpr int VECTORS = K / 4;
        constexpr int THREADS = 320;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const int m = int(threadgroup_position_in_grid.y);
        const size_t row_vec_base = size_t(m) * VECTORS;
        const auto input = (const device packed_bfloat4*)x + row_vec_base;

        const float4 values = float4(input[tid]);
        float sum = 0.0f;
        for (uint i = 0; i < 4; ++i) sum += values[i] * values[i];
        sum = simd_sum(sum);

        threadgroup float partials[32];
        threadgroup float shared_inv_rms;
        if (lane == 0) partials[group] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0) {
            const float row_sum = simd_sum(lane < THREADS / 32 ? partials[lane] : 0.0f);
            if (lane == 0) {
                shared_inv_rms = metal::precise::rsqrt(row_sum * (1.0f / float(K)) + eps_buf[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = shared_inv_rms;
        const float4 scales = float4(weight[tid * 4], weight[tid * 4 + 1],
                                     weight[tid * 4 + 2], weight[tid * 4 + 3]);
        const bfloat4 bf_norm = bfloat4((values * inv_rms) * scales);
)metal";
    if (emit_normed) {
        src += R"metal(
        auto nout = (device bfloat4*)normed + row_vec_base;
        nout[tid] = bf_norm;
)metal";
    }
    src += R"metal(
        const int blk = int(tid) / 64;
        const int ltid = int(tid) % 64;
        const uint half_id = uint(ltid >> 5);
        const int first = blk * ROT;
        const int base = ltid * 4;
        const uint s_word = signs[(first + base) >> 5];
        const uint bit0 = uint((first + base) & 31);
        float u[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float val = float(bf_norm[c]);
            u[c] = as_type<float>(as_type<uint>(val) ^ (((s_word >> (bit0 + uint(c))) & 1u) << 31));
        }
        if (ltid == 0) {
            xsum[size_t(m) * size_t(K / XG) + size_t(blk)] = 256.0f * u[0];
        }
        {
            float a = u[0], b = u[1]; u[0] = a + b; u[1] = a - b;
            a = u[2]; b = u[3]; u[2] = a + b; u[3] = a - b;
            a = u[0]; b = u[2]; u[0] = a + b; u[2] = a - b;
            a = u[1]; b = u[3]; u[1] = a + b; u[3] = a - b;
        }
        #pragma unroll
        for (uint dl = 1u; dl < 32u; dl <<= 1) {
            const bool up = (lane & dl) != 0u;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float peer = simd_shuffle_xor(u[r], dl);
                u[r] = up ? (peer - u[r]) : (u[r] + peer);
            }
        }
        alignas(16) threadgroup float rot_tmp[K];
        threadgroup float* blk_tmp = rot_tmp + first;
        *(threadgroup float4*)(blk_tmp + base) = float4(u[0], u[1], u[2], u[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float4 o0 = *(const threadgroup float4*)(blk_tmp + size_t(lane) * 4u);
        const float4 o1 = *(const threadgroup float4*)(blk_tmp + 128u + size_t(lane) * 4u);
        const float4 y4 = half_id ? (o0 - o1) : (o0 + o1);
        *(device packed_half4*)(xh + size_t(m) * size_t(K) + size_t(first) +
                                size_t(half_id) * 128u + size_t(lane) * 4u) = packed_half4(
            half(y4[0] / 64.0f), half(y4[1] / 64.0f),
            half(y4[2] / 64.0f), half(y4[3] / 64.0f));
)metal";
    return src;
}

// Fuses BF16 RMSNorm (K=1536/ROT=512 or K=1280/ROT=256) with Trellis FWHT rotation for rows >= 1.
// Returns {xh, xsum, normed} when EmitNormed is true, or {xh, xsum} when false.
template <bool EmitNormed = true>
inline std::vector<array> rms_norm_rotate_512(const TrellisLinearEntry& tr, const array& x,
                                              const array& norm_weight, float eps) {
    static const auto kernel_512 = vf::metal_kernel(
        EmitNormed ? "vf_trellis_rms_norm_rot512" : "vf_trellis_rms_norm_rot512_no_normed",
        {"x", "weight", "eps_buf", "signs"},
        EmitNormed ? std::vector<std::string>{"xh", "xsum", "normed"}
                   : std::vector<std::string>{"xh", "xsum"},
        rms_norm_rotate_512_source(EmitNormed),
        "",
        true);
    static const auto kernel_256 = vf::metal_kernel(
        EmitNormed ? "vf_trellis_rms_norm_rot256" : "vf_trellis_rms_norm_rot256_no_normed",
        {"x", "weight", "eps_buf", "signs"},
        EmitNormed ? std::vector<std::string>{"xh", "xsum", "normed"}
                   : std::vector<std::string>{"xh", "xsum"},
        rms_norm_rotate_256_source(EmitNormed),
        "",
        true);

    const bool rot256 = tr.rot_in == 256;
    const int tg_threads = rot256 ? 320 : 384;
    const int rows = x.shape(0);
    const std::array<float, 8> eps_arr{eps, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const array eps_buf(eps_arr.data(), {8}, mx::float32);
    rms_norm_rot512_hits.fetch_add(1, std::memory_order_relaxed);
    std::vector<mx::Shape> out_shapes{{rows, tr.k}, {rows, tr.k / rotation_group(tr.rot_in)}};
    std::vector<mx::Dtype> out_dtypes{mx::float16, mx::float32};
    if constexpr (EmitNormed) {
        out_shapes.push_back({rows, tr.k});
        out_dtypes.push_back(mx::bfloat16);
    }
    const auto& kernel = rot256 ? kernel_256 : kernel_512;
    return kernel(
        {x, norm_weight, eps_buf, tr.signs_concat},
        out_shapes,
        out_dtypes,
        {tg_threads, rows, 1},
        {tg_threads, 1, 1},
        {},
        std::nullopt,
        false,
        mx::Device::gpu);
}

inline std::string rms_norm_rotate_512_quant_g128_source(bool emit_normed) {
    std::string src = R"metal(
        #pragma clang fp reassociate(off) contract(off)
        constexpr int K = 1536;
        constexpr int ROT = 512;
        constexpr int NG = K / 128;
        constexpr int VECTORS = K / 4;
        constexpr int THREADS = 384;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const int m = int(threadgroup_position_in_grid.y);
        const size_t row_vec_base = size_t(m) * VECTORS;
        const auto input = (const device packed_bfloat4*)x + row_vec_base;

        const float4 values = float4(input[tid]);
        float sum = 0.0f;
        for (uint i = 0; i < 4; ++i) sum += values[i] * values[i];
        sum = simd_sum(sum);

        threadgroup float partials[32];
        threadgroup float shared_inv_rms;
        if (lane == 0) partials[group] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0) {
            const float row_sum = simd_sum(lane < THREADS / 32 ? partials[lane] : 0.0f);
            if (lane == 0) {
                shared_inv_rms = metal::precise::rsqrt(row_sum * (1.0f / float(K)) + eps_buf[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = shared_inv_rms;
        const float4 scales = float4(weight[tid * 4], weight[tid * 4 + 1],
                                     weight[tid * 4 + 2], weight[tid * 4 + 3]);
        const bfloat4 bf_norm = bfloat4(scales * (values * inv_rms));
)metal";
    if (emit_normed) {
        src += R"metal(
        auto nout = (device bfloat4*)normed + row_vec_base;
        nout[tid] = bf_norm;
)metal";
    }
    src += R"metal(
        const int blk = int(tid) / 128;
        const int ltid = int(tid) % 128;
        const uint local_sg = uint(ltid >> 5);
        const int first = blk * ROT;
        const int base = ltid * 4;
        const uint s_word = signs[(first + base) >> 5];
        const uint bit0 = uint((first + base) & 31);
        float u[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float val = float(bf_norm[c]);
            u[c] = as_type<float>(as_type<uint>(val) ^ (((s_word >> (bit0 + uint(c))) & 1u) << 31));
        }
        trellis_dense_fwht128_reg(u, lane);
        alignas(16) threadgroup float rot_tmp[K];
        threadgroup float* blk_tmp = rot_tmp + first;
        *(threadgroup float4*)(blk_tmp + base) = float4(u[0], u[1], u[2], u[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float4 o0 = *(const threadgroup float4*)(blk_tmp + 0u * 128u + lane * 4u);
        const float4 o1 = *(const threadgroup float4*)(blk_tmp + 1u * 128u + lane * 4u);
        const float4 o2 = *(const threadgroup float4*)(blk_tmp + 2u * 128u + lane * 4u);
        const float4 o3 = *(const threadgroup float4*)(blk_tmp + 3u * 128u + lane * 4u);
        const float4 t0 = (local_sg & 1u) ? (o0 - o1) : (o0 + o1);
        const float4 t1 = (local_sg & 1u) ? (o2 - o3) : (o2 + o3);
        const float4 y4 = (local_sg & 2u) ? (t0 - t1) : (t0 + t1);
        trellis_dense_quant_g128_simd(
            y4, lane,
            xq + size_t(m) * size_t(K) + size_t(first) + size_t(local_sg) * 128u,
            ascale + size_t(m) * size_t(NG) + size_t(blk) * 4u + size_t(local_sg),
            gsum + size_t(m) * size_t(NG) + size_t(blk) * 4u + size_t(local_sg));
)metal";
    return src;
}

inline std::string rms_norm_rotate_256_quant_g128_source(bool emit_normed) {
    std::string src = R"metal(
        #pragma clang fp reassociate(off) contract(off)
        constexpr int K = 1280;
        constexpr int ROT = 256;
        constexpr int NG = K / 128;
        constexpr int VECTORS = K / 4;
        constexpr int THREADS = 320;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const int m = int(threadgroup_position_in_grid.y);
        const size_t row_vec_base = size_t(m) * VECTORS;
        const auto input = (const device packed_bfloat4*)x + row_vec_base;

        const float4 values = float4(input[tid]);
        float sum = 0.0f;
        for (uint i = 0; i < 4; ++i) sum += values[i] * values[i];
        sum = simd_sum(sum);

        threadgroup float partials[32];
        threadgroup float shared_inv_rms;
        if (lane == 0) partials[group] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0) {
            const float row_sum = simd_sum(lane < THREADS / 32 ? partials[lane] : 0.0f);
            if (lane == 0) {
                shared_inv_rms = metal::precise::rsqrt(row_sum * (1.0f / float(K)) + eps_buf[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = shared_inv_rms;
        const float4 scales = float4(weight[tid * 4], weight[tid * 4 + 1],
                                     weight[tid * 4 + 2], weight[tid * 4 + 3]);
        const bfloat4 bf_norm = bfloat4((values * inv_rms) * scales);
)metal";
    if (emit_normed) {
        src += R"metal(
        auto nout = (device bfloat4*)normed + row_vec_base;
        nout[tid] = bf_norm;
)metal";
    }
    src += R"metal(
        const int blk = int(tid) / 64;
        const int ltid = int(tid) % 64;
        const uint half_id = uint(ltid >> 5);
        const int first = blk * ROT;
        const int base = ltid * 4;
        const uint s_word = signs[(first + base) >> 5];
        const uint bit0 = uint((first + base) & 31);
        float u[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float val = float(bf_norm[c]);
            u[c] = as_type<float>(as_type<uint>(val) ^ (((s_word >> (bit0 + uint(c))) & 1u) << 31));
        }
        trellis_dense_fwht128_reg(u, lane);
        alignas(16) threadgroup float rot_tmp[K];
        threadgroup float* blk_tmp = rot_tmp + first;
        *(threadgroup float4*)(blk_tmp + base) = float4(u[0], u[1], u[2], u[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float4 o0 = *(const threadgroup float4*)(blk_tmp + size_t(lane) * 4u);
        const float4 o1 = *(const threadgroup float4*)(blk_tmp + 128u + size_t(lane) * 4u);
        const float4 y4 = half_id ? (o0 - o1) : (o0 + o1);
        trellis_dense_quant_g128_simd(
            y4, lane,
            xq + size_t(m) * size_t(K) + size_t(first) + size_t(half_id) * 128u,
            ascale + size_t(m) * size_t(NG) + size_t(blk) * 2u + size_t(half_id),
            gsum + size_t(m) * size_t(NG) + size_t(blk) * 2u + size_t(half_id));
)metal";
    return src;
}

// Fuses BF16 RMSNorm (K=1536/ROT=512 or K=1280/ROT=256) with Trellis FWHT rotation and G128 INT8 quantization.
// Returns {xq, ascale, gsum, normed} when EmitNormed is true, or {xq, ascale, gsum} when false.
template <bool EmitNormed = true>
inline std::vector<array> rms_norm_rotate_512_quant_g128(const TrellisLinearEntry& tr, const array& x,
                                                         const array& norm_weight, float eps) {
    static const auto kernel_512 = vf::metal_kernel(
        EmitNormed ? "vf_trellis_rms_norm_rot512_quant_g128"
                   : "vf_trellis_rms_norm_rot512_quant_g128_no_normed",
        {"x", "weight", "eps_buf", "signs"},
        EmitNormed ? std::vector<std::string>{"xq", "ascale", "gsum", "normed"}
                   : std::vector<std::string>{"xq", "ascale", "gsum"},
        rms_norm_rotate_512_quant_g128_source(EmitNormed),
        dense_rotate_quant_g128_header,
        true);
    static const auto kernel_256 = vf::metal_kernel(
        EmitNormed ? "vf_trellis_rms_norm_rot256_quant_g128"
                   : "vf_trellis_rms_norm_rot256_quant_g128_no_normed",
        {"x", "weight", "eps_buf", "signs"},
        EmitNormed ? std::vector<std::string>{"xq", "ascale", "gsum", "normed"}
                   : std::vector<std::string>{"xq", "ascale", "gsum"},
        rms_norm_rotate_256_quant_g128_source(EmitNormed),
        dense_rotate_quant_g128_header,
        true);

    const bool rot256 = tr.rot_in == 256;
    const int tg_threads = rot256 ? 320 : 384;
    const int rows = x.shape(0);
    const std::array<float, 8> eps_arr{eps, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const array eps_buf(eps_arr.data(), {8}, mx::float32);
    rms_norm_rot512_hits.fetch_add(1, std::memory_order_relaxed);
    std::vector<mx::Shape> out_shapes{{rows, tr.k}, {rows, tr.k / 128}, {rows, tr.k / 128}};
    std::vector<mx::Dtype> out_dtypes{mx::int8, mx::float32, mx::float32};
    if constexpr (EmitNormed) {
        out_shapes.push_back({rows, tr.k});
        out_dtypes.push_back(mx::bfloat16);
    }
    const auto& kernel = rot256 ? kernel_256 : kernel_512;
    return kernel(
        {x, norm_weight, eps_buf, tr.signs_concat},
        out_shapes,
        out_dtypes,
        {tg_threads, rows, 1},
        {tg_threads, 1, 1},
        {},
        std::nullopt,
        false,
        mx::Device::gpu);
}

inline array project_linear(const TrellisLinearEntry& tr, const array& x) {
    if (tr.k <= 0 || tr.n <= 0 || x.ndim() == 0 || x.shape(-1) != tr.k || tr.words.ndim() != 2) {
        throw std::invalid_argument("invalid dense trellis projection shape");
    }
    const size_t rows_sz = x.size() / static_cast<size_t>(tr.k);
    if (rows_sz > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("dense trellis projection row count overflow");
    }
    auto shape = x.shape();
    shape.back() = tr.n;
    const int rows = static_cast<int>(rows_sz);
    if (rows == 0) return mx::zeros(shape, x.dtype());
    const auto flat = mx::reshape(mx::astype(x, mx::bfloat16, mx::Device::gpu), {rows, tr.k}, mx::Device::gpu);
    const bool tile_aligned = prefill_tile_aligned(tr);
    auto out = [&] {
        if (mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available()) {
            if (rows <= nax_tile_rows && nax_rows_supported(tr)) {
                return nax_rows(tr, flat);
            }
            if (rows > nax_tile_rows && prefill_int8_should_run(tr)) {
                return dense_prefill_int8_nax(tr, rotate_quant_g128(tr, flat), rows);
            }
            if (const int splits = nax_mid_rows_nsplit(tr, rows); splits > 1) {
                ++nax_rows_calls;
                return nax_rows_tile_nsplit(tr, flat, splits, rotate(tr, flat))[0];
            }
            if (tile_aligned && (rows > nax_tile_rows || dense_prefill_nax_fallback(tr, rows))) {
                return dense_prefill_nax(tr, rotate(tr, flat), rows);
            }
        }
        constexpr int chunk = decode_tile_rows;
        if (rows <= chunk) return dense_decode(tr, flat);
        if (tile_aligned && mx::default_device() == mx::Device::gpu) {
            return dense_prefill_exact(tr, flat);
        }
        std::vector<array> chunks;
        chunks.reserve((rows + chunk - 1) / chunk);
        for (int start = 0; start < rows; start += chunk) {
            chunks.push_back(dense_decode(tr, mx::slice(flat, {start, 0},
                                                       {std::min(start + chunk, rows), tr.k}, mx::Device::gpu)));
        }
        return mx::concatenate(chunks, 0, mx::Device::gpu);
    }();
    return mx::reshape(mx::astype(out, x.dtype(), mx::Device::gpu), std::move(shape), mx::Device::gpu);
}

class NaxRowsGroupPrimitive : public mx::Primitive {
public:
    NaxRowsGroupPrimitive(mx::Stream stream, int parts, std::array<int, 4> ns, int k, TrellisCode code,
                          int nsplit, int rot_in, int m_cap, bool fused, int rows, int scratch_size)
        : Primitive(stream), parts_(parts), ns_(ns), k_(k), code_(code), nsplit_(nsplit),
          rot_in_(rot_in), m_cap_(m_cap), fused_(fused), rows_(rows), scratch_size_(scratch_size) {}

    void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
        throw std::runtime_error("trellis nax_rows group requires Metal");
    }

    void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
        auto& d = mx::metal::device(stream().device);
        auto& encoder = mx::metal::get_command_encoder(stream());
        auto* lib = library(d, parts_, ns_, k_, code_, nsplit_, rot_in_, m_cap_, fused_);

        int n_total = 0;
        for (int p = 0; p < parts_; ++p) {
            n_total += ns_[static_cast<size_t>(p)];
            outputs[static_cast<size_t>(p)].set_data(
                mx::allocator::malloc(outputs[static_cast<size_t>(p)].nbytes()));
        }
        const int blocks = n_total / 128;

        array scratch({scratch_size_}, mx::float32, nullptr, {});
        array counters({blocks}, mx::uint32, nullptr, {});
        if (nsplit_ > 1) {
            scratch.set_data(mx::allocator::malloc(scratch.nbytes()));
            counters.set_data(mx::allocator::malloc(counters.nbytes()));
            encoder.add_temporary(scratch);
            encoder.add_temporary(counters);
            std::memset(counters.data<void>(), 0, counters.nbytes());
        }

        auto* pso = d.get_kernel("trellis_nax_rows_group", lib);
        if (pso->maxTotalThreadsPerThreadgroup() < static_cast<size_t>(nax_threads)) {
            throw std::runtime_error("trellis_nax_rows_group: pipeline maxTotalThreadsPerThreadgroup is below 256");
        }
        encoder.set_compute_pipeline_state(pso);
        int idx = 0;
        for (const auto& in : inputs) {
            encoder.set_input_array(in, idx++);
        }
        encoder.set_bytes(rows_, idx++);
        for (int p = 0; p < parts_; ++p) {
            encoder.set_output_array(outputs[static_cast<size_t>(p)], idx++);
        }
        if (nsplit_ > 1) {
            encoder.set_output_array(scratch, idx++);
            encoder.set_output_array(counters, idx++);
        }
        encoder.dispatch_threadgroups(MTL::Size(blocks * nsplit_, 1, 1), MTL::Size(nax_threads, 1, 1));
    }

    DEFINE_NAME(TrellisNaxRowsGroup)

    std::vector<mx::Shape> output_shapes(const std::vector<array>&) override {
        std::vector<mx::Shape> shapes;
        shapes.reserve(static_cast<size_t>(parts_));
        for (int p = 0; p < parts_; ++p) {
            shapes.push_back({rows_, ns_[static_cast<size_t>(p)]});
        }
        return shapes;
    }

    bool is_equivalent(const Primitive& other) const override {
        const auto& rhs = static_cast<const NaxRowsGroupPrimitive&>(other);
        return parts_ == rhs.parts_ && ns_ == rhs.ns_ && k_ == rhs.k_ && code_ == rhs.code_ &&
               nsplit_ == rhs.nsplit_ && rot_in_ == rhs.rot_in_ && m_cap_ == rhs.m_cap_ &&
               fused_ == rhs.fused_ && rows_ == rhs.rows_ && scratch_size_ == rhs.scratch_size_;
    }

private:
    static MTL::Library* library(mx::metal::Device& device, int parts, std::array<int, 4> ns,
                                 int k, TrellisCode code, int splits, int rot_in, int m_cap, bool fused) {
        const int w = static_cast<int>(code);
        std::string name = std::string("vf_trellis_nax_grp_") + (fused ? "f" : "d") + "_p" + std::to_string(parts);
        for (int p = 0; p < parts; ++p) name += "_" + std::to_string(ns[static_cast<size_t>(p)]);
        name += "_k" + std::to_string(k) + "_w" + std::to_string(w) + "_ns" + std::to_string(splits) +
                "_r" + std::to_string(rot_in) + "_m" + std::to_string(m_cap);
        return device.get_library(name, [&] {
            const auto spec = parameters(code);
            const int xg = rotation_group(rot_in);
            const int s_total = k / xg;
            const int g_max = (s_total + splits - 1) / splits;
            const int kr_max = g_max * xg;
            const float norm = rscale_normalizer(rot_in);
            std::string src =
                "#include <metal_stdlib>\n"
                "#include <metal_tensor>\n"
                "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                "using namespace metal;\n"
                "constexpr constant int PARTS = " + std::to_string(parts) + ";\n"
                "constexpr constant int N0 = " + std::to_string(ns[0]) + ";\n"
                "constexpr constant int N1 = " + std::to_string(ns[1]) + ";\n"
                "constexpr constant int N2 = " + std::to_string(ns[2]) + ";\n"
                "constexpr constant int N3 = " + std::to_string(ns[3]) + ";\n"
                "constexpr constant int B0 = N0 / 128;\n"
                "constexpr constant int B1 = N1 / 128;\n"
                "constexpr constant int B2 = N2 / 128;\n"
                "constexpr constant int K = " + std::to_string(k) + ";\n"
                "constexpr constant int W = " + std::to_string(w) + ";\n"
                "constexpr constant int STEP = " + std::to_string(spec.step) + ";\n"
                "constexpr constant int FINE = " + std::to_string(spec.fine) + ";\n"
                "constexpr constant int KR = " + std::to_string(kr_max) + ";\n"
                "constexpr constant int ROT = " + std::to_string(rot_in) + ";\n"
                "constexpr constant int XG = " + std::to_string(xg) + ";\n"
                "constexpr constant int XHS = " + std::to_string(kr_max + 8) + ";\n"
                "constexpr constant int NSPLIT = " + std::to_string(splits) + ";\n"
                "constexpr constant int M_CAP = " + std::to_string(m_cap) + ";\n"
                "constexpr constant int NORM_BITS = " + std::to_string(std::bit_cast<int>(norm)) + ";\n"
                "constexpr constant int CENTRE_BITS = " + std::to_string(std::bit_cast<int>(spec.centre)) + ";\n";
            src += signs_header;
            src += codes_header;
            src += nax_rows_header;
            if (fused) src += nax_rotate_header;
            src += "kernel void trellis_nax_rows_group(\n";
            int buf = 0;
            if (fused) {
                src += "    const device bfloat* x [[buffer(" + std::to_string(buf++) + ")]],\n";
            } else {
                src += "    const device half* xd [[buffer(" + std::to_string(buf++) + ")]],\n";
                src += "    const device float* xsd [[buffer(" + std::to_string(buf++) + ")]],\n";
            }
            for (int p = 0; p < parts; ++p) {
                const std::string ps = std::to_string(p);
                src += "    const device uint* w" + ps + " [[buffer(" + std::to_string(buf++) + ")]],\n";
                src += "    const device uint* signs" + ps + " [[buffer(" + std::to_string(buf++) + ")]],\n";
                src += "    const device float* rs" + ps + " [[buffer(" + std::to_string(buf++) + ")]],\n";
            }
            src += "    constant int& rows [[buffer(" + std::to_string(buf++) + ")]],\n";
            for (int p = 0; p < parts; ++p) {
                src += "    device bfloat* y" + std::to_string(p) + " [[buffer(" + std::to_string(buf++) + ")]],\n";
            }
            if (splits > 1) {
                src += "    device coherent(device) float* scratch [[buffer(" + std::to_string(buf++) + ")]],\n";
                src += "    device atomic_uint* counters [[buffer(" + std::to_string(buf++) + ")]],\n";
            }
            src += R"metal(
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp reassociate(off) contract(off)
    constexpr int W4 = W / 4;
    constexpr int XG_STEPS = XG / 128;
    constexpr int S_TOTAL = K / XG;
    constexpr int BASE_B = S_TOTAL / NSPLIT;
    constexpr int REM_B = S_TOTAL % NSPLIT;
    constexpr int G_MAX = BASE_B + (REM_B > 0 ? 1 : 0);
    constexpr int MS = (M_CAP + 7) / 8;
    constexpr float norm = as_type<float>(uint(NORM_BITS));
    constexpr float centre = as_type<float>(uint(CENTRE_BITS));
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup uint4 stage[8 * 128];
    threadgroup float xsum_t[M_CAP * G_MAX];
    const int tg = int(threadgroup_position_in_grid.x);
    const int blk = NSPLIT > 1 ? (tg / NSPLIT) : tg;
    const int split = NSPLIT > 1 ? (tg % NSPLIT) : 0;
    const int b_begin = NSPLIT > 1 ? (split * BASE_B + min(split, REM_B)) : 0;
    const int b_end = NSPLIT > 1 ? (b_begin + BASE_B + (split < REM_B ? 1 : 0)) : S_TOTAL;
    const int g_count = b_end - b_begin;
    const int steps = g_count * XG_STEPS;
    const int k0 = b_begin * XG;

    const device uint* w_p = w0;
    const device uint* signs_p = signs0;
    const device float* rs_p = rs0;
    device bfloat* y_p = y0;
    int n_part = N0;
    int lblk = blk;
)metal";
            if (parts >= 2) {
                src += "    if (blk >= B0 && blk < B0 + B1) { w_p = w1; signs_p = signs1; rs_p = rs1; y_p = y1; n_part = N1; lblk = blk - B0; }\n";
            }
            if (parts >= 3) {
                src += "    else if (blk >= B0 + B1 && blk < B0 + B1 + B2) { w_p = w2; signs_p = signs2; rs_p = rs2; y_p = y2; n_part = N2; lblk = blk - B0 - B1; }\n";
            }
            if (parts >= 4) {
                src += "    else if (blk >= B0 + B1 + B2) { w_p = w3; signs_p = signs3; rs_p = rs3; y_p = y3; n_part = N3; lblk = blk - B0 - B1 - B2; }\n";
            }
            src += R"metal(
    threadgroup uchar* b_sg = (threadgroup uchar*)(stage + sg * 128);
    const int dg = int(lane) >> 3, dt = int(lane) & 7;
    const device uint4* wrow = (const device uint4*)w_p + size_t(lblk * 8 + int(sg)) * (K / 16) * W4;
    auto words = trellis_load_nax_row_group<K, W, STEP, FINE>(wrow, k0 / 16 + dt, dg, lane);
)metal";
            if (fused) {
                src += R"metal(
    alignas(16) threadgroup half xh[M_CAP * XHS];
    trellis_rotate_rows<K, KR, ROT, XG, XHS>(x, signs0, k0, rows, g_count, (threadgroup float*)stage, xh, xsum_t, tid, lane, sg);
)metal";
            } else {
                src += R"metal(
    for (int idx = int(tid); idx < rows * g_count; idx += 256) {
        const int m = idx / g_count;
        const int g = idx % g_count;
        xsum_t[idx] = xsd[size_t(m) * S_TOTAL + b_begin + g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
)metal";
            }
            src += R"metal(
    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using InputB = metal::tensor<threadgroup uchar, Extents, metal::tensor_inline>;
    InputB tb(b_sg, Extents(128, 16), Strides{1, 128});
)metal";
            if (fused) {
                src += R"metal(
    using InputA = metal::tensor<threadgroup half, Extents, metal::tensor_inline>;
    InputA ta(xh, Extents(KR, rows), Strides{1, XHS});
    using SliceA = decltype(ta.template slice<128, metal::dynamic_extent>(0, 0));
)metal";
            } else {
                src += R"metal(
    using InputA = metal::tensor<device half, Extents, metal::tensor_inline>;
    InputA ta((device half*)xd, Extents(K, rows), Strides{1, K});
    using SliceA = decltype(ta.template slice<128, metal::dynamic_extent>(0, 0));
)metal";
            }
            src += R"metal(
    constexpr int TILE_M = M_CAP > 16 ? 32 : 16;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, 16, 128, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ct_c = op.template get_destination_cooperative_tensor<SliceA, InputB, float>();
)metal";
            if (splits == 1) {
                src += R"metal(
    auto total_c = op.template get_destination_cooperative_tensor<SliceA, InputB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < total_c.get_capacity(); ++i) total_c[i] = 0.0f;
)metal";
            }
            src += R"metal(
    for (int g = 0; g < g_count; ++g) {
        #pragma unroll
        for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
        for (int s = 0; s < XG_STEPS; ++s) {
            const int step_idx = g * XG_STEPS + s;
            const int kb = step_idx * 128;
            #pragma unroll
            for (int rl = 0; rl < 4; ++rl) {
                threadgroup uchar4* dst = (threadgroup uchar4*)(b_sg + (dg * 4 + rl) * 128 + dt * 16);
                #pragma unroll
                for (int kq = 0; kq < 4; ++kq) {
                    dst[kq] = decode_quad<STEP, FINE>(words, rl * 4 + kq);
                }
            }
            if (step_idx + 1 < steps) {
                words = trellis_load_nax_row_group<K, W, STEP, FINE>(
                    wrow, (k0 + kb) / 16 + 8 + dt, dg, lane);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            {
)metal";
            if (fused) {
                src += "                auto a = ta.template slice<128, metal::dynamic_extent>(kb, 0);\n";
            } else {
                src += "                auto a = ta.template slice<128, metal::dynamic_extent>(k0 + kb, 0);\n";
            }
            src += R"metal(
                op.run(a, tb, ct_c);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
)metal";
            if (splits == 1) {
                src += R"metal(
        #pragma unroll
        for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
            const auto idx = ct_c.get_multidimensional_index(i);
            const int m = int(idx[1]);
            if (m < rows) {
                const float partial_g = (ct_c[i] * 64.0f) - (centre * xsum_t[m * g_count + g]);
                total_c[i] = total_c[i] + partial_g;
            }
        }
    }
    const int rb = 4 * int(lane);
    const int row0 = lblk * 128 + rb;
    const auto osign = signs_p + K / 32;
    float z[MS][4];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* zs = (threadgroup float*)stage;
    #pragma unroll
    for (uint16_t i = 0; i < total_c.get_capacity(); ++i) {
        const auto idx = total_c.get_multidimensional_index(i);
        const int m = int(idx[1]);
        if (m < rows) {
            zs[m * 128 + 16 * int(sg) + int(idx[0])] = total_c[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(sg) >= rows) return;
    #pragma unroll
    for (int r = 0; r < MS; ++r) {
        const int m = int(sg) + 8 * r;
        if (m >= rows) break;
        const float4 v = *(const threadgroup float4*)(zs + m * 128 + rb);
        z[r][0] = v.x; z[r][1] = v.y; z[r][2] = v.z; z[r][3] = v.w;
    }
)metal";
            } else {
                src += R"metal(
        device coherent(device) float* slc_f =
            scratch + size_t(blk) * size_t(S_TOTAL) * size_t(rows) * 128u;
        const size_t seg_id = size_t(b_begin + g);
        #pragma unroll
        for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
            const auto idx = ct_c.get_multidimensional_index(i);
            const int m = int(idx[1]);
            if (m < rows) {
                const float partial_g = (ct_c[i] * 64.0f) - (centre * xsum_t[m * g_count + g]);
                slc_f[(seg_id * size_t(rows) + size_t(m)) * 128u + size_t(16 * int(sg) + int(idx[0]))] = partial_g;
            }
        }
    }
    const int rb = 4 * int(lane);
    const int row0 = lblk * 128 + rb;
    const auto osign = signs_p + K / 32;
    float z[MS][4];
    threadgroup uint tg_done;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
        tg_done = atomic_fetch_add_explicit(counters + blk, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_done != uint(NSPLIT - 1)) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (int(sg) >= rows) return;
    const device coherent(device) float4* slc4 =
        (const device coherent(device) float4*)scratch + size_t(blk) * size_t(S_TOTAL) * size_t(rows) * 32u + lane;
    #pragma unroll
    for (int r = 0; r < MS; ++r) {
        const int m = int(sg) + 8 * r;
        if (m >= rows) break;
        float4 acc = float4(0.0f);
        for (int s2 = 0; s2 < S_TOTAL; ++s2) {
            acc = acc + slc4[(size_t(s2) * size_t(rows) + size_t(m)) * 32u];
        }
        z[r][0] = acc.x; z[r][1] = acc.y; z[r][2] = acc.z; z[r][3] = acc.w;
    }
)metal";
            }
            src += R"metal(
    #pragma unroll
    for (int r = 0; r < MS; ++r) {
        const int m = int(sg) + 8 * r;
        if (m >= rows) break;
        float zz[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) zz[q] = z[r][q] * (float(rs_p[row0 + q]) * norm);
        fwht128_simd(zz, lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) zz[q] = with_sign(zz[q], osign, row0 + q);
        device uint* o = (device uint*)(y_p + size_t(m) * n_part + row0);
        o[0] = f2bf(zz[0]) | (f2bf(zz[1]) << 16);
        o[1] = f2bf(zz[2]) | (f2bf(zz[3]) << 16);
    }
}
)metal";
            return src;
        });
    }

    int parts_;
    std::array<int, 4> ns_;
    int k_;
    TrellisCode code_;
    int nsplit_;
    int rot_in_;
    int m_cap_;
    bool fused_;
    int rows_;
    int scratch_size_;
};

inline std::optional<std::vector<array>> nax_rows_group(
    std::span<const TrellisLinearEntry* const> entries, const array& flat,
    const std::vector<array>* rotated) {
    const int parts = static_cast<int>(entries.size());
    if (parts < 2 || parts > 4 || !mx::metal::is_nax_available()) return std::nullopt;
    const int rows = flat.shape(0);
    if (rows <= 0 || rows > nax_group_max_rows) return std::nullopt;
    const auto& first = *entries[0];
    const int xg = rotation_group(first.rot_in);
    if (xg <= 0 || first.k % xg != 0) return std::nullopt;
    std::array<int, 4> ns{0, 0, 0, 0};
    int n_total = 0;
    bool any_grouped_words = false;
    for (int p = 0; p < parts; ++p) {
        const auto& e = *entries[static_cast<size_t>(p)];
        if (e.n <= 0 || e.code != first.code || e.k != first.k || e.rot_in != first.rot_in ||
            !nax_rows_supported(e) || (p > 0 && !same_input_signs(first, e))) {
            return std::nullopt;
        }
        if (n_total > std::numeric_limits<int>::max() - e.n) {
            return std::nullopt;
        }
        if (e.grouped_words) any_grouped_words = true;
        ns[static_cast<size_t>(p)] = e.n;
        n_total += e.n;
    }
    if (!any_grouped_words) {
        if (const int kr = nax_t6_group_split_k(first, n_total, rows)) {
            if (rows > nax_tile_rows && rotated == nullptr) return std::nullopt;
            ++nax_sibling_group_calls;
            return nax_t6_rows_group(entries, flat, kr, rotated);
        }
    }
    const int s_total = first.k / xg;
    const int legacy = nax_nsplit_legacy(first);
    const int cores = std::max(1, vf::device_gpu_cores());
    const int splits = rows <= nax_tile_rows
        ? (nax_adaptive_nsplit_enabled()
               ? std::max(legacy, nax_nsplit_for(n_total, first.k, xg, first.rot_in))
               : legacy)
        : nax_mid_rows_unfused_nsplit_for(n_total, first.k, xg, first.rot_in, cores);
    const int g_max = (s_total + splits - 1) / splits;
    const int m_cap = nax_group_row_bucket(rows);
    const bool fused = (rows <= nax_tile_rows) && (rotated == nullptr) &&
                       nax_can_fuse_rotation_nsplit(first, rows, splits);
    if (!fused && rotated == nullptr) return std::nullopt;
    constexpr size_t stage_bytes = 8u * 128u * 16u;
    if (!fused && stage_bytes + size_t(m_cap) * 4u * size_t(g_max) > size_t(nax_tg_bytes)) {
        return std::nullopt;
    }
    const auto scratch_checked = nax_scratch_size_checked(n_total, rows, splits, s_total);
    if (!scratch_checked) return std::nullopt;

    std::vector<array> inputs;
    inputs.reserve(static_cast<size_t>((fused ? 1 : 2) + 3 * parts));
    if (fused) {
        inputs.push_back(mx::contiguous(flat, false, mx::Device::gpu));
    } else {
        inputs.push_back((*rotated)[0]);
        inputs.push_back((*rotated)[1]);
    }
    std::vector<mx::Shape> out_shapes;
    std::vector<mx::Dtype> out_dtypes;
    out_shapes.reserve(static_cast<size_t>(parts));
    out_dtypes.reserve(static_cast<size_t>(parts));
    for (int p = 0; p < parts; ++p) {
        const auto& e = *entries[static_cast<size_t>(p)];
        inputs.push_back(e.words);
        inputs.push_back(e.signs_concat);
        inputs.push_back(e.rscale);
        out_shapes.push_back({rows, e.n});
        out_dtypes.push_back(mx::bfloat16);
    }
    ++nax_sibling_group_calls;
    return array::make_arrays(
        out_shapes, out_dtypes,
        std::make_shared<NaxRowsGroupPrimitive>(
            mx::to_stream(mx::Device::gpu),
            parts, ns, first.k, first.code, splits, first.rot_in,
            m_cap, fused, rows, *scratch_checked),
        inputs);
}

// Projects sibling Trellis linears that share input x. Siblings sharing (K, rot_in, isign)
// reuse one input rotation when device-rotated, and same-code subgroups of 2..4 stack into
// one NAX launch (with fused rotation when it fits TG SRAM).
inline std::vector<array> project_siblings(
    std::span<const TrellisLinearEntry* const> entries, const array& x) {
    const size_t count = entries.size();
    std::vector<array> results;
    if (count == 0) return results;
    if (entries[0] == nullptr || entries[0]->k <= 0 || entries[0]->n <= 0 || entries[0]->words.ndim() != 2) {
        throw std::invalid_argument("invalid dense trellis sibling entry");
    }
    const int k = entries[0]->k;
    if (x.ndim() == 0 || x.shape(-1) != k) {
        throw std::invalid_argument("invalid dense trellis sibling projection shape");
    }
    for (const auto* e : entries) {
        if (e == nullptr || e->k != k || e->n <= 0 || e->words.ndim() != 2) {
            throw std::invalid_argument("invalid dense trellis sibling entry");
        }
    }
    const size_t rows_sz = x.size() / static_cast<size_t>(k);
    if (rows_sz > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("dense trellis sibling projection row count overflow");
    }
    const int rows = static_cast<int>(rows_sz);
    auto base_shape = x.shape();
    if (rows == 0) {
        results.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            auto s = base_shape;
            s.back() = entries[i]->n;
            results.push_back(mx::zeros(std::move(s), x.dtype()));
        }
        return results;
    }
    if (count == 1 || !nax_sibling_stacking_enabled() ||
        mx::default_device() != mx::Device::gpu || !mx::metal::is_nax_available()) {
        results.reserve(count);
        for (const auto* e : entries) results.push_back(project_linear(*e, x));
        return results;
    }

    std::vector<std::optional<array>> slots(count);
    const auto flat = mx::reshape(mx::astype(x, mx::bfloat16, mx::Device::gpu), {rows, k}, mx::Device::gpu);
    std::vector<bool> done(count, false);
    for (size_t i = 0; i < count; ++i) {
        if (done[i]) continue;
        std::vector<size_t> sign_group;
        sign_group.push_back(i);
        done[i] = true;
        for (size_t j = i + 1; j < count; ++j) {
            if (!done[j] && same_input_signs(*entries[i], *entries[j])) {
                sign_group.push_back(j);
                done[j] = true;
            }
        }
        if (sign_group.size() == 1) {
            slots[i] = project_linear(*entries[i], x);
            continue;
        }
        const bool all_nax_rows = rows <= nax_group_max_rows && std::all_of(
            sign_group.begin(), sign_group.end(),
            [&](size_t idx) { return nax_rows_supported(*entries[idx]); });
        const bool all_prefill = !all_nax_rows && rows > nax_tile_rows && std::all_of(
            sign_group.begin(), sign_group.end(),
            [&](size_t idx) { return prefill_tile_aligned(*entries[idx]); });
        if (!all_nax_rows && !all_prefill) {
            for (size_t idx : sign_group) {
                slots[idx] = project_linear(*entries[idx], x);
            }
            continue;
        }
        if (all_prefill) {
            const bool all_int8 = prefill_int8_active && prefill_int8_enabled() && std::all_of(
                sign_group.begin(), sign_group.end(),
                [&](size_t idx) { return prefill_int8_supported(*entries[idx]); });
            if (all_int8) {
                const auto quantized = rotate_quant_g128(*entries[i], flat);
                ++nax_shared_rotate_calls;
                for (size_t idx : sign_group) {
                    auto out = dense_prefill_int8_nax(*entries[idx], quantized, rows);
                    auto s = base_shape;
                    s.back() = entries[idx]->n;
                    slots[idx] = mx::reshape(mx::astype(out, x.dtype(), mx::Device::gpu), std::move(s), mx::Device::gpu);
                }
                continue;
            }
            const auto rotated = rotate(*entries[i], flat);
            ++nax_shared_rotate_calls;
            for (size_t idx : sign_group) {
                auto out = dense_prefill_nax(*entries[idx], rotated, rows);
                auto s = base_shape;
                s.back() = entries[idx]->n;
                slots[idx] = mx::reshape(mx::astype(out, x.dtype(), mx::Device::gpu), std::move(s), mx::Device::gpu);
            }
            continue;
        }
        // Lazily rotate once for the sign_group only if any subgroup/singleton cannot fuse rotation.
        std::optional<std::vector<array>> shared_rotated;
        auto get_rotated = [&]() -> const std::vector<array>& {
            if (!shared_rotated) {
                shared_rotated = rotate(*entries[i], flat);
                ++nax_shared_rotate_calls;
            }
            return *shared_rotated;
        };
        // Partition sign_group into same-code subgroups (mixed-code subgroup stacking).
        std::vector<std::vector<size_t>> code_groups;
        std::vector<bool> sub_done(sign_group.size(), false);
        for (size_t a = 0; a < sign_group.size(); ++a) {
            if (sub_done[a]) continue;
            std::vector<size_t> code_sub;
            code_sub.push_back(sign_group[a]);
            sub_done[a] = true;
            const TrellisCode c = entries[sign_group[a]]->code;
            for (size_t b = a + 1; b < sign_group.size(); ++b) {
                if (!sub_done[b] && entries[sign_group[b]]->code == c) {
                    code_sub.push_back(sign_group[b]);
                    sub_done[b] = true;
                }
            }
            code_groups.push_back(std::move(code_sub));
        }
        for (const auto& code_sub : code_groups) {
            size_t pos = 0;
            while (pos < code_sub.size()) {
                const size_t rem = code_sub.size() - pos;
                const size_t chunk_len = rem >= 2 ? std::min<size_t>(rem, 4) : 1;
                if (chunk_len >= 2) {
                    std::vector<const TrellisLinearEntry*> chunk_entries;
                    chunk_entries.reserve(chunk_len);
                    int chunk_n_total = 0;
                    for (size_t t = 0; t < chunk_len; ++t) {
                        const auto* e = entries[code_sub[pos + t]];
                        chunk_entries.push_back(e);
                        chunk_n_total += e->n;
                    }
                    const bool share_t6_rot =
                        code_groups.size() > 1 && chunk_entries[0]->code == TrellisCode::T6 &&
                        nax_t6_group_split_k(*chunk_entries[0], chunk_n_total, rows) > 0;
                    auto grouped = share_t6_rot
                        ? nax_rows_group(chunk_entries, flat, &get_rotated())
                        : nax_rows_group(chunk_entries, flat, nullptr);
                    if (!grouped && !share_t6_rot) {
                        grouped = nax_rows_group(chunk_entries, flat, &get_rotated());
                    }
                    if (grouped) {
                        for (size_t t = 0; t < chunk_len; ++t) {
                            const size_t idx = code_sub[pos + t];
                            auto s = base_shape;
                            s.back() = entries[idx]->n;
                            slots[idx] = mx::reshape(
                                mx::astype((*grouped)[t], x.dtype(), mx::Device::gpu),
                                std::move(s), mx::Device::gpu);
                        }
                        pos += chunk_len;
                        continue;
                    }
                }
                const size_t idx = code_sub[pos++];
                const auto& tr = *entries[idx];
                array out = [&] {
                    if (rows > nax_tile_rows) {
                        return dense_prefill_nax(tr, get_rotated(), rows);
                    }
                    const int splits = nax_nsplit(tr);
                    const auto* rot_ptr = nax_can_fuse_rotation_nsplit(tr, rows, splits) ? nullptr : &get_rotated();
                    return nax_rows(tr, flat, rot_ptr);
                }();
                auto s = base_shape;
                s.back() = tr.n;
                slots[idx] = mx::reshape(mx::astype(out, x.dtype(), mx::Device::gpu), std::move(s), mx::Device::gpu);
            }
        }
    }
    results.reserve(count);
    for (auto& slot : slots) {
        results.push_back(std::move(*slot));
    }
    return results;
}

struct RmsNormProject512Result {
    std::optional<array> normed;
    array primary;
    std::optional<array> sibling;
};

// Fuses BF16 RMSNorm with Trellis FWHT rotation (K=1536/ROT=512 or K=1280/ROT=256) across
// primary (wq_b) and optional sibling (indexer.wq_b). Narrow rows use grouped NAX for same-code
// siblings or reuse the rotation when projections need a separate rotation pass.
// Skip writing the normalized tensor when no downstream reader needs it.
inline std::optional<RmsNormProject512Result> try_rms_norm_project_512(
    const TrellisLinearEntry* primary, const TrellisLinearEntry* sibling,
    const array& x, const array& norm_weight, float eps,
    bool need_normed_fallback = false) {
    if (primary == nullptr || !mx::metal::is_nax_available() || !prefill_tile_aligned(*primary) ||
        !rms_norm_rotate_512_supported(*primary, x, norm_weight)) {
        return std::nullopt;
    }
    const int rows = x.shape(0);
    const bool sibling_shares_rot = sibling != nullptr &&
                                    same_input_signs(*primary, *sibling) &&
                                    prefill_tile_aligned(*sibling);
    const bool narrow = rows <= nax_tile_rows;
    const bool grouped_siblings = sibling_shares_rot && nax_sibling_stacking_enabled() &&
                                  primary->code == sibling->code &&
                                  !(primary->rot_in == 256 && rows < 4);
    const bool single_unfused_narrow = narrow && rows >= 4 && !grouped_siblings &&
        nax_rows_supported(*primary) && nax_t6_split_k(*primary, rows, false) == 0 &&
        !nax_can_fuse_rotation_nsplit(*primary, rows, nax_nsplit(*primary));
    if (narrow && !grouped_siblings && !single_unfused_narrow) return std::nullopt;
    const bool narrow_shared_sibling = single_unfused_narrow && sibling_shares_rot &&
        nax_rows_supported(*sibling) && nax_t6_split_k(*sibling, rows, false) == 0 &&
        !nax_can_fuse_rotation_nsplit(*sibling, rows, nax_nsplit(*sibling));
    const bool emit_normed = need_normed_fallback ||
                             (sibling != nullptr &&
                              (!sibling_shares_rot || (single_unfused_narrow && !narrow_shared_sibling)));

    auto run_rot512 = [&]() {
        return emit_normed ? rms_norm_rotate_512<true>(*primary, x, norm_weight, eps)
                           : rms_norm_rotate_512<false>(*primary, x, norm_weight, eps);
    };
    auto run_rot512_int8 = [&]() {
        return emit_normed ? rms_norm_rotate_512_quant_g128<true>(*primary, x, norm_weight, eps)
                           : rms_norm_rotate_512_quant_g128<false>(*primary, x, norm_weight, eps);
    };

    if (single_unfused_narrow) {
        auto fused = run_rot512();
        std::optional<array> normed;
        if (emit_normed) normed.emplace(std::move(fused[2]));
        const std::vector<array> rotated{std::move(fused[0]), std::move(fused[1])};
        std::optional<array> proj1;
        if (narrow_shared_sibling) {
            proj1.emplace(nax_rows(*sibling, x, &rotated));
        }
        return RmsNormProject512Result{
            std::move(normed), nax_rows(*primary, x, &rotated), std::move(proj1)};
    }

    if (rows <= nax_group_max_rows && sibling_shares_rot &&
        nax_rows_supported(*primary) && nax_rows_supported(*sibling)) {
        auto fused = run_rot512();
        std::optional<array> normed;
        if (emit_normed) normed.emplace(std::move(fused[2]));
        const std::vector<array> rotated{std::move(fused[0]), std::move(fused[1])};
        if (grouped_siblings) {
            const std::array<const TrellisLinearEntry*, 2> pair{primary, sibling};
            if (auto grouped = nax_rows_group(pair, x, &rotated)) {
                return RmsNormProject512Result{
                    std::move(normed), std::move((*grouped)[0]), std::move((*grouped)[1])};
            }
        }
        if (narrow) return std::nullopt;
        array proj0 = dense_prefill_nax(*primary, rotated, rows);
        array proj1 = dense_prefill_nax(*sibling, rotated, rows);
        return RmsNormProject512Result{std::move(normed), std::move(proj0), std::move(proj1)};
    }

    if (narrow) return std::nullopt;
    const bool use_int8 = sibling_shares_rot
        ? (prefill_int8_should_run(*primary) && prefill_int8_should_run(*sibling))
        : prefill_int8_should_run(*primary);
    if (use_int8) {
        auto fused = run_rot512_int8();
        std::optional<array> normed;
        if (emit_normed) normed.emplace(std::move(fused[3]));
        const std::vector<array> quantized{std::move(fused[0]), std::move(fused[1]), std::move(fused[2])};
        array proj0 = dense_prefill_int8_nax(*primary, quantized, rows);
        std::optional<array> proj1;
        if (sibling_shares_rot) {
            proj1.emplace(dense_prefill_int8_nax(*sibling, quantized, rows));
        }
        return RmsNormProject512Result{std::move(normed), std::move(proj0), std::move(proj1)};
    }
    auto fused = run_rot512();
    std::optional<array> normed;
    if (emit_normed) normed.emplace(std::move(fused[2]));
    const std::vector<array> rotated{std::move(fused[0]), std::move(fused[1])};
    array proj0 = dense_prefill_nax(*primary, rotated, rows);
    std::optional<array> proj1;
    if (sibling_shares_rot) {
        proj1.emplace(dense_prefill_nax(*sibling, rotated, rows));
    }
    return RmsNormProject512Result{std::move(normed), std::move(proj0), std::move(proj1)};
}

} // namespace trellis
} // namespace vf
