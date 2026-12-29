#pragma once

#include "metal_kernel.hpp"
#include "precision.hpp"
#include "vendor/omlx_row_exact_qmv/source.hpp"

#include <mlx/mlx.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace vf::row_exact_qmv {
namespace mx = mlx::core;
using mx::array;

inline thread_local std::array<uint64_t, 33> calls{};
inline thread_local uint64_t paired_four_calls = 0;
inline thread_local uint64_t register_tile_calls = 0;
inline thread_local uint64_t large_vocab_calls = 0;

inline constexpr int kLargeVocabMinN = 32768;

// Set VESPERFORGE_ROW_EXACT_LARGE_VOCAB=0 to fall back to the multi-pass row_exact_qmv kernels.
inline bool large_vocab_enabled() {
    const char* env = std::getenv("VESPERFORGE_ROW_EXACT_LARGE_VOCAB");
    return !env || std::string_view(env) != "0";
}

inline int large_vocab_tile_r(int rows) {
    if (rows % 4 == 0) return 4;
    if (rows % 3 == 0 && rows <= 24) return 3;
    if (rows % 2 == 0 && rows <= 16) return 2;
    return 4;
}

inline bool is_wide_ffn_shape(int n, int k) {
    return (n == 17408 && k == 5120) || (n == 5120 && k == 17408);
}

inline bool use_large_vocab(int rows, int n, int k, int /*group*/, int bits, mx::Dtype dtype) {
    if (!large_vocab_enabled() || (n % 8) != 0 || rows > 32) {
        return false;
    }
    if (n >= kLargeVocabMinN) {
        if (bits == 4 && dtype == mx::bfloat16) {
            return rows >= 9 && rows != 12 && rows != 16;
        }
        if (bits == 6) {
            if (rows < 9) {
                return rows >= 2 && dtype == mx::bfloat16;
            }
            return rows != 13 &&
                   (dtype != mx::bfloat16 || (rows != 12 && rows != 16));
        }
        if (bits == 8) {
            return rows >= 17;
        }
        return false;
    }
    if (is_wide_ffn_shape(n, k) && dtype == mx::bfloat16 && rows >= 17) {
        if (bits == 4 || bits == 6) {
            return true;
        }
        if (bits == 8) {
            return (rows % large_vocab_tile_r(rows)) == 0;
        }
    }
    return false;
}

// `VESPERFORGE_BATCH_ROW_EXACT_QMV` is parsed by Rust into the call's routing.
inline bool enabled() {
    return precision::current().row_exact_qmv();
}

inline bool supported(const array& x, const array& w, const array& scales, const array& biases,
                     int group, int bits) {
    if (x.ndim() != 2 || x.shape(0) < 2 || x.shape(0) > 32 ||
        (x.dtype() != mx::bfloat16 && x.dtype() != mx::float16) ||
        w.ndim() != 2 || w.dtype() != mx::uint32 || w.shape(0) <= 0 || w.shape(0) % 2 != 0 ||
        scales.dtype() != x.dtype() || biases.dtype() != x.dtype() ||
        (group != 32 && group != 64 && group != 128) ||
        (bits != 2 && bits != 3 && bits != 4 && bits != 5 && bits != 6 && bits != 8)) {
        return false;
    }

    const int k = x.shape(1);
    const int pack = bits == 3 || bits == 5 ? 8 : (bits == 6 ? 4 : 32 / bits);
    const int lane_k = pack * (bits == 2 ? 1 : 2);
    const mx::Shape affine{w.shape(0), k / group};
    // Accept stock qmv_fast only. Small qmv_quad and generic qmv stay on MLX.
    return k > 0 && k % (32 * lane_k) == 0 && k % group == 0 &&
           group % lane_k == 0 && w.shape(1) == static_cast<int64_t>(k) * bits / 32 &&
           scales.shape() == affine && biases.shape() == affine;
}

inline bool supports(const array& x, const array& w, const array& scales, const array& biases,
                     int group, int bits) {
    return supported(x, w, scales, biases, group, bits);
}

inline constexpr auto rows_source = R"metal(
    #pragma clang fp contract(off)
    const int lane = int(thread_index_in_simdgroup);
    const int n = int(thread_position_in_grid.y);
    const int first = int(threadgroup_position_in_grid.z) * TILE_R;
    const int active = min(TILE_R, ROWS - first);
    constexpr int weight_stride = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    constexpr int affine_stride = K_SIZE / GS;
    auto ws = (const device uint8_t*)w + size_t(n) * weight_stride
        + lane * PACKS_PER_THREAD * BYTES_PER_PACK;
    auto sc = scales + size_t(n) * affine_stride + lane / SCALE_STEP_PER_THREAD;
    auto bs = biases + size_t(n) * affine_stride + lane / SCALE_STEP_PER_THREAD;
    const auto xp = x + size_t(first) * K_SIZE + lane * VALUES_PER_THREAD;
    float accum[TILE_R] = {};
    for (int k = 0; k < K_SIZE; k += BLOCK_SIZE) {
        float packed[W_TERMS];
        decode_w(ws, packed);
        const float scale = *sc;
        const float bias = *bs;
        #pragma unroll
        for (int r = 0; r < TILE_R; ++r) {
            if (r < active) {
                float values[VALUES_PER_THREAD];
                const float sum = load_vector(xp + size_t(r) * K_SIZE + k, values);
                // Match the stock affine FMA, then add its rounded result to the accumulator.
                accum[r] += fma(scale, wdot(packed, values), sum * bias);
            }
        }
        ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
        sc += BLOCK_SIZE / GS;
        bs += BLOCK_SIZE / GS;
    }
    #pragma unroll
    for (int r = 0; r < TILE_R; ++r) {
        if (r < active) {
            const float value = simd_sum(accum[r]);
            if (lane == 0) {
                y[size_t(first + r) * N_SIZE + n] = T(value);
            }
        }
    }
)metal";

template<int Group, int Bits>
array launch_rows(const array& x, const array& w, const array& scales, const array& biases) {
    static const auto kernel = [] {
        auto code = std::string("#define ROW_EXACT_UNROLL\n") + omlx_row_exact_qmv::header;
        const auto set = [&code](std::string_view key, int value) {
            code.replace(code.find(key), key.size(), std::to_string(value));
        };
        set("__BITS__", Bits);
        set("__GS__", Group);
        set("__FAST__", 1);
        return vf::metal_kernel("vf_row_exact_qmv_rows_b" + std::to_string(Bits) + "_g" +
            std::to_string(Group), {"x", "w", "scales", "biases"}, {"y"}, rows_source, code, true);
    }();
    const int rows = x.shape(0), n = w.shape(0);
    const int tile = std::min(8, rows);
    const int groups = n % 4 == 0 ? 4 : 2;
    return kernel({x, w, scales, biases}, {{rows, n}}, {x.dtype()},
        {32, n, (rows + tile - 1) / tile}, {32, groups, 1},
        {{"T", x.dtype()}, {"K_SIZE", x.shape(1)}, {"N_SIZE", n}, {"TILE_R", tile}, {"ROWS", rows}},
        std::nullopt, false, {})[0];
}

inline constexpr auto tg_wide_footer = R"metal(
template <typename T, int K_SIZE, int N_OUT, int ROWS>
METAL_FUNC void row_exact_tg_tile(
    const device T* x,
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    device T* y,
    int tile,
    uint simd_gid,
    uint simd_lid,
    threadgroup float* tg_x,
    threadgroup float* tg_sum) {
  constexpr int SG = 4;
  constexpr int RPS = 2;
  const int in_vec_size_w = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
  const int in_vec_size_g = K_SIZE / GS;
  const int out_row = tile * (SG * RPS) + int(simd_gid) * RPS;

  const device uint8_t* ws = (const device uint8_t*)w + size_t(out_row) * in_vec_size_w +
      int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
  const device T* sc = scales + size_t(out_row) * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
  const device T* bs = biases + size_t(out_row) * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
  const device T* xp = x + int(simd_lid) * VALUES_PER_THREAD;

  float acc0[ROWS];
  float acc1[ROWS];
  ROW_EXACT_UNROLL
  for (int i = 0; i < ROWS; i++) {
    acc0[i] = 0.0f;
    acc1[i] = 0.0f;
  }

  for (int k = 0; k < K_SIZE; k += BLOCK_SIZE) {
    if (k > 0) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = int(simd_gid); i < ROWS; i += SG) {
      float x_loc[VALUES_PER_THREAD];
      tg_sum[i * SIMD_SIZE + int(simd_lid)] = load_vector<T>(xp + size_t(i) * K_SIZE, x_loc);
      ROW_EXACT_UNROLL
      for (int v = 0; v < VALUES_PER_THREAD; v++) {
        tg_x[(i * VALUES_PER_THREAD + v) * SIMD_SIZE + int(simd_lid)] = x_loc[v];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float wq0[W_TERMS];
    float wq1[W_TERMS];
    decode_w(ws, wq0);
    decode_w(ws + in_vec_size_w, wq1);
    float s0 = sc[0];
    float b0 = bs[0];
    float s1 = sc[in_vec_size_g];
    float b1 = bs[in_vec_size_g];

    ROW_EXACT_UNROLL
    for (int i = 0; i < ROWS; i++) {
      float xi[VALUES_PER_THREAD];
      ROW_EXACT_UNROLL
      for (int v = 0; v < VALUES_PER_THREAD; v++) {
        xi[v] = tg_x[(i * VALUES_PER_THREAD + v) * SIMD_SIZE + int(simd_lid)];
      }
      float sum_i = tg_sum[i * SIMD_SIZE + int(simd_lid)];
      acc0[i] += s0 * wdot(wq0, xi) + sum_i * b0;
      acc1[i] += s1 * wdot(wq1, xi) + sum_i * b1;
    }

    ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    sc += BLOCK_SIZE / GS;
    bs += BLOCK_SIZE / GS;
    xp += BLOCK_SIZE;
  }

  ROW_EXACT_UNROLL
  for (int i = 0; i < ROWS; i++) {
    float v0 = simd_sum(acc0[i]);
    float v1 = simd_sum(acc1[i]);
    if (simd_lid == 0) {
      y[size_t(i) * N_OUT + out_row] = static_cast<T>(v0);
      y[size_t(i) * N_OUT + out_row + 1] = static_cast<T>(v1);
    }
  }
}
)metal";

inline constexpr auto tg_wide_source = R"metal(
    threadgroup float tg_x[ROWS * VALUES_PER_THREAD * SIMD_SIZE];
    threadgroup float tg_sum[ROWS * SIMD_SIZE];
    row_exact_tg_tile<T, K_SIZE, N_SIZE, ROWS>(
        x, w, scales, biases, y,
        int(threadgroup_position_in_grid.z),
        simdgroup_index_in_threadgroup,
        thread_index_in_simdgroup,
        tg_x, tg_sum);
)metal";

template<int Group, int Bits>
array launch_tg_wide(const array& x, const array& w, const array& scales, const array& biases) {
    static const auto kernel = [] {
        auto code = std::string("#define ROW_EXACT_UNROLL\n") + omlx_row_exact_qmv::header + tg_wide_footer;
        const auto set = [&code](std::string_view key, int value) {
            code.replace(code.find(key), key.size(), std::to_string(value));
        };
        set("__BITS__", Bits);
        set("__GS__", Group);
        set("__FAST__", 1);
        return vf::metal_kernel("vf_row_exact_qmv_tg_b" + std::to_string(Bits) + "_g" +
            std::to_string(Group), {"x", "w", "scales", "biases"}, {"y"},
            tg_wide_source, code, true);
    }();
    const int rows = x.shape(0), n = w.shape(0);
    return kernel({x, w, scales, biases}, {{rows, n}}, {x.dtype()},
        {32, 4, n / 8}, {32, 4, 1},
        {{"T", x.dtype()}, {"K_SIZE", x.shape(1)}, {"N_SIZE", n}, {"ROWS", rows}},
        std::nullopt, false, {})[0];
}

inline constexpr auto q4_blocked_header = R"metal(
inline float dot_pack(float4 x, float4 w) {
    return x.x * w.x + x.y * w.y + x.z * w.z + x.w * w.w;
}
)metal";

inline constexpr auto q4_blocked_source = R"metal(
    #pragma clang fp contract(off)
    constexpr int outputs = OUTS;
    constexpr int values = 16;
    constexpr int block = 32 * values;
    constexpr int packs = values / 4;
    constexpr int weight_stride = K_SIZE / 8;
    constexpr int affine_stride = K_SIZE / GS;
    constexpr int input_stride = K_SIZE / 4;
    const int lane = int(thread_index_in_simdgroup);
    const int first_n = int(thread_position_in_grid.y) * outputs;
    const int first_r = int(threadgroup_position_in_grid.z) * TILE_R;
    const auto wp = w + size_t(first_n) * weight_stride + lane * 2;
    const auto xp = (const device packed_bfloat4*)x + size_t(first_r) * input_stride + lane * packs;
    const auto sc = scales + size_t(first_n) * affine_stride + lane / (GS / values);
    const auto bs = biases + size_t(first_n) * affine_stride + lane / (GS / values);
    float output[outputs][TILE_R] = {};
    for (int k = 0; k < K_SIZE; k += block) {
        uint2 packed[outputs];
        #pragma unroll
        for (int n = 0; n < outputs; ++n) {
            packed[n] = uint2(*(const device packed_uint2*)(wp + size_t(n) * weight_stride + k / 8));
        }
        float sum[TILE_R] = {};
        float dot[outputs][TILE_R] = {};
        #pragma unroll
        for (int i = 0; i < packs; ++i) {
            float4 decoded[outputs];
            #pragma unroll
            for (int n = 0; n < outputs; ++n) {
                const uint16_t p = uint16_t(packed[n][i / 2] >> (16 * (i % 2)));
                decoded[n] = float4(p & 0x000f, p & 0x00f0, p & 0x0f00, p & 0xf000);
            }
            #pragma unroll
            for (int r = 0; r < TILE_R; ++r) {
                if (FULL_TILE || first_r + r < ROWS) {
                    float4 in = float4(bfloat4(xp[size_t(r) * input_stride + k / 4 + i]));
                    sum[r] += in.x + in.y + in.z + in.w;
                    in *= float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
                    #pragma unroll
                    for (int n = 0; n < outputs; ++n) {
                        dot[n][r] += dot_pack(in, decoded[n]);
                    }
                }
            }
        }
        #pragma unroll
        for (int n = 0; n < outputs; ++n) {
            const float s = sc[size_t(n) * affine_stride + k / GS];
            const float b = bs[size_t(n) * affine_stride + k / GS];
            #pragma unroll
            for (int r = 0; r < TILE_R; ++r) {
                if (FULL_TILE || first_r + r < ROWS) {
                    output[n][r] += fma(s, dot[n][r], sum[r] * b);
                }
            }
        }
    }
    #pragma unroll
    for (int n = 0; n < outputs; ++n) {
        #pragma unroll
        for (int r = 0; r < TILE_R; ++r) {
            if (FULL_TILE || first_r + r < ROWS) {
                const float value = simd_sum(output[n][r]);
                if (lane == 0) {
                    y[size_t(first_r + r) * N_SIZE + first_n + n] = bfloat16_t(value);
                }
            }
        }
    }
)metal";

template<int Group>
array launch_q4_blocked(const array& x, const array& w, const array& scales, const array& biases,
                        int rows_per_tile) {
    static const auto kernel = vf::metal_kernel("vf_row_exact_qmv_q4_blocked",
        {"x", "w", "scales", "biases"}, {"y"}, q4_blocked_source, q4_blocked_header, true);
    const int rows = x.shape(0), n = w.shape(0);
    const int outs = n >= 2048 && n % 8 == 0 ? 4 : (n >= 1024 ? 2 : 1);
    return kernel({x, w, scales, biases}, {{rows, n}}, {x.dtype()},
        {32, n / outs, (rows + rows_per_tile - 1) / rows_per_tile}, {32, 2, 1},
        {{"K_SIZE", x.shape(1)}, {"N_SIZE", n}, {"TILE_R", rows_per_tile}, {"GS", Group},
         {"OUTS", outs}, {"ROWS", rows}, {"FULL_TILE", rows % rows_per_tile == 0}},
        std::nullopt, false, {})[0];
}

inline constexpr auto q5_blocked_source = R"metal(
    constexpr int outputs = 4;
    constexpr int weight_stride = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    constexpr int affine_stride = K_SIZE / GS;
    constexpr int stock_block = 2 * BLOCK_SIZE;
    const int lane = int(thread_index_in_simdgroup);
    const int first_n = int(thread_position_in_grid.y) * outputs;
    const int first_r = int(threadgroup_position_in_grid.z) * TILE_R;
    const auto ws = (const device uint8_t*)w + size_t(first_n) * weight_stride
        + lane * 2 * BYTES_PER_PACK;
    const auto sc = scales + size_t(first_n) * affine_stride + lane / (GS / (2 * PACK_FACTOR));
    const auto bs = biases + size_t(first_n) * affine_stride + lane / (GS / (2 * PACK_FACTOR));
    const auto xp = x + size_t(first_r) * K_SIZE + lane * 2 * PACK_FACTOR;
    float accum[outputs][TILE_R] = {};
    for (int k = 0; k < K_SIZE; k += stock_block) {
        float sum[TILE_R] = {};
        float dot[outputs][TILE_R] = {};
        // Decode one pack at a time, keeping both packs in the original lane.
        #pragma unroll
        for (int pack = 0; pack < 2; ++pack) {
            float packed[outputs][W_TERMS];
            #pragma unroll
            for (int n = 0; n < outputs; ++n) {
                decode_w(ws + size_t(n) * weight_stride + k * BYTES_PER_PACK / PACK_FACTOR
                    + pack * BYTES_PER_PACK, packed[n]);
            }
            #pragma unroll
            for (int r = 0; r < TILE_R; ++r) {
                if (first_r + r < ROWS) {
                    float v[VALUES_PER_THREAD];
                    sum[r] += load_vector(xp + size_t(r) * K_SIZE + k + pack * PACK_FACTOR, v);
                    #pragma unroll
                    for (int n = 0; n < outputs; ++n) {
                        const auto q = packed[n];
                        auto& d = dot[n][r];
                        d += q[0] * v[0];
                        d += q[1] * v[1];
                        d += q[2] * (v[1] * 256.0f);
                        d += q[3] * v[2];
                        d += q[4] * v[3];
                        d += q[5] * (v[3] * 256.0f);
                        d += q[6] * v[4];
                        d += q[7] * (v[4] * 256.0f);
                        d += q[8] * v[5];
                        d += q[9] * v[6];
                        d += q[10] * (v[6] * 256.0f);
                        d += q[11] * v[7];
                    }
                }
            }
        }
        #pragma unroll
        for (int n = 0; n < outputs; ++n) {
            const float s = sc[size_t(n) * affine_stride + k / GS];
            const float b = bs[size_t(n) * affine_stride + k / GS];
            #pragma unroll
            for (int r = 0; r < TILE_R; ++r) {
                if (first_r + r < ROWS) {
                    accum[n][r] += s * dot[n][r] + sum[r] * b;
                }
            }
        }
    }
    #pragma unroll
    for (int n = 0; n < outputs; ++n) {
        #pragma unroll
        for (int r = 0; r < TILE_R; ++r) {
            if (first_r + r < ROWS) {
                const float value = simd_sum(accum[n][r]);
                if (lane == 0) y[size_t(first_r + r) * N_SIZE + first_n + n] = T(value);
            }
        }
    }
)metal";

inline array launch_q5_blocked(const array& x, const array& w, const array& scales, const array& biases) {
    static const auto kernel = [] {
        auto code = std::string("#define ROW_EXACT_UNROLL\n") + omlx_row_exact_qmv::header;
        const auto set = [&code](std::string_view key, std::string_view value) {
            code.replace(code.find(key), key.size(), value);
        };
        set("__BITS__", "5");
        set("__GS__", "32");
        set("__FAST__", "0");
        return vf::metal_kernel("vf_row_exact_qmv_q5_blocked",
            {"x", "w", "scales", "biases"}, {"y"}, q5_blocked_source, code, true);
    }();
    const int rows = x.shape(0), n = w.shape(0);
    constexpr int tile = 2;
    const int groups = n % 16 == 0 ? 4 : 2;
    return kernel({x, w, scales, biases}, {{rows, n}}, {x.dtype()},
        {32, n / 4, (rows + tile - 1) / tile}, {32, groups, 1},
        {{"T", x.dtype()}, {"K_SIZE", x.shape(1)}, {"N_SIZE", n}, {"TILE_R", tile}, {"ROWS", rows}},
        std::nullopt, false, {})[0];
}

inline constexpr auto q6_large_vocab_source = R"metal(
    constexpr int packs = 2;
    constexpr int pack_values = 4;
    constexpr int pack_bytes = 3;
    constexpr int values = packs * pack_values;
    constexpr int block = 32 * values;
    constexpr int weight_stride = K_SIZE / pack_values * pack_bytes;
    constexpr int affine_stride = K_SIZE / GS;
    const int lane = int(thread_index_in_simdgroup);
    const int first_n = int(threadgroup_position_in_grid.z) * OUTS;
    const int first_r = int(simdgroup_index_in_threadgroup) * TILE_R;
    const auto ws = (const device uchar*)w + size_t(first_n) * weight_stride + lane * packs * pack_bytes;
    const auto xs = (const device packed_bfloat4*)x + size_t(first_r) * (K_SIZE / 4) + lane * (values / 4);
    const auto sc = scales + size_t(first_n) * affine_stride + lane / (GS / values);
    const auto bs = biases + size_t(first_n) * affine_stride + lane / (GS / values);
    float accum[OUTS][TILE_R] = {};
    for (int k = 0; k < K_SIZE; k += block) {
        float sum[TILE_R] = {};
        float dot[OUTS][TILE_R] = {};
        #pragma unroll
        for (int pack = 0; pack < packs; ++pack) {
            uchar4 lo[OUTS];
            #pragma unroll
            for (int n = 0; n < OUTS; ++n) {
                const auto p = ws + size_t(n) * weight_stride + (k / pack_values + pack) * pack_bytes;
                lo[n] = uchar4(p[0], p[1], p[2], 0);
            }
            #pragma unroll
            for (int r = 0; r < TILE_R; ++r) {
                if (FULL_TILE || first_r + r < ROWS) {
                    const auto xp = xs + (size_t(r) * K_SIZE + k + pack * pack_values) / 4;
                    const float4 u = float4(bfloat4(xp[0]));
                    sum[r] += u.x + u.y + u.z + u.w;
                    const float a1 = u.y / 64.0f, a2 = u.z / 16.0f, a3 = u.w / 4.0f;
                    const float a1_hi = a1 * 256.0f, a2_hi = a2 * 256.0f;
                    #pragma unroll
                    for (int n = 0; n < OUTS; ++n) {
                        const uchar4 q = lo[n];
                        auto& d = dot[n][r];
                        d += float(q.x & 0x3f) * u.x;
                        d += float(q.x & 0xc0) * a1;
                        d += float(q.y & 0x0f) * a1_hi;
                        d += float(q.y & 0xf0) * a2;
                        d += float(q.z & 0x03) * a2_hi;
                        d += float(q.z & 0xfc) * a3;
                    }
                }
            }
        }
        #pragma unroll
        for (int n = 0; n < OUTS; ++n) {
            const float s = sc[size_t(n) * affine_stride + k / GS];
            const float b = bs[size_t(n) * affine_stride + k / GS];
            #pragma unroll
            for (int r = 0; r < TILE_R; ++r) {
                if (FULL_TILE || first_r + r < ROWS) accum[n][r] += s * dot[n][r] + sum[r] * b;
            }
        }
    }
    #pragma unroll
    for (int n = 0; n < OUTS; ++n) {
        #pragma unroll
        for (int r = 0; r < TILE_R; ++r) {
            if (FULL_TILE || first_r + r < ROWS) {
                const float value = simd_sum(accum[n][r]);
                if (lane == 0) y[size_t(first_r + r) * N_SIZE + first_n + n] = bfloat16_t(value);
            }
        }
    }
)metal";

template<int Group>
array launch_q6_large_vocab(const array& x, const array& w, const array& scales, const array& biases,
                       int tile) {
    static const auto kernel = vf::metal_kernel("vf_row_exact_qmv_q6_large_vocab_streaming",
        {"x", "w", "scales", "biases"}, {"y"}, q6_large_vocab_source, "", true);
    const int rows = x.shape(0), n = w.shape(0);
    const int tiles = (rows + tile - 1) / tile;
    constexpr int outs = 4;
    return kernel({x, w, scales, biases}, {{rows, n}}, {x.dtype()},
        {32, tiles, n / outs}, {32, tiles, 1},
        {{"K_SIZE", x.shape(1)}, {"N_SIZE", n}, {"TILE_R", tile}, {"ROWS", rows},
         {"GS", Group}, {"OUTS", outs},
         {"FULL_TILE", rows % tile == 0}},
        std::nullopt, false, {})[0];
}

inline constexpr auto q4_large_vocab_source = R"metal(
    #pragma clang fp contract(off)
    constexpr int outputs = 4;
    constexpr int values = 16;
    constexpr int block = 32 * values;
    constexpr int packs = values / 4;
    constexpr int weight_stride = K_SIZE / 8;
    constexpr int affine_stride = K_SIZE / GS;
    constexpr int input_stride = K_SIZE / 4;
    const int lane = int(thread_index_in_simdgroup);
    const int first_n = int(threadgroup_position_in_grid.z) * outputs;
    const int first_r = int(simdgroup_index_in_threadgroup) * TILE_R;
    const auto wp = w + size_t(first_n) * weight_stride + lane * 2;
    const auto xp = (const device packed_bfloat4*)x + size_t(first_r) * input_stride + lane * packs;
    const auto sc = scales + size_t(first_n) * affine_stride + lane / (GS / values);
    const auto bs = biases + size_t(first_n) * affine_stride + lane / (GS / values);
    float output[outputs][TILE_R] = {};
    for (int k = 0; k < K_SIZE; k += block) {
        uint2 packed[outputs];
        #pragma unroll
        for (int n = 0; n < outputs; ++n) {
            packed[n] = uint2(*(const device packed_uint2*)(wp + size_t(n) * weight_stride + k / 8));
        }
        float sum[TILE_R] = {};
        float dot[outputs][TILE_R] = {};
        #pragma unroll
        for (int i = 0; i < packs; ++i) {
            float4 decoded[outputs];
            #pragma unroll
            for (int n = 0; n < outputs; ++n) {
                const uint16_t p = uint16_t(packed[n][i / 2] >> (16 * (i % 2)));
                decoded[n] = float4(p & 0x000f, p & 0x00f0, p & 0x0f00, p & 0xf000);
            }
            #pragma unroll
            for (int r = 0; r < TILE_R; ++r) {
                if (FULL_TILE || first_r + r < ROWS) {
                    float4 in = float4(bfloat4(xp[size_t(r) * input_stride + k / 4 + i]));
                    sum[r] += in.x + in.y + in.z + in.w;
                    in *= float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
                    #pragma unroll
                    for (int n = 0; n < outputs; ++n) {
                        dot[n][r] += dot_pack(in, decoded[n]);
                    }
                }
            }
        }
        #pragma unroll
        for (int n = 0; n < outputs; ++n) {
            const float s = sc[size_t(n) * affine_stride + k / GS];
            const float b = bs[size_t(n) * affine_stride + k / GS];
            #pragma unroll
            for (int r = 0; r < TILE_R; ++r) {
                if (FULL_TILE || first_r + r < ROWS) {
                    output[n][r] += fma(s, dot[n][r], sum[r] * b);
                }
            }
        }
    }
    #pragma unroll
    for (int n = 0; n < outputs; ++n) {
        #pragma unroll
        for (int r = 0; r < TILE_R; ++r) {
            if (FULL_TILE || first_r + r < ROWS) {
                const float value = simd_sum(output[n][r]);
                if (lane == 0) {
                    y[size_t(first_r + r) * N_SIZE + first_n + n] = bfloat16_t(value);
                }
            }
        }
    }
)metal";

inline constexpr auto q8_large_vocab_source = R"metal(
    constexpr int outputs = 4;
    const int lane = int(thread_index_in_simdgroup);
    const int first_n = int(threadgroup_position_in_grid.z) * outputs;
    const int first_r = int(simdgroup_index_in_threadgroup) * TILE_R;
    constexpr int weight_stride = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    constexpr int affine_stride = K_SIZE / GS;
    auto ws = (const device uint8_t*)w + size_t(first_n) * weight_stride
        + lane * PACKS_PER_THREAD * BYTES_PER_PACK;
    auto sc = scales + size_t(first_n) * affine_stride + lane / SCALE_STEP_PER_THREAD;
    auto bs = biases + size_t(first_n) * affine_stride + lane / SCALE_STEP_PER_THREAD;
    const auto xp = x + size_t(first_r) * K_SIZE + lane * VALUES_PER_THREAD;
    float accum[TILE_R][outputs] = {};
    for (int k = 0; k < K_SIZE; k += BLOCK_SIZE) {
        float xs[TILE_R][VALUES_PER_THREAD];
        float sums[TILE_R];
        #pragma unroll
        for (int r = 0; r < TILE_R; ++r) {
            if (FULL_TILE || first_r + r < ROWS) {
                sums[r] = load_vector<T>(xp + size_t(r) * K_SIZE + k, xs[r]);
            }
        }
        #pragma unroll
        for (int n = 0; n < outputs; ++n) {
            float wq[W_TERMS];
            decode_w(ws + size_t(n) * weight_stride, wq);
            const float s = sc[size_t(n) * affine_stride];
            const float b = bs[size_t(n) * affine_stride];
            #pragma unroll
            for (int r = 0; r < TILE_R; ++r) {
                if (FULL_TILE || first_r + r < ROWS) {
                    accum[r][n] += s * wdot(wq, xs[r]) + sums[r] * b;
                }
            }
        }
        ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
        sc += BLOCK_SIZE / GS;
        bs += BLOCK_SIZE / GS;
    }
    #pragma unroll
    for (int r = 0; r < TILE_R; ++r) {
        if (FULL_TILE || first_r + r < ROWS) {
            #pragma unroll
            for (int n = 0; n < outputs; ++n) {
                const float value = simd_sum(accum[r][n]);
                if (lane == 0) {
                    y[size_t(first_r + r) * N_SIZE + first_n + n] = T(value);
                }
            }
        }
    }
)metal";

template<int Group>
array launch_q4_large_vocab(const array& x, const array& w, const array& scales,
                            const array& biases) {
    static const auto kernel = vf::metal_kernel("vf_row_exact_qmv_q4_large_vocab",
        {"x", "w", "scales", "biases"}, {"y"}, q4_large_vocab_source,
        q4_blocked_header, true);
    const int rows = x.shape(0), n = w.shape(0), k = x.shape(1);
    const int tile_r = large_vocab_tile_r(rows);
    const int sg = (rows + tile_r - 1) / tile_r;
    const bool full_tile = (rows % tile_r == 0);
    return kernel({x, w, scales, biases}, {{rows, n}}, {x.dtype()},
        {32, sg, n / 4}, {32, sg, 1},
        {{"K_SIZE", k}, {"N_SIZE", n}, {"TILE_R", tile_r}, {"ROWS", rows},
         {"GS", Group}, {"FULL_TILE", full_tile}},
        std::nullopt, false, {})[0];
}

template<int Group, int Bits>
array launch_q_large_vocab(const array& x, const array& w, const array& scales,
                           const array& biases) {
    static_assert(Bits == 6 || Bits == 8);
    static const auto kernel = [] {
        auto code = std::string("#define ROW_EXACT_UNROLL\n") + omlx_row_exact_qmv::header;
        const auto set = [&code](std::string_view key, int value) {
            code.replace(code.find(key), key.size(), std::to_string(value));
        };
        set("__BITS__", Bits);
        set("__GS__", Group);
        set("__FAST__", 1);
        return vf::metal_kernel("vf_row_exact_qmv_q" + std::to_string(Bits) +
            "_large_vocab_g" + std::to_string(Group),
            {"x", "w", "scales", "biases"}, {"y"}, q8_large_vocab_source, code, true);
    }();
    const int rows = x.shape(0), n = w.shape(0), k = x.shape(1);
    const int tile_r = large_vocab_tile_r(rows);
    if constexpr (Bits == 6) {
        if (x.dtype() == mx::bfloat16) {
            return launch_q6_large_vocab<Group>(x, w, scales, biases, tile_r);
        }
    }
    const int sg = (rows + tile_r - 1) / tile_r;
    const bool full_tile = (rows % tile_r == 0);
    return kernel({x, w, scales, biases}, {{rows, n}}, {x.dtype()},
        {32, sg, n / 4}, {32, sg, 1},
        {{"T", x.dtype()}, {"K_SIZE", k}, {"N_SIZE", n}, {"TILE_R", tile_r},
         {"ROWS", rows}, {"FULL_TILE", full_tile}},
        std::nullopt, false, {})[0];
}

inline bool use_tg_wide(int rows, int outputs) {
    return (rows == 3 || rows == 4 || rows == 5 || rows == 6 || rows == 8) &&
           outputs >= 512 && outputs % 8 == 0;
}

template<int Group, int Bits>
array launch(const array& x, const array& w, const array& scales, const array& biases,
             int rows_per_tile) {
    const int rows = x.shape(0), n = w.shape(0), k = x.shape(1);
    if (use_large_vocab(rows, n, k, Group, Bits, x.dtype())) {
        if constexpr (Bits == 4) {
            auto out = launch_q4_large_vocab<Group>(x, w, scales, biases);
            ++large_vocab_calls;
            return out;
        } else if constexpr (Bits == 6 || Bits == 8) {
            auto out = launch_q_large_vocab<Group, Bits>(x, w, scales, biases);
            ++large_vocab_calls;
            return out;
        }
    }
    if constexpr (Group == 32 && Bits == 5) {
        if (rows <= 8 && x.dtype() == mx::bfloat16 && n >= 1536 && n % 8 == 0) {
            auto out = launch_q5_blocked(x, w, scales, biases);
            ++register_tile_calls;
            return out;
        }
    }
    if constexpr (Bits == 4) {
        if (rows <= 16 && x.dtype() == mx::bfloat16 && n >= 128 && n % 4 == 0 &&
            (n >= 1536 || rows >= 3)) {
            const int tile = rows == 2 ? 2 : (rows % 3 == 0 ? 3 : 4);
            auto out = launch_q4_blocked<Group>(x, w, scales, biases, tile);
            ++register_tile_calls;
            return out;
        }
    }
    int rps = n % 8 == 0 ? 4 : (n % 4 == 0 ? 2 : 1);
    bool use_register_tile = false;
    if constexpr (Bits == 6 || Bits == 8) {
        use_register_tile = (rows == 4 || rows == 6 || rows == 8 || rows == 12 || rows == 16) &&
            x.dtype() == mx::bfloat16 && rps == 4 && n >= 1536;
        if (use_register_tile) {
            rows_per_tile = (rows == 6 || rows == 12) ? 3 : 4;
            rps = rows == 4 ? 2 : 4;
        }
    }
    if (!use_register_tile) {
        if (rows > 8 || rows == 7) {
            return launch_rows<Group, Bits>(x, w, scales, biases);
        }
        if (rows_per_tile == rows && use_tg_wide(rows_per_tile, n)) {
            return launch_tg_wide<Group, Bits>(x, w, scales, biases);
        }
    }
    static const auto kernel = [] {
        auto code = std::string("#define ROW_EXACT_UNROLL\n") + omlx_row_exact_qmv::header;
        const auto set = [&code](std::string_view key, int value) {
            code.replace(code.find(key), key.size(), std::to_string(value));
        };
        set("__BITS__", Bits);
        set("__GS__", Group);
        set("__FAST__", 1);
        return vf::metal_kernel("vf_row_exact_qmv_b" + std::to_string(Bits) + "_g" +
            std::to_string(Group), {"x", "w", "scales", "biases"}, {"y"},
            omlx_row_exact_qmv::source, code, true);
    }();
    // Keep two SIMD groups. Every row reuses the same decoded weights within the tile.
    auto out = kernel({x, w, scales, biases}, {{rows, n}}, {x.dtype()},
        {32, 2 * (rows / rows_per_tile), n / (2 * rps)}, {32, 2, 1},
        {{"T", x.dtype()}, {"K_SIZE", x.shape(1)}, {"N_SIZE", n},
         {"ROWS", rows_per_tile}, {"RPS", rps}},
        std::nullopt, false, {})[0];
    if (use_register_tile) {
        ++register_tile_calls;
    }
    return out;
}

template<int Group>
array dispatch(const array& x, const array& w, const array& scales, const array& biases,
               int bits, int rows_per_tile) {
    switch (bits) {
        case 2: return launch<Group, 2>(x, w, scales, biases, rows_per_tile);
        case 3: return launch<Group, 3>(x, w, scales, biases, rows_per_tile);
        case 4: return launch<Group, 4>(x, w, scales, biases, rows_per_tile);
        case 5: return launch<Group, 5>(x, w, scales, biases, rows_per_tile);
        case 6: return launch<Group, 6>(x, w, scales, biases, rows_per_tile);
        case 8: return launch<Group, 8>(x, w, scales, biases, rows_per_tile);
    }
    throw std::invalid_argument("unsupported row QMV bit width");
}

inline std::optional<array> project(const array& x, const array& w, const array& scales,
                                     const array& biases, int group, int bits,
                                     bool pair_four = false) {
    if (!supported(x, w, scales, biases, group, bits)) {
        return std::nullopt;
    }
    const int rows = x.shape(0);
    const bool paired = pair_four && rows == 4;
    const bool tg_wide = use_tg_wide(rows, w.shape(0));
    const int rows_per_tile = tg_wide ? rows
        : (paired || rows >= 6) ? 2
        : rows;
    auto y = group == 32 ? dispatch<32>(x, w, scales, biases, bits, rows_per_tile)
           : group == 64 ? dispatch<64>(x, w, scales, biases, bits, rows_per_tile)
                         : dispatch<128>(x, w, scales, biases, bits, rows_per_tile);
    ++calls[rows];
    paired_four_calls += paired;
    return y;
}

} // namespace vf::row_exact_qmv
