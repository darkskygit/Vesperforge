#pragma once

// Native FP8 E4M3 [128, 128] tail-block-safe Metal kernels, lossless BF16/F32
// spine projections, and unified 3D expert bank [E, out, in] supporting both
// native FP8 and affine Q2/Q3/Q4/Q6/Q8 mixed quantization.

#include "metal_kernel.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace vf::bailing {

namespace mx = mlx::core;
using Array = mx::array;

inline constexpr int kFp8BlockSize = 128;

// Host-side OCP FP8 E4M3FN encoder and decoder (bias = 7, max normal = 448.0).
inline float decode_fp8_e4m3_host(uint8_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 24;
    const uint32_t exp = static_cast<uint32_t>((bits >> 3) & 0x0Fu);
    const uint32_t mant = static_cast<uint32_t>(bits & 0x07u);
    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign);
        }
        const float val = static_cast<float>(mant) * (1.0f / 512.0f);
        return (sign != 0u) ? -val : val;
    }
    if (exp == 15u && mant == 7u) {
        return std::bit_cast<float>(0x7FC00000u | sign);
    }
    const uint32_t f_bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return std::bit_cast<float>(f_bits);
}

inline uint8_t encode_fp8_e4m3_host(float val) {
    const uint32_t f_bits = std::bit_cast<uint32_t>(val);
    const uint8_t sign = static_cast<uint8_t>((f_bits >> 24) & 0x80u);
    if (std::isnan(val)) {
        return static_cast<uint8_t>(sign | 0x7Fu);
    }
    const float abs_v = std::fabs(val);
    if (abs_v == 0.0f) {
        return sign;
    }
    if (abs_v >= 448.0f) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (abs_v < (1.0f / 64.0f)) {
        int q = static_cast<int>(std::lrintf(abs_v * 512.0f));
        q = std::clamp(q, 0, 7);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
    }
    int e_unbiased = 0;
    const float m_norm = std::frexpf(abs_v, &e_unbiased);
    // abs_v = m_norm * 2^e_unbiased with m_norm in [0.5, 1.0), so significand in [1, 2) has exp = e_unbiased - 1.
    int exp = (e_unbiased - 1) + 7;
    const float frac = (m_norm * 2.0f - 1.0f) * 8.0f;
    int mant = static_cast<int>(std::lrintf(frac));
    if (mant == 8) {
        mant = 0;
        ++exp;
    }
    if (exp <= 0) {
        return sign;
    }
    if (exp > 15 || (exp == 15 && mant >= 7)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>((exp << 3) | (mant & 7)));
}

// Quantize a host/device FP32 weight [M, K] into native FP8 E4M3 [M, K] +
// [ceil(M/128), ceil(K/128)] F32 scale_inv (tail blocks handled safely).
inline std::pair<Array, Array> quantize_fp8_block_128(const Array& w_f32) {
    Array wc = mx::contiguous(mx::astype(w_f32, mx::float32));
    mx::eval(wc);
    const int rows = wc.shape(0);
    const int cols = wc.shape(1);
    const int mb = (rows + kFp8BlockSize - 1) / kFp8BlockSize;
    const int kb = (cols + kFp8BlockSize - 1) / kFp8BlockSize;
    const float* src = wc.data<float>();

    std::vector<uint8_t> w_u8(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0u);
    std::vector<float> scales(static_cast<size_t>(mb) * static_cast<size_t>(kb), 1.0f);

    for (int bi = 0; bi < mb; ++bi) {
        const int r0 = bi * kFp8BlockSize;
        const int r1 = std::min(rows, r0 + kFp8BlockSize);
        for (int bj = 0; bj < kb; ++bj) {
            const int c0 = bj * kFp8BlockSize;
            const int c1 = std::min(cols, c0 + kFp8BlockSize);
            float amax = 0.0f;
            for (int r = r0; r < r1; ++r) {
                for (int c = c0; c < c1; ++c) {
                    amax = std::max(amax, std::fabs(src[static_cast<size_t>(r) * cols + c]));
                }
            }
            const float s_inv = amax > 0.0f ? (amax / 448.0f) : 1.0f;
            scales[static_cast<size_t>(bi) * kb + bj] = s_inv;
            const float inv = 1.0f / s_inv;
            for (int r = r0; r < r1; ++r) {
                for (int c = c0; c < c1; ++c) {
                    const size_t idx = static_cast<size_t>(r) * cols + c;
                    w_u8[idx] = encode_fp8_e4m3_host(src[idx] * inv);
                }
            }
        }
    }

    Array w_arr(w_u8.data(), {rows, cols}, mx::uint8);
    Array s_arr(scales.data(), {mb, kb}, mx::float32);
    return {w_arr, s_arr};
}

// Quantize a 3D expert weight [E, M, K] into native FP8 E4M3 [E, M, K] +
// [E, ceil(M/128), ceil(K/128)] F32 scale_inv.
inline std::pair<Array, Array> quantize_fp8_block_128_3d(const Array& w_f32) {
    const int num_experts = w_f32.shape(0);
    std::vector<Array> ws;
    std::vector<Array> ss;
    ws.reserve(static_cast<size_t>(num_experts));
    ss.reserve(static_cast<size_t>(num_experts));
    for (int e = 0; e < num_experts; ++e) {
        Array slice = mx::squeeze(
            mx::slice(w_f32, {e, 0, 0}, {e + 1, w_f32.shape(1), w_f32.shape(2)}), 0);
        auto [w_u8, s_inv] = quantize_fp8_block_128(slice);
        ws.push_back(w_u8);
        ss.push_back(s_inv);
    }
    return {mx::stack(ws, 0), mx::stack(ss, 0)};
}

// Reference FP32 dequantization of an FP8 [128, 128] block weight (for tests and
// MLA W_uk/W_uv absorption). Handles arbitrary tail blocks safely.
inline Array dequantize_fp8_block_128_metal(const Array& w_u8, const Array& scale_inv) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_fp8_dequant_128",
        {"w_u8", "scale_inv", "dims"},
        {"out"},
        R"metal(
        const int n_out = dims[0];
        const int k_in = dims[1];
        const int kb = dims[2];
        const int col = int(thread_position_in_grid.x);
        const int row = int(thread_position_in_grid.y);
        if (row >= n_out || col >= k_in) return;
        const uint8_t b = w_u8[size_t(row) * k_in + col];
        const float s = scale_inv[size_t(row / 128) * kb + (col / 128)];
        out[size_t(row) * k_in + col] = decode_e4m3_f(b) * s;
        )metal",
        R"metal(
        inline float decode_e4m3_f(uint8_t b) {
            const uint32_t sign = uint32_t(b & 0x80u) << 24;
            const uint32_t exp = uint32_t((b >> 3) & 0x0Fu);
            const uint32_t mant = uint32_t(b & 0x07u);
            if (exp == 0u) {
                if (mant == 0u) return as_type<float>(sign);
                const float v = float(mant) * (1.0f / 512.0f);
                return (sign != 0u) ? -v : v;
            }
            if (exp == 15u && mant == 7u) {
                return as_type<float>(0x7FC00000u | sign);
            }
            return as_type<float>(sign | ((exp + 120u) << 23) | (mant << 20));
        }
        )metal",
        true);

    const Array wc = w_u8.flags().row_contiguous ? w_u8 : mx::contiguous(w_u8);
    const Array sc = scale_inv.flags().row_contiguous ? scale_inv : mx::contiguous(scale_inv);
    const int n_out = wc.shape(0);
    const int k_in = wc.shape(1);
    const int kb = sc.shape(1);
    const int tg_x = std::min(32, k_in);
    const int tg_y = std::min(8, n_out);
    const int gx = ((k_in + tg_x - 1) / tg_x) * tg_x;
    const int gy = ((n_out + tg_y - 1) / tg_y) * tg_y;
    const int32_t dims_buf[3] = {n_out, k_in, kb};
    Array dims(dims_buf, {3}, mx::int32);
    return kernel({wc, sc, dims}, {{n_out, k_in}}, {mx::float32},
                  {gx, gy, 1}, {tg_x, tg_y, 1}, {},
                  std::nullopt, false, {})[0];
}

// Register-level FP8 E4M3 [128, 128] x F32_scale -> F32 MAC linear projection.
// Never expands the FP8 weight tensor into BF16 DRAM.
// Uses runtime int32 dims buffer to avoid per-shape Metal JIT recompilation and
// places m_idx on grid.x to support arbitrary prefill lengths (> 65535).
inline Array fp8_block_linear_metal(const Array& x, const Array& w_u8,
                                    const Array& scale_inv,
                                    mx::Dtype out_dtype = mx::bfloat16) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_fp8_block_linear",
        {"x", "w_u8", "scale_inv", "dims"},
        {"y"},
        R"metal(
        const int m_rows = dims[0];
        const int n_out = dims[1];
        const int k_in = dims[2];
        const int kb = dims[3];
        const int lid = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int m_idx = int(threadgroup_position_in_grid.x);
        const int row = int(threadgroup_position_in_grid.y) * SG + sg;
        if (m_idx >= m_rows || row >= n_out) return;

        const size_t w_base = size_t(row) * k_in;
        const size_t s_base = size_t(row / 128) * kb;
        const size_t x_base = size_t(m_idx) * k_in;

        float acc = 0.0f;
        for (int kb_idx = 0; kb_idx < kb; ++kb_idx) {
            const int k_base = kb_idx * 128;
            const int k_end = min(k_base + 128, k_in);
            const float s = scale_inv[s_base + kb_idx];
            float blk = 0.0f;
            for (int k = k_base + lid; k < k_end; k += 32) {
                blk += float(x[x_base + k]) * decode_e4m3_f(w_u8[w_base + k]);
            }
            acc += blk * s;
        }

        const float total = simd_sum(acc);
        if (lid == 0) {
            y[size_t(m_idx) * n_out + row] = static_cast<OUT_T>(total);
        }
        )metal",
        R"metal(
        inline float decode_e4m3_f(uint8_t b) {
            const uint32_t sign = uint32_t(b & 0x80u) << 24;
            const uint32_t exp = uint32_t((b >> 3) & 0x0Fu);
            const uint32_t mant = uint32_t(b & 0x07u);
            if (exp == 0u) {
                if (mant == 0u) return as_type<float>(sign);
                const float v = float(mant) * (1.0f / 512.0f);
                return (sign != 0u) ? -v : v;
            }
            if (exp == 15u && mant == 7u) {
                return as_type<float>(0x7FC00000u | sign);
            }
            return as_type<float>(sign | ((exp + 120u) << 23) | (mant << 20));
        }
        )metal",
        true);

    const Array xc = x.flags().row_contiguous ? x : mx::contiguous(x);
    const Array wc = w_u8.flags().row_contiguous ? w_u8 : mx::contiguous(w_u8);
    const Array sc = scale_inv.flags().row_contiguous ? scale_inv : mx::contiguous(scale_inv);

    const int m_rows = xc.shape(0);
    const int k_in = xc.shape(1);
    const int n_out = wc.shape(0);
    const int kb = sc.shape(1);
    if (wc.shape(1) != k_in) {
        throw std::invalid_argument("FP8 linear K dimension mismatch");
    }
    const int expected_mb = (n_out + kFp8BlockSize - 1) / kFp8BlockSize;
    const int expected_kb = (k_in + kFp8BlockSize - 1) / kFp8BlockSize;
    if (sc.shape(0) != expected_mb || sc.shape(1) != expected_kb) {
        throw std::invalid_argument("FP8 scale_inv shape does not match [ceil(M/128), ceil(K/128)]");
    }

    constexpr int sg = 4;
    const int tg_y = (n_out + sg - 1) / sg;
    const int32_t dims_buf[4] = {m_rows, n_out, k_in, kb};
    Array dims(dims_buf, {4}, mx::int32);
    return kernel({xc, wc, sc, dims}, {{m_rows, n_out}}, {out_dtype},
                  {32 * m_rows, tg_y * sg, 1}, {32, sg, 1},
                  {{"T", xc.dtype()}, {"OUT_T", out_dtype}, {"SG", sg}},
                  std::nullopt, false, {})[0];
}

// Register-level 3D FP8 Expert Bank projection:
// x:          [M, K] or [M, top_k, K]
// w_u8:       [E, N_OUT, K] uint8
// scale_inv:  [E, ceil(N_OUT/128), ceil(K/128)] float32
// expert_ids: [M, top_k] uint32
// output:     [M, top_k, N_OUT]
// Uses runtime int32 dims buffer and places flat_tk on grid.x (no 65535 grid.z cap).
inline Array fp8_expert_bank_project_metal(const Array& x, const Array& w_u8,
                                           const Array& scale_inv,
                                           const Array& expert_ids,
                                           mx::Dtype out_dtype = mx::bfloat16) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_fp8_expert_bank",
        {"x", "w_u8", "scale_inv", "expert_ids", "dims"},
        {"y"},
        R"metal(
        const int m_rows = dims[0];
        const int top_k = dims[1];
        const int n_out = dims[2];
        const int k_in = dims[3];
        const int mb = dims[4];
        const int kb = dims[5];
        const int lid = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int flat_tk = int(threadgroup_position_in_grid.x);
        const int row = int(threadgroup_position_in_grid.y) * SG + sg;
        const int m_idx = flat_tk / top_k;
        const int k_slot = flat_tk % top_k;
        if (m_idx >= m_rows || row >= n_out) return;

        const uint32_t eid = expert_ids[size_t(m_idx) * top_k + k_slot];
        const size_t w_base = size_t(eid) * size_t(n_out) * k_in + size_t(row) * k_in;
        const size_t s_base = size_t(eid) * size_t(mb) * kb + size_t(row / 128) * kb;
        const size_t x_base = (X_RANK == 3)
            ? (size_t(flat_tk) * k_in)
            : (size_t(m_idx) * k_in);

        float acc = 0.0f;
        for (int kb_idx = 0; kb_idx < kb; ++kb_idx) {
            const int k_base = kb_idx * 128;
            const int k_end = min(k_base + 128, k_in);
            const float s = scale_inv[s_base + kb_idx];
            float blk = 0.0f;
            for (int k = k_base + lid; k < k_end; k += 32) {
                blk += float(x[x_base + k]) * decode_e4m3_f(w_u8[w_base + k]);
            }
            acc += blk * s;
        }

        const float total = simd_sum(acc);
        if (lid == 0) {
            y[size_t(flat_tk) * n_out + row] = static_cast<OUT_T>(total);
        }
        )metal",
        R"metal(
        inline float decode_e4m3_f(uint8_t b) {
            const uint32_t sign = uint32_t(b & 0x80u) << 24;
            const uint32_t exp = uint32_t((b >> 3) & 0x0Fu);
            const uint32_t mant = uint32_t(b & 0x07u);
            if (exp == 0u) {
                if (mant == 0u) return as_type<float>(sign);
                const float v = float(mant) * (1.0f / 512.0f);
                return (sign != 0u) ? -v : v;
            }
            if (exp == 15u && mant == 7u) {
                return as_type<float>(0x7FC00000u | sign);
            }
            return as_type<float>(sign | ((exp + 120u) << 23) | (mant << 20));
        }
        )metal",
        true);

    const Array xc = x.flags().row_contiguous ? x : mx::contiguous(x);
    const Array wc = w_u8.flags().row_contiguous ? w_u8 : mx::contiguous(w_u8);
    const Array sc = scale_inv.flags().row_contiguous ? scale_inv : mx::contiguous(scale_inv);
    const Array ec = expert_ids.dtype() == mx::uint32
        ? (expert_ids.flags().row_contiguous ? expert_ids : mx::contiguous(expert_ids))
        : mx::contiguous(mx::astype(expert_ids, mx::uint32));

    const int m_rows = ec.shape(0);
    const int top_k = ec.shape(1);
    const int n_out = wc.shape(1);
    const int k_in = wc.shape(2);
    const int mb = sc.shape(1);
    const int kb = sc.shape(2);
    const int x_rank = static_cast<int>(xc.ndim());

    constexpr int sg = 4;
    const int tg_y = (n_out + sg - 1) / sg;
    const int32_t dims_buf[6] = {m_rows, top_k, n_out, k_in, mb, kb};
    Array dims(dims_buf, {6}, mx::int32);
    return kernel({xc, wc, sc, ec, dims}, {{m_rows, top_k, n_out}}, {out_dtype},
                  {32 * m_rows * top_k, tg_y * sg, 1}, {32, sg, 1},
                  {{"T", xc.dtype()}, {"OUT_T", out_dtype}, {"SG", sg}, {"X_RANK", x_rank}},
                  std::nullopt, false, {})[0];
}

enum class WeightFormat : uint8_t {
    dense = 0,
    fp8_block_128 = 1,
    affine = 2,
};

// Unified linear projection weight: supports BF16/F32 spine, native FP8 [128,128]
// block-quantized weights, and MLX affine Q2/Q3/Q4/Q6/Q8 weights.
struct LinearWeight {
    WeightFormat format = WeightFormat::dense;
    Array weight;    // Dense [M, K], FP8 uint8 [M, K], or Affine uint32 [M, K*bits/32]
    Array scales;    // FP8 F32 [ceil(M/128), ceil(K/128)], or Affine [M, K/gs]
    Array biases;    // Affine [M, K/gs]
    int bits = 0;
    int group_size = 64;
    int out_dim = 0;
    int in_dim = 0;

    LinearWeight() : weight(Array(0.0f)), scales(Array(0.0f)), biases(Array(0.0f)) {}

    static LinearWeight make_dense(const Array& w) {
        LinearWeight lw;
        lw.format = WeightFormat::dense;
        lw.weight = w;
        lw.out_dim = w.shape(0);
        lw.in_dim = w.shape(1);
        return lw;
    }

    static LinearWeight make_fp8_block(const Array& w_u8, const Array& scale_inv) {
        LinearWeight lw;
        lw.format = WeightFormat::fp8_block_128;
        lw.weight = w_u8;
        lw.scales = scale_inv;
        lw.out_dim = w_u8.shape(0);
        lw.in_dim = w_u8.shape(1);
        return lw;
    }

    static LinearWeight make_affine(const Array& w_u32, const Array& scales,
                                    const Array& biases, int bits, int group_size) {
        LinearWeight lw;
        lw.format = WeightFormat::affine;
        lw.weight = w_u32;
        lw.scales = scales;
        lw.biases = biases;
        lw.bits = bits;
        lw.group_size = group_size;
        lw.out_dim = w_u32.shape(0);
        lw.in_dim = scales.shape(1) * group_size;
        return lw;
    }

    size_t nbytes() const {
        if (format == WeightFormat::dense) {
            return weight.nbytes();
        }
        if (format == WeightFormat::fp8_block_128) {
            return weight.nbytes() + scales.nbytes();
        }
        return weight.nbytes() + scales.nbytes() + biases.nbytes();
    }

    // Materialize [out_dim, in_dim] FP32 (used only for small MLA W_uk/W_uv
    // absorption and unit tests, never for bulk expert weights).
    Array dequantize_f32() const {
        if (format == WeightFormat::dense) {
            return mx::astype(weight, mx::float32);
        }
        if (format == WeightFormat::fp8_block_128) {
            return dequantize_fp8_block_128_metal(weight, scales);
        }
        return mx::astype(
            mx::dequantize(weight, scales, biases, group_size, bits, "affine"), mx::float32);
    }
};

// Row-exact dense spine linear projection: guarantees 0-ULP parity across W = 1..8
// by using identical per-row FP32 reduction order for every lane m_idx.
inline Array dense_linear_exact_metal(const Array& x, const Array& w,
                                      mx::Dtype out_dtype = mx::bfloat16) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_dense_linear_exact",
        {"x", "w", "dims"},
        {"y"},
        R"metal(
        const int m_rows = dims[0];
        const int n_out = dims[1];
        const int k_in = dims[2];
        const int lid = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int m_idx = int(threadgroup_position_in_grid.x);
        const int row = int(threadgroup_position_in_grid.y) * SG + sg;
        if (m_idx >= m_rows || row >= n_out) return;

        const size_t w_base = size_t(row) * k_in;
        const size_t x_base = size_t(m_idx) * k_in;
        float acc = 0.0f;
        for (int k = lid; k < k_in; k += 32) {
            acc += float(x[x_base + k]) * float(w[w_base + k]);
        }
        const float total = simd_sum(acc);
        if (lid == 0) {
            y[size_t(m_idx) * n_out + row] = static_cast<OUT_T>(total);
        }
        )metal",
        "", true);

    const Array xc = x.flags().row_contiguous ? x : mx::contiguous(x);
    const Array wc = w.flags().row_contiguous ? w : mx::contiguous(w);
    const int m_rows = xc.shape(0);
    const int k_in = xc.shape(1);
    const int n_out = wc.shape(0);
    constexpr int sg = 4;
    const int tg_y = (n_out + sg - 1) / sg;
    const int32_t dims_buf[3] = {m_rows, n_out, k_in};
    Array dims(dims_buf, {3}, mx::int32);
    return kernel({xc, wc, dims}, {{m_rows, n_out}}, {out_dtype},
                  {32 * m_rows, tg_y * sg, 1}, {32, sg, 1},
                  {{"T", xc.dtype()}, {"WT", wc.dtype()}, {"OUT_T", out_dtype}, {"SG", sg}},
                  std::nullopt, false, {})[0];
}

// Row-exact linear projection: x [M, K] -> [M, out_dim].
// When exact_lanes is true, every row in M = 2..4 matches M = 1 at 0 ULP.
inline Array linear_project(const Array& x, const LinearWeight& w,
                            bool exact_lanes = true,
                            mx::Dtype out_dtype = mx::bfloat16) {
    if (w.format == WeightFormat::fp8_block_128) {
        return fp8_block_linear_metal(x, w.weight, w.scales, out_dtype);
    }
    if (w.format == WeightFormat::affine) {
        Array x_in = x.dtype() == w.scales.dtype() ? x : mx::astype(x, w.scales.dtype());
        Array y = exact_lanes
            ? mx::squeeze(
                  mx::quantized_matmul(mx::expand_dims(x_in, 1), w.weight, w.scales, w.biases,
                                       true, w.group_size, w.bits, "affine"),
                  1)
            : mx::quantized_matmul(x_in, w.weight, w.scales, w.biases,
                                   true, w.group_size, w.bits, "affine");
        return y.dtype() == out_dtype ? y : mx::astype(y, out_dtype);
    }
    if (exact_lanes && x.shape(0) <= 8) {
        return dense_linear_exact_metal(x, w.weight, out_dtype);
    }
    Array xf = mx::astype(x, mx::float32);
    Array wf_t = mx::transpose(mx::astype(w.weight, mx::float32));
    Array y = mx::matmul(xf, wf_t);
    return y.dtype() == out_dtype ? y : mx::astype(y, out_dtype);
}

// Contiguous 3D expert weight bank [num_experts, out_dim, in_dim].
// Avoids allocating separate MTLBuffer handles per expert.
struct ExpertBank3D {
    WeightFormat format = WeightFormat::fp8_block_128;
    Array weight;  // [E, M, K] uint8/BF16 or [E, M, K*bits/32] uint32
    Array scales;  // [E, ceil(M/128), ceil(K/128)] F32 or [E, M, K/gs] BF16
    Array biases;  // [E, M, K/gs] BF16 (affine only)
    int bits = 0;
    int group_size = 64;
    int num_experts = 0;
    int out_dim = 0;
    int in_dim = 0;

    ExpertBank3D() : weight(Array(0.0f)), scales(Array(0.0f)), biases(Array(0.0f)) {}

    static ExpertBank3D make_dense(const Array& w3d) {
        ExpertBank3D b;
        b.format = WeightFormat::dense;
        b.weight = w3d;
        b.num_experts = w3d.shape(0);
        b.out_dim = w3d.shape(1);
        b.in_dim = w3d.shape(2);
        return b;
    }

    static ExpertBank3D make_fp8_block(const Array& w_u8_3d, const Array& scale_inv_3d) {
        ExpertBank3D b;
        b.format = WeightFormat::fp8_block_128;
        b.weight = w_u8_3d;
        b.scales = scale_inv_3d;
        b.num_experts = w_u8_3d.shape(0);
        b.out_dim = w_u8_3d.shape(1);
        b.in_dim = w_u8_3d.shape(2);
        return b;
    }

    static ExpertBank3D make_affine(const Array& w_u32_3d, const Array& scales_3d,
                                    const Array& biases_3d, int bits, int group_size) {
        ExpertBank3D b;
        b.format = WeightFormat::affine;
        b.weight = w_u32_3d;
        b.scales = scales_3d;
        b.biases = biases_3d;
        b.bits = bits;
        b.group_size = group_size;
        b.num_experts = w_u32_3d.shape(0);
        b.out_dim = w_u32_3d.shape(1);
        b.in_dim = scales_3d.shape(2) * group_size;
        return b;
    }

    size_t nbytes() const {
        if (format == WeightFormat::dense) {
            return weight.nbytes();
        }
        if (format == WeightFormat::fp8_block_128) {
            return weight.nbytes() + scales.nbytes();
        }
        return weight.nbytes() + scales.nbytes() + biases.nbytes();
    }
};

// Project through a 3D expert bank for selected expert_ids [M, top_k].
// x can be [M, K] (broadcast across top_k) or [M, top_k, K] (per-expert input).
// Returns [M, top_k, out_dim].
inline Array expert_bank_project(const Array& x, const ExpertBank3D& bank,
                                 const Array& expert_ids,
                                 mx::Dtype out_dtype = mx::bfloat16) {
    if (bank.format == WeightFormat::fp8_block_128) {
        return fp8_expert_bank_project_metal(x, bank.weight, bank.scales, expert_ids, out_dtype);
    }

    const int m_rows = expert_ids.shape(0);
    const int top_k = expert_ids.shape(1);
    Array e_flat = mx::reshape(mx::astype(expert_ids, mx::uint32), {m_rows * top_k});
    Array x_3d = (x.ndim() == 2)
        ? mx::broadcast_to(mx::expand_dims(x, 1), {m_rows, top_k, bank.in_dim})
        : x;
    Array x_flat = mx::reshape(x_3d, {m_rows * top_k, 1, bank.in_dim});

    if (bank.format == WeightFormat::affine) {
        Array x_in = x_flat.dtype() == bank.scales.dtype()
            ? x_flat
            : mx::astype(x_flat, bank.scales.dtype());
        Array y = mx::gather_qmm(x_in, bank.weight, bank.scales, bank.biases,
                                 std::nullopt, e_flat, true,
                                 bank.group_size, bank.bits, "affine");
        y = mx::reshape(y, {m_rows, top_k, bank.out_dim});
        return y.dtype() == out_dtype ? y : mx::astype(y, out_dtype);
    }

    Array w_t = mx::swapaxes(mx::astype(bank.weight, mx::float32), -2, -1);
    Array y = mx::gather_mm(mx::astype(x_flat, mx::float32), w_t, std::nullopt, e_flat);
    y = mx::reshape(y, {m_rows, top_k, bank.out_dim});
    return y.dtype() == out_dtype ? y : mx::astype(y, out_dtype);
}

// Helper: quantize a 3D FP32 expert bank to affine Q2/Q3/Q4/Q6/Q8 [E, M, K].
inline ExpertBank3D quantize_expert_bank_affine(const Array& w_f32, int bits, int group_size) {
    Array w_bf16 = mx::astype(w_f32, mx::bfloat16);
    auto q = mx::quantize(w_bf16, group_size, bits, "affine");
    return ExpertBank3D::make_affine(q[0], q[1], q[2], bits, group_size);
}

}  // namespace vf::bailing
