#pragma once

// Native FP8 E4M3 [128, 128] tail-block-safe Metal kernels, lossless BF16/F32
// spine projections, and unified 3D expert bank [E, out, in] supporting both
// native FP8 and affine Q2/Q3/Q4/Q6/Q8 mixed quantization.

#include "metal_kernel.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vf::bailing {

namespace mx = mlx::core;
using Array = mx::array;

inline constexpr int kFp8BlockSize = 128;

// Set VESPERFORGE_BAILING_FP8_TWO_ROW=0 to select the RPS=1 stock reference kernel.
inline bool fp8_linear_two_row_enabled() {
    const char* env = std::getenv("VESPERFORGE_BAILING_FP8_TWO_ROW");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline std::atomic<uint64_t> fp8_linear_two_row_hits{0};

// Set VESPERFORGE_BAILING_FP8_SMALL_TILES=0 to disable small-batch FP8 expert tiling.
inline bool fp8_small_tiles_enabled() {
    const char* env = std::getenv("VESPERFORGE_BAILING_FP8_SMALL_TILES");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline std::atomic<uint64_t> fp8_expert_small_tiles_hits{0};

inline constexpr char bailing_sigmoid_source[] = R"metal(
inline float vf_bailing_sigmoid_f32(float x) {
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}
)metal";

inline constexpr char fp8_decode_source[] = R"metal(
        inline float decode_e4m3_f(uint8_t b) {
            const uint sign = uint(b & 0x80u);
            const uint magnitude = uint(b & 0x7fu);
            if (magnitude == 0x7fu) {
                return as_type<float>(0x7fc00000u | (sign << 24));
            }
            // FP16 has the same spacing after an exact power-of-two adjustment.
            // Its subnormals map to the FP8 subnormals as well.
            const ushort bits = ushort((sign << 8) | (magnitude << 7));
            return float(as_type<half>(bits)) * 256.0f;
        }
)metal";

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
        fp8_decode_source,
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

inline const std::string fp8_projection_header = std::string(fp8_decode_source) + R"metal(
        inline float4 decode_e4m3_quad(uchar4 bytes) {
            const ushort4 magnitude = ushort4(bytes & uchar4(0x7f));
            const ushort4 sign = ushort4(bytes & uchar4(0x80));
            const ushort4 h = (sign << 8) | (magnitude << 7);
            return select(float4(as_type<half4>(h)),
                          as_type<float4>(uint4(0x7fc00000u) | (uint4(sign) << 24)),
                          magnitude == ushort4(0x7f));
        }

        inline float4 fp8_quad(device const uint8_t* p) {
            return decode_e4m3_quad(uchar4(*reinterpret_cast<device const packed_uchar4*>(p)));
        }

        inline float4 fp8_quad(constant const uint8_t* p) {
            return decode_e4m3_quad(uchar4(*reinterpret_cast<constant const packed_uchar4*>(p)));
        }

        template <typename T>
        inline ushort4 read_packed_ushort4(device const T* p) {
            return ushort4(*reinterpret_cast<device const packed_ushort4*>(p));
        }

        template <typename T>
        inline ushort4 read_packed_ushort4(constant const T* p) {
            return ushort4(*reinterpret_cast<constant const packed_ushort4*>(p));
        }

        template <typename T>
        inline float4 read_quad(device const T* p) {
            if constexpr (metal::is_same_v<T, bfloat16_t>) {
                const ushort4 words = ushort4(*reinterpret_cast<device const packed_ushort4*>(p));
                return as_type<float4>(uint4(words) << 16);
            } else if constexpr (metal::is_same_v<T, float>) {
                return float4(*reinterpret_cast<device const packed_float4*>(p));
            } else {
                return float4(p[0], p[1], p[2], p[3]);
            }
        }

        template <typename T>
        inline float4 read_quad(constant const T* p) {
            if constexpr (metal::is_same_v<T, bfloat16_t>) {
                const ushort4 words = ushort4(*reinterpret_cast<constant const packed_ushort4*>(p));
                return as_type<float4>(uint4(words) << 16);
            } else if constexpr (metal::is_same_v<T, float>) {
                return float4(*reinterpret_cast<constant const packed_float4*>(p));
            } else {
                return float4(p[0], p[1], p[2], p[3]);
            }
        }

        inline float accumulate_quad(float acc, float4 x, float4 w) {
            acc += x.x * w.x;
            acc += x.y * w.y;
            acc += x.z * w.z;
            acc += x.w * w.w;
            return acc;
        }
)metal";

// Each SIMD lane owns four adjacent K elements and reuses their weights
// across input rows without changing any one row's reduction.
inline const std::string fp8_rows_header = fp8_projection_header + R"metal(
        template <int ROWS, int SG, int RPS, bool VECTOR, bool FULL_BLOCKS, bool FULL_ROWS, typename T, bool PAIRED = false,
                  typename X, typename W, typename S, typename Write>
        inline void fp8_rows(X x, W w, S scales, threadgroup ushort4* tile, int m_rows, int n_out,
                             int k_in, int kb, int first, int group, int lid, int sg, Write write) {
        #pragma clang fp reassociate(off)
        // Fewer than 4 rows always launch 4 simdgroups per threadgroup.
        constexpr int groups = ROWS >= 4 ? SG : 4;
        const int row_base = (group * groups + sg) * RPS;
        const bool any_valid = row_base < n_out;
        constexpr bool staged = VECTOR && ROWS >= 4 && metal::is_same_v<T, bfloat16_t>;
        if (!staged && !any_valid) return;
        const int count = FULL_ROWS ? ROWS : min(ROWS, m_rows - first);
        const int safe_row0 = min(row_base, n_out - 1);
        const size_t s_base = size_t(safe_row0 / 128) * size_t(kb);

        float acc[PAIRED ? 2 : RPS][ROWS];
        #pragma unroll
        for (int r = 0; r < (PAIRED ? 2 : RPS); ++r) {
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                acc[r][m] = 0.0f;
            }
        }
        const size_t k_in_sz = size_t(k_in);
        for (size_t b = 0; b < size_t(kb); ++b) {
            const size_t block = b * size_t(128);
            const size_t end = min(block + size_t(128), k_in_sz);
            const float scale = scales[s_base + b];
            if constexpr (VECTOR) {
                const size_t k = block + size_t(lid) * 4;
                // Double-buffer raw BF16 so adjacent blocks use different storage.
                // A single barrier publishes this block and retires the previous one.
                const int slot = int(b & 1) * ROWS * 32 + lid;
                if constexpr (staged) {
                    for (int m = sg; m < ROWS; m += groups) {
                        if (FULL_BLOCKS || k < end) {
                            const int rm = FULL_ROWS ? (first + m) : min(first + m, m_rows - 1);
                            const auto src = x + size_t(rm) * k_in_sz + k;
                            tile[slot + m * 32] = read_packed_ushort4(src);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (any_valid && (FULL_BLOCKS || k < end)) {
                    const float s256 = scale * 256.0f;
                    if constexpr (PAIRED) {
                        const int up_row = safe_row0 + n_out;
                        const float up_s256 = scales[size_t(up_row / 128) * kb + b] * 256.0f;
                        const float4 gate = fp8_quad(w + size_t(safe_row0) * k_in_sz + k);
                        const float4 up = fp8_quad(w + size_t(up_row) * k_in_sz + k);
                        #pragma unroll
                        for (int m = 0; m < ROWS; ++m) {
                            const float4 input = staged
                                ? as_type<float4>(uint4(tile[slot + m * 32]) << 16)
                                : read_quad(x + size_t(m) * k_in_sz + k);
                            acc[0][m] += accumulate_quad(0.0f, input, gate) * s256;
                            acc[1][m] += accumulate_quad(0.0f, input, up) * up_s256;
                        }
                    } else if constexpr (RPS == 1) {
                        const float4 weight = fp8_quad(w + size_t(safe_row0) * k_in_sz + k);
                        #pragma unroll
                        for (int m = 0; m < ROWS; ++m) {
                            const int rm = FULL_ROWS ? (first + m) : min(first + m, m_rows - 1);
                            const float4 input = staged
                                ? as_type<float4>(uint4(tile[slot + m * 32]) << 16)
                                : read_quad(x + size_t(rm) * k_in_sz + k);
                            acc[0][m] += accumulate_quad(0.0f, input, weight) * s256;
                        }
                    } else {
                        float4 weights[RPS];
                        #pragma unroll
                        for (int r = 0; r < RPS; ++r) {
                            const int rr = row_base + r;
                            weights[r] = rr < n_out
                                ? fp8_quad(w + size_t(rr) * k_in_sz + k)
                                : float4(0.0f);
                        }
                        #pragma unroll
                        for (int m = 0; m < ROWS; ++m) {
                            const int rm = FULL_ROWS ? (first + m) : min(first + m, m_rows - 1);
                            const float4 input = staged
                                ? as_type<float4>(uint4(tile[slot + m * 32]) << 16)
                                : read_quad(x + size_t(rm) * k_in_sz + k);
                            #pragma unroll
                            for (int r = 0; r < RPS; ++r) {
                                acc[r][m] += accumulate_quad(0.0f, input, weights[r]) * s256;
                            }
                        }
                    }
                }
            } else {
                float blk[RPS][ROWS];
                #pragma unroll
                for (int r = 0; r < RPS; ++r) {
                    #pragma unroll
                    for (int m = 0; m < ROWS; ++m) {
                        blk[r][m] = 0.0f;
                    }
                }
                for (size_t k = block + size_t(lid); k < end; k += 32) {
                    float weights[RPS];
                    #pragma unroll
                    for (int r = 0; r < RPS; ++r) {
                        const int rr = row_base + r;
                        weights[r] = rr < n_out ? decode_e4m3_f(w[size_t(rr) * k_in_sz + k]) : 0.0f;
                    }
                    #pragma unroll
                    for (int m = 0; m < ROWS; ++m) {
                        const int rm = FULL_ROWS ? (first + m) : min(first + m, m_rows - 1);
                        const float xv = float(x[size_t(rm) * k_in_sz + k]);
                        #pragma unroll
                        for (int r = 0; r < RPS; ++r) {
                            blk[r][m] += xv * weights[r];
                        }
                    }
                }
                #pragma unroll
                for (int r = 0; r < RPS; ++r) {
                    #pragma unroll
                    for (int m = 0; m < ROWS; ++m) {
                        acc[r][m] += blk[r][m] * scale;
                    }
                }
            }
        }
        if (!any_valid) return;
        if constexpr (PAIRED) {
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                const float gate = simd_sum(acc[0][m]);
                const float up = simd_sum(acc[1][m]);
                if (lid == 0) write(row_base, m, gate, up);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < RPS; ++r) {
                const int row = row_base + r;
                if (row < n_out) {
                    #pragma unroll
                    for (int m = 0; m < ROWS; ++m) {
                        if (m < count) {
                            const float total = simd_sum(acc[r][m]);
                            if (lid == 0) write(row, first + m, total);
                        }
                    }
                }
            }
        }
        }
)metal";

// The kernel defines `write`, which stores one output element. W_LANES is 0 for 1 to 8 rows, which
// share one pipeline.
inline const std::string fp8_projection_body = R"metal(
        const int m_rows = dims[0];
        const int n_out = dims[1];
        const int k_in = dims[2];
        const int kb = dims[3];
        const int lid = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int first = int(threadgroup_position_in_grid.x) * W_LANES;
        const int group = int(threadgroup_position_in_grid.y);
        constexpr int tile_rows = W_LANES ? W_LANES : 8;
        threadgroup ushort4 tile[VECTOR && tile_rows >= 4 && metal::is_same_v<T, bfloat16_t> ? 2 * tile_rows * 32 : 1];
        if constexpr (W_LANES != 0) {
            fp8_rows<W_LANES, SG, RPS, VECTOR, FULL_BLOCKS, FULL_ROWS, T>(
                x, w, scales, tile, m_rows, n_out, k_in, kb, first, group, lid, sg, write);
        } else {
            const int count = m_rows;
            )metal" + select_unrolled(1, 8, "fp8_rows", ", SG, RPS, VECTOR, FULL_BLOCKS, true, T",
                                      "x, w, scales, tile, m_rows, n_out, k_in, kb, 0, group, lid, sg, write") + R"metal(
        }
        )metal";

inline std::vector<Array> fp8_block_project_metal(const Array& x, const Array& w_u8,
                                                  const Array& scale_inv, mx::Dtype out_dtype,
                                                  int parts, int split) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_fp8_block_linear", {"x", "w", "scales", "dims"}, {"y"},
        R"metal(
        const int width = dims[4];
        const auto write = [&](int row, int m, float total) {
            const size_t offset = PACKED
                ? (size_t(row / width) * size_t(dims[0]) + size_t(m)) * size_t(width) + size_t(row % width)
                : size_t(m) * size_t(dims[1]) + size_t(row);
            y[offset] = static_cast<OUT_T>(total);
        };
        )metal" + fp8_projection_body, fp8_rows_header, true);
    static const auto split_kernel = vf::metal_kernel(
        "vf_bailing_fp8_block_split2", {"x", "w", "scales", "dims"}, {"y0", "y1"},
        R"metal(
        const int width = dims[4];
        const auto write = [&](int row, int m, float total) {
            if (row < width) {
                y0[size_t(m) * size_t(width) + size_t(row)] = static_cast<OUT_T>(total);
            } else {
                y1[size_t(m) * size_t(dims[1] - width) + size_t(row - width)] = static_cast<OUT_T>(total);
            }
        };
        )metal" + fp8_projection_body, fp8_rows_header, true);

    const int m_rows = x.shape(0);
    const int k_in = x.shape(1);
    const int n_out = w_u8.shape(0);
    const int kb = scale_inv.shape(1);
    if (m_rows < 0 || k_in <= 0 || n_out <= 0) {
        throw std::invalid_argument("invalid FP8 linear shape");
    }
    if (w_u8.shape(1) != k_in) {
        throw std::invalid_argument("FP8 linear K dimension mismatch");
    }
    const int64_t expected_scale_rows = (static_cast<int64_t>(n_out) + 127) / 128;
    const int64_t expected_scale_cols = (static_cast<int64_t>(k_in) + 127) / 128;
    if (scale_inv.shape(0) != expected_scale_rows || kb != expected_scale_cols) {
        throw std::invalid_argument("FP8 scale_inv shape does not match [ceil(M/128), ceil(K/128)]");
    }

    const int width = split != 0 ? split : n_out / parts;
    const std::vector<mx::Shape> shapes = split != 0
        ? std::vector<mx::Shape>{{m_rows, width}, {m_rows, n_out - width}}
        : std::vector<mx::Shape>{parts == 1 ? mx::Shape{m_rows, n_out}
                                           : mx::Shape{parts, m_rows, width}};
    if (m_rows == 0) {
        std::vector<Array> empty;
        empty.reserve(shapes.size());
        for (const auto& s : shapes) empty.push_back(mx::zeros(s, out_dtype));
        return empty;
    }

    const int lanes = std::clamp(m_rows, 1, 16);
    const bool vector = (k_in % 4 == 0) && (k_in >= 8);
    // Wider groups reuse each loaded tile across eight simdgroups on large projections.
    const int wide_sg = vector && x.dtype() == mx::bfloat16 && n_out >= 8 * kFp8BlockSize ? 8 : 4;
    const int sg = lanes >= 4 ? wide_sg : 4;
    const bool gpu_active = mx::default_device() == mx::Device::gpu;
    const bool use_two_row = gpu_active && fp8_linear_two_row_enabled() && lanes <= 8 && n_out >= 2;
    const int rps = use_two_row ? 2 : 1;
    if (use_two_row) {
        fp8_linear_two_row_hits.fetch_add(1, std::memory_order_relaxed);
    }
    const int rows_per_tg = sg * rps;
    const int64_t grid_x = 32LL * ((static_cast<int64_t>(m_rows) + lanes - 1) / lanes);
    const int64_t grid_y = ((static_cast<int64_t>(n_out) + rows_per_tg - 1) / rows_per_tg) * sg;
    if (grid_x > INT32_MAX || grid_y > INT32_MAX) {
        throw std::invalid_argument("FP8 linear grid exceeds int32 range");
    }
    const int32_t dims[] = {m_rows, n_out, k_in, kb, width};
    const auto& project = split != 0 ? split_kernel : kernel;
    return project({x, w_u8, scale_inv, Array(dims, {5}, mx::int32)}, shapes,
                   std::vector<mx::Dtype>(shapes.size(), out_dtype),
                   {static_cast<int>(grid_x), static_cast<int>(grid_y), 1}, {32, sg, 1},
                   {{"T", x.dtype()}, {"OUT_T", out_dtype}, {"SG", wide_sg}, {"RPS", rps},
                    {"W_LANES", lanes <= 8 ? 0 : lanes}, {"VECTOR", vector}, {"FULL_BLOCKS", k_in % 128 == 0},
                    {"FULL_ROWS", m_rows % lanes == 0}, {"PACKED", parts != 1}},
                   std::nullopt, false, mx::Device::gpu);
}

inline Array fp8_block_linear_metal(const Array& x, const Array& w_u8, const Array& scale_inv,
                                    mx::Dtype out_dtype = mx::bfloat16, int parts = 1) {
    return fp8_block_project_metal(x, w_u8, scale_inv, out_dtype, parts, 0)[0];
}

inline constexpr char bailing_clip_swiglu_source[] = R"metal(
        inline bfloat16_t vf_bailing_clip_swiglu(float gate, float up, float limit) {
            #pragma clang fp contract(off)
            float act = gate * vf_bailing_sigmoid_f32(gate);
            if (limit > 0.0f) {
                act = metal::isnan(act) ? act : (act > limit ? limit : act);
                up = metal::isnan(up) ? up : (up < -limit ? -limit : (up > limit ? limit : up));
            }
            return bfloat16_t(act * up);
        }
)metal";

inline std::array<Array, 2> fp8_block_split2_metal(const Array& x, const Array& w_u8,
                                                  const Array& scale_inv, int first_width) {
    if (first_width <= 0 || first_width >= w_u8.shape(0) || first_width % kFp8BlockSize != 0) {
        throw std::invalid_argument("FP8 split must start on a scale block boundary");
    }
    auto out = fp8_block_project_metal(x, w_u8, scale_inv, mx::bfloat16, 1, first_width);
    return {std::move(out[0]), std::move(out[1])};
}

inline constexpr int fp8_max_bucket_experts = 2048;

struct Fp8ExpertTiles {
    Array sorted_slots;
    Array table;  // Tile count followed by triples of expert, offset and row count.
    int rows;
};

inline std::optional<Fp8ExpertTiles> pack_fp8_expert_tiles(const Array& expert_ids, int experts,
                                                        int tile_rows_override = 0) {
    if (expert_ids.shape(0) <= 1 || experts <= 0 || experts > fp8_max_bucket_experts ||
        expert_ids.size() == 0) {
        return std::nullopt;
    }
    if (mx::default_device() != mx::Device::gpu) {
        return std::nullopt;
    }
    const size_t routes_sz = expert_ids.size();
    const bool small_route = routes_sz < 2 * size_t(experts);
    const bool small_tiles_ok = fp8_small_tiles_enabled();
    if (small_route && !small_tiles_ok) {
        return std::nullopt;
    }
    const int routes = static_cast<int>(routes_sz);
    // Four rows keep register use low and share one pipeline across W=2..4.
    // Long, dense groups amortize an eight-row tile.
    const int rows = tile_rows_override > 0 ? tile_rows_override : (routes / experts >= 16 ? 8 : 4);
    const int max_tiles = std::min(routes, (routes + (rows - 1) * std::min(routes, experts)) / rows);
    const bool use_small_kernel = small_tiles_ok && routes <= 256;
    if (use_small_kernel || small_route) {
        fp8_expert_small_tiles_hits.fetch_add(1, std::memory_order_relaxed);
    }

    if (use_small_kernel) {
        static const auto small_kernel = vf::metal_kernel(
            "vf_bailing_moe_pack_tiles_small", {"ids", "n_routes", "n_experts"}, {"sorted", "table"},
            R"metal(
        const uint tid = thread_position_in_threadgroup.x;
        const uint lid = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        constexpr uint NUM_SG = THREADS / 32u;
        threadgroup uint keys[THREADS];
        threadgroup uint sorted_keys[THREADS];
        threadgroup uint sg_totals[NUM_SG];

        if (tid < uint(n_routes)) {
            const uint eid = ids[tid];
            keys[tid] = eid < uint(n_experts) ? ((eid << 8) | tid) : (0xFFFF00u | tid);
        }
        sorted_keys[tid] = 0xFFFFFFFFu;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < uint(n_routes)) {
            const uint my_key = keys[tid];
            if (my_key < 0xFFFF00u) {
                uint pos = 0u;
                for (uint j = 0u; j < uint(n_routes); ++j) {
                    pos += uint(keys[j] < my_key);
                }
                sorted_keys[pos] = my_key;
                sorted[pos] = tid;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sk = sorted_keys[tid];
        const bool valid = tid < uint(n_routes) && sk < 0xFFFF00u;
        const uint my_eid = sk >> 8;
        bool is_tile_start = false;
        uint tile_count = 0u;
        if (valid) {
            uint lo = 0u;
            uint hi = tid;
            while (lo < hi) {
                const uint mid = (lo + hi) >> 1;
                if ((sorted_keys[mid] >> 8) < my_eid) {
                    lo = mid + 1u;
                } else {
                    hi = mid;
                }
            }
            if (((tid - lo) % uint(TILE_ROWS)) == 0u) {
                is_tile_start = true;
                tile_count = 1u;
                while (tile_count < uint(TILE_ROWS) &&
                       (tid + tile_count) < uint(n_routes) &&
                       sorted_keys[tid + tile_count] < 0xFFFF00u &&
                       (sorted_keys[tid + tile_count] >> 8) == my_eid) {
                    ++tile_count;
                }
            }
        }

        const uint tile_flag = uint(is_tile_start);
        const uint in_sg = simd_prefix_exclusive_sum(tile_flag);
        if (lid == 31u) {
            sg_totals[sg] = in_sg + tile_flag;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_off = 0u;
        uint total_tiles = 0u;
        #pragma unroll
        for (uint s = 0u; s < NUM_SG; ++s) {
            if (s < sg) {
                sg_off += sg_totals[s];
            }
            total_tiles += sg_totals[s];
        }
        if (is_tile_start) {
            const uint write = 1u + 3u * (sg_off + in_sg);
            table[write] = my_eid;
            table[write + 1u] = tid;
            table[write + 2u] = tile_count;
        }
        if (tid == 0u) {
            table[0] = total_tiles;
        }
        )metal");
        const int threads = routes <= 64 ? 64 : 256;
        auto arrays = small_kernel({mx::astype(expert_ids, mx::uint32), Array(routes), Array(experts)},
                                   {{routes}, {1 + 3 * max_tiles}}, {mx::uint32, mx::uint32},
                                   {threads, 1, 1}, {threads, 1, 1},
                                   {{"THREADS", threads}, {"TILE_ROWS", rows}},
                                   std::nullopt, false, {});
        return Fp8ExpertTiles{std::move(arrays[0]), std::move(arrays[1]), rows};
    }

    static const auto kernel = vf::metal_kernel(
        "vf_bailing_moe_pack_tiles", {"ids", "n_routes", "n_experts"}, {"sorted", "table"},
        R"metal(
        const uint lane = thread_position_in_threadgroup.x;
        const uint lid = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        threadgroup atomic_uint buckets[BUCKETS];
        threadgroup uint sg_route_totals[8];
        threadgroup uint sg_tile_totals[8];
        for (uint expert = lane; expert < uint(n_experts); expert += THREADS) {
            atomic_store_explicit(&buckets[expert], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint slot = lane; slot < uint(n_routes); slot += THREADS) {
            const uint eid = ids[slot];
            if (eid < uint(n_experts)) {
                atomic_fetch_add_explicit(&buckets[eid], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint running_start = 0u;
        uint running_tile = 0u;
        for (uint base = 0u; base < uint(n_experts); base += THREADS) {
            const uint expert = base + lane;
            const uint count = expert < uint(n_experts)
                ? atomic_load_explicit(&buckets[expert], memory_order_relaxed)
                : 0u;
            const uint n_tiles = (count + uint(TILE_ROWS) - 1u) / uint(TILE_ROWS);

            const uint route_in_sg = simd_prefix_exclusive_sum(count);
            const uint tile_in_sg = simd_prefix_exclusive_sum(n_tiles);
            if (lid == 31u) {
                sg_route_totals[sg] = route_in_sg + count;
                sg_tile_totals[sg] = tile_in_sg + n_tiles;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint sg_route_off = 0u;
            uint sg_tile_off = 0u;
            uint pass_routes = 0u;
            uint pass_tiles = 0u;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
                if (s < sg) {
                    sg_route_off += sg_route_totals[s];
                    sg_tile_off += sg_tile_totals[s];
                }
                pass_routes += sg_route_totals[s];
                pass_tiles += sg_tile_totals[s];
            }
            const uint start = running_start + sg_route_off + route_in_sg;
            const uint tile_base = running_tile + sg_tile_off + tile_in_sg;

            if (expert < uint(n_experts)) {
                atomic_store_explicit(&buckets[expert], start, memory_order_relaxed);
                for (uint t = 0u; t < n_tiles; ++t) {
                    const uint row = t * uint(TILE_ROWS);
                    const uint write = 1u + 3u * (tile_base + t);
                    table[write] = expert;
                    table[write + 1u] = start + row;
                    table[write + 2u] = min(uint(TILE_ROWS), count - row);
                }
            }
            running_start += pass_routes;
            running_tile += pass_tiles;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u) {
            table[0] = running_tile;
        }
        for (uint slot = lane; slot < uint(n_routes); slot += THREADS) {
            const uint eid = ids[slot];
            if (eid < uint(n_experts)) {
                const uint pos = atomic_fetch_add_explicit(&buckets[eid], 1u, memory_order_relaxed);
                sorted[pos] = slot;
            }
        }
        )metal");
    const int threads = 256;
    const int buckets = static_cast<int>(std::bit_ceil(static_cast<uint32_t>(experts)));
    auto arrays = kernel({mx::astype(expert_ids, mx::uint32), Array(routes), Array(experts)},
                         {{routes}, {1 + 3 * max_tiles}}, {mx::uint32, mx::uint32},
                         {threads, 1, 1}, {threads, 1, 1},
                         {{"BUCKETS", buckets}, {"THREADS", threads},
                          {"TILE_ROWS", rows}},
                         std::nullopt, false, {});
    return Fp8ExpertTiles{std::move(arrays[0]), std::move(arrays[1]), rows};
}

// Stage one activation tile and one FP8 weight tile at a time. Gate and up
// share both the activation tile and the weight scratch.
inline Array fp8_expert_project_matrix(const Array& x, const Array& w, const Array& scales,
                                       const Array& expert_ids, const Fp8ExpertTiles& tiles,
                                       const Array* up, const Array* up_scales, float limit,
                                       bool nax = false) {
    const auto make_kernel = [](bool use_nax) {
        const char* header = use_nax
            ? "#define VF_FP8_MOE_NAX\n#include <metal_tensor>\n"
              "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
            : "#include <metal_simdgroup_matrix>\n";
        return vf::metal_kernel(
            use_nax ? "vf_bailing_fp8_expert_nax" : "vf_bailing_fp8_expert_matrix",
            {"x", "gate", "gs", "sorted", "table", "up", "us", "dims", "limit"}, {"y"},
            R"metal(
        constexpr int BN = 64;
        constexpr int BK = 64;
        constexpr int THREADS = 128;
        // Split the full tile across rows and columns. Short tiles keep
        // all four simdgroups on a single row strip and reuse each weight fragment.
        #ifdef VF_FP8_MOE_NAX
        constexpr bool DENSE = false;
        constexpr int STRIP = 16;
        constexpr int STRIDE = BK;
        #else
        constexpr bool DENSE = BM == 32;
        constexpr int STRIP = DENSE ? 16 : 8;
        constexpr int STRIDE = BK + 8;
        #endif
        constexpr int STRIPS = BM / STRIP;
        constexpr int ACC_M = DENSE ? 2 : STRIPS;
        constexpr int ACC_N = DENSE ? 4 : 2;
        const uint block_n = threadgroup_position_in_grid.y;
        const uint job = threadgroup_position_in_grid.x;
        if (job >= table[0]) return;
        const uint eid = table[1 + 3 * job];
        const uint start = table[2 + 3 * job];
        const uint count = table[3 + 3 * job];
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint sg_m = DENSE ? (sg / 2) * STRIP : 0;
        const uint sg_n = DENSE ? (sg % 2) * 32 : sg * 16;
        const uint strips = (count + STRIP - 1) / STRIP;
        const uint input_rows = DENSE ? BM : strips * STRIP;
        const uint n_out = dims[0];
        const uint k_in = dims[1];
        const uint n_base = block_n * BN;
        const uint mb = dims[2];
        const uint kb = dims[3];

        union alignas(8) Scratch {
            bfloat inputs[BM + BN][STRIDE];
            float totals[FUSED ? 2 : 1][STRIP * BN];
        };
        threadgroup Scratch scratch;
        threadgroup uint tg_slots[BM];
        threadgroup size_t tg_x_base[BM];
        if (tid < input_rows) {
            const uint slot = sorted[start + min(tid, count - 1)];
            tg_slots[tid] = slot;
            tg_x_base[tid] = size_t(X_RANK == 3 ? slot : slot / TOP_K) * k_in;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #ifdef VF_FP8_MOE_NAX
        using Extents = metal::dextents<int32_t, 2>;
        using Strides = metal::array<int32_t, 2>;
        using SharedTile = metal::tensor<threadgroup bfloat, Extents, metal::tensor_inline>;
        using SharedOutput = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;
        SharedTile inputs(&scratch.inputs[0][0], Extents(BK, BM + BN), Strides{1, STRIDE});
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            STRIP, 16, BK, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
        using Tile = decltype(inputs.template slice<BK, 16>(0, 0));
        auto g0 = op.template get_destination_cooperative_tensor<Tile, Tile, float>();
        auto g1 = op.template get_destination_cooperative_tensor<Tile, Tile, float>();
        auto u0 = op.template get_destination_cooperative_tensor<Tile, Tile, float>();
        auto u1 = op.template get_destination_cooperative_tensor<Tile, Tile, float>();
        #pragma unroll
        for (uint16_t i = 0; i < g0.get_capacity(); ++i) {
            g0[i] = 0.0f;
            if constexpr (STRIPS > 1) g1[i] = 0.0f;
            if constexpr (FUSED) {
                u0[i] = 0.0f;
                if constexpr (STRIPS > 1) u1[i] = 0.0f;
            }
        }
        #else
        simdgroup_float8x8 acc[FUSED ? 2 : 1][ACC_M][ACC_N];
        #pragma unroll
        for (uint p = 0; p < (FUSED ? 2u : 1u); ++p) {
            #pragma unroll
            for (uint i = 0; i < ACC_M; ++i) {
                #pragma unroll
                for (uint j = 0; j < ACC_N; ++j) {
                    acc[p][i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }
            }
        }

        #endif

        const size_t weight_base = size_t(eid) * n_out * k_in;
        const size_t scale_base = (size_t(eid) * mb + n_base / 128) * kb;
        for (uint k_base = 0; k_base < k_in; k_base += BK) {
            // Each thread loads four adjacent activation elements at once.
            for (uint q = tid; q < input_rows * BK / 4; q += THREADS) {
                const uint row = q / (BK / 4);
                const uint col = (q % (BK / 4)) * 4;
                const auto* src = x + tg_x_base[row] + k_base + col;
                *reinterpret_cast<threadgroup bfloat4*>(&scratch.inputs[row][col]) =
                    *reinterpret_cast<device const bfloat4*>(src);
            }
            #pragma unroll
            for (uint p = 0; p < (FUSED ? 2u : 1u); ++p) {
                device const uint8_t* weight = p == 0 ? gate : up;
                // A 64 by 64 tile sits inside one 128 by 128 FP8 scale block.
                const size_t scale_index = scale_base + k_base / 128;
                const float scale = (p == 0 ? gs[scale_index] : us[scale_index]) * 256.0f;
                for (uint q = tid; q < BN * BK / 4; q += THREADS) {
                    const uint row = q / (BK / 4);
                    const uint col = (q % (BK / 4)) * 4;
                    const uint n = n_base + row;
                    const float4 decoded = n < n_out
                        ? fp8_quad(weight + weight_base + size_t(n) * k_in + k_base + col) * scale
                        : float4(0.0f);
                    *reinterpret_cast<threadgroup bfloat4*>(&scratch.inputs[BM + row][col]) = bfloat4(decoded);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #ifdef VF_FP8_MOE_NAX
                auto b = inputs.template slice<BK, 16>(0, BM + sg_n);
                auto a0 = inputs.template slice<BK, 16>(0, 0);
                if (p == 0) {
                    op.run(a0, b, g0);
                    if constexpr (STRIPS > 1) {
                        if (strips > 1) {
                            auto a1 = inputs.template slice<BK, 16>(0, STRIP);
                            op.run(a1, b, g1);
                        }
                    }
                } else if constexpr (FUSED) {
                    op.run(a0, b, u0);
                    if constexpr (STRIPS > 1) {
                        if (strips > 1) {
                            auto a1 = inputs.template slice<BK, 16>(0, STRIP);
                            op.run(a1, b, u1);
                        }
                    }
                }
                #else
                #pragma unroll
                for (uint k = 0; k < BK; k += 8) {
                    if constexpr (DENSE) {
                        simdgroup_matrix<bfloat, 8, 8> lhs[2];
                        simdgroup_load(lhs[0], &scratch.inputs[sg_m][k], STRIDE);
                        simdgroup_load(lhs[1], &scratch.inputs[sg_m + 8][k], STRIDE);
                        #pragma unroll
                        for (uint j = 0; j < ACC_N; ++j) {
                            simdgroup_matrix<bfloat, 8, 8> rhs;
                            simdgroup_load(rhs, &scratch.inputs[BM + sg_n + j * 8][k],
                                           STRIDE, ulong2(0), true);
                            simdgroup_multiply_accumulate(acc[p][0][j], lhs[0], rhs, acc[p][0][j]);
                            simdgroup_multiply_accumulate(acc[p][1][j], lhs[1], rhs, acc[p][1][j]);
                        }
                    } else {
                        simdgroup_matrix<bfloat, 8, 8> rhs[2];
                        simdgroup_load(rhs[0], &scratch.inputs[BM + sg_n][k], STRIDE, ulong2(0), true);
                        simdgroup_load(rhs[1], &scratch.inputs[BM + sg_n + 8][k], STRIDE, ulong2(0), true);
                        #pragma unroll
                        for (uint i = 0; i < ACC_M; ++i) {
                            if (i < strips) {
                                simdgroup_matrix<bfloat, 8, 8> lhs;
                                simdgroup_load(lhs, &scratch.inputs[i * STRIP][k], STRIDE);
                                simdgroup_multiply_accumulate(acc[p][i][0], lhs, rhs[0], acc[p][i][0]);
                                simdgroup_multiply_accumulate(acc[p][i][1], lhs, rhs[1], acc[p][i][1]);
                            }
                        }
                    }
                }
                #endif
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        #pragma unroll
        for (uint strip = 0; strip < STRIPS; ++strip) {
            if (strip >= strips) break;
            #ifdef VF_FP8_MOE_NAX
            SharedOutput g(scratch.totals[0] + sg_n, Extents(16, STRIP), Strides{1, BN});
            if (strip == 0) g0.store(g);
            else if constexpr (STRIPS > 1) g1.store(g);
            if constexpr (FUSED) {
                SharedOutput u(scratch.totals[1] + sg_n, Extents(16, STRIP), Strides{1, BN});
                if (strip == 0) u0.store(u);
                else if constexpr (STRIPS > 1) u1.store(u);
            }
            #else
            if (!DENSE || sg_m / STRIP == strip) {
                #pragma unroll
                for (uint p = 0; p < (FUSED ? 2u : 1u); ++p) {
                    #pragma unroll
                    for (uint i = 0; i < (DENSE ? 2u : 1u); ++i) {
                        #pragma unroll
                        for (uint j = 0; j < ACC_N; ++j) {
                            simdgroup_store(acc[p][DENSE ? i : strip][j],
                                            scratch.totals[p] + i * 8 * BN + sg_n + j * 8, BN);
                        }
                    }
                }
            }
            #endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint first = strip * STRIP;
            for (uint i = tid; i < min(uint(STRIP), count - first) * BN; i += THREADS) {
                const uint n = n_base + i % BN;
                if (n >= n_out) continue;
                float result = scratch.totals[0][i];
                if constexpr (FUSED) {
                    const float g = float(bfloat(result));
                    float u = float(bfloat(scratch.totals[1][i]));
                    const float z = 1.0f / (1.0f + metal::precise::exp(abs(g)));
                    float act = g * (g < 0.0f ? z : 1.0f - z);
                    if (limit > 0.0f) {
                        if (!metal::isnan(act)) act = min(act, limit);
                        if (!metal::isnan(u)) u = clamp(u, -limit, limit);
                    }
                    result = act * u;
                }
                y[size_t(tg_slots[first + i / BN]) * n_out + n] = bfloat(result);
            }
            if (strip + 1 < strips) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
            )metal", header + fp8_projection_header);
    };
    static const auto simd_kernel = make_kernel(false);
    static const auto nax_kernel = make_kernel(true);
    const auto& kernel = nax ? nax_kernel : simd_kernel;
    constexpr int threads = 128;
    const int m = expert_ids.shape(0);
    const int top_k = expert_ids.shape(1);
    const int n = w.shape(1);
    const int32_t dims[] = {n, w.shape(2), scales.shape(1), scales.shape(2)};
    const int jobs = (tiles.table.shape(0) - 1) / 3;
    // Visit adjacent route tiles of each expert together to reuse the weight block.
    return kernel({x, w, scales, tiles.sorted_slots, tiles.table, up ? *up : w,
                   up_scales ? *up_scales : scales, Array(dims, {4}, mx::int32), Array(limit)},
                  {{m, top_k, n}}, {mx::bfloat16}, {threads * jobs, (n + 63) / 64, 1}, {threads, 1, 1},
                  {{"BM", tiles.rows}, {"X_RANK", static_cast<int>(x.ndim())},
                   {"TOP_K", top_k}, {"FUSED", up != nullptr}},
                  std::nullopt, false, {})[0];
}

inline Array fp8_expert_project_tiled(const Array& x, const Array& w, const Array& scales,
                                      const Array& expert_ids, const std::optional<Fp8ExpertTiles>& tiles,
                                      mx::Dtype out_dtype, const Array* up = nullptr,
                                      const Array* up_scales = nullptr, float limit = 0.0f) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_fp8_expert_project",
        {"x", "gate", "gs", "expert_ids", "sorted", "table", "up", "us", "dims", "limit"}, {"y"},
        R"metal(
        const int n_out = dims[0];
        const int k_in = dims[1];
        const int mb = dims[2];
        const int kb = dims[3];
        const bool tiled = dims[4] != 0;
        const int lid = int(thread_index_in_simdgroup);
        const uint job = tiled ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
        const uint row_group = tiled ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
        const int row = int(row_group) * SG + int(simdgroup_index_in_threadgroup);
        uint eid;
        uint start = job;
        uint count = 1;
        if (tiled) {
            if (job >= table[0]) return;
            eid = table[1 + job * 3];
            start = table[2 + job * 3];
            count = table[3 + job * 3];
        } else {
            eid = expert_ids[job];
        }

        threadgroup uint tg_slots[LANES];
        threadgroup size_t tg_x_base[LANES];
        if (tiled) {
            if (simdgroup_index_in_threadgroup == 0 && lid < LANES) {
                // Pad the last tile so the dot product can unroll without row branches.
                const uint slot = sorted[start + min(uint(lid), count - 1)];
                tg_slots[lid] = slot;
                tg_x_base[lid] = size_t(X_RANK == 3 ? slot : slot / TOP_K) * k_in;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row >= n_out) return;
        const size_t direct_base = tiled ? 0 : size_t(X_RANK == 3 ? job : job / TOP_K) * k_in;
        const size_t w_base = (size_t(eid) * n_out + row) * k_in;
        const size_t s_base = (size_t(eid) * mb + row / 128) * kb;
        const auto run = [&](auto lane_tag) {
            constexpr uint ACTIVE = decltype(lane_tag)::value;
            size_t x_base[ACTIVE];
            #pragma unroll
            for (uint m = 0; m < ACTIVE; ++m) {
                x_base[m] = tiled ? tg_x_base[m] : direct_base;
            }
            float g_acc[ACTIVE] = {};
            float u_acc[FUSED ? ACTIVE : 1] = {};
            for (int b = 0; b < kb; ++b) {
                const int block = b * 128;
                const int end = min(block + 128, k_in);
                const float g_scale = gs[s_base + b];
                const float u_scale = FUSED ? us[s_base + b] : 0.0f;
                if constexpr (VECTOR) {
                    const int k = block + lid * 4;
                    if (FULL_BLOCKS || k < end) {
                        const float g_s256 = g_scale * 256.0f;
                        const float u_s256 = u_scale * 256.0f;
                        const float4 g_w = fp8_quad(gate + w_base + k);
                        const float4 u_w = FUSED ? fp8_quad(up + w_base + k) : float4(0.0f);
                        #pragma unroll
                        for (uint m = 0; m < ACTIVE; ++m) {
                            const float4 value = read_quad(x + x_base[m] + k);
                            g_acc[m] += accumulate_quad(0.0f, value, g_w) * g_s256;
                            if constexpr (FUSED) {
                                u_acc[m] += accumulate_quad(0.0f, value, u_w) * u_s256;
                            }
                        }
                    }
                } else {
                    float g_blk[ACTIVE] = {};
                    float u_blk[FUSED ? ACTIVE : 1] = {};
                    for (int k = block + lid; k < end; k += 32) {
                        const float g_w = decode_e4m3_f(gate[w_base + k]);
                        const float u_w = FUSED ? decode_e4m3_f(up[w_base + k]) : 0.0f;
                        #pragma unroll
                        for (uint m = 0; m < ACTIVE; ++m) {
                            if (m >= count) break;
                            const float value = float(x[x_base[m] + k]);
                            g_blk[m] += value * g_w;
                            if constexpr (FUSED) u_blk[m] += value * u_w;
                        }
                    }
                    #pragma unroll
                    for (uint m = 0; m < ACTIVE; ++m) {
                        if (m >= count) break;
                        g_acc[m] += g_blk[m] * g_scale;
                        if constexpr (FUSED) u_acc[m] += u_blk[m] * u_scale;
                    }
                }
            }

            #pragma unroll
            for (uint m = 0; m < ACTIVE; ++m) {
                if (m >= count) break;
                const float g_total = simd_sum(g_acc[m]);
                float u_total = 0.0f;
                if constexpr (FUSED) {
                    u_total = simd_sum(u_acc[m]);
                }
                if (lid == 0) {
                    float result = g_total;
                    if constexpr (FUSED) {
                        // Match the separate BF16 projections before the activation.
                        const float g = float(bfloat16_t(g_total));
                        float u = float(bfloat16_t(u_total));
                        const float z = 1.0f / (1.0f + metal::precise::exp(abs(g)));
                        float act = g * (g < 0.0f ? z : 1.0f - z);
                        if (limit > 0.0f) {
                            if (!metal::isnan(act)) act = min(act, limit);
                            if (!metal::isnan(u)) u = clamp(u, -limit, limit);
                        }
                        result = act * u;
                    }
                    const uint slot = tiled ? tg_slots[m] : job;
                    y[size_t(slot) * n_out + row] = static_cast<OUT_T>(result);
                }
            }
        };
        if (count == 1u) {
            run(metal::integral_constant<uint, 1u>{});
            return;
        }
        if constexpr (LANES > 2) {
            if (count == 2u) {
                run(metal::integral_constant<uint, 2u>{});
                return;
            }
        }
        run(metal::integral_constant<uint, uint(LANES)>{});
        )metal", fp8_projection_header, true);
    const int m = expert_ids.shape(0);
    const int top_k = expert_ids.shape(1);
    const int n = w.shape(1);
    const int k = w.shape(2);
    if (m == 0 || top_k == 0) {
        return mx::zeros({m, top_k, n}, out_dtype);
    }
    const int32_t dims[] = {n, k, scales.shape(1), scales.shape(2), tiles ? 1 : 0};
    const Array ids = mx::astype(expert_ids, mx::uint32);
    const int jobs = tiles ? (tiles->table.shape(0) - 1) / 3 : m * top_k;
    constexpr int sg = 4;
    const int groups = (n + sg - 1) / sg;
    // Visit the output rows of each tile together to reuse its input rows in cache.
    const auto grid = tiles ? std::tuple{32 * groups, jobs * sg, 1}
                            : std::tuple{32 * jobs, groups * sg, 1};
    return kernel({x, w, scales, ids, tiles ? tiles->sorted_slots : ids, tiles ? tiles->table : ids,
                   up ? *up : w, up_scales ? *up_scales : scales, Array(dims, {5}, mx::int32), Array(limit)},
                  {{m, top_k, n}}, {out_dtype}, grid, {32, sg, 1},
                  {{"OUT_T", out_dtype}, {"SG", sg}, {"X_RANK", static_cast<int>(x.ndim())}, {"TOP_K", top_k},
                   {"VECTOR", k % 4 == 0}, {"FULL_BLOCKS", k % 128 == 0}, {"FUSED", up != nullptr},
                   {"LANES", tiles ? tiles->rows : 4}},
                  std::nullopt, false, mx::Device::gpu)[0];
}

inline Array fp8_expert_bank_project_metal(const Array& x, const Array& w, const Array& scales,
                                           const Array& expert_ids, mx::Dtype out_dtype = mx::bfloat16) {
    return fp8_expert_project_tiled(x, w, scales, expert_ids,
                                    pack_fp8_expert_tiles(expert_ids, w.shape(0)), out_dtype);
}

inline Array fp8_expert_bank_gate_up_swiglu_metal(const Array& x, const Array& gate,
                                                 const Array& gate_scales, const Array& up,
                                                 const Array& up_scales, const Array& expert_ids,
                                                 float limit,
                                                 const std::optional<Fp8ExpertTiles>& tiles) {
    if (gate.shape() != up.shape() || gate_scales.shape() != up_scales.shape()) {
        throw std::invalid_argument("FP8 expert gate and up shapes do not match");
    }
    return fp8_expert_project_tiled(x, gate, gate_scales, expert_ids, tiles, mx::bfloat16,
                                    &up, &up_scales, limit);
}

inline Array dequantize_fp8_block_128_bf16_metal(const Array& w, const Array& scales) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_fp8_dequant_bf16", {"w", "scales", "dims"}, {"out"},
        R"metal(
        const uint col = thread_position_in_grid.x * 4;
        const uint row = thread_position_in_grid.y;
        const uint n = uint(dims[0]);
        const uint k = uint(dims[1]);
        const uint kb = uint(dims[2]);
        if (row >= n || col >= k) return;
        const size_t base = size_t(row) * k + col;
        const float scale = scales[size_t(row / 128) * kb + col / 128];
        if (k % 4 == 0) {
            const float4 values = fp8_quad(w + base) * (scale * 256.0f);
            const ushort4 words = ushort4(as_type<ushort>(bfloat16_t(values.x)),
                                          as_type<ushort>(bfloat16_t(values.y)),
                                          as_type<ushort>(bfloat16_t(values.z)),
                                          as_type<ushort>(bfloat16_t(values.w)));
            reinterpret_cast<device ushort4*>(out + base)[0] = words;
        } else {
            for (uint i = 0; i < min(4u, k - col); ++i) {
                out[base + i] = bfloat16_t(decode_e4m3_f(w[base + i]) * scale);
            }
        }
        )metal", fp8_projection_header, true);
    const int n = w.shape(0);
    const int k = w.shape(1);
    const int quads = (k + 3) / 4;
    const int tg_x = std::min(32, quads);
    const int tg_y = std::min(4, n);
    const int32_t dims[] = {n, k, scales.shape(1)};
    return kernel({w, scales, Array(dims, {3}, mx::int32)}, {{n, k}}, {mx::bfloat16},
                  {quads, n, 1}, {tg_x, tg_y, 1}, {}, std::nullopt, false, {})[0];
}

inline constexpr size_t fp8_prefill_budget = 256u * 1024 * 1024;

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
        if (out_dim == 0) return 0;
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

inline const std::string dense_rows_header = fp8_projection_header + R"metal(
        template <int ROWS, bool VECTOR, bool FULL_ROWS, typename X, typename W, typename OUT_T>
        inline void dense_rows(X x, W w_row, device OUT_T* y, int m_rows, int n_out, int k_in,
                               int first, int row, int lid) {
        const int count = FULL_ROWS ? ROWS : min(ROWS, m_rows - first);
        const size_t k_in_sz = size_t(k_in);
        float acc[ROWS] = {};
        if constexpr (VECTOR) {
            for (size_t k = size_t(lid) * 4; k < k_in_sz; k += 128) {
                const float4 weight = read_quad(w_row + k);
                #pragma unroll
                for (int m = 0; m < ROWS; ++m) {
                    const int rm = FULL_ROWS ? (first + m) : min(first + m, m_rows - 1);
                    acc[m] = accumulate_quad(acc[m], read_quad(x + size_t(rm) * k_in_sz + k), weight);
                }
            }
        } else {
            for (size_t k = size_t(lid); k < k_in_sz; k += 32) {
                const float weight = float(w_row[k]);
                #pragma unroll
                for (int m = 0; m < ROWS; ++m) {
                    const int rm = FULL_ROWS ? (first + m) : min(first + m, m_rows - 1);
                    acc[m] += float(x[size_t(rm) * k_in_sz + k]) * weight;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < ROWS; ++m) {
            if (m < count) {
                const float total = simd_sum(acc[m]);
                if (lid == 0) y[size_t(first + m) * size_t(n_out) + size_t(row)] = static_cast<OUT_T>(total);
            }
        }
        }
)metal";

// Row-exact dense spine linear projection with 0-ULP parity across row counts
// by keeping identical per-row FP32 reduction order for every row. W_LANES is 0 for
// 1 to 8 rows, which share one pipeline.
inline Array dense_linear_exact_metal(const Array& x, const Array& w,
                                      mx::Dtype out_dtype = mx::bfloat16) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_dense_linear_exact", {"x", "w", "dims"}, {"y"},
        R"metal(
        const int n_out = dims[0];
        const int k_in = dims[1];
        const int m_rows = dims[2];
        const int lid = int(thread_index_in_simdgroup);
        const int first = int(threadgroup_position_in_grid.x) * W_LANES;
        const int row = int(threadgroup_position_in_grid.y) * SG +
                        int(simdgroup_index_in_threadgroup);
        if (row >= n_out) return;
        const auto w_row = w + size_t(row) * size_t(k_in);
        if constexpr (W_LANES != 0) {
            dense_rows<W_LANES, VECTOR, FULL_ROWS>(x, w_row, y, m_rows, n_out, k_in, first, row, lid);
        } else {
            const int count = m_rows;
            )metal" + select_unrolled(1, 8, "dense_rows", ", VECTOR, true",
                                      "x, w_row, y, m_rows, n_out, k_in, 0, row, lid") + R"metal(
        }
        )metal", dense_rows_header, true);

    const Array wc = w.flags().row_contiguous ? w : mx::contiguous(w);
    const int m_rows = x.shape(0);
    const int k_in = x.shape(1);
    const int n_out = wc.shape(0);
    if (m_rows < 0 || k_in <= 0 || n_out <= 0) {
        throw std::invalid_argument("invalid dense linear shape");
    }
    if (wc.shape(1) != k_in) {
        throw std::invalid_argument("dense linear K dimension mismatch");
    }
    if (m_rows == 0) {
        return mx::zeros({0, n_out}, out_dtype);
    }
    constexpr int sg = 4;
    const int lanes = std::clamp(m_rows, 1, 16);
    const int64_t grid_x = 32LL * ((static_cast<int64_t>(m_rows) + lanes - 1) / lanes);
    const int64_t grid_y = ((static_cast<int64_t>(n_out) + sg - 1) / sg) * sg;
    if (grid_x > INT32_MAX || grid_y > INT32_MAX) {
        throw std::invalid_argument("dense linear grid exceeds int32 range");
    }
    const bool vector = (wc.dtype() == mx::bfloat16 || wc.dtype() == mx::float32) && k_in % 4 == 0;
    const int32_t dims_buf[] = {n_out, k_in, m_rows};
    Array dims(dims_buf, {3}, mx::int32);
    return kernel({x, wc, dims}, {{m_rows, n_out}}, {out_dtype},
                  {static_cast<int>(grid_x), static_cast<int>(grid_y), 1}, {32, sg, 1},
                  {{"T", x.dtype()}, {"WT", wc.dtype()}, {"OUT_T", out_dtype},
                   {"SG", sg}, {"W_LANES", lanes <= 8 ? 0 : lanes}, {"VECTOR", vector},
                   {"FULL_ROWS", m_rows % lanes == 0}},
                  std::nullopt, false, {})[0];
}

// Row-exact linear projection: x [M, K] -> [M, out_dim].
// Exact decode and verify preserve the single-row reduction order.
inline Array linear_project(const Array& x, const LinearWeight& w,
                            bool exact_lanes = true,
                            mx::Dtype out_dtype = mx::bfloat16) {
    if (w.format == WeightFormat::fp8_block_128) {
        if (!exact_lanes && x.shape(0) >= 16 && mx::default_device() == mx::Device::gpu &&
            size_t(w.out_dim) * w.in_dim * sizeof(uint16_t) <= fp8_prefill_budget) {
            Array weight = dequantize_fp8_block_128_bf16_metal(w.weight, w.scales);
            return mx::astype(mx::matmul(mx::astype(x, mx::bfloat16), mx::transpose(weight)), out_dtype);
        }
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
    if (!exact_lanes && x.shape(0) >= 16 && out_dtype == mx::bfloat16 &&
        w.weight.dtype() == mx::bfloat16) {
        return mx::matmul(mx::astype(x, mx::bfloat16), mx::transpose(w.weight));
    }
    if (mx::default_device() == mx::Device::gpu && (exact_lanes || x.shape(0) <= 16)) {
        return dense_linear_exact_metal(x, w.weight, out_dtype);
    }
    Array xf = mx::astype(x, mx::float32);
    Array wf_t = mx::transpose(mx::astype(w.weight, mx::float32));
    Array y = mx::matmul(xf, wf_t);
    return y.dtype() == out_dtype ? y : mx::astype(y, out_dtype);
}

// Keep each original scale block intact. Only the final projection may
// have a partial output block.
template <size_t N>
void pack_fp8_parts(LinearWeight& dst, const std::array<LinearWeight*, N>& parts,
                    bool equal_width = true) {
    if (dst.out_dim != 0) return;
    const auto& first = *parts.front();
    std::vector<Array> weights;
    std::vector<Array> scales;
    for (size_t i = 0; i < N; ++i) {
        const auto& part = *parts[i];
        if (part.format != WeightFormat::fp8_block_128 || part.out_dim <= 0 ||
            part.in_dim != first.in_dim || (equal_width && part.out_dim != first.out_dim) ||
            ((equal_width || i + 1 < N) && part.out_dim % kFp8BlockSize != 0)) return;
        weights.push_back(part.weight);
        scales.push_back(part.scales);
    }
    auto packed = LinearWeight::make_fp8_block(mx::concatenate(weights, 0), mx::concatenate(scales, 0));
    mx::eval(packed.weight, packed.scales);
    mx::synchronize();
    for (auto* part : parts) *part = LinearWeight{};
    dst = std::move(packed);
}

inline LinearWeight fp8_part_view(const LinearWeight& packed, int start, int end) {
    auto w = mx::slice(packed.weight, {start, 0}, {end, packed.in_dim});
    auto scale = mx::slice(packed.scales, {start / kFp8BlockSize, 0},
                           {(end + kFp8BlockSize - 1) / kFp8BlockSize, packed.scales.shape(1)});
    return LinearWeight::make_fp8_block(w, scale);
}

// All matrix rows in the packed weight retain their original 128-row scale block.
template <size_t N>
std::array<Array, N> project_fp8_parts(const Array& x, const LinearWeight& packed,
                                       const std::array<const LinearWeight*, N>& parts,
                                       bool exact_lanes, mx::Dtype out_dtype = mx::bfloat16) {
    if (packed.out_dim == 0) {
        return [&]<size_t... I>(std::index_sequence<I...>) {
            return std::array{linear_project(x, *parts[I], exact_lanes, out_dtype)...};
        }(std::make_index_sequence<N>{});
    }
    const int width = packed.out_dim / static_cast<int>(N);
    if (!exact_lanes && x.shape(0) >= 16 && mx::default_device() == mx::Device::gpu &&
        size_t(width) * packed.in_dim * sizeof(uint16_t) <= fp8_prefill_budget) {
        // Preserve each original MLX matmul shape and prefill allocation budget.
        const auto project = [&](int part) {
            return linear_project(x, fp8_part_view(packed, part * width, (part + 1) * width),
                                  false, out_dtype);
        };
        return [&]<size_t... I>(std::index_sequence<I...>) {
            return std::array{project(static_cast<int>(I))...};
        }(std::make_index_sequence<N>{});
    }
    const auto out = fp8_block_linear_metal(x, packed.weight, packed.scales, out_dtype,
                                           static_cast<int>(N));
    return [&]<size_t... I>(std::index_sequence<I...>) {
        return std::array{mx::squeeze(mx::slice(out, {static_cast<int>(I), 0, 0},
                                                  {static_cast<int>(I) + 1, x.shape(0), width}), 0)...};
    }(std::make_index_sequence<N>{});
}

inline bool fp8_block_swiglu_supported(const Array& x, const LinearWeight& packed) {
    return mx::default_device() == mx::Device::gpu &&
           packed.format == WeightFormat::fp8_block_128 && packed.out_dim > 0 &&
           packed.out_dim / 2 <= 2048 && packed.out_dim % (2 * kFp8BlockSize) == 0 &&
           x.ndim() == 2 &&
           x.shape(0) >= 1 && x.shape(0) <= 8 && x.shape(1) == packed.in_dim &&
           packed.in_dim >= 8 && packed.in_dim % 4 == 0 && x.dtype() == mx::bfloat16 &&
           packed.scales.size() >= 8;
}

inline Array fp8_block_swiglu_metal(const Array& x, const LinearWeight& packed, float limit) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_fp8_block_swiglu", {"x", "w", "scales", "dims", "params"}, {"y"},
        R"metal(
        const int m_rows = dims[0];
        const int count = m_rows;
        const int width = dims[1];
        const int k_in = dims[2];
        const int kb = dims[3];
        const int lid = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int group = int(threadgroup_position_in_grid.y);
        threadgroup ushort4 tile[2 * 8 * 32];
        const auto write = [&](int row, int m, float gate, float up) {
            y[size_t(m) * width + row] = vf_bailing_clip_swiglu(
                float(bfloat16_t(gate)), float(bfloat16_t(up)), params[0]);
        };
        )metal" + select_unrolled(1, 8, "fp8_rows",
                                  ", 8, 1, true, FULL_BLOCKS, true, bfloat16_t, true",
                                  "x, w, scales, tile, m_rows, width, k_in, kb, 0, group, lid, sg, write"),
        fp8_rows_header + bailing_sigmoid_source + bailing_clip_swiglu_source);
    const int rows = x.shape(0);
    const int width = packed.out_dim / 2;
    const int groups = rows >= 4 ? 8 : 4;
    const int32_t dims[8] = {rows, width, packed.in_dim, packed.scales.shape(1)};
    const float params[8] = {limit};
    return kernel({x, packed.weight, packed.scales, Array(dims, {8}), Array(params, {8})},
                  {{rows, width}}, {mx::bfloat16}, {32, width, 1}, {32, groups, 1},
                  {{"FULL_BLOCKS", packed.in_dim % 128 == 0}},
                  std::nullopt, false, mx::Device::gpu)[0];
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
inline Array affine_expert_gather(const Array& x, const ExpertBank3D& bank,
                                  const Array& ids, bool sorted_indices = false) {
    Array x_in = x.dtype() == bank.scales.dtype() ? x : mx::astype(x, bank.scales.dtype());
    return mx::gather_qmm(x_in, bank.weight, bank.scales, bank.biases,
                          std::nullopt, ids, true, bank.group_size, bank.bits,
                          "affine", std::nullopt, sorted_indices);
}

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
        Array y = affine_expert_gather(x_flat, bank, e_flat);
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
