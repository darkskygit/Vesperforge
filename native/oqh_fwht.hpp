#pragma once

// Block Walsh-Hadamard rotation of routed expert inputs (`omlx_oqh` checkpoints).
//
// A rotated projection stores W_rot = W diag(s) (I (x) H_B) / sqrt(B), with H_B the natural
// order Sylvester Hadamard matrix of a block of B in {64, 128, 256} input columns and s a vector
// of +1 and -1 signs. Its input becomes x'_m = H_B (s_m * x_m) / sqrt(B) for every block m,
// so W_rot x' = W x. Each block runs the butterfly (a, b) -> (a + b, a - b) at strides
// 1, 2, ..., B / 2 in FP32 and rounds once to the activation type, so every row matches a
// sequential FP32 transform of that row alone.

#include "metal_kernel.hpp"

#include <mlx/mlx.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace vf::oqh {
namespace mx = mlx::core;
using Array = mx::array;

// The signs of one rotated projection: bit c of `bits` is set where s[c] is -1.
struct Mask {
    Array bits;
    int block;
    int cols;
    std::vector<uint32_t> words;
};

// The rotated projections of one routed expert bank (`<mlp>.switch_mlp` with gate_proj,
// up_proj and down_proj, or DeepSeek `<ffn>.experts` with w1, w3 and w2). A projection
// without rotation has no mask. Gate and up share one mask when their signs are equal.
struct Bank {
    std::shared_ptr<const Mask> gate;
    std::shared_ptr<const Mask> up;
    std::shared_ptr<const Mask> down;
};

// Every rotated bank of a model, by its exact bank prefix. A bank that is not listed (for
// example the MTP head) runs unrotated.
struct Topology {
    std::unordered_map<std::string, Bank> banks;

    const Bank* find(const std::string& bank) const {
        const auto it = banks.find(bank);
        return it == banks.end() ? nullptr : &it->second;
    }

    // Record the mask of `<bank>.<proj>_proj` with `cols` input columns in blocks of `block`.
    void add(const std::string& prefix, int block, int cols, const uint32_t* words, size_t count) {
        if ((block != 64 && block != 128 && block != 256) || cols <= 0 || cols % block != 0 ||
            count != static_cast<size_t>(cols / 32)) {
            throw std::invalid_argument("invalid rotation mask for " + prefix);
        }
        const auto dot = prefix.rfind('.');
        if (dot == std::string::npos) {
            throw std::invalid_argument("invalid rotated tensor name " + prefix);
        }
        const auto bank_name = prefix.substr(0, dot);
        const auto projection = prefix.substr(dot + 1);
        const auto ends_with = [&](std::string_view suffix) {
            return bank_name.size() > suffix.size() &&
                   std::string_view(bank_name).substr(bank_name.size() - suffix.size()) == suffix;
        };
        const bool switch_mlp = ends_with(".switch_mlp");
        const bool experts = ends_with(".ffn.experts");
        if (!switch_mlp && !experts) {
            throw std::invalid_argument("rotated tensor " + prefix + " is not a routed expert projection");
        }
        auto& bank = banks[bank_name];
        auto* slot = projection == (switch_mlp ? "gate_proj" : "w1") ? &bank.gate
                   : projection == (switch_mlp ? "up_proj" : "w3") ? &bank.up
                   : projection == (switch_mlp ? "down_proj" : "w2") ? &bank.down : nullptr;
        if (!slot) {
            throw std::invalid_argument("rotated tensor " + prefix + " is not a routed expert projection");
        }
        if (*slot) {
            throw std::invalid_argument("duplicate rotation mask for " + prefix);
        }
        std::vector<uint32_t> copy(words, words + count);
        const auto* sibling = slot == &bank.gate ? &bank.up : slot == &bank.up ? &bank.gate : nullptr;
        if (sibling && *sibling && (*sibling)->block == block && (*sibling)->words == copy) {
            *slot = *sibling;
            return;
        }
        Array bits(copy.data(), {static_cast<int>(count)}, mx::uint32);
        mx::eval(bits);
        *slot = std::make_shared<const Mask>(Mask{std::move(bits), block, cols, std::move(copy)});
    }
};

// Minimum Hadamard block count for the register-resident single-simdgroup kernel.
// Smaller decode launches keep the threadgroup kernel for higher GPU occupancy.
inline constexpr int sg_min_blocks = 256;

struct Counts {
    std::atomic<uint64_t> sg_hits{0};
    std::atomic<uint64_t> stock_hits{0};
};
inline Counts counts;

// VESPERFORGE_OQH_FWHT_SG=0 disables the single-simdgroup kernel and routes every
// call through the stock threadgroup kernel.
inline bool sg_enabled() {
    const auto* value = std::getenv("VESPERFORGE_OQH_FWHT_SG");
    if (!value) {
        return true;
    }
    const std::string_view setting(value);
    return setting != "0";
}

// The rotation of one row on the host: the sequential FP32 transform, then one rounding.
inline std::vector<float> host_rotation(const std::vector<float>& x, const Mask& mask) {
    const float norm = mask.block == 256 ? 0.0625f : (mask.block == 128 ? 0.08838834764831845f : 0.125f);
    std::vector<float> out(x.size());
    for (size_t start = 0; start < x.size(); start += mask.block) {
        float* v = out.data() + start;
        for (int i = 0; i < mask.block; ++i) {
            const size_t c = (start + i) % mask.cols;
            v[i] = ((mask.words[c / 32] >> (c % 32)) & 1u) ? -x[start + i] : x[start + i];
        }
        for (int stride = 1; stride < mask.block; stride <<= 1) {
            for (int i = 0; i < mask.block; ++i) {
                if ((i & stride) == 0) {
                    const float a = v[i];
                    const float b = v[i + stride];
                    v[i] = a + b;
                    v[i + stride] = a - b;
                }
            }
        }
        for (int i = 0; i < mask.block; ++i) {
            v[i] *= norm;
        }
    }
    return out;
}

inline constexpr bool sg_grid_eligible(int64_t total_blocks64, int block) {
    if (block != 64 && block != 128 && block != 256) {
        return false;
    }
    if (total_blocks64 < sg_min_blocks || total_blocks64 > std::numeric_limits<int64_t>::max() - 3) {
        return false;
    }
    const int64_t groups64 = (total_blocks64 + 3) / 4;
    return groups64 <= static_cast<int64_t>(std::numeric_limits<int>::max() / 128);
}

inline bool input_row_contiguous(const Array& a, int depth = 0) {
    if (depth > 4) {
        return false;
    }
    if (a.is_available()) {
        return a.flags().row_contiguous;
    }
    if (!a.has_primitive()) {
        return false;
    }
    const std::string_view op = a.primitive().name();
    if (op == "Matmul" || op == "QuantizedMatmul" || op == "GatherQMM" ||
        op == "CustomKernel" || op == "Concatenate" || op == "Load") {
        return true;
    }
    if ((op == "Reshape" || op == "AsType" || op == "Copy" || op == "Full") &&
        !a.inputs().empty()) {
        for (const auto& in : a.inputs()) {
            if (!input_row_contiguous(in, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    return false;
}

// Rotate each row of `x` (any shape, rotated along its last axis). Column c reads sign
// c % mask.cols, so one call also rotates several expert rows that share a mask and lie end
// to end in one row. With `out_cols > 0` on a 2D input, only the leading `out_cols` columns
// of each row are rotated and returned.
inline Array fwht(const Array& x, const Mask& mask, int out_cols = 0) {
    static const auto packed_header = std::string(R"metal(
        template <typename U> struct PackedTraits;
        template <> struct PackedTraits<bfloat16_t> { using v2 = packed_bfloat2; using v4 = packed_bfloat4; };
        template <> struct PackedTraits<half>       { using v2 = packed_half2;   using v4 = packed_half4; };
        template <> struct PackedTraits<float>      { using v2 = packed_float2;  using v4 = packed_float4; };
    )metal");
    static const auto kernel = vf::metal_kernel(
        "vf_oqh_fwht", {"x", "signs"}, {"out"},
        R"metal(
        #pragma clang fp contract(off)
        #pragma clang fp reassociate(off)
        constexpr uint SG = B / 32;
        constexpr float NORM = B == 256 ? 0.0625f : (B == 128 ? 0.08838834764831845f : 0.125f);
        const uint lane = thread_index_in_simdgroup;
        const uint simd = simdgroup_index_in_threadgroup;
        const uint tid = simd * 32u + lane;
        const uint col = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        const uint cols = threads_per_grid.x;
        const uint in_stride = uint(x_shape[1]);
        const uint sign_cols = uint(signs_shape[0]) * 32u;
        const uint sign_col = col % sign_cols;

        float v = float(x[size_t(row) * size_t(in_stride) + col]);
        if (((signs[sign_col >> 5] >> (sign_col & 31u)) & 1u) != 0u) {
            v = -v;
        }
        for (uint d = 1u; d < 32u; d <<= 1u) {
            const float mate = simd_shuffle_xor(v, ushort(d));
            v = (lane & d) == 0u ? v + mate : mate - v;
        }
        threadgroup float lanes[B];
        lanes[(lane << LOG_SG) | simd] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float u = lanes[tid];
        for (uint d = 1u; d < SG; d <<= 1u) {
            const float mate = simd_shuffle_xor(u, ushort(d));
            u = (lane & d) == 0u ? u + mate : mate - u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lanes[((tid & (SG - 1u)) << 5) | (tid >> LOG_SG)] = u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        out[size_t(row) * size_t(cols) + col] = T(lanes[tid] * NORM);
        )metal");
    static const auto sg_kernel = vf::metal_kernel(
        "vf_oqh_fwht_sg", {"x", "signs", "params"}, {"out"},
        R"metal(
        #pragma clang fp contract(off)
        #pragma clang fp reassociate(off)
        constexpr uint E = B / 32;
        constexpr float NORM = B == 256 ? 0.0625f : (B == 128 ? 0.08838834764831845f : 0.125f);
        const uint lane = thread_index_in_simdgroup;
        const uint simd = simdgroup_index_in_threadgroup;
        const uint blk = threadgroup_position_in_grid.x * 4u + simd;
        const uint total_blocks = uint(params[0]);
        if (blk >= total_blocks) {
            return;
        }
        const uint blocks_per_row = uint(params[1]);
        const uint cols = uint(params[2]);
        const uint in_stride = uint(x_shape[1]);
        const uint row = blk / blocks_per_row;
        const uint block_in_row = blk % blocks_per_row;
        const uint block_col = block_in_row * B;
        const uint col_base = block_col + lane * E;
        const uint sign_cols = uint(signs_shape[0]) * 32u;
        const uint sign_base = (block_col % sign_cols) + lane * E;

        const size_t x_off = size_t(row) * size_t(in_stride) + size_t(col_base);
        const size_t o_off = size_t(row) * size_t(cols) + size_t(col_base);

        using P2 = typename PackedTraits<T>::v2;
        using P4 = typename PackedTraits<T>::v4;
        float v[E];
        if constexpr (E == 2) {
            const P2 p = *(const device P2*)(x + x_off);
            v[0] = float(p[0]);
            v[1] = float(p[1]);
        } else if constexpr (E == 4) {
            const P4 p = *(const device P4*)(x + x_off);
            v[0] = float(p[0]);
            v[1] = float(p[1]);
            v[2] = float(p[2]);
            v[3] = float(p[3]);
        } else {
            const P4 p0 = *(const device P4*)(x + x_off);
            const P4 p1 = *(const device P4*)(x + x_off + 4);
            v[0] = float(p0[0]);
            v[1] = float(p0[1]);
            v[2] = float(p0[2]);
            v[3] = float(p0[3]);
            v[4] = float(p1[0]);
            v[5] = float(p1[1]);
            v[6] = float(p1[2]);
            v[7] = float(p1[3]);
        }

        // All E elements in one lane lie inside one 32-bit sign word.
        const uint sword = signs[sign_base >> 5];
        const uint sbit = sign_base & 31u;
        #pragma unroll
        for (uint i = 0; i < E; ++i) {
            if (((sword >> (sbit + i)) & 1u) != 0u) {
                v[i] = -v[i];
            }
        }

        // In-register butterflies for strides smaller than E.
        #pragma unroll
        for (uint stride = 1u; stride < E; stride <<= 1u) {
            #pragma unroll
            for (uint i = 0; i < E; ++i) {
                if ((i & stride) == 0u) {
                    const float a = v[i];
                    const float b = v[i + stride];
                    v[i] = a + b;
                    v[i + stride] = a - b;
                }
            }
        }

        // In-simdgroup butterflies for strides E, 2E, ..., 16E.
        #pragma unroll
        for (uint d = 1u; d < 32u; d <<= 1u) {
            #pragma unroll
            for (uint i = 0; i < E; ++i) {
                const float mate = simd_shuffle_xor(v[i], ushort(d));
                v[i] = (lane & d) == 0u ? (v[i] + mate) : (mate - v[i]);
            }
        }

        if constexpr (E == 2) {
            *(device P2*)(out + o_off) = P2(T(v[0] * NORM), T(v[1] * NORM));
        } else if constexpr (E == 4) {
            *(device P4*)(out + o_off) =
                P4(T(v[0] * NORM), T(v[1] * NORM), T(v[2] * NORM), T(v[3] * NORM));
        } else {
            *(device P4*)(out + o_off) =
                P4(T(v[0] * NORM), T(v[1] * NORM), T(v[2] * NORM), T(v[3] * NORM));
            *(device P4*)(out + o_off + 4) =
                P4(T(v[4] * NORM), T(v[5] * NORM), T(v[6] * NORM), T(v[7] * NORM));
        }
        )metal", packed_header);
    if (x.ndim() != 2) {
        if (out_cols != 0) {
            throw std::invalid_argument("partial rotation requires a 2D input");
        }
        const auto shape = x.shape();
        return mx::reshape(fwht(mx::reshape(x, {-1, shape.back()}), mask), shape);
    }
    const int rows = x.shape(0);
    const int width = x.shape(1);
    const int cols = out_cols == 0 ? width : out_cols;
    if (cols <= 0 || cols > width || cols % mask.cols != 0 || mask.cols % mask.block != 0 ||
        mask.bits.size() * 32 != static_cast<size_t>(mask.cols)) {
        throw std::invalid_argument("rotation width does not match its signs");
    }
    if (rows == 0) {
        return mx::zeros({0, cols}, x.dtype());
    }
    if (mx::default_device() != mx::Device::gpu) {
        counts.stock_hits.fetch_add(1, std::memory_order_relaxed);
        auto xf = mx::contiguous(mx::astype(x, mx::float32));
        mx::eval(xf);
        const float* in = xf.data<float>();
        std::vector<float> out_f(static_cast<size_t>(rows) * cols);
        for (int r = 0; r < rows; ++r) {
            const float* row_ptr = in + static_cast<size_t>(r) * width;
            const auto rotated = host_rotation(std::vector<float>(row_ptr, row_ptr + cols), mask);
            std::copy(rotated.begin(), rotated.end(), out_f.begin() + static_cast<size_t>(r) * cols);
        }
        return mx::astype(Array(out_f.data(), {rows, cols}, mx::float32), x.dtype());
    }
    const int blocks_per_row = cols / mask.block;
    const int64_t total_blocks64 = static_cast<int64_t>(rows) * blocks_per_row;
    const bool dtype_ok = x.dtype() == mx::bfloat16 || x.dtype() == mx::float16 || x.dtype() == mx::float32;
    if (sg_enabled() && dtype_ok && input_row_contiguous(x) &&
        sg_grid_eligible(total_blocks64, mask.block)) {
        const int32_t total_blocks = static_cast<int32_t>(total_blocks64);
        const int64_t groups64 = (total_blocks64 + 3) / 4;
        const int grid_x = static_cast<int>(groups64 * 128);
        const int32_t pbuf[3] = {total_blocks, blocks_per_row, cols};
        Array params(pbuf, {3}, mx::int32);
        counts.sg_hits.fetch_add(1, std::memory_order_relaxed);
        return sg_kernel({x, mask.bits, params}, {{rows, cols}}, {x.dtype()},
                         {grid_x, 1, 1}, {128, 1, 1},
                         {{"T", x.dtype()}, {"B", mask.block}},
                         std::nullopt, false, {})[0];
    }
    counts.stock_hits.fetch_add(1, std::memory_order_relaxed);
    const int log_sg = mask.block == 256 ? 3 : (mask.block == 128 ? 2 : 1);
    return kernel({x, mask.bits}, {{rows, cols}}, {x.dtype()}, {cols, rows, 1}, {mask.block, 1, 1},
                  {{"T", x.dtype()}, {"B", mask.block}, {"LOG_SG", log_sg}},
                  std::nullopt, false, {})[0];
}

// Run the kernel on two fixed BF16 rows under `mask` and compare it with the host transform,
// bit for bit. The first call of each block size also compiles the kernel.
inline bool self_check(const Mask& mask) {
    constexpr int rows = 2;
    std::vector<float> values(static_cast<size_t>(rows) * mask.cols);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(static_cast<int>((i * 37 + 11) % 257) - 128) / 32.0f;
    }
    const auto x = mx::astype(Array(values.data(), {rows, mask.cols}, mx::float32), mx::bfloat16);
    auto rounded = mx::astype(x, mx::float32);
    mx::eval(rounded);
    std::vector<float> expected;
    for (int r = 0; r < rows; ++r) {
        const float* row = rounded.data<float>() + static_cast<size_t>(r) * mask.cols;
        const auto rotated = host_rotation(std::vector<float>(row, row + mask.cols), mask);
        expected.insert(expected.end(), rotated.begin(), rotated.end());
    }
    const auto reference = mx::astype(Array(expected.data(), {rows, mask.cols}, mx::float32), mx::bfloat16);
    const auto same = mx::array_equal(mx::view(fwht(x, mask), mx::uint16), mx::view(reference, mx::uint16));
    mx::eval(same);
    return same.item<bool>();
}

} // namespace vf::oqh
