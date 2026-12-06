#pragma once

// Load-time conversion of Hugging Face packed weights into MLX tensors.
//
// AWQ (GEMM layout) and GPTQ store unsigned integer codes q, per-group scales s and
// zero points z with w = s * (q - z). MLX affine stores w = scales * q + biases, so the
// codes move bit for bit and biases = -s * z. FP8 E4M3 weights carry a block, channel or
// tensor scale and become BF16, or MLX affine when the caller asks for it. Hugging Face
// NVFP4 and MXFP4 bytes already follow the MLX nibble order and only change their view.

#include "text_weights.hpp"

#include <cstring>

namespace vf::quant_repack {

// AutoAWQ GEMM packs logical column c of each 8-column word at bit 4 * slot, where the
// slots hold columns {0, 2, 4, 6, 1, 3, 5, 7}. This table is the inverse map.
inline constexpr const char* awq_shift = "constant uint awq_shift[8] = {0, 16, 4, 20, 8, 24, 12, 28};\n";

// `qweight` I32 [K, N / 8] becomes U32 [N, K / 8]. One thread writes one output word.
inline Array awq_weight(const Array& qweight, int k, int n, mx::StreamOrDevice stream = {}) {
    static const auto kernel = mx::fast::metal_kernel(
        "vf_repack_awq_u32", {"qweight"}, {"out"},
        R"metal(
        const uint word = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        if (word >= uint(K / 8) || row >= uint(N)) return;
        const uint column = row / 8;
        const uint shift = awq_shift[row & 7];
        uint packed = 0;
        for (uint t = 0; t < 8; ++t) {
            const uint source = uint(qweight[(word * 8 + t) * uint(N / 8) + column]);
            packed |= ((source >> shift) & 0xfu) << (4 * t);
        }
        out[row * uint(K / 8) + word] = packed;
        )metal",
        awq_shift);
    return kernel({qweight}, {{n, k / 8}}, {mx::uint32}, {k / 8, n, 1}, {32, 8, 1},
                  {{"K", k}, {"N", n}}, std::nullopt, false, stream)[0];
}

// GPTQ `qzeros` I32 [G, N * bits / 32] holds codes along N. Version 1 checkpoints store
// z - 1, so `offset` is 1 for them and 0 for `gptq_v2`. AWQ zeros use the AWQ slot order.
// Returns BF16 scales and biases [N, G] with biases = -s * z rounded once from F32.
inline std::pair<Array, Array> affine_offsets(const Array& scales, const Array& qzeros, int bits,
                                              bool awq, int offset,
                                              mx::StreamOrDevice stream = {}) {
    static const auto kernel = mx::fast::metal_kernel(
        "vf_repack_zero_points", {"scales", "qzeros"}, {"out_scales", "out_biases"},
        R"metal(
        const uint row = thread_position_in_grid.x;
        const uint group = thread_position_in_grid.y;
        if (row >= uint(N) || group >= uint(G)) return;
        constexpr uint per_word = 32 / Bits;
        constexpr uint mask = (1u << Bits) - 1;
        const uint word = uint(qzeros[group * uint(N / per_word) + row / per_word]);
        const uint shift = Awq ? awq_shift[row & 7] : (row % per_word) * Bits;
        const float zero = float(((word >> shift) + uint(Offset)) & mask);
        const float scale = float(scales[group * uint(N) + row]);
        out_scales[row * uint(G) + group] = bfloat(scale);
        out_biases[row * uint(G) + group] = bfloat(-scale * zero);
        )metal",
        awq_shift);
    const int groups = scales.shape(0);
    const int n = scales.shape(1);
    auto out = kernel({scales, qzeros}, {{n, groups}, {n, groups}}, {mx::bfloat16, mx::bfloat16},
                      {n, groups, 1}, {64, 4, 1},
                      {{"N", n}, {"G", groups}, {"Bits", bits}, {"Awq", awq}, {"Offset", offset}},
                      std::nullopt, false, stream);
    return {out[0], out[1]};
}

// AutoAWQ GEMV stores `scales` F16 [N, G padded] and `qzeros` I32 [N, G padded / 8] with
// group g at bit 4 * (g % 8). Returns BF16 scales and biases [N, G].
inline std::pair<Array, Array> awq_gemv_offsets(const Array& scales, const Array& qzeros, int groups,
                                                 mx::StreamOrDevice stream = {}) {
    static const auto kernel = mx::fast::metal_kernel(
        "vf_repack_awq_gemv_offsets", {"scales", "qzeros"}, {"out_scales", "out_biases"},
        R"metal(
        const uint group = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        if (group >= uint(G) || row >= uint(N)) return;
        const uint word = uint(qzeros[row * uint(Z) + group / 8]);
        const float zero = float((word >> (4 * (group % 8))) & 0xfu);
        const float scale = float(scales[row * uint(S) + group]);
        out_scales[row * uint(G) + group] = bfloat(scale);
        out_biases[row * uint(G) + group] = bfloat(-scale * zero);
        )metal");
    const int n = scales.shape(0);
    auto out = kernel({scales, qzeros}, {{n, groups}, {n, groups}}, {mx::bfloat16, mx::bfloat16},
                      {groups, n, 1}, {8, 32, 1},
                      {{"N", n}, {"G", groups}, {"S", scales.shape(1)}, {"Z", qzeros.shape(1)}},
                      std::nullopt, false, stream);
    return {out[0], out[1]};
}

// GPTQ `qweight` I32 [K * bits / 32, N] packs codes along K in the order MLX uses for
// 2, 4 and 8 bits, so the MLX words are its transpose.
inline Array gptq_weight(const Array& qweight, mx::StreamOrDevice stream = {}) {
    return mx::contiguous(mx::transpose(mx::view(qweight, mx::uint32, stream), stream), false, stream);
}

// GPTQ with an activation-order `g_idx`: channel k uses scale group g_idx[k], which
// contiguous MLX groups cannot express. This returns the dense BF16 [N, K] weight.
inline Array gptq_dense(const Array& qweight, const Array& scales, const Array& qzeros,
                        const Array& g_idx, int bits, int offset, mx::StreamOrDevice stream = {}) {
    static const auto kernel = mx::fast::metal_kernel(
        "vf_gptq_dense_bf16", {"qweight", "scales", "qzeros", "g_idx"}, {"out"},
        R"metal(
        const uint k = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        if (k >= uint(K) || row >= uint(N)) return;
        constexpr uint per_word = 32 / Bits;
        constexpr uint mask = (1u << Bits) - 1;
        const uint code = (uint(qweight[(k / per_word) * uint(N) + row]) >> ((k % per_word) * Bits)) & mask;
        const uint group = uint(g_idx[k]);
        const uint zword = uint(qzeros[group * uint(N / per_word) + row / per_word]);
        const float zero = float(((zword >> ((row % per_word) * Bits)) + uint(Offset)) & mask);
        out[row * uint(K) + k] = bfloat(float(scales[group * uint(N) + row]) * (float(code) - zero));
        )metal");
    const int k = g_idx.shape(0);
    const int n = scales.shape(1);
    return kernel({qweight, scales, qzeros, g_idx}, {{n, k}}, {mx::bfloat16}, {k, n, 1}, {64, 4, 1},
                  {{"K", k}, {"N", n}, {"Bits", bits}, {"Offset", offset}}, std::nullopt, false,
                  stream)[0];
}

// FP8 E4M3 codes times their scale, rounded once to BF16. The scale tensor is
// [E?, ceil(N / BlockN), ceil(K / BlockK)] for blocks, [E?, N, 1] for channels or one value.
// The product runs in F32 like `from_fp8(w, float32) * scale`, so no F32 [N, K] buffer exists.
inline Array fp8_dense(const Array& weight, const Array& scale, int block_n, int block_k,
                       mx::StreamOrDevice stream = {}) {
    static const auto kernel = mx::fast::metal_kernel(
        "vf_fp8_block_dequant_bf16", {"weight", "scale"}, {"out"},
        R"metal(
        const uint k = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        const uint expert = thread_position_in_grid.z;
        if (k >= uint(K) || row >= uint(N)) return;
        const uint code = uint(weight[(expert * uint(N) + row) * uint(K) + k]);
        const uint exponent = (code >> 3) & 0xfu;
        const uint mantissa = code & 0x7u;
        float value;
        if (exponent == 0) {
            value = float(mantissa) * 0.001953125f;
        } else if (exponent == 15 && mantissa == 7) {
            value = as_type<float>(0x7fc00000u);
        } else {
            value = ldexp(1.0f + float(mantissa) * 0.125f, int(exponent) - 7);
        }
        if (code & 0x80u) value = -value;
        const uint rows = uint((N + BlockN - 1) / BlockN);
        const uint columns = uint((K + BlockK - 1) / BlockK);
        const uint at = (expert * rows + row / uint(BlockN)) * columns + k / uint(BlockK);
        out[(expert * uint(N) + row) * uint(K) + k] = bfloat(value * float(scale[at]));
        )metal");
    const int experts = weight.ndim() == 3 ? weight.shape(0) : 1;
    const int n = weight.shape(-2);
    const int k = weight.shape(-1);
    return kernel({weight, mx::contiguous(scale, false, stream)}, {weight.shape()}, {mx::bfloat16},
                  {k, n, experts}, {64, 4, 1},
                  {{"N", n}, {"K", k}, {"BlockN", block_n}, {"BlockK", block_k}}, std::nullopt,
                  false, stream)[0];
}

// The block shape that maps `scale` onto an [E?, N, K] FP8 weight.
inline std::pair<int, int> fp8_block(const Array& weight, const Array& scale, int block_n, int block_k) {
    const int n = weight.shape(-2);
    const int k = weight.shape(-1);
    if (scale.size() == 1) {
        return {n, k};
    }
    const int lead = weight.ndim() == 3 ? weight.shape(0) : 1;
    const auto rows = scale.ndim() >= 2 ? scale.shape(-2) : 0;
    const auto columns = scale.ndim() >= 2 ? scale.shape(-1) : 0;
    const auto scale_lead = scale.ndim() == 3 ? scale.shape(0) : 1;
    if (scale_lead == lead && rows == n && columns == 1) {
        return {1, k};
    }
    if (scale_lead == lead && block_n > 0 && block_k > 0 &&
        rows == (n + block_n - 1) / block_n && columns == (k + block_k - 1) / block_k) {
        return {block_n, block_k};
    }
    throw std::runtime_error("FP8 scale shape does not match its weight");
}

// MLX reads NVFP4 and MXFP4 codes as U32 words with element j at bit 4 * (j % 8). Hugging
// Face U8 [.., K / 2] bytes hold element 2i in the low nibble, so the same bytes match.
inline Array fp4_words(const Array& packed, mx::StreamOrDevice stream = {}) {
    auto shape = packed.shape();
    if (shape.back() % 4 != 0) {
        throw std::runtime_error("packed FP4 rows must hold whole 32-bit words");
    }
    return mx::view(mx::contiguous(packed, false, stream), mx::uint32, stream);
}

// A tensor that the Rust reader fills with raw SafeTensors bytes before conversion.
inline Array host_array(const mx::Shape& shape, mx::Dtype dtype) {
    size_t count = 1;
    for (auto dim : shape) {
        count *= static_cast<size_t>(dim);
    }
    const size_t bytes = std::max<size_t>(count * mx::size_of(dtype), 1);
    return Array(mx::allocator::malloc(bytes), shape, dtype);
}

struct Batch : TensorBatch {
    std::unordered_map<std::string, Array> staged;

    const Array& source(const std::string& name) const {
        auto it = staged.find(name);
        if (it == staged.end()) {
            throw std::runtime_error("missing staged tensor " + name);
        }
        return it->second;
    }

    void put(const std::string& name, Array tensor) {
        mx::eval(tensor);
        if (!tensors.insert_or_assign(name, std::move(tensor)).second) {
            throw std::runtime_error("duplicate converted tensor " + name);
        }
    }

    // Store a dense BF16 weight, packed to MLX affine when bits is nonzero.
    void put_dense(const std::string& prefix, Array dense, int group_size, int bits) {
        if (bits == 0) {
            put(prefix + ".weight", std::move(dense));
            return;
        }
        auto packed = mx::quantize(dense, group_size, bits);
        put(prefix + ".weight", std::move(packed[0]));
        put(prefix + ".scales", std::move(packed[1]));
        put(prefix + ".biases", std::move(packed[2]));
    }
};

} // namespace vf::quant_repack
