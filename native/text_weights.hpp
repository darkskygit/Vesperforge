#pragma once

#include "row_exact_qmv.hpp"

#include <mlx/mlx.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace vf {
namespace mx = mlx::core;
using Array = mx::array;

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

inline Array stock(const Array& x, const Array& weight, const Array& scales, const Array& biases,
                   Quant params, mx::StreamOrDevice stream = {}) {
    auto rows = mx::gather_qmm(mx::expand_dims(x, -2, stream),
                               mx::expand_dims(weight, 0, stream),
                               mx::expand_dims(scales, 0, stream),
                               mx::expand_dims(biases, 0, stream),
                               std::nullopt, mx::zeros({x.shape(0)}, mx::uint32, stream),
                               true, params.group_size, params.bits, "affine", std::nullopt,
                               false, stream);
    return mx::squeeze(rows, -2, stream);
}

inline Array project(const Array& x, const Array& packed, const Array& scales, const Array& biases,
                     int bits, mx::StreamOrDevice stream = {}) {
    static const auto kernel = mx::fast::metal_kernel(
        "vf_narrow_row_qmv", {"x", "packed", "scales", "biases", "rows"}, {"y"},
        R"metal(
        const uint lane = thread_index_in_simdgroup;
        const uint row = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
        if (row >= uint(rows)) return;
        // Match the narrow gather QMV: one packed word per lane per K step.
        constexpr int values = 32 / Bits;
        float accum[N] = {};
        for (uint k = lane * values; k < K; k += 32 * values) {
            const auto input = x + row * K + k;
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
            } else {
                for (int i = 0; i < values; ++i) {
                    a[i] = float(input[i]);
                    sum += a[i];
                }
            }
            for (int n = 0; n < N; ++n) {
                const auto word = packed + (n * K + k) / values;
                const uint group = (n * K + k) / 64;
                float dot = 0;
                if constexpr (Bits == 4) {
                    const auto quad = reinterpret_cast<const device ushort*>(word);
                    for (int i = 0; i < values; i += 4) {
                        const ushort q = quad[i / 4];
                        dot += a[i] * (q & 0x000f) + a[i + 1] * (q & 0x00f0) +
                               a[i + 2] * (q & 0x0f00) + a[i + 3] * (q & 0xf000);
                    }
                } else {
                    const auto bytes = reinterpret_cast<const device uchar*>(word);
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
            if (lane == 0) y[row * N + n] = T(result);
        }
        )metal");
    const int rows = x.shape(0);
    const int output = packed.shape(0);
    return kernel({x, packed, scales, biases, Array(rows)}, {{rows, output}}, {x.dtype()},
                  {128 * ((rows + 3) / 4), 1, 1}, {128, 1, 1},
                  {{"T", x.dtype()}, {"Bits", bits}, {"K", x.shape(1)}, {"N", output}},
                  std::nullopt, false, stream)[0];
}

inline bool probe(int k, int n, int bits, mx::Dtype dtype, mx::Stream stream) {
    constexpr int rows = 67;
    const auto sequence = mx::arange(rows * k, mx::float32, stream);
    const auto signal = mx::sin(mx::multiply(sequence, Array(0.071f), stream), stream);
    const auto x = mx::reshape(mx::astype(signal, dtype, stream), {rows, k}, stream);
    auto packed = mx::arange(n * k * bits / 32, mx::uint32, stream);
    packed = mx::add(mx::multiply(packed, Array(1664525u), stream), Array(1013904223u), stream);
    packed = mx::reshape(packed, {n, k * bits / 32}, stream);
    auto groups = mx::arange(n * k / 64, mx::float32, stream);
    auto scale = mx::multiply(mx::add(mx::remainder(groups, Array(29.0f), stream),
                                     Array(1.0f), stream), Array(0.002f), stream);
    const auto scales = mx::reshape(mx::astype(scale, dtype, stream), {n, k / 64}, stream);
    const auto biases = mx::reshape(mx::astype(mx::multiply(scale, Array(-7.25f), stream),
                                              dtype, stream), {n, k / 64}, stream);
    const auto ref = stock(x, packed, scales, biases, {64, bits}, stream);
    const auto fast = project(x, packed, scales, biases, bits, stream);
    return mx::array_equal(mx::view(ref, mx::uint16, stream), mx::view(fast, mx::uint16, stream),
                           false, stream).item<bool>();
}

inline bool qualified(int k, int n, int bits, mx::Dtype dtype) {
    struct Verdict {
        int k, n, bits;
        mx::Dtype dtype;
        bool passed;
    };
    static thread_local std::vector<Verdict> verdicts;
    for (const auto& v : verdicts) {
        if (v.k == k && v.n == n && v.bits == bits && v.dtype == dtype) {
            return v.passed;
        }
    }
    bool passed = false;
    try {
        passed = probe(k, n, bits, dtype, mx::new_stream(mx::default_device()));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: narrow row QMV probe failed: %s\n", error.what());
    }
    verdicts.push_back({k, n, bits, dtype, passed});
    return passed;
}

} // namespace narrow_row_qmv

struct Weights {
    std::unordered_map<std::string, Array> tensors;
    std::unordered_map<std::string, Quant> overrides;
    Quant defaults{64, 4};
    bool pair_exact_four = false;
    bool has_fast_hot_weights = false;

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

    Quant quant(const std::string& prefix) const {
        auto it = overrides.find(prefix);
        return it == overrides.end() ? defaults : it->second;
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

    Array linear(const Array& x, const std::string& prefix, bool exact_lanes = false) const {
        const bool fast = x.ndim() == 2 && x.shape(0) <= 4 && has_fast(prefix);
        if (!fast && !has(prefix + ".scales")) {
            const auto transposed = mx::transpose(get(prefix + ".weight"));
            return exact_lanes
                ? mx::squeeze(mx::matmul(mx::expand_dims(x, 1), mx::expand_dims(transposed, 0)), 1)
                : mx::matmul(x, transposed);
        }
        const auto [weight, scales, biases, params] = fast ? fast_projection(prefix)
            : AffineProjection{get(prefix + ".weight"), get(prefix + ".scales"),
                               get(prefix + ".biases"), quant(prefix)};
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

    Array linear_rows(const Array& x, const std::string& prefix) const {
        if (x.shape(0) == 1 || !has(prefix + ".scales")) {
            return linear(x, prefix);
        }
        const auto& weight = get(prefix + ".weight");
        const auto& scales = get(prefix + ".scales");
        const auto& biases = get(prefix + ".biases");
        const auto params = quant(prefix);
        if (mx::default_device() == mx::Device::gpu && x.ndim() == 2 && x.shape(0) >= 16 &&
            (x.dtype() == mx::bfloat16 || x.dtype() == mx::float16) &&
            weight.ndim() == 2 && weight.dtype() == mx::uint32 &&
            weight.shape(0) >= 1 && weight.shape(0) <= 4 &&
            params.group_size == 64 && (params.bits == 4 || params.bits == 8)) {
            const int k = x.shape(1), n = weight.shape(0);
            const mx::Shape affine{n, k / 64};
            if (k > 0 && k % 64 == 0 && weight.shape(1) == int64_t(k) * params.bits / 32 &&
                scales.shape() == affine && biases.shape() == affine &&
                scales.dtype() == x.dtype() && biases.dtype() == x.dtype() &&
                narrow_row_qmv::qualified(k, n, params.bits, x.dtype())) {
                return narrow_row_qmv::project(x, weight, scales, biases, params.bits);
            }
        }
        return narrow_row_qmv::stock(x, weight, scales, biases, params);
    }

    Array expert(const Array& x, const Array& indices, const std::string& prefix,
                 bool sorted_indices = false) const {
        const auto& weight = get(prefix + ".weight");
        if (!has(prefix + ".scales")) {
            return mx::gather_mm(x, mx::swapaxes(weight, -1, -2),
                                 std::nullopt, indices, sorted_indices);
        }
        auto params = quant(prefix);
        return mx::gather_qmm(x, weight, get(prefix + ".scales"),
                             get(prefix + ".biases"), std::nullopt, indices, true,
                             params.group_size, params.bits, "affine", std::nullopt,
                             sorted_indices);
    }

    Array expert_mapped(const Array& x, const Array& lhs_indices, const Array& rhs_indices,
                        const std::string& prefix, bool sorted_indices = false) const {
        const auto& weight = get(prefix + ".weight");
        if (!has(prefix + ".scales")) {
            return mx::gather_mm(x, mx::swapaxes(weight, -1, -2),
                                 lhs_indices, rhs_indices, sorted_indices);
        }
        auto params = quant(prefix);
        return mx::gather_qmm(x, weight, get(prefix + ".scales"),
                             get(prefix + ".biases"), lhs_indices, rhs_indices, true,
                             params.group_size, params.bits, "affine", std::nullopt,
                             sorted_indices);
    }

    Array embedding(const Array& ids, const std::string& prefix) const {
        auto rows = mx::take(get(prefix + ".weight"), ids, 0);
        if (!has(prefix + ".scales")) {
            return rows;
        }
        auto params = quant(prefix);
        return mx::dequantize(rows, mx::take(get(prefix + ".scales"), ids, 0),
                              mx::take(get(prefix + ".biases"), ids, 0),
                              params.group_size, params.bits);
    }
};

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
        const auto* exact = std::getenv("VESPERFORGE_EXACT_ONLY");
        const auto* fast = std::getenv("VESPERFORGE_FAST_HOT_WEIGHTS");
        if ((!exact || std::string_view(exact) != "1") &&
            (!fast || std::string_view(fast) == "1")) {
            decode_hot_weights = &weights;
        }
    }

    ~DecodeHotWeightsScope() { decode_hot_weights = previous; }
    DecodeHotWeightsScope(const DecodeHotWeightsScope&) = delete;
    DecodeHotWeightsScope& operator=(const DecodeHotWeightsScope&) = delete;

private:
    const Weights* previous;
};
}
