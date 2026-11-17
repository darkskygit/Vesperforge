#pragma once

#include "row_exact_qmv.hpp"

#include <mlx/mlx.h>
#include <cstdint>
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
        auto params = quant(prefix);
        auto rows = mx::gather_qmm(mx::expand_dims(x, -2),
                                   mx::expand_dims(weight, 0),
                                   mx::expand_dims(get(prefix + ".scales"), 0),
                                   mx::expand_dims(get(prefix + ".biases"), 0),
                                   std::nullopt, mx::zeros({x.shape(0)}, mx::uint32),
                                   true, params.group_size, params.bits);
        return mx::squeeze(rows, -2);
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
