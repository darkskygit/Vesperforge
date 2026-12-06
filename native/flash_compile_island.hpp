#pragma once

// Flash and Qwen4 decode PLE gate as one mx::compile island.
//
// A decode row of the PLE layer runs three grouped RMS norms, the key/query gate and
// the gated values as about 40 small MLX kernels. This island traces the same
// operations once per input signature and replays them as a few fused kernels: MLX
// fuses the elementwise runs between the four row reductions, and each reduction keeps
// its stock kernel. The island holds no arrays. Activations and norm weights are
// inputs, so a weight reload never meets a stale capture. The row width comes from the
// input shapes, and MLX keys each trace by (default stream, shapes, dtypes), so one
// geometry on one stream traces once.
//
// The island covers one row only: every decode, MTP verification and batch lane calls
// it with the same [1, 4 * H] signature, whatever the row count of the step. The causal
// convolution and its cache tail stay outside.
//
// tests/native_flash_compile.cpp checks the island against the eager PLE gate at 0 ULP.
// VESPERFORGE_FLASH_COMPILE_ISLAND=0 selects the eager control.

#include "text_weights.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <utility>
#include <vector>

namespace vf::flash_compile_island {

inline constexpr int streams = 4;
inline constexpr float norm_eps = 1e-6f;

struct Counts {
    std::atomic<uint64_t> traces{0};
    std::atomic<uint64_t> calls{0};
};
inline Counts counts;

inline bool enabled() {
    const auto* flag = std::getenv("VESPERFORGE_FLASH_COMPILE_ISLAND");
    return !flag || std::string_view(flag) != "0";
}

// x [rows, 4, H] and weight [4, H]: the arithmetic of ple_detail::grouped_rms_stock.
inline Array grouped_rms(const Array& x, const Array& weight) {
    auto y = mx::astype(x, mx::float32);
    y = mx::multiply(y, mx::rsqrt(mx::add(mx::mean(mx::square(y), -1, true), Array(norm_eps))));
    auto scale = mx::add(Array(1.0f), mx::astype(weight, mx::float32));
    return mx::astype(mx::multiply(y, scale), x.dtype());
}

// Inputs: hidden [1, C], key projection [1, C], values [1, H], norm_key, norm_query and
// norm_conv weights [C]. Outputs: the gated values and their norm, both [1, C].
inline std::vector<Array> ple_gate_graph(const std::vector<Array>& in) {
    counts.traces.fetch_add(1, std::memory_order_relaxed);
    const int width = in[0].shape(1);
    const int hidden = width / streams;
    const mx::Shape groups{-1, streams, hidden};
    const mx::Shape weight_groups{streams, hidden};
    const auto keys = grouped_rms(mx::reshape(in[1], groups), mx::reshape(in[3], weight_groups));
    const auto queries = grouped_rms(mx::reshape(in[0], groups), mx::reshape(in[4], weight_groups));
    auto gate = mx::sum(mx::multiply(keys, queries), -1, true);
    gate = mx::divide(gate, Array(std::sqrt(static_cast<float>(hidden)), gate.dtype()));
    gate = mx::multiply(mx::sign(gate),
                        mx::sqrt(mx::maximum(mx::abs(gate), Array(1e-6f, gate.dtype()))));
    const auto gated = mx::multiply(mx::sigmoid(gate), mx::expand_dims(in[2], 1));
    const auto normed = grouped_rms(gated, mx::reshape(in[5], weight_groups));
    return {mx::reshape(gated, {-1, width}), mx::reshape(normed, {-1, width})};
}

inline bool supported(const Array& hidden, const Array& key_proj, const Array& values,
                      const Array& norm_key, const Array& norm_query, const Array& norm_conv) {
    if (mx::default_device() != mx::Device::gpu || hidden.ndim() != 2 || hidden.shape(0) != 1 ||
        hidden.dtype() != mx::bfloat16) {
        return false;
    }
    const int width = hidden.shape(1);
    if (width % streams != 0 || key_proj.shape() != hidden.shape() || key_proj.dtype() != hidden.dtype() ||
        values.shape() != mx::Shape{1, width / streams} || values.dtype() != hidden.dtype()) {
        return false;
    }
    for (const auto* weight : {&norm_key, &norm_query, &norm_conv}) {
        if (weight->shape() != mx::Shape{width}) {
            return false;
        }
    }
    return true;
}

// Returns {gated, normed} for one row.
inline std::pair<Array, Array> ple_gate(const Array& hidden, const Array& key_proj, const Array& values,
                                        const Array& norm_key, const Array& norm_query,
                                        const Array& norm_conv) {
    static const auto compiled = mx::compile(+[](const std::vector<Array>& in) { return ple_gate_graph(in); });
    counts.calls.fetch_add(1, std::memory_order_relaxed);
    auto out = compiled({hidden, key_proj, values, norm_key, norm_query, norm_conv});
    return {std::move(out[0]), std::move(out[1])};
}

}  // namespace vf::flash_compile_island
