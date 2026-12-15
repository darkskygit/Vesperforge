#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "text_weights.hpp"

#include <cstdlib>
#include <string_view>

namespace vf::gdn_out_norm {

inline Array reference(const Array& y, const Array& z, const Array& weight, float eps,
                       bool silu, mx::StreamOrDevice stream = {}) {
    auto norm = mx::fast::rms_norm(y, weight, eps, stream);
    const auto input = mx::astype(z, mx::float32, stream);
    auto gate = mx::sigmoid(input, stream);
    if (silu) {
        gate = mx::multiply(input, gate, stream);
    }
    return mx::astype(mx::multiply(mx::astype(norm, mx::float32, stream), gate, stream),
                      y.dtype(), stream);
}

inline Array fused(const Array& y, const Array& z, const Array& weight, float eps,
                   bool silu, mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_gdn_out_norm", {"y", "z", "weight", "eps"}, {"out"}, R"metal(
        const uint lane = thread_index_in_simdgroup;
        const uint base = threadgroup_position_in_grid.x * 128 + lane * 4;
        float values[4];
        float sum = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            values[i] = float(y[base + i]);
            sum += values[i] * values[i];
        }
        const float inverse = metal::precise::rsqrt(simd_sum(sum) * (1.0f / 128.0f) + eps);
        for (uint i = 0; i < 4; ++i) {
            const X norm = weight[lane * 4 + i] * X(values[i] * inverse);
            const float gate_in = float(z[base + i]);
            const float tail = 1.0f / (1.0f + metal::precise::exp(metal::abs(gate_in)));
            const float sigmoid = gate_in < 0.0f ? tail : 1.0f - tail;
            const float gate = SILU ? gate_in * sigmoid : sigmoid;
            out[base + i] = X(float(norm) * gate);
        }
        )metal");
    return kernel({y, z, weight, Array(eps)}, {y.shape()}, {y.dtype()},
                  {static_cast<int>(y.size() / 4), 1, 1}, {32, 1, 1},
                  {{"X", y.dtype()}, {"SILU", silu}}, std::nullopt, false, stream)[0];
}

inline bool probe(bool silu) {
    try {
        const auto stream = vf::new_stream(mx::Device::gpu);
        const mx::Shape shape{1, 16, 48, 128};
        const auto make = [&](const mx::Shape& dims, uint64_t seed, float scale) {
            return mx::astype(mx::random::normal(dims, mx::float32, 0.f, scale,
                                                mx::random::key(seed), stream),
                              mx::bfloat16, stream);
        };
        const auto y = make(shape, 52831u, 1.f);
        const auto z = make(shape, 87311u, 5.f);
        const auto w = make({128}, 41123u, 1.f);
        const auto actual = fused(y, z, w, 1e-6f, silu, stream);
        const auto expected = reference(y, z, w, 1e-6f, silu, stream);
        return mx::array_equal(mx::view(actual, mx::uint16, stream),
                               mx::view(expected, mx::uint16, stream), false, stream).item<bool>();
    } catch (const std::exception&) {
        return false;
    }
}

inline bool qualified(bool silu) {
    if (silu) {
        static const bool matched = probe(true);
        return matched;
    }
    static const bool matched = probe(false);
    return matched;
}

inline Array run(const Array& y, const Array& z, const Array& weight, float eps, bool silu) {
    static const bool enabled = [] {
        const auto* value = std::getenv("VESPERFORGE_FLASH_GDN_OUT_NORM");
        return !value || std::string_view(value) == "1";
    }();
    if (enabled && mx::default_device() == mx::Device::gpu && y.dtype() == mx::bfloat16 &&
        z.dtype() == y.dtype() && weight.dtype() == y.dtype() &&
        y.ndim() == 4 && y.shape(1) >= 64 && y.shape(-1) == 128 &&
        z.shape() == y.shape() && weight.shape() == mx::Shape{128} && qualified(silu)) {
        return fused(y, z, weight, eps, silu);
    }
    return reference(y, z, weight, eps, silu);
}

} // namespace vf::gdn_out_norm
