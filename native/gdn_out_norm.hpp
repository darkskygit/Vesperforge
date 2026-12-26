#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "text_weights.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <string_view>

namespace vf::gdn_out_norm {

inline std::atomic<uint64_t> calls{0};

// Set VESPERFORGE_FLASH_GDN_OUT_NORM=0 to select the stock RMSNorm and gate path.
inline bool enabled() {
    const auto* value = std::getenv("VESPERFORGE_FLASH_GDN_OUT_NORM");
    return !value || std::string_view(value) != "0";
}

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
        #pragma clang fp contract(off)
        const uint lane = thread_index_in_simdgroup;
        const size_t base = size_t(threadgroup_position_in_grid.x) * 128u + size_t(lane) * 4u;
        float values[4];
        float sum = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            values[i] = float(y[base + i]);
            sum += values[i] * values[i];
        }
        const float inverse = metal::precise::rsqrt(simd_sum(sum) * (1.0f / 128.0f) + eps);
        for (uint i = 0; i < 4; ++i) {
            const float norm_f = W_F32
                ? (float(weight[lane * 4 + i]) * (values[i] * inverse))
                : float(X(weight[lane * 4 + i]) * X(values[i] * inverse));
            const float gate_in = float(z[base + i]);
            const float tail = 1.0f / (1.0f + metal::precise::exp(metal::abs(gate_in)));
            const float sigmoid = gate_in < 0.0f ? tail : 1.0f - tail;
            const float gate = SILU ? gate_in * sigmoid : sigmoid;
            out[base + i] = X(norm_f * gate);
        }
        )metal");
    const bool w_f32 = weight.dtype() == mx::float32;
    return kernel({y, z, weight, Array(eps, mx::float32)}, {y.shape()}, {y.dtype()},
                  {static_cast<int>(y.size() / 4), 1, 1}, {32, 1, 1},
                  {{"X", y.dtype()}, {"W", weight.dtype()}, {"W_F32", w_f32}, {"SILU", silu}},
                  std::nullopt, false, stream)[0];
}

inline bool probe(bool silu, mx::Dtype y_dtype, mx::Dtype w_dtype) {
    struct StreamDrainGuard {
        mx::Stream s;
        ~StreamDrainGuard() noexcept {
            try {
                mx::synchronize(s);
            } catch (...) {
            }
        }
    };
    try {
        const auto stream = vf::new_stream(mx::Device::gpu);
        const StreamDrainGuard drain{stream};
        const mx::Shape shape{1, 16, 48, 128};
        const auto make = [&](const mx::Shape& dims, mx::Dtype dtype, uint64_t seed, float scale) {
            return mx::astype(mx::random::normal(dims, mx::float32, 0.f, scale,
                                                 mx::random::key(seed), stream),
                              dtype, stream);
        };
        const auto y = make(shape, y_dtype, 52831u, 1.f);
        const auto z = make(shape, y_dtype, 87311u, 5.f);
        const auto w = make({128}, w_dtype, 41123u, 1.f);
        const auto actual = fused(y, z, w, 1e-6f, silu, stream);
        const auto expected = reference(y, z, w, 1e-6f, silu, stream);
        return mx::array_equal(mx::view(actual, mx::uint16, stream),
                               mx::view(expected, mx::uint16, stream), false, stream).item<bool>();
    } catch (const std::exception&) {
        return false;
    }
}

inline bool qualified(bool silu, mx::Dtype y_dtype, mx::Dtype w_dtype) {
    if ((y_dtype != mx::bfloat16 && y_dtype != mx::float16) ||
        (w_dtype != y_dtype && w_dtype != mx::float32)) {
        return false;
    }
    const size_t slot = (silu ? 4u : 0u) +
                        (y_dtype == mx::float16 ? 2u : 0u) +
                        (w_dtype == mx::float32 ? 1u : 0u);
    static std::array<std::once_flag, 8> flags{};
    static std::array<bool, 8> matched{};
    std::call_once(flags[slot], [&] {
        matched[slot] = probe(silu, y_dtype, w_dtype);
    });
    return matched[slot];
}

inline bool prewarm(bool silu, mx::Dtype y_dtype, mx::Dtype w_dtype) {
    return qualified(silu, y_dtype, w_dtype);
}

inline Array run(const Array& y, const Array& z, const Array& weight, float eps, bool silu) {
    if (enabled() && mx::default_device() == mx::Device::gpu &&
        (y.dtype() == mx::bfloat16 || y.dtype() == mx::float16) &&
        z.dtype() == y.dtype() &&
        (weight.dtype() == y.dtype() || weight.dtype() == mx::float32) &&
        y.ndim() == 4 && y.shape(0) >= 1 && y.shape(1) >= 1 &&
        y.shape(2) >= 1 && y.shape(3) == 128 &&
        y.size() > 0 &&
        (y.size() / 4) <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
        z.shape() == y.shape() && weight.shape() == mx::Shape{128} &&
        qualified(silu, y.dtype(), weight.dtype())) {
        calls.fetch_add(1, std::memory_order_relaxed);
        return fused(y, z, weight, eps, silu);
    }
    return reference(y, z, weight, eps, silu);
}

} // namespace vf::gdn_out_norm
