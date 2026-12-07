#pragma once

#include "metal_kernel.hpp"
#include "text_weights.hpp"
#include "glm_decode_profile.hpp"
#include "vendor/omlx_glm/hc_mix_source.hpp"

#include <array>
#include <cstdint>

namespace vf::glm_hc_mix {

inline constexpr int streams = 4;
inline constexpr int hidden = 4096;
inline constexpr int outputs = streams * (streams + 2);
inline thread_local uint64_t calls = 0;
inline thread_local std::array<uint64_t, 5> dispatches_by_width{};

inline bool enabled() {
    return glm_decode_profile::hc_mix_widths() != 0;
}

inline bool supports_residual(const Array& residual) {
    return mx::default_device() == mx::Device::gpu &&
        residual.dtype() == mx::bfloat16 && residual.ndim() == 3 &&
        residual.shape(1) == streams && residual.shape(2) == hidden;
}

inline bool supports_weight(const Array& weight) {
    return (weight.dtype() == mx::bfloat16 || weight.dtype() == mx::float32) &&
        weight.shape() == mx::Shape{outputs, streams * hidden};
}

inline Array project(const Array& residual, const Array& weight, float eps) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm53_hc_mix_rms_gemv", {"x", "fn", "eps"}, {"mixes"},
        omlx_glm::hc_mix_source);
    constexpr int input = streams * hidden;
    const int rows = residual.shape(0);
    calls += rows;
    ++dispatches_by_width.at(rows);
    return kernel({residual, weight, mx::reshape(Array(eps), {1})}, {{rows, outputs}}, {mx::float32},
                  {256 * outputs, rows, 1}, {256, 1, 1},
                  {{"T", residual.dtype()}, {"HCD", input}, {"MIX", outputs}}, std::nullopt, false, {})[0];
}

} // namespace vf::glm_hc_mix
