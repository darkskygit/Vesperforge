#pragma once

// Experimental dense affine Q8_g64 tile. Shares the Apache-2.0 double-buffered
// weight loader and NAX accumulation with the routed prefill tile.
#include "flash_prefill_moe.hpp"

namespace vf::glm_q8_prefill_qmm {

inline constexpr int tile = 64;
inline constexpr int group_size = 64;
inline constexpr int bits = 8;

inline bool requested() {
    const auto* flag = std::getenv("VESPERFORGE_GLM_NAX_Q8_PREFILL");
    return flag && std::string_view(flag) == "1" && mx::default_device() == mx::Device::gpu;
}

inline bool supports(const Array& x, const Array& packed, const Array& scales, const Array& biases) {
    if (x.ndim() != 2 || x.dtype() != mx::bfloat16 || x.shape(0) < 128 || packed.ndim() != 2) {
        return false;
    }
    const int k = x.shape(1), n = packed.shape(0);
    return n > 0 && k > 0 && n % tile == 0 && k % tile == 0 &&
        packed.dtype() == mx::uint32 && packed.shape() == mx::Shape{n, k / 4} &&
        scales.shape() == mx::Shape{n, k / group_size} && biases.shape() == scales.shape() &&
        scales.dtype() == x.dtype() && biases.dtype() == x.dtype();
}

inline Array run(const Array& x, const Array& packed, const Array& scales, const Array& biases) {
    const int rows = x.shape(0), k = x.shape(1), n = packed.shape(0);
    static const auto kernel = mx::fast::metal_kernel(
        "vf_glm_dense_q8_prefill_qmm", {"x", "packed", "scales", "biases", "dims"}, {"y"},
        R"metal(
        using Q = omlx_gqmm::AffineQ<T, 64, 8>;
        using G = omlx_gqmm::Geo<64, 64>;
        constexpr int padded_k = 64 + 16 / sizeof(T);
        threadgroup T weights[2 * 64 * padded_k];
        const uint row = threadgroup_position_in_grid.y * 64;
        const uint4 desc(row, 0, min(64u, uint(dims[0]) - row), 0);
        const int col = int(threadgroup_position_in_grid.x) * 64;
        Q q{scales, biases};
        omlx_gqmm::gather_db<T, Q, G>(x, nullptr, (const device uint8_t*)packed, q, desc,
                                     col, y, dims[1], dims[2], weights,
                                     simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        )metal", flash_prefill_moe::metal_header());

    return kernel({x, packed, scales, biases, Array({rows, n, k})}, {{rows, n}}, {x.dtype()},
                  {n / tile * 128, (rows + tile - 1) / tile, 1}, {128, 1, 1},
                  {{"T", x.dtype()}}, std::nullopt, false, {})[0];
}

// A one-hot activation exposes the affine value for a known column. Vary the
// weight row, K group, and packed byte position to qualify the launch and
// layout without relying on the approximate long-dot arithmetic.
inline bool probe() {
    try {
        const auto stream = mx::new_stream(mx::default_device());
        const mx::StreamContext scope(stream);
        constexpr int rows = 133, n = 192, k = 256;
        const auto feature = mx::arange(k, mx::int32);
        const auto row = mx::arange(rows, mx::int32);
        const auto chosen = mx::remainder(row * 71, Array(k));
        const auto x = mx::astype(feature == mx::expand_dims(chosen, 1), mx::bfloat16);
        const auto index = mx::arange(n * k / 4, mx::uint32);
        const auto packed = mx::reshape(index * 0x01030507u + 0x090b0d0fu, {n, k / 4});
        const auto scale_index = mx::reshape(mx::arange(n * k / group_size, mx::int32),
                                              {n, k / group_size});
        const auto scales = mx::astype((mx::remainder(scale_index, Array(3)) + 1) * 0.015625f,
                                       mx::bfloat16);
        const auto biases = mx::astype((mx::remainder(scale_index, Array(11)) - 5) * 0.125f,
                                       mx::bfloat16);
        auto stock = mx::quantized_matmul(x, packed, scales, biases, true, group_size, bits);
        return mx::array_equal(run(x, packed, scales, biases), stock).item<bool>();
    } catch (const std::exception&) {
        return false;
    }
}

inline bool available() {
    // The device may compile the custom kernel even when the installed MLX
    // library was built without NAX. Qualify the custom kernel directly.
    static const bool qualified = probe();
    return qualified;
}

} // namespace vf::glm_q8_prefill_qmm
