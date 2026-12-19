#pragma once

#include "metal41_nax.hpp"
#include "metal_kernel.hpp"
#include "vendor/kq_verify_nax.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace vf::nax_verify_qmv {

namespace mx = mlx::core;

inline thread_local std::array<uint64_t, 9> calls{};

inline bool available() {
    return mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available();
}

inline constexpr bool supported_bits(int bits) {
    return bits == 4 || bits == 5 || bits == 6 || bits == 8;
}

// Groups of 64 and 128 always qualify. Groups of 32 qualify only with `group32`, which the
// explicit `c_verify_nax_qmv_g32` plan bit sets.
inline constexpr bool supported_group(int group_size, bool group32) {
    return group_size == 64 || group_size == 128 || (group32 && group_size == 32);
}

inline bool supported_weights(const mx::array& w, const mx::array& scales,
                              const mx::array& biases, int group_size, int bits, bool group32) {
    if (!supported_bits(bits) || !supported_group(group_size, group32) ||
        w.ndim() != 2 || w.dtype() != mx::uint32 || w.shape(0) < 128 || w.shape(0) % 128 != 0 ||
        scales.ndim() != 2 || scales.dtype() != mx::bfloat16 ||
        scales.shape(0) != w.shape(0) || scales.shape(1) < 1 ||
        biases.ndim() != 2 || biases.dtype() != mx::bfloat16 || biases.shape() != scales.shape()) {
        return false;
    }
    const int64_t k = int64_t(scales.shape(1)) * group_size;
    const int64_t packed_bits = k * bits;
    return k <= std::numeric_limits<int>::max() &&
           packed_bits % 32 == 0 && w.shape(1) == packed_bits / 32;
}

inline bool supported(const mx::array& x, const mx::array& w, const mx::array& scales,
                      const mx::array& biases, int group_size, int bits, bool group32) {
    return available() && x.ndim() == 2 && x.dtype() == mx::bfloat16 &&
           x.shape(0) >= 1 && x.shape(0) <= 8 &&
           supported_weights(w, scales, biases, group_size, bits, group32) &&
           x.shape(1) == scales.shape(1) * group_size;
}

inline int grid_splits(int n, int k, int group_size) {
    constexpr size_t max_rows = 8;
    const int groups = n / 32;
    const int target_tgs = vf::is_small_apple11_gpu() ? (vf::device_gpu_cores() * 24) : 1280;
    int splits = std::min(16, (target_tgs + groups - 1) / groups);
    while (splits > 1 && ((k / group_size) % splits != 0 ||
           size_t(splits) * max_rows * size_t(n) * sizeof(float) > (4u << 20))) {
        --splits;
    }
    return splits;
}

inline mx::array finite_affine_expr(const mx::array& scales, const mx::array& biases, int bits) {
    if (!supported_bits(bits) || scales.size() == 0 || scales.shape() != biases.shape()) {
        return mx::array(false);
    }
    return mx::all(mx::isfinite(scales)) && mx::all(mx::isfinite(biases));
}

inline bool finite_affine(const mx::array& scales, const mx::array& biases, int bits) {
    auto safe = finite_affine_expr(scales, biases, bits);
    mx::eval(safe);
    return safe.item<bool>();
}

namespace detail {

inline mx::array launch(const mx::array& x, const mx::array& w, const mx::array& scales,
                        const mx::array& biases, int group_size, int bits, int splits, mx::Dtype out_type) {
    // Read dimensions from the input so these pipelines also serve unseen model shapes.
    static const auto grid = vf::metal_kernel(
        "vf_nax_verify_grid", {"x", "w", "scales", "biases"}, {"partials"},
        source::grid_split_source, source::metal_header);
    static const auto accumulate = vf::metal_kernel(
        "vf_nax_verify_accumulate", {"partials"}, {"out"}, source::accumulate_source);
    const int m = x.shape(0), n = w.shape(0);
    const bool direct = splits == 1;
    const auto partial_type = direct ? out_type : mx::float32;
    const mx::Shape shape = direct ? mx::Shape{m, n} : mx::Shape{splits, m, n};
    auto partials = grid(
        {x, w, scales, biases}, {shape}, {partial_type}, {n, 1, splits}, {128, 1, 1},
        {{"T", partial_type}, {"DIRECT", direct}, {"BITS", bits}, {"GS", group_size}},
        std::nullopt, false, {})[0];
    if (direct) {
        return partials;
    }
    constexpr int threads = 256;
    const int padded = ((m * n + threads - 1) / threads) * threads;
    return accumulate(
        {partials}, {{m, n}}, {out_type}, {padded, 1, 1}, {threads, 1, 1},
        {{"T", out_type}}, std::nullopt, false, {})[0];
}

} // namespace detail

inline std::optional<mx::array> project(const mx::array& x, const mx::array& w,
                                        const mx::array& scales, const mx::array& biases,
                                        int group_size, int bits, bool group32, bool prevalidated = false) {
    if (!supported(x, w, scales, biases, group_size, bits, group32) ||
        (!prevalidated && !finite_affine(scales, biases, bits))) {
        return std::nullopt;
    }
    const int splits = grid_splits(w.shape(0), x.shape(1), group_size);
    auto out = detail::launch(x, w, scales, biases, group_size, bits, splits, mx::bfloat16);
    ++calls[x.shape(0)];
    return out;
}

inline void prewarm(int bits = 4, int group_size = 64) {
    if (!available()) {
        return;
    }
    const int k = 2 * group_size;
    const auto x = mx::zeros({1, k}, mx::bfloat16);
    const auto w = mx::zeros({128, k * bits / 32}, mx::uint32);
    const auto affine = mx::zeros({128, 2}, mx::bfloat16);
    mx::eval(detail::launch(x, w, affine, affine, group_size, bits, 1, mx::bfloat16),
             detail::launch(x, w, affine, affine, group_size, bits, 2, mx::bfloat16));
}

} // namespace vf::nax_verify_qmv
