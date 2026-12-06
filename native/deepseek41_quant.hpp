#pragma once

#include <mlx/mlx.h>
#include <optional>

namespace vf::dsv41 {

// Packed E4M3 codes and one E8M0 exponent per 32 input columns.
struct Woa8View {
    const mlx::core::array& packed;
    const mlx::core::array& scales;

    bool matches(const mlx::core::array& bf16) const {
        namespace mx = mlx::core;
        if (bf16.dtype() != mx::bfloat16 || packed.dtype() != mx::uint32 ||
            scales.dtype() != mx::uint8 || bf16.ndim() < 2 ||
            bf16.ndim() != packed.ndim() || bf16.ndim() != scales.ndim() ||
            bf16.shape(-1) % 32 || packed.shape(-1) != bf16.shape(-1) / 4 ||
            scales.shape(-1) != bf16.shape(-1) / 32) {
            return false;
        }
        for (int axis = 0, outer = static_cast<int>(bf16.ndim()) - 1; axis < outer; ++axis) {
            if (bf16.shape(axis) != packed.shape(axis) || bf16.shape(axis) != scales.shape(axis)) {
                return false;
            }
        }
        return true;
    }

    mlx::core::array project(const mlx::core::array& x, mlx::core::StreamOrDevice stream = {}) const {
        return mlx::core::quantized_matmul(x, packed, scales, std::nullopt, true,
                                            32, 8, "mxfp8", stream);
    }

    // Run on grouped inputs and weights using the same layout as the stock projection.
    bool matches_stock(const mlx::core::array& x, const mlx::core::array& bf16,
                       mlx::core::StreamOrDevice stream = {}, bool exact_rows = false) const {
        namespace mx = mlx::core;
        if (!matches(bf16) || x.dtype() != mx::bfloat16) {
            return false;
        }
        auto unpacked = mx::dequantize(packed, scales, std::nullopt, 32, 8,
                                       "mxfp8", std::nullopt, mx::bfloat16, stream);
        auto transposed = mx::swapaxes(bf16, -2, -1, stream);
        auto reference = exact_rows
            ? mx::squeeze(mx::matmul(mx::expand_dims(x, 2, stream),
                                    mx::expand_dims(transposed, 1, stream), stream), 2, stream)
            : mx::matmul(x, transposed, stream);
        auto projected = exact_rows
            ? mx::squeeze(mx::quantized_matmul(mx::expand_dims(x, 2, stream),
                     mx::expand_dims(packed, 1, stream), mx::expand_dims(scales, 1, stream),
                     std::nullopt, true, 32, 8, "mxfp8", stream), 2, stream)
            : project(x, stream);
        auto same_bits = [&](const mx::array& a, const mx::array& b) {
            return mx::array_equal(mx::view(a, mx::uint16, stream),
                                   mx::view(b, mx::uint16, stream), false, stream).item<bool>();
        };
        return same_bits(bf16, unpacked) && same_bits(reference, projected);
    }
};

} // namespace vf::dsv41
