#pragma once

#include "precision.hpp"
#include "vendor/omlx_row_exact_qmv/source.hpp"

#include <mlx/mlx.h>
#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace vf::row_exact_qmv {
namespace mx = mlx::core;
using mx::array;

inline thread_local std::array<uint64_t, 9> calls{};
inline thread_local uint64_t paired_four_calls = 0;

// `VESPERFORGE_BATCH_ROW_EXACT_QMV` is parsed by Rust into the call's routing.
inline bool enabled() {
    return precision::current().row_exact_qmv();
}

inline bool supports(const array& x, const array& w, const array& scales, const array& biases,
                     int group, int bits) {
    if (x.ndim() != 2 || x.shape(0) < 2 || x.shape(0) > 8 || (x.shape(0) > 4 && x.shape(0) % 2 != 0) ||
        (x.dtype() != mx::bfloat16 && x.dtype() != mx::float16) ||
        w.ndim() != 2 || w.dtype() != mx::uint32 || w.shape(0) <= 0 || w.shape(0) % 2 != 0 ||
        scales.dtype() != x.dtype() || biases.dtype() != x.dtype() ||
        (group != 32 && group != 64 && group != 128) ||
        (bits != 2 && bits != 3 && bits != 4 && bits != 5 && bits != 6 && bits != 8)) {
        return false;
    }

    const int k = x.shape(1);
    const int pack = bits == 3 || bits == 5 ? 8 : (bits == 6 ? 4 : 32 / bits);
    const int lane_k = pack * (bits == 2 ? 1 : 2);
    const mx::Shape affine{w.shape(0), k / group};
    // Accept stock qmv_fast only. Small qmv_quad and generic qmv stay on MLX.
    return k > 0 && k % (32 * lane_k) == 0 && k % group == 0 &&
           group % lane_k == 0 && w.shape(1) == static_cast<int64_t>(k) * bits / 32 &&
           scales.shape() == affine && biases.shape() == affine;
}

template<int Group, int Bits>
array launch(const array& x, const array& w, const array& scales, const array& biases,
             int rows_per_tile) {
    static const auto kernel = [] {
        auto code = std::string("#define ROW_EXACT_UNROLL\n") + omlx_row_exact_qmv::header;
        const auto set = [&code](std::string_view key, int value) {
            code.replace(code.find(key), key.size(), std::to_string(value));
        };
        set("__BITS__", Bits);
        set("__GS__", Group);
        set("__FAST__", 1);
        return mx::fast::metal_kernel("vf_row_exact_qmv_b" + std::to_string(Bits) + "_g" +
            std::to_string(Group), {"x", "w", "scales", "biases"}, {"y"},
            omlx_row_exact_qmv::source, code, true);
    }();
    const int rows = x.shape(0), n = w.shape(0);
    // Keep two SIMD groups. Every row reuses the same decoded weights within the tile.
    const int rps = n % 8 == 0 ? 4 : (n % 4 == 0 ? 2 : 1);
    return kernel({x, w, scales, biases}, {{rows, n}}, {x.dtype()},
        {32, 2 * (rows / rows_per_tile), n / (2 * rps)}, {32, 2, 1},
        {{"T", x.dtype()}, {"K_SIZE", x.shape(1)}, {"N_SIZE", n},
         {"ROWS", rows_per_tile}, {"RPS", rps}},
        std::nullopt, false, {})[0];
}

template<int Group>
array dispatch(const array& x, const array& w, const array& scales, const array& biases,
               int bits, int rows_per_tile) {
    switch (bits) {
        case 2: return launch<Group, 2>(x, w, scales, biases, rows_per_tile);
        case 3: return launch<Group, 3>(x, w, scales, biases, rows_per_tile);
        case 4: return launch<Group, 4>(x, w, scales, biases, rows_per_tile);
        case 5: return launch<Group, 5>(x, w, scales, biases, rows_per_tile);
        case 6: return launch<Group, 6>(x, w, scales, biases, rows_per_tile);
        case 8: return launch<Group, 8>(x, w, scales, biases, rows_per_tile);
    }
    throw std::invalid_argument("unsupported row QMV bit width");
}

inline std::optional<array> project(const array& x, const array& w, const array& scales,
                                     const array& biases, int group, int bits,
                                     bool pair_four = false) {
    if (!supports(x, w, scales, biases, group, bits)) {
        return std::nullopt;
    }
    const int rows = x.shape(0);
    const bool paired = pair_four && rows == 4;
    // Six and eight rows (two verification rows per lane at widths 3 and 4) share each
    // weight word across tiles of three or four rows (an eight-row tile spills registers);
    // a vocabulary-wide output keeps two-row tiles, which M5 Ultra runs faster at 8 rows
    // (lm_head 248320 x 2048 q6: 2.09 ms against 2.37-2.43 ms for four-row tiles).
    const int rows_per_tile = paired ? 2
        : rows > 4 ? (w.shape(0) >= 65536 ? 2 : rows / 2)
                   : rows;
    auto y = group == 32 ? dispatch<32>(x, w, scales, biases, bits, rows_per_tile)
           : group == 64 ? dispatch<64>(x, w, scales, biases, bits, rows_per_tile)
                         : dispatch<128>(x, w, scales, biases, bits, rows_per_tile);
    ++calls[rows];
    paired_four_calls += paired;
    return y;
}

} // namespace vf::row_exact_qmv
