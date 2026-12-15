#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "text_weights.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <utility>

namespace vf::flash_moe_epilogue {

// Flash-Next 80B (H 2560, top-10); Qwen4-35B-A3B runs the same epilogue at (H 2048, top-8).
inline constexpr int hidden = 2560;
inline constexpr int top_k = 10;

inline constexpr bool supported_geometry(int h, int k) {
    return (h == 2560 && k == 10) || (h == 2048 && k == 8);
}

struct Usage {
    uint64_t probe_passed = 0;
    uint64_t route_map_calls = 0;
    uint64_t combine_calls = 0;
    uint64_t routed_rows = 0;
};

inline thread_local Usage usage;

inline bool requested() {
    const auto* setting = std::getenv("VESPERFORGE_FLASH_MOE_EPILOGUE");
    return (!setting || std::string_view(setting) != "0") &&
           mx::default_device() == mx::Device::gpu;
}

inline bool eligible(const Array& x, const Array& scores, int k) {
    return mx::default_device() == mx::Device::gpu &&
           x.dtype() == mx::bfloat16 && scores.dtype() == mx::bfloat16 &&
           x.ndim() == 2 && scores.ndim() == 2 && supported_geometry(x.shape(1), k) &&
           x.shape(0) > 0 && x.shape(0) == scores.shape(0) && scores.shape(1) == k;
}

inline std::pair<Array, Array> invert_order(const Array& order, int k = top_k,
                                            mx::StreamOrDevice stream = {}) {
    const int routes = order.shape(0);
    if (mx::default_device() != mx::Device::gpu || routes <= 0 || k <= 0) {
        return {
            mx::floor_divide(order, Array(k, mx::uint32), stream),
            mx::argsort(order, stream),
        };
    }
    static const auto kernel = vf::metal_kernel(
        "vf_flash_moe_invert_order", {"order", "n"}, {"row_map", "inverse"},
        R"metal(
        const uint i = thread_position_in_grid.x;
        if (i < n) {
            const uint o = order[i];
            row_map[i] = o / uint(K);
            inverse[o] = i;
        }
        )metal");
    auto sorted_order = mx::contiguous(
        order.dtype() == mx::uint32 ? order : mx::astype(order, mx::uint32, stream),
        false, stream);
    const int tg = std::min(routes, 256);
    const int grid_x = ((routes + tg - 1) / tg) * tg;
    auto out = kernel(
        {sorted_order, Array(static_cast<uint32_t>(routes))},
        {{routes}, {routes}}, {mx::uint32, mx::uint32},
        {grid_x, 1, 1}, {tg, 1, 1}, {{"K", k}},
        std::nullopt, false, stream);
    ++usage.route_map_calls;
    return {std::move(out[0]), std::move(out[1])};
}

inline Array combine_sorted(const Array& down, const Array& inverse, const Array& scores,
                            mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_flash_moe_combine_sorted", {"down", "inv", "scores"}, {"out"},
        R"metal(
        #pragma clang fp contract(off)
        const uint vec_col = thread_position_in_grid.x;
        const uint token = thread_position_in_grid.y;
        const uint lid = thread_position_in_threadgroup.x;
        const uint tpg = threads_per_threadgroup.x;
        const uint col = vec_col * 8;
        threadgroup uint s_idx[K];
        threadgroup T s_w[K];
        for (uint slot = lid; slot < uint(K); slot += tpg) {
            const size_t base = size_t(token) * uint(K) + slot;
            s_idx[slot] = inv[base];
            s_w[slot] = scores[base];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col < uint(H)) {
            // Replicate MLX col_reduce_small (lsize.y = 8) BF16 multiply + strided reduction order.
            T sums[8][8];
            for (int lane = 0; lane < 8; ++lane) {
                for (int j = 0; j < 8; ++j) {
                    sums[lane][j] = T(0);
                }
            }
            for (int slot = 0; slot < K; ++slot) {
                const vec<T, 8> v = *(const device vec<T, 8>*)(
                    down + size_t(s_idx[slot]) * uint(H) + col);
                const float w = float(s_w[slot]);
                const int lane = slot & 7;
                for (int j = 0; j < 8; ++j) {
                    const T p = T(float(v[j]) * w);
                    sums[lane][j] = T(float(p) + float(sums[lane][j]));
                }
            }
            vec<T, 8> res;
            for (int j = 0; j < 8; ++j) {
                T acc = sums[0][j];
                for (int lane = 1; lane < 8; ++lane) {
                    acc = T(float(sums[lane][j]) + float(acc));
                }
                res[j] = acc;
            }
            *(device vec<T, 8>*)(out + size_t(token) * uint(H) + col) = res;
        }
        )metal");

    const int rows = scores.shape(0);
    const int k = scores.shape(1);
    const int width = down.shape(-1);
    auto d = mx::contiguous(down, false, stream);
    auto inv = mx::contiguous(
        inverse.dtype() == mx::uint32 ? inverse : mx::astype(inverse, mx::uint32, stream),
        false, stream);
    auto s = mx::contiguous(
        scores.dtype() == d.dtype() ? scores : mx::astype(scores, d.dtype(), stream),
        false, stream);
    const int vec_cols = width / 8;
    const int tg = std::min(vec_cols, 64);
    const int grid_x = ((vec_cols + tg - 1) / tg) * tg;
    auto out = kernel(
        {d, inv, s}, {{rows, width}}, {d.dtype()},
        {grid_x, rows, 1}, {tg, 1, 1}, {{"T", d.dtype()}, {"H", width}, {"K", k}},
        std::nullopt, false, stream)[0];
    ++usage.combine_calls;
    usage.routed_rows += static_cast<uint64_t>(rows);
    return out;
}

inline bool exact_probe(mx::Stream stream, int probe_hidden = hidden, int probe_k = top_k) {
    constexpr int probe_rows = 97;
    constexpr int experts = 64;
    const int routes = probe_rows * probe_k;

    auto seq = mx::arange(routes, mx::uint32, stream);
    auto pick_ids = mx::remainder(
        mx::add(mx::multiply(seq, Array(17u), stream), Array(5u), stream),
        Array(static_cast<uint32_t>(experts), mx::uint32), stream);
    auto order = mx::argsort(pick_ids, stream);

    auto [row_map, inv] = invert_order(order, probe_k, stream);
    auto ref_row_map = mx::floor_divide(order, Array(probe_k, mx::uint32), stream);
    auto ref_inv = mx::argsort(order, stream);
    if (!mx::all(mx::equal(row_map, ref_row_map, stream), false, stream).item<bool>() ||
        !mx::all(mx::equal(inv, ref_inv, stream), false, stream).item<bool>()) {
        return false;
    }

    auto score_seq = mx::arange(routes, mx::float32, stream);
    auto scores = mx::reshape(
        mx::astype(
            mx::multiply(
                mx::add(mx::sin(mx::multiply(score_seq, Array(0.173f), stream), stream),
                        Array(1.1f), stream),
                Array(0.125f), stream),
            mx::bfloat16, stream),
        {probe_rows, probe_k}, stream);
    scores = mx::divide(scores, mx::sum(scores, -1, true, stream), stream);

    auto down_seq = mx::arange(routes * probe_hidden, mx::float32, stream);
    auto down = mx::reshape(
        mx::astype(mx::sin(mx::multiply(down_seq, Array(0.071f), stream), stream),
                   mx::bfloat16, stream),
        {routes, 1, probe_hidden}, stream);

    auto actual = combine_sorted(down, inv, scores, stream);
    auto unsorted = mx::reshape(mx::take(down, ref_inv, 0, stream),
                                {probe_rows, probe_k, probe_hidden}, stream);
    auto expected = mx::sum(
        mx::multiply(unsorted, mx::expand_dims(scores, -1, stream), stream),
        -2, false, stream);

    if (actual.shape() != expected.shape() || actual.dtype() != expected.dtype()) {
        return false;
    }
    auto equal = mx::equal(mx::view(actual, mx::uint16, stream),
                           mx::view(expected, mx::uint16, stream), stream);
    return mx::all(equal, false, stream).item<bool>();
}

// Probed once per geometry: the fused reduction matched stock MLX bit for bit.
inline bool qualified(int h, int k) {
    if (!supported_geometry(h, k)) {
        return false;
    }
    const auto probe = [](int ph, int pk) {
        try {
            return exact_probe(vf::new_stream(mx::default_device()), ph, pk);
        } catch (const std::exception&) {
            return false;
        }
    };
    if (h == 2048) {
        static const bool narrow = probe(2048, 8);
        return narrow;
    }
    static const bool wide = probe(2560, 10);
    return wide;
}

inline bool available(int h = hidden, int k = top_k) {
    if (!requested()) {
        return false;
    }
    const bool passed = qualified(h, k);
    usage.probe_passed = passed;
    return passed;
}

} // namespace vf::flash_moe_epilogue
