#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "text_weights.hpp"

#include <algorithm>
#include <atomic>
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
inline std::atomic<uint64_t> combine_shared_calls{0};

// Set VESPERFORGE_FLASH_MOE_EPILOGUE=0 to select the stock MoE epilogue path.
inline bool requested() {
    const auto* setting = std::getenv("VESPERFORGE_FLASH_MOE_EPILOGUE");
    return (!setting || std::string_view(setting) != "0") &&
           mx::default_device() == mx::Device::gpu;
}

// Set VESPERFORGE_FLASH_MOE_SHARED_EPILOGUE=0 to keep the separate shared expert add.
inline bool shared_requested() {
    const auto* setting = std::getenv("VESPERFORGE_FLASH_MOE_SHARED_EPILOGUE");
    return (!setting || std::string_view(setting) != "0") && requested();
}

inline bool eligible(const Array& x, const Array& scores, int k) {
    return mx::default_device() == mx::Device::gpu &&
           x.dtype() == mx::bfloat16 && scores.dtype() == mx::bfloat16 &&
           x.ndim() == 2 && scores.ndim() == 2 && supported_geometry(x.shape(1), k) &&
           x.shape(0) > 0 && x.shape(0) == scores.shape(0) && scores.shape(1) == k;
}

inline bool shared_eligible(const Array& down, const Array& inverse, const Array& scores,
                            const Array& shared_down, const Array& selector) {
    if (mx::default_device() != mx::Device::gpu ||
        down.dtype() != mx::bfloat16 || scores.dtype() != mx::bfloat16 ||
        shared_down.dtype() != mx::bfloat16 || selector.dtype() != mx::bfloat16 ||
        !mx::issubdtype(inverse.dtype(), mx::integer) ||
        scores.ndim() != 2 || scores.shape(0) <= 0 || scores.shape(1) <= 0 ||
        (down.ndim() != 2 && down.ndim() != 3)) {
        return false;
    }
    const int rows = scores.shape(0);
    const int k = scores.shape(1);
    const int width = down.shape(-1);
    if (!supported_geometry(width, k)) {
        return false;
    }
    const bool down_ok =
        (down.ndim() == 2 && down.shape(0) == rows * k) ||
        (down.ndim() == 3 && down.shape(0) == rows * k && down.shape(1) == 1);
    return down_ok &&
           inverse.ndim() == 1 && inverse.shape(0) == rows * k &&
           shared_down.ndim() == 2 && shared_down.shape(0) == rows && shared_down.shape(1) == width &&
           selector.ndim() == 2 && selector.shape(0) == rows && selector.shape(1) == 1 &&
           down.size() >= 8 && shared_down.size() >= 8;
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
        #pragma clang fp reassociate(off)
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
            T sums[8][8];
            for (int lane = 0; lane < 8; ++lane) {
                for (int j = 0; j < 8; ++j) {
                    sums[lane][j] = T(0);
                }
            }
            for (int slot = 0; slot < K; ++slot) {
                const size_t row_off = size_t(s_idx[slot]) * uint(H) + col;
                const vec<T, 4> v0 = vec<T, 4>(*(const device packed_vec<T, 4>*)(down + row_off));
                const vec<T, 4> v1 = vec<T, 4>(*(const device packed_vec<T, 4>*)(down + row_off + 4));
                const float w = float(s_w[slot]);
                const int lane = slot & 7;
                for (int j = 0; j < 4; ++j) {
                    const T p0 = T(float(v0[j]) * w);
                    sums[lane][j] = T(float(p0) + float(sums[lane][j]));
                    const T p1 = T(float(v1[j]) * w);
                    sums[lane][j + 4] = T(float(p1) + float(sums[lane][j + 4]));
                }
            }
            vec<T, 4> r0;
            vec<T, 4> r1;
            for (int j = 0; j < 4; ++j) {
                T acc0 = sums[0][j];
                T acc1 = sums[0][j + 4];
                for (int lane = 1; lane < 8; ++lane) {
                    acc0 = T(float(sums[lane][j]) + float(acc0));
                    acc1 = T(float(sums[lane][j + 4]) + float(acc1));
                }
                r0[j] = acc0;
                r1[j] = acc1;
            }
            const size_t out_off = size_t(token) * uint(H) + col;
            *(device packed_vec<T, 4>*)(out + out_off) = packed_vec<T, 4>(r0);
            *(device packed_vec<T, 4>*)(out + out_off + 4) = packed_vec<T, 4>(r1);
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

inline Array combine_sorted_add_shared_impl(const Array& down, const Array& inverse,
                                            const Array& scores, const Array& shared_down,
                                            const Array& selector, mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_flash_moe_combine_sorted_add_shared",
        {"down", "inv", "scores", "shared_down", "selector"}, {"out"},
        R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        const uint vec_col = thread_position_in_grid.x;
        const uint token = thread_position_in_grid.y;
        const uint lid = thread_position_in_threadgroup.x;
        const uint tpg = threads_per_threadgroup.x;
        const uint col = vec_col * 8;
        threadgroup uint s_idx[K];
        threadgroup T s_w[K];
        threadgroup T s_gate;
        for (uint slot = lid; slot < uint(K); slot += tpg) {
            const size_t base = size_t(token) * uint(K) + slot;
            s_idx[slot] = inv[base];
            s_w[slot] = scores[base];
        }
        if (lid == 0) {
            const T g = selector[token];
            const T tail = T(1) / (T(1) + metal::precise::exp(metal::abs(g)));
            s_gate = (g < T(0)) ? tail : (T(1) - tail);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col < uint(H)) {
            T sums[8][8];
            for (int lane = 0; lane < 8; ++lane) {
                for (int j = 0; j < 8; ++j) {
                    sums[lane][j] = T(0);
                }
            }
            for (int slot = 0; slot < K; ++slot) {
                const size_t row_off = size_t(s_idx[slot]) * uint(H) + col;
                const vec<T, 4> v0 = vec<T, 4>(*(const device packed_vec<T, 4>*)(down + row_off));
                const vec<T, 4> v1 = vec<T, 4>(*(const device packed_vec<T, 4>*)(down + row_off + 4));
                const float w = float(s_w[slot]);
                const int lane = slot & 7;
                for (int j = 0; j < 4; ++j) {
                    const T p0 = T(float(v0[j]) * w);
                    sums[lane][j] = T(float(p0) + float(sums[lane][j]));
                    const T p1 = T(float(v1[j]) * w);
                    sums[lane][j + 4] = T(float(p1) + float(sums[lane][j + 4]));
                }
            }
            const size_t out_off = size_t(token) * uint(H) + col;
            const vec<T, 4> sh0 = vec<T, 4>(*(const device packed_vec<T, 4>*)(shared_down + out_off));
            const vec<T, 4> sh1 = vec<T, 4>(*(const device packed_vec<T, 4>*)(shared_down + out_off + 4));
            const T sg = s_gate;
            vec<T, 4> r0;
            vec<T, 4> r1;
            for (int j = 0; j < 4; ++j) {
                T acc0 = sums[0][j];
                T acc1 = sums[0][j + 4];
                for (int lane = 1; lane < 8; ++lane) {
                    acc0 = T(float(sums[lane][j]) + float(acc0));
                    acc1 = T(float(sums[lane][j + 4]) + float(acc1));
                }
                const T scaled0 = sg * sh0[j];
                const T scaled1 = sg * sh1[j];
                r0[j] = acc0 + scaled0;
                r1[j] = acc1 + scaled1;
            }
            *(device packed_vec<T, 4>*)(out + out_off) = packed_vec<T, 4>(r0);
            *(device packed_vec<T, 4>*)(out + out_off + 4) = packed_vec<T, 4>(r1);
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
    auto sh = mx::contiguous(shared_down, false, stream);
    auto sel = mx::contiguous(selector, false, stream);
    const int vec_cols = width / 8;
    const int tg = std::min(vec_cols, 64);
    const int grid_x = ((vec_cols + tg - 1) / tg) * tg;
    return kernel(
        {d, inv, s, sh, sel}, {{rows, width}}, {d.dtype()},
        {grid_x, rows, 1}, {tg, 1, 1}, {{"T", d.dtype()}, {"H", width}, {"K", k}},
        std::nullopt, false, stream)[0];
}

inline Array combine_sorted_add_shared(const Array& down, const Array& inverse,
                                       const Array& scores, const Array& shared_down,
                                       const Array& selector, mx::StreamOrDevice stream = {}) {
    auto out = combine_sorted_add_shared_impl(down, inverse, scores, shared_down, selector, stream);
    ++usage.combine_calls;
    usage.routed_rows += static_cast<uint64_t>(scores.shape(0));
    combine_shared_calls.fetch_add(1, std::memory_order_relaxed);
    return out;
}

inline bool exact_probe(mx::Stream stream, int probe_hidden = hidden, int probe_k = top_k) {
    struct UsageGuard {
        Usage saved = usage;
        ~UsageGuard() { usage = saved; }
    } usage_guard;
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
    if (!mx::all(equal, false, stream).item<bool>()) {
        return false;
    }

    auto sh_seq = mx::arange(probe_rows * probe_hidden, mx::float32, stream);
    auto shared_down = mx::reshape(
        mx::astype(mx::cos(mx::multiply(sh_seq, Array(0.053f), stream), stream),
                   mx::bfloat16, stream),
        {probe_rows, probe_hidden}, stream);
    auto sel_seq = mx::arange(probe_rows, mx::float32, stream);
    auto selector = mx::reshape(
        mx::astype(mx::multiply(mx::sin(mx::multiply(sel_seq, Array(0.31f), stream), stream),
                                Array(2.5f), stream),
                   mx::bfloat16, stream),
        {probe_rows, 1}, stream);
    auto actual_sh = combine_sorted_add_shared_impl(down, inv, scores, shared_down, selector, stream);
    auto expected_sh = mx::add(
        expected, mx::multiply(mx::sigmoid(selector, stream), shared_down, stream), stream);
    if (actual_sh.shape() != expected_sh.shape() || actual_sh.dtype() != expected_sh.dtype()) {
        return false;
    }
    auto equal_sh = mx::equal(mx::view(actual_sh, mx::uint16, stream),
                              mx::view(expected_sh, mx::uint16, stream), stream);
    return mx::all(equal_sh, false, stream).item<bool>();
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
