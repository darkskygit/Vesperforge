#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "text_weights.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <span>
#include <string_view>
#include <vector>

namespace vf::gdn_out_norm {

inline std::atomic<uint64_t> calls{0};
inline std::atomic<uint64_t> lanes_calls{0};
inline constexpr int max_lanes = 4;

// Set VESPERFORGE_FLASH_GDN_OUT_NORM=0 to select the stock RMSNorm and gate path.
inline bool enabled() {
    const auto* value = std::getenv("VESPERFORGE_FLASH_GDN_OUT_NORM");
    return !value || std::string_view(value) != "0";
}

// Set VESPERFORGE_GDN_OUT_NORM_LANES=0 to select the per-lane gdn_out_norm and concatenate path.
inline bool lanes_enabled() {
    const auto* value = std::getenv("VESPERFORGE_GDN_OUT_NORM_LANES");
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

inline Array fused_lanes(std::span<const Array> y_lanes, const Array& z, const Array& weight,
                         float eps, bool silu, mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_gdn_out_norm_lanes",
        {"y0", "y1", "y2", "y3", "z", "weight", "eps", "lane_meta"},
        {"out"}, R"metal(
        #pragma clang fp contract(off)
        const uint lane = thread_index_in_simdgroup;
        const uint tg_id = threadgroup_position_in_grid.x;
        const uint hv = uint(lane_meta[4]);
        const uint row = tg_id / hv;
        const uint head = tg_id % hv;
        const uint e0 = uint(lane_meta[0]);
        const uint e1 = uint(lane_meta[1]);
        const uint e2 = uint(lane_meta[2]);
        uint lane_w = 0u;
        uint local_row = row;
        if (row >= e2) {
            lane_w = 3u;
            local_row = row - e2;
        } else if (row >= e1) {
            lane_w = 2u;
            local_row = row - e1;
        } else if (row >= e0) {
            lane_w = 1u;
            local_row = row - e0;
        }
        const device X* y_ptr = (lane_w == 0u) ? y0
                              : ((lane_w == 1u) ? y1
                              : ((lane_w == 2u) ? y2 : y3));
        const size_t y_base = (size_t(local_row) * size_t(hv) + size_t(head)) * 128u + size_t(lane) * 4u;
        const size_t z_base = size_t(tg_id) * 128u + size_t(lane) * 4u;
        float values[4];
        float sum = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            values[i] = float(y_ptr[y_base + i]);
            sum += values[i] * values[i];
        }
        const float inverse = metal::precise::rsqrt(simd_sum(sum) * (1.0f / 128.0f) + eps);
        for (uint i = 0; i < 4; ++i) {
            const float norm_f = W_F32
                ? (float(weight[lane * 4 + i]) * (values[i] * inverse))
                : float(X(weight[lane * 4 + i]) * X(values[i] * inverse));
            const float gate_in = float(z[z_base + i]);
            const float tail = 1.0f / (1.0f + metal::precise::exp(metal::abs(gate_in)));
            const float sigmoid = gate_in < 0.0f ? tail : 1.0f - tail;
            const float gate = SILU ? gate_in * sigmoid : sigmoid;
            out[z_base + i] = X(norm_f * gate);
        }
        )metal");
    const int width = static_cast<int>(y_lanes.size());
    const int hv = y_lanes[0].shape(2);
    auto ensure_contig = [&](const Array& arr) {
        return arr.flags().row_contiguous ? arr : mx::contiguous(arr, false, stream);
    };
    std::array<int32_t, 8> meta{0, 0, 0, 0, hv, width, 0, 0};
    int total_rows = 0;
    for (int i = 0; i < max_lanes; ++i) {
        if (i < width) {
            total_rows += y_lanes[static_cast<size_t>(i)].shape(1);
        }
        meta[static_cast<size_t>(i)] = total_rows;
    }
    const Array y0 = ensure_contig(y_lanes[0]);
    const Array y1 = width > 1 ? ensure_contig(y_lanes[1]) : y0;
    const Array y2 = width > 2 ? ensure_contig(y_lanes[2]) : y0;
    const Array y3 = width > 3 ? ensure_contig(y_lanes[3]) : y0;
    const Array z_c = ensure_contig(z);
    const Array w_c = ensure_contig(weight);
    const Array meta_arr(meta.data(), {8}, mx::int32);
    const bool w_f32 = w_c.dtype() == mx::float32;
    const int grid_x = total_rows * hv * 32;
    return kernel({y0, y1, y2, y3, z_c, w_c, Array(eps, mx::float32), meta_arr},
                  {{total_rows, hv * 128}}, {y0.dtype()},
                  {grid_x, 1, 1}, {32, 1, 1},
                  {{"X", y0.dtype()}, {"W", w_c.dtype()}, {"W_F32", w_f32}, {"SILU", silu}},
                  std::nullopt, false, stream)[0];
}

inline bool lanes_probe(bool silu, mx::Dtype y_dtype, mx::Dtype w_dtype) {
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
        constexpr int hv = 48;
        constexpr std::array<int, 3> lens{3, 5, 8};
        constexpr int total_rows = 16;
        const auto make = [&](const mx::Shape& dims, mx::Dtype dtype, uint64_t seed, float scale) {
            return mx::astype(mx::random::normal(dims, mx::float32, 0.f, scale,
                                                 mx::random::key(seed), stream),
                              dtype, stream);
        };
        std::vector<Array> y_lanes;
        y_lanes.reserve(lens.size());
        for (size_t i = 0; i < lens.size(); ++i) {
            y_lanes.push_back(make({1, lens[i], hv, 128}, y_dtype, 61201u + i, 1.f));
        }
        const auto z_all = make({total_rows, hv * 128}, y_dtype, 61211u, 5.f);
        const auto w = make({128}, w_dtype, 61221u, 1.f);
        const auto actual = fused_lanes(y_lanes, z_all, w, 1e-6f, silu, stream);
        const auto y_cat = mx::concatenate(y_lanes, 1, stream);
        const auto expected = mx::reshape(
            reference(y_cat, mx::reshape(z_all, {1, total_rows, hv, 128}, stream), w, 1e-6f, silu, stream),
            {total_rows, hv * 128}, stream);
        return mx::array_equal(mx::view(actual, mx::uint16, stream),
                               mx::view(expected, mx::uint16, stream), false, stream).item<bool>();
    } catch (const std::exception&) {
        return false;
    }
}

inline bool lanes_qualified(bool silu, mx::Dtype y_dtype, mx::Dtype w_dtype) {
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
        matched[slot] = lanes_probe(silu, y_dtype, w_dtype);
    });
    return matched[slot];
}

inline bool prewarm_lanes(bool silu, mx::Dtype y_dtype, mx::Dtype w_dtype) {
    return lanes_qualified(silu, y_dtype, w_dtype);
}

inline Array run_lanes(std::span<const Array> y_lanes, const Array& z, const Array& weight,
                       float eps, bool silu) {
    bool valid = lanes_enabled() && mx::default_device() == mx::Device::gpu &&
                 y_lanes.size() >= 2 && y_lanes.size() <= static_cast<size_t>(max_lanes) &&
                 z.ndim() == 2 && weight.shape() == mx::Shape{128};
    int hv = 0;
    int total_rows = 0;
    mx::Dtype y_dtype = z.dtype();
    if (valid) {
        y_dtype = y_lanes[0].dtype();
        valid = (y_dtype == mx::bfloat16 || y_dtype == mx::float16) &&
                z.dtype() == y_dtype &&
                (weight.dtype() == y_dtype || weight.dtype() == mx::float32) &&
                y_lanes[0].ndim() == 4 && y_lanes[0].shape(0) == 1 &&
                y_lanes[0].shape(2) >= 1 && y_lanes[0].shape(3) == 128;
        if (valid) {
            hv = y_lanes[0].shape(2);
            for (const auto& y : y_lanes) {
                if (y.dtype() != y_dtype || y.ndim() != 4 || y.shape(0) != 1 ||
                    y.shape(1) < 1 || y.shape(2) != hv || y.shape(3) != 128) {
                    valid = false;
                    break;
                }
                total_rows += y.shape(1);
            }
            if (valid) {
                const size_t grid_x = static_cast<size_t>(total_rows) * static_cast<size_t>(hv) * 32u;
                valid = z.shape(0) == total_rows && z.shape(1) == hv * 128 &&
                        grid_x > 0 && grid_x <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
                        lanes_qualified(silu, y_dtype, weight.dtype());
            }
        }
    }
    if (valid) {
        lanes_calls.fetch_add(1, std::memory_order_relaxed);
        return fused_lanes(y_lanes, z, weight, eps, silu);
    }
    std::vector<Array> parts;
    parts.reserve(y_lanes.size());
    int offset = 0;
    const int value_dim = z.shape(1);
    const int heads = value_dim / 128;
    for (const auto& y : y_lanes) {
        const int rows = y.shape(1);
        auto z_slice = mx::reshape(
            mx::slice(z, {offset, 0}, {offset + rows, value_dim}),
            {1, rows, heads, 128});
        parts.push_back(mx::reshape(run(y, z_slice, weight, eps, silu), {rows, value_dim}));
        offset += rows;
    }
    return parts.size() == 1 ? std::move(parts[0]) : mx::concatenate(std::move(parts), 0);
}

} // namespace vf::gdn_out_norm
