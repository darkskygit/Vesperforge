// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "metal_kernel.hpp"
#include "text_weights.hpp"

#include <array>
#include <cstdlib>
#include <string_view>

namespace vf::flash_qk_prep {

inline thread_local uint64_t calls = 0;

inline bool enabled() {
    static const bool enabled = [] {
        const auto* value = std::getenv("VESPERFORGE_FLASH_PREP_QK");
        return !value || std::string_view(value) != "0";
    }();
    return enabled && mx::default_device() == mx::Device::gpu;
}

using Scales = std::array<Array, 3>;

inline Scales centered_scales(const Array& q, const Array& k, const Array& index_q) {
    return {1.f + mx::astype(q, mx::float32), 1.f + mx::astype(k, mx::float32),
            1.f + mx::astype(index_q, mx::float32)};
}

// Query heads of the gated q_proj: 24 (Flash-Next 80B) or 16 (Qwen4-35B-A3B). Two K heads
// and four index-query heads follow them in every geometry.
inline constexpr int kv_heads = 2;
inline constexpr int index_heads = 4;
inline constexpr bool supported_query_heads(int heads) { return heads == 24 || heads == 16; }
inline constexpr int prep_heads(int query_heads) { return query_heads + kv_heads + index_heads; }

// Match native eager cos/sin and the independent rounding of the rotary products.
// QH is the query-head count (template argument); heads [QH, QH + 2) are K, the rest index Q.
inline constexpr auto source = R"metal(
        constexpr uint reads = 4;
        const uint head = threadgroup_position_in_grid.x;
#ifdef VF_BATCH_QK_PREP
        const uint request = threadgroup_position_in_grid.y;
        q_proj += request * QH * 512;
        k_proj += request * 2 * 256;
        index_proj += request * 5 * 128;
        positions += request * 3;
        queries += request * QH * 256;
        keys += request * 2 * 256;
        index_queries += request * 4 * 128;
#endif
        const uint lid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const bool is_q = head < QH;
        const bool is_k = !is_q && head < QH + 2;
        const uint dim = head < QH + 2 ? 256 : 128;
        const device T* x = is_q ? q_proj + head * 512 :
            is_k ? k_proj + (head - QH) * 256 : index_proj + (head - (QH + 2)) * 128;
        const device float* w = is_q ? q_scale : is_k ? k_scale : index_scale;
        device T* out = is_q ? queries + head * 256 :
            is_k ? keys + (head - QH) * 256 : index_queries + (head - (QH + 2)) * 128;

        threadgroup float sums[32];
        threadgroup float inv_mean[1];
        threadgroup T normed[256];
        const uint start = reads * lid;
        float values[reads];
        float sum = 0;
        if (start < dim) {
            for (uint i = 0; i < reads; ++i) {
                values[i] = float(x[start + i]);
                sum += values[i] * values[i];
            }
            sum = simd_sum(sum);
        }
        if (group == 0) {
            sums[lane] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0 && start < dim) {
            sums[group] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0) {
            sum = simd_sum(sums[lane]);
            if (lane == 0) {
                inv_mean[0] = metal::precise::rsqrt(sum / dim + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (start < dim) {
            for (uint i = 0; i < reads; ++i) {
                normed[start + i] = T(w[start + i] * (values[i] * inv_mean[0]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid < 32) {
#pragma clang fp contract(off)
            const float angle = float(positions[axes[lid]]) * inv_freq[lid];
            const float c = metal::precise::cos(angle);
            const float s = metal::precise::sin(angle);
            const float a = float(normed[lid]);
            const float b = float(normed[lid + 32]);
            if (YARN) {
                const float yc = float(T(c * rope_scale));
                const float ys = float(T(s * rope_scale));
                out[lid] = T(float(T(a * yc)) - float(T(b * ys)));
                out[lid + 32] = T(float(T(b * yc)) + float(T(a * ys)));
            } else {
                out[lid] = T(a * c - b * s);
                out[lid + 32] = T(b * c + a * s);
            }
        }
        for (uint col = 64 + lid; col < dim; col += 64) {
            out[col] = normed[col];
        }
        )metal";

inline std::optional<std::vector<Array>> run(
    const Array& q_proj, const Array& k_proj, const Array& index_proj,
    const Array& positions, const Array& axes, const Array& inv_freq,
    bool yarn, float rope_scale, const Array& qw, const Array& kw, const Array& iw,
    std::optional<Scales>& scales) {
    const int heads = q_proj.ndim() == 3 ? q_proj.shape(1) : 0;
    if (!supported_query_heads(heads) ||
        q_proj.shape() != mx::Shape{1, heads, 512} || k_proj.shape() != mx::Shape{1, 2, 256}
        || index_proj.shape() != mx::Shape{1, 5, 128} || positions.shape() != mx::Shape{1, 3}
        || positions.dtype() != mx::int32 || q_proj.dtype() != mx::bfloat16
        || k_proj.dtype() != mx::bfloat16 || index_proj.dtype() != mx::bfloat16
        || qw.shape() != mx::Shape{256} || kw.shape() != mx::Shape{256}
        || iw.shape() != mx::Shape{128}) {
        return std::nullopt;
    }
    if (!scales) {
        scales.emplace(centered_scales(qw, kw, iw));
    }

    // Adapted from the installed oMLX qwen4_exp/attn_fused.py _PREP_SOURCE.
    static const auto kernel = vf::metal_kernel(
        "vesperforge_flash_prep_qk",
        {"q_proj", "k_proj", "index_proj", "positions", "axes", "inv_freq",
         "q_scale", "k_scale", "index_scale", "rope_scale", "eps"},
        {"queries", "keys", "index_queries"}, source, "", true);
    static const Array eps(1e-6f);
    static const Array unit_scale(1.f);
    ++calls;
    return kernel({q_proj, k_proj, index_proj, positions, axes, inv_freq,
                   (*scales)[0], (*scales)[1], (*scales)[2],
                   yarn ? Array(rope_scale) : unit_scale, eps},
                  {{1, heads, 256}, {2, 1, 256}, {1, 4, 128}},
                  {mx::bfloat16, mx::bfloat16, mx::bfloat16}, {64 * prep_heads(heads), 1, 1},
                  {64, 1, 1}, {{"T", mx::bfloat16}, {"YARN", yarn}, {"QH", heads}},
                  std::nullopt, false, {});
}

} // namespace vf::flash_qk_prep
