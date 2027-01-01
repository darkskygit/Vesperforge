#pragma once

// Prefill NAX MoE operators for MXFP4, 3-bit affine (including Hadamard rotated
// weights), and 3-bit Trellis T3 banks. Decode and exact-lane batches stay on
// the bit-exact union-compact path.

#include "glm_prefill_moe.hpp"
#include "metal_kernel.hpp"
#include "nemochonk_moe.hpp"
#include "oqh_fwht.hpp"
#include "trellis_moe.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vf::nemochonk::moe {

namespace mx = mlx::core;
using Array = mx::array;

inline constexpr int kPrefillMoENaxMinRows = 32;
inline constexpr size_t kTrellisPrefillH1MaxBytes = 336ull << 20;

// VESPERFORGE_NEMOCHONK_PREFILL_MOE_NAX=0 forces the union-compact path on all
// three backends for same-binary A/B comparisons.
inline bool prefill_moe_nax_enabled() {
    return vf::glm_prefill_moe::env_flag("VESPERFORGE_NEMOCHONK_PREFILL_MOE_NAX", true);
}

inline bool should_use_prefill_moe_nax(int rows, bool exact_lanes) {
    return !exact_lanes &&
           rows >= kPrefillMoENaxMinRows &&
           prefill_moe_nax_enabled() &&
           mx::default_device() == mx::Device::gpu;
}

inline int trellis_prefill_sub_rows(
    int rows,
    int topk,
    int n_hid,
    size_t max_h1_bytes = kTrellisPrefillH1MaxBytes) {
    if (rows <= 0 || topk <= 0 || n_hid <= 0) {
        return rows;
    }
    const size_t bytes_per_row =
        static_cast<size_t>(topk) * static_cast<size_t>(n_hid) * sizeof(uint16_t);
    if (static_cast<size_t>(rows) * bytes_per_row <= max_h1_bytes) {
        return rows;
    }
    const int fit = static_cast<int>(max_h1_bytes / bytes_per_row);
    if (fit >= 64) {
        return fit;
    }
    return std::max(1, fit);
}

// Fused inverse-gather FP32 weighted reduction over sorted route outputs.
// Reads y_sorted[inv_order[row * topk + k], col] directly into FP32 accumulators
// and writes BF16 [rows, dim], avoiding a separate [n_routes, dim] take copy.
inline Array vf_nemochonk_moe_weighted_reduce_inv(
    const Array& y_sorted,
    const Array& inv_order,
    const Array& route_weights,
    int rows,
    int topk) {
    if (y_sorted.ndim() != 2 || inv_order.ndim() != 1 || route_weights.ndim() != 2) {
        throw std::invalid_argument("vf_nemochonk_moe_weighted_reduce_inv invalid ranks");
    }
    const int dim = y_sorted.shape(1);
    if (rows < 0 || topk <= 0 || dim <= 0 ||
        route_weights.shape(0) != rows || route_weights.shape(1) != topk) {
        throw std::invalid_argument("vf_nemochonk_moe_weighted_reduce_inv shape mismatch");
    }
    if (rows == 0) {
        return mx::zeros({0, dim}, mx::bfloat16);
    }
    if (rows > std::numeric_limits<int32_t>::max() / std::max(topk, 256)) {
        throw std::invalid_argument("vf_nemochonk_moe_weighted_reduce_inv rows overflow");
    }
    const int n_routes = rows * topk;
    if (y_sorted.shape(0) != n_routes || inv_order.shape(0) != n_routes) {
        throw std::invalid_argument("vf_nemochonk_moe_weighted_reduce_inv route count mismatch");
    }

    Array yc = mx::contiguous(y_sorted);
    Array invc = mx::contiguous(
        inv_order.dtype() == mx::uint32 ? inv_order : mx::astype(inv_order, mx::uint32));
    Array rwc = mx::contiguous(
        route_weights.dtype() == mx::float32 ? route_weights : mx::astype(route_weights, mx::float32));

    if (mx::default_device() != mx::Device::gpu) {
        Array y_f32 = mx::astype(yc, mx::float32);
        Array y_gathered = mx::reshape(mx::take(y_f32, invc, 0), {rows, topk, dim});
        Array acc = mx::zeros({rows, dim}, mx::float32);
        for (int k = 0; k < topk; ++k) {
            Array yk = mx::squeeze(mx::slice(y_gathered, {0, k, 0}, {rows, k + 1, dim}), 1);
            Array wk = mx::slice(rwc, {0, k}, {rows, k + 1});
            acc = acc + yk * wk;
        }
        return mx::astype(acc, mx::bfloat16);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_moe_weighted_reduce_inv",
        {"y_sorted", "inv_order", "rw", "dims"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint col = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        const uint rows = uint(dims[0]);
        const uint topk = uint(dims[1]);
        const uint dim = uint(dims[2]);
        if (row >= rows || col >= dim) return;

        float acc = 0.0f;
        const uint n_routes = rows * topk;
        const size_t row_base = size_t(row) * size_t(topk);
        for (uint k = 0u; k < topk; ++k) {
            const size_t slot = size_t(inv_order[row_base + k]);
            const float val = (slot < size_t(n_routes))
                ? float(y_sorted[slot * size_t(dim) + col])
                : 0.0f;
            acc = acc + val * rw[row_base + k];
        }
        out[size_t(row) * size_t(dim) + col] = bfloat16_t(acc);
        )metal");

    const std::array<int32_t, 3> dims_host = {rows, topk, dim};
    Array dims(dims_host.data(), {3}, mx::int32);
    const int grid_x = ((dim + 255) / 256) * 256;
    return kernel({yc, invc, rwc, dims}, {{rows, dim}}, {mx::bfloat16},
                  {grid_x, rows, 1}, {256, 1, 1}, {},
                  std::nullopt, false, {})[0];
}

// Fused inverse-gather FP32 weighted reduction plus latent RMSNorm in one kernel.
// Matches take + vf_nemochonk_moe_weighted_reduce_norm at 0 ULP without extra DRAM copies.
inline Array vf_nemochonk_moe_weighted_reduce_inv_norm(
    const Array& y_sorted,
    const Array& inv_order,
    const Array& route_weights,
    const Array& norm_weight,
    float eps,
    int rows,
    int topk) {
    if (y_sorted.ndim() != 2 || inv_order.ndim() != 1 || route_weights.ndim() != 2) {
        throw std::invalid_argument("vf_nemochonk_moe_weighted_reduce_inv_norm invalid ranks");
    }
    const int dim = y_sorted.shape(1);
    if (rows < 0 || topk <= 0 || dim <= 0 ||
        route_weights.shape(0) != rows || route_weights.shape(1) != topk ||
        norm_weight.size() != static_cast<size_t>(dim)) {
        throw std::invalid_argument("vf_nemochonk_moe_weighted_reduce_inv_norm shape mismatch");
    }
    if (rows == 0) {
        return mx::zeros({0, dim}, mx::bfloat16);
    }
    if (rows > std::numeric_limits<int32_t>::max() / std::max(topk, 256)) {
        throw std::invalid_argument("vf_nemochonk_moe_weighted_reduce_inv_norm rows overflow");
    }
    const int n_routes = rows * topk;
    if (y_sorted.shape(0) != n_routes || inv_order.shape(0) != n_routes) {
        throw std::invalid_argument("vf_nemochonk_moe_weighted_reduce_inv_norm route count mismatch");
    }
    if (mx::default_device() != mx::Device::gpu || dim > 4096) {
        Array reduced = vf_nemochonk_moe_weighted_reduce_inv(
            y_sorted, inv_order, route_weights, rows, topk);
        return nemochonk_rms_norm_bf16(reduced, norm_weight, eps);
    }

    const int max_iters = (dim + 255) / 256;
    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_moe_weighted_reduce_inv_norm",
        {"y_sorted", "inv_order", "rw", "nw", "dims", "eps_buf"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint rows = uint(dims[0]);
        const uint topk = uint(dims[1]);
        const uint dim = uint(dims[2]);
        if (row >= rows) return;

        const uint n_routes = rows * topk;
        const size_t row_base = size_t(row) * size_t(topk);
        float vals[MAX_ITERS];
        float sq_acc = 0.0f;
        #pragma unroll
        for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
            const uint col = tid + it * 256u;
            if (col < dim) {
                float acc = 0.0f;
                for (uint k = 0u; k < topk; ++k) {
                    const size_t slot = size_t(inv_order[row_base + k]);
                    const float val = (slot < size_t(n_routes))
                        ? float(y_sorted[slot * size_t(dim) + col])
                        : 0.0f;
                    acc = acc + val * rw[row_base + k];
                }
                const float yb = float(bfloat16_t(acc));
                vals[it] = yb;
                sq_acc = sq_acc + yb * yb;
            }
        }

        sq_acc = simd_sum(sq_acc);
        threadgroup float scratch[9];
        if (lane == 0u) {
            scratch[sg] = sq_acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float s = (lane < 8u) ? scratch[lane] : 0.0f;
            s = simd_sum(s);
            if (lane == 0u) {
                scratch[8] = metal::precise::rsqrt(s * (1.0f / float(dim)) + eps_buf[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = scratch[8];

        #pragma unroll
        for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
            const uint col = tid + it * 256u;
            if (col < dim) {
                out[size_t(row) * size_t(dim) + col] = bfloat16_t((vals[it] * inv) * float(nw[col]));
            }
        }
        )metal");

    const std::array<int32_t, 3> dims_host = {rows, topk, dim};
    Array dims(dims_host.data(), {3}, mx::int32);
    Array yc = mx::contiguous(y_sorted);
    Array invc = mx::contiguous(
        inv_order.dtype() == mx::uint32 ? inv_order : mx::astype(inv_order, mx::uint32));
    Array rwc = mx::contiguous(
        route_weights.dtype() == mx::float32 ? route_weights : mx::astype(route_weights, mx::float32));
    Array wc = mx::contiguous(
        norm_weight.dtype() == mx::bfloat16 ? norm_weight : mx::astype(norm_weight, mx::bfloat16));
    Array eps_buf(&eps, {1}, mx::float32);
    return kernel(
        {yc, invc, rwc, wc, dims, eps_buf},
        {{rows, dim}}, {mx::bfloat16},
        {rows * 256, 1, 1}, {256, 1, 1},
        {{"MAX_ITERS", max_iters}},
        std::nullopt, false, {})[0];
}

namespace detail {

inline vf::glm_prefill_moe::RouteMaps build_prefill_route_maps(
    const Array& ids_u32,
    int num_experts) {
    if (auto fast = vf::glm_prefill_moe::counting_route_maps(ids_u32, num_experts)) {
        return std::move(*fast);
    }
    return vf::glm_prefill_moe::stock_route_maps(ids_u32);
}

inline Array affine_rotated_union_compact_fallback(
    const Array& z_bf16,
    const Array& w1, const Array& s1, const Array& b1,
    const Array& w2, const Array& s2, const Array& b2,
    const Array& ids_u32,
    const Array& rw_f32,
    int bits,
    int group_size,
    float clamp_scale,
    const vf::oqh::Mask* w1_mask,
    const vf::oqh::Mask* w2_mask,
    const Array* routed_norm_w,
    float norm_eps) {
    const int rows = z_bf16.shape(0);
    const int topk = ids_u32.shape(1);
    const int num_experts = w1.shape(0);
    const int n_hid = w1.shape(1);
    Array z_in = (w1_mask != nullptr) ? vf::oqh::fwht(z_bf16, *w1_mask) : z_bf16;
    Array flat_ids = mx::contiguous(mx::reshape(ids_u32, {-1}));
    if (rows == 1) {
        Array act = vf_nemochonk_moe_w1_clamped_relu2_affine_single_row(
            z_in, w1, s1, b1, flat_ids, topk, bits, group_size, clamp_scale);
        if (w2_mask != nullptr) {
            act = mx::reshape(
                vf::oqh::fwht(mx::reshape(act, {topk, n_hid}), *w2_mask),
                {1, topk, n_hid});
        }
        Array y_routes = vf_nemochonk_moe_w2_affine_single_row_raw(
            act, w2, s2, b2, flat_ids, topk, bits, group_size);
        if (routed_norm_w != nullptr) {
            return vf_nemochonk_moe_weighted_reduce_norm(
                y_routes, rw_f32, *routed_norm_w, norm_eps, false);
        }
        return vf_nemochonk_moe_weighted_reduce(y_routes, rw_f32, false);
    }
    auto table = vf::dsv41::moe_fused::expert_union_compact(flat_ids, num_experts);
    Array act = vf_nemochonk_moe_w1_clamped_relu2_affine_union_compact(
        z_in, w1, s1, b1, table, rows, topk, bits, group_size, clamp_scale);
    if (w2_mask != nullptr) {
        act = mx::reshape(
            vf::oqh::fwht(mx::reshape(act, {rows * topk, n_hid}), *w2_mask),
            {rows, topk, n_hid});
    }
    return vf_nemochonk_moe_w2_affine_union_compact(
        act, w2, s2, b2, rw_f32, table, bits, group_size, routed_norm_w, norm_eps);
}

}  // namespace detail

// Backend 1: MXFP4 Prefill NAX MoE via pre-gathered sorted gather_qmm.
inline Array nemochonk_prefill_moe_mxfp4(
    const Array& z_lat,
    const Array& w1, const Array& s1,
    const Array& w2, const Array& s2,
    const Array& route_ids,
    const Array& route_weights,
    float clamp_scale = kDefaultClampScale,
    bool exact_lanes = false,
    const Array* routed_norm_w = nullptr,
    float norm_eps = kDefaultNormEps) {
    if (z_lat.ndim() != 2 || route_ids.ndim() != 2 || route_weights.ndim() != 2 ||
        w1.ndim() != 3 || w2.ndim() != 3 || s1.ndim() != 3 || s2.ndim() != 3) {
        throw std::invalid_argument("nemochonk_prefill_moe_mxfp4 invalid ranks");
    }
    const int rows = z_lat.shape(0);
    const int k_lat = z_lat.shape(1);
    const int topk = route_ids.shape(1);
    const int num_experts = w1.shape(0);
    const int n_hid = w1.shape(1);
    if (topk <= 0 || num_experts <= 0 || n_hid <= 0 || w2.shape(0) != num_experts ||
        w2.shape(1) != k_lat || route_ids.shape(0) != rows ||
        route_weights.shape() != route_ids.shape()) {
        throw std::invalid_argument("nemochonk_prefill_moe_mxfp4 shape mismatch");
    }
    if (rows == 0) {
        return mx::zeros({0, k_lat}, mx::bfloat16);
    }
    if (!should_use_prefill_moe_nax(rows, exact_lanes)) {
        return nemochonk_moe_mxfp4(
            z_lat, w1, s1, w2, s2, route_ids, route_weights, clamp_scale, routed_norm_w, norm_eps);
    }

    const int n_routes = rows * topk;
    Array z_bf16 = mx::contiguous(
        z_lat.dtype() == mx::bfloat16 ? z_lat : mx::astype(z_lat, mx::bfloat16));
    Array ids_u32 = mx::contiguous(
        route_ids.dtype() == mx::uint32 ? route_ids : mx::astype(route_ids, mx::uint32));
    Array rw_f32 = mx::contiguous(
        route_weights.dtype() == mx::float32 ? route_weights : mx::astype(route_weights, mx::float32));

    auto maps = detail::build_prefill_route_maps(ids_u32, num_experts);
    Array x_sorted = mx::reshape(mx::take(z_bf16, maps.row_map, 0), {n_routes, 1, k_lat});

    Array h1_sorted = mx::squeeze(
        mx::gather_qmm(
            x_sorted, w1, s1, std::nullopt, std::nullopt, maps.sorted_ids,
            true, 32, 4, "mxfp4", std::nullopt, true),
        1);
    Array act_sorted = mx::reshape(
        vf_nemochonk_clamped_relu2_metal(h1_sorted, clamp_scale, mx::bfloat16),
        {n_routes, 1, n_hid});
    Array y_sorted = mx::squeeze(
        mx::gather_qmm(
            act_sorted, w2, s2, std::nullopt, std::nullopt, maps.sorted_ids,
            true, 32, 4, "mxfp4", std::nullopt, true),
        1);
    if (routed_norm_w != nullptr) {
        return vf_nemochonk_moe_weighted_reduce_inv_norm(
            y_sorted, maps.inverse, rw_f32, *routed_norm_w, norm_eps, rows, topk);
    }
    return vf_nemochonk_moe_weighted_reduce_inv(y_sorted, maps.inverse, rw_f32, rows, topk);
}

// Backend 2: 3-bit Affine Prefill NAX MoE (supports g=128, g=64, and optional FWHT masks).
inline Array nemochonk_prefill_moe_affine(
    const Array& z_lat,
    const Array& w1, const Array& s1, const Array& b1,
    const Array& w2, const Array& s2, const Array& b2,
    const Array& route_ids,
    const Array& route_weights,
    int bits = 3,
    int group_size = 64,
    float clamp_scale = kDefaultClampScale,
    bool exact_lanes = false,
    const vf::oqh::Mask* w1_mask = nullptr,
    const vf::oqh::Mask* w2_mask = nullptr,
    const Array* routed_norm_w = nullptr,
    float norm_eps = kDefaultNormEps) {
    if (z_lat.ndim() != 2 || route_ids.ndim() != 2 || route_weights.ndim() != 2 ||
        w1.ndim() != 3 || s1.ndim() != 3 || b1.ndim() != 3 ||
        w2.ndim() != 3 || s2.ndim() != 3 || b2.ndim() != 3) {
        throw std::invalid_argument("nemochonk_prefill_moe_affine invalid ranks");
    }
    const int rows = z_lat.shape(0);
    const int k_lat = z_lat.shape(1);
    const int topk = route_ids.shape(1);
    const int num_experts = w1.shape(0);
    const int n_hid = w1.shape(1);
    if (topk <= 0 || num_experts <= 0 || n_hid <= 0 || group_size <= 0 ||
        w2.shape(0) != num_experts || w2.shape(1) != k_lat ||
        route_ids.shape(0) != rows || route_weights.shape() != route_ids.shape()) {
        throw std::invalid_argument("nemochonk_prefill_moe_affine shape mismatch");
    }
    if (rows == 0) {
        return mx::zeros({0, k_lat}, mx::bfloat16);
    }

    Array z_bf16 = mx::contiguous(
        z_lat.dtype() == mx::bfloat16 ? z_lat : mx::astype(z_lat, mx::bfloat16));
    Array ids_u32 = mx::contiguous(
        route_ids.dtype() == mx::uint32 ? route_ids : mx::astype(route_ids, mx::uint32));
    Array rw_f32 = mx::contiguous(
        route_weights.dtype() == mx::float32 ? route_weights : mx::astype(route_weights, mx::float32));

    if (!should_use_prefill_moe_nax(rows, exact_lanes)) {
        if (w1_mask == nullptr && w2_mask == nullptr) {
            return nemochonk_moe_affine(
                z_bf16, w1, s1, b1, w2, s2, b2, ids_u32, rw_f32, bits, group_size, clamp_scale,
                routed_norm_w, norm_eps);
        }
        return detail::affine_rotated_union_compact_fallback(
            z_bf16, w1, s1, b1, w2, s2, b2, ids_u32, rw_f32,
            bits, group_size, clamp_scale, w1_mask, w2_mask, routed_norm_w, norm_eps);
    }

    const int n_routes = rows * topk;
    Array z_in = (w1_mask != nullptr) ? vf::oqh::fwht(z_bf16, *w1_mask) : z_bf16;
    auto maps = detail::build_prefill_route_maps(ids_u32, num_experts);
    Array x_sorted = mx::reshape(mx::take(z_in, maps.row_map, 0), {n_routes, 1, k_lat});

    Array h1_sorted = mx::squeeze(
        mx::gather_qmm(
            x_sorted, w1, s1, b1, std::nullopt, maps.sorted_ids,
            true, group_size, bits, "affine", std::nullopt, true),
        1);
    Array act_2d = vf_nemochonk_clamped_relu2_metal(h1_sorted, clamp_scale, mx::bfloat16);
    if (w2_mask != nullptr) {
        act_2d = vf::oqh::fwht(act_2d, *w2_mask);
    }
    Array act_sorted = mx::reshape(act_2d, {n_routes, 1, n_hid});
    Array y_sorted = mx::squeeze(
        mx::gather_qmm(
            act_sorted, w2, s2, b2, std::nullopt, maps.sorted_ids,
            true, group_size, bits, "affine", std::nullopt, true),
        1);
    if (routed_norm_w != nullptr) {
        return vf_nemochonk_moe_weighted_reduce_inv_norm(
            y_sorted, maps.inverse, rw_f32, *routed_norm_w, norm_eps, rows, topk);
    }
    return vf_nemochonk_moe_weighted_reduce_inv(y_sorted, maps.inverse, rw_f32, rows, topk);
}

// Backend 3: Trellis T3 Prefill NAX MoE reusing trellis_moe tiled kernels with
// a 336 MiB row sub-chunk cap on the BF16 intermediate buffer.
inline Array nemochonk_prefill_moe_trellis(
    const TrellisMoe2MatBank& bank,
    const Array& z_lat,
    const Array& route_ids,
    const Array& route_weights,
    float clamp_scale = kDefaultClampScale,
    bool exact_lanes = false,
    const Array* routed_norm_w = nullptr,
    float norm_eps = kDefaultNormEps,
    size_t max_h1_bytes = kTrellisPrefillH1MaxBytes) {
    if (z_lat.ndim() != 2 || route_ids.ndim() != 2 || route_weights.ndim() != 2) {
        throw std::invalid_argument("nemochonk_prefill_moe_trellis invalid ranks");
    }
    const int rows = z_lat.shape(0);
    const int topk = route_ids.shape(1);
    if (topk <= 0 || bank.num_experts <= 0 ||
        route_ids.shape(0) != rows || route_weights.shape() != route_ids.shape() ||
        bank.w1.rot_in != 256 || bank.w2.rot_in != 256 ||
        bank.w1.k <= 0 || bank.w1.n <= 0 || bank.w2.k <= 0 || bank.w2.n <= 0 ||
        z_lat.shape(1) != bank.w1.k || bank.w2.k != bank.w1.n ||
        (bank.w1.k % 256) != 0 || (bank.w2.k % 256) != 0 ||
        (bank.w1.n % 128) != 0 || (bank.w2.n % 128) != 0) {
        throw std::invalid_argument("nemochonk_prefill_moe_trellis invalid bank or route shapes");
    }
    if (rows == 0) {
        return mx::zeros({0, bank.w2.n}, mx::bfloat16);
    }

    const bool tile_aligned =
        vf::trellis::prefill_tile_aligned(bank.w1) &&
        vf::trellis::prefill_tile_aligned(bank.w2);
    if (!should_use_prefill_moe_nax(rows, exact_lanes) || !tile_aligned) {
        return nemochonk_moe_trellis(
            bank, z_lat, route_ids, route_weights, clamp_scale, routed_norm_w, norm_eps);
    }

    const bool use_nax = mx::metal::is_nax_available();
    const int sub_rows = trellis_prefill_sub_rows(rows, topk, bank.w1.n, max_h1_bytes);

    auto run_slice = [&](const Array& z_slice, const Array& ids_slice, const Array& rw_slice) -> Array {
        const int slice_rows = z_slice.shape(0);
        const int total_routes = slice_rows * topk;
        Array x_in = mx::contiguous(
            z_slice.dtype() == mx::bfloat16 ? z_slice : mx::astype(z_slice, mx::bfloat16));
        Array flat_ids = mx::contiguous(mx::reshape(
            ids_slice.dtype() == mx::uint32 ? ids_slice : mx::astype(ids_slice, mx::uint32), {-1}));
        Array rw_f32 = mx::contiguous(
            rw_slice.dtype() == mx::float32 ? rw_slice : mx::astype(rw_slice, mx::float32));
        Array flat_weights = mx::contiguous(mx::reshape(rw_f32, {-1}));

        Array y_routes(0.0f);
        if (use_nax) {
            auto routed = vf::trellis_moe::sort_and_bucket_tiles(
                flat_ids, bank.num_experts, total_routes > 256, true);
            const vf::trellis_moe::Routes routes{
                std::move(routed.sorted_experts), std::move(routed.order),
                std::move(flat_weights), topk};
            const auto xh_w1 = bank.shared_w1_isign
                ? vf::trellis_moe::rotate_shared_prefill(bank.w1, x_in)
                : vf::trellis_moe::rotate(bank.w1, x_in, routes, false, true, bank.w1.k / 32, 0.0f);
            const Array h1 = vf::trellis_moe::prefill_tiles_nax(
                bank.w1, xh_w1, routes, routed.tiles, bank.shared_w1_isign, false, true);
            const auto xh_w2 = vf_nemochonk_trellis_rotate_clamped_relu2_256(
                h1, bank.w2.isign, routes.experts, bank.w2.k / 32, clamp_scale);
            y_routes = vf::trellis_moe::prefill_tiles_nax(
                bank.w2, xh_w2, routes, routed.tiles, false, true);
        } else {
            auto [sorted_experts, order] = vf::trellis_moe::sort_routes(flat_ids, bank.num_experts);
            const vf::trellis_moe::Routes routes{
                std::move(sorted_experts), std::move(order), std::move(flat_weights), topk};
            const auto tiles = vf::glm_prefill_moe::scan_tiles(
                routes.experts, bank.num_experts, {0, 32, 64, 0, 0}, mx::Device::gpu);
            const auto xh_w1 = bank.shared_w1_isign
                ? vf::trellis_moe::rotate_shared_prefill(bank.w1, x_in)
                : vf::trellis_moe::rotate(bank.w1, x_in, routes, false, true, bank.w1.k / 32, 0.0f);
            const Array h1 = vf::trellis_moe::prefill_tiles_exact(
                bank.w1, xh_w1, routes, tiles, bank.shared_w1_isign, false, true);
            const auto xh_w2 = vf_nemochonk_trellis_rotate_clamped_relu2_256(
                h1, bank.w2.isign, routes.experts, bank.w2.k / 32, clamp_scale);
            y_routes = vf::trellis_moe::prefill_tiles_exact(
                bank.w2, xh_w2, routes, tiles, false, true);
        }
        Array y3 = mx::reshape(y_routes, {slice_rows, topk, bank.w2.n});
        if (routed_norm_w != nullptr) {
            return vf_nemochonk_moe_weighted_reduce_norm(
                y3, rw_f32, *routed_norm_w, norm_eps, true);
        }
        return vf_nemochonk_moe_weighted_reduce(y3, rw_f32, true);
    };

    if (sub_rows >= rows) {
        return run_slice(z_lat, route_ids, route_weights);
    }

    std::vector<Array> parts;
    parts.reserve(static_cast<size_t>((rows + sub_rows - 1) / sub_rows));
    for (int r0 = 0; r0 < rows; r0 += sub_rows) {
        const int r1 = std::min(r0 + sub_rows, rows);
        Array z_s = mx::slice(z_lat, {r0, 0}, {r1, bank.w1.k});
        Array i_s = mx::slice(route_ids, {r0, 0}, {r1, topk});
        Array w_s = mx::slice(route_weights, {r0, 0}, {r1, topk});
        Array part = run_slice(z_s, i_s, w_s);
        mx::eval(part);
        parts.push_back(std::move(part));
    }
    return mx::concatenate(std::move(parts), 0);
}

}  // namespace vf::nemochonk::moe
