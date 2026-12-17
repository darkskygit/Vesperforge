#pragma once

#include "dsv41_bf16_gemv.hpp"
#include "precision.hpp"

#include <mlx/mlx.h>
#include <mlx/backend/metal/device.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>

namespace vf::dsv41 {

// Set VESPERFORGE_DSV41_WOA8=0 to keep original BF16 attention output projections.
inline bool woa8_enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_WOA8");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Certified fast-path capabilities for one adopted WOA8 layer on this device.
struct Woa8Policy {
    bool allow_mxfp8_prefill = false;
};

enum class Woa8Route {
    gemv_q8_to_bf16,
    mxfp8_qmm_prefill,
    dequant_bf16_fallback,
};

// Stock BF16 oracle matching attention_output_proj_cohort's BF16 branch.
inline mlx::core::array woa8_stock_bf16_reference(const mlx::core::array& o_wgn,
                                                  const mlx::core::array& w_bf16_2d,
                                                  int o_groups,
                                                  int o_lora_rank,
                                                  int group_in_dim,
                                                  bool exact_lanes,
                                                  mlx::core::StreamOrDevice stream = {}) {
    namespace mx = mlx::core;
    const int total_n = o_wgn.shape(0);
    auto o_g = mx::transpose(o_wgn, {1, 0, 2}, stream);
    auto woa = mx::reshape(w_bf16_2d, {o_groups, o_lora_rank, group_in_dim}, stream);
    auto woa_t = mx::transpose(woa, {0, 2, 1}, stream);
    auto o_proj = exact_lanes
        ? mx::squeeze(mx::matmul(mx::expand_dims(o_g, 2, stream),
                                 mx::expand_dims(woa_t, 1, stream), stream),
                      2, stream)
        : mx::matmul(o_g, woa_t, stream);
    return mx::reshape(mx::transpose(o_proj, {1, 0, 2}, stream),
                       {total_n, o_groups * o_lora_rank}, stream);
}

inline constexpr int kVerifyNaxMinRows = 16;
inline constexpr int kWoa8PrefillMinRows = 32;
inline thread_local uint64_t woa8_qmm_calls = 0;

inline bool verify_nax_sparse_attn_active(vf::precision::Plan plan) {
    namespace mx = mlx::core;
    return (plan & vf::precision::c_ds41_verify_nax) != 0 &&
           mx::default_device() == mx::Device::gpu &&
           mx::metal::is_nax_available();
}

inline bool verify_nax_active(vf::precision::Plan plan, int rows) {
    return rows >= kVerifyNaxMinRows && verify_nax_sparse_attn_active(plan);
}

// Single shared 3-tier 0-ULP WOA8 dispatch used by both the load-time probe
// and runtime attention output projection.
//
// Inputs:
//   o: [M, G, K] bfloat16 activations or [G, M, K] with grouped_input
//   w_2d:  [G * N, K / 4] uint32 packed E4M3 weights
//   s_2d:  [G * N, K / 32] uint8 E8M0 scales
// Output:
//   [M, G * N] bfloat16
inline mlx::core::array woa8_dispatch(const mlx::core::array& o,
                                      const mlx::core::array& w_2d,
                                      const mlx::core::array& s_2d,
                                      int o_groups,
                                      int o_lora_rank,
                                      int group_in_dim,
                                      bool exact_lanes,
                                      Woa8Policy policy,
                                      Woa8Route* route_out = nullptr,
                                      mlx::core::StreamOrDevice stream = {},
                                      bool allow_verify_nax = false,
                                      bool grouped_input = false) {
    namespace mx = mlx::core;
    const int total_n = o.shape(grouped_input ? 1 : 0);
    const auto w_c = w_2d.flags().row_contiguous ? w_2d : mx::contiguous(w_2d, false, stream);
    const auto s_c = s_2d.flags().row_contiguous ? s_2d : mx::contiguous(s_2d, false, stream);

    // Tier 2: native MLX MXFP8 QMM for prefill or explicitly admitted NAX verify.
    if (((!exact_lanes && total_n >= kWoa8PrefillMinRows) ||
         (allow_verify_nax && total_n >= kVerifyNaxMinRows)) &&
        policy.allow_mxfp8_prefill && mx::default_device() == mx::Device::gpu &&
        mx::metal::is_nax_available()) {
        auto o_g = grouped_input ? o : mx::transpose(o, {1, 0, 2}, stream);
        auto w_g = mx::reshape(w_c, {o_groups, o_lora_rank, group_in_dim / 4}, stream);
        auto s_g = mx::reshape(s_c, {o_groups, o_lora_rank, group_in_dim / 32}, stream);
        auto o_proj = mx::quantized_matmul(o_g, w_g, s_g, std::nullopt, true,
                                           32, 8, "mxfp8", stream);
        if (allow_verify_nax) ++woa8_qmm_calls;
        if (route_out) *route_out = Woa8Route::mxfp8_qmm_prefill;
        return mx::reshape(mx::transpose(o_proj, {1, 0, 2}, stream),
                           {total_n, o_groups * o_lora_rank}, stream);
    }

    // Tier 1: register-reconstructed WOA8 -> BF16 grouped GEMV for W = 1..128.
    const bool use_gemv = total_n == 1 || (exact_lanes && total_n >= 2 && total_n <= 128);
    if (use_gemv && !grouped_input) {
        if (auto out = bf16_gemv::project_grouped_woa8_wgn(o, w_c, s_c)) {
            if (route_out) *route_out = Woa8Route::gemv_q8_to_bf16;
            return *out;
        }
    }

    auto o_g = grouped_input ? o : mx::transpose(o, {1, 0, 2}, stream);

    // Tier 3: exact BF16 dequantize + stock BF16 matmul fallback.
    auto w_bf16 = mx::dequantize(w_c, s_c, std::nullopt, 32, 8, "mxfp8",
                                 std::nullopt, mx::bfloat16, stream);
    auto woa = mx::reshape(w_bf16, {o_groups, o_lora_rank, group_in_dim}, stream);
    auto woa_t = mx::transpose(woa, {0, 2, 1}, stream);
    auto o_proj = exact_lanes
        ? mx::squeeze(mx::matmul(mx::expand_dims(o_g, 2, stream),
                                 mx::expand_dims(woa_t, 1, stream), stream),
                      2, stream)
        : mx::matmul(o_g, woa_t, stream);
    if (route_out) *route_out = Woa8Route::dequant_bf16_fallback;
    return mx::reshape(mx::transpose(o_proj, {1, 0, 2}, stream),
                       {total_n, o_groups * o_lora_rank}, stream);
}

// Verify full-array BF16 weight roundtrip and certify 0-ULP WOA8 policy through
// the exact same woa8_dispatch path used at runtime.
template <typename ProbeFn>
inline std::optional<Woa8Policy> woa8_probe_policy(const mlx::core::array& packed,
                                                   const mlx::core::array& scales,
                                                   const mlx::core::array& source_bf16,
                                                   int o_groups,
                                                   int o_lora_rank,
                                                   int group_in_dim,
                                                   ProbeFn&& make_probe,
                                                   mlx::core::StreamOrDevice stream = {}) {
    namespace mx = mlx::core;
    const int rows = o_groups * o_lora_rank;
    if (source_bf16.dtype() != mx::bfloat16 || packed.dtype() != mx::uint32 ||
        scales.dtype() != mx::uint8 || group_in_dim <= 0 || (group_in_dim % 32) != 0 ||
        source_bf16.shape() != mx::Shape{rows, group_in_dim} ||
        packed.shape() != mx::Shape{rows, group_in_dim / 4} ||
        scales.shape() != mx::Shape{rows, group_in_dim / 32}) {
        return std::nullopt;
    }

    auto same_bits = [&](const mx::array& a, const mx::array& b) {
        auto ac = a.flags().row_contiguous ? a : mx::contiguous(a, false, stream);
        auto bc = b.flags().row_contiguous ? b : mx::contiguous(b, false, stream);
        return mx::array_equal(mx::view(ac, mx::uint16, stream),
                               mx::view(bc, mx::uint16, stream),
                               false, stream).item<bool>();
    };

    // Step 1: full-array bit-exact weight reconstruction check.
    auto unpacked = mx::dequantize(packed, scales, std::nullopt, 32, 8, "mxfp8",
                                   std::nullopt, mx::bfloat16, stream);
    if (!same_bits(source_bf16, unpacked)) {
        return std::nullopt;
    }

    auto matches = [&](int width, bool exact_lanes, Woa8Policy pol) {
        auto probe = make_probe(width);
        auto ref = woa8_stock_bf16_reference(probe, source_bf16, o_groups, o_lora_rank,
                                             group_in_dim, exact_lanes, stream);
        auto got = woa8_dispatch(probe, packed, scales, o_groups, o_lora_rank,
                                 group_in_dim, exact_lanes, pol, nullptr, stream);
        if (!same_bits(ref, got)) return false;
        // Multi-row prefill can pass the fused kernel's contiguous group-major output.
        if (exact_lanes || width == 1) return true;
        auto grouped = mx::contiguous(mx::transpose(probe, {1, 0, 2}, stream), false, stream);
        auto grouped_got = woa8_dispatch(grouped, packed, scales, o_groups, o_lora_rank,
                                         group_in_dim, false, pol, nullptr, stream, false, true);
        return same_bits(ref, grouped_got);
    };

    // Step 2: probe optional fast paths on this device and shape (covering multi-tile NAX M).
    Woa8Policy policy{};
    policy.allow_mxfp8_prefill =
        mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available() &&
        matches(kWoa8PrefillMinRows, false, Woa8Policy{true}) &&
        matches(65, false, Woa8Policy{true}) &&
        matches(256, false, Woa8Policy{true});

    // Step 3: verify decode and the prefill fallback even when QMM is available.
    for (int width : {1, 2, 3, 4, 5, 6, 7, 16, 17, 32}) {
        if (!matches(width, true, policy)) {
            return std::nullopt;
        }
    }
    for (int width : {1, 4, 16, 32, 65, 256}) {
        if (!matches(width, false, Woa8Policy{})) {
            return std::nullopt;
        }
    }
    return policy;
}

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
