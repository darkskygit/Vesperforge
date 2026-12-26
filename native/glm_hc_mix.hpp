#pragma once

#include "metal_kernel.hpp"
#include "text_weights.hpp"
#include "glm_decode_profile.hpp"
#include "vendor/omlx_glm/hc_mix_source.hpp"

#include <array>
#include <cstdint>

namespace vf::glm_hc_mix {

inline constexpr int streams = 4;
inline constexpr int hidden = 4096;
inline constexpr int outputs = streams * (streams + 2);
inline thread_local uint64_t calls = 0;
inline thread_local std::array<uint64_t, 5> dispatches_by_width{};

inline bool enabled() {
    return glm_decode_profile::hc_mix_widths() != 0;
}

inline bool supports_residual(const Array& residual) {
    return mx::default_device() == mx::Device::gpu &&
        residual.dtype() == mx::bfloat16 && residual.ndim() == 3 &&
        residual.shape(1) == streams && residual.shape(2) == hidden;
}

inline bool supports_weight(const Array& weight) {
    return (weight.dtype() == mx::bfloat16 || weight.dtype() == mx::float32) &&
        weight.shape() == mx::Shape{outputs, streams * hidden};
}

inline constexpr auto hc_mix_tiled_source = R"metal(
  const uint lid = thread_position_in_threadgroup.x;
  const uint simd_lid = thread_index_in_simdgroup;
  const uint simd_gid = simdgroup_index_in_threadgroup;
  const uint base_tok = threadgroup_position_in_grid.y * RTILE;
  const uint total_rows = uint(x_shape[0]);
  const int row = int(threadgroup_position_in_grid.x);
  constexpr int KSZ = HCD;

  threadgroup float local_inv_mean[RTILE];
  threadgroup float local_sums[RTILE][32];
  threadgroup float partial[RTILE][8];

  #pragma unroll
  for (uint r = 0; r < RTILE; ++r) {
    const uint tok = min(base_tok + r, total_rows - 1u);
    const device T* xr = x + size_t(tok) * KSZ;
    for (int v = 0; v < 4; v++) {
      const uint vt = uint(v) * 256 + lid;
      float acc = 0;
      for (uint off = 0; off < uint(KSZ); off += 1024 * 4) {
        for (int i = 0; i < 4; i++) {
          float xi = static_cast<float>(xr[off + vt * 4 + i]);
          acc += xi * xi;
        }
      }
      acc = simd_sum(acc);
      if (simd_lid == 0) {
        local_sums[r][v * 8 + int(simd_gid)] = acc;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid < RTILE) {
    float acc = simd_sum(local_sums[simd_gid][simd_lid]);
    if (simd_lid == 0) {
      local_inv_mean[simd_gid] = metal::precise::rsqrt(acc / KSZ + eps[0]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float inv[RTILE];
  float result[RTILE];
  #pragma unroll
  for (uint r = 0; r < RTILE; ++r) {
    inv[r] = local_inv_mean[r];
    result[r] = 0.0f;
  }

  const int sgN = int(simd_gid);
  const device auto* mrow = fn + size_t(row) * KSZ;
  int bn = (32 * sgN + int(simd_lid)) * 4;
  for (int i = 0; i < KSZ / 1024; ++i) {
    const float inter0 = static_cast<float>(mrow[bn + 0]);
    const float inter1 = static_cast<float>(mrow[bn + 1]);
    const float inter2 = static_cast<float>(mrow[bn + 2]);
    const float inter3 = static_cast<float>(mrow[bn + 3]);
    #pragma unroll
    for (uint r = 0; r < RTILE; ++r) {
      const uint tok = min(base_tok + r, total_rows - 1u);
      const device T* xr = x + size_t(tok) * KSZ + bn;
      const float v0 = static_cast<float>(xr[0]) * inv[r];
      const float v1 = static_cast<float>(xr[1]) * inv[r];
      const float v2 = static_cast<float>(xr[2]) * inv[r];
      const float v3 = static_cast<float>(xr[3]) * inv[r];
      result[r] += inter0 * v0;
      result[r] += inter1 * v1;
      result[r] += inter2 * v2;
      result[r] += inter3 * v3;
    }
    bn += 1024;
  }
  #pragma unroll
  for (uint r = 0; r < RTILE; ++r) {
    float res = result[r];
    for (ushort sn = 16; sn >= 1; sn >>= 1) {
      res += simd_shuffle_down(res, sn);
    }
    if (simd_lid == 0) {
      partial[r][sgN] = res;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgN < RTILE && simd_lid == 0 && base_tok + sgN < total_rows) {
    float total = partial[sgN][0];
    for (int s = 1; s < 8; s++) {
      total += partial[sgN][s];
    }
    mixes[size_t(base_tok + sgN) * MIX + row] = total;
  }
)metal";

inline int choose_row_tile(int rows) {
    if (rows <= 1) {
        return 1;
    }
    if (rows % 4 == 0) {
        return 4;
    }
    if (rows % 3 == 0) {
        return 3;
    }
    if (rows % 2 == 0) {
        return 2;
    }
    return rows < 4 ? rows : 4;
}

inline Array dispatch_project(const Array& residual, const Array& weight, float eps) {
    constexpr int input = streams * hidden;
    const int rows = residual.shape(0);
    if (rows <= 1) {
        static const auto kernel = vf::metal_kernel(
            "vf_glm53_hc_mix_rms_gemv", {"x", "fn", "eps"}, {"mixes"},
            omlx_glm::hc_mix_source);
        return kernel({residual, weight, mx::reshape(Array(eps), {1})}, {{rows, outputs}}, {mx::float32},
                      {256 * outputs, rows, 1}, {256, 1, 1},
                      {{"T", residual.dtype()}, {"HCD", input}, {"MIX", outputs}}, std::nullopt, false, {})[0];
    }
    static const auto tiled = vf::metal_kernel(
        "vf_glm53_hc_mix_rms_gemv_tiled", {"x", "fn", "eps"}, {"mixes"},
        hc_mix_tiled_source);
    const int rtile = choose_row_tile(rows);
    const int grid_y = (rows + rtile - 1) / rtile;
    return tiled({residual, weight, mx::reshape(Array(eps), {1})}, {{rows, outputs}}, {mx::float32},
                 {256 * outputs, grid_y, 1}, {256, 1, 1},
                 {{"T", residual.dtype()}, {"HCD", input}, {"MIX", outputs}, {"RTILE", rtile}},
                 std::nullopt, false, {})[0];
}

inline Array project_rows(const Array& residual, const Array& weight, float eps,
                          bool track_width = true) {
    const int rows = residual.shape(0);
    calls += rows;
    if (track_width && rows >= 0 && rows < static_cast<int>(dispatches_by_width.size())) {
        ++dispatches_by_width.at(rows);
    }
    return dispatch_project(residual, weight, eps);
}

inline Array project(const Array& residual, const Array& weight, float eps) {
    return project_rows(residual, weight, eps, true);
}

} // namespace vf::glm_hc_mix
