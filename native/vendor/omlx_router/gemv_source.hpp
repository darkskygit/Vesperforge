// SPDX-License-Identifier: Apache-2.0
// oMLX qwen35_moe_router.py, SHA-256 7ae83d75dc08dffb2874cfa22beff3b61ebc71a4ddf7760b26cae8ed1edf9d72
#pragma once

namespace vf::omlx_router {
inline constexpr auto header = R"metal(
template <typename T, int K, int R>
METAL_FUNC void omlx_router_gemv_rows(
    const device T* mat, const device T* x, uint lane, thread float* result) {
  for (int r = 0; r < R; r++) {
    result[r] = 0;
  }
  for (int i = 0; i < K / 128; i++) {
    const int bn = int(lane) * 4 + i * 128;
    float v_coeff[4];
    for (int tn = 0; tn < 4; tn++) {
      v_coeff[tn] = static_cast<float>(x[bn + tn]);
    }
    for (int r = 0; r < R; r++) {
      T inter[4];
      for (int tn = 0; tn < 4; tn++) {
        inter[tn] = mat[r * K + bn + tn];
      }
      for (int tn = 0; tn < 4; tn++) {
        result[r] += inter[tn] * v_coeff[tn];
      }
    }
  }
  for (int r = 0; r < R; r++) {
    for (ushort sn = 16; sn >= 1; sn >>= 1) {
      result[r] += simd_shuffle_down(result[r], sn);
    }
  }
}
)metal";
inline constexpr auto source = R"metal(
    const uint lane = thread_index_in_simdgroup;
    const int s = int(threadgroup_position_in_grid.y) * NSG +
                  int(simdgroup_index_in_threadgroup);
    const int expert = s / M;
    const int m = s % M;
    float result[1];
    omlx_router_gemv_rows<T, K, 1>(w + size_t(expert) * K, x + m * K, lane, result);
    if (lane == 0) {
      y[m * N + expert] = static_cast<T>(result[0]);
    }
)metal";
}
