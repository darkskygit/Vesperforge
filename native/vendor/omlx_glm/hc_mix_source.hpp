// SPDX-License-Identifier: Apache-2.0
// oMLX decode_kernels.py, SHA-256 4092ec48accb4cfd7474790437597e4e3ec2d13e1e9924df46af5fdd520788e8
#pragma once

namespace vf::omlx_glm {
inline constexpr auto hc_mix_source = R"metal(
  const uint lid = thread_position_in_threadgroup.x;
  const uint simd_lid = thread_index_in_simdgroup;
  const uint simd_gid = simdgroup_index_in_threadgroup;
  const int tok = int(threadgroup_position_in_grid.y);
  const int row = int(threadgroup_position_in_grid.x);
  constexpr int KSZ = HCD;
  const device T* xr = x + size_t(tok) * KSZ;

  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[32];
  for (int v = 0; v < 4; v++) {
    const uint vt = uint(v) * 256 + lid;
    float acc = 0;
    for (uint r = 0; r < uint(KSZ); r += 1024 * 4) {
      for (int i = 0; i < 4; i++) {
        float xi = static_cast<float>(xr[r + vt * 4 + i]);
        acc += xi * xi;
      }
    }
    acc = simd_sum(acc);
    if (simd_lid == 0) {
      local_sums[v * 8 + int(simd_gid)] = acc;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0) {
    float acc = simd_sum(local_sums[simd_lid]);
    if (simd_lid == 0) {
      local_inv_mean[0] = metal::precise::rsqrt(acc / KSZ + eps[0]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = local_inv_mean[0];

  threadgroup float partial[8];
  const int sgN = int(simd_gid);
  float result = 0;
  const device auto* mrow = fn + size_t(row) * KSZ;
  int bn = (32 * sgN + int(simd_lid)) * 4;
  for (int i = 0; i < KSZ / 1024; ++i) {
    float v_coeff[4];
    float inter[4];
    for (int tn = 0; tn < 4; tn++) {
      v_coeff[tn] = static_cast<float>(xr[bn + tn]) * inv;
    }
    for (int tn = 0; tn < 4; tn++) {
      inter[tn] = static_cast<float>(mrow[bn + tn]);
    }
    for (int tn = 0; tn < 4; tn++) {
      result += inter[tn] * v_coeff[tn];
    }
    bn += 1024;
  }
  for (ushort sn = 16; sn >= 1; sn >>= 1) {
    result += simd_shuffle_down(result, sn);
  }
  if (simd_lid == 0) {
    partial[sgN] = result;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgN == 0 && simd_lid == 0) {
    float total = partial[0];
    for (int s = 1; s < 8; s++) {
      total += partial[s];
    }
    mixes[size_t(tok) * MIX + row] = total;
  }
)metal";
}
