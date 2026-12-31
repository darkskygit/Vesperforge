// SPDX-License-Identifier: MIT
// Adapted from asher/mlx-kquant at b871506d95d97344b486cfe038ee8fb5273e1f00.
// Upstream: metal/mlx/backend/metal/kernels/kq_verify_nax.h
// SHA-256: 66222cfdfacc9bcf8b86b280388fa10418665cc7eab61a22da23e4acc73084cf
/*
MIT License

Copyright © 2026 Asher Feldman

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#pragma once

namespace vf::nax_verify_qmv::source {

inline constexpr auto metal_header = R"metal(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

inline half2 vf_nax_verify_qpair(uint q) {
    uint packed = (q & 0xfu) | ((q & 0xf00u) << 8);
    return as_type<half2>(0x64006400u | packed) - half2(1032.0h);
}

inline half2 vf_nax_verify_centered_pair(uint lo, uint hi, half offset) {
    return as_type<half2>(0x64006400u | lo | (hi << 16)) - half2(offset);
}

template <int Bits, int GroupSize>
__attribute__((noinline)) float vf_nax_verify_safe_split(
    const device bfloat* xr, const device uchar* packed,
    const device bfloat* scales, const device bfloat* biases, uint start, uint end) {
    float safe = 0.0f;
    for (uint kb = start; kb < end; kb += GroupSize) {
        const float s = float(scales[kb / GroupSize]);
        const float bi = float(biases[kb / GroupSize]);
        const device uchar* codes = packed + size_t(kb) * Bits / 8;
        #pragma clang loop unroll(disable)
        for (uint t = 0; t < GroupSize; ++t) {
            const uint bit = Bits * t;
            const uint byte = bit >> 3;
            const uint shift = bit & 7u;
            uint word = uint(codes[byte]);
            if (shift + Bits > 8) {
                word |= uint(codes[byte + 1]) << 8;
            }
            const uint code = (word >> shift) & ((1u << Bits) - 1u);
            safe = fma(float(xr[kb + t]), fma(s, float(code), bi), safe);
        }
    }
    return safe;
}
)metal";

inline constexpr auto grid_split_source = R"metal(
    namespace to = mpp::tensor_ops;
    constexpr auto desc = to::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        to::matmul2d_descriptor::mode::multiply_accumulate);
    to::matmul2d<desc, execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat, half, float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat, half, float>();
    // MSL 4.1 adds thread address spaces to decltype of the local fragments.
    using Left = metal::remove_addrspace_t<decltype(a)>;
    using Right = metal::remove_addrspace_t<decltype(b)>;
    auto g_acc = op.get_destination_cooperative_tensor<Left, Right, float>();

    const uint M = uint(x_shape[0]);
    const uint N = uint(w_shape[0]);
    const uint K = uint(x_shape[1]);
    const uint PART = DIRECT ? K : K / threadgroups_per_grid.z;
    const uint lane = thread_index_in_simdgroup;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) | ((lane >> 1) & 3u);
    const uint q = (qid & 2u) | (lane & 1u);
    const uint first_n =
        (threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup) * 32;
    const uint split = threadgroup_position_in_grid.z;
    const uint row_base = DUAL_ROW ? threadgroup_position_in_grid.y * 16u : 0u;
    const uint fm0 = row_base + fm;
    const bool xrow0 = fm0 < M;
    const device bfloat* xr0 = x + size_t(xrow0 ? fm0 : 0) * K;
    const uint fm1 = row_base + fm + 8u;
    const bool xrow1 = DUAL_ROW && (fm1 < M);
    const device bfloat* xr1 = x + size_t(xrow1 ? fm1 : 0) * K;
    const size_t k_groups = K / GS;

    #pragma unroll
    for (short i = 0; i < 8; ++i) a[i] = bfloat(0);

    float accum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float accum1[DUAL_ROW ? 8 : 1] = {0};
    constexpr float q_mid = float(1u << (BITS - 1));

    for (uint kb = split * PART; kb < (split + 1) * PART; kb += GS) {
        #pragma unroll
        for (short i = 0; i < 16; ++i) g_acc[i] = 0.0f;
        float xsum = 0.0f;
        float xsum1 = 0.0f;

        #pragma unroll
        for (short step = 0; step < GS / 16; ++step) {
            const uint k = kb + 16 * step + 4 * q;
            if (xrow0) {
                const auto xv = *(const device vec<bfloat, 4>*)(xr0 + k);
                a[0] = xv[0];
                a[1] = xv[2];
                a[2] = xv[1];
                a[3] = xv[3];
                xsum += (float(xv[0]) + float(xv[1])) + (float(xv[2]) + float(xv[3]));
            }
            if constexpr (DUAL_ROW) {
                if (xrow1) {
                    const auto xv1 = *(const device vec<bfloat, 4>*)(xr1 + k);
                    a[4] = xv1[0];
                    a[5] = xv1[2];
                    a[6] = xv1[1];
                    a[7] = xv1[3];
                    xsum1 += (float(xv1[0]) + float(xv1[1])) + (float(xv1[2]) + float(xv1[3]));
                }
            }
            #pragma unroll
            for (short r = 0; r < 4; ++r) {
                const uint row = first_n + fm + 8 * r;
                half2 q_even, q_odd;
                if constexpr (BITS == 4) {
                    const device ushort* packed = reinterpret_cast<const device ushort*>(w);
                    const uint codes = packed[size_t(row) * (K / 4) + k / 4];
                    q_even = vf_nax_verify_qpair(codes);
                    q_odd = vf_nax_verify_qpair(codes >> 4);
                } else if constexpr (BITS == 8) {
                    const device uchar4* packed = reinterpret_cast<const device uchar4*>(w);
                    const uchar4 v = packed[size_t(row) * (K / 4) + k / 4];
                    q_even = vf_nax_verify_centered_pair(uint(v.x), uint(v.z), 1152.0h);
                    q_odd = vf_nax_verify_centered_pair(uint(v.y), uint(v.w), 1152.0h);
                } else if constexpr (BITS == 6) {
                    const device uchar* bytes = reinterpret_cast<const device uchar*>(w);
                    const device uchar* p = bytes + size_t(row) * ((K / 4) * 3) + (k / 4) * 3;
                    const uint lo = p[0], mid = p[1], hi = p[2];
                    q_even = vf_nax_verify_centered_pair(lo & 63u, ((mid >> 4) | (hi << 4)) & 63u, 1056.0h);
                    q_odd = vf_nax_verify_centered_pair(((lo >> 6) | (mid << 2)) & 63u, hi >> 2, 1056.0h);
                } else {
                    const device uchar* bytes = reinterpret_cast<const device uchar*>(w);
                    const uint upper = q & 1u;
                    const device uchar* p = bytes + size_t(row) * ((K / 8) * 5) + (k / 8) * 5 + 2 * upper;
                    const uint v = (uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16)) >> (4 * upper);
                    q_even = vf_nax_verify_centered_pair(v & 31u, (v >> 10) & 31u, 1040.0h);
                    q_odd = vf_nax_verify_centered_pair((v >> 5) & 31u, (v >> 15) & 31u, 1040.0h);
                }
                b[4 * r]     = q_even.x;
                b[4 * r + 1] = q_even.y;
                b[4 * r + 2] = q_odd.x;
                b[4 * r + 3] = q_odd.y;
            }
            op.run(a, b, g_acc);
        }

        // Bits 0 and 3 select q without changing fm, so the reduction stays in one row.
        xsum += simd_shuffle_xor(xsum, 1);
        xsum += simd_shuffle_xor(xsum, 8);
        if constexpr (DUAL_ROW) {
            xsum1 += simd_shuffle_xor(xsum1, 1);
            xsum1 += simd_shuffle_xor(xsum1, 8);
        }

        if (xrow0) {
            const size_t g = kb / GS;
            #pragma unroll
            for (short f = 0; f < 2; ++f) {
                #pragma unroll
                for (short j = 0; j < 4; ++j) {
                    const uint n = first_n + 16 * f + 4 * q + j;
                    const size_t affine = size_t(n) * k_groups + g;
                    const float s = float(scales[affine]);
                    const float bi = fma(s, q_mid, float(biases[affine]));
                    accum[4 * f + j] += fma(s, g_acc[8 * f + j], xsum * bi);
                    if constexpr (DUAL_ROW) {
                        if (xrow1) {
                            accum1[4 * f + j] += fma(s, g_acc[8 * f + 4 + j], xsum1 * bi);
                        }
                    }
                }
            }
        }
    }

    if (xrow0) {
        #pragma unroll
        for (short f = 0; f < 2; ++f) {
            #pragma unroll
            for (short j = 0; j < 4; ++j) {
                const uint n = first_n + 16 * f + 4 * q + j;
                float value = accum[4 * f + j];
                // Non-finite group terms stay non-finite through the split's reduction.
                if (!isfinite(value)) {
                    const device uchar* packed = reinterpret_cast<const device uchar*>(w) +
                        size_t(n) * (size_t(K) * BITS / 8);
                    const size_t affine = size_t(n) * k_groups;
                    value = vf_nax_verify_safe_split<BITS, GS>(
                        xr0, packed, scales + affine, biases + affine, split * PART, (split + 1) * PART);
                }
                if constexpr (DIRECT) {
                    partials[size_t(fm0) * N + n] = T(value);
                } else {
                    partials[(size_t(split) * M + fm0) * N + n] = T(value);
                }
            }
        }
    }
    if constexpr (DUAL_ROW) {
        if (xrow1) {
            #pragma unroll
            for (short f = 0; f < 2; ++f) {
                #pragma unroll
                for (short j = 0; j < 4; ++j) {
                    const uint n = first_n + 16 * f + 4 * q + j;
                    float value = accum1[4 * f + j];
                    if (!isfinite(value)) {
                        const device uchar* packed = reinterpret_cast<const device uchar*>(w) +
                            size_t(n) * (size_t(K) * BITS / 8);
                        const size_t affine = size_t(n) * k_groups;
                        value = vf_nax_verify_safe_split<BITS, GS>(
                            xr1, packed, scales + affine, biases + affine, split * PART, (split + 1) * PART);
                    }
                    if constexpr (DIRECT) {
                        partials[size_t(fm1) * N + n] = T(value);
                    } else {
                        partials[(size_t(split) * M + fm1) * N + n] = T(value);
                    }
                }
            }
        }
    }
)metal";

inline constexpr auto accumulate_source = R"metal(
    const uint i = thread_position_in_grid.x;
    const uint LENGTH = uint(partials_shape[1]) * uint(partials_shape[2]);
    if (i >= uint(LENGTH)) return;
    const short SPLITS = short(partials_shape[0]);
    float sum = partials[i];
    for (short split = 1; split < SPLITS; ++split) {
        sum += partials[size_t(split) * size_t(LENGTH) + i];
    }
    if (!isfinite(sum)) {
        float scaled = partials[i] * 0.03125f;
        for (short split = 1; split < SPLITS; ++split) {
            scaled += partials[size_t(split) * size_t(LENGTH) + i] * 0.03125f;
        }
        sum = scaled * 32.0f;
    }
    out[i] = T(sum);
)metal";

} // namespace vf::nax_verify_qmv::source
