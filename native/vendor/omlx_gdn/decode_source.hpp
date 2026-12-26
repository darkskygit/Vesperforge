#pragma once

// SPDX-License-Identifier: Apache-2.0
// From the installed oMLX qwen35_gdn_prework.py. See THIRD_PARTY.md.
// Copyright (c) 2026 David Dalcu.  The Qwen4 decode prework and norm-gate
// kernels below, and their prefill variants, are adapted from ddalcu/mlx-serve's
// MIT-licensed ``src/transformer.zig`` at tag ``v26.8.11-pre-release.1``.
// Preserve this scoped notice with those kernels.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//

namespace vf::gdn::metal {

inline constexpr auto decode_header = R"metal(
    inline float omlx_log1p(float x) {
        float xp1 = 1.0f + x;
        if (xp1 == metal::numeric_limits<float>::max()) {
            return metal::numeric_limits<float>::max();
        }
        if (xp1 == 1.0f) {
            return x;
        }
        return x * (metal::log(xp1) / (xp1 - 1.0f));
    }

    // nn.softplus(x) = logaddexp(x, 0) as MLX's LogAddExp runs it in T:
    // BF16 rounds exp and log1p to T, while FP16 takes the native half exp
    // and adds MLX's float log1p unrounded.
    template <typename T>
    inline T omlx_softplus(T x) {
        const T neg_abs = -metal::abs(x);
        const T positive = metal::max(x, T(0));
        if constexpr (metal::is_same_v<T, half>) {
            return T(float(positive) + omlx_log1p(float(metal::exp(neg_abs))));
        } else {
            const T exp_term = T(metal::precise::exp(float(neg_abs)));
            const T log_term = T(omlx_log1p(float(exp_term)));
            return T(float(positive) + float(log_term));
        }
    }

    inline float omlx_softplus_f32(float x) {
        const float neg_abs = -metal::abs(x);
        const float positive = metal::max(x, 0.0f);
        const float exp_term = metal::precise::exp(neg_abs);
        const float xp1 = 1.0f + exp_term;
        if (xp1 == metal::numeric_limits<float>::max()) {
            return positive + metal::numeric_limits<float>::max();
        }
        if (xp1 == 1.0f) {
            return positive + exp_term;
        }
        return positive + exp_term * (metal::precise::log(xp1) / (xp1 - 1.0f));
    }

    template <typename T>
    inline float omlx_l2_row_sum(T partial) {
        if constexpr (metal::is_same_v<T, half>) {
            return float(simd_sum(partial));
        } else {
            float tv = float(partial);
            tv += simd_shuffle_xor(tv, short(16));
            tv += simd_shuffle_xor(tv, short(8));
            tv += simd_shuffle_xor(tv, short(4));
            tv += simd_shuffle_xor(tv, short(2));
            tv += simd_shuffle_xor(tv, short(1));
            return tv;
        }
    }
)metal";

// Multirow Qwen4 L2 prework. Uses the existing depthwise taps and writes
// a compact owning convolution tail directly from the final input rows.
inline constexpr auto prefill_prework = R"metal(
    const T q_scale = T(params[0]);
    const T k_scale = T(params[1]);
    const float eps = params[2];
    const uint rows = uint(params[3]);

    const uint row = threadgroup_position_in_grid.y;
    const uint logical_head = threadgroup_position_in_grid.z;
    const uint lane = thread_index_in_simdgroup;
    const bool is_q = logical_head < HK;
    const bool is_k = logical_head >= HK && logical_head < 2 * HK;
    const uint first = logical_head * DK + lane * 4;
    T activated[4];
    T partial = T(0);
    float sumsq = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        const uint c = first + i;
        float acc = 0;
        for (uint tap = 0; tap < 4; ++tap) {
            const uint r = row + tap;
            const T x = r < 3 ? history[r * C + c] : qkv[(r - 3) * C + c];
            acc += float(x) * float(weight[c * 4 + tap]);
        }
        // Keep the stock convolution, sigmoid and SiLU BF16 boundaries.
        const float conv_rounded = float(T(acc));
        const T conv = T(conv_rounded);
        const auto sy = 1 / (1 + metal::precise::exp(metal::abs(conv)));
        const T sigmoid = conv < 0 ? sy : 1 - sy;
        const float act_rounded = float(T(conv * sigmoid));
        const T act = T(act_rounded);
        activated[i] = act;
#ifdef VF_GDN_PREFILL_DIAGNOSTICS
        diagnostic_conv[row * C + c] = conv;
        diagnostic_activation[row * C + c] = act;
#endif
        if (is_q || is_k) {
            if constexpr (DenseVariant) {
                const float val = float(act);
                sumsq += val * val;
            } else {
                const T squared = T(act * act);
                partial = T(float(partial) + float(squared));
            }
        }
        if (row + 3 >= rows) {
            tail[(row + 3 - rows) * C + c] = qkv[row * C + c];
        }
    }
    if (is_q || is_k) {
        const uint head = is_q ? logical_head : logical_head - HK;
        const uint offset = (row * HK + head) * DK + lane * 4;
        if constexpr (DenseVariant) {
            sumsq = simd_sum(sumsq);
            const float inv = metal::precise::rsqrt(sumsq / float(DK) + float(eps) / float(DK));
            const T scale = is_q ? q_scale : k_scale;
            for (uint i = 0; i < 4; ++i) {
                const T rms = T(float(activated[i]) * inv);
                const T scaled = T(float(scale) * float(rms));
                if (is_q) {
                    q[offset + i] = scaled;
                } else {
                    k[offset + i] = scaled;
                }
            }
        } else {
            const float sum = omlx_l2_row_sum(partial);
            const T with_eps = T(float(T(sum)) + float(T(1e-6f)));
            const T inverse = T(metal::precise::rsqrt(float(with_eps)));
            for (uint i = 0; i < 4; ++i) {
                const T l2 = T(float(activated[i]) * float(inverse));
                if (is_q) {
                    q[offset + i] = T(float(l2) * float(q_scale));
                } else {
                    k[offset + i] = l2;
                }
            }
        }
    } else {
        const uint offset = (row * HV + logical_head - 2 * HK) * DV + lane * 4;
        for (uint i = 0; i < 4; ++i) {
            v[offset + i] = activated[i];
        }
    }
)metal";

// Vectorized 4-simdgroup GDN prefill prework using packed_bfloat4 loads and stores.
inline constexpr auto prefill_prework_vec = R"metal(
    const T q_scale = T(params[0]);
    const T k_scale = T(params[1]);
    const float eps = params[2];
    const uint rows = uint(params[3]);

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.y * 4u + sg;
    const uint logical_head = threadgroup_position_in_grid.z;
    if (row >= rows) return;
    const bool is_q = logical_head < HK;
    const bool is_k = logical_head >= HK && logical_head < 2 * HK;
    const size_t first = size_t(logical_head) * size_t(DK) + size_t(lane) * 4u;
    const size_t stride_c = size_t(C);

    float4 t0, t1, t2, t3;
    {
        const uint r0 = row;
        const uint r1 = row + 1u;
        const uint r2 = row + 2u;
        const uint r3 = row + 3u;
        t0 = float4(r0 < 3u
            ? *(const device packed_bfloat4*)(history + size_t(r0) * stride_c + first)
            : *(const device packed_bfloat4*)(qkv + size_t(r0 - 3u) * stride_c + first));
        t1 = float4(r1 < 3u
            ? *(const device packed_bfloat4*)(history + size_t(r1) * stride_c + first)
            : *(const device packed_bfloat4*)(qkv + size_t(r1 - 3u) * stride_c + first));
        t2 = float4(r2 < 3u
            ? *(const device packed_bfloat4*)(history + size_t(r2) * stride_c + first)
            : *(const device packed_bfloat4*)(qkv + size_t(r2 - 3u) * stride_c + first));
        const packed_bfloat4 qcur =
            *(const device packed_bfloat4*)(qkv + size_t(r3 - 3u) * stride_c + first);
        t3 = float4(qcur);
        if (row + 3u >= rows) {
            *(device packed_bfloat4*)(tail + size_t(row + 3u - rows) * stride_c + first) = qcur;
        }
    }

    const float4 w0 = float4(*(const device packed_bfloat4*)(weight + (first + 0u) * 4u));
    const float4 w1 = float4(*(const device packed_bfloat4*)(weight + (first + 1u) * 4u));
    const float4 w2 = float4(*(const device packed_bfloat4*)(weight + (first + 2u) * 4u));
    const float4 w3 = float4(*(const device packed_bfloat4*)(weight + (first + 3u) * 4u));

    float accs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    accs[0] += t0.x * w0.x;
    accs[0] += t1.x * w0.y;
    accs[0] += t2.x * w0.z;
    accs[0] += t3.x * w0.w;
    accs[1] += t0.y * w1.x;
    accs[1] += t1.y * w1.y;
    accs[1] += t2.y * w1.z;
    accs[1] += t3.y * w1.w;
    accs[2] += t0.z * w2.x;
    accs[2] += t1.z * w2.y;
    accs[2] += t2.z * w2.z;
    accs[2] += t3.z * w2.w;
    accs[3] += t0.w * w3.x;
    accs[3] += t1.w * w3.y;
    accs[3] += t2.w * w3.z;
    accs[3] += t3.w * w3.w;

    T activated[4];
    T partial = T(0);
    float sumsq = 0.0f;
    for (uint i = 0; i < 4u; ++i) {
        const float conv_rounded = float(T(accs[i]));
        const T conv = T(conv_rounded);
        const auto sy = 1 / (1 + metal::precise::exp(metal::abs(conv)));
        const T sigmoid = conv < 0 ? sy : 1 - sy;
        const float act_rounded = float(T(conv * sigmoid));
        const T act = T(act_rounded);
        activated[i] = act;
        if (is_q || is_k) {
            if constexpr (DenseVariant) {
                const float val = float(act);
                sumsq += val * val;
            } else {
                const T squared = T(act * act);
                partial = T(float(partial) + float(squared));
            }
        }
    }

    if (is_q || is_k) {
        const uint head = is_q ? logical_head : logical_head - HK;
        const size_t offset = (size_t(row) * size_t(HK) + size_t(head)) * size_t(DK) + size_t(lane) * 4u;
        if constexpr (DenseVariant) {
            sumsq = simd_sum(sumsq);
            const float inv = metal::precise::rsqrt(sumsq / float(DK) + float(eps) / float(DK));
            const T scale = is_q ? q_scale : k_scale;
            const packed_bfloat4 out_v(
                T(float(scale) * float(T(float(activated[0]) * inv))),
                T(float(scale) * float(T(float(activated[1]) * inv))),
                T(float(scale) * float(T(float(activated[2]) * inv))),
                T(float(scale) * float(T(float(activated[3]) * inv))));
            if (is_q) {
                *(device packed_bfloat4*)(q + offset) = out_v;
            } else {
                *(device packed_bfloat4*)(k + offset) = out_v;
            }
        } else {
            const float sum = omlx_l2_row_sum(partial);
            const T with_eps = T(float(T(sum)) + float(T(1e-6f)));
            const T inverse = T(metal::precise::rsqrt(float(with_eps)));
            const packed_bfloat4 out_v(
                is_q ? T(float(T(float(activated[0]) * float(inverse))) * float(q_scale))
                     : T(float(activated[0]) * float(inverse)),
                is_q ? T(float(T(float(activated[1]) * float(inverse))) * float(q_scale))
                     : T(float(activated[1]) * float(inverse)),
                is_q ? T(float(T(float(activated[2]) * float(inverse))) * float(q_scale))
                     : T(float(activated[2]) * float(inverse)),
                is_q ? T(float(T(float(activated[3]) * float(inverse))) * float(q_scale))
                     : T(float(activated[3]) * float(inverse)));
            if (is_q) {
                *(device packed_bfloat4*)(q + offset) = out_v;
            } else {
                *(device packed_bfloat4*)(k + offset) = out_v;
            }
        }
    } else {
        const size_t offset = (size_t(row) * size_t(HV) + size_t(logical_head - 2 * HK)) * size_t(DV) + size_t(lane) * 4u;
        *(device packed_bfloat4*)(v + offset) = packed_bfloat4(
            activated[0], activated[1], activated[2], activated[3]);
    }
)metal";

inline constexpr auto decode = R"metal(
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint hv = threadgroup_position_in_grid.z;
    const uint hk = hv / uint(HV / HK);
    threadgroup T tq[DK];
    threadgroup T tk[DK];
    threadgroup T tv[DV];
    threadgroup T ty[DV];
    threadgroup float tg_g[1];
    threadgroup T tg_beta[1];

    // Recurrence geometry (packed kernel): four lanes per value row.
    constexpr int lanes_per_row = 4;
    constexpr int rows_per_simdgroup = 32 / lanes_per_row;
    constexpr int values_per_lane = DK / lanes_per_row;
    constexpr int partials_per_lane = values_per_lane / 4;
    const int lane_in_row = int(lane) & (lanes_per_row - 1);
    const int dv_idx = int(sg) * rows_per_simdgroup + int(lane) / lanes_per_row;
    auto i_state = state_in + (int(hv) * DV + dv_idx) * DK + lane_in_row * values_per_lane;
    auto o_state = state_out + (int(hv) * DV + dv_idx) * DK + lane_in_row * values_per_lane;

    float state[values_per_lane];
    for (int pb = 0; pb < partials_per_lane; ++pb) {
        const packed_float4 values = *(const device packed_float4*)(i_state + pb * 4);
        for (int i = 0; i < 4; ++i) {
            state[pb * 4 + i] = values[i];
        }
    }

    if (sg < 3) {
        const bool is_q = sg == 0;
        const bool is_k = sg == 1;
        const uint head = (is_q || is_k) ? hk : hv;
        const uint channel_base = is_q ? head * uint(DK)
                           : (is_k ? uint(HK) * uint(DK) + head * uint(DK)
                                   : 2 * uint(HK) * uint(DK) + head * uint(DV));
        const bool write_conv = !(is_q || is_k) || (hv % uint(HV / HK)) == 0;

        using Packed = metal::packed_vec<T, 4>;
        const uint first = channel_base + lane * 4;
        const Packed curr = *(const device Packed*)(qkv + first);
        const Packed h0 = *(const device Packed*)(conv_state + first);
        const Packed h1 = *(const device Packed*)(conv_state + uint(C) + first);
        const Packed h2 = *(const device Packed*)(conv_state + 2 * uint(C) + first);
        if (write_conv) {
            *(device Packed*)(conv_out + first) = h1;
            *(device Packed*)(conv_out + uint(C) + first) = h2;
            *(device Packed*)(conv_out + 2 * uint(C) + first) = curr;
        }
        T activated[4];
        T l2acc = T(0);
        float sumsq = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            uint channel = channel_base + lane * 4 + i;
            float acc = 0.0f;
            acc += float(h0[i]) * float(conv_w[channel * 4]);
            acc += float(h1[i]) * float(conv_w[channel * 4 + 1]);
            acc += float(h2[i]) * float(conv_w[channel * 4 + 2]);
            acc += float(curr[i]) * float(conv_w[channel * 4 + 3]);
            const T conv = T(acc);
            const auto sy = 1 / (1 + metal::precise::exp(metal::abs(conv)));
            const T act = conv * T((conv < T(0)) ? sy : 1 - sy);
            activated[i] = act;
            if constexpr (DenseVariant) {
                const float val = float(act);
                sumsq += val * val;
            } else {
                const T sqv = T(float(act) * float(act));
                l2acc = T(float(l2acc) + float(sqv));
            }
        }

        if (is_q || is_k) {
            if constexpr (DenseVariant) {
                sumsq = simd_sum(sumsq);
                const float inv = metal::precise::rsqrt(sumsq / float(DK) + params[2] / float(DK));
                const T scale = T(params[is_q ? 0 : 1]);
                for (uint i = 0; i < 4; ++i) {
                    const T rms = T(float(activated[i]) * inv);
                    const T value = T(float(scale) * float(rms));
                    if (is_q) {
                        tq[lane * 4 + i] = value;
                    } else {
                        tk[lane * 4 + i] = value;
                    }
                }
            } else {
                float tv_sum = omlx_l2_row_sum(l2acc);
                const T eps_l2 = T(float(T(tv_sum)) + float(T(1e-6f)));
                const T inv = T(metal::precise::rsqrt(float(eps_l2)));
                for (uint i = 0; i < 4; ++i) {
                    const T l2 = T(float(activated[i]) * float(inv));
                    if (is_q) {
                        tq[lane * 4 + i] = T(float(l2) * float(T(params[0])));
                    } else {
                        tk[lane * 4 + i] = l2;
                    }
                }
            }
        } else {
            for (uint i = 0; i < 4; ++i) {
                tv[lane * 4 + i] = activated[i];
            }
        }
    } else if (sg == 3 && lane == 0) {
        const uint head = hv;
        const T bv = b_in[head];
        // MLX's Sigmoid functor, rounded to T once.
        const auto by = 1 / (1 + metal::precise::exp(metal::abs(bv)));
        tg_beta[0] = T((bv < T(0)) ? by : 1 - by);

        float sp_f;
        if constexpr (DT_F32) {
            const float apd = float(a_in[head]) + float(dt_bias[head]);
            sp_f = omlx_softplus_f32(apd);
        } else {
            const T apd = T(float(a_in[head]) + float(dt_bias[head]));
            sp_f = float(omlx_softplus(apd));
        }
        float ea = metal::precise::exp(float(A_log[head]));
        tg_g[0] = metal::precise::exp(-(ea * sp_f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        float gt = static_cast<float>(tg_g[0]);
        const threadgroup T* q_ = tq + lane_in_row * values_per_lane;
        const threadgroup T* k_ = tk + lane_in_row * values_per_lane;

        float part[partials_per_lane];
        for (int pb = 0; pb < partials_per_lane; ++pb) {
          float acc = 0.0f;
          for (int i = 0; i < 4; ++i) {
            int e = pb * 4 + i;
            state[e] = state[e] * gt;
            acc += state[e] * static_cast<float>(k_[e]);
          }
          part[pb] = acc;
        }
        float kv_mem =
            ((part[0] + part[1]) + (part[2] + part[3])) +
            ((part[4] + part[5]) + (part[6] + part[7]));
        kv_mem += simd_shuffle_xor(kv_mem, 1);
        kv_mem += simd_shuffle_xor(kv_mem, 2);

        auto delta =
            (static_cast<float>(tv[dv_idx]) - kv_mem) *
            static_cast<float>(tg_beta[0]);

        for (int pb = 0; pb < partials_per_lane; ++pb) {
          float acc = 0.0f;
          for (int i = 0; i < 4; ++i) {
            int e = pb * 4 + i;
            state[e] = state[e] + static_cast<float>(k_[e]) * delta;
            acc += state[e] * static_cast<float>(q_[e]);
          }
          part[pb] = acc;
        }
        float row_out =
            ((part[0] + part[1]) + (part[2] + part[3])) +
            ((part[4] + part[5]) + (part[6] + part[7]));
        row_out += simd_shuffle_xor(row_out, 1);
        row_out += simd_shuffle_xor(row_out, 2);
        if (lane_in_row == 0) {
          ty[dv_idx] = static_cast<T>(row_out);
        }

        for (int pb = 0; pb < partials_per_lane; ++pb) {
            const int e = pb * 4;
            *(device packed_float4*)(o_state + e) =
                packed_float4(state[e], state[e + 1], state[e + 2], state[e + 3]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        uint base = hv * uint(DV) + lane * 4;
        float xs[4];
        float sumsq = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            xs[i] = float(ty[lane * 4 + i]);
            sumsq += xs[i] * xs[i];
        }
        sumsq = simd_sum(sumsq);
        float inv = metal::precise::rsqrt(sumsq / float(DV) + params[2]);
        using Packed = metal::packed_vec<T, 4>;
        const Packed zs = *(const device Packed*)(z + base);
        const auto weights = *(const device metal::packed_vec<metal::conditional_t<W_F32, float, T>, 4>*)
            (norm_w + lane * 4);
        Packed result;
        for (uint i = 0; i < 4; ++i) {
            const float norm_f = W_F32
                ? (float(weights[i]) * (xs[i] * inv))
                : float(T(weights[i]) * T(xs[i] * inv));
            float zv = float(zs[i]);
            float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(zv)));
            float sig = zv < 0.0f ? sy : 1.0f - sy;
            if constexpr (DenseVariant) {
                const float gate = zv * sig;
                result[i] = T(norm_f * gate);
            } else {
                result[i] = T(norm_f * sig);
            }
        }
        *(device Packed*)(out + base) = result;
    }
)metal";

} // namespace vf::gdn::metal
