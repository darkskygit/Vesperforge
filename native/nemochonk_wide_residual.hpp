#pragma once

// Three-stream WideResidual mixing and fused RMSNorm operators.
// State layout is BF16 [rows, 3, D] with FP32 internal accumulation.

#include "metal_kernel.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vf::nemochonk::wide_residual {

namespace mx = mlx::core;
using Array = mx::array;

inline constexpr int kNumStreams = 3;
inline constexpr float kDefaultMaxForget = 0.1f;
inline constexpr float kDefaultNormEps = 1e-5f;

inline constexpr const char* kWideResHeader = R"metal(
inline float nc_wr_sigmoid(float z) {
    #pragma clang fp reassociate(off) contract(off)
    const float tail = 1.0f / (1.0f + metal::precise::exp(metal::abs(z)));
    return (z < 0.0f) ? tail : (1.0f - tail);
}

inline float nc_wr_sum_tg_256(float val, uint tid, uint lane, uint sg, threadgroup float* scratch) {
    #pragma clang fp reassociate(off) contract(off)
    val = simd_sum(val);
    if (lane == 0u) {
        scratch[sg] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = (lane < 8u) ? scratch[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0u) {
            scratch[8] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    (void)tid;
    return scratch[8];
}
)metal";

inline Array wide_residual_init_broadcast(const Array& tok_emb) {
    if (tok_emb.ndim() != 2) {
        throw std::invalid_argument("wide_residual_init_broadcast expects 2D [rows, D]");
    }
    Array x = tok_emb.dtype() == mx::bfloat16 ? tok_emb : mx::astype(tok_emb, mx::bfloat16);
    Array x3 = mx::expand_dims(x, 1);
    return mx::contiguous(mx::broadcast_to(x3, {x.shape(0), kNumStreams, x.shape(1)}));
}

inline float host_sigmoid_f32(float z) {
    const float tail = 1.0f / (1.0f + std::exp(std::fabs(z)));
    return (z < 0.0f) ? tail : (1.0f - tail);
}

// Reference single stream read followed by RMSNorm in FP32.
inline Array wide_res_read_norm_ref(
    const Array& streams,
    const Array& read_logit,
    const Array& norm_weight,
    float eps = kDefaultNormEps) {
    Array s_c = mx::contiguous(mx::astype(streams, mx::bfloat16));
    Array r_c = mx::contiguous(mx::astype(read_logit, mx::float32));
    Array w_c = mx::contiguous(mx::astype(norm_weight, mx::bfloat16));
    mx::eval({s_c, r_c, w_c});

    const int rows = s_c.shape(0);
    const int d = s_c.shape(2);
    const auto* sp = s_c.data<mx::bfloat16_t>();
    const float* rp = r_c.data<float>();
    const auto* wp = w_c.data<mx::bfloat16_t>();

    const float a0 = host_sigmoid_f32(rp[0]);
    const float a1 = host_sigmoid_f32(rp[1]);
    const float a2 = host_sigmoid_f32(rp[2]);

    std::vector<mx::bfloat16_t> out(static_cast<size_t>(rows) * static_cast<size_t>(d));
    std::vector<float> h(static_cast<size_t>(d));
    for (int row = 0; row < rows; ++row) {
        const size_t base = static_cast<size_t>(row) * 3u * static_cast<size_t>(d);
        const mx::bfloat16_t* s0 = sp + base;
        const mx::bfloat16_t* s1 = s0 + d;
        const mx::bfloat16_t* s2 = s1 + d;
        float sum_sq = 0.0f;
        for (int j = 0; j < d; ++j) {
            const float hj = (a0 * static_cast<float>(s0[j]) + a1 * static_cast<float>(s1[j])) +
                             a2 * static_cast<float>(s2[j]);
            h[static_cast<size_t>(j)] = hj;
            sum_sq += hj * hj;
        }
        const float rrms = 1.0f / std::sqrt(sum_sq * (1.0f / static_cast<float>(d)) + eps);
        for (int j = 0; j < d; ++j) {
            const float o = (h[static_cast<size_t>(j)] * rrms) * static_cast<float>(wp[j]);
            out[static_cast<size_t>(row) * static_cast<size_t>(d) + static_cast<size_t>(j)] =
                mx::bfloat16_t(o);
        }
    }
    return Array(out.data(), {rows, d}, mx::bfloat16);
}

// Reference stream discount and write in FP32, rounded to BF16.
inline Array wide_res_write_ref(
    const Array& streams,
    const Array& delta_y,
    const Array& retention_logit,
    const Array& write_logit,
    float max_forget = kDefaultMaxForget) {
    Array s_c = mx::contiguous(mx::astype(streams, mx::bfloat16));
    Array y_c = mx::contiguous(mx::astype(delta_y, mx::bfloat16));
    Array ret_c = mx::contiguous(mx::astype(retention_logit, mx::float32));
    Array wr_c = mx::contiguous(mx::astype(write_logit, mx::float32));
    mx::eval({s_c, y_c, ret_c, wr_c});

    const int rows = s_c.shape(0);
    const int d = s_c.shape(2);
    const auto* sp = s_c.data<mx::bfloat16_t>();
    const auto* yp = y_c.data<mx::bfloat16_t>();
    const float* retp = ret_c.data<float>();
    const float* wrp = wr_c.data<float>();

    float gamma[3];
    float omega[3];
    for (int r = 0; r < 3; ++r) {
        gamma[r] = 1.0f - max_forget * host_sigmoid_f32(-retp[r]);
        omega[r] = 2.0f * host_sigmoid_f32(wrp[r]);
    }

    std::vector<mx::bfloat16_t> out(static_cast<size_t>(rows) * 3u * static_cast<size_t>(d));
    for (int row = 0; row < rows; ++row) {
        const size_t s_base = static_cast<size_t>(row) * 3u * static_cast<size_t>(d);
        const size_t y_base = static_cast<size_t>(row) * static_cast<size_t>(d);
        for (int r = 0; r < 3; ++r) {
            const size_t off = s_base + static_cast<size_t>(r) * static_cast<size_t>(d);
            for (int j = 0; j < d; ++j) {
                #pragma clang fp contract(off)
                const float lhs = gamma[r] * static_cast<float>(sp[off + static_cast<size_t>(j)]);
                const float rhs = omega[r] * static_cast<float>(yp[y_base + static_cast<size_t>(j)]);
                out[off + static_cast<size_t>(j)] = mx::bfloat16_t(lhs + rhs);
            }
        }
    }
    return Array(out.data(), {rows, 3, d}, mx::bfloat16);
}

inline void validate_wide_res_streams(const Array& streams, const char* fn) {
    if (streams.ndim() != 3 || streams.shape(1) != kNumStreams || streams.shape(2) <= 0) {
        throw std::invalid_argument(std::string(fn) + " expects streams [rows, 3, D] with D > 0");
    }
}

// Single stream read plus RMSNorm Metal kernel.
inline Array vf_nemochonk_wide_res_read_norm(
    const Array& streams,
    const Array& read_logit,
    const Array& norm_weight,
    float eps = kDefaultNormEps) {
    validate_wide_res_streams(streams, "vf_nemochonk_wide_res_read_norm");
    const int rows = streams.shape(0);
    const int d = streams.shape(2);
    if (read_logit.size() != kNumStreams || norm_weight.size() != static_cast<size_t>(d)) {
        throw std::invalid_argument("vf_nemochonk_wide_res_read_norm logit or norm_weight shape mismatch");
    }
    if (rows == 0) {
        return mx::zeros({0, d}, mx::bfloat16);
    }
    if (mx::default_device() != mx::Device::gpu || d < 16 || (d % 4) != 0 || d > 8192) {
        return wide_res_read_norm_ref(streams, read_logit, norm_weight, eps);
    }

    const int max_iters = (d + 1023) / 1024;
    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_wide_res_read_norm",
        {"streams", "read_logit", "norm_w", "eps_buf"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint rows = uint(streams_shape[0]);
        const uint D = uint(streams_shape[2]);
        if (row >= rows) return;

        const float a0 = nc_wr_sigmoid(float(read_logit[0]));
        const float a1 = nc_wr_sigmoid(float(read_logit[1]));
        const float a2 = nc_wr_sigmoid(float(read_logit[2]));

        const size_t s_base = size_t(row) * 3u * size_t(D);
        const device bfloat16_t* s0 = streams + s_base;
        const device bfloat16_t* s1 = s0 + D;
        const device bfloat16_t* s2 = s1 + D;

        float4 vals[MAX_ITERS];
        float acc = 0.0f;
        #pragma unroll
        for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
            const uint col = tid * 4u + it * 1024u;
            if (col < D) {
                const float4 v0 = float4(*(const device packed_bfloat4*)(s0 + col));
                const float4 v1 = float4(*(const device packed_bfloat4*)(s1 + col));
                const float4 v2 = float4(*(const device packed_bfloat4*)(s2 + col));
                const float4 h = (a0 * v0 + a1 * v1) + a2 * v2;
                vals[it] = h;
                const float4 sq = h * h;
                acc = (((acc + sq.x) + sq.y) + sq.z) + sq.w;
            }
        }

        threadgroup float scratch[9];
        const float total_sq = nc_wr_sum_tg_256(acc, tid, lane, sg, scratch);
        const float inv = metal::precise::rsqrt(total_sq * (1.0f / float(D)) + eps_buf[0]);

        const size_t out_base = size_t(row) * size_t(D);
        #pragma unroll
        for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
            const uint col = tid * 4u + it * 1024u;
            if (col < D) {
                const float4 wv = float4(*(const device packed_bfloat4*)(norm_w + col));
                const float4 o = (vals[it] * inv) * wv;
                *(device packed_bfloat4*)(out + out_base + col) =
                    packed_bfloat4(bfloat16_t(o.x), bfloat16_t(o.y), bfloat16_t(o.z), bfloat16_t(o.w));
            }
        }
        )metal",
        kWideResHeader);

    Array s_c = mx::contiguous(streams.dtype() == mx::bfloat16 ? streams : mx::astype(streams, mx::bfloat16));
    Array r_c = mx::contiguous(read_logit.dtype() == mx::float32 ? read_logit : mx::astype(read_logit, mx::float32));
    Array w_c = mx::contiguous(norm_weight.dtype() == mx::bfloat16 ? norm_weight : mx::astype(norm_weight, mx::bfloat16));
    Array eps_buf(&eps, {1}, mx::float32);
    return kernel({s_c, r_c, w_c, eps_buf}, {{rows, d}}, {mx::bfloat16},
                  {rows * 256, 1, 1}, {256, 1, 1}, {{"MAX_ITERS", max_iters}}, std::nullopt, false, {})[0];
}

// Standalone stream discount and write Metal kernel.
inline Array vf_nemochonk_wide_res_write(
    const Array& streams,
    const Array& delta_y,
    const Array& retention_logit,
    const Array& write_logit,
    float max_forget = kDefaultMaxForget) {
    validate_wide_res_streams(streams, "vf_nemochonk_wide_res_write");
    const int rows = streams.shape(0);
    const int d = streams.shape(2);
    if (delta_y.ndim() != 2 || delta_y.shape(0) != rows || delta_y.shape(1) != d ||
        retention_logit.size() != kNumStreams || write_logit.size() != kNumStreams) {
        throw std::invalid_argument("vf_nemochonk_wide_res_write shape mismatch");
    }
    if (rows == 0) {
        return mx::zeros({0, kNumStreams, d}, mx::bfloat16);
    }
    if (mx::default_device() != mx::Device::gpu || d < 16 || (d % 4) != 0) {
        return wide_res_write_ref(streams, delta_y, retention_logit, write_logit, max_forget);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_wide_res_write",
        {"streams", "delta_y", "ret_logit", "wr_logit", "params"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint rows = uint(streams_shape[0]);
        const uint D = uint(streams_shape[2]);
        if (row >= rows) return;

        const float mf = params[0];
        const float g0 = 1.0f - mf * nc_wr_sigmoid(-float(ret_logit[0]));
        const float g1 = 1.0f - mf * nc_wr_sigmoid(-float(ret_logit[1]));
        const float g2 = 1.0f - mf * nc_wr_sigmoid(-float(ret_logit[2]));
        const float w0 = 2.0f * nc_wr_sigmoid(float(wr_logit[0]));
        const float w1 = 2.0f * nc_wr_sigmoid(float(wr_logit[1]));
        const float w2 = 2.0f * nc_wr_sigmoid(float(wr_logit[2]));

        const size_t s_base = size_t(row) * 3u * size_t(D);
        const size_t y_base = size_t(row) * size_t(D);
        const device bfloat16_t* s0 = streams + s_base;
        const device bfloat16_t* s1 = s0 + D;
        const device bfloat16_t* s2 = s1 + D;
        device bfloat16_t* o0 = out + s_base;
        device bfloat16_t* o1 = o0 + D;
        device bfloat16_t* o2 = o1 + D;

        for (uint col = tid * 4u; col < D; col += 1024u) {
            const float4 yv = float4(*(const device packed_bfloat4*)(delta_y + y_base + col));
            const float4 v0 = g0 * float4(*(const device packed_bfloat4*)(s0 + col)) + w0 * yv;
            const float4 v1 = g1 * float4(*(const device packed_bfloat4*)(s1 + col)) + w1 * yv;
            const float4 v2 = g2 * float4(*(const device packed_bfloat4*)(s2 + col)) + w2 * yv;
            *(device packed_bfloat4*)(o0 + col) =
                packed_bfloat4(bfloat16_t(v0.x), bfloat16_t(v0.y), bfloat16_t(v0.z), bfloat16_t(v0.w));
            *(device packed_bfloat4*)(o1 + col) =
                packed_bfloat4(bfloat16_t(v1.x), bfloat16_t(v1.y), bfloat16_t(v1.z), bfloat16_t(v1.w));
            *(device packed_bfloat4*)(o2 + col) =
                packed_bfloat4(bfloat16_t(v2.x), bfloat16_t(v2.y), bfloat16_t(v2.z), bfloat16_t(v2.w));
        }
        )metal",
        kWideResHeader);

    Array s_c = mx::contiguous(streams.dtype() == mx::bfloat16 ? streams : mx::astype(streams, mx::bfloat16));
    Array y_c = mx::contiguous(delta_y.dtype() == mx::bfloat16 ? delta_y : mx::astype(delta_y, mx::bfloat16));
    Array ret_c = mx::contiguous(retention_logit.dtype() == mx::float32 ? retention_logit : mx::astype(retention_logit, mx::float32));
    Array wr_c = mx::contiguous(write_logit.dtype() == mx::float32 ? write_logit : mx::astype(write_logit, mx::float32));
    Array params(&max_forget, {1}, mx::float32);
    return kernel({s_c, y_c, ret_c, wr_c, params}, {{rows, kNumStreams, d}}, {mx::bfloat16},
                  {rows * 256, 1, 1}, {256, 1, 1}, {}, std::nullopt, false, {})[0];
}

// Fused dual read plus two RMSNorms reading streams once from DRAM.
inline std::pair<Array, Array> vf_nemochonk_wide_res_dual_read_norm(
    const Array& streams,
    const Array& read_logit_a,
    const Array& norm_weight_a,
    const Array& read_logit_b,
    const Array& norm_weight_b,
    float eps = kDefaultNormEps) {
    validate_wide_res_streams(streams, "vf_nemochonk_wide_res_dual_read_norm");
    const int rows = streams.shape(0);
    const int d = streams.shape(2);
    if (read_logit_a.size() != kNumStreams || read_logit_b.size() != kNumStreams ||
        norm_weight_a.size() != static_cast<size_t>(d) ||
        norm_weight_b.size() != static_cast<size_t>(d)) {
        throw std::invalid_argument("vf_nemochonk_wide_res_dual_read_norm shape mismatch");
    }
    if (rows == 0) {
        return {mx::zeros({0, d}, mx::bfloat16), mx::zeros({0, d}, mx::bfloat16)};
    }
    if (mx::default_device() != mx::Device::gpu || d < 16 || (d % 4) != 0 || d > 8192) {
        return {
            vf_nemochonk_wide_res_read_norm(streams, read_logit_a, norm_weight_a, eps),
            vf_nemochonk_wide_res_read_norm(streams, read_logit_b, norm_weight_b, eps),
        };
    }

    const int max_iters = (d + 1023) / 1024;
    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_wide_res_dual_read_norm",
        {"streams", "read_a", "norm_a", "read_b", "norm_b", "eps_buf"},
        {"out_a", "out_b"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint rows = uint(streams_shape[0]);
        const uint D = uint(streams_shape[2]);
        if (row >= rows) return;

        const float a0 = nc_wr_sigmoid(float(read_a[0]));
        const float a1 = nc_wr_sigmoid(float(read_a[1]));
        const float a2 = nc_wr_sigmoid(float(read_a[2]));
        const float b0 = nc_wr_sigmoid(float(read_b[0]));
        const float b1 = nc_wr_sigmoid(float(read_b[1]));
        const float b2 = nc_wr_sigmoid(float(read_b[2]));

        const size_t s_base = size_t(row) * 3u * size_t(D);
        const device bfloat16_t* s0 = streams + s_base;
        const device bfloat16_t* s1 = s0 + D;
        const device bfloat16_t* s2 = s1 + D;

        float4 vals_a[MAX_ITERS];
        float4 vals_b[MAX_ITERS];
        float acc_a = 0.0f;
        float acc_b = 0.0f;
        #pragma unroll
        for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
            const uint col = tid * 4u + it * 1024u;
            if (col < D) {
                const float4 v0 = float4(*(const device packed_bfloat4*)(s0 + col));
                const float4 v1 = float4(*(const device packed_bfloat4*)(s1 + col));
                const float4 v2 = float4(*(const device packed_bfloat4*)(s2 + col));
                const float4 ha = (a0 * v0 + a1 * v1) + a2 * v2;
                const float4 hb = (b0 * v0 + b1 * v1) + b2 * v2;
                vals_a[it] = ha;
                vals_b[it] = hb;
                const float4 sqa = ha * ha;
                const float4 sqb = hb * hb;
                acc_a = (((acc_a + sqa.x) + sqa.y) + sqa.z) + sqa.w;
                acc_b = (((acc_b + sqb.x) + sqb.y) + sqb.z) + sqb.w;
            }
        }

        acc_a = simd_sum(acc_a);
        acc_b = simd_sum(acc_b);
        threadgroup float scratch_a[9];
        threadgroup float scratch_b[9];
        if (lane == 0u) {
            scratch_a[sg] = acc_a;
            scratch_b[sg] = acc_b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float sa = (lane < 8u) ? scratch_a[lane] : 0.0f;
            float sb = (lane < 8u) ? scratch_b[lane] : 0.0f;
            sa = simd_sum(sa);
            sb = simd_sum(sb);
            if (lane == 0u) {
                const float inv_d = 1.0f / float(D);
                const float eps = eps_buf[0];
                scratch_a[8] = metal::precise::rsqrt(sa * inv_d + eps);
                scratch_b[8] = metal::precise::rsqrt(sb * inv_d + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_a = scratch_a[8];
        const float inv_b = scratch_b[8];
        const size_t out_base = size_t(row) * size_t(D);
        #pragma unroll
        for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
            const uint col = tid * 4u + it * 1024u;
            if (col < D) {
                const float4 wa = float4(*(const device packed_bfloat4*)(norm_a + col));
                const float4 wb = float4(*(const device packed_bfloat4*)(norm_b + col));
                const float4 oa = (vals_a[it] * inv_a) * wa;
                const float4 ob = (vals_b[it] * inv_b) * wb;
                *(device packed_bfloat4*)(out_a + out_base + col) =
                    packed_bfloat4(bfloat16_t(oa.x), bfloat16_t(oa.y), bfloat16_t(oa.z), bfloat16_t(oa.w));
                *(device packed_bfloat4*)(out_b + out_base + col) =
                    packed_bfloat4(bfloat16_t(ob.x), bfloat16_t(ob.y), bfloat16_t(ob.z), bfloat16_t(ob.w));
            }
        }
        )metal",
        kWideResHeader);

    Array s_c = mx::contiguous(streams.dtype() == mx::bfloat16 ? streams : mx::astype(streams, mx::bfloat16));
    Array ra_c = mx::contiguous(read_logit_a.dtype() == mx::float32 ? read_logit_a : mx::astype(read_logit_a, mx::float32));
    Array wa_c = mx::contiguous(norm_weight_a.dtype() == mx::bfloat16 ? norm_weight_a : mx::astype(norm_weight_a, mx::bfloat16));
    Array rb_c = mx::contiguous(read_logit_b.dtype() == mx::float32 ? read_logit_b : mx::astype(read_logit_b, mx::float32));
    Array wb_c = mx::contiguous(norm_weight_b.dtype() == mx::bfloat16 ? norm_weight_b : mx::astype(norm_weight_b, mx::bfloat16));
    Array eps_buf(&eps, {1}, mx::float32);
    auto outs = kernel({s_c, ra_c, wa_c, rb_c, wb_c, eps_buf},
                       {{rows, d}, {rows, d}}, {mx::bfloat16, mx::bfloat16},
                       {rows * 256, 1, 1}, {256, 1, 1}, {{"MAX_ITERS", max_iters}}, std::nullopt, false, {});
    return {outs[0], outs[1]};
}

// Fused stream write followed by next-stage read and RMSNorm in one pass.
inline std::pair<Array, Array> vf_nemochonk_wide_res_write_then_read_norm(
    const Array& streams,
    const Array& delta_y,
    const Array& retention_logit,
    const Array& write_logit,
    const Array& next_read_logit,
    const Array& next_norm_weight,
    float max_forget = kDefaultMaxForget,
    float eps = kDefaultNormEps) {
    validate_wide_res_streams(streams, "vf_nemochonk_wide_res_write_then_read_norm");
    const int rows = streams.shape(0);
    const int d = streams.shape(2);
    if (delta_y.ndim() != 2 || delta_y.shape(0) != rows || delta_y.shape(1) != d ||
        retention_logit.size() != kNumStreams || write_logit.size() != kNumStreams ||
        next_read_logit.size() != kNumStreams || next_norm_weight.size() != static_cast<size_t>(d)) {
        throw std::invalid_argument("vf_nemochonk_wide_res_write_then_read_norm shape mismatch");
    }
    if (rows == 0) {
        return {mx::zeros({0, kNumStreams, d}, mx::bfloat16), mx::zeros({0, d}, mx::bfloat16)};
    }
    if (mx::default_device() != mx::Device::gpu || d < 16 || (d % 4) != 0 || d > 8192) {
        Array s_next = vf_nemochonk_wide_res_write(streams, delta_y, retention_logit, write_logit, max_forget);
        Array x_next = vf_nemochonk_wide_res_read_norm(s_next, next_read_logit, next_norm_weight, eps);
        return {s_next, x_next};
    }

    const int max_iters = (d + 1023) / 1024;
    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_wide_res_write_then_read_norm",
        {"streams", "delta_y", "ret_logit", "wr_logit", "read_logit", "norm_w", "params"},
        {"streams_out", "norm_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint rows = uint(streams_shape[0]);
        const uint D = uint(streams_shape[2]);
        if (row >= rows) return;

        const float mf = params[0];
        const float eps = params[1];
        const float g0 = 1.0f - mf * nc_wr_sigmoid(-float(ret_logit[0]));
        const float g1 = 1.0f - mf * nc_wr_sigmoid(-float(ret_logit[1]));
        const float g2 = 1.0f - mf * nc_wr_sigmoid(-float(ret_logit[2]));
        const float w0 = 2.0f * nc_wr_sigmoid(float(wr_logit[0]));
        const float w1 = 2.0f * nc_wr_sigmoid(float(wr_logit[1]));
        const float w2 = 2.0f * nc_wr_sigmoid(float(wr_logit[2]));
        const float a0 = nc_wr_sigmoid(float(read_logit[0]));
        const float a1 = nc_wr_sigmoid(float(read_logit[1]));
        const float a2 = nc_wr_sigmoid(float(read_logit[2]));

        const size_t s_base = size_t(row) * 3u * size_t(D);
        const size_t y_base = size_t(row) * size_t(D);
        const device bfloat16_t* s0 = streams + s_base;
        const device bfloat16_t* s1 = s0 + D;
        const device bfloat16_t* s2 = s1 + D;
        device bfloat16_t* o0 = streams_out + s_base;
        device bfloat16_t* o1 = o0 + D;
        device bfloat16_t* o2 = o1 + D;

        float4 vals[MAX_ITERS];
        float acc = 0.0f;
        #pragma unroll
        for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
            const uint col = tid * 4u + it * 1024u;
            if (col < D) {
                const float4 yv = float4(*(const device packed_bfloat4*)(delta_y + y_base + col));
                const float4 u0 = g0 * float4(*(const device packed_bfloat4*)(s0 + col)) + w0 * yv;
                const float4 u1 = g1 * float4(*(const device packed_bfloat4*)(s1 + col)) + w1 * yv;
                const float4 u2 = g2 * float4(*(const device packed_bfloat4*)(s2 + col)) + w2 * yv;
                const packed_bfloat4 p0(bfloat16_t(u0.x), bfloat16_t(u0.y), bfloat16_t(u0.z), bfloat16_t(u0.w));
                const packed_bfloat4 p1(bfloat16_t(u1.x), bfloat16_t(u1.y), bfloat16_t(u1.z), bfloat16_t(u1.w));
                const packed_bfloat4 p2(bfloat16_t(u2.x), bfloat16_t(u2.y), bfloat16_t(u2.z), bfloat16_t(u2.w));
                *(device packed_bfloat4*)(o0 + col) = p0;
                *(device packed_bfloat4*)(o1 + col) = p1;
                *(device packed_bfloat4*)(o2 + col) = p2;

                const float4 h = (a0 * float4(p0) + a1 * float4(p1)) + a2 * float4(p2);
                vals[it] = h;
                const float4 sq = h * h;
                acc = (((acc + sq.x) + sq.y) + sq.z) + sq.w;
            }
        }

        threadgroup float scratch[9];
        const float total_sq = nc_wr_sum_tg_256(acc, tid, lane, sg, scratch);
        const float inv = metal::precise::rsqrt(total_sq * (1.0f / float(D)) + eps);

        #pragma unroll
        for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
            const uint col = tid * 4u + it * 1024u;
            if (col < D) {
                const float4 wv = float4(*(const device packed_bfloat4*)(norm_w + col));
                const float4 o = (vals[it] * inv) * wv;
                *(device packed_bfloat4*)(norm_out + y_base + col) =
                    packed_bfloat4(bfloat16_t(o.x), bfloat16_t(o.y), bfloat16_t(o.z), bfloat16_t(o.w));
            }
        }
        )metal",
        kWideResHeader);

    Array s_c = mx::contiguous(streams.dtype() == mx::bfloat16 ? streams : mx::astype(streams, mx::bfloat16));
    Array y_c = mx::contiguous(delta_y.dtype() == mx::bfloat16 ? delta_y : mx::astype(delta_y, mx::bfloat16));
    Array ret_c = mx::contiguous(retention_logit.dtype() == mx::float32 ? retention_logit : mx::astype(retention_logit, mx::float32));
    Array wr_c = mx::contiguous(write_logit.dtype() == mx::float32 ? write_logit : mx::astype(write_logit, mx::float32));
    Array rd_c = mx::contiguous(next_read_logit.dtype() == mx::float32 ? next_read_logit : mx::astype(next_read_logit, mx::float32));
    Array nw_c = mx::contiguous(next_norm_weight.dtype() == mx::bfloat16 ? next_norm_weight : mx::astype(next_norm_weight, mx::bfloat16));
    const std::array<float, 2> pvals{max_forget, eps};
    Array params(pvals.data(), {2}, mx::float32);
    auto outs = kernel({s_c, y_c, ret_c, wr_c, rd_c, nw_c, params},
                       {{rows, kNumStreams, d}, {rows, d}}, {mx::bfloat16, mx::bfloat16},
                       {rows * 256, 1, 1}, {256, 1, 1}, {{"MAX_ITERS", max_iters}}, std::nullopt, false, {});
    return {outs[0], outs[1]};
}

// Fused BF16 add of two residual deltas into stream discount and write.
inline Array vf_nemochonk_wide_res_add_write(
    const Array& streams,
    const Array& y_a,
    const Array& y_b,
    const Array& retention_logit,
    const Array& write_logit,
    float max_forget = kDefaultMaxForget) {
    validate_wide_res_streams(streams, "vf_nemochonk_wide_res_add_write");
    const int rows = streams.shape(0);
    const int d = streams.shape(2);
    if (y_a.ndim() != 2 || y_a.shape(0) != rows || y_a.shape(1) != d ||
        y_b.ndim() != 2 || y_b.shape(0) != rows || y_b.shape(1) != d ||
        retention_logit.size() != kNumStreams || write_logit.size() != kNumStreams) {
        throw std::invalid_argument("vf_nemochonk_wide_res_add_write shape mismatch");
    }
    if (rows == 0) {
        return mx::zeros({0, kNumStreams, d}, mx::bfloat16);
    }
    if (mx::default_device() != mx::Device::gpu || d < 16 || (d % 4) != 0) {
        Array ya_c = mx::contiguous(y_a.dtype() == mx::bfloat16 ? y_a : mx::astype(y_a, mx::bfloat16));
        Array yb_c = mx::contiguous(y_b.dtype() == mx::bfloat16 ? y_b : mx::astype(y_b, mx::bfloat16));
        return vf_nemochonk_wide_res_write(streams, mx::add(ya_c, yb_c), retention_logit, write_logit, max_forget);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_wide_res_add_write",
        {"streams", "y_a", "y_b", "ret_logit", "wr_logit", "params"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint rows = uint(streams_shape[0]);
        const uint D = uint(streams_shape[2]);
        if (row >= rows) return;

        const float mf = params[0];
        const float g0 = 1.0f - mf * nc_wr_sigmoid(-float(ret_logit[0]));
        const float g1 = 1.0f - mf * nc_wr_sigmoid(-float(ret_logit[1]));
        const float g2 = 1.0f - mf * nc_wr_sigmoid(-float(ret_logit[2]));
        const float w0 = 2.0f * nc_wr_sigmoid(float(wr_logit[0]));
        const float w1 = 2.0f * nc_wr_sigmoid(float(wr_logit[1]));
        const float w2 = 2.0f * nc_wr_sigmoid(float(wr_logit[2]));

        const size_t s_base = size_t(row) * 3u * size_t(D);
        const size_t y_base = size_t(row) * size_t(D);
        const device bfloat16_t* s0 = streams + s_base;
        const device bfloat16_t* s1 = s0 + D;
        const device bfloat16_t* s2 = s1 + D;
        device bfloat16_t* o0 = out + s_base;
        device bfloat16_t* o1 = o0 + D;
        device bfloat16_t* o2 = o1 + D;

        for (uint col = tid * 4u; col < D; col += 1024u) {
            const float4 ya = float4(*(const device packed_bfloat4*)(y_a + y_base + col));
            const float4 yb = float4(*(const device packed_bfloat4*)(y_b + y_base + col));
            const packed_bfloat4 py(
                bfloat16_t(ya.x + yb.x), bfloat16_t(ya.y + yb.y),
                bfloat16_t(ya.z + yb.z), bfloat16_t(ya.w + yb.w));
            const float4 yv = float4(py);
            const float4 v0 = g0 * float4(*(const device packed_bfloat4*)(s0 + col)) + w0 * yv;
            const float4 v1 = g1 * float4(*(const device packed_bfloat4*)(s1 + col)) + w1 * yv;
            const float4 v2 = g2 * float4(*(const device packed_bfloat4*)(s2 + col)) + w2 * yv;
            *(device packed_bfloat4*)(o0 + col) =
                packed_bfloat4(bfloat16_t(v0.x), bfloat16_t(v0.y), bfloat16_t(v0.z), bfloat16_t(v0.w));
            *(device packed_bfloat4*)(o1 + col) =
                packed_bfloat4(bfloat16_t(v1.x), bfloat16_t(v1.y), bfloat16_t(v1.z), bfloat16_t(v1.w));
            *(device packed_bfloat4*)(o2 + col) =
                packed_bfloat4(bfloat16_t(v2.x), bfloat16_t(v2.y), bfloat16_t(v2.z), bfloat16_t(v2.w));
        }
        )metal",
        kWideResHeader);

    Array s_c = mx::contiguous(streams.dtype() == mx::bfloat16 ? streams : mx::astype(streams, mx::bfloat16));
    Array ya_c = mx::contiguous(y_a.dtype() == mx::bfloat16 ? y_a : mx::astype(y_a, mx::bfloat16));
    Array yb_c = mx::contiguous(y_b.dtype() == mx::bfloat16 ? y_b : mx::astype(y_b, mx::bfloat16));
    Array ret_c = mx::contiguous(retention_logit.dtype() == mx::float32 ? retention_logit : mx::astype(retention_logit, mx::float32));
    Array wr_c = mx::contiguous(write_logit.dtype() == mx::float32 ? write_logit : mx::astype(write_logit, mx::float32));
    Array params(&max_forget, {1}, mx::float32);
    return kernel({s_c, ya_c, yb_c, ret_c, wr_c, params}, {{rows, kNumStreams, d}}, {mx::bfloat16},
                  {rows * 256, 1, 1}, {256, 1, 1}, {}, std::nullopt, false, {})[0];
}

// Fused stream write followed by dual next-block read and RMSNorms in one pass.
inline std::array<Array, 3> vf_nemochonk_wide_res_write_then_dual_read_norm(
    const Array& streams,
    const Array& delta_y,
    const Array& retention_logit,
    const Array& write_logit,
    const Array& read_logit_a,
    const Array& norm_weight_a,
    const Array& read_logit_b,
    const Array& norm_weight_b,
    float max_forget = kDefaultMaxForget,
    float eps = kDefaultNormEps) {
    validate_wide_res_streams(streams, "vf_nemochonk_wide_res_write_then_dual_read_norm");
    const int rows = streams.shape(0);
    const int d = streams.shape(2);
    if (delta_y.ndim() != 2 || delta_y.shape(0) != rows || delta_y.shape(1) != d ||
        retention_logit.size() != kNumStreams || write_logit.size() != kNumStreams ||
        read_logit_a.size() != kNumStreams || read_logit_b.size() != kNumStreams ||
        norm_weight_a.size() != static_cast<size_t>(d) ||
        norm_weight_b.size() != static_cast<size_t>(d)) {
        throw std::invalid_argument("vf_nemochonk_wide_res_write_then_dual_read_norm shape mismatch");
    }
    if (rows == 0) {
        return {mx::zeros({0, kNumStreams, d}, mx::bfloat16),
                mx::zeros({0, d}, mx::bfloat16),
                mx::zeros({0, d}, mx::bfloat16)};
    }
    if (mx::default_device() != mx::Device::gpu || d < 16 || (d % 4) != 0 || d > 8192) {
        Array s_next = vf_nemochonk_wide_res_write(streams, delta_y, retention_logit, write_logit, max_forget);
        auto [xa, xb] = vf_nemochonk_wide_res_dual_read_norm(
            s_next, read_logit_a, norm_weight_a, read_logit_b, norm_weight_b, eps);
        return {std::move(s_next), std::move(xa), std::move(xb)};
    }

    const int max_iters = (d + 1023) / 1024;
    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_wide_res_write_then_dual_read_norm",
        {"streams", "delta_y", "ret_logit", "wr_logit",
         "read_a", "norm_a", "read_b", "norm_b", "params"},
        {"streams_out", "out_a", "out_b"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint rows = uint(streams_shape[0]);
        const uint D = uint(streams_shape[2]);
        if (row >= rows) return;

        const float mf = params[0];
        const float eps = params[1];
        const float g0 = 1.0f - mf * nc_wr_sigmoid(-float(ret_logit[0]));
        const float g1 = 1.0f - mf * nc_wr_sigmoid(-float(ret_logit[1]));
        const float g2 = 1.0f - mf * nc_wr_sigmoid(-float(ret_logit[2]));
        const float w0 = 2.0f * nc_wr_sigmoid(float(wr_logit[0]));
        const float w1 = 2.0f * nc_wr_sigmoid(float(wr_logit[1]));
        const float w2 = 2.0f * nc_wr_sigmoid(float(wr_logit[2]));
        const float a0 = nc_wr_sigmoid(float(read_a[0]));
        const float a1 = nc_wr_sigmoid(float(read_a[1]));
        const float a2 = nc_wr_sigmoid(float(read_a[2]));
        const float b0 = nc_wr_sigmoid(float(read_b[0]));
        const float b1 = nc_wr_sigmoid(float(read_b[1]));
        const float b2 = nc_wr_sigmoid(float(read_b[2]));

        const size_t s_base = size_t(row) * 3u * size_t(D);
        const size_t y_base = size_t(row) * size_t(D);
        const device bfloat16_t* s0 = streams + s_base;
        const device bfloat16_t* s1 = s0 + D;
        const device bfloat16_t* s2 = s1 + D;
        device bfloat16_t* o0 = streams_out + s_base;
        device bfloat16_t* o1 = o0 + D;
        device bfloat16_t* o2 = o1 + D;

        float4 vals_a[MAX_ITERS];
        float4 vals_b[MAX_ITERS];
        float acc_a = 0.0f;
        float acc_b = 0.0f;
        #pragma unroll
        for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
            const uint col = tid * 4u + it * 1024u;
            if (col < D) {
                const float4 yv = float4(*(const device packed_bfloat4*)(delta_y + y_base + col));
                const float4 u0 = g0 * float4(*(const device packed_bfloat4*)(s0 + col)) + w0 * yv;
                const float4 u1 = g1 * float4(*(const device packed_bfloat4*)(s1 + col)) + w1 * yv;
                const float4 u2 = g2 * float4(*(const device packed_bfloat4*)(s2 + col)) + w2 * yv;
                const packed_bfloat4 p0(bfloat16_t(u0.x), bfloat16_t(u0.y), bfloat16_t(u0.z), bfloat16_t(u0.w));
                const packed_bfloat4 p1(bfloat16_t(u1.x), bfloat16_t(u1.y), bfloat16_t(u1.z), bfloat16_t(u1.w));
                const packed_bfloat4 p2(bfloat16_t(u2.x), bfloat16_t(u2.y), bfloat16_t(u2.z), bfloat16_t(u2.w));
                *(device packed_bfloat4*)(o0 + col) = p0;
                *(device packed_bfloat4*)(o1 + col) = p1;
                *(device packed_bfloat4*)(o2 + col) = p2;

                const float4 f0 = float4(p0);
                const float4 f1 = float4(p1);
                const float4 f2 = float4(p2);
                const float4 ha = (a0 * f0 + a1 * f1) + a2 * f2;
                const float4 hb = (b0 * f0 + b1 * f1) + b2 * f2;
                vals_a[it] = ha;
                vals_b[it] = hb;
                const float4 sqa = ha * ha;
                const float4 sqb = hb * hb;
                acc_a = (((acc_a + sqa.x) + sqa.y) + sqa.z) + sqa.w;
                acc_b = (((acc_b + sqb.x) + sqb.y) + sqb.z) + sqb.w;
            }
        }

        acc_a = simd_sum(acc_a);
        acc_b = simd_sum(acc_b);
        threadgroup float scratch_a[9];
        threadgroup float scratch_b[9];
        if (lane == 0u) {
            scratch_a[sg] = acc_a;
            scratch_b[sg] = acc_b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float sa = (lane < 8u) ? scratch_a[lane] : 0.0f;
            float sb = (lane < 8u) ? scratch_b[lane] : 0.0f;
            sa = simd_sum(sa);
            sb = simd_sum(sb);
            if (lane == 0u) {
                const float inv_d = 1.0f / float(D);
                scratch_a[8] = metal::precise::rsqrt(sa * inv_d + eps);
                scratch_b[8] = metal::precise::rsqrt(sb * inv_d + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_a = scratch_a[8];
        const float inv_b = scratch_b[8];
        #pragma unroll
        for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
            const uint col = tid * 4u + it * 1024u;
            if (col < D) {
                const float4 wa = float4(*(const device packed_bfloat4*)(norm_a + col));
                const float4 wb = float4(*(const device packed_bfloat4*)(norm_b + col));
                const float4 oa = (vals_a[it] * inv_a) * wa;
                const float4 ob = (vals_b[it] * inv_b) * wb;
                *(device packed_bfloat4*)(out_a + y_base + col) =
                    packed_bfloat4(bfloat16_t(oa.x), bfloat16_t(oa.y), bfloat16_t(oa.z), bfloat16_t(oa.w));
                *(device packed_bfloat4*)(out_b + y_base + col) =
                    packed_bfloat4(bfloat16_t(ob.x), bfloat16_t(ob.y), bfloat16_t(ob.z), bfloat16_t(ob.w));
            }
        }
        )metal",
        kWideResHeader);

    Array s_c = mx::contiguous(streams.dtype() == mx::bfloat16 ? streams : mx::astype(streams, mx::bfloat16));
    Array y_c = mx::contiguous(delta_y.dtype() == mx::bfloat16 ? delta_y : mx::astype(delta_y, mx::bfloat16));
    Array ret_c = mx::contiguous(retention_logit.dtype() == mx::float32 ? retention_logit : mx::astype(retention_logit, mx::float32));
    Array wr_c = mx::contiguous(write_logit.dtype() == mx::float32 ? write_logit : mx::astype(write_logit, mx::float32));
    Array ra_c = mx::contiguous(read_logit_a.dtype() == mx::float32 ? read_logit_a : mx::astype(read_logit_a, mx::float32));
    Array wa_c = mx::contiguous(norm_weight_a.dtype() == mx::bfloat16 ? norm_weight_a : mx::astype(norm_weight_a, mx::bfloat16));
    Array rb_c = mx::contiguous(read_logit_b.dtype() == mx::float32 ? read_logit_b : mx::astype(read_logit_b, mx::float32));
    Array wb_c = mx::contiguous(norm_weight_b.dtype() == mx::bfloat16 ? norm_weight_b : mx::astype(norm_weight_b, mx::bfloat16));
    const std::array<float, 2> pvals{max_forget, eps};
    Array params(pvals.data(), {2}, mx::float32);
    auto outs = kernel({s_c, y_c, ret_c, wr_c, ra_c, wa_c, rb_c, wb_c, params},
                       {{rows, kNumStreams, d}, {rows, d}, {rows, d}},
                       {mx::bfloat16, mx::bfloat16, mx::bfloat16},
                       {rows * 256, 1, 1}, {256, 1, 1}, {{"MAX_ITERS", max_iters}}, std::nullopt, false, {});
    return {outs[0], outs[1], outs[2]};
}

// Fused BF16 add plus stream write followed by next-stage read and RMSNorm in one pass.
inline std::pair<Array, Array> vf_nemochonk_wide_res_add_write_then_read_norm(
    const Array& streams,
    const Array& y_a,
    const Array& y_b,
    const Array& retention_logit,
    const Array& write_logit,
    const Array& next_read_logit,
    const Array& next_norm_weight,
    float max_forget = kDefaultMaxForget,
    float eps = kDefaultNormEps) {
    validate_wide_res_streams(streams, "vf_nemochonk_wide_res_add_write_then_read_norm");
    const int rows = streams.shape(0);
    const int d = streams.shape(2);
    if (y_a.ndim() != 2 || y_a.shape(0) != rows || y_a.shape(1) != d ||
        y_b.ndim() != 2 || y_b.shape(0) != rows || y_b.shape(1) != d ||
        retention_logit.size() != kNumStreams || write_logit.size() != kNumStreams ||
        next_read_logit.size() != kNumStreams || next_norm_weight.size() != static_cast<size_t>(d)) {
        throw std::invalid_argument("vf_nemochonk_wide_res_add_write_then_read_norm shape mismatch");
    }
    if (rows == 0) {
        return {mx::zeros({0, kNumStreams, d}, mx::bfloat16), mx::zeros({0, d}, mx::bfloat16)};
    }
    if (mx::default_device() != mx::Device::gpu || d < 16 || (d % 4) != 0 || d > 8192) {
        Array s_next = vf_nemochonk_wide_res_add_write(streams, y_a, y_b, retention_logit, write_logit, max_forget);
        Array x_next = vf_nemochonk_wide_res_read_norm(s_next, next_read_logit, next_norm_weight, eps);
        return {std::move(s_next), std::move(x_next)};
    }

    const int max_iters = (d + 1023) / 1024;
    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_wide_res_add_write_then_read_norm",
        {"streams", "y_a", "y_b", "ret_logit", "wr_logit", "read_logit", "norm_w", "params"},
        {"streams_out", "norm_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint rows = uint(streams_shape[0]);
        const uint D = uint(streams_shape[2]);
        if (row >= rows) return;

        const float mf = params[0];
        const float eps = params[1];
        const float g0 = 1.0f - mf * nc_wr_sigmoid(-float(ret_logit[0]));
        const float g1 = 1.0f - mf * nc_wr_sigmoid(-float(ret_logit[1]));
        const float g2 = 1.0f - mf * nc_wr_sigmoid(-float(ret_logit[2]));
        const float w0 = 2.0f * nc_wr_sigmoid(float(wr_logit[0]));
        const float w1 = 2.0f * nc_wr_sigmoid(float(wr_logit[1]));
        const float w2 = 2.0f * nc_wr_sigmoid(float(wr_logit[2]));
        const float a0 = nc_wr_sigmoid(float(read_logit[0]));
        const float a1 = nc_wr_sigmoid(float(read_logit[1]));
        const float a2 = nc_wr_sigmoid(float(read_logit[2]));

        const size_t s_base = size_t(row) * 3u * size_t(D);
        const size_t y_base = size_t(row) * size_t(D);
        const device bfloat16_t* s0 = streams + s_base;
        const device bfloat16_t* s1 = s0 + D;
        const device bfloat16_t* s2 = s1 + D;
        device bfloat16_t* o0 = streams_out + s_base;
        device bfloat16_t* o1 = o0 + D;
        device bfloat16_t* o2 = o1 + D;

        float4 vals[MAX_ITERS];
        float acc = 0.0f;
        #pragma unroll
        for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
            const uint col = tid * 4u + it * 1024u;
            if (col < D) {
                const float4 ya = float4(*(const device packed_bfloat4*)(y_a + y_base + col));
                const float4 yb = float4(*(const device packed_bfloat4*)(y_b + y_base + col));
                const packed_bfloat4 py(
                    bfloat16_t(ya.x + yb.x), bfloat16_t(ya.y + yb.y),
                    bfloat16_t(ya.z + yb.z), bfloat16_t(ya.w + yb.w));
                const float4 yv = float4(py);
                const float4 u0 = g0 * float4(*(const device packed_bfloat4*)(s0 + col)) + w0 * yv;
                const float4 u1 = g1 * float4(*(const device packed_bfloat4*)(s1 + col)) + w1 * yv;
                const float4 u2 = g2 * float4(*(const device packed_bfloat4*)(s2 + col)) + w2 * yv;
                const packed_bfloat4 p0(bfloat16_t(u0.x), bfloat16_t(u0.y), bfloat16_t(u0.z), bfloat16_t(u0.w));
                const packed_bfloat4 p1(bfloat16_t(u1.x), bfloat16_t(u1.y), bfloat16_t(u1.z), bfloat16_t(u1.w));
                const packed_bfloat4 p2(bfloat16_t(u2.x), bfloat16_t(u2.y), bfloat16_t(u2.z), bfloat16_t(u2.w));
                *(device packed_bfloat4*)(o0 + col) = p0;
                *(device packed_bfloat4*)(o1 + col) = p1;
                *(device packed_bfloat4*)(o2 + col) = p2;

                const float4 h = (a0 * float4(p0) + a1 * float4(p1)) + a2 * float4(p2);
                vals[it] = h;
                const float4 sq = h * h;
                acc = (((acc + sq.x) + sq.y) + sq.z) + sq.w;
            }
        }

        threadgroup float scratch[9];
        const float total_sq = nc_wr_sum_tg_256(acc, tid, lane, sg, scratch);
        const float inv = metal::precise::rsqrt(total_sq * (1.0f / float(D)) + eps);

        #pragma unroll
        for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
            const uint col = tid * 4u + it * 1024u;
            if (col < D) {
                const float4 wv = float4(*(const device packed_bfloat4*)(norm_w + col));
                const float4 o = (vals[it] * inv) * wv;
                *(device packed_bfloat4*)(norm_out + y_base + col) =
                    packed_bfloat4(bfloat16_t(o.x), bfloat16_t(o.y), bfloat16_t(o.z), bfloat16_t(o.w));
            }
        }
        )metal",
        kWideResHeader);

    Array s_c = mx::contiguous(streams.dtype() == mx::bfloat16 ? streams : mx::astype(streams, mx::bfloat16));
    Array ya_c = mx::contiguous(y_a.dtype() == mx::bfloat16 ? y_a : mx::astype(y_a, mx::bfloat16));
    Array yb_c = mx::contiguous(y_b.dtype() == mx::bfloat16 ? y_b : mx::astype(y_b, mx::bfloat16));
    Array ret_c = mx::contiguous(retention_logit.dtype() == mx::float32 ? retention_logit : mx::astype(retention_logit, mx::float32));
    Array wr_c = mx::contiguous(write_logit.dtype() == mx::float32 ? write_logit : mx::astype(write_logit, mx::float32));
    Array rd_c = mx::contiguous(next_read_logit.dtype() == mx::float32 ? next_read_logit : mx::astype(next_read_logit, mx::float32));
    Array nw_c = mx::contiguous(next_norm_weight.dtype() == mx::bfloat16 ? next_norm_weight : mx::astype(next_norm_weight, mx::bfloat16));
    const std::array<float, 2> pvals{max_forget, eps};
    Array params(pvals.data(), {2}, mx::float32);
    auto outs = kernel({s_c, ya_c, yb_c, ret_c, wr_c, rd_c, nw_c, params},
                       {{rows, kNumStreams, d}, {rows, d}}, {mx::bfloat16, mx::bfloat16},
                       {rows * 256, 1, 1}, {256, 1, 1}, {{"MAX_ITERS", max_iters}}, std::nullopt, false, {});
    return {outs[0], outs[1]};
}

// Fused BF16 add plus stream write followed by dual next-block read and RMSNorms in one pass.
inline std::array<Array, 3> vf_nemochonk_wide_res_add_write_then_dual_read_norm(
    const Array& streams,
    const Array& y_a,
    const Array& y_b,
    const Array& retention_logit,
    const Array& write_logit,
    const Array& read_logit_a,
    const Array& norm_weight_a,
    const Array& read_logit_b,
    const Array& norm_weight_b,
    float max_forget = kDefaultMaxForget,
    float eps = kDefaultNormEps) {
    validate_wide_res_streams(streams, "vf_nemochonk_wide_res_add_write_then_dual_read_norm");
    const int rows = streams.shape(0);
    const int d = streams.shape(2);
    if (y_a.ndim() != 2 || y_a.shape(0) != rows || y_a.shape(1) != d ||
        y_b.ndim() != 2 || y_b.shape(0) != rows || y_b.shape(1) != d ||
        retention_logit.size() != kNumStreams || write_logit.size() != kNumStreams ||
        read_logit_a.size() != kNumStreams || read_logit_b.size() != kNumStreams ||
        norm_weight_a.size() != static_cast<size_t>(d) ||
        norm_weight_b.size() != static_cast<size_t>(d)) {
        throw std::invalid_argument("vf_nemochonk_wide_res_add_write_then_dual_read_norm shape mismatch");
    }
    if (rows == 0) {
        return {mx::zeros({0, kNumStreams, d}, mx::bfloat16),
                mx::zeros({0, d}, mx::bfloat16),
                mx::zeros({0, d}, mx::bfloat16)};
    }
    if (mx::default_device() != mx::Device::gpu || d < 16 || (d % 4) != 0 || d > 8192) {
        Array s_next = vf_nemochonk_wide_res_add_write(streams, y_a, y_b, retention_logit, write_logit, max_forget);
        auto [xa, xb] = vf_nemochonk_wide_res_dual_read_norm(
            s_next, read_logit_a, norm_weight_a, read_logit_b, norm_weight_b, eps);
        return {std::move(s_next), std::move(xa), std::move(xb)};
    }

    const int max_iters = (d + 1023) / 1024;
    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_wide_res_add_write_then_dual_read_norm",
        {"streams", "y_a", "y_b", "ret_logit", "wr_logit",
         "read_a", "norm_a", "read_b", "norm_b", "params"},
        {"streams_out", "out_a", "out_b"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint rows = uint(streams_shape[0]);
        const uint D = uint(streams_shape[2]);
        if (row >= rows) return;

        const float mf = params[0];
        const float eps = params[1];
        const float g0 = 1.0f - mf * nc_wr_sigmoid(-float(ret_logit[0]));
        const float g1 = 1.0f - mf * nc_wr_sigmoid(-float(ret_logit[1]));
        const float g2 = 1.0f - mf * nc_wr_sigmoid(-float(ret_logit[2]));
        const float w0 = 2.0f * nc_wr_sigmoid(float(wr_logit[0]));
        const float w1 = 2.0f * nc_wr_sigmoid(float(wr_logit[1]));
        const float w2 = 2.0f * nc_wr_sigmoid(float(wr_logit[2]));
        const float a0 = nc_wr_sigmoid(float(read_a[0]));
        const float a1 = nc_wr_sigmoid(float(read_a[1]));
        const float a2 = nc_wr_sigmoid(float(read_a[2]));
        const float b0 = nc_wr_sigmoid(float(read_b[0]));
        const float b1 = nc_wr_sigmoid(float(read_b[1]));
        const float b2 = nc_wr_sigmoid(float(read_b[2]));

        const size_t s_base = size_t(row) * 3u * size_t(D);
        const size_t y_base = size_t(row) * size_t(D);
        const device bfloat16_t* s0 = streams + s_base;
        const device bfloat16_t* s1 = s0 + D;
        const device bfloat16_t* s2 = s1 + D;
        device bfloat16_t* o0 = streams_out + s_base;
        device bfloat16_t* o1 = o0 + D;
        device bfloat16_t* o2 = o1 + D;

        float4 vals_a[MAX_ITERS];
        float4 vals_b[MAX_ITERS];
        float acc_a = 0.0f;
        float acc_b = 0.0f;
        #pragma unroll
        for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
            const uint col = tid * 4u + it * 1024u;
            if (col < D) {
                const float4 ya = float4(*(const device packed_bfloat4*)(y_a + y_base + col));
                const float4 yb = float4(*(const device packed_bfloat4*)(y_b + y_base + col));
                const packed_bfloat4 py(
                    bfloat16_t(ya.x + yb.x), bfloat16_t(ya.y + yb.y),
                    bfloat16_t(ya.z + yb.z), bfloat16_t(ya.w + yb.w));
                const float4 yv = float4(py);
                const float4 u0 = g0 * float4(*(const device packed_bfloat4*)(s0 + col)) + w0 * yv;
                const float4 u1 = g1 * float4(*(const device packed_bfloat4*)(s1 + col)) + w1 * yv;
                const float4 u2 = g2 * float4(*(const device packed_bfloat4*)(s2 + col)) + w2 * yv;
                const packed_bfloat4 p0(bfloat16_t(u0.x), bfloat16_t(u0.y), bfloat16_t(u0.z), bfloat16_t(u0.w));
                const packed_bfloat4 p1(bfloat16_t(u1.x), bfloat16_t(u1.y), bfloat16_t(u1.z), bfloat16_t(u1.w));
                const packed_bfloat4 p2(bfloat16_t(u2.x), bfloat16_t(u2.y), bfloat16_t(u2.z), bfloat16_t(u2.w));
                *(device packed_bfloat4*)(o0 + col) = p0;
                *(device packed_bfloat4*)(o1 + col) = p1;
                *(device packed_bfloat4*)(o2 + col) = p2;

                const float4 f0 = float4(p0);
                const float4 f1 = float4(p1);
                const float4 f2 = float4(p2);
                const float4 ha = (a0 * f0 + a1 * f1) + a2 * f2;
                const float4 hb = (b0 * f0 + b1 * f1) + b2 * f2;
                vals_a[it] = ha;
                vals_b[it] = hb;
                const float4 sqa = ha * ha;
                const float4 sqb = hb * hb;
                acc_a = (((acc_a + sqa.x) + sqa.y) + sqa.z) + sqa.w;
                acc_b = (((acc_b + sqb.x) + sqb.y) + sqb.z) + sqb.w;
            }
        }

        acc_a = simd_sum(acc_a);
        acc_b = simd_sum(acc_b);
        threadgroup float scratch_a[9];
        threadgroup float scratch_b[9];
        if (lane == 0u) {
            scratch_a[sg] = acc_a;
            scratch_b[sg] = acc_b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float sa = (lane < 8u) ? scratch_a[lane] : 0.0f;
            float sb = (lane < 8u) ? scratch_b[lane] : 0.0f;
            sa = simd_sum(sa);
            sb = simd_sum(sb);
            if (lane == 0u) {
                const float inv_d = 1.0f / float(D);
                scratch_a[8] = metal::precise::rsqrt(sa * inv_d + eps);
                scratch_b[8] = metal::precise::rsqrt(sb * inv_d + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_a = scratch_a[8];
        const float inv_b = scratch_b[8];
        #pragma unroll
        for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
            const uint col = tid * 4u + it * 1024u;
            if (col < D) {
                const float4 wa = float4(*(const device packed_bfloat4*)(norm_a + col));
                const float4 wb = float4(*(const device packed_bfloat4*)(norm_b + col));
                const float4 oa = (vals_a[it] * inv_a) * wa;
                const float4 ob = (vals_b[it] * inv_b) * wb;
                *(device packed_bfloat4*)(out_a + y_base + col) =
                    packed_bfloat4(bfloat16_t(oa.x), bfloat16_t(oa.y), bfloat16_t(oa.z), bfloat16_t(oa.w));
                *(device packed_bfloat4*)(out_b + y_base + col) =
                    packed_bfloat4(bfloat16_t(ob.x), bfloat16_t(ob.y), bfloat16_t(ob.z), bfloat16_t(ob.w));
            }
        }
        )metal",
        kWideResHeader);

    Array s_c = mx::contiguous(streams.dtype() == mx::bfloat16 ? streams : mx::astype(streams, mx::bfloat16));
    Array ya_c = mx::contiguous(y_a.dtype() == mx::bfloat16 ? y_a : mx::astype(y_a, mx::bfloat16));
    Array yb_c = mx::contiguous(y_b.dtype() == mx::bfloat16 ? y_b : mx::astype(y_b, mx::bfloat16));
    Array ret_c = mx::contiguous(retention_logit.dtype() == mx::float32 ? retention_logit : mx::astype(retention_logit, mx::float32));
    Array wr_c = mx::contiguous(write_logit.dtype() == mx::float32 ? write_logit : mx::astype(write_logit, mx::float32));
    Array ra_c = mx::contiguous(read_logit_a.dtype() == mx::float32 ? read_logit_a : mx::astype(read_logit_a, mx::float32));
    Array wa_c = mx::contiguous(norm_weight_a.dtype() == mx::bfloat16 ? norm_weight_a : mx::astype(norm_weight_a, mx::bfloat16));
    Array rb_c = mx::contiguous(read_logit_b.dtype() == mx::float32 ? read_logit_b : mx::astype(read_logit_b, mx::float32));
    Array wb_c = mx::contiguous(norm_weight_b.dtype() == mx::bfloat16 ? norm_weight_b : mx::astype(norm_weight_b, mx::bfloat16));
    const std::array<float, 2> pvals{max_forget, eps};
    Array params(pvals.data(), {2}, mx::float32);
    auto outs = kernel({s_c, ya_c, yb_c, ret_c, wr_c, ra_c, wa_c, rb_c, wb_c, params},
                       {{rows, kNumStreams, d}, {rows, d}, {rows, d}},
                       {mx::bfloat16, mx::bfloat16, mx::bfloat16},
                       {rows * 256, 1, 1}, {256, 1, 1}, {{"MAX_ITERS", max_iters}}, std::nullopt, false, {});
    return {outs[0], outs[1], outs[2]};
}

}  // namespace vf::nemochonk::wide_residual
