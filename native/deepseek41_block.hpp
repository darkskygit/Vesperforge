#pragma once

// DeepSeek-V4.1 GPU-native Transformer block:
//   - Metal kernel for mHC split + Sinkhorn-20 (#pragma clang fp reassociate(off) contract(off))
//   - Fused FP32 sqrt(softplus) MoE router (row-exact gate projection + uint64 sortable-key tie-break)
//   - Asymmetric clamped SwiGLU (routed and shared experts)
//   - Lazy GPU execution in the default forward path.

#include "metal_kernel.hpp"
#include "deepseek41_attention.hpp"
#include "deepseek41_engram.hpp"
#include "dsv41_moe_fused.hpp"
#include "dsv41_prefill_seg.hpp"
#include "dsv41_shared_ffn.hpp"
#include "trellis_moe.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace vf::dsv41 {

struct HcMixes {
    Array pre;   // [N, hc_mult] float32 on GPU
    Array post;  // [N, hc_mult] float32 on GPU
    Array comb;  // [N, hc_mult, hc_mult] float32 on GPU
};

inline Array make_identity_pre_mix(int n_tokens, int hc_mult) {
    auto one_hot = mx::zeros({1, hc_mult}, mx::float32);
    one_hot = mx::slice_update(one_hot, mx::ones({1, 1}, mx::float32), {0, 0}, {1, 1});
    return mx::broadcast_to(one_hot, {n_tokens, hc_mult});
}

inline std::array<Array, 4> hc_sinkhorn_inputs(const Array& proj,
                                               const Array& rsqrt_val,
                                               const Array& hc_scale,
                                               const Array& hc_base,
                                               int n) {
    auto as_f32 = [](const Array& x) { return x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32); };
    return {mx::contiguous(as_f32(proj)),
            mx::contiguous(mx::reshape(as_f32(rsqrt_val), {n})),
            mx::contiguous(as_f32(hc_scale)),
            mx::contiguous(as_f32(hc_base))};
}

// GPU Metal kernel for mHC split + Sinkhorn-20 matching official model.py:950-957 and kernel.py:426-460.
inline HcMixes hc_split_sinkhorn_scalar(const Array& proj,
                                        const Array& rsqrt_val,
                                        const Array& hc_scale,
                                        const Array& hc_base,
                                        int n,
                                        const Config& cfg) {
    const int hc = cfg.hc_mult;
    const int mix_hc = (2 + hc) * hc;
    if (n == 0) {
        return {mx::zeros({n, hc}, mx::float32), mx::zeros({n, hc}, mx::float32),
                mx::zeros({n, hc, hc}, mx::float32)};
    }
    const auto [proj_c, rsqrt_c, scale_f32, base_f32] = hc_sinkhorn_inputs(proj, rsqrt_val, hc_scale, hc_base, n);

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_hc_split_sinkhorn",
        {"proj", "rsqrt_val", "hc_scale", "hc_base", "n_tokens", "eps_arr"},
        {"pre_out", "post_out", "comb_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint t = thread_position_in_grid.x;
        if (t >= uint(n_tokens)) return;
        const float eps = eps_arr;
        const float rs = rsqrt_val[t];
        const auto m = proj + size_t(t) * MIX_HC;
        device float* pre_t = pre_out + size_t(t) * HC;
        device float* post_t = post_out + size_t(t) * HC;
        device float* comb_t = comb_out + size_t(t) * (HC * HC);

        for (int j = 0; j < HC; ++j) {
            const float vp = (m[j] * rs) * hc_scale[0] + hc_base[j];
            pre_t[j] = (1.0f / (1.0f + exp(-vp))) + eps;
            const float vq = (m[j + HC] * rs) * hc_scale[1] + hc_base[j + HC];
            post_t[j] = 2.0f * (1.0f / (1.0f + exp(-vq)));
        }

        float mat[HC * HC];
        for (int j = 0; j < HC; ++j) {
            for (int k = 0; k < HC; ++k) {
                const int idx = j * HC + k + 2 * HC;
                mat[j * HC + k] = (m[idx] * rs) * hc_scale[2] + hc_base[idx];
            }
        }

        // Row softmax + eps (official kernel.py:436-443)
        for (int j = 0; j < HC; ++j) {
            float rmax = mat[j * HC];
            for (int k = 1; k < HC; ++k) rmax = max(rmax, mat[j * HC + k]);
            float sum = 0.0f;
            for (int k = 0; k < HC; ++k) {
                const float e = exp(mat[j * HC + k] - rmax);
                mat[j * HC + k] = e;
                sum += e;
            }
            for (int k = 0; k < HC; ++k) {
                mat[j * HC + k] = mat[j * HC + k] / sum + eps;
            }
        }

        // Initial 1 column normalization (official kernel.py:446-448)
        float csum[HC];
        for (int k = 0; k < HC; ++k) {
            float s = 0.0f;
            for (int j = 0; j < HC; ++j) s += mat[j * HC + k];
            csum[k] = s;
        }
        for (int j = 0; j < HC; ++j) {
            for (int k = 0; k < HC; ++k) {
                mat[j * HC + k] /= (csum[k] + eps);
            }
        }

        // (ITERS - 1) iterations of (row normalize, col normalize) (official kernel.py:450-458)
        float rsum[HC];
        for (int it = 0; it < ITERS - 1; ++it) {
            for (int j = 0; j < HC; ++j) {
                float s = 0.0f;
                for (int k = 0; k < HC; ++k) s += mat[j * HC + k];
                rsum[j] = s;
            }
            for (int j = 0; j < HC; ++j) {
                for (int k = 0; k < HC; ++k) {
                    mat[j * HC + k] /= (rsum[j] + eps);
                }
            }
            for (int k = 0; k < HC; ++k) {
                float s = 0.0f;
                for (int j = 0; j < HC; ++j) s += mat[j * HC + k];
                csum[k] = s;
            }
            for (int j = 0; j < HC; ++j) {
                for (int k = 0; k < HC; ++k) {
                    mat[j * HC + k] /= (csum[k] + eps);
                }
            }
        }

        for (int i = 0; i < HC * HC; ++i) {
            comb_t[i] = mat[i];
        }
        )metal");

    auto res = kernel({proj_c, rsqrt_c, scale_f32, base_f32, Array(n, mx::int32), Array(cfg.hc_eps, mx::float32)},
                      {{n, hc}, {n, hc}, {n, hc, hc}},
                      {mx::float32, mx::float32, mx::float32},
                      {((n + 63) / 64) * 64, 1, 1}, {64, 1, 1},
                      {{"HC", hc}, {"MIX_HC", mix_hc}, {"ITERS", cfg.hc_sinkhorn_iters}},
                      std::nullopt, false, {});
    return {res[0], res[1], res[2]};
}

inline HcMixes hc_split_sinkhorn(const Array& proj,
                                 const Array& rsqrt_val,
                                 const Array& hc_scale,
                                 const Array& hc_base,
                                 int n,
                                 const Config& cfg) {
    const int hc = cfg.hc_mult;
    const bool cpu = mx::default_device() == mx::Device::cpu;
    if (n == 0 || (!cpu && hc != 4)) {
        return hc_split_sinkhorn_scalar(proj, rsqrt_val, hc_scale, hc_base, n, cfg);
    }
    const auto [proj_c, rsqrt_c, scale_f32, base_f32] = hc_sinkhorn_inputs(proj, rsqrt_val, hc_scale, hc_base, n);

    if (cpu) {
        auto normalized = mx::multiply(proj_c, mx::reshape(rsqrt_c, {n, 1}));
        auto affine = [&](int group, int begin, int end) {
            return mx::add(mx::multiply(mx::slice(normalized, {0, begin}, {n, end}),
                                        mx::slice(scale_f32, {group}, {group + 1})),
                           mx::slice(base_f32, {begin}, {end}));
        };
        const Array one(1.0f);
        const Array eps(cfg.hc_eps);
        auto sigmoid = [&](const Array& x) {
            return mx::divide(one, mx::add(one, mx::exp(mx::negative(x))));
        };
        auto pre = mx::add(sigmoid(affine(0, 0, hc)), eps);
        auto post = mx::multiply(Array(2.0f), sigmoid(affine(1, hc, 2 * hc)));
        auto comb = mx::reshape(affine(2, 2 * hc, (2 + hc) * hc), {n, hc, hc});
        auto ordered_sum = [&](const Array& mat, int axis) {
            const mx::Shape shape = axis == 1 ? mx::Shape{n, 1, hc} : mx::Shape{n, hc, 1};
            auto sum = mx::zeros(shape, mx::float32);
            for (int i = 0; i < hc; ++i) {
                const mx::Shape lo = axis == 1 ? mx::Shape{0, i, 0} : mx::Shape{0, 0, i};
                const mx::Shape hi = axis == 1 ? mx::Shape{n, i + 1, hc} : mx::Shape{n, hc, i + 1};
                sum = mx::add(sum, mx::slice(mat, lo, hi));
            }
            return sum;
        };
        auto normalize = [&](const Array& mat, int axis) {
            return mx::divide(mat, mx::add(ordered_sum(mat, axis), eps));
        };
        comb = mx::exp(mx::subtract(comb, mx::max(comb, 2, true)));
        comb = mx::add(mx::divide(comb, ordered_sum(comb, 2)), eps);
        comb = normalize(comb, 1);
        for (int it = 1; it < cfg.hc_sinkhorn_iters; ++it) {
            comb = normalize(normalize(comb, 2), 1);
        }
        return {pre, post, comb};
    }

    static const auto simd_kernel = vf::metal_kernel(
        "vf_dsv41_hc_split_sinkhorn_simd",
        {"proj", "rsqrt_val", "hc_scale", "hc_base", "eps_arr"},
        {"pre_out", "post_out", "comb_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint t = threadgroup_position_in_grid.y;
        const ushort lane = thread_index_in_simdgroup;
        const ushort row = lane / 4;
        const ushort col = lane % 4;
        const ushort row_start = row * 4;
        const float eps = eps_arr;
        const float rs = rsqrt_val[t];
        const auto m = proj + size_t(t) * 24;

        if (lane < 4) {
            const float vp = (m[lane] * rs) * hc_scale[0] + hc_base[lane];
            pre_out[size_t(t) * 4 + lane] = (1.0f / (1.0f + exp(-vp))) + eps;
            const float vq = (m[lane + 4] * rs) * hc_scale[1] + hc_base[lane + 4];
            post_out[size_t(t) * 4 + lane] = 2.0f * (1.0f / (1.0f + exp(-vq)));
        }

        const ushort idx = lane + 8;
        float v = (m[idx] * rs) * hc_scale[2] + hc_base[idx];
        float rmax = simd_shuffle(v, row_start);
        rmax = max(rmax, simd_shuffle(v, row_start + 1));
        rmax = max(rmax, simd_shuffle(v, row_start + 2));
        rmax = max(rmax, simd_shuffle(v, row_start + 3));
        v = exp(v - rmax);
        v = v / sinkhorn_sum4(v, row_start, 1) + eps;
        v /= sinkhorn_sum4(v, col, 4) + eps;
        for (int it = 1; it < ITERS; ++it) {
            v /= sinkhorn_sum4(v, row_start, 1) + eps;
            v /= sinkhorn_sum4(v, col, 4) + eps;
        }
        comb_out[size_t(t) * 16 + lane] = v;
        )metal",
        R"metal(
        inline float sinkhorn_sum4(float v, ushort first, ushort stride) {
            #pragma clang fp reassociate(off) contract(off)
            float sum = 0.0f;
            sum += simd_shuffle(v, first);
            sum += simd_shuffle(v, first + stride);
            sum += simd_shuffle(v, first + 2 * stride);
            sum += simd_shuffle(v, first + 3 * stride);
            return sum;
        }
        )metal");
    // One 4x4 matrix per threadgroup so small decode batches can use multiple cores.
    auto res = simd_kernel({proj_c, rsqrt_c, scale_f32, base_f32, Array(cfg.hc_eps, mx::float32)},
                           {{n, hc}, {n, hc}, {n, hc, hc}},
                           {mx::float32, mx::float32, mx::float32},
                           {16, n, 1}, {16, 1, 1},
                           {{"ITERS", cfg.hc_sinkhorn_iters}}, std::nullopt, false, {});
    return {res[0], res[1], res[2]};
}

// Canonical stock MLX row-independent mHC projection + RMS norm + Sinkhorn-20.
inline HcMixes hc_mixes_stock(const Array& x,
                              const Array& hc_fn,
                              const Array& hc_scale,
                              const Array& hc_base,
                              const Config& cfg) {
    const int n = x.shape(0);
    const int k_dim = cfg.hc_mult * cfg.hidden_size;
    auto x_flat = mx::reshape(mx::astype(x, mx::float32), {n, k_dim});
    auto var = mx::mean(mx::square(x_flat), -1, true);
    auto rsqrt_val = mx::reshape(mx::rsqrt(mx::add(var, Array(cfg.norm_eps, mx::float32))), {n});
    auto fn_f32 = hc_fn.dtype() == mx::float32 ? hc_fn : mx::astype(hc_fn, mx::float32);
    auto fn_t = mx::transpose(fn_f32);
    auto proj = mx::squeeze(mx::matmul(mx::expand_dims(x_flat, 1), mx::expand_dims(fn_t, 0)), 1);
    return hc_split_sinkhorn(proj, rsqrt_val, hc_scale, hc_base, n, cfg);
}

inline bool is_hc_mix_float_dtype(mx::Dtype dtype) {
    return dtype == mx::bfloat16 || dtype == mx::float32;
}

inline int validate_hc_mixes_inputs(const Array& x,
                                    const Array& hc_fn,
                                    const Array& hc_scale,
                                    const Array& hc_base,
                                    const Config& cfg) {
    const int hc = cfg.hc_mult;
    const int dim = cfg.hidden_size;
    const int k_dim = hc * dim;
    const int mix_hc = (2 + hc) * hc;
    if (x.ndim() != 3 || x.shape(1) != hc || x.shape(2) != dim) {
        throw std::invalid_argument("hc_mixes expects x with shape [N, hc_mult, hidden_size]");
    }
    if (hc_fn.ndim() != 2 || hc_fn.shape(0) != mix_hc || hc_fn.shape(1) != k_dim ||
        !is_hc_mix_float_dtype(hc_fn.dtype())) {
        throw std::invalid_argument("hc_mixes expects float hc_fn with shape [mix_hc, hc_mult * hidden_size]");
    }
    if (hc_scale.ndim() != 1 || hc_scale.shape(0) != 3 ||
        !is_hc_mix_float_dtype(hc_scale.dtype())) {
        throw std::invalid_argument("hc_mixes expects float hc_scale with shape [3]");
    }
    if (hc_base.ndim() != 1 || hc_base.shape(0) != mix_hc ||
        !is_hc_mix_float_dtype(hc_base.dtype())) {
        throw std::invalid_argument("hc_mixes expects float hc_base with shape [mix_hc]");
    }
    return x.shape(0);
}

// Stock-0-ULP fused mHC projection + RMS norm + Sinkhorn-20 in a single Metal dispatch.
// Matches hc_mixes_stock bit-for-bit for BF16 x with N >= 1 when hc == 4 and K_DIM is divisible by 4096.
inline HcMixes hc_mixes(const Array& x,
                        const Array& hc_fn,
                        const Array& hc_scale,
                        const Array& hc_base,
                        const Config& cfg,
                        bool exact_lanes) {
    (void)exact_lanes;
    const int n = validate_hc_mixes_inputs(x, hc_fn, hc_scale, hc_base, cfg);
    const int hc = cfg.hc_mult;
    const int dim = cfg.hidden_size;
    const int k_dim = hc * dim;
    if (hc != 4 || (k_dim % 4096) != 0 || x.dtype() != mx::bfloat16 ||
        mx::default_device() == mx::Device::cpu || n == 0) {
        return hc_mixes_stock(x, hc_fn, hc_scale, hc_base, cfg);
    }

    auto x_bf = mx::contiguous(x);
    auto fn_f32 = mx::contiguous(hc_fn.dtype() == mx::float32 ? hc_fn : mx::astype(hc_fn, mx::float32));
    auto sc_f32 = mx::contiguous(hc_scale.dtype() == mx::float32 ? hc_scale : mx::astype(hc_scale, mx::float32));
    auto bs_f32 = mx::contiguous(hc_base.dtype() == mx::float32 ? hc_base : mx::astype(hc_base, mx::float32));

    // Matches MLX stock mean(square) (1024-virtual-thread simd_sum + inv_k + precise::rsqrt),
    // stock M=1 GEMV (256-thread x4 stride + Metal FMA + simd_shuffle_down + partial[0..7]),
    // and hc_split_sinkhorn_scalar at 0 ULP in one dispatch using 3 col-groups of 256 threads.
    static const auto fused_kernel = vf::metal_kernel(
        "vf_dsv41_hc_mixes_fused",
        {"x", "hc_fn", "hc_scale", "hc_base", "n_tokens", "norm_eps", "hc_eps"},
        {"pre_out", "post_out", "comb_out"},
        R"metal(
        const uint lid = thread_position_in_threadgroup.x;
        const uint simd_lid = thread_index_in_simdgroup;
        const uint simd_gid = simdgroup_index_in_threadgroup;
        const uint rt = threadgroup_position_in_grid.y;

        const uint n = uint(n_tokens);
        const uint t0 = rt * uint(ROWS_PER_TG);
        if (t0 >= n) return;
        const uint rows = min(uint(ROWS_PER_TG), n - t0);

        constexpr uint KSZ = uint(K_DIM);
        constexpr uint k4 = KSZ >> 2;
        const device packed_bfloat4* x4 = (const device packed_bfloat4*)x + size_t(t0) * k4;
        const device packed_float4* fn4 = (const device packed_float4*)hc_fn;

        threadgroup float local_sums[ROWS_PER_TG][32];
        threadgroup float rsqrt_tg[ROWS_PER_TG];
        threadgroup float proj_tg[ROWS_PER_TG][24];
        threadgroup float partial[ROWS_PER_TG][24][8];

        const float inv_k = 1.0f / float(KSZ);
        if (lid < 256u) {
            for (uint r_i = 0u; r_i < rows; ++r_i) {
                const device packed_bfloat4* xr4 = x4 + size_t(r_i) * k4;
                for (uint v = 0u; v < 4u; ++v) {
                    const uint vt = v * 256u + lid;
                    float acc = 0.0f;
                    for (uint r = 0u; r < k4; r += 1024u) {
                        const float4 xv = float4(xr4[r + vt]);
                        acc += xv.x * xv.x;
                        acc += xv.y * xv.y;
                        acc += xv.z * xv.z;
                        acc += xv.w * xv.w;
                    }
                    acc = simd_sum(acc);
                    if (simd_lid == 0u) local_sums[r_i][v * 8u + simd_gid] = acc;
                }
            }
        }

        const uint cg = lid >> 8;
        const uint sub_lid = lid & 255u;
        const uint sub_sg = sub_lid >> 5;
        const uint c0 = cg * 8u;

        float acc[ROWS_PER_TG][8];
        #pragma unroll
        for (uint r_i = 0u; r_i < uint(ROWS_PER_TG); ++r_i) {
            #pragma unroll
            for (uint c_i = 0u; c_i < 8u; ++c_i) {
                acc[r_i][c_i] = 0.0f;
            }
        }

        if (rows == uint(ROWS_PER_TG)) {
            for (uint k = sub_lid; k < k4; k += 256u) {
                float4 w[8];
                #pragma unroll
                for (uint c_i = 0u; c_i < 8u; ++c_i) {
                    w[c_i] = float4(fn4[size_t(c0 + c_i) * k4 + k]);
                }
                #pragma unroll
                for (uint r_i = 0u; r_i < uint(ROWS_PER_TG); ++r_i) {
                    const float4 xv = float4(x4[size_t(r_i) * k4 + k]);
                    #pragma unroll
                    for (uint c_i = 0u; c_i < 8u; ++c_i) {
                        acc[r_i][c_i] += w[c_i].x * xv.x;
                        acc[r_i][c_i] += w[c_i].y * xv.y;
                        acc[r_i][c_i] += w[c_i].z * xv.z;
                        acc[r_i][c_i] += w[c_i].w * xv.w;
                    }
                }
            }
        } else {
            for (uint k = sub_lid; k < k4; k += 256u) {
                float4 w[8];
                #pragma unroll
                for (uint c_i = 0u; c_i < 8u; ++c_i) {
                    w[c_i] = float4(fn4[size_t(c0 + c_i) * k4 + k]);
                }
                for (uint r_i = 0u; r_i < rows; ++r_i) {
                    const float4 xv = float4(x4[size_t(r_i) * k4 + k]);
                    #pragma unroll
                    for (uint c_i = 0u; c_i < 8u; ++c_i) {
                        acc[r_i][c_i] += w[c_i].x * xv.x;
                        acc[r_i][c_i] += w[c_i].y * xv.y;
                        acc[r_i][c_i] += w[c_i].z * xv.z;
                        acc[r_i][c_i] += w[c_i].w * xv.w;
                    }
                }
            }
        }

        for (uint r_i = 0u; r_i < rows; ++r_i) {
            #pragma unroll
            for (uint c_i = 0u; c_i < 8u; ++c_i) {
                float rr = acc[r_i][c_i];
                for (ushort sn = 16; sn >= 1; sn >>= 1) {
                    rr += simd_shuffle_down(rr, sn);
                }
                if (simd_lid == 0u) partial[r_i][c0 + c_i][sub_sg] = rr;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_gid < rows) {
            const float total = simd_sum(local_sums[simd_gid][simd_lid]);
            if (simd_lid == 0u) {
                rsqrt_tg[simd_gid] = metal::precise::rsqrt(total * inv_k + norm_eps);
            }
            if (simd_lid < 24u) {
                float tot = partial[simd_gid][simd_lid][0];
                for (uint s = 1u; s < 8u; ++s) tot += partial[simd_gid][simd_lid][s];
                proj_tg[simd_gid][simd_lid] = tot;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_gid < rows && simd_lid < 16u) {
            #pragma clang fp reassociate(off) contract(off)
            const uint t = t0 + simd_gid;
            const ushort lane = simd_lid;
            const threadgroup float* m = proj_tg[simd_gid];
            const float rs = rsqrt_tg[simd_gid];
            const float eps = hc_eps;
            const ushort row = lane / 4u;
            const ushort col = lane % 4u;
            const ushort row_start = row * 4u;

            if (lane < 4u) {
                const float vp = (m[lane] * rs) * hc_scale[0] + hc_base[lane];
                pre_out[size_t(t) * 4u + lane] = (1.0f / (1.0f + exp(-vp))) + eps;
                const float vq = (m[lane + 4u] * rs) * hc_scale[1] + hc_base[lane + 4u];
                post_out[size_t(t) * 4u + lane] = 2.0f * (1.0f / (1.0f + exp(-vq)));
            }

            const ushort idx = lane + 8u;
            float v = (m[idx] * rs) * hc_scale[2] + hc_base[idx];
            float rmax = simd_shuffle(v, row_start);
            rmax = max(rmax, simd_shuffle(v, row_start + 1u));
            rmax = max(rmax, simd_shuffle(v, row_start + 2u));
            rmax = max(rmax, simd_shuffle(v, row_start + 3u));
            v = exp(v - rmax);
            v = v / sinkhorn_sum4(v, row_start, 1u) + eps;
            v /= sinkhorn_sum4(v, col, 4u) + eps;
            for (int it = 1; it < ITERS; ++it) {
                v /= sinkhorn_sum4(v, row_start, 1u) + eps;
                v /= sinkhorn_sum4(v, col, 4u) + eps;
            }
            comb_out[size_t(t) * 16u + lane] = v;
        }
        )metal",
        R"metal(
        inline float sinkhorn_sum4(float v, ushort first, ushort stride) {
            #pragma clang fp reassociate(off) contract(off)
            float sum = 0.0f;
            sum += simd_shuffle(v, first);
            sum += simd_shuffle(v, first + stride);
            sum += simd_shuffle(v, first + 2 * stride);
            sum += simd_shuffle(v, first + 3 * stride);
            return sum;
        }
        )metal");

    const int rows_per_tg = (n == 1) ? 1 : 4;
    const uint32_t num_rt = static_cast<uint32_t>((n + rows_per_tg - 1) / rows_per_tg);
    auto res = fused_kernel(
        {x_bf, fn_f32, sc_f32, bs_f32, Array(n, mx::int32),
         Array(cfg.norm_eps, mx::float32), Array(cfg.hc_eps, mx::float32)},
        {{n, hc}, {n, hc}, {n, hc, hc}},
        {mx::float32, mx::float32, mx::float32},
        {768u, num_rt, 1u}, {768u, 1u, 1u},
        {{"K_DIM", k_dim}, {"ROWS_PER_TG", rows_per_tg}, {"ITERS", cfg.hc_sinkhorn_iters}},
        std::nullopt, false, {});
    return {res[0], res[1], res[2]};
}

inline Array hc_pre_stock(const Array& x, const Array& pre_mix) {
    auto y = mx::sum(mx::multiply(mx::expand_dims(pre_mix, -1), mx::astype(x, mx::float32)), 1);
    return mx::astype(y, x.dtype());
}

inline Array hc_pre(const Array& x, const Array& pre_mix) {
    if (mx::default_device() != mx::Device::gpu ||
        x.dtype() != mx::bfloat16 || pre_mix.dtype() != mx::float32 ||
        x.ndim() != 3 || pre_mix.ndim() != 2 || x.shape(0) <= 0) {
        return hc_pre_stock(x, pre_mix);
    }
    const int n = x.shape(0);
    const int hc = x.shape(1);
    const int dim = x.shape(2);
    if (pre_mix.shape(0) != n || pre_mix.shape(1) != hc) {
        return hc_pre_stock(x, pre_mix);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_hc_pre",
        {"x", "pre_mix"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint d = thread_position_in_grid.x;
        const uint t = thread_position_in_grid.y;
        if (d >= uint(DIM)) return;
        const size_t x_base = size_t(t) * uint(HC) * uint(DIM) + d;
        const size_t p_base = size_t(t) * uint(HC);
        float acc = 0.0f;
        for (uint j = 0u; j < uint(HC); ++j) {
            acc += pre_mix[p_base + j] * float(x[x_base + size_t(j) * uint(DIM)]);
        }
        out[size_t(t) * uint(DIM) + d] = bfloat(acc);
        )metal");
    const uint32_t gx = ((static_cast<uint32_t>(dim) + 255u) / 256u) * 256u;
    return kernel({mx::contiguous(x), mx::contiguous(pre_mix)},
                  {{n, dim}}, {mx::bfloat16},
                  {gx, static_cast<uint32_t>(n), 1u}, {256u, 1u, 1u},
                  {{"HC", hc}, {"DIM", dim}},
                  std::nullopt, false, {})[0];
}

inline Array hc_pre_norm(const Array& h, const Array& pre, const Array& weight, float eps) {
    constexpr int hc = 4;
    constexpr int dim = 5120;
    constexpr int threads = 1024;
    if (h.dtype() != mx::bfloat16 || h.ndim() != 3 || h.shape(0) <= 0 ||
        h.shape(1) != hc || h.shape(2) != dim || mx::default_device() != mx::Device::gpu ||
        (pre.dtype() != mx::bfloat16 && pre.dtype() != mx::float32) ||
        pre.ndim() != 2 || pre.shape(0) != h.shape(0) || pre.shape(1) != hc ||
        (weight.dtype() != mx::bfloat16 && weight.dtype() != mx::float32) ||
        weight.ndim() != 1 || weight.shape(0) != dim) {
        return rms_norm(hc_pre(h, pre), weight, eps);
    }

    const bool bf16_w = weight.dtype() == mx::bfloat16;
    // Match hc_pre's BF16 rounding and MLX's FP32 row reduction before applying the weight.
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_hc_pre_norm", {"h", "pre", "weight", "eps"}, {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const size_t row = threadgroup_position_in_grid.y;
        const uint col4 = tid;
        constexpr uint dim4 = DIM / 4u;
        constexpr uint stride4 = THREADS;
        const bool has_tail = col4 + stride4 < dim4;

        const float p0 = float(pre[row * 4u + 0u]);
        const float p1 = float(pre[row * 4u + 1u]);
        const float p2 = float(pre[row * 4u + 2u]);
        const float p3 = float(pre[row * 4u + 3u]);

        const device packed_bfloat4* h4 = (const device packed_bfloat4*)h + row * 4u * dim4;
        float4 m = float4(0.0f);
        m += p0 * float4(h4[0u * dim4 + col4]);
        m += p1 * float4(h4[1u * dim4 + col4]);
        m += p2 * float4(h4[2u * dim4 + col4]);
        m += p3 * float4(h4[3u * dim4 + col4]);
        const float4 val = float4(bfloat4(m));

        float sum = 0.0f;
        sum += val.x * val.x;
        sum += val.y * val.y;
        sum += val.z * val.z;
        sum += val.w * val.w;

        float4 tval = float4(0.0f);
        if (has_tail) {
            const uint tcol4 = col4 + stride4;
            float4 mt = float4(0.0f);
            mt += p0 * float4(h4[0u * dim4 + tcol4]);
            mt += p1 * float4(h4[1u * dim4 + tcol4]);
            mt += p2 * float4(h4[2u * dim4 + tcol4]);
            mt += p3 * float4(h4[3u * dim4 + tcol4]);
            tval = float4(bfloat4(mt));
            sum += tval.x * tval.x;
            sum += tval.y * tval.y;
            sum += tval.z * tval.z;
            sum += tval.w * tval.w;
        }

        threadgroup float partials[32];
        threadgroup float inv_rms;
        const float group_sum = simd_sum(sum);
        if (lane == 0u) partials[group] = group_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            const float row_sum = simd_sum(partials[lane]);
            if (lane == 0u) inv_rms = metal::precise::rsqrt(row_sum * (1.0f / float(DIM)) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device packed_bfloat4* out4 = (device packed_bfloat4*)out + row * dim4;
        float4 w0, wt;
        if (BF16_W) {
            const device packed_bfloat4* w4 = (const device packed_bfloat4*)weight;
            w0 = float4(w4[col4]);
            if (has_tail) wt = float4(w4[col4 + stride4]);
        } else {
            const uint col = col4 * 4u;
            w0 = float4(float(weight[col + 0u]), float(weight[col + 1u]),
                        float(weight[col + 2u]), float(weight[col + 3u]));
            if (has_tail) {
                const uint tcol = (col4 + stride4) * 4u;
                wt = float4(float(weight[tcol + 0u]), float(weight[tcol + 1u]),
                            float(weight[tcol + 2u]), float(weight[tcol + 3u]));
            }
        }
        out4[col4] = packed_bfloat4(bfloat4((val * inv_rms) * w0));
        if (has_tail) {
            out4[col4 + stride4] = packed_bfloat4(bfloat4((tval * inv_rms) * wt));
        }
        )metal");
    const int rows = h.shape(0);
    return kernel({h, pre, weight, Array(eps, mx::float32)}, {{rows, dim}}, {mx::bfloat16},
                  {threads, rows, 1}, {threads, 1, 1},
                  {{"DIM", dim}, {"THREADS", threads}, {"BF16_W", bf16_w}}, std::nullopt, false, {})[0];
}

struct HcMixAndPreNorm {
    HcMixes mix;
    Array x_norm;
};

// Single-dispatch fused hc_mixes + hc_pre_norm for narrow decode batches (1 <= N <= 8).
// Falls back to separate hc_mixes + hc_pre_norm for wider batches and non-production shapes.
inline HcMixAndPreNorm hc_mixes_and_pre_norm(const Array& h,
                                             const Array& hc_fn,
                                             const Array& hc_scale,
                                             const Array& hc_base,
                                             const Array& pre_in,
                                             const Array& norm_weight,
                                             const Config& cfg,
                                             bool exact_lanes) {
    constexpr int hc = 4;
    constexpr int dim = 5120;
    constexpr int k_dim = hc * dim;
    const int n = validate_hc_mixes_inputs(h, hc_fn, hc_scale, hc_base, cfg);
    if (n <= 0 || n > 8 || cfg.hc_mult != hc || cfg.hidden_size != dim ||
        mx::default_device() != mx::Device::gpu ||
        h.dtype() != mx::bfloat16 ||
        (pre_in.dtype() != mx::bfloat16 && pre_in.dtype() != mx::float32) ||
        pre_in.ndim() != 2 || pre_in.shape(0) != n || pre_in.shape(1) != hc ||
        (norm_weight.dtype() != mx::bfloat16 && norm_weight.dtype() != mx::float32) ||
        norm_weight.ndim() != 1 || norm_weight.shape(0) != dim) {
        return {hc_mixes(h, hc_fn, hc_scale, hc_base, cfg, exact_lanes),
                hc_pre_norm(h, pre_in, norm_weight, cfg.norm_eps)};
    }

    const bool bf16_w = norm_weight.dtype() == mx::bfloat16;
    auto h_bf = mx::contiguous(h);
    auto fn_f32 = mx::contiguous(hc_fn.dtype() == mx::float32 ? hc_fn : mx::astype(hc_fn, mx::float32));
    auto sc_f32 = mx::contiguous(hc_scale.dtype() == mx::float32 ? hc_scale : mx::astype(hc_scale, mx::float32));
    auto bs_f32 = mx::contiguous(hc_base.dtype() == mx::float32 ? hc_base : mx::astype(hc_base, mx::float32));

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_hc_mixes_and_pre_norm",
        {"x", "hc_fn", "hc_scale", "hc_base", "pre_in", "weight", "n_tokens", "norm_eps", "hc_eps"},
        {"pre_out", "post_out", "comb_out", "x_out"},
        R"metal(
        const uint lid = thread_position_in_threadgroup.x;
        const uint simd_lid = thread_index_in_simdgroup;
        const uint simd_gid = simdgroup_index_in_threadgroup;
        const uint rt = threadgroup_position_in_grid.y;

        const uint n = uint(n_tokens);
        const uint t0 = rt * uint(ROWS_PER_TG);
        if (t0 >= n) return;
        const uint rows = min(uint(ROWS_PER_TG), n - t0);

        constexpr uint KSZ = uint(K_DIM);
        constexpr uint k4 = KSZ >> 2;
        constexpr uint DIM4 = uint(DIM) >> 2;
        const device packed_bfloat4* x4 = (const device packed_bfloat4*)x + size_t(t0) * k4;
        const device packed_float4* fn4 = (const device packed_float4*)hc_fn;

        threadgroup float local_sums[ROWS_PER_TG][32];
        threadgroup float pn_sums[32];
        threadgroup float pn_inv_rms;
        threadgroup float rsqrt_tg[ROWS_PER_TG];
        threadgroup float proj_tg[ROWS_PER_TG][24];
        threadgroup float partial[ROWS_PER_TG][24][8];

        {
            #pragma clang fp reassociate(off) contract(off)
            const uint col4 = lid;
            const bool has_tail = col4 + 1024u < DIM4;
            float4 w0, wt;
            if (BF16_W) {
                const device packed_bfloat4* w4 = (const device packed_bfloat4*)weight;
                w0 = float4(w4[col4]);
                if (has_tail) wt = float4(w4[col4 + 1024u]);
            } else {
                const uint col = col4 * 4u;
                w0 = float4(float(weight[col + 0u]), float(weight[col + 1u]),
                            float(weight[col + 2u]), float(weight[col + 3u]));
                if (has_tail) {
                    const uint tcol = (col4 + 1024u) * 4u;
                    wt = float4(float(weight[tcol + 0u]), float(weight[tcol + 1u]),
                                float(weight[tcol + 2u]), float(weight[tcol + 3u]));
                }
            }
            for (uint r_i = 0u; r_i < rows; ++r_i) {
                const size_t row = size_t(t0 + r_i);
                const float p0 = float(pre_in[row * 4u + 0u]);
                const float p1 = float(pre_in[row * 4u + 1u]);
                const float p2 = float(pre_in[row * 4u + 2u]);
                const float p3 = float(pre_in[row * 4u + 3u]);
                const device packed_bfloat4* h4 = x4 + size_t(r_i) * k4;
                float4 m = float4(0.0f);
                m += p0 * float4(h4[0u * DIM4 + col4]);
                m += p1 * float4(h4[1u * DIM4 + col4]);
                m += p2 * float4(h4[2u * DIM4 + col4]);
                m += p3 * float4(h4[3u * DIM4 + col4]);
                const float4 val = float4(bfloat4(m));
                float sum = 0.0f;
                sum += val.x * val.x;
                sum += val.y * val.y;
                sum += val.z * val.z;
                sum += val.w * val.w;
                float4 tval = float4(0.0f);
                if (has_tail) {
                    const uint tcol4 = col4 + 1024u;
                    float4 mt = float4(0.0f);
                    mt += p0 * float4(h4[0u * DIM4 + tcol4]);
                    mt += p1 * float4(h4[1u * DIM4 + tcol4]);
                    mt += p2 * float4(h4[2u * DIM4 + tcol4]);
                    mt += p3 * float4(h4[3u * DIM4 + tcol4]);
                    tval = float4(bfloat4(mt));
                    sum += tval.x * tval.x;
                    sum += tval.y * tval.y;
                    sum += tval.z * tval.z;
                    sum += tval.w * tval.w;
                }
                const float gsum = simd_sum(sum);
                if (simd_lid == 0u) pn_sums[simd_gid] = gsum;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_gid == 0u) {
                    const float rsum = simd_sum(pn_sums[simd_lid]);
                    if (simd_lid == 0u) {
                        pn_inv_rms = metal::precise::rsqrt(rsum * (1.0f / float(DIM)) + norm_eps);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                device packed_bfloat4* out4 = (device packed_bfloat4*)x_out + row * DIM4;
                out4[col4] = packed_bfloat4(bfloat4((val * pn_inv_rms) * w0));
                if (has_tail) {
                    out4[col4 + 1024u] = packed_bfloat4(bfloat4((tval * pn_inv_rms) * wt));
                }
            }
        }

        const float inv_k = 1.0f / float(KSZ);
        for (uint r_i = 0u; r_i < rows; ++r_i) {
            const device packed_bfloat4* xr4 = x4 + size_t(r_i) * k4;
            float acc = 0.0f;
            for (uint r = 0u; r < k4; r += 1024u) {
                const float4 xv = float4(xr4[r + lid]);
                acc += xv.x * xv.x;
                acc += xv.y * xv.y;
                acc += xv.z * xv.z;
                acc += xv.w * xv.w;
            }
            acc = simd_sum(acc);
            if (simd_lid == 0u) local_sums[r_i][simd_gid] = acc;
        }

        const uint cg = lid >> 8;
        const uint sub_lid = lid & 255u;
        const uint sub_sg = sub_lid >> 5;
        const uint c0 = cg * 6u;

        float acc[ROWS_PER_TG][6];
        #pragma unroll
        for (uint r_i = 0u; r_i < uint(ROWS_PER_TG); ++r_i) {
            #pragma unroll
            for (uint c_i = 0u; c_i < 6u; ++c_i) {
                acc[r_i][c_i] = 0.0f;
            }
        }

        if (rows == uint(ROWS_PER_TG)) {
            for (uint k = sub_lid; k < k4; k += 256u) {
                float4 w[6];
                #pragma unroll
                for (uint c_i = 0u; c_i < 6u; ++c_i) {
                    w[c_i] = float4(fn4[size_t(c0 + c_i) * k4 + k]);
                }
                #pragma unroll
                for (uint r_i = 0u; r_i < uint(ROWS_PER_TG); ++r_i) {
                    const float4 xv = float4(x4[size_t(r_i) * k4 + k]);
                    #pragma unroll
                    for (uint c_i = 0u; c_i < 6u; ++c_i) {
                        acc[r_i][c_i] += w[c_i].x * xv.x;
                        acc[r_i][c_i] += w[c_i].y * xv.y;
                        acc[r_i][c_i] += w[c_i].z * xv.z;
                        acc[r_i][c_i] += w[c_i].w * xv.w;
                    }
                }
            }
        } else {
            for (uint k = sub_lid; k < k4; k += 256u) {
                float4 w[6];
                #pragma unroll
                for (uint c_i = 0u; c_i < 6u; ++c_i) {
                    w[c_i] = float4(fn4[size_t(c0 + c_i) * k4 + k]);
                }
                for (uint r_i = 0u; r_i < rows; ++r_i) {
                    const float4 xv = float4(x4[size_t(r_i) * k4 + k]);
                    #pragma unroll
                    for (uint c_i = 0u; c_i < 6u; ++c_i) {
                        acc[r_i][c_i] += w[c_i].x * xv.x;
                        acc[r_i][c_i] += w[c_i].y * xv.y;
                        acc[r_i][c_i] += w[c_i].z * xv.z;
                        acc[r_i][c_i] += w[c_i].w * xv.w;
                    }
                }
            }
        }

        for (uint r_i = 0u; r_i < rows; ++r_i) {
            #pragma unroll
            for (uint c_i = 0u; c_i < 6u; ++c_i) {
                float rr = acc[r_i][c_i];
                for (ushort sn = 16; sn >= 1; sn >>= 1) {
                    rr += simd_shuffle_down(rr, sn);
                }
                if (simd_lid == 0u) partial[r_i][c0 + c_i][sub_sg] = rr;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_gid < rows) {
            const float total = simd_sum(local_sums[simd_gid][simd_lid]);
            if (simd_lid == 0u) {
                rsqrt_tg[simd_gid] = metal::precise::rsqrt(total * inv_k + norm_eps);
            }
            if (simd_lid < 24u) {
                float tot = partial[simd_gid][simd_lid][0];
                for (uint s = 1u; s < 8u; ++s) tot += partial[simd_gid][simd_lid][s];
                proj_tg[simd_gid][simd_lid] = tot;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_gid < rows && simd_lid < 16u) {
            #pragma clang fp reassociate(off) contract(off)
            const uint t = t0 + simd_gid;
            const ushort lane = simd_lid;
            const threadgroup float* m = proj_tg[simd_gid];
            const float rs = rsqrt_tg[simd_gid];
            const float eps = hc_eps;
            const ushort row = lane / 4u;
            const ushort col = lane % 4u;
            const ushort row_start = row * 4u;

            if (lane < 4u) {
                const float vp = (m[lane] * rs) * hc_scale[0] + hc_base[lane];
                pre_out[size_t(t) * 4u + lane] = (1.0f / (1.0f + exp(-vp))) + eps;
                const float vq = (m[lane + 4u] * rs) * hc_scale[1] + hc_base[lane + 4u];
                post_out[size_t(t) * 4u + lane] = 2.0f * (1.0f / (1.0f + exp(-vq)));
            }

            const ushort idx = lane + 8u;
            float v = (m[idx] * rs) * hc_scale[2] + hc_base[idx];
            float rmax = simd_shuffle(v, row_start);
            rmax = max(rmax, simd_shuffle(v, row_start + 1u));
            rmax = max(rmax, simd_shuffle(v, row_start + 2u));
            rmax = max(rmax, simd_shuffle(v, row_start + 3u));
            v = exp(v - rmax);
            v = v / sinkhorn_sum4(v, row_start, 1u) + eps;
            v /= sinkhorn_sum4(v, col, 4u) + eps;
            for (int it = 1; it < ITERS; ++it) {
                v /= sinkhorn_sum4(v, row_start, 1u) + eps;
                v /= sinkhorn_sum4(v, col, 4u) + eps;
            }
            comb_out[size_t(t) * 16u + lane] = v;
        }
        )metal",
        R"metal(
        inline float sinkhorn_sum4(float v, ushort first, ushort stride) {
            #pragma clang fp reassociate(off) contract(off)
            float sum = 0.0f;
            sum += simd_shuffle(v, first);
            sum += simd_shuffle(v, first + stride);
            sum += simd_shuffle(v, first + 2 * stride);
            sum += simd_shuffle(v, first + 3 * stride);
            return sum;
        }
        )metal");

    const int rows_per_tg = (n == 1) ? 1 : 4;
    const uint32_t num_rt = static_cast<uint32_t>((n + rows_per_tg - 1) / rows_per_tg);
    auto res = kernel(
        {h_bf, fn_f32, sc_f32, bs_f32, pre_in, norm_weight, Array(n, mx::int32),
         Array(cfg.norm_eps, mx::float32), Array(cfg.hc_eps, mx::float32)},
        {{n, hc}, {n, hc}, {n, hc, hc}, {n, dim}},
        {mx::float32, mx::float32, mx::float32, mx::bfloat16},
        {1024u, num_rt, 1u}, {1024u, 1u, 1u},
        {{"K_DIM", k_dim}, {"DIM", dim}, {"ROWS_PER_TG", rows_per_tg},
         {"ITERS", cfg.hc_sinkhorn_iters}, {"BF16_W", bf16_w}},
        std::nullopt, false, {});
    return {{res[0], res[1], res[2]}, res[3]};
}

inline Array hc_post_stock(const Array& x, const Array& residual, const Array& post, const Array& comb) {
    auto x_f32 = mx::astype(x, mx::float32);
    auto r_f32 = mx::astype(residual, mx::float32);
    auto term1 = mx::multiply(mx::expand_dims(post, -1), mx::expand_dims(x_f32, 1));
    auto term2 = mx::sum(mx::multiply(mx::expand_dims(comb, -1), mx::expand_dims(r_f32, 2)), 1);
    return mx::astype(mx::add(term1, term2), x.dtype());
}

inline Array hc_post(const Array& x, const Array& residual, const Array& post, const Array& comb) {
    using namespace dsv41_prefill_seg;
    if (x.ndim() != 2 || x.shape(1) != hc_post_dim || !hc_post_vector_input(x) ||
        !hc_post_vector_shape(x.shape(0), residual, post, comb)) {
        return hc_post_stock(x, residual, post, comb);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_hc_post_vector", {"x", "residual", "post", "comb"}, {"out"},
        R"metal(
        const uint d = thread_position_in_grid.x;
        const uint t = thread_position_in_grid.y;
        const auto x4 = (const device packed_bfloat4*)x;
        hc_post_store(float4(x4[size_t(t) * 1280u + d]), residual, post, comb, out, t, d);
        )metal", hc_post_vector_metal);
    const int n = x.shape(0);
    return kernel({x, residual, post, comb},
                  {{n, hc_post_streams, hc_post_dim}}, {mx::bfloat16},
                  {hc_post_dim / 4, n, 1}, {128, 1, 1}, {}, std::nullopt, false, {})[0];
}

inline Array swiglu_clamped(const Array& gate_raw, const Array& up_raw, float limit) {
    auto gate = mx::astype(gate_raw, mx::float32);
    auto up = mx::astype(up_raw, mx::float32);
    if (limit > 0.0f) {
        up = mx::clip(up, Array(-limit, mx::float32), Array(limit, mx::float32));
        gate = mx::minimum(gate, Array(limit, mx::float32));
    }
    return mx::multiply(mx::multiply(gate, mx::sigmoid(gate)), up);
}

inline Array swiglu_clamped_bf16(const Array& gate, const Array& up, float limit, mx::Dtype dtype) {
    const size_t size = gate.size();
    if (mx::default_device() != mx::Device::gpu || dtype != mx::bfloat16 ||
        gate.dtype() != mx::bfloat16 || up.dtype() != mx::bfloat16 || gate.shape() != up.shape() ||
        size < 8 || size % 4 != 0 || size / 4 > std::numeric_limits<int>::max()) {
        return mx::astype(swiglu_clamped(gate, up, limit), dtype);
    }
    // Match MLX's asymmetric clipping and FP32 Sigmoid before the BF16 cast.
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_swiglu_bf16", {"gate", "up", "limit"}, {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint i = thread_position_in_grid.x;
        const float4 g = float4(((const device packed_bfloat4*)gate)[i]);
        const float4 u = float4(((const device packed_bfloat4*)up)[i]);
        float4 act;
        for (uint lane = 0; lane < 4; ++lane) {
            float a = g[lane];
            float b = u[lane];
            if (limit > 0.0f) {
                if (!metal::isnan(a)) a = a < limit ? a : limit;
                if (!metal::isnan(b)) {
                    b = b > -limit ? b : -limit;
                    b = b < limit ? b : limit;
                }
            }
            const float y = 1.0f / (1.0f + metal::precise::exp(fabs(a)));
            const float sig = a < 0.0f ? y : 1.0f - y;
            act[lane] = (a * sig) * b;
        }
        ((device bfloat4*)out)[i] = bfloat4(act);
        )metal");
    const int vectors = static_cast<int>(size / 4);
    return kernel({gate, up, Array(limit, mx::float32)}, {gate.shape()}, {mx::bfloat16},
                  {vectors, 1, 1}, {std::min(256, vectors), 1, 1}, {}, std::nullopt, false, {})[0];
}

// GPU MoE gate selection (zero CPU sync, zero host copies).
struct GateSelection {
    Array indices;  // [N, topk] uint32 on GPU
    Array weights;  // [N, topk] float32 on GPU
};

// GPU Metal kernel: convert FP32 selection scores [N, E] to unique sortable uint64 keys [N, E]
// so mx::argpartition / mx::argsort breaks ties deterministically to smaller expert indices.
inline Array scores_to_sort_keys_gpu(const Array& scores) {
    const int rows = scores.shape(0);
    const int cols = scores.shape(1);
    const int total = rows * cols;
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_scores_to_keys",
        {"scores", "params"},
        {"keys"},
        R"metal(
        const uint gid = thread_position_in_grid.x;
        const uint total = uint(params[0]);
        const uint cols = uint(params[1]);
        if (gid >= total) return;
        const uint c = gid % cols;
        keys[gid] = dsv41_score_to_sort_key(scores[gid], c);
        )metal",
        quant::kQuantMetalHeader);
    std::array<int32_t, 2> pvals{total, cols};
    auto pbuf = mx::allocator::malloc(sizeof(pvals));
    std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
    return kernel({mx::contiguous(scores), Array(std::move(pbuf), {2}, mx::int32)},
                  {{rows, cols}}, {mx::uint64},
                  {((total + 127) / 128) * 128, 1, 1}, {128, 1, 1},
                  {}, std::nullopt, false, {})[0];
}

inline constexpr uint8_t kRouteRowDefault = 0;
inline constexpr uint8_t kRouteRowImage = 1;
inline constexpr uint8_t kRouteRowNonBos = 2;

// FP32 MoE routing of gate logits [N, E] as the stock MLX graph, matching official
// model.py:811-829. `row_kinds` holds one routing kind per row (0 = original bias,
// 1 = image bias_vl, 2 = non-BOS text bias_non_bos), or is empty when every row shares
// one bias (`all_non_bos` selects `bias_non_bos` when provided).
inline GateSelection moe_route_stock(const Array& logits,
                                     const std::vector<uint8_t>& row_kinds,
                                     const Weights& weights,
                                     const std::string& gate_prefix,
                                     const Config& cfg,
                                     const Array* bias_non_bos = nullptr,
                                     bool all_non_bos = false) {
    const int n = logits.shape(0);
    const int n_exp = cfg.moe_experts;
    const int topk = cfg.moe_topk;

    auto scaled = logits;
    if (cfg.gate_temp != 1.0f) {
        scaled = mx::divide(scaled, Array(cfg.gate_temp, mx::float32));
    }
    // PyTorch F.softplus(v, beta=1, threshold=20): v if v > 20 else log1p(exp(v)).
    auto sp = mx::where(mx::greater(scaled, Array(20.0f, mx::float32)),
                        scaled,
                        mx::log1p(mx::exp(mx::minimum(scaled, Array(20.0f, mx::float32)))));
    auto scores = mx::sqrt(sp);

    auto bias = mx::astype(weights.get(gate_prefix + ".bias"), mx::float32);
    bool has_image = false;
    bool has_non_bos = false;
    bool has_default = false;
    if (!row_kinds.empty()) {
        for (int i = 0; i < n; ++i) {
            const uint8_t kind = row_kinds[static_cast<size_t>(i)];
            if (kind == kRouteRowImage) {
                has_image = true;
            } else if (kind == kRouteRowNonBos && bias_non_bos != nullptr) {
                has_non_bos = true;
            } else {
                has_default = true;
            }
        }
    } else if (all_non_bos && bias_non_bos != nullptr) {
        has_non_bos = true;
    } else {
        has_default = true;
    }

    Array sel_scores(0.0f);
    if (!has_image && has_non_bos && !has_default) {
        auto non_bos = bias_non_bos->dtype() == mx::float32
                           ? *bias_non_bos
                           : mx::astype(*bias_non_bos, mx::float32);
        sel_scores = mx::add(scores, mx::expand_dims(non_bos, 0));
    } else if (!has_image && !has_non_bos) {
        sel_scores = mx::add(scores, mx::expand_dims(bias, 0));
    } else {
        auto eff_bias = mx::broadcast_to(mx::expand_dims(bias, 0), {n, n_exp});
        if (has_image) {
            auto mbuf = mx::allocator::malloc(static_cast<size_t>(n));
            auto* mp = static_cast<bool*>(mbuf.buffer().raw_ptr());
            for (int i = 0; i < n; ++i) {
                mp[i] = row_kinds[static_cast<size_t>(i)] == kRouteRowImage;
            }
            Array img_mask(std::move(mbuf), {n, 1}, mx::bool_);
            auto bias_vl = mx::astype(weights.get(gate_prefix + ".bias_vl"), mx::float32);
            eff_bias = mx::where(img_mask, mx::expand_dims(bias_vl, 0), eff_bias);
        }
        if (has_non_bos) {
            auto mbuf = mx::allocator::malloc(static_cast<size_t>(n));
            auto* mp = static_cast<bool*>(mbuf.buffer().raw_ptr());
            for (int i = 0; i < n; ++i) {
                mp[i] = row_kinds[static_cast<size_t>(i)] == kRouteRowNonBos;
            }
            Array non_bos_mask(std::move(mbuf), {n, 1}, mx::bool_);
            auto non_bos = bias_non_bos->dtype() == mx::float32
                               ? *bias_non_bos
                               : mx::astype(*bias_non_bos, mx::float32);
            eff_bias = mx::where(non_bos_mask, mx::expand_dims(non_bos, 0), eff_bias);
        }
        sel_scores = mx::add(scores, eff_bias);
    }

    auto keys = scores_to_sort_keys_gpu(sel_scores);
    Array top_idx(0);
    if (topk < n_exp) {
        auto part = mx::argpartition(keys, topk, -1);
        auto k_keys = mx::take_along_axis(keys, mx::slice(part, {0, 0}, {n, topk}), -1);
        auto ord = mx::argsort(k_keys, -1);
        top_idx = mx::take_along_axis(mx::slice(part, {0, 0}, {n, topk}), ord, -1);
    } else {
        top_idx = mx::argsort(keys, -1);
    }
    auto top_idx_u32 = mx::astype(top_idx, mx::uint32);
    auto raw_w = mx::take_along_axis(scores, top_idx, -1);  // [N, topk] f32
    if (cfg.norm_topk_prob && topk > 1) {
        auto denom = mx::add(mx::sum(raw_w, -1, true), Array(1e-20f, mx::float32));
        raw_w = mx::divide(raw_w, denom);
    }
    raw_w = mx::multiply(raw_w, Array(cfg.route_scale, mx::float32));
    return {top_idx_u32, raw_w};
}

// Largest expert count and top-k of the fused router: one simdgroup holds a row with at most
// 32 experts per thread, tracked in one 32-bit mask. A top-k of at most 32 also keeps the stock
// weight sum on MLX's small row reduction (rows of at most 64), which adds from left to right
// as the kernel does.
inline constexpr int kMoeRouteMaxExperts = 32 * 32;
inline constexpr int kMoeRouteMaxTopk = 32;

// FP32 MoE routing of gate logits [N, E] in one Metal kernel, 0 ULP against `moe_route_stock`.
// One simdgroup routes one row. Each thread scores the experts e = lane + 32 * s with the same
// operations as the stock graph, then the simdgroup takes the `topk` smallest unique sort keys
// in ascending order, which is the order argpartition and argsort give. Thread 0 sums the
// chosen scores from left to right as the stock row reduction does, normalizes and scales them.
inline GateSelection moe_route(const Array& logits,
                               const std::vector<uint8_t>& row_kinds,
                               const Weights& weights,
                               const std::string& gate_prefix,
                               const Config& cfg,
                               const Array* bias_non_bos = nullptr,
                               bool all_non_bos = false) {
    if (logits.ndim() != 2) {
        throw std::invalid_argument("DeepSeek MoE router needs 2-D logits");
    }
    const int n = logits.shape(0);
    const int n_exp = cfg.moe_experts;
    const int topk = cfg.moe_topk;
    if (logits.shape(1) != n_exp) {
        throw std::invalid_argument("DeepSeek MoE router needs one logit per expert");
    }
    if (!row_kinds.empty() && row_kinds.size() != static_cast<size_t>(n)) {
        throw std::invalid_argument("DeepSeek MoE router row kind mask has " + std::to_string(row_kinds.size()) +
                                    " rows for " + std::to_string(n) + " logits rows");
    }
    bool has_image = false;
    bool has_non_bos = false;
    bool has_default = false;
    if (!row_kinds.empty()) {
        for (int i = 0; i < n; ++i) {
            const uint8_t kind = row_kinds[static_cast<size_t>(i)];
            if (kind == kRouteRowImage) {
                has_image = true;
            } else if (kind == kRouteRowNonBos && bias_non_bos != nullptr) {
                has_non_bos = true;
            } else {
                has_default = true;
            }
        }
    } else if (all_non_bos && bias_non_bos != nullptr) {
        has_non_bos = true;
    } else {
        has_default = true;
    }
    if (has_image && !weights.has(gate_prefix + ".bias_vl")) {
        throw std::invalid_argument("DeepSeek multimodal MoE layer missing " + gate_prefix + ".bias_vl");
    }
    if (logits.dtype() != mx::float32 || n <= 0 ||
        n_exp > kMoeRouteMaxExperts || topk <= 0 || topk > n_exp || topk > kMoeRouteMaxTopk) {
        return moe_route_stock(logits, row_kinds, weights, gate_prefix, cfg, bias_non_bos, all_non_bos);
    }
    const bool uniform_non_bos = !has_image && has_non_bos && !has_default;
    const bool uniform_default = !has_image && !has_non_bos;
    const bool has_mask = !uniform_non_bos && !uniform_default;
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_moe_route",
        {"logits", "bias", "bias_vl", "bias_non_bos", "row_kinds", "params"},
        {"indices", "weights"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        constexpr uint SLOTS = (uint(E) + 31u) / 32u;
        const uint lane = thread_index_in_simdgroup;
        const uint row = thread_position_in_grid.y;
        const size_t base = size_t(row) * uint(E);
        const uint kind = HAS_MASK ? uint(row_kinds[row]) : 0u;
        float scores[SLOTS];
        ulong keys[SLOTS];
        for (uint s = 0u; s < SLOTS; ++s) {
            const uint e = s * 32u + lane;
            if (e >= uint(E)) {
                scores[s] = 0.0f;
                keys[s] = ~ulong(0);
                continue;
            }
            float v = logits[base + e];
            if (SCALE_TEMP) {
                v = v / params[0];
            }
            // Stock graph: where(v > 20, v, log1p(exp(minimum(v, 20)))) and sqrt.
            const float m = metal::isnan(v) ? v : (v < 20.0f ? v : 20.0f);
            const float ex = metal::precise::exp(m);
            const float xp1 = 1.0f + ex;
            float lp;
            if (xp1 == metal::numeric_limits<float>::infinity()) {
                lp = metal::numeric_limits<float>::infinity();
            } else if (xp1 == 1.0f) {
                lp = ex;
            } else {
                lp = ex * (metal::log(xp1) / (xp1 - 1.0f));
            }
            const float sp = (v > 20.0f) ? v : lp;
            const float sc = metal::precise::sqrt(sp);
            const float b = (kind == 2u) ? float(bias_non_bos[e])
                          : (kind == 1u) ? float(bias_vl[e])
                                         : float(bias[e]);
            scores[s] = sc;
            keys[s] = dsv41_score_to_sort_key(sc + b, e);
        }
        uint taken = 0u;
        float chosen[TOPK];
        for (uint k = 0u; k < uint(TOPK); ++k) {
            ulong best = ~ulong(0);
            for (uint s = 0u; s < SLOTS; ++s) {
                if (((taken >> s) & 1u) == 0u && keys[s] < best) {
                    best = keys[s];
                }
            }
            const uint hi = uint(best >> 32);
            const uint min_hi = simd_min(hi);
            const uint lo = (hi == min_hi) ? uint(best) : 0xFFFFFFFFu;
            const uint expert = simd_min(lo);
            const uint slot = expert / 32u;
            const uint owner = expert % 32u;
            if (lane == owner) {
                taken |= 1u << slot;
            }
            chosen[k] = simd_shuffle(scores[slot], ushort(owner));
            if (lane == 0u) {
                indices[size_t(row) * uint(TOPK) + k] = expert;
            }
        }
        if (lane != 0u) return;
        if (NORM && TOPK > 1) {
            float sum = 0.0f;
            for (uint k = 0u; k < uint(TOPK); ++k) {
                sum = chosen[k] + sum;
            }
            const float denom = sum + 1e-20f;
            for (uint k = 0u; k < uint(TOPK); ++k) {
                chosen[k] = chosen[k] / denom;
            }
        }
        for (uint k = 0u; k < uint(TOPK); ++k) {
            weights[size_t(row) * uint(TOPK) + k] = chosen[k] * params[1];
        }
        )metal",
        quant::kQuantMetalHeader);
    const auto& raw_bias = weights.get(gate_prefix + ".bias");
    const auto& primary_bias = uniform_non_bos ? *bias_non_bos : raw_bias;
    const auto& bias_vl = (has_mask && has_image) ? weights.get(gate_prefix + ".bias_vl") : primary_bias;
    const auto& non_bos_buf = (has_mask && has_non_bos) ? *bias_non_bos : primary_bias;
    const uint8_t text_row = 0;
    Array rows = has_mask ? Array(row_kinds.data(), {n}, mx::uint8) : Array(&text_row, {1}, mx::uint8);
    const std::array<float, 2> pvals{cfg.gate_temp, cfg.route_scale};
    const auto contiguous = [](const Array& a) {
        return a.status() != Array::unscheduled && a.flags().row_contiguous ? a : mx::contiguous(a);
    };
    auto out = kernel({contiguous(logits), contiguous(primary_bias), contiguous(bias_vl),
                       contiguous(non_bos_buf), rows, Array(pvals.data(), {2}, mx::float32)},
                      {{n, topk}, {n, topk}}, {mx::uint32, mx::float32},
                      {32, n, 1}, {32, 1, 1},
                      {{"E", n_exp}, {"TOPK", topk}, {"HAS_MASK", has_mask},
                       {"SCALE_TEMP", cfg.gate_temp != 1.0f}, {"NORM", cfg.norm_topk_prob}},
                      std::nullopt, false, {});
    return {std::move(out[0]), std::move(out[1])};
}

// Each SIMD group loads one expert's weights for four rows. Keep the FP32
// MLX GEMV order within each row: four chained FMAs per lane per 128 inputs,
// then shuffle-down offsets 16, 8, 4, 2 and 1.
inline Array moe_gate_four_row_logits(const Array& x, const Array& w) {
    constexpr int simd_width = 32;
    constexpr int experts_per_group = 4;
    constexpr int rows_per_group = 4;
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_moe_gate_four_row", {"x", "w"}, {"logits"},
        R"metal(
        #pragma clang fp reassociate(off)
        const uint lane = thread_index_in_simdgroup;
        const uint expert = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
        const uint row_group = threadgroup_position_in_grid.y;
        const uint row = row_group * 4u;
        const uint active = TAIL != 0 && row_group + 1u == threadgroups_per_grid.y ? uint(TAIL) : 4u;
        const size_t matrix_base = size_t(expert) * (K / 4);
        const auto input = (const device packed_bfloat4*)x + size_t(row) * (K / 4);
        float acc[4] = {};
        for (uint j = lane; j < K / 4; j += 32u) {
            const float4 weight = W_BF16
                ? float4(((const device packed_bfloat4*)w)[matrix_base + j])
                : float4(((const device packed_float4*)w)[matrix_base + j]);
            #pragma unroll
            for (uint r = 0; r < 4u; ++r) {
                if (r < active) {
                    const float4 v = float4(input[size_t(r) * (K / 4) + j]);
                    for (uint k = 0; k < 4u; ++k) {
                        acc[r] = metal::fma(v[k], weight[k], acc[r]);
                    }
                }
            }
        }
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            for (ushort delta = 16; delta != 0; delta >>= 1) {
                acc[r] += simd_shuffle_down(acc[r], delta);
            }
        }
        if (lane == 0u) {
            for (uint r = 0; r < active; ++r) {
                logits[size_t(row + r) * E + expert] = acc[r];
            }
        }
        )metal");
    const int rows = x.shape(0);
    const int experts = w.shape(0);
    return kernel({x, w}, {{rows, experts}}, {mx::float32},
                  {simd_width * experts, (rows + rows_per_group - 1) / rows_per_group, 1},
                  {simd_width * experts_per_group, 1, 1},
                  {{"K", x.shape(1)}, {"E", experts}, {"TAIL", rows % rows_per_group},
                   {"W_BF16", w.dtype() == mx::bfloat16}},
                  std::nullopt, false, {})[0];
}

inline Array moe_gate_cohort_logits(const Array& x,
                                    const std::vector<int>& lane_lengths,
                                    const Weights& weights,
                                    const std::string& gate_prefix,
                                    bool exact_lanes) {
    const int total_n = x.shape(0);
    // Exact decode reduces each row independently, including the rows of a draft.
    if (total_n > 0 && (exact_lanes || total_n == 1)) {
        if (mx::default_device() == mx::Device::gpu && x.dtype() == mx::bfloat16 && x.shape(1) == 5120) {
            // A dense transpose can send the stock projection to a different reduction tree.
            const bool row_contiguous = x.status() == Array::unscheduled
                ? std::string_view(x.primitive().name()) == "CustomKernel" : x.flags().row_contiguous;
            if (row_contiguous) {
                const auto& w = weights.get(gate_prefix + ".weight");
                const bool quantized = weights.has(gate_prefix + ".scales");
                const bool packed_rows = w.status() != Array::unscheduled && w.flags().row_contiguous;
                if (!quantized && packed_rows && w.dtype() == mx::bfloat16 &&
                    w.ndim() == 2 && w.shape(0) == 384 && w.shape(1) == 5120) {
                    return moe_gate_four_row_logits(x, w);
                }
                if (total_n >= 16 && (quantized || packed_rows)) {
                    const auto wt = linear_f32_weight_t(weights, gate_prefix);
                    if (wt.shape(0) == 5120 && wt.shape(1) == 384) {
                        return moe_gate_four_row_logits(x, mx::transpose(wt));
                    }
                    return linear_f32_rows(mx::astype(x, mx::float32), wt, true);
                }
            }
        }
        if (lane_lengths.size() == static_cast<size_t>(total_n) &&
            std::all_of(lane_lengths.begin(), lane_lengths.end(), [](int len) { return len == 1; })) {
            return linear_f32_quant_aware(x, weights, gate_prefix, exact_lanes);
        }
    }
    const auto wt = linear_f32_weight_t(weights, gate_prefix);
    const auto x_f32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    std::vector<Array> parts;
    int offset = 0;
    for (const int len : lane_lengths) {
        if (len <= 0) continue;
        const auto x_lane = lane_lengths.size() == 1 ? x_f32 :
            mx::slice(x_f32, {offset, 0}, {offset + len, x.shape(1)});
        parts.push_back(linear_f32_rows(x_lane, wt, exact_lanes));
        offset += len;
    }
    if (parts.empty()) {
        return mx::zeros({0, wt.shape(1)}, mx::float32);
    }
    return parts.size() == 1 ? parts[0] : mx::concatenate(parts, 0);
}

// MoE routing of a packed cohort: x [N, hidden] holds `lane_lengths` rows per lane.
// `lane_row_kinds[i]` carries 3-state routing kinds (0 = default bias, 1 = image bias_vl,
// 2 = non-BOS bias_non_bos) for lane i, or is null. When `all_non_bos` is true and every
// lane pointer is null, `moe_route` binds `bias_non_bos` directly without uploading a mask.
inline GateSelection moe_gate_cohort(const Array& x,
                                     const std::vector<int>& lane_lengths,
                                     const std::vector<const std::vector<uint8_t>*>& lane_row_kinds,
                                     const Weights& weights,
                                     const std::string& gate_prefix,
                                     const Config& cfg,
                                     bool exact_lanes,
                                     const Array* bias_non_bos = nullptr,
                                     bool all_non_bos = false) {
    const auto logits = moe_gate_cohort_logits(x, lane_lengths, weights, gate_prefix, exact_lanes);
    const int n = logits.shape(0);
    if (n == 0) {
        return {mx::zeros({0, cfg.moe_topk}, mx::uint32), mx::zeros({0, cfg.moe_topk}, mx::float32)};
    }
    std::vector<uint8_t> row_kinds;
    int offset = 0;
    for (size_t i = 0; i < lane_lengths.size(); ++i) {
        const int len = lane_lengths[i];
        if (len <= 0) continue;
        const auto* mask = lane_row_kinds[i];
        if (mask != nullptr && !mask->empty()) {
            row_kinds.resize(static_cast<size_t>(n), kRouteRowDefault);
            for (int t = 0; t < len && t < static_cast<int>(mask->size()); ++t) {
                row_kinds[static_cast<size_t>(offset + t)] = (*mask)[static_cast<size_t>(t)];
            }
        }
        offset += len;
    }
    return moe_route(logits, row_kinds, weights, gate_prefix, cfg, bias_non_bos,
                     row_kinds.empty() && all_non_bos);
}

inline Array moe_sum_routed_shared_stock(const Array& down, const Array& shared_out) {
    const int n = down.shape(0);
    const int topk = down.shape(1);
    const int dim = down.shape(2);
    auto down_f32 = mx::astype(down, mx::float32);
    Array y_acc = mx::zeros({n, dim}, mx::float32);
    for (int k = 0; k < topk; ++k) {
        auto dk = mx::squeeze(mx::slice(down_f32, {0, k, 0}, {n, k + 1, dim}), 1);
        y_acc = mx::add(y_acc, dk);
    }
    y_acc = mx::add(y_acc, mx::astype(shared_out, mx::float32));
    return mx::astype(y_acc, shared_out.dtype());
}

inline Array moe_sum_routed_shared(const Array& down, const Array& shared_out) {
    if (down.dtype() != mx::bfloat16 || shared_out.dtype() != mx::bfloat16 ||
        down.ndim() != 3 || shared_out.ndim() != 2 || down.shape(0) <= 0) {
        return moe_sum_routed_shared_stock(down, shared_out);
    }
    const int n = down.shape(0);
    const int topk = down.shape(1);
    const int dim = down.shape(2);
    if (shared_out.shape(0) != n || shared_out.shape(1) != dim) {
        return moe_sum_routed_shared_stock(down, shared_out);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_moe_sum",
        {"down", "shared_out"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint d = thread_position_in_grid.x;
        const uint t = thread_position_in_grid.y;
        if (d >= uint(DIM)) return;
        const size_t d_base = size_t(t) * uint(TOPK) * uint(DIM) + d;
        float acc = 0.0f;
        for (uint k = 0u; k < uint(TOPK); ++k) {
            acc += float(down[d_base + size_t(k) * uint(DIM)]);
        }
        acc += float(shared_out[size_t(t) * uint(DIM) + d]);
        out[size_t(t) * uint(DIM) + d] = bfloat(acc);
        )metal");
    const uint32_t gx = ((static_cast<uint32_t>(dim) + 255u) / 256u) * 256u;
    return kernel({mx::contiguous(down), mx::contiguous(shared_out)},
                  {{n, dim}}, {mx::bfloat16},
                  {gx, static_cast<uint32_t>(n), 1u}, {256u, 1u, 1u},
                  {{"TOPK", topk}, {"DIM", dim}},
                  std::nullopt, false, {})[0];
}

inline std::optional<Array> moe_sum_routed_shared_hc_post(
    const Array& down, const Array& shared_out, const Array& residual, const Array& post, const Array& comb) {
    using dsv41_prefill_seg::hc_post_streams;
    using dsv41_prefill_seg::hc_post_vector_input;
    if (mx::default_device() != mx::Device::gpu || down.ndim() != 3 ||
        down.dtype() != mx::bfloat16 || shared_out.dtype() != mx::bfloat16) {
        return std::nullopt;
    }
    const int n = down.shape(0);
    const int topk = down.shape(1);
    const int dim = down.shape(2);
    // MLX can bind inputs smaller than eight elements in constant space.
    if (n <= 0 || topk <= 0 || dim < 8 || dim % 4 != 0 ||
        shared_out.shape() != mx::Shape{n, dim} ||
        residual.shape() != mx::Shape{n, hc_post_streams, dim} ||
        post.shape() != mx::Shape{n, hc_post_streams} ||
        comb.shape() != mx::Shape{n, hc_post_streams, hc_post_streams} ||
        !hc_post_vector_input(residual) ||
        post.dtype() != mx::float32 || !post.flags().row_contiguous ||
        comb.dtype() != mx::float32 || !comb.flags().row_contiguous) {
        return std::nullopt;
    }

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_moe_sum_routed_shared_hc_post",
        {"down", "shared_out", "residual", "post", "comb"}, {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint d = thread_position_in_grid.x;
        const uint t = thread_position_in_grid.y;
        const size_t pos = size_t(t) * DIM4 + d;
        // BF16 views can start at any element.
        const auto down4 = (const device packed_bfloat4*)down;
        const auto shared4 = (const device packed_bfloat4*)shared_out;
        const auto r = (const device packed_bfloat4*)residual + size_t(t) * 4u * DIM4 + d;
        auto dest = (device packed_bfloat4*)out + size_t(t) * 4u * DIM4 + d;
        const size_t base = size_t(t) * TOPK * DIM4 + d;
        float4 sum = 0.0f;
        for (uint k = 0; k < uint(TOPK); ++k) {
            sum += float4(down4[base + size_t(k) * DIM4]);
        }
        sum += float4(shared4[pos]);
        // Keep the BF16 rounding of the two-dispatch path.
        const float4 x = float4(bfloat4(sum));
        const float4 r0 = float4(r[0]);
        const float4 r1 = float4(r[DIM4]);
        const float4 r2 = float4(r[2u * DIM4]);
        const float4 r3 = float4(r[3u * DIM4]);
        for (uint k = 0; k < 4u; ++k) {
            const size_t c = size_t(t) * 16u + k;
            float4 acc = 0.0f;
            acc += comb[c] * r0;
            acc += comb[c + 4u] * r1;
            acc += comb[c + 8u] * r2;
            acc += comb[c + 12u] * r3;
            dest[k * DIM4] = packed_bfloat4(bfloat4(post[size_t(t) * 4u + k] * x + acc));
        }
        )metal");
    return kernel({mx::contiguous(down), mx::contiguous(shared_out), residual, post, comb},
                  {{n, hc_post_streams, dim}}, {mx::bfloat16},
                  {dim / 4, n, 1}, {128, 1, 1}, {{"TOPK", topk}, {"DIM4", dim / 4}},
                  std::nullopt, false, {})[0];
}

// Read each sorted expert row in token order without copying the down tensor.
inline Array moe_sum_routed_shared_indexed(const Array& down, const Array& inv, const Array& shared_out) {
    if (down.dtype() == mx::bfloat16 && shared_out.dtype() == mx::bfloat16) {
        return dsv41_prefill_seg::indexed_sum(down, inv, shared_out);
    }
    const int n = shared_out.shape(0);
    const int dim = shared_out.shape(1);
    const int topk = inv.shape(0) / n;
    auto token_order = mx::reshape(mx::take(mx::squeeze(down, 1), inv, 0), {n, topk, dim});
    return moe_sum_routed_shared(token_order, shared_out);
}

// GPU Metal kernel: build row_map and inverse permutation for sorted MoE routing in one pass.
inline std::pair<Array, Array> moe_route_maps_gpu(const Array& order, int topk) {
    const int routes = order.shape(0);
    if (routes <= 0 || topk <= 0) {
        return {mx::floor_divide(order, Array(topk, mx::uint32)), mx::argsort(order)};
    }
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_moe_route_maps",
        {"order"},
        {"row_map", "inv"},
        R"metal(
        const uint i = thread_position_in_grid.x;
        if (i < uint(N)) {
            const uint o = order[i];
            row_map[i] = o / uint(K);
            inv[o] = i;
        }
        )metal");
    auto order_u32 = mx::contiguous(order.dtype() == mx::uint32 ? order : mx::astype(order, mx::uint32));
    const uint32_t gx = static_cast<uint32_t>(((routes + 255) / 256) * 256);
    auto out = kernel({order_u32}, {{routes}, {routes}}, {mx::uint32, mx::uint32},
                      {gx, 1u, 1u}, {256u, 1u, 1u},
                      {{"N", routes}, {"K", topk}},
                      std::nullopt, false, {});
    return {std::move(out[0]), std::move(out[1])};
}

inline GateSelection sort_moe_routes(const GateSelection& sel) {
    const auto order = mx::argsort(sel.indices, -1);
    return {mx::take_along_axis(sel.indices, order, -1),
            mx::take_along_axis(sel.weights, order, -1)};
}

struct SegRouteMaps {
    Array row_map, inv, w_sorted;
    glm_prefill_moe::Tiles tiles;
};

inline SegRouteMaps seg_route_maps_stock(const GateSelection& sel, int experts) {
    const auto sorted = sort_moe_routes(sel);
    const auto flat_idx = mx::reshape(sorted.indices, {-1});
    const auto order = mx::argsort(flat_idx);
    const auto ids = mx::take(flat_idx, order, 0);
    auto [row_map, inv] = moe_route_maps_gpu(order, sel.indices.shape(1));
    auto w_sorted = mx::take(mx::reshape(sorted.weights, {-1}), order, 0);
    auto tiles = glm_prefill_moe::scan_tiles(mx::contiguous(mx::astype(ids, mx::uint32), false),
                                             experts, dsv41_prefill_seg::plan_for());
    return {std::move(row_map), std::move(inv), std::move(w_sorted), std::move(tiles)};
}

inline constexpr int kSegRouteMaxRows = 64;
inline constexpr int kSegRouteTopk = 6;
inline thread_local uint64_t seg_route_maps_single_tg_calls = 0;

// One group builds the expert-major schedule. Each router row has distinct
// experts, so one bit per token row records all routes to an expert.
inline SegRouteMaps seg_route_maps_single_tg(const GateSelection& sel, int experts) {
    constexpr auto plan = dsv41_prefill_seg::plan_for();
    static_assert(plan.bm > 0 && (plan.bm % 32) == 0 && kSegRouteMaxRows <= 64);
    const int rows = sel.indices.shape(0);
    const int words = (rows <= 32) ? 1 : 2;
    const int threads = (words == 1) ? 256 : kSegRouteMaxRows * kSegRouteTopk;
    const int routes = rows * kSegRouteTopk;
    const int max_tiles = (routes + plan.bm - 1) / plan.bm + std::min(experts, routes);
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_seg_route_maps", {"ids", "weight_bits", "routes"},
        {"row_map", "inv", "sorted_bits", "tiles", "count"},
        R"metal(
        constexpr uint experts_per_thread = (uint(E) + uint(THREADS) - 1) / uint(THREADS);
        threadgroup atomic_uint tokens[WORDS][E];
        threadgroup uint route_start[E];
        threadgroup uint simd_totals[THREADS / 32];
        const uint lid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint first = lid * experts_per_thread;
        for (uint j = 0; j < experts_per_thread && first + j < uint(E); ++j) {
            #pragma unroll
            for (uint word = 0; word < uint(WORDS); ++word) {
                atomic_store_explicit(&tokens[word][first + j], 0u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint expert = 0u;
        const uint token = lid / uint(K);
        const uint word = (WORDS == 1) ? 0u : (token >> 5);
        const uint token_bit = 1u << (token & 31u);
        if (lid < routes) {
            expert = ids[lid];
            atomic_fetch_or_explicit(&tokens[word][expert], token_bit, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Both totals fit in 16 bits. Scan routes and nonempty experts together.
        uint sizes[experts_per_thread];
        uint total = 0u;
        for (uint j = 0; j < experts_per_thread; ++j) {
            const uint e = first + j;
            uint size = 0u;
            if (e < uint(E)) {
                #pragma unroll
                for (uint w = 0; w < uint(WORDS); ++w) {
                    size += popcount(atomic_load_explicit(&tokens[w][e], memory_order_relaxed));
                }
            }
            const uint nt = (size + uint(BM) - 1u) / uint(BM);
            sizes[j] = size + (nt << 16);
            total += sizes[j];
        }
        uint prefix = simd_prefix_exclusive_sum(total);
        if (lane == 31u) {
            simd_totals[sg] = prefix + total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0; s < sg; ++s) {
            prefix += simd_totals[s];
        }
        for (uint j = 0; j < experts_per_thread; ++j) {
            if (sizes[j] != 0u) {
                const uint e = first + j;
                const uint start = prefix & 0xffffu;
                const uint cnt = sizes[j] & 0xffffu;
                const uint nt = sizes[j] >> 16;
                const uint tile_base = prefix >> 16;
                route_start[e] = start;
                for (uint t = 0u; t < nt; ++t) {
                    *((device uint4*)tiles + tile_base + t) =
                        uint4(start + t * uint(BM), e, min(uint(BM), cnt - t * uint(BM)), 0u);
                }
                prefix += sizes[j];
            }
        }
        if (lid == uint(THREADS) - 1u) {
            count[0] = prefix >> 16;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid < routes) {
            const uint mask = atomic_load_explicit(&tokens[word][expert], memory_order_relaxed);
            uint slot = route_start[expert] + popcount(mask & (token_bit - 1u));
            if (word != 0u) {
                slot += popcount(atomic_load_explicit(&tokens[0][expert], memory_order_relaxed));
            }
            uint rank = 0u;
            for (uint k = 0; k < uint(K); ++k) {
                rank += uint(ids[token * uint(K) + k] < expert);
            }
            row_map[slot] = token;
            inv[token * uint(K) + rank] = slot;
            sorted_bits[slot] = weight_bits[lid];
        }
        )metal");
    auto out = kernel(
        {sel.indices, mx::view(sel.weights, mx::uint32), Array(uint32_t(routes))},
        {{routes}, {routes}, {routes}, {max_tiles * 4}, {1}},
        {mx::uint32, mx::uint32, mx::uint32, mx::uint32, mx::uint32},
        {threads, 1, 1}, {threads, 1, 1},
        {{"E", experts}, {"K", kSegRouteTopk}, {"THREADS", threads}, {"WORDS", words}, {"BM", plan.bm}},
        std::nullopt, false, {});
    ++seg_route_maps_single_tg_calls;
    return {std::move(out[0]), std::move(out[1]), mx::view(out[2], mx::float32),
            {std::move(out[3]), std::move(out[4]), max_tiles, plan}};
}

// GPU Metal kernel: fused clamped SwiGLU * route_weight -> BF16 (avoids 4 FP32 intermediates).
inline Array swiglu_clamped_weighted_bf16_gpu(const Array& gate_raw,
                                              const Array& up_raw,
                                              const Array& route_w,
                                              float limit) {
    if (gate_raw.dtype() != mx::bfloat16 || up_raw.dtype() != mx::bfloat16 ||
        route_w.dtype() != mx::float32 || gate_raw.ndim() != 3 || up_raw.ndim() != 3 ||
        gate_raw.shape(1) != 1 || gate_raw.shape(0) <= 0) {
        auto act = swiglu_clamped(gate_raw, up_raw, limit);
        return mx::astype(mx::multiply(act, mx::expand_dims(mx::expand_dims(route_w, -1), -1)),
                          gate_raw.dtype());
    }
    const int routes = gate_raw.shape(0);
    const int inter = gate_raw.shape(2);
    const size_t total_elems = static_cast<size_t>(routes) * static_cast<size_t>(inter);
    if (total_elems > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        auto act = swiglu_clamped(gate_raw, up_raw, limit);
        return mx::astype(mx::multiply(act, mx::expand_dims(mx::expand_dims(route_w, -1), -1)),
                          gate_raw.dtype());
    }
    return dsv41_prefill_seg::stock_activation(gate_raw, up_raw, route_w, limit);
}

// Inputs of the routed experts captured for calibration Hessians. A forward that receives
// one fills it and otherwise computes exactly what it computes without it. `pass_a_only`
// stops the block after the weighted activations: the routed w2, the shared experts and
// hc_post are skipped and the block returns its input. Taps need the sorted prefill path
// (non-exact lanes of at least 64 rows), where the weighted activations exist as one array.
struct HessianTap {
    bool pass_a_only = false;
    std::optional<Array> x_ffn;         // BF16 [N, hidden], the router and w1/w3 input
    std::optional<Array> indices;       // [N, top_k] routed expert of each token
    std::optional<Array> route_weights; // FP32 [N, top_k] routing weight of each of those
    std::optional<Array> weighted_act;  // BF16 [N * top_k, inter], the w2 input in expert order
    std::optional<Array> expert_ids;    // [N * top_k] expert of each weighted_act row, ascending
};

// Pure GPU MoE FFN across a packed cohort (shared weights across W lanes, lazy execution).
// Sort routed experts by ascending expert id, apply FP32 routing weights before BF16 cast and w2,
// accumulate routed experts sequentially in FP32, then add shared_experts output last.
inline thread_local uint64_t verify_nax_seg_calls = 0;

struct HcPostInput {
    const Array& residual;
    const Array& post;
    const Array& comb;
};

inline Array moe_forward_routed(const Array& x,
                                const GateSelection& sel,
                                const Weights& weights,
                                const std::string& ffn_prefix,
                                const Config& cfg,
                                bool exact_lanes,
                                int min_lane_len = -1,
                                HessianTap* tap = nullptr,
                                bool verify_nax = false,
                                const HcPostInput* hc = nullptr,
                                bool exact_trellis = false,
                                bool trellis_nax = false) {
    const std::string ep = ffn_prefix + ".experts";
    const auto* te = weights.trellis_experts(ep);
    const int n = x.shape(0);
    const int eff_min_lane = (min_lane_len >= 0) ? min_lane_len : n;
    const int topk = sel.indices.shape(1);
    const int dim = x.shape(1);
    const bool can_verify_nax = verify_nax && mx::default_device() == mx::Device::gpu &&
        mx::metal::is_nax_available();
    const bool use_verify_nax = can_verify_nax && n >= kVerifyNaxMinRows;

    // A rotated bank (`omlx_oqh`) reads its inputs in the rotated basis: w1 and w3 rotate x
    // once before the gather, and w2 rotates the weighted BF16 activations at the same point
    // on every path. The router and the shared experts read x.
    const auto* rotation = te ? nullptr : weights.rotation(ep);
    const auto rotate = [&](const std::shared_ptr<const oqh::Mask>& mask) {
        return mask ? oqh::fwht(x, *mask) : x;
    };
    const Array x_w1 = rotation ? rotate(rotation->gate) : x;
    const bool one_input = !rotation || rotation->gate == rotation->up;
    const Array x_w3 = one_input ? x_w1 : rotate(rotation->up);
    const oqh::Mask* down_rotation = rotation ? rotation->down.get() : nullptr;
    const auto rotate_down = [&](const Array& weighted) {
        return down_rotation ? oqh::fwht(weighted, *down_rotation) : weighted;
    };
    Array down(0.0f);
    std::optional<Array> down_inverse;
    if (te) {
        if (tap) throw std::invalid_argument("Hessian taps do not support trellis expert banks");
        down = trellis_moe::forward_routed(
            *te, x, sel.indices, sel.weights, cfg.swiglu_limit, exact_lanes || exact_trellis, verify_nax);
        profile_eval(ProfilePhase::moe_w2, down);
    } else if (!exact_lanes && eff_min_lane >= 64) {
        // Group routes by expert for the sorted prefill projections. Small lanes
        // keep the unsorted path so a cohort cannot change their reduction.
        const auto [sorted_idx, sorted_w] = sort_moe_routes(sel);
        const int num_experts =
            weights.has(ep + ".w1.weight") && weights.get(ep + ".w1.weight").ndim() == 3
                ? weights.get(ep + ".w1.weight").shape(0)
                : 0;
        const bool seg_req = dsv41_prefill_seg::requested();
        Array ids(0.0f);
        Array row_map(0.0f);
        Array inv(0.0f);
        Array w_sorted(0.0f);
        if (auto counted = (seg_req && !tap && num_experts > 0)
                ? glm_prefill_moe::route_maps_weighted(sorted_idx, sorted_w, num_experts)
                : std::nullopt) {
            ids = std::move(counted->sorted_ids);
            row_map = std::move(counted->row_map);
            inv = std::move(counted->inverse);
            w_sorted = std::move(counted->w_sorted);
        } else {
            auto flat_idx = mx::reshape(sorted_idx, {-1});
            auto order = mx::argsort(flat_idx);
            ids = mx::take(flat_idx, order, 0);
            std::tie(row_map, inv) = moe_route_maps_gpu(order, topk);
            w_sorted = mx::take(mx::reshape(sorted_w, {-1}), order, 0);
        }
        const bool eligible = one_input && !tap && x_w1.dtype() == mx::bfloat16 &&
                              w_sorted.dtype() == mx::float32 && seg_req;
        auto banks = eligible ? dsv41_prefill_seg::banks(weights, ep, dim, cfg.swiglu_limit) : std::nullopt;
        std::optional<Array> act;
        std::optional<glm_prefill_moe::Tiles> gate_tiles;
        if (banks && dsv41_prefill_seg::stock_uses_sorted_qmm(ids.shape(0), banks->shape.experts)) {
            const auto plan = dsv41_prefill_seg::plan_for(ids.shape(0), banks->shape.experts);
            if (dsv41_prefill_seg::verdicts().find(dsv41_prefill_seg::key(plan, banks->shape)).value_or(false)) {
                profile_eval(ProfilePhase::moe_take, ids, inv, row_map, w_sorted);
                auto [projected, tiles] = dsv41_prefill_seg::project_with_tiles(
                    x_w1, ids, row_map, w_sorted, *banks, plan);
                act = std::move(projected);
                gate_tiles = std::move(tiles);
            }
        }
        const bool indexed = act.has_value();
        if (!act) {
            // With lhs_indices MLX would dispatch a row-by-row quantized matvec.
            auto x_sorted = mx::expand_dims(mx::take(x_w1, row_map, 0), 1);
            auto x_sorted_w3 = one_input ? x_sorted : mx::expand_dims(mx::take(x_w3, row_map, 0), 1);
            auto g = weights.expert(x_sorted, ids, ep + ".w1", true);
            auto u = weights.expert(x_sorted_w3, ids, ep + ".w3", true);
            profile_eval(ProfilePhase::moe_take, ids, inv, x_sorted, x_sorted_w3, w_sorted);
            act = swiglu_clamped_weighted_bf16_gpu(g, u, w_sorted, cfg.swiglu_limit);
        }
        auto weighted_act = rotate_down(*act);
        profile_eval(ProfilePhase::moe_w13, weighted_act);
        if (tap) {
            tap->weighted_act = mx::reshape(weighted_act, {n * topk, weighted_act.shape(-1)});
            tap->expert_ids = ids;
            if (tap->pass_a_only) {
                return x;
            }
        }
        Array down_sorted(0.0f);
        bool used_seg_down = false;
        const auto down_plan = gate_tiles
            ? gate_tiles->plan
            : dsv41_prefill_seg::plan_for(ids.shape(0), num_experts);
        if (!tap && seg_req && weighted_act.dtype() == mx::bfloat16 && num_experts > 0 &&
            dsv41_prefill_seg::stock_uses_sorted_qmm(ids.shape(0), num_experts) &&
            ids.shape(0) <= down_plan.bm * num_experts) {
            const int inner = weighted_act.shape(-1);
            if (auto down_b = dsv41_prefill_seg::down_bank(weights, ep, dim, num_experts, inner, true)) {
                const dsv41_prefill_seg::DownShape dshape{dim, inner, num_experts, down_b->second};
                if (dsv41_prefill_seg::down_verdicts().find(
                        dsv41_prefill_seg::down_key(down_plan, dshape)).value_or(false)) {
                    if (!gate_tiles) {
                        const auto sorted_ids = mx::contiguous(mx::astype(ids, mx::uint32), false);
                        gate_tiles = glm_prefill_moe::scan_tiles(sorted_ids, num_experts, down_plan);
                    }
                    down_sorted = glm_prefill_moe::seg_down(
                        weighted_act, down_b->first, *gate_tiles, dsv41_prefill_seg::group, down_b->second);
                    ++dsv41_prefill_seg::down_calls;
                    used_seg_down = true;
                }
            }
        }
        if (!used_seg_down) {
            down_sorted = weights.expert(weighted_act, ids, ep + ".w2", true);
        }
        profile_eval(ProfilePhase::moe_w2, down_sorted);
        if (indexed) {
            down = std::move(down_sorted);
            down_inverse = std::move(inv);
        } else {
            down = mx::reshape(mx::take(mx::squeeze(down_sorted, 1), inv, 0), {n, topk, dim});
            profile_eval(ProfilePhase::moe_take, down);
        }
    } else if (tap) {
        throw std::invalid_argument("Hessian taps need the sorted prefill path");
    } else {
        bool routed_seg_nax = false;
        if (use_verify_nax && one_input && x_w1.dtype() == mx::bfloat16 && sel.weights.dtype() == mx::float32) {
            if (auto banks = dsv41_prefill_seg::banks(weights, ep, dim, cfg.swiglu_limit)) {
                if (auto down_b = dsv41_prefill_seg::down_bank(weights, ep, dim,
                                                               banks->shape.experts, banks->shape.inner)) {
                    const int experts = banks->shape.experts;
                    // VESPERFORGE_DSV41_SEG_ROUTE_MAPS=0 selects the argsort and tile scan.
                    const bool single_tg = n <= kSegRouteMaxRows && topk == kSegRouteTopk &&
                        experts <= kMoeRouteMaxExperts && sel.indices.dtype() == mx::uint32 &&
                        glm_prefill_moe::env_flag("VESPERFORGE_DSV41_SEG_ROUTE_MAPS", true);
                    auto [row_map, inv, w_sorted, tiles] = single_tg ?
                        seg_route_maps_single_tg(sel, experts) : seg_route_maps_stock(sel, experts);
                    profile_eval(ProfilePhase::moe_take, tiles.tiles, tiles.count, inv, row_map, w_sorted);
                    auto act = dsv41_prefill_seg::gate_up(
                        x_w1, banks->gate, banks->up, row_map, w_sorted, tiles,
                        banks->shape.bits, banks->shape.limit);
                    auto weighted_act = rotate_down(act);
                    profile_eval(ProfilePhase::moe_w13, weighted_act);
                    down = glm_prefill_moe::seg_down(
                        weighted_act, down_b->first, tiles, dsv41_prefill_seg::group, down_b->second);
                    profile_eval(ProfilePhase::moe_w2, down);
                    down_inverse = std::move(inv);
                    ++verify_nax_seg_calls;
                    routed_seg_nax = true;
                }
            }
        }
        if (!routed_seg_nax) {
            const auto [sorted_idx, sorted_w] = sort_moe_routes(sel);
            auto fused = one_input ?
                moe_fused::project_routed(x_w1, sorted_idx, sorted_w, weights, ep, cfg.swiglu_limit, down_rotation)
                : std::nullopt;
            if (fused) {
                down = std::move(*fused);
            } else {
                auto x_exp = mx::expand_dims(mx::expand_dims(x_w1, 1), 2);
                auto x_exp_w3 = one_input ? x_exp : mx::expand_dims(mx::expand_dims(x_w3, 1), 2);
                profile_eval(ProfilePhase::moe_take, sorted_idx, sorted_w, x_exp, x_exp_w3);
                auto g = weights.expert(x_exp, sorted_idx, ep + ".w1");
                auto u = weights.expert(x_exp_w3, sorted_idx, ep + ".w3");
                auto act = swiglu_clamped(g, u, cfg.swiglu_limit);
                auto weighted_act = mx::multiply(act, mx::expand_dims(mx::expand_dims(sorted_w, -1), -1));
                auto weighted = rotate_down(mx::astype(weighted_act, x.dtype()));
                profile_eval(ProfilePhase::moe_w13, weighted);
                down = mx::squeeze(weights.expert(weighted, sorted_idx, ep + ".w2"), 2);
                profile_eval(ProfilePhase::moe_w2, down);
            }
        }
    }

    const std::string sp = ffn_prefix + ".shared_experts";
    const std::string w1 = sp + ".w1";
    const std::string w3 = sp + ".w3";
    const bool narrow_nax_w13 = can_verify_nax && !use_verify_nax &&
        narrow_verify_nax_supported(weights, x, w1) && narrow_verify_nax_supported(weights, x, w3) &&
        weights.quant(w1).bits == weights.quant(w3).bits;
    const bool shared_trellis_nax = trellis_nax || verify_nax;
    auto sh_act = shared_ffn::project_shared_w13_swiglu(
        weights, x, sp, cfg.swiglu_limit, exact_lanes, use_verify_nax || narrow_nax_w13);
    if (!sh_act) {
        const auto shared_gate_up = [&](const std::string& key) {
            return narrow_nax_w13 ? narrow_verify_nax_project(weights, x, key)
                                  : decode_linear(weights, x, key, exact_lanes, use_verify_nax,
                                                  exact_trellis, shared_trellis_nax);
        };
        sh_act = swiglu_clamped_bf16(shared_gate_up(w1), shared_gate_up(w3),
                                     cfg.swiglu_limit, x.dtype());
    }
    auto shared_out = decode_linear(weights, *sh_act, sp + ".w2", exact_lanes, can_verify_nax,
                                    exact_trellis, shared_trellis_nax);
    profile_eval(ProfilePhase::moe_shared, shared_out);
    if (hc) {
        auto out = down_inverse
            ? dsv41_prefill_seg::indexed_sum_hc_post(
                  down, *down_inverse, shared_out, hc->residual, hc->post, hc->comb)
            : moe_sum_routed_shared_hc_post(down, shared_out, hc->residual, hc->post, hc->comb);
        if (out) {
            return *out;
        }
    }
    auto ffn_out = down_inverse ? moe_sum_routed_shared_indexed(down, *down_inverse, shared_out)
                                : moe_sum_routed_shared(down, shared_out);
    return hc ? hc_post(ffn_out, hc->residual, hc->post, hc->comb) : ffn_out;
}

inline std::pair<Array, Array> block_ffn_cohort(const Array& h,
                                                const Array& attn_pre,
                                                const std::vector<int>& lane_lengths,
                                                const std::vector<const std::vector<uint8_t>*>& lane_row_kinds,
                                                const Weights& weights,
                                                const std::string& lp,
                                                const Config& cfg,
                                                bool exact_lanes,
                                                HessianTap* tap = nullptr,
                                                bool verify_nax = false,
                                                bool exact_trellis = false,
                                                bool trellis_nax = false,
                                                const Array* bias_non_bos = nullptr,
                                                bool all_non_bos = false) {
    auto [ffn_mix, x_ffn] = hc_mixes_and_pre_norm(
        h, weights.get(lp + ".hc_ffn_fn"),
        weights.get(lp + ".hc_ffn_scale"),
        weights.get(lp + ".hc_ffn_base"),
        attn_pre, weights.get(lp + ".ffn_norm.weight"), cfg, exact_lanes);

    profile_materialize(x_ffn, ffn_mix.pre, ffn_mix.post, ffn_mix.comb);
    auto combined = moe_gate_cohort(x_ffn, lane_lengths, lane_row_kinds, weights,
                                    lp + ".ffn.gate", cfg, exact_lanes, bias_non_bos, all_non_bos);
    profile_eval(ProfilePhase::moe_router, combined.indices, combined.weights);
    if (auto* profile = active_profile) profile->routed_experts(combined.indices, cfg.moe_experts);
    int min_lane_len = std::numeric_limits<int>::max();
    for (int len : lane_lengths) {
        if (len > 0 && len < min_lane_len) min_lane_len = len;
    }
    if (min_lane_len == std::numeric_limits<int>::max()) min_lane_len = 0;
    if (tap) {
        tap->x_ffn = x_ffn;
        tap->indices = combined.indices;
        tap->route_weights = combined.weights;
    }
    const HcPostInput post{h, ffn_mix.post, ffn_mix.comb};
    auto h_next = moe_forward_routed(x_ffn, combined, weights, lp + ".ffn", cfg, exact_lanes,
                                    min_lane_len, tap, verify_nax, (tap && tap->pass_a_only) ? nullptr : &post,
                                    exact_trellis, trellis_nax);
    if (tap && tap->pass_a_only) {
        return {h, ffn_mix.pre};
    }
    profile_materialize(h_next);
    return {h_next, ffn_mix.pre};
}

}  // namespace vf::dsv41
