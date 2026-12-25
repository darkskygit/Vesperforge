#pragma once

// Inkling-2 DSpark 3-layer draft model and rank-256 Markov RNN head.
// Uses RoPE (theta = 1e6), Pre-RoPE SWA-1024 (L0, L2) and SWA-16384 (L1),
// Split-K BF16 non-causal attention (zero FP32 KV copy or GQA broadcast),
// zero-sync GPU Markov RNN loop, and 2-pass monotonic fused fold_w argmax kernel.

#include "inkling2_attention.hpp"
#include "inkling2_fused.hpp"
#include "inkling2_load.hpp"
#include "precision.hpp"

#include <mlx/config.h>
#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vf::inkling2 {

// Set VESPERFORGE_INKLING2_MTP_FUSE=0 to disable fused MTP context norm, dual KV projection
// and cross-lane batching in A/B runs.
inline bool mtp_fuse_enabled() {
    const char* env = std::getenv("VESPERFORGE_INKLING2_MTP_FUSE");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline thread_local uint64_t mtp_fuse4_rms_norm_calls = 0;
inline thread_local uint64_t mtp_dual_kv_proj_calls = 0;
inline thread_local uint64_t mtp_prefill_pruned_chunks = 0;
inline thread_local uint64_t cross_pass_q_cache_hits = 0;

struct MtpDraftResult {
    std::vector<int32_t> draft_tokens;  // length block_size - 1
    Array base_logits;                  // [block_size - 1, unpadded_vocab_size] F32

    MtpDraftResult() : base_logits(Array(0.0f)) {}
};

struct MtpVerifyResult {
    std::vector<int32_t> argmax;
    std::vector<int32_t> emitted;
    int accepted_drafts = 0;
    int kept_inputs = 0;
};

// Apply standard half-split RoPE to [T, H, D] BF16 at positions start_pos..start_pos+T-1.
inline Array mtp_apply_rope(const Array& x, int start_pos, float rope_theta) {
    const int head_dim = x.shape(2);
    // mx::fast::rope expects [B, H, T, D].
    Array xt = mx::expand_dims(mx::transpose(x, {1, 0, 2}), 0);
    Array rot = mx::fast::rope(xt, head_dim, false, rope_theta, 1.0f, start_pos);
    return mx::transpose(mx::squeeze(rot, 0), {1, 0, 2});
}

// Rotate a unit vector in each half-split plane to get the stock FP32 coefficients.
inline Array mtp_rope_coefficients(int rows, int head_dim, int offset, float theta) {
    const mx::Shape half{1, 1, head_dim / 2};
    const auto basis = mx::concatenate(
        {mx::ones(half, mx::float32), mx::zeros(half, mx::float32)}, 2);
    return mtp_apply_rope(mx::broadcast_to(basis, {rows, 1, head_dim}), offset, theta);
}

inline Array mtp_context_attention(const Array& q, const Array& k, const Array& v,
                                   const SwaRingKvCache& ring, int block_pos, float theta) {
    const int end = ring.length();
    const int begin = std::max(0, end - ring.window_size());
    // Keep the original RoPE coordinates through the draft's long window.
    const int origin = block_pos <= kMtpLongWindow ? 0 : begin;
    const int offset = block_pos - origin;
    const int head_dim = ring.head_dim();
    const Array coeff = end == begin ? mx::zeros({0, 1, head_dim}, mx::float32)
                                    : mtp_rope_coefficients(end - begin, head_dim, begin - origin, theta);
    return inkling2_mtp_attention_ring(
        mtp_apply_rope(q, offset, theta), mtp_apply_rope(k, offset, theta), v, ring, coeff, begin);
}

// Fused 4-tap FP32 weighted sum + RMSNorm v2 -> BF16 for one MTP layer.
// Uses packed_bfloat4 loads/stores and a 2D grid for 1M-row safety.
inline Array mtp_fuse4_rms_norm_metal(const Array& h0,
                                      const Array& h1,
                                      const Array& h2,
                                      const Array& h3,
                                      const float* alpha4,
                                      const Array& weight,
                                      float eps) {
    const auto stock = [&]() -> Array {
        Array mixed = mx::astype(h0, mx::float32) * Array(alpha4[0], mx::float32);
        mixed = mixed + mx::astype(h1, mx::float32) * Array(alpha4[1], mx::float32);
        mixed = mixed + mx::astype(h2, mx::float32) * Array(alpha4[2], mx::float32);
        mixed = mixed + mx::astype(h3, mx::float32) * Array(alpha4[3], mx::float32);
        return rms_norm_v2(mixed, weight, eps);
    };
    if (!mtp_fuse_enabled() || mx::default_device() != mx::Device::gpu ||
        h0.ndim() != 2 || h1.ndim() != 2 || h2.ndim() != 2 || h3.ndim() != 2 ||
        h0.shape() != h1.shape() || h0.shape() != h2.shape() || h0.shape() != h3.shape() ||
        h0.dtype() != mx::bfloat16 || h1.dtype() != mx::bfloat16 ||
        h2.dtype() != mx::bfloat16 || h3.dtype() != mx::bfloat16 ||
        weight.ndim() != 1 || weight.dtype() != mx::bfloat16) {
        return stock();
    }
    const int rows = h0.shape(0);
    const int d = h0.shape(1);
    if (rows == 0) {
        return mx::zeros({0, d}, mx::bfloat16);
    }
    if (d < 8 || (d % 4) != 0 || d > 4096 || weight.shape(0) != d) {
        return stock();
    }

    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_mtp_fuse4_rms_norm",
        {"h0", "h1", "h2", "h3", "w", "alpha", "dims", "eps"},
        {"out"},
        R"metal(
        const uint rows = uint(dims[0]);
        const uint d = uint(dims[1]);
        const uint grid_x = uint(dims[2]);
        const uint row = threadgroup_position_in_grid.y * grid_x + threadgroup_position_in_grid.x;
        if (row >= rows) return;

        const uint tid = thread_index_in_threadgroup;
        const uint lid = thread_index_in_simdgroup;
        const uint sid = simdgroup_index_in_threadgroup;
        const uint n_sg = (TG_SIZE + 31u) / 32u;

        threadgroup float local_sums[32];
        const size_t r_base = size_t(row) * size_t(d);
        const uint idx = tid * 4u;

        float4 val = float4(0.0f);
        float acc = 0.0f;
        if (idx < d) {
            const float4 v0 = float4(*(const device packed_bfloat4*)(h0 + r_base + idx));
            const float4 v1 = float4(*(const device packed_bfloat4*)(h1 + r_base + idx));
            const float4 v2 = float4(*(const device packed_bfloat4*)(h2 + r_base + idx));
            const float4 v3 = float4(*(const device packed_bfloat4*)(h3 + r_base + idx));
            val = mix4_no_fma(v0, v1, v2, v3, alpha[0], alpha[1], alpha[2], alpha[3]);
            acc += val.x * val.x;
            acc += val.y * val.y;
            acc += val.z * val.z;
            acc += val.w * val.w;
        }
        acc = simd_sum(acc);
        if (lid == 0) local_sums[sid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sid == 0) {
            float s = (lid < n_sg) ? local_sums[lid] : 0.0f;
            s = simd_sum(s);
            if (lid == 0) local_sums[0] = metal::precise::rsqrt(s / float(d) + eps[0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = local_sums[0];

        if (idx < d) {
            const float4 wv = float4(*(const device packed_bfloat4*)(w + idx));
            const float4 o = val * inv * wv;
            *(device packed_bfloat4*)(out + r_base + idx) =
                packed_bfloat4(bfloat16_t(o.x), bfloat16_t(o.y), bfloat16_t(o.z), bfloat16_t(o.w));
        }
        )metal",
        R"metal(
inline float4 mix4_no_fma(float4 v0, float4 v1, float4 v2, float4 v3,
                          float a0, float a1, float a2, float a3) {
#pragma clang fp contract(off)
    float4 s = v0 * a0;
    s = s + (v1 * a1);
    s = s + (v2 * a2);
    s = s + (v3 * a3);
    return s;
}
)metal", true);

    const auto contig = [](const Array& a) {
        return a.flags().row_contiguous ? a : mx::contiguous(a);
    };
    const int tg_size = std::min(1024, ((d / 4 + 31) / 32) * 32);
    const int grid_x = std::min(rows, 65535);
    const int grid_y = (rows + grid_x - 1) / grid_x;
    const int32_t dims_buf[] = {rows, d, grid_x};
    ++mtp_fuse4_rms_norm_calls;
    return kernel({contig(h0), contig(h1), contig(h2), contig(h3), contig(weight),
                   Array(alpha4, {4}, mx::float32), Array(dims_buf, {3}, mx::int32),
                   Array(&eps, {1}, mx::float32)},
                  {{rows, d}}, {mx::bfloat16},
                  {grid_x * tg_size, grid_y, 1}, {tg_size, 1, 1},
                  {{"TG_SIZE", tg_size}}, std::nullopt, false, {})[0];
}

// Single-launch 3-layer fused 4-tap FP32 weighted sum + RMSNorm v2 -> BF16.
// Reads h0..h3 from DRAM once for all 3 MTP layers using packed_bfloat4 and a 2D grid.
inline std::array<Array, 3> mtp_fuse4_rms_norm_3l_metal(const Array& h0,
                                                        const Array& h1,
                                                        const Array& h2,
                                                        const Array& h3,
                                                        const float* alpha12,
                                                        const Array& w0,
                                                        const Array& w1,
                                                        const Array& w2,
                                                        float eps) {
    if (!mtp_fuse_enabled() || mx::default_device() != mx::Device::gpu ||
        h0.ndim() != 2 || h1.ndim() != 2 || h2.ndim() != 2 || h3.ndim() != 2 ||
        h0.shape() != h1.shape() || h0.shape() != h2.shape() || h0.shape() != h3.shape() ||
        h0.dtype() != mx::bfloat16 || h1.dtype() != mx::bfloat16 ||
        h2.dtype() != mx::bfloat16 || h3.dtype() != mx::bfloat16 ||
        w0.ndim() != 1 || w1.ndim() != 1 || w2.ndim() != 1 ||
        w0.dtype() != mx::bfloat16 || w1.dtype() != mx::bfloat16 || w2.dtype() != mx::bfloat16) {
        return {mtp_fuse4_rms_norm_metal(h0, h1, h2, h3, alpha12 + 0, w0, eps),
                mtp_fuse4_rms_norm_metal(h0, h1, h2, h3, alpha12 + 4, w1, eps),
                mtp_fuse4_rms_norm_metal(h0, h1, h2, h3, alpha12 + 8, w2, eps)};
    }
    const int rows = h0.shape(0);
    const int d = h0.shape(1);
    if (rows == 0) {
        Array empty = mx::zeros({0, d}, mx::bfloat16);
        return {empty, empty, empty};
    }
    if (d < 8 || (d % 4) != 0 || d > 4096 ||
        w0.shape(0) != d || w1.shape(0) != d || w2.shape(0) != d) {
        return {mtp_fuse4_rms_norm_metal(h0, h1, h2, h3, alpha12 + 0, w0, eps),
                mtp_fuse4_rms_norm_metal(h0, h1, h2, h3, alpha12 + 4, w1, eps),
                mtp_fuse4_rms_norm_metal(h0, h1, h2, h3, alpha12 + 8, w2, eps)};
    }

    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_mtp_fuse4_rms_norm_3l",
        {"h0", "h1", "h2", "h3", "w0", "w1", "w2", "alpha", "dims", "eps"},
        {"o0", "o1", "o2"},
        R"metal(
        const uint rows = uint(dims[0]);
        const uint d = uint(dims[1]);
        const uint grid_x = uint(dims[2]);
        const uint row = threadgroup_position_in_grid.y * grid_x + threadgroup_position_in_grid.x;
        if (row >= rows) return;

        const uint tid = thread_index_in_threadgroup;
        const uint lid = thread_index_in_simdgroup;
        const uint sid = simdgroup_index_in_threadgroup;
        const uint n_sg = (TG_SIZE + 31u) / 32u;

        threadgroup float local_sums[3][32];
        const size_t r_base = size_t(row) * size_t(d);
        const uint idx = tid * 4u;

        float4 v0 = float4(0.0f);
        float4 v1 = float4(0.0f);
        float4 v2 = float4(0.0f);
        float4 v3 = float4(0.0f);
        if (idx < d) {
            v0 = float4(*(const device packed_bfloat4*)(h0 + r_base + idx));
            v1 = float4(*(const device packed_bfloat4*)(h1 + r_base + idx));
            v2 = float4(*(const device packed_bfloat4*)(h2 + r_base + idx));
            v3 = float4(*(const device packed_bfloat4*)(h3 + r_base + idx));
        }

        float4 val[3];
        #pragma unroll
        for (int l = 0; l < 3; ++l) {
            float acc = 0.0f;
            if (idx < d) {
                val[l] = mix4_no_fma(v0, v1, v2, v3,
                                     alpha[l * 4 + 0], alpha[l * 4 + 1],
                                     alpha[l * 4 + 2], alpha[l * 4 + 3]);
                acc += val[l].x * val[l].x;
                acc += val[l].y * val[l].y;
                acc += val[l].z * val[l].z;
                acc += val[l].w * val[l].w;
            }
            acc = simd_sum(acc);
            if (lid == 0) local_sums[l][sid] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sid == 0) {
            #pragma unroll
            for (int l = 0; l < 3; ++l) {
                float s = (lid < n_sg) ? local_sums[l][lid] : 0.0f;
                s = simd_sum(s);
                if (lid == 0) local_sums[l][0] = metal::precise::rsqrt(s / float(d) + eps[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (idx < d) {
            const device bfloat16_t* ws[3] = {w0, w1, w2};
            device bfloat16_t* outs[3] = {o0, o1, o2};
            #pragma unroll
            for (int l = 0; l < 3; ++l) {
                const float4 wv = float4(*(const device packed_bfloat4*)(ws[l] + idx));
                const float4 o = val[l] * local_sums[l][0] * wv;
                *(device packed_bfloat4*)(outs[l] + r_base + idx) =
                    packed_bfloat4(bfloat16_t(o.x), bfloat16_t(o.y), bfloat16_t(o.z), bfloat16_t(o.w));
            }
        }
        )metal",
        R"metal(
inline float4 mix4_no_fma(float4 v0, float4 v1, float4 v2, float4 v3,
                          float a0, float a1, float a2, float a3) {
#pragma clang fp contract(off)
    float4 s = v0 * a0;
    s = s + (v1 * a1);
    s = s + (v2 * a2);
    s = s + (v3 * a3);
    return s;
}
)metal", true);

    const auto contig = [](const Array& a) {
        return a.flags().row_contiguous ? a : mx::contiguous(a);
    };
    const int tg_size = std::min(1024, ((d / 4 + 31) / 32) * 32);
    const int grid_x = std::min(rows, 65535);
    const int grid_y = (rows + grid_x - 1) / grid_x;
    const int32_t dims_buf[] = {rows, d, grid_x};
    ++mtp_fuse4_rms_norm_calls;
    auto res = kernel({contig(h0), contig(h1), contig(h2), contig(h3),
                       contig(w0), contig(w1), contig(w2),
                       Array(alpha12, {12}, mx::float32), Array(dims_buf, {3}, mx::int32),
                       Array(&eps, {1}, mx::float32)},
                      {{rows, d}, {rows, d}, {rows, d}},
                      {mx::bfloat16, mx::bfloat16, mx::bfloat16},
                      {grid_x * tg_size, grid_y, 1}, {tg_size, 1, 1},
                      {{"TG_SIZE", tg_size}}, std::nullopt, false, {});
    return {std::move(res[0]), std::move(res[1]), std::move(res[2])};
}

// Zero-VRAM dual-weight row-exact BF16 projection for 9..16 rows (matches dense_linear_exact_wide_metal at 0 ULP).
inline std::pair<Array, Array> dense_linear_exact_dual_wide_metal(const Array& xc,
                                                                  const Array& w0c,
                                                                  const Array& w1c,
                                                                  mx::Dtype out_dtype) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_dense_linear_exact_dual_wide", {"x", "w0", "w1", "dims"}, {"y0", "y1"},
        R"metal(
        const int n_out = dims[0];
        const int k_in = dims[1];
        const int lid = int(thread_index_in_simdgroup);
        const int sg_id = int(simdgroup_index_in_threadgroup);
        const int total_out = 2 * n_out;
        const int row_base = (int(threadgroup_position_in_grid.y) * SG + sg_id) * RPS;
        if (row_base >= total_out) return;

        float acc[RPS][W_LANES];
        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            #pragma unroll
            for (int m = 0; m < W_LANES; ++m) {
                acc[r][m] = 0.0f;
            }
        }

        for (int k = lid * 4; k < k_in; k += 128) {
            float4 wq[RPS];
            #pragma unroll
            for (int r = 0; r < RPS; ++r) {
                const int idx = row_base + r;
                if (idx < total_out) {
                    const bool second = idx >= n_out;
                    const int row = second ? (idx - n_out) : idx;
                    const device WT* w_ptr = second ? w1 : w0;
                    wq[r] = read_quad_packed(w_ptr + size_t(row) * k_in + k);
                } else {
                    wq[r] = float4(0.0f);
                }
            }
            #pragma unroll
            for (int m = 0; m < W_LANES; ++m) {
                const float4 xv = read_quad_packed(x + size_t(m) * k_in + k);
                #pragma unroll
                for (int r = 0; r < RPS; ++r) {
                    acc[r][m] = accumulate_quad(acc[r][m], xv, wq[r]);
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            const int idx = row_base + r;
            if (idx < total_out) {
                const bool second = idx >= n_out;
                const int row = second ? (idx - n_out) : idx;
                device OUT_T* y_ptr = second ? y1 : y0;
                #pragma unroll
                for (int m = 0; m < W_LANES; ++m) {
                    const float total = simd_sum(acc[r][m]);
                    if (lid == 0) {
                        y_ptr[size_t(m) * n_out + row] = static_cast<OUT_T>(total);
                    }
                }
            }
        }
        )metal",
        kWideQuadHelperHeader, true);

    const int m_rows = xc.shape(0);
    const int k_in = xc.shape(1);
    const int n_out = w0c.shape(0);
    constexpr int sg = 4;
    constexpr int rps = 2;
    const int rows_per_tg = sg * rps;
    const int num_tgs_y = (2 * n_out + rows_per_tg - 1) / rows_per_tg;
    const int32_t dims_buf[] = {n_out, k_in};
    Array dims(dims_buf, {2}, mx::int32);
    ++mtp_dual_kv_proj_calls;
    auto res = kernel({xc, w0c, w1c, dims}, {{m_rows, n_out}, {m_rows, n_out}},
                      {out_dtype, out_dtype},
                      {32, num_tgs_y * sg, 1}, {32, sg, 1},
                      {{"T", xc.dtype()}, {"WT", w0c.dtype()}, {"OUT_T", out_dtype},
                       {"SG", sg}, {"W_LANES", m_rows}, {"RPS", rps}},
                      std::nullopt, false, {});
    return {std::move(res[0]), std::move(res[1])};
}

// Zero-VRAM dual-weight row-exact projection: computes (x @ w0^T, x @ w1^T) in one launch.
inline std::pair<Array, Array> dense_linear_exact_dual_metal(const Array& x,
                                                             const Array& w0,
                                                             const Array& w1,
                                                             mx::Dtype out_dtype = mx::bfloat16) {
    if (mx::default_device() != mx::Device::gpu) {
        const auto cpu_proj = [&](const Array& w) -> Array {
            if (out_dtype == mx::bfloat16 && x.dtype() == mx::bfloat16 && w.dtype() == mx::bfloat16) {
                return mx::matmul(x, mx::transpose(w));
            }
            Array xf = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
            Array wf = w.dtype() == mx::float32 ? w : mx::astype(w, mx::float32);
            Array y = mx::matmul(xf, mx::transpose(wf));
            return y.dtype() == out_dtype ? y : mx::astype(y, out_dtype);
        };
        return {cpu_proj(w0), cpu_proj(w1)};
    }
    if (!mtp_fuse_enabled() || w0.shape() != w1.shape() || w0.dtype() != w1.dtype()) {
        return {dense_linear_exact_metal(x, w0, out_dtype),
                dense_linear_exact_metal(x, w1, out_dtype)};
    }
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_dense_linear_exact_dual", {"x", "w0", "w1", "dims"}, {"y0", "y1"},
        R"metal(
        const int n_out = dims[0];
        const int k_in = dims[1];
        const int count = dims[2];
        const int lid = int(thread_index_in_simdgroup);
        const int idx = int(threadgroup_position_in_grid.y) * SG +
                        int(simdgroup_index_in_threadgroup);
        if (idx >= 2 * n_out) return;
        const bool second = idx >= n_out;
        const int row = second ? (idx - n_out) : idx;
        const device WT* w_row = (second ? w1 : w0) + size_t(row) * k_in;
        device OUT_T* y_out = second ? y1 : y0;
        )metal" + select_unrolled(1, 8, "dense_rows", ", VECTOR",
                                  "x, w_row, y_out, n_out, k_in, row, lid"),
        std::string(kQuadHelperHeader) + kDenseRowsHeader, true);

    const Array xc = x.flags().row_contiguous ? x : mx::contiguous(x);
    const Array w0c = w0.flags().row_contiguous ? w0 : mx::contiguous(w0);
    const Array w1c = w1.flags().row_contiguous ? w1 : mx::contiguous(w1);
    const int m_rows = xc.shape(0);
    const int k_in = xc.shape(1);
    const int n_out = w0c.shape(0);
    if (w0c.shape(1) != k_in) {
        throw std::invalid_argument("Inkling2 dual dense linear K dimension mismatch");
    }
    if (m_rows == 0) {
        Array empty = mx::zeros({0, n_out}, out_dtype);
        return {empty, empty};
    }
    const bool vector = (xc.dtype() == mx::bfloat16 || xc.dtype() == mx::float32) &&
                        (w0c.dtype() == mx::bfloat16 || w0c.dtype() == mx::float32) &&
                        (k_in % 4) == 0;
    if (m_rows > 8) {
        if (vector) {
            if (m_rows <= 16) {
                return dense_linear_exact_dual_wide_metal(xc, w0c, w1c, out_dtype);
            }
            if (m_rows <= 32) {
                const int first = (m_rows + 1) / 2;
                auto p0 = dense_linear_exact_dual_metal(
                    mx::slice(xc, {0, 0}, {first, k_in}), w0c, w1c, out_dtype);
                auto p1 = dense_linear_exact_dual_metal(
                    mx::slice(xc, {first, 0}, {m_rows, k_in}), w0c, w1c, out_dtype);
                return {mx::concatenate({p0.first, p1.first}, 0),
                        mx::concatenate({p0.second, p1.second}, 0)};
            }
        }
        return {dense_linear_exact_metal(xc, w0c, out_dtype),
                dense_linear_exact_metal(xc, w1c, out_dtype)};
    }
    constexpr int sg = 4;
    const int32_t dims_buf[] = {n_out, k_in, m_rows};
    Array dims(dims_buf, {3}, mx::int32);
    ++mtp_dual_kv_proj_calls;
    auto res = kernel({xc, w0c, w1c, dims}, {{m_rows, n_out}, {m_rows, n_out}},
                      {out_dtype, out_dtype},
                      {32, ((2 * n_out + sg - 1) / sg) * sg, 1}, {32, sg, 1},
                      {{"T", xc.dtype()}, {"WT", w0c.dtype()}, {"OUT_T", out_dtype},
                       {"SG", sg}, {"VECTOR", vector}},
                      std::nullopt, false, {});
    return {std::move(res[0]), std::move(res[1])};
}

// Project ctx [t_len, D] into MTP context (k_h, v_h) for layer `l`.
inline std::pair<Array, Array> project_mtp_context_kv_layer(const Inkling2Model& model,
                                                            int l,
                                                            const Array& ctx,
                                                            bool exact_lanes) {
    const auto& cfg = model.config;
    const auto& ml = model.mtp->layers[static_cast<size_t>(l)];
    const int t_len = ctx.shape(0);
    Array k_flat(0.0f);
    Array v_flat(0.0f);
    if (mx::default_device() != mx::Device::gpu) {
        std::tie(k_flat, v_flat) = dense_linear_exact_dual_metal(
            ctx, ml.k_proj_ctx, ml.v_proj_ctx, mx::bfloat16);
    } else if (mtp_fuse_enabled() && ((exact_lanes && t_len <= 32) || t_len <= 8)) {
        std::tie(k_flat, v_flat) = dense_linear_exact_dual_metal(
            ctx, ml.k_proj_ctx, ml.v_proj_ctx, mx::bfloat16);
    } else {
        k_flat = linear_project(ctx, ml.k_proj_ctx, exact_lanes, mx::bfloat16);
        v_flat = linear_project(ctx, ml.v_proj_ctx, exact_lanes, mx::bfloat16);
    }
    Array k_h = rms_norm_v2(
        mx::reshape(k_flat, {t_len, cfg.num_key_value_heads, cfg.head_dim}),
        ml.k_norm_ctx, cfg.rms_norm_eps);
    Array v_h = mx::reshape(v_flat, {t_len, cfg.num_key_value_heads, cfg.head_dim});
    return {std::move(k_h), std::move(v_h)};
}

// Inject one MTP layer's captured target hidden states into that layer's context ring.
inline void inject_mtp_context_kv_layer(const Inkling2Model& model,
                                        Inkling2Session& session,
                                        int l,
                                        const std::vector<Array>& target_hiddens,
                                        bool exact_lanes) {
    if (!model.mtp || target_hiddens.size() != 4) {
        return;
    }
    const auto& cfg = model.config;
    const auto& mtp = *model.mtp;
    const int t_len = target_hiddens[0].shape(0);
    if (t_len <= 0) {
        return;
    }
    const auto& ml = mtp.layers[static_cast<size_t>(l)];
    Array ctx = mtp_fuse4_rms_norm_metal(
        target_hiddens[0], target_hiddens[1], target_hiddens[2], target_hiddens[3],
        mtp.fuse_alpha.data() + l * 4, ml.dflare_norm, cfg.rms_norm_eps);
    auto [k_h, v_h] = project_mtp_context_kv_layer(model, l, ctx, exact_lanes);
    session.mtp_kv(l).append(k_h, v_h);
}

// Inject captured target hidden states [target_layer_ids = 5, 23, 41, 48] into
// the three MTP context rings. Keys stay unrotated until the draft reads them.
inline void inject_mtp_context_kv(const Inkling2Model& model,
                                  Inkling2Session& session,
                                  const std::vector<Array>& target_hiddens,
                                  int /*start_pos*/,
                                  bool exact_lanes) {
    if (!model.mtp || target_hiddens.size() != 4) {
        return;
    }
    const auto& cfg = model.config;
    const auto& mtp = *model.mtp;
    const int t_len = target_hiddens[0].shape(0);
    if (t_len <= 0) {
        return;
    }

    if (cfg.mtp_num_layers == 3 && mtp_fuse_enabled() && mx::default_device() == mx::Device::gpu) {
        auto ctxs = mtp_fuse4_rms_norm_3l_metal(
            target_hiddens[0], target_hiddens[1], target_hiddens[2], target_hiddens[3],
            mtp.fuse_alpha.data(),
            mtp.layers[0].dflare_norm, mtp.layers[1].dflare_norm, mtp.layers[2].dflare_norm,
            cfg.rms_norm_eps);
        for (int l = 0; l < 3; ++l) {
            auto [k_h, v_h] = project_mtp_context_kv_layer(model, l, ctxs[static_cast<size_t>(l)], exact_lanes);
            session.mtp_kv(l).append(k_h, v_h);
        }
        return;
    }

    for (int l = 0; l < cfg.mtp_num_layers; ++l) {
        inject_mtp_context_kv_layer(model, session, l, target_hiddens, exact_lanes);
    }
}

// Batched MTP context KV injection across W lanes sharing row-exact 3-layer norm and dual KV projection.
// Each lane i owns rows [offsets[i], offsets[i + 1]) of the concatenated target_hiddens[0..3].
inline void inject_mtp_context_kv_batch(const Inkling2Model& model,
                                        std::span<Inkling2Session* const> sessions,
                                        const std::vector<Array>& target_hiddens,
                                        std::span<const int> offsets,
                                        bool exact_lanes) {
    if (!model.mtp || sessions.empty() || target_hiddens.size() != 4) {
        return;
    }
    const auto& cfg = model.config;
    const auto& mtp = *model.mtp;
    const int total_rows = offsets.back();
    if (total_rows <= 0) {
        return;
    }
    if (sessions.size() == 1) {
        inject_mtp_context_kv(model, *sessions[0], target_hiddens, sessions[0]->position(), exact_lanes);
        return;
    }

    // Batch across lanes only when row-exact dual projection guarantees 0-ULP lane independence.
    if (!mtp_fuse_enabled() || mx::default_device() != mx::Device::gpu ||
        cfg.mtp_num_layers != 3 || !((exact_lanes && total_rows <= 32) || total_rows <= 8)) {
        const int d = cfg.hidden_size;
        for (size_t i = 0; i < sessions.size(); ++i) {
            const int r0 = offsets[i];
            const int r1 = offsets[i + 1];
            if (r1 <= r0) continue;
            std::vector<Array> lane_h;
            lane_h.reserve(4);
            for (int t = 0; t < 4; ++t) {
                lane_h.push_back(mx::slice(target_hiddens[static_cast<size_t>(t)], {r0, 0}, {r1, d}));
            }
            inject_mtp_context_kv(model, *sessions[i], lane_h, sessions[i]->position(), exact_lanes);
        }
        return;
    }

    auto ctxs = mtp_fuse4_rms_norm_3l_metal(
        target_hiddens[0], target_hiddens[1], target_hiddens[2], target_hiddens[3],
        mtp.fuse_alpha.data(),
        mtp.layers[0].dflare_norm, mtp.layers[1].dflare_norm, mtp.layers[2].dflare_norm,
        cfg.rms_norm_eps);

    const int num_kv = cfg.num_key_value_heads;
    const int hd = cfg.head_dim;
    for (int l = 0; l < 3; ++l) {
        auto [k_all, v_all] = project_mtp_context_kv_layer(
            model, l, ctxs[static_cast<size_t>(l)], exact_lanes);
        for (size_t i = 0; i < sessions.size(); ++i) {
            const int r0 = offsets[i];
            const int r1 = offsets[i + 1];
            if (r1 <= r0) continue;
            Array k_i = mx::slice(k_all, {r0, 0, 0}, {r1, num_kv, hd});
            Array v_i = mx::slice(v_all, {r0, 0, 0}, {r1, num_kv, hd});
            sessions[i]->mtp_kv(l).append(k_i, v_i);
        }
    }
}

// Non-causal GQA attention for MTP block queries [B, H_q, D] over KV chunks.
// Delegates directly to the unified Split-K BF16 kernel (zero FP32 KV copy or GQA broadcast).
inline Array mtp_noncausal_attention(const Array& q,
                                     const std::vector<std::pair<Array, Array>>& kv_chunks,
                                     int num_q_heads, int num_kv_heads, int head_dim) {
    return inkling2_mtp_attention_splitk(q, kv_chunks, num_q_heads, num_kv_heads, head_dim);
}

// 2-Pass monotonic fused argmax kernel for Markov RNN step (supports W = 1..4 lanes):
// computes argmax_v (base_k[w, v] + fold_b[v] + dot(latent[w], fold_w[v])) with lowest-ID
// tie-breaking. Because softcap * tanh(x / softcap) is strictly increasing on finite reals,
// argmax of the raw sum is 0-ULP identical to argmax of the softcapped logits, avoiding
// [W, 200058] DRAM writeback and tanh evaluation while reading fold_w once across W lanes.
inline Array inkling2_markov_fused_argmax_metal(const Array& base_k,
                                                const Array& fold_b,
                                                const Array& latent_bf16,
                                                const Array& fold_w) {
    static const std::string score_header = std::string(kQuadHelperHeader) + R"metal(
// Each simdgroup evaluates one vocab row per step using 32 lanes across rank.
template <int W_LANES, bool VECTOR>
inline void markov_scores(const device float* base_k, const device float* fold_b,
                          const device bfloat16_t* fold_w, const threadgroup float* tg_lat,
                          threadgroup float (*sg_val)[4], threadgroup int (*sg_idx)[4],
                          int vocab, int rank, int first, int step, int sg, int lid) {
    float best_v[W_LANES];
    int best_i[W_LANES];
    #pragma unroll
    for (int w = 0; w < W_LANES; ++w) {
        best_v[w] = -INFINITY;
        best_i[w] = vocab;
    }
    for (int v = first; v < vocab; v += step) {
        const device bfloat16_t* w_row = fold_w + size_t(v) * rank;
        float acc[W_LANES];
        #pragma unroll
        for (int w = 0; w < W_LANES; ++w) {
            acc[w] = 0.0f;
        }
        if constexpr (VECTOR) {
            for (int r = lid * 4; r < rank; r += 128) {
                const float4 wq = read_quad(w_row + r);
                #pragma unroll
                for (int w = 0; w < W_LANES; ++w) {
                    const int loff = w * rank + r;
                    const float4 lq = float4(tg_lat[loff + 0], tg_lat[loff + 1],
                                             tg_lat[loff + 2], tg_lat[loff + 3]);
                    acc[w] += dot(lq, wq);
                }
            }
        } else {
            for (int r = lid; r < rank; r += 32) {
                const float wf = float(w_row[r]);
                #pragma unroll
                for (int w = 0; w < W_LANES; ++w) {
                    acc[w] += tg_lat[w * rank + r] * wf;
                }
            }
        }
        const float fb = fold_b[v];
        #pragma unroll
        for (int w = 0; w < W_LANES; ++w) {
            const float delta = simd_sum(acc[w]);
            if (lid == 0) {
                const float score = base_k[size_t(w) * vocab + v] + fb + delta;
                if (score > best_v[w] || (score == best_v[w] && v < best_i[w])) {
                    best_v[w] = score;
                    best_i[w] = v;
                }
            }
        }
    }
    if (lid == 0) {
        #pragma unroll
        for (int w = 0; w < W_LANES; ++w) {
            sg_val[w][sg] = best_v[w];
            sg_idx[w][sg] = best_i[w];
        }
    }
}
)metal";
    static const auto pass1 = vf::metal_kernel(
        "vf_inkling2_markov_argmax_p1",
        {"base_k", "fold_b", "latent", "fold_w", "dims"},
        {"block_val", "block_idx"},
        R"metal(
        const int vocab = dims[0];
        const int rank = dims[1];
        const int n_blocks = dims[2];
        const int count = dims[3];

        const int lid = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int tid = sg * 32 + lid;
        const int block = int(threadgroup_position_in_grid.x);
        if (block >= n_blocks) return;

        // Cache latent [count, rank] in TG SRAM (count <= 4, rank <= 512 => 8 KiB).
        threadgroup float tg_lat[4 * 512];
        for (int w = 0; w < count; ++w) {
            const int base = w * rank;
            for (int r = tid; r < rank; r += 128) {
                tg_lat[base + r] = float(latent[base + r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float sg_val[4][4];
        threadgroup int sg_idx[4][4];
        const int first = block * 4 + sg;
        const int step = n_blocks * 4;
        )metal" + select_unrolled(1, 4, "markov_scores", ", VECTOR",
                                  "base_k, fold_b, fold_w, tg_lat, sg_val, sg_idx, "
                                  "vocab, rank, first, step, sg, lid") + R"metal(
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < count) {
            const int w = tid;
            float bv = sg_val[w][0];
            int bi = sg_idx[w][0];
            for (int s = 1; s < 4; ++s) {
                const float sv = sg_val[w][s];
                const int si = sg_idx[w][s];
                if (sv > bv || (sv == bv && si < bi)) {
                    bv = sv;
                    bi = si;
                }
            }
            block_val[w * n_blocks + block] = bv;
            block_idx[w * n_blocks + block] = bi;
        }
        )metal",
        score_header, true);

    static const auto pass2 = vf::metal_kernel(
        "vf_inkling2_markov_argmax_p2",
        {"block_val", "block_idx", "dims"},
        {"out_tok"},
        R"metal(
        const int n_blocks = dims[0];
        const int tid = int(thread_index_in_threadgroup);
        const int w = int(threadgroup_position_in_grid.y);
        const int base = w * n_blocks;
        threadgroup float tg_v[256];
        threadgroup int tg_i[256];
        tg_v[tid] = (tid < n_blocks) ? block_val[base + tid] : -INFINITY;
        tg_i[tid] = (tid < n_blocks) ? block_idx[base + tid] : 0x7fffffff;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float v1 = tg_v[tid + stride];
                const int i1 = tg_i[tid + stride];
                if (v1 > tg_v[tid] || (v1 == tg_v[tid] && i1 < tg_i[tid])) {
                    tg_v[tid] = v1;
                    tg_i[tid] = i1;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            out_tok[w] = tg_i[0];
        }
        )metal",
        "", true);

    const int vocab = fold_w.shape(0);
    const int rank = fold_w.shape(1);
    if (rank > 512) {
        throw std::invalid_argument("Inkling2 Markov fused argmax supports rank <= 512");
    }
    const int batch_w = base_k.ndim() >= 2 ? base_k.shape(0) : 1;
    if (batch_w < 1 || batch_w > 4) {
        throw std::invalid_argument("Inkling2 Markov fused argmax supports 1..4 lanes");
    }
    const int n_blocks = std::min(256, std::max(1, (vocab + 3) / 4));
    const bool vector = (rank % 4) == 0;
    const int32_t dims1_buf[] = {vocab, rank, n_blocks, batch_w};
    Array dims1(dims1_buf, {4}, mx::int32);
    Array bk_c = base_k.flags().row_contiguous ? base_k : mx::contiguous(base_k);
    Array fb_c = fold_b.flags().row_contiguous ? fold_b : mx::contiguous(fold_b);
    Array lat_c = latent_bf16.flags().row_contiguous ? latent_bf16 : mx::contiguous(latent_bf16);
    Array bk_2d = mx::reshape(bk_c, {batch_w, vocab});
    Array fb_1d = mx::reshape(fb_c, {vocab});
    Array lat_2d = mx::reshape(lat_c, {batch_w, rank});
    Array fw_c = fold_w.flags().row_contiguous ? fold_w : mx::contiguous(fold_w);

    auto p1 = pass1({bk_2d, fb_1d, lat_2d, fw_c, dims1},
                    {{batch_w, n_blocks}, {batch_w, n_blocks}}, {mx::float32, mx::int32},
                    {n_blocks * 128, 1, 1}, {128, 1, 1},
                    {{"VECTOR", vector}}, std::nullopt, false, {});
    const int32_t dims2_buf[] = {n_blocks};
    Array dims2(dims2_buf, {1}, mx::int32);
    return pass2({p1[0], p1[1], dims2}, {{batch_w}}, {mx::int32},
                 {256, batch_w, 1}, {256, 1, 1}, {}, std::nullopt, false, {})[0];
}

// Run DSpark 3-layer draft forward + zero-sync Markov RNN head to propose up to block_size - 1 tokens.
inline MtpDraftResult forward_mtp_propose(const Inkling2Model& model,
                                          const Inkling2Session& session,
                                          int32_t anchor_id,
                                          vf::precision::Plan plan = vf::precision::exact,
                                          int max_drafts = -1) {
    vf::precision::check(plan);
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    if (anchor_id < 0 || anchor_id >= model.config.unpadded_vocab_size) {
        throw std::out_of_range("Inkling 2 MTP anchor is outside the unpadded vocabulary");
    }
    if (!model.mtp) {
        throw std::invalid_argument("Inkling2 model has no MTP weights loaded");
    }
    if (!session.has_last_target_hiddens() || session.last_target_hiddens().size() != 4) {
        throw std::logic_error("Inkling2 MTP propose requires captured target hidden states");
    }

    const auto& cfg = model.config;
    const auto& mtp = *model.mtp;
    const int b_len = cfg.mtp_block_size;
    const int d = cfg.hidden_size;
    const int block_pos = session.position();

    // Draft block input: slot 0 = embed_norm(embed[anchor_id]), slots 1..B-1 = mask_embed.
    Array anchor_idx(&anchor_id, {1}, mx::int32);
    Array anchor_emb = rms_norm_v2(mx::take(model.embed, anchor_idx, 0), model.embed_norm, cfg.rms_norm_eps);
    Array masks = mx::broadcast_to(mx::reshape(mtp.mask_embed, {1, d}), {b_len - 1, d});
    Array h = mx::concatenate({anchor_emb, masks}, 0);

    for (int l = 0; l < cfg.mtp_num_layers; ++l) {
        const auto& ml = mtp.layers[static_cast<size_t>(l)];
        Array h_norm = rms_norm_v2(h, ml.input_layernorm, cfg.rms_norm_eps);

        Array q = rms_norm_v2(
            mx::reshape(linear_project(h_norm, ml.q_proj, true, mx::bfloat16),
                        {b_len, cfg.num_attention_heads, cfg.head_dim}),
            ml.q_norm, cfg.rms_norm_eps);
        Array k_blk = rms_norm_v2(
            mx::reshape(linear_project(h_norm, ml.k_proj, true, mx::bfloat16),
                        {b_len, cfg.num_key_value_heads, cfg.head_dim}),
            ml.k_norm, cfg.rms_norm_eps);
        Array v_blk = mx::reshape(linear_project(h_norm, ml.v_proj, true, mx::bfloat16),
                                  {b_len, cfg.num_key_value_heads, cfg.head_dim});

        Array attn_h = mtp_context_attention(q, k_blk, v_blk, session.mtp_kv(l).swa_ring,
                                              block_pos, cfg.mtp_rope_theta);
        Array attn_out = linear_project(
            mx::reshape(attn_h, {b_len, cfg.q_dim()}), ml.o_proj, true, mx::bfloat16);
        h = mx::astype(mx::astype(h, mx::float32) + mx::astype(attn_out, mx::float32), mx::bfloat16);

        Array post_norm = rms_norm_v2(h, ml.post_attention_layernorm, cfg.rms_norm_eps);
        Array g_f = mx::astype(linear_project(post_norm, ml.gate_proj, true, mx::bfloat16), mx::float32);
        Array u_f = mx::astype(linear_project(post_norm, ml.up_proj, true, mx::bfloat16), mx::float32);
        Array mlp_act = mx::astype((g_f * mx::sigmoid(g_f)) * u_f, mx::bfloat16);
        Array mlp_out = linear_project(mlp_act, ml.down_proj, true, mx::bfloat16);
        h = mx::astype(mx::astype(h, mx::float32) + mx::astype(mlp_out, mx::float32), mx::bfloat16);
    }

    const int req_k = (max_drafts > 0 && max_drafts < b_len - 1) ? max_drafts : (b_len - 1);
    Array h_draft = rms_norm_v2(h, mtp.norm, cfg.rms_norm_eps);
    // Only rows 1..req_k are used by the Markov RNN.
    Array h_draft_tail = mx::slice(h_draft, {1, 0}, {1 + req_k, d});
    Array base_logits = linear_project(h_draft_tail, model.unembed, true, mx::float32);

    // Markov RNN head: precomputed fuse_alpha[3] mixes the 4 last target hidden states.
    const float* rnn_alpha = mtp.fuse_alpha.data() + 3 * 4;
    const auto& last_h = session.last_target_hiddens();
    Array f_mix = mx::astype(last_h[0], mx::float32) * Array(rnn_alpha[0], mx::float32);
    for (int s = 1; s < 4; ++s) {
        f_mix = f_mix + mx::astype(last_h[static_cast<size_t>(s)], mx::float32) *
                        Array(rnn_alpha[s], mx::float32);
    }
    Array f_rnn = rms_norm_v2(f_mix, mtp.markov_dflare_norm, cfg.rms_norm_eps);  // [1, D]

    const int rank = cfg.mtp_markov_rank;
    Array s_rnn = mx::zeros({1, rank}, mx::float32);
    Array rnn_bias = mx::reshape(mx::astype(mtp.markov_rnn_proj_bias, mx::float32), {1, 3 * rank});

    // Zero-sync GPU loop: chain prev_tok_arr directly without per-step mx::eval.
    Array prev_tok_arr = anchor_idx;
    std::vector<Array> draft_args;
    draft_args.reserve(static_cast<size_t>(req_k));

    for (int k = 1; k <= req_k; ++k) {
        Array w1_tok = mx::take(mtp.markov_w1, prev_tok_arr, 0);  // [1, rank] BF16
        Array hk = mx::slice(h_draft_tail, {k - 1, 0}, {k, d});   // [1, D] BF16
        Array inp = mx::concatenate({mx::astype(s_rnn, mx::bfloat16), w1_tok, hk, f_rnn}, -1);
        Array proj = linear_project(inp, mtp.markov_rnn_proj_weight, true, mx::float32) + rnn_bias;

        Array g_part = mx::slice(proj, {0, 0}, {1, rank});
        Array c_part = mx::slice(proj, {0, rank}, {1, 2 * rank});
        Array o_part = mx::slice(proj, {0, 2 * rank}, {1, 3 * rank});

        Array gate = mx::sigmoid(g_part);
        s_rnn = gate * s_rnn + (Array(1.0f, mx::float32) - gate) * mx::tanh(c_part);
        Array latent = mx::astype(mx::tanh(o_part), mx::bfloat16);

        Array base_k = mx::slice(base_logits, {k - 1, 0}, {k, cfg.unpadded_vocab_size});
        prev_tok_arr = inkling2_markov_fused_argmax_metal(base_k, mtp.fold_b, latent, mtp.fold_w);
        draft_args.push_back(prev_tok_arr);
    }

    Array all_drafts = mx::concatenate(draft_args, 0);
    mx::eval(all_drafts);
    const int32_t* dptr = all_drafts.data<int32_t>();

    MtpDraftResult res;
    res.base_logits = base_logits;
    res.draft_tokens.assign(dptr, dptr + req_k);
    return res;
}

struct MtpProposeLane {
    const Inkling2Session* session = nullptr;
    int32_t anchor_id = 0;
    int max_drafts = 0;
};

// Batched DSpark 3-layer draft forward + Markov RNN across W = 1..4 lanes.
// Keeps full block_size rows per lane through the non-causal 3-layer MTP stack,
// slices only [1..max_k] per lane before unembed, and runs one fused Markov argmax
// per draft step with a single mx::eval (0-ULP identical to serial forward_mtp_propose).
inline std::vector<MtpDraftResult> forward_mtp_propose_batch(
    const Inkling2Model& model,
    std::span<const MtpProposeLane> lanes,
    vf::precision::Plan plan = vf::precision::exact) {
    vf::precision::check(plan);
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    if (lanes.empty() || lanes.size() > 4) {
        throw std::invalid_argument("Inkling2 batched MTP propose expects 1..4 lanes");
    }
    if (!model.mtp) {
        throw std::invalid_argument("Inkling2 model has no MTP weights loaded");
    }
    const auto& cfg = model.config;
    const auto& mtp = *model.mtp;
    const int b_len = cfg.mtp_block_size;
    const int d = cfg.hidden_size;
    const int w_lanes = static_cast<int>(lanes.size());

    int max_k = 0;
    std::vector<int32_t> anchor_ids;
    anchor_ids.reserve(lanes.size());
    for (const auto& lane : lanes) {
        if (!lane.session) {
            throw std::invalid_argument("Inkling2 batched MTP propose lane has null session");
        }
        if (lane.anchor_id < 0 || lane.anchor_id >= cfg.unpadded_vocab_size) {
            throw std::out_of_range("Inkling 2 MTP anchor is outside the unpadded vocabulary");
        }
        if (!lane.session->has_last_target_hiddens() ||
            lane.session->last_target_hiddens().size() != 4) {
            throw std::logic_error("Inkling2 MTP propose requires captured target hidden states");
        }
        if (lane.max_drafts < 1) {
            throw std::invalid_argument("Inkling2 batched MTP propose requires max_drafts >= 1");
        }
        const int req_k = std::min(b_len - 1, lane.max_drafts);
        max_k = std::max(max_k, req_k);
        anchor_ids.push_back(lane.anchor_id);
    }

    if (w_lanes == 1) {
        return {forward_mtp_propose(
            model, *lanes[0].session, lanes[0].anchor_id, plan, lanes[0].max_drafts)};
    }

    // Build [W * b_len, d] draft block input: slot 0 = anchor_emb[i], slots 1..b_len-1 = mask_embed.
    Array anchor_idx(anchor_ids.data(), {w_lanes}, mx::int32);
    Array anchor_embs = rms_norm_v2(
        mx::take(model.embed, anchor_idx, 0), model.embed_norm, cfg.rms_norm_eps);
    Array masks = mx::broadcast_to(mx::reshape(mtp.mask_embed, {1, d}), {b_len - 1, d});
    std::vector<Array> input_parts;
    input_parts.reserve(static_cast<size_t>(w_lanes) * 2);
    for (int i = 0; i < w_lanes; ++i) {
        input_parts.push_back(mx::slice(anchor_embs, {i, 0}, {i + 1, d}));
        input_parts.push_back(masks);
    }
    Array h = mx::concatenate(std::move(input_parts), 0);  // [W * b_len, d]

    for (int l = 0; l < cfg.mtp_num_layers; ++l) {
        const auto& ml = mtp.layers[static_cast<size_t>(l)];
        Array h_norm = rms_norm_v2(h, ml.input_layernorm, cfg.rms_norm_eps);

        Array q_all = rms_norm_v2(
            mx::reshape(linear_project(h_norm, ml.q_proj, true, mx::bfloat16),
                        {w_lanes * b_len, cfg.num_attention_heads, cfg.head_dim}),
            ml.q_norm, cfg.rms_norm_eps);
        Array k_all = rms_norm_v2(
            mx::reshape(linear_project(h_norm, ml.k_proj, true, mx::bfloat16),
                        {w_lanes * b_len, cfg.num_key_value_heads, cfg.head_dim}),
            ml.k_norm, cfg.rms_norm_eps);
        Array v_all = mx::reshape(linear_project(h_norm, ml.v_proj, true, mx::bfloat16),
                                  {w_lanes * b_len, cfg.num_key_value_heads, cfg.head_dim});

        std::vector<Array> attn_parts;
        attn_parts.reserve(static_cast<size_t>(w_lanes));
        for (int i = 0; i < w_lanes; ++i) {
            const int row0 = i * b_len;
            const int row1 = row0 + b_len;
            Array qi = mx::slice(q_all, {row0, 0, 0}, {row1, cfg.num_attention_heads, cfg.head_dim});
            Array ki = mx::slice(k_all, {row0, 0, 0}, {row1, cfg.num_key_value_heads, cfg.head_dim});
            Array vi = mx::slice(v_all, {row0, 0, 0}, {row1, cfg.num_key_value_heads, cfg.head_dim});
            attn_parts.push_back(mtp_context_attention(
                qi, ki, vi, lanes[static_cast<size_t>(i)].session->mtp_kv(l).swa_ring,
                lanes[static_cast<size_t>(i)].session->position(), cfg.mtp_rope_theta));
        }
        Array attn_h = mx::concatenate(std::move(attn_parts), 0);
        Array attn_out = linear_project(
            mx::reshape(attn_h, {w_lanes * b_len, cfg.q_dim()}), ml.o_proj, true, mx::bfloat16);
        h = mx::astype(mx::astype(h, mx::float32) + mx::astype(attn_out, mx::float32), mx::bfloat16);

        Array post_norm = rms_norm_v2(h, ml.post_attention_layernorm, cfg.rms_norm_eps);
        Array g_f = mx::astype(linear_project(post_norm, ml.gate_proj, true, mx::bfloat16), mx::float32);
        Array u_f = mx::astype(linear_project(post_norm, ml.up_proj, true, mx::bfloat16), mx::float32);
        Array mlp_act = mx::astype((g_f * mx::sigmoid(g_f)) * u_f, mx::bfloat16);
        Array mlp_out = linear_project(mlp_act, ml.down_proj, true, mx::bfloat16);
        h = mx::astype(mx::astype(h, mx::float32) + mx::astype(mlp_out, mx::float32), mx::bfloat16);
    }

    Array h_draft = rms_norm_v2(h, mtp.norm, cfg.rms_norm_eps);
    // Slice only [1..max_k] per lane and lay out in step-major [max_k * W, d] for unembed and Markov RNN.
    Array h_draft_3d = mx::reshape(h_draft, {w_lanes, b_len, d});
    Array h_draft_k = mx::slice(h_draft_3d, {0, 1, 0}, {w_lanes, 1 + max_k, d});
    Array h_draft_step_major = mx::reshape(
        mx::contiguous(mx::transpose(h_draft_k, {1, 0, 2})), {max_k * w_lanes, d});
    Array base_logits_step_major = linear_project(
        h_draft_step_major, model.unembed, true, mx::float32);

    // Markov RNN head: precomputed fuse_alpha[3] mixes each lane's 4 last target hidden states.
    const float* rnn_alpha = mtp.fuse_alpha.data() + 3 * 4;
    std::vector<Array> f_parts;
    f_parts.reserve(static_cast<size_t>(w_lanes));
    for (int i = 0; i < w_lanes; ++i) {
        const auto& last_h = lanes[static_cast<size_t>(i)].session->last_target_hiddens();
        Array f_mix = mx::astype(last_h[0], mx::float32) * Array(rnn_alpha[0], mx::float32);
        for (int s = 1; s < 4; ++s) {
            f_mix = f_mix + mx::astype(last_h[static_cast<size_t>(s)], mx::float32) *
                            Array(rnn_alpha[s], mx::float32);
        }
        f_parts.push_back(rms_norm_v2(f_mix, mtp.markov_dflare_norm, cfg.rms_norm_eps));
    }
    Array f_rnn = mx::concatenate(std::move(f_parts), 0);  // [W, D]

    const int rank = cfg.mtp_markov_rank;
    Array s_rnn = mx::zeros({w_lanes, rank}, mx::float32);
    Array rnn_bias = mx::reshape(mx::astype(mtp.markov_rnn_proj_bias, mx::float32), {1, 3 * rank});

    Array prev_tok_arr = anchor_idx;  // [W]
    std::vector<Array> draft_args;
    draft_args.reserve(static_cast<size_t>(max_k));

    for (int k = 1; k <= max_k; ++k) {
        Array w1_tok = mx::take(mtp.markov_w1, prev_tok_arr, 0);  // [W, rank] BF16
        Array hk = mx::slice(h_draft_step_major, {(k - 1) * w_lanes, 0}, {k * w_lanes, d});  // [W, D]
        Array inp = mx::concatenate({mx::astype(s_rnn, mx::bfloat16), w1_tok, hk, f_rnn}, -1);
        Array proj = linear_project(inp, mtp.markov_rnn_proj_weight, true, mx::float32) + rnn_bias;

        Array g_part = mx::slice(proj, {0, 0}, {w_lanes, rank});
        Array c_part = mx::slice(proj, {0, rank}, {w_lanes, 2 * rank});
        Array o_part = mx::slice(proj, {0, 2 * rank}, {w_lanes, 3 * rank});

        Array gate = mx::sigmoid(g_part);
        s_rnn = gate * s_rnn + (Array(1.0f, mx::float32) - gate) * mx::tanh(c_part);
        Array latent = mx::astype(mx::tanh(o_part), mx::bfloat16);

        Array base_k = mx::slice(
            base_logits_step_major, {(k - 1) * w_lanes, 0}, {k * w_lanes, cfg.unpadded_vocab_size});
        prev_tok_arr = inkling2_markov_fused_argmax_metal(base_k, mtp.fold_b, latent, mtp.fold_w);
        draft_args.push_back(mx::reshape(prev_tok_arr, {1, w_lanes}));
    }

    Array all_drafts = mx::concatenate(draft_args, 0);  // [max_k, W]
    mx::eval(all_drafts);
    const int32_t* dptr = all_drafts.data<int32_t>();

    Array base_logits_lane_major = mx::transpose(
        mx::reshape(base_logits_step_major, {max_k, w_lanes, cfg.unpadded_vocab_size}), {1, 0, 2});

    std::vector<MtpDraftResult> results(lanes.size());
    for (int i = 0; i < w_lanes; ++i) {
        const int req_k = std::min(b_len - 1, lanes[static_cast<size_t>(i)].max_drafts);
        results[static_cast<size_t>(i)].draft_tokens.reserve(static_cast<size_t>(req_k));
        for (int k = 0; k < req_k; ++k) {
            results[static_cast<size_t>(i)].draft_tokens.push_back(dptr[k * w_lanes + i]);
        }
        results[static_cast<size_t>(i)].base_logits = mx::squeeze(
            mx::slice(base_logits_lane_major, {i, 0, 0}, {i + 1, req_k, cfg.unpadded_vocab_size}), 0);
    }
    return results;
}

}  // namespace vf::inkling2
