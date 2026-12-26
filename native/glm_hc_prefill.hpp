#pragma once

// GLM-5.3 prefill hyper-connection kernels (decode == nullptr, rows >= 64).
//
// The stock prefill hyper connection runs as nine MLX operators per call:
// fp32(residual), reshape + rms_norm over 16,384, an FP32 [rows, 16384] x
// [16384, 24] GEMM, the Sinkhorn kernel, a broadcast multiply + four-stream sum
// + cast, rms_norm over 4,096, then a batched [4, 4] x [4, 4096] FP32 matmul,
// a broadcast multiply, an add and a cast. Each FP32 [rows, 4, 4096] temporary
// is 268 MB at 4,096 rows.
//
// With FP32 Steel split-K on MLX 0.32.5, the default mixes normalized
// residuals in registers using the stock K partitions and fold order.
// The component fallbacks also keep master's arithmetic bit for bit:
//   normalize : BF16 residual -> FP32 x * inv in rms_looped order (1,024 lanes,
//               4 reads per 4,096-wide sweep, simd_sum, then a 32-way simd_sum),
//               the 24 mix columns stay on the same mx::matmul as master;
//   collapse  : Sinkhorn (the vf_glm53_sinkhorn code), pre-weighted four-stream
//               sum in MLX col_reduce_small order, BF16 cast and rms_single_row
//               with the BF16 norm weight, one threadgroup per row;
//   expand    : comb^T . residual as one zero-padded 8x8 FP32 simdgroup product
//               (the steel GEMM operand placement for K = 4), then a separately
//               rounded post * branch product, one add and one BF16 cast.
// The invariant arm (VESPERFORGE_GLM_HC_PREFILL_INVARIANT=1) replaces the 24 mix
// GEMM by an in-kernel sum over 32 fixed 512-wide K slices: results do not
// depend on the chunk length or the cohort layout but differ from master by
// a few ULP in the scores, so it needs the teacher-logit and answer gates.
//
// Each component passes a one-time bit-exact probe on its own GPU stream
// against the stock operators on synthetic inputs with the real layer
// weights. A component that fails (or fails to compile or launch) stays on
// the stock operators; the other components keep running.
// VESPERFORGE_GLM_HC_PREFILL=0 keeps every component on the stock operators.

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "precision.hpp"
#include "text_weights.hpp"

#include <mlx/config.h>
#include <mlx/version.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

namespace vf::glm_hc_prefill {

inline constexpr int streams = 4;
inline constexpr int hidden = 4096;
inline constexpr int width = streams * hidden;
inline constexpr int mixes = streams * (streams + 2);
inline constexpr int min_rows = 64;
inline constexpr int invariant_rows = 8;

struct Pre {
    Array branch; // [rows, 4096] BF16
    Array pre;    // [rows, 4] FP32
    Array post;   // [rows, 4] FP32
    Array comb;   // [rows, 4, 4] FP32
};

struct Status {
    bool probed = false;
    bool normalize = false;
    bool collapse = false;
    bool expand = false;
    bool invariant = false; // fused mix route used by glm53::hyper_prefill
    bool stock_tree = false;
    bool fixed_tree = false;
    int collapse_order = 0; // 0: sequential four-stream sum, 1: pairwise (two y lanes)
    int expand_mode = 0;    // 0: 8x8 simdgroup product, 1: sequential scalar sum
    bool chain = false;     // expand + next site's scores + collapse in one kernel
    bool fast_sinkhorn = false; // 16-lane SIMD Sinkhorn verified bit-exact
    bool any() const { return normalize || collapse || expand || invariant; }
};

inline Status& status_slot();

struct Counts {
    uint64_t calls = 0;
    uint64_t rows = 0;
    uint64_t normalize = 0;
    uint64_t collapse = 0;
    uint64_t expand = 0;
    uint64_t invariant = 0;
    uint64_t stock_tree = 0;
    uint64_t chain = 0;
};
inline thread_local Counts counts;

inline bool env_flag(const char* name, bool default_value) {
    const auto* setting = std::getenv(name);
    if (!setting) {
        return default_value;
    }
    const std::string_view value(setting);
    if (value == "1") {
        return true;
    }
    if (value == "0") {
        return false;
    }
    return default_value;
}

inline bool requested() { return env_flag("VESPERFORGE_GLM_HC_PREFILL", true); }
inline bool chain_requested() { return env_flag("VESPERFORGE_GLM_HC_PREFILL_CHAIN", true); }
inline bool invariant_requested() { return env_flag("VESPERFORGE_GLM_HC_PREFILL_INVARIANT", false); }
inline bool fast_sinkhorn_requested() { return env_flag("VESPERFORGE_GLM_HC_FAST_SINKHORN", true); }

inline bool eligible(const Array& residual, const Array& norm_weight) {
    return residual.ndim() == 3 && residual.shape(0) >= min_rows &&
        residual.shape(1) == streams && residual.shape(2) == hidden &&
        residual.dtype() == mx::bfloat16 && norm_weight.dtype() == residual.dtype() &&
        norm_weight.shape() == mx::Shape{hidden} && mx::default_device() == mx::Device::gpu;
}

inline bool weights_supported(const Array& fn, const Array& scale, const Array& base) {
    return fn.shape() == mx::Shape{mixes, width} &&
        (fn.dtype() == mx::float32 || fn.dtype() == mx::bfloat16) &&
        scale.size() == 3 && base.size() == mixes;
}

inline Array scalar(float value) { return mx::reshape(Array(value), {1}); }

// x * inv in rms_looped order; the result feeds master's FP32 mix GEMM.
inline Array normalize(const Array& residual, float eps) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm53_hc_prefill_normalize", {"x", "eps"}, {"z"},
        R"metal(
        constexpr uint K = 16384;
        const uint row = threadgroup_position_in_grid.x;
        const uint lid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        threadgroup float sums[32];
        threadgroup float inv_s[1];
        const device T* xr = x + size_t(row) * K + lid * 4;
        float acc = 0;
        for (uint r = 0; r < K; r += 4096) {
            for (int i = 0; i < 4; i++) {
                float xi = xr[i + r];
                acc += xi * xi;
            }
        }
        acc = simd_sum(acc);
        if (sg == 0) {
            sums[lane] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            sums[sg] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            acc = simd_sum(sums[lane]);
            if (lane == 0) {
                inv_s[0] = metal::precise::rsqrt(acc / K + eps[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = inv_s[0];
        device float* zr = z + size_t(row) * K + lid * 4;
        for (uint r = 0; r < K; r += 4096) {
            for (int i = 0; i < 4; i++) {
                float xi = xr[r + i];
                zr[r + i] = xi * inv;
            }
        }
        )metal");
    const int rows = residual.shape(0);
    ++counts.normalize;
    return kernel({mx::reshape(residual, {rows, width}), scalar(eps)}, {{rows, width}},
                  {mx::float32}, {1024 * rows, 1, 1}, {1024, 1, 1},
                  {{"T", residual.dtype()}}, std::nullopt, false, {})[0];
}

// Sinkhorn + pre-weighted collapse + BF16 rms_norm, one threadgroup per row.
inline Pre collapse(const Array& scores, const Array& residual, const Array& scale,
                    const Array& base, const Array& norm_weight, float eps, int order,
                    std::optional<bool> fast_sinkhorn = std::nullopt) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm53_hc_prefill_collapse",
        {"mixes", "x", "scale", "base", "norm", "eps"}, {"branch", "pre", "post", "comb"},
        R"metal(
        constexpr uint D = 4096;
        const uint row = threadgroup_position_in_grid.x;
        const uint lid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        threadgroup float pre_s[4];
        threadgroup float sums[32];
        threadgroup float inv_s[1];
        if (FAST_SINKHORN) {
            if (sg == 0u) {
                const bool active = lane < 16u;
                const uint local = lane & 15u;
                const uint r = local >> 2;
                const uint c = local & 3u;
                const uint offset = row * 24u;
                if (active) {
                    if (local < 4u) {
                        const float p = 1.f / (1.f + exp(-(mixes[offset + local] * scale[0] + base[local]))) + 1e-6f;
                        pre[row * 4 + local] = p;
                        pre_s[local] = p;
                    } else if (local < 8u) {
                        const uint i = local - 4u;
                        post[row * 4 + i] = 2.f / (1.f + exp(-(mixes[offset + 4 + i] * scale[1] + base[4 + i])));
                    }
                }
                const uint at = 8u + local;
                float v = active ? (mixes[offset + at] * scale[2] + base[at]) : 0.f;
                const uint row_base = r << 2;
                const float m0 = simd_shuffle(v, ushort(row_base + 0u));
                const float m1 = simd_shuffle(v, ushort(row_base + 1u));
                const float m2 = simd_shuffle(v, ushort(row_base + 2u));
                const float m3 = simd_shuffle(v, ushort(row_base + 3u));
                float maximum = max(-1.0e30f, m0);
                maximum = max(maximum, m1);
                maximum = max(maximum, m2);
                maximum = max(maximum, m3);
                v = exp(v - maximum);
                const float e0 = simd_shuffle(v, ushort(row_base + 0u));
                const float e1 = simd_shuffle(v, ushort(row_base + 1u));
                const float e2 = simd_shuffle(v, ushort(row_base + 2u));
                const float e3 = simd_shuffle(v, ushort(row_base + 3u));
                const float rsum = (((0.f + e0) + e1) + e2) + e3;
                v = v / rsum + 1e-6f;
                for (uint step = 0; step < 20; ++step) {
                    const float a0 = simd_shuffle(v, ushort(c + 0u));
                    const float a1 = simd_shuffle(v, ushort(c + 4u));
                    const float a2 = simd_shuffle(v, ushort(c + 8u));
                    const float a3 = simd_shuffle(v, ushort(c + 12u));
                    const float csum = (((1e-6f + a0) + a1) + a2) + a3;
                    v /= csum;
                    if (step + 1u == 20u) break;
                    const float b0 = simd_shuffle(v, ushort(row_base + 0u));
                    const float b1 = simd_shuffle(v, ushort(row_base + 1u));
                    const float b2 = simd_shuffle(v, ushort(row_base + 2u));
                    const float b3 = simd_shuffle(v, ushort(row_base + 3u));
                    const float bsum = (((1e-6f + b0) + b1) + b2) + b3;
                    v /= bsum;
                }
                if (active) {
                    comb[row * 16 + local] = v;
                }
            }
        } else if (lid == 0) {
            // vf_glm53_sinkhorn, unchanged.
            const uint offset = row * 24;
            float values[4][4];
            for (uint i = 0; i < 4; ++i) {
                const float p = 1.f / (1.f + exp(-(mixes[offset + i] * scale[0] + base[i]))) + 1e-6f;
                pre[row * 4 + i] = p;
                pre_s[i] = p;
                post[row * 4 + i] = 2.f / (1.f + exp(-(mixes[offset + 4 + i] * scale[1] + base[4 + i])));
                float maximum = -1.0e30f;
                for (uint j = 0; j < 4; ++j) {
                    const uint at = 8 + i * 4 + j;
                    values[i][j] = mixes[offset + at] * scale[2] + base[at];
                    maximum = max(maximum, values[i][j]);
                }
                float sum = 0.f;
                for (uint j = 0; j < 4; ++j) {
                    values[i][j] = exp(values[i][j] - maximum);
                    sum += values[i][j];
                }
                for (uint j = 0; j < 4; ++j) {
                    values[i][j] = values[i][j] / sum + 1e-6f;
                }
            }
            for (uint step = 0; step < 20; ++step) {
                for (uint j = 0; j < 4; ++j) {
                    float sum = 1e-6f;
                    for (uint i = 0; i < 4; ++i) sum += values[i][j];
                    for (uint i = 0; i < 4; ++i) values[i][j] /= sum;
                }
                if (step + 1 == 20) break;
                for (uint i = 0; i < 4; ++i) {
                    float sum = 1e-6f;
                    for (uint j = 0; j < 4; ++j) sum += values[i][j];
                    for (uint j = 0; j < 4; ++j) values[i][j] /= sum;
                }
            }
            for (uint i = 0; i < 4; ++i)
                for (uint j = 0; j < 4; ++j)
                    comb[row * 16 + i * 4 + j] = values[i][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // sum(pre[:, None] * fp32(residual), axis=1): each product is rounded
        // on its own (MLX materializes it), then col_reduce_small adds
        // op(value, total) from a zero total.
        const device T* xr = x + size_t(row) * 4 * D + lid * 4;
        T mixed[4];
        {
            #pragma clang fp contract(off)
            for (int i = 0; i < 4; ++i) {
                float product[4];
                for (int j = 0; j < 4; ++j) {
                    product[j] = pre_s[j] * static_cast<float>(xr[j * D + i]);
                }
                float total;
                if (ORDER == 0) {
                    total = 0.0f;
                    for (int j = 0; j < 4; ++j) total = product[j] + total;
                } else {
                    float even = 0.0f, odd = 0.0f;
                    even = product[0] + even;
                    odd = product[1] + odd;
                    even = product[2] + even;
                    odd = product[3] + odd;
                    total = odd + even;
                }
                mixed[i] = static_cast<T>(total);
            }
        }

        // rms_single_row(mixed, norm) with 1,024 lanes x 4 reads.
        float acc = 0;
        for (int i = 0; i < 4; i++) {
            float xi = mixed[i];
            acc += xi * xi;
        }
        acc = simd_sum(acc);
        if (sg == 0) {
            sums[lane] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            sums[sg] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            acc = simd_sum(sums[lane]);
            if (lane == 0) {
                inv_s[0] = metal::precise::rsqrt(acc / D + eps[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = inv_s[0];
        device T* out = branch + size_t(row) * D + lid * 4;
        const device T* w = norm + lid * 4;
        for (int i = 0; i < 4; i++) {
            out[i] = w[i] * static_cast<T>(mixed[i] * inv);
        }
        )metal");
    const int rows = residual.shape(0);
    const bool use_fast_sinkhorn =
        fast_sinkhorn.value_or(status_slot().fast_sinkhorn && fast_sinkhorn_requested());
    ++counts.collapse;
    auto out = kernel({scores, residual, scale, base, norm_weight, scalar(eps)},
                      {{rows, hidden}, {rows, streams}, {rows, streams}, {rows, streams, streams}},
                      {residual.dtype(), mx::float32, mx::float32, mx::float32},
                      {1024 * rows, 1, 1}, {1024, 1, 1},
                      {{"T", residual.dtype()}, {"ORDER", order},
                       {"FAST_SINKHORN", use_fast_sinkhorn ? 1 : 0}},
                      std::nullopt, false, {});
    return {out[0], out[1], out[2], out[3]};
}

// astype(comb^T . fp32(residual) + post[..., None] * fp32(branch)[:, None], BF16).
inline Array expand(const Array& residual, const Array& out, const Array& post,
                    const Array& comb, int mode) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm53_hc_prefill_expand", {"x", "branch", "post", "comb"}, {"y"},
        R"metal(
        constexpr uint D = 4096;
        const uint row = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        // simdgroup_matrix<float, 8, 8> element coordinates of this lane.
        const uint qid = lane / 4;
        const uint fm = (qid & 4) + (lane / 2) % 4;
        const uint fn = (qid & 2) * 2 + (lane % 2) * 2;
        const device float* c = comb + size_t(row) * 16;
        const device T* xr = x + size_t(row) * 4 * D;
        const device T* br = branch + size_t(row) * D;
        device T* yr = y + size_t(row) * 4 * D;
        if (MODE == 0) {
            // A[m][k] = comb[k][m] for m, k < 4; B[k][n] = residual[k][c0 + n]
            // for k < 4; every other operand element is zero.
            float2 a_values = 0.0f;
            if (fm < 4) {
                for (uint e = 0; e < 2; ++e) {
                    if (fn + e < 4) a_values[e] = c[(fn + e) * 4 + fm];
                }
            }
            simdgroup_matrix<float, 8, 8> a_matrix;
            reinterpret_cast<thread float2&>(a_matrix.thread_elements()) = a_values;
            const float p = fm < 4 ? post[size_t(row) * 4 + fm] : 0.0f;
            for (uint tile = sg; tile < D / 8; tile += 8) {
                const uint c0 = tile * 8 + fn;
                float2 b_values = 0.0f;
                if (fm < 4) {
                    b_values = float2(xr[fm * D + c0], xr[fm * D + c0 + 1]);
                }
                simdgroup_matrix<float, 8, 8> b_matrix;
                simdgroup_matrix<float, 8, 8> d_matrix;
                reinterpret_cast<thread float2&>(b_matrix.thread_elements()) = b_values;
                simdgroup_multiply_accumulate(d_matrix, a_matrix, b_matrix,
                                              simdgroup_matrix<float, 8, 8>(0.0f));
                const float2 carried = reinterpret_cast<thread float2&>(d_matrix.thread_elements());
                if (fm < 4) {
                    #pragma clang fp contract(off)
                    const float injected0 = p * static_cast<float>(br[c0]);
                    const float injected1 = p * static_cast<float>(br[c0 + 1]);
                    const float value0 = carried.x + injected0;
                    const float value1 = carried.y + injected1;
                    yr[fm * D + c0] = static_cast<T>(value0);
                    yr[fm * D + c0 + 1] = static_cast<T>(value1);
                }
            }
        } else {
            #pragma clang fp contract(off)
            const uint tid = sg * 32 + lane;
            for (uint i = tid; i < 4 * D; i += 256) {
                const uint s = i / D;
                const uint d = i % D;
                float carried = 0.0f;
                for (uint t = 0; t < 4; ++t) {
                    const float product = c[t * 4 + s] * static_cast<float>(xr[t * D + d]);
                    carried = carried + product;
                }
                const float injected = post[size_t(row) * 4 + s] * static_cast<float>(br[d]);
                const float value = carried + injected;
                yr[i] = static_cast<T>(value);
            }
        }
        )metal",
        R"metal(
        #include <metal_simdgroup>
        #include <metal_simdgroup_matrix>
        )metal");
    const int rows = residual.shape(0);
    ++counts.expand;
    return kernel({residual, out, post, comb}, {residual.shape()}, {residual.dtype()},
                  {256, rows, 1}, {256, 1, 1}, {{"T", residual.dtype()}, {"MODE", mode}},
                  std::nullopt, false, {})[0];
}

// Form x * inv in FP32 in the MMA operand registers. Each simdgroup
// accumulates one K partition for an 8-row tile, then folds the partials
// in partition order.
inline Array mix_scores(const Array& residual, const Array& fn, float eps,
                        int partitions, bool stock_tree) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm53_hc_prefill_invariant_mix", {"x", "fn", "eps", "n_rows"}, {"scores"},
        R"metal(
        constexpr uint K = 16384;
        constexpr uint MIX = 24;
        constexpr uint RM = 8;
        constexpr uint SLICE = K / PARTS;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint row0 = threadgroup_position_in_grid.x * RM;
        const uint nrows = uint(n_rows);
        threadgroup float lsum[RM][32];
        threadgroup float inv_s[RM];
        threadgroup float part[PARTS][RM][MIX];

        for (uint m = 0; m < RM; ++m) {
            if (row0 + m >= nrows) break;
            const device T* xr = x + size_t(row0 + m) * K + tid * 4;
            float acc = 0;
            for (uint r = 0; r < K; r += 4096) {
                for (int i = 0; i < 4; i++) {
                    float xi = xr[i + r];
                    acc += xi * xi;
                }
            }
            acc = simd_sum(acc);
            if (lane == 0) lsum[m][sg] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < RM && row0 + sg < nrows) {
            const float acc = simd_sum(lsum[sg][lane]);
            if (lane == 0) inv_s[sg] = metal::precise::rsqrt(acc / K + eps[0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < PARTS) {
            const uint qid = lane / 4;
            const uint fm = (qid & 4) + (lane / 2) % 4;
            const uint fn_ = (qid & 2) * 2 + (lane % 2) * 2;
            const bool ok = row0 + fm < nrows;
            const float inv = ok ? inv_s[fm] : 0.0f;
            const device T* xa = x + size_t(ok ? row0 + fm : row0) * K;
            simdgroup_matrix<float, 8, 8> a_matrix;
            simdgroup_matrix<float, 8, 8> b_matrix[3];
            simdgroup_matrix<float, 8, 8> c_matrix[3];
            for (int j = 0; j < 3; ++j) c_matrix[j] = simdgroup_matrix<float, 8, 8>(0.0f);
            const uint kbeg = sg * SLICE;
            for (uint k0 = kbeg; k0 < kbeg + SLICE; k0 += 8) {
                float2 a_values = 0.0f;
                if (ok) {
                    float x0 = xa[k0 + fn_];
                    float x1 = xa[k0 + fn_ + 1];
                    a_values = float2(x0 * inv, x1 * inv);
                }
                reinterpret_cast<thread float2&>(a_matrix.thread_elements()) = a_values;
                for (int j = 0; j < 3; ++j) {
                    const uint col = j * 8 + fn_;
                    const float2 b_values = float2(static_cast<float>(fn[size_t(col) * K + k0 + fm]),
                                                   static_cast<float>(fn[size_t(col + 1) * K + k0 + fm]));
                    reinterpret_cast<thread float2&>(b_matrix[j].thread_elements()) = b_values;
                    simdgroup_multiply_accumulate(c_matrix[j], a_matrix, b_matrix[j], c_matrix[j]);
                }
            }
            for (int j = 0; j < 3; ++j) {
                simdgroup_store(c_matrix[j], &part[sg][0][j * 8], MIX);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < RM * MIX) {
            const uint m = tid / MIX;
            const uint j = tid % MIX;
            if (row0 + m < nrows) {
                float total = STOCK ? 0.0f : part[0][m][j];
                for (uint q = STOCK ? 0u : 1u; q < PARTS; ++q) total += part[q][m][j];
                scores[size_t(row0 + m) * MIX + j] = total;
            }
        }
        )metal",
        R"metal(
        #include <metal_simdgroup>
        #include <metal_simdgroup_matrix>
        )metal");
    const int rows = residual.shape(0);
    const int groups = (rows + invariant_rows - 1) / invariant_rows;
    return kernel({mx::reshape(residual, {rows, width}), fn, scalar(eps), Array(rows)},
                  {{rows, mixes}}, {mx::float32}, {1024 * groups, 1, 1}, {1024, 1, 1},
                  {{"T", residual.dtype()}, {"PARTS", partitions}, {"STOCK", stock_tree}},
                  std::nullopt, false, {})[0];
}

// Three sites' worth of streaming in one pass over 8-row tiles: the previous
// site's write (expand), this site's FP32 mix scores (the stock-tree or fixed
// K partitions of mix_scores) and its Sinkhorn + collapse + BF16 rms_norm.
// The new residual is written once and read back by the same threadgroup
// while it is still cached, instead of three full DRAM sweeps by three
// kernels. Every element follows the arithmetic of expand(), mix_scores() and
// collapse() op for op, so the outputs are bit-identical to running them in
// sequence (the probe checks it).
struct Chain {
    Array residual; // [rows, 4, 4096] BF16, the previous site's write
    Pre pre;
};

inline int chain_tile_rows = [] {
    const auto* value = std::getenv("VESPERFORGE_GLM_HC_PREFILL_CHAIN_ROWS");
    return value && std::string_view(value) == "8" ? 8 : 16;
}();

inline int chain_threads = [] {
    const auto* value = std::getenv("VESPERFORGE_GLM_HC_PREFILL_CHAIN_THREADS");
    return value && std::string_view(value) == "512" ? 512 : 256;
}();

inline bool chain_fused_squares = [] {
    const auto* value = std::getenv("VESPERFORGE_GLM_HC_PREFILL_CHAIN_FUSED_SQ");
    return !(value && std::string_view(value) == "0");
}();

inline Chain chain(const Array& residual, const Array& out, const Array& post, const Array& comb,
                   const Array& fn, const Array& scale, const Array& base,
                   const Array& norm_weight, float eps, int partitions, bool stock_tree,
                   int expand_mode, int collapse_order,
                   std::optional<bool> fast_sinkhorn = std::nullopt) {
    // 256 (or 512) threads per 8-row tile, so several tiles in different
    // phases share a GPU core. The reductions that ran over 1,024 lanes run
    // here over 1,024 / THREADS virtual lanes per thread (virtual lane
    // v = tid + THREADS * i, simdgroup sg + THREADS / 32 * i), feeding
    // simd_sum the same values in the same lanes.
    static const auto kernel = vf::metal_kernel(
        "vf_glm53_hc_prefill_chain",
        {"x", "out", "post_in", "comb_in", "fn", "scale", "base", "norm", "eps", "n_rows"},
        {"y", "branch", "pre", "post", "comb"},
        R"metal(
        constexpr uint D = 4096;
        constexpr uint K = 16384;
        constexpr uint MIX = 24;
        constexpr uint RT = RM / 8; // 8-row simdgroup-matrix tiles sharing each weight load
        constexpr uint NSG = THREADS / 32;
        constexpr uint V = 1024 / THREADS; // virtual 1,024-lane threadgroup
        constexpr uint SLICE = K / PARTS;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint row0 = threadgroup_position_in_grid.x * RM;
        const uint nrows = uint(n_rows);
        const uint rows_here = min(uint(RM), nrows - row0);
        threadgroup float inv_s[RM];
        // Use the same storage for the expand chunk and the score reductions.
        constexpr uint CHUNK = THREADS * 4;
        constexpr uint PART_FLOATS = PARTS * RM * MIX;
        constexpr uint CHUNK_FLOATS = FUSED ? CHUNK * 4 * sizeof(T) / 4 : 0;
        threadgroup float scratch[PART_FLOATS > CHUNK_FLOATS ? PART_FLOATS : CHUNK_FLOATS];
        threadgroup float (*part)[RM][MIX] = reinterpret_cast<threadgroup float (*)[RM][MIX]>(scratch);
        threadgroup float (*lsum)[32] = reinterpret_cast<threadgroup float (*)[32]>(scratch);
        threadgroup T* ychunk = reinterpret_cast<threadgroup T*>(scratch);
        threadgroup float mixes[RM * MIX];
        threadgroup float pre_s[RM][4];
        threadgroup float rinv;
        // FUSED: the expand pass also keeps one THREADS * 4-column chunk of the
        // row (4 streams) in `ychunk` and sums its squares as rms_looped does,
        // so the separate sum-of-squares sweep over y is skipped.

        // 1. expand (the previous site's write), row by row, as expand().
        {
            const uint qid = lane / 4;
            const uint fm = (qid & 4) + (lane / 2) % 4;
            const uint fcol = (qid & 2) * 2 + (lane % 2) * 2;
            float square_sums[RM][V];
            for (uint m = 0; m < rows_here; ++m) {
                const uint row = row0 + m;
                const device float* c = comb_in + size_t(row) * 16;
                const device T* xr = x + size_t(row) * 4 * D;
                const device T* br = out + size_t(row) * D;
                device T* yr = y + size_t(row) * 4 * D;
                if (MODE == 0 && FUSED) {
                    float2 a_values = 0.0f;
                    if (fm < 4) {
                        for (uint e = 0; e < 2; ++e) {
                            if (fcol + e < 4) a_values[e] = c[(fcol + e) * 4 + fm];
                        }
                    }
                    simdgroup_matrix<float, 8, 8> a_matrix;
                    reinterpret_cast<thread float2&>(a_matrix.thread_elements()) = a_values;
                    const float p = fm < 4 ? post_in[size_t(row) * 4 + fm] : 0.0f;
                    constexpr uint U = 4;
                    constexpr uint TILES = CHUNK / 8;
                    for (uint v = 0; v < V; ++v) {
                        for (uint tile0 = v * TILES + sg; tile0 < (v + 1) * TILES; tile0 += NSG * U) {
                            float2 b_values[U];
                            float2 o_values[U];
                            for (uint u = 0; u < U; ++u) {
                                const uint c0 = (tile0 + NSG * u) * 8 + fcol;
                                b_values[u] = 0.0f;
                                o_values[u] = 0.0f;
                                if (fm < 4) {
                                    b_values[u] = float2(xr[fm * D + c0], xr[fm * D + c0 + 1]);
                                    o_values[u] = float2(br[c0], br[c0 + 1]);
                                }
                            }
                            for (uint u = 0; u < U; ++u) {
                                const uint c0 = (tile0 + NSG * u) * 8 + fcol;
                                simdgroup_matrix<float, 8, 8> b_matrix;
                                simdgroup_matrix<float, 8, 8> d_matrix;
                                reinterpret_cast<thread float2&>(b_matrix.thread_elements()) = b_values[u];
                                simdgroup_multiply_accumulate(d_matrix, a_matrix, b_matrix,
                                                              simdgroup_matrix<float, 8, 8>(0.0f));
                                const float2 carried = reinterpret_cast<thread float2&>(d_matrix.thread_elements());
                                if (fm < 4) {
                                    #pragma clang fp contract(off)
                                    const float injected0 = p * o_values[u].x;
                                    const float injected1 = p * o_values[u].y;
                                    const T value0 = static_cast<T>(carried.x + injected0);
                                    const T value1 = static_cast<T>(carried.y + injected1);
                                    yr[fm * D + c0] = value0;
                                    yr[fm * D + c0 + 1] = value1;
                                    ychunk[fm * CHUNK + c0 - v * CHUNK] = value0;
                                    ychunk[fm * CHUNK + c0 - v * CHUNK + 1] = value1;
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float acc = 0;
                        for (uint r = 0; r < 4; ++r) {
                            for (int i = 0; i < 4; i++) {
                                float xi = ychunk[r * CHUNK + tid * 4 + i];
                                acc += xi * xi;
                            }
                        }
                        acc = simd_sum(acc);
                        if (lane == 0) square_sums[m][v] = acc;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                } else if (MODE == 0) {
                    float2 a_values = 0.0f;
                    if (fm < 4) {
                        for (uint e = 0; e < 2; ++e) {
                            if (fcol + e < 4) a_values[e] = c[(fcol + e) * 4 + fm];
                        }
                    }
                    simdgroup_matrix<float, 8, 8> a_matrix;
                    reinterpret_cast<thread float2&>(a_matrix.thread_elements()) = a_values;
                    const float p = fm < 4 ? post_in[size_t(row) * 4 + fm] : 0.0f;
                    constexpr uint U = 4;
                    for (uint tile0 = sg; tile0 < D / 8; tile0 += NSG * U) {
                        float2 b_values[U];
                        float2 o_values[U];
                        for (uint u = 0; u < U; ++u) {
                            const uint c0 = (tile0 + NSG * u) * 8 + fcol;
                            b_values[u] = 0.0f;
                            o_values[u] = 0.0f;
                            if (fm < 4) {
                                b_values[u] = float2(xr[fm * D + c0], xr[fm * D + c0 + 1]);
                                o_values[u] = float2(br[c0], br[c0 + 1]);
                            }
                        }
                        for (uint u = 0; u < U; ++u) {
                            const uint c0 = (tile0 + NSG * u) * 8 + fcol;
                            simdgroup_matrix<float, 8, 8> b_matrix;
                            simdgroup_matrix<float, 8, 8> d_matrix;
                            reinterpret_cast<thread float2&>(b_matrix.thread_elements()) = b_values[u];
                            simdgroup_multiply_accumulate(d_matrix, a_matrix, b_matrix,
                                                          simdgroup_matrix<float, 8, 8>(0.0f));
                            const float2 carried = reinterpret_cast<thread float2&>(d_matrix.thread_elements());
                            if (fm < 4) {
                                #pragma clang fp contract(off)
                                const float injected0 = p * o_values[u].x;
                                const float injected1 = p * o_values[u].y;
                                const float value0 = carried.x + injected0;
                                const float value1 = carried.y + injected1;
                                yr[fm * D + c0] = static_cast<T>(value0);
                                yr[fm * D + c0 + 1] = static_cast<T>(value1);
                            }
                        }
                    }
                } else {
                    #pragma clang fp contract(off)
                    for (uint i = tid; i < 4 * D; i += THREADS) {
                        const uint s = i / D;
                        const uint d = i % D;
                        float carried = 0.0f;
                        for (uint t = 0; t < 4; ++t) {
                            const float product = c[t * 4 + s] * static_cast<float>(xr[t * D + d]);
                            carried = carried + product;
                        }
                        const float injected = post_in[size_t(row) * 4 + s] * static_cast<float>(br[d]);
                        const float value = carried + injected;
                        yr[i] = static_cast<T>(value);
                    }
                }
            }
            if (MODE == 0 && FUSED && lane == 0) {
                for (uint m = 0; m < rows_here; ++m) {
                    for (uint v = 0; v < V; ++v) lsum[m][sg + NSG * v] = square_sums[m][v];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // 2. FP32 mix scores of the new residual (mix_scores' arithmetic).
        for (uint m = 0; m < (FUSED && MODE == 0 ? 0u : rows_here); ++m) {
            for (uint v = 0; v < V; ++v) {
                const device T* xr = y + size_t(row0 + m) * K + (tid + THREADS * v) * 4;
                float acc = 0;
                for (uint r = 0; r < K; r += 4096) {
                    for (int i = 0; i < 4; i++) {
                        float xi = xr[i + r];
                        acc += xi * xi;
                    }
                }
                acc = simd_sum(acc);
                if (lane == 0) lsum[m][sg + NSG * v] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = sg; r < rows_here; r += NSG) {
            const float acc = simd_sum(lsum[r][lane]);
            if (lane == 0) inv_s[r] = metal::precise::rsqrt(acc / K + eps[0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Share each residual tile across the three blocks of mix weights.
        for (uint q = sg; q < PARTS; q += NSG) {
            const uint qid = lane / 4;
            const uint fm = (qid & 4) + (lane / 2) % 4;
            const uint fn_ = (qid & 2) * 2 + (lane % 2) * 2;
            bool ok[RT];
            float inv[RT];
            const device T* xa[RT];
            simdgroup_matrix<float, 8, 8> c_matrix[RT][3];
            for (uint t = 0; t < RT; ++t) {
                ok[t] = t * 8 + fm < rows_here;
                inv[t] = ok[t] ? inv_s[t * 8 + fm] : 0.0f;
                xa[t] = y + size_t(ok[t] ? row0 + t * 8 + fm : row0 + t * 8) * K;
                for (uint j = 0; j < 3; ++j) c_matrix[t][j] = simdgroup_matrix<float, 8, 8>(0.0f);
            }
            const uint kbeg = q * SLICE;
            constexpr uint U = 4 / RT;
            for (uint k0 = kbeg; k0 < kbeg + SLICE; k0 += 8 * U) {
                float2 a_values[U][RT];
                float2 b_values[U][3];
                for (uint u = 0; u < U; ++u) {
                    const uint k = k0 + 8 * u;
                    for (uint t = 0; t < RT; ++t) {
                        a_values[u][t] = 0.0f;
                        if (ok[t]) {
                            float x0 = xa[t][k + fn_];
                            float x1 = xa[t][k + fn_ + 1];
                            a_values[u][t] = float2(x0 * inv[t], x1 * inv[t]);
                        }
                    }
                    for (uint j = 0; j < 3; ++j) {
                        const uint col = j * 8 + fn_;
                        b_values[u][j] = float2(static_cast<float>(fn[size_t(col) * K + fm + k]),
                                                static_cast<float>(fn[size_t(col + 1) * K + fm + k]));
                    }
                }
                for (uint u = 0; u < U; ++u) {
                    for (uint t = 0; t < RT; ++t) {
                        simdgroup_matrix<float, 8, 8> a_matrix;
                        reinterpret_cast<thread float2&>(a_matrix.thread_elements()) = a_values[u][t];
                        for (uint j = 0; j < 3; ++j) {
                            simdgroup_matrix<float, 8, 8> b_matrix;
                            reinterpret_cast<thread float2&>(b_matrix.thread_elements()) = b_values[u][j];
                            simdgroup_multiply_accumulate(c_matrix[t][j], a_matrix, b_matrix, c_matrix[t][j]);
                        }
                    }
                }
            }
            for (uint t = 0; t < RT; ++t) {
                for (uint j = 0; j < 3; ++j) {
                    simdgroup_store(c_matrix[t][j], &part[q][t * 8][j * 8], MIX);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < RM * MIX; e += THREADS) {
            const uint m = e / MIX;
            const uint j = e % MIX;
            if (m < rows_here) {
                float total = STOCK ? 0.0f : part[0][m][j];
                for (uint q = STOCK ? 0u : 1u; q < PARTS; ++q) total += part[q][m][j];
                mixes[m * MIX + j] = total;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Sinkhorn of each row: 16 SIMD lanes per row (2 rows per 32-lane
        // simdgroup, zero idle threads at 256 threads / 16 rows) or single-thread reference.
        if (FAST_SINKHORN) {
            const uint m = tid >> 4;
            const bool active = m < rows_here;
            const uint lane_base = lane & 16u;
            const uint local = lane & 15u;
            const uint r = local >> 2;
            const uint c = local & 3u;
            const uint row = row0 + m;
            const uint offset = m * 24u;
            if (active) {
                if (local < 4u) {
                    const float p = 1.f / (1.f + exp(-(mixes[offset + local] * scale[0] + base[local]))) + 1e-6f;
                    pre[row * 4 + local] = p;
                    pre_s[m][local] = p;
                } else if (local < 8u) {
                    const uint i = local - 4u;
                    post[row * 4 + i] = 2.f / (1.f + exp(-(mixes[offset + 4 + i] * scale[1] + base[4 + i])));
                }
            }
            const uint at = 8u + local;
            float v = active ? (mixes[offset + at] * scale[2] + base[at]) : 0.f;
            const uint row_base = lane_base + (r << 2);
            const uint col_base = lane_base + c;
            const float m0 = simd_shuffle(v, ushort(row_base + 0u));
            const float m1 = simd_shuffle(v, ushort(row_base + 1u));
            const float m2 = simd_shuffle(v, ushort(row_base + 2u));
            const float m3 = simd_shuffle(v, ushort(row_base + 3u));
            float maximum = max(-1.0e30f, m0);
            maximum = max(maximum, m1);
            maximum = max(maximum, m2);
            maximum = max(maximum, m3);
            v = exp(v - maximum);
            const float e0 = simd_shuffle(v, ushort(row_base + 0u));
            const float e1 = simd_shuffle(v, ushort(row_base + 1u));
            const float e2 = simd_shuffle(v, ushort(row_base + 2u));
            const float e3 = simd_shuffle(v, ushort(row_base + 3u));
            const float rsum = (((0.f + e0) + e1) + e2) + e3;
            v = v / rsum + 1e-6f;
            for (uint step = 0; step < 20; ++step) {
                const float a0 = simd_shuffle(v, ushort(col_base + 0u));
                const float a1 = simd_shuffle(v, ushort(col_base + 4u));
                const float a2 = simd_shuffle(v, ushort(col_base + 8u));
                const float a3 = simd_shuffle(v, ushort(col_base + 12u));
                const float csum = (((1e-6f + a0) + a1) + a2) + a3;
                v /= csum;
                if (step + 1u == 20u) break;
                const float b0 = simd_shuffle(v, ushort(row_base + 0u));
                const float b1 = simd_shuffle(v, ushort(row_base + 1u));
                const float b2 = simd_shuffle(v, ushort(row_base + 2u));
                const float b3 = simd_shuffle(v, ushort(row_base + 3u));
                const float bsum = (((1e-6f + b0) + b1) + b2) + b3;
                v /= bsum;
            }
            if (active) {
                comb[row * 16 + local] = v;
            }
        } else if (tid < rows_here) {
            const uint row = row0 + tid;
            const uint offset = tid * 24;
            float values[4][4];
            for (uint i = 0; i < 4; ++i) {
                const float p = 1.f / (1.f + exp(-(mixes[offset + i] * scale[0] + base[i]))) + 1e-6f;
                pre[row * 4 + i] = p;
                pre_s[tid][i] = p;
                post[row * 4 + i] = 2.f / (1.f + exp(-(mixes[offset + 4 + i] * scale[1] + base[4 + i])));
                float maximum = -1.0e30f;
                for (uint j = 0; j < 4; ++j) {
                    const uint at = 8 + i * 4 + j;
                    values[i][j] = mixes[offset + at] * scale[2] + base[at];
                    maximum = max(maximum, values[i][j]);
                }
                float sum = 0.f;
                for (uint j = 0; j < 4; ++j) {
                    values[i][j] = exp(values[i][j] - maximum);
                    sum += values[i][j];
                }
                for (uint j = 0; j < 4; ++j) {
                    values[i][j] = values[i][j] / sum + 1e-6f;
                }
            }
            for (uint step = 0; step < 20; ++step) {
                for (uint j = 0; j < 4; ++j) {
                    float sum = 1e-6f;
                    for (uint i = 0; i < 4; ++i) sum += values[i][j];
                    for (uint i = 0; i < 4; ++i) values[i][j] /= sum;
                }
                if (step + 1 == 20) break;
                for (uint i = 0; i < 4; ++i) {
                    float sum = 1e-6f;
                    for (uint j = 0; j < 4; ++j) sum += values[i][j];
                    for (uint j = 0; j < 4; ++j) values[i][j] /= sum;
                }
            }
            for (uint i = 0; i < 4; ++i)
                for (uint j = 0; j < 4; ++j)
                    comb[row * 16 + i * 4 + j] = values[i][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Pre-weighted collapse + BF16 rms_norm (collapse's arithmetic), row by row.
        for (uint m = 0; m < rows_here; ++m) {
            T mixed[V][4];
            for (uint v = 0; v < V; ++v) {
                const uint lid = tid + THREADS * v;
                const device T* xr = y + size_t(row0 + m) * 4 * D + lid * 4;
                {
                    #pragma clang fp contract(off)
                    for (int i = 0; i < 4; ++i) {
                        float product[4];
                        for (int j = 0; j < 4; ++j) {
                            product[j] = pre_s[m][j] * static_cast<float>(xr[j * D + i]);
                        }
                        float total;
                        if (ORDER == 0) {
                            total = 0.0f;
                            for (int j = 0; j < 4; ++j) total = product[j] + total;
                        } else {
                            float even = 0.0f, odd = 0.0f;
                            even = product[0] + even;
                            odd = product[1] + odd;
                            even = product[2] + even;
                            odd = product[3] + odd;
                            total = odd + even;
                        }
                        mixed[v][i] = static_cast<T>(total);
                    }
                }
                float acc = 0;
                for (int i = 0; i < 4; i++) {
                    float xi = mixed[v][i];
                    acc += xi * xi;
                }
                acc = simd_sum(acc);
                if (lane == 0) scratch[sg + NSG * v] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                const float acc = simd_sum(scratch[lane]);
                if (lane == 0) rinv = metal::precise::rsqrt(acc / D + eps[0]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv = rinv;
            for (uint v = 0; v < V; ++v) {
                const uint lid = tid + THREADS * v;
                device T* o = branch + size_t(row0 + m) * D + lid * 4;
                const device T* w = norm + lid * 4;
                for (int i = 0; i < 4; i++) {
                    o[i] = w[i] * static_cast<T>(mixed[v][i] * inv);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        )metal",
        R"metal(
        #include <metal_simdgroup>
        #include <metal_simdgroup_matrix>
        )metal");
    const int rows = residual.shape(0);
    // Keep the stock split-K partials at or below 12 KiB per threadgroup.
    const int tile_rows = partitions <= 8 ? chain_tile_rows : invariant_rows;
    const int groups = (rows + tile_rows - 1) / tile_rows;
    const bool use_fast_sinkhorn =
        fast_sinkhorn.value_or(status_slot().fast_sinkhorn && fast_sinkhorn_requested());
    ++counts.chain;
    auto out_arrays = kernel(
        {residual, out, post, comb, fn, scale, base, norm_weight, scalar(eps), Array(rows)},
        {residual.shape(), {rows, hidden}, {rows, streams}, {rows, streams}, {rows, streams, streams}},
        {residual.dtype(), residual.dtype(), mx::float32, mx::float32, mx::float32},
        {chain_threads * groups, 1, 1}, {chain_threads, 1, 1},
        {{"T", residual.dtype()}, {"PARTS", partitions}, {"STOCK", stock_tree},
         {"MODE", expand_mode}, {"ORDER", collapse_order}, {"THREADS", chain_threads}, {"RM", tile_rows},
         {"FUSED", chain_fused_squares}, {"FAST_SINKHORN", use_fast_sinkhorn ? 1 : 0}},
        std::nullopt, false, {});
    return {out_arrays[0], {out_arrays[1], out_arrays[2], out_arrays[3], out_arrays[4]}};
}

inline Array fixed_tree_scores(const Array& residual, const Array& fn, float eps) {
    return mix_scores(residual, fn, eps, 32, false);
}

inline bool stock_tree_requested() {
    return env_flag("VESPERFORGE_GLM_HC_PREFILL_STOCK_TREE", true);
}

inline bool stock_tree_version() {
    static const bool supported = std::string_view(mx::version()) == "0.32.5";
    return supported;
}

// MLX 0.32.5's FP32 (TF32 disabled) Steel split-K route uses BK=16,
// partitions based on logical 32x32 tiles, then a serial FP32 sum from zero.
inline int stock_tree_partitions(int rows) {
    const unsigned row_tiles = (rows + 31) / 32;
    return std::clamp(int(std::bit_ceil((width / 16) / row_tiles)), 2, 32);
}

inline Array stock_tree_scores(const Array& residual, const Array& fn, float eps) {
    return mix_scores(residual, fn, eps, stock_tree_partitions(residual.shape(0)), true);
}

inline bool same_bits(const Array& lhs, const Array& rhs) {
    if (lhs.dtype() != rhs.dtype() || lhs.shape() != rhs.shape()) {
        return false;
    }
    const auto bits = lhs.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return mx::array_equal(mx::view(lhs, bits), mx::view(rhs, bits)).item<bool>();
}

struct StatusKey {
    uint64_t generation = 0;
    int fn_dtype = 0;
    int scale_dtype = 0;
    int base_dtype = 0;
    int norm_dtype = 0;
    uint32_t env_bits = 0;

    bool operator==(const StatusKey&) const = default;
};

struct StatusKeyHash {
    size_t operator()(const StatusKey& key) const noexcept {
        size_t h = std::hash<uint64_t>{}(key.generation);
        auto mix = [&](uint64_t v) {
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(static_cast<uint64_t>(key.fn_dtype));
        mix(static_cast<uint64_t>(key.scale_dtype));
        mix(static_cast<uint64_t>(key.base_dtype));
        mix(static_cast<uint64_t>(key.norm_dtype));
        mix(static_cast<uint64_t>(key.env_bits));
        return h;
    }
};

inline Status& last_status() {
    static thread_local Status last;
    return last;
}

inline uint64_t& last_generation() {
    static thread_local uint64_t gen = 0;
    return gen;
}

inline Status& status_slot() {
    static thread_local Status unprobed;
    const uint64_t current = vf::precision::current().model_generation;
    if (current != 0 && current != last_generation()) {
        unprobed = Status{};
        return unprobed;
    }
    return last_status();
}

inline void purge_tls_state() {
    last_status() = Status{};
    last_generation() = 0;
}

// The existing GLM caller uses this entry point for fused HC scores. The
// invariant switch still selects the fixed tree when explicitly requested.
inline Array invariant_scores(const Array& residual, const Array& fn, float eps) {
    const auto& status = status_slot();
    if (status.fixed_tree && invariant_requested()) {
        ++counts.invariant;
        return fixed_tree_scores(residual, fn, eps);
    }
    if (status.stock_tree && stock_tree_requested() && residual.shape(0) <= 4096 &&
        mx::config::get("MLX_ENABLE_TF32", 1) == 0) {
        ++counts.stock_tree;
        return stock_tree_scores(residual, fn, eps);
    }
    const auto rows = residual.shape(0);
    auto normalized = status.normalize
        ? normalize(residual, eps)
        : mx::fast::rms_norm(mx::reshape(mx::astype(residual, mx::float32), {rows, width}),
                             std::nullopt, eps);
    return mx::matmul(normalized, mx::transpose(mx::astype(fn, mx::float32)));
}

// The K partitions the chained scores must use to equal invariant_scores(),
// or nullopt when that route is a stock matmul (nothing to chain).
struct ChainScores {
    int partitions;
    bool stock_tree;
};

// Below this the 8-row tiles leave the GPU underfilled and the separate
// kernels are faster (the chain pays off at full cohorts).
inline constexpr int chain_min_rows = 2048;

inline std::optional<ChainScores> chain_scores(int rows) {
    const auto& status = status_slot();
    if (!status.chain || !chain_requested() || rows < chain_min_rows) {
        return std::nullopt;
    }
    if (status.fixed_tree && invariant_requested()) {
        return ChainScores{32, false};
    }
    if (status.stock_tree && stock_tree_requested() && rows <= 4096 &&
        mx::config::get("MLX_ENABLE_TF32", 1) == 0) {
        return ChainScores{stock_tree_partitions(rows), true};
    }
    return std::nullopt;
}

inline std::unordered_map<StatusKey, std::unique_ptr<Status>, StatusKeyHash>& status_cache() {
    static std::unordered_map<StatusKey, std::unique_ptr<Status>, StatusKeyHash> cache;
    return cache;
}

inline std::mutex& probe_mutex() {
    static std::mutex mutex;
    return mutex;
}

inline void erase_generation(uint64_t generation) {
    if (generation == 0) {
        return;
    }
    std::lock_guard lock(probe_mutex());
    std::erase_if(status_cache(), [generation](const auto& entry) {
        return entry.first.generation == generation;
    });
}

// Per-model/dtype probe against master's operators. `prepare(residual)` returns the
// stock HyperInput (branch, post, comb) and `finish(input, out)` the stock write.
template<class Prepare, class Finish>
const Status& status(const Array& fn, const Array& scale, const Array& base,
                     const Array& norm_weight, float eps, Prepare&& prepare, Finish&& finish,
                     uint64_t generation = 0) {
    static const Status ineligible{};
    const uint64_t active_gen = generation ? generation : vf::precision::current().model_generation;
    if (!requested() || mx::default_device() != mx::Device::gpu ||
        !weights_supported(fn, scale, base) ||
        norm_weight.dtype() != mx::bfloat16 ||
        norm_weight.shape() != mx::Shape{hidden}) {
        last_status() = ineligible;
        last_generation() = active_gen;
        return ineligible;
    }
    const uint32_t env_bits =
        (chain_requested() ? 1u : 0u) |
        (invariant_requested() ? 2u : 0u) |
        (fast_sinkhorn_requested() ? 4u : 0u) |
        (stock_tree_requested() ? 8u : 0u) |
        (stock_tree_version() ? 16u : 0u);
    const StatusKey cache_key{
        active_gen,
        static_cast<int>(fn.dtype().val()),
        static_cast<int>(scale.dtype().val()),
        static_cast<int>(base.dtype().val()),
        static_cast<int>(norm_weight.dtype().val()),
        env_bits,
    };
    std::lock_guard lock(probe_mutex());
    auto& slot = status_cache()[cache_key];
    if (!slot) {
        slot = std::make_unique<Status>();
    }
    auto& status = *slot;
    if (status.probed) {
        last_status() = status;
        last_generation() = active_gen;
        return status;
    }
    const auto probe_stream = vf::new_stream(mx::Device::gpu);
    mx::StreamContext context(probe_stream);
    std::string failed;
    try {
        constexpr int rows = 67; // not a multiple of the 8-row invariant tile
        const auto [residual_key, out_key] = mx::random::split(mx::random::key(0x6c6d3533));
        const auto residual = mx::astype(
            mx::random::normal({rows, streams, hidden}, mx::float32, 0.f, 1.f, residual_key),
            mx::bfloat16);
        const auto out = mx::astype(
            mx::random::normal({rows, hidden}, mx::float32, 0.f, 1.f, out_key), mx::bfloat16);
        mx::eval(residual, out);
        const auto normalized = mx::fast::rms_norm(
            mx::reshape(mx::astype(residual, mx::float32), {rows, width}), std::nullopt, eps);
        const auto scores = mx::matmul(normalized, mx::transpose(mx::astype(fn, mx::float32)));
        const auto stock = prepare(residual);
        const auto written = finish(stock, out);
        mx::eval(normalized, scores, stock.branch, stock.post, stock.comb, written);
        const auto scale32 = mx::astype(scale, mx::float32);
        const auto base32 = mx::astype(base, mx::float32);
        try {
            status.normalize = same_bits(normalize(residual, eps), normalized);
        } catch (const std::exception& error) {
            failed += std::string(" normalize: ") + error.what();
        }
        for (int order : {0, 1}) {
            try {
                auto fused = collapse(scores, residual, scale32, base32, norm_weight, eps, order, false);
                mx::eval(fused.branch, fused.post, fused.comb);
                if (same_bits(fused.branch, stock.branch) && same_bits(fused.post, stock.post) &&
                    same_bits(fused.comb, stock.comb)) {
                    status.collapse = true;
                    status.collapse_order = order;
                    break;
                }
            } catch (const std::exception& error) {
                failed += std::string(" collapse: ") + error.what();
                break;
            }
        }
        if (status.collapse && fast_sinkhorn_requested()) {
            try {
                auto fast = collapse(scores, residual, scale32, base32, norm_weight, eps,
                                     status.collapse_order, true);
                mx::eval(fast.branch, fast.post, fast.comb);
                status.fast_sinkhorn = same_bits(fast.branch, stock.branch) &&
                    same_bits(fast.post, stock.post) && same_bits(fast.comb, stock.comb);
            } catch (const std::exception& error) {
                failed += std::string(" fast_sinkhorn_collapse: ") + error.what();
            }
        }
        for (int mode : {0, 1}) {
            try {
                if (same_bits(expand(residual, out, stock.post, stock.comb, mode), written)) {
                    status.expand = true;
                    status.expand_mode = mode;
                    break;
                }
            } catch (const std::exception& error) {
                failed += std::string(" expand: ") + error.what();
            }
        }
        if (stock_tree_version()) {
            try {
                mx::config::ScopedUpdate precision(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
                auto exact = mx::matmul(normalized, mx::transpose(mx::astype(fn, mx::float32)));
                bool ok = same_bits(stock_tree_scores(residual, fn, eps), exact);
                const auto range = mx::max(mx::abs(exact)).item<float>();
                for (int parts : {16, 8}) {
                    auto alt = mix_scores(residual, fn, eps, parts, true);
                    const auto err = mx::max(mx::abs(alt - exact)).item<float>();
                    ok = ok && std::isfinite(err) && err <= 1e-4f * std::max(range, 1.f);
                }
                status.stock_tree = ok;
            } catch (const std::exception& error) {
                failed += std::string(" stock tree: ") + error.what();
            }
        }
        if (invariant_requested()) {
            try {
                auto fused = fixed_tree_scores(residual, fn, eps);
                auto error = mx::max(mx::abs(fused - scores)).item<float>();
                auto range = mx::max(mx::abs(scores)).item<float>();
                status.fixed_tree = std::isfinite(error) && error <= 1e-4f * std::max(range, 1.f);
            } catch (const std::exception& error) {
                failed += std::string(" invariant: ") + error.what();
            }
        }
        status.invariant = status.stock_tree || status.fixed_tree;
        if (chain_requested() && status.collapse && status.expand && status.invariant) {
            // The chained kernel against expand -> scores -> collapse, for each score
            // tree the caller may select, on the stock site's post/comb as the
            // previous site's write.
            auto probe_chain = [&](bool use_fast_sinkhorn) {
                bool same = true;
                for (const auto [partitions, stock_order] : {std::pair{stock_tree_partitions(rows), true},
                                                       std::pair{16, true},
                                                       std::pair{8, true},
                                                       std::pair{32, false}}) {
                    if ((stock_order && !status.stock_tree) || (!stock_order && !status.fixed_tree)) {
                        continue;
                    }
                    auto written = expand(residual, out, stock.post, stock.comb, status.expand_mode);
                    auto scores = mix_scores(written, fn, eps, partitions, stock_order);
                    auto reference = collapse(scores, written, scale32, base32, norm_weight, eps,
                                              status.collapse_order, false);
                    auto fused = chain(residual, out, stock.post, stock.comb, fn, scale32, base32,
                                       norm_weight, eps, partitions, stock_order, status.expand_mode,
                                       status.collapse_order, use_fast_sinkhorn);
                    same = same && same_bits(fused.residual, written) &&
                        same_bits(fused.pre.branch, reference.branch) &&
                        same_bits(fused.pre.pre, reference.pre) &&
                        same_bits(fused.pre.post, reference.post) &&
                        same_bits(fused.pre.comb, reference.comb);
                }
                return same;
            };
            try {
                if (status.fast_sinkhorn && probe_chain(true)) {
                    status.chain = true;
                } else {
                    status.fast_sinkhorn = false;
                    status.chain = probe_chain(false);
                }
            } catch (const std::exception& error) {
                status.fast_sinkhorn = false;
                failed += std::string(" chain: ") + error.what();
            }
        }
        status.probed = true;
    } catch (const std::exception& error) {
        status = {};
        failed += std::string(" setup: ") + error.what();
    }
    counts = {};
    if (!status.probed || !status.normalize || !status.collapse || !status.expand ||
        (stock_tree_requested() && stock_tree_version() && !status.stock_tree) ||
        (invariant_requested() && !status.fixed_tree) ||
        (chain_requested() && status.collapse && status.expand && status.invariant &&
         !status.chain)) {
        std::fprintf(stderr,
                     "vesperforge: GLM HC prefill probe normalize=%d collapse=%d expand=%d "
                     "stock_tree=%d invariant=%d chain=%d fast_sinkhorn=%d; failed components keep stock MLX.%s\n",
                     status.normalize, status.collapse, status.expand, status.stock_tree,
                     status.fixed_tree, status.chain, status.fast_sinkhorn,
                     failed.c_str());
    }
    last_status() = status;
    last_generation() = active_gen;
    return status;
}

} // namespace vf::glm_hc_prefill
