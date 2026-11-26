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
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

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
    bool any() const { return normalize || collapse || expand || invariant; }
};

struct Counts {
    uint64_t calls = 0;
    uint64_t rows = 0;
    uint64_t normalize = 0;
    uint64_t collapse = 0;
    uint64_t expand = 0;
    uint64_t invariant = 0;
    uint64_t stock_tree = 0;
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
inline bool invariant_requested() { return env_flag("VESPERFORGE_GLM_HC_PREFILL_INVARIANT", false); }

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
    static const auto kernel = mx::fast::metal_kernel(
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
                    const Array& base, const Array& norm_weight, float eps, int order) {
    static const auto kernel = mx::fast::metal_kernel(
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
        if (lid == 0) {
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
    ++counts.collapse;
    auto out = kernel({scores, residual, scale, base, norm_weight, scalar(eps)},
                      {{rows, hidden}, {rows, streams}, {rows, streams}, {rows, streams, streams}},
                      {residual.dtype(), mx::float32, mx::float32, mx::float32},
                      {1024 * rows, 1, 1}, {1024, 1, 1},
                      {{"T", residual.dtype()}, {"ORDER", order}}, std::nullopt, false, {});
    return {out[0], out[1], out[2], out[3]};
}

// astype(comb^T . fp32(residual) + post[..., None] * fp32(branch)[:, None], BF16).
inline Array expand(const Array& residual, const Array& out, const Array& post,
                    const Array& comb, int mode) {
    static const auto kernel = mx::fast::metal_kernel(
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
    static const auto kernel = mx::fast::metal_kernel(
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

inline Status& status_slot() {
    static Status status;
    return status;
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

inline std::mutex& probe_mutex() {
    static std::mutex mutex;
    return mutex;
}

inline std::atomic<bool>& probe_done() {
    static std::atomic<bool> done{false};
    return done;
}

// One-time probe against master's operators. `prepare(residual)` returns the
// stock HyperInput (branch, post, comb) and `finish(input, out)` the stock write.
template<class Prepare, class Finish>
const Status& status(const Array& fn, const Array& scale, const Array& base,
                     const Array& norm_weight, float eps, Prepare&& prepare, Finish&& finish) {
    auto& status = status_slot();
    if (probe_done().load(std::memory_order_acquire)) {
        return status;
    }
    std::lock_guard lock(probe_mutex());
    if (status.probed) {
        return status;
    }
    status.probed = true;
    struct Publish {
        ~Publish() { probe_done().store(true, std::memory_order_release); }
    } publish;
    if (!requested() || !weights_supported(fn, scale, base)) {
        return status;
    }
    static const auto probe_stream = mx::new_stream(mx::Device::gpu);
    mx::StreamContext context(probe_stream);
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
    std::string failed;
    try {
        status.normalize = same_bits(normalize(residual, eps), normalized);
    } catch (const std::exception& error) {
        failed += std::string(" normalize: ") + error.what();
    }
    for (int order : {0, 1}) {
        try {
            auto fused = collapse(scores, residual, scale32, base32, norm_weight, eps, order);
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
            status.stock_tree = same_bits(stock_tree_scores(residual, fn, eps), exact);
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
    counts = {};
    if (!status.normalize || !status.collapse || !status.expand ||
        (stock_tree_requested() && stock_tree_version() && !status.stock_tree) ||
        (invariant_requested() && !status.fixed_tree)) {
        std::fprintf(stderr,
                     "vesperforge: GLM HC prefill probe normalize=%d collapse=%d expand=%d "
                     "stock_tree=%d invariant=%d; failed components keep stock MLX.%s\n",
                     status.normalize, status.collapse, status.expand, status.stock_tree,
                     status.fixed_tree,
                     failed.c_str());
    }
    return status;
}

} // namespace vf::glm_hc_prefill
