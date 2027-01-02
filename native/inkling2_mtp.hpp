#pragma once

// Inkling-2 DSpark 3-layer draft model and rank-256 Markov RNN head.
// Uses RoPE (theta = 1e6), Pre-RoPE SWA-1024 (L0, L2) and SWA-16384 (L1),
// Split-K BF16 non-causal attention (zero FP32 KV copy or GQA broadcast),
// zero-sync GPU Markov RNN loop, and 2-pass monotonic fused fold_w argmax kernel.

#include "inkling2_attention.hpp"
#include "inkling2_fused.hpp"
#include "inkling2_load.hpp"
#include "precision.hpp"
#include "row_contiguous.hpp"
#include "sampling_readout.hpp"
#include "stream_sync.hpp"
#include "text_readout.hpp"

#include <mlx/config.h>
#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vf::inkling2 {

// Set VESPERFORGE_INKLING2_MTP_FUSE=0 to disable fused MTP context norm, dual KV projection,
// fused Markov RNN pack/step and cross-lane batching in A/B runs.
inline bool mtp_fuse_enabled() {
    const char* env = std::getenv("VESPERFORGE_INKLING2_MTP_FUSE");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_INKLING2_COHORT_MTP_SPANS=0 to disable multi-span BF16 capture and
// cross-lane per-layer batched MTP context KV projection in A/B runs.
inline bool cohort_mtp_spans_enabled() {
    const char* env = std::getenv("VESPERFORGE_INKLING2_COHORT_MTP_SPANS");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_INKLING2_MARKOV_SHORTLIST=0 to scan the full Markov head at every step.
inline bool markov_shortlist_enabled() {
    const char* env = std::getenv("VESPERFORGE_INKLING2_MARKOV_SHORTLIST");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline thread_local uint64_t mtp_fuse4_rms_norm_calls = 0;
inline thread_local uint64_t mtp_dual_kv_proj_calls = 0;
inline thread_local uint64_t mtp_prefill_pruned_chunks = 0;
inline thread_local uint64_t mtp_cast_bf16_spans_calls = 0;
inline thread_local uint64_t mtp_fuse4_spans_calls = 0;
inline thread_local uint64_t mtp_cohort_layer_batch_calls = 0;
inline thread_local uint64_t cross_pass_q_cache_hits = 0;
inline thread_local uint64_t markov_shortlist_calls = 0;
inline thread_local uint64_t markov_rnn_fused_calls = 0;

struct MtpDraftResult {
    std::vector<int32_t> draft_tokens;  // length up to block_size - 1
    std::vector<Array> draft_q_probs;   // sampled mode: normalized FP32 [unpadded_vocab_size] per draft
    Array base_logits;                  // [block_size - 1, unpadded_vocab_size] F32

    MtpDraftResult() : base_logits(Array(0.0f)) {}
};

struct MtpVerifyResult {
    std::vector<int32_t> argmax;
    std::vector<int32_t> emitted;
    int accepted_drafts = 0;
    int kept_inputs = 0;
    bool nonfinite = false;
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
        return vf::is_known_row_contiguous(a) ? a : mx::contiguous(a);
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
        return vf::is_known_row_contiguous(a) ? a : mx::contiguous(a);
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

// Multi-span direct gather and optional FP32 -> BF16 cast for cohort MTP capture.
// Uses packed_float4 / packed_bfloat4 loads and 64-bit row indexing; never reads pruned prefix rows.
inline Array mtp_cast_bf16_spans_metal(const Array& src,
                                       std::span<const std::pair<int, int>> spans) {
    const int d = src.ndim() == 2 ? src.shape(1) : 0;
    const auto stock = [&]() -> Array {
        if (src.ndim() != 2 || spans.empty()) {
            return mx::zeros({0, d}, mx::bfloat16);
        }
        std::vector<Array> parts;
        parts.reserve(spans.size());
        for (const auto& [start, len] : spans) {
            if (len > 0) {
                parts.push_back(mx::slice(src, {start, 0}, {start + len, d}));
            }
        }
        if (parts.empty()) {
            return mx::zeros({0, d}, mx::bfloat16);
        }
        Array sliced = parts.size() == 1 ? parts[0] : mx::concatenate(parts, 0);
        return sliced.dtype() == mx::bfloat16 ? sliced : mx::astype(sliced, mx::bfloat16);
    };

    if (!cohort_mtp_spans_enabled() || mx::default_device() != mx::Device::gpu ||
        src.ndim() != 2 || (src.dtype() != mx::float32 && src.dtype() != mx::bfloat16) ||
        d < 4 || (d % 4) != 0 || spans.empty()) {
        return stock();
    }

    int out_rows = 0;
    std::vector<std::pair<int, int>> active_spans;
    active_spans.reserve(spans.size());
    for (const auto& [start, len] : spans) {
        if (len > 0) {
            active_spans.emplace_back(start, len);
            out_rows += len;
        }
    }
    if (out_rows <= 0) {
        return mx::zeros({0, d}, mx::bfloat16);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_cast_bf16_spans",
        {"src", "span_meta"},
        {"out"},
        R"metal(
        const uint num_spans = uint(span_meta[0]);
        const uint out_rows = uint(span_meta[1]);
        const uint d = uint(span_meta[2]);
        const uint grid_x = uint(span_meta[3]);
        const uint out_row = threadgroup_position_in_grid.y * grid_x + threadgroup_position_in_grid.x;
        if (out_row >= out_rows) return;

        uint src_row = 0u;
        bool found = false;
        for (uint s = 0u; s < num_spans; ++s) {
            const uint s_src = uint(span_meta[4u + 3u * s]);
            const uint s_out = uint(span_meta[4u + 3u * s + 1u]);
            const uint s_len = uint(span_meta[4u + 3u * s + 2u]);
            if (out_row >= s_out && out_row < s_out + s_len) {
                src_row = s_src + (out_row - s_out);
                found = true;
                break;
            }
        }
        if (!found) return;

        const size_t src_base = size_t(src_row) * size_t(d);
        const size_t out_base = size_t(out_row) * size_t(d);
        for (uint idx = thread_index_in_threadgroup * 4u; idx < d; idx += TG_SIZE * 4u) {
            *(device packed_bfloat4*)(out + out_base + idx) = load_as_bf4(src + src_base + idx);
        }
        )metal",
        R"metal(
inline packed_bfloat4 load_as_bf4(const device float* p) {
    const float4 v = float4(*(const device packed_float4*)p);
    return packed_bfloat4(bfloat16_t(v.x), bfloat16_t(v.y), bfloat16_t(v.z), bfloat16_t(v.w));
}
inline packed_bfloat4 load_as_bf4(const device bfloat16_t* p) {
    return *(const device packed_bfloat4*)p;
}
)metal", true);

    const Array src_c = vf::is_known_row_contiguous(src) ? src : mx::contiguous(src);
    const int tg_size = std::min(512, ((d / 4 + 31) / 32) * 32);
    const int grid_x = std::min(out_rows, 65535);
    const int grid_y = (out_rows + grid_x - 1) / grid_x;
    const size_t meta_size = std::max<size_t>(12, 4 + 3 * active_spans.size());
    std::vector<int32_t> meta(meta_size, 0);
    meta[0] = static_cast<int32_t>(active_spans.size());
    meta[1] = out_rows;
    meta[2] = d;
    meta[3] = grid_x;
    int out_off = 0;
    for (size_t s = 0; s < active_spans.size(); ++s) {
        meta[4 + 3 * s + 0] = active_spans[s].first;
        meta[4 + 3 * s + 1] = out_off;
        meta[4 + 3 * s + 2] = active_spans[s].second;
        out_off += active_spans[s].second;
    }
    Array span_meta(meta.data(), {static_cast<int>(meta.size())}, mx::int32);
    ++mtp_cast_bf16_spans_calls;
    return kernel({src_c, span_meta}, {{out_rows, d}}, {mx::bfloat16},
                  {grid_x * tg_size, grid_y, 1}, {tg_size, 1, 1},
                  {{"T", src_c.dtype()}, {"TG_SIZE", tg_size}},
                  std::nullopt, false, {})[0];
}

// 7-slot multi-span 4-tap FP32 weighted sum + RMSNorm v2 -> BF16 for one MTP layer.
// Reads each active lane's tail span directly from captured_targets[0..3] with zero concat.
inline Array mtp_fuse4_rms_norm_spans_metal(const Array& h0,
                                            const Array& h1,
                                            const Array& h2,
                                            const Array& h3,
                                            std::span<const std::pair<int, int>> spans,
                                            const float* alpha4,
                                            const Array& weight,
                                            float eps) {
    const int d = h0.ndim() == 2 ? h0.shape(1) : 0;
    const auto stock = [&]() -> Array {
        if (h0.ndim() != 2 || spans.empty()) {
            return mx::zeros({0, d}, mx::bfloat16);
        }
        std::array<std::vector<Array>, 4> parts;
        const Array* hs[4] = {&h0, &h1, &h2, &h3};
        for (const auto& [start, len] : spans) {
            if (len <= 0) continue;
            for (int t = 0; t < 4; ++t) {
                parts[static_cast<size_t>(t)].push_back(mx::slice(*hs[t], {start, 0}, {start + len, d}));
            }
        }
        if (parts[0].empty()) {
            return mx::zeros({0, d}, mx::bfloat16);
        }
        std::array<Array, 4> cat = {Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f)};
        for (int t = 0; t < 4; ++t) {
            auto& p = parts[static_cast<size_t>(t)];
            cat[static_cast<size_t>(t)] = p.size() == 1 ? p[0] : mx::concatenate(p, 0);
        }
        return mtp_fuse4_rms_norm_metal(cat[0], cat[1], cat[2], cat[3], alpha4, weight, eps);
    };

    if (!cohort_mtp_spans_enabled() || !mtp_fuse_enabled() || mx::default_device() != mx::Device::gpu ||
        h0.ndim() != 2 || h1.ndim() != 2 || h2.ndim() != 2 || h3.ndim() != 2 ||
        h0.shape() != h1.shape() || h0.shape() != h2.shape() || h0.shape() != h3.shape() ||
        h0.dtype() != mx::bfloat16 || h1.dtype() != mx::bfloat16 ||
        h2.dtype() != mx::bfloat16 || h3.dtype() != mx::bfloat16 ||
        weight.ndim() != 1 || weight.dtype() != mx::bfloat16 ||
        d < 8 || (d % 4) != 0 || d > 4096 || weight.shape(0) != d || spans.empty()) {
        return stock();
    }

    int out_rows = 0;
    std::vector<std::pair<int, int>> active_spans;
    active_spans.reserve(spans.size());
    for (const auto& [start, len] : spans) {
        if (len > 0) {
            active_spans.emplace_back(start, len);
            out_rows += len;
        }
    }
    if (out_rows <= 0) {
        return mx::zeros({0, d}, mx::bfloat16);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_mtp_fuse4_rms_norm_spans",
        {"h0", "h1", "h2", "h3", "w", "params", "span_meta"},
        {"ctx_ml"},
        R"metal(
        const uint num_spans = uint(span_meta[0]);
        const uint out_rows = uint(span_meta[1]);
        const uint d = uint(span_meta[2]);
        const uint grid_x = uint(span_meta[3]);
        const uint out_row = threadgroup_position_in_grid.y * grid_x + threadgroup_position_in_grid.x;
        if (out_row >= out_rows) return;

        uint src_row = 0u;
        bool found = false;
        for (uint s = 0u; s < num_spans; ++s) {
            const uint s_src = uint(span_meta[4u + 3u * s]);
            const uint s_out = uint(span_meta[4u + 3u * s + 1u]);
            const uint s_len = uint(span_meta[4u + 3u * s + 2u]);
            if (out_row >= s_out && out_row < s_out + s_len) {
                src_row = s_src + (out_row - s_out);
                found = true;
                break;
            }
        }
        if (!found) return;

        const uint tid = thread_index_in_threadgroup;
        const uint lid = thread_index_in_simdgroup;
        const uint sid = simdgroup_index_in_threadgroup;
        const uint n_sg = (TG_SIZE + 31u) / 32u;

        threadgroup float local_sums[32];
        const size_t src_base = size_t(src_row) * size_t(d);
        const size_t out_base = size_t(out_row) * size_t(d);
        const uint idx = tid * 4u;

        float4 val = float4(0.0f);
        float acc = 0.0f;
        if (idx < d) {
            const float4 v0 = float4(*(const device packed_bfloat4*)(h0 + src_base + idx));
            const float4 v1 = float4(*(const device packed_bfloat4*)(h1 + src_base + idx));
            const float4 v2 = float4(*(const device packed_bfloat4*)(h2 + src_base + idx));
            const float4 v3 = float4(*(const device packed_bfloat4*)(h3 + src_base + idx));
            val = mix4_no_fma(v0, v1, v2, v3, params[0], params[1], params[2], params[3]);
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
            if (lid == 0) local_sums[0] = metal::precise::rsqrt(s / float(d) + params[4]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = local_sums[0];

        if (idx < d) {
            const float4 wv = float4(*(const device packed_bfloat4*)(w + idx));
            const float4 o = val * inv * wv;
            *(device packed_bfloat4*)(ctx_ml + out_base + idx) =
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
        return vf::is_known_row_contiguous(a) ? a : mx::contiguous(a);
    };
    const int tg_size = std::min(1024, ((d / 4 + 31) / 32) * 32);
    const int grid_x = std::min(out_rows, 65535);
    const int grid_y = (out_rows + grid_x - 1) / grid_x;
    const float params_buf[8] = {alpha4[0], alpha4[1], alpha4[2], alpha4[3], eps, 0.0f, 0.0f, 0.0f};
    const size_t meta_size = std::max<size_t>(12, 4 + 3 * active_spans.size());
    std::vector<int32_t> meta(meta_size, 0);
    meta[0] = static_cast<int32_t>(active_spans.size());
    meta[1] = out_rows;
    meta[2] = d;
    meta[3] = grid_x;
    int out_off = 0;
    for (size_t s = 0; s < active_spans.size(); ++s) {
        meta[4 + 3 * s + 0] = active_spans[s].first;
        meta[4 + 3 * s + 1] = out_off;
        meta[4 + 3 * s + 2] = active_spans[s].second;
        out_off += active_spans[s].second;
    }
    Array params_arr(params_buf, {8}, mx::float32);
    Array span_meta(meta.data(), {static_cast<int>(meta.size())}, mx::int32);
    ++mtp_fuse4_spans_calls;
    return kernel({contig(h0), contig(h1), contig(h2), contig(h3), contig(weight),
                   params_arr, span_meta},
                  {{out_rows, d}}, {mx::bfloat16},
                  {grid_x * tg_size, grid_y, 1}, {tg_size, 1, 1},
                  {{"TG_SIZE", tg_size}}, std::nullopt, false, {})[0];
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

struct MtpCohortLayerSpan {
    Inkling2Session* session = nullptr;
    int src_start = 0;
    int len = 0;
};

// Verify on a private GPU stream that concatenating 64-aligned (>= 1088) rows into one
// dense BF16 MTP context KV projection matches per-lane projection at 0 ULP (memcmp == 0).
inline bool inkling2_mtp_bm64_batch_is_exact(const Inkling2Model& model, bool exact_lanes) {
    if (!model.mtp || mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const auto& cfg = model.config;
    const int d = cfg.hidden_size;
    const int out_dim = cfg.num_key_value_heads * cfg.head_dim;
    if (d <= 0 || out_dim <= 0) {
        return false;
    }
    struct Key {
        int d = 0;
        int out_dim = 0;
        bool exact_lanes = true;
        bool operator==(const Key&) const = default;
    };
    const Key key{d, out_dim, exact_lanes};
    static thread_local std::vector<std::pair<Key, bool>> cache;
    for (const auto& entry : cache) {
        if (entry.first == key) {
            return entry.second;
        }
    }

    struct StreamDrainGuard {
        mx::Stream s;
        ~StreamDrainGuard() noexcept {
            try {
                mx::synchronize(s);
            } catch (...) {
            }
        }
    };
    bool ok = false;
    try {
        static thread_local const auto stream = vf::new_stream(mx::Device::gpu);
        const StreamDrainGuard drain{stream};
        const mx::StreamContext scope(stream);
        constexpr int m0 = 1088;
        constexpr int m1 = 2048;
        auto x_cat = mx::astype(
            mx::random::normal({m0 + m1, d}, mx::float32, 0.0f, 0.4f, mx::random::key(0x696e3130u)),
            mx::bfloat16);
        auto w = mx::astype(
            mx::random::normal({out_dim, d}, mx::float32, 0.0f, 0.2f, mx::random::key(0x696e3131u)),
            mx::bfloat16);
        auto x0 = mx::slice(x_cat, {0, 0}, {m0, d});
        auto x1 = mx::slice(x_cat, {m0, 0}, {m0 + m1, d});
        auto y_cat = linear_project(x_cat, w, exact_lanes, mx::bfloat16);
        auto y_cat0 = mx::contiguous(mx::slice(y_cat, {0, 0}, {m0, out_dim}));
        auto y_cat1 = mx::contiguous(mx::slice(y_cat, {m0, 0}, {m0 + m1, out_dim}));
        auto y0 = mx::contiguous(linear_project(x0, w, exact_lanes, mx::bfloat16));
        auto y1 = mx::contiguous(linear_project(x1, w, exact_lanes, mx::bfloat16));
        mx::eval({y_cat0, y_cat1, y0, y1});
        ok = y_cat0.shape() == y0.shape() && y_cat1.shape() == y1.shape() &&
             y_cat0.dtype() == mx::bfloat16 && y0.dtype() == mx::bfloat16 &&
             std::memcmp(y_cat0.data<mx::bfloat16_t>(), y0.data<mx::bfloat16_t>(), y0.nbytes()) == 0 &&
             std::memcmp(y_cat1.data<mx::bfloat16_t>(), y1.data<mx::bfloat16_t>(), y1.nbytes()) == 0;
    } catch (...) {
        ok = false;
    }
    cache.emplace_back(key, ok);
    return ok;
}

// Per-layer cross-lane batched MTP context KV injection for large 64-aligned cohort prefill chunks.
// Non-64-aligned or single-lane layers fall back per lane to guarantee strict 0-ULP parity.
inline void inject_mtp_context_kv_cohort(
    const Inkling2Model& model,
    const std::vector<Array>& captured_targets,
    const std::array<std::vector<MtpCohortLayerSpan>, 3>& layer_spans,
    bool exact_lanes) {
    if (!model.mtp || captured_targets.size() != 4) {
        return;
    }
    const auto& cfg = model.config;
    const auto& mtp = *model.mtp;
    const int d = cfg.hidden_size;
    const int num_kv = cfg.num_key_value_heads;
    const int hd = cfg.head_dim;
    const int total_cap = captured_targets[0].shape(0);

    const bool gpu_ok = cohort_mtp_spans_enabled() && mtp_fuse_enabled() &&
                        mx::default_device() == mx::Device::gpu &&
                        d >= 8 && (d % 4) == 0 && d <= 4096;
    std::array<bool, 3> can_batch_layer = {false, false, false};
    bool any_candidate = false;
    for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
        const auto& active = layer_spans[static_cast<size_t>(ml)];
        if (!gpu_ok || active.size() < 2) continue;
        bool all_aligned = true;
        for (const auto& sp : active) {
            if (sp.len < 1088 || (sp.len % 64) != 0) {
                all_aligned = false;
                break;
            }
        }
        if (all_aligned) {
            can_batch_layer[static_cast<size_t>(ml)] = true;
            any_candidate = true;
        }
    }
    if (any_candidate && !inkling2_mtp_bm64_batch_is_exact(model, exact_lanes)) {
        can_batch_layer = {false, false, false};
    }

    auto spans_cover_full_contiguous = [&](const std::vector<MtpCohortLayerSpan>& active) -> bool {
        int expected = 0;
        for (const auto& sp : active) {
            if (sp.src_start != expected) return false;
            expected += sp.len;
        }
        return expected == total_cap;
    };
    auto spans_equal = [](const std::vector<MtpCohortLayerSpan>& a,
                          const std::vector<MtpCohortLayerSpan>& b) -> bool {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i].session != b[i].session || a[i].src_start != b[i].src_start || a[i].len != b[i].len) {
                return false;
            }
        }
        return true;
    };

    if (cfg.mtp_num_layers == 3 &&
        can_batch_layer[0] && can_batch_layer[1] && can_batch_layer[2] &&
        spans_equal(layer_spans[0], layer_spans[1]) &&
        spans_equal(layer_spans[0], layer_spans[2]) &&
        spans_cover_full_contiguous(layer_spans[0])) {
        auto ctxs = mtp_fuse4_rms_norm_3l_metal(
            captured_targets[0], captured_targets[1], captured_targets[2], captured_targets[3],
            mtp.fuse_alpha.data(),
            mtp.layers[0].dflare_norm, mtp.layers[1].dflare_norm, mtp.layers[2].dflare_norm,
            cfg.rms_norm_eps);
        for (int ml = 0; ml < 3; ++ml) {
            auto [k_all, v_all] = project_mtp_context_kv_layer(
                model, ml, ctxs[static_cast<size_t>(ml)], exact_lanes);
            ++mtp_cohort_layer_batch_calls;
            int out_off = 0;
            for (const auto& sp : layer_spans[static_cast<size_t>(ml)]) {
                Array k_i = mx::slice(k_all, {out_off, 0, 0}, {out_off + sp.len, num_kv, hd});
                Array v_i = mx::slice(v_all, {out_off, 0, 0}, {out_off + sp.len, num_kv, hd});
                sp.session->mtp_kv(ml).append(k_i, v_i);
                out_off += sp.len;
            }
        }
        return;
    }

    for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
        const auto& active = layer_spans[static_cast<size_t>(ml)];
        if (active.empty()) continue;
        if (can_batch_layer[static_cast<size_t>(ml)]) {
            std::vector<std::pair<int, int>> spans_ml;
            spans_ml.reserve(active.size());
            for (const auto& sp : active) {
                spans_ml.emplace_back(sp.src_start, sp.len);
            }
            const auto& ml_w = mtp.layers[static_cast<size_t>(ml)];
            Array ctx_ml = mtp_fuse4_rms_norm_spans_metal(
                captured_targets[0], captured_targets[1], captured_targets[2], captured_targets[3],
                spans_ml, mtp.fuse_alpha.data() + ml * 4, ml_w.dflare_norm, cfg.rms_norm_eps);
            auto [k_all, v_all] = project_mtp_context_kv_layer(model, ml, ctx_ml, exact_lanes);
            ++mtp_cohort_layer_batch_calls;
            int out_off = 0;
            for (const auto& sp : active) {
                Array k_i = mx::slice(k_all, {out_off, 0, 0}, {out_off + sp.len, num_kv, hd});
                Array v_i = mx::slice(v_all, {out_off, 0, 0}, {out_off + sp.len, num_kv, hd});
                sp.session->mtp_kv(ml).append(k_i, v_i);
                out_off += sp.len;
            }
        } else {
            for (const auto& sp : active) {
                std::vector<Array> layer_targets;
                layer_targets.reserve(4);
                for (int t = 0; t < 4; ++t) {
                    if (sp.src_start == 0 && sp.len == total_cap) {
                        layer_targets.push_back(captured_targets[static_cast<size_t>(t)]);
                    } else {
                        layer_targets.push_back(
                            mx::slice(captured_targets[static_cast<size_t>(t)],
                                      {sp.src_start, 0}, {sp.src_start + sp.len, d}));
                    }
                }
                inject_mtp_context_kv_layer(model, *sp.session, ml, layer_targets, exact_lanes);
            }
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

// Cache the maximum L2 row norm of fold_w [vocab, 256] BF16 for Cauchy-Schwarz shortlist bounds.
inline float inkling2_markov_max_row_norm(const Array& fold_w) {
    struct Entry {
        std::weak_ptr<void> owner;
        int64_t offset = 0;
        int vocab = 0;
        int rank = 0;
        float norm = 0.0f;
    };
    static std::mutex mu;
    static Entry cache;

    const Array fw_c = vf::is_known_row_contiguous(fold_w) ? fold_w : mx::contiguous(fold_w);
    const int vocab = fw_c.shape(0);
    const int rank = fw_c.shape(1);
    {
        std::lock_guard<std::mutex> lock(mu);
        if (auto owner = cache.owner.lock();
            owner && owner.get() == fw_c.data_shared_ptr().get() &&
            cache.offset == fw_c.offset() && cache.vocab == vocab && cache.rank == rank) {
            return cache.norm;
        }
    }

    constexpr int groups = 256;
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_markov_norm", {"weights", "dims"}, {"out"}, R"metal(
        const uint vocab = uint(dims[0]);
        const uint group = threadgroup_position_in_grid.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint span = (vocab + 255u) / 256u;
        const uint end = min(vocab, (group + 1u) * span);
        float hi = 0.0f;
        for (uint row = group * span + sg; row < end; row += 8u) {
            const device bfloat16_t* w_row = weights + size_t(row) * 256u;
            const float4 a = float4(*(const device packed_bfloat4*)(w_row + lane * 4u));
            const float4 b = float4(*(const device packed_bfloat4*)(w_row + lane * 4u + 128u));
            const float partial = dot(a, a) + dot(b, b);
            const float norm2 = simd_sum(partial);
            const bool finite = (as_type<uint>(norm2) & 0x7f800000u) != 0x7f800000u;
            hi = max(hi, finite ? norm2 : INFINITY);
        }
        threadgroup float maxima[8];
        if (lane == 0u) maxima[sg] = hi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            hi = simd_max(lane < 8u ? maxima[lane] : 0.0f);
            if (lane == 0u) out[group] = hi;
        }
        )metal");
    const int32_t dims_buf[] = {vocab};
    Array parts = kernel({fw_c, Array(dims_buf, {1}, mx::int32)}, {{groups}}, {mx::float32},
                         {groups * 256, 1, 1}, {256, 1, 1}, {}, std::nullopt, false, {})[0];
    const float squared = mx::max(parts).item<float>();
    const float norm = std::sqrt(squared) + 4.0e-18f;
    {
        std::lock_guard<std::mutex> lock(mu);
        cache = {fw_c.data_shared_ptr(), fw_c.offset(), vocab, rank, norm};
    }
    return norm;
}

struct Inkling2MarkovShortlist {
    Array tokens;      // [rows, 256] uint32
    Array limits;      // [rows, 2] float32 {max_omitted, max_abs}
    Array head_norm;   // [1] float32
    Array base_logits; // [rows, base_stride] float32 (row-contiguous, zero-copy un-sliced)
    int vocab = 0;
    int base_stride = 0;
};

// Build 256-interval Cauchy-Schwarz shortlist over base_logits + fold_b once before the
// serial Markov RNN loop. Reads base_logits in place using base_stride without copying.
inline std::optional<Inkling2MarkovShortlist> inkling2_markov_shortlist(
    const Array& base_logits,
    const Array& fold_b,
    const Array& fold_w,
    int vocab = -1) {
    if (!markov_shortlist_enabled() || mx::default_device() != mx::Device::gpu ||
        base_logits.ndim() != 2 || fold_b.ndim() != 1 || fold_w.ndim() != 2 ||
        base_logits.dtype() != mx::float32 || fold_b.dtype() != mx::float32 ||
        fold_w.dtype() != mx::bfloat16) {
        return std::nullopt;
    }
    const int rows = base_logits.shape(0);
    const int v = (vocab > 0) ? vocab : fold_w.shape(0);
    if (rows <= 0 || v < 512 || fold_w.shape(0) != v || fold_w.shape(1) != 256 ||
        base_logits.shape(1) < v || fold_b.shape(0) < v) {
        return std::nullopt;
    }
    const float norm = inkling2_markov_max_row_norm(fold_w);
    if (!std::isfinite(norm)) {
        return std::nullopt;
    }

    static const auto select = vf::metal_kernel(
        "vf_inkling2_markov_intervals", {"base", "fold_b", "dims"}, {"tokens", "bounds"},
        R"metal(
        const uint vocab = uint(dims[0]);
        const uint base_stride = uint(dims[1]);
        const uint row = threadgroup_position_in_grid.y;
        const uint tile = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint begin = uint(size_t(tile) * size_t(vocab) / 256u);
        const uint end = uint(size_t(tile + 1u) * size_t(vocab) / 256u);
        const device float* logits = base + size_t(row) * size_t(base_stride);
        uint first = 0u, second = 0u, index = 0xffffffffu, abs_bits = 0u;
        for (uint id = begin + lane; id < end; id += 32u) {
            const float b = add2_exact(logits[id], fold_b[id]);
            const uint bits = as_type<uint>(b);
            const uint norm_bits = (bits == 0x80000000u) ? 0u : bits;
            const uint key = norm_bits ^ ((norm_bits >> 31) ? 0xffffffffu : 0x80000000u);
            abs_bits = max(abs_bits, bits & 0x7fffffffu);
            if (key > first || index == 0xffffffffu) {
                second = first;
                first = key;
                index = id;
            } else {
                second = max(second, key);
            }
        }
        const uint best = simd_max(first);
        const uint token = simd_min(first == best ? index : 0xffffffffu);
        const uint omitted = simd_max(index == token ? second : first);
        const uint magnitude = simd_max(abs_bits);
        if (lane == 0u) {
            tokens[row * 256u + tile] = token;
            bounds[row * 512u + tile] = omitted;
            bounds[row * 512u + 256u + tile] = magnitude;
        }
        )metal",
        R"metal(
inline float add2_exact(float a, float b) {
#pragma clang fp reassociate(off) contract(off)
    return a + b;
}
)metal");

    static const auto reduce = vf::metal_kernel(
        "vf_inkling2_markov_limits", {"bounds"}, {"limits"},
        R"metal(
        const uint row = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;
        uint key = 0x007fffffu, abs_bits = 0u;
        for (uint i = lane; i < 256u; i += 32u) {
            key = max(key, bounds[row * 512u + i]);
            abs_bits = max(abs_bits, bounds[row * 512u + 256u + i]);
        }
        key = simd_max(key);
        abs_bits = simd_max(abs_bits);
        if (lane == 0u) {
            limits[row * 2u] = as_type<float>(key ^ ((key >> 31) ? 0x80000000u : 0xffffffffu));
            limits[row * 2u + 1u] = as_type<float>(abs_bits);
        }
        )metal");

    Array base_c = vf::is_known_row_contiguous(base_logits) ? base_logits : mx::contiguous(base_logits);
    Array fb_c = vf::is_known_row_contiguous(fold_b) ? fold_b : mx::contiguous(fold_b);
    const int base_stride = base_c.shape(1);
    const int32_t dims_buf[] = {v, base_stride};
    auto selected = select({base_c, fb_c, Array(dims_buf, {2}, mx::int32)},
                           {{rows, 256}, {rows, 512}}, {mx::uint32, mx::uint32},
                           {256 * 32, rows, 1}, {128, 1, 1}, {}, std::nullopt, false, {});
    auto limits = reduce({selected[1]}, {{rows, 2}}, {mx::float32},
                         {rows * 32, 1, 1}, {32, 1, 1}, {}, std::nullopt, false, {});
    return Inkling2MarkovShortlist{
        std::move(selected[0]), std::move(limits[0]), Array(&norm, {1}, mx::float32),
        std::move(base_c), v, base_stride};
}

// Evaluate only the 256 shortlisted rows of fold_w per lane (128 KiB/lane) and certify exact argmax.
inline Array inkling2_markov_shortlist_winner_metal(const Array& base_logits,
                                                    const Array& fold_b,
                                                    const Array& latent_bf16,
                                                    const Array& fold_w,
                                                    const Inkling2MarkovShortlist& shortlist,
                                                    int row_offset,
                                                    int count) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_markov_shortlist_winner",
        {"base", "fold_b", "latent", "fold_w", "ids", "limits", "head_norm", "dims"},
        {"candidate"},
        R"metal(
        const uint vocab = uint(dims[0]);
        const uint base_stride = uint(dims[1]);
        const uint row_offset = uint(dims[2]);
        const uint w = threadgroup_position_in_grid.y;
        const uint row = row_offset + w;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lid = thread_index_in_simdgroup;

        const device bfloat16_t* lat_row = latent + size_t(w) * 256u;
        const float4 l0 = float4(*(const device packed_bfloat4*)(lat_row + lid * 4u));
        const float4 l1 = float4(*(const device packed_bfloat4*)(lat_row + lid * 4u + 128u));
        const float norm2 = simd_sum(dot(l0, l0) + dot(l1, l1));
        const float bias_bound = (sqrt(norm2) + 4.0e-18f) * head_norm[0] * 1.0078125f;
        const auto is_fin = [](float y) { return (as_type<uint>(y) & 0x7f800000u) != 0x7f800000u; };
        bool ok = is_fin(norm2) && bias_bound < 3.38953139e38f &&
                  is_fin(limits[row * 2u + 1u] + bias_bound);

        float best = -INFINITY;
        uint index = vocab;
        for (uint j = sg; j < 256u; j += 8u) {
            const uint id = ids[row * 256u + j];
            const device bfloat16_t* w_row = fold_w + size_t(id) * 256u;
            const float4 w0 = float4(*(const device packed_bfloat4*)(w_row + lid * 4u));
            const float4 w1 = float4(*(const device packed_bfloat4*)(w_row + lid * 4u + 128u));
            float acc = 0.0f;
            acc += dot(l0, w0);
            acc += dot(l1, w1);
            const float delta = simd_sum(acc);
            if (lid == 0u) {
                const float score = add3_left(base[size_t(row) * size_t(base_stride) + id],
                                              fold_b[id], delta);
                ok &= is_fin(score);
                if (score > best || (score == best && id < index)) {
                    best = score;
                    index = id;
                }
            }
        }
        threadgroup float scores[8];
        threadgroup uint indices[8];
        threadgroup uint valid[8];
        if (lid == 0u) {
            scores[sg] = best;
            indices[sg] = index;
            valid[sg] = uint(ok);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lid == 0u) {
            for (uint i = 1u; i < 8u; ++i) {
                ok &= (valid[i] != 0u);
                if (scores[i] > best || (scores[i] == best && indices[i] < index)) {
                    best = scores[i];
                    index = indices[i];
                }
            }
            const uint base_out = w * 4u;
            candidate[base_out + 0u] = !ok ? 0u : (best > limits[row * 2u] + bias_bound ? 1u : 2u);
            candidate[base_out + 1u] = index;
            candidate[base_out + 2u] = as_type<uint>(best);
            candidate[base_out + 3u] = as_type<uint>(bias_bound);
        }
        )metal",
        R"metal(
inline float add3_left(float a, float b, float c) {
#pragma clang fp reassociate(off) contract(off)
    return (a + b) + c;
}
)metal");
    const int32_t dims_buf[] = {shortlist.vocab, shortlist.base_stride, row_offset};
    return kernel({base_logits, fold_b, latent_bf16, fold_w, shortlist.tokens, shortlist.limits,
                   shortlist.head_norm, Array(dims_buf, {3}, mx::int32)},
                  {{count, 4}}, {mx::uint32}, {256, count, 1}, {256, 1, 1}, {},
                  std::nullopt, false, {})[0];
}

// 2-Pass monotonic fused argmax kernel for Markov RNN step (supports W = 1..4 lanes):
// computes argmax_v ((base_k[w, v] + fold_b[v]) + dot(latent[w], fold_w[v])) with lowest-ID
// tie-breaking. When a Top-256 Cauchy-Schwarz shortlist certifies all lanes, Pass 1 exits
// immediately with 0 bytes of fold_w DRAM traffic.
inline Array inkling2_markov_fused_argmax_metal(
    const Array& base_k,
    const Array& fold_b,
    const Array& latent_bf16,
    const Array& fold_w,
    const Inkling2MarkovShortlist* shortlist = nullptr,
    int row_offset = 0,
    const Array* precomputed_candidate = nullptr) {
    static const std::string score_header = std::string(kQuadHelperHeader) + R"metal(
inline float add3_left_scan(float a, float b, float c) {
#pragma clang fp reassociate(off) contract(off)
    return (a + b) + c;
}
// Each simdgroup evaluates one vocab row per step using 32 lanes across rank.
template <int W_LANES, bool VECTOR>
inline void markov_scores(const device float* base_k, const device float* fold_b,
                          const device bfloat16_t* fold_w, const threadgroup float* tg_lat,
                          threadgroup float (*sg_val)[4], threadgroup int (*sg_idx)[4],
                          int vocab, int rank, int base_stride, int row_offset,
                          int first, int step, int sg, int lid) {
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
                const float score = add3_left_scan(
                    base_k[size_t(row_offset + w) * size_t(base_stride) + v], fb, delta);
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
        {"base_k", "fold_b", "latent", "fold_w", "dims", "candidate"},
        {"block_val", "block_idx"},
        R"metal(
        const int vocab = dims[0];
        const int rank = dims[1];
        const int n_blocks = dims[2];
        const int count = dims[3];
        const int base_stride = dims[4];
        const int row_offset = dims[5];

        const int lid = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int tid = sg * 32 + lid;
        const int block = int(threadgroup_position_in_grid.x);
        if (block >= n_blocks) return;

        if constexpr (SHORTLIST) {
            bool all_cert = true;
            for (int w = 0; w < count; ++w) {
                all_cert &= (candidate[w * 4] == 1u);
            }
            if (all_cert) {
                if (tid < count) {
                    block_val[tid * n_blocks + block] =
                        (block == 0) ? as_type<float>(candidate[tid * 4 + 2]) : -INFINITY;
                    block_idx[tid * n_blocks + block] =
                        (block == 0) ? int(candidate[tid * 4 + 1]) : vocab;
                }
                return;
            }
        }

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
                                  "vocab, rank, base_stride, row_offset, first, step, sg, lid") + R"metal(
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
    const int batch_w = latent_bf16.ndim() >= 2 ? latent_bf16.shape(0)
                                                : (base_k.ndim() >= 2 ? base_k.shape(0) : 1);
    if (batch_w == 0) {
        return mx::zeros({0}, mx::int32);
    }
    if (batch_w < 1 || batch_w > 4) {
        throw std::invalid_argument("Inkling2 Markov fused argmax supports 1..4 lanes");
    }
    if (mx::default_device() != mx::Device::gpu) {
        Array bk = (shortlist != nullptr)
                       ? mx::slice(shortlist->base_logits, {row_offset, 0}, {row_offset + batch_w, vocab})
                       : mx::reshape(base_k, {batch_w, vocab});
        Array lat = mx::reshape(latent_bf16, {batch_w, rank});
        Array delta = mx::matmul(mx::astype(lat, mx::float32),
                                 mx::transpose(mx::astype(fold_w, mx::float32)));
        Array raw = (bk + mx::reshape(mx::slice(fold_b, {0}, {vocab}), {1, vocab})) + delta;
        return mx::astype(mx::argmax(raw, -1), mx::int32);
    }

    const int n_blocks = std::min(256, std::max(1, (vocab + 3) / 4));
    const bool vector = (rank % 4) == 0;
    Array fb_c = vf::is_known_row_contiguous(fold_b) ? fold_b : mx::contiguous(fold_b);
    Array lat_c = vf::is_known_row_contiguous(latent_bf16) ? latent_bf16 : mx::contiguous(latent_bf16);
    Array fw_c = vf::is_known_row_contiguous(fold_w) ? fold_w : mx::contiguous(fold_w);
    Array fb_1d = (fb_c.ndim() == 1 && fb_c.shape(0) >= vocab) ? fb_c : mx::reshape(fb_c, {vocab});
    Array lat_2d = mx::reshape(lat_c, {batch_w, rank});

    const bool use_shortlist =
        shortlist != nullptr && markov_shortlist_enabled() &&
        rank == 256 && vocab >= 512 && shortlist->vocab == vocab &&
        row_offset >= 0 && row_offset + batch_w <= shortlist->tokens.shape(0);

    Array base_arg = base_k;
    int base_stride = vocab;
    int base_row_offset = 0;
    Array candidate = mx::zeros({1}, mx::uint32);

    if (use_shortlist) {
        ++markov_shortlist_calls;
        base_arg = shortlist->base_logits;
        base_stride = shortlist->base_stride;
        base_row_offset = row_offset;
        candidate = (precomputed_candidate != nullptr)
                        ? *precomputed_candidate
                        : inkling2_markov_shortlist_winner_metal(
                              base_arg, fb_1d, lat_2d, fw_c, *shortlist, row_offset, batch_w);
    } else {
        Array bk_c = vf::is_known_row_contiguous(base_k) ? base_k : mx::contiguous(base_k);
        if (bk_c.ndim() == 2 && bk_c.shape(0) == batch_w && bk_c.shape(1) >= vocab) {
            base_arg = bk_c;
            base_stride = bk_c.shape(1);
        } else {
            base_arg = mx::reshape(bk_c, {batch_w, vocab});
            base_stride = vocab;
        }
    }

    const int32_t dims1_buf[] = {vocab, rank, n_blocks, batch_w, base_stride, base_row_offset};
    Array dims1(dims1_buf, {6}, mx::int32);
    auto p1 = pass1({base_arg, fb_1d, lat_2d, fw_c, dims1, candidate},
                    {{batch_w, n_blocks}, {batch_w, n_blocks}}, {mx::float32, mx::int32},
                    {n_blocks * 128, 1, 1}, {128, 1, 1},
                    {{"VECTOR", vector}, {"SHORTLIST", use_shortlist}}, std::nullopt, false, {});
    const int32_t dims2_buf[] = {n_blocks};
    Array dims2(dims2_buf, {1}, mx::int32);
    return pass2({p1[0], p1[1], dims2}, {{batch_w}}, {mx::int32},
                 {256, batch_w, 1}, {256, 1, 1}, {}, std::nullopt, false, {})[0];
}

// Fused Markov RNN input packer: gathers w1[prev_tok], casts s_rnn FP32->BF16, slices
// h_draft[h_row_offset..+W] and concatenates {s_bf16, w1_tok, hk, f_rnn} in one launch.
inline Array inkling2_markov_rnn_pack_metal(const Array& s_rnn,
                                            const Array& markov_w1,
                                            const Array& prev_tok,
                                            const Array& h_draft,
                                            int h_row_offset,
                                            const Array& f_rnn) {
    const int w_lanes = s_rnn.shape(0);
    const int rank = s_rnn.shape(1);
    const int d = f_rnn.shape(1);
    const int vocab = markov_w1.shape(0);
    if (w_lanes == 0) {
        return mx::zeros({0, 2 * rank + 2 * d}, mx::bfloat16);
    }
    if (!mtp_fuse_enabled() || mx::default_device() != mx::Device::gpu ||
        s_rnn.dtype() != mx::float32 || markov_w1.dtype() != mx::bfloat16 ||
        prev_tok.dtype() != mx::int32 || h_draft.dtype() != mx::bfloat16 ||
        f_rnn.dtype() != mx::bfloat16 || (rank % 4) != 0 || (d % 4) != 0 ||
        rank <= 0 || d <= 0 || vocab <= 0) {
        Array w1_tok = mx::take(markov_w1, prev_tok, 0);
        Array hk = mx::slice(h_draft, {h_row_offset, 0}, {h_row_offset + w_lanes, d});
        return mx::concatenate({mx::astype(s_rnn, mx::bfloat16), w1_tok, hk, f_rnn}, -1);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_markov_rnn_pack",
        {"s_rnn", "w1", "prev_tok", "h_draft", "f_rnn", "dims"},
        {"inp"},
        R"metal(
        const uint rank = uint(dims[0]);
        const uint d = uint(dims[1]);
        const int vocab = dims[2];
        const uint h_row_offset = uint(dims[3]);
        const uint total_cols = 2u * rank + 2u * d;
        const uint col4 = uint(thread_position_in_grid.x) * 4u;
        const uint w = uint(thread_position_in_grid.y);
        if (col4 >= total_cols) return;

        packed_bfloat4 val;
        if (col4 < rank) {
            const float4 sv = float4(*(const device packed_float4*)(s_rnn + size_t(w) * size_t(rank) + col4));
            val = packed_bfloat4(bfloat16_t(sv.x), bfloat16_t(sv.y), bfloat16_t(sv.z), bfloat16_t(sv.w));
        } else if (col4 < 2u * rank) {
            int tok = prev_tok[w];
            if (tok < 0) tok += vocab;
            tok = clamp(tok, 0, vocab - 1);
            val = *(const device packed_bfloat4*)(w1 + size_t(tok) * size_t(rank) + (col4 - rank));
        } else if (col4 < 2u * rank + d) {
            val = *(const device packed_bfloat4*)(
                h_draft + size_t(h_row_offset + w) * size_t(d) + (col4 - 2u * rank));
        } else {
            val = *(const device packed_bfloat4*)(
                f_rnn + size_t(w) * size_t(d) + (col4 - 2u * rank - d));
        }
        *(device packed_bfloat4*)(inp + size_t(w) * size_t(total_cols) + col4) = val;
        )metal");

    Array s_c = vf::is_known_row_contiguous(s_rnn) ? s_rnn : mx::contiguous(s_rnn);
    Array w1_c = vf::is_known_row_contiguous(markov_w1) ? markov_w1 : mx::contiguous(markov_w1);
    Array tok_c = vf::is_known_row_contiguous(prev_tok) ? prev_tok : mx::contiguous(prev_tok);
    Array h_c = vf::is_known_row_contiguous(h_draft) ? h_draft : mx::contiguous(h_draft);
    Array f_c = vf::is_known_row_contiguous(f_rnn) ? f_rnn : mx::contiguous(f_rnn);
    const int total_cols = 2 * rank + 2 * d;
    const int n_quads = total_cols / 4;
    const int tg_x = std::min(n_quads, 256);
    const int32_t dims_buf[] = {rank, d, vocab, h_row_offset};
    ++markov_rnn_fused_calls;
    return kernel({s_c, w1_c, tok_c, h_c, f_c, Array(dims_buf, {4}, mx::int32)},
                  {{w_lanes, total_cols}}, {mx::bfloat16},
                  {n_quads, w_lanes, 1}, {tg_x, 1, 1}, {}, std::nullopt, false, {})[0];
}

// Fused Markov RNN gate update: fuses + rnn_bias, 3-way split, sigmoid, 2x tanh,
// s_next = gate * s_prev + (1 - gate) * tanh(c), and latent = bf16(tanh(o)).
inline std::pair<Array, Array> inkling2_markov_rnn_step_metal(const Array& proj_raw,
                                                              const Array& rnn_bias_f32,
                                                              const Array& s_prev) {
    const int w_lanes = s_prev.shape(0);
    const int rank = s_prev.shape(1);
    if (w_lanes == 0) {
        return {mx::zeros({0, rank}, mx::float32), mx::zeros({0, rank}, mx::bfloat16)};
    }
    if (!mtp_fuse_enabled() || mx::default_device() != mx::Device::gpu ||
        proj_raw.dtype() != mx::float32 || rnn_bias_f32.dtype() != mx::float32 ||
        s_prev.dtype() != mx::float32 || rank <= 0 || proj_raw.shape(1) != 3 * rank) {
        Array proj = proj_raw + mx::reshape(rnn_bias_f32, {1, 3 * rank});
        Array g_part = mx::slice(proj, {0, 0}, {w_lanes, rank});
        Array c_part = mx::slice(proj, {0, rank}, {w_lanes, 2 * rank});
        Array o_part = mx::slice(proj, {0, 2 * rank}, {w_lanes, 3 * rank});
        Array gate = mx::sigmoid(g_part);
        Array s_next = gate * s_prev + (Array(1.0f, mx::float32) - gate) * mx::tanh(c_part);
        Array latent = mx::astype(mx::tanh(o_part), mx::bfloat16);
        return {std::move(s_next), std::move(latent)};
    }

    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_markov_rnn_step",
        {"proj", "bias", "s_prev", "dims"},
        {"s_next", "latent"},
        R"metal(
        const uint rank = uint(dims[0]);
        const uint col = uint(thread_position_in_grid.x);
        const uint w = uint(thread_position_in_grid.y);
        if (col >= rank) return;
        const size_t p_base = size_t(w) * size_t(3u * rank);
        const size_t s_idx = size_t(w) * size_t(rank) + col;
        const float2 res = rnn_step_exact(
            proj[p_base + col], bias[col],
            proj[p_base + rank + col], bias[rank + col],
            proj[p_base + 2u * rank + col], bias[2u * rank + col],
            s_prev[s_idx]);
        s_next[s_idx] = res.x;
        latent[s_idx] = bfloat16_t(res.y);
        )metal",
        R"metal(
inline float vf_inkling2_sigmoid_f32(float x) {
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? y : 1.0f - y;
}
inline float2 rnn_step_exact(float pg, float bg, float pc, float bc, float po, float bo, float s_old) {
#pragma clang fp reassociate(off) contract(off)
    const float g = pg + bg;
    const float c = pc + bc;
    const float o = po + bo;
    const float gate = vf_inkling2_sigmoid_f32(g);
    const float c_tanh = metal::precise::tanh(c);
    const float o_tanh = metal::precise::tanh(o);
    const float s_val = (gate * s_old) + ((1.0f - gate) * c_tanh);
    return float2(s_val, o_tanh);
}
)metal");

    Array proj_c = vf::is_known_row_contiguous(proj_raw) ? proj_raw : mx::contiguous(proj_raw);
    Array bias_c = vf::is_known_row_contiguous(rnn_bias_f32) ? rnn_bias_f32 : mx::contiguous(rnn_bias_f32);
    Array s_c = vf::is_known_row_contiguous(s_prev) ? s_prev : mx::contiguous(s_prev);
    const int tg_x = std::min(rank, 256);
    const int32_t dims_buf[] = {rank};
    ++markov_rnn_fused_calls;
    auto out = kernel({proj_c, mx::reshape(bias_c, {3 * rank}), s_c, Array(dims_buf, {1}, mx::int32)},
                      {{w_lanes, rank}, {w_lanes, rank}}, {mx::float32, mx::bfloat16},
                      {rank, w_lanes, 1}, {tg_x, 1, 1}, {}, std::nullopt, false, {});
    return {std::move(out[0]), std::move(out[1])};
}

// Fused Markov RNN input packer + row-exact BF16 projection: gathers w1[prev_tok],
// casts s_rnn FP32->BF16, slices h_draft[h_row_offset..+W], and computes
// {s_bf16, w1_tok, hk, f_rnn} @ rnn_proj_weight^T in one launch (0 B SRAM, 0-ULP).
inline Array inkling2_markov_rnn_pack_proj_metal(const Array& s_rnn,
                                                 const Array& markov_w1,
                                                 const Array& prev_tok,
                                                 const Array& h_draft,
                                                 int h_row_offset,
                                                 const Array& f_rnn,
                                                 const Array& rnn_proj_weight) {
    const int w_lanes = s_rnn.shape(0);
    const int rank = s_rnn.shape(1);
    const int d = f_rnn.shape(1);
    const int vocab = markov_w1.shape(0);
    const int n_out = rnn_proj_weight.shape(0);
    if (w_lanes == 0) {
        return mx::zeros({0, n_out}, mx::float32);
    }
    const int total_cols = 2 * rank + 2 * d;
    if (!mtp_fuse_enabled() || mx::default_device() != mx::Device::gpu ||
        w_lanes < 1 || w_lanes > 4 ||
        s_rnn.dtype() != mx::float32 || markov_w1.dtype() != mx::bfloat16 ||
        prev_tok.dtype() != mx::int32 || h_draft.dtype() != mx::bfloat16 ||
        f_rnn.dtype() != mx::bfloat16 || rnn_proj_weight.dtype() != mx::bfloat16 ||
        (rank % 4) != 0 || (d % 4) != 0 || rank <= 0 || d <= 0 || vocab <= 0 ||
        rnn_proj_weight.ndim() != 2 || rnn_proj_weight.shape(1) != total_cols) {
        Array inp = inkling2_markov_rnn_pack_metal(
            s_rnn, markov_w1, prev_tok, h_draft, h_row_offset, f_rnn);
        return linear_project(inp, rnn_proj_weight, true, mx::float32);
    }

    static const std::string proj_header = R"metal(
template <int W_LANES>
inline void markov_rnn_pack_proj_rows(const device float* s_rnn,
                                      const device bfloat16_t* w1,
                                      int4 toks_v,
                                      const device bfloat16_t* h_draft,
                                      const device bfloat16_t* f_rnn,
                                      const device bfloat16_t* proj_w,
                                      device float* out_proj,
                                      int n_out, int rank, int d, int h_row_offset,
                                      int row, int lid) {
    const int total_cols = 2 * rank + 2 * d;
    const int toks[4] = {toks_v.x, toks_v.y, toks_v.z, toks_v.w};
    const device bfloat16_t* w_row = proj_w + size_t(row) * size_t(total_cols);
    float acc[W_LANES];
    #pragma unroll
    for (int w = 0; w < W_LANES; ++w) {
        acc[w] = 0.0f;
    }
    for (int k = lid * 4; k < total_cols; k += 128) {
        const float4 wq = float4(*(const device packed_bfloat4*)(w_row + k));
        #pragma unroll
        for (int w = 0; w < W_LANES; ++w) {
            float4 xv;
            if (k < rank) {
                const float4 sv = float4(*(const device packed_float4*)(s_rnn + size_t(w) * size_t(rank) + k));
                xv = float4(float(bfloat16_t(sv.x)), float(bfloat16_t(sv.y)),
                            float(bfloat16_t(sv.z)), float(bfloat16_t(sv.w)));
            } else if (k < 2 * rank) {
                xv = float4(*(const device packed_bfloat4*)(w1 + size_t(toks[w]) * size_t(rank) + (k - rank)));
            } else if (k < 2 * rank + d) {
                xv = float4(*(const device packed_bfloat4*)(
                    h_draft + size_t(h_row_offset + w) * size_t(d) + (k - 2 * rank)));
            } else {
                xv = float4(*(const device packed_bfloat4*)(
                    f_rnn + size_t(w) * size_t(d) + (k - 2 * rank - d)));
            }
            acc[w] += dot(xv, wq);
        }
    }
    #pragma unroll
    for (int w = 0; w < W_LANES; ++w) {
        const float total = simd_sum(acc[w]);
        if (lid == 0) {
            out_proj[size_t(w) * size_t(n_out) + size_t(row)] = total;
        }
    }
}
)metal";

    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_markov_rnn_pack_proj",
        {"s_rnn", "w1", "prev_tok", "h_draft", "f_rnn", "proj_w", "dims"},
        {"out_proj"},
        R"metal(
        const int n_out = dims[0];
        const int rank = dims[1];
        const int d = dims[2];
        const int vocab = dims[3];
        const int h_row_offset = dims[4];
        const int count = dims[5];
        const int lid = int(thread_index_in_simdgroup);
        const int row = int(threadgroup_position_in_grid.y) * 4 + int(simdgroup_index_in_threadgroup);
        if (row >= n_out) return;
        const auto norm_tok = [&](int w) {
            int t = (w < count) ? prev_tok[w] : 0;
            if (t < 0) t += vocab;
            return clamp(t, 0, vocab - 1);
        };
        const int4 toks_v = int4(norm_tok(0), norm_tok(1), norm_tok(2), norm_tok(3));
        )metal" + select_unrolled(1, 4, "markov_rnn_pack_proj_rows", "",
                                  "s_rnn, w1, toks_v, h_draft, f_rnn, proj_w, out_proj, "
                                  "n_out, rank, d, h_row_offset, row, lid"),
        proj_header, true);

    Array s_c = vf::is_known_row_contiguous(s_rnn) ? s_rnn : mx::contiguous(s_rnn);
    Array w1_c = vf::is_known_row_contiguous(markov_w1) ? markov_w1 : mx::contiguous(markov_w1);
    Array tok_c = vf::is_known_row_contiguous(prev_tok) ? prev_tok : mx::contiguous(prev_tok);
    Array h_c = vf::is_known_row_contiguous(h_draft) ? h_draft : mx::contiguous(h_draft);
    Array f_c = vf::is_known_row_contiguous(f_rnn) ? f_rnn : mx::contiguous(f_rnn);
    Array pw_c = vf::is_known_row_contiguous(rnn_proj_weight) ? rnn_proj_weight : mx::contiguous(rnn_proj_weight);

    constexpr int sg = 4;
    const int num_tgs_y = (n_out + sg - 1) / sg;
    const int32_t dims_buf[] = {n_out, rank, d, vocab, h_row_offset, w_lanes};
    ++markov_rnn_fused_calls;
    return kernel({s_c, w1_c, tok_c, h_c, f_c, pw_c, Array(dims_buf, {6}, mx::int32)},
                  {{w_lanes, n_out}}, {mx::float32},
                  {32, num_tgs_y * sg, 1}, {32, sg, 1}, {}, std::nullopt, false, {})[0];
}

// Fused Markov RNN gate update + Top-256 shortlist certification in a single launch (rank == 256):
// writes s_next [W, 256] FP32, latent [W, 256] BF16 (for rare fallback), and candidate [W, 4] U32.
inline std::tuple<Array, Array, Array> inkling2_markov_rnn_step_shortlist_winner_metal(
    const Array& proj_raw,
    const Array& rnn_bias_f32,
    const Array& s_prev,
    const Array& fold_b,
    const Array& fold_w,
    const Inkling2MarkovShortlist& shortlist,
    int row_offset) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_markov_rnn_step_shortlist",
        {"proj", "bias", "s_prev", "base", "fold_b", "fold_w", "ids", "limits", "head_norm", "dims"},
        {"s_next", "latent", "candidate"},
        R"metal(
        const uint vocab = uint(dims[0]);
        const uint base_stride = uint(dims[1]);
        const uint row_offset = uint(dims[2]);
        const uint w = threadgroup_position_in_grid.y;
        const uint row = row_offset + w;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lid = thread_index_in_simdgroup;
        const uint tid = sg * 32u + lid;

        threadgroup bfloat16_t tg_lat[256];
        {
            const size_t p_base = size_t(w) * 768u;
            const size_t s_idx = size_t(w) * 256u + tid;
            const float2 res = step_sl_rnn_exact(
                proj[p_base + tid], bias[tid],
                proj[p_base + 256u + tid], bias[256u + tid],
                proj[p_base + 512u + tid], bias[512u + tid],
                s_prev[s_idx]);
            const bfloat16_t lat_bf = bfloat16_t(res.y);
            s_next[s_idx] = res.x;
            latent[s_idx] = lat_bf;
            tg_lat[tid] = lat_bf;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float4 l0 = float4(float(tg_lat[lid * 4u + 0u]), float(tg_lat[lid * 4u + 1u]),
                                 float(tg_lat[lid * 4u + 2u]), float(tg_lat[lid * 4u + 3u]));
        const float4 l1 = float4(float(tg_lat[lid * 4u + 128u + 0u]), float(tg_lat[lid * 4u + 128u + 1u]),
                                 float(tg_lat[lid * 4u + 128u + 2u]), float(tg_lat[lid * 4u + 128u + 3u]));
        const float norm2 = simd_sum(dot(l0, l0) + dot(l1, l1));
        const float bias_bound = (sqrt(norm2) + 4.0e-18f) * head_norm[0] * 1.0078125f;
        const auto is_fin = [](float y) { return (as_type<uint>(y) & 0x7f800000u) != 0x7f800000u; };
        bool ok = is_fin(norm2) && bias_bound < 3.38953139e38f &&
                  is_fin(limits[row * 2u + 1u] + bias_bound);

        float best = -INFINITY;
        uint index = vocab;
        for (uint j = sg; j < 256u; j += 8u) {
            const uint id = ids[row * 256u + j];
            const device bfloat16_t* w_row = fold_w + size_t(id) * 256u;
            const float4 w0 = float4(*(const device packed_bfloat4*)(w_row + lid * 4u));
            const float4 w1 = float4(*(const device packed_bfloat4*)(w_row + lid * 4u + 128u));
            float acc = 0.0f;
            acc += dot(l0, w0);
            acc += dot(l1, w1);
            const float delta = simd_sum(acc);
            if (lid == 0u) {
                const float score = step_sl_add3(base[size_t(row) * size_t(base_stride) + id],
                                                 fold_b[id], delta);
                ok &= is_fin(score);
                if (score > best || (score == best && id < index)) {
                    best = score;
                    index = id;
                }
            }
        }
        threadgroup float scores[8];
        threadgroup uint indices[8];
        threadgroup uint valid[8];
        if (lid == 0u) {
            scores[sg] = best;
            indices[sg] = index;
            valid[sg] = uint(ok);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lid == 0u) {
            for (uint i = 1u; i < 8u; ++i) {
                ok &= (valid[i] != 0u);
                if (scores[i] > best || (scores[i] == best && indices[i] < index)) {
                    best = scores[i];
                    index = indices[i];
                }
            }
            const uint base_out = w * 4u;
            candidate[base_out + 0u] = !ok ? 0u : (best > limits[row * 2u] + bias_bound ? 1u : 2u);
            candidate[base_out + 1u] = index;
            candidate[base_out + 2u] = as_type<uint>(best);
            candidate[base_out + 3u] = as_type<uint>(bias_bound);
        }
        )metal",
        R"metal(
inline float step_sl_sigmoid_f32(float x) {
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? y : 1.0f - y;
}
inline float2 step_sl_rnn_exact(float pg, float bg, float pc, float bc, float po, float bo, float s_old) {
#pragma clang fp reassociate(off) contract(off)
    const float g = pg + bg;
    const float c = pc + bc;
    const float o = po + bo;
    const float gate = step_sl_sigmoid_f32(g);
    const float c_tanh = metal::precise::tanh(c);
    const float o_tanh = metal::precise::tanh(o);
    const float s_val = (gate * s_old) + ((1.0f - gate) * c_tanh);
    return float2(s_val, o_tanh);
}
inline float step_sl_add3(float a, float b, float c) {
#pragma clang fp reassociate(off) contract(off)
    return (a + b) + c;
}
)metal");

    const int w_lanes = s_prev.shape(0);
    Array proj_c = vf::is_known_row_contiguous(proj_raw) ? proj_raw : mx::contiguous(proj_raw);
    Array bias_c = vf::is_known_row_contiguous(rnn_bias_f32) ? rnn_bias_f32 : mx::contiguous(rnn_bias_f32);
    Array s_c = vf::is_known_row_contiguous(s_prev) ? s_prev : mx::contiguous(s_prev);
    Array fb_c = vf::is_known_row_contiguous(fold_b) ? fold_b : mx::contiguous(fold_b);
    Array fw_c = vf::is_known_row_contiguous(fold_w) ? fold_w : mx::contiguous(fold_w);
    const int32_t dims_buf[] = {shortlist.vocab, shortlist.base_stride, row_offset};
    ++markov_rnn_fused_calls;
    auto out = kernel(
        {proj_c, mx::reshape(bias_c, {768}), s_c, shortlist.base_logits, fb_c, fw_c,
         shortlist.tokens, shortlist.limits, shortlist.head_norm, Array(dims_buf, {3}, mx::int32)},
        {{w_lanes, 256}, {w_lanes, 256}, {w_lanes, 4}},
        {mx::float32, mx::bfloat16, mx::uint32},
        {256, w_lanes, 1}, {256, 1, 1}, {}, std::nullopt, false, {});
    return {std::move(out[0]), std::move(out[1]), std::move(out[2])};
}

// Run DSpark 3-layer draft forward + zero-sync Markov RNN head to propose up to block_size - 1 tokens.
inline MtpDraftResult forward_mtp_propose(const Inkling2Model& model,
                                          const Inkling2Session& session,
                                          int32_t anchor_id,
                                          vf::precision::Plan plan = vf::precision::exact,
                                          int max_drafts = -1,
                                          const vf::sampling::Params* sample = nullptr) {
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
    if (sample != nullptr) {
        if (!std::isfinite(sample->temperature) || !(sample->temperature > 0.0f)) {
            throw std::invalid_argument("Inkling2 sampled MTP propose requires finite positive temperature");
        }
        if ((sample->flags & vf::sampling::flag_mask) != 0) {
            throw std::invalid_argument("Inkling2 sampled MTP propose does not support grammar masks");
        }
        if ((sample->flags & vf::sampling::flag_seen) != 0 ||
            !std::isfinite(sample->presence_penalty) || sample->presence_penalty != 0.0f) {
            throw std::invalid_argument("Inkling2 sampled MTP propose does not support presence penalty");
        }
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
    Array base_logits = project_unembed(h_draft_tail, model, true);

    // Markov RNN head: precomputed fuse_alpha[3] mixes the 4 last target hidden states.
    const float* rnn_alpha = mtp.fuse_alpha.data() + 3 * 4;
    const auto& last_h = session.last_target_hiddens();
    Array f_rnn = mtp_fuse4_rms_norm_metal(
        last_h[0], last_h[1], last_h[2], last_h[3],
        rnn_alpha, mtp.markov_dflare_norm, cfg.rms_norm_eps);  // [1, D]

    const int rank = cfg.mtp_markov_rank;
    Array s_rnn = mx::zeros({1, rank}, mx::float32);
    Array rnn_bias = mx::reshape(mx::astype(mtp.markov_rnn_proj_bias, mx::float32), {3 * rank});

    if (sample != nullptr) {
        Array fold_b_row = mx::reshape(mtp.fold_b, {1, cfg.unpadded_vocab_size});
        Array prev_tok_arr = anchor_idx;
        std::vector<Array> step_readouts;
        std::vector<Array> step_q_probs;
        step_readouts.reserve(static_cast<size_t>(req_k));
        step_q_probs.reserve(static_cast<size_t>(req_k));

        for (int k = 1; k <= req_k; ++k) {
            Array proj_raw = inkling2_markov_rnn_pack_proj_metal(
                s_rnn, mtp.markov_w1, prev_tok_arr, h_draft_tail, k - 1, f_rnn,
                mtp.markov_rnn_proj_weight);
            Array latent(0.0f);
            std::tie(s_rnn, latent) = inkling2_markov_rnn_step_metal(proj_raw, rnn_bias, s_rnn);
            Array delta = dense_linear_exact_metal(latent, mtp.fold_w, mx::float32);
            Array base_k = mx::slice(base_logits, {k - 1, 0}, {k, cfg.unpadded_vocab_size});
            Array step_logits = mx::add(mx::add(base_k, fold_b_row), delta);

            vf::sampling::Params step_params = *sample;
            step_params.abs_pos += static_cast<uint64_t>(k - 1);
            auto draft = vf::sampling::sample_draft_probs(
                step_logits, step_params, {}, {}, vf::sampling::no_extra_seen,
                static_cast<uint32_t>(k - 1));
            step_readouts.push_back(draft.readout);
            step_q_probs.push_back(std::move(draft.q_probs));

            if (k < req_k) {
                Array ok = mx::greater(mx::slice(draft.readout, {0, 0}, {1, 1}), Array(0u, mx::uint32));
                Array tok = mx::astype(mx::slice(draft.readout, {0, 1}, {1, 2}), mx::int32);
                prev_tok_arr = mx::reshape(mx::where(ok, tok, Array(0, mx::int32)), {1});
            }
        }

        Array all_readouts = step_readouts.size() == 1
            ? step_readouts[0]
            : mx::concatenate(std::move(step_readouts), 0);
        std::vector<Array> eval_roots;
        eval_roots.reserve(1 + step_q_probs.size());
        eval_roots.push_back(all_readouts);
        for (const auto& q : step_q_probs) {
            eval_roots.push_back(q);
        }
        mx::eval(std::move(eval_roots));

        const uint32_t* selected = all_readouts.data<uint32_t>();
        MtpDraftResult res;
        res.base_logits = base_logits;
        res.draft_tokens.reserve(static_cast<size_t>(req_k));
        bool ok_all = true;
        for (int k = 0; k < req_k; ++k) {
            if (!selected[2 * k]) {
                ok_all = false;
                break;
            }
            res.draft_tokens.push_back(static_cast<int32_t>(selected[2 * k + 1]));
        }
        if (ok_all) {
            res.draft_q_probs = std::move(step_q_probs);
        } else {
            res.draft_tokens.clear();
        }
        return res;
    }

    const auto shortlist = inkling2_markov_shortlist(
        base_logits, mtp.fold_b, mtp.fold_w, cfg.unpadded_vocab_size);

    // Zero-sync GPU loop: chain prev_tok_arr directly without per-step mx::eval.
    Array prev_tok_arr = anchor_idx;
    std::vector<Array> draft_args;
    draft_args.reserve(static_cast<size_t>(req_k));

    for (int k = 1; k <= req_k; ++k) {
        Array proj_raw = inkling2_markov_rnn_pack_proj_metal(
            s_rnn, mtp.markov_w1, prev_tok_arr, h_draft_tail, k - 1, f_rnn,
            mtp.markov_rnn_proj_weight);
        if (shortlist && mtp_fuse_enabled() && rank == 256) {
            Array latent(0.0f);
            Array cand(0.0f);
            std::tie(s_rnn, latent, cand) = inkling2_markov_rnn_step_shortlist_winner_metal(
                proj_raw, rnn_bias, s_rnn, mtp.fold_b, mtp.fold_w, *shortlist, k - 1);
            prev_tok_arr = inkling2_markov_fused_argmax_metal(
                shortlist->base_logits, mtp.fold_b, latent, mtp.fold_w, &*shortlist, k - 1, &cand);
        } else {
            Array latent(0.0f);
            std::tie(s_rnn, latent) = inkling2_markov_rnn_step_metal(proj_raw, rnn_bias, s_rnn);
            if (shortlist) {
                prev_tok_arr = inkling2_markov_fused_argmax_metal(
                    shortlist->base_logits, mtp.fold_b, latent, mtp.fold_w, &*shortlist, k - 1);
            } else {
                Array base_k = mx::slice(base_logits, {k - 1, 0}, {k, cfg.unpadded_vocab_size});
                prev_tok_arr = inkling2_markov_fused_argmax_metal(base_k, mtp.fold_b, latent, mtp.fold_w);
            }
        }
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
    const vf::sampling::Params* sample = nullptr;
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
    bool any_sampled = false;
    std::vector<int32_t> anchor_ids;
    std::vector<int> lane_req_k;
    anchor_ids.reserve(lanes.size());
    lane_req_k.reserve(lanes.size());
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
        if (lane.sample != nullptr) {
            any_sampled = true;
            if (!std::isfinite(lane.sample->temperature) || !(lane.sample->temperature > 0.0f)) {
                throw std::invalid_argument("Inkling2 sampled MTP propose requires finite positive temperature");
            }
            if ((lane.sample->flags & vf::sampling::flag_mask) != 0) {
                throw std::invalid_argument("Inkling2 sampled MTP propose does not support grammar masks");
            }
            if ((lane.sample->flags & vf::sampling::flag_seen) != 0 ||
                !std::isfinite(lane.sample->presence_penalty) || lane.sample->presence_penalty != 0.0f) {
                throw std::invalid_argument("Inkling2 sampled MTP propose does not support presence penalty");
            }
        }
        const int req_k = std::min(b_len - 1, lane.max_drafts);
        max_k = std::max(max_k, req_k);
        anchor_ids.push_back(lane.anchor_id);
        lane_req_k.push_back(req_k);
    }

    if (w_lanes == 1) {
        return {forward_mtp_propose(
            model, *lanes[0].session, lanes[0].anchor_id, plan, lanes[0].max_drafts, lanes[0].sample)};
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
    Array base_logits_step_major = project_unembed(h_draft_step_major, model, true);

    // Markov RNN head: precomputed fuse_alpha[3] mixes each lane's 4 last target hidden states.
    const float* rnn_alpha = mtp.fuse_alpha.data() + 3 * 4;
    std::array<std::vector<Array>, 4> tap_lanes;
    for (int s = 0; s < 4; ++s) {
        tap_lanes[static_cast<size_t>(s)].reserve(static_cast<size_t>(w_lanes));
        for (int i = 0; i < w_lanes; ++i) {
            tap_lanes[static_cast<size_t>(s)].push_back(
                lanes[static_cast<size_t>(i)].session->last_target_hiddens()[static_cast<size_t>(s)]);
        }
    }
    Array f_rnn = mtp_fuse4_rms_norm_metal(
        mx::concatenate(std::move(tap_lanes[0]), 0),
        mx::concatenate(std::move(tap_lanes[1]), 0),
        mx::concatenate(std::move(tap_lanes[2]), 0),
        mx::concatenate(std::move(tap_lanes[3]), 0),
        rnn_alpha, mtp.markov_dflare_norm, cfg.rms_norm_eps);  // [W, D]

    const int rank = cfg.mtp_markov_rank;
    Array s_rnn = mx::zeros({w_lanes, rank}, mx::float32);
    Array rnn_bias = mx::reshape(mx::astype(mtp.markov_rnn_proj_bias, mx::float32), {3 * rank});

    if (any_sampled) {
        Array fold_b_row = mx::reshape(mtp.fold_b, {1, cfg.unpadded_vocab_size});
        Array prev_tok_arr = anchor_idx;  // [W]
        std::vector<Array> step_readouts;
        step_readouts.reserve(static_cast<size_t>(max_k));
        std::vector<std::vector<Array>> lane_q_probs(static_cast<size_t>(w_lanes));
        for (int i = 0; i < w_lanes; ++i) {
            if (lanes[static_cast<size_t>(i)].sample != nullptr) {
                lane_q_probs[static_cast<size_t>(i)].reserve(static_cast<size_t>(lane_req_k[static_cast<size_t>(i)]));
            }
        }

        const uint32_t pad_words[2] = {1u, 0u};
        const Array pad_readout(pad_words, {1, 2}, mx::uint32);

        for (int k = 1; k <= max_k; ++k) {
            const int row_off = (k - 1) * w_lanes;
            Array proj_raw = inkling2_markov_rnn_pack_proj_metal(
                s_rnn, mtp.markov_w1, prev_tok_arr, h_draft_step_major, row_off, f_rnn,
                mtp.markov_rnn_proj_weight);
            Array latent(0.0f);
            std::tie(s_rnn, latent) = inkling2_markov_rnn_step_metal(proj_raw, rnn_bias, s_rnn);
            Array delta_all = dense_linear_exact_metal(latent, mtp.fold_w, mx::float32);
            Array base_k = mx::slice(
                base_logits_step_major, {row_off, 0}, {k * w_lanes, cfg.unpadded_vocab_size});
            Array step_logits_all = mx::add(mx::add(base_k, fold_b_row), delta_all);

            std::vector<Array> lane_step_readouts;
            lane_step_readouts.reserve(static_cast<size_t>(w_lanes));
            for (int i = 0; i < w_lanes; ++i) {
                if (k > lane_req_k[static_cast<size_t>(i)]) {
                    lane_step_readouts.push_back(pad_readout);
                    continue;
                }
                Array row_logits = mx::slice(
                    step_logits_all, {i, 0}, {i + 1, cfg.unpadded_vocab_size});
                if (lanes[static_cast<size_t>(i)].sample != nullptr) {
                    vf::sampling::Params step_params = *lanes[static_cast<size_t>(i)].sample;
                    step_params.abs_pos += static_cast<uint64_t>(k - 1);
                    auto draft = vf::sampling::sample_draft_probs(
                        row_logits, step_params, {}, {}, vf::sampling::no_extra_seen,
                        static_cast<uint32_t>(k - 1));
                    lane_step_readouts.push_back(std::move(draft.readout));
                    lane_q_probs[static_cast<size_t>(i)].push_back(std::move(draft.q_probs));
                } else {
                    lane_step_readouts.push_back(vf::verify_readout(row_logits));
                }
            }
            Array step_ro = mx::concatenate(std::move(lane_step_readouts), 0);  // [W, 2]
            step_readouts.push_back(step_ro);
            if (k < max_k) {
                Array ok = mx::greater(mx::slice(step_ro, {0, 0}, {w_lanes, 1}), Array(0u, mx::uint32));
                Array tok = mx::astype(mx::slice(step_ro, {0, 1}, {w_lanes, 2}), mx::int32);
                prev_tok_arr = mx::reshape(mx::where(ok, tok, Array(0, mx::int32)), {w_lanes});
            }
        }

        Array all_readouts = step_readouts.size() == 1
            ? step_readouts[0]
            : mx::concatenate(std::move(step_readouts), 0);  // [max_k * W, 2]
        std::vector<Array> eval_roots;
        eval_roots.push_back(all_readouts);
        for (const auto& qs : lane_q_probs) {
            for (const auto& q : qs) {
                eval_roots.push_back(q);
            }
        }
        mx::eval(std::move(eval_roots));

        const uint32_t* selected = all_readouts.data<uint32_t>();
        Array base_logits_lane_major = mx::transpose(
            mx::reshape(base_logits_step_major, {max_k, w_lanes, cfg.unpadded_vocab_size}), {1, 0, 2});

        std::vector<MtpDraftResult> results(lanes.size());
        for (int i = 0; i < w_lanes; ++i) {
            const int req_k = lane_req_k[static_cast<size_t>(i)];
            auto& res = results[static_cast<size_t>(i)];
            res.base_logits = mx::squeeze(
                mx::slice(base_logits_lane_major, {i, 0, 0}, {i + 1, req_k, cfg.unpadded_vocab_size}), 0);
            res.draft_tokens.reserve(static_cast<size_t>(req_k));
            bool ok_lane = true;
            for (int k = 0; k < req_k; ++k) {
                const int idx = k * w_lanes + i;
                if (!selected[2 * idx]) {
                    ok_lane = false;
                    break;
                }
                res.draft_tokens.push_back(static_cast<int32_t>(selected[2 * idx + 1]));
            }
            if (ok_lane) {
                if (lanes[static_cast<size_t>(i)].sample != nullptr) {
                    res.draft_q_probs = std::move(lane_q_probs[static_cast<size_t>(i)]);
                }
            } else {
                res.draft_tokens.clear();
            }
        }
        return results;
    }

    const auto shortlist = inkling2_markov_shortlist(
        base_logits_step_major, mtp.fold_b, mtp.fold_w, cfg.unpadded_vocab_size);

    Array prev_tok_arr = anchor_idx;  // [W]
    std::vector<Array> draft_args;
    draft_args.reserve(static_cast<size_t>(max_k));

    for (int k = 1; k <= max_k; ++k) {
        const int row_off = (k - 1) * w_lanes;
        Array proj_raw = inkling2_markov_rnn_pack_proj_metal(
            s_rnn, mtp.markov_w1, prev_tok_arr, h_draft_step_major, row_off, f_rnn,
            mtp.markov_rnn_proj_weight);
        if (shortlist && mtp_fuse_enabled() && rank == 256) {
            Array latent(0.0f);
            Array cand(0.0f);
            std::tie(s_rnn, latent, cand) = inkling2_markov_rnn_step_shortlist_winner_metal(
                proj_raw, rnn_bias, s_rnn, mtp.fold_b, mtp.fold_w, *shortlist, row_off);
            prev_tok_arr = inkling2_markov_fused_argmax_metal(
                shortlist->base_logits, mtp.fold_b, latent, mtp.fold_w, &*shortlist, row_off, &cand);
        } else {
            Array latent(0.0f);
            std::tie(s_rnn, latent) = inkling2_markov_rnn_step_metal(proj_raw, rnn_bias, s_rnn);
            if (shortlist) {
                prev_tok_arr = inkling2_markov_fused_argmax_metal(
                    shortlist->base_logits, mtp.fold_b, latent, mtp.fold_w, &*shortlist, row_off);
            } else {
                Array base_k = mx::slice(
                    base_logits_step_major, {row_off, 0}, {k * w_lanes, cfg.unpadded_vocab_size});
                prev_tok_arr = inkling2_markov_fused_argmax_metal(base_k, mtp.fold_b, latent, mtp.fold_w);
            }
        }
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
