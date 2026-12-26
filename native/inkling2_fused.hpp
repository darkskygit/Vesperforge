#pragma once

#include "inkling2_attention.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>

namespace vf::inkling2 {

// Set VESPERFORGE_INKLING2_FUSED_MIXING=0 to select the stock unfused mixing,
// norm, SConv and gate attention kernels in A/B runs.
inline bool fused_mixing_enabled() {
    const char* env = std::getenv("VESPERFORGE_INKLING2_FUSED_MIXING");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_INKLING2_FUSED_BAR_NORM=0 to select the unfused BlockAttnRes
// plus RMSNorm v2 path in A/B runs.
inline bool fused_bar_norm_enabled() {
    const char* env = std::getenv("VESPERFORGE_INKLING2_FUSED_BAR_NORM");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_INKLING2_FUSED_MC_TRIPLE=0 to select three separate
// mc_rms_scale_concat_bf16_metal launches in A/B runs. Visits reach either choice only
// when VESPERFORGE_INKLING2_FUSED_BAR_MC=0.
inline bool fused_mc_triple_enabled() {
    const char* env = std::getenv("VESPERFORGE_INKLING2_FUSED_MC_TRIPLE");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_INKLING2_FUSED_BAR_MC=0 to select separate BlockAttnRes and
// message RMS, scale and concat launches in A/B runs.
inline bool fused_bar_mc_enabled() {
    const char* env = std::getenv("VESPERFORGE_INKLING2_FUSED_BAR_MC");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_INKLING2_FUSED_SCONV_PREP=0 to select separate
// sconv_batch and qkv_r_prep launches in A/B runs.
inline bool fused_sconv_prep_enabled() {
    const char* env = std::getenv("VESPERFORGE_INKLING2_FUSED_SCONV_PREP");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_INKLING2_PACKED_DYNAMIC=0 to select separate K/V and dynamic
// convolution weight projections on global layers in A/B runs.
inline bool packed_dynamic_enabled() {
    const char* env = std::getenv("VESPERFORGE_INKLING2_PACKED_DYNAMIC");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_INKLING2_GATE_LANES=0 to select concatenate plus
// gate_attn_metal in A/B runs.
inline bool gate_attn_lanes_enabled() {
    const char* env = std::getenv("VESPERFORGE_INKLING2_GATE_LANES");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_INKLING2_SCONV_F32=0 to select static_sconv_batch plus
// astype(float32) in A/B runs.
inline bool sconv_f32_enabled() {
    const char* env = std::getenv("VESPERFORGE_INKLING2_SCONV_F32");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline thread_local uint64_t block_attn_res_fused_calls = 0;
inline thread_local uint64_t block_attn_res_rms_norm_calls = 0;
inline thread_local uint64_t block_attn_res_multi_rms_norm_calls = 0;
inline thread_local uint64_t block_attn_res_mc_calls = 0;
inline thread_local uint64_t packed_dynamic_projection_calls = 0;
inline thread_local uint64_t mc_gate_mix_rms_norm_calls = 0;
inline thread_local uint64_t mc_rms_scale_concat_triple_calls = 0;
inline thread_local uint64_t rms_norm_v2_fused_calls = 0;
inline thread_local uint64_t sconv_vec_calls = 0;
inline thread_local uint64_t sconv_f32_calls = 0;
inline thread_local uint64_t gate_attn_vec_calls = 0;
inline thread_local uint64_t gate_attn_lanes_calls = 0;
inline std::atomic<uint64_t> qkv_r_prep_1p_calls{0};
inline std::atomic<uint64_t> kv_prep_1p_calls{0};
inline std::atomic<uint64_t> qr_sink_prep_1p_calls{0};
inline std::atomic<uint64_t> sconv_qkv_r_prep_calls{0};
inline std::atomic<uint64_t> sconv_kv_prep_calls{0};
inline thread_local uint64_t softcap_logits_fused_calls = 0;

// Describe columns of a contiguous projection without making a strided MLX input.
struct ProjectionSlice {
    Array source;
    int offset;
    int width;

    ProjectionSlice(const Array& array)
        : source(array.ndim() == 2 ? array : mx::flatten(array, 1, -1)), offset(0), width(source.shape(1)) {}
    ProjectionSlice(const Array& array, int offset, int width) : source(array), offset(offset), width(width) {}

    int stride() const { return source.shape(1); }

    Array view() const {
        if (offset == 0 && width == stride()) return source;
        return mx::slice(source, {0, offset}, {source.shape(0), offset + width});
    }
};

inline Array rms_norm_v2_fused_metal(const Array& x_f, const Array& weight, float eps) {
    if (x_f.ndim() != 2 || x_f.shape(0) <= 0 || x_f.shape(1) < 8 ||
        (x_f.shape(1) % 4) != 0 || x_f.shape(1) > 4096 ||
        x_f.dtype() != mx::float32 || weight.dtype() != mx::bfloat16 ||
        weight.ndim() != 1 || weight.shape(0) != x_f.shape(1)) {
        return mx::astype(mx::fast::rms_norm(x_f, weight, eps), mx::bfloat16);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_rms_norm_v2_f32_bf16", {"x", "w", "dims", "eps"}, {"out"}, R"metal(
        const uint d = dims[0];
        const uint row = threadgroup_position_in_grid.x;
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
            val = float4(*(const device packed_float4*)(x + r_base + idx));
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
            ((device bfloat4*)(out + r_base))[tid] =
                bfloat4(bfloat16_t(o.x), bfloat16_t(o.y), bfloat16_t(o.z), bfloat16_t(o.w));
        }
        )metal", "", true);
    const int rows = x_f.shape(0);
    const int d = x_f.shape(1);
    const int tg_size = std::min(1024, ((d / 4 + 31) / 32) * 32);
    const int32_t dims_data[] = {d};
    ++rms_norm_v2_fused_calls;
    return kernel({x_f, weight, Array(dims_data, {1}, mx::int32), Array(&eps, {1}, mx::float32)},
                  {{rows, d}}, {mx::bfloat16}, {rows * tg_size, 1, 1}, {tg_size, 1, 1},
                  {{"TG_SIZE", tg_size}}, std::nullopt, false, {})[0];
}

inline Array rms_norm_v2(const Array& x, const Array& weight, float eps) {
    if (fused_mixing_enabled() && mx::default_device() == mx::Device::gpu &&
        x.dtype() == mx::float32 && weight.dtype() == mx::bfloat16 &&
        x.ndim() == 2 && x.shape(0) > 0 && x.shape(1) >= 8 &&
        (x.shape(1) % 4) == 0 && x.shape(1) <= 4096 &&
        weight.ndim() == 1 && weight.shape(0) == x.shape(1)) {
        return rms_norm_v2_fused_metal(x, weight, eps);
    }
    return mx::astype(mx::fast::rms_norm(x, weight, eps), mx::bfloat16);
}

inline Array block_attn_res_stock_metal(std::span<const Array> blocks, const Array& query, float eps) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_block_attn_res", {"b0", "b1", "b2", "b3", "b4", "b5", "q", "params", "eps"},
        {"out"}, R"metal(
        const int d = params[0];
        const int nq = params[1];
        const int row = int(threadgroup_position_in_grid.x);
        const int qi = int(threadgroup_position_in_grid.y);
        const int lid = int(thread_index_in_simdgroup);
        const device float* states[6] = {b0, b1, b2, b3, b4, b5};
        const device float* query = q + qi * d;
        float inv[M];
        float score[M];
        float peak = -INFINITY;
        #pragma unroll
        for (int i = 0; i < M; ++i) {
            const device float* src = states[i] + size_t(row) * d;
            float sq = 0.0f;
            float dotp = 0.0f;
            for (int k = lid; k < d; k += 32) {
                const float a = src[k];
                sq += a * a;
                if constexpr (M > 1) dotp += a * query[k];
            }
            inv[i] = rsqrt(simd_sum(sq) / float(d) + eps[0]);
            if constexpr (M > 1) {
                score[i] = simd_sum(dotp) * inv[i] * rsqrt(float(d));
                peak = max(peak, score[i]);
            }
        }
        if constexpr (M > 1) {
            float norm = 0.0f;
            #pragma unroll
            for (int i = 0; i < M; ++i) {
                score[i] = exp(score[i] - peak);
                norm += score[i];
            }
            #pragma unroll
            for (int i = 0; i < M; ++i) score[i] /= norm;
        } else {
            score[0] = 1.0f;
        }
        for (int k = lid; k < d; k += 32) {
            float val = 0.0f;
            #pragma unroll
            for (int i = 0; i < M; ++i) val += score[i] * (states[i][size_t(row) * d + k] * inv[i]);
            out[(size_t(row) * nq + qi) * d + k] = val;
        }
        )metal", "", true);
    if (blocks.empty() || blocks.size() > 6) throw std::invalid_argument("invalid Inkling 2 residual block count");
    const int m = static_cast<int>(blocks.size());
    const int rows = blocks.front().shape(0);
    const int d = blocks.front().shape(1);
    const bool single = query.ndim() == 1;
    const int nq = single ? 1 : query.shape(0);
    std::vector<Array> args;
    args.reserve(9);
    for (int i = 0; i < 6; ++i) {
        const auto& block = blocks[i < m ? i : 0];
        args.push_back(block.dtype() == mx::float32 ? block : mx::astype(block, mx::float32));
    }
    args.push_back(query.dtype() == mx::float32 ? query : mx::astype(query, mx::float32));
    const int32_t dims_data[] = {d, nq};
    args.emplace_back(dims_data, mx::Shape{2}, mx::int32);
    args.emplace_back(&eps, mx::Shape{1}, mx::float32);
    const mx::Shape shape = single ? mx::Shape{rows, d} : mx::Shape{rows, nq, d};
    return kernel(args, {shape}, {mx::float32}, {rows * 32, nq, 1}, {32, 1, 1},
                  {{"M", m}}, std::nullopt, false, {})[0];
}

// Vectorized multi-query BlockAttnRes kernel. Shares block reads across NQ queries,
// preserves the exact k = lid, lid+32, ... FP32 reduction order via a per-SG transpose
// buffer, and emits NQ independent contiguous [rows, d] outputs directly.
inline std::vector<Array> block_attn_res_multi_metal(std::span<const Array> blocks,
                                                     const Array& query, float eps) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_block_attn_res_multi",
        {"b0", "b1", "b2", "b3", "b4", "b5", "q", "params", "eps"},
        {"o0", "o1", "o2", "o3"}, R"metal(
        const int rows = params[0];
        const int d = params[1];
        const int lid = int(thread_index_in_simdgroup);
        const int sid = int(simdgroup_index_in_threadgroup);
        const int row = int(threadgroup_position_in_grid.x) * SG + sid;
        if (row >= rows) return;

        const device float* states[6] = {b0, b1, b2, b3, b4, b5};
        device float* outs[4] = {o0, o1, o2, o3};

        threadgroup float sbuf[SG][128];
        threadgroup float* my_buf = sbuf[sid];

        float inv[M];
        float score[NQ][M];
        float peak[NQ];
        #pragma unroll
        for (int qi = 0; qi < NQ; ++qi) peak[qi] = -INFINITY;

        const float inv_sqrt_d = rsqrt(float(d));

        #pragma unroll
        for (int i = 0; i < M; ++i) {
            const device float* src = states[i] + size_t(row) * d;
            float sq = 0.0f;
            float dotp[NQ];
            #pragma unroll
            for (int qi = 0; qi < NQ; ++qi) dotp[qi] = 0.0f;

            for (int base = 0; base < d; base += 128) {
                float4 v4 = float4(*(const device packed_float4*)(src + base + lid * 4));
                my_buf[lid * 4 + 0] = v4.x;
                my_buf[lid * 4 + 1] = v4.y;
                my_buf[lid * 4 + 2] = v4.z;
                my_buf[lid * 4 + 3] = v4.w;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int k = base + s * 32 + lid;
                    const float a = my_buf[s * 32 + lid];
                    sq += a * a;
                    if constexpr (M > 1) {
                        #pragma unroll
                        for (int qi = 0; qi < NQ; ++qi) {
                            dotp[qi] += a * q[qi * d + k];
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            inv[i] = rsqrt(simd_sum(sq) / float(d) + eps[0]);
            if constexpr (M > 1) {
                #pragma unroll
                for (int qi = 0; qi < NQ; ++qi) {
                    score[qi][i] = simd_sum(dotp[qi]) * inv[i] * inv_sqrt_d;
                    peak[qi] = max(peak[qi], score[qi][i]);
                }
            }
        }

        if constexpr (M > 1) {
            #pragma unroll
            for (int qi = 0; qi < NQ; ++qi) {
                float norm = 0.0f;
                #pragma unroll
                for (int i = 0; i < M; ++i) {
                    score[qi][i] = exp(score[qi][i] - peak[qi]);
                    norm += score[qi][i];
                }
                #pragma unroll
                for (int i = 0; i < M; ++i) score[qi][i] /= norm;
            }
        } else {
            #pragma unroll
            for (int qi = 0; qi < NQ; ++qi) score[qi][0] = 1.0f;
        }

        for (int base = 0; base < d; base += 128) {
            const int k4 = base + lid * 4;
            float4 s_vals[M];
            #pragma unroll
            for (int i = 0; i < M; ++i) {
                s_vals[i] = float4(*(const device packed_float4*)(states[i] + size_t(row) * d + k4)) * inv[i];
            }
            #pragma unroll
            for (int qi = 0; qi < NQ; ++qi) {
                float4 val = float4(0.0f);
                #pragma unroll
                for (int i = 0; i < M; ++i) {
                    val += score[qi][i] * s_vals[i];
                }
                *(device packed_float4*)(outs[qi] + size_t(row) * d + k4) = packed_float4(val);
            }
        }
        )metal", "", true);
    if (blocks.empty() || blocks.size() > 6) {
        throw std::invalid_argument("invalid Inkling 2 residual block count");
    }
    const int m = static_cast<int>(blocks.size());
    const int rows = blocks.front().shape(0);
    const int d = blocks.front().shape(1);
    const bool single = query.ndim() == 1;
    const int nq = single ? 1 : query.shape(0);
    if (nq < 1 || nq > 4) {
        throw std::invalid_argument("block_attn_res_multi_metal supports 1..4 queries");
    }
    if (rows == 0) {
        return std::vector<Array>(static_cast<size_t>(nq), mx::zeros({0, d}, mx::float32));
    }
    if (d <= 0 || (d % 128) != 0) {
        Array stock = block_attn_res_stock_metal(blocks, query, eps);
        if (single) return {stock};
        std::vector<Array> out;
        out.reserve(static_cast<size_t>(nq));
        for (int qi = 0; qi < nq; ++qi) {
            out.push_back(mx::contiguous(mx::squeeze(mx::slice(stock, {0, qi, 0}, {rows, qi + 1, d}), 1)));
        }
        return out;
    }
    constexpr int sg = 4;
    const int num_tgs = (rows + sg - 1) / sg;
    std::vector<Array> args;
    args.reserve(9);
    for (int i = 0; i < 6; ++i) {
        const auto& block = blocks[i < m ? i : 0];
        args.push_back(block.dtype() == mx::float32 ? block : mx::astype(block, mx::float32));
    }
    args.push_back(query.dtype() == mx::float32 ? query : mx::astype(query, mx::float32));
    const int32_t dims_data[] = {rows, d};
    args.emplace_back(dims_data, mx::Shape{2}, mx::int32);
    args.emplace_back(&eps, mx::Shape{1}, mx::float32);
    std::vector<mx::Shape> oshapes;
    oshapes.reserve(4);
    for (int i = 0; i < 4; ++i) {
        oshapes.push_back(i < nq ? mx::Shape{rows, d} : mx::Shape{1});
    }
    ++block_attn_res_fused_calls;
    auto res = kernel(args, oshapes, {mx::float32, mx::float32, mx::float32, mx::float32},
                      {num_tgs * 32, sg, 1}, {32, sg, 1},
                      {{"M", m}, {"NQ", nq}, {"SG", sg}}, std::nullopt, false, {});
    res.erase(res.begin() + nq, res.end());
    return res;
}

inline Array block_attn_res_metal(std::span<const Array> blocks, const Array& query, float eps) {
    if (blocks.empty() || blocks.size() > 6) throw std::invalid_argument("invalid Inkling 2 residual block count");
    const int rows = blocks.front().shape(0);
    const int d = blocks.front().shape(1);
    const bool single = query.ndim() == 1;
    const int nq = single ? 1 : query.shape(0);
    if (fused_mixing_enabled() && mx::default_device() == mx::Device::gpu &&
        rows > 0 && d > 0 && (d % 128) == 0 && nq >= 1 && nq <= 4) {
        auto parts = block_attn_res_multi_metal(blocks, query, eps);
        if (single) return parts[0];
        return mx::stack(parts, 1);
    }
    return block_attn_res_stock_metal(blocks, query, eps);
}

// Single-pass fused BlockAttnRes (NQ=1) + weighted RMSNorm v2 -> BF16.
// Eliminates the intermediate [rows, d] FP32 round-trip while matching
// rms_norm_v2(block_attn_res_metal(blocks, query, eps), norm_weight, eps) at 0 ULP.
inline Array block_attn_res_rms_norm_bf16_metal(std::span<const Array> blocks,
                                                const Array& query,
                                                const Array& norm_weight,
                                                float eps) {
    if (blocks.empty() || blocks.size() > 6) {
        throw std::invalid_argument("invalid Inkling 2 residual block count");
    }
    const int m = static_cast<int>(blocks.size());
    if (blocks.front().ndim() != 2) {
        throw std::invalid_argument("block_attn_res_rms_norm_bf16_metal requires 2D block states");
    }
    const auto expected_shape = blocks.front().shape();
    for (int i = 1; i < m; ++i) {
        if (blocks[i].ndim() != 2 || blocks[i].shape() != expected_shape) {
            throw std::invalid_argument("block_attn_res_rms_norm_bf16_metal: mismatched block shape");
        }
    }
    const int rows = expected_shape[0];
    const int d = expected_shape[1];
    auto cpu_fallback = [&]() -> Array {
        std::vector<Array> stack_items;
        stack_items.reserve(static_cast<size_t>(m));
        for (const auto& b : blocks) {
            stack_items.push_back(b.dtype() == mx::float32 ? b : mx::astype(b, mx::float32));
        }
        Array s = mx::stack(stack_items, 1);
        Array s_hat = unweighted_rms_norm_f32(s, eps);
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));
        Array q_f = query.dtype() == mx::float32 ? query : mx::astype(query, mx::float32);
        const bool single_query = (q_f.ndim() == 1);
        if (single_query) q_f = mx::reshape(q_f, {1, d});
        Array scores = mx::matmul(s_hat, mx::transpose(q_f)) * Array(inv_sqrt_d, mx::float32);
        Array alpha = mx::softmax(scores, 1);
        Array y = mx::matmul(mx::transpose(alpha, {0, 2, 1}), s_hat);
        if (single_query) y = mx::squeeze(y, 1);
        return rms_norm_v2(y, norm_weight, eps);
    };
    const bool on_gpu = mx::default_device() == mx::Device::gpu;
    if (query.ndim() != 1 || query.shape(0) != d) {
        return on_gpu ? rms_norm_v2(block_attn_res_metal(blocks, query, eps), norm_weight, eps)
                      : cpu_fallback();
    }
    if (rows == 0) {
        return mx::zeros({0, d}, mx::bfloat16);
    }
    if (!on_gpu) {
        return cpu_fallback();
    }
    if (!fused_mixing_enabled() || !fused_bar_norm_enabled() ||
        norm_weight.ndim() != 1 || norm_weight.shape(0) != d ||
        norm_weight.dtype() != mx::bfloat16 ||
        d <= 0 || (d % 128) != 0 || d > 4096) {
        return rms_norm_v2(block_attn_res_metal(blocks, query, eps), norm_weight, eps);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_block_attn_res_rms_norm_bf16",
        {"b0", "b1", "b2", "b3", "b4", "b5", "q", "w", "dims", "eps"},
        {"out"}, R"metal(
        const uint d = dims[0];
        const uint row = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint lid = thread_index_in_simdgroup;
        const uint sid = simdgroup_index_in_threadgroup;
        const uint n_sg = (TG_SIZE + 31u) / 32u;
        const size_t r_base = size_t(row) * size_t(d);

        const device float* states[6] = {b0, b1, b2, b3, b4, b5};
        threadgroup float sbuf[6][128];
        threadgroup float shared_inv[6];
        threadgroup float shared_score[6];
        threadgroup float local_sums[32];

        const float inv_sqrt_d = rsqrt(float(d));

        for (int i = int(sid); i < M; i += int(n_sg)) {
            threadgroup float* my_buf = sbuf[sid];
            const device float* src = states[i] + r_base;
            float sq = 0.0f;
            float dotp = 0.0f;
            for (uint base = 0u; base < d; base += 128u) {
                const float4 v4 = float4(*(const device packed_float4*)(src + base + lid * 4u));
                my_buf[lid * 4u + 0u] = v4.x;
                my_buf[lid * 4u + 1u] = v4.y;
                my_buf[lid * 4u + 2u] = v4.z;
                my_buf[lid * 4u + 3u] = v4.w;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    const uint k = base + s * 32u + lid;
                    const float a = my_buf[s * 32u + lid];
                    sq += a * a;
                    if constexpr (M > 1) {
                        dotp += a * q[k];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            const float inv_i = rsqrt(simd_sum(sq) / float(d) + eps[0]);
            float sc_i = 1.0f;
            if constexpr (M > 1) {
                sc_i = simd_sum(dotp) * inv_i * inv_sqrt_d;
            }
            if (lid == 0u) {
                shared_inv[i] = inv_i;
                shared_score[i] = sc_i;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sid == 0u && lid == 0u) {
            if constexpr (M > 1) {
                float peak = -INFINITY;
                #pragma unroll
                for (int i = 0; i < M; ++i) {
                    peak = max(peak, shared_score[i]);
                }
                float norm = 0.0f;
                #pragma unroll
                for (int i = 0; i < M; ++i) {
                    shared_score[i] = exp(shared_score[i] - peak);
                    norm += shared_score[i];
                }
                #pragma unroll
                for (int i = 0; i < M; ++i) {
                    shared_score[i] /= norm;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint idx = tid * 4u;
        float4 val = float4(0.0f);
        float acc = 0.0f;
        if (idx < d) {
            #pragma unroll
            for (int i = 0; i < M; ++i) {
                const float4 sv =
                    float4(*(const device packed_float4*)(states[i] + r_base + idx)) * shared_inv[i];
                val += shared_score[i] * sv;
            }
            acc += val.x * val.x;
            acc += val.y * val.y;
            acc += val.z * val.z;
            acc += val.w * val.w;
        }
        acc = simd_sum(acc);
        if (lid == 0u) local_sums[sid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sid == 0u) {
            float s = (lid < n_sg) ? local_sums[lid] : 0.0f;
            s = simd_sum(s);
            if (lid == 0u) local_sums[0] = metal::precise::rsqrt(s / float(d) + eps[0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = local_sums[0];

        if (idx < d) {
            const float4 wv = float4(*(const device packed_bfloat4*)(w + idx));
            const float4 o = val * inv * wv;
            *(device packed_bfloat4*)(out + r_base + idx) =
                packed_bfloat4(bfloat16_t(o.x), bfloat16_t(o.y), bfloat16_t(o.z), bfloat16_t(o.w));
        }
        )metal", "", true);
    const int tg_size = std::min(1024, ((d / 4 + 31) / 32) * 32);
    std::vector<Array> args;
    args.reserve(10);
    for (int i = 0; i < m; ++i) {
        const auto& block = blocks[i];
        args.push_back(block.dtype() == mx::float32 ? block : mx::astype(block, mx::float32));
    }
    for (int i = m; i < 6; ++i) {
        args.push_back(args[0]);
    }
    args.push_back(query.dtype() == mx::float32 ? query : mx::astype(query, mx::float32));
    args.push_back(norm_weight);
    const int32_t dims_data[] = {d};
    args.emplace_back(dims_data, mx::Shape{1}, mx::int32);
    args.emplace_back(&eps, mx::Shape{1}, mx::float32);
    ++block_attn_res_rms_norm_calls;
    return kernel(args, {{rows, d}}, {mx::bfloat16},
                  {tg_size, rows, 1}, {tg_size, 1, 1},
                  {{"M", m}, {"TG_SIZE", tg_size}}, std::nullopt, false, {})[0];
}

// Fuse BlockAttnRes for two or three queries with one weighted RMSNorm v2 per query.
// Every query shares the block reads. Matches block_attn_res_multi_metal plus rms_norm_v2
// per query at 0 ULP without the [rows, d] FP32 intermediates.
inline std::vector<Array> block_attn_res_multi_rms_norm_bf16_metal(std::span<const Array> blocks,
                                                                   const Array& query,
                                                                   std::span<const Array> norm_weights,
                                                                   float eps) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_block_attn_res_multi_rms_norm_bf16",
        {"b0", "b1", "b2", "b3", "b4", "b5", "q", "w0", "w1", "w2", "dims", "eps"},
        {"o0", "o1", "o2"}, R"metal(
        const uint d = dims[0];
        const uint row = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint lid = thread_index_in_simdgroup;
        const uint sid = simdgroup_index_in_threadgroup;
        const uint n_sg = (TG_SIZE + 31u) / 32u;
        const size_t r_base = size_t(row) * size_t(d);

        const device float* states[6] = {b0, b1, b2, b3, b4, b5};
        const device bfloat16_t* weights[3] = {w0, w1, w2};
        device bfloat16_t* outs[3] = {o0, o1, o2};
        threadgroup float sbuf[6][128];
        threadgroup float shared_inv[6];
        threadgroup float shared_score[NQ][6];
        threadgroup float local_sums[NQ][32];

        const float inv_sqrt_d = rsqrt(float(d));

        for (int i = int(sid); i < M; i += int(n_sg)) {
            threadgroup float* my_buf = sbuf[sid];
            const device float* src = states[i] + r_base;
            float sq = 0.0f;
            float dotp[NQ];
            #pragma unroll
            for (int qi = 0; qi < NQ; ++qi) dotp[qi] = 0.0f;
            for (uint base = 0u; base < d; base += 128u) {
                const float4 v4 = float4(*(const device packed_float4*)(src + base + lid * 4u));
                my_buf[lid * 4u + 0u] = v4.x;
                my_buf[lid * 4u + 1u] = v4.y;
                my_buf[lid * 4u + 2u] = v4.z;
                my_buf[lid * 4u + 3u] = v4.w;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    const uint k = base + s * 32u + lid;
                    const float a = my_buf[s * 32u + lid];
                    sq += a * a;
                    if constexpr (M > 1) {
                        #pragma unroll
                        for (int qi = 0; qi < NQ; ++qi) dotp[qi] += a * q[uint(qi) * d + k];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            const float inv_i = rsqrt(simd_sum(sq) / float(d) + eps[0]);
            if (lid == 0u) shared_inv[i] = inv_i;
            #pragma unroll
            for (int qi = 0; qi < NQ; ++qi) {
                float sc_i = 1.0f;
                if constexpr (M > 1) sc_i = simd_sum(dotp[qi]) * inv_i * inv_sqrt_d;
                if (lid == 0u) shared_score[qi][i] = sc_i;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sid == 0u && lid < uint(NQ)) {
            if constexpr (M > 1) {
                threadgroup float* score = shared_score[lid];
                float peak = -INFINITY;
                #pragma unroll
                for (int i = 0; i < M; ++i) peak = max(peak, score[i]);
                float norm = 0.0f;
                #pragma unroll
                for (int i = 0; i < M; ++i) {
                    score[i] = exp(score[i] - peak);
                    norm += score[i];
                }
                #pragma unroll
                for (int i = 0; i < M; ++i) score[i] /= norm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint idx = tid * 4u;
        float4 val[NQ];
        float acc[NQ];
        #pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            val[qi] = float4(0.0f);
            acc[qi] = 0.0f;
        }
        if (idx < d) {
            #pragma unroll
            for (int i = 0; i < M; ++i) {
                const float4 sv =
                    float4(*(const device packed_float4*)(states[i] + r_base + idx)) * shared_inv[i];
                #pragma unroll
                for (int qi = 0; qi < NQ; ++qi) val[qi] += shared_score[qi][i] * sv;
            }
            #pragma unroll
            for (int qi = 0; qi < NQ; ++qi) {
                acc[qi] += val[qi].x * val[qi].x;
                acc[qi] += val[qi].y * val[qi].y;
                acc[qi] += val[qi].z * val[qi].z;
                acc[qi] += val[qi].w * val[qi].w;
            }
        }
        #pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            const float part = simd_sum(acc[qi]);
            if (lid == 0u) local_sums[qi][sid] = part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sid == 0u) {
            #pragma unroll
            for (int qi = 0; qi < NQ; ++qi) {
                const float s = simd_sum((lid < n_sg) ? local_sums[qi][lid] : 0.0f);
                if (lid == 0u) local_sums[qi][0] = metal::precise::rsqrt(s / float(d) + eps[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (idx < d) {
            #pragma unroll
            for (int qi = 0; qi < NQ; ++qi) {
                const float inv = local_sums[qi][0];
                const float4 wv = float4(*(const device packed_bfloat4*)(weights[qi] + idx));
                const float4 o = val[qi] * inv * wv;
                *(device packed_bfloat4*)(outs[qi] + r_base + idx) =
                    packed_bfloat4(bfloat16_t(o.x), bfloat16_t(o.y), bfloat16_t(o.z), bfloat16_t(o.w));
            }
        }
        )metal", "", true);
    const int m = static_cast<int>(blocks.size());
    const int nq = static_cast<int>(norm_weights.size());
    if (m < 1 || m > 6 || nq < 2 || nq > 3) {
        throw std::invalid_argument("invalid Inkling 2 residual block or query count");
    }
    const mx::Shape shape = blocks.front().shape();
    if (shape.size() != 2 || query.shape() != mx::Shape{nq, shape[1]}) {
        throw std::invalid_argument("Inkling 2 residual queries need one norm weight each");
    }
    for (const auto& block : blocks) {
        if (block.shape() != shape) throw std::invalid_argument("mismatched Inkling 2 residual block shape");
    }
    const int rows = shape[0], d = shape[1];
    if (rows == 0) return std::vector<Array>(static_cast<size_t>(nq), mx::zeros({0, d}, mx::bfloat16));
    const bool weights_ok = std::all_of(norm_weights.begin(), norm_weights.end(), [&](const Array& w) {
        return w.dtype() == mx::bfloat16 && w.shape() == mx::Shape{d};
    });
    if (mx::default_device() != mx::Device::gpu || !fused_mixing_enabled() || !fused_bar_norm_enabled() ||
        !weights_ok || d <= 0 || (d % 128) != 0 || d > 4096) {
        const auto row_query = [&](int qi) { return mx::reshape(mx::slice(query, {qi, 0}, {qi + 1, d}), {d}); };
        std::vector<Array> mixed;
        if (mx::default_device() == mx::Device::gpu && fused_mixing_enabled() && d > 0 && (d % 128) == 0) {
            mixed = block_attn_res_multi_metal(blocks, query, eps);
            for (int qi = 0; qi < nq; ++qi) mixed[qi] = rms_norm_v2(mixed[qi], norm_weights[qi], eps);
        } else {
            for (int qi = 0; qi < nq; ++qi) {
                mixed.push_back(block_attn_res_rms_norm_bf16_metal(blocks, row_query(qi), norm_weights[qi], eps));
            }
        }
        return mixed;
    }
    const auto as_f32 = [](const Array& a) { return a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32); };
    std::vector<Array> args;
    args.reserve(12);
    for (int i = 0; i < 6; ++i) args.push_back(i < m ? as_f32(blocks[i]) : args[0]);
    args.push_back(as_f32(query));
    for (int i = 0; i < 3; ++i) args.push_back(norm_weights[i < nq ? i : 0]);
    // MLX binds arrays below eight elements as constants. Eight entries keep every slot in device space.
    const int32_t dims_data[8] = {d};
    const float eps_data[8] = {eps};
    args.emplace_back(dims_data, mx::Shape{8}, mx::int32);
    args.emplace_back(eps_data, mx::Shape{8}, mx::float32);
    const int tg_size = std::min(1024, ((d / 4 + 31) / 32) * 32);
    ++block_attn_res_multi_rms_norm_calls;
    auto out = kernel(args, {shape, shape, nq == 3 ? shape : mx::Shape{1}},
                      {mx::bfloat16, mx::bfloat16, mx::bfloat16},
                      {tg_size, rows, 1}, {tg_size, 1, 1},
                      {{"M", m}, {"NQ", nq}, {"TG_SIZE", tg_size}}, std::nullopt, false, {});
    out.erase(out.begin() + nq, out.end());
    return out;
}

inline std::vector<Array> qkv_r_prep(const ProjectionSlice& q, const ProjectionSlice& k,
                                     const ProjectionSlice& v, const ProjectionSlice& r,
                                     const ProjectionSlice& sink, const Array& q_scale, const Array& r_scale,
                                     const std::optional<Array>& tau, const Inkling2Config& cfg) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_qkv_r_prep", {"q", "k", "v", "r", "sink", "qs", "rs", "tau", "dims", "params"},
        {"qo", "ko", "vo", "ro", "sink_out"}, R"metal(
        const uint nq = dims[0], nkv = dims[1], hd = dims[2], dr = dims[3];
        uint h = threadgroup_position_in_grid.x;
        const uint t = threadgroup_position_in_grid.y;
        const uint lid = thread_index_in_simdgroup;
        const device bfloat16_t* src;
        const device bfloat16_t* scale = nullptr;
        device bfloat16_t* dst;
        uint heads, width, part;
        bool is_value = false;
        float limit = params[0];
        if (h < nq) {
            src = q; dst = qo; scale = qs; heads = nq; width = hd; part = 0;
            if (lid == 0) sink_out[size_t(t) * nq + h] = sink[size_t(t) * dims[12] + dims[13] + h];
        } else if ((h -= nq) < nkv) {
            src = k; dst = ko; heads = nkv; width = hd; part = 1;
        } else if ((h -= nkv) < nkv) {
            src = v; dst = vo; heads = nkv; width = hd; part = 2; is_value = true;
        } else {
            h -= nkv; src = r; dst = ro; scale = rs; heads = nq; width = dr; part = 3; limit = params[1];
        }
        const size_t off = size_t(t) * dims[4 + 2 * part] + dims[5 + 2 * part] + h * width;
        const size_t out_off = (size_t(t) * heads + h) * width;
        float sq = 0.0f;
        if (width <= 128u) {
            float cached[4];
            uint n = 0u;
            for (uint i = lid; i < width; i += 32u) {
                float x = float(src[off + i]);
                if (scale != nullptr) x *= float(scale[h * width + i]);
                cached[n++] = x;
                sq += x * x;
            }
            const float total = simd_sum(sq);
            const float factor = is_value ? rsqrt(total / float(width) + params[2])
                                          : min(1.0f, limit / (sqrt(total) + params[2]));
            n = 0u;
            if constexpr (TAU) {
                const float tau_v = (scale != nullptr) ? tau[t] : 1.0f;
                for (uint i = lid; i < width; i += 32u) {
                    float x = cached[n++] * factor;
                    if (scale != nullptr) x *= tau_v;
                    dst[out_off + i] = bfloat16_t(x);
                }
            } else {
                for (uint i = lid; i < width; i += 32u) {
                    dst[out_off + i] = bfloat16_t(cached[n++] * factor);
                }
            }
        } else {
            for (uint i = lid; i < width; i += 32u) {
                float x = float(src[off + i]);
                if (scale != nullptr) x *= float(scale[h * width + i]);
                sq += x * x;
            }
            const float total = simd_sum(sq);
            const float factor = is_value ? rsqrt(total / float(width) + params[2])
                                          : min(1.0f, limit / (sqrt(total) + params[2]));
            for (uint i = lid; i < width; i += 32u) {
                float x = float(src[off + i]);
                if (scale != nullptr) x *= float(scale[h * width + i]);
                x *= factor;
                if constexpr (TAU) if (scale != nullptr) x *= tau[t];
                dst[out_off + i] = bfloat16_t(x);
            }
        }
        )metal", "", true);
    const int rows = q.source.shape(0), nq = cfg.num_attention_heads, nkv = cfg.num_key_value_heads;
    const int hd = cfg.head_dim, dr = cfg.d_rel;
    const int32_t dims_data[] = {nq, nkv, hd, dr, q.stride(), q.offset, k.stride(), k.offset,
                                 v.stride(), v.offset, r.stride(), r.offset, sink.stride(), sink.offset};
    const float p[] = {cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold, cfg.rms_norm_eps};
    Array dims(dims_data, {14}, mx::int32);
    Array params(p, {3}, mx::float32);
    if (hd <= 128 && dr <= 128) qkv_r_prep_1p_calls.fetch_add(1, std::memory_order_relaxed);
    return kernel({q.source, k.source, v.source, r.source, sink.source,
                   q_scale, r_scale, tau ? *tau : params, dims, params},
                  {{rows, nq, hd}, {rows, nkv, hd}, {rows, nkv, hd}, {rows, nq, dr}, {rows, nq}},
                  {mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16},
                  {(2 * nq + 2 * nkv) * 32, rows, 1}, {32, 1, 1}, {{"TAU", tau.has_value()}},
                  std::nullopt, false, {});
}

// K/V-only subset of qkv_r_prep (0-ULP identical) for pruned final-visit prefill chunks.
inline std::pair<Array, Array> kv_prep_metal(const Array& k, const Array& v,
                                             const Inkling2Config& cfg) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_kv_prep", {"k", "v", "dims", "params"}, {"ko", "vo"}, R"metal(
        const uint nkv = dims[0], hd = dims[1];
        uint h = threadgroup_position_in_grid.x;
        const uint t = threadgroup_position_in_grid.y;
        const uint lid = thread_index_in_simdgroup;
        const bool is_value = (h >= nkv);
        if (is_value) h -= nkv;
        const device bfloat16_t* src = is_value ? v : k;
        device bfloat16_t* dst = is_value ? vo : ko;
        const size_t off = (size_t(t) * nkv + h) * hd;
        float sq = 0.0f;
        if (hd <= 128u) {
            float cached[4];
            uint n = 0u;
            for (uint i = lid; i < hd; i += 32u) {
                const float x = float(src[off + i]);
                cached[n++] = x;
                sq += x * x;
            }
            const float total = simd_sum(sq);
            const float factor = is_value ? rsqrt(total / float(hd) + params[1])
                                          : min(1.0f, params[0] / (sqrt(total) + params[1]));
            n = 0u;
            for (uint i = lid; i < hd; i += 32u) {
                dst[off + i] = bfloat16_t(cached[n++] * factor);
            }
        } else {
            for (uint i = lid; i < hd; i += 32u) {
                const float x = float(src[off + i]);
                sq += x * x;
            }
            const float total = simd_sum(sq);
            const float factor = is_value ? rsqrt(total / float(hd) + params[1])
                                          : min(1.0f, params[0] / (sqrt(total) + params[1]));
            for (uint i = lid; i < hd; i += 32u) {
                dst[off + i] = bfloat16_t(float(src[off + i]) * factor);
            }
        }
        )metal", "", true);
    const Array kc = k.flags().row_contiguous ? k : mx::contiguous(k);
    const Array vc = v.flags().row_contiguous ? v : mx::contiguous(v);
    const int rows = kc.shape(0), nkv = cfg.num_key_value_heads, hd = cfg.head_dim;
    const int32_t dims_data[] = {nkv, hd};
    const float p[] = {cfg.qk_l2_clip_threshold, cfg.rms_norm_eps};
    if (hd <= 128) kv_prep_1p_calls.fetch_add(1, std::memory_order_relaxed);
    auto out = kernel({kc, vc, Array(dims_data, {2}, mx::int32), Array(p, {2}, mx::float32)},
                      {{rows, nkv, hd}, {rows, nkv, hd}}, {mx::bfloat16, mx::bfloat16},
                      {2 * nkv * 32, rows, 1}, {32, 1, 1}, {}, std::nullopt, false, {});
    return {out[0], out[1]};
}

// Q/R/sink-only subset of qkv_r_prep (0-ULP identical) for pruned final-visit tail rows.
inline std::vector<Array> qr_sink_prep_metal(const ProjectionSlice& q, const ProjectionSlice& r,
                                             const ProjectionSlice& sink, const Array& q_scale,
                                             const Array& r_scale, const std::optional<Array>& tau,
                                             const Inkling2Config& cfg) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_qr_sink_prep", {"q", "r", "sink", "qs", "rs", "tau", "dims", "params"},
        {"qo", "ro", "sink_out"}, R"metal(
        const uint nq = dims[0], hd = dims[1], dr = dims[2];
        uint h = threadgroup_position_in_grid.x;
        const uint t = threadgroup_position_in_grid.y;
        const uint lid = thread_index_in_simdgroup;
        const bool is_r = (h >= nq);
        if (is_r) h -= nq;
        const device bfloat16_t* src = is_r ? r : q;
        const device bfloat16_t* scale = is_r ? rs : qs;
        device bfloat16_t* dst = is_r ? ro : qo;
        const uint width = is_r ? dr : hd;
        const float limit = is_r ? params[1] : params[0];
        if (!is_r && lid == 0) {
            sink_out[size_t(t) * nq + h] = sink[size_t(t) * dims[7] + dims[8] + h];
        }
        const size_t off = size_t(t) * (is_r ? dims[5] : dims[3]) + (is_r ? dims[6] : dims[4]) + h * width;
        const size_t out_off = (size_t(t) * nq + h) * width;
        float sq = 0.0f;
        if (width <= 128u) {
            float cached[4];
            uint n = 0u;
            for (uint i = lid; i < width; i += 32u) {
                const float x = float(src[off + i]) * float(scale[h * width + i]);
                cached[n++] = x;
                sq += x * x;
            }
            const float total = simd_sum(sq);
            const float factor = min(1.0f, limit / (sqrt(total) + params[2]));
            n = 0u;
            if constexpr (TAU) {
                const float tau_v = tau[t];
                for (uint i = lid; i < width; i += 32u) {
                    dst[out_off + i] = bfloat16_t((cached[n++] * factor) * tau_v);
                }
            } else {
                for (uint i = lid; i < width; i += 32u) {
                    dst[out_off + i] = bfloat16_t(cached[n++] * factor);
                }
            }
        } else {
            for (uint i = lid; i < width; i += 32u) {
                const float x = float(src[off + i]) * float(scale[h * width + i]);
                sq += x * x;
            }
            const float total = simd_sum(sq);
            const float factor = min(1.0f, limit / (sqrt(total) + params[2]));
            for (uint i = lid; i < width; i += 32u) {
                float x = float(src[off + i]) * float(scale[h * width + i]) * factor;
                if constexpr (TAU) x *= tau[t];
                dst[out_off + i] = bfloat16_t(x);
            }
        }
        )metal", "", true);
    const int rows = q.source.shape(0), nq = cfg.num_attention_heads;
    const int hd = cfg.head_dim, dr = cfg.d_rel;
    const int32_t dims_data[] = {nq, hd, dr, q.stride(), q.offset, r.stride(), r.offset,
                                 sink.stride(), sink.offset};
    const float p[] = {cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold, cfg.rms_norm_eps};
    Array params(p, {3}, mx::float32);
    if (hd <= 128 && dr <= 128) qr_sink_prep_1p_calls.fetch_add(1, std::memory_order_relaxed);
    return kernel({q.source, r.source, sink.source, q_scale, r_scale,
                   tau ? *tau : params, Array(dims_data, {9}, mx::int32), params},
                  {{rows, nq, hd}, {rows, nq, dr}, {rows, nq}},
                  {mx::bfloat16, mx::bfloat16, mx::bfloat16},
                  {2 * nq * 32, rows, 1}, {32, 1, 1}, {{"TAU", tau.has_value()}},
                  std::nullopt, false, {});
}

struct SconvBatch {
    Array output;
    Array history;

    Array state(int lane) const {
        return mx::slice(history, {lane * 3, 0}, {(lane + 1) * 3, history.shape(1)});
    }
};

inline SconvBatch sconv_batch_vec_metal(const ProjectionSlice& x, std::span<const Array> states,
                                        const Array& ends, const Array& weight,
                                        const std::optional<ProjectionSlice>& dynamic, int head_dim,
                                        bool out_f32 = false) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_sconv_batch_vec",
        {"x", "s0", "s1", "s2", "s3", "ends", "weight", "dyn", "dims"},
        {"out", "history"}, R"metal(
        const int rows = dims[0], cols = dims[1], lanes = dims[2], hd = dims[3];
        const int dyn_stride = dims[4], dyn_offset = dims[7];
        const int stride = dims[5], offset = dims[6];
        const int c4 = int(thread_position_in_grid.x);
        const int c = c4 * 4;
        const int ty = int(thread_position_in_grid.y);
        if (c >= cols) return;
        const device bfloat16_t* states[4] = {s0, s1, s2, s3};
        const int num_row_tiles = (rows + TILE_Y - 1) / TILE_Y;

        if (ty >= num_row_tiles) {
            const int h_idx = ty - num_row_tiles;
            if (h_idx >= lanes * 3) return;
            const int lane = h_idx / 3;
            const int index = ends[lane + 1] - 3 + h_idx % 3;
            const int t = index - ends[lane];
            const packed_bfloat4 val = (t < 0)
                ? *(const device packed_bfloat4*)(states[lane] + size_t(t + 3) * cols + c)
                : *(const device packed_bfloat4*)(x + size_t(index) * stride + offset + c);
            *(device packed_bfloat4*)(history + size_t(h_idx) * cols + c) = val;
            return;
        }

        const int y0 = ty * TILE_Y;
        const int y1 = min(y0 + TILE_Y, rows);

        float4 wt[4];
        if constexpr (DYNAMIC) {
            #pragma unroll
            for (int tap = 0; tap < 4; ++tap) {
                wt[tap] = float4(*(const device packed_bfloat4*)(weight + size_t(tap) * cols + c));
            }
        } else {
            #pragma unroll
            for (int ch = 0; ch < 4; ++ch) {
                const float4 wc = float4(*(const device packed_bfloat4*)(weight + size_t(c + ch) * 4));
                wt[0][ch] = wc.x;
                wt[1][ch] = wc.y;
                wt[2][ch] = wc.z;
                wt[3][ch] = wc.w;
            }
        }

        const float inv = DYNAMIC ? 1.0f / 3.0f : 0.44721359549995793928f;
        const int h_idx_dyn = DYNAMIC ? (c / hd) : 0;
        int lane = 0;
        while (lane + 1 < lanes && y0 >= ends[lane + 1]) ++lane;

        auto load_x = [&](int y_pos, int ln) -> float4 {
            const int t = y_pos - ends[ln];
            if (t < 0) {
                return float4(*(const device packed_bfloat4*)(states[ln] + size_t(3 + t) * cols + c));
            }
            return float4(*(const device packed_bfloat4*)(x + size_t(y_pos) * stride + offset + c));
        };

        float4 r0 = load_x(y0 - 3, lane);
        float4 r1 = load_x(y0 - 2, lane);
        float4 r2 = load_x(y0 - 1, lane);

        for (int y = y0; y < y1; ++y) {
            if (y >= ends[lane + 1]) {
                while (lane + 1 < lanes && y >= ends[lane + 1]) {
                    ++lane;
                }
                r0 = load_x(y - 3, lane);
                r1 = load_x(y - 2, lane);
                r2 = load_x(y - 1, lane);
            }
            float4 r3 = float4(*(const device packed_bfloat4*)(x + size_t(y) * stride + offset + c));
            float4 acc = float4(0.0f);
            if constexpr (DYNAMIC) {
                const float4 dv = float4(*(const device packed_bfloat4*)(dyn + size_t(y) * dyn_stride + dyn_offset + h_idx_dyn * 4));
                acc += (wt[0] + dv.x) * r3;
                acc += (wt[1] + dv.y) * r2;
                acc += (wt[2] + dv.z) * r1;
                acc += (wt[3] + dv.w) * r0;
            } else {
                acc += wt[0] * r0;
                acc += wt[1] * r1;
                acc += wt[2] * r2;
                acc += wt[3] * r3;
            }
            const float4 conv_f = (r3 + acc) * inv;
            if constexpr (OUT_F32) {
                const float4 conv_q = float4(
                    float(bfloat16_t(conv_f.x)), float(bfloat16_t(conv_f.y)),
                    float(bfloat16_t(conv_f.z)), float(bfloat16_t(conv_f.w)));
                *(device packed_float4*)(out + size_t(y) * cols + c) = packed_float4(conv_q);
            } else {
                ((device bfloat4*)(out + size_t(y) * cols))[c4] =
                    bfloat4(bfloat16_t(conv_f.x), bfloat16_t(conv_f.y),
                            bfloat16_t(conv_f.z), bfloat16_t(conv_f.w));
            }
            r0 = r1;
            r1 = r2;
            r2 = r3;
        }
        )metal", "", true);
    const int rows = x.source.shape(0), cols = x.width, lanes = static_cast<int>(states.size());
    constexpr int tile_y = 8;
    const int num_row_tiles = (rows + tile_y - 1) / tile_y;
    const int grid_x = cols / 4;
    const int tg_x = std::min(grid_x, 128);
    std::vector<Array> args{x.source};
    for (int i = 0; i < 4; ++i) args.push_back(states[i < lanes ? i : 0]);
    args.insert(args.end(), {ends, weight, dynamic ? dynamic->source : weight});
    const int32_t dims_data[] = {rows, cols, lanes, head_dim, dynamic ? dynamic->stride() : 0,
                                 x.stride(), x.offset, dynamic ? dynamic->offset : 0};
    args.emplace_back(dims_data, mx::Shape{8}, mx::int32);
    ++sconv_vec_calls;
    auto out = kernel(args, {{rows, cols}, {lanes * 3, cols}},
                      {out_f32 ? mx::float32 : mx::bfloat16, mx::bfloat16},
                      {grid_x, num_row_tiles + lanes * 3, 1}, {tg_x, 1, 1},
                      {{"DYNAMIC", dynamic.has_value()}, {"TILE_Y", tile_y}, {"OUT_F32", out_f32}},
                      std::nullopt, false, {});
    return {out[0], out[1]};
}

inline SconvBatch sconv_batch(const ProjectionSlice& x, std::span<const Array> states,
                              const Array& ends, const Array& weight,
                              const std::optional<ProjectionSlice>& dynamic, int head_dim, int heads,
                              bool out_f32 = false) {
    const int rows = x.source.shape(0), cols = x.width, lanes = static_cast<int>(states.size());
    if (lanes < 1 || lanes > 4) throw std::invalid_argument("Inkling 2 batch convolution needs one to four lanes");
    if (dynamic && dynamic->width != heads * 4) {
        throw std::invalid_argument("Inkling 2 dynamic convolution needs four weights per head");
    }
    if (fused_mixing_enabled() && mx::default_device() == mx::Device::gpu &&
        rows >= 64 && cols > 0 && (cols % 4) == 0 &&
        (!dynamic.has_value() || (head_dim > 0 && (head_dim % 4) == 0))) {
        return sconv_batch_vec_metal(x, states, ends, weight, dynamic, head_dim, out_f32);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_sconv_batch", {"x", "s0", "s1", "s2", "s3", "ends", "weight", "dyn", "dims"},
        {"out", "history"}, R"metal(
        const int rows = dims[0], cols = dims[1], lanes = dims[2], hd = dims[3];
        const int dyn_stride = dims[4], dyn_offset = dims[7];
        const int stride = dims[5], offset = dims[6];
        const int c = int(thread_position_in_grid.x);
        const int y = int(thread_position_in_grid.y);
        if (c >= cols || y >= rows + lanes * 3) return;
        const device bfloat16_t* states[4] = {s0, s1, s2, s3};
        if (y >= rows) {
            const int lane = (y - rows) / 3;
            const int index = ends[lane + 1] - 3 + (y - rows) % 3;
            const int t = index - ends[lane];
            history[size_t(y - rows) * cols + c] = t < 0
                ? states[lane][size_t(t + 3) * cols + c] : x[size_t(index) * stride + offset + c];
            return;
        }
        int lane = 0;
        while (y >= ends[lane + 1]) ++lane;
        const int t = y - ends[lane];
        float acc = 0.0f;
        #pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
            const int lag = DYNAMIC ? tap : 3 - tap;
            const float a = float(lag > t ? states[lane][size_t(3 + t - lag) * cols + c]
                                         : x[size_t(y - lag) * stride + offset + c]);
            float w;
            if constexpr (DYNAMIC) w = float(weight[size_t(tap) * cols + c]) +
                                        float(dyn[size_t(y) * dyn_stride + dyn_offset + (c / hd) * 4 + tap]);
            else w = float(weight[size_t(c) * 4 + tap]);
            acc += w * a;
        }
        const float inv = DYNAMIC ? 1.0f / 3.0f : 0.44721359549995793928f;
        const bfloat16_t conv = bfloat16_t((float(x[size_t(y) * stride + offset + c]) + acc) * inv);
        if constexpr (OUT_F32) {
            ((device float*)out)[size_t(y) * cols + c] = float(conv);
        } else {
            ((device bfloat16_t*)out)[size_t(y) * cols + c] = conv;
        }
        )metal", "", true);
    std::vector<Array> args{x.source};
    for (int i = 0; i < 4; ++i) args.push_back(states[i < lanes ? i : 0]);
    args.insert(args.end(), {ends, weight, dynamic ? dynamic->source : weight});
    const int32_t dims_data[] = {rows, cols, lanes, head_dim, dynamic ? dynamic->stride() : 0,
                                 x.stride(), x.offset, dynamic ? dynamic->offset : 0};
    args.emplace_back(dims_data, mx::Shape{8}, mx::int32);
    auto out = kernel(args, {{rows, cols}, {lanes * 3, cols}},
                      {out_f32 ? mx::float32 : mx::bfloat16, mx::bfloat16},
                      {cols, rows + lanes * 3, 1}, {std::min(cols, 128), 1, 1},
                      {{"DYNAMIC", dynamic.has_value()}, {"OUT_F32", out_f32}},
                      std::nullopt, false, {});
    return {out[0], out[1]};
}

inline SconvBatch static_sconv_batch_cpu(const ProjectionSlice& x, std::span<const Array> states,
                                         const Array& ends, const StaticSconvWeights& weight,
                                         bool out_f32) {
    const int cols = x.width, lanes = static_cast<int>(states.size());
    Array ends_c = ends.flags().row_contiguous ? ends : mx::contiguous(ends);
    mx::eval(ends_c);
    const int32_t* ends_p = ends_c.data<int32_t>();
    const Array x_view = x.view();
    const Array w_f = mx::astype(mx::reshape(weight.weight, {cols, 4}), mx::float32);
    const Array w0 = mx::reshape(mx::slice(w_f, {0, 0}, {cols, 1}), {1, cols});
    const Array w1 = mx::reshape(mx::slice(w_f, {0, 1}, {cols, 2}), {1, cols});
    const Array w2 = mx::reshape(mx::slice(w_f, {0, 2}, {cols, 3}), {1, cols});
    const Array w3 = mx::reshape(mx::slice(w_f, {0, 3}, {cols, 4}), {1, cols});
    const Array inv(0.44721359549995793928f, mx::float32);
    std::vector<Array> out_parts;
    std::vector<Array> hist_parts;
    out_parts.reserve(static_cast<size_t>(lanes));
    hist_parts.reserve(static_cast<size_t>(lanes));
    for (int lane = 0; lane < lanes; ++lane) {
        const int s0 = ends_p[lane];
        const int s1 = ends_p[lane + 1];
        const int len = s1 - s0;
        const Array st = states[static_cast<size_t>(lane)];
        if (len <= 0) {
            hist_parts.push_back(st);
            continue;
        }
        const Array xl = mx::slice(x_view, {s0, 0}, {s1, cols});
        const Array seq = mx::concatenate({st, xl}, 0);
        const Array r0 = mx::astype(mx::slice(seq, {0, 0}, {len, cols}), mx::float32);
        const Array r1 = mx::astype(mx::slice(seq, {1, 0}, {len + 1, cols}), mx::float32);
        const Array r2 = mx::astype(mx::slice(seq, {2, 0}, {len + 2, cols}), mx::float32);
        const Array r3 = mx::astype(mx::slice(seq, {3, 0}, {len + 3, cols}), mx::float32);
        Array acc = mx::zeros({len, cols}, mx::float32);
        acc = acc + w0 * r0;
        acc = acc + w1 * r1;
        acc = acc + w2 * r2;
        acc = acc + w3 * r3;
        Array conv_bf16 = mx::astype((r3 + acc) * inv, mx::bfloat16);
        out_parts.push_back(out_f32 ? mx::astype(conv_bf16, mx::float32) : conv_bf16);
        hist_parts.push_back(mx::slice(seq, {len, 0}, {len + 3, cols}));
    }
    Array out = out_parts.empty()
        ? mx::zeros({0, cols}, out_f32 ? mx::float32 : mx::bfloat16)
        : (out_parts.size() == 1 ? out_parts[0] : mx::concatenate(out_parts, 0));
    Array hist = hist_parts.size() == 1 ? hist_parts[0] : mx::concatenate(hist_parts, 0);
    return {out, hist};
}

inline SconvBatch static_sconv_batch(const ProjectionSlice& x, std::span<const Array> states, const Array& ends,
                                     const StaticSconvWeights& weight) {
    if (mx::default_device() != mx::Device::gpu) {
        const int lanes = static_cast<int>(states.size());
        if (lanes < 1 || lanes > 4) {
            throw std::invalid_argument("Inkling 2 batch convolution needs one to four lanes");
        }
        return static_sconv_batch_cpu(x, states, ends, weight, false);
    }
    return sconv_batch(x, states, ends, weight.weight, std::nullopt, 1, 1, false);
}

// Static SConv with BF16 rounding and direct FP32 output (0-ULP identical to
// mx::astype(static_sconv_batch(...).output, mx::float32)).
inline SconvBatch static_sconv_batch_f32(const ProjectionSlice& x, std::span<const Array> states,
                                         const Array& ends, const StaticSconvWeights& weight) {
    const int lanes = static_cast<int>(states.size());
    if (lanes < 1 || lanes > 4) {
        throw std::invalid_argument("Inkling 2 batch convolution needs one to four lanes");
    }
    if (x.source.ndim() != 2 || x.width <= 0 || x.offset < 0 || x.offset + x.width > x.stride()) {
        throw std::invalid_argument("Inkling 2 static SConv input slice is invalid");
    }
    if (x.source.shape(0) == 0) {
        Array hist = states.size() == 1
            ? states[0]
            : mx::concatenate(std::vector<Array>(states.begin(), states.end()), 0);
        return {mx::zeros({0, x.width}, mx::float32), hist};
    }
    if (mx::default_device() != mx::Device::gpu) {
        return static_sconv_batch_cpu(x, states, ends, weight, true);
    }
    if (!sconv_f32_enabled() || !fused_mixing_enabled()) {
        SconvBatch bf16 = static_sconv_batch(x, states, ends, weight);
        return {mx::astype(bf16.output, mx::float32), bf16.history};
    }
    ++sconv_f32_calls;
    return sconv_batch(x, states, ends, weight.weight, std::nullopt, 1, 1, true);
}

struct SconvQkvRPrepResult {
    Array q;
    Array k;
    Array v;
    Array r;
    Array sink;
    Array kv_history;
    int lanes = 0;

    Array k_state(int lane) const {
        return mx::slice(kv_history, {lane * 3, 0}, {(lane + 1) * 3, kv_history.shape(1)});
    }
    Array v_state(int lane) const {
        const int base = (lanes + lane) * 3;
        return mx::slice(kv_history, {base, 0}, {base + 3, kv_history.shape(1)});
    }
};

// Single-pass fused K/V short convolution + Q/K/V/R/sink preparation.
// Eliminates the two separate K/V sconv_batch launches and intermediate [rows, kv_dim]
// buffers while matching sconv_batch(K) + sconv_batch(V) + qkv_r_prep at 0 ULP.
inline SconvQkvRPrepResult sconv_qkv_r_prep(
    const ProjectionSlice& q, const ProjectionSlice& k, const ProjectionSlice& v,
    const ProjectionSlice& r, const ProjectionSlice& sink,
    std::span<const Array> k_states, std::span<const Array> v_states,
    const Array& ends, const Array& k_weight, const Array& v_weight,
    const std::optional<ProjectionSlice>& k_dynamic, const std::optional<ProjectionSlice>& v_dynamic,
    const Array& q_scale, const Array& r_scale, const std::optional<Array>& tau,
    const Inkling2Config& cfg) {
    const int lanes = static_cast<int>(k_states.size());
    if (lanes < 1 || lanes > 4 || v_states.size() != k_states.size()) {
        throw std::invalid_argument("Inkling 2 fused sconv_qkv_r_prep needs one to four lanes");
    }
    const bool is_dynamic = k_dynamic.has_value() || v_dynamic.has_value();
    if (k_dynamic.has_value() != v_dynamic.has_value()) {
        throw std::invalid_argument("Inkling 2 fused sconv_qkv_r_prep requires matched dynamic weights");
    }
    const int rows = q.source.shape(0);
    const int nq = cfg.num_attention_heads;
    const int nkv = cfg.num_key_value_heads;
    const int hd = cfg.head_dim;
    const int dr = cfg.d_rel;
    const int kv_cols = nkv * hd;
    const bool kv_only = nq == 0;
    auto fallback = [&]() -> SconvQkvRPrepResult {
        auto k_conv = sconv_batch(k, k_states, ends, k_weight, k_dynamic,
                                  is_dynamic ? hd : 1, is_dynamic ? nkv : 1);
        auto v_conv = sconv_batch(v, v_states, ends, v_weight, v_dynamic,
                                  is_dynamic ? hd : 1, is_dynamic ? nkv : 1);
        Array kv_hist = mx::concatenate({k_conv.history, v_conv.history}, 0);
        if (kv_only) {
            auto [k_out, v_out] = kv_prep_metal(k_conv.output, v_conv.output, cfg);
            const Array none = mx::zeros({1}, mx::bfloat16);
            return {none, std::move(k_out), std::move(v_out), none, none, std::move(kv_hist), lanes};
        }
        auto prepared = qkv_r_prep(q, k_conv.output, v_conv.output, r, sink,
                                   q_scale, r_scale, tau, cfg);
        return {std::move(prepared[0]), std::move(prepared[1]), std::move(prepared[2]),
                std::move(prepared[3]), std::move(prepared[4]), std::move(kv_hist), lanes};
    };
    if (rows == 0) {
        std::vector<Array> parts;
        parts.reserve(static_cast<size_t>(lanes * 2));
        for (int i = 0; i < lanes; ++i) parts.push_back(k_states[i]);
        for (int i = 0; i < lanes; ++i) parts.push_back(v_states[i]);
        return {mx::zeros({0, nq, hd}, mx::bfloat16), mx::zeros({0, nkv, hd}, mx::bfloat16),
                mx::zeros({0, nkv, hd}, mx::bfloat16), mx::zeros({0, nq, dr}, mx::bfloat16),
                mx::zeros({0, nq}, mx::bfloat16), mx::concatenate(parts, 0), lanes};
    }
    if (!fused_mixing_enabled() || !fused_sconv_prep_enabled() ||
        mx::default_device() != mx::Device::gpu ||
        hd <= 0 || hd > 128 || dr <= 0 || dr > 128 || nq < 0 || nkv <= 0 ||
        (kv_only && !is_dynamic) ||
        k.width != kv_cols || v.width != kv_cols ||
        q.source.dtype() != mx::bfloat16 || k.source.dtype() != mx::bfloat16 ||
        v.source.dtype() != mx::bfloat16 || r.source.dtype() != mx::bfloat16 ||
        sink.source.dtype() != mx::bfloat16 || q_scale.dtype() != mx::bfloat16 ||
        r_scale.dtype() != mx::bfloat16 || k_weight.dtype() != mx::bfloat16 ||
        v_weight.dtype() != mx::bfloat16 || ends.dtype() != mx::int32 ||
        (is_dynamic && (k_dynamic->source.dtype() != mx::bfloat16 || v_dynamic->source.dtype() != mx::bfloat16 ||
                         k_dynamic->width != nkv * 4 || v_dynamic->width != nkv * 4)) ||
        (tau.has_value() && tau->dtype() != mx::float32)) {
        return fallback();
    }
    for (int i = 0; i < lanes; ++i) {
        if (k_states[i].dtype() != mx::bfloat16 || v_states[i].dtype() != mx::bfloat16) {
            return fallback();
        }
    }

    static const auto kernel_vec_static_1l = vf::metal_kernel(
        "vf_inkling2_static_sconv_qkv_r_prep_1l_v128",
        {"q", "k", "v", "r", "sink", "qs", "rs",
         "ks0", "vs0", "kw", "vw", "dims", "params"},
        {"qo", "ko", "vo", "ro", "sink_out", "kv_hist"}, R"metal(
        const uint nq = dims[0], nkv = dims[1], dr = dims[3];
        const uint rows = dims[14];
        const uint kv_cols = nkv * 128u;
        const uint h = threadgroup_position_in_grid.x;
        const uint y = threadgroup_position_in_grid.y;
        const uint lid = thread_index_in_simdgroup;
        if (y >= rows) return;

        threadgroup float sbuf[128];

        if (h < nq) {
            if (lid == 0u) {
                sink_out[size_t(y) * nq + h] = sink[size_t(y) * dims[12] + dims[13] + h];
            }
            const float4 sc = float4(*(const device packed_bfloat4*)(qs + h * 128u + lid * 4u));
            const size_t off = size_t(y) * dims[4] + dims[5] + h * 128u + lid * 4u;
            const float4 xv = float4(*(const device packed_bfloat4*)(q + off)) * sc;
            sbuf[lid * 4u + 0u] = xv.x;
            sbuf[lid * 4u + 1u] = xv.y;
            sbuf[lid * 4u + 2u] = xv.z;
            sbuf[lid * 4u + 3u] = xv.w;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float sq = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                const float e = sbuf[s * 32u + lid];
                sq += e * e;
            }
            const float total = simd_sum(sq);
            const float factor = min(1.0f, params[0] / (sqrt(total) + params[2]));
            const float4 ov = xv * factor;
            const size_t out_off = (size_t(y) * nq + h) * 128u + lid * 4u;
            *(device packed_bfloat4*)(qo + out_off) = packed_bfloat4(
                bfloat16_t(ov.x), bfloat16_t(ov.y), bfloat16_t(ov.z), bfloat16_t(ov.w));
        } else if (h < nq + 2u * nkv) {
            const bool is_v = (h >= nq + nkv);
            const uint kvh = is_v ? (h - nq - nkv) : (h - nq);
            const device bfloat16_t* src = is_v ? v : k;
            const uint src_stride = is_v ? dims[8] : dims[6];
            const uint src_off = is_v ? dims[9] : dims[7];
            const device bfloat16_t* st = is_v ? vs0 : ks0;
            const device bfloat16_t* weight = is_v ? vw : kw;
            device bfloat16_t* dst = is_v ? vo : ko;
            const uint col = kvh * 128u + lid * 4u;
            const int yi = int(y);

            const packed_bfloat4 b0 = (yi < 3)
                ? *(const device packed_bfloat4*)(st + size_t(yi) * kv_cols + col)
                : *(const device packed_bfloat4*)(src + size_t(yi - 3) * src_stride + src_off + col);
            const packed_bfloat4 b1 = (yi < 2)
                ? *(const device packed_bfloat4*)(st + size_t(yi + 1) * kv_cols + col)
                : *(const device packed_bfloat4*)(src + size_t(yi - 2) * src_stride + src_off + col);
            const packed_bfloat4 b2 = (yi < 1)
                ? *(const device packed_bfloat4*)(st + size_t(yi + 2) * kv_cols + col)
                : *(const device packed_bfloat4*)(src + size_t(yi - 1) * src_stride + src_off + col);
            const packed_bfloat4 b3 = *(const device packed_bfloat4*)(src + size_t(yi) * src_stride + src_off + col);

            float4 wt[4];
            #pragma unroll
            for (int ch = 0; ch < 4; ++ch) {
                const float4 wc = float4(*(const device packed_bfloat4*)(weight + size_t(col + uint(ch)) * 4u));
                wt[0][ch] = wc.x; wt[1][ch] = wc.y; wt[2][ch] = wc.z; wt[3][ch] = wc.w;
            }
            const float4 r0 = float4(b0), r1 = float4(b1), r2 = float4(b2), r3 = float4(b3);
            float4 acc = float4(0.0f);
            acc += wt[0] * r0;
            acc += wt[1] * r1;
            acc += wt[2] * r2;
            acc += wt[3] * r3;
            const float4 conv_f = (r3 + acc) * 0.44721359549995793928f;
            const float4 xv = float4(
                float(bfloat16_t(conv_f.x)), float(bfloat16_t(conv_f.y)),
                float(bfloat16_t(conv_f.z)), float(bfloat16_t(conv_f.w)));
            sbuf[lid * 4u + 0u] = xv.x;
            sbuf[lid * 4u + 1u] = xv.y;
            sbuf[lid * 4u + 2u] = xv.z;
            sbuf[lid * 4u + 3u] = xv.w;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float sq = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                const float e = sbuf[s * 32u + lid];
                sq += e * e;
            }
            const float total = simd_sum(sq);
            const float factor = is_v
                ? rsqrt(total / 128.0f + params[2])
                : min(1.0f, params[0] / (sqrt(total) + params[2]));
            const float4 ov = xv * factor;
            const size_t out_off = (size_t(y) * nkv + kvh) * 128u + lid * 4u;
            *(device packed_bfloat4*)(dst + out_off) = packed_bfloat4(
                bfloat16_t(ov.x), bfloat16_t(ov.y), bfloat16_t(ov.z), bfloat16_t(ov.w));
            if (y + 1u == rows) {
                const size_t hb = size_t(is_v ? 3u : 0u) * kv_cols + col;
                *(device packed_bfloat4*)(kv_hist + hb) = b1;
                *(device packed_bfloat4*)(kv_hist + hb + kv_cols) = b2;
                *(device packed_bfloat4*)(kv_hist + hb + 2u * kv_cols) = b3;
            }
        } else {
            const uint rh = h - nq - 2u * nkv;
            const size_t off = size_t(y) * dims[10] + dims[11] + rh * dr;
            const size_t out_off = (size_t(y) * nq + rh) * dr;
            float cached[4];
            float sq = 0.0f;
            uint n = 0u;
            for (uint i = lid; i < dr; i += 32u) {
                const float x = float(r[off + i]) * float(rs[rh * dr + i]);
                cached[n++] = x;
                sq += x * x;
            }
            const float total = simd_sum(sq);
            const float factor = min(1.0f, params[1] / (sqrt(total) + params[2]));
            n = 0u;
            for (uint i = lid; i < dr; i += 32u) {
                ro[out_off + i] = bfloat16_t(cached[n++] * factor);
            }
        }
        )metal", "", true);

    static const auto kernel_vec_static_ml = vf::metal_kernel(
        "vf_inkling2_static_sconv_qkv_r_prep_ml_v128",
        {"q", "k", "v", "r", "sink", "qs", "rs",
         "ks0", "ks1", "ks2", "ks3", "vs0", "vs1", "vs2", "vs3",
         "ends", "kw", "vw", "dims", "params"},
        {"qo", "ko", "vo", "ro", "sink_out", "kv_hist"}, R"metal(
        const uint nq = dims[0], nkv = dims[1], dr = dims[3];
        const uint rows = dims[14], lanes = dims[15];
        const uint kv_cols = nkv * 128u;
        const uint h = threadgroup_position_in_grid.x;
        const uint y = threadgroup_position_in_grid.y;
        const uint lid = thread_index_in_simdgroup;
        if (y >= rows) return;

        threadgroup float sbuf[128];

        if (h < nq) {
            if (lid == 0u) {
                sink_out[size_t(y) * nq + h] = sink[size_t(y) * dims[12] + dims[13] + h];
            }
            const float4 sc = float4(*(const device packed_bfloat4*)(qs + h * 128u + lid * 4u));
            const size_t off = size_t(y) * dims[4] + dims[5] + h * 128u + lid * 4u;
            const float4 xv = float4(*(const device packed_bfloat4*)(q + off)) * sc;
            sbuf[lid * 4u + 0u] = xv.x;
            sbuf[lid * 4u + 1u] = xv.y;
            sbuf[lid * 4u + 2u] = xv.z;
            sbuf[lid * 4u + 3u] = xv.w;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float sq = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                const float e = sbuf[s * 32u + lid];
                sq += e * e;
            }
            const float total = simd_sum(sq);
            const float factor = min(1.0f, params[0] / (sqrt(total) + params[2]));
            const float4 ov = xv * factor;
            const size_t out_off = (size_t(y) * nq + h) * 128u + lid * 4u;
            *(device packed_bfloat4*)(qo + out_off) = packed_bfloat4(
                bfloat16_t(ov.x), bfloat16_t(ov.y), bfloat16_t(ov.z), bfloat16_t(ov.w));
        } else if (h < nq + 2u * nkv) {
            const bool is_v = (h >= nq + nkv);
            const uint kvh = is_v ? (h - nq - nkv) : (h - nq);
            const device bfloat16_t* src = is_v ? v : k;
            const uint src_stride = is_v ? dims[8] : dims[6];
            const uint src_off = is_v ? dims[9] : dims[7];
            const device bfloat16_t* weight = is_v ? vw : kw;
            device bfloat16_t* dst = is_v ? vo : ko;
            const uint hist_base = is_v ? (lanes * 3u) : 0u;
            const uint col = kvh * 128u + lid * 4u;

            auto lane_state = [&](int ln) -> const device bfloat16_t* {
                if (is_v) return (ln == 0) ? vs0 : ((ln == 1) ? vs1 : ((ln == 2) ? vs2 : vs3));
                return (ln == 0) ? ks0 : ((ln == 1) ? ks1 : ((ln == 2) ? ks2 : ks3));
            };

            if (y == 0u) {
                for (int ln = 0; ln < int(lanes); ++ln) {
                    if (ends[ln] == ends[ln + 1]) {
                        const device bfloat16_t* st_e = lane_state(ln);
                        for (uint r_h = 0u; r_h < 3u; ++r_h) {
                            const size_t dst_row = size_t(hist_base + uint(ln) * 3u + r_h) * kv_cols + col;
                            *(device packed_bfloat4*)(kv_hist + dst_row) =
                                *(const device packed_bfloat4*)(st_e + size_t(r_h) * kv_cols + col);
                        }
                    }
                }
            }

            int lane = 0;
            while (lane + 1 < int(lanes) && int(y) >= ends[lane + 1]) ++lane;
            const int t_l = int(y) - ends[lane];
            const device bfloat16_t* st = lane_state(lane);
            const int yi = int(y);

            const packed_bfloat4 b0 = (t_l < 3)
                ? *(const device packed_bfloat4*)(st + size_t(t_l) * kv_cols + col)
                : *(const device packed_bfloat4*)(src + size_t(yi - 3) * src_stride + src_off + col);
            const packed_bfloat4 b1 = (t_l < 2)
                ? *(const device packed_bfloat4*)(st + size_t(t_l + 1) * kv_cols + col)
                : *(const device packed_bfloat4*)(src + size_t(yi - 2) * src_stride + src_off + col);
            const packed_bfloat4 b2 = (t_l < 1)
                ? *(const device packed_bfloat4*)(st + size_t(t_l + 2) * kv_cols + col)
                : *(const device packed_bfloat4*)(src + size_t(yi - 1) * src_stride + src_off + col);
            const packed_bfloat4 b3 = *(const device packed_bfloat4*)(src + size_t(yi) * src_stride + src_off + col);

            float4 wt[4];
            #pragma unroll
            for (int ch = 0; ch < 4; ++ch) {
                const float4 wc = float4(*(const device packed_bfloat4*)(weight + size_t(col + uint(ch)) * 4u));
                wt[0][ch] = wc.x; wt[1][ch] = wc.y; wt[2][ch] = wc.z; wt[3][ch] = wc.w;
            }
            const float4 r0 = float4(b0), r1 = float4(b1), r2 = float4(b2), r3 = float4(b3);
            float4 acc = float4(0.0f);
            acc += wt[0] * r0;
            acc += wt[1] * r1;
            acc += wt[2] * r2;
            acc += wt[3] * r3;
            const float4 conv_f = (r3 + acc) * 0.44721359549995793928f;
            const float4 xv = float4(
                float(bfloat16_t(conv_f.x)), float(bfloat16_t(conv_f.y)),
                float(bfloat16_t(conv_f.z)), float(bfloat16_t(conv_f.w)));
            sbuf[lid * 4u + 0u] = xv.x;
            sbuf[lid * 4u + 1u] = xv.y;
            sbuf[lid * 4u + 2u] = xv.z;
            sbuf[lid * 4u + 3u] = xv.w;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float sq = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                const float e = sbuf[s * 32u + lid];
                sq += e * e;
            }
            const float total = simd_sum(sq);
            const float factor = is_v
                ? rsqrt(total / 128.0f + params[2])
                : min(1.0f, params[0] / (sqrt(total) + params[2]));
            const float4 ov = xv * factor;
            const size_t out_off = (size_t(y) * nkv + kvh) * 128u + lid * 4u;
            *(device packed_bfloat4*)(dst + out_off) = packed_bfloat4(
                bfloat16_t(ov.x), bfloat16_t(ov.y), bfloat16_t(ov.z), bfloat16_t(ov.w));
            if (int(y) == ends[lane + 1] - 1) {
                const size_t hb = size_t(hist_base + uint(lane) * 3u) * kv_cols + col;
                *(device packed_bfloat4*)(kv_hist + hb) = b1;
                *(device packed_bfloat4*)(kv_hist + hb + kv_cols) = b2;
                *(device packed_bfloat4*)(kv_hist + hb + 2u * kv_cols) = b3;
            }
        } else {
            const uint rh = h - nq - 2u * nkv;
            const size_t off = size_t(y) * dims[10] + dims[11] + rh * dr;
            const size_t out_off = (size_t(y) * nq + rh) * dr;
            float cached[4];
            float sq = 0.0f;
            uint n = 0u;
            for (uint i = lid; i < dr; i += 32u) {
                const float x = float(r[off + i]) * float(rs[rh * dr + i]);
                cached[n++] = x;
                sq += x * x;
            }
            const float total = simd_sum(sq);
            const float factor = min(1.0f, params[1] / (sqrt(total) + params[2]));
            n = 0u;
            for (uint i = lid; i < dr; i += 32u) {
                ro[out_off + i] = bfloat16_t(cached[n++] * factor);
            }
        }
        )metal", "", true);

    static const auto kernel_vec_hd128 = vf::metal_kernel(
        "vf_inkling2_sconv_qkv_r_prep_vec128",
        {"q", "k", "v", "r", "sink", "qs", "rs",
         "ks0", "ks1", "ks2", "ks3", "vs0", "vs1", "vs2", "vs3",
         "ends", "kw", "vw", "kdyn", "vdyn", "tau", "dims", "params"},
        {"qo", "ko", "vo", "ro", "sink_out", "kv_hist"}, R"metal(
        const uint nq = dims[0], nkv = dims[1], dr = dims[3];
        const uint rows = dims[14], lanes = dims[15];
        const uint kv_cols = nkv * 128u;
        const uint h = threadgroup_position_in_grid.x;
        const uint ty = threadgroup_position_in_grid.y;
        const uint lid = thread_index_in_simdgroup;
        const uint y0 = ty * uint(TILE_Y);
        if (y0 >= rows) return;
        const uint y1 = min(y0 + uint(TILE_Y), rows);

        threadgroup float sbuf[128];

        if (h < nq) {
            const float4 sc = float4(*(const device packed_bfloat4*)(qs + h * 128u + lid * 4u));
            for (uint y = y0; y < y1; ++y) {
                if (lid == 0u) {
                    sink_out[size_t(y) * nq + h] = sink[size_t(y) * dims[12] + dims[13] + h];
                }
                const size_t off = size_t(y) * dims[4] + dims[5] + h * 128u + lid * 4u;
                const float4 xv = float4(*(const device packed_bfloat4*)(q + off)) * sc;
                sbuf[lid * 4u + 0u] = xv.x;
                sbuf[lid * 4u + 1u] = xv.y;
                sbuf[lid * 4u + 2u] = xv.z;
                sbuf[lid * 4u + 3u] = xv.w;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                float sq = 0.0f;
                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    const float e = sbuf[s * 32u + lid];
                    sq += e * e;
                }
                const float total = simd_sum(sq);
                const float factor = min(1.0f, params[0] / (sqrt(total) + params[2]));
                float4 ov = xv * factor;
                if constexpr (TAU) ov = ov * tau[y];
                const size_t out_off = (size_t(y) * nq + h) * 128u + lid * 4u;
                *(device packed_bfloat4*)(qo + out_off) = packed_bfloat4(
                    bfloat16_t(ov.x), bfloat16_t(ov.y), bfloat16_t(ov.z), bfloat16_t(ov.w));
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else if (h < nq + 2u * nkv) {
            const bool is_v = (h >= nq + nkv);
            const uint kvh = is_v ? (h - nq - nkv) : (h - nq);
            const device bfloat16_t* src = is_v ? v : k;
            const uint src_stride = is_v ? dims[8] : dims[6];
            const uint src_off = is_v ? dims[9] : dims[7];
            const device bfloat16_t* weight = is_v ? vw : kw;
            const device bfloat16_t* dyn = (is_v ? vdyn : kdyn) + (is_v ? dims[19] : dims[17]) + kvh * 4u;
            const uint dyn_stride = is_v ? dims[18] : dims[16];
            device bfloat16_t* dst = is_v ? vo : ko;
            const uint hist_base = is_v ? (lanes * 3u) : 0u;
            const uint col = kvh * 128u + lid * 4u;

            auto lane_state = [&](int ln) -> const device bfloat16_t* {
                if (is_v) return (ln == 0) ? vs0 : ((ln == 1) ? vs1 : ((ln == 2) ? vs2 : vs3));
                return (ln == 0) ? ks0 : ((ln == 1) ? ks1 : ((ln == 2) ? ks2 : ks3));
            };

            if (y0 == 0u) {
                for (int ln = 0; ln < int(lanes); ++ln) {
                    if (ends[ln] == ends[ln + 1]) {
                        const device bfloat16_t* st_e = lane_state(ln);
                        for (uint r_h = 0u; r_h < 3u; ++r_h) {
                            const size_t dst_row = size_t(hist_base + uint(ln) * 3u + r_h) * kv_cols + col;
                            *(device packed_bfloat4*)(kv_hist + dst_row) =
                                *(const device packed_bfloat4*)(st_e + size_t(r_h) * kv_cols + col);
                        }
                    }
                }
            }

            float4 wt[4];
            if constexpr (DYNAMIC) {
                #pragma unroll
                for (int tap = 0; tap < 4; ++tap) {
                    wt[tap] = float4(*(const device packed_bfloat4*)(weight + size_t(tap) * kv_cols + col));
                }
            } else {
                #pragma unroll
                for (int ch = 0; ch < 4; ++ch) {
                    const float4 wc = float4(*(const device packed_bfloat4*)(weight + size_t(col + uint(ch)) * 4u));
                    wt[0][ch] = wc.x;
                    wt[1][ch] = wc.y;
                    wt[2][ch] = wc.z;
                    wt[3][ch] = wc.w;
                }
            }

            int lane = 0;
            while (lane + 1 < int(lanes) && int(y0) >= ends[lane + 1]) ++lane;
            const device bfloat16_t* st = lane_state(lane);

            auto load_b4 = [&](int y_pos, int ln, const device bfloat16_t* st_ptr) -> packed_bfloat4 {
                const int t_l = y_pos - ends[ln];
                if (t_l < 0) return *(const device packed_bfloat4*)(st_ptr + size_t(3 + t_l) * kv_cols + col);
                return *(const device packed_bfloat4*)(src + size_t(y_pos) * src_stride + src_off + col);
            };

            packed_bfloat4 b0 = load_b4(int(y0) - 3, lane, st);
            packed_bfloat4 b1 = load_b4(int(y0) - 2, lane, st);
            packed_bfloat4 b2 = load_b4(int(y0) - 1, lane, st);
            const float inv = DYNAMIC ? (1.0f / 3.0f) : 0.44721359549995793928f;

            for (uint y = y0; y < y1; ++y) {
                if (int(y) >= ends[lane + 1]) {
                    while (lane + 1 < int(lanes) && int(y) >= ends[lane + 1]) ++lane;
                    st = lane_state(lane);
                    b0 = load_b4(int(y) - 3, lane, st);
                    b1 = load_b4(int(y) - 2, lane, st);
                    b2 = load_b4(int(y) - 1, lane, st);
                }
                const packed_bfloat4 b3 = *(const device packed_bfloat4*)(src + size_t(y) * src_stride + src_off + col);
                const float4 r0 = float4(b0), r1 = float4(b1), r2 = float4(b2), r3 = float4(b3);
                float4 acc = float4(0.0f);
                if constexpr (DYNAMIC) {
                    const float4 dv = float4(*(const device packed_bfloat4*)(dyn + size_t(y) * dyn_stride));
                    acc += (wt[0] + dv.x) * r3;
                    acc += (wt[1] + dv.y) * r2;
                    acc += (wt[2] + dv.z) * r1;
                    acc += (wt[3] + dv.w) * r0;
                } else {
                    acc += wt[0] * r0;
                    acc += wt[1] * r1;
                    acc += wt[2] * r2;
                    acc += wt[3] * r3;
                }
                const float4 conv_f = (r3 + acc) * inv;
                const float4 xv = float4(
                    float(bfloat16_t(conv_f.x)), float(bfloat16_t(conv_f.y)),
                    float(bfloat16_t(conv_f.z)), float(bfloat16_t(conv_f.w)));
                sbuf[lid * 4u + 0u] = xv.x;
                sbuf[lid * 4u + 1u] = xv.y;
                sbuf[lid * 4u + 2u] = xv.z;
                sbuf[lid * 4u + 3u] = xv.w;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                float sq = 0.0f;
                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    const float e = sbuf[s * 32u + lid];
                    sq += e * e;
                }
                const float total = simd_sum(sq);
                const float factor = is_v
                    ? rsqrt(total / 128.0f + params[2])
                    : min(1.0f, params[0] / (sqrt(total) + params[2]));
                const float4 ov = xv * factor;
                const size_t out_off = (size_t(y) * nkv + kvh) * 128u + lid * 4u;
                *(device packed_bfloat4*)(dst + out_off) = packed_bfloat4(
                    bfloat16_t(ov.x), bfloat16_t(ov.y), bfloat16_t(ov.z), bfloat16_t(ov.w));
                if (int(y) == ends[lane + 1] - 1) {
                    const size_t hb = size_t(hist_base + uint(lane) * 3u) * kv_cols + col;
                    *(device packed_bfloat4*)(kv_hist + hb) = b1;
                    *(device packed_bfloat4*)(kv_hist + hb + kv_cols) = b2;
                    *(device packed_bfloat4*)(kv_hist + hb + 2u * kv_cols) = b3;
                }
                b0 = b1;
                b1 = b2;
                b2 = b3;
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            const uint rh = h - nq - 2u * nkv;
            float sc[4];
            uint n = 0u;
            for (uint i = lid; i < dr; i += 32u) sc[n++] = float(rs[rh * dr + i]);
            for (uint y = y0; y < y1; ++y) {
                const size_t off = size_t(y) * dims[10] + dims[11] + rh * dr;
                const size_t out_off = (size_t(y) * nq + rh) * dr;
                float cached[4];
                float sq = 0.0f;
                n = 0u;
                for (uint i = lid; i < dr; i += 32u) {
                    const float x = float(r[off + i]) * sc[n];
                    cached[n++] = x;
                    sq += x * x;
                }
                const float total = simd_sum(sq);
                const float factor = min(1.0f, params[1] / (sqrt(total) + params[2]));
                n = 0u;
                if constexpr (TAU) {
                    const float tau_v = tau[y];
                    for (uint i = lid; i < dr; i += 32u) {
                        ro[out_off + i] = bfloat16_t((cached[n++] * factor) * tau_v);
                    }
                } else {
                    for (uint i = lid; i < dr; i += 32u) {
                        ro[out_off + i] = bfloat16_t(cached[n++] * factor);
                    }
                }
            }
        }
        )metal", "", true);

    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_sconv_qkv_r_prep",
        {"q", "k", "v", "r", "sink", "qs", "rs",
         "ks0", "ks1", "ks2", "ks3", "vs0", "vs1", "vs2", "vs3",
         "ends", "kw", "vw", "kdyn", "vdyn", "tau", "dims", "params"},
        {"qo", "ko", "vo", "ro", "sink_out", "kv_hist"}, R"metal(
        const uint nq = dims[0], nkv = dims[1], hd = dims[2], dr = dims[3];
        const uint rows = dims[14], lanes = dims[15];
        const uint kv_cols = nkv * hd;
        const uint h = threadgroup_position_in_grid.x;
        const uint ty = threadgroup_position_in_grid.y;
        const uint lid = thread_index_in_simdgroup;
        const uint y0 = ty * uint(TILE_Y);
        if (y0 >= rows) return;
        const uint y1 = min(y0 + uint(TILE_Y), rows);

        if (h < nq) {
            float sc[4];
            uint n = 0u;
            for (uint i = lid; i < hd; i += 32u) sc[n++] = float(qs[h * hd + i]);
            for (uint y = y0; y < y1; ++y) {
                if (lid == 0u) {
                    sink_out[size_t(y) * nq + h] = sink[size_t(y) * dims[12] + dims[13] + h];
                }
                const size_t off = size_t(y) * dims[4] + dims[5] + h * hd;
                const size_t out_off = (size_t(y) * nq + h) * hd;
                float cached[4];
                float sq = 0.0f;
                n = 0u;
                for (uint i = lid; i < hd; i += 32u) {
                    const float x = float(q[off + i]) * sc[n];
                    cached[n++] = x;
                    sq += x * x;
                }
                const float total = simd_sum(sq);
                const float factor = min(1.0f, params[0] / (sqrt(total) + params[2]));
                n = 0u;
                if constexpr (TAU) {
                    const float tau_v = tau[y];
                    for (uint i = lid; i < hd; i += 32u) {
                        qo[out_off + i] = bfloat16_t((cached[n++] * factor) * tau_v);
                    }
                } else {
                    for (uint i = lid; i < hd; i += 32u) {
                        qo[out_off + i] = bfloat16_t(cached[n++] * factor);
                    }
                }
            }
        } else if (h < nq + 2u * nkv) {
            const bool is_v = (h >= nq + nkv);
            const uint kvh = is_v ? (h - nq - nkv) : (h - nq);
            const device bfloat16_t* src = is_v ? v : k;
            const uint src_stride = is_v ? dims[8] : dims[6];
            const uint src_off = is_v ? dims[9] : dims[7];
            const device bfloat16_t* weight = is_v ? vw : kw;
            const device bfloat16_t* dyn = (is_v ? vdyn : kdyn) + (is_v ? dims[19] : dims[17]) + kvh * 4u;
            const uint dyn_stride = is_v ? dims[18] : dims[16];
            device bfloat16_t* dst = is_v ? vo : ko;
            const uint hist_base = is_v ? (lanes * 3u) : 0u;

            auto lane_state = [&](int ln) -> const device bfloat16_t* {
                if (is_v) {
                    return (ln == 0) ? vs0 : ((ln == 1) ? vs1 : ((ln == 2) ? vs2 : vs3));
                }
                return (ln == 0) ? ks0 : ((ln == 1) ? ks1 : ((ln == 2) ? ks2 : ks3));
            };

            if (y0 == 0u) {
                for (int ln = 0; ln < int(lanes); ++ln) {
                    if (ends[ln] == ends[ln + 1]) {
                        const device bfloat16_t* st = lane_state(ln);
                        for (uint r_h = 0u; r_h < 3u; ++r_h) {
                            const size_t dst_row = size_t(hist_base + uint(ln) * 3u + r_h) * kv_cols;
                            for (uint i = lid; i < hd; i += 32u) {
                                const uint col = kvh * hd + i;
                                kv_hist[dst_row + col] = st[size_t(r_h) * kv_cols + col];
                            }
                        }
                    }
                }
            }

            float4 wt[4];
            uint n = 0u;
            for (uint i = lid; i < hd; i += 32u) {
                const uint col = kvh * hd + i;
                if constexpr (DYNAMIC) {
                    wt[n++] = float4(
                        float(weight[size_t(0) * kv_cols + col]),
                        float(weight[size_t(1) * kv_cols + col]),
                        float(weight[size_t(2) * kv_cols + col]),
                        float(weight[size_t(3) * kv_cols + col]));
                } else {
                    wt[n++] = float4(*(const device packed_bfloat4*)(weight + size_t(col) * 4u));
                }
            }

            int lane = 0;
            while (lane + 1 < int(lanes) && int(y0) >= ends[lane + 1]) ++lane;
            const device bfloat16_t* st = lane_state(lane);

            auto load_row_b16 = [&](int y_pos, int ln, const device bfloat16_t* st_ptr, thread bfloat16_t out_b[4]) {
                const int t_l = y_pos - ends[ln];
                uint k_n = 0u;
                if (t_l < 0) {
                    const size_t base = size_t(3 + t_l) * kv_cols + kvh * hd;
                    for (uint i = lid; i < hd; i += 32u) out_b[k_n++] = st_ptr[base + i];
                } else {
                    const size_t base = size_t(y_pos) * src_stride + src_off + kvh * hd;
                    for (uint i = lid; i < hd; i += 32u) out_b[k_n++] = src[base + i];
                }
            };

            bfloat16_t b0[4], b1[4], b2[4];
            load_row_b16(int(y0) - 3, lane, st, b0);
            load_row_b16(int(y0) - 2, lane, st, b1);
            load_row_b16(int(y0) - 1, lane, st, b2);

            const float inv = DYNAMIC ? (1.0f / 3.0f) : 0.44721359549995793928f;
            for (uint y = y0; y < y1; ++y) {
                if (int(y) >= ends[lane + 1]) {
                    while (lane + 1 < int(lanes) && int(y) >= ends[lane + 1]) ++lane;
                    st = lane_state(lane);
                    load_row_b16(int(y) - 3, lane, st, b0);
                    load_row_b16(int(y) - 2, lane, st, b1);
                    load_row_b16(int(y) - 1, lane, st, b2);
                }
                const size_t src_base = size_t(y) * src_stride + src_off + kvh * hd;
                float4 dv = float4(0.0f);
                if constexpr (DYNAMIC) {
                    dv = float4(*(const device packed_bfloat4*)(dyn + size_t(y) * dyn_stride));
                }
                const bool write_hist = (int(y) == ends[lane + 1] - 1);
                const size_t h0_row = size_t(hist_base + uint(lane) * 3u + 0u) * kv_cols + kvh * hd;
                const size_t h1_row = size_t(hist_base + uint(lane) * 3u + 1u) * kv_cols + kvh * hd;
                const size_t h2_row = size_t(hist_base + uint(lane) * 3u + 2u) * kv_cols + kvh * hd;

                float cached[4];
                float sq = 0.0f;
                n = 0u;
                for (uint i = lid; i < hd; i += 32u) {
                    const bfloat16_t c3 = src[src_base + i];
                    const float r0 = float(b0[n]);
                    const float r1 = float(b1[n]);
                    const float r2 = float(b2[n]);
                    const float r3 = float(c3);
                    float acc = 0.0f;
                    if constexpr (DYNAMIC) {
                        acc += (wt[n].x + dv.x) * r3;
                        acc += (wt[n].y + dv.y) * r2;
                        acc += (wt[n].z + dv.z) * r1;
                        acc += (wt[n].w + dv.w) * r0;
                    } else {
                        acc += wt[n].x * r0;
                        acc += wt[n].y * r1;
                        acc += wt[n].z * r2;
                        acc += wt[n].w * r3;
                    }
                    const float x = float(bfloat16_t((r3 + acc) * inv));
                    cached[n] = x;
                    sq += x * x;
                    if (write_hist) {
                        kv_hist[h0_row + i] = b1[n];
                        kv_hist[h1_row + i] = b2[n];
                        kv_hist[h2_row + i] = c3;
                    }
                    b0[n] = b1[n];
                    b1[n] = b2[n];
                    b2[n] = c3;
                    ++n;
                }
                const float total = simd_sum(sq);
                const float factor = is_v
                    ? rsqrt(total / float(hd) + params[2])
                    : min(1.0f, params[0] / (sqrt(total) + params[2]));
                const size_t out_off = (size_t(y) * nkv + kvh) * hd;
                n = 0u;
                for (uint i = lid; i < hd; i += 32u) {
                    dst[out_off + i] = bfloat16_t(cached[n++] * factor);
                }
            }
        } else {
            const uint rh = h - nq - 2u * nkv;
            float sc[4];
            uint n = 0u;
            for (uint i = lid; i < dr; i += 32u) sc[n++] = float(rs[rh * dr + i]);
            for (uint y = y0; y < y1; ++y) {
                const size_t off = size_t(y) * dims[10] + dims[11] + rh * dr;
                const size_t out_off = (size_t(y) * nq + rh) * dr;
                float cached[4];
                float sq = 0.0f;
                n = 0u;
                for (uint i = lid; i < dr; i += 32u) {
                    const float x = float(r[off + i]) * sc[n];
                    cached[n++] = x;
                    sq += x * x;
                }
                const float total = simd_sum(sq);
                const float factor = min(1.0f, params[1] / (sqrt(total) + params[2]));
                n = 0u;
                if constexpr (TAU) {
                    const float tau_v = tau[y];
                    for (uint i = lid; i < dr; i += 32u) {
                        ro[out_off + i] = bfloat16_t((cached[n++] * factor) * tau_v);
                    }
                } else {
                    for (uint i = lid; i < dr; i += 32u) {
                        ro[out_off + i] = bfloat16_t(cached[n++] * factor);
                    }
                }
            }
        }
        )metal", "", true);

    const int tile_y = (rows >= 64) ? 8 : 1;
    const int num_row_tiles = (rows + tile_y - 1) / tile_y;
    const int32_t dims_data[] = {
        nq, nkv, hd, dr,
        q.stride(), q.offset, k.stride(), k.offset,
        v.stride(), v.offset, r.stride(), r.offset,
        sink.stride(), sink.offset, rows, lanes,
        k_dynamic ? k_dynamic->stride() : 0, k_dynamic ? k_dynamic->offset : 0,
        v_dynamic ? v_dynamic->stride() : 0, v_dynamic ? v_dynamic->offset : 0};
    // Eight entries keep the parameters in device space, like a tau of eight or more rows.
    const float p[8] = {cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold, cfg.rms_norm_eps};
    Array dims(dims_data, {20}, mx::int32);
    Array params(p, {8}, mx::float32);

    (kv_only ? sconv_kv_prep_calls : sconv_qkv_r_prep_calls).fetch_add(1, std::memory_order_relaxed);
    if (hd == 128 && !is_dynamic && !tau.has_value() && rows < 64) {
        if (lanes == 1) {
            auto out = kernel_vec_static_1l(
                {q.source, k.source, v.source, r.source, sink.source, q_scale, r_scale,
                 k_states[0], v_states[0], k_weight, v_weight, dims, params},
                {{rows, nq, hd}, {rows, nkv, hd}, {rows, nkv, hd}, {rows, nq, dr},
                 {rows, nq}, {6, kv_cols}},
                {mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16},
                {(2 * nq + 2 * nkv) * 32, rows, 1}, {32, 1, 1},
                {}, std::nullopt, false, {});
            return {std::move(out[0]), std::move(out[1]), std::move(out[2]),
                    std::move(out[3]), std::move(out[4]), std::move(out[5]), 1};
        }
        std::vector<Array> sargs;
        sargs.reserve(20);
        sargs.insert(sargs.end(), {q.source, k.source, v.source, r.source, sink.source, q_scale, r_scale});
        for (int i = 0; i < 4; ++i) sargs.push_back(k_states[i < lanes ? i : 0]);
        for (int i = 0; i < 4; ++i) sargs.push_back(v_states[i < lanes ? i : 0]);
        sargs.insert(sargs.end(), {ends, k_weight, v_weight, dims, params});
        auto out = kernel_vec_static_ml(
            sargs,
            {{rows, nq, hd}, {rows, nkv, hd}, {rows, nkv, hd}, {rows, nq, dr},
             {rows, nq}, {2 * lanes * 3, kv_cols}},
            {mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16},
            {(2 * nq + 2 * nkv) * 32, rows, 1}, {32, 1, 1},
            {}, std::nullopt, false, {});
        return {std::move(out[0]), std::move(out[1]), std::move(out[2]),
                std::move(out[3]), std::move(out[4]), std::move(out[5]), lanes};
    }

    std::vector<Array> args;
    args.reserve(23);
    args.insert(args.end(), {q.source, k.source, v.source, r.source, sink.source, q_scale, r_scale});
    for (int i = 0; i < 4; ++i) args.push_back(k_states[i < lanes ? i : 0]);
    for (int i = 0; i < 4; ++i) args.push_back(v_states[i < lanes ? i : 0]);
    args.insert(args.end(), {ends, k_weight, v_weight,
                             k_dynamic ? k_dynamic->source : k_weight,
                             v_dynamic ? v_dynamic->source : v_weight,
                             tau ? *tau : params, dims, params});

    auto& selected = (hd == 128) ? kernel_vec_hd128 : kernel;
    const mx::Shape unused{1};
    auto out = selected(
        args,
        {kv_only ? unused : mx::Shape{rows, nq, hd}, {rows, nkv, hd}, {rows, nkv, hd},
         kv_only ? unused : mx::Shape{rows, nq, dr}, kv_only ? unused : mx::Shape{rows, nq},
         {2 * lanes * 3, kv_cols}},
        {mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16},
        {(2 * nq + 2 * nkv) * 32, num_row_tiles, 1}, {32, 1, 1},
        {{"DYNAMIC", is_dynamic}, {"TAU", tau.has_value()}, {"TILE_Y", tile_y}},
        std::nullopt, false, {});
    return {std::move(out[0]), std::move(out[1]), std::move(out[2]),
            std::move(out[3]), std::move(out[4]), std::move(out[5]), lanes};
}

inline SconvBatch static_sconv_batch_add_residual_vec_metal(
    const ProjectionSlice& x, std::span<const Array> states, const Array& ends,
    const StaticSconvWeights& weight, const Array& res_c) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_static_sconv_add_res_vec",
        {"x", "s0", "s1", "s2", "s3", "ends", "weight", "residual", "dims"},
        {"out", "history"}, R"metal(
        const int rows = dims[0], cols = dims[1], lanes = dims[2];
        const int stride = dims[3], offset = dims[4];
        const int c4 = int(thread_position_in_grid.x);
        const int c = c4 * 4;
        const int ty = int(thread_position_in_grid.y);
        if (c >= cols) return;
        const device bfloat16_t* states[4] = {s0, s1, s2, s3};
        const int num_row_tiles = (rows + TILE_Y - 1) / TILE_Y;

        if (ty >= num_row_tiles) {
            const int h_idx = ty - num_row_tiles;
            if (h_idx >= lanes * 3) return;
            const int lane = h_idx / 3;
            const int index = ends[lane + 1] - 3 + h_idx % 3;
            const int t = index - ends[lane];
            const packed_bfloat4 val = (t < 0)
                ? *(const device packed_bfloat4*)(states[lane] + size_t(t + 3) * cols + c)
                : *(const device packed_bfloat4*)(x + size_t(index) * stride + offset + c);
            *(device packed_bfloat4*)(history + size_t(h_idx) * cols + c) = val;
            return;
        }

        const int y0 = ty * TILE_Y;
        const int y1 = min(y0 + TILE_Y, rows);

        float4 wt[4];
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            const float4 wc = float4(*(const device packed_bfloat4*)(weight + size_t(c + ch) * 4));
            wt[0][ch] = wc.x;
            wt[1][ch] = wc.y;
            wt[2][ch] = wc.z;
            wt[3][ch] = wc.w;
        }

        const float inv = 0.44721359549995793928f;
        int lane = 0;
        while (lane + 1 < lanes && y0 >= ends[lane + 1]) ++lane;

        auto load_x = [&](int y_pos, int ln) -> float4 {
            const int t = y_pos - ends[ln];
            if (t < 0) {
                return float4(*(const device packed_bfloat4*)(states[ln] + size_t(3 + t) * cols + c));
            }
            return float4(*(const device packed_bfloat4*)(x + size_t(y_pos) * stride + offset + c));
        };

        float4 r0 = load_x(y0 - 3, lane);
        float4 r1 = load_x(y0 - 2, lane);
        float4 r2 = load_x(y0 - 1, lane);

        for (int y = y0; y < y1; ++y) {
            if (y >= ends[lane + 1]) {
                while (lane + 1 < lanes && y >= ends[lane + 1]) {
                    ++lane;
                }
                r0 = load_x(y - 3, lane);
                r1 = load_x(y - 2, lane);
                r2 = load_x(y - 1, lane);
            }
            float4 r3 = float4(*(const device packed_bfloat4*)(x + size_t(y) * stride + offset + c));
            float4 acc = float4(0.0f);
            acc += wt[0] * r0;
            acc += wt[1] * r1;
            acc += wt[2] * r2;
            acc += wt[3] * r3;
            const float4 conv_f = (r3 + acc) * inv;
            const float4 conv_q = float4(
                float(bfloat16_t(conv_f.x)), float(bfloat16_t(conv_f.y)),
                float(bfloat16_t(conv_f.z)), float(bfloat16_t(conv_f.w)));
            const size_t idx = size_t(y) * cols + c;
            const float4 res_v = float4(*(const device packed_float4*)(residual + idx));
            *(device packed_float4*)(out + idx) = packed_float4(res_v + conv_q);
            r0 = r1;
            r1 = r2;
            r2 = r3;
        }
        )metal", "", true);
    const int rows = x.source.shape(0), cols = x.width, lanes = static_cast<int>(states.size());
    constexpr int tile_y = 8;
    const int num_row_tiles = (rows + tile_y - 1) / tile_y;
    const int grid_x = cols / 4;
    const int tg_x = std::min(grid_x, 128);
    std::vector<Array> args{x.source};
    for (int i = 0; i < 4; ++i) args.push_back(states[i < lanes ? i : 0]);
    args.insert(args.end(), {ends, weight.weight, res_c});
    const int32_t dims_data[] = {rows, cols, lanes, x.stride(), x.offset};
    args.emplace_back(dims_data, mx::Shape{5}, mx::int32);
    ++sconv_vec_calls;
    auto out = kernel(args, {{rows, cols}, {lanes * 3, cols}}, {mx::float32, mx::bfloat16},
                      {grid_x, num_row_tiles + lanes * 3, 1}, {tg_x, 1, 1},
                      {{"TILE_Y", tile_y}}, std::nullopt, false, {});
    return {out[0], out[1]};
}

// Fused static SConv + BF16 rounding + FP32 residual addition (0-ULP identical to
// residual + mx::astype(static_sconv_batch(...).output, mx::float32)).
inline SconvBatch static_sconv_batch_add_residual(
    const ProjectionSlice& x, std::span<const Array> states, const Array& ends,
    const StaticSconvWeights& weight, const Array& residual) {
    const int rows = x.source.shape(0), cols = x.width, lanes = static_cast<int>(states.size());
    if (lanes < 1 || lanes > 4) throw std::invalid_argument("Inkling 2 batch convolution needs one to four lanes");
    const Array res_f = residual.dtype() == mx::float32 ? residual : mx::astype(residual, mx::float32);
    const Array res_c = res_f.flags().row_contiguous ? res_f : mx::contiguous(res_f);
    if (fused_mixing_enabled() && mx::default_device() == mx::Device::gpu &&
        rows >= 64 && cols > 0 && (cols % 4) == 0) {
        return static_sconv_batch_add_residual_vec_metal(x, states, ends, weight, res_c);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_static_sconv_add_res",
        {"x", "s0", "s1", "s2", "s3", "ends", "weight", "residual", "dims"},
        {"out", "history"}, R"metal(
        const int rows = dims[0], cols = dims[1], lanes = dims[2];
        const int stride = dims[3], offset = dims[4];
        const int c = int(thread_position_in_grid.x);
        const int y = int(thread_position_in_grid.y);
        if (c >= cols || y >= rows + lanes * 3) return;
        const device bfloat16_t* states[4] = {s0, s1, s2, s3};
        if (y >= rows) {
            const int lane = (y - rows) / 3;
            const int index = ends[lane + 1] - 3 + (y - rows) % 3;
            const int t = index - ends[lane];
            history[size_t(y - rows) * cols + c] = t < 0
                ? states[lane][size_t(t + 3) * cols + c] : x[size_t(index) * stride + offset + c];
            return;
        }
        int lane = 0;
        while (y >= ends[lane + 1]) ++lane;
        const int t = y - ends[lane];
        float acc = 0.0f;
        #pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
            const int lag = 3 - tap;
            const float a = float(lag > t ? states[lane][size_t(3 + t - lag) * cols + c]
                                          : x[size_t(y - lag) * stride + offset + c]);
            const float w = float(weight[size_t(c) * 4 + tap]);
            acc += w * a;
        }
        const float inv = 0.44721359549995793928f;
        const size_t idx = size_t(y) * cols + c;
        const bfloat16_t conv = bfloat16_t((float(x[size_t(y) * stride + offset + c]) + acc) * inv);
        out[idx] = residual[idx] + float(conv);
        )metal", "", true);
    std::vector<Array> args{x.source};
    for (int i = 0; i < 4; ++i) args.push_back(states[i < lanes ? i : 0]);
    args.insert(args.end(), {ends, weight.weight, res_c});
    const int32_t dims_data[] = {rows, cols, lanes, x.stride(), x.offset};
    args.emplace_back(dims_data, mx::Shape{5}, mx::int32);
    auto out = kernel(args, {{rows, cols}, {lanes * 3, cols}}, {mx::float32, mx::bfloat16},
                      {cols, rows + lanes * 3, 1}, {std::min(cols, 128), 1, 1},
                      {}, std::nullopt, false, {});
    return {out[0], out[1]};
}

inline thread_local uint64_t mc_scale_concat_bf16_calls = 0;
inline thread_local uint64_t mc_rms_scale_concat_bf16_calls = 0;

inline bool mc_rms_scale_concat_supported_width(int d) {
    return d == 128 || (d > 1024 && d <= 4096 && (d % 4) == 0);
}

// Fused scale + concat + BF16 cast for MessageController input preparation.
// Uses stock inverse RMS scalars and matches
// `mx::astype(mx::concatenate({x_f * x_inv, m_f * m_inv}, -1), mx::bfloat16)`
// at 0 ULP on finite values, -0.0f, and qNaN inputs.
inline Array mc_scale_concat_bf16_metal(
    const Array& x_f, const Array& x_inv, const Array& m_f, const Array& m_inv) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_mc_scale_concat_bf16", {"x", "x_inv", "m", "m_inv", "dims"}, {"out"}, R"metal(
        #pragma clang fp contract(off)
        const uint col = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        const uint d = dims[0];
        const uint rows = dims[1];
        if (row >= rows) return;
        if constexpr (VECTOR) {
            const uint d4 = d >> 2u;
            if (col >= d4 * 2u) return;
            const bool is_m = col >= d4;
            const uint src_col4 = is_m ? (col - d4) : col;
            const size_t src_off = size_t(row) * size_t(d) + size_t(src_col4) * 4u;
            const device float* src_ptr = (is_m ? m : x) + src_off;
            const float inv = (is_m ? m_inv : x_inv)[size_t(row)];
            const float4 v = float4(*(const device packed_float4*)src_ptr) * inv;
            const size_t dst_idx4 = size_t(row) * (size_t(d4) * 2u) + size_t(col);
            ((device bfloat4*)out)[dst_idx4] =
                bfloat4(bfloat16_t(v.x), bfloat16_t(v.y), bfloat16_t(v.z), bfloat16_t(v.w));
        } else {
            if (col >= d * 2u) return;
            const bool is_m = col >= d;
            const uint src_col = is_m ? (col - d) : col;
            const size_t src_idx = size_t(row) * size_t(d) + size_t(src_col);
            const size_t dst_idx = size_t(row) * (size_t(d) * 2u) + size_t(col);
            const float v = (is_m ? m[src_idx] : x[src_idx]) *
                            (is_m ? m_inv[size_t(row)] : x_inv[size_t(row)]);
            out[dst_idx] = bfloat16_t(v);
        }
        )metal", "", true);
    const Array xf = x_f.dtype() == mx::float32 ? x_f : mx::astype(x_f, mx::float32);
    const Array mf = m_f.dtype() == mx::float32 ? m_f : mx::astype(m_f, mx::float32);
    if (xf.ndim() != 2 || mf.shape() != xf.shape() || x_inv.dtype() != mx::float32 ||
        m_inv.dtype() != mx::float32 || x_inv.size() != static_cast<size_t>(xf.shape(0)) ||
        m_inv.size() != static_cast<size_t>(xf.shape(0))) {
        throw std::invalid_argument("mc_scale_concat_bf16_metal: invalid input shape or dtype");
    }
    const int rows = xf.shape(0);
    const int d = xf.shape(1);
    if (rows == 0 || d == 0) {
        return mx::zeros({rows, d * 2}, mx::bfloat16);
    }
    const bool vec = (d % 4) == 0;
    const int grid_x = vec ? (d / 2) : (d * 2);
    const int tg_x = std::min(grid_x, 256);
    const int32_t dims_data[] = {d, rows};
    ++mc_scale_concat_bf16_calls;
    return kernel(
        {xf, x_inv, mf, m_inv, Array(dims_data, {2}, mx::int32)},
        {{rows, d * 2}}, {mx::bfloat16},
        {grid_x, rows, 1}, {tg_x, 1, 1},
        {{"VECTOR", vec}}, std::nullopt, false, {})[0];
}

// Single-pass fused unweighted RMS normalization, concatenation, and BF16 cast
// for MessageController prefill input preparation. Keeps ensure_row_contiguous
// enabled and matches unweighted_rms_inv_f32 plus mc_scale_concat_bf16_metal
// at 0 ULP across finite values, signed zeros, infinities, and qNaN inputs.
inline Array mc_rms_scale_concat_bf16_metal(
    const Array& x_f, const Array& m_f, float eps) {
    const Array xf = x_f.dtype() == mx::float32 ? x_f : mx::astype(x_f, mx::float32);
    const Array mf = m_f.dtype() == mx::float32 ? m_f : mx::astype(m_f, mx::float32);
    if (xf.ndim() != 2 || mf.shape() != xf.shape() ||
        xf.shape(1) > std::numeric_limits<int>::max() / 2) {
        throw std::invalid_argument("mc_rms_scale_concat_bf16_metal: invalid input shape");
    }
    const int rows = xf.shape(0);
    const int d = xf.shape(1);
    if (rows == 0 || d == 0) {
        return mx::zeros({rows, d * 2}, mx::bfloat16);
    }
    const bool on_gpu = mx::default_device() == mx::Device::gpu;
    if (!fused_mixing_enabled() || !on_gpu || !mc_rms_scale_concat_supported_width(d)) {
        Array x_inv = unweighted_rms_inv_f32(xf, eps);
        Array m_inv = unweighted_rms_inv_f32(mf, eps);
        if (on_gpu) {
            return mc_scale_concat_bf16_metal(xf, x_inv, mf, m_inv);
        }
        return mx::astype(mx::concatenate({xf * x_inv, mf * m_inv}, -1), mx::bfloat16);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_mc_rms_scale_concat_bf16",
        {"x", "m", "dims", "params"}, {"out"}, R"metal(
        const uint d = dims[0];
        const uint row = thread_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint lid = thread_index_in_simdgroup;
        const uint sid = simdgroup_index_in_threadgroup;
        const uint n_sg = (TG_SIZE + 31u) / 32u;

        threadgroup float local_x[32];
        threadgroup float local_m[32];
        const size_t r_base = size_t(row) * size_t(d);
        const uint idx = tid * 4u;

        float4 xv = float4(0.0f);
        float4 mv = float4(0.0f);
        float ax = 0.0f;
        float am = 0.0f;
        if (idx < d) {
            xv = float4(*(const device packed_float4*)(x + r_base + idx));
            mv = float4(*(const device packed_float4*)(m + r_base + idx));
            {
                #pragma clang fp contract(off)
                const float4 sqx = xv * xv;
                const float4 sqm = mv * mv;
                ax = (((0.0f + sqx.x) + sqx.y) + sqx.z) + sqx.w;
                am = (((0.0f + sqm.x) + sqm.y) + sqm.z) + sqm.w;
            }
        }
        ax = simd_sum(ax);
        am = simd_sum(am);
        if (lid == 0) {
            local_x[sid] = ax;
            local_m[sid] = am;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sid == 0) {
            float sx = (lid < n_sg) ? local_x[lid] : 0.0f;
            float sm = (lid < n_sg) ? local_m[lid] : 0.0f;
            sx = simd_sum(sx);
            sm = simd_sum(sm);
            if (lid == 0) {
                #pragma clang fp contract(off)
                const float mx_v = sx * params[1];
                const float mm_v = sm * params[1];
                local_x[0] = metal::precise::rsqrt(mx_v + params[0]);
                local_m[0] = metal::precise::rsqrt(mm_v + params[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (idx < d) {
            #pragma clang fp contract(off)
            const uint d4 = d >> 2u;
            const float4 ox = xv * local_x[0];
            const float4 om = mv * local_m[0];
            const size_t dst_row = size_t(row) * (size_t(d4) * 2u);
            ((device bfloat4*)out)[dst_row + size_t(tid)] =
                bfloat4(bfloat16_t(ox.x), bfloat16_t(ox.y), bfloat16_t(ox.z), bfloat16_t(ox.w));
            ((device bfloat4*)out)[dst_row + size_t(d4) + size_t(tid)] =
                bfloat4(bfloat16_t(om.x), bfloat16_t(om.y), bfloat16_t(om.z), bfloat16_t(om.w));
        }
        )metal", "", true);
    const int tg_size = std::min(1024, ((d / 4 + 31) / 32) * 32);
    const int32_t dims_data[] = {d};
    const float params_data[] = {eps, static_cast<float>(1.0 / static_cast<double>(d))};
    ++mc_rms_scale_concat_bf16_calls;
    return kernel(
        {xf, mf, Array(dims_data, {1}, mx::int32), Array(params_data, {2}, mx::float32)},
        {{rows, d * 2}}, {mx::bfloat16},
        {tg_size, rows, 1}, {tg_size, 1, 1},
        {{"TG_SIZE", tg_size}}, std::nullopt, false, {})[0];
}

// Single-pass triple fused unweighted RMS normalization, concatenation, and BF16 cast
// sharing one read and reduction of x_f across Q, K, and V messages.
// Matches three calls to mc_rms_scale_concat_bf16_metal at 0 ULP.
inline std::array<Array, 3> mc_rms_scale_concat_triple_bf16_metal(
    const Array& x_f, const Array& m_q, const Array& m_k, const Array& m_v, float eps) {
    const Array xf = x_f.dtype() == mx::float32 ? x_f : mx::astype(x_f, mx::float32);
    const Array mq = m_q.dtype() == mx::float32 ? m_q : mx::astype(m_q, mx::float32);
    const Array mk = m_k.dtype() == mx::float32 ? m_k : mx::astype(m_k, mx::float32);
    const Array mv = m_v.dtype() == mx::float32 ? m_v : mx::astype(m_v, mx::float32);
    if (xf.ndim() != 2 || mq.shape() != xf.shape() || mk.shape() != xf.shape() ||
        mv.shape() != xf.shape() || xf.shape(1) > std::numeric_limits<int>::max() / 2) {
        throw std::invalid_argument("mc_rms_scale_concat_triple_bf16_metal: invalid input shape");
    }
    const int rows = xf.shape(0);
    const int d = xf.shape(1);
    if (rows == 0 || d == 0) {
        Array empty = mx::zeros({rows, d * 2}, mx::bfloat16);
        return {empty, empty, empty};
    }
    const bool on_gpu = mx::default_device() == mx::Device::gpu;
    if (!fused_mixing_enabled() || !fused_mc_triple_enabled() || !on_gpu ||
        !mc_rms_scale_concat_supported_width(d)) {
        return {
            mc_rms_scale_concat_bf16_metal(xf, mq, eps),
            mc_rms_scale_concat_bf16_metal(xf, mk, eps),
            mc_rms_scale_concat_bf16_metal(xf, mv, eps),
        };
    }
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_mc_rms_scale_concat_triple_bf16",
        {"x", "mq", "mk", "mv", "dims", "params"},
        {"oq", "ok", "ov"}, R"metal(
        const uint d = dims[0];
        const uint row = thread_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint lid = thread_index_in_simdgroup;
        const uint sid = simdgroup_index_in_threadgroup;
        const uint n_sg = (TG_SIZE + 31u) / 32u;

        threadgroup float local_x[32];
        threadgroup float local_q[32];
        threadgroup float local_k[32];
        threadgroup float local_v[32];
        const size_t r_base = size_t(row) * size_t(d);
        const uint idx = tid * 4u;

        float4 xv = float4(0.0f);
        float4 qv = float4(0.0f);
        float4 kv = float4(0.0f);
        float4 vv = float4(0.0f);
        float ax = 0.0f, aq = 0.0f, ak = 0.0f, av = 0.0f;
        if (idx < d) {
            xv = float4(*(const device packed_float4*)(x + r_base + idx));
            qv = float4(*(const device packed_float4*)(mq + r_base + idx));
            kv = float4(*(const device packed_float4*)(mk + r_base + idx));
            vv = float4(*(const device packed_float4*)(mv + r_base + idx));
            {
                #pragma clang fp contract(off)
                const float4 sqx = xv * xv;
                const float4 sqq = qv * qv;
                const float4 sqk = kv * kv;
                const float4 sqv = vv * vv;
                ax = (((0.0f + sqx.x) + sqx.y) + sqx.z) + sqx.w;
                aq = (((0.0f + sqq.x) + sqq.y) + sqq.z) + sqq.w;
                ak = (((0.0f + sqk.x) + sqk.y) + sqk.z) + sqk.w;
                av = (((0.0f + sqv.x) + sqv.y) + sqv.z) + sqv.w;
            }
        }
        ax = simd_sum(ax);
        aq = simd_sum(aq);
        ak = simd_sum(ak);
        av = simd_sum(av);
        if (lid == 0u) {
            local_x[sid] = ax;
            local_q[sid] = aq;
            local_k[sid] = ak;
            local_v[sid] = av;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sid == 0u) {
            float sx = (lid < n_sg) ? local_x[lid] : 0.0f;
            float sq = (lid < n_sg) ? local_q[lid] : 0.0f;
            float sk = (lid < n_sg) ? local_k[lid] : 0.0f;
            float sv = (lid < n_sg) ? local_v[lid] : 0.0f;
            sx = simd_sum(sx);
            sq = simd_sum(sq);
            sk = simd_sum(sk);
            sv = simd_sum(sv);
            if (lid == 0u) {
                #pragma clang fp contract(off)
                local_x[0] = metal::precise::rsqrt(sx * params[1] + params[0]);
                local_q[0] = metal::precise::rsqrt(sq * params[1] + params[0]);
                local_k[0] = metal::precise::rsqrt(sk * params[1] + params[0]);
                local_v[0] = metal::precise::rsqrt(sv * params[1] + params[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (idx < d) {
            #pragma clang fp contract(off)
            const float4 ox = xv * local_x[0];
            const float4 oq_v = qv * local_q[0];
            const float4 ok_v = kv * local_k[0];
            const float4 ov_v = vv * local_v[0];
            const packed_bfloat4 bx(bfloat16_t(ox.x), bfloat16_t(ox.y), bfloat16_t(ox.z), bfloat16_t(ox.w));
            const size_t dst_row = size_t(row) * (size_t(d) * 2u);
            const size_t dst_l = dst_row + size_t(idx);
            const size_t dst_r = dst_row + size_t(d) + size_t(idx);
            *(device packed_bfloat4*)(oq + dst_l) = bx;
            *(device packed_bfloat4*)(ok + dst_l) = bx;
            *(device packed_bfloat4*)(ov + dst_l) = bx;
            *(device packed_bfloat4*)(oq + dst_r) =
                packed_bfloat4(bfloat16_t(oq_v.x), bfloat16_t(oq_v.y), bfloat16_t(oq_v.z), bfloat16_t(oq_v.w));
            *(device packed_bfloat4*)(ok + dst_r) =
                packed_bfloat4(bfloat16_t(ok_v.x), bfloat16_t(ok_v.y), bfloat16_t(ok_v.z), bfloat16_t(ok_v.w));
            *(device packed_bfloat4*)(ov + dst_r) =
                packed_bfloat4(bfloat16_t(ov_v.x), bfloat16_t(ov_v.y), bfloat16_t(ov_v.z), bfloat16_t(ov_v.w));
        }
        )metal", "", true);
    const int tg_size = std::min(1024, ((d / 4 + 31) / 32) * 32);
    const int32_t dims_data[] = {d};
    const float params_data[] = {eps, static_cast<float>(1.0 / static_cast<double>(d))};
    ++mc_rms_scale_concat_triple_calls;
    auto res = kernel(
        {xf, mq, mk, mv, Array(dims_data, {1}, mx::int32), Array(params_data, {2}, mx::float32)},
        {{rows, d * 2}, {rows, d * 2}, {rows, d * 2}},
        {mx::bfloat16, mx::bfloat16, mx::bfloat16},
        {tg_size, rows, 1}, {tg_size, 1, 1},
        {{"TG_SIZE", tg_size}}, std::nullopt, false, {});
    return {std::move(res[0]), std::move(res[1]), std::move(res[2])};
}

// FP32 residual mixes and the BF16 [rows, 2d] controller input of each message.
struct BlockAttnResMessages {
    std::vector<Array> mixed;
    std::vector<Array> inputs;
};

inline bool block_attn_res_mc_supported(size_t states, const mx::Shape& shape) {
    return fused_mixing_enabled() && fused_bar_mc_enabled() && mx::default_device() == mx::Device::gpu &&
           states >= 1 && states <= 6 && shape.size() == 2 && shape[0] > 0 && (shape[1] % 128) == 0 &&
           mc_rms_scale_concat_supported_width(shape[1]);
}

// Fuse BlockAttnRes with the RMS, scale and concat step of one or three messages.
// One query serves every message, or each of three messages has its own query.
// Matches block_attn_res_multi_metal plus mc_rms_scale_concat_bf16_metal at 0 ULP
// without reading the mixed states back.
inline BlockAttnResMessages block_attn_res_mc_rms_scale_concat_bf16_metal(
    std::span<const Array> blocks, const Array& query, std::span<const Array> messages, float eps) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_block_attn_res_mc_rms_scale_concat_bf16",
        {"b0", "b1", "b2", "b3", "b4", "b5", "q", "m0", "m1", "m2", "dims", "params"},
        {"x0", "x1", "x2", "u0", "u1", "u2"}, R"metal(
        const uint d = dims[0];
        const uint row = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint lid = thread_index_in_simdgroup;
        const uint sid = simdgroup_index_in_threadgroup;
        const uint n_sg = TG_SIZE / 32u;
        const size_t r_base = size_t(row) * size_t(d);

        const device float* states[6] = {b0, b1, b2, b3, b4, b5};
        const device float* msgs[3] = {m0, m1, m2};
        device float* xs[3] = {x0, x1, x2};
        device bfloat16_t* us[3] = {u0, u1, u2};
        threadgroup float sbuf[6][128];
        threadgroup float shared_inv[6];
        threadgroup float shared_score[NQ][6];
        threadgroup float local_sums[NQ + NM][32];

        const float inv_sqrt_d = rsqrt(float(d));

        for (int i = int(sid); i < M; i += int(n_sg)) {
            threadgroup float* my_buf = sbuf[sid];
            const device float* src = states[i] + r_base;
            float sq = 0.0f;
            float dotp[NQ];
            #pragma unroll
            for (int qi = 0; qi < NQ; ++qi) dotp[qi] = 0.0f;
            for (uint base = 0u; base < d; base += 128u) {
                const float4 v4 = float4(*(const device packed_float4*)(src + base + lid * 4u));
                my_buf[lid * 4u + 0u] = v4.x;
                my_buf[lid * 4u + 1u] = v4.y;
                my_buf[lid * 4u + 2u] = v4.z;
                my_buf[lid * 4u + 3u] = v4.w;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    const uint k = base + s * 32u + lid;
                    const float a = my_buf[s * 32u + lid];
                    sq += a * a;
                    if constexpr (M > 1) {
                        #pragma unroll
                        for (int qi = 0; qi < NQ; ++qi) dotp[qi] += a * q[uint(qi) * d + k];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            const float inv_i = rsqrt(simd_sum(sq) / float(d) + params[0]);
            if (lid == 0u) shared_inv[i] = inv_i;
            #pragma unroll
            for (int qi = 0; qi < NQ; ++qi) {
                float sc_i = 1.0f;
                if constexpr (M > 1) sc_i = simd_sum(dotp[qi]) * inv_i * inv_sqrt_d;
                if (lid == 0u) shared_score[qi][i] = sc_i;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (M > 1) {
            if (sid == 0u && lid < uint(NQ)) {
                threadgroup float* score = shared_score[lid];
                float peak = -INFINITY;
                #pragma unroll
                for (int i = 0; i < M; ++i) peak = max(peak, score[i]);
                float norm = 0.0f;
                #pragma unroll
                for (int i = 0; i < M; ++i) {
                    score[i] = exp(score[i] - peak);
                    norm += score[i];
                }
                #pragma unroll
                for (int i = 0; i < M; ++i) score[i] /= norm;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Slots 0 to NQ - 1 hold the mixed states. The messages follow.
        const size_t at = r_base + size_t(tid) * 4u;
        float4 val[NQ + NM];
        #pragma unroll
        for (int qi = 0; qi < NQ; ++qi) val[qi] = float4(0.0f);
        #pragma unroll
        for (int i = 0; i < M; ++i) {
            const float4 sv = float4(*(const device packed_float4*)(states[i] + at)) * shared_inv[i];
            #pragma unroll
            for (int qi = 0; qi < NQ; ++qi) val[qi] += shared_score[qi][i] * sv;
        }
        #pragma unroll
        for (int qi = 0; qi < NQ; ++qi) *(device packed_float4*)(xs[qi] + at) = packed_float4(val[qi]);
        #pragma unroll
        for (int mi = 0; mi < NM; ++mi) val[NQ + mi] = float4(*(const device packed_float4*)(msgs[mi] + at));

        #pragma unroll
        for (int j = 0; j < NQ + NM; ++j) {
            float acc;
            {
                #pragma clang fp contract(off)
                const float4 sq = val[j] * val[j];
                acc = (((0.0f + sq.x) + sq.y) + sq.z) + sq.w;
            }
            acc = simd_sum(acc);
            if (lid == 0u) local_sums[j][sid] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sid == 0u) {
            #pragma unroll
            for (int j = 0; j < NQ + NM; ++j) {
                const float s = simd_sum((lid < n_sg) ? local_sums[j][lid] : 0.0f);
                if (lid == 0u) {
                    #pragma clang fp contract(off)
                    const float mean = s * params[1];
                    local_sums[j][0] = metal::precise::rsqrt(mean + params[0]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        packed_bfloat4 scaled[NQ + NM];
        #pragma unroll
        for (int j = 0; j < NQ + NM; ++j) {
            const float4 o = val[j] * local_sums[j][0];
            scaled[j] = packed_bfloat4(bfloat16_t(o.x), bfloat16_t(o.y), bfloat16_t(o.z), bfloat16_t(o.w));
        }
        #pragma unroll
        for (int mi = 0; mi < NM; ++mi) {
            device bfloat16_t* dst = us[mi] + r_base + at;
            *(device packed_bfloat4*)dst = scaled[NQ == 1 ? 0 : mi];
            *(device packed_bfloat4*)(dst + d) = scaled[NQ + mi];
        }
        )metal", "", true);
    const int m = static_cast<int>(blocks.size());
    const int nm = static_cast<int>(messages.size());
    if (blocks.empty() || (nm != 1 && nm != 3)) {
        throw std::invalid_argument("invalid Inkling 2 residual block or message count");
    }
    const mx::Shape shape = blocks.front().shape();
    if (!block_attn_res_mc_supported(blocks.size(), shape)) {
        throw std::invalid_argument("unsupported Inkling 2 residual and message launch");
    }
    const int nq = query.ndim() == 1 ? 1 : query.shape(0);
    if ((nq != 1 && nq != nm) ||
        query.shape() != (query.ndim() == 1 ? mx::Shape{shape[1]} : mx::Shape{nq, shape[1]})) {
        throw std::invalid_argument("Inkling 2 messages need one shared residual query or one each");
    }
    const auto same_shape = [&](const Array& a) { return a.shape() == shape; };
    if (!std::all_of(blocks.begin(), blocks.end(), same_shape) ||
        !std::all_of(messages.begin(), messages.end(), same_shape)) {
        throw std::invalid_argument("mismatched Inkling 2 residual block or message shape");
    }
    const int rows = shape[0], d = shape[1];
    const auto as_f32 = [](const Array& a) { return a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32); };
    std::vector<Array> args;
    args.reserve(12);
    for (int i = 0; i < 6; ++i) args.push_back(i < m ? as_f32(blocks[i]) : args[0]);
    args.push_back(as_f32(query));
    for (int i = 0; i < 3; ++i) args.push_back(as_f32(messages[i < nm ? i : 0]));
    // MLX binds arrays below eight elements as constants. Eight entries keep every slot in device space.
    const int32_t dims_data[8] = {d};
    const float params_data[8] = {eps, static_cast<float>(1.0 / static_cast<double>(d))};
    args.emplace_back(dims_data, mx::Shape{8}, mx::int32);
    args.emplace_back(params_data, mx::Shape{8}, mx::float32);
    const mx::Shape wide{rows, d * 2}, unused{1};
    const int tg_size = d / 4;
    ++block_attn_res_mc_calls;
    auto out = kernel(args, {shape, nq == 3 ? shape : unused, nq == 3 ? shape : unused,
                             wide, nm == 3 ? wide : unused, nm == 3 ? wide : unused},
                      {mx::float32, mx::float32, mx::float32, mx::bfloat16, mx::bfloat16, mx::bfloat16},
                      {tg_size, rows, 1}, {tg_size, 1, 1},
                      {{"M", m}, {"NQ", nq}, {"NM", nm}, {"TG_SIZE", tg_size}}, std::nullopt, false, {});
    return {{out.begin(), out.begin() + nq}, {out.begin() + 3, out.begin() + 3 + nm}};
}

// Fused post-projection gating for MessageController (0-ULP identical to
// mx::tanh(raw_gates), split into forget/gain, and (1 - forget) * x + gain * m).
inline Array message_controller_gate_mix_metal(
    const Array& raw_gates, const Array& x_f, const Array& m_f) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_mc_gate_mix", {"gates", "x", "m", "dims"}, {"out"}, R"metal(
        #pragma clang fp contract(off)
        const uint col = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        const uint d = dims[0], rows = dims[1];
        if (col < d && row < rows) {
            const size_t g_base = size_t(row) * (size_t(d) * 2u);
            const size_t idx = size_t(row) * size_t(d) + size_t(col);
            const float forget = metal::precise::tanh(gates[g_base + size_t(col)]);
            const float gain = metal::precise::tanh(gates[g_base + size_t(d) + size_t(col)]);
            const float keep = 1.0f - forget;
            const float lhs = keep * x[idx];
            const float rhs = gain * m[idx];
            out[idx] = lhs + rhs;
        }
        )metal", "", true);
    const Array gc = raw_gates.flags().row_contiguous ? raw_gates : mx::contiguous(raw_gates);
    const Array xc = x_f.flags().row_contiguous ? x_f : mx::contiguous(x_f);
    const Array mc = m_f.flags().row_contiguous ? m_f : mx::contiguous(m_f);
    const int rows = xc.shape(0), d = xc.shape(1);
    const int32_t dims_data[] = {d, rows};
    return kernel({gc, xc, mc, Array(dims_data, {2}, mx::int32)}, {{rows, d}}, {mx::float32},
                  {d, rows, 1}, {std::min(d, 256), 1, 1}, {}, std::nullopt, false, {})[0];
}

// Single-pass fused MessageController gate mix + weighted RMSNorm + BF16 cast.
// Matches rms_norm_v2(message_controller_gate_mix_metal(raw_gates, x_f, m_f), weight, eps)
// at 0 ULP on finite values, -0.0f and qNaN inputs.
inline Array mc_gate_mix_rms_norm_bf16_metal(
    const Array& raw_gates, const Array& x_f, const Array& m_f,
    const Array& weight, float eps) {
    if (x_f.ndim() != 2 || x_f.shape(0) <= 0 || x_f.shape(1) < 8 ||
        (x_f.shape(1) % 4) != 0 || x_f.shape(1) > 4096 ||
        x_f.dtype() != mx::float32 || weight.dtype() != mx::bfloat16 ||
        weight.ndim() != 1 || weight.shape(0) != x_f.shape(1)) {
        return rms_norm_v2(message_controller_gate_mix_metal(raw_gates, x_f, m_f), weight, eps);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_mc_gate_mix_rms_norm_bf16",
        {"gates", "x", "m", "w", "dims", "eps"}, {"out"}, R"metal(
        const uint d = dims[0];
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint lid = thread_index_in_simdgroup;
        const uint sid = simdgroup_index_in_threadgroup;
        const uint n_sg = (TG_SIZE + 31u) / 32u;

        threadgroup float local_sums[32];
        const size_t g_base = size_t(row) * (size_t(d) * 2u);
        const size_t r_base = size_t(row) * size_t(d);
        const uint idx = tid * 4u;

        float4 val = float4(0.0f);
        float acc = 0.0f;
        if (idx < d) {
            const float4 gf = float4(*(const device packed_float4*)(gates + g_base + idx));
            const float4 gg = float4(*(const device packed_float4*)(gates + g_base + d + idx));
            const float4 xv = float4(*(const device packed_float4*)(x + r_base + idx));
            const float4 mv = float4(*(const device packed_float4*)(m + r_base + idx));
            {
                #pragma clang fp contract(off)
                const float4 forget = float4(
                    metal::precise::tanh(gf.x), metal::precise::tanh(gf.y),
                    metal::precise::tanh(gf.z), metal::precise::tanh(gf.w));
                const float4 gain = float4(
                    metal::precise::tanh(gg.x), metal::precise::tanh(gg.y),
                    metal::precise::tanh(gg.z), metal::precise::tanh(gg.w));
                const float4 keep = 1.0f - forget;
                const float4 lhs = keep * xv;
                const float4 rhs = gain * mv;
                val = lhs + rhs;
            }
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
            ((device bfloat4*)(out + r_base))[tid] =
                bfloat4(bfloat16_t(o.x), bfloat16_t(o.y), bfloat16_t(o.z), bfloat16_t(o.w));
        }
        )metal", "", true);
    const int rows = x_f.shape(0), d = x_f.shape(1);
    const int tg_size = std::min(1024, ((d / 4 + 31) / 32) * 32);
    const int32_t dims_data[] = {d};
    ++mc_gate_mix_rms_norm_calls;
    return kernel({raw_gates, x_f, m_f, weight, Array(dims_data, {1}, mx::int32),
                   Array(&eps, {1}, mx::float32)},
                  {{rows, d}}, {mx::bfloat16}, {rows * tg_size, 1, 1}, {tg_size, 1, 1},
                  {{"TG_SIZE", tg_size}}, std::nullopt, false, {})[0];
}

// Fuse the dynamic K/V convolution and K/V preparation of rows that need no Q, R or sink.
// With zero query heads the sconv_qkv_r_prep kernel launches its K and V threadgroups only.
inline SconvQkvRPrepResult sconv_kv_prep(const ProjectionSlice& k, const ProjectionSlice& v,
                                         std::span<const Array> k_states, std::span<const Array> v_states,
                                         const Array& ends, const Array& k_weight, const Array& v_weight,
                                         const ProjectionSlice& k_dynamic, const ProjectionSlice& v_dynamic,
                                         const Inkling2Config& cfg) {
    Inkling2Config kv_cfg = cfg;
    kv_cfg.num_attention_heads = 0;
    return sconv_qkv_r_prep(k, k, v, k, k, k_states, v_states, ends, k_weight, v_weight,
                            k_dynamic, v_dynamic, k_weight, k_weight, std::nullopt, kv_cfg);
}

struct DynamicProjection {
    ProjectionSlice kv;
    ProjectionSlice dynamic;
};

// Project a global K or V input together with its dynamic convolution weights. Row-exact
// kernels reduce each output row on its own, so joined rows match at 0 ULP. Dense matmul
// takes another route for the narrow dynamic weights alone, so larger chunks project twice.
inline DynamicProjection project_dynamic(const Array& h, const Array& weight, const Array& dynamic_weight,
                                         const std::optional<Array>& packed, bool exact_lanes) {
    const int rows = h.shape(0), kv_dim = weight.shape(0), dyn_dim = dynamic_weight.shape(0);
    if (packed && packed_dynamic_enabled() && (rows <= 8 || (exact_lanes && rows <= 32))) {
        ++packed_dynamic_projection_calls;
        const Array joined = linear_project(h, *packed, exact_lanes);
        return {ProjectionSlice(joined, 0, kv_dim), ProjectionSlice(joined, kv_dim, dyn_dim)};
    }
    return {linear_project(h, weight, exact_lanes), linear_project(h, dynamic_weight, exact_lanes)};
}

inline Array gate_attn_stock_metal(const Array& attention, const ProjectionSlice& gate) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_gate_attention", {"attention", "gate", "dims"}, {"out"}, R"metal(
        const uint col = thread_position_in_grid.x, row = thread_position_in_grid.y;
        const uint d = dims[0], rows = dims[1], stride = dims[2], offset = dims[3];
        if (col < d && row < rows) {
            const size_t i = size_t(row) * d + col;
            const float gate_value = float(gate[size_t(row) * stride + offset + col]);
            const float scaling = 1.0f / (1.0f + exp(-gate_value));
            out[i] = bfloat16_t(float(attention[i]) * scaling);
        }
        )metal", "", true);
    const int rows = attention.shape(0), cols = attention.shape(1);
    const int32_t dims_data[] = {cols, rows, gate.stride(), gate.offset};
    return kernel({attention, gate.source, Array(dims_data, {4}, mx::int32)}, {attention.shape()}, {mx::bfloat16},
                  {cols, rows, 1}, {std::min(cols, 256), 1, 1}, {}, std::nullopt, false, {})[0];
}

inline Array gate_attn_vec_metal(const Array& attention, const ProjectionSlice& gate) {
    const int rows = attention.shape(0), cols = attention.shape(1);
    if (rows <= 0 || cols < 8 || (cols % 4) != 0 ||
        static_cast<int64_t>(rows) * cols < 8 ||
        attention.dtype() != mx::bfloat16 || gate.source.dtype() != mx::bfloat16) {
        return gate_attn_stock_metal(attention, gate);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_gate_attention_vec", {"attention", "gate", "dims"}, {"out"}, R"metal(
        const uint col4 = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        const uint d4 = dims[0] >> 2u;
        const uint rows = dims[1], stride = dims[2], offset = dims[3];
        if (col4 < d4 && row < rows) {
            const uint col = col4 * 4u;
            const size_t i = size_t(row) * dims[0] + col;
            const size_t gi = size_t(row) * stride + offset + col;
            const float4 a = float4(*(const device packed_bfloat4*)(attention + i));
            const float4 g = float4(*(const device packed_bfloat4*)(gate + gi));
            const float4 s = 1.0f / (1.0f + exp(-g));
            const float4 o = a * s;
            ((device bfloat4*)(out + size_t(row) * dims[0]))[col4] =
                bfloat4(bfloat16_t(o.x), bfloat16_t(o.y), bfloat16_t(o.z), bfloat16_t(o.w));
        }
        )metal", "", true);
    const int grid_x = cols / 4;
    const int32_t dims_data[] = {cols, rows, gate.stride(), gate.offset};
    ++gate_attn_vec_calls;
    return kernel({attention, gate.source, Array(dims_data, {4}, mx::int32)}, {attention.shape()}, {mx::bfloat16},
                  {grid_x, rows, 1}, {std::min(grid_x, 256), 1, 1}, {}, std::nullopt, false, {})[0];
}

inline Array gate_attn_metal(const Array& attention, const ProjectionSlice& gate) {
    const int rows = attention.shape(0), cols = attention.shape(1);
    if (fused_mixing_enabled() && mx::default_device() == mx::Device::gpu &&
        rows > 0 && cols >= 8 && (cols % 4) == 0 &&
        static_cast<int64_t>(rows) * cols >= 8 &&
        attention.dtype() == mx::bfloat16 && gate.source.dtype() == mx::bfloat16) {
        return gate_attn_vec_metal(attention, gate);
    }
    return gate_attn_stock_metal(attention, gate);
}

// 7-slot fused gate attention over 2..4 contiguous lane tensors without concatenating them.
inline Array gate_attn_lanes_metal(std::span<const Array> attention_lanes, const ProjectionSlice& gate) {
    if (attention_lanes.empty()) {
        throw std::invalid_argument("Inkling 2 gate attention lanes requires at least one lane");
    }
    if (attention_lanes[0].ndim() != 2) {
        throw std::invalid_argument("Inkling 2 gate attention lanes requires 2D lane tensors");
    }
    const int cols = attention_lanes[0].shape(1);
    int total_rows = 0;
    bool all_bf16 = (gate.source.dtype() == mx::bfloat16);
    int first_non_empty = -1;
    std::array<int32_t, 4> ends{0, 0, 0, 0};
    for (size_t i = 0; i < attention_lanes.size(); ++i) {
        const Array& lane = attention_lanes[i];
        if (lane.ndim() != 2 || lane.shape(1) != cols || lane.shape(0) < 0) {
            throw std::invalid_argument("Inkling 2 gate attention lanes shape mismatch");
        }
        if (lane.dtype() != mx::bfloat16) all_bf16 = false;
        if (first_non_empty < 0 && lane.shape(0) > 0) first_non_empty = static_cast<int>(i);
        total_rows += lane.shape(0);
        if (i < 4) ends[i] = total_rows;
    }
    if (gate.source.ndim() != 2 || gate.source.shape(0) != total_rows ||
        gate.width != cols || gate.offset < 0 || gate.offset + gate.width > gate.stride()) {
        throw std::invalid_argument("Inkling 2 gate attention lanes gate slice mismatch");
    }
    if (total_rows == 0) {
        return mx::zeros({0, cols}, mx::bfloat16);
    }
    if (mx::default_device() != mx::Device::gpu) {
        Array attention_all = attention_lanes.size() == 1
            ? attention_lanes[0]
            : mx::concatenate(std::vector<Array>(attention_lanes.begin(), attention_lanes.end()), 0);
        const Array g = mx::astype(gate.view(), mx::float32);
        const Array a = mx::astype(attention_all, mx::float32);
        const Array s = Array(1.0f, mx::float32) / (Array(1.0f, mx::float32) + mx::exp(-g));
        return mx::astype(a * s, mx::bfloat16);
    }
    if (attention_lanes.size() == 1) {
        return gate_attn_metal(attention_lanes[0], gate);
    }
    if (!gate_attn_lanes_enabled() || !fused_mixing_enabled() ||
        attention_lanes.size() > 4 || cols < 8 || (cols % 4) != 0 ||
        static_cast<int64_t>(total_rows) * cols < 8 || !all_bf16) {
        Array attention_all = mx::concatenate(
            std::vector<Array>(attention_lanes.begin(), attention_lanes.end()), 0);
        return gate_attn_metal(attention_all, gate);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_gate_attention_lanes_vec",
        {"a0", "a1", "a2", "a3", "gate", "lane_meta"}, {"out"}, R"metal(
        #pragma clang fp contract(off)
        const uint col4 = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        const uint cols = uint(lane_meta[4]);
        const uint d4 = cols >> 2u;
        const uint lanes = uint(lane_meta[7]);
        const uint total_rows = uint(lane_meta[lanes - 1u]);
        if (col4 < d4 && row < total_rows) {
            uint lane = 0u;
            uint lane_start = 0u;
            while (lane + 1u < lanes && row >= uint(lane_meta[lane])) {
                lane_start = uint(lane_meta[lane]);
                ++lane;
            }
            const uint local_row = row - lane_start;
            const uint col = col4 * 4u;
            const device bfloat16_t* src =
                (lane == 0u) ? a0 : ((lane == 1u) ? a1 : ((lane == 2u) ? a2 : a3));
            const size_t ai = size_t(local_row) * size_t(cols) + col;
            const size_t gi = size_t(row) * size_t(lane_meta[5]) + size_t(lane_meta[6]) + col;
            const float4 a = float4(*(const device packed_bfloat4*)(src + ai));
            const float4 g = float4(*(const device packed_bfloat4*)(gate + gi));
            const float4 s = 1.0f / (1.0f + exp(-g));
            const float4 o = a * s;
            ((device bfloat4*)(out + size_t(row) * size_t(cols)))[col4] =
                bfloat4(bfloat16_t(o.x), bfloat16_t(o.y), bfloat16_t(o.z), bfloat16_t(o.w));
        }
        )metal", "", true);
    const int lanes = static_cast<int>(attention_lanes.size());
    const Array& fallback_lane = attention_lanes[static_cast<size_t>(first_non_empty)];
    std::vector<Array> args;
    args.reserve(6);
    for (int i = 0; i < 4; ++i) {
        if (i < lanes && attention_lanes[static_cast<size_t>(i)].shape(0) > 0) {
            args.push_back(attention_lanes[static_cast<size_t>(i)]);
        } else {
            args.push_back(fallback_lane);
        }
    }
    args.push_back(gate.source);
    const int32_t meta_data[] = {
        ends[0], ends[1], ends[2], ends[3], cols, gate.stride(), gate.offset, lanes};
    args.emplace_back(meta_data, mx::Shape{8}, mx::int32);
    const int grid_x = cols / 4;
    ++gate_attn_lanes_calls;
    return kernel(args, {{total_rows, cols}}, {mx::bfloat16},
                  {grid_x, total_rows, 1}, {std::min(grid_x, 256), 1, 1},
                  {}, std::nullopt, false, {})[0];
}

// Set VESPERFORGE_INKLING2_SOFTCAP_FUSED=0 to select the stock 3-op softcap path.
inline bool softcap_logits_fused_enabled() {
    const char* env = std::getenv("VESPERFORGE_INKLING2_SOFTCAP_FUSED");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Fuse cap * tanh(raw / cap) into one FP32 pass at 0 ULP including non-4-multiple tails.
inline Array softcap_logits_metal(const Array& raw, float cap) {
    auto stock_fallback = [&]() -> Array {
        return Array(cap, mx::float32) * mx::tanh(raw / Array(cap, mx::float32));
    };
    const size_t total = raw.size();
    if (!softcap_logits_fused_enabled() ||
        mx::default_device() != mx::Device::gpu ||
        raw.dtype() != mx::float32 ||
        cap <= 0.0f ||
        total < 8 ||
        total > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return stock_fallback();
    }
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_softcap_logits", {"raw", "cap_arr", "n_elems"}, {"out"}, R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const size_t base = size_t(thread_position_in_grid.x) * 4u;
        const size_t n = size_t(n_elems[0]);
        if (base >= n) return;
        const float cap = cap_arr[0];
        if (base + 4u <= n) {
            const float4 v = float4(*(const device packed_float4*)(raw + base));
            const float4 q = v / cap;
            const float4 t(metal::precise::tanh(q.x), metal::precise::tanh(q.y),
                           metal::precise::tanh(q.z), metal::precise::tanh(q.w));
            *(device packed_float4*)(out + base) = packed_float4(cap * t);
        } else {
            for (size_t i = base; i < n; ++i) {
                out[i] = cap * metal::precise::tanh(raw[i] / cap);
            }
        }
        )metal", "", true);
    const int32_t n = static_cast<int32_t>(total);
    const uint32_t quads = (static_cast<uint32_t>(n) + 3u) / 4u;
    const uint32_t gx = ((quads + 255u) / 256u) * 256u;
    ++softcap_logits_fused_calls;
    Array flat = kernel({raw, Array(&cap, {1}, mx::float32), Array(&n, {1}, mx::int32)},
                        {{n}}, {mx::float32}, {gx, 1u, 1u}, {256u, 1u, 1u},
                        {}, std::nullopt, false, {})[0];
    return mx::reshape(std::move(flat), raw.shape());
}

}  // namespace vf::inkling2
