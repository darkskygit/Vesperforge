#pragma once

// Rotated symmetric 4-bit KV cache and Metal 4 INT8 NAX attention kernels
// for Qwen3.8-27B full attention layers (24 query heads, 4 KV heads, GQA 6,
// head_dim 256).
//
// Tokens in [0, 128) stay unrotated in bfloat16 sink buffers. Tokens at
// position >= 128 undergo an unsigned Sylvester Walsh-Hadamard transform
// (H_256 / 16) and symmetric [-7, 7] per-token quantization with a float16
// scale, packed in split-half uchar4 order for zero-float int8 unpacking.

#include "attention.hpp"
#include "kv_capacity.hpp"
#include "metal_kernel.hpp"
#include "precision.hpp"
#include "stream_sync.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vf::qwen27_rot4_kv {
namespace mx = mlx::core;
using Array = mx::array;

inline constexpr int query_heads = 24;
inline constexpr int kv_heads = 4;
inline constexpr int gqa_factor = query_heads / kv_heads;
inline constexpr int head_dim = 256;
inline constexpr int packed_dim = head_dim / 2;
inline constexpr int query_width = query_heads * head_dim;
inline constexpr int kSinkTokens = 128;
inline constexpr int max_lanes = 8;
inline constexpr int chunk_lanes = 4;
inline constexpr int kRot4FastMaxM = 16;
inline constexpr int kRot4SplitKMaxRows = 8;
inline constexpr int nax_block_k = 512;

struct Cache {
    std::optional<Array> sink_keys;    // [4, sink_cap, 256] bfloat16
    std::optional<Array> sink_values;  // [4, sink_cap, 256] bfloat16
    std::optional<Array> k_packed;     // [4, rot_cap, 128] uint8
    std::optional<Array> k_scale;      // [4, rot_cap] float16
    std::optional<Array> v_packed;     // [4, rot_cap, 128] uint8
    std::optional<Array> v_scale;      // [4, rot_cap] float16
};

inline bool nax_available() {
    return mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available();
}

inline constexpr auto common_header = R"metal(
struct alignas(16) Bf16x8 {
    vec<bfloat16_t, 4> a;
    vec<bfloat16_t, 4> b;
};

inline void fwht256_norm_1sg(thread float v[8], uint lane) {
    #pragma clang fp reassociate(off)
    #pragma unroll
    for (uint stride = 1u; stride < 8u; stride <<= 1u) {
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            if ((i & stride) == 0u) {
                const float a = v[i];
                const float b = v[i + stride];
                v[i] = a + b;
                v[i + stride] = a - b;
            }
        }
    }
    #pragma unroll
    for (uint d = 1u; d < 32u; d <<= 1u) {
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const float mate = simd_shuffle_xor(v[i], ushort(d));
            v[i] = (lane & d) == 0u ? (v[i] + mate) : (mate - v[i]);
        }
    }
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        v[i] *= 0.0625f;
    }
}

inline bfloat16_t apply_bf16_sigmoid_gate(float val, bfloat16_t g) {
    #pragma clang fp reassociate(off)
    const bfloat16_t a = bfloat16_t(val);
    const auto sy = 1 / (1 + metal::precise::exp(metal::abs(g)));
    const bfloat16_t s = static_cast<bfloat16_t>((g < bfloat16_t(0)) ? sy : 1 - sy);
    return static_cast<bfloat16_t>(a * s);
}
)metal";

inline constexpr auto nax_header = R"metal(
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;
struct alignas(16) Bf16x8 {
    vec<bfloat16_t, 4> a;
    vec<bfloat16_t, 4> b;
};

inline void fwht256_norm_1sg(thread float v[8], uint lane) {
    #pragma clang fp reassociate(off)
    #pragma unroll
    for (uint stride = 1u; stride < 8u; stride <<= 1u) {
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            if ((i & stride) == 0u) {
                const float a = v[i];
                const float b = v[i + stride];
                v[i] = a + b;
                v[i + stride] = a - b;
            }
        }
    }
    #pragma unroll
    for (uint d = 1u; d < 32u; d <<= 1u) {
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const float mate = simd_shuffle_xor(v[i], ushort(d));
            v[i] = (lane & d) == 0u ? (v[i] + mate) : (mate - v[i]);
        }
    }
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        v[i] *= 0.0625f;
    }
}

inline bfloat16_t apply_bf16_sigmoid_gate(float val, bfloat16_t g) {
    #pragma clang fp reassociate(off)
    const bfloat16_t a = bfloat16_t(val);
    const auto sy = 1 / (1 + metal::precise::exp(metal::abs(g)));
    const bfloat16_t s = static_cast<bfloat16_t>((g < bfloat16_t(0)) ? sy : 1 - sy);
    return static_cast<bfloat16_t>(a * s);
}
)metal";

// Rotate and symmetrically quantize [4, rows, 256] bfloat16 K and V into
// [4, rows, 128] uint8 split-half packed nibbles and [4, rows] float16 scales.
inline std::array<Array, 4> quantize_kv_rot4(const Array& k_hm, const Array& v_hm,
                                             mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_qwen27_rot4_quantize",
        {"k_in", "v_in", "params"},
        {"k_packed", "k_scale", "v_packed", "v_scale"},
        R"metal(
        #pragma clang fp reassociate(off)
        const uint lane = thread_index_in_simdgroup;
        const int row = int(threadgroup_position_in_grid.y);
        const int z = int(threadgroup_position_in_grid.z);
        const int rows = params[0];
        if (row >= rows || z >= 8) return;

        const bool is_v = z >= 4;
        const int head = is_v ? (z - 4) : z;
        const size_t vec_idx = size_t(head) * size_t(rows) + size_t(row);
        const device bfloat16_t* src = (is_v ? v_in : k_in) + vec_idx * 256u + size_t(lane) * 8u;
        const Bf16x8 in_vec = *(const device Bf16x8*)(src);

        float val[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            val[i] = float(in_vec.a[i]);
            val[i + 4] = float(in_vec.b[i]);
        }
        fwht256_norm_1sg(val, lane);

        float local_max = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            local_max = max(local_max, abs(val[i]));
        }
        const float absmax = simd_max(local_max);
        const float raw_scale = absmax > 0.0f ? min(absmax / 7.0f, 65504.0f) : 0.0f;
        const half scale_h = half(raw_scale);
        const float s = float(scale_h);
        const float inv_s = s > 0.0f ? (1.0f / s) : 0.0f;

        int q[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] = clamp(int(rint(val[i] * inv_s)), -7, 7);
        }
        uchar4 packed;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            packed[j] = uchar((q[j] & 0x0F) | ((q[j + 4] & 0x0F) << 4));
        }

        device uchar* dst_p = (is_v ? v_packed : k_packed) + vec_idx * 128u + size_t(lane) * 4u;
        *(device uchar4*)(dst_p) = packed;
        if (lane == 0u) {
            device half* dst_s = is_v ? v_scale : k_scale;
            dst_s[vec_idx] = scale_h;
        }
        )metal",
        common_header, true);

    const int rows = k_hm.shape(1);
    auto kc = mx::contiguous(k_hm, false, stream);
    auto vc = mx::contiguous(v_hm, false, stream);
    const Array params({rows}, mx::int32);
    auto out = kernel(
        {kc, vc, params},
        {{kv_heads, rows, packed_dim}, {kv_heads, rows},
         {kv_heads, rows, packed_dim}, {kv_heads, rows}},
        {mx::uint8, mx::float16, mx::uint8, mx::float16},
        {32, rows, kv_heads * 2}, {32, 1, 1},
        {}, std::nullopt, false, stream);
    return {std::move(out[0]), std::move(out[1]), std::move(out[2]), std::move(out[3])};
}

// Rotate and quantize queries [total_rows, 24, 256] bfloat16 into
// [total_rows, 24, 256] int8 and [total_rows, 24] float32 scales.
inline std::pair<Array, Array> prep_queries_rot4(const Array& q,
                                                 mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_qwen27_rot4_prep_q",
        {"q_in", "params"},
        {"q_i8", "q_scale"},
        R"metal(
        #pragma clang fp reassociate(off)
        const uint lane = thread_index_in_simdgroup;
        const int vec_idx = int(threadgroup_position_in_grid.y);
        const int total_vecs = params[0];
        if (vec_idx >= total_vecs) return;

        const Bf16x8 in_vec = *(const device Bf16x8*)(q_in + size_t(vec_idx) * 256u + size_t(lane) * 8u);
        float val[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            val[i] = float(in_vec.a[i]);
            val[i + 4] = float(in_vec.b[i]);
        }
        fwht256_norm_1sg(val, lane);

        float local_max = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            local_max = max(local_max, abs(val[i]));
        }
        const float absmax = simd_max(local_max);
        const float s = absmax > 0.0f ? (absmax / 127.0f) : 0.0f;
        const float inv_s = s > 0.0f ? (1.0f / s) : 0.0f;

        char4 lo, hi;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            lo[i] = char(clamp(int(rint(val[i] * inv_s)), -127, 127));
            hi[i] = char(clamp(int(rint(val[i + 4] * inv_s)), -127, 127));
        }
        device int8_t* dst = q_i8 + size_t(vec_idx) * 256u + size_t(lane) * 8u;
        *(device char4*)(dst) = lo;
        *(device char4*)(dst + 4) = hi;
        if (lane == 0u) {
            q_scale[vec_idx] = s;
        }
        )metal",
        common_header, true);

    const int total_rows = q.shape(0);
    const int total_vecs = total_rows * query_heads;
    auto qc = mx::contiguous(q, false, stream);
    const Array params({total_vecs}, mx::int32);
    auto out = kernel(
        {qc, params},
        {{total_rows, query_heads, head_dim}, {total_rows, query_heads}},
        {mx::int8, mx::float32},
        {32, total_vecs, 1}, {32, 1, 1},
        {}, std::nullopt, false, stream);
    return {std::move(out[0]), std::move(out[1])};
}

// Grow or update a 2D [kv_heads, cap] scale buffer matching 3D packed KV capacity.
inline void append_scale(std::optional<Array>& buffer, const Array& block, int past,
                         int max_capacity, bool* grew, bool* retired_slab) {
    const int end = past + block.shape(1);
    if (!buffer || buffer->shape(1) < end) {
        const int capacity = kv_capacity(end, max_capacity);
        const bool replacing = buffer.has_value();
        Array grown = mx::zeros({block.shape(0), capacity}, block.dtype());
        if (replacing && past > 0) {
            auto prefix = mx::slice(*buffer, {0, 0}, {block.shape(0), past});
            grown = mx::slice_update(std::move(grown), prefix, {0, 0}, {block.shape(0), past});
        }
        buffer = mx::slice_update(std::move(grown), block, {0, past}, {block.shape(0), end});
        if (replacing) {
            if (grew) *grew = true;
            if (retired_slab) *retired_slab = true;
        }
    } else {
        buffer = mx::slice_update(*buffer, block, {0, past}, {block.shape(0), end});
    }
}

// Append head-major K and V ([4, rows, 256] bfloat16) at logical position `past`.
// Positions < 128 go to unrotated bfloat16 sink buffers. Positions >= 128 go to
// rotated 4-bit packed slabs.
inline void append_kv(Cache& rot4, const Array& k_hm, const Array& v_hm,
                      int past, int max_capacity = 0) {
    const int rows = k_hm.shape(1);
    if (rows <= 0) {
        return;
    }
    const int end = past + rows;
    bool grew = false;
    bool retired_slab = false;
    std::vector<Array> release_slabs;

    if (past < kSinkTokens) {
        const int sink_end = std::min(end, kSinkTokens);
        const int sink_rows = sink_end - past;
        auto k_sink = sink_rows == rows
            ? k_hm
            : mx::slice(k_hm, {0, 0, 0}, {kv_heads, sink_rows, head_dim});
        auto v_sink = sink_rows == rows
            ? v_hm
            : mx::slice(v_hm, {0, 0, 0}, {kv_heads, sink_rows, head_dim});
        const int sink_limit = (max_capacity > 0 && max_capacity < kSinkTokens)
            ? max_capacity : kSinkTokens;
        attention_detail::append_kv(rot4.sink_keys, k_sink, past, true, sink_limit, &grew,
                                    &release_slabs, /*eager_min_override=*/0, &retired_slab);
        attention_detail::append_kv(rot4.sink_values, v_sink, past, true, sink_limit, &grew,
                                    &release_slabs, /*eager_min_override=*/0, &retired_slab);
    }

    if (end > kSinkTokens) {
        const int rot_src = std::max(0, kSinkTokens - past);
        const int rot_past = std::max(0, past - kSinkTokens);
        auto k_rot = rot_src == 0
            ? k_hm
            : mx::slice(k_hm, {0, rot_src, 0}, {kv_heads, rows, head_dim});
        auto v_rot = rot_src == 0
            ? v_hm
            : mx::slice(v_hm, {0, rot_src, 0}, {kv_heads, rows, head_dim});
        auto [kp, ks, vp, vs] = quantize_kv_rot4(k_rot, v_rot);
        const int rot_limit = max_capacity > kSinkTokens ? (max_capacity - kSinkTokens) : 0;
        attention_detail::append_kv(rot4.k_packed, kp, rot_past, true, rot_limit, &grew,
                                    &release_slabs, /*eager_min_override=*/0, &retired_slab);
        append_scale(rot4.k_scale, ks, rot_past, rot_limit, &grew, &retired_slab);
        attention_detail::append_kv(rot4.v_packed, vp, rot_past, true, rot_limit, &grew,
                                    &release_slabs, /*eager_min_override=*/0, &retired_slab);
        append_scale(rot4.v_scale, vs, rot_past, rot_limit, &grew, &retired_slab);
    }

    bool flush = retired_slab;
    if (!release_slabs.empty()) {
        mx::eval(release_slabs);
        release_slabs.clear();
        flush = true;
    }
    if (grew) {
        std::vector<Array> to_eval;
        if (rot4.sink_keys) to_eval.push_back(*rot4.sink_keys);
        if (rot4.sink_values) to_eval.push_back(*rot4.sink_values);
        if (rot4.k_packed) to_eval.push_back(*rot4.k_packed);
        if (rot4.k_scale) to_eval.push_back(*rot4.k_scale);
        if (rot4.v_packed) to_eval.push_back(*rot4.v_packed);
        if (rot4.v_scale) to_eval.push_back(*rot4.v_scale);
        if (!to_eval.empty()) {
            mx::eval(to_eval);
            flush = true;
        }
    }
    if (flush) {
        attention_detail::flush_retired_kv_slabs();
    }
}

// Dequantize rotated 4-bit KV slabs back to FP32 in the original domain for
// exact replay fallback and synthetic tests. Never called on the hot path.
inline std::pair<Array, Array> dequantize_rot4_to_fp32_kv(const Cache& rot4, int length,
                                                          mx::StreamOrDevice stream = {}) {
    const int sink_len = std::min(length, kSinkTokens);
    const int rot_len = std::max(0, length - kSinkTokens);
    Array k_sink = mx::astype(
        mx::slice(*rot4.sink_keys, {0, 0, 0}, {kv_heads, sink_len, head_dim}, stream),
        mx::float32, stream);
    Array v_sink = mx::astype(
        mx::slice(*rot4.sink_values, {0, 0, 0}, {kv_heads, sink_len, head_dim}, stream),
        mx::float32, stream);
    if (rot_len == 0) {
        return {std::move(k_sink), std::move(v_sink)};
    }

    static const auto kernel = vf::metal_kernel(
        "vf_qwen27_rot4_dequant_fp32",
        {"k_packed", "k_scale", "v_packed", "v_scale", "params"},
        {"k_out", "v_out"},
        R"metal(
        #pragma clang fp reassociate(off)
        const uint lane = thread_index_in_simdgroup;
        const int row = int(threadgroup_position_in_grid.y);
        const int z = int(threadgroup_position_in_grid.z);
        const int rows = params[0];
        if (row >= rows || z >= 8) return;

        const bool is_v = z >= 4;
        const int head = is_v ? (z - 4) : z;
        const int p_s0 = is_v ? params[4] : params[1];
        const int p_s1 = is_v ? params[5] : params[2];
        const int sc_s0 = is_v ? params[6] : params[3];

        const device uchar* p_src = (is_v ? v_packed : k_packed) +
            size_t(head) * size_t(p_s0) + size_t(row) * size_t(p_s1) + size_t(lane) * 4u;
        const uchar4 p = *(const device uchar4*)(p_src);
        const char4 lo = char4(uchar4(p << 4)) >> 4;
        const char4 hi = char4(p) >> 4;
        const float sc = float((is_v ? v_scale : k_scale)[size_t(head) * size_t(sc_s0) + size_t(row)]);

        float val[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            val[i] = float(lo[i]) * sc;
            val[i + 4] = float(hi[i]) * sc;
        }
        fwht256_norm_1sg(val, lane);

        device float* dst = (is_v ? v_out : k_out) +
            (size_t(head) * size_t(rows) + size_t(row)) * 256u + size_t(lane) * 8u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[i] = val[i];
        }
        )metal",
        common_header, false);

    const auto& kp = *rot4.k_packed;
    const auto& ks = *rot4.k_scale;
    const auto& vp = *rot4.v_packed;
    const auto& vs = *rot4.v_scale;
    const std::array<int32_t, 7> p_vals{
        rot_len,
        static_cast<int32_t>(kp.strides()[0]),
        static_cast<int32_t>(kp.strides()[1]),
        static_cast<int32_t>(ks.strides()[0]),
        static_cast<int32_t>(vp.strides()[0]),
        static_cast<int32_t>(vp.strides()[1]),
        static_cast<int32_t>(vs.strides()[0]),
    };
    const Array params(p_vals.data(), {7}, mx::int32);
    auto deq = kernel(
        {kp, ks, vp, vs, params},
        {{kv_heads, rot_len, head_dim}, {kv_heads, rot_len, head_dim}},
        {mx::float32, mx::float32},
        {32, rot_len, kv_heads * 2}, {32, 1, 1},
        {}, std::nullopt, false, stream);

    return {
        mx::concatenate({std::move(k_sink), std::move(deq[0])}, 1, stream),
        mx::concatenate({std::move(v_sink), std::move(deq[1])}, 1, stream),
    };
}

// Exact FP32-dequantized attention fallback for replay_exact when a session with
// rot4 KV storage rolls back to Plan::EXACT.
inline Array attend_gated_replay_exact(const Array& q, const Array& qg, const Cache& rot4,
                                       int past, mx::StreamOrDevice stream = {}) {
    const int rows = q.shape(0);
    const int end = past + rows;
    auto [k_f32, v_f32] = dequantize_rot4_to_fp32_kv(rot4, end, stream);
    auto q_f32 = mx::astype(q, mx::float32, stream);
    std::vector<Array> parts;
    parts.reserve(rows);
    for (int r = 0; r < rows; ++r) {
        const int r_end = past + r + 1;
        auto qr = mx::slice(q_f32, {r, 0, 0}, {r + 1, query_heads, head_dim}, stream);
        auto kr = mx::slice(k_f32, {0, 0, 0}, {kv_heads, r_end, head_dim}, stream);
        auto vr = mx::slice(v_f32, {0, 0, 0}, {kv_heads, r_end, head_dim}, stream);
        auto out = mx::fast::scaled_dot_product_attention(
            mx::expand_dims(mx::transpose(qr, {1, 0, 2}, stream), 0, stream),
            mx::expand_dims(kr, 0, stream),
            mx::expand_dims(vr, 0, stream),
            1.0f / 16.0f, -1, "", {}, {}, false, stream);
        parts.push_back(mx::transpose(mx::squeeze(out, 0, stream), {1, 0, 2}, stream));
    }
    auto att_f32 = mx::concatenate(std::move(parts), 0, stream);
    auto gate = mx::slice(mx::reshape(qg, {rows, query_heads, 2 * head_dim}, stream),
                          {0, 0, head_dim}, {rows, query_heads, 2 * head_dim}, stream);
    auto gated = mx::astype(att_f32, mx::bfloat16, stream) * mx::sigmoid(gate, stream);
    return mx::reshape(gated, {rows, query_width}, stream);
}

// Compute exact FP32 sink partials for up to 4 lanes over [0, min(len, 128)).
// Each lane has `rows` query rows (causal per row: slot <= past + r).
inline std::array<Array, 3> launch_sink_partials_chunk(
    const Array& q, std::span<const Cache* const> caches, std::span<const int> pasts,
    int rows_per_lane, mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_qwen27_rot4_sink_partials",
        {"queries", "sk0", "sv0", "sk1", "sv1", "sk2", "sv2", "sk3", "sv3", "params"},
        {"sink_part", "sink_sum", "sink_max"},
        R"metal(
        #pragma clang fp reassociate(off)
        const uint lane = thread_index_in_simdgroup;
        const int g = int(thread_position_in_threadgroup.y);
        const int z = int(threadgroup_position_in_grid.z);
        const int rows = params[4];
        const int r = z % rows;
        const int kv_head = (z / rows) % 4;
        const int stream = z / (rows * 4);
        const int head = kv_head * 6 + g;
        const int past = params[stream];
        const int q_pos = past + r;
        const int sink_end = min(q_pos + 1, 128);
        const int col = int(lane) * 8;

        const size_t q_idx = size_t(stream * rows + r) * 24u + size_t(head);
        const Bf16x8 ql = *(const device Bf16x8*)(queries + q_idx * 256u + size_t(col));
        float qv[8];
        float ov[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            qv[i] = 0.0625f * float(ql.a[i]);
            qv[i + 4] = 0.0625f * float(ql.b[i]);
        }

        const device bfloat16_t* k_base = sk0;
        const device bfloat16_t* v_base = sv0;
        const int ks0 = params[5 + stream * 4 + 0];
        const int ks1 = params[5 + stream * 4 + 1];
        const int vs0 = params[5 + stream * 4 + 2];
        const int vs1 = params[5 + stream * 4 + 3];
        if (stream == 1) { k_base = sk1; v_base = sv1; }
        else if (stream == 2) { k_base = sk2; v_base = sv2; }
        else if (stream == 3) { k_base = sk3; v_base = sv3; }
        k_base += size_t(kv_head) * size_t(ks0) + size_t(col);
        v_base += size_t(kv_head) * size_t(vs0) + size_t(col);

        float m = -INFINITY;
        float l = 0.0f;
        for (int slot = 0; slot < sink_end; ++slot) {
            const Bf16x8 kl = *(const device Bf16x8*)(k_base + size_t(slot) * size_t(ks1));
            const Bf16x8 vl = *(const device Bf16x8*)(v_base + size_t(slot) * size_t(vs1));
            float sc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                sc += qv[i] * float(kl.a[i]) + qv[i + 4] * float(kl.b[i]);
            }
            sc = simd_sum(sc);
            const float next = max(m, sc);
            const float keep = isfinite(next) ? fast::exp(m - next) : 1.0f;
            const float add = isfinite(next) ? fast::exp(sc - next) : 0.0f;
            m = next;
            l = l * keep + add;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                ov[i] = ov[i] * keep + add * float(vl.a[i]);
                ov[i + 4] = ov[i + 4] * keep + add * float(vl.b[i]);
            }
        }

        if (lane == 0u) {
            sink_sum[q_idx] = l;
            sink_max[q_idx] = m;
        }
        device float* dst = sink_part + q_idx * 256u + size_t(col);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[i] = ov[i];
        }
        )metal",
        common_header, false);

    const int width = static_cast<int>(caches.size());
    const int total_rows = width * rows_per_lane;
    const int total_q = total_rows * query_heads;
    std::array<int32_t, 21> p_buf{};
    for (int n = 0; n < width; ++n) {
        p_buf[n] = pasts[n];
    }
    p_buf[4] = rows_per_lane;

    std::vector<Array> inputs{mx::contiguous(q, false, stream)};
    for (int n = 0; n < chunk_lanes; ++n) {
        const int idx = n < width ? n : 0;
        const auto& sk = *caches[idx]->sink_keys;
        const auto& sv = *caches[idx]->sink_values;
        inputs.push_back(sk);
        inputs.push_back(sv);
        p_buf[5 + n * 4 + 0] = static_cast<int32_t>(sk.strides()[0]);
        p_buf[5 + n * 4 + 1] = static_cast<int32_t>(sk.strides()[1]);
        p_buf[5 + n * 4 + 2] = static_cast<int32_t>(sv.strides()[0]);
        p_buf[5 + n * 4 + 3] = static_cast<int32_t>(sv.strides()[1]);
    }
    inputs.emplace_back(p_buf.data(), mx::Shape{21}, mx::int32);
    auto out = kernel(
        inputs,
        {{total_q, head_dim}, {total_q}, {total_q}},
        {mx::float32, mx::float32, mx::float32},
        {32, gqa_factor, width * kv_heads * rows_per_lane},
        {32, gqa_factor, 1},
        {}, std::nullopt, false, stream);
    return {std::move(out[0]), std::move(out[1]), std::move(out[2])};
}

// Pass 1 (rot4 zone [128, len)): Metal 4 INT8 NAX Split-K H=16 kernel for up to 4 lanes.
inline constexpr auto rot4_decode_partials_source = R"metal(
#if __METAL_VERSION__ >= 400
    #pragma clang fp reassociate(off)
    using namespace mpp::tensor_ops;
    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using ShI8 = metal::tensor<threadgroup int8_t, Extents, metal::tensor_inline>;
    using ShI32 = metal::tensor<threadgroup int32_t, Extents, metal::tensor_inline>;

    constexpr int H = 16;
    constexpr int BK = 32;
    constexpr int BD = 64;
    constexpr int QK_K = 64;
    constexpr int PAD_BK = 33;
    constexpr auto accumulate = matmul2d_descriptor::mode::multiply_accumulate;
    constexpr auto qk_desc = matmul2d_descriptor(H, BK, QK_K, false, true, false, accumulate);
    constexpr auto pv_desc = matmul2d_descriptor(H, BD, BK, false, false, false, accumulate);
    matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

    const int block = int(threadgroup_position_in_grid.x);
    const int z = int(threadgroup_position_in_grid.z);
    const int rows = params[5];
    const int active_rows = rows * 6;
    const int m_tiles = (active_rows + H - 1) / H;
    const int first_m = z % m_tiles;
    const int stream = z / (4 * m_tiles);
    const int kv_head = (z / m_tiles) % 4;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const int d_base = sg * BD;

    const int past = params[stream];
    const int blocks = params[4];
    const int total_len = past + rows;
    const int rot_len = max(0, total_len - 128);
    const int block_start = block * BLOCK_K;

    const int local_row = sg * 4 + int(lane >> 3);
    const int global_row = first_m * H + local_row;
    const bool row_active = global_row < active_rows;
    const int first_col = int(lane & 7u) * 4;
    const int mtp_row = global_row / 6;
    const int head = kv_head * 6 + (global_row % 6);
    const size_t part =
        (size_t(stream * rows + mtp_row) * 24u + size_t(head)) * size_t(blocks) + size_t(block);
    if (block_start >= rot_len) {
        if ((lane & 7u) == 0u && row_active) {
            sums[part] = 0.0f;
            maxs[part] = -INFINITY;
        }
        return;
    }
    const int block_count = min(BLOCK_K, rot_len - block_start);

    alignas(16) threadgroup int8_t kv_tg[4][BK][BD];
    threadgroup int32_t partial_scores[4][H][PAD_BK];
    alignas(16) threadgroup int8_t prob_i8[H][BK];
    threadgroup float ks_tg[BK];
    threadgroup float vs_tg[BK];
    threadgroup float alpha_sh[H];
    threadgroup float p_scale_sh[H];

    const float q_scale_row = row_active
        ? q_scales[size_t(stream * rows + mtp_row) * 24u + size_t(head)]
        : 0.0f;

    auto q_ct = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < q_ct.get_capacity(); ++e) {
        if (q_ct.is_valid_element(e)) {
            const auto xy = q_ct.get_multidimensional_index(e);
            const int row = first_m * H + int(xy[1]);
            const int d = int(xy[0]);
            if (row < active_rows) {
                const int r_idx = row / 6;
                const int h_idx = kv_head * 6 + (row % 6);
                q_ct[e] = q_i8[(size_t(stream * rows + r_idx) * 24u + size_t(h_idx)) * 256u + size_t(d_base + d)];
            } else {
                q_ct[e] = int8_t(0);
            }
        }
    }

    const device uchar* kp_base = kp0;
    const device half* ks_base = ks0;
    const device uchar* vp_base = vp0;
    const device half* vs_base = vs0;
    if (stream == 1) { kp_base = kp1; ks_base = ks1; vp_base = vp1; vs_base = vs1; }
    else if (stream == 2) { kp_base = kp2; ks_base = ks2; vp_base = vp2; vs_base = vs2; }
    else if (stream == 3) { kp_base = kp3; ks_base = ks3; vp_base = vp3; vs_base = vs3; }

    const int kp_s0 = params[6 + stream * 6 + 0];
    const int kp_s1 = params[6 + stream * 6 + 1];
    const int ks_s0 = params[6 + stream * 6 + 2];
    const int vp_s0 = params[6 + stream * 6 + 3];
    const int vp_s1 = params[6 + stream * 6 + 4];
    const int vs_s0 = params[6 + stream * 6 + 5];

    kp_base += size_t(kv_head) * size_t(kp_s0) + size_t(d_base / 2);
    ks_base += size_t(kv_head) * size_t(ks_s0);
    vp_base += size_t(kv_head) * size_t(vp_s0) + size_t(d_base / 2);
    vs_base += size_t(kv_head) * size_t(vs_s0);

    auto s_acc = qk_op.template get_destination_cooperative_tensor<ShI8, ShI8, int32_t>();
    auto o_i32 = pv_op.template get_destination_cooperative_tensor<ShI8, ShI8, int32_t>();
    constexpr uint16_t o_cap = 64;
    float o_acc[o_cap];
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < o_i32.get_capacity(); ++e) {
        o_acc[e] = 0.0f;
    }

    float m_row = -INFINITY;
    float l_row = 0.0f;
    ShI8 k_view(&kv_tg[sg][0][0], Extents(QK_K, BK), Strides{1, BD});
    ShI8 v_view(&kv_tg[sg][0][0], Extents(BD, BK), Strides{1, BD});
    ShI8 p_view(&prob_i8[0][0], Extents(BK, H), Strides{1, BK});
    ShI32 own_scores(&partial_scores[sg][0][0], Extents(BK, H), Strides{1, PAD_BK});

    const int u4 = int(lane & 7u);
    const int t_lane = int(lane >> 3);

    for (int tile_off = 0; tile_off < block_count; tile_off += BK) {
        const int tile_start = block_start + tile_off;
        const int tc = min(BK, block_count - tile_off);

        // Unpack K tile into per-SG threadgroup buffer and zero-pad tail rows.
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int t = t_lane + s * 4;
            if (t < tc) {
                const uchar4 p = *(const device uchar4*)(kp_base + size_t(tile_start + t) * size_t(kp_s1) + size_t(u4) * 4u);
                const char4 lo = char4(uchar4(p << 4)) >> 4;
                const char4 hi = char4(p) >> 4;
                *(threadgroup char4*)(&kv_tg[sg][t][u4 * 8]) = lo;
                *(threadgroup char4*)(&kv_tg[sg][t][u4 * 8 + 4]) = hi;
            } else {
                *(threadgroup char4*)(&kv_tg[sg][t][u4 * 8]) = char4(0);
                *(threadgroup char4*)(&kv_tg[sg][t][u4 * 8 + 4]) = char4(0);
            }
        }
        if (sg == 0) {
            ks_tg[lane] = int(lane) < tc ? float(ks_base[tile_start + int(lane)]) : 0.0f;
            vs_tg[lane] = int(lane) < tc ? float(vs_base[tile_start + int(lane)]) : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < s_acc.get_capacity(); ++e) s_acc[e] = 0;
        qk_op.run(q_ct, k_view, s_acc);
        s_acc.store(own_scores);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float logits[4];
        bool valids[4];
        float next = m_row;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = first_col + j;
            const int slot = 128 + tile_start + t;
            const bool valid = row_active && t < tc && slot <= past + mtp_row;
            valids[j] = valid;
            const int32_t s_i32 = (partial_scores[0][local_row][t] + partial_scores[1][local_row][t]) +
                                  (partial_scores[2][local_row][t] + partial_scores[3][local_row][t]);
            logits[j] = valid ? (float(s_i32) * q_scale_row * ks_tg[t] * 0.0625f) : -INFINITY;
            next = max(next, logits[j]);
        }
        next = max(next, simd_shuffle_xor(next, ushort(4)));
        next = max(next, simd_shuffle_xor(next, ushort(1)));
        next = max(next, simd_shuffle_xor(next, ushort(2)));

        const float keep = isfinite(next) ? fast::exp(m_row - next) : 1.0f;
        if ((lane & 7u) == 0u) alpha_sh[local_row] = keep;
        m_row = next;

        float weights[4];
        float pv_w[4];
        float max_pv = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = first_col + j;
            weights[j] = (valids[j] && isfinite(m_row)) ? fast::exp(logits[j] - m_row) : 0.0f;
            pv_w[j] = weights[j] * vs_tg[t];
            max_pv = max(max_pv, pv_w[j]);
        }
        max_pv = max(max_pv, simd_shuffle_xor(max_pv, ushort(4)));
        max_pv = max(max_pv, simd_shuffle_xor(max_pv, ushort(1)));
        max_pv = max(max_pv, simd_shuffle_xor(max_pv, ushort(2)));

        const float p_scale = max_pv > 0.0f ? (max_pv / 127.0f) : 0.0f;
        const float inv_ps = p_scale > 0.0f ? (1.0f / p_scale) : 0.0f;
        if ((lane & 7u) == 0u) p_scale_sh[local_row] = p_scale;

        char4 pb4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            pb4[j] = valids[j] ? char(clamp(int(rint(pv_w[j] * inv_ps)), 0, 127)) : char(0);
        }
        *(threadgroup char4*)(&prob_i8[local_row][first_col]) = pb4;

        float mass = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) mass += weights[j];
        #pragma unroll
        for (int j = 0; j < 4; ++j) mass += simd_shuffle_xor(weights[j], ushort(4));
        mass += simd_shuffle_xor(mass, ushort(1));
        l_row = l_row * keep + mass + simd_shuffle_xor(mass, ushort(2));

        // Unpack V tile into the same per-SG threadgroup buffer and zero-pad tail rows.
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int t = t_lane + s * 4;
            if (t < tc) {
                const uchar4 p = *(const device uchar4*)(vp_base + size_t(tile_start + t) * size_t(vp_s1) + size_t(u4) * 4u);
                const char4 lo = char4(uchar4(p << 4)) >> 4;
                const char4 hi = char4(p) >> 4;
                *(threadgroup char4*)(&kv_tg[sg][t][u4 * 8]) = lo;
                *(threadgroup char4*)(&kv_tg[sg][t][u4 * 8 + 4]) = hi;
            } else {
                *(threadgroup char4*)(&kv_tg[sg][t][u4 * 8]) = char4(0);
                *(threadgroup char4*)(&kv_tg[sg][t][u4 * 8 + 4]) = char4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < o_i32.get_capacity(); ++e) o_i32[e] = 0;
        pv_op.run(p_view, v_view, o_i32);

        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < o_i32.get_capacity(); ++e) {
            if (o_i32.is_valid_element(e)) {
                const int r = int(o_i32.get_multidimensional_index(e)[1]);
                o_acc[e] = o_acc[e] * alpha_sh[r] + float(o_i32[e]) * p_scale_sh[r];
            }
        }
    }

    if ((lane & 7u) == 0u && row_active) {
        sums[part] = l_row;
        maxs[part] = m_row;
    }
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < o_i32.get_capacity(); ++e) {
        if (o_i32.is_valid_element(e)) {
            const auto xy = o_i32.get_multidimensional_index(e);
            const int row = first_m * H + int(xy[1]);
            if (row < active_rows) {
                const int r_idx = row / 6;
                const int h_idx = kv_head * 6 + (row % 6);
                const size_t dst_part =
                    (size_t(stream * rows + r_idx) * 24u + size_t(h_idx)) * size_t(blocks) + size_t(block);
                partials[dst_part * 256u + size_t(d_base + int(xy[0]))] = bfloat(o_acc[e]);
            }
        }
    }
#endif
)metal";

// Pass 2: reduce rot4 Split-K partials, apply 1-SG inverse H_256 in registers,
// merge unrotated sink partial, normalize, and fuse sigmoid(gate).
inline constexpr auto rot4_decode_reduce_source = R"metal(
    #pragma clang fp reassociate(off)
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int EPT = 8;
    thread float o[EPT] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    threadgroup float outputs[BN * BD];
    threadgroup float rot_vec[256];

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const size_t q_offset = threadgroup_position_in_grid.x;
    const int blocks = params[0];

    const float s_sum = sink_sum[q_offset];
    const float s_max = sink_max[q_offset];

    const device bfloat16_t* pp_base = partials + q_offset * size_t(blocks) * 256u;
    const device float* sp = sums + q_offset * size_t(blocks);
    const device float* mp = maxs + q_offset * size_t(blocks);

    float max_score = s_sum > 0.f ? s_max : -INFINITY;
    for (int b = int(simd_lid); b < blocks; b += BN) {
        if (sp[b] > 0.f) {
            max_score = max(max_score, mp[b]);
        }
    }
    max_score = simd_max(max_score);

    float sum_exp = 0.f;
    for (int b = int(simd_lid); b < blocks; b += BN) {
        if (sp[b] > 0.f) {
            sum_exp += fast::exp(mp[b] - max_score) * sp[b];
        }
    }
    sum_exp = simd_sum(sum_exp);
    const float sink_factor = (s_sum > 0.f && isfinite(max_score)) ? fast::exp(s_max - max_score) : 0.f;
    sum_exp += sink_factor * s_sum;

    for (int b = int(simd_gid); b < blocks; b += BN) {
        if (sp[b] > 0.f) {
            const float factor = fast::exp(mp[b] - max_score);
            const Bf16x8 pl = *(const device Bf16x8*)(pp_base + size_t(b) * 256u + size_t(simd_lid) * EPT);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                o[i] += factor * float(pl.a[i]);
                o[i + 4] += factor * float(pl.b[i]);
            }
        }
    }

    for (int i = 0; i < EPT; ++i) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0u) {
        const size_t base = size_t(simd_gid) * 8u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            rot_vec[base + size_t(i)] = o[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0u) {
        const size_t d = size_t(simd_lid) * 8u;
        float rv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            rv[i] = rot_vec[d + size_t(i)];
        }
        fwht256_norm_1sg(rv, simd_lid);

        const device float* sp_vec = sink_part + q_offset * 256u + d;
        const float inv_sum = sum_exp > 0.f ? (1.0f / sum_exp) : 0.f;

        const size_t row = q_offset / 24u;
        const size_t head = q_offset % 24u;
        const size_t qg_off = (row * 24u + head) * 512u + 256u + d;
        const device packed_bfloat4* gate = (const device packed_bfloat4*)(qg + qg_off);
        const Bf16x8 gl = {vec<bfloat16_t, 4>(gate[0]), vec<bfloat16_t, 4>(gate[1])};
        vec<bfloat16_t, 4> r0;
        vec<bfloat16_t, 4> r1;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float v0 = (rv[i] + sink_factor * sp_vec[i]) * inv_sum;
            const float v1 = (rv[i + 4] + sink_factor * sp_vec[i + 4]) * inv_sum;
            r0[i] = apply_bf16_sigmoid_gate(v0, gl.a[i]);
            r1[i] = apply_bf16_sigmoid_gate(v1, gl.b[i]);
        }
        *(device Bf16x8*)(out + row * 6144u + head * 256u + d) = {r0, r1};
    }
)metal";

// Sink-only gated reduce when all lanes have length <= 128.
inline Array finish_sink_only_gated(const Array& sink_part, const Array& sink_sum,
                                    const Array& qg, int total_rows,
                                    mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_qwen27_rot4_sink_only_gate",
        {"sink_part", "sink_sum", "qg"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off)
        const uint lane = thread_index_in_simdgroup;
        const size_t q_offset = threadgroup_position_in_grid.x;
        const size_t d = size_t(lane) * 8u;
        const float l = sink_sum[q_offset];
        const float inv_l = l > 0.f ? (1.0f / l) : 0.f;
        const device float* sp = sink_part + q_offset * 256u + d;

        const size_t row = q_offset / 24u;
        const size_t head = q_offset % 24u;
        const size_t qg_off = (row * 24u + head) * 512u + 256u + d;
        const device packed_bfloat4* gate = (const device packed_bfloat4*)(qg + qg_off);
        const Bf16x8 gl = {vec<bfloat16_t, 4>(gate[0]), vec<bfloat16_t, 4>(gate[1])};
        vec<bfloat16_t, 4> r0;
        vec<bfloat16_t, 4> r1;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            r0[i] = apply_bf16_sigmoid_gate(sp[i] * inv_l, gl.a[i]);
            r1[i] = apply_bf16_sigmoid_gate(sp[i + 4] * inv_l, gl.b[i]);
        }
        *(device Bf16x8*)(out + row * 6144u + head * 256u + d) = {r0, r1};
        )metal",
        common_header, true);

    const int total_q = total_rows * query_heads;
    return kernel(
        {sink_part, sink_sum, mx::contiguous(qg, false, stream)},
        {{total_rows, query_width}}, {mx::bfloat16},
        {32 * total_q, 1, 1}, {32, 1, 1},
        {}, std::nullopt, false, stream)[0];
}

// Launch Split-K H=16 INT8 NAX decode for a chunk of 1..4 lanes.
inline Array launch_decode_nax_chunk(const Array& q, const Array& qg,
                                     std::span<const Cache* const> caches,
                                     std::span<const int> pasts, int rows_per_lane,
                                     mx::StreamOrDevice stream = {}) {
    const int width = static_cast<int>(caches.size());
    const int total_rows = width * rows_per_lane;
    const int total_q = total_rows * query_heads;
    int max_len = 0;
    for (int n = 0; n < width; ++n) {
        max_len = std::max(max_len, pasts[n] + rows_per_lane);
    }

    auto [sink_part, sink_sum, sink_max] = launch_sink_partials_chunk(
        q, caches, pasts, rows_per_lane, stream);
    if (max_len <= kSinkTokens) {
        return finish_sink_only_gated(sink_part, sink_sum, qg, total_rows, stream);
    }

    const int max_rot = max_len - kSinkTokens;
    const int blocks = std::max(1, (max_rot + nax_block_k - 1) / nax_block_k);
    const int m_tiles = (rows_per_lane * gqa_factor + 15) / 16;

    auto [q_i8, q_scales] = prep_queries_rot4(q, stream);

    static const auto pass1 = vf::metal_kernel(
        "vf_qwen27_rot4_decode_partials",
        {"q_i8", "q_scales",
         "kp0", "ks0", "vp0", "vs0",
         "kp1", "ks1", "vp1", "vs1",
         "kp2", "ks2", "vp2", "vs2",
         "kp3", "ks3", "vp3", "vs3",
         "params"},
        {"partials", "sums", "maxs"},
        rot4_decode_partials_source, nax_header, false);

    static const auto pass2 = vf::metal_kernel(
        "vf_qwen27_rot4_decode_reduce",
        {"sink_part", "sink_sum", "sink_max", "partials", "sums", "maxs", "qg", "params"},
        {"out"},
        rot4_decode_reduce_source, common_header, true);

    // Find a valid rot4 cache to pad lanes that are still <= 128 tokens.
    int fallback_idx = 0;
    for (int n = 0; n < width; ++n) {
        if (caches[n]->k_packed.has_value()) {
            fallback_idx = n;
            break;
        }
    }

    std::array<int32_t, 30> p_buf{};
    for (int n = 0; n < width; ++n) {
        p_buf[n] = pasts[n];
    }
    p_buf[4] = blocks;
    p_buf[5] = rows_per_lane;

    std::vector<Array> inputs{q_i8, q_scales};
    inputs.reserve(19);
    for (int n = 0; n < chunk_lanes; ++n) {
        const int idx = (n < width && caches[n]->k_packed.has_value()) ? n : fallback_idx;
        const auto& kp = *caches[idx]->k_packed;
        const auto& ks = *caches[idx]->k_scale;
        const auto& vp = *caches[idx]->v_packed;
        const auto& vs = *caches[idx]->v_scale;
        inputs.push_back(kp);
        inputs.push_back(ks);
        inputs.push_back(vp);
        inputs.push_back(vs);
        p_buf[6 + n * 6 + 0] = static_cast<int32_t>(kp.strides()[0]);
        p_buf[6 + n * 6 + 1] = static_cast<int32_t>(kp.strides()[1]);
        p_buf[6 + n * 6 + 2] = static_cast<int32_t>(ks.strides()[0]);
        p_buf[6 + n * 6 + 3] = static_cast<int32_t>(vp.strides()[0]);
        p_buf[6 + n * 6 + 4] = static_cast<int32_t>(vp.strides()[1]);
        p_buf[6 + n * 6 + 5] = static_cast<int32_t>(vs.strides()[0]);
    }
    inputs.emplace_back(p_buf.data(), mx::Shape{30}, mx::int32);

    auto partial = pass1(
        inputs,
        {{total_q, blocks, head_dim}, {total_q, blocks}, {total_q, blocks}},
        {mx::bfloat16, mx::float32, mx::float32},
        {128 * blocks, 1, width * kv_heads * m_tiles},
        {128, 1, 1},
        {{"BLOCK_K", nax_block_k}}, std::nullopt, false, stream);

    const Array r_params({blocks}, mx::int32);
    return pass2(
        {sink_part, sink_sum, sink_max,
         partial[0], partial[1], partial[2],
         mx::contiguous(qg, false, stream), r_params},
        {{total_rows, query_width}}, {mx::bfloat16},
        {1024 * total_q, 1, 1}, {1024, 1, 1},
        {}, std::nullopt, false, stream)[0];
}

// Zero-transient-memory prefill NAX kernel (BQ=16, 4 SGs Split-D, fused sink + rot4 + causal + gate).
inline constexpr auto rot4_prefill_sdpa_source = R"metal(
#if __METAL_VERSION__ >= 400
    #pragma clang fp reassociate(off)
    using namespace mpp::tensor_ops;
    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using ShBf = metal::tensor<threadgroup bfloat, Extents, metal::tensor_inline>;
    using ShI8 = metal::tensor<threadgroup int8_t, Extents, metal::tensor_inline>;
    using ShFloat = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;
    using ShI32 = metal::tensor<threadgroup int32_t, Extents, metal::tensor_inline>;

    constexpr int BQ = 16;
    constexpr int BK = 32;
    constexpr int BD = 64;
    constexpr int PAD_BK = 33;
    constexpr auto accumulate = matmul2d_descriptor::mode::multiply_accumulate;
    constexpr auto qk_bf_desc = matmul2d_descriptor(BQ, BK, BD, false, true, false, accumulate);
    constexpr auto pv_bf_desc = matmul2d_descriptor(BQ, BD, BK, false, false, false, accumulate);
    constexpr auto qk_i8_desc = matmul2d_descriptor(BQ, BK, BD, false, true, false, accumulate);
    constexpr auto pv_i8_desc = matmul2d_descriptor(BQ, BD, BK, false, false, false, accumulate);

    matmul2d<qk_bf_desc, metal::execution_simdgroup> qk_bf_op;
    matmul2d<pv_bf_desc, metal::execution_simdgroup> pv_bf_op;
    matmul2d<qk_i8_desc, metal::execution_simdgroup> qk_i8_op;
    matmul2d<pv_i8_desc, metal::execution_simdgroup> pv_i8_op;

    const int q_block = int(threadgroup_position_in_grid.x);
    const int head = int(threadgroup_position_in_grid.y);
    const int kv_head = head / 6;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const int d_base = sg * BD;

    const int rows = params[0];
    const int past = params[1];
    const int end_len = params[2];
    const int q_start = q_block * BQ;
    if (q_start >= rows) return;
    const int q_count = min(BQ, rows - q_start);
    const int q_pos_max = past + q_start + q_count - 1;

    const int sk_s0 = params[3];
    const int sk_s1 = params[4];
    const int sv_s0 = params[5];
    const int sv_s1 = params[6];
    const int kp_s0 = params[7];
    const int kp_s1 = params[8];
    const int ks_s0 = params[9];
    const int vp_s0 = params[10];
    const int vp_s1 = params[11];
    const int vs_s0 = params[12];

    threadgroup union {
        bfloat sink_bf[4][BK][BD];
        int8_t rot_i8[4][BK][BD];
        float rot_out[BQ][256];
    } scratch;
    threadgroup union {
        float f32[4][BQ][PAD_BK];
        int32_t i32[4][BQ][PAD_BK];
    } pscores;
    threadgroup union {
        bfloat bf[BQ][BK];
        int8_t i8[BQ][BK];
    } prob_tg;
    threadgroup float ks_tg[BK];
    threadgroup float vs_tg[BK];
    threadgroup float alpha_sh[BQ];
    threadgroup float p_scale_sh[BQ];
    threadgroup float m_sink_sh[BQ];
    threadgroup float l_sink_sh[BQ];
    threadgroup float m_rot_sh[BQ];
    threadgroup float l_rot_sh[BQ];

    const int local_row = sg * 4 + int(lane >> 3);
    const bool row_active = local_row < q_count;
    const int q_pos = past + q_start + local_row;
    const int first_col = int(lane & 7u) * 4;
    const int u4 = int(lane & 7u);
    const int t_lane = int(lane >> 3);

    // Loop 1: Sink prefix [0, min(end_len, min(128, q_pos_max + 1))).
    const int sink_limit = min(min(end_len, 128), q_pos_max + 1);
    auto q_bf_ct = qk_bf_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < q_bf_ct.get_capacity(); ++e) {
        if (q_bf_ct.is_valid_element(e)) {
            const auto xy = q_bf_ct.get_multidimensional_index(e);
            const int r = int(xy[1]);
            const int d = int(xy[0]);
            if (r < q_count) {
                q_bf_ct[e] = q_bf[(size_t(q_start + r) * 24u + size_t(head)) * 256u + size_t(d_base + d)];
            } else {
                q_bf_ct[e] = bfloat(0.0f);
            }
        }
    }

    auto s_bf_acc = qk_bf_op.template get_destination_cooperative_tensor<ShBf, ShBf, float>();
    auto o_sink_acc = pv_bf_op.template get_destination_cooperative_tensor<ShBf, ShBf, float>();
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < o_sink_acc.get_capacity(); ++e) o_sink_acc[e] = 0.0f;

    ShBf k_bf_view(&scratch.sink_bf[sg][0][0], Extents(BD, BK), Strides{1, BD});
    ShBf v_bf_view(&scratch.sink_bf[sg][0][0], Extents(BD, BK), Strides{1, BD});
    ShBf p_bf_view(&prob_tg.bf[0][0], Extents(BK, BQ), Strides{1, BK});
    ShFloat own_fscores(&pscores.f32[sg][0][0], Extents(BK, BQ), Strides{1, PAD_BK});

    const device bfloat* sk_base = sink_k + size_t(kv_head) * size_t(sk_s0) + size_t(d_base);
    const device bfloat* sv_base = sink_v + size_t(kv_head) * size_t(sv_s0) + size_t(d_base);

    float m_sink = -INFINITY;
    float l_sink = 0.0f;

    for (int t0 = 0; t0 < sink_limit; t0 += BK) {
        const int tc = min(BK, sink_limit - t0);
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int t = t_lane + s * 4;
            if (t < tc) {
                const Bf16x8 v8 = *(const device Bf16x8*)(sk_base + size_t(t0 + t) * size_t(sk_s1) + size_t(u4) * 8u);
                *(threadgroup Bf16x8*)(&scratch.sink_bf[sg][t][u4 * 8]) = v8;
            } else {
                *(threadgroup vec<bfloat16_t, 4>*)(&scratch.sink_bf[sg][t][u4 * 8]) = vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                *(threadgroup vec<bfloat16_t, 4>*)(&scratch.sink_bf[sg][t][u4 * 8 + 4]) = vec<bfloat16_t, 4>(bfloat16_t(0.0f));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < s_bf_acc.get_capacity(); ++e) s_bf_acc[e] = 0.0f;
        qk_bf_op.run(q_bf_ct, k_bf_view, s_bf_acc);
        s_bf_acc.store(own_fscores);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float logits[4];
        float next = m_sink;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = first_col + j;
            const int slot = t0 + t;
            const bool valid = row_active && t < tc && slot <= q_pos;
            const float s = (pscores.f32[0][local_row][t] + pscores.f32[1][local_row][t]) +
                            (pscores.f32[2][local_row][t] + pscores.f32[3][local_row][t]);
            logits[j] = valid ? (s * 0.0625f) : -INFINITY;
            next = max(next, logits[j]);
        }
        next = max(next, simd_shuffle_xor(next, ushort(4)));
        next = max(next, simd_shuffle_xor(next, ushort(1)));
        next = max(next, simd_shuffle_xor(next, ushort(2)));

        const float keep = isfinite(next) ? fast::exp(m_sink - next) : 1.0f;
        if ((lane & 7u) == 0u) alpha_sh[local_row] = keep;
        m_sink = next;

        float weights[4];
        bfloat4 pb4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            weights[j] = isfinite(m_sink) ? fast::exp(logits[j] - m_sink) : 0.0f;
            pb4[j] = bfloat(weights[j]);
        }
        *(threadgroup bfloat4*)(&prob_tg.bf[local_row][first_col]) = pb4;

        float mass = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) mass += weights[j];
        #pragma unroll
        for (int j = 0; j < 4; ++j) mass += simd_shuffle_xor(weights[j], ushort(4));
        mass += simd_shuffle_xor(mass, ushort(1));
        l_sink = l_sink * keep + mass + simd_shuffle_xor(mass, ushort(2));

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int t = t_lane + s * 4;
            if (t < tc) {
                const Bf16x8 v8 = *(const device Bf16x8*)(sv_base + size_t(t0 + t) * size_t(sv_s1) + size_t(u4) * 8u);
                *(threadgroup Bf16x8*)(&scratch.sink_bf[sg][t][u4 * 8]) = v8;
            } else {
                *(threadgroup vec<bfloat16_t, 4>*)(&scratch.sink_bf[sg][t][u4 * 8]) = vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                *(threadgroup vec<bfloat16_t, 4>*)(&scratch.sink_bf[sg][t][u4 * 8 + 4]) = vec<bfloat16_t, 4>(bfloat16_t(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < o_sink_acc.get_capacity(); ++e) {
            if (o_sink_acc.is_valid_element(e)) {
                o_sink_acc[e] *= alpha_sh[o_sink_acc.get_multidimensional_index(e)[1]];
            }
        }
        pv_bf_op.run(p_bf_view, v_bf_view, o_sink_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if ((lane & 7u) == 0u) {
        m_sink_sh[local_row] = m_sink;
        l_sink_sh[local_row] = l_sink;
    }

    // Loop 2: Rotated 4-bit zone [128, min(end_len, q_pos_max + 1)).
    const int rot_limit = max(0, min(end_len, q_pos_max + 1) - 128);
    auto o_i32 = pv_i8_op.template get_destination_cooperative_tensor<ShI8, ShI8, int32_t>();
    constexpr uint16_t o_cap = 64;
    float o_rot_acc[o_cap];
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < o_i32.get_capacity(); ++e) o_rot_acc[e] = 0.0f;

    float m_rot = -INFINITY;
    float l_rot = 0.0f;

    if (rot_limit > 0) {
        const float q_scale_row = row_active
            ? q_scales[size_t(q_start + local_row) * 24u + size_t(head)]
            : 0.0f;

        auto q_i8_ct = qk_i8_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < q_i8_ct.get_capacity(); ++e) {
            if (q_i8_ct.is_valid_element(e)) {
                const auto xy = q_i8_ct.get_multidimensional_index(e);
                const int r = int(xy[1]);
                const int d = int(xy[0]);
                if (r < q_count) {
                    q_i8_ct[e] = q_i8[(size_t(q_start + r) * 24u + size_t(head)) * 256u + size_t(d_base + d)];
                } else {
                    q_i8_ct[e] = int8_t(0);
                }
            }
        }

        auto s_i32_acc = qk_i8_op.template get_destination_cooperative_tensor<ShI8, ShI8, int32_t>();
        ShI8 k_i8_view(&scratch.rot_i8[sg][0][0], Extents(BD, BK), Strides{1, BD});
        ShI8 v_i8_view(&scratch.rot_i8[sg][0][0], Extents(BD, BK), Strides{1, BD});
        ShI8 p_i8_view(&prob_tg.i8[0][0], Extents(BK, BQ), Strides{1, BK});
        ShI32 own_iscores(&pscores.i32[sg][0][0], Extents(BK, BQ), Strides{1, PAD_BK});

        const device uchar* kp_base = k_packed + size_t(kv_head) * size_t(kp_s0) + size_t(d_base / 2);
        const device half* ks_base = k_scale + size_t(kv_head) * size_t(ks_s0);
        const device uchar* vp_base = v_packed + size_t(kv_head) * size_t(vp_s0) + size_t(d_base / 2);
        const device half* vs_base = v_scale + size_t(kv_head) * size_t(vs_s0);

        for (int t0 = 0; t0 < rot_limit; t0 += BK) {
            const int tc = min(BK, rot_limit - t0);
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int t = t_lane + s * 4;
                if (t < tc) {
                    const uchar4 p = *(const device uchar4*)(kp_base + size_t(t0 + t) * size_t(kp_s1) + size_t(u4) * 4u);
                    const char4 lo = char4(uchar4(p << 4)) >> 4;
                    const char4 hi = char4(p) >> 4;
                    *(threadgroup char4*)(&scratch.rot_i8[sg][t][u4 * 8]) = lo;
                    *(threadgroup char4*)(&scratch.rot_i8[sg][t][u4 * 8 + 4]) = hi;
                } else {
                    *(threadgroup char4*)(&scratch.rot_i8[sg][t][u4 * 8]) = char4(0);
                    *(threadgroup char4*)(&scratch.rot_i8[sg][t][u4 * 8 + 4]) = char4(0);
                }
            }
            if (sg == 0) {
                ks_tg[lane] = int(lane) < tc ? float(ks_base[t0 + int(lane)]) : 0.0f;
                vs_tg[lane] = int(lane) < tc ? float(vs_base[t0 + int(lane)]) : 0.0f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint16_t e = 0; e < s_i32_acc.get_capacity(); ++e) s_i32_acc[e] = 0;
            qk_i8_op.run(q_i8_ct, k_i8_view, s_i32_acc);
            s_i32_acc.store(own_iscores);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float logits[4];
            bool valids[4];
            float next = m_rot;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = first_col + j;
                const int slot = 128 + t0 + t;
                const bool valid = row_active && t < tc && slot <= q_pos;
                valids[j] = valid;
                const int32_t s_i32 = (pscores.i32[0][local_row][t] + pscores.i32[1][local_row][t]) +
                                      (pscores.i32[2][local_row][t] + pscores.i32[3][local_row][t]);
                logits[j] = valid ? (float(s_i32) * q_scale_row * ks_tg[t] * 0.0625f) : -INFINITY;
                next = max(next, logits[j]);
            }
            next = max(next, simd_shuffle_xor(next, ushort(4)));
            next = max(next, simd_shuffle_xor(next, ushort(1)));
            next = max(next, simd_shuffle_xor(next, ushort(2)));

            const float keep = isfinite(next) ? fast::exp(m_rot - next) : 1.0f;
            if ((lane & 7u) == 0u) alpha_sh[local_row] = keep;
            m_rot = next;

            float weights[4];
            float pv_w[4];
            float max_pv = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = first_col + j;
                weights[j] = (valids[j] && isfinite(m_rot)) ? fast::exp(logits[j] - m_rot) : 0.0f;
                pv_w[j] = weights[j] * vs_tg[t];
                max_pv = max(max_pv, pv_w[j]);
            }
            max_pv = max(max_pv, simd_shuffle_xor(max_pv, ushort(4)));
            max_pv = max(max_pv, simd_shuffle_xor(max_pv, ushort(1)));
            max_pv = max(max_pv, simd_shuffle_xor(max_pv, ushort(2)));

            const float p_scale = max_pv > 0.0f ? (max_pv / 127.0f) : 0.0f;
            const float inv_ps = p_scale > 0.0f ? (1.0f / p_scale) : 0.0f;
            if ((lane & 7u) == 0u) p_scale_sh[local_row] = p_scale;

            char4 pb4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                pb4[j] = valids[j] ? char(clamp(int(rint(pv_w[j] * inv_ps)), 0, 127)) : char(0);
            }
            *(threadgroup char4*)(&prob_tg.i8[local_row][first_col]) = pb4;

            float mass = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) mass += weights[j];
            #pragma unroll
            for (int j = 0; j < 4; ++j) mass += simd_shuffle_xor(weights[j], ushort(4));
            mass += simd_shuffle_xor(mass, ushort(1));
            l_rot = l_rot * keep + mass + simd_shuffle_xor(mass, ushort(2));

            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int t = t_lane + s * 4;
                if (t < tc) {
                    const uchar4 p = *(const device uchar4*)(vp_base + size_t(t0 + t) * size_t(vp_s1) + size_t(u4) * 4u);
                    const char4 lo = char4(uchar4(p << 4)) >> 4;
                    const char4 hi = char4(p) >> 4;
                    *(threadgroup char4*)(&scratch.rot_i8[sg][t][u4 * 8]) = lo;
                    *(threadgroup char4*)(&scratch.rot_i8[sg][t][u4 * 8 + 4]) = hi;
                } else {
                    *(threadgroup char4*)(&scratch.rot_i8[sg][t][u4 * 8]) = char4(0);
                    *(threadgroup char4*)(&scratch.rot_i8[sg][t][u4 * 8 + 4]) = char4(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint16_t e = 0; e < o_i32.get_capacity(); ++e) o_i32[e] = 0;
            pv_i8_op.run(p_i8_view, v_i8_view, o_i32);

            #pragma clang loop unroll(full)
            for (uint16_t e = 0; e < o_i32.get_capacity(); ++e) {
                if (o_i32.is_valid_element(e)) {
                    const int r = int(o_i32.get_multidimensional_index(e)[1]);
                    o_rot_acc[e] = o_rot_acc[e] * alpha_sh[r] + float(o_i32[e]) * p_scale_sh[r];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if ((lane & 7u) == 0u) {
        m_rot_sh[local_row] = m_rot;
        l_rot_sh[local_row] = l_rot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Epilogue: inverse H_256 on o_rot_acc via scratch.rot_out, merge with o_sink_acc, and gate.
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < o_i32.get_capacity(); ++e) {
        if (o_i32.is_valid_element(e)) {
            const auto xy = o_i32.get_multidimensional_index(e);
            scratch.rot_out[int(xy[1])][d_base + int(xy[0])] = o_rot_acc[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each SG inverse-rotates 4 rows of BQ=16 in registers.
    for (int r = sg; r < q_count; r += 4) {
        const int d = int(lane) * 8;
        float rv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            rv[i] = scratch.rot_out[r][d + i];
        }
        fwht256_norm_1sg(rv, lane);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            scratch.rot_out[r][d + i] = rv[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < o_sink_acc.get_capacity(); ++e) {
        if (o_sink_acc.is_valid_element(e)) {
            const auto xy = o_sink_acc.get_multidimensional_index(e);
            const int r = int(xy[1]);
            const int d = d_base + int(xy[0]);
            if (r < q_count) {
                const float ms = m_sink_sh[r];
                const float ls = l_sink_sh[r];
                const float mr = m_rot_sh[r];
                const float lr = l_rot_sh[r];
                const float mg = max(ls > 0.f ? ms : -INFINITY, lr > 0.f ? mr : -INFINITY);
                const float as = (ls > 0.f && isfinite(mg)) ? fast::exp(ms - mg) : 0.f;
                const float ar = (lr > 0.f && isfinite(mg)) ? fast::exp(mr - mg) : 0.f;
                const float lg = ls * as + lr * ar;
                const float inv_l = lg > 0.f ? (1.0f / lg) : 0.f;
                const float val = (as * o_sink_acc[e] + ar * scratch.rot_out[r][d]) * inv_l;

                const size_t qg_off = (size_t(q_start + r) * 24u + size_t(head)) * 512u + 256u + size_t(d);
                const bfloat16_t g = qg[qg_off];
                out[size_t(q_start + r) * 6144u + size_t(head) * 256u + size_t(d)] =
                    apply_bf16_sigmoid_gate(val, g);
            }
        }
    }
#endif
)metal";

inline Array attend_gated_prefill(const Array& q, const Array& qg, const Cache& rot4,
                                  int past, mx::StreamOrDevice stream = {}) {
    const int rows = q.shape(0);
    const int end = past + rows;
    if (!nax_available() || q.dtype() != mx::bfloat16 || qg.dtype() != mx::bfloat16) {
        return attend_gated_replay_exact(q, qg, rot4, past, stream);
    }
    if (end <= kSinkTokens) {
        auto k = mx::slice(*rot4.sink_keys, {0, 0, 0}, {kv_heads, end, head_dim}, stream);
        auto v = mx::slice(*rot4.sink_values, {0, 0, 0}, {kv_heads, end, head_dim}, stream);
        const int padding = (32 - (end % 32)) % 32;
        if (rows > 8 && padding > 0) {
            // MLX fused SDPA can read a full 32-row tile past `end`. Back `k` and `v`
            // with explicit zero padding so zero attention weights never multiply NaN.
            auto zeros = mx::zeros({kv_heads, padding, head_dim}, v.dtype(), stream);
            auto k_pad = mx::concatenate({k, zeros}, 1, stream);
            auto v_pad = mx::concatenate({v, zeros}, 1, stream);
            k = mx::slice(k_pad, {0, 0, 0}, {kv_heads, end, head_dim}, stream);
            v = mx::slice(v_pad, {0, 0, 0}, {kv_heads, end, head_dim}, stream);
        }
        const bool short_fused_available = rows <= 32 / gqa_factor || end >= 128;
        const bool force_fused = rows > 1 && mx::default_device() == mx::Device::gpu &&
            (rows > 8 || short_fused_available);
        auto attended = mx::fast::scaled_dot_product_attention(
            mx::expand_dims(mx::transpose(q, {1, 0, 2}, stream), 0, stream),
            mx::expand_dims(k, 0, stream),
            mx::expand_dims(v, 0, stream),
            1.0f / 16.0f, -1, rows == 1 ? "" : "causal",
            {}, {}, force_fused, stream);
        auto blhd = mx::reshape(mx::transpose(attended, {0, 2, 1, 3}, stream),
                                {rows, query_heads, head_dim}, stream);
        auto gate = mx::slice(mx::reshape(qg, {rows, query_heads, 2 * head_dim}, stream),
                              {0, 0, head_dim}, {rows, query_heads, 2 * head_dim}, stream);
        return mx::reshape(blhd * mx::sigmoid(gate, stream), {rows, query_width}, stream);
    }

    auto [q_i8, q_scales] = prep_queries_rot4(q, stream);
    static const auto kernel = vf::metal_kernel(
        "vf_qwen27_rot4_prefill_sdpa",
        {"q_bf", "q_i8", "q_scales", "qg",
         "sink_k", "sink_v", "k_packed", "k_scale", "v_packed", "v_scale", "params"},
        {"out"},
        rot4_prefill_sdpa_source, nax_header, false);

    const auto& sk = *rot4.sink_keys;
    const auto& sv = *rot4.sink_values;
    const auto& kp = *rot4.k_packed;
    const auto& ks = *rot4.k_scale;
    const auto& vp = *rot4.v_packed;
    const auto& vs = *rot4.v_scale;
    const std::array<int32_t, 13> p_vals{
        rows, past, end,
        static_cast<int32_t>(sk.strides()[0]),
        static_cast<int32_t>(sk.strides()[1]),
        static_cast<int32_t>(sv.strides()[0]),
        static_cast<int32_t>(sv.strides()[1]),
        static_cast<int32_t>(kp.strides()[0]),
        static_cast<int32_t>(kp.strides()[1]),
        static_cast<int32_t>(ks.strides()[0]),
        static_cast<int32_t>(vp.strides()[0]),
        static_cast<int32_t>(vp.strides()[1]),
        static_cast<int32_t>(vs.strides()[0]),
    };
    const Array params(p_vals.data(), {13}, mx::int32);
    const int q_blocks = (rows + 15) / 16;
    return kernel(
        {mx::contiguous(q, false, stream), q_i8, q_scales, mx::contiguous(qg, false, stream),
         sk, sv, kp, ks, vp, vs, params},
        {{rows, query_width}}, {mx::bfloat16},
        {128 * q_blocks, query_heads, 1}, {128, 1, 1},
        {}, std::nullopt, false, stream)[0];
}

// Unified batched decode entry point supporting W = 1..8 lanes and rows_per_lane >= 1.
// Routes M <= 48 (rows_per_lane <= 8) to Split-K H=16 INT8 NAX (in up to two 4-lane
// dispatches for W = 5..8), and rows_per_lane > 8 to the BQ=16 prefill NAX kernel.
inline Array attend_gated_nax_batch(const Array& q, const Array& qg,
                                    std::span<const Cache* const> caches,
                                    std::span<const int> pasts, int rows_per_lane,
                                    mx::StreamOrDevice stream = {}) {
    const int width = static_cast<int>(caches.size());
    if (width < 1 || width > max_lanes || static_cast<int>(pasts.size()) != width ||
        rows_per_lane < 1) {
        throw std::invalid_argument("rot4 batch attention requires 1 to 8 lanes");
    }
    if (!nax_available() || q.dtype() != mx::bfloat16 || qg.dtype() != mx::bfloat16) {
        std::vector<Array> parts;
        parts.reserve(width);
        for (int n = 0; n < width; ++n) {
            const int r0 = n * rows_per_lane;
            const int r1 = r0 + rows_per_lane;
            parts.push_back(attend_gated_replay_exact(
                mx::slice(q, {r0, 0, 0}, {r1, query_heads, head_dim}, stream),
                mx::slice(qg, {r0, 0}, {r1, 2 * query_width}, stream),
                *caches[n], pasts[n], stream));
        }
        return width == 1 ? std::move(parts[0]) : mx::concatenate(std::move(parts), 0, stream);
    }

    // For rows_per_lane > 8 (M > 48), or short contexts with rows_per_lane >= 5,
    // use the BQ=16 prefill NAX kernel so packed KV is unpacked once per 16 rows.
    int max_len = 0;
    for (int n = 0; n < width; ++n) {
        max_len = std::max(max_len, pasts[n] + rows_per_lane);
    }
    const bool use_prefill_kernel =
        rows_per_lane > kRot4SplitKMaxRows ||
        (rows_per_lane >= 5 && max_len < 4096);
    if (use_prefill_kernel) {
        std::vector<Array> parts;
        parts.reserve(width);
        for (int n = 0; n < width; ++n) {
            const int r0 = n * rows_per_lane;
            const int r1 = r0 + rows_per_lane;
            parts.push_back(attend_gated_prefill(
                mx::slice(q, {r0, 0, 0}, {r1, query_heads, head_dim}, stream),
                mx::slice(qg, {r0, 0}, {r1, 2 * query_width}, stream),
                *caches[n], pasts[n], stream));
        }
        return width == 1 ? std::move(parts[0]) : mx::concatenate(std::move(parts), 0, stream);
    }

    if (width <= chunk_lanes) {
        return launch_decode_nax_chunk(q, qg, caches, pasts, rows_per_lane, stream);
    }

    // Split W = 5..8 into two 4-lane dispatches.
    const int first = chunk_lanes;
    const int second = width - first;
    const int first_rows = first * rows_per_lane;
    const int total_rows = width * rows_per_lane;
    auto out0 = launch_decode_nax_chunk(
        mx::slice(q, {0, 0, 0}, {first_rows, query_heads, head_dim}, stream),
        mx::slice(qg, {0, 0}, {first_rows, 2 * query_width}, stream),
        caches.subspan(0, first), pasts.subspan(0, first), rows_per_lane, stream);
    auto out1 = launch_decode_nax_chunk(
        mx::slice(q, {first_rows, 0, 0}, {total_rows, query_heads, head_dim}, stream),
        mx::slice(qg, {first_rows, 0}, {total_rows, 2 * query_width}, stream),
        caches.subspan(first, second), pasts.subspan(first, second), rows_per_lane, stream);
    return mx::concatenate({std::move(out0), std::move(out1)}, 0, stream);
}

inline Array attend_gated(const Array& q, const Array& qg, const Cache& rot4, int past,
                          bool exact_replay = false, mx::StreamOrDevice stream = {}) {
    if (exact_replay) {
        return attend_gated_replay_exact(q, qg, rot4, past, stream);
    }
    const int rows = q.shape(0);
    if (rows > kRot4SplitKMaxRows ||
        (precision::current().phase == precision::Phase::prefill && rows > 1)) {
        return attend_gated_prefill(q, qg, rot4, past, stream);
    }
    const std::array<const Cache*, 1> caches{&rot4};
    const std::array<int, 1> pasts{past};
    return attend_gated_nax_batch(q, qg, caches, pasts, rows, stream);
}

}  // namespace vf::qwen27_rot4_kv
