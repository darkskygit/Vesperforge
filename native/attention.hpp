#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "row_contiguous.hpp"
#include "kv_capacity.hpp"

#include "flash_qk_prep.hpp"
#include "gdn_multi_step.hpp"
#include "gdn_native.hpp"
#include "gdn_out_norm.hpp"
#include "qsa_native.hpp"
#include "qsa_singleton.hpp"
#include "qsa_indexed_decode.hpp"
#include "text_weights.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mlx/primitives.h>
#include <mutex>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vf {

// Each cache belongs to one layer of one unpadded request.
struct AttentionCache {
    std::optional<Array> conv_tail;  // [3, conv channels]: 10240 (80B) or 8192 (35B-A3B)
    std::optional<Array> recurrent;  // [1, value heads (48 or 32), 128, 128], float32
    std::optional<Array> keys;       // [2, capacity, 256], after RoPE
    std::optional<Array> values;     // [2, capacity, 256]
    int kv_length = 0;               // Initialized rows in each buffer.
    std::optional<Array> index_keys; // [complete blocks or capacity, 128], after RoPE
    int index_bank_rows = 0;         // Active rows, or zero for unpadded storage.
    std::optional<Array> index_tail;
    std::optional<Array> index_tail_positions;
    std::optional<flash_qk_prep::Scales> qk_scales;
    int max_capacity = 0;
    std::optional<Array> index_keys_f32; // Decode-only FP32 mirror of the index bank.
    int index_f32_rows = 0;              // Leading bank rows the mirror holds.
    std::shared_ptr<qsa_paged::Pool> paged;
};

namespace attention_detail {

// Flash-Next 80B defaults. Qwen4-35B-A3B (H 2048, 16 query heads, 32 GDN value heads)
// shares every kernel below; the actual geometry is read from the projection shapes.
inline constexpr int hidden_size = 2560;
inline constexpr int gdn_key_heads = gdn::key_heads;
inline constexpr int gdn_value_heads = gdn::value_heads;
inline constexpr int gdn_head_dim = gdn::dim;
inline constexpr int conv_width = gdn::conv_width;
inline constexpr int full_heads = 24;
inline constexpr int kv_heads = 2;
inline constexpr int full_head_dim = 256;
inline constexpr int index_heads = 4;
inline constexpr int index_head_dim = 128;
inline constexpr int block_size = 4;
inline constexpr int block_budget = 512;
inline constexpr float eps = 1e-6f;

inline bool centered_norm_enabled() {
    static const bool enabled = [] {
        const auto* value = std::getenv("VESPERFORGE_QSA_CENTERED_NORM");
        return !value || std::string_view(value) != "0";
    }();
    return enabled && mx::default_device() == mx::Device::gpu;
}

inline Array centered_norm_stock(const Array& x, const Array& weight,
                                 mx::StreamOrDevice stream = {}) {
    return mx::astype(
        mx::fast::rms_norm(
            x, 1.0f + mx::astype(weight, mx::float32, stream), eps, stream),
        x.dtype(), stream);
}

inline Array centered_norm_fused(const Array& x, const Array& weight,
                                 mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_centered_rms_norm", {"x", "weight", "norm_eps"}, {"out"}, R"metal(
        #pragma clang fp contract(off)
        const uint lid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint row = NDIM == 3 ? threadgroup_position_in_grid.z : threadgroup_position_in_grid.y;
        const uint head = NDIM == 3 ? threadgroup_position_in_grid.y : 0u;
        const size_t in_off = NDIM == 3
            ? size_t(row) * size_t(x_strides[0]) + size_t(head) * size_t(x_strides[1])
            : size_t(row) * size_t(x_strides[0]);
        const size_t out_off = (size_t(row) * uint(H) + head) * uint(D);
        const device T* row_in = x + in_off;
        device T* row_out = out + out_off;
        const uint base = lid * 4;
        float values[4];
        float sum = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            const float v = float(row_in[base + i]);
            values[i] = v;
            sum += v * v;
        }
        sum = simd_sum(sum);
        float total = sum;
        if constexpr (D == 256) {
            threadgroup float sg_sum[2];
            if (lane == 0) {
                sg_sum[sg] = sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            total = sg_sum[0] + sg_sum[1];
        }
        const float inv = metal::precise::rsqrt(total * (1.0f / float(D)) + norm_eps);
        for (uint i = 0; i < 4; ++i) {
            const uint col = base + i;
            row_out[col] = T((values[i] * inv) * (1.0f + float(weight[col])));
        }
        )metal", "", false);
    const int ndim = x.ndim();
    const int dim = x.shape(-1);
    const int rows = x.shape(0);
    const int heads = ndim == 3 ? x.shape(1) : 1;
    const int threads = dim / 4;
    const auto grid = ndim == 3
        ? std::tuple<int, int, int>{threads, heads, rows}
        : std::tuple<int, int, int>{threads, rows, 1};
    return kernel({x, weight, Array(eps)}, {x.shape()}, {x.dtype()},
                  grid, {threads, 1, 1},
                  {{"T", x.dtype()}, {"W", weight.dtype()},
                   {"D", dim}, {"H", heads}, {"NDIM", ndim}},
                  std::nullopt, false, stream)[0];
}

inline bool centered_norm_probe(int dim, mx::Dtype weight_dtype) {
    try {
        const auto stream = vf::new_stream(mx::Device::gpu);
        constexpr int rows = 16;
        constexpr int heads = 4;
        const auto raw = mx::astype(
            mx::random::normal({rows, heads + 1, dim}, mx::float32, 0.0f, 1.5f,
                               mx::random::key(7101u + dim), stream),
            mx::bfloat16, stream);
        const auto x_3d = mx::slice(raw, {0, 0, 0}, {rows, heads, dim}, stream);
        const auto x_2d = mx::reshape(
            mx::slice(raw, {0, 0, 0}, {rows, 1, dim}, stream), {rows, dim}, stream);
        const auto scale_w = mx::astype(
            mx::random::normal({dim}, mx::float32, 0.0f, 0.25f,
                               mx::random::key(7201u + dim), stream),
            weight_dtype, stream);
        const auto actual_3d = centered_norm_fused(x_3d, scale_w, stream);
        const auto expected_3d = centered_norm_stock(x_3d, scale_w, stream);
        const auto actual_2d = centered_norm_fused(x_2d, scale_w, stream);
        const auto expected_2d = centered_norm_stock(x_2d, scale_w, stream);
        const auto ok3 = mx::array_equal(mx::view(actual_3d, mx::uint16, stream),
                                         mx::view(expected_3d, mx::uint16, stream), false, stream);
        const auto ok2 = mx::array_equal(mx::view(actual_2d, mx::uint16, stream),
                                         mx::view(expected_2d, mx::uint16, stream), false, stream);
        mx::eval(ok3, ok2);
        return ok3.item<bool>() && ok2.item<bool>();
    } catch (const std::exception&) {
        return false;
    }
}

inline bool centered_norm_qualified(int dim, mx::Dtype weight_dtype) {
    if (weight_dtype == mx::float32) {
        if (dim == 128) {
            static const bool ok = centered_norm_probe(128, mx::float32);
            return ok;
        }
        if (dim == 256) {
            static const bool ok = centered_norm_probe(256, mx::float32);
            return ok;
        }
        return false;
    }
    if (weight_dtype == mx::bfloat16) {
        if (dim == 128) {
            static const bool ok = centered_norm_probe(128, mx::bfloat16);
            return ok;
        }
        if (dim == 256) {
            static const bool ok = centered_norm_probe(256, mx::bfloat16);
            return ok;
        }
    }
    return false;
}

// Qwen4 full attention and the indexer store RMS norm scales centered at zero.
inline Array centered_norm(const Array& x, const Array& weight) {
    if (centered_norm_enabled() && x.dtype() == mx::bfloat16 && x.size() > 0 &&
        weight.ndim() == 1 && weight.flags().row_contiguous &&
        (weight.dtype() == mx::bfloat16 || weight.dtype() == mx::float32)) {
        const int dim = x.shape(-1);
        if ((dim == 128 || dim == 256) && weight.shape(0) == dim &&
            centered_norm_qualified(dim, weight.dtype())) {
            if ((x.ndim() == 2 || x.ndim() == 3) && x.strides().back() == 1) {
                return centered_norm_fused(x, weight);
            }
            if (x.flags().row_contiguous) {
                const int rows = static_cast<int>(x.size() / dim);
                return mx::reshape(centered_norm_fused(mx::reshape(x, {rows, dim}), weight), x.shape());
            }
        }
    }
    return centered_norm_stock(x, weight);
}

struct RotaryEmbedding {
    static constexpr int dim = 64;
    static constexpr int half = dim / 2;
    static constexpr float base = 10000000.0f;

    Array axes;
    Array inv_freq;
    bool yarn;
    float attention_scale;

    explicit RotaryEmbedding(bool yarn_4x = false)
        : axes(mx::arange(half) % 3), inv_freq(frequencies(yarn_4x)), yarn(yarn_4x),
          attention_scale(yarn_4x ? static_cast<float>(1.0 + 0.1 * std::log(4.0)) : 1.0f) {}

private:
    static Array frequencies(bool yarn) {
        auto freq = mx::arange(half, mx::float32);
        auto wavelengths = mx::power(Array(base), freq / static_cast<double>(half));
        auto extrapolated = mx::reciprocal(wavelengths);
        if (!yarn) {
            return extrapolated;
        }

        // The 1M checkpoint extends the 262144-token base with YaRN factor 4.
        const auto correction_dim = [](double turns) {
            constexpr double original_context = 262144.0;
            return dim * std::log(original_context / (turns * 2.0 * std::numbers::pi)) /
                   (2.0 * std::log(base));
        };
        const float low = std::floor(correction_dim(32.0));
        const float high = std::ceil(correction_dim(1.0));
        auto ramp = mx::clip((freq - low) / static_cast<double>(high - low),
                             Array(0.0f), Array(1.0f));
        auto extrapolation = 1.0f - ramp;
        auto interpolated = mx::reciprocal(4.0f * wavelengths);
        return interpolated * (1.0f - extrapolation) + extrapolated * extrapolation;
    }
};

// The interleaved MRoPE selector applies to frequencies. The data still uses
// half-split pairs. Both attention and the indexer rotate the first 64 channels.
inline Array rope(const Array& x, const Array& positions,
                  const RotaryEmbedding& embedding = RotaryEmbedding{}) {
    constexpr int half = RotaryEmbedding::half;
    constexpr int rotary_dim = RotaryEmbedding::dim;
    const int rows = x.shape(0), heads = x.shape(1), dim = x.shape(2);
    auto angles = mx::expand_dims(
        mx::astype(mx::take(positions, embedding.axes, 1), mx::float32) * embedding.inv_freq, 1);
    auto cosine = mx::cos(angles);
    auto sine = mx::sin(angles);
    auto first = mx::slice(x, {0, 0, 0}, {rows, heads, half});
    auto second = mx::slice(x, {0, 0, half}, {rows, heads, rotary_dim});
    auto pass = mx::slice(x, {0, 0, rotary_dim}, {rows, heads, dim});
    if (embedding.yarn) {
        // oMLX's YaRN path rounds the scaled trigonometric factors before rotation.
        cosine = mx::astype(cosine * embedding.attention_scale, x.dtype());
        sine = mx::astype(sine * embedding.attention_scale, x.dtype());
    } else {
        first = mx::astype(first, mx::float32);
        second = mx::astype(second, mx::float32);
    }
    return mx::concatenate(
        {mx::astype(first * cosine - second * sine, x.dtype()),
         mx::astype(second * cosine + first * sine, x.dtype()), pass}, -1);
}

inline bool centered_norm_rope_enabled() {
    static const bool enabled = [] {
        const auto* value = std::getenv("VESPERFORGE_QSA_CENTERED_NORM_ROPE");
        return !value || std::string_view(value) != "0";
    }();
    return enabled && centered_norm_enabled();
}

inline std::pair<Array, Array> rope_cos_sin(const Array& positions,
                                            const RotaryEmbedding& embedding,
                                            mx::Dtype dtype,
                                            mx::StreamOrDevice stream = {}) {
    auto angles = mx::multiply(
        mx::astype(mx::take(positions, embedding.axes, 1, stream), mx::float32, stream),
        embedding.inv_freq, stream);
    auto cosine = mx::cos(angles, stream);
    auto sine = mx::sin(angles, stream);
    if (embedding.yarn) {
        cosine = mx::astype(mx::multiply(cosine, Array(embedding.attention_scale), stream), dtype, stream);
        sine = mx::astype(mx::multiply(sine, Array(embedding.attention_scale), stream), dtype, stream);
    }
    return {std::move(cosine), std::move(sine)};
}

inline Array centered_norm_rope_fused(const Array& x, const Array& weight,
                                      const Array& cosine, const Array& sine,
                                      bool transpose_102 = false,
                                      mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_centered_rms_norm_rope",
        {"x", "weight", "cosine", "sine", "norm_eps"}, {"out"}, R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        const uint lid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint head = threadgroup_position_in_grid.y;
        const uint row = threadgroup_position_in_grid.z;
        const size_t in_off = size_t(row) * size_t(x_strides[0]) + size_t(head) * size_t(x_strides[1]);
        const size_t out_off = TRANSPOSE == 1
            ? (size_t(head) * uint(Rows) + row) * uint(D)
            : (size_t(row) * uint(H) + head) * uint(D);
        const device T* row_in = x + in_off;
        device T* row_out = out + out_off;
        const uint base = lid * 4u;
        float values[4];
        float sum = 0.0f;
        for (uint i = 0; i < 4u; ++i) {
            const float v = float(row_in[base + i]);
            values[i] = v;
            sum += v * v;
        }
        sum = simd_sum(sum);
        float total = sum;
        if constexpr (D == 256) {
            threadgroup float sg_sum[2];
            if (lane == 0u) {
                sg_sum[sg] = sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            total = sg_sum[0] + sg_sum[1];
        }
        const float inv = metal::precise::rsqrt(total * (1.0f / float(D)) + norm_eps);
        T normed[4];
        for (uint i = 0u; i < 4u; ++i) {
            const uint col = base + i;
            normed[i] = T((values[i] * inv) * (1.0f + float(weight[col])));
        }
        if (sg == 0u) {
            const uint rot_col = (lane & 7u) * 4u;
            const size_t trig_base = size_t(row) * 32u + rot_col;
            const device C* rc = cosine + trig_base;
            const device C* rs = sine + trig_base;
            for (uint i = 0u; i < 4u; ++i) {
                const float self_f = float(normed[i]);
                const float mate_f = simd_shuffle_xor(self_f, 8u);
                if (lane < 8u) {
                    if constexpr (YARN == 1) {
                        const T a = normed[i] * rc[i];
                        const T b = T(mate_f) * rs[i];
                        row_out[base + i] = a - b;
                    } else {
                        const float a = self_f * rc[i];
                        const float b = mate_f * rs[i];
                        row_out[base + i] = T(a - b);
                    }
                } else if (lane < 16u) {
                    if constexpr (YARN == 1) {
                        const T a = normed[i] * rc[i];
                        const T b = T(mate_f) * rs[i];
                        row_out[base + i] = a + b;
                    } else {
                        const float a = self_f * rc[i];
                        const float b = mate_f * rs[i];
                        row_out[base + i] = T(a + b);
                    }
                } else {
                    row_out[base + i] = normed[i];
                }
            }
        } else {
            for (uint i = 0u; i < 4u; ++i) {
                row_out[base + i] = normed[i];
            }
        }
        )metal", "", false);
    const int rows = x.shape(0);
    const int heads = x.shape(1);
    const int dim = x.shape(2);
    const int threads = dim / 4;
    const int yarn = cosine.dtype() == x.dtype() ? 1 : 0;
    const mx::Shape out_shape = transpose_102 ? mx::Shape{heads, rows, dim} : mx::Shape{rows, heads, dim};
    return kernel({x, weight, cosine, sine, Array(eps)},
                  {out_shape}, {x.dtype()},
                  {threads, heads, rows}, {threads, 1, 1},
                  {{"T", x.dtype()}, {"W", weight.dtype()}, {"C", cosine.dtype()},
                   {"D", dim}, {"H", heads}, {"Rows", rows},
                   {"YARN", yarn}, {"TRANSPOSE", transpose_102 ? 1 : 0}},
                  std::nullopt, false, stream)[0];
}

inline bool centered_norm_rope_probe(int dim, mx::Dtype weight_dtype, bool yarn) {
    try {
        const auto stream = vf::new_stream(mx::Device::gpu);
        constexpr int rows = 17;
        constexpr int heads = 4;
        const RotaryEmbedding rot(yarn);
        const auto raw = mx::astype(
            mx::random::normal({rows, heads + 1, dim}, mx::float32, 0.0f, 1.5f,
                               mx::random::key(7301u + dim + (yarn ? 13u : 0u)), stream),
            mx::bfloat16, stream);
        const auto x_3d = mx::slice(raw, {0, 0, 0}, {rows, heads, dim}, stream);
        const auto scale_w = mx::astype(
            mx::random::normal({dim}, mx::float32, 0.0f, 0.25f,
                               mx::random::key(7401u + dim), stream),
            weight_dtype, stream);
        const auto pos = mx::reshape(
            mx::arange(1000, 1000 + rows * 3, mx::int32, stream), {rows, 3}, stream);
        mx::eval(raw, scale_w, pos, rot.axes, rot.inv_freq);
        const auto [c, s] = rope_cos_sin(pos, rot, mx::bfloat16, stream);
        const auto got_012 = centered_norm_rope_fused(x_3d, scale_w, c, s, false, stream);
        const auto got_102 = centered_norm_rope_fused(x_3d, scale_w, c, s, true, stream);
        const auto got_sub = centered_norm_rope_fused(
            mx::slice(x_3d, {3, 0, 0}, {rows, heads, dim}, stream), scale_w,
            mx::slice(c, {3, 0}, {rows, RotaryEmbedding::half}, stream),
            mx::slice(s, {3, 0}, {rows, RotaryEmbedding::half}, stream),
            false, stream);
        const auto ref_012 = [&] {
            auto normed = centered_norm_stock(x_3d, scale_w, stream);
            auto angles = mx::expand_dims(
                mx::multiply(mx::astype(mx::take(pos, rot.axes, 1, stream), mx::float32, stream),
                             rot.inv_freq, stream),
                1, stream);
            auto cs = mx::cos(angles, stream);
            auto sn = mx::sin(angles, stream);
            auto f = mx::slice(normed, {0, 0, 0}, {rows, heads, RotaryEmbedding::half}, stream);
            auto sc = mx::slice(normed, {0, 0, RotaryEmbedding::half},
                                {rows, heads, RotaryEmbedding::dim}, stream);
            auto p = mx::slice(normed, {0, 0, RotaryEmbedding::dim}, {rows, heads, dim}, stream);
            if (rot.yarn) {
                cs = mx::astype(mx::multiply(cs, Array(rot.attention_scale), stream), mx::bfloat16, stream);
                sn = mx::astype(mx::multiply(sn, Array(rot.attention_scale), stream), mx::bfloat16, stream);
            } else {
                f = mx::astype(f, mx::float32, stream);
                sc = mx::astype(sc, mx::float32, stream);
            }
            return mx::concatenate(
                {mx::astype(mx::subtract(mx::multiply(f, cs, stream), mx::multiply(sc, sn, stream), stream),
                            mx::bfloat16, stream),
                 mx::astype(mx::add(mx::multiply(sc, cs, stream), mx::multiply(f, sn, stream), stream),
                            mx::bfloat16, stream),
                 p}, -1, stream);
        }();
        const auto ref_102 = mx::contiguous(mx::transpose(ref_012, {1, 0, 2}, stream), false, stream);
        const auto ref_sub = mx::slice(ref_012, {3, 0, 0}, {rows, heads, dim}, stream);
        const auto ok1 = mx::array_equal(mx::view(got_012, mx::uint16, stream),
                                         mx::view(ref_012, mx::uint16, stream), false, stream);
        const auto ok2 = mx::array_equal(mx::view(got_102, mx::uint16, stream),
                                         mx::view(ref_102, mx::uint16, stream), false, stream);
        const auto ok3 = mx::array_equal(mx::view(got_sub, mx::uint16, stream),
                                         mx::view(ref_sub, mx::uint16, stream), false, stream);
        mx::eval(ok1, ok2, ok3);
        return ok1.item<bool>() && ok2.item<bool>() && ok3.item<bool>();
    } catch (const std::exception&) {
        return false;
    }
}

inline bool centered_norm_rope_qualified(int dim, mx::Dtype weight_dtype, bool yarn) {
    const int idx = (dim == 256 ? 4 : 0) | (weight_dtype == mx::float32 ? 2 : 0) | (yarn ? 1 : 0);
    if ((dim != 128 && dim != 256) || (weight_dtype != mx::bfloat16 && weight_dtype != mx::float32)) {
        return false;
    }
    static const std::array<bool, 8> table = {
        centered_norm_rope_probe(128, mx::bfloat16, false),
        centered_norm_rope_probe(128, mx::bfloat16, true),
        centered_norm_rope_probe(128, mx::float32, false),
        centered_norm_rope_probe(128, mx::float32, true),
        centered_norm_rope_probe(256, mx::bfloat16, false),
        centered_norm_rope_probe(256, mx::bfloat16, true),
        centered_norm_rope_probe(256, mx::float32, false),
        centered_norm_rope_probe(256, mx::float32, true),
    };
    return table[idx];
}

// The value-head count is read from `v` ([1, T, Hv, 128]); the template argument is kept
// for callers that name it.
template<int declared_value_heads = gdn_value_heads>
inline std::vector<Array> delta_scan(const Array& q, const Array& k, const Array& v,
                                     const Array& decay, const Array& beta,
                                     const std::optional<Array>& previous, bool tb12 = false) {
    const int value_heads = v.shape(2);
    if (mx::default_device() != mx::Device::gpu) {
        return mx::fast::gated_delta_update(q, k, v, decay, beta, previous);
    }

    // Assign one SIMD group to each value channel. This preserves the oMLX
    // recurrence and reduction for the checkpoint's full range of FP32 decays.
    static const auto kernel = vf::metal_kernel(
        "vesperforge_gated_delta_scan",
        {"q", "k", "v", "decay", "beta", "initial", "steps"}, {"output", "next"},
        R"metal(
        const uint value_head = thread_position_in_grid.z;
        const uint value_channel = thread_position_in_grid.y;
        const uint key_head = value_head / (ValueHeads / KeyHeads);
        constexpr uint columns_per_lane = HeadDim / 32;
        const uint column = columns_per_lane * thread_position_in_threadgroup.x;
        const uint state_offset = (value_head * HeadDim + value_channel) * HeadDim + column;

        float state[columns_per_lane];
        for (uint d = 0; d < columns_per_lane; ++d) {
            state[d] = initial[state_offset + d];
        }
        for (int t = 0; t < steps; ++t) {
            const uint key_offset = (t * KeyHeads + key_head) * HeadDim + column;
            const uint head_offset = t * ValueHeads + value_head;
            const uint value_offset = head_offset * HeadDim + value_channel;
            float prediction = 0.0f;
            for (uint d = 0; d < columns_per_lane; ++d) {
                state[d] *= decay[head_offset];
                prediction += state[d] * float(k[key_offset + d]);
            }
            prediction = simd_sum(prediction);
            const float update = (float(v[value_offset]) - prediction) * float(beta[head_offset]);
            float readout = 0.0f;
            for (uint d = 0; d < columns_per_lane; ++d) {
                state[d] += float(k[key_offset + d]) * update;
                readout += state[d] * float(q[key_offset + d]);
            }
            readout = simd_sum(readout);
            if (thread_index_in_simdgroup == 0) {
                output[value_offset] = static_cast<InType>(readout);
            }
        }
        for (uint d = 0; d < columns_per_lane; ++d) {
            next[state_offset + d] = state[d];
        }
        )metal");
    auto initial = previous ? *previous
                            : mx::zeros({1, value_heads, gdn_head_dim, gdn_head_dim},
                                        mx::float32);
    const auto reference = [&] {
        return kernel({q, k, v, decay, beta, initial, Array(q.shape(1))},
                      {v.shape(), initial.shape()}, {q.dtype(), mx::float32},
                      {32, gdn_head_dim, value_heads}, {32, 4, 1},
                      {{"HeadDim", gdn_head_dim}, {"KeyHeads", gdn_key_heads},
                       {"ValueHeads", value_heads}, {"InType", q.dtype()}},
                      std::nullopt, false, {});
    };
    if (!tb12 || !gdn::tb12_eligible(q, k, v, decay, beta, initial)) {
        return reference();
    }
    return gdn::tb12(q, k, v, decay, beta, initial);
}

inline bool own_prefill_tails() {
    static const bool enabled = [] {
        const auto* value = std::getenv("VESPERFORGE_OWN_PREFILL_TAIL");
        return !value || std::string_view(value) != "0";
    }();
    return enabled;
}

// A persistent tail from a prefill window needs its own backing storage.
inline Array prefill_tail_rows(const Array& input, int first, bool own) {
    const int rows = input.shape(0);
    const int channels = input.shape(1);
    if (own) {
        // Gather allocates its output in MLX 0.32.5. Copy shares the input buffer.
        return mx::gather(input, Array(first), 0, {rows - first, channels});
    }
    return mx::slice(input, {first, 0}, {rows, channels});
}

enum class DeltaVariant { FlashNext, DenseQwen };

inline Array projection_row(const Array& x, int lane) {
    return mx::slice(x, {lane, 0}, {lane + 1, x.shape(1)});
}

struct DeltaInputs {
    Array qkv, z, a, b;

    DeltaInputs lane(int index, int rows = 1) const {
        return segment(index * rows, rows);
    }

    DeltaInputs segment(int offset, int rows) const {
        auto row = [offset, rows](const Array& x) {
            return mx::slice(x, {offset, 0}, {offset + rows, x.shape(1)});
        };
        return {row(qkv), row(z), row(a), row(b)};
    }
};

namespace multi_qmv {

using KernelFunction = decltype(vf::metal_kernel("", {}, {}, ""));

inline constexpr int max_rows = 8;
inline constexpr int max_tile_rows = 4;

inline constexpr int tile_rows(int rows) {
    return rows <= max_tile_rows ? rows : (rows + 1) / 2;
}

struct Projection {
    Array weight;
    Array scales;
    Array biases;
    Quant quant;
};

struct Counts {
    std::array<uint64_t, max_rows + 1> calls{};
    std::array<uint64_t, max_rows + 1> bf16_pair_calls{};
    uint64_t matrices = 0;
    uint64_t probes = 0;
    uint64_t probe_failures = 0;
};
inline thread_local Counts counts;

// Set VESPERFORGE_ATTN_MULTI_QMV=0 to select stock per-projection Weights::linear calls.
inline bool enabled() {
    const auto* value = std::getenv("VESPERFORGE_ATTN_MULTI_QMV");
    return !value || std::string_view(value) != "0";
}

inline bool usable(const Array& a) {
    return a.is_available() && a.flags().row_contiguous && a.data_size() == a.size();
}

inline bool input_ok(const Array& x, bool exact_lanes, bool allow_row1 = false) {
    if (mx::default_device() != mx::Device::gpu || x.ndim() != 2 ||
        x.dtype() != mx::bfloat16 || !x.flags().row_contiguous) {
        return false;
    }
    const int rows = x.shape(0);
    if (rows < 1 || rows > max_rows) {
        return false;
    }
    return rows == 1 ? allow_row1 : exact_lanes;
}

inline bool nax_verify_active(int group_size) {
    const auto& ctx = precision::current();
    return ctx.phase == precision::Phase::decode &&
           ctx.has(precision::c_verify_nax_qmv) && nax_verify_qmv::supported_group(group_size) &&
           nax_verify_qmv::available();
}

inline std::optional<Projection> bind_affine(const Weights& w, const std::string& prefix, int k,
                                             mx::Dtype dtype) {
    if (w.trellis_linear(prefix) != nullptr || w.is_iq4_nl(prefix) || w.has_fast(prefix) ||
        !w.has(prefix + ".weight") || !w.has(prefix + ".scales") || !w.has(prefix + ".biases") ||
        !w.affine(prefix)) {
        return std::nullopt;
    }
    Projection p{w.get(prefix + ".weight"), w.get(prefix + ".scales"), w.get(prefix + ".biases"),
                 w.quant(prefix)};
    const int bits = p.quant.bits;
    const int group = p.quant.group_size;
    if ((bits != 4 && bits != 5 && bits != 6 && bits != 8) ||
        (group != 32 && group != 64 && group != 128)) {
        return std::nullopt;
    }
    const int pack = (bits == 5) ? 8 : (bits == 6 ? 4 : 32 / bits);
    const int lane_k = pack * 2;
    if (k <= 0 || k % (32 * lane_k) != 0 || k % group != 0 || group % lane_k != 0 ||
        (int64_t(k) * bits) % 32 != 0) {
        return std::nullopt;
    }
    if (p.weight.dtype() != mx::uint32 || p.scales.dtype() != dtype ||
        p.biases.dtype() != dtype || p.weight.ndim() != 2 || p.scales.ndim() != 2 ||
        p.biases.ndim() != 2) {
        return std::nullopt;
    }
    const int n = p.weight.shape(0);
    if (n <= 0 || n % 8 != 0 || p.weight.shape(1) != int64_t(k) * bits / 32 ||
        p.scales.shape() != mx::Shape{n, k / group} || p.biases.shape() != p.scales.shape() ||
        !usable(p.weight) || !usable(p.scales) || !usable(p.biases)) {
        return std::nullopt;
    }
    return p;
}

inline std::optional<Array> bind_bf16_narrow(const Weights& w, const std::string& prefix, int k) {
    if (w.trellis_linear(prefix) != nullptr || w.is_iq4_nl(prefix) || w.has_fast(prefix) ||
        w.has(prefix + ".scales") || !w.has(prefix + ".weight")) {
        return std::nullopt;
    }
    const auto& weight = w.get(prefix + ".weight");
    if (weight.ndim() != 2 || weight.dtype() != mx::bfloat16 ||
        weight.shape(1) != k || weight.shape(0) <= 0 || weight.shape(0) > 64 ||
        weight.shape(0) % 8 != 0 || k <= 0 || k % 128 != 0 || !usable(weight)) {
        return std::nullopt;
    }
    return weight;
}

inline constexpr auto tile_header = R"metal(
template <typename T, int K, int ROWS, int RPS>
METAL_FUNC void vf_attn_proj_rows(
    const device T* x,
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    int out_row,
    uint simd_lid,
    thread float* result) {
  constexpr size_t in_vec_size_w = size_t(K) * BYTES_PER_PACK / PACK_FACTOR;
  constexpr size_t in_vec_size_g = size_t(K) / GS;
  const device uint8_t* ws = (const device uint8_t*)w + size_t(out_row) * in_vec_size_w +
      size_t(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
  const device T* sc = scales + size_t(out_row) * in_vec_size_g +
      size_t(simd_lid) / SCALE_STEP_PER_THREAD;
  const device T* bs = biases + size_t(out_row) * in_vec_size_g +
      size_t(simd_lid) / SCALE_STEP_PER_THREAD;
  const device T* xp = x + size_t(simd_lid) * VALUES_PER_THREAD;

  ROW_EXACT_UNROLL
  for (int i = 0; i < ROWS * RPS; i++) {
    result[i] = 0;
  }
  for (int k = 0; k < K; k += BLOCK_SIZE) {
    float xs[ROWS][VALUES_PER_THREAD];
    float sums[ROWS];
    ROW_EXACT_UNROLL
    for (int i = 0; i < ROWS; i++) {
      sums[i] = load_vector<T>(xp + size_t(i) * size_t(K), xs[i]);
    }
    ROW_EXACT_UNROLL
    for (int r = 0; r < RPS; r++) {
      float wq[W_TERMS];
      decode_w(ws + size_t(r) * in_vec_size_w, wq);
      float s = sc[size_t(r) * in_vec_size_g];
      float b = bs[size_t(r) * in_vec_size_g];
      ROW_EXACT_UNROLL
      for (int i = 0; i < ROWS; i++) {
        result[i * RPS + r] += s * wdot(wq, xs[i]) + sums[i] * b;
      }
    }
    ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    sc += BLOCK_SIZE / GS;
    bs += BLOCK_SIZE / GS;
    xp += BLOCK_SIZE;
  }
  ROW_EXACT_UNROLL
  for (int i = 0; i < ROWS * RPS; i++) {
    result[i] = simd_sum(result[i]);
  }
}
)metal";

inline std::string qmv_header(int bits, int group) {
    std::string code = std::string("#define ROW_EXACT_UNROLL\n") + omlx_row_exact_qmv::header;
    const auto set = [&code](std::string_view key, int value) {
        code.replace(code.find(key), key.size(), std::to_string(value));
    };
    set("__BITS__", bits);
    set("__GS__", group);
    set("__FAST__", 1);
    return code + tile_header;
}

inline constexpr int bits_index(int bits) {
    return bits == 4 ? 0 : bits == 5 ? 1 : bits == 6 ? 2 : 3;
}

inline constexpr int group_index(int group) {
    return group == 32 ? 0 : group == 64 ? 1 : 2;
}

inline const KernelFunction& affine_kernel(int count, int bits, int group) {
    static std::once_flag flags[2][4][3];
    static std::optional<KernelFunction> table[2][4][3];
    const int ci = count - 2;
    const int bi = bits_index(bits);
    const int gi = group_index(group);
    std::call_once(flags[ci][bi][gi], [&] {
        const auto name = "vf_attn_multi_qmv" + std::to_string(count) + "_b" +
            std::to_string(bits) + "_g" + std::to_string(group);
        std::vector<std::string> inputs{"x"};
        std::vector<std::string> outputs;
        std::string body = (bits == 4) ? "        #pragma clang fp contract(off)\n" : "";
        body += R"metal(
        int tile = int(threadgroup_position_in_grid.z);
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const device uint32_t* w = w0;
        const device T* s = s0;
        const device T* b = b0;
        device T* y = y0;
        int n = N0;
)metal";
        for (int i = 0; i < count; ++i) {
            const auto idx = std::to_string(i);
            inputs.insert(inputs.end(), {"w" + idx, "s" + idx, "b" + idx});
            outputs.push_back("y" + idx);
            if (i > 0) {
                const auto prev = std::to_string(i - 1);
                body += "        if (tile >= N" + prev + " / 8) {\n"
                        "          tile -= N" + prev + " / 8;\n"
                        "          w = w" + idx + "; s = s" + idx + "; b = b" + idx +
                        "; y = y" + idx + "; n = N" + idx + ";\n";
            }
        }
        for (int i = 1; i < count; ++i) {
            body += "        }\n";
        }
        if (bits == 4) {
            body += R"metal(
        const int out_row = tile * 8 + int(sg) * 4;
        const bool second = TOTAL > ROWS && threadgroup_position_in_grid.y > 0;
        const int first_row = second ? TOTAL - ROWS : 0;
        const int skip = second ? 2 * ROWS - TOTAL : 0;
        constexpr int outputs_n = 4;
        constexpr int values = 16;
        constexpr int block = 32 * values;
        constexpr int packs = values / 4;
        constexpr size_t weight_stride = size_t(K) / 8;
        constexpr size_t affine_stride = size_t(K) / GS;
        constexpr size_t input_stride = size_t(K) / 4;
        const auto wp = w + size_t(out_row) * weight_stride + size_t(lane) * 2;
        const auto xp = (const device packed_bfloat4*)x + size_t(first_row) * input_stride +
            size_t(lane) * packs;
        const auto sc = s + size_t(out_row) * affine_stride + size_t(lane) / (GS / values);
        const auto bs = b + size_t(out_row) * affine_stride + size_t(lane) / (GS / values);
        float output[outputs_n][ROWS] = {};
        for (int k = 0; k < K; k += block) {
          uint2 packed[outputs_n];
          #pragma unroll
          for (int rn = 0; rn < outputs_n; ++rn) {
            packed[rn] = uint2(*(const device packed_uint2*)(wp + size_t(rn) * weight_stride +
                                                             size_t(k) / 8));
          }
          float sum[ROWS] = {};
          float dot[outputs_n][ROWS] = {};
          #pragma unroll
          for (int p = 0; p < packs; ++p) {
            float4 decoded[outputs_n];
            #pragma unroll
            for (int rn = 0; rn < outputs_n; ++rn) {
              const uint16_t q = uint16_t(packed[rn][p / 2] >> (16 * (p % 2)));
              decoded[rn] = float4(q & 0x000f, q & 0x00f0, q & 0x0f00, q & 0xf000);
            }
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
              float4 in = float4(bfloat4(xp[size_t(r) * input_stride + size_t(k) / 4 + p]));
              sum[r] += in.x + in.y + in.z + in.w;
              in *= float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
              #pragma unroll
              for (int rn = 0; rn < outputs_n; ++rn) {
                dot[rn][r] += in.x * decoded[rn].x + in.y * decoded[rn].y +
                              in.z * decoded[rn].z + in.w * decoded[rn].w;
              }
            }
          }
          #pragma unroll
          for (int rn = 0; rn < outputs_n; ++rn) {
            const float sv = float(sc[size_t(rn) * affine_stride + size_t(k) / GS]);
            const float bv = float(bs[size_t(rn) * affine_stride + size_t(k) / GS]);
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
              output[rn][r] += fma(sv, dot[rn][r], sum[r] * bv);
            }
          }
        }
        #pragma unroll
        for (int rn = 0; rn < outputs_n; ++rn) {
          #pragma unroll
          for (int r = 0; r < ROWS; ++r) {
            const float value = simd_sum(output[rn][r]);
            if (lane == 0 && r >= skip) {
              y[size_t(first_row + r) * size_t(n) + size_t(out_row + rn)] = static_cast<T>(value);
            }
          }
        }
)metal";
            table[ci][bi][gi].emplace(vf::metal_kernel(
                name, inputs, outputs, body,
                "constant constexpr int GS = " + std::to_string(group) + ";\n", true));
            return;
        }
        body += R"metal(
        const int out_row = tile * 8 + int(sg) * 4;
        const bool second = TOTAL > ROWS && threadgroup_position_in_grid.y > 0;
        const int first_row = second ? TOTAL - ROWS : 0;
        const int skip = second ? 2 * ROWS - TOTAL : 0;
        float result[ROWS * 4];
        vf_attn_proj_rows<T, K, ROWS, 4>(x + size_t(first_row) * size_t(K), w, s, b, out_row,
                                         lane, result);
        if (lane == 0) {
          for (int i = skip; i < ROWS; i++) {
            for (int r = 0; r < 4; r++) {
              y[size_t(first_row + i) * size_t(n) + size_t(out_row + r)] =
                  static_cast<T>(result[i * 4 + r]);
            }
          }
        }
)metal";
        table[ci][bi][gi].emplace(
            vf::metal_kernel(name, inputs, outputs, body, qmv_header(bits, group), true));
    });
    return *table[ci][bi][gi];
}

inline const KernelFunction& bf16_pair_kernel() {
    static const auto kernel = vf::metal_kernel(
        "vf_attn_bf16_pair_gemv", {"x", "w0", "w1"}, {"y0", "y1"}, R"metal(
        int tile = int(threadgroup_position_in_grid.z);
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const device bfloat* w = w0;
        device bfloat* y = y0;
        int n = N0;
        if (tile >= N0 / 8) {
          tile -= N0 / 8;
          w = w1;
          y = y1;
          n = N1;
        }
        const int out_row = tile * 8 + int(sg) * 4;
        const bool second = TOTAL > ROWS && threadgroup_position_in_grid.y > 0;
        const int first_row = second ? TOTAL - ROWS : 0;
        const int skip = second ? 2 * ROWS - TOTAL : 0;
        const device bfloat* xp = x + size_t(first_row) * size_t(K) + size_t(lane) * 4;
        const device bfloat* wp = w + size_t(out_row) * size_t(K) + size_t(lane) * 4;
        float result[ROWS * 4];
        for (int i = 0; i < ROWS * 4; ++i) {
          result[i] = 0.0f;
        }
        for (int k = 0; k < K; k += 128) {
          float4 xs[ROWS];
          for (int i = 0; i < ROWS; ++i) {
            const auto v = *reinterpret_cast<const device packed_bfloat4*>(
                xp + size_t(i) * size_t(K) + size_t(k));
            xs[i] = float4(v);
          }
          for (int r = 0; r < 4; ++r) {
            const auto wv = float4(*reinterpret_cast<const device packed_bfloat4*>(
                wp + size_t(r) * size_t(K) + size_t(k)));
            for (int i = 0; i < ROWS; ++i) {
              float acc = result[i * 4 + r];
              acc += xs[i].x * wv.x;
              acc += xs[i].y * wv.y;
              acc += xs[i].z * wv.z;
              acc += xs[i].w * wv.w;
              result[i * 4 + r] = acc;
            }
          }
        }
        for (int i = 0; i < ROWS * 4; ++i) {
          result[i] = simd_sum(result[i]);
        }
        if (lane == 0) {
          for (int i = skip; i < ROWS; ++i) {
            for (int r = 0; r < 4; ++r) {
              y[size_t(first_row + i) * size_t(n) + size_t(out_row + r)] =
                  bfloat(result[i * 4 + r]);
            }
          }
        }
)metal", "", true);
    return kernel;
}

inline std::vector<Array> dispatch_affine(const Array& x, std::span<const Projection> ps) {
    const int rows = x.shape(0);
    const int k = x.shape(1);
    const int count = static_cast<int>(ps.size());
    std::vector<Array> inputs{x};
    inputs.reserve(1 + size_t(count) * 3);
    std::vector<mx::Shape> shapes;
    shapes.reserve(count);
    std::vector<mx::Dtype> dtypes;
    dtypes.reserve(count);
    static constexpr const char* kNNames[3] = {"N0", "N1", "N2"};
    std::vector<std::pair<std::string, mx::fast::TemplateArg>> args;
    args.reserve(4 + size_t(count));
    args.emplace_back("T", x.dtype());
    args.emplace_back("K", k);
    args.emplace_back("ROWS", tile_rows(rows));
    args.emplace_back("TOTAL", rows);
    const int row_tiles = rows > max_tile_rows ? 2 : 1;
    int tiles = 0;
    for (int i = 0; i < count; ++i) {
        const auto& p = ps[i];
        inputs.push_back(p.weight);
        inputs.push_back(p.scales);
        inputs.push_back(p.biases);
        const int n = p.weight.shape(0);
        shapes.push_back({rows, n});
        dtypes.push_back(x.dtype());
        args.emplace_back(kNNames[i], n);
        tiles += n / 8;
    }
    const auto& kernel = affine_kernel(count, ps[0].quant.bits, ps[0].quant.group_size);
    ++counts.calls[rows];
    counts.matrices += count;
    if (rows >= 2 && static_cast<size_t>(rows) < vf::row_exact_qmv::calls.size()) {
        vf::row_exact_qmv::calls[rows] += static_cast<uint64_t>(count);
    }
    return kernel(inputs, shapes, dtypes, {32, 2 * row_tiles, tiles}, {32, 2, 1}, args,
                  std::nullopt, false, {});
}

inline std::vector<Array> dispatch_bf16_pair(const Array& x, const Array& w0, const Array& w1) {
    const int rows = x.shape(0);
    const int k = x.shape(1);
    const int n0 = w0.shape(0);
    const int n1 = w1.shape(0);
    const int row_tiles = rows > max_tile_rows ? 2 : 1;
    const int tiles = (n0 + n1) / 8;
    ++counts.bf16_pair_calls[rows];
    counts.matrices += 2;
    return bf16_pair_kernel()(
        {x, w0, w1}, {{rows, n0}, {rows, n1}}, {mx::bfloat16, mx::bfloat16},
        {32, 2 * row_tiles, tiles}, {32, 2, 1},
        {{"K", k}, {"ROWS", tile_rows(rows)}, {"TOTAL", rows}, {"N0", n0}, {"N1", n1}},
        std::nullopt, false, {});
}

inline bool same_bits(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    const auto bits = a.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return mx::array_equal(mx::view(a, bits), mx::view(b, bits)).item<bool>();
}

struct ProbeKey {
    int k = 0;
    int rows = 0;
    int bits = 0;
    int gs = 0;
    int count = 0;
    bool exact = false;
    bool bf16 = false;
    std::array<int, 3> ns{};
    auto operator<=>(const ProbeKey&) const = default;
};

inline std::mutex& status_mutex() {
    static std::mutex mutex;
    return mutex;
}

inline std::map<ProbeKey, bool>& statuses() {
    static std::map<ProbeKey, bool> map;
    return map;
}

inline mx::Stream probe_stream() {
    static thread_local const auto stream = vf::new_stream(mx::Device::gpu);
    return stream;
}

template <class Check>
bool qualified(const ProbeKey& key, Check&& check) {
    thread_local std::map<ProbeKey, bool> tl_cache;
    if (auto it = tl_cache.find(key); it != tl_cache.end()) {
        return it->second;
    }
    {
        std::lock_guard lock(status_mutex());
        if (auto it = statuses().find(key); it != statuses().end()) {
            tl_cache.emplace(key, it->second);
            return it->second;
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
        mx::synchronize();
        const auto stream = probe_stream();
        const StreamDrainGuard drain{stream};
        const mx::StreamContext scope(stream);
        ok = check();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: attention multi_qmv probe threw: %s\n", error.what());
        ok = false;
    }
    ++counts.probes;
    if (!ok) {
        ++counts.probe_failures;
    }
    bool verdict = ok;
    {
        std::lock_guard lock(status_mutex());
        verdict = statuses().emplace(key, ok).first->second;
    }
    tl_cache.emplace(key, verdict);
    return verdict;
}

inline std::optional<std::vector<Array>> try_affine(const Weights& weights, const Array& x,
                                                    bool exact_lanes,
                                                    std::span<const std::string> prefixes) {
    if (prefixes.size() < 2 || prefixes.size() > 3 ||
        precision::current().routing.row_exact_qmv == precision::Override::disabled) {
        return std::nullopt;
    }
    const int rows = x.shape(0);
    const int k = x.shape(1);
    std::vector<Projection> ps;
    ps.reserve(prefixes.size());
    bool any_wide = false;
    ProbeKey key{};
    key.k = k;
    key.rows = rows;
    key.count = static_cast<int>(prefixes.size());
    key.exact = exact_lanes;
    for (size_t i = 0; i < prefixes.size(); ++i) {
        auto bound = bind_affine(weights, prefixes[i], k, x.dtype());
        if (!bound) {
            return std::nullopt;
        }
        if (!ps.empty() && (bound->quant.bits != ps[0].quant.bits ||
                            bound->quant.group_size != ps[0].quant.group_size)) {
            return std::nullopt;
        }
        const int n = bound->weight.shape(0);
        // Keep narrow projections under 1024 on fused row-exact multi-QMV to avoid extra NAX dispatches and keep KV and indexer outputs exact.
        if (n >= 1024 && n % 128 == 0) {
            any_wide = true;
        }
        key.ns[i] = n;
        ps.push_back(std::move(*bound));
    }
    key.bits = ps[0].quant.bits;
    key.gs = ps[0].quant.group_size;
    if (any_wide && nax_verify_active(key.gs)) {
        return std::nullopt;
    }
    struct RestoreRowExactCounters {
        int r;
        uint64_t calls;
        uint64_t paired_four;
        uint64_t register_tile;
        uint64_t multi_calls;
        uint64_t multi_matrices;
        explicit RestoreRowExactCounters(int rows_)
            : r(rows_),
              calls(vf::row_exact_qmv::calls[rows_]),
              paired_four(vf::row_exact_qmv::paired_four_calls),
              register_tile(vf::row_exact_qmv::register_tile_calls),
              multi_calls(counts.calls[rows_]),
              multi_matrices(counts.matrices) {}
        ~RestoreRowExactCounters() {
            vf::row_exact_qmv::calls[r] = calls;
            vf::row_exact_qmv::paired_four_calls = paired_four;
            vf::row_exact_qmv::register_tile_calls = register_tile;
            counts.calls[r] = multi_calls;
            counts.matrices = multi_matrices;
        }
    };
    const bool ok = qualified(key, [&] {
        const RestoreRowExactCounters restore(rows);
        std::optional<precision::Scope> exact_probe;
        if (precision::detail::active != nullptr &&
            precision::current().phase == precision::Phase::decode &&
            precision::current().has(precision::c_verify_nax_qmv)) {
            auto exact_ctx = precision::current();
            exact_ctx.plan &= ~precision::c_verify_nax_qmv;
            exact_probe.emplace(exact_ctx);
        }
        const auto probe_x = mx::astype(
            mx::random::normal({rows, k}, mx::float32, 0.0f, 1.0f,
                               mx::random::key(0x6174746eu + k + rows)),
            x.dtype());
        mx::eval(probe_x);
        const auto fused = dispatch_affine(probe_x, ps);
        for (size_t i = 0; i < ps.size(); ++i) {
            const auto stock = weights.linear(probe_x, prefixes[i], exact_lanes);
            if (!same_bits(fused[i], stock)) {
                return false;
            }
        }
        return true;
    });
    if (!ok) {
        return std::nullopt;
    }
    return dispatch_affine(x, ps);
}

inline std::optional<std::vector<Array>> try_bf16_pair(const Weights& weights, const Array& x,
                                                       bool exact_lanes,
                                                       const std::string& prefix_a,
                                                       const std::string& prefix_b) {
    const int rows = x.shape(0);
    const int k = x.shape(1);
    auto wa = bind_bf16_narrow(weights, prefix_a, k);
    auto wb = bind_bf16_narrow(weights, prefix_b, k);
    if (!wa || !wb) {
        return std::nullopt;
    }
    ProbeKey key{};
    key.k = k;
    key.rows = rows;
    key.count = 2;
    key.exact = exact_lanes;
    key.bf16 = true;
    key.ns[0] = wa->shape(0);
    key.ns[1] = wb->shape(0);
    const int trials = (rows * (wa->shape(0) + wb->shape(0)) < 256) ? 4 : 1;
    const bool ok = qualified(key, [&] {
        const uint64_t saved_calls = counts.bf16_pair_calls[rows];
        const uint64_t saved_matrices = counts.matrices;
        struct RestoreBf16 {
            int r;
            uint64_t c;
            uint64_t m;
            ~RestoreBf16() {
                counts.bf16_pair_calls[r] = c;
                counts.matrices = m;
            }
        } restore{rows, saved_calls, saved_matrices};
        for (int t = 0; t < trials; ++t) {
            const auto probe_x = mx::astype(
                mx::random::normal({rows, k}, mx::float32, 0.0f, 1.0f,
                                   mx::random::key(0x61626266u + k + rows + uint32_t(t) * 997u)),
                mx::bfloat16);
            mx::eval(probe_x);
            const auto fused = dispatch_bf16_pair(probe_x, *wa, *wb);
            if (!same_bits(fused[0], weights.linear(probe_x, prefix_a, exact_lanes)) ||
                !same_bits(fused[1], weights.linear(probe_x, prefix_b, exact_lanes))) {
                return false;
            }
        }
        return true;
    });
    if (!ok) {
        return std::nullopt;
    }
    return dispatch_bf16_pair(x, *wa, *wb);
}

} // namespace multi_qmv

inline DeltaInputs delta_inputs(const Weights& weights, const std::string& prefix, const Array& x,
                                bool exact_lanes = false) {
    const std::string p_qkv = prefix + ".in_proj_qkv";
    const std::string p_z = prefix + ".in_proj_z";
    const std::string p_a = prefix + ".in_proj_a";
    const std::string p_b = prefix + ".in_proj_b";
    if (multi_qmv::enabled() && multi_qmv::input_ok(x, exact_lanes, true)) {
        if (auto fused = multi_qmv::try_bf16_pair(weights, x, exact_lanes, p_a, p_b)) {
            return {weights.linear(x, p_qkv, exact_lanes),
                    weights.linear(x, p_z, exact_lanes),
                    std::move((*fused)[0]), std::move((*fused)[1])};
        }
        if (multi_qmv::input_ok(x, exact_lanes, false)) {
            const std::array<std::string, 2> ab{p_a, p_b};
            if (auto fused = multi_qmv::try_affine(weights, x, exact_lanes, ab)) {
                return {weights.linear(x, p_qkv, exact_lanes),
                        weights.linear(x, p_z, exact_lanes),
                        std::move((*fused)[0]), std::move((*fused)[1])};
            }
        }
    }
    return {weights.linear(x, p_qkv, exact_lanes),
            weights.linear(x, p_z, exact_lanes),
            weights.linear(x, p_a, exact_lanes),
            weights.linear(x, p_b, exact_lanes)};
}

inline gdn::Prework delta_prework_stock(const Array& qkv, const Array& history,
                                          const Array& conv_weight, DeltaVariant variant,
                                          bool own_tail) {
    constexpr int key_dim = gdn_key_heads * gdn_head_dim;
    const int channels = qkv.shape(1);
    const int value_heads = channels / gdn_head_dim - 2 * gdn_key_heads;
    const int rows = qkv.shape(0);
    auto conv_input = mx::concatenate({history, qkv}, 0);
    auto next_tail = prefill_tail_rows(conv_input, rows, own_tail);
    auto convolved = [&] {
        if (rows == 1 && (conv_weight.dtype() == mx::bfloat16 ||
                          conv_weight.dtype() == mx::float16)) {
            // oMLX decode accumulates the four depthwise taps in float32.
            auto taps = mx::transpose(mx::squeeze(conv_weight, -1));
            return mx::astype(mx::sum(mx::astype(taps, mx::float32) *
                                     mx::astype(conv_input, mx::float32), 0, true),
                              qkv.dtype());
        }
        return mx::squeeze(mx::conv1d(mx::expand_dims(conv_input, 0),
                                     conv_weight, 1, 0, 1, channels), 0);
    }();
    auto activated = convolved * mx::sigmoid(convolved);
    auto q = mx::reshape(mx::slice(activated, {0, 0}, {rows, key_dim}),
                         {1, rows, gdn_key_heads, gdn_head_dim});
    auto k = mx::reshape(mx::slice(activated, {0, key_dim}, {rows, 2 * key_dim}),
                         q.shape());
    auto v = mx::reshape(mx::slice(activated, {0, 2 * key_dim}, {rows, channels}),
                         {1, rows, value_heads, gdn_head_dim});

    const float scale = 1.0f / std::sqrt(gdn_head_dim);
    if (variant == DeltaVariant::DenseQwen) {
        // The Qwen3.5 reference implements L2 through RMSNorm in the input dtype.
        q = Array(scale * scale, q.dtype()) *
            mx::fast::rms_norm(q, std::nullopt, eps / gdn_head_dim);
        k = Array(scale, k.dtype()) *
            mx::fast::rms_norm(k, std::nullopt, eps / gdn_head_dim);
    } else {
        auto l2_normalize = [](const Array& input) {
            return input * mx::rsqrt(mx::sum(mx::square(input), -1, true) +
                                     Array(eps, input.dtype()));
        };
        q = l2_normalize(q) * Array(scale, q.dtype());
        k = l2_normalize(k);
    }
    return {std::move(q), std::move(k), std::move(v), std::move(next_tail)};
}

inline std::atomic<uint64_t> gdn_decay_beta_calls{0};

// Set VESPERFORGE_GDN_DECAY_BETA=0 to select the stock GDN decay and beta path.
inline bool gdn_decay_beta_enabled() {
    const auto* value = std::getenv("VESPERFORGE_GDN_DECAY_BETA");
    return (!value || std::string_view(value) != "0") &&
           mx::default_device() == mx::Device::gpu;
}

inline std::vector<Array> gdn_decay_beta_stock(const Array& a, const Array& b,
                                               const Array& dt_bias, const Array& rate_log,
                                               mx::StreamOrDevice stream = {}) {
    auto step = mx::add(a, dt_bias, stream);
    auto rate = mx::exp(mx::astype(rate_log, mx::float32, stream), stream);
    auto decay = mx::exp(mx::multiply(mx::negative(rate, stream),
                                      mx::logaddexp(step, Array(0, step.dtype()), stream),
                                      stream),
                         stream);
    auto beta = mx::sigmoid(b, stream);
    return {mx::expand_dims(decay, 0, stream), mx::expand_dims(beta, 0, stream)};
}

inline std::vector<Array> gdn_decay_beta_fused(const Array& a, const Array& b,
                                               const Array& dt_bias, const Array& rate_log,
                                               mx::StreamOrDevice stream = {},
                                               bool record_call = true) {
    static const auto kernel = vf::metal_kernel(
        "vf_gdn_decay_beta", {"a", "b", "dt_bias", "A_log"}, {"decay", "beta"}, R"metal(
        #pragma clang fp contract(off)
        const uint head = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        if (row >= uint(Rows)) return;
        const size_t idx = size_t(row) * size_t(HV) + size_t(head);
        float softplus_f;
        if constexpr (DT_F32) {
            const float step = float(a[idx]) + float(dt_bias[head]);
            const float neg_abs = -metal::abs(step);
            const float positive = metal::max(step, 0.0f);
            const float exp_term = metal::precise::exp(neg_abs);
            const float xp1 = 1.0f + exp_term;
            float log_val = exp_term;
            if (xp1 == metal::numeric_limits<float>::max()) {
                log_val = metal::numeric_limits<float>::max();
            } else if (xp1 != 1.0f) {
                log_val = exp_term * (metal::precise::log(xp1) / (xp1 - 1.0f));
            }
            softplus_f = positive + log_val;
        } else {
            const T step = T(float(a[idx]) + float(dt_bias[head]));
            const T neg_abs = -metal::abs(step);
            const T positive = metal::max(step, T(0));
            const T exp_term = T(metal::precise::exp(float(neg_abs)));
            const float xp1 = 1.0f + float(exp_term);
            float log_val = float(exp_term);
            if (xp1 == metal::numeric_limits<float>::max()) {
                log_val = metal::numeric_limits<float>::max();
            } else if (xp1 != 1.0f) {
                log_val = float(exp_term) * (metal::log(xp1) / (xp1 - 1.0f));
            }
            softplus_f = float(T(float(positive) + float(T(log_val))));
        }
        const float rate = metal::precise::exp(float(A_log[head]));
        decay[idx] = metal::precise::exp(-(rate * softplus_f));
        const T bv = b[idx];
        const auto by = T(1) / (T(1) + metal::precise::exp(metal::abs(bv)));
        beta[idx] = (bv < T(0)) ? by : (T(1) - by);
        )metal");
    const int rows = a.shape(0);
    const int hv = a.shape(1);
    const int rpt = rows >= 8 ? (hv <= 32 ? 8 : 4) : 1;
    const int grid_rows = ((rows + rpt - 1) / rpt) * rpt;
    const bool dt_f32 = dt_bias.dtype() == mx::float32;
    if (record_call) {
        gdn_decay_beta_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return kernel({a, b, dt_bias, rate_log}, {{1, rows, hv}, {1, rows, hv}},
                  {mx::float32, b.dtype()}, {hv, grid_rows, 1}, {hv, rpt, 1},
                  {{"T", a.dtype()}, {"A", rate_log.dtype()}, {"DT_F32", dt_f32},
                   {"HV", hv}, {"Rows", rows}},
                  std::nullopt, false, stream);
}

inline bool gdn_decay_beta_probe(bool rate_f32, bool dt_f32) {
    struct StreamDrainGuard {
        mx::Stream s;
        ~StreamDrainGuard() noexcept {
            try {
                mx::synchronize(s);
            } catch (...) {
            }
        }
    };
    try {
        const auto stream = vf::new_stream(mx::Device::gpu);
        const StreamDrainGuard drain{stream};
        constexpr int rows = 16;
        constexpr int hv = 48;
        const auto a = mx::astype(
            mx::random::normal({rows, hv}, mx::float32, 0.0f, 3.0f, mx::random::key(8101u), stream),
            mx::bfloat16, stream);
        const auto b = mx::astype(
            mx::random::normal({rows, hv}, mx::float32, 0.0f, 5.0f, mx::random::key(8102u), stream),
            mx::bfloat16, stream);
        const auto dt_bias = mx::astype(
            mx::random::normal({hv}, mx::float32, 0.0f, 1.0f, mx::random::key(8103u), stream),
            dt_f32 ? mx::float32 : mx::bfloat16, stream);
        const auto rate_log = mx::astype(
            mx::random::normal({hv}, mx::float32, 0.0f, 0.5f, mx::random::key(8104u), stream),
            rate_f32 ? mx::float32 : mx::bfloat16, stream);
        const auto actual = gdn_decay_beta_fused(a, b, dt_bias, rate_log, stream, false);
        const auto expected = gdn_decay_beta_stock(a, b, dt_bias, rate_log, stream);
        const auto ok_decay = mx::array_equal(mx::view(actual[0], mx::uint32, stream),
                                              mx::view(expected[0], mx::uint32, stream), false, stream);
        const auto ok_beta = mx::array_equal(mx::view(actual[1], mx::uint16, stream),
                                             mx::view(expected[1], mx::uint16, stream), false, stream);
        mx::eval(ok_decay, ok_beta);
        return ok_decay.item<bool>() && ok_beta.item<bool>();
    } catch (const std::exception&) {
        return false;
    }
}

inline bool gdn_decay_beta_qualified(mx::Dtype rate_dtype, mx::Dtype dt_dtype = mx::bfloat16) {
    if ((rate_dtype != mx::float32 && rate_dtype != mx::bfloat16) ||
        (dt_dtype != mx::float32 && dt_dtype != mx::bfloat16)) {
        return false;
    }
    if (dt_dtype == mx::float32 && !gdn::fp32_params_enabled()) {
        return false;
    }
    const bool rate_f32 = rate_dtype == mx::float32;
    const bool dt_f32 = dt_dtype == mx::float32;
    const size_t slot = (rate_f32 ? 2u : 0u) + (dt_f32 ? 1u : 0u);
    static std::array<std::once_flag, 4> flags{};
    static std::array<bool, 4> matched{};
    std::call_once(flags[slot], [&] {
        matched[slot] = gdn_decay_beta_probe(rate_f32, dt_f32);
    });
    return matched[slot];
}

struct DeltaScanResult {
    Array y;
    std::optional<Array> own_tail;
};

inline DeltaScanResult delta_state_scan(
    const Weights& weights, const std::string& prefix,
    const DeltaInputs& input, AttentionCache& cache,
    DeltaVariant variant,
    const std::pair<Array, Array>* precomputed_decay_beta = nullptr) {
    constexpr int tail = conv_width - 1;
    const auto& [qkv, z_rows, a, b] = input;
    const int rows = qkv.shape(0);
    const int value_heads = z_rows.shape(1) / gdn_head_dim;
    const int channels = qkv.shape(1);
    const bool dense_variant = variant == DeltaVariant::DenseQwen;

    auto history = cache.conv_tail ? *cache.conv_tail : mx::zeros({tail, channels}, qkv.dtype());
    const auto& conv_weight = weights.get(prefix + ".conv1d.weight");
    const bool own_tail = rows > 1 && own_prefill_tails();
    auto [q, k, v, next_tail] = own_tail &&
            gdn::prefill_prework_enabled() &&
            (!dense_variant || gdn::dense_available()) &&
            gdn::prefill_prework_eligible(qkv, history, conv_weight)
        ? (dense_variant
               ? gdn::prefill_prework<true>(qkv, history, conv_weight, eps)
               : gdn::prefill_prework<false>(qkv, history, conv_weight, eps))
        : delta_prework_stock(qkv, history, conv_weight, variant, own_tail);
    Array decay = mx::zeros({0}, mx::float32);
    Array beta = mx::zeros({0}, mx::bfloat16);
    if (precomputed_decay_beta) {
        decay = precomputed_decay_beta->first;
        beta = precomputed_decay_beta->second;
    } else {
        const auto& dt_bias = weights.get(prefix + ".dt_bias");
        const auto& rate_log = weights.get(prefix + ".A_log");
        const bool decay_beta_ok = gdn_decay_beta_enabled() &&
            a.dtype() == mx::bfloat16 && b.dtype() == mx::bfloat16 &&
            (dt_bias.dtype() == mx::bfloat16 || dt_bias.dtype() == mx::float32) &&
            (rate_log.dtype() == mx::bfloat16 || rate_log.dtype() == mx::float32) &&
            a.ndim() == 2 && b.shape() == a.shape() &&
            dt_bias.shape() == mx::Shape{value_heads} && rate_log.shape() == mx::Shape{value_heads} &&
            value_heads > 0 && value_heads <= 1024 &&
            gdn_decay_beta_qualified(rate_log.dtype(), dt_bias.dtype());
        auto decay_beta = decay_beta_ok
            ? gdn_decay_beta_fused(a, b, dt_bias, rate_log)
            : gdn_decay_beta_stock(a, b, dt_bias, rate_log);
        decay = std::move(decay_beta[0]);
        beta = std::move(decay_beta[1]);
    }
    auto result = delta_scan(
        q, k, v, decay, beta,
        cache.recurrent, rows >= 64 && gdn::tb12_enabled());
    cache.conv_tail = std::move(next_tail);
    cache.recurrent = std::move(result[1]);
    return {std::move(result[0]),
            own_tail ? std::optional<Array>(*cache.conv_tail) : std::nullopt};
}

// Each sequence owns its convolution history and recurrent state.
inline Array delta_state(const Weights& weights, const std::string& prefix,
                         const DeltaInputs& input, AttentionCache& cache,
                         DeltaVariant variant, bool fused_decode) {
    constexpr int tail = conv_width - 1;
    const auto& [qkv, z_rows, a, b] = input;
    const int rows = qkv.shape(0);
    // Keep the 4096-row GDN kernel limit inside the recurrent layer. The surrounding
    // projections, hyper connections and MoE still see the entire cohort segment.
    constexpr int gdn_tile_rows = 4096;
    if (variant == DeltaVariant::FlashNext && rows > gdn_tile_rows &&
        mx::default_device() == mx::Device::gpu) {
        std::vector<Array> outputs;
        for (int offset = 0; offset < rows; offset += gdn_tile_rows) {
            outputs.push_back(delta_state(weights, prefix,
                                          input.segment(offset, std::min(gdn_tile_rows, rows - offset)),
                                          cache, variant, fused_decode));
        }
        return mx::concatenate(std::move(outputs), 0);
    }
    // 48 value heads (80B, dense 27B) or 32 (35B-A3B); 16 key heads in both.
    const int value_heads = z_rows.shape(1) / gdn_head_dim;
    const int value_dim = value_heads * gdn_head_dim;
    const int channels = qkv.shape(1);
    auto z = mx::reshape(z_rows, {1, rows, value_heads, gdn_head_dim});

    auto history = cache.conv_tail ? *cache.conv_tail : mx::zeros({tail, channels}, qkv.dtype());
    const auto& conv_weight = weights.get(prefix + ".conv1d.weight");
    const auto dtype = qkv.dtype();
    const bool dense_variant = variant == DeltaVariant::DenseQwen;
    if (fused_decode && rows == 1 &&
        mx::default_device() == mx::Device::gpu &&
        dtype == mx::bfloat16 &&
        cache.conv_tail && cache.recurrent && cache.recurrent->dtype() == mx::float32 &&
        gdn::supported_value_heads(value_heads) && channels == gdn::channels_for(value_heads) &&
        cache.recurrent->shape() == gdn::recurrent_shape(value_heads) &&
        dtype == conv_weight.dtype() && dtype == history.dtype() &&
        dtype == z.dtype() && dtype == a.dtype() && dtype == b.dtype() &&
        (!dense_variant || gdn::dense_available())) {
        const auto& norm = weights.get(prefix + ".norm.weight");
        const auto& rate_log = weights.get(prefix + ".A_log");
        const auto& step_bias = weights.get(prefix + ".dt_bias");
        if (gdn::fp32_params_qualified(dense_variant, dtype, step_bias.dtype(), norm.dtype()) &&
            (dtype == rate_log.dtype() || rate_log.dtype() == mx::float32)) {
            auto result = dense_variant
                ? gdn::decode<true>(qkv, z, b, a, history, conv_weight, rate_log, step_bias,
                                    *cache.recurrent, norm, eps)
                : gdn::decode<false>(qkv, z, b, a, history, conv_weight, rate_log, step_bias,
                                     *cache.recurrent, norm, eps);
            cache.conv_tail = std::move(result[0]);
            cache.recurrent = std::move(result[1]);
            return result[2];
        }
    }

    auto scan = delta_state_scan(weights, prefix, input, cache, variant);
    const auto& norm = weights.get(prefix + ".norm.weight");
    auto out = gdn_out_norm::run(scan.y, z, norm, eps, dense_variant);
    auto flat = mx::reshape(out, {rows, value_dim});
    return variant == DeltaVariant::DenseQwen && scan.own_tail
        ? mx::depends({flat}, {*scan.own_tail})[0] : flat;
}

// `VESPERFORGE_GDN_MULTISTEP=0` keeps one fused decode launch per row and lane.
inline bool gdn_multistep_enabled() {
    const auto* value = std::getenv("VESPERFORGE_GDN_MULTISTEP");
    return !value || std::string_view(value) != "0";
}

// Decode `steps` consecutive rows for each of 1..4 sessions in one GDN launch. Input rows
// are ordered by (lane, step). The recurrent state stays in registers across a lane's rows,
// so rows 1.. never re-read the state row 0 wrote; the states after rows 0 .. steps - 2 are
// written out of band and handed to `checkpoint(lane, step, cache)` (with the lane's cache
// holding that state) for rollback marks. Bit-identical to the serial one-row launches.
// Returns nullopt when the fused route does not apply; the caller keeps the serial path.
inline std::optional<Array> delta_state_rows(
    const Weights& weights, const std::string& prefix, const DeltaInputs& input,
    std::span<AttentionCache* const> caches, int steps, DeltaVariant variant, bool fused_decode,
    const std::function<void(int, int, const AttentionCache&)>& checkpoint = {}) {
    const int lanes = static_cast<int>(caches.size());
    const auto& [qkv, z_rows, a, b] = input;
    if (!fused_decode || !gdn_multistep_enabled() || lanes < 1 ||
        lanes > gdn_multistep::max_split_lanes || steps < 1 || steps > 16 || lanes * steps < 2 ||
        mx::default_device() != mx::Device::gpu || qkv.ndim() != 2 ||
        qkv.shape(0) != lanes * steps || qkv.dtype() != mx::bfloat16) {
        return std::nullopt;
    }
    const int value_heads = z_rows.shape(1) / gdn_head_dim;
    const int channels = qkv.shape(1);
    const auto dtype = qkv.dtype();
    const bool dense_variant = variant == DeltaVariant::DenseQwen;
    const auto& conv_weight = weights.get(prefix + ".conv1d.weight");
    const auto& norm = weights.get(prefix + ".norm.weight");
    const auto& rate_log = weights.get(prefix + ".A_log");
    const auto& step_bias = weights.get(prefix + ".dt_bias");
    if (!gdn::supported_value_heads(value_heads) || channels != gdn::channels_for(value_heads) ||
        dtype != conv_weight.dtype() || dtype != z_rows.dtype() || dtype != a.dtype() ||
        dtype != b.dtype() ||
        !gdn::fp32_params_qualified(dense_variant, dtype, step_bias.dtype(), norm.dtype()) ||
        (dtype != rate_log.dtype() && rate_log.dtype() != mx::float32) ||
        (dense_variant && !gdn::dense_available())) {
        return std::nullopt;
    }
    std::vector<Array> tails, states;
    for (auto* cache : caches) {
        if (!cache || !cache->conv_tail || !cache->recurrent ||
            cache->recurrent->dtype() != mx::float32 ||
            cache->recurrent->shape() != gdn::recurrent_shape(value_heads) ||
            cache->conv_tail->dtype() != dtype ||
            cache->conv_tail->shape() != mx::Shape{conv_width - 1, channels}) {
            return std::nullopt;
        }
        tails.push_back(*cache->conv_tail);
        states.push_back(*cache->recurrent);
    }
    const bool save = steps > 1 && static_cast<bool>(checkpoint);
    std::vector<Array> conv_out, state_out;
    std::optional<Array> out;
    std::function<std::pair<Array, Array>(int, int)> saved;
    if (lanes == 1) {
        auto result = gdn_multistep::decode(qkv, z_rows, b, a, tails[0], conv_weight, rate_log,
                                            step_bias, states[0], norm, eps, 1, steps,
                                            dense_variant, save);
        conv_out.push_back(result.lane_conv_out(0));
        state_out.push_back(result.state_out);
        out = result.out;
        if (save) {
            saved = [result](int lane, int step) {
                return std::pair{result.lane_conv_checkpoint(lane, step),
                                 result.lane_state_checkpoint(lane, step)};
            };
        }
    } else {
        auto result = gdn_multistep::decode_split(qkv, z_rows, b, a, tails, conv_weight, rate_log,
                                                  step_bias, states, norm, eps, steps,
                                                  dense_variant, save);
        conv_out = result.conv_out;
        state_out = result.state_out;
        out = result.out;
        if (save) {
            saved = [result](int lane, int step) {
                return std::pair{result.lane_conv_checkpoint(lane, step),
                                 result.lane_state_checkpoint(lane, step)};
            };
        }
    }
    for (int n = 0; n < lanes; ++n) {
        auto& cache = *caches[n];
        if (save) {
            for (int step = 0; step + 1 < steps; ++step) {
                auto [tail, state] = saved(n, step);
                cache.conv_tail = std::move(tail);
                cache.recurrent = std::move(state);
                checkpoint(n, step, cache);
            }
        }
        cache.conv_tail = std::move(conv_out[n]);
        cache.recurrent = std::move(state_out[n]);
    }
    return out;
}

inline Array gated_delta(const Weights& weights, const std::string& prefix,
                         const Array& x, AttentionCache& cache,
                         DeltaVariant variant = DeltaVariant::FlashNext,
                         bool fused_decode = gdn::decode_enabled()) {
    auto out = delta_state(weights, prefix, delta_inputs(weights, prefix, x), cache, variant, fused_decode);
    auto projected = weights.linear(out, prefix + ".out_proj");
    // The existing chunk evaluation also materializes the independent tail.
    return variant == DeltaVariant::FlashNext && x.shape(0) > 1 && own_prefill_tails()
        ? mx::depends({projected}, {*cache.conv_tail})[0] : projected;
}

inline Array kv_grow_append(const std::optional<Array>& old, const Array& block, int past,
                            int capacity, int min_auto_capacity = 262144,
                            int mode_override = -2);

inline Array kv_grow_prefix(const Array& old, int past, int capacity,
                            int min_auto_capacity = 262144, int mode_override = -2);

// Set VESPERFORGE_QSA_FUSED_INDEX_GROW=0 to fall back to stock index bank allocation,
// or =1 to force fused growth and eager per-layer release at >= 16384 blocks.
// Unset (-1, auto) decouples prefix growth and release from the incoming block at >= 16384 blocks.
inline int fused_index_grow_mode() {
    const auto* value = std::getenv("VESPERFORGE_QSA_FUSED_INDEX_GROW");
    if (!value || value[0] == '\0') {
        return -1;
    }
    if (value[0] == '0' && value[1] == '\0') {
        return 0;
    }
    if (value[0] == '1' && value[1] == '\0') {
        return 1;
    }
    return -1;
}

inline constexpr int index_eager_release_min_blocks(int mode) {
    if (mode == 0) return std::numeric_limits<int>::max();
    return 16384;
}

// Grow pooled index banks by powers of two from 256 to 16384 blocks (64K tokens), then in
// fixed 16384-block slabs, jumping directly to max_capacity blocks when within one doubling.
inline constexpr int index_bank_capacity(int end, int max_capacity) {
    constexpr int min_blocks = 256;
    constexpr uint64_t slab_blocks = 16384;
    const uint64_t safe_end = static_cast<uint64_t>(std::max(end, 1));
    const uint64_t growth = safe_end <= slab_blocks
        ? static_cast<uint64_t>(std::bit_ceil(static_cast<unsigned>(std::max(end, min_blocks))))
        : ((safe_end + slab_blocks - 1) / slab_blocks) * slab_blocks;
    if (max_capacity > 0) {
        const uint64_t limit_blocks =
            static_cast<uint64_t>(std::max(end, (max_capacity - 1) / block_size + 1));
        if (growth >= limit_blocks || limit_blocks <= 2ull * safe_end) {
            return static_cast<int>(limit_blocks);
        }
    }
    if (growth > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw std::length_error("index bank capacity is too large");
    }
    return static_cast<int>(growth);
}

inline Array index_prefix(const AttentionCache& cache) {
    const auto& bank = *cache.index_keys;
    if (!cache.index_bank_rows || cache.index_bank_rows == bank.shape(0)) {
        return bank;
    }
    return mx::slice(bank, {0, 0}, {cache.index_bank_rows, index_head_dim});
}

inline void append_pooled_index(AttentionCache& cache, const Array& pooled, bool bank) {
    const auto block = cache.index_keys ? mx::astype(pooled, cache.index_keys->dtype()) : pooled;
    const int start = cache.index_keys ? index_prefix(cache).shape(0) : 0;
    // Rows from `start` on are rewritten (after a rollback they may differ from the mirror).
    cache.index_f32_rows = std::min(cache.index_f32_rows, start);
    if (!bank) {
        cache.index_keys = cache.index_keys ? mx::concatenate({index_prefix(cache), block}, 0) : block;
        cache.index_bank_rows = 0;
        return;
    }
    const int end = start + pooled.shape(0);
    if (!cache.index_keys || !cache.index_bank_rows || cache.index_keys->shape(0) < end) {
        const int idx_mode = fused_index_grow_mode();
        if (idx_mode != 0) {
            const int capacity = index_bank_capacity(end, cache.max_capacity);
            const bool replacing = cache.index_keys.has_value();
            const int eager_min = index_eager_release_min_blocks(idx_mode);
            if (idx_mode == -1 && replacing && mx::default_device() == mx::Device::gpu &&
                capacity >= eager_min) {
                if (start == 0) {
                    const bool had_rows = cache.index_keys->shape(0) > 0;
                    cache.index_keys.reset();
                    if (had_rows) {
                        mx::synchronize();
                        mx::clear_cache();
                    }
                    auto grown = kv_grow_append(std::nullopt, mx::expand_dims(block, 0), 0,
                                                capacity, 16384, idx_mode);
                    cache.index_keys = mx::squeeze(std::move(grown), 0);
                } else {
                    Array old3d = mx::expand_dims(*cache.index_keys, 0);
                    Array grown3d = kv_grow_prefix(old3d, start, capacity, 16384, idx_mode);
                    Array bank2d = mx::squeeze(std::move(grown3d), 0);
                    old3d = Array(0.0f);
                    cache.index_keys.reset();
                    mx::eval(bank2d);
                    mx::synchronize();
                    mx::clear_cache();
                    cache.index_keys = mx::slice_update(std::move(bank2d), block, {start, 0},
                                                        {end, index_head_dim});
                }
            } else {
                std::optional<Array> old;
                if (start > 0) {
                    old = mx::expand_dims(*cache.index_keys, 0);
                }
                auto grown = kv_grow_append(old, mx::expand_dims(block, 0), start, capacity,
                                            16384, idx_mode);
                old.reset();
                cache.index_keys = mx::squeeze(std::move(grown), 0);
                // Retire the old bank before advancing to the next layer when memory is tight.
                if (replacing && mx::default_device() == mx::Device::gpu &&
                    capacity >= eager_min) {
                    mx::eval(*cache.index_keys);
                    mx::synchronize();
                    mx::clear_cache();
                }
            }
            ++qsa_singleton::bank_grows;
        } else {
            constexpr int growth_blocks = 256;
            const int capacity = cache.max_capacity > 0
                ? std::max(end, (cache.max_capacity - 1) / block_size + 1)
                : ((end + growth_blocks - 1) / growth_blocks) * growth_blocks;
            auto grown = mx::zeros({capacity, index_head_dim}, block.dtype());
            if (start) {
                grown = mx::slice_update(grown, index_prefix(cache), {0, 0}, {start, index_head_dim});
            }
            cache.index_keys = mx::slice_update(grown, block, {start, 0}, {end, index_head_dim});
            ++qsa_singleton::bank_grows;
        }
    } else {
        cache.index_keys = mx::slice_update(*cache.index_keys, block, {start, 0}, {end, index_head_dim});
    }
    cache.index_bank_rows = end;
    ++qsa_singleton::bank_updates;
}

// Set VESPERFORGE_QSA_INDEX_KEYS_FUSE=0 to select the stock pool4, centered_norm and rope path.
inline bool index_keys_fuse_enabled() {
    const auto* value = std::getenv("VESPERFORGE_QSA_INDEX_KEYS_FUSE");
    return (!value || std::string_view(value) != "0") &&
           mx::default_device() == mx::Device::gpu;
}

inline std::atomic<uint64_t> index_keys_fuse_calls{0};

inline std::vector<int64_t> index_keys_row_major_strides(const mx::Shape& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int d = static_cast<int>(shape.size()) - 2; d >= 0; --d) {
        strides[static_cast<size_t>(d)] =
            strides[static_cast<size_t>(d + 1)] * static_cast<int64_t>(shape[d + 1]);
    }
    return strides;
}

inline bool index_keys_strides_row_major(const Array& a, const std::vector<int64_t>& strides) {
    if (strides.size() != static_cast<size_t>(a.ndim()) || strides.empty() || strides.back() != 1) {
        return false;
    }
    int64_t expected = 1;
    for (int d = a.ndim() - 1; d >= 0; --d) {
        const int64_t st = strides[static_cast<size_t>(d)];
        if (st < 0 || (a.shape(d) > 1 && st != expected)) {
            return false;
        }
        expected *= a.shape(d);
    }
    return true;
}

inline bool index_keys_synthesize_strides(const Array& a, std::vector<int64_t>& out_strides,
                                          int depth = 0) {
    if (depth > 6 || a.ndim() < 1 || a.size() == 0) {
        return false;
    }
    if (a.status() != mx::array::Status::unscheduled) {
        const auto& strides = a.strides();
        if (strides.size() != static_cast<size_t>(a.ndim()) || strides.empty()) {
            return false;
        }
        for (const auto st : strides) {
            if (st < 0) {
                return false;
            }
        }
        out_strides.assign(strides.begin(), strides.end());
        return true;
    }
    if (!a.has_primitive()) {
        return false;
    }
    const std::string_view op = a.primitive().name();
    if (op == "Concatenate" || op == "CustomKernel" || op == "Matmul" ||
        op == "QuantizedMatmul" || op == "GatherQMM" || op == "TrellisNaxRowsSplit") {
        out_strides = index_keys_row_major_strides(a.shape());
        return true;
    }
    const auto& ins = a.inputs();
    if (op == "Slice") {
        if (ins.size() != 1) {
            return false;
        }
        const auto* sl = static_cast<const mx::Slice*>(&a.primitive());
        const auto [starts, ends, step] = sl->state();
        (void)starts;
        (void)ends;
        if (step.size() != static_cast<size_t>(a.ndim()) || step.empty() || step.back() != 1) {
            return false;
        }
        for (const auto s : step) {
            if (s <= 0) {
                return false;
            }
        }
        std::vector<int64_t> base_strides;
        if (!index_keys_synthesize_strides(ins[0], base_strides, depth + 1) ||
            base_strides.size() != step.size()) {
            return false;
        }
        out_strides.resize(step.size());
        for (size_t i = 0; i < step.size(); ++i) {
            out_strides[i] = base_strides[i] * static_cast<int64_t>(step[i]);
        }
        return true;
    }
    if (op == "Squeeze") {
        if (ins.size() != 1) {
            return false;
        }
        const auto& base = ins[0];
        std::vector<int64_t> base_strides;
        if (base.ndim() == 3 && base.shape(1) == 1 && a.ndim() == 2 &&
            base.shape(0) == a.shape(0) && base.shape(2) == a.shape(1) &&
            index_keys_synthesize_strides(base, base_strides, depth + 1) &&
            base_strides.size() == 3) {
            out_strides = {base_strides[0], base_strides[2]};
            return true;
        }
        return false;
    }
    if (op == "Reshape" || op == "ExpandDims" || op == "Copy" || op == "Contiguous" ||
        op == "AsType" || op == "SliceUpdate") {
        if (ins.empty()) {
            return false;
        }
        std::vector<int64_t> base_strides;
        if (!index_keys_synthesize_strides(ins[0], base_strides, depth + 1) ||
            !index_keys_strides_row_major(ins[0], base_strides)) {
            return false;
        }
        out_strides = index_keys_row_major_strides(a.shape());
        return true;
    }
    if (op == "Add" || op == "Multiply") {
        if (ins.size() != 2) {
            return false;
        }
        std::vector<int64_t> s0;
        std::vector<int64_t> s1;
        const bool ok0 = ins[0].shape() == a.shape() &&
                         index_keys_synthesize_strides(ins[0], s0, depth + 1) &&
                         index_keys_strides_row_major(ins[0], s0);
        const bool ok1 = ins[1].shape() == a.shape() &&
                         index_keys_synthesize_strides(ins[1], s1, depth + 1) &&
                         index_keys_strides_row_major(ins[1], s1);
        if ((ok0 && ok1) || (ok0 && ins[1].size() == 1) || (ok1 && ins[0].size() == 1)) {
            out_strides = index_keys_row_major_strides(a.shape());
            return true;
        }
        return false;
    }
    return false;
}

inline bool index_keys_fuse_eligible(const Array& raw, const Array& positions,
                                     const Array& k_norm_w) {
    if (raw.ndim() != 2 || raw.dtype() != mx::bfloat16 ||
        raw.shape(0) < block_size || raw.shape(1) != index_head_dim || raw.size() < 8 ||
        positions.ndim() != 2 || positions.shape(0) != raw.shape(0) || positions.shape(1) != 3 ||
        k_norm_w.ndim() != 1 || k_norm_w.shape(0) != index_head_dim || k_norm_w.size() < 8 ||
        (k_norm_w.dtype() != mx::bfloat16 && k_norm_w.dtype() != mx::float32)) {
        return false;
    }
    std::vector<int64_t> raw_strides;
    std::vector<int64_t> w_strides;
    return index_keys_synthesize_strides(raw, raw_strides) &&
           raw_strides.size() == 2 && raw_strides[0] >= 0 && raw_strides[1] == 1 &&
           index_keys_synthesize_strides(k_norm_w, w_strides) &&
           w_strides.size() == 1 && w_strides[0] == 1;
}

inline Array pool4_norm_rope_fused(const Array& raw, const Array& k_norm_w,
                                   const Array& cosine, const Array& sine,
                                   int blocks, int trig_stride,
                                   mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_qsa_pool4_norm_rope",
        {"raw", "weight", "cosine", "sine", "params"}, {"out"}, R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        const uint lane = thread_index_in_simdgroup;
        const uint blk = threadgroup_position_in_grid.y;
        const uint base = lane * 4u;
        const size_t r0 = size_t(blk * 4u) * size_t(raw_strides[0]);
        const size_t rs = size_t(raw_strides[0]);

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint t = 0u; t < 4u; ++t) {
            const vec<T, 4> rv = vec<T, 4>(*(const device packed_vec<T, 4>*)(
                raw + r0 + size_t(t) * rs + base));
            for (uint i = 0u; i < 4u; ++i) {
                acc[i] = acc[i] + float(rv[i]);
            }
        }
        float values[4];
        float sum = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {
            const T m = T(acc[i] * 0.25f);
            const float v = float(m);
            values[i] = v;
            sum += v * v;
        }
        sum = simd_sum(sum);
        const float inv = metal::precise::rsqrt(sum * (1.0f / 128.0f) + params[0]);
        const vec<W, 4> wv = vec<W, 4>(*(const device packed_vec<W, 4>*)(weight + base));
        T normed[4];
        for (uint i = 0u; i < 4u; ++i) {
            normed[i] = T((values[i] * inv) * (1.0f + float(wv[i])));
        }
        device T* row_out = out + size_t(blk) * 128u;
        const uint rot_col = (lane & 7u) * 4u;
        const size_t trig_base = size_t(blk * uint(TRIG_STRIDE)) * 32u + rot_col;
        const device C* rc = cosine + trig_base;
        const device C* rs_ptr = sine + trig_base;
        for (uint i = 0u; i < 4u; ++i) {
            const float self_f = float(normed[i]);
            const float mate_f = simd_shuffle_xor(self_f, 8u);
            if (lane < 8u) {
                if constexpr (YARN == 1) {
                    const T a = normed[i] * rc[i];
                    const T b = T(mate_f) * rs_ptr[i];
                    row_out[base + i] = a - b;
                } else {
                    const float a = self_f * rc[i];
                    const float b = mate_f * rs_ptr[i];
                    row_out[base + i] = T(a - b);
                }
            } else if (lane < 16u) {
                if constexpr (YARN == 1) {
                    const T a = normed[i] * rc[i];
                    const T b = T(mate_f) * rs_ptr[i];
                    row_out[base + i] = a + b;
                } else {
                    const float a = self_f * rc[i];
                    const float b = mate_f * rs_ptr[i];
                    row_out[base + i] = T(a + b);
                }
            } else {
                row_out[base + i] = normed[i];
            }
        }
        )metal", "", false);
    const int yarn = cosine.dtype() == raw.dtype() ? 1 : 0;
    auto cos_c = mx::contiguous(cosine, false, stream);
    auto sin_c = mx::contiguous(sine, false, stream);
    const Array params({eps, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
    return kernel({raw, k_norm_w, cos_c, sin_c, params},
                  {{blocks, index_head_dim}}, {raw.dtype()},
                  {32, blocks, 1}, {32, 1, 1},
                  {{"T", raw.dtype()}, {"W", k_norm_w.dtype()}, {"C", cos_c.dtype()},
                   {"YARN", yarn}, {"TRIG_STRIDE", trig_stride}},
                  std::nullopt, false, stream)[0];
}

inline bool pool4_norm_rope_probe(mx::Dtype weight_dtype, bool yarn) {
    try {
        const auto stream = vf::new_stream(mx::Device::gpu);
        constexpr int blocks = 16;
        constexpr int rows = blocks * block_size;
        const auto proj = mx::astype(
            mx::random::normal({rows, index_heads + 1, index_head_dim}, mx::float32, 0.0f, 1.5f,
                               mx::random::key(7801u + (yarn ? 13u : 0u)), stream),
            mx::bfloat16, stream);
        const auto raw = mx::squeeze(
            mx::slice(proj, {0, index_heads, 0}, {rows, index_heads + 1, index_head_dim}, stream),
            1, stream);
        const auto w = mx::astype(
            mx::random::normal({index_head_dim}, mx::float32, 0.0f, 0.25f,
                               mx::random::key(7802u + (yarn ? 13u : 0u)), stream),
            weight_dtype, stream);
        const auto pos_1d = mx::arange(1024, 1024 + rows, mx::int32, stream);
        const auto positions = mx::broadcast_to(mx::reshape(pos_1d, {rows, 1}, stream), {rows, 3}, stream);
        const RotaryEmbedding rot(yarn);

        auto packed = mx::reshape(raw, {blocks, block_size, index_head_dim}, stream);
        auto means = mx::astype(mx::mean(mx::astype(packed, mx::float32, stream), 1, false, stream),
                                raw.dtype(), stream);
        auto normed = centered_norm_stock(means, w, stream);
        auto start_pos = mx::slice(positions, {0, 0}, {rows, 3}, {block_size, 1}, stream);
        auto angles = mx::expand_dims(
            mx::multiply(mx::astype(mx::take(start_pos, rot.axes, 1, stream), mx::float32, stream),
                         rot.inv_freq, stream), 1, stream);
        auto ref_c = mx::cos(angles, stream);
        auto ref_s = mx::sin(angles, stream);
        auto x3 = mx::expand_dims(normed, 1, stream);
        auto first = mx::slice(x3, {0, 0, 0}, {blocks, 1, RotaryEmbedding::half}, stream);
        auto second = mx::slice(x3, {0, 0, RotaryEmbedding::half}, {blocks, 1, RotaryEmbedding::dim}, stream);
        auto pass = mx::slice(x3, {0, 0, RotaryEmbedding::dim}, {blocks, 1, index_head_dim}, stream);
        if (yarn) {
            ref_c = mx::astype(mx::multiply(ref_c, Array(rot.attention_scale), stream), raw.dtype(), stream);
            ref_s = mx::astype(mx::multiply(ref_s, Array(rot.attention_scale), stream), raw.dtype(), stream);
        } else {
            first = mx::astype(first, mx::float32, stream);
            second = mx::astype(second, mx::float32, stream);
        }
        auto expected = mx::squeeze(mx::concatenate(
            {mx::astype(mx::subtract(mx::multiply(first, ref_c, stream),
                                     mx::multiply(second, ref_s, stream), stream), raw.dtype(), stream),
             mx::astype(mx::add(mx::multiply(second, ref_c, stream),
                                mx::multiply(first, ref_s, stream), stream), raw.dtype(), stream),
             pass}, -1, stream), 1, stream);

        auto [full_c, full_s] = rope_cos_sin(positions, rot, raw.dtype(), stream);
        auto got_shared = pool4_norm_rope_fused(raw, w, full_c, full_s, blocks, block_size, stream);
        auto [start_c, start_s] = rope_cos_sin(start_pos, rot, raw.dtype(), stream);
        auto got_direct = pool4_norm_rope_fused(raw, w, start_c, start_s, blocks, 1, stream);
        const auto ok1 = mx::array_equal(mx::view(got_shared, mx::uint16, stream),
                                         mx::view(expected, mx::uint16, stream), false, stream);
        const auto ok2 = mx::array_equal(mx::view(got_direct, mx::uint16, stream),
                                         mx::view(expected, mx::uint16, stream), false, stream);
        mx::eval(ok1, ok2);
        return ok1.item<bool>() && ok2.item<bool>();
    } catch (const std::exception&) {
        return false;
    }
}

inline bool pool4_norm_rope_qualified(mx::Dtype weight_dtype, bool yarn) {
    if (weight_dtype == mx::float32) {
        if (yarn) {
            static const bool ok = pool4_norm_rope_probe(mx::float32, true);
            return ok;
        }
        static const bool ok = pool4_norm_rope_probe(mx::float32, false);
        return ok;
    }
    if (weight_dtype == mx::bfloat16) {
        if (yarn) {
            static const bool ok = pool4_norm_rope_probe(mx::bfloat16, true);
            return ok;
        }
        static const bool ok = pool4_norm_rope_probe(mx::bfloat16, false);
        return ok;
    }
    return false;
}

// Pool raw keys before normalization and use the first token's MRoPE position
// for each complete block. Keep the unfinished raw block across calls.
inline void append_index_keys(const Weights& weights, const std::string& prefix,
                              Array raw, Array positions, AttentionCache& cache,
                              const RotaryEmbedding& rotary, bool bank = false,
                              const std::pair<Array, Array>* shared_trig = nullptr) {
    const bool had_tail = cache.index_tail.has_value();
    if (cache.index_tail) {
        raw = mx::concatenate({*cache.index_tail, raw}, 0);
        positions = mx::concatenate({*cache.index_tail_positions, positions}, 0);
    }
    const int rows = raw.shape(0);
    const int blocks = rows / block_size;
    const int complete = blocks * block_size;
    if (blocks > 0) {
        const auto& k_norm_w = weights.get(prefix + ".k_layernorm.weight");
        if (index_keys_fuse_enabled() &&
            index_keys_fuse_eligible(raw, positions, k_norm_w) &&
            pool4_norm_rope_qualified(k_norm_w.dtype(), rotary.yarn)) {
            const mx::Dtype trig_dtype = rotary.yarn ? raw.dtype() : mx::float32;
            const bool can_reuse_trig =
                !had_tail && shared_trig != nullptr &&
                shared_trig->first.ndim() == 2 && shared_trig->second.ndim() == 2 &&
                shared_trig->first.shape(0) == rows &&
                shared_trig->first.shape(1) == RotaryEmbedding::half &&
                shared_trig->second.shape() == shared_trig->first.shape() &&
                shared_trig->first.dtype() == trig_dtype &&
                shared_trig->second.dtype() == trig_dtype;
            Array pooled = [&] {
                if (can_reuse_trig) {
                    return pool4_norm_rope_fused(raw, k_norm_w, shared_trig->first,
                                                 shared_trig->second, blocks, block_size);
                }
                auto start_positions = mx::slice(positions, {0, 0}, {complete, 3}, {block_size, 1});
                auto [c, s] = rope_cos_sin(start_positions, rotary, raw.dtype());
                return pool4_norm_rope_fused(raw, k_norm_w, c, s, blocks, 1);
            }();
            index_keys_fuse_calls.fetch_add(1, std::memory_order_relaxed);
            append_pooled_index(cache, pooled, bank);
        } else {
            auto packed = mx::reshape(mx::slice(raw, {0, 0}, {complete, index_head_dim}),
                                      {blocks, block_size, index_head_dim});
            auto means = mx::astype(mx::mean(mx::astype(packed, mx::float32), 1), raw.dtype());
            auto normed = centered_norm(means, k_norm_w);
            auto start_positions = mx::slice(positions, {0, 0}, {complete, 3}, {block_size, 1});
            auto pooled = mx::squeeze(rope(mx::expand_dims(normed, 1), start_positions, rotary), 1);
            append_pooled_index(cache, pooled, bank);
        }
    }
    if (complete == rows) {
        cache.index_tail.reset();
        cache.index_tail_positions.reset();
    } else {
        // A singleton can hold only its current row and the unfinished block.
        const bool from_prefill = rows > block_size && own_prefill_tails();
        cache.index_tail = prefill_tail_rows(raw, complete, from_prefill);
        cache.index_tail_positions = prefill_tail_rows(positions, complete, from_prefill);
    }
}

inline bool index_keys_lanes_enabled() {
    // Set VESPERFORGE_QSA_INDEX_KEYS_LANES=0 to prepare each lane independently.
    const auto* flag = std::getenv("VESPERFORGE_QSA_INDEX_KEYS_LANES");
    return (!flag || std::string_view(flag) != "0") &&
           index_keys_fuse_enabled() && mx::default_device() == mx::Device::gpu;
}

inline std::vector<Array> index_keys_lanes_kernel(
    const std::vector<Array>& inputs, int width, int rows_per_lane, int pooled, int tails,
    const RotaryEmbedding& rotary, bool first, mx::StreamOrDevice stream = {}) {
    // Pool and tail rows share one BF16 output to keep the kernel at 16 buffer slots.
    static const auto kernel = vf::metal_kernel(
        "vf_qsa_append_index_keys_lanes",
        {"raw", "pos", "weight", "axes", "inv_freq", "kt0", "kt1", "kt2", "kt3",
         "kp0", "kp1", "kp2", "kp3", "meta"}, {"keys_out", "tail_pos_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint row_lane = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint base = lane * 4u;
        const int prior = meta[row_lane];
        const int pool = meta[4u + row_lane];
        const int begin = meta[12u + row_lane];
        const int total = prior + RPL;
        const int end = FIRST && prior == 2 ? 3 : total;
        const size_t pooled = size_t(max(max(meta[4], meta[5]), max(meta[6], meta[7])) + 1);
        const device T* kt = row_lane == 0 ? kt0 : row_lane == 1 ? kt1 : row_lane == 2 ? kt2 : kt3;
        const device int* kp = row_lane == 0 ? kp0 : row_lane == 1 ? kp1 : row_lane == 2 ? kp2 : kp3;
        const size_t raw_stride = size_t(meta[16]);
        const size_t tail_stride = size_t(meta[17u + row_lane]);
        const device T* lane_raw = raw + size_t(row_lane) * RPL * raw_stride;
        const device int* lane_pos = pos + size_t(row_lane) * RPL * 3u;
        for (int row = begin; row < end; ++row) {
            const size_t dst = size_t(meta[8u + row_lane] + row - begin);
            const device T* src = row < prior ? kt + size_t(row) * tail_stride
                                             : lane_raw + size_t(row - prior) * raw_stride;
            *(device packed_vec<T, 4>*)(keys_out + (pooled + dst) * 128u + base) =
                *(const device packed_vec<T, 4>*)(src + base);
            if (lane < 3u) {
                tail_pos_out[dst * 3u + lane] = row < prior ? kp[size_t(row) * 3u + lane]
                                                          : lane_pos[size_t(row - prior) * 3u + lane];
            }
        }
        if (pool < 0) return;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int row = 0; row < 4; ++row) {
            const device T* src = row < prior ? kt + size_t(row) * tail_stride
                                             : lane_raw + size_t(row - prior) * raw_stride;
            const auto rv = vec<T, 4>(*(const device packed_vec<T, 4>*)(src + base));
            for (uint i = 0; i < 4; ++i) acc[i] += float(rv[i]);
        }
        float values[4];
        float sum = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            const float v = float(T(acc[i] * 0.25f));
            values[i] = v;
            sum += v * v;
        }
        sum = simd_sum(sum);
        const float inv = metal::precise::rsqrt(sum * (1.0f / 128.0f) + 1e-6f);
        const auto w = vec<W, 4>(*(const device packed_vec<W, 4>*)(weight + base));
        const device int* start_pos = prior ? kp : lane_pos;
        device T* out = keys_out + size_t(pool) * 128u + base;
        for (uint i = 0; i < 4; ++i) {
            const T norm = T((values[i] * inv) * (1.0f + float(w[i])));
            const float self = float(norm);
            const float mate = simd_shuffle_xor(self, 8u);
            if (lane >= 16u) {
                out[i] = norm;
                continue;
            }
            const uint col = (lane & 7u) * 4u + i;
            const float angle = float(start_pos[axes[col]]) * inv_freq[col];
            const float c = metal::precise::cos(angle);
            const float s = metal::precise::sin(angle);
            if constexpr (YARN) {
                const T a = norm * T(c * as_type<float>(SCALE_BITS));
                const T b = T(mate) * T(s * as_type<float>(SCALE_BITS));
                out[i] = lane < 8u ? a - b : a + b;
            } else {
                const float a = self * c;
                const float b = mate * s;
                out[i] = T(lane < 8u ? a - b : a + b);
            }
        }
        )metal", "", false);
    return kernel(inputs,
        {{std::max(1, pooled + tails), index_head_dim}, {std::max(1, tails), 3}},
        {mx::bfloat16, mx::int32},
        {32, width, 1}, {32, 1, 1}, {{"T", mx::bfloat16}, {"W", inputs[2].dtype()},
         {"RPL", rows_per_lane}, {"FIRST", first}, {"YARN", rotary.yarn},
         {"SCALE_BITS", static_cast<int>(std::bit_cast<uint32_t>(rotary.attention_scale))}},
        std::nullopt, false, stream);
}

inline bool index_keys_lanes_probe(mx::Dtype dtype, bool yarn) {
    try {
        const auto stream = vf::new_stream(mx::Device::gpu);
        struct StreamDrainGuard {
            mx::Stream stream;
            ~StreamDrainGuard() noexcept {
                try { mx::synchronize(stream); } catch (...) {}
            }
        } drain{stream};

        const RotaryEmbedding rotary(yarn);
        auto raw = mx::astype(mx::random::normal({4, index_head_dim}, mx::float32, 0.f, 1.5f,
                                  mx::random::key(9631u), stream), mx::bfloat16, stream);
        const int shift = dtype == mx::float32 ? 1 : 2;
        auto full_weight = mx::astype(mx::random::normal({index_head_dim + shift}, mx::float32,
                                         0.f, 0.25f, mx::random::key(9632u), stream), dtype, stream);
        auto weight = mx::slice(full_weight, {shift}, {index_head_dim + shift}, stream);
        const int32_t pos_data[] = {1048300, 1048303, 1048307, 1048301, 1048310, 1048312,
                                    1048302, 1048314, 1048315, 1048303, 1048316, 1048319};
        const Array pos(pos_data, {4, 3}, mx::int32);
        const auto [c, si] = rope_cos_sin(mx::slice(pos, {0, 0}, {1, 3}, stream), rotary,
                                          raw.dtype(), stream);
        auto expected = pool4_norm_rope_fused(raw, weight, c, si, 1, 1, stream);
        auto old_keys = mx::slice(raw, {0, 0}, {3, index_head_dim}, stream);
        auto old_pos = mx::slice(pos, {0, 0}, {3, 3}, stream);
        constexpr int key_start = index_heads * index_head_dim;
        auto new_rows = mx::broadcast_to(mx::slice(raw, {3, 0}, {4, index_head_dim}, stream),
                                         {2, index_head_dim}, stream);
        auto projection = mx::concatenate(
            {mx::zeros({2, key_start}, mx::bfloat16, stream), new_rows}, 1, stream);
        auto new_keys = mx::slice(projection, {0, key_start}, {2, key_start + index_head_dim}, stream);
        const int64_t descriptor[] = {3, 0, 0, 0, 0, -1, -1, -1, 0, 0, 0, 0, 4, 0, 0, 0,
                                      key_start + index_head_dim, index_head_dim, 0, 0, 0};
        const Array meta(descriptor, {21}, mx::int64);
        auto got = index_keys_lanes_kernel(
            {new_keys, pos, weight, rotary.axes, rotary.inv_freq, old_keys, raw, raw, raw,
             old_pos, pos, pos, pos, meta}, 2, 1, 1, 1, rotary, false, stream);
        mx::eval(expected, got[0], weight);
        if (weight.offset() != 4u) return false;
        const auto* ref = expected.data<uint16_t>();
        const auto* actual = got[0].data<uint16_t>();
        return std::equal(ref, ref + expected.size(), actual);
    } catch (const std::exception&) {
        return false;
    }
}

inline bool index_keys_lanes_qualified(mx::Dtype dtype, bool yarn) {
    const int i = (dtype == mx::float32 ? 2 : 0) + static_cast<int>(yarn);
    thread_local std::array<std::optional<bool>, 4> qualified;
    if (!qualified[i]) qualified[i] = index_keys_lanes_probe(dtype, yarn);
    return *qualified[i];
}

struct IndexFirstTail {
    std::optional<Array> keys, positions;
};

// Return false before touching any lane when the packed route is unavailable.
inline bool append_index_keys_lanes(
    const Weights& weights, const std::string& prefix, const Array& raw, const Array& positions,
    std::span<AttentionCache* const> caches, int rows_per_lane, const RotaryEmbedding& rotary,
    bool bank, std::span<IndexFirstTail> first = {}) {
    const int width = static_cast<int>(caches.size());
    if (!index_keys_lanes_enabled() || width < 2 || width > 4 ||
        (rows_per_lane != 1 && rows_per_lane != 2) ||
        (!first.empty() && (rows_per_lane != 2 || first.size() != caches.size())) ||
        raw.shape() != mx::Shape{width * rows_per_lane, index_head_dim} ||
        raw.dtype() != mx::bfloat16 || positions.shape() != mx::Shape{width * rows_per_lane, 3} ||
        positions.dtype() != mx::int32) {
        return false;
    }
    // Keep packed key vectors in their source rows. Passing physical row strides avoids
    // materializing the raw-key slice of the wider index projection.
    std::array<int64_t, 21> meta{};
    std::fill_n(meta.begin() + 4, 4, -1);
    std::vector<int64_t> strides;
    const auto row_stride = [&](const Array& keys) -> std::optional<int64_t> {
        if (!index_keys_synthesize_strides(keys, strides) || strides.size() != 2 || strides[1] != 1) {
            return std::nullopt;
        }
        return strides[0];
    };
    const auto raw_stride = row_stride(raw);
    if (!raw_stride) return false;
    meta[16] = *raw_stride;
    int pooled = 0, tails = 0;
    for (int lane = 0; lane < width; ++lane) {
        const auto& cache = *caches[lane];
        if (cache.index_tail.has_value() != cache.index_tail_positions.has_value()) return false;
        const int prior = cache.index_tail ? cache.index_tail->shape(0) : 0;
        if (cache.index_tail &&
            (prior < 1 || prior >= block_size ||
             cache.index_tail->shape() != mx::Shape{prior, index_head_dim} ||
             cache.index_tail->dtype() != mx::bfloat16 ||
             cache.index_tail_positions->shape() != mx::Shape{prior, 3} ||
             cache.index_tail_positions->dtype() != mx::int32)) return false;
        if (prior) {
            const auto stride = row_stride(*cache.index_tail);
            if (!stride) return false;
            meta[17 + lane] = *stride;
        }
        const int total = prior + rows_per_lane;
        const int begin = !first.empty() && prior == 2 ? 0 : total / block_size * block_size;
        meta[lane] = prior;
        meta[4 + lane] = total >= block_size ? pooled++ : -1;
        meta[8 + lane] = tails;
        meta[12 + lane] = begin;
        tails += total - begin;
        if (!first.empty() && prior == 2) --tails;
    }
    const auto& weight = weights.get(prefix + ".k_layernorm.weight");
    if (weight.shape() != mx::Shape{index_head_dim} ||
        (weight.dtype() != mx::float32 && weight.dtype() != mx::bfloat16) ||
        !pool4_norm_rope_qualified(weight.dtype(), rotary.yarn) ||
        !index_keys_lanes_qualified(weight.dtype(), rotary.yarn)) return false;

    const auto pad_positions = [](const Array& pos) {
        if (pos.size() >= 8) return pos;
        return mx::concatenate({pos, mx::zeros({3 - pos.shape(0), 3}, mx::int32)}, 0);
    };
    const auto all_pos = pad_positions(positions);
    const Array params(meta.data(), {static_cast<int>(meta.size())}, mx::int64);
    std::vector<Array> inputs{raw, mx::contiguous(all_pos), mx::contiguous(weight),
                              mx::contiguous(rotary.axes), mx::contiguous(rotary.inv_freq)};
    for (int i = 0; i < 4; ++i) {
        inputs.push_back(i < width && meta[i] ? *caches[i]->index_tail : raw);
    }
    for (int i = 0; i < 4; ++i) {
        inputs.push_back(i < width && meta[i]
            ? mx::contiguous(pad_positions(*caches[i]->index_tail_positions)) : inputs[1]);
    }
    inputs.push_back(params);
    if (std::any_of(inputs.begin(), inputs.end(), [](const Array& a) { return a.size() < 8; })) {
        return false;
    }

    const auto outputs = index_keys_lanes_kernel(inputs, width, rows_per_lane, pooled, tails,
                                                 rotary, !first.empty());
    const auto tail = [&](int start, int count) -> IndexFirstTail {
        if (!count) return {};
        return {mx::slice(outputs[0], {pooled + start, 0}, {pooled + start + count, index_head_dim}),
                mx::slice(outputs[1], {start, 0}, {start + count, 3})};
    };
    for (int lane = 0; lane < width; ++lane) {
        auto& cache = *caches[lane];
        const int prior = meta[lane];
        const int pool = meta[4 + lane];
        if (pool >= 0) {
            append_pooled_index(cache, mx::slice(outputs[0], {pool, 0}, {pool + 1, index_head_dim}), bank);
        }
        const int start = meta[8 + lane];
        auto final = tail(start, (prior + rows_per_lane) % block_size);
        cache.index_tail = std::move(final.keys);
        cache.index_tail_positions = std::move(final.positions);
        if (!first.empty()) first[lane] = tail(start, (prior + 1) % block_size);
    }
    return true;
}

// Sparse batch decode accepts either the FP32 dots or one order key per block.
inline Array index_head_scores(const Array& queries, const Array& keys) {
    const int blocks = keys.shape(0);
    if (queries.shape(0) == 1 && qsa_singleton::supported(blocks, 0) &&
        qsa_block_keys::usable(queries, keys) && qsa_block_keys::select_qualified(blocks)) {
        const std::array<Array, 1> bank{keys};
        const std::array<int, 1> count{blocks};
        return qsa_block_keys::launch(queries, bank, count, 1, 0);
    }
    return qsa_singleton::row_head_scores(queries, keys);
}

inline bool index_f32_enabled() {
    static const bool enabled = [] {
        const auto* value = std::getenv("VESPERFORGE_FLASH_QSA_F32_BANK");
        return !value || std::string_view(value) != "0";
    }();
    return enabled && mx::default_device() == mx::Device::gpu;
}

inline thread_local uint64_t index_f32_builds = 0;
inline thread_local uint64_t index_f32_rows_converted = 0;

inline bool index_fused_capable(mx::Dtype dtype) {
    return dtype == mx::bfloat16 && qsa_singleton::selector_enabled() &&
           qsa_block_keys::enabled() && qsa_block_keys::qualified();
}

inline bool index_fused_select(int rows) {
    return qsa_singleton::supported(rows, 0) && qsa_block_keys::select_qualified(rows);
}

// Index keys for decode scoring: the first `rows` bank rows (all active rows when
// negative). A BF16 bank is read in place by the fused scorer (no mirror). Otherwise
// decode converts only the rows appended since the last read into an FP32 mirror.
// If fused scoring qualifies, the mirror only needs room for the short prefix.
// The mirror is a pure function of the bank rows, so scores stay bit identical.
// Append-only rules match the bank: rollback only lowers `index_bank_rows`, every
// append clamps `index_f32_rows` to its first row, and reads slice a prefix.
inline Array index_score_keys(AttentionCache& cache, int rows = -1) {
    const auto bank = index_prefix(cache);
    const int active = bank.shape(0);
    rows = rows < 0 ? active : rows;
    constexpr int kFusedMinBlocks = 512;
    const bool fused_capable = index_fused_capable(bank.dtype());
    const bool reuse_bank = !qsa_singleton::bank_enabled() || bank.dtype() == mx::float32 ||
                            (fused_capable && index_fused_select(rows));
    if (reuse_bank || !cache.index_bank_rows || rows > active || !index_f32_enabled()) {
        if (reuse_bank) {
            cache.index_keys_f32.reset();
            cache.index_f32_rows = 0;
        }
        return rows == active ? bank : mx::slice(bank, {0, 0}, {rows, index_head_dim});
    }
    const int capacity = cache.index_keys->shape(0);
    if (!cache.index_keys_f32 || cache.index_keys_f32->shape(0) < active) {
        const int target_cap = fused_capable && active <= kFusedMinBlocks
            ? std::min(capacity, kFusedMinBlocks) : capacity;
        cache.index_keys_f32 = mx::zeros({target_cap, index_head_dim}, mx::float32);
        cache.index_f32_rows = 0;
        ++index_f32_builds;
    }
    const int start = std::min(cache.index_f32_rows, active);
    if (start < active) {
        auto fresh = mx::astype(mx::slice(bank, {start, 0}, {active, index_head_dim}), mx::float32);
        cache.index_keys_f32 = mx::slice_update(*cache.index_keys_f32, fresh, {start, 0},
                                                {active, index_head_dim});
        index_f32_rows_converted += active - start;
    }
    cache.index_f32_rows = active;
    return mx::slice(*cache.index_keys_f32, {0, 0}, {rows, index_head_dim});
}

inline Array select_blocks(const Array& queries, const Array& keys, const Array& ends) {
    auto scores = qsa_singleton::row_head_scores(queries, keys);
    auto score = mx::sum(mx::maximum(scores, Array(0.0f)), 0) / std::sqrt(index_head_dim);
    if (queries.shape(0) == 1) {
        // One query sees every complete block it is given, so no visibility mask applies.
        if (auto picks = qsa_singleton::top_blocks(score)) {
            return *picks;
        }
    }
    auto complete = mx::floor_divide(ends, Array(block_size));
    auto visible = mx::arange(keys.shape(0)) < mx::expand_dims(complete, 1);
    score = mx::where(visible, score, Array(-std::numeric_limits<float>::infinity()));
    auto picks = mx::argpartition(score, -block_budget, -1);
    return mx::sort(mx::astype(mx::slice(picks, {0, keys.shape(0) - block_budget},
                                        {queries.shape(0), keys.shape(0)}), mx::int32), -1);
}

inline std::pair<Array, std::optional<Array>> sparse_selection(
    const Array& index_queries, const Array& index_keys, int past, int start, int stop) {
    const int count = stop - start;
    const int complete = (past + stop) / block_size;
    auto ends = mx::arange(past + start + 1, past + stop + 1);
    auto picks = select_blocks(
        mx::slice(index_queries, {start, 0, 0}, {stop, index_heads, index_head_dim}),
        mx::slice(index_keys, {0, 0}, {complete, index_head_dim}), ends);
    auto tokens = mx::reshape(mx::expand_dims(picks, -1) * block_size +
                              mx::arange(block_size), {count, block_budget * block_size});
    // Keep the causal tokens in the unfinished block, outside the budget.
    const int tail_width = count == 1 ? (past + stop) % block_size : block_size - 1;
    std::optional<Array> mask;
    if (tail_width != 0) {
        auto tail = mx::expand_dims(mx::floor_divide(ends, Array(block_size)) * block_size, 1)
                    + mx::arange(tail_width);
        if (count > 1) {
            auto valid = tail < mx::expand_dims(ends, 1);
            tail = mx::where(valid, tail, Array(0));
            mask = mx::reshape(
                mx::concatenate({mx::ones(tokens.shape(), mx::bool_), valid}, 1),
                {count, 1, 1, block_budget * block_size + tail_width});
        }
        tokens = mx::concatenate({tokens, tail}, 1);
    }
    return {std::move(tokens), std::move(mask)};
}

inline Array sparse_rows(const Array& queries, const Array& keys, const Array& values,
                         const Array& index_queries, const Array& index_keys, int past,
                         bool indexed_singleton = false, int indexed_batch_width = 0,
                         qsa_paged::Pool* pool = nullptr, std::span<qsa_paged::Pool::Append> appends = {}) {
    constexpr float scale = 1.0f / 16.0f;
    constexpr int chunk_size = 8; // Bound the number of gathered KV copies.
    const int rows = queries.shape(0);
    // Bound gathered K/V to 256 rows. Wide prefill also bounds the live FP32 scores.
    constexpr int gather_rows = 256;
    const int score_rows = qsa_native::max_score_entries / (index_heads * index_keys.shape(0));
    const int score_group = std::max(chunk_size, score_rows / chunk_size * chunk_size);
    const int eval_rows = rows > qsa_native::narrow_prefill_rows
        ? std::min(gather_rows, score_group) : gather_rows;
    std::vector<Array> completed;
    std::vector<Array> outputs;
    for (int start = 0; start < rows; start += chunk_size) {
        const int stop = std::min(rows, start + chunk_size);
        const int count = stop - start;
        auto [tokens, mask] = sparse_selection(index_queries, index_keys, past, start, stop);
        if (rows == 1 && (indexed_batch_width != 0 ||
                          (indexed_singleton && qsa_indexed_decode::enabled()))) {
            if (pool) tokens = pool->remap(tokens, past + stop, appends);
            if (auto out = qsa_indexed_decode::attention(queries, pool ? pool->keys : keys,
                                                         pool ? pool->values : values, tokens,
                                                         indexed_batch_width)) {
                if (pool) vf::async_eval(*out);
                return *out;
            }
            if (pool) {
                auto k = mx::transpose(mx::take(pool->keys, tokens, 1), {1, 0, 2, 3});
                auto v = mx::transpose(mx::take(pool->values, tokens, 1), {1, 0, 2, 3});
                auto out = mx::squeeze(
                    mx::fast::scaled_dot_product_attention(mx::expand_dims(queries, 2), k, v, scale, -1, "", mask), 2);
                vf::async_eval(out);
                return out;
            }
        }
        auto q = mx::expand_dims(
            mx::slice(queries, {start, 0, 0}, {stop, queries.shape(1), full_head_dim}), 2);
        const auto gather = [](const Array& buffer, const Array& indices) {
            return mx::transpose(mx::take(buffer, indices, 1), {1, 0, 2, 3});
        };
        const auto attend = [&](const Array& k, const Array& v) {
            return mx::squeeze(mx::fast::scaled_dot_product_attention(q, k, v, scale, -1, "", mask), 2);
        };
        if (!pool) {
            outputs.push_back(attend(gather(keys, tokens), gather(values, tokens)));
        } else {
            std::vector<Array> gathered_k, gathered_v;
            for (int r = 0; r < count; ++r) {
                auto selected = pool->remap(mx::slice(tokens, {r, 0}, {r + 1, tokens.shape(1)}),
                                            past + start + r + 1, appends);
                gathered_k.push_back(gather(pool->keys, selected));
                gathered_v.push_back(gather(pool->values, selected));
                // Materialize this row's gathers before the next row can reuse any slot.
                vf::async_eval(gathered_k.back(), gathered_v.back());
            }
            outputs.push_back(attend(mx::concatenate(gathered_k, 0), mx::concatenate(gathered_v, 0)));
        }
        if (stop < rows && stop % eval_rows == 0) {
            auto group = mx::concatenate(outputs, 0);
            mx::eval(group);
            completed.push_back(std::move(group));
            outputs.clear();
        }
    }
    auto last = outputs.size() == 1 ? outputs.front() : mx::concatenate(outputs, 0);
    if (completed.empty()) {
        return last;
    }
    completed.push_back(std::move(last));
    return mx::concatenate(completed, 0);
}

// Attention of one decode query over the token list of the singleton selector.
inline Array selected_attention(const Array& q, const Array& k, const Array& v, const Array& selected,
                                int indexed_batch_width = 0) {
    ++qsa_singleton::selected_rows;
    if (indexed_batch_width != 0 || qsa_indexed_decode::enabled()) {
        if (auto out = qsa_indexed_decode::attention(q, k, v, selected, indexed_batch_width)) {
            return *out;
        }
    }
    auto keys = mx::transpose(mx::take(k, selected, 1), {1, 0, 2, 3});
    auto values = mx::transpose(mx::take(v, selected, 1), {1, 0, 2, 3});
    auto out = mx::fast::scaled_dot_product_attention(mx::expand_dims(q, 2), keys, values, 1.0f / 16.0f);
    return mx::squeeze(out, 2);
}

inline std::optional<Array> singleton_selection(const Array& index_q, const Array& index_k, int end) {
    std::optional<Array> selected;
    if (index_k.dtype() == mx::bfloat16 && index_q.shape(0) == 1) {
        // Fused keys: the same token list as the head-score selector below.
        const int blocks = index_k.shape(0);
        const std::array<Array, 1> bank{index_k};
        const std::array<int, 1> count{blocks}, tail{end - block_size * blocks};
        if (auto fused = qsa_block_keys::tokens(index_q, bank, count, tail, 1)) {
            selected = std::move(fused->rows[0]);
        }
    }
    if (!selected) {
        selected = qsa_singleton::tokens(qsa_singleton::row_head_scores(index_q, index_k), end);
    }
    return selected;
}

inline std::optional<Array> singleton_sparse(const Array& q, const Array& k, const Array& v,
                                              const Array& index_q, const Array& index_k, int end,
                                              int indexed_batch_width, qsa_paged::Pool* pool = nullptr,
                                              std::span<qsa_paged::Pool::Append> appends = {}) {
    auto selected = singleton_selection(index_q, index_k, end);
    if (!selected) return std::nullopt;
    if (!pool) return selected_attention(q, k, v, *selected, indexed_batch_width);
    auto mapped = pool->remap(*selected, end, appends);
    auto out = selected_attention(q, pool->keys, pool->values, mapped, indexed_batch_width);
    vf::async_eval(out);
    return out;
}

inline bool flash_kv_reuse_enabled() {
    static const bool enabled = [] {
        const auto* flag = std::getenv("VESPERFORGE_FLASH_KV_REUSE");
        return !flag || std::string_view(flag) == "1";
    }();
    return enabled && mx::default_device() == mx::Device::gpu;
}

inline thread_local std::uint64_t flash_kv_reuse_calls = 0;
inline bool can_reuse_kv(const AttentionCache& cache, const Array& k, const Array& v) {
    return (!cache.max_capacity || k.shape(1) <= cache.max_capacity - cache.kv_length) &&
           k.dtype() == mx::bfloat16 && v.dtype() == mx::bfloat16 &&
           (!cache.keys || (cache.keys->dtype() == k.dtype() && cache.values->dtype() == v.dtype()));
}

inline Array kv_prefix(const Array& buffer, int length) {
    if (buffer.shape(1) == length) {
        return buffer;
    }
    return mx::slice(buffer, {0, 0, 0}, {buffer.shape(0), length, buffer.shape(2)});
}

// Set VESPERFORGE_KV_ZERO_COPY_FIRST_CHUNK=0 to always allocate and copy on first KV chunk.
inline bool kv_zero_copy_first_chunk_enabled() {
    const auto* value = std::getenv("VESPERFORGE_KV_ZERO_COPY_FIRST_CHUNK");
    return !value || std::string_view(value) != "0";
}

inline bool is_exclusive_contiguous_block(const Array& block) {
    if (!vf::is_known_row_contiguous(block)) {
        return false;
    }
    const Array* cur = &block;
    for (int depth = 0;
         depth < 8 && cur->status() == mx::array::Status::unscheduled && cur->has_primitive();
         ++depth) {
        const std::string_view op = cur->primitive().name();
        if ((op == "Reshape" || op == "ExpandDims" || op == "Squeeze") &&
            cur->inputs().size() == 1 && cur->inputs()[0].size() == block.size()) {
            cur = &cur->inputs()[0];
            continue;
        }
        return op == "CustomKernel" || op == "Concatenate" || op == "Matmul" ||
               op == "QuantizedMatmul" || op == "GatherQMM" || op == "RoPE";
    }
    return cur->status() != mx::array::Status::unscheduled &&
           cur->data_shared_ptr() != nullptr &&
           cur->flags().row_contiguous &&
           cur->data_size() == block.size() &&
           cur->buffer_size() == block.nbytes();
}

// Set VESPERFORGE_KV_FUSED_GROW=0 to disable fused KV cache growth and per-layer release.
// Set VESPERFORGE_KV_FUSED_GROW=1 to force fused growth on every resize and eager per-layer
// release at capacity >= 65536. Auto decouples prefix growth and release from the incoming
// block when capacity reaches the working-set-dependent threshold below.
inline std::atomic<uint64_t> kv_grow_fused_hits{0};
inline std::atomic<uint64_t> kv_slab_retire_flushes{0};

inline void flush_retired_kv_slabs() {
    mx::synchronize();
    mx::clear_cache();
    kv_slab_retire_flushes.fetch_add(1, std::memory_order_relaxed);
}

inline void retire_grown_kv_slabs(std::vector<Array>& release_slabs, bool grew, bool retired_slab,
                                  const std::optional<Array>& keys,
                                  const std::optional<Array>& values) {
    bool flush = retired_slab;
    if (!release_slabs.empty()) {
        mx::eval(release_slabs);
        release_slabs.clear();
        flush = true;
    }
    if (grew) {
        mx::eval(*keys, *values);
        flush = true;
    }
    if (flush) {
        flush_retired_kv_slabs();
    }
}

inline uint64_t kv_grow_working_set_bytes() {
    return vf::gpu_working_set_bytes();
}

inline int kv_fused_grow_mode() {
    const char* flag = std::getenv("VESPERFORGE_KV_FUSED_GROW");
    if (!flag || flag[0] == '\0') {
        return -1;
    }
    if (flag[0] == '0' && flag[1] == '\0') {
        return 0;
    }
    if (flag[0] == '1' && flag[1] == '\0') {
        return 1;
    }
    return -1;
}

inline bool kv_fused_grow_active(int capacity, int min_auto_capacity = 262144,
                                 int mode_override = -2) {
    const int mode = (mode_override == -2) ? kv_fused_grow_mode() : mode_override;
    if (mode == 0) {
        return false;
    }
    if (mode == 1) {
        return true;
    }
    return capacity >= min_auto_capacity;
}

inline constexpr int kv_eager_release_min_capacity(int mode, uint64_t working_set_bytes) {
    if (mode == 0) return std::numeric_limits<int>::max();
    if (mode > 0) return 65536;
    constexpr uint64_t kGiB = 1ull << 30;
    if (working_set_bytes > 0) {
        if (working_set_bytes <= 32 * kGiB) return 16384;
        if (working_set_bytes <= 64 * kGiB) return 32768;
        if (working_set_bytes <= 128 * kGiB) return 65536;
    }
    return 262144;
}

inline const auto& kv_grow_append_kernel() {
    // Keep the grid axes separate and use wide offsets for the tensor addresses.
    // Use integer loads and stores to preserve NaN payloads and signed zero.
    static const auto kernel = vf::metal_kernel(
        "vf_kv_grow_append", {"old_kv", "block", "params"}, {"out"}, R"(
        const uint3 p = thread_position_in_grid;
        const uint col = p.x * (Wide ? 4 : 1), row = p.y, head = p.z;
        if (row >= uint(params[2]) || col >= uint(params[3])) return;
        const uint past = params[0], end = params[1];
        const device Bits* src = nullptr;
        long stride = 1;
        if (row < past && params[4]) {
            stride = old_kv_strides[2];
            const long i = long(head) * old_kv_strides[0] +
                           long(row) * old_kv_strides[1] + long(col) * stride;
            src = reinterpret_cast<device const Bits*>(old_kv) + i;
        } else if (row >= past && row < end) {
            stride = block_strides[2];
            const long i = long(head) * block_strides[0] +
                           long(row - past) * block_strides[1] + long(col) * stride;
            src = reinterpret_cast<device const Bits*>(block) + i;
        }
        const size_t i = (size_t(head) * params[2] + row) * params[3] + col;
        device Bits* dst = reinterpret_cast<device Bits*>(out) + i;
        if constexpr (Wide) {
            using Pack = packed_vec<Bits, 4>;
            Pack bits = Pack(vec<Bits, 4>(0));
            if (src) {
                if (stride == 1) bits = *reinterpret_cast<device const Pack*>(src);
                else for (int j = 0; j < 4; ++j) bits[j] = src[j * stride];
            }
            *reinterpret_cast<device Pack*>(dst) = bits;
        } else {
            *dst = src ? *src : Bits(0);
        }
    )", "", false);
    return kernel;
}

// Copy the active prefix and new block, and initialize the unused tail in one pass.
inline Array kv_grow_append(const std::optional<Array>& old, const Array& block, int past,
                            int capacity, int min_auto_capacity, int mode_override) {
    const int heads = block.shape(0), rows = block.shape(1), dim = block.shape(2);
    if (kv_zero_copy_first_chunk_enabled() && !old && past == 0 && rows == capacity &&
        is_exclusive_contiguous_block(block)) {
        return block;
    }
    const mx::Shape shape{heads, capacity, dim};
    const auto dtype = block.dtype();
    if (kv_fused_grow_active(capacity, min_auto_capacity, mode_override) &&
        mx::default_device() == mx::Device::gpu &&
        block.size() >= 8 && (!old || (old->size() >= 8 && old->dtype() == dtype)) &&
        (block.itemsize() == 2 || block.itemsize() == 4)) {
        kv_grow_fused_hits.fetch_add(1, std::memory_order_relaxed);
        const bool wide = dim % 4 == 0;
        const int columns = wide ? dim / 4 : dim;
        const int tg_x = std::min(columns, 128);
        const int tg_y = std::max(1, std::min(capacity, 256 / tg_x));
        const std::array<int, 8> meta{past, past + rows, capacity, dim, old.has_value()};
        const auto params = Array(meta.data(), {8}, mx::int32);
        return kv_grow_append_kernel()(
            {old ? *old : block, block, params}, {shape}, {dtype}, {columns, capacity, heads},
            {tg_x, tg_y, 1},
            {{"Bits", block.itemsize() == 2 ? mx::uint16 : mx::uint32}, {"Wide", wide}},
            std::nullopt, false, {})[0];
    }

    if (!old && past == 0 && rows == capacity) {
        auto dense = mx::contiguous(block);
        return dense.id() == block.id() ? mx::copy(dense) : dense;
    }
    auto grown = mx::zeros(shape, dtype);
    if (old) {
        auto prefix = kv_prefix(*old, past);
        grown = mx::slice_update(grown, prefix, {0, 0, 0}, prefix.shape());
    }
    return mx::slice_update(grown, block, {0, past, 0}, {heads, past + rows, dim});
}

// Copy the active prefix into a larger zero-initialized slab without depending on the new block.
inline Array kv_grow_prefix(const Array& old, int past, int capacity,
                            int min_auto_capacity, int mode_override) {
    const int heads = old.shape(0), dim = old.shape(2);
    const mx::Shape shape{heads, capacity, dim};
    const auto dtype = old.dtype();
    if (kv_fused_grow_active(capacity, min_auto_capacity, mode_override) &&
        mx::default_device() == mx::Device::gpu &&
        old.size() >= 8 && (old.itemsize() == 2 || old.itemsize() == 4)) {
        kv_grow_fused_hits.fetch_add(1, std::memory_order_relaxed);
        const bool wide = dim % 4 == 0;
        const int columns = wide ? dim / 4 : dim;
        const int tg_x = std::min(columns, 128);
        const int tg_y = std::max(1, std::min(capacity, 256 / tg_x));
        const std::array<int, 8> meta{past, past, capacity, dim, 1};
        const auto params = Array(meta.data(), {8}, mx::int32);
        return kv_grow_append_kernel()(
            {old, old, params}, {shape}, {dtype}, {columns, capacity, heads},
            {tg_x, tg_y, 1},
            {{"Bits", old.itemsize() == 2 ? mx::uint16 : mx::uint32}, {"Wide", wide}},
            std::nullopt, false, {})[0];
    }
    auto grown = mx::zeros(shape, dtype);
    if (past > 0) {
        grown = mx::slice_update(grown, kv_prefix(old, past), {0, 0, 0}, {heads, past, dim});
    }
    return grown;
}

// Keep head-major storage and give attention only the initialized prefix.
inline Array append_kv(std::optional<Array>& buffer, const Array& block, int past, bool reuse,
                       int max_capacity = 0, bool* large_replacement = nullptr,
                       std::vector<Array>* async_release = nullptr, int eager_min_override = -1,
                       bool* retired_slab = nullptr) {
    if (!reuse) {
        buffer = buffer ? mx::concatenate({kv_prefix(*buffer, past), block}, 1) : block;
        return *buffer;
    }
    const int end = past + block.shape(1);
    if (!buffer || buffer->shape(1) < end) {
        const int capacity = kv_capacity(end, max_capacity);
        const bool replacing = buffer.has_value() && buffer->shape(1) > 0;
        const int mode = kv_fused_grow_mode();
        const int eager_min = mode != 0 && eager_min_override >= 0
            ? eager_min_override
            : kv_eager_release_min_capacity(mode, kv_grow_working_set_bytes());
        const bool gpu = mx::default_device() == mx::Device::gpu;
        const bool eager = replacing && mode != 0 && capacity >= eager_min &&
            (gpu || eager_min_override == 0);
        if (eager && mode == -1 && gpu) {
            if (past == 0) {
                buffer.reset();
                if (retired_slab != nullptr) {
                    *retired_slab = true;
                } else {
                    flush_retired_kv_slabs();
                }
                buffer = kv_grow_append(std::nullopt, block, 0, capacity);
            } else {
                Array grown = kv_grow_prefix(*buffer, past, capacity);
                buffer.reset();
                if (async_release != nullptr) {
                    async_release->push_back(grown);
                } else {
                    mx::eval(grown);
                    flush_retired_kv_slabs();
                }
                buffer = mx::slice_update(std::move(grown), block, {0, past, 0},
                                          {block.shape(0), end, block.shape(2)});
            }
        } else {
            buffer = kv_grow_append(buffer, block, past, capacity);
            // Retire the old allocation before advancing to the next layer when memory is tight.
            if (eager) {
                if (large_replacement) {
                    *large_replacement = true;
                } else {
                    mx::eval(*buffer);
                    flush_retired_kv_slabs();
                }
            }
        }
    } else {
        buffer = mx::slice_update(*buffer, block, {0, past, 0}, {block.shape(0), end, block.shape(2)});
    }
    return kv_prefix(*buffer, end);
}

inline qsa_paged::Pool::Append paged_append(const AttentionCache& cache, const Array& k,
                                          const Array& v, int past) {
    if (cache.paged && cache.max_capacity && k.shape(1) > cache.max_capacity - past) {
        throw std::length_error("KV append exceeds session context");
    }
    return {cache.paged.get(), k, v, past};
}

inline void append_attention_kv(AttentionCache& cache, Array& k, Array& v, int past, bool reuse_kv) {
    const bool reuse = reuse_kv && can_reuse_kv(cache, k, v);
    if (reuse) ++flash_kv_reuse_calls;
    bool grew = false;
    bool retired_slab = false;
    std::vector<Array> release_slabs;
    k = append_kv(cache.keys, k, past, reuse, cache.max_capacity, &grew, &release_slabs, -1,
                  &retired_slab);
    v = append_kv(cache.values, v, past, reuse, cache.max_capacity, &grew, &release_slabs, -1,
                  &retired_slab);
    retire_grown_kv_slabs(release_slabs, grew, retired_slab, cache.keys, cache.values);
}

inline std::pair<Array, Array> visible_kv(const Array& k, const Array& v, int end, qsa_paged::Pool* pool,
                                          std::span<qsa_paged::Pool::Append> appends = {}) {
    if (!pool) return {kv_prefix(k, end), kv_prefix(v, end)};
    const auto indices = pool->remap(mx::arange(end), end, appends);
    return {mx::take(pool->keys, indices, 1), mx::take(pool->values, indices, 1)};
}

struct FullInputs {
    Array q, k, v, index;

    FullInputs lane(int n) const {
        return segment(n, 1);
    }

    FullInputs segment(int offset, int rows) const {
        auto slice = [offset, rows](const Array& x) {
            return mx::slice(x, {offset, 0}, {offset + rows, x.shape(1)});
        };
        return {slice(q), slice(k), slice(v), slice(index)};
    }
};

// Query heads of a gated `q_proj` output [rows, 2 * heads * 256]: 24 (80B) or 16 (35B-A3B).
inline int query_heads_of(const Array& q_proj) {
    const int width = q_proj.shape(-1);
    if (width % (2 * full_head_dim) != 0 || width / (2 * full_head_dim) < kv_heads ||
        (width / (2 * full_head_dim)) % kv_heads != 0) {
        throw std::invalid_argument("invalid Flash attention query projection width");
    }
    return width / (2 * full_head_dim);
}

inline FullInputs full_inputs(const Weights& weights, const std::string& prefix, const Array& x,
                              bool exact_lanes = false) {
    const std::string p_q = prefix + ".q_proj";
    const std::string p_k = prefix + ".k_proj";
    const std::string p_v = prefix + ".v_proj";
    const std::string p_idx = prefix + ".indexer.index_qk_proj";
    if (multi_qmv::enabled() && multi_qmv::input_ok(x, exact_lanes, false)) {
        const std::array<std::string, 3> kvi{p_k, p_v, p_idx};
        if (auto fused = multi_qmv::try_affine(weights, x, exact_lanes, kvi)) {
            return {weights.linear(x, p_q, exact_lanes),
                    std::move((*fused)[0]), std::move((*fused)[1]), std::move((*fused)[2])};
        }
    }
    Array q = weights.linear(x, p_q, exact_lanes);
    std::optional<precision::Scope> exact_kvi;
    if (precision::detail::active != nullptr &&
        precision::current().phase == precision::Phase::decode &&
        precision::current().has(precision::c_verify_nax_qmv)) {
        const auto is_wide = [&](const std::string& p) {
            if (!weights.has(p + ".weight")) return false;
            const auto& w = weights.get(p + ".weight");
            if (w.ndim() != 2) return false;
            const int n = w.shape(0);
            return n >= 1024 && n % 128 == 0;
        };
        // Keep narrow KV and indexer outputs exact across every batch width so multi-lane decode matches row-exact multi-QMV at 0 ULP.
        if (!is_wide(p_k) && !is_wide(p_v) && !is_wide(p_idx)) {
            auto exact_ctx = precision::current();
            exact_ctx.plan &= ~precision::c_verify_nax_qmv;
            exact_kvi.emplace(exact_ctx);
        }
    }
    return {std::move(q),
            weights.linear(x, p_k, exact_lanes),
            weights.linear(x, p_v, exact_lanes),
            weights.linear(x, p_idx, exact_lanes)};
}

// Set VESPERFORGE_QSA_OUT_GATE=0 to select the stock sigmoid gate and concatenate path.
inline bool qsa_out_gate_enabled() {
    const auto* value = std::getenv("VESPERFORGE_QSA_OUT_GATE");
    const bool enabled = !value || std::string_view(value) != "0";
    return enabled && mx::default_device() == mx::Device::gpu;
}

inline constexpr int qsa_out_gate_max_lanes = 4;
inline std::atomic<uint64_t> qsa_out_gate_lanes_calls{0};

inline Array qsa_out_gate_stock(const Array& out, const Array& gate, int rows, int q_heads,
                                mx::StreamOrDevice stream = {}) {
    return mx::reshape(
        mx::multiply(out, mx::sigmoid(gate, stream), stream),
        {rows, q_heads * full_head_dim}, stream);
}

inline Array qsa_out_gate_fused(const Array& out, const Array& gate, int rows, int q_heads,
                                mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_qsa_out_gate", {"out", "gate"}, {"y"}, R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        const uint col = thread_position_in_grid.x * 4;
        const uint head = thread_position_in_grid.y;
        const uint row = thread_position_in_grid.z;
        const vec<T, 4> ov = *reinterpret_cast<const device vec<T, 4>*>(
            out + size_t(row) * size_t(out_strides[0]) + size_t(head) * size_t(out_strides[1]) + col);
        const vec<T, 4> gv = *reinterpret_cast<const device vec<T, 4>*>(
            gate + size_t(row) * size_t(gate_strides[0]) + size_t(head) * size_t(gate_strides[1]) + col);
        vec<T, 4> yv;
        for (uint i = 0; i < 4; ++i) {
            const T g = gv[i];
            const T tail = T(1) / (T(1) + metal::precise::exp(metal::abs(g)));
            const T sig = (g < T(0)) ? tail : (T(1) - tail);
            yv[i] = ov[i] * sig;
        }
        *reinterpret_cast<device vec<T, 4>*>(
            y + (size_t(row) * uint(QHeads) + head) * uint(HeadDim) + col) = yv;
        )metal", "", false);
    const int tg_y = q_heads % 4 == 0 ? 4 : 1;
    return kernel({out, gate}, {{rows, q_heads * full_head_dim}}, {out.dtype()},
                  {full_head_dim / 4, q_heads, rows}, {full_head_dim / 4, tg_y, 1},
                  {{"T", out.dtype()}, {"QHeads", q_heads}, {"HeadDim", full_head_dim}},
                  std::nullopt, false, stream)[0];
}

inline bool qsa_out_gate_probe(int q_heads) {
    try {
        const auto stream = vf::new_stream(mx::Device::gpu);
        constexpr int rows = 16;
        const auto out = mx::astype(
            mx::random::normal({rows, q_heads, full_head_dim}, mx::float32, 0.0f, 1.0f,
                               mx::random::key(9101u + q_heads), stream),
            mx::bfloat16, stream);
        const auto q_proj = mx::astype(
            mx::random::normal({rows, q_heads, 2 * full_head_dim}, mx::float32, 0.0f, 5.0f,
                               mx::random::key(9201u + q_heads), stream),
            mx::bfloat16, stream);
        const auto gate = mx::slice(
            q_proj, {0, 0, full_head_dim}, {rows, q_heads, 2 * full_head_dim}, stream);
        const auto actual = qsa_out_gate_fused(out, gate, rows, q_heads, stream);
        const auto expected = qsa_out_gate_stock(out, gate, rows, q_heads, stream);
        const auto ok = mx::array_equal(mx::view(actual, mx::uint16, stream),
                                        mx::view(expected, mx::uint16, stream), false, stream);
        mx::eval(ok);
        return ok.item<bool>();
    } catch (const std::exception&) {
        return false;
    }
}

inline bool qsa_out_gate_qualified(int q_heads) {
    if (q_heads == 16) {
        static const bool ok = qsa_out_gate_probe(16);
        return ok;
    }
    if (q_heads == 24) {
        static const bool ok = qsa_out_gate_probe(24);
        return ok;
    }
    return false;
}

// MLX GPU SDPA writes [1, L, H, D] physically on flash paths (L == 1 or L > 8) and returns a
// transposed [1, H, L, D] view, so transpose(squeeze(sdpa, 0), {1, 0, 2}) is a zero-copy
// row-contiguous [L, H, D] view. Small multi-row sdpa_vector (2 <= L <= 8) outputs BHLD
// physically, so we keep L in [2, 8] conservative and materialize via contiguous.
inline bool is_qsa_blhd_row_contiguous(const Array& a) {
    if (vf::is_known_row_contiguous(a)) {
        return true;
    }
    if (a.status() == Array::unscheduled && a.has_primitive() &&
        std::string_view(a.primitive().name()) == "Transpose" &&
        a.ndim() == 3 && a.inputs().size() == 1 &&
        static_cast<const mx::Transpose&>(a.primitive()).state() == std::vector<int>{1, 0, 2}) {
        const Array& sq = a.inputs()[0];
        if (sq.ndim() == 3 &&
            a.shape(0) == sq.shape(1) && a.shape(1) == sq.shape(0) && a.shape(2) == sq.shape(2)) {
            if (sq.status() != Array::unscheduled) {
                const auto& st = sq.strides();
                return st.size() == 3 && st[2] == 1 &&
                       st[0] == static_cast<int64_t>(sq.shape(2)) &&
                       st[1] == static_cast<int64_t>(sq.shape(0)) * static_cast<int64_t>(sq.shape(2));
            }
            if (sq.has_primitive() &&
                std::string_view(sq.primitive().name()) == "Squeeze" &&
                sq.inputs().size() == 1 &&
                static_cast<const mx::Squeeze&>(sq.primitive()).state() == std::vector<int>{0}) {
                const Array& src = sq.inputs()[0];
                if (src.ndim() == 4 && src.shape(0) == 1 &&
                    src.shape(1) == sq.shape(0) && src.shape(2) == sq.shape(1) &&
                    src.shape(3) == sq.shape(2)) {
                    if (src.status() != Array::unscheduled) {
                        const auto& st = src.strides();
                        return st.size() == 4 && st[3] == 1 &&
                               st[1] == static_cast<int64_t>(src.shape(3)) &&
                               st[2] == static_cast<int64_t>(src.shape(1)) * static_cast<int64_t>(src.shape(3));
                    }
                    if (src.has_primitive() &&
                        std::string_view(src.primitive().name()) == "ScaledDotProductAttention" &&
                        (src.shape(2) == 1 || src.shape(2) > 8)) {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

inline Array qsa_out_gate_lanes_fused(std::span<const Array> out_lanes,
                                      const Array& q_proj_all, int q_heads,
                                      mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_qsa_out_gate_lanes",
        {"out0", "out1", "out2", "out3", "q_proj_all", "lane_meta"},
        {"y"}, R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        const uint col = thread_position_in_grid.x * 8u;
        const uint head = thread_position_in_grid.y;
        const uint row = thread_position_in_grid.z;
        const uint e0 = uint(lane_meta[0]);
        const uint e1 = uint(lane_meta[1]);
        const uint e2 = uint(lane_meta[2]);
        const uint q_heads = uint(lane_meta[5]);
        const uint head_dim = uint(lane_meta[6]);
        uint lane_w = 0u;
        uint local_row = row;
        if (row >= e2) {
            lane_w = 3u;
            local_row = row - e2;
        } else if (row >= e1) {
            lane_w = 2u;
            local_row = row - e1;
        } else if (row >= e0) {
            lane_w = 1u;
            local_row = row - e0;
        }
        const device bfloat16_t* out_ptr = (lane_w == 0u) ? out0
                                         : ((lane_w == 1u) ? out1
                                         : ((lane_w == 2u) ? out2 : out3));
        const size_t out_off =
            (size_t(local_row) * size_t(q_heads) + size_t(head)) * size_t(head_dim) + size_t(col);
        const size_t gate_off =
            ((size_t(row) * size_t(q_heads) + size_t(head)) * 2u + 1u) * size_t(head_dim) + size_t(col);
        const size_t y_off =
            (size_t(row) * size_t(q_heads) + size_t(head)) * size_t(head_dim) + size_t(col);
        for (uint k = 0u; k < 8u; k += 4u) {
            const packed_bfloat4 ov = *reinterpret_cast<const device packed_bfloat4*>(out_ptr + out_off + k);
            const packed_bfloat4 gv = *reinterpret_cast<const device packed_bfloat4*>(q_proj_all + gate_off + k);
            packed_bfloat4 yv;
            for (uint i = 0u; i < 4u; ++i) {
                const bfloat16_t g = gv[i];
                const bfloat16_t tail = bfloat16_t(1) / (bfloat16_t(1) + metal::precise::exp(metal::abs(g)));
                const bfloat16_t sig = (g < bfloat16_t(0)) ? tail : (bfloat16_t(1) - tail);
                yv[i] = ov[i] * sig;
            }
            *reinterpret_cast<device packed_bfloat4*>(y + y_off + k) = yv;
        }
        )metal", "", false);
    const int width = static_cast<int>(out_lanes.size());
    std::array<int32_t, 8> meta{};
    int total_rows = 0;
    std::array<Array, qsa_out_gate_max_lanes> lanes{
        out_lanes[0], out_lanes[0], out_lanes[0], out_lanes[0]};
    for (int i = 0; i < qsa_out_gate_max_lanes; ++i) {
        if (i < width) {
            const Array& src = out_lanes[static_cast<size_t>(i)];
            lanes[static_cast<size_t>(i)] =
                is_qsa_blhd_row_contiguous(src) ? src : mx::contiguous(src, false, stream);
            total_rows += src.shape(0);
        }
        meta[static_cast<size_t>(i)] = total_rows;
    }
    meta[4] = width;
    meta[5] = q_heads;
    meta[6] = full_head_dim;
    meta[7] = 0;
    const Array q_c = vf::is_known_row_contiguous(q_proj_all)
        ? q_proj_all
        : mx::contiguous(q_proj_all, false, stream);
    const Array meta_arr(meta.data(), {8}, mx::int32);
    const int tg_y = q_heads % 8 == 0 ? 8 : (q_heads % 4 == 0 ? 4 : 1);
    return kernel({lanes[0], lanes[1], lanes[2], lanes[3], q_c, meta_arr},
                  {{total_rows, q_heads * full_head_dim}}, {mx::bfloat16},
                  {full_head_dim / 8, q_heads, total_rows}, {full_head_dim / 8, tg_y, 1},
                  {}, std::nullopt, false, stream)[0];
}

inline bool qsa_out_gate_lanes_probe(int q_heads) {
    struct StreamDrainGuard {
        mx::Stream s;
        ~StreamDrainGuard() noexcept {
            try {
                mx::synchronize(s);
            } catch (...) {
            }
        }
    };
    try {
        const auto stream = vf::new_stream(mx::Device::gpu);
        const StreamDrainGuard drain{stream};
        constexpr std::array<int, 4> lens{3, 5, 1, 7};
        constexpr int total_rows = 16;
        std::vector<Array> out_lanes;
        out_lanes.reserve(lens.size());
        for (size_t i = 0; i < lens.size(); ++i) {
            out_lanes.push_back(mx::astype(
                mx::random::normal({lens[i], q_heads, full_head_dim}, mx::float32, 0.0f, 1.0f,
                                   mx::random::key(9301u + static_cast<uint64_t>(q_heads) * 17u + i),
                                   stream),
                mx::bfloat16, stream));
        }
        const auto q_proj_all = mx::astype(
            mx::random::normal({total_rows, q_heads * 2 * full_head_dim}, mx::float32, 0.0f, 5.0f,
                               mx::random::key(9401u + q_heads), stream),
            mx::bfloat16, stream);
        auto actual = mx::contiguous(
            qsa_out_gate_lanes_fused(out_lanes, q_proj_all, q_heads, stream), false, stream);
        std::vector<Array> ref_parts;
        ref_parts.reserve(lens.size());
        int offset = 0;
        for (size_t i = 0; i < lens.size(); ++i) {
            const int rows = lens[i];
            const auto q_seg = mx::reshape(
                mx::slice(q_proj_all, {offset, 0}, {offset + rows, q_heads * 2 * full_head_dim}, stream),
                {rows, q_heads, 2 * full_head_dim}, stream);
            const auto gate_i = mx::slice(
                q_seg, {0, 0, full_head_dim}, {rows, q_heads, 2 * full_head_dim}, stream);
            ref_parts.push_back(qsa_out_gate_stock(out_lanes[i], gate_i, rows, q_heads, stream));
            offset += rows;
        }
        auto expected = mx::contiguous(mx::concatenate(std::move(ref_parts), 0, stream), false, stream);
        mx::eval(actual, expected);
        mx::synchronize(stream);
        return actual.shape() == expected.shape() && actual.nbytes() == expected.nbytes() &&
               std::memcmp(actual.data<uint16_t>(), expected.data<uint16_t>(), actual.nbytes()) == 0;
    } catch (const std::exception&) {
        return false;
    }
}

inline bool qsa_out_gate_lanes_qualified(int q_heads) {
    if (q_heads != 16 && q_heads != 24) {
        return false;
    }
    const size_t slot = q_heads == 24 ? 1u : 0u;
    static std::array<std::once_flag, 2> flags{};
    static std::array<bool, 2> matched{};
    std::call_once(flags[slot], [&] {
        matched[slot] = qsa_out_gate_lanes_probe(q_heads);
    });
    return matched[slot];
}

inline bool prewarm_qsa_out_gate_lanes(int q_heads) {
    return qsa_out_gate_lanes_qualified(q_heads);
}

inline Array qsa_out_gate_lanes(std::span<const Array> out_lanes,
                                const Array& q_proj_all, int q_heads) {
    bool valid = qsa_out_gate_enabled() &&
                 out_lanes.size() >= 2 &&
                 out_lanes.size() <= static_cast<size_t>(qsa_out_gate_max_lanes) &&
                 q_proj_all.dtype() == mx::bfloat16 &&
                 q_proj_all.ndim() == 2 &&
                 q_proj_all.shape(1) == q_heads * 2 * full_head_dim;
    int total_rows = 0;
    if (valid) {
        for (const auto& out : out_lanes) {
            if (out.dtype() != mx::bfloat16 || out.ndim() != 3 ||
                out.shape(0) < 1 || out.shape(1) != q_heads || out.shape(2) != full_head_dim) {
                valid = false;
                break;
            }
            total_rows += out.shape(0);
        }
        valid = valid && total_rows == q_proj_all.shape(0) &&
                qsa_out_gate_lanes_qualified(q_heads);
    }
    if (valid) {
        qsa_out_gate_lanes_calls.fetch_add(1, std::memory_order_relaxed);
        return qsa_out_gate_lanes_fused(out_lanes, q_proj_all, q_heads);
    }
    std::vector<Array> parts;
    parts.reserve(out_lanes.size());
    int offset = 0;
    for (const auto& out_i : out_lanes) {
        const int rows = out_i.shape(0);
        const auto q_seg = mx::reshape(
            mx::slice(q_proj_all, {offset, 0}, {offset + rows, q_heads * 2 * full_head_dim}),
            {rows, q_heads, 2 * full_head_dim});
        const auto gate_i = mx::slice(
            q_seg, {0, 0, full_head_dim}, {rows, q_heads, 2 * full_head_dim});
        parts.push_back(qsa_out_gate_stock(out_i, gate_i, rows, q_heads));
        offset += rows;
    }
    return parts.size() == 1 ? std::move(parts[0]) : mx::concatenate(std::move(parts), 0);
}

inline Array full_attention_core(
    const Weights& weights, const std::string& prefix,
    const FullInputs& input, const Array& positions,
    AttentionCache& cache, const RotaryEmbedding& rotary,
    bool reuse_kv, bool decoding = false, bool singleton_selector = false,
    int indexed_batch_width = 0,
    const std::vector<Array>* batch_prep = nullptr,
    const Array* hoisted_q = nullptr,
    const std::pair<Array, Array>* hoisted_trig = nullptr) {
    constexpr float scale = 1.0f / 16.0f;
    const int rows = input.q.shape(0);
    // 24 query heads (80B) or 16 (35B-A3B); the projection carries the sigmoid gate.
    const int q_heads = query_heads_of(input.q);
    const int past = cache.kv_length;
    auto updated = cache.paged ? cache : std::move(cache);
    auto* pool = updated.paged.get();

    auto q_proj = mx::reshape(input.q,
                              {rows, q_heads, 2 * full_head_dim});
    auto q = hoisted_q
        ? *hoisted_q
        : mx::slice(q_proj, {0, 0, 0}, {rows, q_heads, full_head_dim});
    auto k = mx::reshape(input.k, {rows, kv_heads, full_head_dim});
    auto v = mx::reshape(input.v, {rows, kv_heads, full_head_dim});
    const auto index_prefix = prefix + ".indexer";
    auto index_proj = mx::reshape(input.index, {rows, index_heads + 1, index_head_dim});
    std::optional<std::vector<Array>> prep;
    if (!batch_prep && !hoisted_q && decoding && rows == 1 && past + rows >= (block_budget + 1) * block_size
        && flash_qk_prep::enabled()) {
        prep = flash_qk_prep::run(q_proj, k, index_proj, positions, rotary.axes,
                                 rotary.inv_freq, rotary.yarn, rotary.attention_scale,
                                 weights.get(prefix + ".q_norm.weight"),
                                 weights.get(prefix + ".k_norm.weight"),
                                 weights.get(index_prefix + ".q_layernorm.weight"),
                                 updated.qk_scales);
    }
    const auto* prepared = batch_prep ? batch_prep : prep ? &*prep : nullptr;
    std::optional<std::pair<Array, Array>> shared_trig;
    const auto& q_norm_w = weights.get(prefix + ".q_norm.weight");
    const auto& k_norm_w = weights.get(prefix + ".k_norm.weight");
    const bool can_fuse_qk_rope = !prepared && rows >= 2 && centered_norm_rope_enabled() &&
        q.dtype() == mx::bfloat16 && k.dtype() == mx::bfloat16 &&
        q.strides(2) == 1 && k.strides(2) == 1 &&
        q_norm_w.ndim() == 1 && q_norm_w.flags().row_contiguous && q_norm_w.shape(0) == full_head_dim &&
        k_norm_w.ndim() == 1 && k_norm_w.flags().row_contiguous && k_norm_w.shape(0) == full_head_dim &&
        centered_norm_rope_qualified(full_head_dim, q_norm_w.dtype(), rotary.yarn) &&
        centered_norm_rope_qualified(full_head_dim, k_norm_w.dtype(), rotary.yarn);
    if (prepared) {
        q = (*prepared)[0];
        k = (*prepared)[1];
    } else if (hoisted_q && hoisted_trig) {
        shared_trig.emplace(*hoisted_trig);
        k = centered_norm_rope_fused(k, k_norm_w, shared_trig->first, shared_trig->second, true);
    } else if (can_fuse_qk_rope) {
        shared_trig.emplace(rope_cos_sin(positions, rotary, q.dtype()));
        q = centered_norm_rope_fused(q, q_norm_w, shared_trig->first, shared_trig->second, false);
        k = centered_norm_rope_fused(k, k_norm_w, shared_trig->first, shared_trig->second, true);
    } else {
        if (!hoisted_q) {
            q = rope(centered_norm(q, q_norm_w), positions, rotary);
        }
        k = mx::transpose(rope(centered_norm(k, k_norm_w),
                               positions, rotary), {1, 0, 2});
    }
    v = mx::transpose(v, {1, 0, 2});
    if (!pool) append_attention_kv(updated, k, v, past, reuse_kv);
    auto pending = paged_append(updated, k, v, past);
    const auto appends = std::span(&pending, 1);
    // QSA reads the active prefix and uses the underlying head strides.

    auto raw_keys = mx::squeeze(mx::slice(index_proj, {0, index_heads, 0},
                                          {rows, index_heads + 1, index_head_dim}), 1);
    append_index_keys(weights, index_prefix, raw_keys, positions, updated, rotary,
                      qsa_singleton::bank_enabled(), shared_trig ? &*shared_trig : nullptr);
    // Coverage is complete up to the query immediately before block 513 closes.
    const int dense_rows = std::clamp((block_budget + 1) * block_size - 1 - past, 0, rows);
    std::vector<Array> outputs;
    if (dense_rows > 0) {
        qsa_native::counts.dense_rows += dense_rows;
        auto dense_q = mx::transpose(mx::slice(q, {0, 0, 0}, {dense_rows, q_heads, full_head_dim}),
                                     {1, 0, 2});
        const auto [dense_k, dense_v] = visible_kv(k, v, past + dense_rows, pool, appends);
        auto out = mx::fast::scaled_dot_product_attention(
            mx::expand_dims(dense_q, 0), mx::expand_dims(dense_k, 0),
            mx::expand_dims(dense_v, 0), scale, -1, dense_rows == 1 ? "" : "causal");
        outputs.push_back(mx::transpose(mx::squeeze(out, 0), {1, 0, 2}));
        if (pool) vf::async_eval(outputs.back());
    }
    if (dense_rows < rows) {
        auto index_q = mx::slice(index_proj, {dense_rows, 0, 0}, {rows, index_heads, index_head_dim});
        const auto& iq_norm_w = weights.get(index_prefix + ".q_layernorm.weight");
        if (prepared) {
            index_q = (*prepared)[2];
        } else if (shared_trig && index_q.dtype() == mx::bfloat16 && index_q.strides(2) == 1 &&
                   iq_norm_w.ndim() == 1 && iq_norm_w.flags().row_contiguous &&
                   iq_norm_w.shape(0) == index_head_dim &&
                   centered_norm_rope_qualified(index_head_dim, iq_norm_w.dtype(), rotary.yarn)) {
            const auto ic = dense_rows == 0
                ? shared_trig->first
                : mx::slice(shared_trig->first, {dense_rows, 0}, {rows, RotaryEmbedding::half});
            const auto is = dense_rows == 0
                ? shared_trig->second
                : mx::slice(shared_trig->second, {dense_rows, 0}, {rows, RotaryEmbedding::half});
            index_q = centered_norm_rope_fused(index_q, iq_norm_w, ic, is, false);
        } else {
            auto index_positions = mx::slice(positions, {dense_rows, 0}, {rows, 3});
            index_q = rope(centered_norm(index_q, iq_norm_w), index_positions, rotary);
        }
        auto sparse_q = mx::slice(q, {dense_rows, 0, 0}, {rows, q_heads, full_head_dim});
        const int offset = past + dense_rows;
        const auto bank = attention_detail::index_prefix(updated);
        // Decode scores against the BF16 bank when fused scoring qualifies.
        const auto score_bank = decoding && rows == 1 ? index_score_keys(updated) : bank;
        auto singleton = (singleton_selector || indexed_batch_width != 0) &&
                qsa_singleton::selector_enabled()
            ? singleton_sparse(sparse_q, k, v, index_q, score_bank, past + rows, indexed_batch_width, pool, appends)
            : std::nullopt;
        const auto route = qsa_native::route(sparse_q, k, v, index_q, bank);
        if (singleton) {
            outputs.push_back(std::move(*singleton));
        } else if (route != qsa_native::Route::portable) {
            outputs.push_back(qsa_native::rows(sparse_q, k, v, index_q, bank, offset,
                                               route, pool, appends));
        } else {
            qsa_native::counts.portable_sparse_rows += sparse_q.shape(0);
            outputs.push_back(sparse_rows(sparse_q, k, v, index_q, score_bank, offset,
                                          singleton_selector, indexed_batch_width, pool, appends));
        }
    }
    auto out = outputs.size() == 1 ? outputs.front() : mx::concatenate(outputs, 0);
    updated.kv_length = past + rows;
    cache = std::move(updated);
    return out;
}

inline Array full_attention_state(const Weights& weights, const std::string& prefix,
                                  const FullInputs& input, const Array& positions,
                                  AttentionCache& cache, const RotaryEmbedding& rotary,
                                  bool reuse_kv, bool decoding = false, bool singleton_selector = false,
                                  int indexed_batch_width = 0,
                                  const std::vector<Array>* batch_prep = nullptr) {
    const int rows = input.q.shape(0);
    const int q_heads = query_heads_of(input.q);
    auto q_proj = mx::reshape(input.q, {rows, q_heads, 2 * full_head_dim});
    auto gate = mx::slice(q_proj, {0, 0, full_head_dim}, {rows, q_heads, 2 * full_head_dim});
    auto out = full_attention_core(
        weights, prefix, input, positions, cache, rotary, reuse_kv, decoding,
        singleton_selector, indexed_batch_width, batch_prep, nullptr, nullptr);
    if (qsa_out_gate_enabled() && out.dtype() == mx::bfloat16 && gate.dtype() == mx::bfloat16 &&
        out.ndim() == 3 && gate.ndim() == 3 &&
        out.shape() == mx::Shape{rows, q_heads, full_head_dim} && gate.shape() == out.shape() &&
        out.strides(2) == 1 && gate.strides(2) == 1 &&
        out.strides(0) % 4 == 0 && out.strides(1) % 4 == 0 &&
        gate.strides(0) % 4 == 0 && gate.strides(1) % 4 == 0 &&
        qsa_out_gate_qualified(q_heads)) {
        return qsa_out_gate_fused(out, gate, rows, q_heads);
    }
    return qsa_out_gate_stock(out, gate, rows, q_heads);
}

inline Array full_attention(const Weights& weights, const std::string& prefix, const Array& x,
                            const Array& positions, AttentionCache& cache,
                            const RotaryEmbedding& rotary,
                            bool reuse_kv = flash_kv_reuse_enabled(), bool singleton_decode = false,
                            bool batch_decode = false) {
    auto out = full_attention_state(weights, prefix, full_inputs(weights, prefix, x),
                                    positions, cache, rotary, reuse_kv, singleton_decode || batch_decode, singleton_decode);
    auto projected = weights.linear(out, prefix + ".o_proj");
    if (x.shape(0) > 1 && own_prefill_tails() && cache.index_tail) {
        return mx::depends({projected}, {*cache.index_tail, *cache.index_tail_positions})[0];
    }
    return projected;
}

} // namespace attention_detail

// The caller supplies temporal, height, and width positions as int32 [T, 3].
// Position values affect RoPE. The cache cursor defines causal token order.
inline Array attention(const Weights& weights, const std::string& layer_prefix, bool linear,
                       const Array& x, const Array& positions, AttentionCache& cache,
                       const attention_detail::RotaryEmbedding& rotary =
                           attention_detail::RotaryEmbedding{}, bool singleton_decode = false,
                       bool batch_decode = false) {
    if (x.ndim() != 2 || x.shape(0) == 0 ||
        (x.shape(1) != attention_detail::hidden_size && x.shape(1) != 2048) ||
        positions.shape() != mx::Shape{x.shape(0), 3} || positions.dtype() != mx::int32) {
        throw std::invalid_argument("Flash attention requires hidden rows [T,2560] (Flash-Next) "
                                    "or [T,2048] (Qwen4-35B-A3B) and int32 positions [T,3]");
    }
    if (linear) {
        return attention_detail::gated_delta(weights, layer_prefix + ".linear_attn", x, cache);
    }
    return attention_detail::full_attention(weights, layer_prefix + ".self_attn", x, positions, cache, rotary,
                                            attention_detail::flash_kv_reuse_enabled(), singleton_decode, batch_decode);
}

} // namespace vf
