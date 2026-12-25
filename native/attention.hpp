#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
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
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <mlx/primitives.h>
#include <numbers>
#include <optional>
#include <span>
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
    auto candidate = gdn::tb12(q, k, v, decay, beta, initial);
    if (gdn::tb12_verify()) {
        auto stock = reference();
        if (!gdn::check_tb12(stock, candidate)) {
            return stock;
        }
    }
    return candidate;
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

inline DeltaInputs delta_inputs(const Weights& weights, const std::string& prefix, const Array& x,
                                bool exact_lanes = false) {
    return {weights.linear(x, prefix + ".in_proj_qkv", exact_lanes),
            weights.linear(x, prefix + ".in_proj_z", exact_lanes),
            weights.linear(x, prefix + ".in_proj_a", exact_lanes),
            weights.linear(x, prefix + ".in_proj_b", exact_lanes)};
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

inline bool gdn_decay_beta_enabled() {
    static const bool enabled = [] {
        const auto* value = std::getenv("VESPERFORGE_GDN_DECAY_BETA");
        return !value || std::string_view(value) != "0";
    }();
    return enabled && mx::default_device() == mx::Device::gpu;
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
                                               mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_gdn_decay_beta", {"a", "b", "dt_bias", "A_log"}, {"decay", "beta"}, R"metal(
        #pragma clang fp contract(off)
        const uint head = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        if (row >= uint(Rows)) return;
        const uint idx = row * uint(HV) + head;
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
        const T softplus = T(float(positive) + float(T(log_val)));
        const float rate = metal::precise::exp(float(A_log[head]));
        decay[idx] = metal::precise::exp(-(rate * float(softplus)));
        const T bv = b[idx];
        const auto by = T(1) / (T(1) + metal::precise::exp(metal::abs(bv)));
        beta[idx] = (bv < T(0)) ? by : (T(1) - by);
        )metal");
    const int rows = a.shape(0);
    const int hv = a.shape(1);
    const int rpt = rows >= 8 ? (hv <= 32 ? 8 : 4) : 1;
    const int grid_rows = ((rows + rpt - 1) / rpt) * rpt;
    return kernel({a, b, dt_bias, rate_log}, {{1, rows, hv}, {1, rows, hv}},
                  {mx::float32, b.dtype()}, {hv, grid_rows, 1}, {hv, rpt, 1},
                  {{"T", a.dtype()}, {"A", rate_log.dtype()}, {"HV", hv}, {"Rows", rows}},
                  std::nullopt, false, stream);
}

inline bool gdn_decay_beta_probe(bool rate_f32) {
    try {
        const auto stream = vf::new_stream(mx::Device::gpu);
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
            mx::bfloat16, stream);
        const auto rate_log = mx::astype(
            mx::random::normal({hv}, mx::float32, 0.0f, 0.5f, mx::random::key(8104u), stream),
            rate_f32 ? mx::float32 : mx::bfloat16, stream);
        const auto actual = gdn_decay_beta_fused(a, b, dt_bias, rate_log, stream);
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

inline bool gdn_decay_beta_qualified(mx::Dtype rate_dtype) {
    if (rate_dtype == mx::float32) {
        static const bool ok = gdn_decay_beta_probe(true);
        return ok;
    }
    if (rate_dtype == mx::bfloat16) {
        static const bool ok = gdn_decay_beta_probe(false);
        return ok;
    }
    return false;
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
        if (dtype == norm.dtype() && dtype == step_bias.dtype() &&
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

    const bool own_tail = rows > 1 && own_prefill_tails();
    auto [q, k, v, next_tail] = own_tail &&
            gdn::prefill_prework_enabled() &&
            (!dense_variant || gdn::dense_available()) &&
            gdn::prefill_prework_eligible(qkv, history, conv_weight)
        ? (dense_variant
               ? gdn::prefill_prework<true>(qkv, history, conv_weight, eps)
               : gdn::prefill_prework<false>(qkv, history, conv_weight, eps))
        : delta_prework_stock(qkv, history, conv_weight, variant, own_tail);
    const auto& dt_bias = weights.get(prefix + ".dt_bias");
    const auto& rate_log = weights.get(prefix + ".A_log");
    const bool decay_beta_ok = gdn_decay_beta_enabled() &&
        a.dtype() == mx::bfloat16 && b.dtype() == mx::bfloat16 &&
        dt_bias.dtype() == mx::bfloat16 &&
        (rate_log.dtype() == mx::bfloat16 || rate_log.dtype() == mx::float32) &&
        a.ndim() == 2 && b.shape() == a.shape() &&
        dt_bias.shape() == mx::Shape{value_heads} && rate_log.shape() == mx::Shape{value_heads} &&
        value_heads > 0 && value_heads <= 1024 &&
        gdn_decay_beta_qualified(rate_log.dtype());
    auto decay_beta = decay_beta_ok
        ? gdn_decay_beta_fused(a, b, dt_bias, rate_log)
        : gdn_decay_beta_stock(a, b, dt_bias, rate_log);
    auto result = delta_scan(
        q, k, v, decay_beta[0], decay_beta[1],
        cache.recurrent, rows >= 64 && gdn::tb12_enabled());
    const auto& norm = weights.get(prefix + ".norm.weight");
    auto out = dense_variant
        ? gdn_out_norm::reference(result[0], z, norm, eps, true)
        : gdn_out_norm::run(result[0], z, norm, eps, false);

    cache.conv_tail = std::move(next_tail);
    cache.recurrent = std::move(result[1]);
    auto flat = mx::reshape(out, {rows, value_dim});
    return variant == DeltaVariant::DenseQwen && own_tail
        ? mx::depends({flat}, {*cache.conv_tail})[0] : flat;
}

// `VESPERFORGE_GDN_MULTISTEP=0` keeps one fused decode launch per row and lane.
inline bool gdn_multistep_enabled() {
    static const bool enabled = [] {
        const auto* value = std::getenv("VESPERFORGE_GDN_MULTISTEP");
        return !value || std::string_view(value) != "0";
    }();
    return enabled;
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
        lanes > gdn_multistep::max_split_lanes || steps < 1 || steps > 8 || lanes * steps < 2 ||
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
        dtype != b.dtype() || dtype != norm.dtype() || dtype != step_bias.dtype() ||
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
        constexpr int growth_blocks = 256;
        const int capacity = cache.max_capacity > 0
            ? std::max(end, (cache.max_capacity - 1) / block_size + 1)
            : ((end + growth_blocks - 1) / growth_blocks) * growth_blocks;
        auto grown = mx::zeros({capacity, index_head_dim}, block.dtype());
        if (start) {
            grown = mx::slice_update(grown, index_prefix(cache), {0, 0}, {start, index_head_dim});
        }
        cache.index_keys = std::move(grown);
        ++qsa_singleton::bank_grows;
    }
    cache.index_keys = mx::slice_update(*cache.index_keys, block, {start, 0}, {end, index_head_dim});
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

// Index keys for decode scoring: the first `rows` bank rows (all active rows when
// negative). A BF16 bank is read in place by the fused scorer (no mirror). Otherwise
// decode keeps an FP32 mirror of the padded bank and converts only the
// rows appended since the last read, instead of casting the whole bank per token.
// The mirror is a pure function of the bank rows, so scores stay bit identical.
// Append-only rules match the bank: rollback only lowers `index_bank_rows`, every
// append clamps `index_f32_rows` to its first row, and reads slice a prefix.
inline Array index_score_keys(AttentionCache& cache, int rows = -1) {
    const auto bank = index_prefix(cache);
    const int active = bank.shape(0);
    rows = rows < 0 ? active : rows;
    const bool fused = bank.dtype() == mx::bfloat16 && qsa_singleton::selector_enabled() &&
                       qsa_singleton::supported(rows, 0) && qsa_block_keys::enabled() &&
                       qsa_block_keys::qualified() && qsa_block_keys::select_qualified(rows);
    if (!cache.index_bank_rows || rows > active || !index_f32_enabled() || fused) {
        if (fused) {
            cache.index_keys_f32.reset();
            cache.index_f32_rows = 0;
        }
        return rows == active ? bank : mx::slice(bank, {0, 0}, {rows, index_head_dim});
    }
    const int capacity = cache.index_keys->shape(0);
    if (!cache.index_keys_f32 || cache.index_keys_f32->shape(0) < active) {
        // Reallocated when the index bank grows (for example when a server lease expands).
        cache.index_keys_f32 = mx::zeros({capacity, index_head_dim}, mx::float32);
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

// Keep head-major storage and give attention only the initialized prefix.
inline Array append_kv(std::optional<Array>& buffer, const Array& block, int past, bool reuse,
                       int max_capacity = 0) {
    if (!reuse) {
        buffer = buffer ? mx::concatenate({kv_prefix(*buffer, past), block}, 1) : block;
        return *buffer;
    }
    const int end = past + block.shape(1);
    if (!buffer || buffer->shape(1) < end) {
        const int capacity = kv_capacity(end, max_capacity);
        auto grown = mx::zeros({block.shape(0), capacity, block.shape(2)}, block.dtype());
        if (buffer) {
            auto prefix = kv_prefix(*buffer, past);
            grown = mx::slice_update(grown, prefix, {0, 0, 0}, prefix.shape());
        }
        buffer = std::move(grown);
    }
    buffer = mx::slice_update(*buffer, block, {0, past, 0}, {block.shape(0), end, block.shape(2)});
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
    k = append_kv(cache.keys, k, past, reuse, cache.max_capacity);
    v = append_kv(cache.values, v, past, reuse, cache.max_capacity);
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
    return {weights.linear(x, prefix + ".q_proj", exact_lanes),
            weights.linear(x, prefix + ".k_proj", exact_lanes),
            weights.linear(x, prefix + ".v_proj", exact_lanes),
            weights.linear(x, prefix + ".indexer.index_qk_proj", exact_lanes)};
}

inline bool qsa_out_gate_enabled() {
    static const bool enabled = [] {
        const auto* value = std::getenv("VESPERFORGE_QSA_OUT_GATE");
        return !value || std::string_view(value) != "0";
    }();
    return enabled && mx::default_device() == mx::Device::gpu;
}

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

inline Array full_attention_state(const Weights& weights, const std::string& prefix,
                                  const FullInputs& input, const Array& positions,
                                  AttentionCache& cache, const RotaryEmbedding& rotary,
                                  bool reuse_kv, bool decoding = false, bool singleton_selector = false,
                                  int indexed_batch_width = 0,
                                  const std::vector<Array>* batch_prep = nullptr) {
    constexpr float scale = 1.0f / 16.0f;
    const int rows = input.q.shape(0);
    // 24 query heads (80B) or 16 (35B-A3B); the projection carries the sigmoid gate.
    const int q_heads = query_heads_of(input.q);
    const int past = cache.kv_length;
    auto updated = cache.paged ? cache : std::move(cache);
    auto* pool = updated.paged.get();

    auto q_proj = mx::reshape(input.q,
                              {rows, q_heads, 2 * full_head_dim});
    auto q = mx::slice(q_proj, {0, 0, 0}, {rows, q_heads, full_head_dim});
    auto gate = mx::slice(q_proj, {0, 0, full_head_dim}, {rows, q_heads, 2 * full_head_dim});
    auto k = mx::reshape(input.k, {rows, kv_heads, full_head_dim});
    auto v = mx::reshape(input.v, {rows, kv_heads, full_head_dim});
    const auto index_prefix = prefix + ".indexer";
    auto index_proj = mx::reshape(input.index, {rows, index_heads + 1, index_head_dim});
    std::optional<std::vector<Array>> prep;
    if (!batch_prep && decoding && rows == 1 && past + rows >= (block_budget + 1) * block_size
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
    } else if (can_fuse_qk_rope) {
        shared_trig.emplace(rope_cos_sin(positions, rotary, q.dtype()));
        q = centered_norm_rope_fused(q, q_norm_w, shared_trig->first, shared_trig->second, false);
        k = centered_norm_rope_fused(k, k_norm_w, shared_trig->first, shared_trig->second, true);
    } else {
        q = rope(centered_norm(q, q_norm_w), positions, rotary);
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
