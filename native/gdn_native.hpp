#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "precision.hpp"
#include "text_weights.hpp"
#include "vendor/omlx_gdn/decode_source.hpp"
#include "vendor/omlx_gdn/tb12_source.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <string_view>
#include <vector>

namespace vf::gdn {

inline constexpr int key_heads = 16;
// Flash-Next 80B and dense Qwen 27B use 48 value heads; Qwen4-35B-A3B uses 32.
inline constexpr int value_heads = 48;
inline constexpr int a3b_value_heads = 32;
inline constexpr int dim = 128;
inline constexpr int conv_width = 4;
inline constexpr int tail = conv_width - 1;
inline constexpr int channels_for(int hv) { return (2 * key_heads + hv) * dim; }
inline constexpr int channels = channels_for(value_heads);

// Value heads the fused kernels are instantiated for (an integer multiple of the key heads).
inline constexpr bool supported_value_heads(int hv) {
    return hv == value_heads || hv == a3b_value_heads;
}

// Value heads of a QKV / convolution channel count, or 0 when it is no supported geometry.
inline constexpr int value_heads_of(int conv_channels) {
    if (conv_channels % dim != 0) {
        return 0;
    }
    const int hv = conv_channels / dim - 2 * key_heads;
    return supported_value_heads(hv) ? hv : 0;
}

inline bool decode_enabled() {
    return precision::current().gdn_decode_fused();
}

struct Tb12Counts {
    uint64_t calls = 0;
    uint64_t checked = 0;
    uint64_t output_values = 0;
    uint64_t state_values = 0;
    uint64_t output_mismatches = 0;
    uint64_t state_mismatches = 0;
};

inline thread_local Tb12Counts tb12_counts;

inline bool prefill_prework_enabled() {
    return precision::current().gdn_prefill_prework();
}

inline thread_local uint64_t decode_calls = 0;
inline thread_local uint64_t prefill_prework_calls = 0;
inline thread_local uint64_t prefill_prework_vec_calls = 0;

// Set VESPERFORGE_GDN_PREFILL_PREWORK_VEC=0 to select the scalar GDN prefill prework kernel.
inline bool prefill_prework_vec_enabled() {
    const auto* value = std::getenv("VESPERFORGE_GDN_PREFILL_PREWORK_VEC");
    return !value || std::string_view(value) != "0";
}

inline bool tb12_enabled() {
    return precision::current().gdn_tb12();
}

inline bool tb12_verify() {
    return precision::current().gdn_tb12_verify();
}

inline mx::Shape recurrent_shape(int hv = value_heads) {
    return {1, hv, dim, dim};
}

inline bool tb12_eligible(const Array& q, const Array& k, const Array& v,
                          const Array& decay, const Array& beta, const Array& initial) {
    if (q.ndim() != 4 || v.ndim() != 4) {
        return false;
    }
    const int rows = q.shape(1);
    const int hv = v.shape(2);
    return rows >= 64 && rows <= 4096 && supported_value_heads(hv) && q.dtype() == mx::bfloat16 &&
           k.dtype() == mx::bfloat16 && v.dtype() == mx::bfloat16 &&
           decay.dtype() == mx::float32 && beta.dtype() == mx::bfloat16 &&
           initial.dtype() == mx::float32 && initial.shape() == recurrent_shape(hv) &&
           q.shape() == mx::Shape{1, rows, key_heads, dim} && k.shape() == q.shape() &&
           v.shape() == mx::Shape{1, rows, hv, dim} &&
           decay.shape() == mx::Shape{1, rows, hv} && beta.shape() == decay.shape();
}

inline std::vector<Array> tb12(const Array& q, const Array& k, const Array& v,
                               const Array& decay, const Array& beta, const Array& initial) {
    static const auto kernel = vf::metal_kernel(
        "vesperforge_gdn_prefill_tb12",
        {"q", "k", "v", "decay", "beta", "initial", "steps"}, {"output", "next"},
        metal::tb12);
    ++tb12_counts.calls;
    const int hv = v.shape(2);
    return kernel({q, k, v, decay, beta, initial, Array(q.shape(1))},
                  {v.shape(), initial.shape()}, {q.dtype(), mx::float32},
                  {128 * (dim / 16), hv, 1}, {128, 1, 1},
                  {{"T", q.dtype()}, {"KeyHeads", key_heads}, {"ValueHeads", hv}},
                  std::nullopt, false, {});
}

inline uint64_t tb12_mismatches(const Array& expected, const Array& actual) {
    const auto* lhs = expected.data<uint8_t>();
    const auto* rhs = actual.data<uint8_t>();
    if (std::memcmp(lhs, rhs, expected.nbytes()) == 0) {
        return 0;
    }
    uint64_t count = 0;
    const auto item = expected.itemsize();
    for (size_t offset = 0; offset < expected.nbytes(); offset += item) {
        count += std::memcmp(lhs + offset, rhs + offset, item) != 0;
    }
    return count;
}

inline bool check_tb12(const std::vector<Array>& expected, const std::vector<Array>& actual) {
    mx::eval(expected[0], expected[1], actual[0], actual[1]);
    const auto output_mismatches = tb12_mismatches(expected[0], actual[0]);
    const auto state_mismatches = tb12_mismatches(expected[1], actual[1]);
    ++tb12_counts.checked;
    tb12_counts.output_values += expected[0].size();
    tb12_counts.state_values += expected[1].size();
    tb12_counts.output_mismatches += output_mismatches;
    tb12_counts.state_mismatches += state_mismatches;
    return output_mismatches == 0 && state_mismatches == 0;
}

inline std::vector<std::pair<std::string, mx::fast::TemplateArg>> geometry(
    mx::Dtype dtype, bool dense_variant = false, int hv = value_heads) {
    return {{"T", dtype}, {"HK", key_heads}, {"HV", hv}, {"DK", dim},
            {"DV", dim}, {"C", channels_for(hv)}, {"DenseVariant", dense_variant}};
}

struct Prework {
    Array q, k, v, tail;
};

inline bool prefill_prework_eligible(const Array& qkv, const Array& history, const Array& weight) {
    if (qkv.ndim() != 2) {
        return false;
    }
    const int rows = qkv.shape(0);
    const int c = qkv.shape(1);
    return rows >= 64 && rows <= 4096 && value_heads_of(c) != 0 &&
           mx::default_device() == mx::Device::gpu &&
           qkv.dtype() == mx::bfloat16 && history.dtype() == qkv.dtype() &&
           weight.dtype() == qkv.dtype() && history.shape() == mx::Shape{tail, c} &&
           weight.shape() == mx::Shape{c, conv_width, 1};
}

template <bool DenseVariant = false>
inline Prework prefill_prework(const Array& qkv, const Array& history, const Array& weight,
                               float eps = 1e-6f, mx::StreamOrDevice stream = {},
                               bool record_call = true) {
    static const auto kernel = vf::metal_kernel(
        DenseVariant ? "vesperforge_gdn_prefill_prework_dense" : "vesperforge_gdn_prefill_prework",
        {"qkv", "history", "weight", "q_scale", "k_scale", "eps", "rows"},
        {"q", "k", "v", "tail"},
        metal::prefill_prework, metal::decode_header);
    static const auto vec_kernel = vf::metal_kernel(
        DenseVariant ? "vesperforge_gdn_prefill_prework_vec_dense" : "vesperforge_gdn_prefill_prework_vec",
        {"qkv", "history", "weight", "q_scale", "k_scale", "eps", "rows"},
        {"q", "k", "v", "tail"},
        metal::prefill_prework_vec, metal::decode_header, true);
    const int rows = qkv.shape(0);
    const int hv = value_heads_of(qkv.shape(1));
    if (hv == 0 || rows < tail) {
        throw std::invalid_argument("unsupported GDN prefill channel count or row count");
    }
    const auto dtype = qkv.dtype();
    const float scale = 1.0f / std::sqrt(dim);
    const Array q_scale = Array(DenseVariant ? scale * scale : scale, dtype);
    const Array k_scale = Array(DenseVariant ? scale : 1.0f, dtype);
    const bool use_vec = prefill_prework_vec_enabled() && dtype == mx::bfloat16 &&
                         mx::to_stream(stream).device == mx::Device::gpu && (dim % 4) == 0;
    auto out = use_vec
        ? vec_kernel({qkv, history, weight, q_scale, k_scale, Array(eps), Array(rows)},
                     {{1, rows, key_heads, dim}, {1, rows, key_heads, dim},
                      {1, rows, hv, dim}, history.shape()},
                     {dtype, dtype, dtype, dtype},
                     {32, ((rows + 3) / 4) * 4, 2 * key_heads + hv},
                     {32, 4, 1}, geometry(dtype, DenseVariant, hv), std::nullopt, false, stream)
        : kernel({qkv, history, weight, q_scale, k_scale, Array(eps), Array(rows)},
                 {{1, rows, key_heads, dim}, {1, rows, key_heads, dim},
                  {1, rows, hv, dim}, history.shape()},
                 {dtype, dtype, dtype, dtype}, {32, rows, 2 * key_heads + hv},
                 {32, 1, 1}, geometry(dtype, DenseVariant, hv), std::nullopt, false, stream);
    if (record_call) {
        ++prefill_prework_calls;
        if (use_vec) {
            ++prefill_prework_vec_calls;
        }
    }
    return {std::move(out[0]), std::move(out[1]), std::move(out[2]), std::move(out[3])};
}

struct PreworkDiagnostics {
    Prework result;
    Array convolved, activated;
};

template <bool DenseVariant = false>
inline PreworkDiagnostics diagnose_prefill_prework(const Array& qkv, const Array& history,
                                                   const Array& weight, float eps = 1e-6f,
                                                   mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        DenseVariant ? "vesperforge_gdn_prefill_prework_diagnostic_dense" : "vesperforge_gdn_prefill_prework_diagnostic",
        {"qkv", "history", "weight", "q_scale", "k_scale", "eps", "rows"},
        {"q", "k", "v", "tail", "diagnostic_conv", "diagnostic_activation"},
        std::string("#define VF_GDN_PREFILL_DIAGNOSTICS 1\n") + metal::prefill_prework,
        metal::decode_header);
    const int rows = qkv.shape(0);
    const int hv = value_heads_of(qkv.shape(1));
    if (hv == 0) {
        throw std::invalid_argument("unsupported GDN prefill channel count");
    }
    const auto dtype = qkv.dtype();
    const float scale = 1.0f / std::sqrt(dim);
    const Array q_scale = Array(DenseVariant ? scale * scale : scale, dtype);
    const Array k_scale = Array(DenseVariant ? scale : 1.0f, dtype);
    auto out = kernel({qkv, history, weight, q_scale, k_scale, Array(eps), Array(rows)},
                      {{1, rows, key_heads, dim}, {1, rows, key_heads, dim},
                       {1, rows, hv, dim}, history.shape(), qkv.shape(), qkv.shape()},
                      {dtype, dtype, dtype, dtype, dtype, dtype}, {32, rows, 2 * key_heads + hv},
                      {32, 1, 1}, geometry(dtype, DenseVariant, hv), std::nullopt, false, stream);
    return {{std::move(out[0]), std::move(out[1]), std::move(out[2]), std::move(out[3])},
            std::move(out[4]), std::move(out[5])};
}

// Set VESPERFORGE_GDN_FP32_PARAMS=0 to disable fused GDN paths for float32 dt_bias or norm.weight.
inline bool fp32_params_enabled() {
    const auto* value = std::getenv("VESPERFORGE_GDN_FP32_PARAMS");
    return !value || std::string_view(value) != "0";
}

// Returns the next convolution tail, FP32 state and gated projection input in that order.
template <bool DenseVariant = false>
inline std::vector<Array> decode(const Array& qkv, const Array& z, const Array& b, const Array& a,
                                 const Array& history, const Array& conv_weight, const Array& rate_log,
                                 const Array& step_bias, const Array& state, const Array& norm,
                                 float eps, mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        DenseVariant ? "vesperforge_gdn_decode_fused_dense" : "vesperforge_gdn_decode_fused",
        {"qkv", "z", "b_in", "a_in", "conv_state", "conv_w", "q_scale", "k_scale",
         "A_log", "dt_bias", "state_in", "norm_w", "eps"},
        {"conv_out", "state_out", "out"}, metal::decode, metal::decode_header);
    const int hv = state.shape(1);
    if (!supported_value_heads(hv) || state.shape() != recurrent_shape(hv) ||
        qkv.size() != static_cast<size_t>(channels_for(hv))) {
        throw std::invalid_argument("unsupported GDN decode geometry");
    }
    ++decode_calls;
    const auto dtype = qkv.dtype();
    const float scale = 1.0f / std::sqrt(dim);
    const Array q_scale = Array(DenseVariant ? scale * scale : scale, dtype);
    const Array k_scale = Array(DenseVariant ? scale : 1.0f, dtype);
    auto tmpl = geometry(dtype, DenseVariant, hv);
    tmpl.emplace_back("DT_F32", step_bias.dtype() == mx::float32);
    tmpl.emplace_back("W_F32", norm.dtype() == mx::float32);
    return kernel({qkv, z, b, a, history, conv_weight, q_scale, k_scale,
                   rate_log, step_bias, state, norm, Array(eps)},
                  {history.shape(), state.shape(), {1, hv * dim}},
                  {dtype, mx::float32, dtype}, {32, dim / 8, hv}, {32, dim / 8, 1},
                  std::move(tmpl), std::nullopt, false, stream);
}

inline bool fp32_params_probe(bool dense_variant, bool dt_f32, bool w_f32) {
    struct StreamDrainGuard {
        mx::Stream s;
        ~StreamDrainGuard() noexcept {
            try {
                mx::synchronize(s);
            } catch (...) {
            }
        }
    };
    struct RestoreCalls {
        uint64_t saved = decode_calls;
        ~RestoreCalls() { decode_calls = saved; }
    } restore;
    try {
        const auto stream = vf::new_stream(mx::Device::gpu);
        const StreamDrainGuard drain{stream};
        constexpr int key_dim = key_heads * dim;
        constexpr float eps = 1e-6f;
        const float scale = 1.0f / std::sqrt(dim);

        auto wave = [&](int elements, float freq, float amp, const mx::Shape& shape, mx::Dtype dt) {
            auto seq = mx::arange(elements, mx::float32, stream);
            return mx::reshape(
                mx::astype(mx::multiply(mx::sin(mx::multiply(seq, Array(freq), stream), stream),
                                        Array(amp), stream),
                           dt, stream),
                shape, stream);
        };
        auto exact_u16 = [&](const Array& lhs, const Array& rhs) {
            return mx::all(mx::equal(mx::view(lhs, mx::uint16, stream),
                                     mx::view(rhs, mx::uint16, stream), stream),
                           false, stream).item<bool>();
        };

        auto history = wave(tail * channels, 0.053f, 0.7f, {tail, channels}, mx::bfloat16);
        auto weight = wave(channels * conv_width, 0.089f, 0.5f, {channels, conv_width, 1}, mx::bfloat16);
        auto d_qkv = wave(channels, 0.041f, 0.8f, {1, channels}, mx::bfloat16);
        auto d_z = wave(value_heads * dim, 0.067f, 1.3f, {1, 1, value_heads, dim}, mx::bfloat16);
        auto d_b = wave(value_heads, 0.19f, 1.1f, {1, value_heads}, mx::bfloat16);
        auto d_a = wave(value_heads, 0.23f, 0.9f, {1, value_heads}, mx::bfloat16);
        auto d_rate_log = wave(value_heads, 0.31f, 0.6f, {value_heads}, mx::float32);
        auto d_step_bias = wave(value_heads, 0.29f, 0.4f, {value_heads},
                                dt_f32 ? mx::float32 : mx::bfloat16);
        auto d_state = mx::reshape(
            mx::multiply(mx::cos(mx::multiply(mx::arange(value_heads * dim * dim, mx::float32, stream),
                                              Array(0.013f), stream), stream),
                         Array(0.2f), stream),
            recurrent_shape(), stream);
        auto d_norm = wave(dim, 0.11f, 1.0f, {dim}, w_f32 ? mx::float32 : mx::bfloat16);

        auto dec = dense_variant
            ? decode<true>(d_qkv, d_z, d_b, d_a, history, weight, d_rate_log,
                           d_step_bias, d_state, d_norm, eps, stream)
            : decode<false>(d_qkv, d_z, d_b, d_a, history, weight, d_rate_log,
                            d_step_bias, d_state, d_norm, eps, stream);

        auto d_conv_in = mx::concatenate({history, d_qkv}, 0, stream);
        auto ref_dec_tail = mx::slice(d_conv_in, {1, 0}, {conv_width, channels}, stream);
        if (!exact_u16(dec[0], ref_dec_tail)) {
            return false;
        }
        auto taps = mx::transpose(mx::squeeze(weight, -1, stream), stream);
        auto d_conv = mx::astype(
            mx::sum(mx::multiply(mx::astype(taps, mx::float32, stream),
                                 mx::astype(d_conv_in, mx::float32, stream), stream),
                    0, true, stream),
            mx::bfloat16, stream);
        auto d_act = mx::multiply(d_conv, mx::sigmoid(d_conv, stream), stream);
        auto q_raw = mx::reshape(mx::slice(d_act, {0, 0}, {1, key_dim}, stream),
                                 {1, 1, key_heads, dim}, stream);
        auto k_raw = mx::reshape(mx::slice(d_act, {0, key_dim}, {1, 2 * key_dim}, stream),
                                 {1, 1, key_heads, dim}, stream);
        Array dq = q_raw, dk = k_raw;
        if (dense_variant) {
            dq = mx::multiply(Array(scale * scale, mx::bfloat16),
                              mx::fast::rms_norm(q_raw, std::nullopt, eps / dim, stream), stream);
            dk = mx::multiply(Array(scale, mx::bfloat16),
                              mx::fast::rms_norm(k_raw, std::nullopt, eps / dim, stream), stream);
        } else {
            auto l2 = [&](const Array& in) {
                return mx::multiply(
                    in,
                    mx::rsqrt(mx::add(mx::sum(mx::square(in, stream), -1, true, stream),
                                      Array(eps, mx::bfloat16), stream),
                              stream),
                    stream);
            };
            dq = mx::multiply(l2(q_raw), Array(scale, mx::bfloat16), stream);
            dk = l2(k_raw);
        }
        auto dv = mx::reshape(mx::slice(d_act, {0, 2 * key_dim}, {1, channels}, stream),
                              {1, 1, value_heads, dim}, stream);
        auto step = mx::add(d_a, d_step_bias, stream);
        auto rate = mx::exp(d_rate_log, stream);
        auto decay = mx::exp(
            mx::multiply(mx::negative(rate, stream),
                         mx::logaddexp(step, mx::zeros({}, step.dtype(), stream), stream), stream),
            stream);
        auto beta = mx::sigmoid(d_b, stream);
        auto rec = mx::fast::gated_delta_update(
            dq, dk, dv, mx::expand_dims(decay, 0, stream), mx::expand_dims(beta, 0, stream),
            d_state, std::nullopt, stream);
        auto normed = mx::fast::rms_norm(rec[0], d_norm, eps, stream);
        auto z_float = mx::astype(d_z, mx::float32, stream);
        auto gate = mx::sigmoid(z_float, stream);
        if (dense_variant) {
            gate = mx::multiply(z_float, gate, stream);
        }
        auto ref_out = mx::reshape(
            mx::astype(mx::multiply(mx::astype(normed, mx::float32, stream), gate, stream),
                       mx::bfloat16, stream),
            {1, value_heads * dim}, stream);
        return mx::allclose(dec[1], rec[1], 1e-4, 1e-4, false, stream).item<bool>() &&
               mx::allclose(mx::astype(dec[2], mx::float32, stream),
                            mx::astype(ref_out, mx::float32, stream),
                            2e-2, 1e-2, false, stream).item<bool>();
    } catch (const std::exception&) {
        return false;
    }
}

inline bool fp32_params_qualified(bool dense_variant, mx::Dtype dtype,
                                  mx::Dtype dt_dtype, mx::Dtype norm_dtype) {
    const bool dt_f32 = dt_dtype == mx::float32;
    const bool w_f32 = norm_dtype == mx::float32;
    if (!dt_f32 && !w_f32) {
        return dt_dtype == dtype && norm_dtype == dtype;
    }
    if (!fp32_params_enabled() || mx::default_device() != mx::Device::gpu ||
        dtype != mx::bfloat16 ||
        (dt_dtype != dtype && !dt_f32) || (norm_dtype != dtype && !w_f32)) {
        return false;
    }
    const size_t slot = (dense_variant ? 4u : 0u) + (dt_f32 ? 2u : 0u) + (w_f32 ? 1u : 0u);
    static std::array<std::once_flag, 8> flags{};
    static std::array<bool, 8> matched{};
    std::call_once(flags[slot], [&] {
        matched[slot] = fp32_params_probe(dense_variant, dt_f32, w_f32);
    });
    return matched[slot];
}

inline bool dense_exact_probe(mx::Stream stream) {
    constexpr int rows = 64;
    constexpr int key_dim = key_heads * dim;
    constexpr float eps = 1e-6f;
    const float scale = 1.0f / std::sqrt(dim);

    auto bf16_wave = [&](int elements, float freq, float amp, const mx::Shape& shape) {
        auto seq = mx::arange(elements, mx::float32, stream);
        return mx::reshape(
            mx::astype(mx::multiply(mx::sin(mx::multiply(seq, Array(freq), stream), stream),
                                    Array(amp), stream),
                       mx::bfloat16, stream),
            shape, stream);
    };
    auto exact_u16 = [&](const Array& lhs, const Array& rhs) {
        return mx::all(mx::equal(mx::view(lhs, mx::uint16, stream),
                                 mx::view(rhs, mx::uint16, stream), stream),
                       false, stream).item<bool>();
    };

    // 1. Verify DenseVariant prefill_prework bit-for-bit against stock MLX conv1d + rms_norm.
    auto qkv = bf16_wave(rows * channels, 0.037f, 0.9f, {rows, channels});
    auto history = bf16_wave(tail * channels, 0.053f, 0.7f, {tail, channels});
    auto weight = bf16_wave(channels * conv_width, 0.089f, 0.5f, {channels, conv_width, 1});
    auto pre = prefill_prework<true>(qkv, history, weight, eps, stream, false);

    auto conv_in = mx::concatenate({history, qkv}, 0, stream);
    auto ref_tail = mx::slice(conv_in, {rows, 0}, {rows + tail, channels}, stream);
    auto convolved = mx::squeeze(
        mx::conv1d(mx::expand_dims(conv_in, 0, stream), weight, 1, 0, 1, channels, stream), 0, stream);
    auto activated = mx::multiply(convolved, mx::sigmoid(convolved, stream), stream);
    auto q_raw = mx::reshape(mx::slice(activated, {0, 0}, {rows, key_dim}, stream),
                             {1, rows, key_heads, dim}, stream);
    auto k_raw = mx::reshape(mx::slice(activated, {0, key_dim}, {rows, 2 * key_dim}, stream),
                             {1, rows, key_heads, dim}, stream);
    auto v_ref = mx::reshape(mx::slice(activated, {0, 2 * key_dim}, {rows, channels}, stream),
                             {1, rows, value_heads, dim}, stream);
    auto q_ref = mx::multiply(Array(scale * scale, mx::bfloat16),
                              mx::fast::rms_norm(q_raw, std::nullopt, eps / dim, stream), stream);
    auto k_ref = mx::multiply(Array(scale, mx::bfloat16),
                              mx::fast::rms_norm(k_raw, std::nullopt, eps / dim, stream), stream);
    if (!exact_u16(pre.q, q_ref) || !exact_u16(pre.k, k_ref) ||
        !exact_u16(pre.v, v_ref) || !exact_u16(pre.tail, ref_tail)) {
        return false;
    }

    // 2. Verify DenseVariant fused decode kernel (RMS Q/K + SiLU gate) on the same stream.
    auto d_qkv = bf16_wave(channels, 0.041f, 0.8f, {1, channels});
    auto d_z = bf16_wave(value_heads * dim, 0.067f, 1.3f, {1, 1, value_heads, dim});
    auto d_b = bf16_wave(value_heads, 0.19f, 1.1f, {1, value_heads});
    auto d_a = bf16_wave(value_heads, 0.23f, 0.9f, {1, value_heads});
    auto d_rate_log = mx::multiply(
        mx::sin(mx::multiply(mx::arange(value_heads, mx::float32, stream), Array(0.31f), stream), stream),
        Array(0.6f), stream);
    auto d_step_bias = bf16_wave(value_heads, 0.29f, 0.4f, {value_heads});
    auto d_state = mx::reshape(
        mx::multiply(mx::cos(mx::multiply(mx::arange(value_heads * dim * dim, mx::float32, stream),
                                          Array(0.013f), stream), stream),
                     Array(0.2f), stream),
        recurrent_shape(), stream);
    auto d_norm = bf16_wave(dim, 0.11f, 1.0f, {dim});
    auto dec = decode<true>(d_qkv, d_z, d_b, d_a, history, weight, d_rate_log,
                            d_step_bias, d_state, d_norm, eps, stream);

    auto d_conv_in = mx::concatenate({history, d_qkv}, 0, stream);
    auto ref_dec_tail = mx::slice(d_conv_in, {1, 0}, {conv_width, channels}, stream);
    if (!exact_u16(dec[0], ref_dec_tail)) {
        return false;
    }
    auto taps = mx::transpose(mx::squeeze(weight, -1, stream), stream);
    auto d_conv = mx::astype(
        mx::sum(mx::multiply(mx::astype(taps, mx::float32, stream),
                             mx::astype(d_conv_in, mx::float32, stream), stream),
                0, true, stream),
        mx::bfloat16, stream);
    auto d_act = mx::multiply(d_conv, mx::sigmoid(d_conv, stream), stream);
    auto dq = mx::multiply(
        Array(scale * scale, mx::bfloat16),
        mx::fast::rms_norm(mx::reshape(mx::slice(d_act, {0, 0}, {1, key_dim}, stream),
                                       {1, 1, key_heads, dim}, stream),
                           std::nullopt, eps / dim, stream),
        stream);
    auto dk = mx::multiply(
        Array(scale, mx::bfloat16),
        mx::fast::rms_norm(mx::reshape(mx::slice(d_act, {0, key_dim}, {1, 2 * key_dim}, stream),
                                       {1, 1, key_heads, dim}, stream),
                           std::nullopt, eps / dim, stream),
        stream);
    auto dv = mx::reshape(mx::slice(d_act, {0, 2 * key_dim}, {1, channels}, stream),
                          {1, 1, value_heads, dim}, stream);
    auto step = mx::add(d_a, d_step_bias, stream);
    auto rate = mx::exp(d_rate_log, stream);
    auto decay = mx::exp(
        mx::multiply(mx::negative(rate, stream),
                     mx::logaddexp(step, mx::zeros({}, mx::bfloat16, stream), stream), stream),
        stream);
    auto beta = mx::sigmoid(d_b, stream);
    auto rec = mx::fast::gated_delta_update(
        dq, dk, dv, mx::expand_dims(decay, 0, stream), mx::expand_dims(beta, 0, stream),
        d_state, std::nullopt, stream);
    auto normed = mx::fast::rms_norm(rec[0], d_norm, eps, stream);
    auto z_float = mx::astype(d_z, mx::float32, stream);
    auto gate = mx::multiply(z_float, mx::sigmoid(z_float, stream), stream);
    auto ref_out = mx::reshape(
        mx::astype(mx::multiply(mx::astype(normed, mx::float32, stream), gate, stream),
                   mx::bfloat16, stream),
        {1, value_heads * dim}, stream);
    return mx::allclose(dec[1], rec[1], 1e-4, 1e-4, false, stream).item<bool>() &&
           mx::allclose(mx::astype(dec[2], mx::float32, stream),
                        mx::astype(ref_out, mx::float32, stream),
                        2e-2, 1e-2, false, stream).item<bool>();
}

inline bool dense_available() {
    const auto* setting = std::getenv("VESPERFORGE_GDN_DENSE_FUSED");
    if ((setting && std::string_view(setting) == "0") ||
        mx::default_device() != mx::Device::gpu) {
        return false;
    }
    static const bool passed = [] {
        try {
            return dense_exact_probe(vf::new_stream(mx::default_device()));
        } catch (const std::exception&) {
            return false;
        }
    }();
    return passed;
}

} // namespace vf::gdn
