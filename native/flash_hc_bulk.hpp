#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "flash_hc_nax.hpp"
#include "text_weights.hpp"

#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string_view>
#include <unordered_map>

namespace vf::flash_hc_bulk {

inline constexpr int streams = 4;
// Flash-Next 80B defaults; Qwen4-35B-A3B instantiates the kernels at hidden 2048.
inline constexpr int hidden = 2560;
inline constexpr int width = streams * hidden;
inline constexpr int probe_rows = 1024;
inline constexpr int dense_up_mix_min_rows = 65;
inline constexpr int threads = hidden / 4;
inline constexpr float epsilon = 1e-6F;

// One thread per four channels of a stream: 640 threads (20 simdgroups) at 2560,
// 512 threads (16 simdgroups) at 2048.
inline constexpr bool supported_hidden(int h) { return h == 2560 || h == 2048; }
inline constexpr int threads_for(int h) { return h / 4; }

inline thread_local uint64_t norm_calls = 0;
inline thread_local uint64_t write_norm_calls = 0;
inline thread_local uint64_t mix_calls = 0;
inline thread_local uint64_t dense_up_mix_calls = 0;
inline thread_local uint64_t silu_calls = 0;
inline thread_local uint64_t inject_calls = 0;

struct Prepared {
    Array residual;
    Array normed;
};

inline Array reference_norm(const Array& x, const Array& weight, mx::StreamOrDevice stream = {}) {
    const int hidden = x.shape(-1) / streams;
    const auto groups = mx::reshape(mx::astype(x, mx::float32, stream), {-1, streams, hidden}, stream);
    const auto mean = mx::mean(mx::square(groups, stream), -1, true, stream);
    const auto inverse = mx::rsqrt(mx::add(mean, Array(epsilon), stream), stream);
    const auto scale = mx::add(Array(1.0F), mx::reshape(mx::astype(weight, mx::float32, stream),
                                                     {streams, hidden}, stream), stream);
    return mx::astype(mx::reshape(mx::multiply(mx::multiply(groups, inverse, stream), scale, stream),
                                 x.shape(), stream), x.dtype(), stream);
}

inline Array reference_write(const Array& x, const Array& branch, const Array& gate,
                             mx::StreamOrDevice stream = {}) {
    auto update = mx::multiply(mx::expand_dims(branch, 1, stream),
                               mx::expand_dims(gate, 2, stream), stream);
    return mx::add(x, mx::reshape(update, x.shape(), stream), stream);
}

inline Array reference_mix_up_mean(const Array& up, const Array& normed,
                                   mx::StreamOrDevice stream = {}) {
    const int h = normed.shape(-1) / streams;
    auto mix = mx::sigmoid(up, stream);
    auto prod = mx::multiply(mix, normed, stream);
    return mx::mean(mx::reshape(prod, {-1, streams, h}, stream), -2, false, stream);
}

inline Array reference_silu_quarter(const Array& projected, mx::StreamOrDevice stream = {}) {
    auto q = mx::divide(projected, Array(streams, projected.dtype()), stream);
    return mx::multiply(q, mx::sigmoid(q, stream), stream);
}

inline Array reference_inject_scale(const Array& projected, mx::StreamOrDevice stream = {}) {
    auto q = mx::divide(projected, Array(streams, projected.dtype()), stream);
    return mx::multiply(Array(2, projected.dtype()), mx::sigmoid(q, stream), stream);
}

inline constexpr auto mix_up_mean_source = R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        const uint row = threadgroup_position_in_grid.y;
        const uint col = thread_index_in_threadgroup * 4;
        const uint base = row * (4 * HIDDEN) + col;
        vec<X, 4> p[4];
        for (uint s = 0; s < 4; ++s) {
            const auto u = *(const device vec<X, 4>*)(up + base + s * HIDDEN);
            const auto n = *(const device vec<X, 4>*)(normed + base + s * HIDDEN);
            for (uint c = 0; c < 4; ++c) {
                const X ux = u[c];
                const X y = static_cast<X>(1) / (static_cast<X>(1) + metal::precise::exp(metal::abs(ux)));
                const X sig = (ux < static_cast<X>(0)) ? y : (static_cast<X>(1) - y);
                p[s][c] = sig * n[c];
            }
        }
        vec<X, 4> result;
        for (uint c = 0; c < 4; ++c) {
            if (MODE == 1) {
                const X acc = (((static_cast<X>(0) + p[0][c]) + p[1][c]) + p[2][c]) + p[3][c];
                result[c] = acc * static_cast<X>(0.25f);
            } else if (MODE == 2) {
                const float acc = (((0.0f + float(p[0][c])) + float(p[1][c])) + float(p[2][c])) + float(p[3][c]);
                result[c] = static_cast<X>(acc) * static_cast<X>(0.25f);
            } else {
                const float acc = (((0.0f + float(p[0][c])) + float(p[1][c])) + float(p[2][c])) + float(p[3][c]);
                result[c] = static_cast<X>(acc * 0.25f);
            }
        }
        *(device vec<X, 4>*)(out + row * HIDDEN + col) = result;
        )metal";

inline Array fused_mix_up_mean(const Array& up, const Array& normed, int mode,
                               mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vesperforge_flash_hc_bulk_mix_up_mean", {"up", "normed"}, {"out"}, mix_up_mean_source);
    const int rows = normed.shape(0);
    const int h = normed.shape(1) / streams;
    const int tg = threads_for(h);
    return kernel({up, normed}, {{rows, h}}, {normed.dtype()},
                  {tg, rows, 1}, {tg, 1, 1},
                  {{"X", normed.dtype()}, {"HIDDEN", h}, {"MODE", mode}},
                  std::nullopt, false, stream)[0];
}

inline constexpr auto silu_quarter_source = R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        const uint idx = thread_position_in_grid.x * 4;
        const auto v = *(const device vec<X, 4>*)(x + idx);
        vec<X, 4> out_v;
        for (uint c = 0; c < 4; ++c) {
            const X q = v[c] * static_cast<X>(0.25f);
            const X y = static_cast<X>(1) / (static_cast<X>(1) + metal::precise::exp(metal::abs(q)));
            const X sig = (q < static_cast<X>(0)) ? y : (static_cast<X>(1) - y);
            out_v[c] = q * sig;
        }
        *(device vec<X, 4>*)(y + idx) = out_v;
        )metal";

inline Array fused_silu_quarter(const Array& projected, mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vesperforge_flash_hc_bulk_silu_quarter", {"x"}, {"y"}, silu_quarter_source);
    const int vecs = static_cast<int>(projected.size()) / 4;
    return kernel({projected}, {projected.shape()}, {projected.dtype()},
                  {vecs, 1, 1}, {std::min(vecs, 256), 1, 1},
                  {{"X", projected.dtype()}}, std::nullopt, false, stream)[0];
}

inline constexpr auto inject_scale_source = R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        const uint row = thread_position_in_grid.x;
        const auto v = *(const device vec<X, 4>*)(x + row * 4);
        vec<X, 4> out_v;
        for (uint c = 0; c < 4; ++c) {
            const X q = v[c] * static_cast<X>(0.25f);
            const X y = static_cast<X>(1) / (static_cast<X>(1) + metal::precise::exp(metal::abs(q)));
            const X sig = (q < static_cast<X>(0)) ? y : (static_cast<X>(1) - y);
            out_v[c] = static_cast<X>(2.0f) * sig;
        }
        *(device vec<X, 4>*)(y + row * 4) = out_v;
        )metal";

inline Array fused_inject_scale(const Array& projected, mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vesperforge_flash_hc_bulk_inject_scale", {"x"}, {"y"}, inject_scale_source);
    const int rows = projected.shape(0);
    return kernel({projected}, {projected.shape()}, {projected.dtype()},
                  {rows, 1, 1}, {std::min(rows, 256), 1, 1},
                  {{"X", projected.dtype()}}, std::nullopt, false, stream)[0];
}

// Match the stock FP32 reduction and preserve both BF16 casts at the handoff.
inline constexpr auto source = R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        const uint row = threadgroup_position_in_grid.y;
        const uint width_per_stream = HIDDEN;
        const uint column = thread_index_in_threadgroup * 4;
        const uint offset = row * width_per_stream + column;
        const uint weight_offset = (row % 4) * width_per_stream + column;
        auto input = *(const device vec<X, 4>*)(x + offset);
#ifdef VF_HC_WRITE
        const uint token = row / 4;
        const auto update = *(const device vec<X, 4>*)(
            branch + token * width_per_stream + column);
        const float gate_value = float(gate[row]);
        for (uint n = 0; n < 4; ++n) {
            const X scaled = static_cast<X>(float(update[n]) * gate_value);
            input[n] = static_cast<X>(float(input[n]) + float(scaled));
        }
        *(device vec<X, 4>*)(residual + offset) = input;
#endif
        const auto scale = *(const device vec<W, 4>*)(weight + weight_offset);

        float partial = 0.0f;
        for (uint n = 0; n < 4; ++n) {
            const float value = float(input[n]);
            partial = value * value + partial;
        }
        partial = simd_sum(partial);
        constexpr uint simds = HIDDEN / 128;
        threadgroup float simd_partials[simds];
        const uint lane = thread_index_in_simdgroup;
        if (lane == 0) {
            simd_partials[simdgroup_index_in_threadgroup] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float sum = simd_sum(lane < simds ? simd_partials[lane] : 0.0f);
        // In the eager graph the multiplication and addition round separately.
        volatile float mean = sum * constants[0];
        const float inv = metal::precise::rsqrt(mean + constants[1]);
        vec<X, 4> result;
        for (uint n = 0; n < 4; ++n) {
            result[n] = static_cast<X>((float(input[n]) * inv) * (1.0f + float(scale[n])));
        }
        *(device vec<X, 4>*)(y + offset) = result;
        )metal";

inline const Array& norm_constants(int h) {
    static const Array wide({1.0F / 2560, epsilon});
    static const Array narrow({1.0F / 2048, epsilon});
    return h == 2048 ? narrow : wide;
}

inline Array fused_norm(const Array& x, const Array& weight, mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vesperforge_flash_hc_bulk_norm", {"x", "weight", "constants"}, {"y"}, source);
    const int h = x.shape(1) / streams;
    const int tg = threads_for(h);
    return kernel({x, weight, norm_constants(h)}, {x.shape()}, {x.dtype()},
                  {tg, x.shape(0) * streams, 1}, {tg, 1, 1},
                  {{"X", x.dtype()}, {"W", weight.dtype()}, {"HIDDEN", h}}, std::nullopt, false,
                  stream)[0];
}

inline Prepared fused_write(const Array& x, const Array& branch, const Array& gate,
                            const Array& weight, mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vesperforge_flash_hc_bulk_write_norm", {"x", "weight", "constants", "branch", "gate"},
        {"residual", "y"}, source, "#define VF_HC_WRITE 1\n");
    const int h = x.shape(1) / streams;
    const int tg = threads_for(h);
    const auto outputs = kernel({x, weight, norm_constants(h), branch, gate},
        {x.shape(), x.shape()}, {x.dtype(), x.dtype()}, {tg, x.shape(0) * streams, 1}, {tg, 1, 1},
        {{"X", x.dtype()}, {"W", weight.dtype()}, {"HIDDEN", h}}, std::nullopt, false, stream);
    return {outputs[0], outputs[1]};
}

inline bool equal_bits(const Array& a, const Array& b, mx::StreamOrDevice stream) {
    return mx::all(mx::equal(mx::view(a, mx::uint16, stream), mx::view(b, mx::uint16, stream), stream),
                   false, stream).item<bool>();
}

inline bool exact_probe(mx::Stream stream, int hidden = flash_hc_bulk::hidden) {
    constexpr int rows = probe_rows;
    const int width = streams * hidden;
    const auto tokens = mx::arange(rows, mx::float32, stream);
    const auto columns = mx::arange(width, mx::float32, stream);
    const auto col_phase = mx::multiply(columns, Array(0.41421F), stream);
    const auto row_phase = mx::expand_dims(mx::multiply(tokens, Array(0.173F), stream), 1, stream);
    const auto phase = mx::add(row_phase, col_phase, stream);
    const auto scale = mx::expand_dims(
        mx::multiply(mx::remainder(tokens, Array(79.0F), stream), Array(0.038F), stream), 1, stream);
    const auto x = mx::astype(mx::multiply(mx::sin(phase, stream), scale, stream), mx::bfloat16, stream);
    const auto weight = mx::multiply(mx::cos(col_phase, stream), Array(0.28F), stream);
    const auto branch = mx::astype(mx::cos(mx::slice(phase, {0, 0}, {rows, hidden}, stream), stream),
                                  mx::bfloat16, stream);
    const auto gate = mx::astype(mx::sigmoid(mx::slice(phase, {0, 0}, {rows, streams}, stream), stream),
                                mx::bfloat16, stream);
    const auto written = reference_write(x, branch, gate, stream);
    for (const auto& dtype : {mx::float32, mx::bfloat16}) {
        const auto w = mx::astype(weight, dtype, stream);
        const auto candidate = fused_write(x, branch, gate, w, stream);
        if (!equal_bits(fused_norm(x, w, stream), reference_norm(x, w, stream), stream)
            || !equal_bits(candidate.residual, written, stream)
            || !equal_bits(candidate.normed, reference_norm(written, w, stream), stream)) {
            return false;
        }
    }
    return true;
}

// The fused kernels at `hidden` matched stock MLX bit for bit on this device (probed once
// per hidden width: MLX may pick another reduction for another row length).
inline bool qualified(int hidden) {
    if (!supported_hidden(hidden)) {
        return false;
    }
    const auto probe = [](int h) {
        try {
            return exact_probe(vf::new_stream(mx::Device::gpu), h);
        } catch (const std::exception&) {
            return false;
        }
    };
    if (hidden == 2048) {
        static const bool narrow = probe(2048);
        return narrow;
    }
    static const bool wide = probe(2560);
    return wide;
}

inline bool available(bool batch_default, int hidden = flash_hc_bulk::hidden) {
    const auto* flag = std::getenv("VESPERFORGE_FLASH_PREFILL_HC_BULK");
    if ((flag ? std::string_view(flag) != "1" : !batch_default) ||
        mx::default_device() != mx::Device::gpu) {
        return false;
    }
    return qualified(hidden);
}

inline bool valid_weight(const Array& weight) {
    return supported_hidden(static_cast<int>(weight.size()) / streams) &&
           static_cast<int>(weight.size()) % streams == 0 &&
           (weight.dtype() == mx::bfloat16 || weight.dtype() == mx::float32);
}

inline Array normalize(const Array& x, const Array& weight) {
    if (!valid_weight(weight) || x.ndim() != 2 || x.shape(1) != static_cast<int>(weight.size()) ||
        !qualified(x.shape(1) / streams)) {
        return reference_norm(x, weight);
    }
    ++norm_calls;
    return fused_norm(x, weight);
}

inline Prepared write_normalize(const Array& x, const Array& branch, const Array& gate,
                                const Array& weight) {
    const int hidden = x.ndim() == 2 ? x.shape(1) / streams : 0;
    if (!valid_weight(weight) || x.shape(1) != static_cast<int>(weight.size()) ||
        !qualified(hidden) || branch.shape() != mx::Shape{x.shape(0), hidden}
        || gate.shape() != mx::Shape{x.shape(0), streams} || branch.dtype() != x.dtype()
        || gate.dtype() != x.dtype()) {
        auto residual = reference_write(x, branch, gate);
        return {residual, reference_norm(residual, weight)};
    }
    ++write_norm_calls;
    return fused_write(x, branch, gate, weight);
}

inline int mix_mode(int h) {
    if (!supported_hidden(h) || mx::default_device() != mx::Device::gpu) {
        return 0;
    }
    const auto probe = [](int hidden_w) -> int {
        try {
            auto stream = vf::new_stream(mx::Device::gpu);
            constexpr int rows = probe_rows;
            const int w = streams * hidden_w;
            auto seq = mx::arange(rows * w, mx::float32, stream);
            auto up = mx::reshape(mx::astype(mx::multiply(mx::sin(mx::multiply(seq, Array(0.137F), stream), stream),
                                                          Array(3.2F), stream), mx::bfloat16, stream), {rows, w}, stream);
            auto normed = mx::reshape(mx::astype(mx::multiply(mx::cos(mx::multiply(seq, Array(0.271F), stream), stream),
                                                              Array(1.7F), stream), mx::bfloat16, stream), {rows, w}, stream);
            auto ref = reference_mix_up_mean(up, normed, stream);
            for (int m : {2, 1, 3}) {
                if (equal_bits(fused_mix_up_mean(up, normed, m, stream), ref, stream)) {
                    return m;
                }
            }
        } catch (const std::exception&) {
        }
        return 0;
    };
    if (h == 2048) {
        static const int narrow = probe(2048);
        return narrow;
    }
    static const int wide = probe(2560);
    return wide;
}

inline bool silu_quarter_qualified() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    static const bool ok = [] {
        try {
            auto stream = vf::new_stream(mx::Device::gpu);
            auto seq = mx::arange(probe_rows * 256, mx::float32, stream);
            auto p = mx::reshape(mx::astype(mx::multiply(mx::sin(mx::multiply(seq, Array(0.193F), stream), stream),
                                                         Array(6.0F), stream), mx::bfloat16, stream), {probe_rows, 256}, stream);
            return equal_bits(fused_silu_quarter(p, stream), reference_silu_quarter(p, stream), stream);
        } catch (const std::exception&) {
            return false;
        }
    }();
    return ok;
}

inline bool inject_scale_qualified() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    static const bool ok = [] {
        try {
            auto stream = vf::new_stream(mx::Device::gpu);
            auto seq = mx::arange(probe_rows * streams, mx::float32, stream);
            auto p = mx::reshape(mx::astype(mx::multiply(mx::sin(mx::multiply(seq, Array(0.311F), stream), stream),
                                                         Array(6.0F), stream), mx::bfloat16, stream), {probe_rows, streams}, stream);
            return equal_bits(fused_inject_scale(p, stream), reference_inject_scale(p, stream), stream);
        } catch (const std::exception&) {
            return false;
        }
    }();
    return ok;
}

inline bool up_mix_probe(int h, int rank, int group_size, int mode, int bits = 8) {
    try {
        const auto stream = vf::new_stream(mx::Device::gpu);
        const auto sample = [&](const mx::Shape& shape, uint64_t seed, float scale) {
            return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale,
                                                mx::random::key(seed), stream),
                              mx::bfloat16, stream);
        };
        const int rows = group_size == 64 ? 64 : 65;
        const auto input = sample({rows, rank}, 17431u, 0.4f);
        const auto normed = sample({rows, streams * h}, 19423u, 1.f);
        const auto weight = sample({streams * h, rank}, 28791u, 0.05f);
        const auto packed = mx::quantize(weight, group_size, bits, "affine", std::nullopt, stream);
        const auto up = mx::quantized_matmul(input, packed[0], packed[1], packed[2],
                                             true, group_size, bits, "affine", stream);
        return equal_bits(flash_hc_nax::up_mix(input, normed, packed[0], packed[1], packed[2],
                                               group_size, mode, stream, bits),
                          reference_mix_up_mean(up, normed, stream), stream);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: Flash HC up-mix probe failed: %s\n", error.what());
        return false;
    }
}

inline bool up_mix_qualified(int h, int group_size, int bits, int mode) {
    const int rank = h / 8;
    if (!supported_hidden(h) || mode == 0 || mode != mix_mode(h) ||
        (bits != 4 && bits != 5 && bits != 6 && bits != 8) ||
        (group_size != 32 && group_size != 64 && group_size != 128) ||
        rank % group_size != 0 || (rank * bits) % 32 != 0) {
        return false;
    }
    static std::mutex mutex;
    static std::unordered_map<uint64_t, bool> cache;
    const uint64_t key = (static_cast<uint64_t>(h) << 32) |
                         (static_cast<uint64_t>(group_size) << 16) |
                         (static_cast<uint64_t>(bits) << 8) |
                         static_cast<uint64_t>(mode);
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (const auto it = cache.find(key); it != cache.end()) {
            return it->second;
        }
    }
    const bool verdict = up_mix_probe(h, rank, group_size, mode, bits);
    std::lock_guard<std::mutex> lock(mutex);
    return cache.emplace(key, verdict).first->second;
}

inline bool up_mix_dense_probe(int h, int rank, int mode) {
    try {
        const auto stream = vf::new_stream(mx::Device::gpu);
        const auto sample = [&](const mx::Shape& shape, uint64_t seed, float scale) {
            return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale,
                                                mx::random::key(seed), stream),
                              mx::bfloat16, stream);
        };
        const auto weight = sample({streams * h, rank}, 652u, 0.18f);
        const auto wt = mx::transpose(weight, stream);
        for (const int rows : {dense_up_mix_min_rows, 128}) {
            const auto input = sample({rows, rank}, 650u, 0.25f);
            const auto normed = sample({rows, streams * h}, 654u, 1.15f);
            const auto up = mx::matmul(input, wt, stream);
            if (!equal_bits(flash_hc_nax::up_mix_dense(input, normed, weight, mode, stream),
                            reference_mix_up_mean(up, normed, stream), stream)) {
                return false;
            }
        }
        return true;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: Flash HC dense up-mix probe failed: %s\n", error.what());
        return false;
    }
}

inline bool up_mix_dense_qualified(int h, int mode) {
    if (mode == 0 || mode != mix_mode(h)) {
        return false;
    }
    if (h == 2048) {
        static const bool narrow = up_mix_dense_probe(2048, 256, mode);
        return narrow;
    }
    static const bool wide = up_mix_dense_probe(2560, 320, mode);
    return wide;
}

inline std::optional<Array> project_up_mix(const Weights& weights, const std::string& prefix,
                                          const Array& input, const Array& normed) {
    // Set VESPERFORGE_FLASH_HC_UP_MIX=0 to use standalone up projection and mixing.
    const auto* env_value = std::getenv("VESPERFORGE_FLASH_HC_UP_MIX");
    const bool enabled = !env_value || std::string_view(env_value) != "0";
    if (!enabled || mx::default_device() != mx::Device::gpu || !mx::metal::is_nax_available() ||
        input.ndim() != 2 || input.shape(0) < 64 || input.dtype() != mx::bfloat16 ||
        normed.dtype() != input.dtype() || normed.ndim() != 2 ||
        normed.shape(0) != input.shape(0)) {
        return std::nullopt;
    }
    const int h = normed.shape(1) / streams;
    const int rank = input.shape(1);
    if (!supported_hidden(h) || normed.shape(1) != streams * h || rank != h / 8) {
        return std::nullopt;
    }
    if (!weights.has(prefix + ".scales")) {
        // Small-row stock GEMM can use a different accumulation order.
        if (input.shape(0) < dense_up_mix_min_rows) {
            return std::nullopt;
        }
        const auto it = weights.tensors.find(prefix + ".weight");
        if (it == weights.tensors.end()) {
            return std::nullopt;
        }
        const auto& weight = it->second;
        if (weight.dtype() != mx::bfloat16 || weight.shape() != mx::Shape{streams * h, rank} ||
            !weight.flags().row_contiguous) {
            return std::nullopt;
        }
        const int mode = mix_mode(h);
        if (!up_mix_dense_qualified(h, mode)) {
            return std::nullopt;
        }
        ++mix_calls;
        ++dense_up_mix_calls;
        return flash_hc_nax::up_mix_dense(input, normed, weight, mode);
    }
    const auto q = weights.quant(prefix);
    if ((q.bits != 4 && q.bits != 5 && q.bits != 6 && q.bits != 8) ||
        (q.group_size != 32 && q.group_size != 64 && q.group_size != 128) ||
        rank % q.group_size != 0 || (rank * q.bits) % 32 != 0 ||
        !weights.has(prefix + ".weight") || !weights.has(prefix + ".biases")) {
        return std::nullopt;
    }
    const auto& weight = weights.get(prefix + ".weight");
    const auto& scales = weights.get(prefix + ".scales");
    const auto& biases = weights.get(prefix + ".biases");
    const int packed_cols = rank * q.bits / 32;
    const mx::Shape affine_shape{streams * h, rank / q.group_size};
    if (weight.dtype() != mx::uint32 || weight.shape() != mx::Shape{streams * h, packed_cols} ||
        scales.dtype() != input.dtype() || biases.dtype() != input.dtype() ||
        scales.shape() != affine_shape || biases.shape() != affine_shape) {
        return std::nullopt;
    }
    const int mode = mix_mode(h);
    if (!mode || !up_mix_qualified(h, q.group_size, q.bits, mode)) {
        return std::nullopt;
    }
    ++mix_calls;
    return flash_hc_nax::up_mix(input, normed, weight, scales, biases, q.group_size, mode, {}, q.bits);
}

inline Array mix_up_mean(const Array& up, const Array& normed) {
    const int h = normed.ndim() == 2 ? normed.shape(1) / streams : 0;
    if (normed.dtype() == mx::bfloat16 && up.dtype() == mx::bfloat16 &&
        normed.shape() == up.shape() && normed.shape(1) == h * streams &&
        up.flags().row_contiguous && normed.flags().row_contiguous) {
        const int mode = mix_mode(h);
        if (mode != 0) {
            ++mix_calls;
            return fused_mix_up_mean(up, normed, mode);
        }
    }
    return reference_mix_up_mean(up, normed);
}

inline Array silu_quarter(const Array& projected) {
    if (projected.dtype() == mx::bfloat16 && projected.ndim() == 2 &&
        projected.size() >= 64 && projected.size() % 4 == 0 &&
        projected.flags().row_contiguous && silu_quarter_qualified()) {
        ++silu_calls;
        return fused_silu_quarter(projected);
    }
    return reference_silu_quarter(projected);
}

inline Array inject_scale(const Array& projected) {
    if (projected.dtype() == mx::bfloat16 && projected.ndim() == 2 &&
        projected.shape(0) >= 64 && projected.shape(1) == streams &&
        projected.flags().row_contiguous && inject_scale_qualified()) {
        ++inject_calls;
        return fused_inject_scale(projected);
    }
    return reference_inject_scale(projected);
}

} // namespace vf::flash_hc_bulk
