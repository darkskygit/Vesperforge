#pragma once

#include "metal_kernel.hpp"
#include "vendor/omlx_qsa/indexed_decode_source.hpp"

#include <mlx/mlx.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <stdexcept>
#include <string_view>
#include <variant>

namespace vf::qsa_indexed_decode {
namespace mx = mlx::core;
using mx::array;

// Flash-Next 80B: 24 query heads (GQA 12). Qwen4-35B-A3B: 16 query heads (GQA 8).
inline constexpr int query_heads = 24;
inline constexpr int kv_heads = 2;
inline constexpr int head_dim = 256;
inline constexpr int blocks = 128;
inline constexpr int single_pass_threads = 1024;

inline constexpr bool supported_query_heads(int heads) { return heads == 24 || heads == 16; }

// The vendored first pass hard-codes GQA 12 in its head index; the template argument GQA
// replaces it so one source serves 24 and 16 query heads.
inline const std::string& partials_source() {
    static const std::string source = [] {
        std::string text(omlx_qsa::indexed_decode_partials);
        constexpr std::string_view fixed = "kv_head * 12 +";
        const auto at = text.find(fixed);
        if (at == std::string::npos || text.find(fixed, at + 1) != std::string::npos) {
            throw std::logic_error("unexpected indexed QSA decode source");
        }
        text.replace(at, fixed.size(), "kv_head * GQA +");
        return text;
    }();
    return source;
}
inline thread_local uint64_t calls = 0;
inline thread_local std::array<uint64_t, 5> batch_lane_calls{};

inline bool batch_enabled() {
    static const bool requested = [] {
        const auto* flag = std::getenv("VESPERFORGE_FLASH_BATCH_INDEXED_QSA");
        return !flag || std::string_view(flag) != "0";
    }();
    return requested;
}

inline bool enabled() {
    static const bool requested = [] {
        const auto* flag = std::getenv("VESPERFORGE_FLASH_QSA_INDEXED_DECODE");
        return !flag || std::string_view(flag) != "0";
    }();
    return requested;
}

inline bool supports(const array& q, const array& k, const array& v, const array& indices) {
    return q.dtype() == mx::bfloat16 && k.dtype() == q.dtype() && v.dtype() == q.dtype() &&
           q.ndim() == 3 && supported_query_heads(q.shape(1)) &&
           q.shape() == mx::Shape{1, q.shape(1), head_dim} &&
           k.ndim() == 3 && k.shape(0) == kv_heads && k.shape(2) == head_dim && v.shape() == k.shape() &&
           indices.ndim() == 2 && indices.shape(0) == 1 && indices.dtype() == mx::int32 &&
           indices.shape(1) >= 2048 && indices.shape(1) <= 2051 &&
           q.strides(2) == 1 && k.strides(2) == 1 && v.strides(2) == 1 && indices.strides(1) >= 0;
}

// The selected token list has 2,048 to 2,051 keys and GQA is 8 or 12.
// MLX 0.32.5 uses a single dispatch on Base and Pro and 128 partitions on Max and Ultra.
inline char stock_arch() {
    static const char arch = []() -> char {
        try {
            const auto& info = mx::device_info(mx::Device::gpu);
            const auto it = info.find("architecture");
            const auto* name = it == info.end() ? nullptr : std::get_if<std::string>(&it->second);
            return name && !name->empty() ? name->back() : '\0';
        } catch (...) {
            return '\0';
        }
    }();
    return arch;
}

inline bool matches_stock_plan() {
    if (mx::default_device() != mx::Device::gpu || std::getenv("MLX_SDPA_BLOCKS")) {
        return false;
    }
    const char arch = stock_arch();
    return arch == 'd' || arch == 's' || arch == 'p' || arch == 'g';
}

inline bool stock_single_pass() {
    const char arch = stock_arch();
    return arch == 'p' || arch == 'g';
}

// Keep stock MLX's 32-way key traversal and FP32 softmax reduction. Index
// into the original cache at each slot so the gathered K/V never materialize.
inline constexpr auto single_pass_source = R"metal(
    constexpr int parts = 32;
    constexpr int elements = 8;
    const uint part = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint kv_head = head / GQA;
    const auto query = query_row + size_t(head) * query_stride + lane * elements;
    const auto key = key_bank + size_t(kv_head) * key_head_stride + lane * elements;
    const auto value = value_bank + size_t(kv_head) * value_head_stride + lane * elements;
    float q[elements];
    float acc[elements] = {};
    float peak = Limits<float>::finite_min;
    float total = 0.f;
    for (int i = 0; i < elements; ++i) {
        q[i] = 0.0625f * float(query[i]);
    }
    for (int slot = int(part); slot < count; slot += parts) {
        const size_t row = size_t(token_row[size_t(slot) * token_stride]);
        const auto k = key + row * key_token_stride;
        const auto v = value + row * value_token_stride;
        float score = 0.f;
        for (int i = 0; i < elements; ++i) {
            score += q[i] * float(k[i]);
        }
        score = simd_sum(score);
        const float next_peak = max(peak, score);
        const float keep = fast::exp(peak - next_peak);
        const float add = fast::exp(score - next_peak);
        total = total * keep + add;
        peak = next_peak;
        for (int i = 0; i < elements; ++i) {
            acc[i] = acc[i] * keep + add * float(v[i]);
        }
    }

    threadgroup float peaks[parts], totals[parts], transpose[parts][parts];
    if (lane == 0) {
        peaks[part] = peak;
        totals[part] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float factor = fast::exp(peaks[lane] - simd_max(peaks[lane]));
    const float denom = simd_sum(totals[lane] * factor);
    for (int i = 0; i < elements; ++i) {
        transpose[lane][part] = acc[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float merged = simd_sum(transpose[part][lane] * factor);
        acc[i] = denom == 0.f ? merged : merged / denom;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        for (int i = 0; i < elements; ++i) {
            output_row[size_t(head) * 256 + part * elements + i] = T(acc[i]);
        }
    }
)metal";

inline array launch_single_pass(const array& q, const array& k, const array& v, const array& indices) {
    static const auto kernel = vf::metal_kernel(
        "vf_qsa_indexed_single_pass", {"queries", "keys", "values", "indices"}, {"out"},
        std::string(R"metal(
            const uint head = threadgroup_position_in_grid.x;
            const auto query_row = queries;
            const auto query_stride = queries_strides[1];
            const auto key_bank = keys;
            const auto key_head_stride = keys_strides[0];
            const auto key_token_stride = keys_strides[1];
            const auto value_bank = values;
            const auto value_head_stride = values_strides[0];
            const auto value_token_stride = values_strides[1];
            const auto token_row = indices;
            const auto token_stride = indices_strides[1];
            const int count = indices_shape[1];
            auto output_row = out;
        )metal") + single_pass_source, "", false);
    const int heads = q.shape(1);
    return kernel({q, k, v, indices}, {{1, heads, head_dim}}, {q.dtype()},
                  {single_pass_threads * heads, 1, 1}, {single_pass_threads, 1, 1},
                  {{"T", q.dtype()}, {"GQA", heads / kv_heads}}, std::nullopt, false, {})[0];
}

// Indexed attention for supported q/k/v/indices, without the route checks.
inline array launch(const array& q, const array& k, const array& v, const array& indices) {
    // Callers supply ascending in-bounds ids from the native singleton selector.
    if (stock_single_pass()) {
        return launch_single_pass(q, k, v, indices);
    }
    static const auto first = vf::metal_kernel(
        "vf_flash_qsa_indexed_decode_1", {"queries", "keys", "values", "indices"},
        {"partials", "sums", "maxs"}, partials_source(), "", false);
    static const auto second = vf::metal_kernel(
        "vf_flash_qsa_indexed_decode_2", {"partials", "sums", "maxs"}, {"out"},
        omlx_qsa::indexed_decode_reduce, "", true);

    // Cache head strides can include unused capacity.
    const int heads = q.shape(1);
    const int gqa = heads / kv_heads;
    const mx::Shape sums_shape{heads, blocks};
    const auto partial = first(
        {q, k, v, indices}, {{heads, blocks, head_dim}, sums_shape, sums_shape},
        {q.dtype(), mx::float32, mx::float32}, {32 * kv_heads, gqa, blocks}, {32, gqa, 1},
        {{"BLOCKS", blocks}, {"T", q.dtype()}, {"GQA", gqa}}, std::nullopt, false, {});
    return second(partial, {{1, heads, head_dim}}, {q.dtype()}, {1024 * heads, 1, 1},
                  {1024, 1, 1}, {{"BLOCKS", blocks}, {"D", head_dim}, {"T", q.dtype()}},
                  std::nullopt, false, {})[0];
}

inline array stock_attention(const array& q, const array& k, const array& v, const array& ids) {
    const auto gather = [&](const array& cache) {
        return mx::transpose(mx::take(cache, ids, 1), {1, 0, 2, 3});
    };
    return mx::squeeze(mx::fast::scaled_dot_product_attention(
        mx::expand_dims(q, 2), gather(k), gather(v), 1.f / 16.f), 2);
}

inline array probe_input(const mx::Shape& shape, uint32_t seed) {
    return mx::astype(mx::random::normal(shape, mx::float32, 0.f, 1.f, mx::random::key(seed)),
                      mx::bfloat16);
}

inline bool same_bits(const array& a, const array& b) {
    return mx::array_equal(mx::view(a, mx::uint16), mx::view(b, mx::uint16)).item<bool>();
}

// Qualify each GQA geometry with a nonzero input over a nonconsecutive token list.
inline bool launches(int heads) {
    if (!matches_stock_plan() || !supported_query_heads(heads)) {
        return false;
    }
    const auto probe = [](int h) {
        bool exact = false;
        const bool runnable = vf::launches("indexed QSA decode", [&] {
            const auto q = probe_input({1, h, head_dim}, 1);
            const auto k = probe_input({kv_heads, 4096, head_dim}, 2);
            const auto v = probe_input({kv_heads, 4096, head_dim}, 3);
            const auto idx = mx::reshape(mx::arange(0, 4096, 2, mx::int32), {1, 2048});
            exact = same_bits(launch(q, k, v, idx), stock_attention(q, k, v, idx));
        });
        return runnable && exact;
    };
    if (heads == 24) {
        static const bool ok = probe(24);
        return ok;
    }
    static const bool ok = probe(16);
    return ok;
}

inline std::optional<array> attention(const array& q, const array& k, const array& v,
                                      const array& indices, int batch_width = 0) {
    if (!supports(q, k, v, indices) || !matches_stock_plan() || !launches(q.shape(1))) {
        return std::nullopt;
    }
    if (batch_width == 2 || batch_width == 4) {
        ++batch_lane_calls[batch_width];
    } else {
        ++calls;
    }
    return launch(q, k, v, indices);
}

// Pre-compile both indexed QSA decode pipelines at model load so short (<2048) warmups
// never pay Metal JIT latency inside the first long-context decode window.
inline void prewarm(int heads = query_heads) {
    if (!enabled() || !matches_stock_plan() || !supported_query_heads(heads)) {
        return;
    }
    (void)launches(heads);
}

} // namespace vf::qsa_indexed_decode
