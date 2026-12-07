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
           indices.shape(1) >= 2048 && indices.shape(1) <= 2051;
}

inline bool matches_stock_plan() {
    if (mx::default_device() != mx::Device::gpu || std::getenv("MLX_SDPA_BLOCKS")) {
        return false;
    }
    static const bool suitable = [] {
        const auto& info = mx::device_info();
        const auto it = info.find("architecture");
        const auto* architecture = it == info.end() ? nullptr : std::get_if<std::string>(&it->second);
        // MLX 0.32.5 (sdpa_vector_2pass) uses 128 two-pass partitions for 2,048–2,051 keys
        // on Ultra ('d') GPUs, and on Max ('s') GPUs whenever more than four simdgroups
        // (GQA x query rows) take part and the keys lie in (1,024, 8,192]: GQA 12 and 8 both.
        return architecture && (architecture->ends_with('d') || architecture->ends_with('s'));
    }();
    return suitable;
}

// Both indexed passes for supported q/k/v/indices, without the route checks.
inline array launch(const array& q, const array& k, const array& v, const array& indices) {
    // Callers supply ascending in-bounds ids from the native singleton selector.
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

// Both passes launch on this GPU for `heads` query heads, checked once per head count on
// zero inputs. Otherwise every call takes the stock SDPA.
inline bool launches(int heads) {
    const auto probe = [](int h) {
        return vf::launches("indexed QSA decode", [h] {
            const auto kv = mx::zeros({kv_heads, 2048, head_dim}, mx::bfloat16);
            const auto idx = mx::reshape(mx::arange(2048, mx::int32), {1, 2048});
            mx::eval(launch(mx::zeros({1, h, head_dim}, mx::bfloat16), kv, kv, idx));
        });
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
