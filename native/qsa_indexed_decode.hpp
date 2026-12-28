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

inline constexpr int single_pass_group = 2;

// Read VESPERFORGE_QSA_INDEXED_DECODE_FAST=0 to fall back to the original scalar single-pass kernel.
inline bool fast_enabled() {
    const auto* flag = std::getenv("VESPERFORGE_QSA_INDEXED_DECODE_FAST");
    return !flag || std::string_view(flag) != "0";
}

// Original scalar single-pass body kept for VESPERFORGE_QSA_INDEXED_DECODE_FAST=0 fallback.
inline constexpr auto single_pass_legacy_source = R"metal(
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

// Keep stock MLX's 32-way key traversal and FP32 softmax reduction with 16B vectorized
// loads and bank-conflict-free 4-barrier transpose. Shared with flash_batch_qsa.hpp.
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
    {
        const packed_bfloat4 q0 = *reinterpret_cast<const device packed_bfloat4*>(query);
        const packed_bfloat4 q1 = *reinterpret_cast<const device packed_bfloat4*>(query + 4);
        q[0] = 0.0625f * float(q0[0]);
        q[1] = 0.0625f * float(q0[1]);
        q[2] = 0.0625f * float(q0[2]);
        q[3] = 0.0625f * float(q0[3]);
        q[4] = 0.0625f * float(q1[0]);
        q[5] = 0.0625f * float(q1[1]);
        q[6] = 0.0625f * float(q1[2]);
        q[7] = 0.0625f * float(q1[3]);
    }
    const bool kv_aligned16 =
        ((uintptr_t(key) | uintptr_t(value) | (size_t(key_token_stride) * sizeof(T)) |
          (size_t(value_token_stride) * sizeof(T))) & 15ul) == 0ul;
    if (kv_aligned16) {
        for (int slot = int(part); slot < count; slot += parts) {
            const size_t row = size_t(token_row[size_t(slot) * token_stride]);
            const uint4 kw = *reinterpret_cast<const device uint4*>(key + row * key_token_stride);
            const bfloat2 k01 = as_type<bfloat2>(kw.x);
            const bfloat2 k23 = as_type<bfloat2>(kw.y);
            const bfloat2 k45 = as_type<bfloat2>(kw.z);
            const bfloat2 k67 = as_type<bfloat2>(kw.w);
            float score = 0.f;
            {
                #pragma clang fp reassociate(off)
                score += q[0] * float(k01.x);
                score += q[1] * float(k01.y);
                score += q[2] * float(k23.x);
                score += q[3] * float(k23.y);
                score += q[4] * float(k45.x);
                score += q[5] * float(k45.y);
                score += q[6] * float(k67.x);
                score += q[7] * float(k67.y);
            }
            score = simd_sum(score);
            const float next_peak = max(peak, score);
            const float keep = fast::exp(peak - next_peak);
            const float add = fast::exp(score - next_peak);
            total = total * keep + add;
            peak = next_peak;
            const uint4 vw = *reinterpret_cast<const device uint4*>(value + row * value_token_stride);
            const bfloat2 v01 = as_type<bfloat2>(vw.x);
            const bfloat2 v23 = as_type<bfloat2>(vw.y);
            const bfloat2 v45 = as_type<bfloat2>(vw.z);
            const bfloat2 v67 = as_type<bfloat2>(vw.w);
            acc[0] = acc[0] * keep + add * float(v01.x);
            acc[1] = acc[1] * keep + add * float(v01.y);
            acc[2] = acc[2] * keep + add * float(v23.x);
            acc[3] = acc[3] * keep + add * float(v23.y);
            acc[4] = acc[4] * keep + add * float(v45.x);
            acc[5] = acc[5] * keep + add * float(v45.y);
            acc[6] = acc[6] * keep + add * float(v67.x);
            acc[7] = acc[7] * keep + add * float(v67.y);
        }
    } else {
        for (int slot = int(part); slot < count; slot += parts) {
            const size_t row = size_t(token_row[size_t(slot) * token_stride]);
            const auto k = key + row * key_token_stride;
            const packed_bfloat4 k0 = *reinterpret_cast<const device packed_bfloat4*>(k);
            const packed_bfloat4 k1 = *reinterpret_cast<const device packed_bfloat4*>(k + 4);
            float score = 0.f;
            {
                #pragma clang fp reassociate(off)
                score += q[0] * float(k0[0]);
                score += q[1] * float(k0[1]);
                score += q[2] * float(k0[2]);
                score += q[3] * float(k0[3]);
                score += q[4] * float(k1[0]);
                score += q[5] * float(k1[1]);
                score += q[6] * float(k1[2]);
                score += q[7] * float(k1[3]);
            }
            score = simd_sum(score);
            const float next_peak = max(peak, score);
            const float keep = fast::exp(peak - next_peak);
            const float add = fast::exp(score - next_peak);
            total = total * keep + add;
            peak = next_peak;
            const auto v = value + row * value_token_stride;
            const packed_bfloat4 v0 = *reinterpret_cast<const device packed_bfloat4*>(v);
            const packed_bfloat4 v1 = *reinterpret_cast<const device packed_bfloat4*>(v + 4);
            acc[0] = acc[0] * keep + add * float(v0[0]);
            acc[1] = acc[1] * keep + add * float(v0[1]);
            acc[2] = acc[2] * keep + add * float(v0[2]);
            acc[3] = acc[3] * keep + add * float(v0[3]);
            acc[4] = acc[4] * keep + add * float(v1[0]);
            acc[5] = acc[5] * keep + add * float(v1[1]);
            acc[6] = acc[6] * keep + add * float(v1[2]);
            acc[7] = acc[7] * keep + add * float(v1[3]);
        }
    }

    threadgroup float peaks[parts], totals[parts], transpose[4][parts][parts + 1];
    if (lane == 0) {
        peaks[part] = peak;
        totals[part] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float factor = fast::exp(peaks[lane] - simd_max(peaks[lane]));
    const float denom = simd_sum(totals[lane] * factor);
    for (int base = 0; base < elements; base += 4) {
        for (int b = 0; b < 4; ++b) {
            transpose[b][lane][part] = acc[base + b];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int b = 0; b < 4; ++b) {
            const float merged = simd_sum(transpose[b][part][lane] * factor);
            acc[base + b] = denom == 0.f ? merged : merged / denom;
        }
        if (base + 4 < elements) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (lane == 0) {
        const auto dst = output_row + size_t(head) * 256 + part * elements;
        *reinterpret_cast<device packed_bfloat4*>(dst) =
            packed_bfloat4(T(acc[0]), T(acc[1]), T(acc[2]), T(acc[3]));
        *reinterpret_cast<device packed_bfloat4*>(dst + 4) =
            packed_bfloat4(T(acc[4]), T(acc[5]), T(acc[6]), T(acc[7]));
    }
)metal";

// Grouped single-pass kernel: one threadgroup shares K/V loads across GROUP query heads
// belonging to the same kv_head, preserving exact per-head slot traversal and reduction order.
inline constexpr auto single_pass_grouped_source = R"metal(
    constexpr int parts = 32;
    constexpr int elements = 8;
    constexpr uint groups_per_kv = (uint(GQA) + uint(GROUP) - 1u) / uint(GROUP);
    const uint tg_id = threadgroup_position_in_grid.x;
    const uint kv_head = tg_id / groups_per_kv;
    const uint local_head0 = (tg_id % groups_per_kv) * uint(GROUP);
    const uint head0 = kv_head * uint(GQA) + local_head0;
    const uint active = min(uint(GROUP), uint(GQA) - local_head0);
    const uint part = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const auto key = keys + size_t(kv_head) * keys_strides[0] + lane * elements;
    const auto value = values + size_t(kv_head) * values_strides[0] + lane * elements;
    const auto key_token_stride = keys_strides[1];
    const auto value_token_stride = values_strides[1];
    const auto token_row = indices;
    const auto token_stride = indices_strides[1];
    const int count = indices_shape[1];

    float q[GROUP][elements];
    float acc[GROUP][elements];
    float peak[GROUP];
    float total[GROUP];
    for (int g = 0; g < GROUP; ++g) {
        peak[g] = Limits<float>::finite_min;
        total[g] = 0.f;
        for (int i = 0; i < elements; ++i) {
            acc[g][i] = 0.f;
        }
        if (uint(g) < active) {
            const auto query = queries + size_t(head0 + uint(g)) * queries_strides[1] + lane * elements;
            const packed_bfloat4 q0 = *reinterpret_cast<const device packed_bfloat4*>(query);
            const packed_bfloat4 q1 = *reinterpret_cast<const device packed_bfloat4*>(query + 4);
            q[g][0] = 0.0625f * float(q0[0]);
            q[g][1] = 0.0625f * float(q0[1]);
            q[g][2] = 0.0625f * float(q0[2]);
            q[g][3] = 0.0625f * float(q0[3]);
            q[g][4] = 0.0625f * float(q1[0]);
            q[g][5] = 0.0625f * float(q1[1]);
            q[g][6] = 0.0625f * float(q1[2]);
            q[g][7] = 0.0625f * float(q1[3]);
        } else {
            for (int i = 0; i < elements; ++i) {
                q[g][i] = 0.f;
            }
        }
    }

    const bool kv_aligned16 =
        ((uintptr_t(key) | uintptr_t(value) | (size_t(key_token_stride) * sizeof(T)) |
          (size_t(value_token_stride) * sizeof(T))) & 15ul) == 0ul;
    if (kv_aligned16) {
        for (int slot = int(part); slot < count; slot += parts) {
            const size_t row = size_t(token_row[size_t(slot) * token_stride]);
            const uint4 kw = *reinterpret_cast<const device uint4*>(key + row * key_token_stride);
            const bfloat2 k01 = as_type<bfloat2>(kw.x);
            const bfloat2 k23 = as_type<bfloat2>(kw.y);
            const bfloat2 k45 = as_type<bfloat2>(kw.z);
            const bfloat2 k67 = as_type<bfloat2>(kw.w);
            const float kf0 = float(k01.x);
            const float kf1 = float(k01.y);
            const float kf2 = float(k23.x);
            const float kf3 = float(k23.y);
            const float kf4 = float(k45.x);
            const float kf5 = float(k45.y);
            const float kf6 = float(k67.x);
            const float kf7 = float(k67.y);
            float keep_g[GROUP];
            float add_g[GROUP];
            for (int g = 0; g < GROUP; ++g) {
                if (uint(g) < active) {
                    float score = 0.f;
                    {
                        #pragma clang fp reassociate(off)
                        score += q[g][0] * kf0;
                        score += q[g][1] * kf1;
                        score += q[g][2] * kf2;
                        score += q[g][3] * kf3;
                        score += q[g][4] * kf4;
                        score += q[g][5] * kf5;
                        score += q[g][6] * kf6;
                        score += q[g][7] * kf7;
                    }
                    score = simd_sum(score);
                    const float next_peak = max(peak[g], score);
                    const float keep = fast::exp(peak[g] - next_peak);
                    const float add = fast::exp(score - next_peak);
                    total[g] = total[g] * keep + add;
                    peak[g] = next_peak;
                    keep_g[g] = keep;
                    add_g[g] = add;
                }
            }
            const uint4 vw = *reinterpret_cast<const device uint4*>(value + row * value_token_stride);
            const bfloat2 v01 = as_type<bfloat2>(vw.x);
            const bfloat2 v23 = as_type<bfloat2>(vw.y);
            const bfloat2 v45 = as_type<bfloat2>(vw.z);
            const bfloat2 v67 = as_type<bfloat2>(vw.w);
            const float vf0 = float(v01.x);
            const float vf1 = float(v01.y);
            const float vf2 = float(v23.x);
            const float vf3 = float(v23.y);
            const float vf4 = float(v45.x);
            const float vf5 = float(v45.y);
            const float vf6 = float(v67.x);
            const float vf7 = float(v67.y);
            for (int g = 0; g < GROUP; ++g) {
                if (uint(g) < active) {
                    const float keep = keep_g[g];
                    const float add = add_g[g];
                    acc[g][0] = acc[g][0] * keep + add * vf0;
                    acc[g][1] = acc[g][1] * keep + add * vf1;
                    acc[g][2] = acc[g][2] * keep + add * vf2;
                    acc[g][3] = acc[g][3] * keep + add * vf3;
                    acc[g][4] = acc[g][4] * keep + add * vf4;
                    acc[g][5] = acc[g][5] * keep + add * vf5;
                    acc[g][6] = acc[g][6] * keep + add * vf6;
                    acc[g][7] = acc[g][7] * keep + add * vf7;
                }
            }
        }
    } else {
        for (int slot = int(part); slot < count; slot += parts) {
            const size_t row = size_t(token_row[size_t(slot) * token_stride]);
            const auto k = key + row * key_token_stride;
            const packed_bfloat4 k0 = *reinterpret_cast<const device packed_bfloat4*>(k);
            const packed_bfloat4 k1 = *reinterpret_cast<const device packed_bfloat4*>(k + 4);
            const float kf0 = float(k0[0]);
            const float kf1 = float(k0[1]);
            const float kf2 = float(k0[2]);
            const float kf3 = float(k0[3]);
            const float kf4 = float(k1[0]);
            const float kf5 = float(k1[1]);
            const float kf6 = float(k1[2]);
            const float kf7 = float(k1[3]);
            float keep_g[GROUP];
            float add_g[GROUP];
            for (int g = 0; g < GROUP; ++g) {
                if (uint(g) < active) {
                    float score = 0.f;
                    {
                        #pragma clang fp reassociate(off)
                        score += q[g][0] * kf0;
                        score += q[g][1] * kf1;
                        score += q[g][2] * kf2;
                        score += q[g][3] * kf3;
                        score += q[g][4] * kf4;
                        score += q[g][5] * kf5;
                        score += q[g][6] * kf6;
                        score += q[g][7] * kf7;
                    }
                    score = simd_sum(score);
                    const float next_peak = max(peak[g], score);
                    const float keep = fast::exp(peak[g] - next_peak);
                    const float add = fast::exp(score - next_peak);
                    total[g] = total[g] * keep + add;
                    peak[g] = next_peak;
                    keep_g[g] = keep;
                    add_g[g] = add;
                }
            }
            const auto v = value + row * value_token_stride;
            const packed_bfloat4 v0 = *reinterpret_cast<const device packed_bfloat4*>(v);
            const packed_bfloat4 v1 = *reinterpret_cast<const device packed_bfloat4*>(v + 4);
            const float vf0 = float(v0[0]);
            const float vf1 = float(v0[1]);
            const float vf2 = float(v0[2]);
            const float vf3 = float(v0[3]);
            const float vf4 = float(v1[0]);
            const float vf5 = float(v1[1]);
            const float vf6 = float(v1[2]);
            const float vf7 = float(v1[3]);
            for (int g = 0; g < GROUP; ++g) {
                if (uint(g) < active) {
                    const float keep = keep_g[g];
                    const float add = add_g[g];
                    acc[g][0] = acc[g][0] * keep + add * vf0;
                    acc[g][1] = acc[g][1] * keep + add * vf1;
                    acc[g][2] = acc[g][2] * keep + add * vf2;
                    acc[g][3] = acc[g][3] * keep + add * vf3;
                    acc[g][4] = acc[g][4] * keep + add * vf4;
                    acc[g][5] = acc[g][5] * keep + add * vf5;
                    acc[g][6] = acc[g][6] * keep + add * vf6;
                    acc[g][7] = acc[g][7] * keep + add * vf7;
                }
            }
        }
    }

    threadgroup float peaks[GROUP][parts], totals[GROUP][parts], transpose[4][parts][parts + 1];
    if (lane == 0) {
        for (int g = 0; g < GROUP; ++g) {
            if (uint(g) < active) {
                peaks[g][part] = peak[g];
                totals[g][part] = total[g];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int g = 0; g < GROUP; ++g) {
        if (uint(g) < active) {
            const float factor = fast::exp(peaks[g][lane] - simd_max(peaks[g][lane]));
            const float denom = simd_sum(totals[g][lane] * factor);
            for (int base = 0; base < elements; base += 4) {
                for (int b = 0; b < 4; ++b) {
                    transpose[b][lane][part] = acc[g][base + b];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int b = 0; b < 4; ++b) {
                    const float merged = simd_sum(transpose[b][part][lane] * factor);
                    acc[g][base + b] = denom == 0.f ? merged : merged / denom;
                }
                if (base + 4 < elements || uint(g + 1) < active) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if (lane == 0) {
                const auto dst = out + size_t(head0 + uint(g)) * 256 + part * elements;
                *reinterpret_cast<device packed_bfloat4*>(dst) =
                    packed_bfloat4(T(acc[g][0]), T(acc[g][1]), T(acc[g][2]), T(acc[g][3]));
                *reinterpret_cast<device packed_bfloat4*>(dst + 4) =
                    packed_bfloat4(T(acc[g][4]), T(acc[g][5]), T(acc[g][6]), T(acc[g][7]));
            }
        }
    }
)metal";

inline array launch_single_pass(const array& q, const array& k, const array& v, const array& indices) {
    const int heads = q.shape(1);
    const int kv = k.shape(0);
    const int gqa = heads / kv;
    if (!fast_enabled()) {
        static const auto legacy = vf::metal_kernel(
            "vf_qsa_indexed_single_pass_legacy", {"queries", "keys", "values", "indices"}, {"out"},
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
            )metal") + single_pass_legacy_source, "", false);
        return legacy({q, k, v, indices}, {{1, heads, head_dim}}, {q.dtype()},
                      {single_pass_threads * heads, 1, 1}, {single_pass_threads, 1, 1},
                      {{"T", q.dtype()}, {"GQA", gqa}}, std::nullopt, false, {})[0];
    }
    static const auto grouped = vf::metal_kernel(
        "vf_qsa_indexed_single_pass_grouped", {"queries", "keys", "values", "indices"}, {"out"},
        single_pass_grouped_source, "", false);
    const int groups_per_kv = (gqa + single_pass_group - 1) / single_pass_group;
    const int total_tgs = kv * groups_per_kv;
    return grouped({q, k, v, indices}, {{1, heads, head_dim}}, {q.dtype()},
                   {single_pass_threads * total_tgs, 1, 1}, {single_pass_threads, 1, 1},
                   {{"T", q.dtype()}, {"GQA", gqa}, {"GROUP", single_pass_group}},
                   std::nullopt, false, {})[0];
}

// Read VESPERFORGE_QSA_INDEXED_DECODE_2PASS_FAST=0 to fall back to the vendored two-pass kernels.
inline bool two_pass_fast_enabled() {
    const auto* flag = std::getenv("VESPERFORGE_QSA_INDEXED_DECODE_2PASS_FAST");
    return !flag || std::string_view(flag) != "0";
}

inline constexpr auto two_pass_shared_partials_header = R"metal(
template <typename T>
inline uint4 vf_qsa_load_bf16x8(const device T* p, bool aligned16) {
    if (aligned16) {
        return *reinterpret_cast<const device uint4*>(p);
    }
    const packed_bfloat4 w0 = *reinterpret_cast<const device packed_bfloat4*>(p);
    const packed_bfloat4 w1 = *reinterpret_cast<const device packed_bfloat4*>(p + 4);
    return uint4(as_type<uint>(bfloat2(w0[0], w0[1])),
                 as_type<uint>(bfloat2(w0[2], w0[3])),
                 as_type<uint>(bfloat2(w1[0], w1[1])),
                 as_type<uint>(bfloat2(w1[2], w1[3])));
}
)metal";

// Cooperative two-pass Pass 1: load each K/V tile once per threadgroup into double-buffered
// threadgroup SRAM and share across all GQA query heads with exact per-slot reduction order.
inline constexpr auto two_pass_shared_partials_source = R"metal(
    constexpr uint TILE = 4u;
    constexpr int components = 8;
    const uint kv_head = threadgroup_position_in_grid.x;
    const uint sg = thread_position_in_threadgroup.y;
    const uint block = threadgroup_position_in_grid.z;
    const uint head = kv_head * uint(GQA) + sg;
    const uint lane = thread_index_in_simdgroup;
    const uint col = lane * uint(components);
    const int count = int(indices_shape[1]);

    threadgroup uint4 k_sh[2][TILE][32];
    threadgroup uint4 v_sh[2][TILE][32];
    static_assert(sizeof(k_sh) + sizeof(v_sh) <= 32u * 1024u, "tg sram <= 32 KiB");

    thread float q[components];
    thread float out[components] = {0.f};
    {
        const device T* qp = queries + size_t(head) * size_t(queries_strides[1]) + size_t(col);
        const packed_bfloat4 q0 = *reinterpret_cast<const device packed_bfloat4*>(qp);
        const packed_bfloat4 q1 = *reinterpret_cast<const device packed_bfloat4*>(qp + 4);
        q[0] = 0.0625f * float(q0[0]);
        q[1] = 0.0625f * float(q0[1]);
        q[2] = 0.0625f * float(q0[2]);
        q[3] = 0.0625f * float(q0[3]);
        q[4] = 0.0625f * float(q1[0]);
        q[5] = 0.0625f * float(q1[1]);
        q[6] = 0.0625f * float(q1[2]);
        q[7] = 0.0625f * float(q1[3]);
    }

    const device T* k_base = keys + size_t(kv_head) * size_t(keys_strides[0]) + size_t(col);
    const device T* v_base = values + size_t(kv_head) * size_t(values_strides[0]) + size_t(col);
    const size_t ks1 = size_t(keys_strides[1]);
    const size_t vs1 = size_t(values_strides[1]);
    const size_t idx_s1 = size_t(indices_strides[1]);
    const bool kv_aligned16 =
        ((uintptr_t(k_base) | uintptr_t(v_base) | (ks1 * sizeof(T)) | (vs1 * sizeof(T))) & 15ul) == 0ul;

    float max_score = Limits<float>::finite_min;
    float sum_exp_score = 0.f;

    if (int(block) < count) {
        if (sg < TILE) {
            const int slot_t = int(block) + int(sg) * BLOCKS;
            if (slot_t < count) {
                const size_t key = size_t(indices[size_t(slot_t) * idx_s1]);
                k_sh[0][sg][lane] = vf_qsa_load_bf16x8(k_base + key * ks1, kv_aligned16);
            }
        } else if (sg < 2u * TILE) {
            const uint t = sg - TILE;
            const int slot_t = int(block) + int(t) * BLOCKS;
            if (slot_t < count) {
                const size_t key = size_t(indices[size_t(slot_t) * idx_s1]);
                v_sh[0][t][lane] = vf_qsa_load_bf16x8(v_base + key * vs1, kv_aligned16);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint buf = 0u;
        for (int slot = int(block); slot < count; slot += int(TILE) * BLOCKS) {
            const int next_slot = slot + int(TILE) * BLOCKS;
            const uint next_buf = buf ^ 1u;
            if (next_slot < count) {
                if (sg < TILE) {
                    const int slot_t = next_slot + int(sg) * BLOCKS;
                    if (slot_t < count) {
                        const size_t key = size_t(indices[size_t(slot_t) * idx_s1]);
                        k_sh[next_buf][sg][lane] = vf_qsa_load_bf16x8(k_base + key * ks1, kv_aligned16);
                    }
                } else if (sg < 2u * TILE) {
                    const uint t = sg - TILE;
                    const int slot_t = next_slot + int(t) * BLOCKS;
                    if (slot_t < count) {
                        const size_t key = size_t(indices[size_t(slot_t) * idx_s1]);
                        v_sh[next_buf][t][lane] = vf_qsa_load_bf16x8(v_base + key * vs1, kv_aligned16);
                    }
                }
            }

            const int rem = count - slot;
            const int tile_n = min(int(TILE), (rem + BLOCKS - 1) / BLOCKS);
            for (int t = 0; t < tile_n; ++t) {
                const uint4 kw = k_sh[buf][t][lane];
                const bfloat2 k01 = as_type<bfloat2>(kw.x);
                const bfloat2 k23 = as_type<bfloat2>(kw.y);
                const bfloat2 k45 = as_type<bfloat2>(kw.z);
                const bfloat2 k67 = as_type<bfloat2>(kw.w);
                float score = 0.f;
                {
                    #pragma clang fp reassociate(off)
                    score += q[0] * float(k01.x);
                    score += q[1] * float(k01.y);
                    score += q[2] * float(k23.x);
                    score += q[3] * float(k23.y);
                    score += q[4] * float(k45.x);
                    score += q[5] * float(k45.y);
                    score += q[6] * float(k67.x);
                    score += q[7] * float(k67.y);
                }
                score = simd_sum(score);
                const float next = max(max_score, score);
                const float keep = fast::exp(max_score - next);
                const float add = fast::exp(score - next);
                max_score = next;
                sum_exp_score = sum_exp_score * keep + add;
                const uint4 vw = v_sh[buf][t][lane];
                const bfloat2 v01 = as_type<bfloat2>(vw.x);
                const bfloat2 v23 = as_type<bfloat2>(vw.y);
                const bfloat2 v45 = as_type<bfloat2>(vw.z);
                const bfloat2 v67 = as_type<bfloat2>(vw.w);
                out[0] = out[0] * keep + add * float(v01.x);
                out[1] = out[1] * keep + add * float(v01.y);
                out[2] = out[2] * keep + add * float(v23.x);
                out[3] = out[3] * keep + add * float(v23.y);
                out[4] = out[4] * keep + add * float(v45.x);
                out[5] = out[5] * keep + add * float(v45.y);
                out[6] = out[6] * keep + add * float(v67.x);
                out[7] = out[7] * keep + add * float(v67.y);
            }

            if (next_slot < count) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                buf = next_buf;
            }
        }
    }

    const size_t partial = size_t(head) * size_t(BLOCKS) + size_t(block);
    if (lane == 0) {
        sums[partial] = sum_exp_score;
        maxs[partial] = max_score;
    }
    device T* dst = partials + partial * 256ul + size_t(col);
    *reinterpret_cast<device packed_bfloat4*>(dst) =
        packed_bfloat4(T(out[0]), T(out[1]), T(out[2]), T(out[3]));
    *reinterpret_cast<device packed_bfloat4*>(dst + 4) =
        packed_bfloat4(T(out[4]), T(out[5]), T(out[6]), T(out[7]));
)metal";

// Vectorized two-pass Pass 2: 16B partial loads with bank-conflict-free 4-channel transpose.
inline constexpr auto two_pass_fast_reduce_source = R"metal(
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int elem_per_thread = D / BD;
    static_assert(elem_per_thread == 8, "expected head_dim == 256");
    typedef float U;

    thread U o[elem_per_thread] = {0.f};
    threadgroup U outputs[4][BD][BN + 1];
    static_assert(sizeof(outputs) <= 32u * 1024u, "tg sram <= 32 KiB");

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int q_offset = int(threadgroup_position_in_grid.x);
    const device T* pp = partials + size_t(q_offset) * size_t(BLOCKS) * size_t(D) +
                         size_t(simd_gid) * size_t(D) + size_t(simd_lid) * size_t(elem_per_thread);
    const device float* sp = sums + size_t(q_offset) * size_t(BLOCKS);
    const device float* mp = maxs + size_t(q_offset) * size_t(BLOCKS);

    U sum_exp_score = 0.0f;
    U max_score = Limits<U>::finite_min;

    for (int b = 0; b < BLOCKS / BN; ++b) {
        max_score = max(max_score, mp[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);

    for (int b = 0; b < BLOCKS / BN; ++b) {
        U factor = fast::exp(mp[simd_lid + BN * b] - max_score);
        sum_exp_score += factor * sp[simd_lid + BN * b];
    }
    sum_exp_score = simd_sum(sum_exp_score);

    const bool pp_aligned16 =
        ((uintptr_t(pp) | (size_t(BN) * size_t(D) * sizeof(T))) & 15ul) == 0ul;
    if (pp_aligned16) {
        for (int b = 0; b < BLOCKS / BN; ++b) {
            const U factor = fast::exp(mp[simd_gid] - max_score);
            const uint4 pw = *reinterpret_cast<const device uint4*>(pp);
            const bfloat2 p01 = as_type<bfloat2>(pw.x);
            const bfloat2 p23 = as_type<bfloat2>(pw.y);
            const bfloat2 p45 = as_type<bfloat2>(pw.z);
            const bfloat2 p67 = as_type<bfloat2>(pw.w);
            o[0] += factor * static_cast<U>(p01.x);
            o[1] += factor * static_cast<U>(p01.y);
            o[2] += factor * static_cast<U>(p23.x);
            o[3] += factor * static_cast<U>(p23.y);
            o[4] += factor * static_cast<U>(p45.x);
            o[5] += factor * static_cast<U>(p45.y);
            o[6] += factor * static_cast<U>(p67.x);
            o[7] += factor * static_cast<U>(p67.y);
            mp += BN;
            sp += BN;
            pp += BN * D;
        }
    } else {
        for (int b = 0; b < BLOCKS / BN; ++b) {
            const U factor = fast::exp(mp[simd_gid] - max_score);
            const packed_bfloat4 p0 = *reinterpret_cast<const device packed_bfloat4*>(pp);
            const packed_bfloat4 p1 = *reinterpret_cast<const device packed_bfloat4*>(pp + 4);
            o[0] += factor * static_cast<U>(p0[0]);
            o[1] += factor * static_cast<U>(p0[1]);
            o[2] += factor * static_cast<U>(p0[2]);
            o[3] += factor * static_cast<U>(p0[3]);
            o[4] += factor * static_cast<U>(p1[0]);
            o[5] += factor * static_cast<U>(p1[1]);
            o[6] += factor * static_cast<U>(p1[2]);
            o[7] += factor * static_cast<U>(p1[3]);
            mp += BN;
            sp += BN;
            pp += BN * D;
        }
    }

    for (int base = 0; base < elem_per_thread; base += 4) {
        for (int c = 0; c < 4; ++c) {
            outputs[c][simd_lid][simd_gid] = o[base + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = 0; c < 4; ++c) {
            const U merged = simd_sum(outputs[c][simd_gid][simd_lid]);
            o[base + c] = sum_exp_score == 0.f ? merged : (merged / sum_exp_score);
        }
        if (base + 4 < elem_per_thread) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (simd_lid == 0) {
        device T* dst = out + size_t(q_offset) * size_t(D) +
                        size_t(simd_gid) * size_t(elem_per_thread);
        *reinterpret_cast<device packed_bfloat4*>(dst) =
            packed_bfloat4(static_cast<T>(o[0]), static_cast<T>(o[1]),
                           static_cast<T>(o[2]), static_cast<T>(o[3]));
        *reinterpret_cast<device packed_bfloat4*>(dst + 4) =
            packed_bfloat4(static_cast<T>(o[4]), static_cast<T>(o[5]),
                           static_cast<T>(o[6]), static_cast<T>(o[7]));
    }
)metal";

inline array launch_two_pass(const array& q, const array& k, const array& v, const array& indices) {
    // Cache head strides can include unused capacity.
    const int heads = q.shape(1);
    const int kv = k.shape(0);
    const int gqa = heads / kv;
    const mx::Shape sums_shape{heads, blocks};
    if (two_pass_fast_enabled() && gqa >= 8) {
        static const auto first_fast = vf::metal_kernel(
            "vf_flash_qsa_indexed_decode_1_shared", {"queries", "keys", "values", "indices"},
            {"partials", "sums", "maxs"}, two_pass_shared_partials_source,
            two_pass_shared_partials_header, false);
        static const auto second_fast = vf::metal_kernel(
            "vf_flash_qsa_indexed_decode_2_fast", {"partials", "sums", "maxs"}, {"out"},
            two_pass_fast_reduce_source, "", true);
        const auto partial = first_fast(
            {q, k, v, indices}, {{heads, blocks, head_dim}, sums_shape, sums_shape},
            {q.dtype(), mx::float32, mx::float32}, {32 * kv, gqa, blocks}, {32, gqa, 1},
            {{"BLOCKS", blocks}, {"T", q.dtype()}, {"GQA", gqa}}, std::nullopt, false, {});
        return second_fast(partial, {{1, heads, head_dim}}, {q.dtype()}, {1024 * heads, 1, 1},
                           {1024, 1, 1}, {{"BLOCKS", blocks}, {"D", head_dim}, {"T", q.dtype()}},
                           std::nullopt, false, {})[0];
    }
    static const auto first = vf::metal_kernel(
        "vf_flash_qsa_indexed_decode_1", {"queries", "keys", "values", "indices"},
        {"partials", "sums", "maxs"}, partials_source(), "", false);
    static const auto second = vf::metal_kernel(
        "vf_flash_qsa_indexed_decode_2", {"partials", "sums", "maxs"}, {"out"},
        omlx_qsa::indexed_decode_reduce, "", true);
    const auto partial = first(
        {q, k, v, indices}, {{heads, blocks, head_dim}, sums_shape, sums_shape},
        {q.dtype(), mx::float32, mx::float32}, {32 * kv, gqa, blocks}, {32, gqa, 1},
        {{"BLOCKS", blocks}, {"T", q.dtype()}, {"GQA", gqa}}, std::nullopt, false, {});
    return second(partial, {{1, heads, head_dim}}, {q.dtype()}, {1024 * heads, 1, 1},
                  {1024, 1, 1}, {{"BLOCKS", blocks}, {"D", head_dim}, {"T", q.dtype()}},
                  std::nullopt, false, {})[0];
}

// Indexed attention for supported q/k/v/indices, without the route checks.
inline array launch(const array& q, const array& k, const array& v, const array& indices) {
    // Callers supply ascending in-bounds ids from the native singleton selector.
    if (stock_single_pass()) {
        return launch_single_pass(q, k, v, indices);
    }
    return launch_two_pass(q, k, v, indices);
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
