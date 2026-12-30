#pragma once

#include "deepseek41_quant.hpp"
#include "dsv41_affine_gemv.hpp"
#include "dsv41_bf16_gemv.hpp"
#include "dsv41_mxfp8_gemv.hpp"
#include "precision.hpp"
#include "text_weights.hpp"

namespace vf::dsv41 {

inline thread_local uint64_t verify_nax_dense_calls = 0;

// MLX chooses its reduction from the matrix shape. Keep the original row
// count for stock projections and discard only the padding outputs.
template <class Project>
Array project_replay_rows(const Array& x, int axis, int original_rows, Project&& project,
                          int output_axis = -1) {
    if (original_rows == 0) return project(x);
    const int skipped = original_rows - x.shape(axis);
    if (skipped <= 0) return project(x);
    auto output = project(mx::pad(x, {axis}, {skipped}, {0}));
    mx::Shape start(output.ndim(), 0);
    start[output_axis < 0 ? axis : output_axis] = skipped;
    return mx::slice(output, start, output.shape());
}

// These affine group-64 shapes beat row-exact GEMV over the full narrow range.
// Match the stock MLX affine NAX kernel's minimum of four Q4 or six Q8 rows.
inline bool narrow_verify_nax_supported(const Weights& weights, const Array& x,
                                       const std::string& key) {
    if (x.ndim() != 2 || x.dtype() != mx::bfloat16 || x.shape(0) < 4 ||
        x.shape(0) >= kVerifyNaxMinRows || !weights.affine(key) ||
        (x.shape(0) == 4 && weights.has_fast(key)) || !weights.has(key + ".biases")) {
        return false;
    }
    const auto params = weights.quant(key);
    if (params.group_size != 64 || (params.bits != 4 && params.bits != 8) ||
        (params.bits == 8 && x.shape(0) < 6)) {
        return false;
    }
    const auto& w = weights.get(key + ".weight");
    const auto& scales = weights.get(key + ".scales");
    if (w.ndim() != 2 || scales.dtype() != mx::bfloat16 ||
        weights.get(key + ".biases").dtype() != mx::bfloat16 ||
        x.offset() % (8 * x.itemsize()) || w.offset() % 16 || scales.offset() % 2) {
        return false;
    }
    const int n = w.shape(0);
    switch (x.shape(1)) {
        case 1280: return n == 32768;
        case 5120: return n == 512 || n == 1280 || n == 2304;
        case 8192: return n == 5120;
        case 2304: return n == 5120;
        default: return false;
    }
}

inline Array narrow_verify_nax_project(const Weights& weights, const Array& x,
                                       const std::string& key) {
    const auto& w = weights.get(key + ".weight");
    const auto& scales = weights.get(key + ".scales");
    const auto& biases = weights.get(key + ".biases");
    const auto params = weights.quant(key);
    ++verify_nax_dense_calls;
    return mx::quantized_matmul(x, w, scales, biases, true, params.group_size, params.bits);
}

// Prefer the shared affine kernel only for the measured decode projections and widths.
inline bool prefer_row_exact_affine(std::string_view key, int rows, int k, int n, Quant params) {
    if (params.group_size != 64) return false;
    if (params.bits == 8) {
        return (rows == 6 || rows == 15) && k == 5120 && n == 129280 &&
               (key == "head" || key.ends_with(".head"));
    }
    return params.bits == 4 && rows == 8 && k == 8192 && n == 5120 && key.ends_with(".attn.wo_b");
}

inline Array decode_linear(const Weights& weights, const Array& x, const std::string& key,
                           bool exact_lanes, bool verify_nax = false, int original_rows = 0,
                           bool allow_bf16_head = false) {
    if (weights.packed_head && key == weights.packed_head_key) {
        return project_replay_rows(x, 0, original_rows, [&](const Array& rows) {
            const auto& head = *weights.packed_head;
            if (!packed_head::supports_gpu(head, rows)) {
                return packed_head::project(head, rows, exact_lanes);
            }
            constexpr int packed_head_nax_min_rows = 5;
            const bool auto_nax = !exact_lanes && rows.shape(0) >= packed_head_nax_min_rows &&
                precision::current().has(precision::c_ds41_prefill);
            if ((verify_nax || auto_nax) && mx::metal::is_nax_available()) {
                auto logits = packed_head::nax(head, rows, allow_bf16_head ? mx::bfloat16 : mx::float32);
                if (verify_nax) ++verify_nax_dense_calls;
                return logits;
            }
            return packed_head::simt(head, rows);
        });
    }
    if (const auto* tr = weights.trellis_linear(key)) {
        return trellis::project_linear(*tr, x);
    }
    if (verify_nax && mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available()) {
        if (x.shape(0) >= kVerifyNaxMinRows) {
            return weights.linear(x, key, false);
        }
        if (narrow_verify_nax_supported(weights, x, key)) {
            return narrow_verify_nax_project(weights, x, key);
        }
    }
    const bool fast_companion = x.ndim() == 2 && x.shape(0) <= 4 && weights.has_fast(key);
    if (exact_lanes && !fast_companion && !weights.is_iq4_nl(key)) {
        if (!weights.has(key + ".scales")) {
            if (auto shared = bf16_gemv::project(x, weights.get(key + ".weight"))) {
                return *shared;
            }
        } else if (!weights.affine(key) && !weights.global_scale(key)) {
            if (auto shared = mxfp8_gemv::project(x, weights.get(key + ".weight"),
                                                  weights.get(key + ".scales"),
                                                  weights.quant(key), weights.mode(key))) {
                return *shared;
            }
        } else if (weights.affine(key) && weights.has(key + ".biases")) {
            const auto params = weights.quant(key);
            const auto& context = precision::current();
            const bool defer_verify_nax =
                context.phase == precision::Phase::decode &&
                context.has(precision::c_verify_nax_qmv) && nax_verify_qmv::supported_group(params.group_size);
            if (!defer_verify_nax) {
                const auto& w = weights.get(key + ".weight");
                const auto& scales = weights.get(key + ".scales");
                const auto& biases = weights.get(key + ".biases");
                if (context.phase == precision::Phase::decode && x.ndim() == 2 && w.ndim() == 2 &&
                    prefer_row_exact_affine(key, x.shape(0), x.shape(1), w.shape(0), params) &&
                    row_exact_qmv::enabled() && mx::metal::is_nax_available() &&
                    affine_gemv::supports(x, w, scales, biases, params)) {
                    return weights.linear(x, key, true);
                }
                if (auto shared = affine_gemv::project(x, w, scales, biases, params)) {
                    return *shared;
                }
            }
        }
    }
    return project_replay_rows(x, 0, original_rows,
                               [&](const Array& in) { return weights.linear(in, key, exact_lanes); });
}

}  // namespace vf::dsv41
