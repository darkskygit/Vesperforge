#pragma once

#include "dsv41_affine_gemv.hpp"
#include "dsv41_bf16_gemv.hpp"
#include "dsv41_mxfp8_gemv.hpp"
#include "precision.hpp"
#include "text_weights.hpp"

namespace vf::dsv41 {

inline Array decode_linear(const Weights& weights, const Array& x, const std::string& key,
                           bool exact_lanes) {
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
                context.has(precision::nax_verify_qmv_bit(params.group_size));
            if (!defer_verify_nax) {
                if (auto shared = affine_gemv::project(x, weights.get(key + ".weight"),
                                                       weights.get(key + ".scales"),
                                                       weights.get(key + ".biases"),
                                                       params)) {
                    return *shared;
                }
            }
        }
    }
    return weights.linear(x, key, exact_lanes);
}

}  // namespace vf::dsv41
