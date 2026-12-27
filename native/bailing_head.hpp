#pragma once

#include "bailing_quant.hpp"
#include "dsv41_packed_head.hpp"

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <variant>
#include <vector>

namespace vf::bailing {

struct PackedLmHead {
    dsv41::packed_head::PackedHead weights;
    // Keep the original BF16 prefix used by prompt snapshot identity.
    std::vector<uint8_t> snapshot_sample;

    size_t nbytes() const { return weights.nbytes() + snapshot_sample.size(); }
};

using LmHead = std::variant<LinearWeight, PackedLmHead>;

// VESPERFORGE_SKIP_DECODE_PREWARM=1 skips Bailing load-time kernel prewarm.
inline bool skip_bailing_decode_prewarm() {
    const char* value = std::getenv("VESPERFORGE_SKIP_DECODE_PREWARM");
    return value && std::strcmp(value, "1") == 0;
}

inline Array head_project(const Array& x, const LmHead& head, bool exact_lanes) {
    namespace packed_head = dsv41::packed_head;
    const auto* packed = std::get_if<PackedLmHead>(&head);
    if (!packed) return linear_project(x, std::get<LinearWeight>(head), exact_lanes, mx::float32);

    const auto& weights = packed->weights;
    if (x.ndim() != 2 || x.shape(1) != weights.k) {
        throw std::invalid_argument("invalid Bailing packed head input shape");
    }
    if (x.shape(0) == 0) return mx::zeros({0, weights.n}, mx::float32);
    if (mx::default_device() != mx::Device::gpu) {
        return linear_project(x, LinearWeight::make_dense(packed_head::unpack(weights)), exact_lanes, mx::float32);
    }
    // All Bailing head inputs come from BF16 RMSNorm.
    if (x.dtype() != mx::bfloat16) {
        throw std::invalid_argument("Bailing packed head requires BF16 activations");
    }
    if (!exact_lanes && x.shape(0) >= 16 && mx::metal::is_nax_available()) {
        return packed_head::nax(weights, x);
    }
    return packed_head::simt(weights, x, mx::float32);
}

inline Array draft_head_project(const Array& x, const LmHead& head,
                                const std::optional<LinearWeight>& draft) {
    return draft ? linear_project(x, *draft, true, mx::float32) : head_project(x, head, true);
}

}  // namespace vf::bailing
