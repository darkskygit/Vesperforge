#pragma once

#include "text_weights.hpp"

namespace vf::test {

// Share tensor handles and their settings. Each variant owns fresh validation state.
inline Weights make_weights_variant(const Weights& source) {
    Weights weights;
    weights.tensors = source.tensors;
    weights.overrides = source.overrides;
    weights.defaults = source.defaults;
    weights.modes = source.modes;
    weights.iq4_nl = source.iq4_nl;
    weights.default_mode = source.default_mode;
    weights.pair_exact_four = source.pair_exact_four;
    weights.has_fast_hot_weights = source.has_fast_hot_weights;
    return weights;
}

} // namespace vf::test
