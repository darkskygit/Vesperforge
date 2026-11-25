#pragma once

#include <cstddef>

namespace vf::moss {

inline constexpr std::size_t cache_warmup_steps = 10;
inline constexpr std::size_t cache_cooldown_steps = 8;
inline constexpr std::size_t cache_samples = 3;

constexpr bool cache_window(std::size_t step, std::size_t steps) {
    return step >= cache_warmup_steps && steps > cache_cooldown_steps
        && step < steps - cache_cooldown_steps;
}

constexpr bool may_predict(std::size_t step, std::size_t steps, std::size_t samples, std::size_t latest) {
    return cache_window(step, steps) && samples == cache_samples && step - 1 == latest;
}

struct NewtonWeights {
    float first;
    float second;
};

// Sample coordinates are denoise step indices, which are uniform even when
// the shifted Euler sigmas are not. Full evaluations may have unequal gaps.
constexpr NewtonWeights newton_weights(std::size_t newest, std::size_t previous,
                                       std::size_t oldest, std::size_t target) {
    const auto n = static_cast<float>(newest - previous);
    const auto m = static_cast<float>(previous - oldest);
    const auto k = static_cast<float>(target - newest);
    return {k / n, k * (k + n) / (n + m)};
}

template<class T>
T extrapolate(const T& newest, const T& previous, const T& oldest,
              std::size_t t0, std::size_t t1, std::size_t t2, std::size_t target) {
    const auto [first, second] = newton_weights(t0, t1, t2, target);
    const auto n = static_cast<float>(t0 - t1);
    const auto m = static_cast<float>(t1 - t2);
    const auto delta = newest - previous;
    return newest + first * delta + second * (delta / n - (previous - oldest) / m);
}

} // namespace vf::moss
