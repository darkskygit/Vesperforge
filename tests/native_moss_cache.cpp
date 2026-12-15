// Exercise the Newton coefficients and skip window without running a model.
// c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative tests/native_moss_cache.cpp -o target/native_moss_cache

#include "moss_cache.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <initializer_list>

using namespace vf::moss;

int main() {
    // f(s) = a*s*s + b*s + c. For equally spaced full steps N apart,
    // delta1 = N*(2*a*s + b) - a*N*N and delta2 = 2*a*N*N.
    // Adding k/N*delta1 + k*(k+N)/(2*N*N)*delta2 gives
    // k*(2*a*s + b) + a*k*k = f(s+k) - f(s).
    for (const float a : {-2.0f, 0.0f, 3.0f}) {
        const auto f = [=](float s) { return a*s*s - 7*s + 11; };
        for (const std::array<size_t, 4>& t : {
                std::array<size_t, 4>{12, 10, 8, 13}, // Every other step
                {9, 8, 7, 10},                       // End of warmup
                {12, 11, 9, 13},                     // Rejected forecast
                {13, 11, 10, 14}}) {
            assert(std::abs(extrapolate(f(t[0]), f(t[1]), f(t[2]),
                                        t[0], t[1], t[2], t[3]) - f(t[3])) < 1e-5f);
        }
    }

    for (size_t steps = 1; steps <= 50; ++steps) {
        size_t latest = 0, samples = 0, skips = 0;
        bool skipped = false;
        for (size_t i = 0; i < steps; ++i) {
            const bool predict = may_predict(i, steps, samples, latest);
            if (predict) {
                assert(!skipped && i >= 10 && i < steps - 8);
                ++skips;
            } else {
                latest = i;
                if (samples < 3) {
                    ++samples;
                }
            }
            skipped = predict;
        }
        assert(skips == (steps > 18 ? (steps - 17) / 2 : 0));
    }
    assert(!may_predict(10, 50, 2, 9));
    assert(may_predict(10, 50, 3, 9));
    assert(!may_predict(11, 50, 3, 9));
    assert(may_predict(11, 50, 3, 10)); // A rejected prediction records a full step.
}
