// Build and run:
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -DVF_MOSS_SAMPLER_NO_MLX \
//     -Inative tests/native_moss_sampler.cpp -o /tmp/native_moss_sampler && /tmp/native_moss_sampler

#include "moss_sampler.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using vf::moss::FlowSampler;
using vf::moss::Sampler;

struct FloatOps {
    static float euler_update(float x, float flow, float dt) noexcept {
        return x + dt * flow;
    }

    static float data_prediction(float x, float sigma, float flow) noexcept {
        return x - sigma * flow;
    }

    static float linear_comb2(float a, float x, float b, float y) noexcept {
        return a * x + b * y;
    }

    static float linear_comb3(float a, float x, float b, float y, float c, float z) noexcept {
        return a * x + b * y + c * z;
    }

    static float linear_comb4(
        float a, float x, float b, float y, float c, float z, float d, float w) noexcept {
        return a * x + b * y + c * z + d * w;
    }
};

using ScalarSampler = FlowSampler<float, FloatOps>;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

uint32_t f32_bits(float v) noexcept {
    return std::bit_cast<uint32_t>(v);
}

std::vector<float> sgm_uniform_sigmas(size_t steps, float shift) {
    auto shifted = [shift](float t) {
        return shift * t / (1.0f + (shift - 1.0f) * t);
    };
    const float minimum = shifted(0.001f);
    std::vector<float> values;
    values.reserve(steps + 1);
    for (size_t i = 0; i < steps; ++i) {
        values.push_back(shifted(1.0f - (1.0f - minimum) * static_cast<float>(i) / static_cast<float>(steps)));
    }
    values[0] = 1.0f;
    values.push_back(0.0f);
    return values;
}

template <typename VelFn>
float run_scalar(Sampler kind, const std::vector<float>& sigmas, float x_init, VelFn&& vel_fn) {
    ScalarSampler sampler(kind);
    float x = x_init;
    const size_t steps = sigmas.size() - 1;
    for (size_t i = 0; i < steps; ++i) {
        const float s = sigmas[i];
        const float sn = sigmas[i + 1];
        const float v = vel_fn(x, s);
        sampler.begin_step(i);
        x = sampler.step(i, x, v, s, sn);
        require(std::isfinite(x), "non-finite state during scalar rollout");
        sampler.commit_step();
    }
    return x;
}

void test_stiff_ode_benchmark() {
    constexpr float z = -0.85f;
    constexpr float shift = 5.0f;

    // Benchmark 1: linear stiff flow-matching ODE dx/dsigma = -z * (x - 1), x(1) = 2.0.
    // Exact solution: x(sigma) = 1 + exp(z * (1 - sigma)), so x(0) = 1 + exp(z).
    const double exact_linear = 1.0 + std::exp(static_cast<double>(z));
    auto vel_linear = [](float x, float /*sigma*/) {
        return -z * (x - 1.0f);
    };

    // Benchmark 2: curved stiff flow-matching ODE with stiffness z = -0.85.
    auto exact_curved_fn = [](double s) {
        return (1.0 - s) * std::cos(2.0 * (1.0 - s)) + 1.5 * s + 0.3 * std::sin(3.0 * s);
    };
    auto dexact_curved_fn = [](double s) {
        return -std::cos(2.0 * (1.0 - s)) + 2.0 * (1.0 - s) * std::sin(2.0 * (1.0 - s))
            + 1.5 + 0.9 * std::cos(3.0 * s);
    };
    const double exact_curved = exact_curved_fn(0.0);
    const float init_curved = static_cast<float>(exact_curved_fn(1.0));
    auto vel_curved = [&](float x, float s) {
        const double sd = static_cast<double>(s);
        return static_cast<float>(
            dexact_curved_fn(sd) - static_cast<double>(z) * (static_cast<double>(x) - exact_curved_fn(sd)));
    };

    const auto sig25 = sgm_uniform_sigmas(25, shift);
    const auto sig30 = sgm_uniform_sigmas(30, shift);
    const auto sig50 = sgm_uniform_sigmas(50, shift);

    const double lin_eu50 = std::abs(static_cast<double>(run_scalar(Sampler::euler, sig50, 2.0f, vel_linear)) - exact_linear);
    const double lin_u25 = std::abs(static_cast<double>(run_scalar(Sampler::unipc, sig25, 2.0f, vel_linear)) - exact_linear);
    const double lin_u30 = std::abs(static_cast<double>(run_scalar(Sampler::unipc, sig30, 2.0f, vel_linear)) - exact_linear);
    const double lin_u50 = std::abs(static_cast<double>(run_scalar(Sampler::unipc, sig50, 2.0f, vel_linear)) - exact_linear);

    const double crv_eu50 = std::abs(static_cast<double>(run_scalar(Sampler::euler, sig50, init_curved, vel_curved)) - exact_curved);
    const double crv_u25 = std::abs(static_cast<double>(run_scalar(Sampler::unipc, sig25, init_curved, vel_curved)) - exact_curved);
    const double crv_u30 = std::abs(static_cast<double>(run_scalar(Sampler::unipc, sig30, init_curved, vel_curved)) - exact_curved);
    const double crv_u50 = std::abs(static_cast<double>(run_scalar(Sampler::unipc, sig50, init_curved, vel_curved)) - exact_curved);

    std::printf(
        "Stiff linear ODE (z=-0.85, shift=5.0):\n"
        "  Euler 50 NFE : %.6e\n"
        "  UniPC 25 NFE : %.6e (ratio vs Euler50 = %.2fx)\n"
        "  UniPC 30 NFE : %.6e (ratio vs Euler50 = %.2fx)\n"
        "  UniPC 50 NFE : %.6e (order 25->50 = %.2f)\n",
        lin_eu50,
        lin_u25, lin_eu50 / lin_u25,
        lin_u30, lin_eu50 / lin_u30,
        lin_u50, std::log2(lin_u25 / lin_u50));

    std::printf(
        "Stiff curved ODE (z=-0.85, shift=5.0):\n"
        "  Euler 50 NFE : %.6e\n"
        "  UniPC 25 NFE : %.6e (ratio vs Euler50 = %.2fx)\n"
        "  UniPC 30 NFE : %.6e (ratio vs Euler50 = %.2fx)\n"
        "  UniPC 50 NFE : %.6e (order 25->50 = %.2f)\n",
        crv_eu50,
        crv_u25, crv_eu50 / crv_u25,
        crv_u30, crv_eu50 / crv_u30,
        crv_u50, std::log2(crv_u25 / crv_u50));

    require(lin_u25 < lin_eu50, "25 NFE UniPC must beat 50-step Euler on linear stiff ODE");
    require(lin_u30 < lin_eu50, "30 NFE UniPC must beat 50-step Euler on linear stiff ODE");
    require(lin_u30 < lin_u25, "30 NFE UniPC must beat 25 NFE UniPC on linear stiff ODE");
    require(lin_u25 / lin_u50 > 3.0, "UniPC must show second-order convergence on linear stiff ODE");

    require(crv_u25 < crv_eu50, "25 NFE UniPC must beat 50-step Euler on curved stiff ODE");
    require(crv_u30 < crv_eu50, "30 NFE UniPC must beat 50-step Euler on curved stiff ODE");
    require(crv_u30 < crv_u25, "30 NFE UniPC must beat 25 NFE UniPC on curved stiff ODE");
    require(crv_u25 / crv_u50 > 3.0, "UniPC must show second-order convergence on curved stiff ODE");
}

void test_endpoint_finiteness() {
    auto vel = [](float x, float s) {
        return 0.85f * (x - 1.0f) + 0.1f * std::sin(3.0f * s);
    };
    const size_t step_counts[] = {1, 2, 3, 4, 10, 25, 30, 50};
    for (size_t n : step_counts) {
        const auto sig = sgm_uniform_sigmas(n, 5.0f);
        const float out = run_scalar(Sampler::unipc, sig, 2.0f, vel);
        require(std::isfinite(out), "UniPC output must be finite for all step counts");
    }

    // Extreme and near-degenerate custom schedules from 1.0 to 0.0.
    const std::vector<std::vector<float>> custom_schedules = {
        {1.0f, 0.0f},
        {1.0f, 0.5f, 0.0f},
        {1.0f, 0.99999f, 0.5f, 1e-5f, 0.0f},
        {1.0f, 0.9f, 0.8999999f, 0.1f, 0.0f},
    };
    for (const auto& sig : custom_schedules) {
        const float out = run_scalar(Sampler::unipc, sig, -1.25f, vel);
        require(std::isfinite(out), "UniPC output must be finite on custom endpoint schedules");
    }
}

void test_replay_history_hygiene() {
    const auto sig = sgm_uniform_sigmas(30, 5.0f);
    auto vel = [](float x, float s) {
        return 0.85f * (x - 1.0f) + 0.25f * std::cos(4.0f * s);
    };

    // Clean reference trajectory.
    std::vector<float> clean_trace;
    {
        ScalarSampler sampler(Sampler::unipc);
        float x = 2.0f;
        for (size_t i = 0; i + 1 < sig.size(); ++i) {
            sampler.begin_step(i);
            x = sampler.step(i, x, vel(x, sig[i]), sig[i], sig[i + 1]);
            sampler.commit_step();
            clean_trace.push_back(x);
        }
    }

    // Trajectory with injected fallbacks and rollbacks on multiple steps.
    {
        ScalarSampler sampler(Sampler::unipc);
        float x = 2.0f;
        for (size_t i = 0; i + 1 < sig.size(); ++i) {
            if (i == 0 || i == 1 || i == 2 || i == 5 || i == 15 || i == 29) {
                sampler.begin_step(i);
                const float bad = sampler.step(i, x, 1234.5f, sig[i], sig[i + 1]);
                (void)bad;
                sampler.rollback_step();
            }
            sampler.begin_step(i);
            x = sampler.step(i, x, vel(x, sig[i]), sig[i], sig[i + 1]);
            sampler.commit_step();
            require(
                f32_bits(x) == f32_bits(clean_trace[i]),
                "Replaying a rolled-back step must be bitwise identical to a clean run");
        }

        // Full reset replay must also be bitwise identical.
        sampler.reset();
        require(sampler.history_size() == 0, "reset() must clear sampler history");
        x = 2.0f;
        for (size_t i = 0; i + 1 < sig.size(); ++i) {
            sampler.begin_step(i);
            x = sampler.step(i, x, vel(x, sig[i]), sig[i], sig[i + 1]);
            sampler.commit_step();
            require(
                f32_bits(x) == f32_bits(clean_trace[i]),
                "Full reset replay must be bitwise identical to a clean run");
        }
    }
}

void test_euler_bitwise_identity() {
    const auto sig = sgm_uniform_sigmas(50, 5.0f);
    auto vel = [](float x, float s) {
        return 0.85f * (x - 1.0f) + 0.15f * std::sin(5.0f * s);
    };

    ScalarSampler sampler(Sampler::euler);
    float x_sampler = 1.75f;
    float x_direct = 1.75f;
    for (size_t i = 0; i + 1 < sig.size(); ++i) {
        const float v_s = vel(x_sampler, sig[i]);
        const float v_d = vel(x_direct, sig[i]);
        sampler.begin_step(i);
        x_sampler = sampler.step(i, x_sampler, v_s, sig[i], sig[i + 1]);
        sampler.commit_step();
        x_direct = x_direct + (sig[i + 1] - sig[i]) * v_d;
        require(
            f32_bits(x_sampler) == f32_bits(x_direct),
            "Euler sampler mode must be bitwise identical to direct Euler update");
    }
}

} // namespace

int main() {
    test_stiff_ode_benchmark();
    test_endpoint_finiteness();
    test_replay_history_hygiene();
    test_euler_bitwise_identity();
    std::printf("PASS: native_moss_sampler\n");
    return 0;
}
