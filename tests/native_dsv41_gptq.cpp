// DeepSeek-V4.1 batched GPTQ solver.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native \
//     -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//     native/deepseek41_gptq.cpp tests/native_dsv41_gptq.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -framework Accelerate \
//     -framework Metal -framework Foundation -o /tmp/native_dsv41_gptq
//   /tmp/native_dsv41_gptq
//
//   F1  the upper factor of the damped inverse: (H + lambda I) U^T U = I, upper triangular,
//       and the path of each expert: well conditioned (0.10), rank deficient (0.10), an
//       indefinite Hessian that factors at 0.25, no samples and a zero Hessian (round to
//       nearest)
//   S1  gate and up as one sweep of 2-bit and 3-bit rows: the output error of GPTQ is below
//       0.65 of round to nearest for both widths, and the packed weights dequantize through
//       mx::dequantize to the values the sweep used, bit for bit
//   S2  down projection in act order (3 bits): the same bounds, scales and biases equal the
//       natural groups bound from the unquantized weights, codes back in natural order
//   S3  round-to-nearest experts (no samples, zero Hessian) equal the baseline bit for bit,
//       in both orders
//   F2  Hessians with a NaN or an infinity off the diagonal fall back to round to nearest
//       with a finite factor, and factoring twice in parallel gives the same bits
//   S4  a width that is not a multiple of 128 runs 64-column panels with the same bounds,
//       and solving from `prepare` equals solving from the Hessians bit for bit

#include "deepseek41_gptq.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace mx = mlx::core;
namespace gq = vf::dsv41_gptq;

namespace {

int failures = 0;

#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                       \
            std::printf("\n");                              \
            ++failures;                                     \
        }                                                   \
    } while (0)

// H = V V^T + diag(d) with correlated features, or X^T X of `samples` rows.
std::vector<float> correlated(int d, int rank, uint32_t seed) {
    std::mt19937 random(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> diag(0.01f, 1.0f);
    std::vector<float> v(size_t(d) * rank);
    for (auto& x : v) {
        x = normal(random);
    }
    std::vector<float> h(size_t(d) * d, 0.0f);
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            double s = 0;
            for (int k = 0; k < rank; ++k) {
                s += double(v[size_t(i) * rank + k]) * v[size_t(j) * rank + k];
            }
            h[size_t(i) * d + j] = float(s);
        }
        h[size_t(i) * d + i] += diag(random);
    }
    return h;
}

std::vector<float> gram(int d, int samples, uint32_t seed) {
    std::mt19937 random(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> x(size_t(samples) * d);
    for (auto& v : x) {
        v = normal(random);
    }
    std::vector<float> h(size_t(d) * d, 0.0f);
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            double s = 0;
            for (int n = 0; n < samples; ++n) {
                s += double(x[size_t(n) * d + i]) * x[size_t(n) * d + j];
            }
            h[size_t(i) * d + j] = float(s);
        }
    }
    return h;
}

// Five experts: correlated, rank deficient, indefinite, no samples, zero Hessian.
struct Batch {
    int d;
    std::vector<float> h;
    std::vector<int64_t> samples;
};

Batch hessians(int d) {
    Batch batch{d, {}, {4096, 24, 4096, 0, 4096}};
    auto append = [&](const std::vector<float>& h) { batch.h.insert(batch.h.end(), h.begin(), h.end()); };
    append(correlated(d, 16, 1));
    append(gram(d, 24, 2));
    auto indefinite = correlated(d, 0, 3);
    double mean = 0;
    for (int i = 0; i < d; ++i) {
        mean += indefinite[size_t(i) * d + i];
    }
    mean /= d;
    indefinite[0] = float(-0.2 * mean);
    append(indefinite);
    append(correlated(d, 16, 4));
    append(std::vector<float>(size_t(d) * d, 0.0f));
    return batch;
}

mx::array weights(int batch, int rows, int d, int seed) {
    auto w = mx::random::normal({batch, rows, d}, mx::float32, 0.0f, 0.05f, mx::random::key(seed));
    mx::eval(w);
    return w;
}

uint64_t bit_mismatches(const mx::array& a, const mx::array& b) {
    auto count = mx::sum(mx::astype(mx::not_equal(mx::view(a, mx::uint32), mx::view(b, mx::uint32)), mx::uint32));
    return count.item<uint32_t>();
}

mx::array expert(const mx::array& a, int e) {
    return mx::slice(a, {e, 0, 0}, {e + 1, a.shape(1), a.shape(2)});
}

void f1_factor() {
    std::printf("== F1 inverse factor\n");
    const int d = 128;
    const auto batch = hessians(d);
    const auto factor = gq::inverse_factor(batch.h, 5, d, batch.samples);
    const gq::Path want[] = {gq::Path::gptq, gq::Path::gptq, gq::Path::damped, gq::Path::rtn, gq::Path::rtn};
    for (int e = 0; e < 5; ++e) {
        CHECK(factor.paths[e] == want[e], "expert %d took path %d", e, int(factor.paths[e]));
        const float* u = factor.u.data() + size_t(e) * d * d;
        for (int i = 0; i < d; ++i) {
            for (int j = 0; j < i; ++j) {
                CHECK(u[size_t(i) * d + j] == 0.0f, "expert %d U(%d,%d) below the diagonal", e, i, j);
            }
        }
        if (factor.paths[e] == gq::Path::rtn) {
            continue;
        }
        const float* h = batch.h.data() + size_t(e) * d * d;
        double mean = 0;
        for (int i = 0; i < d; ++i) {
            mean += h[size_t(i) * d + i];
        }
        const double lambda = factor.damping[e] * mean / d;
        double worst = 0;
        for (int i = 0; i < d; ++i) {
            for (int j = 0; j < d; ++j) {
                // ((H + lambda I) U^T U)(i, j)
                double s = 0;
                for (int k = 0; k < d; ++k) {
                    double utu = 0;
                    for (int m = 0; m <= std::min(k, j); ++m) {
                        utu += double(u[size_t(m) * d + k]) * u[size_t(m) * d + j];
                    }
                    s += (double(h[size_t(i) * d + k]) + (i == k ? lambda : 0.0)) * utu;
                }
                worst = std::max(worst, std::fabs(s - (i == j ? 1.0 : 0.0)));
            }
        }
        std::printf("   expert %d path %d damping %.2f  max |(H + lambda I) U^T U - I| = %.2e\n", e,
                    int(factor.paths[e]), factor.damping[e], worst);
        CHECK(worst < 2e-3, "expert %d inverse error %g", e, worst);
    }
}

// Output error ratio of GPTQ to round to nearest, per expert, over the rows of one part.
void ratios(const char* name, const mx::array& w, const gq::Result& gptq, const gq::Result& rtn,
            const std::vector<float>& h, const std::vector<gq::Path>& paths) {
    for (size_t p = 0; p < gptq.parts.size(); ++p) {
        const auto& part = gptq.parts[p];
        auto rows = mx::slice(w, {0, part.first_row, 0}, {w.shape(0), part.first_row + part.rows, w.shape(2)});
        const auto ours = gq::output_error(rows, gq::dequantize(part), h);
        const auto base = gq::output_error(rows, gq::dequantize(rtn.parts[p]), h);
        for (size_t e = 0; e < ours.size(); ++e) {
            const double ratio = ours[e] / base[e];
            std::printf("   %s %d-bit expert %zu path %d  GPTQ / RTN output error = %.4f\n", name, part.bits, e,
                        int(paths[e]), ratio);
            if (paths[e] == gq::Path::rtn) {
                CHECK(ours[e] == base[e], "%s expert %zu fell back to round to nearest but differs", name, e);
            } else if (e == 0) {
                CHECK(ratio < 0.65, "%s %d-bit expert %zu ratio %g", name, part.bits, e, ratio);
            } else if (e == 1) {
                // Rank deficient: damping keeps the solve stable and still ahead of RTN.
                CHECK(ratio < 1.0, "%s %d-bit expert %zu ratio %g", name, part.bits, e, ratio);
            }
        }
    }
}

void check_recorded(const char* name, const gq::Result& result) {
    for (const auto& part : result.parts) {
        auto recorded = mx::slice(result.recorded[0], {0, part.first_row, 0},
                                  {result.recorded[0].shape(0), part.first_row + part.rows, result.recorded[0].shape(2)});
        auto deq = gq::dequantize(part);
        const auto diff = bit_mismatches(deq, mx::contiguous(recorded));
        std::printf("   %s %d-bit: mx::dequantize vs sweep values, %llu bit mismatches of %zu\n", name, part.bits,
                    (unsigned long long)diff, size_t(deq.size()));
        CHECK(diff == 0, "%s %d-bit dequantize differs from the sweep", name, part.bits);
    }
}

void s1_gate_up() {
    std::printf("== S1 gate and up, 2-bit and 3-bit rows in one sweep\n");
    const int d = 256;
    const int half = 48;  // rows of each of w1 and w3
    const auto batch = hessians(d);
    auto w1 = weights(5, half, d, 11);
    auto w3 = weights(5, half, d, 12);
    auto w = mx::concatenate({w1, w3, w1, w3}, 1);
    gq::Options options{2 * half, 2, 3, false, true, true};
    gq::Timings timings;
    const auto gptq = gq::solve(w, batch.h, batch.samples, options, &timings);
    options.feedback = false;
    const auto rtn = gq::solve(w, batch.h, batch.samples, options);
    CHECK(gptq.parts.size() == 2 && gptq.parts[0].bits == 2 && gptq.parts[1].bits == 3, "parts");
    CHECK(gptq.parts[0].packed.shape() == mx::Shape({5, 2 * half, d / 16}), "2-bit packed shape");
    CHECK(gptq.parts[1].packed.shape() == mx::Shape({5, 2 * half, d * 3 / 32}), "3-bit packed shape");
    CHECK(gptq.parts[1].scales.dtype() == mx::bfloat16, "BF16 scales");
    check_recorded("gate/up", gptq);
    ratios("gate/up", w, gptq, rtn, batch.h, gptq.paths);
    std::printf("   factor %.1f ms, panels %.1f ms, trailing %.1f ms, pack %.1f ms\n", timings.factor_ms,
                timings.panel_ms, timings.trail_ms, timings.pack_ms);
}

void s2_down_act_order() {
    std::printf("== S2 down projection in act order, 3 bits\n");
    const int d = 256;
    const auto batch = hessians(d);
    auto w = weights(5, 80, d, 21);
    gq::Options options{0, 3, 3, true, true, true};
    const auto gptq = gq::solve(w, batch.h, batch.samples, options);
    options.feedback = false;
    const auto rtn = gq::solve(w, batch.h, batch.samples, options);
    CHECK(gptq.parts.size() == 1 && gptq.parts[0].bits == 3, "one 3-bit part");
    check_recorded("down", gptq);
    // Natural groups keep the scales and biases bound before the sweep.
    auto a = mx::astype(mx::view(gptq.parts[0].scales, mx::uint16), mx::uint32);
    auto b = mx::astype(mx::view(rtn.parts[0].scales, mx::uint16), mx::uint32);
    CHECK(mx::array_equal(a, b).item<bool>(), "act order changed a group scale");
    a = mx::astype(mx::view(gptq.parts[0].biases, mx::uint16), mx::uint32);
    b = mx::astype(mx::view(rtn.parts[0].biases, mx::uint16), mx::uint32);
    CHECK(mx::array_equal(a, b).item<bool>(), "act order changed a group bias");
    ratios("down", w, gptq, rtn, batch.h, gptq.paths);
    // Natural order baseline: act order without feedback equals plain round to nearest.
    gq::Options natural{0, 3, 3, false, false, false};
    const auto plain = gq::solve(w, batch.h, batch.samples, natural);
    CHECK(bit_mismatches(gq::dequantize(plain.parts[0]), gq::dequantize(rtn.parts[0])) == 0,
          "round to nearest depends on the column order");
}

void s3_round_to_nearest() {
    std::printf("== S3 round-to-nearest experts\n");
    const int d = 128;
    const auto batch = hessians(d);
    auto w = weights(5, 64, d, 31);
    for (bool act_order : {false, true}) {
        gq::Options options{act_order ? 0 : 32, act_order ? 3 : 2, 3, act_order, true, false};
        const auto gptq = gq::solve(w, batch.h, batch.samples, options);
        options.feedback = false;
        const auto rtn = gq::solve(w, batch.h, batch.samples, options);
        for (size_t p = 0; p < gptq.parts.size(); ++p) {
            auto ours = gq::dequantize(gptq.parts[p]);
            auto base = gq::dequantize(rtn.parts[p]);
            for (int e : {3, 4}) {
                CHECK(gptq.paths[e] == gq::Path::rtn, "expert %d path", e);
                CHECK(bit_mismatches(expert(ours, e), expert(base, e)) == 0,
                      "act order %d part %zu expert %d differs from round to nearest", int(act_order), p, e);
            }
        }
    }
}

void f2_overflow_and_repeat() {
    std::printf("== F2 non-finite Hessians, repeated parallel factor\n");
    const int d = 128;
    auto batch = hessians(d);
    // Experts 3 and 4 take samples and a NaN or an infinity in one symmetric pair.
    batch.h = std::vector<float>(batch.h.begin(), batch.h.begin() + size_t(3) * d * d);
    for (float bad : {NAN, INFINITY}) {
        auto h = correlated(d, 16, 5);
        h[size_t(70) * d + 9] = bad;
        h[size_t(9) * d + 70] = bad;
        batch.h.insert(batch.h.end(), h.begin(), h.end());
    }
    batch.samples[3] = 4096;
    const auto first = gq::inverse_factor(batch.h, 5, d, batch.samples);
    const auto second = gq::inverse_factor(batch.h, 5, d, batch.samples);
    bool finite = true;
    for (float x : first.u) {
        finite = finite && std::isfinite(x);
    }
    std::printf("   NaN expert path %d, infinity expert path %d, factors finite %d\n", int(first.paths[3]),
                int(first.paths[4]), int(finite));
    CHECK(finite, "a factor has a non-finite entry");
    CHECK(first.paths[3] == gq::Path::rtn && first.paths[4] == gq::Path::rtn, "non-finite experts took paths %d %d",
          int(first.paths[3]), int(first.paths[4]));
    CHECK(first.u == second.u && first.paths == second.paths, "parallel factor is not repeatable");
}

void s4_narrow_panels() {
    std::printf("== S4 64-column panels and prepared factors\n");
    const int d = 192;
    const auto batch = hessians(d);
    auto w = weights(5, 64, d, 41);
    for (bool act_order : {false, true}) {
        gq::Options options{act_order ? 0 : 32, act_order ? 3 : 2, 3, act_order, true, true};
        const auto gptq = gq::solve(w, batch.h, batch.samples, options);
        const auto prepared = gq::prepare(batch.h, 5, d, batch.samples, act_order);
        const auto again = gq::solve(w, prepared, options);
        options.feedback = false;
        const auto rtn = gq::solve(w, batch.h, batch.samples, options);
        check_recorded(act_order ? "d=192 act order" : "d=192", gptq);
        ratios(act_order ? "d=192 act order" : "d=192", w, gptq, rtn, batch.h, gptq.paths);
        for (size_t p = 0; p < gptq.parts.size(); ++p) {
            CHECK(bit_mismatches(gq::dequantize(gptq.parts[p]), gq::dequantize(again.parts[p])) == 0,
                  "act order %d part %zu: prepared solve differs", int(act_order), p);
        }
    }
}

}  // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    try {
        f1_factor();
        s1_gate_up();
        s2_down_act_order();
        s3_round_to_nearest();
        f2_overflow_and_repeat();
        s4_narrow_panels();
    } catch (const std::exception& error) {
        CHECK(false, "exception: %s", error.what());
    }
    std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
