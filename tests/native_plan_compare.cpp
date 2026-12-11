// CPU check of the device-side exact/candidate readout comparison.
#include "plan_compare.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <iostream>
#include <vector>

namespace {
namespace mx = mlx::core;

bool near(double actual, double expected, double tolerance) {
    return std::abs(actual - expected) <= tolerance * std::max(1.0, std::abs(expected));
}
}  // namespace

int main() {
    mx::set_default_device(mx::Device::cpu);
    constexpr int vocab = 1000;
    std::vector<float> exact(vocab), candidate(vocab);
    for (int i = 0; i < vocab; ++i) {
        exact[i] = std::sin(0.37f * i) * 3.0f;
        candidate[i] = exact[i] + 0.05f * std::cos(1.3f * i);
    }
    exact[17] = 9.0f;
    candidate[17] = 8.5f;
    candidate[400] = 8.7f;  // the candidate flips the top token

    // Reference in double precision.
    const auto log_softmax = [](const std::vector<float>& x) {
        double peak = -1e300;
        for (float v : x) peak = std::max(peak, static_cast<double>(v));
        double sum = 0;
        for (float v : x) sum += std::exp(v - peak);
        std::vector<double> out(x.size());
        for (size_t i = 0; i < x.size(); ++i) out[i] = x[i] - peak - std::log(sum);
        return out;
    };
    const auto lp = log_softmax(exact), lq = log_softmax(candidate);
    double kl = 0;
    for (int i = 0; i < vocab; ++i) kl += std::exp(lp[i]) * (lp[i] - lq[i]);

    const auto e = mx::array(exact.data(), {1, vocab});
    const auto c = mx::astype(mx::array(candidate.data(), {1, vocab}), mx::bfloat16);
    auto c32 = mx::astype(c, mx::float32);
    mx::eval(c32);
    std::vector<float> rounded(vocab);
    std::copy_n(c32.data<float>(), vocab, rounded.data());
    const auto lr = log_softmax(rounded);
    double kl_rounded = 0;
    for (int i = 0; i < vocab; ++i) kl_rounded += std::exp(lp[i]) * (lp[i] - lr[i]);

    bool pass = true;
    const auto stats = vf::plan_compare::compare(e, c, 17);
    pass &= near(stats.kl_full, kl_rounded, 1e-3);
    pass &= stats.kl_top128 <= stats.kl_full + 1e-6f && stats.kl_top128 > 0.0f;
    pass &= stats.exact_top1 == 17 && stats.cand_top1 == 400;
    pass &= near(stats.exact_margin, 9.0 - 3.0, 0.01);
    pass &= near(stats.nll_exact, -lp[17], 1e-4);
    pass &= near(stats.nll_cand, -lr[17], 1e-3);
    pass &= stats.finite == 1;

    const auto same = vf::plan_compare::compare(e, e, vocab);
    pass &= same.kl_full == 0.0f && same.kl_top128 == 0.0f && std::isnan(same.nll_exact);
    pass &= same.exact_top1 == same.cand_top1;

    // Rounded log normalizers can make the ordinary FP32 KL sum negative.
    constexpr int confident_vocab = 257;
    std::vector<float> peaky(confident_vocab, 29.9921875f), shifted(confident_vocab, 29.9923095703125f);
    peaky[0] = shifted[0] = 40.0f;
    const auto confident = vf::plan_compare::compare(mx::array(peaky.data(), {confident_vocab}),
                                                      mx::array(shifted.data(), {confident_vocab}), 0);
    pass &= confident.finite == 1 && confident.exact_margin > 10.0f;
    pass &= near(confident.kl_full, 0.0, 1e-7) && near(confident.kl_top128, 0.0, 1e-7);

    // Tail log masses remain finite even when both probabilities underflow in FP32.
    std::fill(peaky.begin() + 1, peaky.end(), -120.0f);
    std::fill(shifted.begin() + 1, shifted.end(), -150.0f);
    const auto underflow = vf::plan_compare::compare(mx::array(peaky.data(), {confident_vocab}),
                                                      mx::array(shifted.data(), {confident_vocab}), 0);
    pass &= underflow.finite == 1 && underflow.kl_full == 0.0f && underflow.kl_top128 == 0.0f;

    exact[3] = std::numeric_limits<float>::infinity();
    const auto bad = vf::plan_compare::compare(mx::array(exact.data(), {vocab}), c, 0);
    pass &= bad.finite == 0;

    std::cout << "kl=" << stats.kl_full << " reference=" << kl_rounded << " (fp32 input " << kl
              << ") kl_top128=" << stats.kl_top128 << '\n';
    std::cout << (pass ? "plan_compare ok" : "plan_compare FAILED") << '\n';
    return pass ? 0 : 1;
}
