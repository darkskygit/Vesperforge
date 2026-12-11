#pragma once

// Same-process comparison of an exact and a candidate readout of one position, computed on
// the device. Used by the lossy quality gate (tools/lossy_gate.py).

#include <mlx/mlx.h>

#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace vf::plan_compare {
namespace mx = mlx::core;
using Array = mx::array;

// Same-process comparison of an exact and a candidate readout of one position.
struct DualStats {
    float kl_full;      // KL(exact || candidate) over the full vocabulary, nats
    float kl_top128;    // KL over the exact top 128 tokens plus one tail bucket
    float exact_margin; // exact top-1 minus top-2 logit
    float cand_margin;
    float nll_exact;    // -log p(target), NaN without a target
    float nll_cand;
    uint32_t exact_top1;
    uint32_t cand_top1;
    uint8_t finite;
    uint8_t reserved[3];
};
static_assert(sizeof(DualStats) == 36);

inline void compare_graph(const Array& exact_scores, const Array& candidate_scores, uint32_t target,
                          std::vector<Array>& outputs) {
    constexpr int top = 128;
    if (exact_scores.size() != candidate_scores.size() || exact_scores.size() <= top) {
        throw std::invalid_argument("compared readouts need one equal vocabulary");
    }
    const int vocab = static_cast<int>(exact_scores.size());
    const auto e = mx::reshape(mx::astype(exact_scores, mx::float32), {vocab});
    const auto c = mx::reshape(mx::astype(candidate_scores, mx::float32), {vocab});
    const auto log_p = e - mx::logsumexp(e, 0, true);
    const auto log_q = c - mx::logsumexp(c, 0, true);
    const auto p = mx::exp(log_p);
    const auto q = mx::exp(log_q);
    // The mass correction cancels normalization error in FP32. Each term is
    // nonnegative in exact arithmetic and their sum equals KL for normalized inputs.
    const auto kl_terms = p * (log_p - log_q) + (q - p);
    const auto kl_full = mx::sum(kl_terms);
    const auto order = mx::argpartition(e, vocab - top);
    const auto ids = mx::slice(order, {vocab - top}, {vocab});
    const auto tail = mx::slice(order, {0}, {vocab - top});
    // Sum the omitted mass in log space so tails survive a nearly certain top token.
    const auto log_tail_p = mx::logsumexp(mx::take(log_p, tail, 0));
    const auto log_tail_q = mx::logsumexp(mx::take(log_q, tail, 0));
    const auto tail_p = mx::exp(log_tail_p);
    const auto tail_q = mx::exp(log_tail_q);
    const auto kl_tail = tail_p * (log_tail_p - log_tail_q) + (tail_q - tail_p);
    const auto kl_top = mx::sum(mx::take(kl_terms, ids, 0)) + kl_tail;
    const auto margin = [](const Array& x) {
        const auto pair = mx::topk(x, 2, 0);
        return mx::max(pair, 0) - mx::min(pair, 0);
    };
    const auto exact_margin = margin(e);
    const auto cand_margin = margin(c);
    const auto exact_top1 = mx::argmax(e);
    const auto cand_top1 = mx::argmax(c);
    const auto finite = mx::all(mx::isfinite(e)) && mx::all(mx::isfinite(c));
    outputs.insert(outputs.end(), {kl_full, kl_top, exact_margin, cand_margin, exact_top1, cand_top1, finite});
    const bool scored = target < static_cast<uint32_t>(vocab);
    if (scored) {
        const auto index = Array(static_cast<int>(target));
        outputs.push_back(-mx::take(log_p, index, 0));
        outputs.push_back(-mx::take(log_q, index, 0));
    }
}

inline DualStats read_comparison(std::span<const Array> outputs) {
    const bool scored = outputs.size() == 9;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    return {outputs[0].item<float>(), mx::reshape(outputs[1], {}).item<float>(),
            outputs[2].item<float>(), outputs[3].item<float>(),
            scored ? outputs[7].item<float>() : nan, scored ? outputs[8].item<float>() : nan,
            outputs[4].item<uint32_t>(), outputs[5].item<uint32_t>(),
            static_cast<uint8_t>(outputs[6].item<bool>() ? 1 : 0), {}};
}

inline DualStats compare(const Array& exact_scores, const Array& candidate_scores, uint32_t target) {
    std::vector<Array> outputs;
    compare_graph(exact_scores, candidate_scores, target, outputs);
    mx::eval(outputs);
    return read_comparison(outputs);
}

}  // namespace vf::plan_compare
