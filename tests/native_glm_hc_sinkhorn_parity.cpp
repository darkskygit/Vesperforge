#include "glm_cohort_prefill.hpp"
#include "glm_hc_prefill.hpp"

#include <mlx/config.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using namespace vf;
using Clock = std::chrono::steady_clock;

void check(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

Array random_array(const mx::Shape& shape, int seed, mx::Dtype dtype = mx::bfloat16,
                   float scale = 1.f) {
    return mx::astype(
        mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed)), dtype);
}

int count_differences(const Array& lhs, const Array& rhs) {
    if (lhs.dtype() != rhs.dtype() || lhs.shape() != rhs.shape()) {
        return -1;
    }
    const auto bits = lhs.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return mx::sum(mx::astype(mx::view(lhs, bits) != mx::view(rhs, bits), mx::int32)).item<int>();
}

void test_hc_sinkhorn_and_router_parity() {
    namespace hc = glm_hc_prefill;
    constexpr float eps = 1e-5f;

    const auto fn = random_array({hc::mixes, hc::width}, 101, mx::bfloat16, 0.02f);
    const auto scale = random_array({3}, 102, mx::float32, 0.5f);
    const auto base = random_array({hc::mixes}, 103, mx::float32, 0.25f);
    const auto norm_weight = random_array({hc::hidden}, 104, mx::bfloat16, 1.0f);
    mx::eval(fn, scale, base, norm_weight);

    mx::config::ScopedUpdate precision(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});

    for (int rows : {16, 67, 1024, 2048, 4096}) {
        const auto residual = random_array({rows, hc::streams, hc::hidden}, 200 + rows);
        const auto out = random_array({rows, hc::hidden}, 300 + rows);
        const auto post_in = random_array({rows, hc::streams}, 400 + rows, mx::float32, 0.5f);
        const auto comb_in =
            random_array({rows, hc::streams, hc::streams}, 500 + rows, mx::float32, 0.25f);
        mx::eval(residual, out, post_in, comb_in);

        const int partitions = hc::stock_tree_partitions(rows);
        const auto written_ref = hc::expand(residual, out, post_in, comb_in, 0);
        const auto scores_ref = hc::mix_scores(written_ref, fn, eps, partitions, true);
        const auto col_scalar =
            hc::collapse(scores_ref, written_ref, scale, base, norm_weight, eps, 0, false);
        const auto col_fast =
            hc::collapse(scores_ref, written_ref, scale, base, norm_weight, eps, 0, true);
        mx::eval(written_ref, scores_ref, col_scalar.branch, col_scalar.pre, col_scalar.post,
                 col_scalar.comb, col_fast.branch, col_fast.pre, col_fast.post, col_fast.comb);

        check(count_differences(col_fast.branch, col_scalar.branch) == 0 &&
                  count_differences(col_fast.pre, col_scalar.pre) == 0 &&
                  count_differences(col_fast.post, col_scalar.post) == 0 &&
                  count_differences(col_fast.comb, col_scalar.comb) == 0,
              "collapse fast Sinkhorn differs from scalar reference");

        const auto chain_scalar = hc::chain(residual, out, post_in, comb_in, fn, scale, base,
                                            norm_weight, eps, partitions, true, 0, 0, false);
        const auto chain_fast = hc::chain(residual, out, post_in, comb_in, fn, scale, base,
                                          norm_weight, eps, partitions, true, 0, 0, true);
        mx::eval(chain_scalar.residual, chain_scalar.pre.branch, chain_scalar.pre.pre,
                 chain_scalar.pre.post, chain_scalar.pre.comb, chain_fast.residual,
                 chain_fast.pre.branch, chain_fast.pre.pre, chain_fast.pre.post,
                 chain_fast.pre.comb);

        check(count_differences(chain_fast.residual, written_ref) == 0 &&
                  count_differences(chain_fast.pre.branch, col_scalar.branch) == 0 &&
                  count_differences(chain_fast.pre.pre, col_scalar.pre) == 0 &&
                  count_differences(chain_fast.pre.post, col_scalar.post) == 0 &&
                  count_differences(chain_fast.pre.comb, col_scalar.comb) == 0,
              "chain fast Sinkhorn differs from expand+scores+collapse reference");
        check(count_differences(chain_fast.residual, chain_scalar.residual) == 0 &&
                  count_differences(chain_fast.pre.branch, chain_scalar.pre.branch) == 0 &&
                  count_differences(chain_fast.pre.pre, chain_scalar.pre.pre) == 0 &&
                  count_differences(chain_fast.pre.post, chain_scalar.pre.post) == 0 &&
                  count_differences(chain_fast.pre.comb, chain_scalar.pre.comb) == 0,
              "chain fast Sinkhorn differs from chain scalar reference");
    }

    check(glm53::cohort::fused_select_available(), "GLM prefill raw router select probe failed");
    const auto raw = random_array({4096, glm_router::experts}, 901, mx::float32, 2.5f);
    const auto bias = random_array({glm_router::experts}, 902, mx::bfloat16, 0.25f);
    mx::eval(raw, bias);
    const auto sig = mx::sigmoid(raw);
    const auto ref_sel = glm_router::stock_select(sig, sig + mx::astype(bias, mx::float32));
    const auto got_sel = glm53::cohort::fused_select(raw, bias);
    mx::eval(ref_sel.ids, ref_sel.weights, got_sel.ids, got_sel.weights);
    check(count_differences(mx::astype(got_sel.ids, mx::uint32), mx::astype(ref_sel.ids, mx::uint32)) == 0 &&
              count_differences(got_sel.weights, ref_sel.weights) == 0,
          "GLM prefill 4096-row raw router select differs from stock");
}

} // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    test_hc_sinkhorn_and_router_parity();
    std::cout << "ALL GLM HC SINKHORN AND RAW ROUTER PARITY CHECKS PASSED (0-ULP)" << std::endl;
    return 0;
}
