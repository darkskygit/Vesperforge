#include "glm53.hpp"
#include "mlx/config.h"

#include <cassert>
#include <iostream>
#include <random>
#include <vector>

namespace {
using namespace vf;
using namespace vf::glm53;

Array sample(std::mt19937& rng, const mx::Shape& shape) {
    size_t size = 1;
    for (int dim : shape) {
        size *= dim;
    }
    std::vector<float> values(size);
    for (float& value : values) {
        value = static_cast<float>(int(rng() % 2049) - 1024) / 1024.0f;
    }
    return mx::astype(Array(values.begin(), shape, mx::float32), mx::bfloat16);
}

void check_scores(const Array& q, const Array& weights, Rows& baseline, Rows& persistent) {
    auto stock = fp32(baseline.active());
    auto cached = persistent.float32_active(true);
    assert(glm_g6::same_bits(stock, cached));
    assert(glm_g6::same_bits(baseline.active(), persistent.active()));

    // Compare raw FP32 dots, FP32 head sums, BF16 scores and the selected
    // indices, so rounding the score cannot hide a different GEMV tree.
    auto qt = mx::transpose(fp32(q), {1, 0, 2});
    auto dots = mx::matmul(qt, mx::transpose(stock));
    assert(glm_g6::same_bits(dots, mx::matmul(qt, mx::transpose(cached))));
    auto wt = mx::expand_dims(mx::transpose(fp32(weights)), -1);
    auto expected = mx::sum(mx::maximum(dots, Array(0.0f)) * wt, 0);
    auto actual = pool_scores(q, weights, cached);
    assert(glm_g6::same_bits(expected, actual));
    assert(glm_g6::same_bits(mx::astype(expected, q.dtype()), mx::astype(actual, q.dtype())));
    const int rows = q.shape(0), context = baseline.size() * pool_width;
    assert(glm_g6::same_bits(select(q, weights, stock, context - rows, rows, context),
                             select(q, weights, cached, context - rows, rows, context)));
}

void check_pool(int initial, std::mt19937& rng) {
    Rows baseline, persistent;
    auto first = sample(rng, {initial, index_dim});
    baseline.append(first);
    persistent.append(first);
    for (int r = 1; r <= 4; ++r) {
        check_scores(sample(rng, {r, index_heads, index_dim}), sample(rng, {r, index_heads}),
                     baseline, persistent);
        if (r == 4) {
            break;
        }
        auto row = sample(rng, {1, index_dim});
        baseline.append(row);
        persistent.append(row);
    }
    std::vector<Array> backing;
    assert(persistent.retain(backing) && backing.size() == 1 && backing[0].dtype() == mx::float32);
}
}  // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    mx::config::ScopedUpdate precision(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    std::mt19937 rng(8765);
    for (int initial : {511, 2048, 16384, 49933}) {
        check_pool(initial, rng);
    }
    std::cout << "GLM pool dots, scores and chosen indices match stock MLX bitwise\n";
}
