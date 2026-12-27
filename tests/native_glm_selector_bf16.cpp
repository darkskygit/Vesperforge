#include "glm53.hpp"
#include "mlx/config.h"

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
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

Array bf16_from_bits(const std::vector<uint16_t>& bits, const mx::Shape& shape) {
    return mx::view(Array(bits.data(), shape, mx::uint16), mx::bfloat16);
}

Array mask_future(const Array& scores, int past) {
    const int rows = scores.shape(0), pools = scores.shape(1);
    const auto ids = mx::arange(pools, mx::int32);
    const auto end = mx::arange(past + 1, past + rows + 1, mx::int32);
    const auto complete = mx::floor_divide(end, Array(pool_width));
    return mx::where(ids < mx::expand_dims(complete, 1),
                     scores, Array(std::numeric_limits<float>::infinity(), mx::bfloat16));
}

void assert_v2_matches_v1_and_stock(const Array& scores, int past, int context,
                                    bool check_stock = true) {
    const int rows = scores.shape(0), pools = scores.shape(1);
    setenv("VESPERFORGE_GLM_PREFILL_RADIX_V2", "0", 1);
    auto v1 = glm_prefill_select::try_select(
        scores, past, rows, pools, pool_width, pool_budget, context);
    assert(v1.has_value());
    unsetenv("VESPERFORGE_GLM_PREFILL_RADIX_V2");
    auto v2 = glm_prefill_select::try_select(
        scores, past, rows, pools, pool_width, pool_budget, context);
    assert(v2.has_value());
    assert(glm_g6::same_bits(*v1, *v2));
    if (check_stock) {
        auto ref = glm_prefill_select::stock(scores, past, context);
        assert(glm_g6::same_bits(ref, *v2));
    }
}

void check_prefill_radix_v2(std::mt19937& rng) {
    // Prewarm must compile all PSOs without incrementing selector call count.
    const uint64_t calls_before = glm_prefill_select::calls;
    assert(glm_prefill_select::probe());
    glm_prefill_select::prewarm();
    assert(glm_prefill_select::calls == calls_before);

    // 1. Wide and narrow grid parity against ENV=0 (V1) and stock MLX.
    for (int pools : {50000, 65536, 131072}) {
        for (int rows : {1, 2, 4, 8, 16, 64}) {
            const int past = pools * pool_width - rows;
            const int context = pools * pool_width;
            auto scores = mask_future(sample(rng, {rows, pools}), past);
            assert_v2_matches_v1_and_stock(scores, past, context);
        }
    }

    // 2. 1M-context (262,144 pools) narrow segmented + wide parity.
    for (int rows : {1, 8, 16}) {
        constexpr int pools = 262144;
        const int past = pools * pool_width - rows;
        const int context = pools * pool_width;
        auto scores = mask_future(sample(rng, {rows, pools}), past);
        assert_v2_matches_v1_and_stock(scores, past, context, rows <= 8);
    }

    // 3. Special BF16 bit patterns: +-0.0, qNaN, sNaN, +-Inf, subnormals, heavy_tie, all_equal.
    for (int pools : {40000, 65536}) {
        for (int rows : {4, 16}) {
            const int past = pools * pool_width - rows;
            const int context = pools * pool_width;
            std::vector<uint16_t> bits(size_t(rows) * size_t(pools));
            for (int r = 0; r < rows; ++r) {
                uint16_t* row_p = bits.data() + size_t(r) * size_t(pools);
                if (r % 4 == 0) {
                    // Mix of -Inf, -1.0, -subnormal, -0.0, +0.0, +subnormal, +Inf, qNaN, sNaN.
                    const uint16_t palette[10] = {
                        0xff80u, 0xbf80u, 0x807fu, 0x8001u, 0x8000u,
                        0x0000u, 0x0001u, 0x7f80u, 0x7fc0u, 0x7f81u};
                    for (int c = 0; c < pools; ++c) {
                        row_p[c] = palette[(c + r * 3) % 10];
                    }
                } else if (r % 4 == 1) {
                    // Signed zeros only (-0.0 and +0.0 must tie identically).
                    for (int c = 0; c < pools; ++c) {
                        row_p[c] = (c & 1) ? 0x8000u : 0x0000u;
                    }
                } else if (r % 4 == 2) {
                    // Heavy tie at cutoff (forces ID radix tie-breaker inside capture).
                    for (int c = 0; c < pools; ++c) {
                        if (c % 257 == 0) row_p[c] = 0xc000u;       // -2.0f
                        else if (c % 29 == 0) row_p[c] = 0xbf80u;   // -1.0f (~2200 ties)
                        else row_p[c] = 0xbe80u;                    // -0.25f
                    }
                } else {
                    // All equal (forces overflow fallback in both wide and segmented paths).
                    std::fill(row_p, row_p + pools, uint16_t(0xbfc0u));
                }
            }
            // Also test all-sNaN / all-qNaN full visibility on a dedicated single-row case.
            auto scores = mask_future(bf16_from_bits(bits, {rows, pools}), past);
            assert_v2_matches_v1_and_stock(scores, past, context, false);
            // Verify non-NaN rows also match stock MLX bitwise.
            auto v2_all = glm_prefill_select::radix(scores, past, context);
            auto st_all = glm_prefill_select::stock(scores, past, context);
            assert(glm_g6::same_bits(v2_all, st_all));
        }

        // Full-visibility all-NaN (mix of qNaN 0x7fc0 and sNaN 0x7f81 / 0xff81).
        const int nan_past = pools * pool_width - 1;
        std::vector<uint16_t> nan_bits(pools);
        for (int c = 0; c < pools; ++c) {
            nan_bits[c] = (c % 3 == 0) ? 0x7fc0u : ((c % 3 == 1) ? 0x7f81u : 0xff81u);
        }
        auto nan_scores = bf16_from_bits(nan_bits, {1, pools});
        assert_v2_matches_v1_and_stock(nan_scores, nan_past, nan_past + 1);
    }

    // 4. +2B and +4B row-contiguous slices (unaligned base pointer for 16B loads).
    for (int pools : {40003, 65539}) {
        for (int rows : {2, 16}) {
            const int past = pools * pool_width;
            const int context = pools * pool_width + rows;
            auto backing = sample(rng, {rows * pools + 8});
            mx::eval(backing);
            for (int elem_offset : {1, 2}) { // +2B and +4B byte offsets
                auto sliced = mx::reshape(
                    mx::slice(backing, {elem_offset}, {elem_offset + rows * pools}),
                    {rows, pools});
                assert_v2_matches_v1_and_stock(sliced, past, context);
            }
        }
    }

    // 5. Explicit uint32 histogram dtype + overflow fallback on segmented path.
    {
        constexpr int rows = 4, pools = 65536;
        const int past = pools * pool_width - rows;
        const int context = pools * pool_width;
        auto all_eq = mx::full({rows, pools}, Array(-1.25f, mx::bfloat16));
        auto ref = glm_prefill_select::stock(all_eq, past, context);
        auto seg_u16 = glm_prefill_select::radix_segmented(all_eq, past, context, 8, mx::uint16);
        auto seg_u32 = glm_prefill_select::radix_segmented(all_eq, past, context, 8, mx::uint32);
        assert(glm_g6::same_bits(ref, seg_u16));
        assert(glm_g6::same_bits(ref, seg_u32));
    }
}
}  // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    mx::config::ScopedUpdate precision(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    std::mt19937 rng(8765);
    for (int initial : {511, 2048, 16384, 49933}) {
        check_pool(initial, rng);
    }
    check_prefill_radix_v2(rng);
    std::cout << "GLM pool dots, scores and chosen indices match stock MLX bitwise\n";
}
