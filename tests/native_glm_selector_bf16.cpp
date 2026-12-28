#include "glm53.hpp"
#include "mlx/config.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <string>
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

void check_prefill_radix_refine_bin(std::mt19937& rng) {
    struct ScopedEnv {
        std::string key;
        std::optional<std::string> prev;
        ScopedEnv(const char* k, const char* v) : key(k) {
            if (const char* p = std::getenv(k)) prev = std::string(p);
            if (v) setenv(k, v, 1);
            else unsetenv(k);
        }
        ~ScopedEnv() {
            if (prev) setenv(key.c_str(), prev->c_str(), 1);
            else unsetenv(key.c_str());
        }
    };

    auto host_order_key = [](uint16_t bits) -> uint32_t {
        const uint32_t mag = bits & 0x7fffu;
        if (mag == 0u) return 0x8000u;
        if (mag > 0x7f80u) return 0xffffu;
        return (bits & 0x8000u) ? ((~uint32_t(bits)) & 0xffffu) : (uint32_t(bits) | 0x8000u);
    };
    auto host_hi_bin = [](uint32_t k) -> uint32_t {
        if (k < 0x3800u) return k >> 7u;
        if (k < 0x4400u) return 112u + ((k - 0x3800u) >> 1u);
        return 1648u + ((k - 0x4400u) >> 7u);
    };
    auto host_bf16_bits = [](float x) -> uint16_t {
        uint32_t u = 0u;
        std::memcpy(&u, &x, sizeof(u));
        return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
    };
    auto bits_from_order_key = [](uint32_t k) -> uint16_t {
        if (k < 0x8000u) return static_cast<uint16_t>((~k) & 0xffffu);
        if (k == 0x8000u) return 0x0000u;
        return static_cast<uint16_t>(k & 0x7fffu);
    };
    auto cutoff_candidates = [&](const std::vector<uint16_t>& row_bits, bool refined) -> uint32_t {
        std::array<uint32_t, 2048> hist{};
        for (uint16_t b : row_bits) {
            const uint32_t k = host_order_key(b);
            const uint32_t bin = refined ? host_hi_bin(k) : (k >> 5u);
            ++hist[bin];
        }
        uint32_t before = 0u;
        for (uint32_t c : hist) {
            if (before < uint32_t(pool_budget) && uint32_t(pool_budget) <= before + c) {
                return before + c;
            }
            before += c;
        }
        return before;
    };

    auto assert_refine_parity = [&](const Array& scores, int past, int context,
                                    bool check_segmented, bool check_stock = true) {
        const int rows = scores.shape(0);
        auto ref_stock = check_stock ? std::optional<Array>(glm_prefill_select::stock(scores, past, context))
                                     : std::nullopt;
        auto wide_old = glm_prefill_select::radix_wide(scores, past, context, false);
        auto wide_new = glm_prefill_select::radix_wide(scores, past, context, true);
        assert(glm_g6::same_bits(wide_old, wide_new));
        if (ref_stock) {
            assert(glm_g6::same_bits(*ref_stock, wide_new));
        }
        if (check_segmented) {
            for (const char* seg_mode : {"0", "1"}) {
                ScopedEnv sm("VESPERFORGE_GLM_PREFILL_RADIX_SEG_MODE", seg_mode);
                const int segs = glm_prefill_select::seg_count_for(rows);
                auto seg_old = glm_prefill_select::radix_segmented(
                    scores, past, context, segs, std::nullopt, false);
                auto seg_new = glm_prefill_select::radix_segmented(
                    scores, past, context, segs, std::nullopt, true);
                assert(glm_g6::same_bits(wide_old, seg_old));
                assert(glm_g6::same_bits(wide_old, seg_new));
            }
        }
    };

    // 0. Core-aware segmentation schedule check under SEG_MODE=0 and SEG_MODE=1.
    {
        ScopedEnv sm0("VESPERFORGE_GLM_PREFILL_RADIX_SEG_MODE", "0");
        assert(glm_prefill_select::seg_count_for(1) == 16);
        assert(glm_prefill_select::seg_count_for(2) == 16);
        assert(glm_prefill_select::seg_count_for(4) == 8);
        assert(glm_prefill_select::seg_count_for(8) == 4);
    }
    {
        ScopedEnv sm1("VESPERFORGE_GLM_PREFILL_RADIX_SEG_MODE", "1");
        assert(glm_prefill_select::seg_count_for(1) == 16);
        assert(glm_prefill_select::seg_count_for(4) == 16);
        assert(glm_prefill_select::seg_count_for(8) == 8);
    }

    // 1. Clustered negative score distributions at 200K (51,200 pools) and 1M (262,144 pools):
    //    verify old >> 5 overflows (> 3584 candidates) while refined stays inside capture (<= 3584).
    struct RangeSpec {
        float lo;
        float hi;
    };
    const std::array<RangeSpec, 3> ranges{{
        {-16.0f, -0.5f},
        {-1024.0f, -16.0f},
        {-0.1f, -0.01f},
    }};
    for (int pools : {51200, 262144}) {
        const int rows = 4;
        const int past = pools * pool_width - rows;
        const int context = pools * pool_width;
        for (const auto& rspec : ranges) {
            std::vector<uint16_t> bits(size_t(rows) * size_t(pools));
            const float split = rspec.lo + 0.15f * (rspec.hi - rspec.lo);
            std::uniform_real_distribution<float> spike_dist(rspec.lo, split);
            std::uniform_real_distribution<float> bulk_dist(split, rspec.hi);
            for (int r = 0; r < rows; ++r) {
                std::vector<uint16_t> row_bits(static_cast<size_t>(pools));
                for (int c = 0; c < pools; ++c) {
                    const float v = (c < 320) ? spike_dist(rng) : bulk_dist(rng);
                    row_bits[size_t(c)] = host_bf16_bits(v);
                }
                const uint32_t old_cands = cutoff_candidates(row_bits, false);
                const uint32_t ref_cands = cutoff_candidates(row_bits, true);
                assert(old_cands > 3584u);
                assert(ref_cands <= 3584u);
                std::memcpy(bits.data() + size_t(r) * size_t(pools), row_bits.data(),
                            size_t(pools) * sizeof(uint16_t));
            }
            auto scores = mask_future(bf16_from_bits(bits, {rows, pools}), past);
            assert_refine_parity(scores, past, context, pools >= glm_prefill_select::seg_min_pools,
                                 pools == 51200);
        }
    }

    // 2. Heavy ties, all-equal, all-NaN, +-0.0, +-inf covering both lo_bins==2 and lo_bins==128
    //    overflow fallback paths on wide and segmented kernels.
    {
        constexpr int pools = 65536;
        constexpr int rows = 8;
        const int past = pools * pool_width;
        const int context = pools * pool_width + rows;
        std::vector<uint16_t> bits(size_t(rows) * size_t(pools));
        for (int r = 0; r < rows; ++r) {
            uint16_t* row_p = bits.data() + size_t(r) * size_t(pools);
            if (r == 0) {
                // All equal inside refined band (lo_bins == 2 overflow).
                std::fill(row_p, row_p + pools, host_bf16_bits(-1.5f));
            } else if (r == 1) {
                // Heavy tie inside refined band (lo_bins == 2 overflow with strict hits before).
                for (int c = 0; c < pools; ++c) {
                    if (c % 257 == 0) row_p[c] = host_bf16_bits(-8.0f);
                    else if (c % 5 == 0) row_p[c] = host_bf16_bits(-1.5f);
                    else row_p[c] = host_bf16_bits(-0.25f);
                }
            } else if (r == 2) {
                // All -inf (bin 0, lo_bins == 128 overflow).
                std::fill(row_p, row_p + pools, uint16_t(0xff80u));
            } else if (r == 3) {
                // Signed zeros +-0.0 (bin >= 1648, lo_bins == 128 overflow).
                for (int c = 0; c < pools; ++c) {
                    row_p[c] = (c & 1) ? uint16_t(0x8000u) : uint16_t(0x0000u);
                }
            } else if (r == 4) {
                // All +inf (bin 2022, lo_bins == 128 overflow).
                std::fill(row_p, row_p + pools, uint16_t(0x7f80u));
            } else if (r == 5) {
                // Heavy tie in high coarse band (lo_bins == 128 overflow with strict hits).
                for (int c = 0; c < pools; ++c) {
                    if (c % 311 == 0) row_p[c] = host_bf16_bits(-2.0f);
                    else if (c % 3 == 0) row_p[c] = host_bf16_bits(2.0f);
                    else row_p[c] = host_bf16_bits(8.0f);
                }
            } else if (r == 6) {
                // All NaN mix (qNaN + sNaN, bin 2023, lo_bins == 128 overflow).
                for (int c = 0; c < pools; ++c) {
                    row_p[c] = (c % 2 == 0) ? uint16_t(0x7fc0u) : uint16_t(0xff81u);
                }
            } else {
                // All -1e6f (low coarse band bin < 112, lo_bins == 128 overflow).
                std::fill(row_p, row_p + pools, host_bf16_bits(-1.0e6f));
            }
        }
        auto scores = mask_future(bf16_from_bits(bits, {rows, pools}), past);
        assert_refine_parity(scores, past, context, true, true);
    }

    // 3. Exact boundary crossings around order_key 0x37FF/0x3800 and 0x43FF/0x4400.
    {
        constexpr int pools = 65536;
        constexpr int rows = 4;
        const int past = pools * pool_width - rows;
        const int context = pools * pool_width;
        std::vector<uint16_t> bits(size_t(rows) * size_t(pools));
        const std::array<uint32_t, 4> boundary_keys{0x37FFu, 0x3800u, 0x43FFu, 0x4400u};
        for (int r = 0; r < rows; ++r) {
            uint16_t* row_p = bits.data() + size_t(r) * size_t(pools);
            const uint32_t pivot = boundary_keys[size_t(r)];
            for (int c = 0; c < pools; ++c) {
                uint32_t k = pivot + 64u + uint32_t(c % 256);
                if (c % 211 == 0) {
                    k = pivot - 1u;
                } else if (c % 131 == 0) {
                    k = pivot;
                } else if (c % 97 == 0) {
                    k = pivot + 1u;
                }
                row_p[c] = bits_from_order_key(k);
            }
        }
        auto scores = mask_future(bf16_from_bits(bits, {rows, pools}), past);
        assert_refine_parity(scores, past, context, true, true);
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
    check_prefill_radix_refine_bin(rng);
    std::cout << "GLM pool dots, scores and chosen indices match stock MLX bitwise\n";
}
