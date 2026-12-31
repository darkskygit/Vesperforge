#include "glm_cohort_prefill.hpp"
#include "mlx/config.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace vf;
using Clock = std::chrono::steady_clock;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Run>
double median_ms(Run run) {
    std::vector<double> times;
    for (int i = -2; i < 9; ++i) {
        const auto start = Clock::now();
        run();
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (i >= 0) times.push_back(elapsed);
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

Array selector_test_scores(int rows, int pools, int past, bool ties) {
    namespace sel = glm_prefill_select;
    auto end = mx::arange(past + 1, past + rows + 1, mx::int32);
    auto pool = mx::arange(pools, mx::int32);
    auto visible = pool < mx::expand_dims(mx::floor_divide(end, Array(sel::width)), 1);
    auto data = ties ? mx::zeros({rows, pools}, mx::bfloat16) :
        mx::astype(mx::random::uniform(-20.f, 3.f, {rows, pools}, mx::float32,
                                      mx::random::key(19)), mx::bfloat16);
    return mx::where(visible, data, Array(std::numeric_limits<float>::infinity(), mx::bfloat16));
}

void test_selector() {
    namespace sel = glm_prefill_select;
    check(sel::probe(), "B1 selector live probe disagrees with stock");
    for (const auto& shape : {std::array{8, 512, 0}, std::array{8, 512, 2043},
                              std::array{8, 40000, 159990}, std::array{8, 40003, 159997},
                              std::array{8, 65536, 262136}, std::array{2048, 512, 0},
                              std::array{1024, 50000, 198976}, std::array{1024, 50003, 198988}}) {
        const auto [rows, pools, past] = shape;
        for (bool ties : {false, true}) {
            auto data = selector_test_scores(rows, pools, past, ties);
            mx::eval(data);
            const int context = past + rows;
            auto candidate = sel::try_select(data, past, rows, pools, sel::width, sel::budget, context);
            check(candidate.has_value(), "B1 selector rejected a supported shape");
            auto ref = sel::stock(data, past, context);
            auto differences = mx::sum(mx::astype(*candidate != ref, mx::int32)).item<int>();
            std::cout << "B1 rows=" << rows << " pools=" << pools << " ties=" << ties
                      << " differences=" << differences;
            if (pools == 50000) {
                const double stock_ms = median_ms([&] { mx::eval(sel::stock(data, past, context)); });
                const double fast_ms = median_ms([&] { mx::eval(sel::radix(data, past, context)); });
                std::cout << " stock_ms=" << stock_ms << " radix_ms=" << fast_ms;
            }
            std::cout << std::endl;
            check(differences == 0, "B1 selected token indices differ");
        }
    }
    setenv("VESPERFORGE_GLM_PREFILL_FAST_SELECT", "0", 1);
    auto data = selector_test_scores(8, 512, 2048, false);
    check(!sel::try_select(data, 2048, 8, 512, 4, 512, 2056), "B1 opt-out ignored");
    unsetenv("VESPERFORGE_GLM_PREFILL_FAST_SELECT");
}
void check_selector_bits(const std::vector<uint16_t>& scores, int rows, int pools,
                         int past, int offset) {
    namespace sel = glm_prefill_select;
    const int count = rows * pools;
    std::vector<uint16_t> storage(offset, 0x7fc0);
    storage.insert(storage.end(), scores.begin(), scores.end());
    auto raw = Array(storage.begin(), {count + offset}, mx::uint16);
    auto data = mx::reshape(mx::view(mx::slice(raw, {offset}, {count + offset}), mx::bfloat16),
                            {rows, pools});
    mx::eval(data);
    check(data.offset() == offset * static_cast<int>(sizeof(uint16_t)),
          "Selector fixture lost its byte offset");

    const int context = past + rows;
    auto output = sel::try_select(data, past, rows, pools, sel::width, sel::budget, context);
    check(output.has_value(), "Selector rejected raw BF16 fixture");
    mx::eval(*output);
    const auto* actual = output->data<int32_t>();
    for (int row = 0; row < rows; ++row) {
        const int end = past + row + 1;
        const int visible = std::min(end / sel::width, pools);
        const int top = std::min(visible, sel::budget);
        const auto score = [&](int pool) {
            return std::bit_cast<float>(uint32_t{scores[row * pools + pool]} << 16);
        };
        std::vector<int> ids(visible);
        std::iota(ids.begin(), ids.end(), 0);
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) {
            const float left = score(a), right = score(b);
            return !std::isnan(left) && (std::isnan(right) || left < right);
        });
        ids.resize(top);
        std::sort(ids.begin(), ids.end());
        for (int slot = 0; slot < sel::budget * sel::width; ++slot) {
            const int rank = slot / sel::width;
            const int expected = rank < top ? ids[rank] * sel::width + slot % sel::width : -1;
            check(actual[row * sel::output_width + slot] == expected,
                  "Selector pool differs from stable BF16 order");
        }
        for (int tail = 0; tail < sel::width - 1; ++tail) {
            const int token = end / sel::width * sel::width + tail;
            check(actual[(row + 1) * sel::output_width - (sel::width - 1) + tail] ==
                      (token < end ? token : -1),
                  "Selector partial pool differs at the visibility boundary");
        }
    }
}

void test_selector_boundaries() {
    constexpr int pools = 4099, rows = 3;
    constexpr int past = 4 * (pools - 1) - 1;
    std::vector<uint16_t> scores(rows * pools, 0x3f80);
    // The cutoff bucket contains exactly 3072 then 3073 signed zeros.
    // Strict negative infinity near the end cannot be lost to tie truncation.
    for (int row = 0; row < 2; ++row) {
        for (int id = 0; id < 3072 + row; ++id) {
            scores[row * pools + id] = id % 2 == 0 ? 0x0000 : 0x8000;
        }
        scores[row * pools + pools - 2] = 0xff80;
        scores[row * pools + pools - 1] = 0xff80;
    }
    // The cutoff is NaN in the next row. Distinct NaN payloads must tie.
    constexpr std::array<uint16_t, 8> special{
        0x7fc0, 0xffc1, 0x0000, 0x8000, 0x7f80, 0xff80, 0x0001, 0x8001,
    };
    for (int id = 0; id < pools; ++id) {
        scores[2 * pools + id] = id < 48 ? special[id % special.size()]
                                       : special[id % 2];
    }
    for (int offset : {1, 2}) check_selector_bits(scores, rows, pools, past, offset);

    constexpr int edge_rows = 12, edge_pools = 517;
    std::vector<uint16_t> edge(edge_rows * edge_pools);
    for (int row = 0; row < edge_rows; ++row) {
        for (int id = 0; id < edge_pools; ++id) {
            edge[row * edge_pools + id] = special[(id + row) % special.size()];
        }
    }
    // Four rows at each complete-pool count, with every partial tail length.
    check_selector_bits(edge, edge_rows, edge_pools, 4 * 511 - 1, 1);
}

Array random_array(const mx::Shape& shape, int seed, mx::Dtype dtype = mx::bfloat16,
                   float scale = 1.f) {
    return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed)),
                      dtype);
}

int count_differences(const Array& a, const Array& b) {
    const auto bits = a.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return mx::sum(mx::astype(mx::view(a, bits) != mx::view(b, bits), mx::int32)).item<int>();
}

void test_selector_entry() {
    using namespace glm53;
    constexpr int rows = 1024, pools = 50000;
    constexpr int context = pools * pool_width, past = context - rows;
    auto query = random_array({rows, index_heads, index_dim}, 1);
    auto weights = random_array({rows, index_heads}, 2);
    auto bank = random_array({pools, index_dim}, 3);
    mx::eval(query, weights, bank);
    const auto run = [&] { return select_long_nax(query, weights, bank, past, context); };
    setenv("VESPERFORGE_GLM_PREFILL_FAST_SELECT", "0", 1);
    auto expected = run();
    mx::eval(expected);
    const double stock_ms = median_ms([&] { mx::eval(run()); });
    unsetenv("VESPERFORGE_GLM_PREFILL_FAST_SELECT");
    auto actual = run();
    const int differences = count_differences(actual, expected);
    const double fast_ms = median_ms([&] { mx::eval(run()); });
    std::cout << "B1 select_long_nax rows=" << rows << " pools=" << pools
              << " differences=" << differences << " stock_ms=" << stock_ms
              << " radix_ms=" << fast_ms << std::endl;
    check(differences == 0, "B1 select_long_nax entry changed");

    for (const int test_pools : {16384, 50000, 50003}) {
        const int test_ctx = test_pools * pool_width;
        const int test_past = test_ctx - rows;
        auto tq = random_array({rows, index_heads, index_dim}, 10 + test_pools);
        auto tw = random_array({rows, index_heads}, 20 + test_pools);
        auto tb = random_array({test_pools, index_dim}, 30 + test_pools);
        mx::eval(tq, tw, tb);
        setenv("VESPERFORGE_GLM_INDEXER_STAGED_K", "0", 1);
        auto ref_scores = glm_sparse_nax::long_negative_scores(tq, tw, tb, test_past, pool_width, 0);
        unsetenv("VESPERFORGE_GLM_INDEXER_STAGED_K");
        auto staged_scores = glm_sparse_nax::long_negative_scores(tq, tw, tb, test_past, pool_width, 0);
        const int score_diff = count_differences(staged_scores, ref_scores);
        std::cout << "B1 indexer_staged_k pools=" << test_pools << " differences=" << score_diff;
        if (test_pools == 50000 || test_pools == 16384) {
            setenv("VESPERFORGE_GLM_INDEXER_STAGED_K", "0", 1);
            const double unstaged_ms = median_ms([&] {
                mx::eval(glm_sparse_nax::long_negative_scores(tq, tw, tb, test_past, pool_width, 0));
            });
            unsetenv("VESPERFORGE_GLM_INDEXER_STAGED_K");
            const double staged_ms = median_ms([&] {
                mx::eval(glm_sparse_nax::long_negative_scores(tq, tw, tb, test_past, pool_width, 0));
            });
            std::cout << " unstaged_ms=" << unstaged_ms << " staged_ms=" << staged_ms;
        }
        std::cout << std::endl;
        check(score_diff == 0, "B1 staged K indexer differs from stock");
    }
}

void test_long_selector_tiles() {
    using namespace glm53;
    constexpr int pools = 4096, capacity_pools = 262144;
    constexpr int past = 11000, max_rows = 200;
    constexpr int poison_start = 3072;
    auto offset_by_four_bytes = [](const Array& input) {
        const int count = static_cast<int>(input.size());
        auto padded = mx::concatenate({mx::zeros({2}, input.dtype()), mx::reshape(input, {count})});
        auto result = mx::reshape(mx::slice(padded, {2}, {count + 2}), input.shape());
        mx::eval(result);
        check(result.offset() == 4, "Long selector fixture lost its four-byte offset");
        return result;
    };
    const auto query = offset_by_four_bytes(random_array({max_rows, index_heads, index_dim}, 31));
    const auto weights = offset_by_four_bytes(random_array({max_rows, index_heads}, 32));
    const auto clean_bank = random_array({pools, index_dim}, 33);
    const auto bank = offset_by_four_bytes(mx::concatenate({
        mx::slice(clean_bank, {0, 0}, {poison_start, index_dim}),
        mx::full({512, index_dim}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16),
        mx::full({512, index_dim}, std::numeric_limits<float>::infinity(), mx::bfloat16),
    }, 0));

    // With this bucket the FP32 score buffer reaches exactly 128 MiB at 128 rows.
    for (const auto [rows, launches] : {std::pair{127, 1}, std::pair{128, 1},
                                       std::pair{129, 3}, std::pair{130, 3},
                                       std::pair{192, 3}, std::pair{200, 4}}) {
        const auto q = mx::slice(query, {0, 0, 0}, {rows, index_heads, index_dim});
        const auto w = mx::slice(weights, {0, 0}, {rows, index_heads});
        const int context = past + rows;
        auto calls = glm_prefill_select::calls;
        setenv("VESPERFORGE_GLM_LONG_SELECT_TILE", "0", 1);
        const auto baseline = select_long_nax(q, w, bank, past, context, capacity_pools);
        unsetenv("VESPERFORGE_GLM_LONG_SELECT_TILE");
        check(glm_prefill_select::calls - calls == 1, "Long selector opt-out did not use one launch");
        mx::eval(baseline);
        calls = glm_prefill_select::calls;
        const auto tiled = select_long_nax(q, w, bank, past, context, capacity_pools);
        check(glm_prefill_select::calls - calls == static_cast<uint64_t>(launches),
              "Long selector chose the wrong number of tiles");
        check(count_differences(tiled, baseline) == 0, "Long selector tiling changed token IDs");
        if (rows == max_rows) {
            const auto clean = select_long_nax(q, w, clean_bank, past, context, capacity_pools);
            check(count_differences(tiled, clean) == 0, "Long selector read a masked NaN or infinity");
            const auto limits = mx::expand_dims(mx::arange(past, context, mx::int32), 1);
            check(mx::all(tiled <= limits).item<bool>(), "Long selector emitted a future token");
        }
    }

    const auto empty = select_long_nax(mx::zeros({0, index_heads, index_dim}, mx::bfloat16),
                                       mx::zeros({0, index_heads}, mx::bfloat16),
                                       bank, past, past, capacity_pools);
    mx::eval(empty);
    check(empty.shape() == mx::Shape{0, glm_prefill_select::output_width} && empty.dtype() == mx::int32,
          "Long selector returned the wrong empty shape or dtype");
}

void check_selector_f32_bits(const std::vector<uint32_t>& score_bits, int rows, int pools,
                             int past, int elem_offset, bool check_segmented,
                             bool check_stock = true) {
    namespace sel = glm_prefill_select;
    const int count = rows * pools;
    std::vector<uint32_t> storage(static_cast<size_t>(elem_offset), 0x7fc00000u);
    storage.insert(storage.end(), score_bits.begin(), score_bits.end());
    auto raw = Array(storage.begin(), {count + elem_offset}, mx::uint32);
    auto data = mx::reshape(
        mx::view(mx::slice(raw, {elem_offset}, {count + elem_offset}), mx::float32),
        {rows, pools});
    mx::eval(data);
    check(data.offset() == elem_offset * static_cast<int>(sizeof(uint32_t)),
          "FP32 selector fixture lost its byte offset");

    const int context = past + rows;
    auto output = sel::try_select(data, past, rows, pools, sel::width, sel::budget, context);
    check(output.has_value(), "Selector rejected raw FP32 fixture");
    auto wide_uniform = sel::radix_wide(data, past, context, false);
    auto wide_refined = sel::radix_wide(data, past, context, true);
    mx::eval(*output, wide_uniform, wide_refined);
    check(count_differences(wide_uniform, *output) == 0, "FP32 wide uniform differs from try_select");
    check(count_differences(wide_refined, *output) == 0, "FP32 wide refined differs from try_select");
    if (check_stock) {
        auto stock_ref = sel::stock(data, past, context);
        mx::eval(stock_ref);
        check(count_differences(*output, stock_ref) == 0, "FP32 try_select differs from stock");
    }
    if (check_segmented) {
        const int segs = sel::seg_count_for(rows);
        auto seg_uniform = sel::radix_segmented(data, past, context, segs, std::nullopt, false);
        auto seg_refined = sel::radix_segmented(data, past, context, segs, std::nullopt, true);
        mx::eval(seg_uniform, seg_refined);
        check(count_differences(seg_uniform, *output) == 0,
              "FP32 segmented uniform differs from try_select");
        check(count_differences(seg_refined, *output) == 0,
              "FP32 segmented refined differs from try_select");
    }

    const auto* actual = output->data<int32_t>();
    for (int row = 0; row < rows; ++row) {
        const int end = past + row + 1;
        const int visible = std::min(end / sel::width, pools);
        const int top = std::min(visible, sel::budget);
        const auto score = [&](int pool) {
            return std::bit_cast<float>(score_bits[static_cast<size_t>(row) * pools + pool]);
        };
        std::vector<int> ids(static_cast<size_t>(visible));
        std::iota(ids.begin(), ids.end(), 0);
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) {
            const float left = score(a), right = score(b);
            return !std::isnan(left) && (std::isnan(right) || left < right);
        });
        ids.resize(static_cast<size_t>(top));
        std::sort(ids.begin(), ids.end());
        for (int slot = 0; slot < sel::budget * sel::width; ++slot) {
            const int rank = slot / sel::width;
            const int expected = rank < top ? ids[static_cast<size_t>(rank)] * sel::width +
                                                  slot % sel::width
                                            : -1;
            check(actual[row * sel::output_width + slot] == expected,
                  "FP32 selector pool differs from exact CPU FP32 order");
        }
        for (int tail = 0; tail < sel::width - 1; ++tail) {
            const int token = (end / sel::width) * sel::width + tail;
            check(actual[(row + 1) * sel::output_width - (sel::width - 1) + tail] ==
                      (token < end ? token : -1),
                  "FP32 selector partial tail differs at visibility boundary");
        }
    }
}

void test_selector_fp32_precision() {
    using namespace glm53;
    namespace sel = glm_prefill_select;

    // 1. 16,384 pools covering BF16-colliding boundary, overflow inside one BF16 bucket,
    //    signed zeros, subnormals, +Inf masking, and distinct NaN payloads.
    {
        constexpr int pools = 16384;
        constexpr int rows = 4;
        constexpr int past = pools * pool_width - rows;
        std::vector<uint32_t> bits(static_cast<size_t>(rows) * pools, 0xbf800000u);

        // Row 0: 256 strict winners (-9.0f), 1,024 boundary pools that all round to -8.0f in BF16
        // (0xc100xxxx) with higher pool IDs strictly more negative in FP32.
        for (int p = 0; p < pools; ++p) {
            uint32_t u = 0xbf800000u; // -1.0f
            if (p < 256) {
                u = 0xc1100000u; // -9.0f
            } else if (p < 1280) {
                // Keep lower 16 bits in [0, 0x7fff] so round-to-nearest-even to BF16 gives -8.0f.
                u = 0xc1000000u | static_cast<uint32_t>((p - 256) * 24);
            }
            bits[static_cast<size_t>(p)] = u;
        }
        // Row 1: overflow (> capture_cap) with all visible pools in one BF16 hi16 bucket
        // (0xc080xxxx) plus exact 32-bit FP32 ties at rank 512.
        for (int p = 0; p < pools; ++p) {
            const uint32_t step = static_cast<uint32_t>(p / 8); // groups of 8 exact FP32 ties
            bits[static_cast<size_t>(pools) + p] = 0xc0800000u | (step * 16u);
        }

        // Row 2: > 3,072 signed zeros at cutoff with -Inf, tiny normals, +Inf and NaNs.
        for (int p = 0; p < pools; ++p) {
            uint32_t u = 0x7f800000u; // +Inf
            if (p == pools - 2) {
                u = 0xff800000u; // -Inf
            } else if (p == pools - 3) {
                u = 0x80800000u; // -FLT_MIN
            } else if (p < 4096) {
                u = (p & 1) ? 0x80000000u : 0x00000000u; // -0.0f / +0.0f tie
            } else if (p < 5000) {
                u = 0x00800000u; // +FLT_MIN
            } else if (p < 6000) {
                u = (p & 1) ? 0x7fc00001u : 0xff800001u; // qNaN / sNaN
            }
            bits[2u * pools + p] = u;
        }

        // Row 3: all visible pools are distinct NaN payloads.
        constexpr std::array<uint32_t, 4> nans{
            0x7fc00000u, 0xffc00005u, 0x7f800001u, 0xff800009u,
        };
        for (int p = 0; p < pools; ++p) {
            bits[3u * pools + p] = nans[p % nans.size()];
        }

        // Mask future pools to +Inf just as long_negative_scores does.
        for (int r = 0; r < rows; ++r) {
            const int visible = std::min((past + r + 1) / pool_width, pools);
            for (int p = visible; p < pools; ++p) {
                bits[static_cast<size_t>(r) * pools + p] = 0x7f800000u;
            }
        }
        // Prove BF16 truncation collapses the boundary while FP32 separates it.
        {
            auto f32 = mx::view(Array(bits.data(), {1, pools}, mx::uint32), mx::float32);
            auto bf16 = mx::astype(f32, mx::bfloat16);
            auto got_f32 = sel::radix(f32, past, past + 1);
            auto got_bf16 = sel::radix(bf16, past, past + 1);
            check(count_differences(got_f32, got_bf16) > 0,
                  "BF16-colliding FP32 fixture did not separate BF16 from FP32");
        }

        check_selector_f32_bits(bits, rows, pools, past, 1, false);

        // Exact IEEE-754 subnormal ordering check against CPU stable sort (Metal argpartition
        // flushes FP32 subnormals to zero, whereas the integer key keeps exact IEEE-754 order).
        std::vector<uint32_t> sub_bits(static_cast<size_t>(pools), 0x00000001u);
        for (int p = 0; p < 4096; ++p) {
            sub_bits[static_cast<size_t>(p)] = (p & 1) ? 0x80000000u : 0x00000000u;
        }
        sub_bits[static_cast<size_t>(pools - 3)] = 0x80000001u;
        sub_bits[static_cast<size_t>(pools - 2)] = 0xff800000u;
        sub_bits[static_cast<size_t>(pools - 1)] = 0x7f800000u;
        check_selector_f32_bits(sub_bits, 1, pools, past, 1, false, false);
    }

    // 2. 65,536 pools exercising segmented FP32 capture and segmented FP32 overflow paths.
    {
        constexpr int pools = 65536;
        constexpr int rows = 4;
        constexpr int past = pools * pool_width - rows;
        std::vector<uint32_t> bits(static_cast<size_t>(rows) * pools, 0xbf800000u);

        // Row 0: BF16-colliding boundary within segmented capture budget.
        for (int p = 0; p < pools; ++p) {
            uint32_t u = 0xbf800000u;
            if (p < 300) {
                u = 0xc1200000u; // -10.0f
            } else if (p < 1800) {
                u = 0xc1000000u | static_cast<uint32_t>((p - 300) * 16);
            }
            bits[static_cast<size_t>(p)] = u;
        }
        // Row 1: 65,536 pools all in one BF16 bucket (segmented overflow with FP32 low-bit sort).
        for (int p = 0; p < pools; ++p) {
            const uint32_t step = static_cast<uint32_t>(p / 4);
            bits[static_cast<size_t>(pools) + p] = 0xc0800000u | (step * 2u);
        }
        // Row 2: all signed zeros (segmented overflow with exact 32-bit ties).
        for (int p = 0; p < pools; ++p) {
            bits[2u * pools + p] = (p & 1) ? 0x80000000u : 0x00000000u;
        }
        // Row 3: all distinct NaNs (segmented overflow in top bin).
        for (int p = 0; p < pools; ++p) {
            bits[3u * pools + p] = (p & 1) ? 0x7fc00000u : 0xff800007u;
        }
        for (int r = 0; r < rows; ++r) {
            const int visible = std::min((past + r + 1) / pool_width, pools);
            for (int p = visible; p < pools; ++p) {
                bits[static_cast<size_t>(r) * pools + p] = 0x7f800000u;
            }
        }

        check_selector_f32_bits(bits, rows, pools, past, 1, true);
    }

    // 3. End-to-end select_long_nax at 16,384 pools (single-tile and multi-tile) where head 1
    //    adds FP32 deltas smaller than half a BF16 ULP at 4.0f (0.015625f).
    if (mx::metal::is_nax_available()) {
        constexpr int pools = 16384;
        constexpr int rows = 16;
        constexpr int past = pools * pool_width - rows;
        constexpr int context = pools * pool_width;

        std::vector<float> q_host(static_cast<size_t>(rows) * index_heads * index_dim, 0.f);
        std::vector<float> w_host(static_cast<size_t>(rows) * index_heads, 0.f);
        std::vector<float> k_host(static_cast<size_t>(pools) * index_dim, 0.f);
        for (int r = 0; r < rows; ++r) {
            q_host[(static_cast<size_t>(r) * index_heads + 0) * index_dim + 0] = 1.f;
            q_host[(static_cast<size_t>(r) * index_heads + 1) * index_dim + 1] = 1.f;
            w_host[static_cast<size_t>(r) * index_heads + 0] = 1.f;
            w_host[static_cast<size_t>(r) * index_heads + 1] = 1.f / 2048.f;
        }
        for (int p = 0; p < pools; ++p) {
            if (p < 256) {
                k_host[static_cast<size_t>(p) * index_dim + 0] = 8.f;
            } else if (p < 1536) {
                k_host[static_cast<size_t>(p) * index_dim + 0] = 4.f;
                // Contributes 0.000122f .. 0.0078125f, all below half a BF16 ULP at 4.0f.
                k_host[static_cast<size_t>(p) * index_dim + 1] =
                    static_cast<float>((p - 256) / 8 + 1) * 0.125f;
            } else {
                k_host[static_cast<size_t>(p) * index_dim + 0] = 1.f;
            }
        }
        auto q = mx::astype(Array(q_host.begin(), {rows, index_heads, index_dim}, mx::float32),
                            mx::bfloat16);
        auto w = mx::astype(Array(w_host.begin(), {rows, index_heads}, mx::float32), mx::bfloat16);
        auto bank = mx::astype(Array(k_host.begin(), {pools, index_dim}, mx::float32), mx::bfloat16);
        mx::eval(q, w, bank);

        auto scores = glm_sparse_nax::long_negative_scores(q, w, bank, past, pool_width, 0);
        mx::eval(scores);
        check(scores.dtype() == mx::float32, "long_negative_scores must output FP32");

        auto got = select_long_nax(q, w, bank, past, context);
        mx::eval(got);
        const auto* got_ptr = got.data<int32_t>();
        const auto* score_ptr = scores.data<float>();
        for (int row = 0; row < rows; ++row) {
            const int end = past + row + 1;
            const int visible = std::min(end / pool_width, pools);
            std::vector<int> ids(static_cast<size_t>(visible));
            std::iota(ids.begin(), ids.end(), 0);
            std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) {
                const float la = score_ptr[static_cast<size_t>(row) * pools + a];
                const float lb = score_ptr[static_cast<size_t>(row) * pools + b];
                return !std::isnan(la) && (std::isnan(lb) || la < lb);
            });
            ids.resize(pool_budget);
            std::sort(ids.begin(), ids.end());
            // Verify high-ID pools 1280..1535 beat BF16-collapsed 256..511.
            for (int i = 0; i < 256; ++i) {
                check(ids[static_cast<size_t>(i)] == i, "Strict winner pool missing");
                check(ids[static_cast<size_t>(256 + i)] == 1280 + i,
                      "FP32 boundary pool was collapsed by BF16 truncation");
            }
            for (int slot = 0; slot < pool_budget * pool_width; ++slot) {
                const int expected = ids[static_cast<size_t>(slot / pool_width)] * pool_width +
                                     slot % pool_width;
                check(got_ptr[row * sel::output_width + slot] == expected,
                      "select_long_nax pool differs from exact CPU FP32 order");
            }
        }

        // Multi-tile select_long_nax with forced tiling (capacity_pools = 262,144, rows = 192 -> 3 tiles).
        auto q_tile = mx::repeat(q, 12, 0);
        auto w_tile = mx::repeat(w, 12, 0);
        constexpr int tile_rows = rows * 12;
        constexpr int tile_past = pools * pool_width - tile_rows;
        mx::eval(q_tile, w_tile);
        const auto calls_before = sel::calls;
        auto tiled_ids = select_long_nax(q_tile, w_tile, bank, tile_past, context, 262144);
        check(sel::calls - calls_before == 3, "FP32 multi-tile select_long_nax wrong launch count");
        setenv("VESPERFORGE_GLM_PREFILL_FAST_SELECT", "0", 1);
        auto tiled_stock = select_long_nax(q_tile, w_tile, bank, tile_past, context, 262144);
        unsetenv("VESPERFORGE_GLM_PREFILL_FAST_SELECT");
        mx::eval(tiled_ids, tiled_stock);
        check(count_differences(tiled_ids, tiled_stock) == 0,
              "FP32 multi-tile select_long_nax differs from stock FP32 argpartition");
    }
    std::cout << "B1 FP32 precision, BF16-collapse separation, overflow and NAX end-to-end OK"
              << std::endl;
}

void test_pipeline() {
    constexpr int layers = 45;
    auto seed = random_array({512, 512}, 20);
    auto weight = random_array({512, 512}, 21, mx::bfloat16, 0.03f);
    mx::eval(seed, weight);
    const auto run = [&](bool rolling) {
        glm53::cohort::LayerPipeline pipeline(true, rolling, 2);
        auto x = seed;
        std::vector<Array> caches;
        caches.reserve(layers + 1);
        for (int i = 0; i < layers; ++i) {
            x = mx::tanh(mx::matmul(x, weight) + seed);
            auto cache = mx::sum(mx::astype(x, mx::float32), 1);
            caches.push_back(cache);
            pipeline.roots().push_back(cache);
            pipeline.roots().push_back(x);
            pipeline.submit(i, i + 1 == layers);
        }
        pipeline.finish();
        caches.push_back(x);
        return caches;
    };
    glm_schedule::counts = {};
    auto expected = run(false);
    const auto paired = glm_schedule::counts;
    glm_schedule::counts = {};
    auto actual = run(true);
    const auto rolling = glm_schedule::counts;
    check(paired.layer_async == 22 && paired.layer_sync == 23 &&
          rolling.layer_async == 45 && rolling.layer_sync == 45, "B2 wrong submission/drain count");
    int differences = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        differences += count_differences(actual[i], expected[i]);
    }
    const double stock_ms = median_ms([&] { run(false); });
    const double fast_ms = median_ms([&] { run(true); });
    std::cout << "B2 synthetic 45 layers differences=" << differences
              << " paired_ms=" << stock_ms << " rolling_ms=" << fast_ms << std::endl;
    check(differences == 0, "B2 output or cache root changed");
}

void test_kda() {
    using namespace glm_kda_prefill;
    constexpr int rows = 1024;
    const std::array<Array, 3> qkv{
        random_array({rows, width}, 31), random_array({rows, width}, 32),
        random_array({rows, width}, 33),
    };
    const auto forget = random_array({rows, width}, 34);
    const auto beta = random_array({rows, heads}, 35);
    const auto gate = random_array({rows, width}, 36);
    const auto weight = random_array({channels, 4, 1}, 37);
    const auto a_log = random_array({heads}, 38);
    const auto dt_bias = random_array({width}, 39);
    const auto norm = random_array({dim}, 40);
    const auto history = random_array({3, channels}, 41);
    const auto recurrent = random_array({heads, dim, dim}, 42, mx::float32, 0.01f);
    mx::eval(qkv[0], qkv[1], qkv[2], forget, beta, gate, weight, a_log, dt_bias, norm, history, recurrent);
    glm53::Parameters params;
    params.kda_prefill_prework = true;
    auto live = [&](const Array& combined, const Array& forget_rows, const Array& beta_rows,
                    const Array& gate_rows, const Array& state,
                    const std::optional<Array>& initial) {
        return glm53::kda_stock(params, {combined, forget_rows, beta_rows, gate_rows}, state,
                                weight, a_log, dt_bias, norm, initial, mx::bfloat16, nullptr);
    };
    const auto& execution = plan(weight, a_log, dt_bias, norm, live);
    check(execution.enabled && execution.split_prework, "B3 live KDA probe failed");
    for (const auto& lanes : {std::vector<Lane>{{history, recurrent, 0, rows}},
                             std::vector<Lane>{{history, recurrent, 0, 260}, {{}, {}, 260, 251},
                                               {{}, recurrent, 511, 257}, {history, {}, 768, 256}}}) {
        auto stock = [&] {
            auto packed = mx::concatenate({qkv[0], qkv[1], qkv[2]}, 1);
            return advance(packed, forget, beta, gate, weight, a_log, dt_bias, norm, lanes, execution);
        };
        auto split = [&] {
            return run_cohort_qkv(qkv, forget, beta, gate, weight, a_log, dt_bias, norm, lanes, execution);
        };
        auto evaluate = [](const Advanced& a) {
            std::vector<Array> roots{a.mixed};
            roots.insert(roots.end(), a.conv.begin(), a.conv.end());
            roots.insert(roots.end(), a.recurrent.begin(), a.recurrent.end());
            mx::eval(roots);
        };
        auto expected = stock();
        auto actual = split();
        int differences = count_differences(actual.mixed, expected.mixed);
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            differences += count_differences(actual.conv[i], expected.conv[i]);
            differences += count_differences(actual.recurrent[i], expected.recurrent[i]);
        }
        const double stock_ms = median_ms([&] { evaluate(stock()); });
        const double fast_ms = median_ms([&] { evaluate(split()); });
        std::cout << "B3 rows=" << rows << " lanes=" << lanes.size() << " differences=" << differences
                  << " packed_ms=" << stock_ms << " split_ms=" << fast_ms << std::endl;
        check(differences == 0, "B3 output, convolution tail or recurrent cache changed");
    }
}

void test_hc() {
    using namespace glm_hc_prefill;
    Weights weights;
    const std::string prefix = "hc_";
    const auto fn = random_array({mixes, width}, 61, mx::float32, 0.03f);
    const auto norm = random_array({hidden}, 63, mx::bfloat16, 0.1f) + Array(1.f, mx::bfloat16);
    weights.tensors.emplace(prefix + "fn", fn);
    weights.tensors.emplace(prefix + "scale", mx::ones({3}, mx::float32));
    weights.tensors.emplace(prefix + "base", random_array({mixes}, 64, mx::float32, 0.03f));
    mx::eval(fn, norm, weights.get(prefix + "scale"), weights.get(prefix + "base"));
    for (int rows : {67, 1024, 2048, 4096}) {
        auto residual = random_array({rows, streams, hidden}, 62);
        mx::eval(residual);
        const auto baseline = [&] {
            auto x = mx::reshape(mx::astype(residual, mx::float32), {rows, width});
            return mx::matmul(mx::fast::rms_norm(x, std::nullopt, glm53::eps), mx::transpose(fn));
        };
        const auto stock = [&] { return mx::matmul(normalize(residual, glm53::eps), mx::transpose(fn)); };
        const auto tree = [&] { return stock_tree_scores(residual, fn, glm53::eps); };
        auto expected = baseline();
        mx::eval(expected);
        const int tree_diff = count_differences(tree(), expected);
        const double stock_ms = median_ms([&] { mx::eval(stock()); });
        const double tree_ms = median_ms([&] { mx::eval(tree()); });
        std::cout << "B4 rows=" << rows << " partitions=" << stock_tree_partitions(rows)
                  << " tree_differences=" << tree_diff
                  << " stock_ms=" << stock_ms << " tree_ms=" << tree_ms << std::endl;
        check(tree_diff == 0, "B4 exact FP32 mix scores changed");
        // Check the normal HC entry, including collapse and expansion.
        if (rows == 67) {
            auto before = glm53::prepare_hyper(weights, prefix, residual, norm, nullptr);
            auto expected_output = glm53::finish_hyper(before, before.branch, norm, nullptr);
            const auto output = glm53::hyper(weights, prefix, residual, norm, nullptr,
                                              [](const Array& x) { return x; });
            const int differences = count_differences(output, expected_output);
            std::cout << "B4 hyper entry tree_calls=" << counts.stock_tree
                      << " output_differences=" << differences << std::endl;
            check(counts.stock_tree > 0 && differences == 0, "B4 Auto HC route failed");
        }
    }
}

// Ragged cohort runs past 2,048 cached rows. A segment that the indexed NAX route takes
// (nine to 2,048 rows) may join a merged run, and its compact selector must accept the
// segment's shapes. A tail of one to eight rows keeps the whole run on the per-segment
// route, which never asks the NAX kernels for it.
void test_merged_rows() {
    using namespace glm53;
    using cohort::Span;
    constexpr int past = 4 * 1024;
    static_assert(past >= cohort::merged_mla_min_past);
    for (const int tail : {1, 7, 8, 9, 1024}) {
        const std::array<Span, 2> run{Span{0, 1024}, Span{1024, tail}};
        const bool nax_rows = tail >= glm_sparse_nax::min_queries;
        for (const bool long_route : {false, true}) {
            const bool merged = cohort::merged_mla_rows(past, run, long_route);
            const int pools = (past + 1024 + tail) / pool_width;
            const bool expected = nax_rows && (long_route || pools <= glm_sparse_nax::max_pools);
            std::cout << "B5 tail_rows=" << tail << " pools=" << pools << " long_route=" << long_route
                      << " merged=" << merged << std::endl;
            check(merged == expected, "B5 merged run admits a segment the NAX route refuses");
            // The compact selector also needs a NAX GPU, as merged_mla_supported does.
            if (merged && pools > glm_sparse_nax::max_pools && mx::metal::is_nax_available()) {
                auto query = random_array({tail, index_heads, index_dim}, 40 + tail);
                auto weights = random_array({tail, index_heads}, 50 + tail);
                auto bank = random_array({pools, index_dim}, 60 + tail);
                check(glm_sparse_nax::supports_long_selector(query, weights, bank),
                      "B5 merged segment refused by the compact selector");
            }
        }
        // One segment of the run starting past 2,048 rows with a short tail alone.
        const std::array<Span, 1> single{Span{0, tail}};
        check(cohort::merged_mla_rows(2048, single, true) == nax_rows,
              "B5 single segment route differs from the NAX row bound");
    }
}

void test_sparse_nax_plan_gate() {
    using namespace glm53;
    Parameters enabled;
    enabled.indexed_prefill = true;
    enabled.long_indexed_prefill = true;

    // Without a precision scope, direct native callers keep the parameter switches.
    check(sparse_nax_plan_allowed(), "sparse_nax_plan_allowed must default true without a scope");
    check(sparse_nax_prefill_enabled(enabled), "sparse_nax_prefill_enabled must honor params without a scope");
    check(long_sparse_nax_prefill_enabled(enabled), "long_sparse_nax_prefill_enabled must honor params without a scope");

    // Decode phase never enables the prefill-only sparse NAX bit.
    {
        precision::Context decode_ctx;
        decode_ctx.plan = precision::c_glm_sparse_nax;
        decode_ctx.phase = precision::Phase::decode;
        precision::Scope scope(decode_ctx);
        check(!sparse_nax_plan_allowed(), "decode phase must block sparse NAX prefill");
        check(!sparse_nax_prefill_enabled(enabled), "decode phase must disable sparse_nax_prefill_enabled");
        check(!long_sparse_nax_prefill_enabled(enabled), "decode phase must disable long_sparse_nax_prefill_enabled");
    }

    // Same-model per-session isolation for both short bank (pools <= 512) and long bank (pools > 512).
    const std::string p = layer_name(3) + ".self_attn.";
    const std::string idx = p + "indexer";
    Weights w;
    w.tensors.emplace(idx + ".k_norm.weight", mx::ones({index_dim}, mx::bfloat16));
    w.tensors.emplace(idx + ".k_norm.bias", mx::zeros({index_dim}, mx::bfloat16));
    w.tensors.emplace(idx + ".index_kpool_compress_ape", random_array({pool_width, index_dim}, 701, mx::bfloat16, 0.05f));
    mx::eval(w.get(idx + ".k_norm.weight"), w.get(idx + ".k_norm.bias"), w.get(idx + ".index_kpool_compress_ape"));

    struct BankCase {
        int past;
        int rows;
        bool expect_long;
    };
    for (const BankCase c : {BankCase{2035, 16, false}, BankCase{2048, 64, true}}) {
        auto warm_latent = random_array({c.past, rank}, 710 + c.past, mx::bfloat16, 0.25f);
        auto warm_keys = random_array({c.past, index_dim}, 720 + c.past, mx::bfloat16, 0.25f);
        auto warm_gate = random_array({c.past, index_dim}, 730 + c.past, mx::bfloat16, 0.25f);
        auto embedded = random_array({heads, c.rows, rank}, 740 + c.past, mx::bfloat16, 0.25f);
        auto latent_rows = random_array({c.rows, rank}, 750 + c.past, mx::bfloat16, 0.25f);
        auto pool_keys = random_array({c.rows, index_dim}, 760 + c.past, mx::bfloat16, 0.25f);
        auto pool_gate = random_array({c.rows, index_dim}, 770 + c.past, mx::bfloat16, 0.25f);
        auto index_q = random_array({c.rows, index_heads, index_dim}, 780 + c.past, mx::bfloat16, 0.25f);
        auto index_w = random_array({c.rows, index_heads}, 790 + c.past, mx::bfloat16, 0.1f);
        mx::eval(warm_latent, warm_keys, warm_gate, embedded, latent_rows, pool_keys, pool_gate, index_q, index_w);

        Cache base_cache;
        base_cache.latent.append(warm_latent);
        append_pools(w, idx, warm_keys, warm_gate, base_cache);
        std::vector<Array> warm_roots;
        retain_cache(base_cache, warm_roots, nullptr);
        mx::eval(warm_roots);

        auto indices = [&] { return std::pair{index_q, index_w}; };

        // Baseline with indexed_prefill=false.
        Cache ref_cache = base_cache;
        indexed_prefill_counts = {};
        long_indexed_prefill_counts = {};
        auto ref_out = mla_attention(w, false, p, embedded, latent_rows, pool_keys, pool_gate,
                                     ref_cache, false, 1, false, false, indices);
        mx::eval(ref_out);
        check(indexed_prefill_counts.layers == 0 && long_indexed_prefill_counts.layers == 0,
              "non-indexed baseline unexpectedly hit indexed_prefill");

        // Scope(exact, prefill) must stay 0-bit identical to baseline even when model params enable NAX.
        {
            precision::Context exact_ctx;
            exact_ctx.plan = precision::exact;
            exact_ctx.phase = precision::Phase::prefill;
            precision::Scope scope(exact_ctx);

            Cache exact_cache = base_cache;
            indexed_prefill_counts = {};
            long_indexed_prefill_counts = {};
            auto exact_out = mla_attention(w, long_sparse_nax_prefill_enabled(enabled), p, embedded,
                                           latent_rows, pool_keys, pool_gate, exact_cache, false, 1,
                                           sparse_nax_prefill_enabled(enabled), false, indices);
            mx::eval(exact_out);
            check(indexed_prefill_counts.layers == 0 && long_indexed_prefill_counts.layers == 0,
                  "exact prefill scope must not hit sparse NAX");
            check(count_differences(exact_out, ref_out) == 0,
                  "exact prefill scope diverged from non-indexed baseline");

            // Defense-in-depth inside mla_attention even if caller passes indexed=true directly.
            Cache depth_cache = base_cache;
            indexed_prefill_counts = {};
            long_indexed_prefill_counts = {};
            auto depth_out = mla_attention(w, true, p, embedded, latent_rows, pool_keys, pool_gate,
                                           depth_cache, false, 1, true, false, indices);
            mx::eval(depth_out);
            check(indexed_prefill_counts.layers == 0 && long_indexed_prefill_counts.layers == 0,
                  "mla_attention defense-in-depth must block sparse NAX under exact scope");
            check(count_differences(depth_out, ref_out) == 0,
                  "mla_attention defense-in-depth diverged from baseline");
        }

        // Scope(c_glm_sparse_nax, prefill) must hit sparse NAX on NAX GPUs.
        {
            precision::Context nax_ctx;
            nax_ctx.plan = precision::c_glm_sparse_nax;
            nax_ctx.phase = precision::Phase::prefill;
            precision::Scope scope(nax_ctx);

            Cache nax_cache = base_cache;
            indexed_prefill_counts = {};
            long_indexed_prefill_counts = {};
            auto nax_out = mla_attention(w, long_sparse_nax_prefill_enabled(enabled), p, embedded,
                                         latent_rows, pool_keys, pool_gate, nax_cache, false, 1,
                                         sparse_nax_prefill_enabled(enabled), false, indices);
            mx::eval(nax_out);
            if (mx::metal::is_nax_available()) {
                check(indexed_prefill_counts.layers == 1,
                      "c_glm_sparse_nax prefill scope did not hit indexed_prefill");
                check(long_indexed_prefill_counts.layers == (c.expect_long ? 1u : 0u),
                      "c_glm_sparse_nax prefill scope long_indexed_prefill count mismatch");
            }
        }
    }
    std::cout << "sparse_nax_plan short/long isolation, decode phase and no-scope OK" << std::endl;
}

void test_linked_mlx_version() {
    check(std::string_view(mx::version()) == "0.32.5",
          "MLX version changed. Revalidate the GLM hyperconnection NAX path.");
}

} // namespace

int main() {
    test_linked_mlx_version();
    mx::set_default_device(mx::Device::gpu);
    mx::config::ScopedUpdate precision(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    std::cout << std::fixed << std::setprecision(3)
              << "MLX version=" << mx::version() << " stock_nax=" << mx::metal::is_nax_available()
              << std::endl;
    for (const auto& [name, test] : {std::pair{"B1 scores", &test_selector},
                                    std::pair{"B1 boundaries", &test_selector_boundaries},
                                    std::pair{"B1 FP32 precision", &test_selector_fp32_precision},
                                    std::pair{"B1 NAX entry", &test_selector_entry},
                                    std::pair{"B1 NAX tiling", &test_long_selector_tiles},
                                    std::pair{"B2", &test_pipeline}, std::pair{"B3", &test_kda},
                                    std::pair{"B4", &test_hc},
                                    std::pair{"B5", &test_merged_rows},
                                    std::pair{"sparse_nax_plan", &test_sparse_nax_plan_gate}}) {
        mx::reset_peak_memory();
        test();
        mx::synchronize();
        std::cout << name << " peak_active_bytes=" << mx::get_peak_memory() << std::endl;
    }
}
