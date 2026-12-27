// DeepSeek-V4.1 compact-cone fused radix select, 32-head NAX reduction, ratio-0 ragged verify
// cohort batching, and ratio-1 owner sibling stacking parity suite.
//
// Standalone build and run command (macOS Apple silicon with NAX, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     native/deepseek41.cpp tests/native_deepseek41_attention.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_deepseek41_attention
//   /tmp/native_deepseek41_attention               # parity and negative tests
//   /tmp/native_deepseek41_attention --bench-cone  # 512 x 16384 32L compact-cone 8-round ABBA

#include "deepseek41.hpp"
#include "deepseek41_attention.hpp"
#include "dsv41_indexer_cohort.hpp"
#include "deepseek41_fixture.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace vf;
using namespace vf::dsv41;

constexpr int kHeads = 32;
constexpr int kDim = 128;
constexpr int kGroup = 32;
constexpr int kBlock = 8;

void require_true(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "ASSERTION FAILED: %s\n", msg.c_str());
        throw std::runtime_error(msg);
    }
}

void set_env_flag(const char* name, const char* value) {
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
}

Array synth_array(const mx::Shape& shape, mx::Dtype dtype, uint32_t seed, float scale) {
    size_t n = 1;
    for (auto d : shape) n *= static_cast<size_t>(d);
    std::vector<float> vals(n);
    uint32_t x = seed;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        vals[i] = static_cast<float>(static_cast<int32_t>(x)) * (1.0f / 2147483648.0f) * scale;
    }
    Array f32(vals.begin(), shape, mx::float32);
    return dtype == mx::float32 ? f32 : mx::astype(f32, dtype);
}

Array synth_mask(int rows, int words, uint32_t seed) {
    std::vector<uint32_t> bits(static_cast<size_t>(rows) * static_cast<size_t>(words));
    uint32_t x = seed;
    for (auto& w : bits) {
        x = x * 1664525u + 1013904223u;
        w = x ^ (x >> 7);
    }
    return Array(bits.begin(), {rows, words}, mx::uint32);
}

Array synth_cone_blocks(int rows, int total_blocks, int count, uint32_t seed) {
    std::vector<int32_t> ids;
    ids.reserve(static_cast<size_t>(rows) * static_cast<size_t>(count));
    uint32_t x = seed;
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < count; ++j) {
            const int lo = static_cast<int>(static_cast<int64_t>(j) * total_blocks / count);
            const int hi = static_cast<int>(static_cast<int64_t>(j + 1) * total_blocks / count);
            x = x * 1664525u + 1013904223u;
            const int span = std::max(1, hi - lo);
            ids.push_back(lo + static_cast<int>((x >> 8) % static_cast<uint32_t>(span)));
        }
    }
    return Array(ids.begin(), {rows, count}, mx::int32);
}

void require_same(const Array& got, const Array& want, const std::string& label) {
    require_true(got.shape() == want.shape(), label + ": shape mismatch");
    require_true(got.dtype() == want.dtype(), label + ": dtype mismatch");
    if (got.size() == 0) return;
    auto g = mx::contiguous(got);
    auto w = mx::contiguous(want);
    auto diff = mx::not_equal(g, w);
    const int bad = mx::sum(mx::astype(diff, mx::int32)).item<int>();
    if (bad != 0) {
        auto first = mx::argmax(mx::reshape(diff, {-1})).item<uint32_t>();
        auto g_flat = mx::reshape(g, {-1});
        auto w_flat = mx::reshape(w, {-1});
        mx::eval(g_flat, w_flat);
        const int32_t gv = g_flat.data<int32_t>()[first];
        const int32_t wv = w_flat.data<int32_t>()[first];
        std::fprintf(stderr, "FAIL [%s]: %d mismatches, first flat index %u (got=%d want=%d)\n",
                     label.c_str(), bad, first, gv, wv);
        throw std::runtime_error(label + " diverged");
    }
}

Array run_cone(const char* nax_env, const char* fused_env, const Array& iq, const Array& iw,
               const Array& packed, const Array& blocks, const Array& mask,
               int start_pos, int ratio, int topk) {
    set_env_flag("VESPERFORGE_DSV41_INDEXER_NAX", nax_env);
    set_env_flag("VESPERFORGE_DSV41_FUSED_CONE_SELECT", fused_env);
    auto out = select_cone_index_gpu(iq, iw, packed, blocks, mask, start_pos, ratio, kGroup, topk);
    mx::eval(out);
    set_env_flag("VESPERFORGE_DSV41_INDEXER_NAX", nullptr);
    set_env_flag("VESPERFORGE_DSV41_FUSED_CONE_SELECT", nullptr);
    return out;
}

void test_edge_cases_and_nonfinite_isolation() {
    constexpr int visible = 16392;
    constexpr int total_blocks = (visible + kBlock - 1) / kBlock;
    constexpr int words = (total_blocks + 31) / 32;
    constexpr int num_blocks = 256;
    constexpr int topk = 512;
    auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({visible, kDim}, mx::bfloat16, 101u, 0.7f), kGroup);
    mx::eval(packed);

    // 1. All-equal tie-break: zero queries yield identical 0.0 scores for all valid columns.
    {
        constexpr int q_len = 8;
        auto iq = mx::zeros({q_len, kHeads, kDim}, mx::bfloat16);
        auto iw = mx::ones({q_len, kHeads}, mx::bfloat16);
        auto blocks = synth_cone_blocks(q_len, total_blocks, num_blocks, 202u);
        auto mask = mx::full({q_len, words}, 0xffffffffu, mx::uint32);
        mx::eval(iq, iw, blocks, mask);
        const int start_pos = visible - q_len;
        auto fused = run_cone(nullptr, nullptr, iq, iw, packed, blocks, mask, start_pos, 1, topk);
        auto stock_shortlist = run_cone(nullptr, "0", iq, iw, packed, blocks, mask, start_pos, 1, topk);
        auto stock_full = run_cone("0", nullptr, iq, iw, packed, blocks, mask, start_pos, 1, topk);
        require_same(fused, stock_shortlist, "tie-break vs stock shortlist");
        require_same(fused, stock_full, "tie-break vs full stock");
    }

    // 2. Partial valid (< k valid slots padded with -1) and negative block entries.
    {
        constexpr int q_len = 6;
        auto iq = synth_array({q_len, kHeads, kDim}, mx::bfloat16, 303u, 0.7f);
        auto iw = synth_array({q_len, kHeads}, mx::bfloat16, 304u, 0.7f);
        auto blocks_base = synth_cone_blocks(q_len, total_blocks, num_blocks, 305u);
        mx::eval(blocks_base);
        std::vector<int32_t> blk_data(blocks_base.data<int32_t>(),
                                      blocks_base.data<int32_t>() + blocks_base.size());
        for (int r = 0; r < q_len; ++r) {
            for (int j = 20; j < num_blocks; ++j) {
                if (r % 2 == 0) blk_data[static_cast<size_t>(r) * num_blocks + j] = -1;
            }
        }
        Array blocks(blk_data.begin(), {q_len, num_blocks}, mx::int32);
        std::vector<uint32_t> sparse_mask(static_cast<size_t>(q_len) * words, 0u);
        for (int r = 0; r < q_len; ++r) {
            sparse_mask[static_cast<size_t>(r) * words + 0] = 0x000000ffu;
            sparse_mask[static_cast<size_t>(r) * words + 1] = 0x0000000fu;
        }
        Array mask(sparse_mask.begin(), {q_len, words}, mx::uint32);
        mx::eval(iq, iw, blocks, mask);
        const int start_pos = visible - q_len;
        auto fused = run_cone(nullptr, nullptr, iq, iw, packed, blocks, mask, start_pos, 1, topk);
        auto stock_shortlist = run_cone(nullptr, "0", iq, iw, packed, blocks, mask, start_pos, 1, topk);
        auto stock_full = run_cone("0", nullptr, iq, iw, packed, blocks, mask, start_pos, 1, topk);
        require_same(fused, stock_shortlist, "partial-valid vs stock shortlist");
        require_same(fused, stock_full, "partial-valid vs full stock");
        const int neg_count = mx::sum(mx::astype(mx::equal(fused, Array(-1, mx::int32)), mx::int32)).item<int>();
        require_true(neg_count > 0, "partial-valid must contain -1 padding");
    }

    // 3. All-invalid (-1): zero mask and all -1 blocks.
    {
        constexpr int q_len = 4;
        auto iq = synth_array({q_len, kHeads, kDim}, mx::bfloat16, 401u, 0.7f);
        auto iw = synth_array({q_len, kHeads}, mx::bfloat16, 402u, 0.7f);
        auto blocks = mx::full({q_len, num_blocks}, -1, mx::int32);
        auto mask = mx::zeros({q_len, words}, mx::uint32);
        mx::eval(iq, iw, blocks, mask);
        const int start_pos = visible - q_len;
        auto fused = run_cone(nullptr, nullptr, iq, iw, packed, blocks, mask, start_pos, 1, topk);
        auto want = mx::full({q_len, topk}, -1, mx::int32);
        require_same(fused, want, "all-invalid must be all -1");
        auto stock_shortlist = run_cone(nullptr, "0", iq, iw, packed, blocks, mask, start_pos, 1, topk);
        require_same(fused, stock_shortlist, "all-invalid vs stock shortlist");
    }

    // 4. qNaN / +Inf / -Inf row isolation: non-finite rows must not corrupt finite neighbor rows.
    {
        constexpr int q_len = 8;
        auto iq = synth_array({q_len, kHeads, kDim}, mx::bfloat16, 501u, 0.7f);
        auto iw_clean = synth_array({q_len, kHeads}, mx::bfloat16, 502u, 0.7f);
        auto blocks = synth_cone_blocks(q_len, total_blocks, num_blocks, 503u);
        auto mask = synth_mask(q_len, words, 504u);
        mx::eval(iq, iw_clean, blocks, mask);

        auto iw_f32 = mx::astype(iw_clean, mx::float32);
        mx::eval(iw_f32);
        std::vector<float> iw_vals(iw_f32.data<float>(), iw_f32.data<float>() + iw_f32.size());
        const float inf = std::numeric_limits<float>::infinity();
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        // Poison rows 1 (qNaN), 3 (+Inf), 5 (-Inf); keep rows 0, 2, 4, 6, 7 finite.
        iw_vals[1 * kHeads + 0] = qnan;
        iw_vals[3 * kHeads + 0] = inf;
        iw_vals[5 * kHeads + 0] = -inf;
        auto iw_poison = mx::astype(Array(iw_vals.begin(), {q_len, kHeads}, mx::float32), mx::bfloat16);
        mx::eval(iw_poison);

        const int start_pos = visible - q_len;
        auto clean_out = run_cone(nullptr, nullptr, iq, iw_clean, packed, blocks, mask, start_pos, 1, topk);
        auto poison_fused = run_cone(nullptr, nullptr, iq, iw_poison, packed, blocks, mask, start_pos, 1, topk);
        auto poison_stock = run_cone(nullptr, "0", iq, iw_poison, packed, blocks, mask, start_pos, 1, topk);
        auto poison_full = run_cone("0", nullptr, iq, iw_poison, packed, blocks, mask, start_pos, 1, topk);
        require_same(poison_fused, poison_stock, "non-finite vs stock shortlist");
        require_same(poison_fused, poison_full, "non-finite vs full stock");
        for (int r : {0, 2, 4, 6, 7}) {
            auto got_r = mx::slice(poison_fused, {r, 0}, {r + 1, topk});
            auto want_r = mx::slice(clean_out, {r, 0}, {r + 1, topk});
            require_same(got_r, want_r, "finite neighbor row " + std::to_string(r) + " isolation");
        }
    }

    std::puts("PASS test_edge_cases_and_nonfinite_isolation");
}

void test_shape_grid_0ulp() {
    constexpr int visible = 16392;
    constexpr int total_blocks = (visible + kBlock - 1) / kBlock;
    constexpr int words = (total_blocks + 31) / 32;
    auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({visible, kDim}, mx::bfloat16, 701u, 0.7f), kGroup);
    mx::eval(packed);

    uint32_t seed = 801u;
    int checked = 0;
    for (const int q_len : {1, 2, 16, 33, 512}) {
        auto iq = synth_array({q_len, kHeads, kDim}, mx::bfloat16, seed, 0.7f);
        auto iw = synth_array({q_len, kHeads}, mx::bfloat16, seed + 1u, 0.7f);
        auto mask = synth_mask(q_len, words, seed + 2u);
        mx::eval(iq, iw, mask);
        const int start_pos = visible - q_len;
        for (const int num_blocks : {17, 256, 2048}) {
            auto blocks = synth_cone_blocks(q_len, total_blocks, num_blocks, seed + 3u);
            mx::eval(blocks);
            const std::vector<int> topks = num_blocks == 17 ? std::vector<int>{64, 2048} : std::vector<int>{2048};
            for (const int topk : topks) {
                const auto label = "grid q_len=" + std::to_string(q_len) +
                                   " num_blocks=" + std::to_string(num_blocks) +
                                   " topk=" + std::to_string(topk);
                auto fused = run_cone(nullptr, nullptr, iq, iw, packed, blocks, mask, start_pos, 1, topk);
                auto stock_shortlist = run_cone(nullptr, "0", iq, iw, packed, blocks, mask, start_pos, 1, topk);
                require_same(fused, stock_shortlist, label + " vs stock shortlist");
                if (q_len <= 33) {
                    auto stock_full = run_cone("0", nullptr, iq, iw, packed, blocks, mask, start_pos, 1, topk);
                    require_same(fused, stock_full, label + " vs full stock");
                }
                ++checked;
            }
            seed += 7u;
        }
    }
    std::printf("PASS test_shape_grid_0ulp (%d cases)\n", checked);
}

void test_unaligned_slice_and_dispatch_counter() {
    constexpr int visible = 16392;
    constexpr int total_blocks = (visible + kBlock - 1) / kBlock;
    constexpr int words = (total_blocks + 31) / 32;
    constexpr int q_len = 16;
    constexpr int num_blocks = 256;
    constexpr int topk = 512;

    auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({visible, kDim}, mx::bfloat16, 901u, 0.7f), kGroup);
    const int iq_total = q_len * kHeads * kDim;
    const int iw_total = q_len * kHeads;
    auto iq_flat = synth_array({iq_total + 4}, mx::bfloat16, 902u, 0.7f);
    auto iw_flat = synth_array({iw_total + 4}, mx::bfloat16, 903u, 0.7f);
    auto iq = mx::reshape(mx::slice(iq_flat, {2}, {2 + iq_total}), {q_len, kHeads, kDim});
    auto iw = mx::reshape(mx::slice(iw_flat, {2}, {2 + iw_total}), {q_len, kHeads});

    auto blocks_base = synth_cone_blocks(q_len, total_blocks, num_blocks, 904u);
    auto blocks_flat = mx::concatenate({mx::zeros({1}, mx::int32), mx::reshape(blocks_base, {-1}),
                                        mx::zeros({3}, mx::int32)}, 0);
    auto blocks = mx::reshape(mx::slice(blocks_flat, {1}, {1 + q_len * num_blocks}), {q_len, num_blocks});
    auto mask = synth_mask(q_len, words, 905u);
    mx::eval(packed, iq, iw, blocks, mask);

    require_true(iq.flags().row_contiguous && iq.offset() == 4u &&
                     (reinterpret_cast<uintptr_t>(iq.data<uint16_t>()) % 16u) == 4u,
                 "iq must be row_contiguous with offset()==4u and uintptr_t%16u==4u");
    require_true(iw.flags().row_contiguous && iw.offset() == 4u &&
                     (reinterpret_cast<uintptr_t>(iw.data<uint16_t>()) % 16u) == 4u,
                 "iw must be row_contiguous with offset()==4u and uintptr_t%16u==4u");
    require_true(blocks.flags().row_contiguous && blocks.offset() == 4u &&
                     (reinterpret_cast<uintptr_t>(blocks.data<int32_t>()) % 16u) == 4u,
                 "blocks must be row_contiguous with offset()==4u and uintptr_t%16u==4u");

    const int start_pos = visible - q_len;
    const uint64_t before_fused = fused_cone_select_calls();
    auto fused = run_cone(nullptr, nullptr, iq, iw, packed, blocks, mask, start_pos, 1, topk);
    const uint64_t after_fused = fused_cone_select_calls();
    require_true(after_fused == before_fused + 1u, "fused cone select counter must increment by +1");

    const uint64_t before_stock = fused_cone_select_calls();
    auto stock_env0 = run_cone(nullptr, "0", iq, iw, packed, blocks, mask, start_pos, 1, topk);
    const uint64_t after_stock = fused_cone_select_calls();
    require_true(after_stock == before_stock, "ENV=0 stock path must not increment fused counter");

    require_same(fused, stock_env0, "unaligned offset()==4u fused vs ENV=0 stock");
    std::puts("PASS test_unaligned_slice_and_dispatch_counter");
}

void test_empty_and_cpu_fallback_negative() {
    constexpr int visible = 256;
    constexpr int total_blocks = visible / kBlock;
    constexpr int words = (total_blocks + 31) / 32;
    constexpr int num_blocks = 16;
    constexpr int topk = 64;

    auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({visible, kDim}, mx::bfloat16, 1101u, 0.7f), kGroup);
    auto empty_iq = mx::zeros({0, kHeads, kDim}, mx::bfloat16);
    auto empty_iw = mx::zeros({0, kHeads}, mx::bfloat16);
    auto empty_blocks = mx::zeros({0, num_blocks}, mx::int32);
    auto empty_mask = mx::zeros({0, words}, mx::uint32);
    mx::eval(packed, empty_iq, empty_iw, empty_blocks, empty_mask);

    const uint64_t before_empty = fused_cone_select_calls();
    auto empty_out = select_cone_index_gpu(empty_iq, empty_iw, packed, empty_blocks, empty_mask,
                                           visible, 1, kGroup, topk);
    mx::eval(empty_out);
    require_true(empty_out.shape() == mx::Shape({0, topk}) && empty_out.dtype() == mx::int32,
                 "empty q_len==0 output shape/dtype mismatch");
    require_true(fused_cone_select_calls() == before_empty, "empty q_len==0 must not dispatch fused kernel");

    // CPU fallback negative case on select_cone_slots_fused_gpu.
    constexpr int q_len = 4;
    auto iq = synth_array({q_len, kHeads, kDim}, mx::bfloat16, 1102u, 0.7f);
    auto iw = synth_array({q_len, kHeads}, mx::bfloat16, 1103u, 0.7f);
    auto blocks = synth_cone_blocks(q_len, total_blocks, num_blocks, 1104u);
    auto mask = synth_mask(q_len, words, 1105u);
    auto keys = indexer_cone_score_nax_gpu(iq, iw, packed, blocks, mask, visible - q_len, 1, kGroup);
    mx::eval(keys, blocks);
    auto gpu_out = select_cone_slots_fused_gpu(keys, blocks, topk);
    mx::eval(gpu_out);

    const uint64_t before_cpu = fused_cone_select_calls();
    mx::set_default_device(mx::Device::cpu);
    Array cpu_out(0);
    try {
        cpu_out = select_cone_slots_fused_gpu(keys, blocks, topk);
        mx::eval(cpu_out);
    } catch (...) {
        mx::set_default_device(mx::Device::gpu);
        throw;
    }
    mx::set_default_device(mx::Device::gpu);
    require_true(fused_cone_select_calls() == before_cpu, "CPU fallback must not increment GPU fused counter");
    require_same(cpu_out, gpu_out, "CPU fallback vs GPU fused cone select");
    std::puts("PASS test_empty_and_cpu_fallback_negative");
}

void bench_cone_abba() {
    constexpr int q_len = 512;
    constexpr int num_blocks = 2048;
    constexpr int cols = num_blocks * kBlock;
    constexpr int topk = 2048;
    constexpr int visible = 65536;
    constexpr int total_blocks = visible / kBlock;
    constexpr int words = (total_blocks + 31) / 32;
    constexpr int layers = 32;
    constexpr int rounds = 8;

    auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({visible, kDim}, mx::bfloat16, 2001u, 0.7f), kGroup);
    auto iq = synth_array({q_len, kHeads, kDim}, mx::bfloat16, 2002u, 0.7f);
    auto iw = synth_array({q_len, kHeads}, mx::bfloat16, 2003u, 0.7f);
    auto blocks = synth_cone_blocks(q_len, total_blocks, num_blocks, 2004u);
    auto mask = synth_mask(q_len, words, 2005u);
    mx::eval(packed, iq, iw, blocks, mask);
    mx::synchronize();

    const int start_pos = visible - q_len;
    auto pre_keys = indexer_cone_score_nax_gpu(iq, iw, packed, blocks, mask, start_pos, 1, kGroup);
    mx::eval(pre_keys);
    mx::synchronize();

    auto run_sel_32l = [&](bool fused) -> double {
        mx::synchronize();
        const auto t0 = std::chrono::steady_clock::now();
        for (int l = 0; l < layers; ++l) {
            Array out(0);
            if (fused) {
                out = select_cone_slots_fused_gpu(pre_keys, blocks, topk);
            } else {
                auto columns = mx::sort(indexer_local_shortlist(std::span(&pre_keys, 1), topk, 0, true), -1);
                const int flat = q_len * topk;
                const int grid = ((flat + indexer_select_threads - 1) / indexer_select_threads) *
                                 indexer_select_threads;
                static const auto finish = vf::metal_kernel("vf_dsv41_indexer_cone_finish_slots_bench",
                    {"packed", "blocks", "params"}, {"out"}, R"metal(
                    const uint i = thread_position_in_grid.x;
                    if (i >= uint(params[0])) return;
                    const uint combined = packed[i];
                    const uint col = combined >> 1;
                    const uint row = i / uint(params[1]);
                    const int block = blocks[size_t(row) * uint(params[2]) + (col >> 3)];
                    out[i] = (combined & 1u) != 0u ? block * 8 + int(col & 7u) : -1;
                )metal");
                const std::array<int32_t, 3> pvals{flat, topk, blocks.shape(1)};
                out = finish({columns, mx::contiguous(blocks), Array(pvals.data(), {3}, mx::int32)},
                             {{q_len, topk}}, {mx::int32}, {grid, 1, 1}, {indexer_select_threads, 1, 1},
                             {}, std::nullopt, false, {})[0];
            }
            mx::eval(out);
        }
        mx::synchronize();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    auto run_32l = [&](bool fused, size_t* peak_out = nullptr) -> double {
        set_env_flag("VESPERFORGE_DSV41_FUSED_CONE_SELECT", fused ? nullptr : "0");
        mx::synchronize();
        if (peak_out) mx::reset_peak_memory();
        const auto t0 = std::chrono::steady_clock::now();
        for (int l = 0; l < layers; ++l) {
            auto out = select_cone_index_gpu(iq, iw, packed, blocks, mask, start_pos, 1, kGroup, topk);
            mx::eval(out);
        }
        mx::synchronize();
        const auto t1 = std::chrono::steady_clock::now();
        if (peak_out) *peak_out = mx::get_peak_memory();
        set_env_flag("VESPERFORGE_DSV41_FUSED_CONE_SELECT", nullptr);
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    // Warmup both paths.
    (void)run_sel_32l(false);
    (void)run_sel_32l(true);
    size_t peak_stock = 0, peak_fused = 0;
    (void)run_32l(false, &peak_stock);
    (void)run_32l(true, &peak_fused);
    const size_t active_before = mx::get_active_memory();

    std::vector<double> sel_stock_ms, sel_fused_ms;
    sel_stock_ms.reserve(rounds * 2);
    sel_fused_ms.reserve(rounds * 2);
    for (int r = 0; r < rounds; ++r) {
        const double a1 = run_sel_32l(false);
        const double b1 = run_sel_32l(true);
        const double b2 = run_sel_32l(true);
        const double a2 = run_sel_32l(false);
        sel_stock_ms.push_back(a1);
        sel_stock_ms.push_back(a2);
        sel_fused_ms.push_back(b1);
        sel_fused_ms.push_back(b2);
        std::printf("sel_round=%d stock_ms=%.3f/%.3f fused_ms=%.3f/%.3f\n", r, a1, a2, b1, b2);
    }

    std::vector<double> stock_ms, fused_ms;
    stock_ms.reserve(rounds * 2);
    fused_ms.reserve(rounds * 2);
    for (int r = 0; r < rounds; ++r) {
        const double a1 = run_32l(false);
        const double b1 = run_32l(true);
        const double b2 = run_32l(true);
        const double a2 = run_32l(false);
        stock_ms.push_back(a1);
        stock_ms.push_back(a2);
        fused_ms.push_back(b1);
        fused_ms.push_back(b2);
        std::printf("full_round=%d stock_ms=%.3f/%.3f fused_ms=%.3f/%.3f\n", r, a1, a2, b1, b2);
    }
    const size_t active_after = mx::get_active_memory();
    const auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    };
    const double med_sel_stock = median(sel_stock_ms);
    const double med_sel_fused = median(sel_fused_ms);
    const double sel_gain_pct = (med_sel_stock - med_sel_fused) / med_sel_stock * 100.0;
    const double med_stock = median(stock_ms);
    const double med_fused = median(fused_ms);
    const double gain_pct = (med_stock - med_fused) / med_stock * 100.0;
    std::printf(
        "SUMMARY_SELECT_32L_512x%d: stock_med=%.3f ms fused_med=%.3f ms gain=+%.2f%% (%.3fx)\n",
        cols, med_sel_stock, med_sel_fused, sel_gain_pct, med_sel_stock / med_sel_fused);
    std::printf(
        "SUMMARY_FULL_32L_512x%d: stock_med=%.3f ms fused_med=%.3f ms gain=+%.2f%% (%.3fx) "
        "peak_stock=%zu B peak_fused=%zu B peak_delta=%lld B active_delta=%lld B\n",
        cols, med_stock, med_fused, gain_pct, med_stock / med_fused, peak_stock, peak_fused,
        static_cast<long long>(peak_fused) - static_cast<long long>(peak_stock),
        static_cast<long long>(active_after) - static_cast<long long>(active_before));
}

void require_bitwise_same(const Array& got, const Array& want, const std::string& label) {
    require_true(got.shape() == want.shape(), label + ": shape mismatch");
    require_true(got.dtype() == want.dtype(), label + ": dtype mismatch");
    if (got.size() == 0) return;
    Array g = mx::contiguous(got);
    Array w = mx::contiguous(want);
    mx::eval(g, w);
    mx::synchronize();
    if (std::memcmp(g.data<void>(), w.data<void>(), g.nbytes()) != 0) {
        std::fprintf(stderr, "FAIL [%s]: bitwise 0-ULP mismatch\n", label.c_str());
        throw std::runtime_error(label + " bitwise diverged");
    }
}

void test_grouped_affine_woa_cohort_dispatch() {
    constexpr int lanes = 2;
    constexpr int k = 512;
    constexpr int hidden = 64;
    constexpr const char* flag = "VESPERFORGE_DSV41_WOA_GROUPED_AFFINE";
    Config cfg = Config::production_40();
    cfg.num_heads = 4;
    cfg.head_dim = 256;
    cfg.o_groups = 2;
    cfg.o_lora_rank = 16;
    const int inner = cfg.o_groups * cfg.o_lora_rank;
    const auto x = synth_array({lanes, cfg.o_groups * k}, mx::bfloat16, 406u, 0.6f);
    const auto grouped = mx::contiguous(mx::transpose(quant::act_quant_bf16_gpu(
        mx::reshape(x, {lanes, cfg.o_groups, k}), cfg.swa_main_group_size), {1, 0, 2}));
    mx::eval(x, grouped);

    for (int bits : {4, 8}) {
        Weights weights;
        weights.overrides.emplace("attn.wo_a", Quant{64, bits});
        auto q = mx::quantize(synth_array({inner, k}, mx::bfloat16, 165u, 0.1f), 64, bits);
        mx::eval(q);
        insert_tensor(weights, "attn.wo_a.weight", q[0]);
        insert_tensor(weights, "attn.wo_a.scales", q[1]);
        insert_tensor(weights, "attn.wo_a.biases", q[2]);
        insert_tensor(weights, "attn.wo_b.weight",
                      synth_array({hidden, inner}, mx::bfloat16, 41u, 0.1f));
        for (bool grouped_input : {false, true}) {
            const auto& input = grouped_input ? grouped : x;
            const auto before = affine_gemv::grouped_calls;
            set_env_flag(flag, "0");
            auto stock = attention_output_proj_cohort(input, weights, "attn", cfg, true,
                                                       std::nullopt, false, grouped_input);
            require_true(affine_gemv::grouped_calls == before, "ENV=0 must bypass grouped wo_a");
            set_env_flag(flag, nullptr);
            auto fused = attention_output_proj_cohort(input, weights, "attn", cfg, true,
                                                       std::nullopt, false, grouped_input);
            require_true(affine_gemv::grouped_calls == before + 1, "grouped wo_a must dispatch once");
            require_bitwise_same(fused, stock, "grouped affine wo_a cohort with wo_b");
        }
    }
}

void test_ratio0_ragged_4b_slice_and_nan_isolation() {
    Config cfg = Config::production_40();
    cfg.num_layers = 2;
    cfg.compress_ratios = {0, 0};
    cfg.kv_sources = {};
    cfg.index_sources = {};
    cfg.candidate_source_layer = -1;
    cfg.engram_layers = {};
    cfg.dspark_num_stages = 0;

    const std::vector<int> lengths{1, 3, 5, 8};
    const int W = static_cast<int>(lengths.size());
    const int total_n = 1 + 3 + 5 + 8;
    const int past = 640;
    const Array inv_freqs = rope::inv_freqs_array(
        rope::compute_inv_freqs(cfg.rope_head_dim, cfg.rope_theta, 0, 1.0f, 32, 1));
    const Array attn_sink = synth_array({cfg.num_heads}, mx::float32, 301u, 0.4f);

    // 1D flat backing buffer sliced at 4-byte offset (offset() == 4u && byte_addr % 16 == 4).
    const int q_elems = total_n * cfg.num_heads * cfg.head_dim;
    Array q_flat_base = synth_array({q_elems + 16}, mx::bfloat16, 307u, 0.25f);
    mx::eval(q_flat_base);
    Array q_sliced_1d = mx::slice(q_flat_base, {2}, {2 + q_elems});
    mx::eval(q_sliced_1d);
    require_true(q_sliced_1d.offset() == 4u, "q_sliced_1d offset must be 4 bytes");
    const auto q_addr = reinterpret_cast<std::uintptr_t>(q_flat_base.data<uint8_t>()) + q_sliced_1d.offset();
    require_true((q_addr % 16u) == 4u, "q_sliced_1d byte address must satisfy % 16 == 4");
    Array q_all = mx::reshape(q_sliced_1d, {total_n, cfg.num_heads, cfg.head_dim});
    mx::eval(q_all);

    std::vector<Session> sessions;
    sessions.reserve(static_cast<size_t>(W));
    std::vector<Session*> ptrs(static_cast<size_t>(W));
    std::vector<int> starts{past, past + 7, past + 13, past + 29};
    std::vector<LaneSharedAttn> shared(static_cast<size_t>(W));
    std::vector<Array> swa_sources;
    std::vector<Array> swa_backing;
    swa_sources.reserve(static_cast<size_t>(W));
    swa_backing.reserve(static_cast<size_t>(W));
    for (int i = 0; i < W; ++i) {
        sessions.emplace_back(cfg);
        Array fill = synth_array({cfg.window_size + 16, cfg.head_dim}, mx::bfloat16,
                                 400u + static_cast<uint32_t>(i) * 19u, 0.2f);
        Array packed = swa_rope_pack_fp8_gpu(fill, inv_freqs, starts[static_cast<size_t>(i)] - cfg.window_size, 1,
                                             cfg.rope_head_dim, cfg.swa_main_group_size);
        sessions[static_cast<size_t>(i)].swa_rings[0].write_rows_gpu(
            starts[static_cast<size_t>(i)] - cfg.window_size, packed);
        Array ring_arr = mx::contiguous(sessions[static_cast<size_t>(i)].swa_rings[0].ring_array());
        mx::eval(ring_arr);
        // Re-pack ring into a 1D flat buffer sliced at byte offset 4 (offset() == 4u && % 16 == 4).
        const int r_rows = ring_arr.shape(0);
        const int r_cols = ring_arr.shape(1);
        const int r_bytes = r_rows * r_cols;
        auto buf = mx::allocator::malloc(static_cast<size_t>(r_bytes + 16));
        auto* raw = static_cast<uint8_t*>(buf.buffer().raw_ptr());
        std::memset(raw, 0xA5, static_cast<size_t>(r_bytes + 16));
        std::memcpy(raw + 4, ring_arr.data<uint8_t>(), static_cast<size_t>(r_bytes));
        Array flat_u8(std::move(buf), {r_bytes + 16}, mx::uint8);
        Array sliced_u8 = mx::slice(flat_u8, {4}, {4 + r_bytes});
        mx::eval(sliced_u8);
        require_true(sliced_u8.offset() == 4u, "swa_src offset must be 4 bytes");
        const auto s_addr = reinterpret_cast<std::uintptr_t>(flat_u8.data<uint8_t>()) + sliced_u8.offset();
        require_true((s_addr % 16u) == 4u, "swa_src byte address must satisfy % 16 == 4");
        swa_backing.push_back(std::move(flat_u8));
        Array swa_2d = mx::reshape(sliced_u8, {r_rows, r_cols});
        mx::eval(swa_2d);
        swa_sources.push_back(std::move(swa_2d));
        ptrs[static_cast<size_t>(i)] = &sessions[static_cast<size_t>(i)];
    }

    Weights empty_w;
    auto run_stock = [&](const Array& q_in, const std::vector<Array>& swas) -> Array {
        std::vector<Array> o_parts;
        o_parts.reserve(static_cast<size_t>(W));
        int off = 0;
        for (int i = 0; i < W; ++i) {
            const int len = lengths[static_cast<size_t>(i)];
            Array dummy_x = mx::zeros({len, cfg.hidden_size}, mx::bfloat16);
            Array q_lane = mx::slice(q_in, {off, 0, 0}, {off + len, cfg.num_heads, cfg.head_dim});
            auto rows = attention_prepare_exact_rows_after_swa(
                dummy_x, q_lane, swas[static_cast<size_t>(i)], std::nullopt, std::nullopt,
                starts[static_cast<size_t>(i)], 0, sessions[static_cast<size_t>(i)],
                shared[static_cast<size_t>(i)], empty_w, "l0", inv_freqs);
            o_parts.push_back(attention_run_exact_rows(
                rows, starts[static_cast<size_t>(i)], cfg, attn_sink, false, true,
                SparseDecodeNax::disabled));
            off += len;
        }
        return mx::concatenate(o_parts, 0);
    };
    auto run_batched = [&](const Array& q_in, const std::vector<Array>& swas) -> Array {
        auto globals = attention_select_globals_ragged_cohort_batched(
            nullptr, nullptr, starts, lengths, 0, ptrs, shared, false, nullptr);
        std::vector<SparseAttnLane> split_lanes;
        split_lanes.reserve(static_cast<size_t>(total_n));
        const Array empty_q(0.0f);
        int row_idx = 0;
        for (int i = 0; i < W; ++i) {
            const int ring_size = sessions[static_cast<size_t>(i)].swa_rings[0].ring_size();
            for (int r = 0; r < lengths[static_cast<size_t>(i)]; ++r, ++row_idx) {
                auto& [global, topk, has_global] = globals.lanes[static_cast<size_t>(row_idx)];
                split_lanes.push_back({
                    empty_q, swas[static_cast<size_t>(i)], std::move(global), std::move(topk), inv_freqs,
                    starts[static_cast<size_t>(i)] + r, cfg.window_size, ring_size, 0, 0, true, has_global});
            }
        }
        return sparse_attn_split_gpu(
            split_lanes, attn_sink, cfg.swa_main_group_size, cfg.global_kv_group_size,
            &q_in, nullptr, &inv_freqs, cfg.rope_head_dim, SparseDecodeNax::disabled);
    };

    // 1. 4B-sliced heterogeneous W=4 {1,3,5,8} 0-ULP parity
    require_bitwise_same(run_batched(q_all, swa_sources), run_stock(q_all, swa_sources),
                         "ratio0 ragged 4B-slice W=4 {1,3,5,8}");

    // 2. Non-finite isolation: poison Lane 1 with qNaN, +Inf, -Inf, -0.0f, BF16 subnormal
    Array q_poison = mx::contiguous(q_all);
    mx::eval(q_poison);
    std::vector<uint16_t> q_bits(static_cast<size_t>(q_elems));
    std::memcpy(q_bits.data(), q_poison.data<void>(), q_bits.size() * sizeof(uint16_t));
    const int lane1_row_start = lengths[0];
    const int lane1_row_end = lane1_row_start + lengths[1];
    const std::array<uint16_t, 5> specials{0x7FC0u, 0x7F80u, 0xFF80u, 0x8000u, 0x0001u};
    for (int r = lane1_row_start; r < lane1_row_end; ++r) {
        for (int h = 0; h < cfg.num_heads; ++h) {
            for (int d = 0; d < cfg.head_dim; ++d) {
                const size_t idx = (static_cast<size_t>(r) * static_cast<size_t>(cfg.num_heads) +
                                    static_cast<size_t>(h)) * static_cast<size_t>(cfg.head_dim) +
                                   static_cast<size_t>(d);
                q_bits[idx] = specials[static_cast<size_t>((r + h + d) % 5)];
            }
        }
    }
    auto pbuf = mx::allocator::malloc(q_bits.size() * sizeof(uint16_t));
    std::memcpy(pbuf.buffer().raw_ptr(), q_bits.data(), q_bits.size() * sizeof(uint16_t));
    Array q_poisoned(std::move(pbuf), {total_n, cfg.num_heads, cfg.head_dim}, mx::bfloat16);

    Array o_poison_stock = run_stock(q_poisoned, swa_sources);
    Array o_poison_batch = run_batched(q_poisoned, swa_sources);
    int row_off = 0;
    for (int i = 0; i < W; ++i) {
        const int len = lengths[static_cast<size_t>(i)];
        if (i != 1) {
            require_bitwise_same(
                mx::slice(o_poison_batch, {row_off, 0, 0}, {row_off + len, cfg.num_heads, cfg.head_dim}),
                mx::slice(o_poison_stock, {row_off, 0, 0}, {row_off + len, cfg.num_heads, cfg.head_dim}),
                "ratio0 nan isolation lane=" + std::to_string(i));
        }
        row_off += len;
    }

    // 3. Peak memory gate (peak_batch <= peak_stock)
    mx::synchronize();
    (void)run_stock(q_all, swa_sources);
    (void)run_batched(q_all, swa_sources);
    mx::synchronize();
    mx::reset_peak_memory();
    Array ps = run_stock(q_all, swa_sources);
    mx::eval(ps);
    mx::synchronize();
    const size_t peak_stock = mx::get_peak_memory();
    mx::reset_peak_memory();
    Array pb = run_batched(q_all, swa_sources);
    mx::eval(pb);
    mx::synchronize();
    const size_t peak_batch = mx::get_peak_memory();
    require_true(peak_batch <= peak_stock,
                 "ratio0 ragged peak_batch (" + std::to_string(peak_batch) +
                     ") exceeded peak_stock (" + std::to_string(peak_stock) + ")");
    std::puts("PASS test_ratio0_ragged_4b_slice_and_nan_isolation");
}

void add_test_trellis_proj(Weights& weights, const std::string& key, TrellisCode code,
                           int n, int k, int rot, const Array& shared_isign, std::mt19937& rng) {
    const int stride = k / 16 * static_cast<int>(code) / 16;
    std::vector<uint32_t> words(static_cast<size_t>(n) * static_cast<size_t>(stride));
    std::vector<uint32_t> osign(static_cast<size_t>(n) / 32);
    for (auto& w : words) w = rng();
    for (auto& w : osign) w = rng();
    std::vector<float> scale(static_cast<size_t>(n));
    for (auto& v : scale) v = float(128 + rng() % 129) / 262144.0f;
    weights.tensors.erase(key + ".weight");
    weights.tensors.emplace(key + ".tq_words", Array(words.data(), mx::Shape{n, stride}, mx::uint32));
    weights.tensors.emplace(key + ".tq_rscale", Array(scale.data(), mx::Shape{n}, mx::float32));
    weights.tensors.emplace(key + ".tq_isign", shared_isign);
    weights.tensors.emplace(key + ".tq_osign", Array(osign.data(), mx::Shape{n / 128, 4}, mx::uint32));
    const char* names[] = {key.c_str()};
    const uint32_t widths[] = {static_cast<uint32_t>(code)};
    weights.register_trellis_codes(names, widths);
    (void)rot;
}

void quantize_key_affine(Weights& weights, const std::string& key, int bits = 4, int gs = 64) {
    Array w = weights.get(key + ".weight");
    auto q = mx::quantize(w, gs, bits, "affine");
    mx::eval(q[0], q[1], q[2]);
    weights.tensors.erase(key + ".weight");
    weights.tensors.emplace(key + ".weight", std::move(q[0]));
    weights.tensors.emplace(key + ".scales", std::move(q[1]));
    weights.tensors.emplace(key + ".biases", std::move(q[2]));
    weights.overrides[key] = {gs, bits};
    weights.modes[key] = QuantMode::affine;
}

void test_ratio0_oqe_and_ratio1_l20_siblings_and_prewarm() {
    Config cfg;
    cfg.vocab_size = 64;
    cfg.hidden_size = 512;
    cfg.num_layers = 2;
    cfg.num_heads = 8;
    cfg.head_dim = 128;
    cfg.q_lora_rank = 256;
    cfg.o_groups = 2;
    cfg.o_lora_rank = 128;
    cfg.rope_head_dim = 64;
    cfg.hc_mult = 2;
    cfg.window_size = 32;
    cfg.swa_main_group_size = 32;
    cfg.global_kv_group_size = 32;
    cfg.compress_ratios = {0, 1};
    cfg.kv_sources = {1};
    cfg.index_sources = {1};
    cfg.candidate_source_layer = 1;
    cfg.index_n_heads = 8;
    cfg.index_head_dim = 64;
    cfg.index_k_group_size = 32;
    cfg.index_topk = 16;
    cfg.candidate_block_size = 8;
    cfg.candidate_topk_blocks = 4;
    cfg.moe_experts = 4;
    cfg.moe_topk = 2;
    cfg.moe_inter_dim = 256;
    cfg.shared_experts = 1;
    cfg.engram_layers = {};
    cfg.dspark_num_stages = 0;

    // 1. oQ?e (Affine 4-bit) model: verify L0 ratio==0 ragged verify cohort 0-ULP + counter + ENV=0/CPU
    Model oqe = vf::test::build_mini_model(cfg, 777u);
    for (int l = 0; l < cfg.num_layers; ++l) {
        const std::string ap = oqe.layer_key(l) + ".attn";
        quantize_key_affine(oqe.weights, ap + ".wq_a");
        quantize_key_affine(oqe.weights, ap + ".wkv");
        quantize_key_affine(oqe.weights, ap + ".wq_b");
        quantize_key_affine(oqe.weights, ap + ".wo_b");
    }

    auto run_oqe_verify = [&](const char* env_val, uint64_t* calls_delta) -> Array {
        std::array<Session, 4> lanes{Session(cfg), Session(cfg), Session(cfg), Session(cfg)};
        const std::array<std::vector<int32_t>, 4> prefixes{
            std::vector<int32_t>{1, 2, 3, 4, 5},
            std::vector<int32_t>{6, 7, 8, 9, 10, 11},
            std::vector<int32_t>{12, 13, 14, 15},
            std::vector<int32_t>{16, 17, 18, 19, 20, 21, 22},
        };
        for (size_t i = 0; i < 4; ++i) {
            std::vector<Session*> sp{&lanes[i]};
            std::vector<PrefillSegment> segs{PrefillSegment{prefixes[i], {}, true, false, true}};
            std::vector<Array> pre_logits;
            (void)forward_prefill_cohort(oqe, sp, segs, nullptr, vf::precision::exact, false, pre_logits);
        }
        const std::array<std::vector<int32_t>, 4> drafts{
            std::vector<int32_t>{3, 4},
            std::vector<int32_t>{7},
            std::vector<int32_t>{11, 12, 13},
            std::vector<int32_t>{19, 20, 21, 22},
        };
        std::array<VerifyCohortLane, 4> vlanes;
        for (size_t i = 0; i < 4; ++i) {
            vlanes[i] = {&lanes[i], drafts[i], {}, static_cast<int>(drafts[i].size()), {}};
        }
        set_env_flag("VESPERFORGE_DSV41_RAGGED_RATIO0_BATCH", env_val);
        const uint64_t before = ragged_ratio0_batch_calls().load(std::memory_order_relaxed);
        Array logits(0.0f);
        (void)forward_verify_cohort(oqe, vlanes, nullptr, vf::precision::exact, &logits, false);
        mx::eval(logits);
        mx::synchronize();
        const uint64_t after = ragged_ratio0_batch_calls().load(std::memory_order_relaxed);
        set_env_flag("VESPERFORGE_DSV41_RAGGED_RATIO0_BATCH", nullptr);
        *calls_delta = after - before;
        return logits;
    };
    uint64_t oqe_off_calls = 0, oqe_on_calls = 0;
    Array oqe_off = run_oqe_verify("0", &oqe_off_calls);
    Array oqe_on = run_oqe_verify("1", &oqe_on_calls);
    require_true(oqe_off_calls == 0u, "oQ?e ENV=0 must not dispatch ratio0 ragged batch");
    require_true(oqe_on_calls >= 1u, "oQ?e ENV=1 must dispatch ratio0 ragged batch");
    require_bitwise_same(oqe_on, oqe_off, "oQ?e L0 ratio0 ragged verify 0-ULP");

    // 2. CPU fallback negative checks
    {
        mx::Device prev = mx::default_device();
        mx::set_default_device(mx::Device::cpu);
        require_true(!ragged_ratio0_batch_enabled(), "ragged_ratio0_batch_enabled must be false on CPU");
        require_true(!owner_ratio1_siblings_enabled(), "owner_ratio1_siblings_enabled must be false on CPU");
        mx::set_default_device(prev);
    }

    // 3. oQ?h (Trellis) model: L1 ratio==1 3-way sibling {wq_a, wkv, compressor.wkv} 0-ULP across rows {1,5,24,128}
    Model oqh = vf::test::build_mini_model(cfg, 888u);
    std::mt19937 rng(9999u);
    constexpr int ROT = 256;
    std::vector<uint32_t> isign_vals(static_cast<size_t>(cfg.hidden_size) / 32u);
    for (auto& w : isign_vals) w = rng();
    Array shared_isign(isign_vals.data(), mx::Shape{cfg.hidden_size / ROT, ROT / 32}, mx::uint32);
    const std::string ap1 = oqh.layer_key(1) + ".attn";
    add_test_trellis_proj(oqh.weights, ap1 + ".wq_a", TrellisCode::T4, cfg.q_lora_rank, cfg.hidden_size, ROT, shared_isign, rng);
    add_test_trellis_proj(oqh.weights, ap1 + ".wkv", TrellisCode::T4, cfg.head_dim, cfg.hidden_size, ROT, shared_isign, rng);
    add_test_trellis_proj(oqh.weights, ap1 + ".compressor.wkv", TrellisCode::T4, cfg.head_dim, cfg.hidden_size, ROT, shared_isign, rng);
    oqh.weights.finalize_trellis();

    for (const int rows : {1, 5, 24, 128}) {
        std::vector<int32_t> toks(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r) toks[static_cast<size_t>(r)] = 1 + (r % (cfg.vocab_size - 2));

        Session s_off(cfg), s_on(cfg);
        std::vector<Session*> sp_off{&s_off}, sp_on{&s_on};
        std::vector<PrefillSegment> segs{PrefillSegment{toks, {}, true, false, true}};
        std::vector<Array> out_off, out_on;

        set_env_flag("VESPERFORGE_DSV41_OWNER_RATIO1_SIBLINGS", "0");
        const uint64_t b_off = owner_ratio1_sibling_calls().load(std::memory_order_relaxed);
        (void)forward_prefill_cohort(oqh, sp_off, segs, nullptr, vf::precision::exact, false, out_off);
        Array l_off = out_off[0];
        mx::eval(l_off);
        mx::synchronize();
        const uint64_t d_off = owner_ratio1_sibling_calls().load(std::memory_order_relaxed) - b_off;

        set_env_flag("VESPERFORGE_DSV41_OWNER_RATIO1_SIBLINGS", "1");
        const uint64_t b_on = owner_ratio1_sibling_calls().load(std::memory_order_relaxed);
        (void)forward_prefill_cohort(oqh, sp_on, segs, nullptr, vf::precision::exact, false, out_on);
        Array l_on = out_on[0];
        mx::eval(l_on);
        mx::synchronize();
        const uint64_t d_on = owner_ratio1_sibling_calls().load(std::memory_order_relaxed) - b_on;
        set_env_flag("VESPERFORGE_DSV41_OWNER_RATIO1_SIBLINGS", nullptr);

        require_true(d_off == 0u, "ratio1 ENV=0 must not dispatch 3-way sibling");
        require_true(d_on >= 1u, "ratio1 ENV=1 must dispatch 3-way sibling");
        require_bitwise_same(l_on, l_off, "L20 ratio1 3-sibling logits rows=" + std::to_string(rows));
        require_bitwise_same(s_on.global_pools[0].main_view(rows), s_off.global_pools[0].main_view(rows),
                             "L20 ratio1 3-sibling global KV rows=" + std::to_string(rows));
    }

    // 4. prewarm_decode zero-counter-leak & numel>=8 check
    const uint64_t pre_r0 = ragged_ratio0_batch_calls().load(std::memory_order_relaxed);
    const uint64_t pre_r1 = owner_ratio1_sibling_calls().load(std::memory_order_relaxed);
    const uint64_t pre_cone = fused_cone_select_calls();
    const uint64_t pre_sib = trellis::nax_sibling_group_calls;
    (void)prewarm_decode(oqh);
    require_true(ragged_ratio0_batch_calls().load(std::memory_order_relaxed) == pre_r0,
                 "prewarm_decode leaked ragged_ratio0_batch_calls");
    require_true(owner_ratio1_sibling_calls().load(std::memory_order_relaxed) == pre_r1,
                 "prewarm_decode leaked owner_ratio1_sibling_calls");
    require_true(fused_cone_select_calls() == pre_cone,
                 "prewarm_decode leaked fused_cone_select_calls");
    require_true(trellis::nax_sibling_group_calls == pre_sib,
                 "prewarm_decode leaked trellis::nax_sibling_group_calls");
    std::puts("PASS test_ratio0_oqe_and_ratio1_l20_siblings_and_prewarm");
}

void test_cone_select_rank16_single_pass_boundaries() {
    auto make_keys_pair = [](int q_len, int cols, int dist, uint32_t seed) -> std::pair<Array, Array> {
        std::vector<uint16_t> k16(static_cast<size_t>(q_len) * cols);
        std::vector<uint32_t> k32(static_cast<size_t>(q_len) * cols);
        uint32_t x = seed;
        for (int r = 0; r < q_len; ++r) {
            for (int c = 0; c < cols; ++c) {
                x = x * 1664525u + 1013904223u;
                uint16_t rank = 0;
                if (dist == 0) {
                    rank = static_cast<uint16_t>(0x0080u + ((x >> 16) % 0xFF00u));
                } else if (dist == 1) {
                    const uint32_t u = (x >> 8) & 1023u;
                    if (u < 200u) rank = 0xFF80u;
                    else if (u < 350u) rank = static_cast<uint16_t>(0x3E00u + ((x >> 18) & 0x01FFu));
                    else rank = static_cast<uint16_t>(0x4000u + ((x >> 18) & 0x03FFu));
                } else {
                    rank = static_cast<uint16_t>(0x4000u | ((x >> 28) & 0x0Fu));
                }
                const size_t idx = static_cast<size_t>(r) * cols + c;
                k16[idx] = rank;
                k32[idx] = (static_cast<uint32_t>(rank) << 16) | static_cast<uint32_t>(c);
            }
        }
        return {Array(k16.begin(), {q_len, cols}, mx::uint16), Array(k32.begin(), {q_len, cols}, mx::uint32)};
    };

    // 1. Non-512-multiple cols, cols<=topk, heavy ties, KEY_U16 & KEY_U32, Cohort=false & true.
    for (const int cols : {64, 512, 2048, 2056, 4104, 16376, 16384}) {
        const int block_cols = cols / kBlock;
        const int topk = 2048;
        constexpr int q_len = 4;
        auto blocks = synth_cone_blocks(q_len, std::max(block_cols * 4, 256), block_cols, 7101u + cols);
        for (int dist = 0; dist < 3; ++dist) {
            auto [k16, k32] = make_keys_pair(q_len, cols, dist, 7201u + cols + dist * 17);
            mx::eval(k16, k32, blocks);

            set_env_flag("VESPERFORGE_DSV41_CONE_SELECT_RANK16", "0");
            auto ref = select_cone_slots_fused_gpu<false>(k32, blocks, topk);
            mx::eval(ref);
            set_env_flag("VESPERFORGE_DSV41_CONE_SELECT_RANK16", "1");
            auto got16 = select_cone_slots_fused_gpu<false>(k16, blocks, topk);
            auto got32 = select_cone_slots_fused_gpu<false>(k32, blocks, topk);
            mx::eval(got16, got32);
            set_env_flag("VESPERFORGE_DSV41_CONE_SELECT_RANK16", nullptr);

            const std::string tag = "rank16 cols=" + std::to_string(cols) + " dist=" + std::to_string(dist);
            require_same(got16, ref, tag + " u16");
            require_same(got32, ref, tag + " u32");

            std::vector<Array> lane_blocks;
            for (int r = 0; r < q_len; ++r) {
                lane_blocks.push_back(mx::contiguous(mx::slice(blocks, {r, 0}, {r + 1, block_cols})));
            }
            for (auto& lb : lane_blocks) mx::eval(lb);
            set_env_flag("VESPERFORGE_DSV41_CONE_SELECT_RANK16", "0");
            auto cref = select_cone_slots_fused_gpu<true>(k32, lane_blocks.front(), topk, lane_blocks);
            mx::eval(cref);
            set_env_flag("VESPERFORGE_DSV41_CONE_SELECT_RANK16", "1");
            auto cgot16 = select_cone_slots_fused_gpu<true>(k16, lane_blocks.front(), topk, lane_blocks);
            auto cgot32 = select_cone_slots_fused_gpu<true>(k32, lane_blocks.front(), topk, lane_blocks);
            mx::eval(cgot16, cgot32);
            set_env_flag("VESPERFORGE_DSV41_CONE_SELECT_RANK16", nullptr);
            require_same(cgot16, cref, tag + " cohort u16");
            require_same(cgot32, cref, tag + " cohort u32");
        }
    }

    // 2. Special floats (+qNaN, +Inf, -Inf, -qNaN, all-0), +2B/+4B unaligned slices, CPU u16 fallback, tiny blocks.
    {
        constexpr int block_cols = 2048;
        constexpr int cols = block_cols * kBlock;
        constexpr int topk = 512;
        constexpr int q_len = 6;
        std::vector<uint16_t> k16(static_cast<size_t>(q_len) * cols);
        std::vector<uint32_t> k32(static_cast<size_t>(q_len) * cols);
        for (int r = 0; r < q_len; ++r) {
            for (int c = 0; c < cols; ++c) {
                uint16_t rank = 0xFF80u;
                if (r == 0) {
                    if (c % 5 == 0) rank = 0x0001u;
                    else if (c % 5 == 1) rank = 0x007Fu;
                    else if (c % 5 == 2) rank = 0x4000u;
                    else if (c % 5 == 3) rank = 0xFF80u;
                    else rank = 0xFFFFu;
                } else if (r == 1) rank = 0x0000u;
                else if (r == 2) rank = 0x007Fu;
                else if (r == 3) rank = 0xFF80u;
                else if (r == 4) rank = 0xFFFFu;
                else rank = (c < 300) ? 0x2000u : 0x3000u;
                k16[static_cast<size_t>(r) * cols + c] = rank;
                k32[static_cast<size_t>(r) * cols + c] = (static_cast<uint32_t>(rank) << 16) | static_cast<uint32_t>(c);
            }
        }
        Array ak16(k16.begin(), {q_len, cols}, mx::uint16);
        Array ak32(k32.begin(), {q_len, cols}, mx::uint32);
        Array blocks = synth_cone_blocks(q_len, 8192, block_cols, 7301u);
        mx::eval(ak16, ak32, blocks);

        auto flat16 = mx::concatenate({mx::zeros({1}, mx::uint16), mx::reshape(ak16, {-1}), mx::zeros({3}, mx::uint16)}, 0);
        auto unaligned16 = mx::reshape(mx::slice(flat16, {1}, {1 + q_len * cols}), {q_len, cols});
        auto flat_b = mx::concatenate({mx::zeros({1}, mx::int32), mx::reshape(blocks, {-1}), mx::zeros({3}, mx::int32)}, 0);
        auto unaligned_b = mx::reshape(mx::slice(flat_b, {1}, {1 + q_len * block_cols}), {q_len, block_cols});
        mx::eval(unaligned16, unaligned_b);
        require_true(unaligned16.offset() == 2u &&
                     (reinterpret_cast<uintptr_t>(unaligned16.data<uint16_t>()) % 16u) == 2u,
                     "u16 keys must be +2B unaligned");
        require_true(unaligned_b.offset() == 4u &&
                     (reinterpret_cast<uintptr_t>(unaligned_b.data<int32_t>()) % 16u) == 4u,
                     "blocks must be +4B unaligned");

        set_env_flag("VESPERFORGE_DSV41_CONE_SELECT_RANK16", "0");
        auto ref = select_cone_slots_fused_gpu<false>(ak32, blocks, topk);
        mx::eval(ref);
        set_env_flag("VESPERFORGE_DSV41_CONE_SELECT_RANK16", "1");
        auto got = select_cone_slots_fused_gpu<false>(unaligned16, unaligned_b, topk);
        mx::eval(got);
        set_env_flag("VESPERFORGE_DSV41_CONE_SELECT_RANK16", nullptr);
        require_same(got, ref, "rank16 special floats +2B/+4B unaligned");

        mx::set_default_device(mx::Device::cpu);
        Array cpu_u16(0);
        try {
            cpu_u16 = select_cone_slots_fused_gpu<false>(ak16, blocks, topk);
            mx::eval(cpu_u16);
        } catch (...) {
            mx::set_default_device(mx::Device::gpu);
            throw;
        }
        mx::set_default_device(mx::Device::gpu);
        require_same(cpu_u16, ref, "rank16 CPU fallback u16 vs GPU ref");

        // Tiny blocks (numel < 8) must safely fall back without Metal constant/device mismatch.
        auto [tk16, tk32] = make_keys_pair(1, 8, 1, 7401u);
        Array tb = synth_cone_blocks(1, 64, 1, 7402u);
        mx::eval(tk16, tk32, tb);
        auto tgot = select_cone_slots_fused_gpu<false>(tk16, tb, 4);
        mx::eval(tgot);
        mx::set_default_device(mx::Device::cpu);
        auto tref = select_cone_slots_fused_gpu<false>(tk32, tb, 4);
        mx::eval(tref);
        mx::set_default_device(mx::Device::gpu);
        require_same(tgot, tref, "rank16 tiny blocks numel<8");
    }

    // 3. End-to-end select_cone_index_gpu and select_cone_index_cohort_gpu Rank16=1 vs Rank16=0 parity.
    {
        constexpr int visible = 16392;
        constexpr int total_blocks = (visible + kBlock - 1) / kBlock;
        constexpr int words = (total_blocks + 31) / 32;
        constexpr int num_blocks = 256;
        constexpr int topk = 512;
        constexpr int W = 4;
        auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({visible, kDim}, mx::bfloat16, 7501u, 0.7f), kGroup);
        auto iq = synth_array({W, kHeads, kDim}, mx::bfloat16, 7502u, 0.7f);
        auto iw = synth_array({W, kHeads}, mx::bfloat16, 7503u, 0.7f);
        auto blocks = synth_cone_blocks(W, total_blocks, num_blocks, 7504u);
        auto mask = synth_mask(W, words, 7505u);
        std::vector<Array> slabs(W, packed), lblks, lmasks;
        std::vector<int> starts;
        for (int w = 0; w < W; ++w) {
            lblks.push_back(mx::contiguous(mx::slice(blocks, {w, 0}, {w + 1, num_blocks})));
            lmasks.push_back(mx::contiguous(mx::slice(mask, {w, 0}, {w + 1, words})));
            starts.push_back(visible - 1 - w);
            mx::eval(lblks.back(), lmasks.back());
        }
        mx::eval(packed, iq, iw, blocks, mask);

        set_env_flag("VESPERFORGE_DSV41_CONE_SELECT_RANK16", "0");
        auto s_ref = select_cone_index_gpu(iq, iw, packed, blocks, mask, visible - W, 1, kGroup, topk);
        auto c_ref = select_cone_index_cohort_gpu(iq, iw, slabs, lblks, lmasks, starts, 1, kGroup, topk);
        require_true(c_ref.has_value(), "cohort rank16=0 must succeed");
        mx::eval(s_ref, *c_ref);

        set_env_flag("VESPERFORGE_DSV41_CONE_SELECT_RANK16", "1");
        auto s_got = select_cone_index_gpu(iq, iw, packed, blocks, mask, visible - W, 1, kGroup, topk);
        auto c_got = select_cone_index_cohort_gpu(iq, iw, slabs, lblks, lmasks, starts, 1, kGroup, topk);
        require_true(c_got.has_value(), "cohort rank16=1 must succeed");
        mx::eval(s_got, *c_got);
        set_env_flag("VESPERFORGE_DSV41_CONE_SELECT_RANK16", nullptr);

        require_same(s_got, s_ref, "E2E select_cone_index_gpu rank16 vs u32");
        require_same(*c_got, *c_ref, "E2E select_cone_index_cohort_gpu rank16 vs u32");
    }

    std::puts("PASS test_cone_select_rank16_single_pass_boundaries");
}

}  // namespace

int main(int argc, char** argv) {
    if (!mx::metal::is_available() || !mx::metal::is_nax_available()) {
        std::puts("SKIP: NAX Metal GPU required");
        return 0;
    }
    if (argc >= 2 && std::string_view(argv[1]) == "--bench-cone") {
        bench_cone_abba();
        return 0;
    }
    test_grouped_affine_woa_cohort_dispatch();
    test_edge_cases_and_nonfinite_isolation();
    test_shape_grid_0ulp();
    test_unaligned_slice_and_dispatch_counter();
    test_empty_and_cpu_fallback_negative();
    test_ratio0_ragged_4b_slice_and_nan_isolation();
    test_ratio0_oqe_and_ratio1_l20_siblings_and_prewarm();
    test_cone_select_rank16_single_pass_boundaries();
    std::puts("ALL PASS native_deepseek41_attention");
    return 0;
}
