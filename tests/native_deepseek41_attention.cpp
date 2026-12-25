// DeepSeek-V4.1 compact-cone fused radix select and 32-head NAX reduction parity suite.
//
// Standalone build and run command (macOS Apple silicon with NAX, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/native_deepseek41_attention.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_deepseek41_attention
//   /tmp/native_deepseek41_attention               # parity and negative tests
//   /tmp/native_deepseek41_attention --bench-cone  # 512 x 16384 32L compact-cone 8-round ABBA

#include "deepseek41_attention.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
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
    test_edge_cases_and_nonfinite_isolation();
    test_shape_grid_0ulp();
    test_unaligned_slice_and_dispatch_counter();
    test_empty_and_cpu_fallback_negative();
    std::puts("ALL PASS native_deepseek41_attention");
    return 0;
}
