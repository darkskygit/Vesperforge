// DeepSeek-V4.1 fused FP4 NAX Indexer parity suite. Every case compares the fused scorer against
// the stock dequantize, MLX matmul and reduce graph (VESPERFORGE_DSV41_INDEXER_NAX=0) at 0 ULP.
//
// Standalone build and run command (macOS Apple silicon with NAX, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     native/deepseek41.cpp tests/native_dsv41_indexer_nax.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_dsv41_indexer_nax
//   /tmp/native_dsv41_indexer_nax                 # parity
//   /tmp/native_dsv41_indexer_nax --bench         # stock and fused timing, CSV on stdout

#include "deepseek41.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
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

void use_stock(bool stock) {
    if (stock) {
        setenv("VESPERFORGE_DSV41_INDEXER_NAX", "0", 1);
    } else {
        unsetenv("VESPERFORGE_DSV41_INDEXER_NAX");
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
    std::vector<uint32_t> bits(static_cast<size_t>(rows) * words);
    uint32_t x = seed;
    for (auto& w : bits) {
        x = x * 1664525u + 1013904223u;
        w = x ^ (x >> 7);
    }
    return Array(bits.begin(), {rows, words}, mx::uint32);
}

void require_same(const Array& got, const Array& want, const std::string& label) {
    require_true(got.shape() == want.shape(), label + ": shape mismatch");
    auto g = mx::contiguous(got);
    auto w = mx::contiguous(want);
    auto diff = mx::not_equal(g.dtype() == mx::float32 ? mx::view(g, mx::uint32) : g,
                              w.dtype() == mx::float32 ? mx::view(w, mx::uint32) : w);
    const int bad = mx::sum(mx::astype(diff, mx::int32)).item<int>();
    if (bad != 0) {
        auto first = mx::argmax(mx::reshape(diff, {-1})).item<uint32_t>();
        std::fprintf(stderr, "FAIL [%s]: %d mismatches, first flat index %u\n", label.c_str(), bad, first);
        throw std::runtime_error(label + " diverged");
    }
}

struct Case {
    int q_len;
    int max_vis;
    int ratio;
    int start;
    bool masked;
    bool quantized_query;
};

std::string describe(const Case& c) {
    return "q_len=" + std::to_string(c.q_len) + " max_vis=" + std::to_string(c.max_vis) +
           " ratio=" + std::to_string(c.ratio) + " start=" + std::to_string(c.start) +
           " masked=" + std::to_string(c.masked) + " fp4_query=" + std::to_string(c.quantized_query);
}

void check_case(const Case& c, uint32_t seed) {
    auto iq = synth_array({c.q_len, kHeads, kDim}, mx::bfloat16, seed, 0.7f);
    if (c.quantized_query) iq = quant::fp4_ue8m0_bf16_gpu(iq, kGroup);
    auto iw = synth_array({c.q_len, kHeads}, mx::bfloat16, seed + 1, 0.7f);
    auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({c.max_vis, kDim}, mx::bfloat16, seed + 2, 0.7f), kGroup);
    const int blocks = (c.max_vis + kBlock - 1) / kBlock;
    const int words = c.masked ? (blocks + 31) / 32 : 1;
    auto mask = c.masked ? synth_mask(c.q_len, words, seed + 3) : mx::zeros({1, 1}, mx::uint32);
    mx::eval(iq, iw, packed, mask);
    const auto label = describe(c);

    use_stock(true);
    auto [want_s, want_k] = indexer_score_and_keys_gpu(iq, iw, packed, mask, c.start, c.ratio, kBlock, words,
                                                       c.masked, kGroup);
    mx::eval(want_s, want_k);
    use_stock(false);
    auto [got_s, got_k] = indexer_score_and_keys_gpu(iq, iw, packed, mask, c.start, c.ratio, kBlock, words,
                                                     c.masked, kGroup);
    require_same(got_s, want_s, label + " scores");
    require_same(got_k, want_k, label + " keys");

    // The key only scorer feeds the sharded selector.
    const int chunk = indexer_shard_width(c.q_len);
    auto flat = mx::reshape(iq, {c.q_len * kHeads, kDim});
    use_stock(true);
    auto stock_parts = indexer_score_bf16_shards<false>(flat, iw, packed, mask, c.q_len, kHeads, kDim, chunk,
                                                        c.start, c.ratio, kBlock, words, c.masked, kGroup, nullptr);
    auto stock_keys = mx::concatenate(stock_parts.keys, 1);
    mx::eval(stock_keys);
    use_stock(false);
    auto parts = indexer_score_bf16_shards<false>(flat, iw, packed, mask, c.q_len, kHeads, kDim, chunk,
                                                  c.start, c.ratio, kBlock, words, c.masked, kGroup, nullptr);
    require_true(parts.scores.empty() && parts.keys.size() == stock_parts.keys.size(),
                 label + ": key only scorer changed the shard layout");
    require_same(mx::concatenate(parts.keys, 1), stock_keys, label + " key only keys");
}

void test_parity() {
    uint32_t seed = 4001u;
    int cases = 0;
    for (const int q_len : {1, 2, 3, 4, 16, 64, 1024}) {
        for (const int max_vis : {256, 1024, 4096, 16384}) {
            for (const int ratio : {1, 2, 4}) {
                // Full view for the last row, then a start that masks the newer half of the cache.
                for (const int start : {max_vis * ratio - q_len, (max_vis * ratio) / 2}) {
                    for (const bool masked : {false, true}) {
                        if (q_len == 1024 && (ratio == 2 || masked != (max_vis == 4096))) continue;
                        const bool fp4 = ((seed >> 1) & 1u) != 0u;
                        check_case({q_len, max_vis, ratio, std::max(start, 0), masked, fp4}, seed);
                        seed += 7u;
                        ++cases;
                    }
                }
            }
        }
    }
    // Shard tails of at most 64 keys switch MLX to its split K matmul.
    for (const int max_vis : {8192 + 1, 8192 + 40, 8192 + 64, 8192 + 65, 16384 + 33}) {
        for (const int q_len : {33, 64}) {
            check_case({q_len, max_vis, 2, max_vis * 2 - q_len, false, false}, seed);
            check_case({q_len, max_vis, 1, max_vis - q_len, true, true}, seed + 1);
            seed += 7u;
            cases += 2;
        }
    }
    std::printf("[indexer nax] %d cases, scores, keys and key only keys exact\n", cases);
}

// MLX adds the two FP32 halves of K for one row. This key cancels to 0 that way and to
// 2^-27 in a serial sum.
void test_split_order() {
    const int width = 517;
    auto major = mx::ones({width, 96}, mx::bfloat16);
    auto minor = mx::zeros({width, 32}, mx::bfloat16);
    auto k = mx::concatenate({major, minor}, 1);
    std::array<float, kDim> cancellation{};
    cancellation[0] = 1.0f;
    cancellation[64] = -1.0f;
    cancellation[96] = 0x1p-27f;
    k = mx::slice_update(k, mx::astype(Array(cancellation.data(), {1, kDim}), mx::bfloat16),
                         {width - 1, 0}, {width, kDim});
    auto packed = quant::pack_fp4_ue8m0_gpu(k, kGroup);
    for (const int rows : {1, 2, 3, 6}) {
        auto q = mx::ones({rows, kHeads, kDim}, mx::bfloat16);
        auto iw = mx::broadcast_to(mx::astype(mx::arange(kHeads) == 0, mx::bfloat16), {rows, kHeads});
        const int start = width - rows;
        auto mask = mx::zeros({1, 1}, mx::uint32);
        use_stock(true);
        auto [want_s, want_k] = indexer_score_and_keys_gpu(q, iw, packed, mask, start, 1, 1, 1, false, kGroup);
        mx::eval(want_s, want_k);
        use_stock(false);
        auto [got_s, got_k] = indexer_score_and_keys_gpu(q, iw, packed, mask, start, 1, 1, 1, false, kGroup);
        require_same(got_s, want_s, "cancellation scores rows=" + std::to_string(rows));
        require_same(got_k, want_k, "cancellation keys rows=" + std::to_string(rows));
    }
    std::puts("[indexer nax] split and serial K order on cancelling keys exact");
}

// The verify rows of a decode step take one fused launch that keeps each row's one-row order.
void test_shared_rows() {
    for (const int width : {517, 16385, 100013}) {
        auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({width, kDim}, mx::bfloat16, 991u, 0.7f), kGroup);
        for (const int ratio : {1, 4}) {
            for (int rows = 2; rows <= 6; ++rows) {
                const int start = width * ratio - rows;
                auto q = synth_array({rows, kHeads, kDim}, mx::bfloat16, 993u + rows, 0.7f);
                auto iw = synth_array({rows, kHeads}, mx::bfloat16, 994u + rows, 0.7f);
                auto [scores, keys] = indexer_shared_nax_scores_gpu(q, iw, packed, start, ratio, kGroup);
                use_stock(true);
                for (int r = 0; r < rows; ++r) {
                    const int vis = (start + r + 1) / ratio;
                    if (vis < 256) continue;
                    auto [want_s, want_k] = indexer_score_and_keys_gpu(
                        mx::slice(q, {r, 0, 0}, {r + 1, kHeads, kDim}), mx::slice(iw, {r, 0}, {r + 1, kHeads}),
                        mx::slice(packed, {0, 0}, {vis, packed.shape(1)}), mx::zeros({1, 1}, mx::uint32),
                        start + r, ratio, 1, 1, false, kGroup);
                    const auto label = "shared rows=" + std::to_string(rows) + " row=" + std::to_string(r) +
                                       " width=" + std::to_string(width);
                    require_same(mx::slice(scores, {r, 0}, {r + 1, vis}), want_s, label + " scores");
                    require_same(mx::slice(keys, {r, 0}, {r + 1, vis}), want_k, label + " keys");
                }
                use_stock(false);
            }
        }
    }
    std::puts("[indexer nax] shared verify rows match one-row MLX scores exact");
}

// Times the production loop of one Indexer layer: query tiles of 64 rows (16 past 64K keys),
// with the stock graph dequantizing the cache once per layer.
double run_layer(bool stock, const Array& iq, const Array& iw, const Array& packed, int start) {
    use_stock(stock);
    const int q_len = iq.shape(0);
    const int max_vis = packed.shape(0);
    const int q_tile = std::min(q_len, max_vis > indexer_long_visible ? indexer_long_query_tile : 64);
    const auto mask = mx::zeros({1, 1}, mx::uint32);
    mx::synchronize();
    const auto t0 = std::chrono::steady_clock::now();
    std::optional<Array> pre;
    if (stock && max_vis <= 262144) pre = dequant_index_k_bf16_gpu(packed, kDim, kGroup);
    std::vector<Array> outs;
    for (int q0 = 0; q0 < q_len; q0 += q_tile) {
        const int qn = std::min(q_tile, q_len - q0);
        auto [s, k] = indexer_score_and_keys_gpu(
            mx::slice(iq, {q0, 0, 0}, {q0 + qn, kHeads, kDim}), mx::slice(iw, {q0, 0}, {q0 + qn, kHeads}),
            packed, mask, start + q0, 1, kBlock, 1, false, kGroup, pre ? &*pre : nullptr);
        outs.push_back(std::move(s));
        outs.push_back(std::move(k));
        if (outs.size() >= 16) {
            mx::eval(outs);
            outs.clear();
        }
    }
    mx::eval(outs);
    mx::synchronize();
    const auto t1 = std::chrono::steady_clock::now();
    use_stock(false);
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void bench() {
    constexpr int pairs = 7;
    std::vector<std::pair<int, int>> cells;
    for (const int q_len : {64, 256, 1024, 4096}) {
        for (const int max_vis : {4096, 16384, 65536}) cells.emplace_back(q_len, max_vis);
    }
    for (const int q_len : {1, 4, 16}) cells.emplace_back(q_len, 65536);
    std::puts("q_len,max_vis,pair,order,stock_ms,nax_ms,stock_peak_mib,nax_peak_mib");
    for (const auto& [q_len, max_vis] : cells) {
        auto iq = quant::fp4_ue8m0_bf16_gpu(synth_array({q_len, kHeads, kDim}, mx::bfloat16, 77u, 0.7f), kGroup);
        auto iw = synth_array({q_len, kHeads}, mx::bfloat16, 78u, 0.7f);
        auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({max_vis, kDim}, mx::bfloat16, 79u, 0.7f), kGroup);
        mx::eval(iq, iw, packed);
        // Causal prefill whose last row sees the whole cache.
        const int start = max_vis - q_len;
        run_layer(true, iq, iw, packed, start);
        run_layer(false, iq, iw, packed, start);
        for (int p = 0; p < pairs; ++p) {
            double t_stock = 0, t_nax = 0;
            size_t peak_stock = 0, peak_nax = 0;
            const auto stock_run = [&] {
                mx::clear_cache();
                mx::reset_peak_memory();
                t_stock = run_layer(true, iq, iw, packed, start);
                peak_stock = mx::get_peak_memory();
            };
            const auto nax_run = [&] {
                mx::clear_cache();
                mx::reset_peak_memory();
                t_nax = run_layer(false, iq, iw, packed, start);
                peak_nax = mx::get_peak_memory();
            };
            if (p % 2 == 0) {
                stock_run();
                nax_run();
            } else {
                nax_run();
                stock_run();
            }
            std::printf("%d,%d,%d,%s,%.4f,%.4f,%.1f,%.1f\n", q_len, max_vis, p, p % 2 == 0 ? "AB" : "BA",
                        t_stock, t_nax, peak_stock / 1048576.0, peak_nax / 1048576.0);
            std::fflush(stdout);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    const bool run_bench = argc == 2 && std::string_view(argv[1]) == "--bench";
    if (argc != 1 && !run_bench) {
        std::fprintf(stderr, "usage: %s [--bench]\n", argv[0]);
        return 2;
    }
    if (!mx::metal::is_available() || !mx::metal::is_nax_available()) {
        if (!run_bench) {
            std::puts("skip: this GPU does not support NAX");
            return 0;
        }
        std::fprintf(stderr, "native_dsv41_indexer_nax: --bench needs a NAX GPU\n");
        return 1;
    }
    mx::set_default_device(mx::Device::gpu);
    try {
        if (run_bench) {
            bench();
            return 0;
        }
        test_split_order();
        test_shared_rows();
        test_parity();
        std::puts("native_dsv41_indexer_nax: all passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "native_dsv41_indexer_nax FAILED: %s\n", e.what());
        return 1;
    }
}
