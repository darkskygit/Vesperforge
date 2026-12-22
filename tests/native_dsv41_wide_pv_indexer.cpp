// DeepSeek-V4.1 shared load attention and indexer parity suite. Every case compares a kernel that
// reuses one KV row or key tile across more heads or query rows against the stock kernel at 0 ULP.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     native/deepseek41.cpp tests/native_dsv41_wide_pv_indexer.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_dsv41_wide_pv_indexer
//   /tmp/native_dsv41_wide_pv_indexer          # parity
//   /tmp/native_dsv41_wide_pv_indexer --bench  # AB/BA timing of the shared kernels

#include "deepseek41.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace vf;
using namespace vf::dsv41;

void require_true(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "ASSERTION FAILED: %s\n", msg.c_str());
        throw std::runtime_error(msg);
    }
}

template <typename T>
std::vector<T> host_copy(const Array& x) {
    auto c = mx::contiguous(x);
    mx::eval(c);
    const auto* p = c.data<T>();
    return std::vector<T>(p, p + c.size());
}

std::vector<uint16_t> bf16_bits(const Array& x) {
    auto c = mx::contiguous(x);
    mx::eval(c);
    const auto* p = reinterpret_cast<const uint16_t*>(c.data<mx::bfloat16_t>());
    return std::vector<uint16_t>(p, p + c.size());
}

void require_equal_bits(const Array& a, const Array& b, const std::string& label) {
    require_true(a.dtype() == b.dtype() && a.shape() == b.shape(), label + ": shape or dtype mismatch");
    const auto na = a.nbytes();
    auto ca = mx::contiguous(a);
    auto cb = mx::contiguous(b);
    mx::eval(ca, cb);
    const auto* pa = static_cast<const uint8_t*>(ca.data<void>());
    const auto* pb = static_cast<const uint8_t*>(cb.data<void>());
    for (size_t i = 0; i < na; ++i) {
        if (pa[i] != pb[i]) {
            std::fprintf(stderr, "FAIL [%s]: byte=%zu a=0x%02x b=0x%02x\n", label.c_str(), i, pa[i], pb[i]);
            throw std::runtime_error(label + " diverged");
        }
    }
}

void require_finite_bf16(const Array& x, const std::string& label) {
    for (uint16_t b : bf16_bits(x)) {
        require_true((b & 0x7F80u) != 0x7F80u, label + ": output is not finite");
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

// Sets every byte of the listed rows to 0xFF. A NaN scale makes any read of them visible.
Array poison_rows(const Array& packed, const std::vector<uint8_t>& poisoned) {
    auto bytes = host_copy<uint8_t>(packed);
    const int rows = packed.shape(0);
    const int stride = packed.shape(1);
    for (int r = 0; r < rows; ++r) {
        if (poisoned[static_cast<size_t>(r)]) {
            std::fill_n(bytes.begin() + static_cast<ptrdiff_t>(r) * stride, stride, uint8_t{0xFF});
        }
    }
    return Array(bytes.begin(), {rows, stride}, mx::uint8);
}

class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value) : name_(name) {
        if (const char* old = std::getenv(name)) old_ = old;
        if (value) {
            setenv(name, value, 1);
        } else {
            unsetenv(name);
        }
    }
    ~ScopedEnv() {
        if (old_) {
            setenv(name_, old_->c_str(), 1);
        } else {
            unsetenv(name_);
        }
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    const char* name_;
    std::optional<std::string> old_;
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

constexpr int kHeads = 64, kDim = 512, kSwaGs = 32, kGlobalGs = 16;

// ============================================================================
// Decode split PV: one threadgroup for all 64 heads against 8-head threadgroups.
// ============================================================================

struct SplitLaneData {
    Array q, ring, pool;
};

constexpr int kWindow = 128, kRing = 136;

void test_split_pv_all_heads() {
    const Array sink = synth_array({kHeads}, mx::float32, 7301u, 0.6f);
    const Array inv_freqs = synth_array({32}, mx::float32, 7302u, 0.01f);
    int checked = 0;
    // The all-head switch only controls the shared-V kernel below four rows.
    for (const char* shape : {static_cast<const char*>(nullptr), "0", "1"}) {
        const ScopedEnv env("VESPERFORGE_DSV41_SPLIT_PV_ALL_HEADS", shape);
        const std::string shape_name = shape ? shape : "auto";
        for (int lanes_n : {1, 2, 3, 4, 5, 7, 8, 16, 24}) {
            const auto pv = sparse_split_pv_layout(lanes_n, kHeads, kDim, true);
            const auto label = "shape=" + shape_name + " lanes=" + std::to_string(lanes_n);
            require_true(pv.simd == (lanes_n >= 4), label + " selected the wrong PV kernel");
            if (lanes_n < 4 && shape) {
                require_true(pv.heads_per_thread == (shape_name == "1" ? 8 : 2), label + " wrong head count");
            }
            const auto stock = sparse_split_pv_layout(lanes_n, kHeads, kDim, false);
            require_true(!stock.simd && stock.heads_per_thread == 1, label + " expected 8-head control");
        }
        if (!shape && device_gpu_cores() >= 10) {
            require_true(sparse_split_pv_layout(1, kHeads, kDim, true).heads_per_thread == 2,
                         "one lane must use the 16-head threadgroups on a GPU with at least 10 cores");
        }
        for (int lanes_n : {1, 2, 3, 4, 5, 8, 16, 23, 24}) {
            for (int top : {512, 77}) {
                constexpr int pool_rows = 4096;
                std::vector<SplitLaneData> data;
                std::vector<SparseAttnLane> lanes;
                for (int i = 0; i < lanes_n; ++i) {
                    const uint32_t seed = 7400u + static_cast<uint32_t>(i) * 11u + static_cast<uint32_t>(top);
                    std::vector<int32_t> ids(static_cast<size_t>(top));
                    std::vector<uint8_t> poison(pool_rows, 1);
                    for (int j = 0; j < top; ++j) {
                        const int id = (j % 23 == 5) ? -1 : (j * 131 + i * 17) % pool_rows;
                        ids[static_cast<size_t>(j)] = id;
                        if (id >= 0) poison[static_cast<size_t>(id)] = 0;
                    }
                    auto pool = quant::pack_fp4_e4m3_gpu(
                        synth_array({pool_rows, kDim}, mx::bfloat16, seed + 2u, 0.5f), kGlobalGs);
                    data.push_back({synth_array({1, kHeads, kDim}, mx::bfloat16, seed, 0.4f),
                                    quant::pack_fp8_ue8m0_gpu(synth_array({kRing, kDim}, mx::bfloat16, seed + 1u, 0.5f),
                                                              kSwaGs),
                                    poison_rows(pool, poison)});
                    const int pos = 66000 + i * 3;
                    lanes.push_back(SparseAttnLane{data.back().q, data.back().ring, data.back().pool,
                                                   Array(ids.begin(), {1, top}, mx::int32), Array(0.0f), pos, kWindow,
                                                   kRing, 0, 0, true, true});
                }
                const auto chunks = sparse_attn_split_qk_chunks(lanes, kSwaGs, kGlobalGs);
                for (bool rope : {false, true}) {
                    const Array* freqs = rope ? &inv_freqs : nullptr;
                    const int rope_dim = rope ? 64 : 0;
                    const auto stock = sparse_attn_split_pv_chunks(chunks, sink, kHeads, kDim, false, freqs, rope_dim);
                    const auto wide = sparse_attn_split_pv_chunks(chunks, sink, kHeads, kDim, true, freqs, rope_dim);
                    const std::string label = "shape=" + shape_name + " lanes=" + std::to_string(lanes_n) +
                                              " top=" + std::to_string(top) + (rope ? " rope" : "");
                    require_equal_bits(stock, wide, label + " wide vs 8 heads");
                    require_finite_bf16(wide, label);
                    ++checked;
                }
            }
        }
    }
    std::printf("[split pv all heads] PASS (%d cases)\n", checked);
}

// ============================================================================
// Prefill indexer: 64-row tiles at every prefix length.
// ============================================================================

constexpr int kIdxHeads = 32, kIdxDim = 128, kIdxGroup = 32, kIdxBlock = 8;

struct IndexerInputs {
    Array iq, iw, packed, mask;
};

IndexerInputs make_indexer_inputs(int rows, int visible, int start, int ratio, bool masked, uint32_t seed) {
    auto iq = synth_array({rows, kIdxHeads, kIdxDim}, mx::bfloat16, seed, 0.7f);
    auto iw = synth_array({rows, kIdxHeads}, mx::bfloat16, seed + 1u, 0.7f);
    auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({visible, kIdxDim}, mx::bfloat16, seed + 2u, 0.7f), kIdxGroup);
    // Rows outside every visible prefix carry NaN bytes.
    std::vector<uint8_t> poison(static_cast<size_t>(visible), 0);
    const int max_vis = (start + rows) / ratio;
    for (int r = max_vis; r < visible; ++r) poison[static_cast<size_t>(r)] = 1;
    packed = poison_rows(packed, poison);
    Array mask = mx::zeros({1, 1}, mx::uint32);
    if (masked) {
        const int words = ((visible + kIdxBlock - 1) / kIdxBlock + 31) / 32;
        std::vector<uint32_t> bits(static_cast<size_t>(rows) * words);
        uint32_t x = seed + 3u;
        for (auto& w : bits) {
            x = x * 1664525u + 1013904223u;
            w = x | 0x80000001u;
        }
        mask = Array(bits.begin(), {rows, words}, mx::uint32);
    }
    IndexerInputs in{iq, iw, packed, mask};
    mx::eval(in.iq, in.iw, in.packed, in.mask);
    return in;
}

void test_indexer_wide_tiles() {
    if (!indexer_nax_route(mx::bfloat16, kIdxHeads, kIdxDim, kIdxGroup)) {
        std::printf("[indexer wide tiles] SKIP (no NAX)\n");
        return;
    }
    int checked = 0;
    struct Case {
        int rows, visible, start, ratio;
        bool masked;
    };
    for (const auto& c : {Case{64, 3001, 2937, 1, false}, Case{65, 3001, 2936, 1, true}, Case{130, 2600, 5000, 2, true},
                          Case{191, 9000, 17800, 2, false}, Case{64, 20017, 19953, 1, true}}) {
        const auto in = make_indexer_inputs(c.rows, c.visible, c.start, c.ratio, c.masked, 9500u + c.rows);
        const int words = c.masked ? in.mask.shape(1) : 1;
        const auto label = "rows=" + std::to_string(c.rows) + " visible=" + std::to_string(c.visible);
        std::vector<Array> narrow, wide;
        for (const bool is_wide : {false, true}) {
            ScopedEnv bm64("VESPERFORGE_DSV41_INDEXER_BM64", is_wide ? nullptr : "0");
            auto [scores, keys] = indexer_score_and_keys_gpu(in.iq, in.iw, in.packed, in.mask, c.start, c.ratio,
                                                             kIdxBlock, words, c.masked, kIdxGroup);
            auto iq_flat = mx::reshape(in.iq, {c.rows * kIdxHeads, kIdxDim});
            auto shards = indexer_score_bf16_shards<false>(iq_flat, in.iw, in.packed, in.mask, c.rows, kIdxHeads,
                                                           kIdxDim, 8192, c.start, c.ratio, kIdxBlock, words,
                                                           c.masked, kIdxGroup, nullptr);
            auto& dst = is_wide ? wide : narrow;
            dst.push_back(scores);
            dst.push_back(keys);
            for (auto& k : shards.keys) dst.push_back(k);
        }
        for (size_t i = 0; i < narrow.size(); ++i) {
            require_equal_bits(narrow[i], wide[i], label + " wide output " + std::to_string(i));
        }
        ++checked;
    }
    std::printf("[indexer wide tiles] PASS (%d cases)\n", checked);
}

// ============================================================================
// Benchmarks
// ============================================================================

template <typename Run>
std::pair<double, double> abba(const char* env, const char* a, const char* b, int reps, Run&& run) {
    std::vector<double> ta, tb;
    for (int rep = -6; rep < reps; ++rep) {
        const std::array<const char*, 2> order = (rep & 1) == 0 ? std::array{a, b} : std::array{b, a};
        for (const char* v : order) {
            ScopedEnv scoped(env, v);
            mx::synchronize();
            const auto t0 = std::chrono::steady_clock::now();
            run();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (rep >= 0) (v == a ? ta : tb).push_back(ms);
        }
    }
    return {median(ta), median(tb)};
}

void bench_split_pv() {
    constexpr int pool_rows = 4096, top = 512, layers = 40;
    const Array sink = synth_array({kHeads}, mx::float32, 6301u, 0.6f);
    for (int lanes_n : {1, 2, 3}) {
        std::vector<SplitLaneData> data;
        std::vector<SparseAttnLane> lanes;
        for (int i = 0; i < lanes_n; ++i) {
            const uint32_t seed = 6400u + static_cast<uint32_t>(i) * 13u;
            std::vector<int32_t> ids(static_cast<size_t>(top));
            for (int j = 0; j < top; ++j) ids[static_cast<size_t>(j)] = (j * 131 + i * 17) % pool_rows;
            data.push_back({synth_array({1, kHeads, kDim}, mx::bfloat16, seed, 0.4f),
                            quant::pack_fp8_ue8m0_gpu(synth_array({kRing, kDim}, mx::bfloat16, seed + 1u, 0.5f), kSwaGs),
                            quant::pack_fp4_e4m3_gpu(synth_array({pool_rows, kDim}, mx::bfloat16, seed + 2u, 0.5f),
                                                     kGlobalGs)});
            lanes.push_back(SparseAttnLane{data.back().q, data.back().ring, data.back().pool,
                                           Array(ids.begin(), {1, top}, mx::int32), Array(0.0f), 66000 + i, kWindow,
                                           kRing, 0, 0, true, true});
        }
        const auto chunks = sparse_attn_split_qk_chunks(lanes, kSwaGs, kGlobalGs);
        std::vector<Array> pre;
        for (const auto& ch : chunks) {
            pre.push_back(ch.scores);
            pre.push_back(ch.kv);
            pre.push_back(ch.params);
        }
        mx::eval(pre);
        auto run = [&] {
            std::vector<Array> outs;
            for (int l = 0; l < layers; ++l) {
                outs.push_back(sparse_attn_split_pv_chunks(chunks, sink, kHeads, kDim, true));
            }
            mx::eval(outs);
        };
        const auto [base, cand] = abba("VESPERFORGE_DSV41_SPLIT_PV_ALL_HEADS", "0", "1", 24, run);
        std::printf("split pv N=%d total_k=%d: stock %.4f ms | all heads %.4f ms | delta %+.1f%%\n", lanes_n,
                    kWindow + top, base / layers, cand / layers, (cand - base) / base * 100.0);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        mx::set_default_device(mx::Device::gpu);
        if (argc == 2 && std::string_view(argv[1]) == "--bench") {
            bench_split_pv();
            return 0;
        }
        test_split_pv_all_heads();
        test_indexer_wide_tiles();
        std::printf("ALL DSV41 SHARED ATTENTION AND INDEXER CASES PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "DSV41 SHARED ATTENTION AND INDEXER FAILED: %s\n", e.what());
        return 1;
    }
}
