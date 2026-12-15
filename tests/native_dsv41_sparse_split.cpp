// DeepSeek-V4.1 two-dispatch decode sparse attention parity suite. Every case compares the split
// kernels against the single-row MQA8 kernel and the 64-thread per-head kernel at 0 ULP.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     native/deepseek41.cpp tests/native_dsv41_sparse_split.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_dsv41_sparse_split
//   /tmp/native_dsv41_sparse_split            # parity
//   /tmp/native_dsv41_sparse_split --bench    # production geometry timing

#include "deepseek41.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

std::vector<uint16_t> bf16_bits(const Array& x) {
    auto c = mx::contiguous(mx::astype(x, mx::bfloat16));
    mx::eval(c);
    const auto* p = reinterpret_cast<const uint16_t*>(c.data<mx::bfloat16_t>());
    return std::vector<uint16_t>(p, p + c.size());
}

void require_equal_bits(const Array& a, const Array& b, const std::string& label) {
    const auto pa = bf16_bits(a);
    const auto pb = bf16_bits(b);
    require_true(pa.size() == pb.size(), label + ": shape mismatch");
    for (size_t i = 0; i < pa.size(); ++i) {
        if (pa[i] != pb[i]) {
            std::fprintf(stderr, "FAIL [%s]: index=%zu a=0x%04x b=0x%04x\n", label.c_str(), i, pa[i], pb[i]);
            throw std::runtime_error(label + " diverged");
        }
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

struct Geometry {
    int num_heads;
    int head_dim;
    int window;
    int ring;
    int swa_gs;
    int global_gs;
};

constexpr Geometry kProduction{64, 512, 128, 136, 32, 16};
constexpr Geometry kMini{8, 64, 8, 16, 32, 16};

struct LaneData {
    Array q;
    Array ring;
    Array pool;
};

LaneData make_lane_data(const Geometry& g, int pool_rows, uint32_t seed) {
    LaneData d{synth_array({1, g.num_heads, g.head_dim}, mx::bfloat16, seed, 0.4f),
               quant::pack_fp8_ue8m0_gpu(synth_array({g.ring, g.head_dim}, mx::bfloat16, seed + 1u, 0.5f),
                                         g.swa_gs),
               quant::pack_fp4_e4m3_gpu(synth_array({std::max(pool_rows, 1), g.head_dim}, mx::bfloat16,
                                                    seed + 2u, 0.5f),
                                        g.global_gs)};
    mx::eval(d.q, d.ring, d.pool);
    return d;
}

Array make_topk(int count, int pool_rows, int salt) {
    std::vector<int32_t> ids(static_cast<size_t>(count));
    for (int j = 0; j < count; ++j) {
        ids[static_cast<size_t>(j)] = (j % 17 == 0 || pool_rows == 0) ? -1 : ((j * 137 + salt) % pool_rows);
    }
    return Array(ids.begin(), {1, count}, mx::int32);
}

// Runs one lane through the single-row MQA8 and the 64-thread kernels and requires both to match
// the split output for that lane.
void require_lane_parity(const SparseAttnLane& lane, const Array& split_row, const Array& sink,
                         const Geometry& g, const std::string& label) {
    for (bool mqa8 : {true, false}) {
        const auto ref = sparse_attn_gpu(lane.q, lane.swa_src, lane.global_main, lane.topk_idxs, sink,
                                         lane.start_pos, lane.window_size, lane.ring_size,
                                         lane.swa_valid_start, lane.swa_base, lane.use_ring, lane.has_global,
                                         g.swa_gs, g.global_gs, mqa8);
        require_equal_bits(ref, split_row, label + (mqa8 ? " vs mqa8" : " vs per-head"));
    }
}

SparseAttnLane make_lane(const LaneData& d, const Array& topk, int pos, int valid_start, bool has_global,
                         const Geometry& g) {
    return SparseAttnLane{d.q, d.ring, d.pool, topk, Array(0.0f), pos, g.window, g.ring, valid_start, 0, true,
                          has_global};
}

Array split_one(const SparseAttnLane& lane, const Array& sink, const Geometry& g) {
    return sparse_attn_split_gpu({&lane, 1}, sink, g.swa_gs, g.global_gs);
}

// Q = 0 and sink = 0 give every live slot p = 1. Slot 0 carries 2^24, slots 64 and 65 carry 1 and
// -2^24 in one channel. The stock order rounds 2^24 + 1 back to 2^24 and ends at 0, while merging
// independent per-block PV partial sums ends at 1. The split kernels must give exactly 0.
void test_cancellation_counterexample() {
    const Geometry g = kProduction;
    const int stride = g.head_dim + g.head_dim / g.swa_gs;
    const int pos = 300;
    const int origin = pos - g.window + 1;
    const int channel = 5;
    std::vector<uint8_t> bytes(static_cast<size_t>(g.ring * stride), 0);
    for (int r = 0; r < g.ring; ++r) {
        for (int s = 0; s < g.head_dim / g.swa_gs; ++s) bytes[static_cast<size_t>(r * stride + g.head_dim + s)] = 127;
    }
    auto put = [&](int slot, uint8_t fp8, uint8_t scale) {
        const int row = (origin + slot) % g.ring;
        bytes[static_cast<size_t>(row * stride + channel)] = fp8;
        bytes[static_cast<size_t>(row * stride + g.head_dim + channel / g.swa_gs)] = scale;
    };
    put(0, 0x38, 151);   // +2^24
    put(64, 0x38, 127);  // +1
    put(65, 0xB8, 151);  // -2^24
    Array ring(bytes.begin(), {g.ring, stride}, mx::uint8);
    const LaneData d{mx::zeros({1, g.num_heads, g.head_dim}, mx::bfloat16), ring,
                     quant::pack_fp4_e4m3_gpu(mx::zeros({1, g.head_dim}, mx::bfloat16), g.global_gs)};
    const Array sink = mx::zeros({g.num_heads}, mx::float32);
    const auto lane = make_lane(d, mx::full({1, 1}, -1, mx::int32), pos, 0, false, g);
    const auto out = split_one(lane, sink, g);
    require_lane_parity(lane, out, sink, g, "cancellation counterexample");
    const auto bits = bf16_bits(out);
    for (int h = 0; h < g.num_heads; ++h) {
        require_true(bits[static_cast<size_t>(h * g.head_dim + channel)] == 0u,
                     "cancellation counterexample must keep the stock slot-order result 0");
    }
    std::printf("[split] 2^24, 1, -2^24 cancellation keeps stock order (0, not 1/129)\n");
}

// Slot counts across the 64-slot block edges, SWA wrap, partly live and fully masked windows,
// SWA only and mixed SWA plus global rows, on production and mini geometry.
void test_single_lane_table() {
    int cases = 0;
    for (const Geometry& g : {kProduction, kMini}) {
        const Array sink = synth_array({g.num_heads}, mx::float32, 4101u, 0.4f);
        for (int ratio : {0, 1, 2}) {
            for (int pos : {0, 5, g.window - 1, g.ring - 1, g.ring, 8191}) {
                const int pool_rows = ratio == 0 ? 0 : (pos + 1) / ratio;
                const bool has_global = pool_rows > 0;
                const auto d = make_lane_data(g, pool_rows, 4200u + static_cast<uint32_t>(pos * 3 + ratio));
                for (int count : {1, 63, 64, 65, 512}) {
                    const Array topk = has_global ? make_topk(count, pool_rows, pos / 3)
                                                  : mx::full({1, 1}, -1, mx::int32);
                    for (int live_swa : {0, 1, 63, 64, 65, g.window}) {
                        const int valid_start = std::max(0, pos + 1 - live_swa);
                        const auto lane = make_lane(d, topk, pos, valid_start, has_global, g);
                        const auto label = "head_dim=" + std::to_string(g.head_dim) + " ratio=" +
                                           std::to_string(ratio) + " pos=" + std::to_string(pos) + " topk=" +
                                           std::to_string(count) + " live_swa=" + std::to_string(live_swa);
                        require_lane_parity(lane, split_one(lane, sink, g), sink, g, label);
                        ++cases;
                    }
                    if (!has_global) break;
                }
            }
        }
        // Contiguous SWA source with a base offset instead of the ring.
        const auto d = make_lane_data(g, 64, 4300u);
        auto lane = make_lane(d, make_topk(65, 64, 7), g.ring - 3, 0, true, g);
        lane.use_ring = false;
        lane.swa_base = lane.start_pos - g.window + 1;
        require_lane_parity(lane, split_one(lane, sink, g), sink, g, "contiguous SWA source");
        ++cases;
    }
    std::printf("[split] %d single-lane cases 0-ULP against MQA8 and per-head kernels\n", cases);
}

// Four lanes with their own SWA rings, pools, positions, live windows and top-k widths go through
// one dispatch per pass. Each lane must match its own single-lane kernels.
void test_ragged_lanes() {
    for (const Geometry& g : {kProduction, kMini}) {
        const Array sink = synth_array({g.num_heads}, mx::float32, 4401u, 0.4f);
        struct Spec {
            int pos;
            int live_swa;
            int ratio;
            int topk;
        };
        const std::vector<Spec> specs{
            {8191, g.window, 2, 512},
            {200, 65, 1, 63},
            {3, 4, 0, 1},
            {4095, 0, 1, 65},
            {1024, 32, 1, 128},
            {4097, g.window, 2, 256},
        };
        for (size_t width : {size_t{1}, size_t{2}, size_t{4}, size_t{5}, size_t{6}}) {
            std::vector<LaneData> data;
            std::vector<SparseAttnLane> lanes;
            for (size_t i = 0; i < width; ++i) {
                const auto& s = specs[i];
                const int pool_rows = s.ratio == 0 ? 0 : (s.pos + 1) / s.ratio;
                data.push_back(make_lane_data(g, pool_rows, 4500u + static_cast<uint32_t>(i) * 11u));
            }
            for (size_t i = 0; i < width; ++i) {
                const auto& s = specs[i];
                const int pool_rows = s.ratio == 0 ? 0 : (s.pos + 1) / s.ratio;
                const bool has_global = pool_rows > 0;
                const Array topk = has_global ? make_topk(s.topk, pool_rows, static_cast<int>(i) * 5)
                                              : mx::full({1, 1}, -1, mx::int32);
                lanes.push_back(make_lane(data[i], topk, s.pos, s.pos + 1 - s.live_swa, has_global, g));
            }
            const auto out = sparse_attn_split_gpu(lanes, sink, g.swa_gs, g.global_gs);
            require_true(out.shape(0) == static_cast<int>(width), "split output must have one row per lane");
            for (size_t i = 0; i < width; ++i) {
                const int r = static_cast<int>(i);
                require_lane_parity(lanes[i], mx::slice(out, {r, 0, 0}, {r + 1, g.num_heads, g.head_dim}), sink, g,
                                    "ragged W=" + std::to_string(width) + " lane " + std::to_string(i));
            }
        }
        // Cohort-style 16 rows across 4 sessions sharing swa_src and global_main (single dispatch).
        {
            std::vector<LaneData> sess_data;
            std::vector<SparseAttnLane> cohort_lanes;
            for (int s = 0; s < 4; ++s) {
                sess_data.push_back(make_lane_data(g, 80, 4550u + static_cast<uint32_t>(s) * 13u));
            }
            for (int s = 0; s < 4; ++s) {
                for (int r = 0; r < 4; ++r) {
                    const int pos = 120 + s * 37 + r;
                    const auto q_r = synth_array({1, g.num_heads, g.head_dim}, mx::bfloat16,
                                                 4580u + static_cast<uint32_t>(s * 4 + r), 0.4f);
                    mx::eval(q_r);
                    auto lane = make_lane(sess_data[static_cast<size_t>(s)], make_topk(16 + r * 20, 80, s * 7 + r),
                                          pos, 0, true, g);
                    lane.q = q_r;
                    cohort_lanes.push_back(std::move(lane));
                }
            }
            const auto out = sparse_attn_split_gpu(cohort_lanes, sink, g.swa_gs, g.global_gs);
            require_true(out.shape(0) == 16, "cohort split output must have 16 rows");
            for (int i = 0; i < 16; ++i) {
                require_lane_parity(cohort_lanes[static_cast<size_t>(i)],
                                    mx::slice(out, {i, 0, 0}, {i + 1, g.num_heads, g.head_dim}), sink, g,
                                    "cohort W=16 (4x4) lane " + std::to_string(i));
            }
        }
        // 14 distinct lanes (<= kSparseSplitMaxLanes=16, but 28 unique KV buffers > 26):
        // triggers buffer-budget chunking while staying under the lane ceiling.
        {
            constexpr int distinct_w = 14;
            std::vector<LaneData> distinct_data;
            std::vector<SparseAttnLane> distinct_lanes;
            for (int i = 0; i < distinct_w; ++i) {
                distinct_data.push_back(make_lane_data(g, 48, 4590u + static_cast<uint32_t>(i)));
            }
            for (int i = 0; i < distinct_w; ++i) {
                distinct_lanes.push_back(make_lane(distinct_data[static_cast<size_t>(i)],
                                                   make_topk(8 + i * 5, 48, i), 110 + i, 0, true, g));
            }
            const auto out = sparse_attn_split_gpu(distinct_lanes, sink, g.swa_gs, g.global_gs);
            require_true(out.shape(0) == distinct_w, "buffer-chunked split output must have 14 rows");
            for (int i = 0; i < distinct_w; ++i) {
                require_lane_parity(distinct_lanes[static_cast<size_t>(i)],
                                    mx::slice(out, {i, 0, 0}, {i + 1, g.num_heads, g.head_dim}), sink, g,
                                    "buffer-chunked W=14 lane " + std::to_string(i));
            }
        }
        // Exercise both limits with independent caches and ragged rows sharing a cache.
        for (const auto& [width, rows] : std::array{
                 std::pair{8, 17}, std::pair{16, 32}, std::pair{32, 64}, std::pair{32, 128},
                 std::pair{32, 32}}) {
            std::vector<LaneData> data;
            std::vector<SparseAttnLane> lanes;
            for (int i = 0; i < width; ++i) {
                data.push_back(make_lane_data(g, 40, 4600u + static_cast<uint32_t>(i)));
            }
            for (int i = 0; i < rows; ++i) {
                const int session = i * width / rows;
                lanes.push_back(make_lane(data[static_cast<size_t>(session)],
                                          make_topk(1 + i * 7, 40, i), 100 + i, 0, true, g));
            }
            const auto out = sparse_attn_split_gpu(lanes, sink, g.swa_gs, g.global_gs);
            require_true(out.shape(0) == rows, "split output lost rows across dispatches");
            for (int i = 0; i < rows; ++i) {
                require_lane_parity(lanes[static_cast<size_t>(i)],
                                    mx::slice(out, {i, 0, 0}, {i + 1, g.num_heads, g.head_dim}), sink, g,
                                    "split W=" + std::to_string(width) + " R=" + std::to_string(rows)
                                        + " row " + std::to_string(i));
            }
        }
    }
    std::puts("[split] up to 32 sessions and 128 rows match independent attention at 0 ULP");
}

// Decode timing on production geometry. Each layer feeds the previous output in as Q, so the
// layers run back to back like the decoder. The graph is built first and one timed eval covers
// all layers, so the numbers hold encode and GPU time without graph construction.
void bench_production() {
    const Geometry g = kProduction;
    constexpr int kLayers = 40;
    constexpr int kReps = 15;
    const Array sink = synth_array({g.num_heads}, mx::float32, 4701u, 0.4f);
    for (int ratio : {0, 1, 2}) {
        for (int width : {1, 4}) {
            const int context = 65536;
            const int pool_rows = ratio == 0 ? 0 : context / ratio;
            std::vector<LaneData> data;
            std::vector<SparseAttnLane> lanes;
            for (int i = 0; i < width; ++i) {
                data.push_back(make_lane_data(g, pool_rows, 4800u + static_cast<uint32_t>(i)));
            }
            for (int i = 0; i < width; ++i) {
                const int pos = context - 1 - i * 7;
                const Array topk = pool_rows > 0 ? make_topk(512, pool_rows, pos / 3 + i) : mx::full({1, 1}, -1, mx::int32);
                lanes.push_back(make_lane(data[static_cast<size_t>(i)], topk, pos, 0, pool_rows > 0, g));
            }
            const auto run = [&](int mode) {
                std::vector<SparseAttnLane> cur = lanes;
                std::vector<Array> outs;
                for (int l = 0; l < kLayers; ++l) {
                    outs.clear();
                    if (mode == 2) {
                        const auto o = sparse_attn_split_gpu(cur, sink, g.swa_gs, g.global_gs);
                        for (int i = 0; i < width; ++i) {
                            outs.push_back(width == 1 ? o : mx::slice(o, {i, 0, 0}, {i + 1, g.num_heads, g.head_dim}));
                        }
                    } else {
                        for (const auto& lane : cur) {
                            outs.push_back(mode == 1 ? split_one(lane, sink, g)
                                                     : sparse_attn_gpu(lane.q, lane.swa_src, lane.global_main,
                                                                       lane.topk_idxs, sink, lane.start_pos,
                                                                       lane.window_size, lane.ring_size,
                                                                       lane.swa_valid_start, lane.swa_base,
                                                                       lane.use_ring, lane.has_global, g.swa_gs,
                                                                       g.global_gs, true));
                        }
                    }
                    for (int i = 0; i < width; ++i) cur[static_cast<size_t>(i)].q = outs[static_cast<size_t>(i)];
                }
                return outs;
            };
            const char* names[3] = {"mqa8_per_lane", "split_per_lane", "split_batched"};
            std::array<std::vector<double>, 3> samples;
            std::array<std::vector<Array>, 3> finals;
            for (int rep = -3; rep < kReps; ++rep) {
                for (int k = 0; k < 3; ++k) {
                    const int mode = (rep + k + 3) % 3;
                    auto outs = run(mode);
                    const auto start = std::chrono::steady_clock::now();
                    mx::eval(outs);
                    const double us = std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now() - start).count();
                    if (rep >= 0) samples[static_cast<size_t>(mode)].push_back(us / kLayers);
                    finals[static_cast<size_t>(mode)] = std::move(outs);
                }
            }
            std::array<double, 3> med{};
            std::array<double, 3> p90{};
            for (int k = 0; k < 3; ++k) {
                auto& s = samples[static_cast<size_t>(k)];
                std::sort(s.begin(), s.end());
                med[static_cast<size_t>(k)] = s[s.size() / 2];
                p90[static_cast<size_t>(k)] = s[(s.size() * 9) / 10];
            }
            for (int k = 0; k < 3; ++k) {
                std::printf("ratio=%d W=%d context=%d %-15s median_us_per_layer=%8.2f p90=%8.2f speedup_vs_mqa8=%.3fx\n",
                            ratio, width, context, names[k], med[static_cast<size_t>(k)], p90[static_cast<size_t>(k)],
                            med[0] / med[static_cast<size_t>(k)]);
            }
            for (int i = 0; i < width; ++i) {
                require_equal_bits(finals[0][static_cast<size_t>(i)], finals[2][static_cast<size_t>(i)],
                                   "bench chained 40-layer output");
                require_equal_bits(finals[1][static_cast<size_t>(i)], finals[2][static_cast<size_t>(i)],
                                   "bench chained 40-layer output");
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        mx::set_default_device(mx::Device::gpu);
        if (argc == 2 && std::string_view(argv[1]) == "--bench") {
            bench_production();
            return 0;
        }
        test_cancellation_counterexample();
        test_single_lane_table();
        test_ragged_lanes();
        std::printf("ALL DSV41 SPARSE SPLIT CASES PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "DSV41 SPARSE SPLIT FAILED: %s\n", e.what());
        return 1;
    }
}
