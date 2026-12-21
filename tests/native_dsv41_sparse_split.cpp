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
//   /tmp/native_dsv41_sparse_split --bench-w32 # W=32 full selection QK/PV/chain A/B timing
//   /tmp/native_dsv41_sparse_split --bench-swa-write # 40-layer W=32/W=4/W=1 swa_write AB/BA timing

#include "deepseek41.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

Array make_topk_full(int count, int pool_rows, int salt) {
    require_true(pool_rows >= count, "make_topk_full requires pool_rows >= count");
    std::vector<int32_t> ids(static_cast<size_t>(count));
    std::vector<uint8_t> seen(static_cast<size_t>(pool_rows), 0);
    for (int j = 0; j < count; ++j) {
        const int idx = (j * 137 + salt) % pool_rows;
        require_true(idx >= 0 && idx < pool_rows && seen[static_cast<size_t>(idx)] == 0,
                     "make_topk_full must produce distinct valid indices");
        seen[static_cast<size_t>(idx)] = 1;
        ids[static_cast<size_t>(j)] = idx;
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
    // Also place the cancellation lane in every chunk of a W=32 multi-chunk wide PV dispatch.
    std::vector<LaneData> wide_data;
    std::vector<SparseAttnLane> wide_lanes;
    for (int i = 0; i < 32; ++i) {
        wide_data.push_back(make_lane_data(g, 32, 4150u + static_cast<uint32_t>(i)));
    }
    for (int i = 0; i < 32; ++i) {
        if (i == 0 || i == 13 || i == 26) {
            wide_lanes.push_back(lane);
        } else {
            wide_lanes.push_back(make_lane(wide_data[static_cast<size_t>(i)], make_topk(64, 32, i), 200 + i, 0, true, g));
        }
    }
    const auto qk_chunks = sparse_attn_split_qk_chunks(wide_lanes, g.swa_gs, g.global_gs);
    require_true(qk_chunks.size() == 3, "W=32 cancellation case must span 3 QK chunks");
    const auto wide_new = sparse_attn_split_pv_chunks(qk_chunks, sink, g.num_heads, g.head_dim, true);
    const auto wide_old = sparse_attn_split_pv_chunks(qk_chunks, sink, g.num_heads, g.head_dim, false);
    require_equal_bits(wide_old, wide_new, "W=32 cancellation wide 16-head vs 8-head 3-chunk");
    for (int r : {0, 13, 26}) {
        const auto row_bits = bf16_bits(mx::slice(wide_new, {r, 0, 0}, {r + 1, g.num_heads, g.head_dim}));
        for (int h = 0; h < g.num_heads; ++h) {
            require_true(row_bits[static_cast<size_t>(h * g.head_dim + channel)] == 0u,
                         "W=32 wide PV cancellation must keep the stock slot-order result 0");
        }
    }
    std::printf("[split] 2^24, 1, -2^24 cancellation keeps stock order (0, not 1/129) in 1-lane and W=32 wide PV\n");
}

std::vector<uint32_t> f32_bits(const Array& x) {
    auto c = mx::contiguous(x);
    mx::eval(c);
    const auto* p = reinterpret_cast<const uint32_t*>(c.data<float>());
    return std::vector<uint32_t>(p, p + c.size());
}

// The 64-head QK pass reduces eight heads at once with a reduce-scatter in the simd_sum lane order.
// Two 32-head launches of the same Q and KV take the per-head simd_sum path. Their FP32 scores must
// match bit for bit, including lane partials 2^24, 1, -2^24 inside one SIMD group, masked slots and
// a tail block, so every GPU that runs this suite checks that the two reduction trees agree.
void test_qk_reduce_scatter_matches_simd_sum() {
    const Geometry g = kProduction;
    const int stride = g.head_dim + g.head_dim / g.swa_gs;
    // Every SWA row dequantizes to 1.0 in every channel (FP8 0x38 with a UE8M0 scale of 2^0).
    std::vector<uint8_t> ones(static_cast<size_t>(g.ring * stride), 0x38);
    for (int r = 0; r < g.ring; ++r) {
        for (int c = 0; c < g.head_dim / g.swa_gs; ++c) ones[static_cast<size_t>(r * stride + g.head_dim + c)] = 127;
    }
    const Array ring(ones.begin(), {g.ring, stride}, mx::uint8);
    constexpr int pool_rows = 300;
    constexpr int topk_k = 77;
    int checked = 0;
    // Widths 1, 3 and 12 run QK tiles of 8, 16 and 32 slots.
    for (int width : {1, 3, 12}) {
        std::vector<LaneData> data;
        std::vector<SparseAttnLane> full;
        for (int i = 0; i < width; ++i) {
            auto d = make_lane_data(g, pool_rows, 6100u + static_cast<uint32_t>(i));
            // Lanes 0, 1 and 2 of a SIMD group hold channels 0..7, 8..15 and 16..23 of their half.
            std::vector<float> q(static_cast<size_t>(g.num_heads * g.head_dim));
            const Array q_rand = mx::astype(d.q, mx::float32);
            mx::eval(q_rand);
            std::copy(q_rand.data<float>(), q_rand.data<float>() + q.size(), q.begin());
            for (int h : {0, 9, 37, 63}) {
                const int base = h * g.head_dim + ((h & 1) ? g.head_dim / 2 : 0);
                std::fill(q.begin() + h * g.head_dim, q.begin() + (h + 1) * g.head_dim, 0.0f);
                q[static_cast<size_t>(base)] = 16777216.0f;
                q[static_cast<size_t>(base + 8)] = 1.0f;
                q[static_cast<size_t>(base + 16)] = -16777216.0f;
            }
            d.q = mx::astype(Array(q.begin(), {1, g.num_heads, g.head_dim}, mx::float32), mx::bfloat16);
            d.ring = ring;
            mx::eval(d.q);
            data.push_back(std::move(d));
        }
        for (int i = 0; i < width; ++i) {
            const Array topk = make_topk(topk_k, pool_rows, 31 * i + 7);
            full.push_back(make_lane(data[static_cast<size_t>(i)], topk, 500 + i, 0, true, g));
        }
        const auto chunks = sparse_attn_split_qk_chunks(full, g.swa_gs, g.global_gs);
        require_true(chunks.size() == 1, "reduce-scatter case must fit one QK chunk");
        const int half = g.num_heads / 2;
        std::vector<Array> half_scores;
        std::vector<Array> half_kv;
        for (int part = 0; part < 2; ++part) {
            std::vector<SparseAttnLane> lanes = full;
            for (auto& l : lanes) {
                l.q = mx::contiguous(mx::slice(l.q, {0, part * half, 0}, {1, (part + 1) * half, g.head_dim}));
            }
            const auto c = sparse_attn_split_qk_chunks(lanes, g.swa_gs, g.global_gs);
            require_true(c.size() == 1, "32-head case must fit one QK chunk");
            half_scores.push_back(c[0].scores);
            half_kv.push_back(c[0].kv);
        }
        const Array ref = mx::concatenate(half_scores, 1);
        require_true(ref.shape() == chunks[0].scores.shape(), "64-head and 2x32-head score shapes differ");
        const auto got = f32_bits(chunks[0].scores);
        const auto want = f32_bits(ref);
        const int score_stride = ref.shape(2);
        const int total_slots = g.window + topk_k;
        for (int l = 0; l < width; ++l) {
            for (int h = 0; h < g.num_heads; ++h) {
                for (int slot = 0; slot < total_slots; ++slot) {
                    const size_t idx = (static_cast<size_t>(l) * g.num_heads + h) * score_stride + slot;
                    if (got[idx] != want[idx]) {
                        std::fprintf(stderr, "FAIL [W=%d lane=%d head=%d slot=%d] 64h=0x%08x 2x32h=0x%08x\n", width, l,
                                     h, slot, got[idx], want[idx]);
                        throw std::runtime_error("reduce-scatter scores diverged from simd_sum");
                    }
                    ++checked;
                }
            }
        }
        const auto live_kv = [&](const Array& kv) {
            return mx::slice(kv, {0, 0, 0}, {width, total_slots, g.head_dim});
        };
        require_equal_bits(live_kv(half_kv[0]), live_kv(chunks[0].kv),
                           "W=" + std::to_string(width) + " dequantized KV rows");
    }
    std::printf("[split] 64-head reduce-scatter QK scores match 2x32-head simd_sum at 0 ULP (%d scores, "
                "2^24/1/-2^24 lanes, masked slots, tail block)\n",
                checked);
}

// W=13/14 chunk boundary and W=16/32 full selection (SWA 128 + Global 512 unmasked): assert strict
// 0-ULP between the wide PV pass and the 8-head per-chunk PV path, including the env toggle
// through sparse_attn_split_gpu and multi-batch wide PV tails (9 and 10 chunks).
void test_wide_pv_full_selection() {
    const Geometry g = kProduction;
    const Array sink = synth_array({g.num_heads}, mx::float32, 4651u, 0.4f);
    static_assert(sparse_split_pv_slice(23, kProduction.head_dim, true) == 256);
    static_assert(sparse_split_pv_slice(24, kProduction.head_dim, true) == 512);
    for (int width : {13, 14, 16, 32}) {
        const int slice = width == 32 ? 512 : 256;
        require_true(sparse_split_pv_slice(width, g.head_dim, true) == slice,
                     "unexpected PV slice for W=" + std::to_string(width));
        const int pool_rows = 1024;
        std::vector<LaneData> data;
        std::vector<SparseAttnLane> lanes;
        for (int i = 0; i < width; ++i) {
            data.push_back(make_lane_data(g, pool_rows, 4660u + static_cast<uint32_t>(i) * 7u));
        }
        for (int i = 0; i < width; ++i) {
            const int pos = 2047 - i * 3;
            lanes.push_back(
                make_lane(data[static_cast<size_t>(i)], make_topk_full(512, pool_rows, i * 11), pos, 0, true, g));
        }
        const auto qk_chunks = sparse_attn_split_qk_chunks(lanes, g.swa_gs, g.global_gs);
        const size_t expected_chunks = width == 13 ? 1u : (width <= 16 ? 2u : 3u);
        require_true(qk_chunks.size() == expected_chunks,
                     "unexpected QK chunk count for W=" + std::to_string(width));
        if (width == 14) {
            require_true(qk_chunks[0].lanes == 7 && qk_chunks[1].lanes == 7,
                         "W=14 distinct lanes must balance as 7+7");
        } else if (width == 16) {
            require_true(qk_chunks[0].lanes == 8 && qk_chunks[1].lanes == 8,
                         "W=16 distinct lanes must balance as 8+8");
        } else if (width == 32) {
            require_true(qk_chunks[0].lanes == 11 && qk_chunks[1].lanes == 11 && qk_chunks[2].lanes == 10,
                         "W=32 distinct lanes must balance as 11+11+10");
        }
        const auto out_new = sparse_attn_split_pv_chunks(qk_chunks, sink, g.num_heads, g.head_dim, true);
        const auto out_old = sparse_attn_split_pv_chunks(qk_chunks, sink, g.num_heads, g.head_dim, false);
        require_equal_bits(out_old, out_new, "W=" + std::to_string(width) + " full-selection wide vs narrow PV");
        for (int r : {0, width / 2, width - 1}) {
            require_lane_parity(lanes[static_cast<size_t>(r)],
                                mx::slice(out_new, {r, 0, 0}, {r + 1, g.num_heads, g.head_dim}), sink, g,
                                "W=" + std::to_string(width) + " full-selection lane " + std::to_string(r));
        }
        if (width == 32) {
            const char* prev = std::getenv("VESPERFORGE_DSV41_SPARSE_PV_WIDE");
            const std::optional<std::string> saved = prev ? std::optional<std::string>(prev) : std::nullopt;
            struct EnvRestore {
                std::optional<std::string> val;
                ~EnvRestore() {
                    if (val) setenv("VESPERFORGE_DSV41_SPARSE_PV_WIDE", val->c_str(), 1);
                    else unsetenv("VESPERFORGE_DSV41_SPARSE_PV_WIDE");
                }
            } restore{saved};
            setenv("VESPERFORGE_DSV41_SPARSE_PV_WIDE", "0", 1);
            const auto env_off = sparse_attn_split_gpu(lanes, sink, g.swa_gs, g.global_gs);
            unsetenv("VESPERFORGE_DSV41_SPARSE_PV_WIDE");
            const auto env_on = sparse_attn_split_gpu(lanes, sink, g.swa_gs, g.global_gs);
            require_equal_bits(out_old, env_off, "W=32 sparse_attn_split_gpu env=0 vs 8-head");
            require_equal_bits(out_new, env_on, "W=32 sparse_attn_split_gpu env unset vs 16-head");
        }
    }
    // Exercise the >8 chunk wide PV batching tail on mini geometry:
    // 144 rows -> 9 chunks (8 + 1 single-chunk tail), 160 rows -> 10 chunks (8 + 2 chunk_map reset).
    {
        const Geometry mg = kMini;
        const Array msink = synth_array({mg.num_heads}, mx::float32, 4681u, 0.4f);
        std::vector<LaneData> data;
        for (int s = 0; s < 32; ++s) {
            data.push_back(make_lane_data(mg, 40, 4690u + static_cast<uint32_t>(s)));
        }
        for (const auto& [rows, expected_chunks] : std::array{std::pair{144, size_t{9}}, std::pair{160, size_t{10}}}) {
            std::vector<SparseAttnLane> lanes;
            lanes.reserve(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) {
                const int session = r * 32 / rows;
                lanes.push_back(make_lane(data[static_cast<size_t>(session)],
                                          make_topk(1 + (r % 19) * 3, 40, r), 100 + r, 0, true, mg));
            }
            const auto qk_chunks = sparse_attn_split_qk_chunks(lanes, mg.swa_gs, mg.global_gs);
            require_true(qk_chunks.size() == expected_chunks,
                         "unexpected QK chunk count for mini R=" + std::to_string(rows));
            const auto out_new = sparse_attn_split_pv_chunks(qk_chunks, msink, mg.num_heads, mg.head_dim, true);
            const auto out_old = sparse_attn_split_pv_chunks(qk_chunks, msink, mg.num_heads, mg.head_dim, false);
            require_equal_bits(out_old, out_new, "mini R=" + std::to_string(rows) + " wide PV vs 8-head");
            for (int r = 0; r < rows; ++r) {
                require_lane_parity(lanes[static_cast<size_t>(r)],
                                    mx::slice(out_new, {r, 0, 0}, {r + 1, mg.num_heads, mg.head_dim}), msink, mg,
                                    "mini R=" + std::to_string(rows) + " row " + std::to_string(r));
            }
        }
    }
    std::printf("[split] W=13/14/16/32 full selection (SWA 128 + Global 512/512) and 9/10-chunk wide PV are 0-ULP\n");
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

// Verify fused inverse RoPE and zero-copy batched Q/TopK (including SWA-only !any_has_global
// and short topk_k < 64) match the reference split + separate inverse RoPE at 0 ULP across
// all QK_TILE (8/16/32/64) and H_PER_T (1/2/4) regimes.
void test_fused_inv_rope_and_zero_copy() {
    for (const Geometry& g : {kProduction, kMini}) {
        const int rope_dim = (g.head_dim >= 512) ? 64 : 16;
        const Array inv_freqs = rope::inv_freqs_array(
            rope::compute_inv_freqs(rope_dim, 10000.0f, 0, 1.0f, 32, 1));
        const Array sink = synth_array({g.num_heads}, mx::float32, 4751u, 0.4f);

        for (int width : {1, 4, 8, 13, 14, 16, 32}) {
            const int pool_rows = 1024;
            std::vector<LaneData> data;
            std::vector<int32_t> positions;
            data.reserve(static_cast<size_t>(width));
            positions.reserve(static_cast<size_t>(width));
            for (int i = 0; i < width; ++i) {
                data.push_back(make_lane_data(g, pool_rows, 4760u + static_cast<uint32_t>(i) * 9u));
                positions.push_back(2047 - i * 5);
            }
            const Array pos_arr(positions.data(), {width}, mx::int32);
            const Array q_batched = synth_array({width, g.num_heads, g.head_dim}, mx::bfloat16, 4799u + uint32_t(width), 0.4f);
            mx::eval(q_batched);

            for (int topk_mode : {0, 1, 2}) {
                // mode 0: !any_has_global (SWA-only like L0/L1)
                // mode 1: short topk_k = 13 (< 64)
                // mode 2: full topk_k = 512
                const bool has_global = (topk_mode != 0);
                const int topk_k = (topk_mode == 0) ? 1 : (topk_mode == 1 ? 13 : 512);
                std::vector<Array> topk_rows;
                std::vector<SparseAttnLane> lanes;
                topk_rows.reserve(static_cast<size_t>(width));
                lanes.reserve(static_cast<size_t>(width));
                for (int i = 0; i < width; ++i) {
                    Array tk = has_global ? make_topk(topk_k, pool_rows, i * 17 + topk_mode)
                                          : mx::full({1, 1}, -1, mx::int32);
                    topk_rows.push_back(tk);
                    auto lane = make_lane(data[static_cast<size_t>(i)], tk, positions[static_cast<size_t>(i)],
                                          0, has_global, g);
                    lane.q = mx::slice(q_batched, {i, 0, 0}, {i + 1, g.num_heads, g.head_dim});
                    lanes.push_back(std::move(lane));
                }
                const Array topk_batched = (width == 1) ? topk_rows[0] : mx::contiguous(mx::concatenate(topk_rows, 0));

                const Array ref_unrot = sparse_attn_split_gpu(lanes, sink, g.swa_gs, g.global_gs);
                const Array ref_rot = rope::apply_partial_traditional_gpu(
                    ref_unrot, inv_freqs, pos_arr, rope_dim, true);
                const Array fused = sparse_attn_split_gpu(
                    lanes, sink, g.swa_gs, g.global_gs,
                    &q_batched, has_global ? &topk_batched : nullptr,
                    &inv_freqs, rope_dim);
                const std::string label = "fused inv_rope + zero_copy D=" + std::to_string(g.head_dim) +
                                          " W=" + std::to_string(width) + " mode=" + std::to_string(topk_mode);
                require_equal_bits(ref_rot, fused, label);
            }
        }
    }
    std::puts("[split] fused inverse RoPE and zero-copy Q/TopK (W=1..32, SWA-only/short/full) are 0-ULP");
}

// Verify single-float QK score storage (shape [n, H, score_stride]), QK two-half cancellation,
// 2B-offset unaligned Q, tail blocks, expired SWA prefix, and NaN-poisoned Metal allocator pool
// across W=1/13/14/32 at strict 0-ULP against MQA8 and per-head kernels.
void test_qk_float1_and_nan_pool() {
    const Geometry g = kProduction;
    const int rope_dim = 64;
    const Array inv_freqs = rope::inv_freqs_array(
        rope::compute_inv_freqs(rope_dim, 10000.0f, 0, 1.0f, 32, 1));
    const Array sink = synth_array({g.num_heads}, mx::float32, 4811u, 0.4f);

    // 1. QK two-half cancellation: channel 0 (sg=0) and channel 256 (sg=1) carry +/-2^24 and +1
    // so half0 + half1 exercises FP32 rounding and exact cancellation at 0 ULP.
    {
        const int stride = g.head_dim + g.head_dim / g.swa_gs;
        const int pos = 300;
        const int origin = pos - g.window + 1;
        std::vector<uint8_t> bytes(static_cast<size_t>(g.ring * stride), 0);
        for (int r = 0; r < g.ring; ++r) {
            for (int s = 0; s < g.head_dim / g.swa_gs; ++s) {
                bytes[static_cast<size_t>(r * stride + g.head_dim + s)] = 127;
            }
        }
        auto put = [&](int slot, int ch, uint8_t fp8, uint8_t scale) {
            const int row = (origin + slot) % g.ring;
            bytes[static_cast<size_t>(row * stride + ch)] = fp8;
            bytes[static_cast<size_t>(row * stride + g.head_dim + ch / g.swa_gs)] = scale;
        };
        // Slot 0: half0 = +2^24, half1 = -2^24 -> 0
        put(0, 0, 0x38, 151);
        put(0, 256, 0xB8, 151);
        // Slot 1: half0 = +2^24, half1 = +1 -> rounds to +2^24
        put(1, 0, 0x38, 151);
        put(1, 256, 0x38, 127);
        // Slot 64: half0 = -2^24, half1 = +2^24 -> 0
        put(64, 0, 0xB8, 151);
        put(64, 256, 0x38, 151);
        Array ring(bytes.begin(), {g.ring, stride}, mx::uint8);
        std::vector<float> q_vals(static_cast<size_t>(g.num_heads * g.head_dim), 0.0f);
        for (int h = 0; h < g.num_heads; ++h) {
            q_vals[static_cast<size_t>(h * g.head_dim + 0)] = 1.0f;
            q_vals[static_cast<size_t>(h * g.head_dim + 256)] = 1.0f;
        }
        Array q = mx::astype(Array(q_vals.begin(), {1, g.num_heads, g.head_dim}, mx::float32), mx::bfloat16);
        const LaneData d{q, ring, quant::pack_fp4_e4m3_gpu(mx::zeros({1, g.head_dim}, mx::bfloat16), g.global_gs)};
        const auto lane = make_lane(d, mx::full({1, 1}, -1, mx::int32), pos, 0, false, g);
        const auto chunks = sparse_attn_split_qk_chunks({&lane, 1}, g.swa_gs, g.global_gs);
        require_true(chunks.size() == 1 && chunks[0].scores.ndim() == 3 &&
                         chunks[0].scores.dtype() == mx::float32 &&
                         chunks[0].scores.shape(0) == 1 &&
                         chunks[0].scores.shape(1) == g.num_heads &&
                         chunks[0].scores.shape(2) == 128,
                     "single-float QK score buffer must have 3D shape [n, H, score_stride]");
        const auto out = sparse_attn_split_pv_chunks(chunks, sink, g.num_heads, g.head_dim, true);
        require_lane_parity(lane, out, sink, g, "QK two-half cancellation float1");
    }

    // 2. Poison Metal allocator pool with NaN buffers matching score and KV output shapes,
    // then run tail blocks, expired SWA prefix, 2B-offset unaligned Q, and W=1/4/13/14/16/32.
    for (int width : {1, 4, 13, 14, 16, 32}) {
        const int pool_rows = 256;
        const int topk_k = 65;  // Non-64-aligned tail block (total_slots = 128 + 65 = 193, score_stride = 256).
        const int score_stride = 256;
        {
            const float qnan = std::numeric_limits<float>::quiet_NaN();
            const int chunk_n = (width == 32) ? 11 : (width == 16) ? 8 : (width == 14) ? 7 : width;
            std::vector<Array> poison;
            for (int k = 0; k < 6; ++k) {
                poison.push_back(mx::full({chunk_n, g.num_heads, score_stride}, qnan, mx::float32));
                poison.push_back(mx::full({chunk_n, score_stride, g.head_dim}, qnan, mx::bfloat16));
            }
            mx::eval(poison);
            mx::synchronize();
        }

        std::vector<LaneData> data;
        std::vector<SparseAttnLane> lanes;
        std::vector<int32_t> pos_vec;
        std::vector<Array> topk_rows;
        data.reserve(static_cast<size_t>(width));
        lanes.reserve(static_cast<size_t>(width));
        pos_vec.reserve(static_cast<size_t>(width));
        topk_rows.reserve(static_cast<size_t>(width));

        // 2B-offset row-contiguous q_batched slice.
        const int q_elems = width * g.num_heads * g.head_dim;
        const Array q_raw = synth_array({q_elems + 1}, mx::bfloat16, 4820u + static_cast<uint32_t>(width), 0.4f);
        mx::eval(q_raw);
        const Array q_2b = mx::reshape(mx::slice(q_raw, {1}, {q_elems + 1}), {width, g.num_heads, g.head_dim});
        mx::eval(q_2b);
        require_true(q_2b.flags().row_contiguous && q_2b.offset() == 2, "expected 2B-offset q_batched");

        for (int i = 0; i < width; ++i) {
            data.push_back(make_lane_data(g, pool_rows, 4840u + static_cast<uint32_t>(width * 37 + i)));
            const int pos = 511 - i * 3;
            pos_vec.push_back(pos);
            // Mix fully expired SWA prefix (live_swa=0), partial prefix (live_swa=1, 63), and full SWA.
            const int live_swa = (i % 4 == 0) ? 0 : (i % 4 == 1) ? 1 : (i % 4 == 2) ? 63 : g.window;
            const int valid_start = pos + 1 - live_swa;
            Array tk = make_topk(topk_k, pool_rows, i * 19 + width);
            topk_rows.push_back(tk);
            auto lane = make_lane(data[static_cast<size_t>(i)], tk, pos, valid_start, true, g);
            lane.q = mx::slice(q_2b, {i, 0, 0}, {i + 1, g.num_heads, g.head_dim});
            lanes.push_back(std::move(lane));
        }
        const Array pos_arr(pos_vec.data(), {width}, mx::int32);
        const Array topk_batched = (width == 1) ? topk_rows[0] : mx::contiguous(mx::concatenate(topk_rows, 0));

        const auto chunks_f1 = sparse_attn_split_qk_chunks(lanes, g.swa_gs, g.global_gs, &q_2b, &topk_batched);
        for (const auto& c : chunks_f1) {
            require_true(c.scores.ndim() == 3 && c.scores.dtype() == mx::float32,
                         "chunk scores must be 3D float32");
        }
        const auto out_wide = sparse_attn_split_pv_chunks(chunks_f1, sink, g.num_heads, g.head_dim, true);
        const auto out_narrow = sparse_attn_split_pv_chunks(chunks_f1, sink, g.num_heads, g.head_dim, false);
        require_equal_bits(out_narrow, out_wide, "NaN-pool W=" + std::to_string(width) + " narrow vs wide");

        const auto out_rope = sparse_attn_split_pv_chunks(chunks_f1, sink, g.num_heads, g.head_dim, true,
                                                          &inv_freqs, rope_dim);
        const auto ref_rope = rope::apply_partial_traditional_gpu(out_wide, inv_freqs, pos_arr, rope_dim, true);
        require_equal_bits(ref_rope, out_rope, "NaN-pool W=" + std::to_string(width) + " fused inv_rope");

        for (int r : {0, width / 2, width - 1}) {
            require_lane_parity(lanes[static_cast<size_t>(r)],
                                mx::slice(out_wide, {r, 0, 0}, {r + 1, g.num_heads, g.head_dim}), sink, g,
                                "NaN-pool W=" + std::to_string(width) + " lane " + std::to_string(r));
        }
    }
    std::puts("[split] single-float scores, QK cancellation, 2B-offset Q, expired prefix, tail block and NaN pool are 0-ULP");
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

// W=32 full selection (SWA 128 + Global 512) AB/BA microbenchmark for QK, PV and 40-layer chain.
void bench_w32_wide_pv() {
    const Geometry g = kProduction;
    constexpr int kWidth = 32;
    constexpr int kLayers = 40;
    constexpr int kReps = 12;
    const int pool_rows = 2048;
    const Array sink = synth_array({g.num_heads}, mx::float32, 4901u, 0.4f);
    std::vector<LaneData> data;
    std::vector<SparseAttnLane> lanes;
    for (int i = 0; i < kWidth; ++i) {
        data.push_back(make_lane_data(g, pool_rows, 4910u + static_cast<uint32_t>(i) * 5u));
    }
    for (int i = 0; i < kWidth; ++i) {
        const int pos = 4095 - i * 3;
        lanes.push_back(
            make_lane(data[static_cast<size_t>(i)], make_topk_full(512, pool_rows, i * 13 + 7), pos, 0, true, g));
    }

    auto stats = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return std::pair{v[v.size() / 2], v[(v.size() * 9) / 10]};
    };

    // 1. QK alone (40-layer equivalent batch of dispatches, timed per layer in ms).
    std::vector<double> qk_ms;
    for (int rep = -3; rep < kReps; ++rep) {
        std::vector<Array> outs;
        outs.reserve(kLayers * 6u);
        for (int l = 0; l < kLayers; ++l) {
            auto chunks = sparse_attn_split_qk_chunks(lanes, g.swa_gs, g.global_gs);
            for (auto& c : chunks) {
                outs.push_back(std::move(c.scores));
                outs.push_back(std::move(c.kv));
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        mx::eval(outs);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (rep >= 0) qk_ms.push_back(ms);
    }

    // 2. PV alone (pre-evaluated QK chunks, AB/BA interleaved: old 8-head 3-chunk vs new 16-head 1-chunk).
    auto base_chunks = sparse_attn_split_qk_chunks(lanes, g.swa_gs, g.global_gs);
    {
        std::vector<Array> to_eval;
        for (const auto& c : base_chunks) {
            to_eval.push_back(c.scores);
            to_eval.push_back(c.kv);
            to_eval.push_back(c.params);
        }
        mx::eval(to_eval);
    }
    std::array<std::vector<double>, 2> pv_ms;
    std::optional<Array> pv_last_old;
    std::optional<Array> pv_last_new;
    for (int rep = -3; rep < kReps; ++rep) {
        const std::array<int, 2> order = (rep & 1) == 0 ? std::array{0, 1} : std::array{1, 0};
        for (int mode : order) {
            const bool wide = (mode == 1);
            std::vector<Array> outs;
            outs.reserve(kLayers);
            for (int l = 0; l < kLayers; ++l) {
                outs.push_back(sparse_attn_split_pv_chunks(base_chunks, sink, g.num_heads, g.head_dim, wide));
            }
            const auto t0 = std::chrono::steady_clock::now();
            mx::eval(outs);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (rep >= 0) pv_ms[static_cast<size_t>(mode)].push_back(ms);
            if (wide) pv_last_new = outs.back();
            else pv_last_old = outs.back();
        }
    }
    require_equal_bits(*pv_last_old, *pv_last_new, "bench_w32 PV old vs new");

    // 3. Full 40-layer chain (AB/BA interleaved):
    //    old = per-lane Q/TopK + 8-head 3-chunk PV + separate inverse RoPE
    //    new = zero-copy Q/TopK + H_PER_T=4 1-chunk PV with fused inverse RoPE
    const int rope_dim = 64;
    const Array inv_freqs = rope::inv_freqs_array(
        rope::compute_inv_freqs(rope_dim, 10000.0f, 0, 1.0f, 32, 1));
    std::vector<int32_t> pos_vec(kWidth);
    std::vector<Array> q_init_rows;
    std::vector<Array> topk_init_rows;
    q_init_rows.reserve(kWidth);
    topk_init_rows.reserve(kWidth);
    for (int i = 0; i < kWidth; ++i) {
        pos_vec[static_cast<size_t>(i)] = lanes[static_cast<size_t>(i)].start_pos;
        q_init_rows.push_back(lanes[static_cast<size_t>(i)].q);
        topk_init_rows.push_back(lanes[static_cast<size_t>(i)].topk_idxs);
    }
    const Array pos_arr(pos_vec.data(), {kWidth}, mx::int32);
    const Array q_batched_init = mx::contiguous(mx::concatenate(q_init_rows, 0));
    const Array topk_batched = mx::contiguous(mx::concatenate(topk_init_rows, 0));
    mx::eval(inv_freqs, pos_arr, q_batched_init, topk_batched);

    std::array<std::vector<double>, 2> chain_ms;
    std::optional<Array> chain_last_old;
    std::optional<Array> chain_last_new;
    for (int rep = -3; rep < kReps; ++rep) {
        const std::array<int, 2> order = (rep & 1) == 0 ? std::array{0, 1} : std::array{1, 0};
        for (int mode : order) {
            const bool is_new = (mode == 1);
            std::vector<SparseAttnLane> cur = lanes;
            Array q_cur = q_batched_init;
            std::optional<Array> o;
            for (int l = 0; l < kLayers; ++l) {
                if (is_new) {
                    auto chunks = sparse_attn_split_qk_chunks(cur, g.swa_gs, g.global_gs, &q_cur, &topk_batched);
                    q_cur = sparse_attn_split_pv_chunks(chunks, sink, g.num_heads, g.head_dim, true,
                                                        &inv_freqs, rope_dim);
                    o = q_cur;
                } else {
                    auto chunks = sparse_attn_split_qk_chunks(cur, g.swa_gs, g.global_gs);
                    Array raw = sparse_attn_split_pv_chunks(chunks, sink, g.num_heads, g.head_dim, false);
                    o = rope::apply_partial_traditional_gpu(raw, inv_freqs, pos_arr, rope_dim, true);
                    for (int i = 0; i < kWidth; ++i) {
                        cur[static_cast<size_t>(i)].q = mx::slice(*o, {i, 0, 0}, {i + 1, g.num_heads, g.head_dim});
                    }
                }
            }
            const auto t0 = std::chrono::steady_clock::now();
            mx::eval(*o);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (rep >= 0) chain_ms[static_cast<size_t>(mode)].push_back(ms);
            if (is_new) chain_last_new = *o;
            else chain_last_old = *o;
        }
    }
    require_equal_bits(*chain_last_old, *chain_last_new, "bench_w32 40-layer chain old vs new");

    const auto [qk_med, qk_p90] = stats(qk_ms);
    const auto [pv_old_med, pv_old_p90] = stats(pv_ms[0]);
    const auto [pv_new_med, pv_new_p90] = stats(pv_ms[1]);
    const auto [ch_old_med, ch_old_p90] = stats(chain_ms[0]);
    const auto [ch_new_med, ch_new_p90] = stats(chain_ms[1]);
    const double pv_delta_pct = (pv_new_med - pv_old_med) / pv_old_med * 100.0;
    const double ch_delta_pct = (ch_new_med - ch_old_med) / ch_old_med * 100.0;

    std::printf("[bench-w32] W=%d layers=%d SWA=%d Global=512 (0-ULP verified)\n", kWidth, kLayers, g.window);
    std::printf("  QK    (40L): median=%7.2f ms (p90=%7.2f ms) | per-layer=%6.3f ms\n",
                qk_med, qk_p90, qk_med / kLayers);
    std::printf("  PV old(40L): median=%7.2f ms (p90=%7.2f ms) | per-layer=%6.3f ms\n",
                pv_old_med, pv_old_p90, pv_old_med / kLayers);
    std::printf("  PV new(40L): median=%7.2f ms (p90=%7.2f ms) | per-layer=%6.3f ms | delta=%+.2f%% (%.3fx)\n",
                pv_new_med, pv_new_p90, pv_new_med / kLayers, pv_delta_pct, pv_old_med / pv_new_med);
    std::printf("  Chain old  : median=%7.2f ms (p90=%7.2f ms) | per-layer=%6.3f ms\n",
                ch_old_med, ch_old_p90, ch_old_med / kLayers);
    std::printf("  Chain new  : median=%7.2f ms (p90=%7.2f ms) | per-layer=%6.3f ms | delta=%+.2f%% (%.3fx)\n",
                ch_new_med, ch_new_p90, ch_new_med / kLayers, ch_delta_pct, ch_old_med / ch_new_med);
}

void require_equal_u8(const Array& a, const Array& b, const std::string& label) {
    auto ca = mx::contiguous(a);
    auto cb = mx::contiguous(b);
    mx::eval(ca, cb);
    require_true(ca.dtype() == mx::uint8 && cb.dtype() == mx::uint8, label + ": expected uint8");
    require_true(ca.shape() == cb.shape(), label + ": shape mismatch");
    const auto* pa = ca.data<uint8_t>();
    const auto* pb = cb.data<uint8_t>();
    for (size_t i = 0; i < ca.size(); ++i) {
        if (pa[i] != pb[i]) {
            std::fprintf(stderr, "FAIL [%s]: byte index=%zu a=0x%02x b=0x%02x\n",
                         label.c_str(), i, static_cast<unsigned>(pa[i]), static_cast<unsigned>(pb[i]));
            throw std::runtime_error(label + " byte mismatch");
        }
    }
}

void test_swa_write_cohort_zero_ulp() {
    const int head_dim = 512;
    const int rope_dim = 64;
    const int swa_gs = 32;
    const int swa_stride = head_dim + head_dim / swa_gs;
    const int window = 128;
    const int ring_size = 144;
    const Array inv_freqs = rope::inv_freqs_array(
        rope::compute_inv_freqs(rope_dim, 10000.0f, 0, 1.0f, 32, 1));
    mx::eval(inv_freqs);

    // 1. Empty batch.
    {
        std::vector<int> empty_starts;
        std::vector<PagedSwaRing*> empty_rings;
        Array empty_wkv = mx::zeros({0, head_dim}, mx::bfloat16);
        auto out = swa_write_cohort_gpu(empty_wkv, inv_freqs, empty_starts, empty_rings, rope_dim, swa_gs);
        require_true(out.empty(), "swa_write empty batch");
    }

    // 2. Widths 1, 4, 8, 13, 14, 16, 28, 29, 32 with wrap-around boundaries and COW marks.
    for (const int width : {1, 4, 8, 13, 14, 16, 28, 29, 32}) {
        std::vector<PagedSwaRing> rings_stock;
        std::vector<PagedSwaRing> rings_fused;
        rings_stock.reserve(static_cast<size_t>(width));
        rings_fused.reserve(static_cast<size_t>(width));
        std::vector<PagedSwaRing*> ptrs_stock(static_cast<size_t>(width));
        std::vector<PagedSwaRing*> ptrs_fused(static_cast<size_t>(width));
        std::vector<int> starts(static_cast<size_t>(width));
        std::vector<SwaRingMark> marks;
        marks.reserve(static_cast<size_t>(width));
        std::vector<Array> orig_bytes;
        orig_bytes.reserve(static_cast<size_t>(width));

        const std::array<int, 8> boundary_pos{0, 1, ring_size - 2, ring_size - 1, ring_size, ring_size + 1,
                                              2 * ring_size - 1, 131072};
        for (int i = 0; i < width; ++i) {
            rings_stock.emplace_back(ring_size, window, swa_stride);
            rings_fused.emplace_back(ring_size, window, swa_stride);
            Array init_packed = quant::pack_fp8_ue8m0_gpu(
                synth_array({ring_size, head_dim}, mx::bfloat16, 8100u + static_cast<uint32_t>(i) * 7u, 0.75f),
                swa_gs);
            mx::eval(init_packed);
            rings_stock.back().write_rows_gpu(0, init_packed);
            rings_fused.back().write_rows_gpu(0, init_packed);
            mx::eval(rings_stock.back().ring_array(), rings_fused.back().ring_array());
            if ((i & 1) == 0) {
                marks.push_back(rings_fused.back().capture_cow());
                orig_bytes.push_back(mx::copy(rings_fused.back().ring_array()));
                mx::eval(orig_bytes.back());
            }
            ptrs_stock[static_cast<size_t>(i)] = &rings_stock[static_cast<size_t>(i)];
            ptrs_fused[static_cast<size_t>(i)] = &rings_fused[static_cast<size_t>(i)];
            starts[static_cast<size_t>(i)] = boundary_pos[static_cast<size_t>(i) % boundary_pos.size()] + i * 3;
        }

        const Array wkv = synth_array({width, head_dim}, mx::bfloat16, 8200u + static_cast<uint32_t>(width), 1.25f);
        mx::eval(wkv);

        auto out_stock = swa_write_cohort_stock(wkv, inv_freqs, starts, ptrs_stock, rope_dim, swa_gs);
        auto out_fused = swa_write_cohort_gpu(wkv, inv_freqs, starts, ptrs_fused, rope_dim, swa_gs);
        require_true(out_stock.size() == static_cast<size_t>(width) && out_fused.size() == static_cast<size_t>(width),
                     "swa_write output count");
        for (int i = 0; i < width; ++i) {
            require_true(rings_stock[static_cast<size_t>(i)].length() == rings_fused[static_cast<size_t>(i)].length(),
                         "swa_write length mismatch W=" + std::to_string(width));
            require_equal_u8(out_fused[static_cast<size_t>(i)], out_stock[static_cast<size_t>(i)],
                             "swa_write W=" + std::to_string(width) + " lane=" + std::to_string(i));
        }

        // Verify COW marks were not mutated by batched write.
        size_t m = 0;
        for (int i = 0; i < width; i += 2) {
            rings_fused[static_cast<size_t>(i)].restore_cow(marks[m]);
            require_equal_u8(rings_fused[static_cast<size_t>(i)].ring_array(), orig_bytes[m],
                             "swa_write COW restore W=" + std::to_string(width));
            ++m;
        }
    }

    // 3. Offset slice + duplicate ring pointers (including same-slot overwrite) + mixed ring_size.
    // Evaluate the full output graphs upfront so chunk-to-chunk aliasing cannot hide behind serial eval.
    {
        constexpr int kWidth = 6;
        const Array big_wkv = synth_array({kWidth + 5, head_dim}, mx::bfloat16, 8301u, 1.0f);
        const Array offset_wkv = mx::slice(big_wkv, {3, 0}, {3 + kWidth, head_dim});
        PagedSwaRing s0(144, 128, swa_stride), s1(136, 128, swa_stride), s2(144, 128, swa_stride);
        PagedSwaRing f0(144, 128, swa_stride), f1(136, 128, swa_stride), f2(144, 128, swa_stride);
        mx::eval(s0.ring_array(), s1.ring_array(), s2.ring_array(),
                 f0.ring_array(), f1.ring_array(), f2.ring_array());
        std::vector<PagedSwaRing*> ptrs_s{&s0, &s1, &s0, &s2, &s1, &s2};
        std::vector<PagedSwaRing*> ptrs_f{&f0, &f1, &f0, &f2, &f1, &f2};
        // Lanes 0 and 2 overwrite the exact same slot (143 % 144 == 287 % 144 == 143) on ring 0.
        std::vector<int> starts{143, 135, 287, 0, 136, 144};
        auto os = swa_write_cohort_stock(offset_wkv, inv_freqs, starts, ptrs_s, rope_dim, swa_gs);
        auto of = swa_write_cohort_gpu(offset_wkv, inv_freqs, starts, ptrs_f, rope_dim, swa_gs);
        mx::eval(os);
        mx::eval(of);
        for (int i = 0; i < kWidth; ++i) {
            require_equal_u8(of[static_cast<size_t>(i)], os[static_cast<size_t>(i)],
                             "swa_write offset/dup/mixed lane=" + std::to_string(i));
        }
    }

    // 3b. External handle and lazy consumer preservation on evaluated exclusive rings (W=4).
    // Copy initial bytes into independent host vectors so only the tested handle or lazy consumer
    // holds a reference to each ring's ArrayDesc before swa_write_cohort_gpu runs.
    {
        constexpr int kWidth = 4;
        std::vector<PagedSwaRing> rings;
        std::vector<PagedSwaRing*> ptrs;
        std::vector<Array> saved_old;
        std::vector<std::vector<uint8_t>> saved_host;
        std::vector<Array> lazy_consumers;
        std::vector<int32_t> expected_sums;
        rings.reserve(kWidth);
        ptrs.reserve(kWidth);
        saved_host.reserve(kWidth);
        expected_sums.reserve(kWidth);
        for (int i = 0; i < kWidth; ++i) {
            rings.emplace_back(ring_size, window, swa_stride);
            Array init_packed = quant::pack_fp8_ue8m0_gpu(
                synth_array({ring_size, head_dim}, mx::bfloat16, 8350u + static_cast<uint32_t>(i) * 3u, 0.8f),
                swa_gs);
            rings.back().write_rows_gpu(0, init_packed);
            mx::eval(rings.back().ring_array());
            {
                const Array snap = mx::contiguous(rings.back().ring_array());
                mx::eval(snap);
                const auto* p = snap.data<uint8_t>();
                saved_host.emplace_back(p, p + snap.size());
                int32_t s = 0;
                for (uint8_t b : saved_host.back()) s += static_cast<int32_t>(b);
                expected_sums.push_back(s);
            }
            mx::synchronize();
            // Hold an external handle on lanes 0 and 2, and a lazy consumer on lanes 1 and 3.
            if ((i & 1) == 0) {
                saved_old.push_back(rings.back().ring_array());
            } else {
                lazy_consumers.push_back(mx::sum(mx::astype(rings.back().ring_array(), mx::int32)));
            }
        }
        for (int i = 0; i < kWidth; ++i) ptrs.push_back(&rings[static_cast<size_t>(i)]);
        const Array wkv_new = synth_array({kWidth, head_dim}, mx::bfloat16, 8399u, 2.5f);
        std::vector<int> starts{0, 1, 2, 3};
        auto out_new = swa_write_cohort_gpu(wkv_new, inv_freqs, starts, ptrs, rope_dim, swa_gs);
        mx::eval(out_new);
        mx::eval(saved_old);
        mx::eval(lazy_consumers);
        auto check_host = [](const Array& got, const std::vector<uint8_t>& exp, const std::string& label) {
            auto c = mx::contiguous(got);
            mx::eval(c);
            require_true(c.size() == exp.size(), label + ": size mismatch");
            const auto* p = c.data<uint8_t>();
            for (size_t idx = 0; idx < exp.size(); ++idx) {
                if (p[idx] != exp[idx]) {
                    throw std::runtime_error(label + " mutated at byte " + std::to_string(idx));
                }
            }
        };
        check_host(saved_old[0], saved_host[0], "swa_write external handle lane 0 preserved");
        check_host(saved_old[1], saved_host[2], "swa_write external handle lane 2 preserved");
        for (size_t k = 0; k < 2; ++k) {
            const int got = lazy_consumers[k].item<int32_t>();
            const int exp = expected_sums[k * 2 + 1];
            require_true(got == exp, "swa_write lazy consumer preserved");
        }
    }

    // 4. Non-production mini geometry with odd ring_size=15 (15 * 66 = 990 bytes, 990 % 16 == 14)
    // and active COW mark to force the swa_copy_bytes path.
    {
        const int mini_dim = 64;
        const int mini_rope = 16;
        const int mini_gs = 32;
        const int mini_ring = 15;
        const int mini_stride = mini_dim + mini_dim / mini_gs;  // 66, so 15 * 66 = 990 (not mod 16)
        const Array mini_inv = rope::inv_freqs_array(
            rope::compute_inv_freqs(mini_rope, 10000.0f, 0, 1.0f, 32, 1));
        const Array mini_wkv = synth_array({4, mini_dim}, mx::bfloat16, 8401u, 1.1f);
        std::vector<PagedSwaRing> rs, rf;
        std::vector<PagedSwaRing*> ps, pf;
        std::vector<SwaRingMark> marks;
        std::vector<Array> orig_bytes;
        std::vector<int> starts{0, 14, 15, 31};
        for (int i = 0; i < 4; ++i) {
            rs.emplace_back(mini_ring, 8, mini_stride);
            rf.emplace_back(mini_ring, 8, mini_stride);
            Array init_packed = quant::pack_fp8_ue8m0_gpu(
                synth_array({mini_ring, mini_dim}, mx::bfloat16, 8410u + static_cast<uint32_t>(i), 0.6f),
                mini_gs);
            rs.back().write_rows_gpu(0, init_packed);
            rf.back().write_rows_gpu(0, init_packed);
            mx::eval(rs.back().ring_array(), rf.back().ring_array());
            marks.push_back(rf.back().capture_cow());
            orig_bytes.push_back(mx::copy(rf.back().ring_array()));
            mx::eval(orig_bytes.back());
        }
        for (int i = 0; i < 4; ++i) {
            ps.push_back(&rs[static_cast<size_t>(i)]);
            pf.push_back(&rf[static_cast<size_t>(i)]);
        }
        auto os = swa_write_cohort_stock(mini_wkv, mini_inv, starts, ps, mini_rope, mini_gs);
        auto of = swa_write_cohort_gpu(mini_wkv, mini_inv, starts, pf, mini_rope, mini_gs);
        mx::eval(os);
        mx::eval(of);
        for (int i = 0; i < 4; ++i) {
            require_equal_u8(of[static_cast<size_t>(i)], os[static_cast<size_t>(i)],
                             "swa_write mini odd ring=15 stride=66 swa_copy_bytes lane=" + std::to_string(i));
            rf[static_cast<size_t>(i)].restore_cow(marks[static_cast<size_t>(i)]);
            require_equal_u8(rf[static_cast<size_t>(i)].ring_array(), orig_bytes[static_cast<size_t>(i)],
                             "swa_write mini COW restore lane=" + std::to_string(i));
        }
    }

    // 4b. Upfront argument validation throws std::invalid_argument on both GPU and CPU without mutating rings.
    {
        auto expect_invalid = [](auto&& fn, const std::string& label) {
            bool threw = false;
            try {
                fn();
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            require_true(threw, "expected std::invalid_argument for " + label);
        };
        const Array wkv_ok = synth_array({2, head_dim}, mx::bfloat16, 8450u, 0.5f);
        const Array wkv_extra = synth_array({3, head_dim}, mx::bfloat16, 8451u, 0.5f);
        PagedSwaRing r_ok(ring_size, window, swa_stride);
        PagedSwaRing r_empty;
        PagedSwaRing r_bad_stride(ring_size, window, swa_stride + 16);
        mx::eval(wkv_ok, wkv_extra, r_ok.ring_array(), r_bad_stride.ring_array());
        const Array saved = mx::copy(r_ok.ring_array());
        mx::eval(saved);
        const int saved_len = r_ok.length();
        const Array short_inv = mx::slice(inv_freqs, {0}, {rope_dim / 2 - 1});

        for (const auto dev : {mx::Device::gpu, mx::Device::cpu}) {
            const auto saved_dev = mx::default_device();
            mx::set_default_device(dev);
            try {
                expect_invalid([&] {
                    swa_write_cohort_gpu(wkv_ok, inv_freqs, {0, -1}, {&r_ok, &r_ok}, rope_dim, swa_gs);
                }, "negative start");
                expect_invalid([&] {
                    swa_write_cohort_gpu(wkv_ok, inv_freqs, {0, std::numeric_limits<int>::max()},
                                         {&r_ok, &r_ok}, rope_dim, swa_gs);
                }, "INT_MAX start");
                expect_invalid([&] {
                    swa_write_cohort_gpu(wkv_ok, inv_freqs, {0, 1}, {&r_ok, nullptr}, rope_dim, swa_gs);
                }, "null ring");
                expect_invalid([&] {
                    swa_write_cohort_gpu(wkv_ok, inv_freqs, {0, 1}, {&r_ok, &r_empty}, rope_dim, swa_gs);
                }, "default-constructed empty-page ring");
                expect_invalid([&] {
                    swa_write_cohort_gpu(wkv_extra, inv_freqs, {0, 1}, {&r_ok, &r_ok}, rope_dim, swa_gs);
                }, "extra wkv rows");
                expect_invalid([&] {
                    swa_write_cohort_gpu(wkv_ok, inv_freqs, {0}, {&r_ok, &r_ok}, rope_dim, swa_gs);
                }, "starts/rings mismatch");
                expect_invalid([&] {
                    swa_write_cohort_gpu(wkv_ok, inv_freqs, {0, 1}, {&r_ok, &r_ok}, rope_dim, 31);
                }, "odd swa_gs");
                expect_invalid([&] {
                    swa_write_cohort_gpu(wkv_ok, short_inv, {0, 1}, {&r_ok, &r_ok}, rope_dim, swa_gs);
                }, "short inv_freqs");
                expect_invalid([&] {
                    swa_write_cohort_gpu(wkv_ok, inv_freqs, {0, 1}, {&r_ok, &r_bad_stride}, rope_dim, swa_gs);
                }, "bad ring stride");
            } catch (...) {
                mx::set_default_device(saved_dev);
                throw;
            }
            mx::set_default_device(saved_dev);
        }
        require_true(r_ok.length() == saved_len, "invalid inputs must not mutate ring length");
        require_equal_u8(r_ok.ring_array(), saved, "invalid inputs must not mutate rings");
    }

    // 5. CPU fallback matches GPU 0-ULP.
    {
        const int width = 4;
        const Array wkv = synth_array({width, head_dim}, mx::bfloat16, 8501u, 0.9f);
        mx::eval(wkv);
        std::vector<PagedSwaRing> rg, rc;
        std::vector<PagedSwaRing*> pg, pc;
        std::vector<int> starts{0, 143, 144, 511};
        for (int i = 0; i < width; ++i) {
            rg.emplace_back(ring_size, window, swa_stride);
            rc.emplace_back(ring_size, window, swa_stride);
        }
        for (int i = 0; i < width; ++i) {
            pg.push_back(&rg[static_cast<size_t>(i)]);
            pc.push_back(&rc[static_cast<size_t>(i)]);
        }
        auto og = swa_write_cohort_gpu(wkv, inv_freqs, starts, pg, rope_dim, swa_gs);
        mx::eval(og);

        const auto saved_dev = mx::default_device();
        mx::set_default_device(mx::Device::cpu);
        std::vector<Array> oc;
        try {
            oc = swa_write_cohort_gpu(wkv, inv_freqs, starts, pc, rope_dim, swa_gs);
            mx::eval(oc);
        } catch (...) {
            mx::set_default_device(saved_dev);
            throw;
        }
        mx::set_default_device(saved_dev);
        for (int i = 0; i < width; ++i) {
            require_equal_u8(oc[static_cast<size_t>(i)], og[static_cast<size_t>(i)],
                             "swa_write CPU fallback lane=" + std::to_string(i));
        }
    }

    // 6. Independent scalar 0-ULP reference check for rope::apply_partial_traditional_gpu
    // (both overloads, forward & inverse, 2B-offset slice, non-contiguous transposed input).
    {
        auto rope_scalar_ref = [](const Array& x, const std::vector<float>& inv_vec,
                                  const std::vector<int>& pos_vec, int rdim, bool inverse) {
            auto xc = mx::contiguous(mx::astype(x, mx::bfloat16));
            mx::eval(xc);
            const int n = xc.shape(0);
            const int heads = (xc.ndim() == 3) ? xc.shape(1) : 1;
            const int dim = xc.shape(-1);
            const int nope_dim = dim - rdim;
            const auto* src = xc.data<mx::bfloat16_t>();
            std::vector<mx::bfloat16_t> dst(xc.size());
            for (int t = 0; t < n; ++t) {
                const float pos = static_cast<float>(pos_vec[static_cast<size_t>(t)]);
                for (int h = 0; h < heads; ++h) {
                    const size_t base = (static_cast<size_t>(t) * static_cast<size_t>(heads) +
                                         static_cast<size_t>(h)) * static_cast<size_t>(dim);
                    for (int c = 0; c < nope_dim; ++c) {
                        dst[base + static_cast<size_t>(c)] = src[base + static_cast<size_t>(c)];
                    }
                    for (int c = nope_dim; c < dim; c += 2) {
                        const int rp = (c - nope_dim) / 2;
                        const float angle = pos * inv_vec[static_cast<size_t>(rp)];
                        const float cs = std::cos(angle);
                        const float sn = inverse ? -std::sin(angle) : std::sin(angle);
                        const float re = static_cast<float>(src[base + static_cast<size_t>(c)]);
                        const float im = static_cast<float>(src[base + static_cast<size_t>(c + 1)]);
                        dst[base + static_cast<size_t>(c)] = mx::bfloat16_t(re * cs - im * sn);
                        dst[base + static_cast<size_t>(c + 1)] = mx::bfloat16_t(re * sn + im * cs);
                    }
                }
            }
            return Array(dst.data(), xc.shape(), mx::bfloat16);
        };

        const auto inv_vec = rope::compute_inv_freqs(rope_dim, 10000.0f, 0, 1.0f, 32, 1);
        const std::vector<int> lin_pos{7, 10, 13, 16};
        const std::vector<int> exp_pos{0, 13, 144, 511};
        const Array exp_pos_arr(exp_pos.data(), {4}, mx::int32);
        // True 2B-aligned row-contiguous slice (1D slice off element 0 then reshape to {4, 3, 512}).
        const int total_elems = 4 * 3 * head_dim;
        const Array raw_flat = synth_array({total_elems + 1}, mx::bfloat16, 8601u, 1.2f);
        mx::eval(raw_flat);
        const Array slice_2b = mx::reshape(mx::slice(raw_flat, {1}, {total_elems + 1}), {4, 3, head_dim});
        mx::eval(slice_2b);
        require_true(slice_2b.flags().row_contiguous && slice_2b.offset() == 2,
                     "expected row-contiguous 2-byte offset slice");
        // Non-contiguous transposed 3D input.
        const Array raw_tr = synth_array({3, 4, head_dim}, mx::bfloat16, 8602u, 1.2f);
        const Array non_contig = mx::transpose(raw_tr, {1, 0, 2});
        mx::eval(raw_tr, exp_pos_arr);

        for (const bool inverse : {false, true}) {
            for (const auto& [label, inp] : std::array<std::pair<const char*, Array>, 2>{
                     {{"2B-offset", slice_2b}, {"transposed", non_contig}}}) {
                const Array lin_gpu = rope::apply_partial_traditional_gpu(inp, inv_freqs, 7, 3, rope_dim, inverse);
                const Array lin_ref = rope_scalar_ref(inp, inv_vec, lin_pos, rope_dim, inverse);
                require_equal_bits(lin_gpu, lin_ref, std::string("rope linear ") + label);

                const Array pos_gpu = rope::apply_partial_traditional_gpu(inp, inv_freqs, exp_pos_arr, rope_dim, inverse);
                const Array pos_ref = rope_scalar_ref(inp, inv_vec, exp_pos, rope_dim, inverse);
                require_equal_bits(pos_gpu, pos_ref, std::string("rope positions ") + label);
            }
        }
    }

    // 7. Ragged multi-row cohort writes (31x1+1x2, 28x1+4x3, 4x4, wrap-around start=142 len=4),
    // duplicate ring pointers with whole-graph eval, external handle/lazy consumer preservation,
    // COW rollback, CPU fallback, and ragged invalid-argument bounds.
    {
        struct RaggedCase {
            const char* name;
            std::vector<int> lengths;
            std::vector<int> starts;
        };
        std::vector<int> lens_31_1_2(32, 1);
        lens_31_1_2[31] = 2;
        std::vector<int> starts_31_1_2(32);
        for (int i = 0; i < 32; ++i) starts_31_1_2[static_cast<size_t>(i)] = 100 + i * 5;
        starts_31_1_2[31] = 143;  // Wraps across 143 -> 0.

        std::vector<int> lens_28_1_4_3(32, 1);
        for (int i = 28; i < 32; ++i) lens_28_1_4_3[static_cast<size_t>(i)] = 3;
        std::vector<int> starts_28_1_4_3(32);
        for (int i = 0; i < 32; ++i) starts_28_1_4_3[static_cast<size_t>(i)] = 200 + i * 7;
        starts_28_1_4_3[29] = 142;  // Wraps across 142, 143, 0.

        const std::vector<RaggedCase> cases{
            {"31x1+1x2", std::move(lens_31_1_2), std::move(starts_31_1_2)},
            {"28x1+4x3", std::move(lens_28_1_4_3), std::move(starts_28_1_4_3)},
            {"4x4_wrap142", {4, 4, 4, 4}, {142, 0, 143, 286}},
        };

        for (size_t c = 0; c < cases.size(); ++c) {
            const auto& tc = cases[c];
            const int width = static_cast<int>(tc.lengths.size());
            int total_rows = 0;
            for (int l : tc.lengths) total_rows += l;

            std::vector<PagedSwaRing> rings_stock, rings_fused;
            rings_stock.reserve(static_cast<size_t>(width));
            rings_fused.reserve(static_cast<size_t>(width));
            std::vector<PagedSwaRing*> ptrs_stock(static_cast<size_t>(width));
            std::vector<PagedSwaRing*> ptrs_fused(static_cast<size_t>(width));
            std::vector<SwaRingMark> marks;
            std::vector<Array> orig_bytes;
            for (int i = 0; i < width; ++i) {
                rings_stock.emplace_back(ring_size, window, swa_stride);
                rings_fused.emplace_back(ring_size, window, swa_stride);
                Array init_packed = quant::pack_fp8_ue8m0_gpu(
                    synth_array({ring_size, head_dim}, mx::bfloat16,
                                8700u + static_cast<uint32_t>(c) * 100u + static_cast<uint32_t>(i), 0.7f),
                    swa_gs);
                mx::eval(init_packed);
                rings_stock.back().write_rows_gpu(0, init_packed);
                rings_fused.back().write_rows_gpu(0, init_packed);
                mx::eval(rings_stock.back().ring_array(), rings_fused.back().ring_array());
                if ((i & 1) == 0) {
                    marks.push_back(rings_fused.back().capture_cow());
                    orig_bytes.push_back(mx::copy(rings_fused.back().ring_array()));
                    mx::eval(orig_bytes.back());
                }
                ptrs_stock[static_cast<size_t>(i)] = &rings_stock[static_cast<size_t>(i)];
                ptrs_fused[static_cast<size_t>(i)] = &rings_fused[static_cast<size_t>(i)];
            }

            const Array wkv = synth_array({total_rows, head_dim}, mx::bfloat16,
                                          8800u + static_cast<uint32_t>(c), 1.15f);
            mx::eval(wkv);

            auto os = swa_write_cohort_stock(wkv, inv_freqs, tc.starts, tc.lengths, ptrs_stock, rope_dim, swa_gs);
            auto of = swa_write_cohort_gpu(wkv, inv_freqs, tc.starts, tc.lengths, ptrs_fused, rope_dim, swa_gs);
            mx::eval(os);
            mx::eval(of);
            for (int i = 0; i < width; ++i) {
                require_true(rings_stock[static_cast<size_t>(i)].length() == rings_fused[static_cast<size_t>(i)].length(),
                             std::string("ragged length mismatch ") + tc.name);
                require_equal_u8(of[static_cast<size_t>(i)], os[static_cast<size_t>(i)],
                                 std::string("ragged ") + tc.name + " lane=" + std::to_string(i));
            }
            size_t m = 0;
            for (int i = 0; i < width; i += 2) {
                rings_fused[static_cast<size_t>(i)].restore_cow(marks[m]);
                require_equal_u8(rings_fused[static_cast<size_t>(i)].ring_array(), orig_bytes[m],
                                 std::string("ragged COW restore ") + tc.name);
                ++m;
            }
        }

        // Duplicate ring pointers with ragged lengths and whole-graph eval.
        {
            const std::vector<int> lengths{2, 3, 2, 4};
            const std::vector<int> starts{142, 134, 286, 0};  // Lanes 0 and 2 overwrite slots 142, 143 on ring 0.
            const Array wkv = synth_array({11, head_dim}, mx::bfloat16, 8850u, 1.0f);
            PagedSwaRing s0(144, 128, swa_stride), s1(136, 128, swa_stride), s2(144, 128, swa_stride);
            PagedSwaRing f0(144, 128, swa_stride), f1(136, 128, swa_stride), f2(144, 128, swa_stride);
            mx::eval(s0.ring_array(), s1.ring_array(), s2.ring_array(),
                     f0.ring_array(), f1.ring_array(), f2.ring_array());
            std::vector<PagedSwaRing*> ps{&s0, &s1, &s0, &s2};
            std::vector<PagedSwaRing*> pf{&f0, &f1, &f0, &f2};
            auto os = swa_write_cohort_stock(wkv, inv_freqs, starts, lengths, ps, rope_dim, swa_gs);
            auto of = swa_write_cohort_gpu(wkv, inv_freqs, starts, lengths, pf, rope_dim, swa_gs);
            mx::eval(os);
            mx::eval(of);
            for (size_t i = 0; i < lengths.size(); ++i) {
                require_equal_u8(of[i], os[i], "ragged dup ring lane=" + std::to_string(i));
            }
        }

        // External handle and lazy consumer preservation with ragged lengths.
        {
            const std::vector<int> lengths{2, 3, 1, 4};
            const std::vector<int> starts{142, 5, 143, 141};
            std::vector<PagedSwaRing> rings;
            std::vector<PagedSwaRing*> ptrs;
            std::vector<Array> saved_old;
            std::vector<std::vector<uint8_t>> saved_host;
            std::vector<Array> lazy_consumers;
            std::vector<int32_t> expected_sums;
            rings.reserve(4);
            for (int i = 0; i < 4; ++i) {
                rings.emplace_back(ring_size, window, swa_stride);
                Array init_packed = quant::pack_fp8_ue8m0_gpu(
                    synth_array({ring_size, head_dim}, mx::bfloat16, 8860u + static_cast<uint32_t>(i), 0.8f),
                    swa_gs);
                rings.back().write_rows_gpu(0, init_packed);
                mx::eval(rings.back().ring_array());
                {
                    const Array snap = mx::contiguous(rings.back().ring_array());
                    mx::eval(snap);
                    const auto* p = snap.data<uint8_t>();
                    saved_host.emplace_back(p, p + snap.size());
                    int32_t s = 0;
                    for (uint8_t b : saved_host.back()) s += static_cast<int32_t>(b);
                    expected_sums.push_back(s);
                }
                mx::synchronize();
                if ((i & 1) == 0) {
                    saved_old.push_back(rings.back().ring_array());
                } else {
                    lazy_consumers.push_back(mx::sum(mx::astype(rings.back().ring_array(), mx::int32)));
                }
            }
            for (int i = 0; i < 4; ++i) ptrs.push_back(&rings[static_cast<size_t>(i)]);
            const Array wkv_new = synth_array({10, head_dim}, mx::bfloat16, 8870u, 2.0f);
            auto out_new = swa_write_cohort_gpu(wkv_new, inv_freqs, starts, lengths, ptrs, rope_dim, swa_gs);
            mx::eval(out_new);
            mx::eval(saved_old);
            mx::eval(lazy_consumers);
            auto check_host = [](const Array& got, const std::vector<uint8_t>& exp, const std::string& label) {
                auto c = mx::contiguous(got);
                mx::eval(c);
                require_true(c.size() == exp.size(), label + ": size mismatch");
                const auto* p = c.data<uint8_t>();
                for (size_t idx = 0; idx < exp.size(); ++idx) {
                    if (p[idx] != exp[idx]) {
                        throw std::runtime_error(label + " mutated at byte " + std::to_string(idx));
                    }
                }
            };
            check_host(saved_old[0], saved_host[0], "ragged external handle lane 0 preserved");
            check_host(saved_old[1], saved_host[2], "ragged external handle lane 2 preserved");
            for (size_t k = 0; k < 2; ++k) {
                require_true(lazy_consumers[k].item<int32_t>() == expected_sums[k * 2 + 1],
                             "ragged lazy consumer preserved");
            }
        }

        // CPU fallback matches GPU 0-ULP on ragged multi-row wrap-around.
        {
            const std::vector<int> lengths{1, 2, 3, 4};
            const std::vector<int> starts{0, 143, 142, 511};
            const Array wkv = synth_array({10, head_dim}, mx::bfloat16, 8880u, 0.9f);
            mx::eval(wkv);
            std::vector<PagedSwaRing> rg, rc;
            std::vector<PagedSwaRing*> pg, pc;
            for (int i = 0; i < 4; ++i) {
                rg.emplace_back(ring_size, window, swa_stride);
                rc.emplace_back(ring_size, window, swa_stride);
            }
            for (int i = 0; i < 4; ++i) {
                pg.push_back(&rg[static_cast<size_t>(i)]);
                pc.push_back(&rc[static_cast<size_t>(i)]);
            }
            auto og = swa_write_cohort_gpu(wkv, inv_freqs, starts, lengths, pg, rope_dim, swa_gs);
            mx::eval(og);
            const auto saved_dev = mx::default_device();
            mx::set_default_device(mx::Device::cpu);
            std::vector<Array> oc;
            try {
                oc = swa_write_cohort_gpu(wkv, inv_freqs, starts, lengths, pc, rope_dim, swa_gs);
                mx::eval(oc);
            } catch (...) {
                mx::set_default_device(saved_dev);
                throw;
            }
            mx::set_default_device(saved_dev);
            for (int i = 0; i < 4; ++i) {
                require_equal_u8(oc[static_cast<size_t>(i)], og[static_cast<size_t>(i)],
                                 "ragged CPU fallback lane=" + std::to_string(i));
            }
        }

        // Ragged invalid-argument boundary checks on both GPU and CPU without mutating rings.
        {
            auto expect_invalid = [](auto&& fn, const std::string& label) {
                bool threw = false;
                try {
                    fn();
                } catch (const std::invalid_argument&) {
                    threw = true;
                }
                require_true(threw, "expected std::invalid_argument for " + label);
            };
            const Array wkv4 = synth_array({4, head_dim}, mx::bfloat16, 8890u, 0.5f);
            const Array wkv_big = synth_array({ring_size + 1, head_dim}, mx::bfloat16, 8891u, 0.5f);
            PagedSwaRing r_ok(ring_size, window, swa_stride);
            mx::eval(wkv4, wkv_big, r_ok.ring_array());
            const Array saved = mx::copy(r_ok.ring_array());
            mx::eval(saved);
            const int saved_len = r_ok.length();

            for (const auto dev : {mx::Device::gpu, mx::Device::cpu}) {
                const auto saved_dev = mx::default_device();
                mx::set_default_device(dev);
                try {
                    expect_invalid([&] {
                        swa_write_cohort_gpu(wkv4, inv_freqs, {0, 1}, {2}, {&r_ok, &r_ok}, rope_dim, swa_gs);
                    }, "lengths/rings mismatch");
                    expect_invalid([&] {
                        swa_write_cohort_gpu(wkv4, inv_freqs, {0, 1}, {0, 4}, {&r_ok, &r_ok}, rope_dim, swa_gs);
                    }, "zero lane length");
                    expect_invalid([&] {
                        swa_write_cohort_gpu(wkv4, inv_freqs, {0, 1}, {-1, 5}, {&r_ok, &r_ok}, rope_dim, swa_gs);
                    }, "negative lane length");
                    expect_invalid([&] {
                        swa_write_cohort_gpu(wkv_big, inv_freqs, {0}, {ring_size + 1}, {&r_ok}, rope_dim, swa_gs);
                    }, "len > ring_size");
                    expect_invalid([&] {
                        swa_write_cohort_gpu(wkv4, inv_freqs, {std::numeric_limits<int>::max() - 3}, {4}, {&r_ok},
                                             rope_dim, swa_gs);
                    }, "start > INT_MAX - len");
                    expect_invalid([&] {
                        swa_write_cohort_gpu(wkv4, inv_freqs, {0, 1}, {2, 3}, {&r_ok, &r_ok}, rope_dim, swa_gs);
                    }, "wkv rows != sum(lengths)");
                    expect_invalid([&] {
                        swa_write_cohort_gpu(wkv4, inv_freqs, {}, {}, {}, rope_dim, swa_gs);
                    }, "empty cohort with non-empty wkv");
                    expect_invalid([&] {
                        swa_write_cohort_gpu(mx::zeros({0, head_dim}, mx::bfloat16), inv_freqs, {0}, {}, {},
                                             rope_dim, swa_gs);
                    }, "empty rings with non-empty starts");
                } catch (...) {
                    mx::set_default_device(saved_dev);
                    throw;
                }
                mx::set_default_device(saved_dev);
            }
            require_true(r_ok.length() == saved_len, "ragged invalid inputs must not mutate ring length");
            require_equal_u8(r_ok.ring_array(), saved, "ragged invalid inputs must not mutate ring");
        }

        // 256-row chunking boundary: exercises both single-lane 255+1 sub-chunking and multi-lane
        // 8x32 = 256 -> (7x32=224) + (1x32=32) splitting under kSwaWriteMaxRowsPerChunk = 255.
        {
            const int big_ring = 264;
            const int big_rows = 256;
            const Array wkv256 = synth_array({big_rows, head_dim}, mx::bfloat16, 8895u, 0.85f);
            mx::eval(wkv256);

            // Single-lane 256 rows (255 + 1 sub-chunks) with wrap-around and COW mark.
            PagedSwaRing rs1(big_ring, window, swa_stride), rf1(big_ring, window, swa_stride);
            mx::eval(rs1.ring_array(), rf1.ring_array());
            const auto mark1 = rf1.capture_cow();
            const Array orig1 = mx::copy(rf1.ring_array());
            mx::eval(orig1);
            auto os1 = swa_write_cohort_stock(wkv256, inv_freqs, {260}, {big_rows}, {&rs1}, rope_dim, swa_gs);
            auto of1 = swa_write_cohort_gpu(wkv256, inv_freqs, {260}, {big_rows}, {&rf1}, rope_dim, swa_gs);
            mx::eval(os1);
            mx::eval(of1);
            require_true(rs1.length() == rf1.length(), "256-row single-lane length mismatch");
            require_equal_u8(of1[0], os1[0], "256-row single-lane 255+1 sub-chunk parity");
            rf1.restore_cow(mark1);
            require_equal_u8(rf1.ring_array(), orig1, "256-row single-lane COW restore");

            // Multi-lane 8x32 = 256 rows (splits across 255-row cap into 224 + 32).
            std::vector<PagedSwaRing> rsm, rfm;
            std::vector<PagedSwaRing*> psm, pfm;
            std::vector<int> starts8(8), lens8(8, 32);
            rsm.reserve(8);
            rfm.reserve(8);
            for (int i = 0; i < 8; ++i) {
                rsm.emplace_back(ring_size, window, swa_stride);
                rfm.emplace_back(ring_size, window, swa_stride);
                mx::eval(rsm.back().ring_array(), rfm.back().ring_array());
                starts8[static_cast<size_t>(i)] = 130 + i * 5;
            }
            for (int i = 0; i < 8; ++i) {
                psm.push_back(&rsm[static_cast<size_t>(i)]);
                pfm.push_back(&rfm[static_cast<size_t>(i)]);
            }
            auto osm = swa_write_cohort_stock(wkv256, inv_freqs, starts8, lens8, psm, rope_dim, swa_gs);
            auto ofm = swa_write_cohort_gpu(wkv256, inv_freqs, starts8, lens8, pfm, rope_dim, swa_gs);
            mx::eval(osm);
            mx::eval(ofm);
            for (int i = 0; i < 8; ++i) {
                require_equal_u8(ofm[static_cast<size_t>(i)], osm[static_cast<size_t>(i)],
                                 "256-row multi-lane 8x32 split lane=" + std::to_string(i));
            }
        }
    }

    std::printf("swa_write cohort 0-ULP parity passed (W=1..32 + ragged 31x1+1x2, 28x1+4x3, 4x4 + COW + offset + mini + CPU + RoPE)\n");
}

void bench_swa_write_cohort() {
    const int num_heads = 64;
    const int head_dim = 512;
    const int rope_dim = 64;
    const int swa_gs = 32;
    const int swa_stride = head_dim + head_dim / swa_gs;
    const int window = 128;
    const int ring_size = 144;
    constexpr int kLayers = 40;
    constexpr int kWarmup = 3;
    constexpr int kPairs = 10;

    const Array inv_freqs = rope::inv_freqs_array(
        rope::compute_inv_freqs(rope_dim, 10000.0f, 0, 1.0f, 32, 1));
    mx::eval(inv_freqs);

    auto stats = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return std::pair{v[v.size() / 2], v[(v.size() * 9) / 10]};
    };

    for (const int width : {32, 4, 1}) {
        std::vector<int> starts(static_cast<size_t>(width));
        for (int i = 0; i < width; ++i) starts[static_cast<size_t>(i)] = 1024 + i * 7;
        const Array positions(starts.data(), {width}, mx::int32);
        const Array q = synth_array({width, num_heads, head_dim}, mx::bfloat16, 9100u + static_cast<uint32_t>(width), 0.5f);
        const Array wkv = synth_array({width, head_dim}, mx::bfloat16, 9200u + static_cast<uint32_t>(width), 0.5f);
        mx::eval(positions, q, wkv);

        // Pre-allocate 40 layers x W rings for stock and fused so each layer updates distinct rings.
        std::vector<std::vector<PagedSwaRing>> rings_stock(kLayers);
        std::vector<std::vector<PagedSwaRing>> rings_fused(kLayers);
        std::vector<std::vector<PagedSwaRing*>> ptrs_stock(kLayers);
        std::vector<std::vector<PagedSwaRing*>> ptrs_fused(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            rings_stock[static_cast<size_t>(l)].reserve(static_cast<size_t>(width));
            rings_fused[static_cast<size_t>(l)].reserve(static_cast<size_t>(width));
            ptrs_stock[static_cast<size_t>(l)].reserve(static_cast<size_t>(width));
            ptrs_fused[static_cast<size_t>(l)].reserve(static_cast<size_t>(width));
            for (int i = 0; i < width; ++i) {
                rings_stock[static_cast<size_t>(l)].emplace_back(ring_size, window, swa_stride);
                rings_fused[static_cast<size_t>(l)].emplace_back(ring_size, window, swa_stride);
                mx::eval(rings_stock[static_cast<size_t>(l)].back().ring_array(),
                         rings_fused[static_cast<size_t>(l)].back().ring_array());
            }
            for (int i = 0; i < width; ++i) {
                ptrs_stock[static_cast<size_t>(l)].push_back(&rings_stock[static_cast<size_t>(l)][static_cast<size_t>(i)]);
                ptrs_fused[static_cast<size_t>(l)].push_back(&rings_fused[static_cast<size_t>(l)][static_cast<size_t>(i)]);
            }
        }

        // 1. SWA ring write only (rotate(wkv) + pack_fp8 + 40L x W ring writes).
        std::array<std::vector<double>, 2> write_ms;
        for (int rep = -kWarmup; rep < kPairs; ++rep) {
            const std::array<int, 2> order = (rep & 1) == 0 ? std::array{0, 1} : std::array{1, 0};
            for (int mode : order) {
                const bool fused = (mode == 1);
                auto& ptrs = fused ? ptrs_fused : ptrs_stock;
                mx::synchronize();
                std::vector<Array> roots;
                roots.reserve(static_cast<size_t>(kLayers * width));
                const auto t0 = std::chrono::steady_clock::now();
                for (int l = 0; l < kLayers; ++l) {
                    auto out = fused
                        ? swa_write_cohort_gpu(wkv, inv_freqs, starts, ptrs[static_cast<size_t>(l)], rope_dim, swa_gs)
                        : swa_write_cohort_stock(wkv, inv_freqs, starts, ptrs[static_cast<size_t>(l)], rope_dim, swa_gs);
                    roots.insert(roots.end(), out.begin(), out.end());
                }
                mx::eval(roots);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (rep >= 0) write_ms[static_cast<size_t>(mode)].push_back(ms);
            }
        }
        for (int i = 0; i < width; ++i) {
            require_equal_u8(rings_fused[0][static_cast<size_t>(i)].ring_array(),
                             rings_stock[0][static_cast<size_t>(i)].ring_array(),
                             "bench_swa_write_only W=" + std::to_string(width));
        }

        // 2. Full ProfilePhase::swa_write (rotate(q) + swa_write across 40 layers, lazy graph eval).
        std::array<std::vector<double>, 2> phase_ms;
        for (int rep = -kWarmup; rep < kPairs; ++rep) {
            const std::array<int, 2> order = (rep & 1) == 0 ? std::array{0, 1} : std::array{1, 0};
            for (int mode : order) {
                const bool fused = (mode == 1);
                auto& ptrs = fused ? ptrs_fused : ptrs_stock;
                mx::synchronize();
                std::vector<Array> roots;
                roots.reserve(static_cast<size_t>(kLayers * (width + 1)));
                const auto t0 = std::chrono::steady_clock::now();
                for (int l = 0; l < kLayers; ++l) {
                    roots.push_back(rope::apply_partial_traditional_gpu(q, inv_freqs, positions, rope_dim, false));
                    auto out = fused
                        ? swa_write_cohort_gpu(wkv, inv_freqs, starts, ptrs[static_cast<size_t>(l)], rope_dim, swa_gs)
                        : swa_write_cohort_stock(wkv, inv_freqs, starts, ptrs[static_cast<size_t>(l)], rope_dim, swa_gs);
                    roots.insert(roots.end(), out.begin(), out.end());
                }
                mx::eval(roots);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (rep >= 0) phase_ms[static_cast<size_t>(mode)].push_back(ms);
            }
        }

        const auto [w_old_med, w_old_p90] = stats(write_ms[0]);
        const auto [w_new_med, w_new_p90] = stats(write_ms[1]);
        const auto [p_old_med, p_old_p90] = stats(phase_ms[0]);
        const auto [p_new_med, p_new_p90] = stats(phase_ms[1]);
        std::printf("[bench-swa-write] W=%2d layers=%d ring=%d stride=%d (10 pairs AB/BA, 0-ULP verified)\n",
                    width, kLayers, ring_size, swa_stride);
        std::printf("  write-only stock(40L): median=%7.2f ms (p90=%7.2f ms)\n", w_old_med, w_old_p90);
        std::printf("  write-only fused(40L): median=%7.2f ms (p90=%7.2f ms) | delta=%+.2f%% (%.3fx)\n",
                    w_new_med, w_new_p90, (w_new_med - w_old_med) / w_old_med * 100.0, w_old_med / w_new_med);
        std::printf("  full-phase stock(40L): median=%7.2f ms (p90=%7.2f ms)\n", p_old_med, p_old_p90);
        std::printf("  full-phase fused(40L): median=%7.2f ms (p90=%7.2f ms) | delta=%+.2f%% (%.3fx)\n",
                    p_new_med, p_new_p90, (p_new_med - p_old_med) / p_old_med * 100.0, p_old_med / p_new_med);
    }

    // 3. Ragged mixed verify cohort: 31x1 + 1x2 (W=32, 33 rows) across 40 layers, parent per-lane path
    // (31x width=1 swa_write_cohort_gpu + 1x2 stock write) vs new ragged batched rotate(q_all) +
    // swa_write_cohort_gpu (10 pairs AB/BA, rotated Q and all 40x32 rings 0-ULP verified outside timing).
    {
        constexpr int kWidth = 32;
        constexpr int kTotalRows = 33;
        std::vector<int> starts(kWidth);
        std::vector<int> lengths(kWidth, 1);
        lengths[31] = 2;
        std::vector<int32_t> row_pos;
        row_pos.reserve(kTotalRows);
        for (int i = 0; i < kWidth; ++i) {
            starts[static_cast<size_t>(i)] = 1024 + i * 7;
            for (int r = 0; r < lengths[static_cast<size_t>(i)]; ++r) {
                row_pos.push_back(starts[static_cast<size_t>(i)] + r);
            }
        }
        const Array positions(row_pos.data(), {kTotalRows}, mx::int32);
        const Array q = synth_array({kTotalRows, num_heads, head_dim}, mx::bfloat16, 9301u, 0.5f);
        const Array wkv = synth_array({kTotalRows, head_dim}, mx::bfloat16, 9302u, 0.5f);
        mx::eval(positions, q, wkv);

        std::vector<std::vector<PagedSwaRing>> rings_serial(kLayers);
        std::vector<std::vector<PagedSwaRing>> rings_ragged(kLayers);
        std::vector<std::vector<PagedSwaRing*>> ptrs_ragged(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            rings_serial[static_cast<size_t>(l)].reserve(kWidth);
            rings_ragged[static_cast<size_t>(l)].reserve(kWidth);
            ptrs_ragged[static_cast<size_t>(l)].reserve(kWidth);
            for (int i = 0; i < kWidth; ++i) {
                rings_serial[static_cast<size_t>(l)].emplace_back(ring_size, window, swa_stride);
                rings_ragged[static_cast<size_t>(l)].emplace_back(ring_size, window, swa_stride);
                mx::eval(rings_serial[static_cast<size_t>(l)].back().ring_array(),
                         rings_ragged[static_cast<size_t>(l)].back().ring_array());
            }
            for (int i = 0; i < kWidth; ++i) {
                ptrs_ragged[static_cast<size_t>(l)].push_back(
                    &rings_ragged[static_cast<size_t>(l)][static_cast<size_t>(i)]);
            }
        }

        std::vector<Array> last_q_serial;
        std::optional<Array> last_q_ragged;
        std::array<std::vector<double>, 2> phase_ms;
        for (int rep = -kWarmup; rep < kPairs; ++rep) {
            const std::array<int, 2> order = (rep & 1) == 0 ? std::array{0, 1} : std::array{1, 0};
            for (int mode : order) {
                const bool ragged = (mode == 1);
                mx::synchronize();
                std::vector<Array> roots;
                roots.reserve(static_cast<size_t>(kLayers * (ragged ? (kWidth + 1) : (kWidth * 2))));
                if (rep == kPairs - 1 && !ragged) {
                    last_q_serial.clear();
                    last_q_serial.reserve(kWidth);
                }
                const auto t0 = std::chrono::steady_clock::now();
                for (int l = 0; l < kLayers; ++l) {
                    if (ragged) {
                        Array q_rot = rope::apply_partial_traditional_gpu(q, inv_freqs, positions, rope_dim, false);
                        if (rep == kPairs - 1 && l == 0) last_q_ragged = q_rot;
                        roots.push_back(std::move(q_rot));
                        auto out = swa_write_cohort_gpu(wkv, inv_freqs, starts, lengths,
                                                        ptrs_ragged[static_cast<size_t>(l)], rope_dim, swa_gs);
                        roots.insert(roots.end(), out.begin(), out.end());
                    } else {
                        int off = 0;
                        for (int i = 0; i < kWidth; ++i) {
                            const int len = lengths[static_cast<size_t>(i)];
                            const auto q_i = mx::slice(q, {off, 0, 0}, {off + len, num_heads, head_dim});
                            const auto wkv_i = mx::slice(wkv, {off, 0}, {off + len, head_dim});
                            Array q_rot_i = rope::apply_partial_traditional_gpu(
                                q_i, inv_freqs, starts[static_cast<size_t>(i)], 1, rope_dim, false);
                            if (rep == kPairs - 1 && l == 0) last_q_serial.push_back(q_rot_i);
                            roots.push_back(std::move(q_rot_i));
                            auto& ring = rings_serial[static_cast<size_t>(l)][static_cast<size_t>(i)];
                            if (len == 1) {
                                std::vector<int> starts_one{starts[static_cast<size_t>(i)]};
                                std::vector<PagedSwaRing*> rings_one{&ring};
                                roots.push_back(swa_write_cohort_gpu(
                                    wkv_i, inv_freqs, starts_one, rings_one, rope_dim, swa_gs)[0]);
                            } else {
                                const auto wkv_rot = rope::apply_partial_traditional_gpu(
                                    wkv_i, inv_freqs, starts[static_cast<size_t>(i)], 1, rope_dim, false);
                                const auto packed = quant::pack_fp8_ue8m0_gpu(wkv_rot, swa_gs);
                                ring.write_rows_gpu(starts[static_cast<size_t>(i)], packed);
                                roots.push_back(ring.ring_array());
                            }
                            off += len;
                        }
                    }
                }
                mx::eval(roots);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (rep >= 0) phase_ms[static_cast<size_t>(mode)].push_back(ms);
            }
        }
        // Verify rotated Q (all 33 rows) and all 40x32 rings at 0-ULP outside timing.
        require_true(last_q_ragged.has_value() && last_q_serial.size() == static_cast<size_t>(kWidth),
                     "bench_swa_write_ragged missing rotated Q capture");
        require_equal_bits(*last_q_ragged, mx::concatenate(last_q_serial, 0),
                           "bench_swa_write_ragged rotated Q 0-ULP");
        for (int l = 0; l < kLayers; ++l) {
            for (int i = 0; i < kWidth; ++i) {
                require_equal_u8(rings_ragged[static_cast<size_t>(l)][static_cast<size_t>(i)].ring_array(),
                                 rings_serial[static_cast<size_t>(l)][static_cast<size_t>(i)].ring_array(),
                                 "bench_swa_write_ragged 31x1+1x2 L=" + std::to_string(l) +
                                     " lane=" + std::to_string(i));
            }
        }

        const auto [r_old_med, r_old_p90] = stats(phase_ms[0]);
        const auto [r_new_med, r_new_p90] = stats(phase_ms[1]);
        std::printf("[bench-swa-write-ragged] 31x1+1x2 (W=%d, rows=%d) layers=%d ring=%d stride=%d (10 pairs AB/BA, Q+40x32 rings 0-ULP verified)\n",
                    kWidth, kTotalRows, kLayers, ring_size, swa_stride);
        std::printf("  full-phase parent per-lane(40L): median=%7.2f ms (p90=%7.2f ms)\n", r_old_med, r_old_p90);
        std::printf("  full-phase ragged batched (40L): median=%7.2f ms (p90=%7.2f ms) | delta=%+.2f%% (%.3fx)\n",
                    r_new_med, r_new_p90, (r_new_med - r_old_med) / r_old_med * 100.0, r_old_med / r_new_med);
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
        if (argc == 2 && std::string_view(argv[1]) == "--bench-w32") {
            bench_w32_wide_pv();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--bench-swa-write") {
            bench_swa_write_cohort();
            return 0;
        }
        test_cancellation_counterexample();
        test_qk_reduce_scatter_matches_simd_sum();
        test_wide_pv_full_selection();
        test_single_lane_table();
        test_ragged_lanes();
        test_fused_inv_rope_and_zero_copy();
        test_qk_float1_and_nan_pool();
        test_swa_write_cohort_zero_ulp();
        std::printf("ALL DSV41 SPARSE SPLIT CASES PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "DSV41 SPARSE SPLIT FAILED: %s\n", e.what());
        return 1;
    }
}
