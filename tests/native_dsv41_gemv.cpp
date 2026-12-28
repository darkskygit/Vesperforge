// DeepSeek-V4.1 row-exact decode GEMV parity tests and benchmark probes.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native \
//     -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//     native/deepseek41.cpp tests/native_dsv41_gemv.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_dsv41_gemv
//   /tmp/native_dsv41_gemv
//   /tmp/native_dsv41_gemv --bench-bf16
//   /tmp/native_dsv41_gemv --bench-mxfp8
//   /tmp/native_dsv41_gemv --bench-moe
//   /tmp/native_dsv41_gemv --bench-w16
//   /tmp/native_dsv41_gemv --bench-w128
//   /tmp/native_dsv41_gemv --bench-act-quant
//   /tmp/native_dsv41_gemv --bench-engram-indexer
//   /tmp/native_dsv41_gemv --bench-woa-staged [csv_path]
//   /tmp/native_dsv41_gemv --woa-staged-parity
//   /tmp/native_dsv41_gemv --woa8-diag

#include "deepseek41.hpp"
#include "deepseek41_attention.hpp"
#include "deepseek41_block.hpp"
#include "deepseek41_engram.hpp"
#include "deepseek41_profile.hpp"
#include "deepseek41_quant.hpp"
#include "dsv41_bf16_gemv.hpp"
#include "dsv41_mxfp8_gemv.hpp"

#include <mlx/backend/metal/device.h>
#include <mlx/primitives.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace mx = mlx::core;
using mx::array;

class GpuEndMarker : public mx::UnaryPrimitive {
public:
    GpuEndMarker(mx::Stream stream, std::shared_ptr<std::promise<double>> end_p)
        : UnaryPrimitive(stream), end_(std::move(end_p)) {}

    void eval_cpu(const std::vector<array>& in, array& out) override {
        out.copy_shared_buffer(in.front());
        end_->set_value(0.0);
    }

    void eval_gpu(const std::vector<array>& in, array& out) override {
        out.copy_shared_buffer(in.front());
        mx::metal::get_command_encoder(stream()).get_command_buffer()->addCompletedHandler(
            [end = end_](MTL::CommandBuffer* buf) { end->set_value(buf->GPUEndTime()); });
    }

    const char* name() const override { return "Dsv41GemvGpuEndMarker"; }

private:
    std::shared_ptr<std::promise<double>> end_;
};

double bench_gpu_us(const std::function<array(int)>& fn, int reps, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        std::vector<array> outs;
        outs.reserve(static_cast<size_t>(reps));
        for (int r = 0; r < reps; ++r) {
            outs.push_back(fn(i * reps + r));
        }
        mx::eval(outs);
    }
    mx::synchronize();
    const auto stream = mx::default_stream(mx::Device::gpu);
    std::vector<double> times;
    times.reserve(static_cast<size_t>(iters));
    for (int it = 0; it < iters; ++it) {
        std::vector<array> outs;
        outs.reserve(static_cast<size_t>(reps));
        for (int r = 0; r < reps; ++r) {
            outs.push_back(fn((warmup + it) * reps + r));
        }
        auto start_p = std::make_shared<std::promise<double>>();
        auto end_p = std::make_shared<std::promise<double>>();
        auto start_f = start_p->get_future();
        auto end_f = end_p->get_future();
        mx::metal::get_command_encoder(stream).get_command_buffer()->addCompletedHandler(
            [start_p](MTL::CommandBuffer* buf) { start_p->set_value(buf->GPUStartTime()); });
        auto shape = outs.front().shape();
        auto dtype = outs.front().dtype();
        array marker(std::move(shape), dtype, std::make_shared<GpuEndMarker>(stream, end_p), std::move(outs));
        mx::eval(marker);
        const double s = start_f.get();
        const double e = end_f.get();
        if (s > 0.0 && e >= s) {
            times.push_back((e - s) * 1e6 / static_cast<double>(reps));
        }
    }
    std::sort(times.begin(), times.end());
    return times.empty() ? 0.0 : times[times.size() / 2];
}

array make_rand_bf16(const mx::Shape& shape, uint64_t seed) {
    auto key = mx::random::key(seed);
    auto v = mx::random::normal(shape, mx::float32, 0.0f, 1.0f, key);
    return mx::contiguous(mx::astype(v, mx::bfloat16));
}

// Distinct per-lane inputs with wide dynamic range to stress FP32 reduction order.
array make_distinct_lanes_bf16(int lanes, int cols, uint64_t seed) {
    std::vector<array> rows;
    rows.reserve(static_cast<size_t>(lanes));
    for (int l = 0; l < lanes; ++l) {
        auto key = mx::random::key(seed + static_cast<uint64_t>(l) * 9973u);
        auto u = mx::random::normal({1, cols}, mx::float32, 0.0f, 1.0f, key);
        auto idx = mx::arange(cols, mx::int32);
        auto spike = mx::equal(mx::remainder(idx + array(l * 5), array(19)), array(0));
        const float scale = std::ldexp(1.0f, 4 + 2 * (l % 16));
        auto row = mx::where(spike, u * array(scale), u * array(0.125f * static_cast<float>(l + 1)));
        rows.push_back(mx::astype(row, mx::bfloat16));
    }
    return mx::contiguous(mx::concatenate(std::move(rows), 0));
}

struct BitDiff {
    size_t count = 0;
    int max_ulp = 0;
    size_t first_idx = 0;
    uint32_t first_a = 0;
    uint32_t first_b = 0;
};

BitDiff compare_bf16(const array& a_in, const array& b_in) {
    auto a = mx::contiguous(mx::astype(a_in, mx::bfloat16));
    auto b = mx::contiguous(mx::astype(b_in, mx::bfloat16));
    mx::eval(a, b);
    if (a.shape() != b.shape()) {
        throw std::runtime_error("BF16 shape mismatch");
    }
    const auto* pa = reinterpret_cast<const uint16_t*>(a.data<mx::bfloat16_t>());
    const auto* pb = reinterpret_cast<const uint16_t*>(b.data<mx::bfloat16_t>());
    BitDiff diff;
    for (size_t i = 0; i < a.size(); ++i) {
        if (pa[i] != pb[i]) {
            if (diff.count == 0) {
                diff.first_idx = i;
                diff.first_a = pa[i];
                diff.first_b = pb[i];
            }
            ++diff.count;
            const int ulp = static_cast<int>(pa[i] > pb[i] ? (pa[i] - pb[i]) : (pb[i] - pa[i]));
            diff.max_ulp = std::max(diff.max_ulp, ulp);
        }
    }
    return diff;
}

BitDiff compare_f32(const array& a_in, const array& b_in) {
    auto a = mx::contiguous(mx::astype(a_in, mx::float32));
    auto b = mx::contiguous(mx::astype(b_in, mx::float32));
    mx::eval(a, b);
    if (a.shape() != b.shape()) {
        throw std::runtime_error("FP32 shape mismatch");
    }
    const float* pa = a.data<float>();
    const float* pb = b.data<float>();
    BitDiff diff;
    for (size_t i = 0; i < a.size(); ++i) {
        const uint32_t ba = std::bit_cast<uint32_t>(pa[i]);
        const uint32_t bb = std::bit_cast<uint32_t>(pb[i]);
        if (ba != bb) {
            if (diff.count == 0) {
                diff.first_idx = i;
                diff.first_a = ba;
                diff.first_b = bb;
            }
            ++diff.count;
            const int ulp = static_cast<int>(ba > bb ? (ba - bb) : (bb - ba));
            diff.max_ulp = std::max(diff.max_ulp, ulp);
        }
    }
    return diff;
}

void require_zero_diff(const BitDiff& d, const std::string& label) {
    if (d.count != 0) {
        std::fprintf(stderr,
                     "FAIL [%s]: diff_count=%zu max_ulp=%d first_idx=%zu a=0x%x b=0x%x\n",
                     label.c_str(), d.count, d.max_ulp, d.first_idx, d.first_a, d.first_b);
        throw std::runtime_error("0-ULP mismatch in " + label);
    }
}

void test_router_four_row_parity() {
    namespace ds = vf::dsv41;
    const auto cfg = ds::Config::production_40();
    const int hidden = cfg.hidden_size;
    const int experts = cfg.moe_experts;
    vf::Weights gate;
    gate.tensors.emplace("gate.bias", make_rand_bf16({experts}, 201));
    gate.tensors.emplace("gate.bias_vl", make_rand_bf16({experts}, 202));
    const auto check = [&](const array& x, bool expect_fused, const std::string& label,
                           const std::vector<int>& lengths = {}) {
        const int width = x.shape(0);
        const auto lanes = lengths.empty() ? std::vector<int>(width, 1) : lengths;
        auto got = ds::moe_gate_cohort_logits(x, lanes, gate, "gate", true);
        const bool fused = std::string_view(got.primitive().name()) == "CustomKernel";
        if (fused != expect_fused) {
            throw std::runtime_error(label + ": unexpected router projection dispatch");
        }
        const auto x_f32 = mx::astype(x, mx::float32);
        const auto wt = ds::linear_f32_weight_t(gate, "gate");
        auto ref = ds::linear_f32_rows(x_f32, wt, true);
        if (!lengths.empty()) {
            std::vector<array> parts;
            int offset = 0;
            for (const int len : lanes) {
                parts.push_back(ds::linear_f32_rows(
                    mx::slice(x_f32, {offset, 0}, {offset + len, hidden}), wt, true));
                offset += len;
            }
            ref = mx::concatenate(parts, 0);
        }
        require_zero_diff(compare_f32(got, ref), label + " logits");
        std::vector<uint8_t> images(width);
        for (int row = 0; row < width; ++row) images[row] = row % 3 == 0;
        auto got_route = ds::moe_route(got, images, gate, "gate", cfg);
        auto ref_route = ds::moe_route(ref, images, gate, "gate", cfg);
        mx::eval(got_route.indices, ref_route.indices);
        if (std::memcmp(got_route.indices.data<uint32_t>(), ref_route.indices.data<uint32_t>(),
                        ref_route.indices.nbytes()) != 0) {
            throw std::runtime_error(label + ": expert IDs differ");
        }
        require_zero_diff(compare_f32(got_route.weights, ref_route.weights), label + " weights");
    };

    const int hc = cfg.hc_mult;
    auto w_fp32 = mx::random::normal({experts, hidden}, mx::float32, 0.0f, 0.05f, mx::random::key(205));
    for (int layout = 0; layout < 3; ++layout) {
        auto w = layout == 1 ? make_rand_bf16({experts, hidden}, 203)
            : layout == 2 ? mx::transpose(mx::random::normal({hidden, experts}, mx::float32, 0.0f, 0.05f,
                                                             mx::random::key(204)))
            : w_fp32;
        mx::eval(w);
        gate.tensors.insert_or_assign("gate.weight", w);
        for (int width : {1, 4, 15, 16, 17, 18, 19, 32, 64, 129}) {
            auto x = make_rand_bf16({width, hidden}, 206 + width);
            mx::eval(x);
            const std::string label = "router layout=" + std::to_string(layout) + " W=" + std::to_string(width);
            check(x, layout != 2, label);
        }
        for (const int rows : {33, 40, 64}) {
            // Up to 32 lanes with one or two rows each after copy drafting.
            std::vector<int> lanes(32, 1);
            std::fill_n(lanes.begin(), rows - 32, 2);
            const auto label = "router draft layout=" + std::to_string(layout) + " rows=" + std::to_string(rows);
            auto x = make_rand_bf16({rows, hidden}, 350 + rows);
            mx::eval(x);
            check(x, layout != 2, label, lanes);
            if (layout != 2) {
                const auto lazy = ds::hc_pre_norm(make_rand_bf16({rows, hc, hidden}, 421 + rows),
                                                  mx::full({rows, hc}, array(0.25f)),
                                                  mx::ones({hidden}, mx::bfloat16), cfg.norm_eps);
                check(lazy, true, label + " lazy hc_pre_norm", lanes);
            }
        }
    }

    constexpr int width = 16;
    gate.tensors.insert_or_assign("gate.weight", w_fp32);
    for (bool evaluated : {false, true}) {
        auto x = mx::transpose(make_rand_bf16({hidden, width}, 340));
        if (evaluated) mx::eval(x);
        check(x, false, evaluated ? "materialized transposed router input" : "lazy transposed router input");
    }
    auto padded_x = make_rand_bf16({width, hidden + 1}, 341);
    check(mx::slice(padded_x, {0, 1}, {width, hidden + 1}), false, "strided router input");

    auto q = mx::quantize(make_rand_bf16({experts, hidden}, 342), 32, 8, "mxfp8");
    mx::eval(q[0], q[1]);
    gate.tensors.insert_or_assign("gate.weight", q[0]);
    gate.tensors.emplace("gate.scales", q[1]);
    gate.overrides.emplace("gate", vf::Quant{32, 8});
    gate.modes.emplace("gate", vf::QuantMode::mxfp8);
    auto x = ds::hc_pre_norm(make_rand_bf16({width, hc, hidden}, 343),
                             mx::full({width, hc}, array(0.25f)),
                             mx::ones({hidden}, mx::bfloat16), cfg.norm_eps);
    check(x, true, "MXFP8 router weights with lazy hc_pre_norm input");
    std::puts("PASS: four-row router logits, expert IDs and weights are bit-exact, including 33/40/64 draft rows");
}

void test_draft_seg_route_maps_parity() {
    namespace ds = vf::dsv41;
    constexpr int topk = ds::kSegRouteTopk;
    const auto require_bits = [](const array& got, const array& ref, const std::string& label) {
        const auto a = mx::contiguous(mx::view(got, mx::uint32));
        const auto b = mx::contiguous(mx::view(ref, mx::uint32));
        mx::eval(a, b);
        if (a.shape() != b.shape() ||
            std::memcmp(a.data<uint32_t>(), b.data<uint32_t>(), a.nbytes()) != 0) {
            throw std::runtime_error(label + ": route map differs from stock");
        }
    };
    for (const int rows : {33, 48, 64}) {
        for (const int experts : {384, ds::kMoeRouteMaxExperts}) {
            std::vector<uint32_t> indices;
            std::vector<float> weights;
            for (int r = 0; r < rows; ++r) {
                for (int k = 0; k < topk; ++k) {
                    const int rank = (r + k * 5) % topk;
                    // Cover experts with all rows, both mask words and only the high word.
                    const int expert = rank == 0 ? experts - 1 : (r * (topk - 1) + rank - 1);
                    indices.push_back(static_cast<uint32_t>(expert));
                    weights.push_back(k == 0 ? -0.0f : float(r * topk + k) / 197.0f);
                }
            }
            const ds::GateSelection sel{array(indices.data(), {rows, topk}, mx::uint32),
                                        array(weights.data(), {rows, topk}, mx::float32)};
            const auto got = ds::seg_route_maps_single_tg(sel, experts);
            const auto ref = ds::seg_route_maps_stock(sel, experts);
            const auto tag = "draft rows=" + std::to_string(rows) + " experts=" + std::to_string(experts);
            require_bits(got.row_map, ref.row_map, tag + " row_map");
            require_bits(got.inv, ref.inv, tag + " inv");
            require_bits(got.w_sorted, ref.w_sorted, tag + " w_sorted");
            require_bits(got.tiles.count, ref.tiles.count, tag + " tile count");
            const int entries = 4 * static_cast<int>(ref.tiles.count.item<uint32_t>());
            require_bits(mx::slice(got.tiles.tiles, {0}, {entries}),
                         mx::slice(ref.tiles.tiles, {0}, {entries}), tag + " tile offsets");
        }
    }
    // Dense E=6 split-tile coverage: R=33 (32+1) and R=64 (32+32) emit 12 tiles total.
    for (const int rows : {33, 64}) {
        constexpr int experts = topk;
        std::vector<uint32_t> indices;
        std::vector<float> weights;
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < topk; ++k) {
                indices.push_back(static_cast<uint32_t>((r + k * 5) % topk));
                weights.push_back(k == 0 ? -0.0f : float(r * topk + k) / 197.0f);
            }
        }
        const ds::GateSelection sel{array(indices.data(), {rows, topk}, mx::uint32),
                                    array(weights.data(), {rows, topk}, mx::float32)};
        const auto got = ds::seg_route_maps_single_tg(sel, experts);
        const auto ref = ds::seg_route_maps_stock(sel, experts);
        const auto tag = "dense_split rows=" + std::to_string(rows) + " experts=6";
        require_bits(got.row_map, ref.row_map, tag + " row_map");
        require_bits(got.inv, ref.inv, tag + " inv");
        require_bits(got.w_sorted, ref.w_sorted, tag + " w_sorted");
        require_bits(got.tiles.count, ref.tiles.count, tag + " tile count");
        const int tile_count = static_cast<int>(ref.tiles.count.item<uint32_t>());
        if (tile_count != 12) {
            throw std::runtime_error(tag + ": expected 12 split tiles");
        }
        const int entries = 4 * tile_count;
        require_bits(mx::slice(got.tiles.tiles, {0}, {entries}),
                     mx::slice(ref.tiles.tiles, {0}, {entries}), tag + " tile offsets");
    }
    std::puts("PASS: R=33/48/64 draft route maps and dense E=6 split tiles are bit-exact");
}

void test_bf16_head_parity() {
    const int k = 5120;
    const int n = 129280;
    auto weights = mx::allocator::malloc(size_t(n) * k * sizeof(mx::bfloat16_t));
    auto* dest = static_cast<mx::bfloat16_t*>(weights.buffer().raw_ptr());
    constexpr int chunk_rows = 4096;
    for (int offset = 0; offset < n; offset += chunk_rows) {
        const int rows = std::min(chunk_rows, n - offset);
        auto block = make_rand_bf16({rows, k}, 7001u + static_cast<uint64_t>(offset));
        mx::eval(block);
        std::memcpy(dest + size_t(offset) * k, block.data<mx::bfloat16_t>(),
                    size_t(rows) * k * sizeof(mx::bfloat16_t));
    }
    const array w(std::move(weights), {n, k}, mx::bfloat16);
    auto wt = mx::transpose(w);

    for (int width : {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 24, 31, 32, 48, 64, 96, 127, 128}) {
        auto x = make_distinct_lanes_bf16(width, k, 7100u + static_cast<uint64_t>(width));
        mx::eval(x);

        // Reference: independent M=1 stock matmul per lane followed by FP32 cast.
        std::vector<array> ref_lanes;
        ref_lanes.reserve(static_cast<size_t>(width));
        for (int l = 0; l < width; ++l) {
            auto xl = mx::slice(x, {l, 0}, {l + 1, k});
            ref_lanes.push_back(mx::matmul(xl, wt));
        }
        auto ref_bf16 = mx::concatenate(std::move(ref_lanes), 0);
        auto ref_f32 = mx::astype(ref_bf16, mx::float32);

        const bool expect_wide_head = width >= 10 && width <= 16;
        std::set<uintptr_t> poison_addresses;
        if (expect_wide_head) {
            mx::eval(ref_bf16, ref_f32);
            mx::synchronize();
            mx::clear_cache();
            // Seed the pool with buffers exactly the size of the next output.
            std::vector<array> poison;
            const size_t elements = size_t(width) * n;
            for (int i = 0; i < 2; ++i) {
                auto buffer = mx::allocator::malloc(elements * sizeof(uint16_t));
                auto* data = static_cast<uint16_t*>(buffer.buffer().raw_ptr());
                std::fill_n(data, elements, uint16_t{0x7fc0});
                poison_addresses.insert(reinterpret_cast<uintptr_t>(data));
                poison.emplace_back(std::move(buffer), mx::Shape{width, n}, mx::bfloat16);
            }
        }

        const auto wide_before = vf::dsv41::bf16_gemv::wide_head_calls;
        const auto before = vf::dsv41::bf16_gemv::calls;
        auto out = vf::dsv41::bf16_gemv::project(x, w);
        if (!out) {
            throw std::runtime_error("bf16_gemv::project declined full head shape");
        }
        if (vf::dsv41::bf16_gemv::calls != before + 1) {
            throw std::runtime_error("bf16_gemv::calls did not increment");
        }
        if (vf::dsv41::bf16_gemv::wide_head_calls != wide_before + expect_wide_head) {
            throw std::runtime_error("unexpected BF16 head route at width " + std::to_string(width));
        }
        if (expect_wide_head) {
            mx::eval(*out);
            const auto address = reinterpret_cast<uintptr_t>(out->data<uint16_t>());
            if (!poison_addresses.contains(address)) {
                throw std::runtime_error("BF16 head output did not reuse a qNaN buffer at width " +
                                         std::to_string(width));
            }
        }
        require_zero_diff(compare_bf16(ref_bf16, *out), "head_bf16_w" + std::to_string(width));
        require_zero_diff(compare_f32(ref_f32, mx::astype(*out, mx::float32)),
                          "head_f32_w" + std::to_string(width));
        if (width >= 32) {
            mx::clear_cache();
        }
    }

    // Verify non-divisible-by-4 tail N and non-contiguous sliced input across single and tiled paths.
    {
        const int tail_n = 1027;
        const int tail_k = 1280;
        auto w_tail = make_rand_bf16({tail_n, tail_k}, 7201);
        mx::eval(w_tail);
        auto wt_tail = mx::transpose(w_tail);
        for (int width : {3, 10, 16, 17, 31}) {
            auto x_pad = make_distinct_lanes_bf16(width, tail_k + 16, 7202u + static_cast<uint64_t>(width));
            auto x_slice = mx::slice(x_pad, {0, 4}, {width, tail_k + 4});
            mx::eval(x_pad);
            std::vector<array> refs;
            refs.reserve(static_cast<size_t>(width));
            for (int l = 0; l < width; ++l) {
                refs.push_back(mx::matmul(mx::slice(x_slice, {l, 0}, {l + 1, tail_k}), wt_tail));
            }
            auto ref = mx::concatenate(std::move(refs), 0);
            const auto wide_before = vf::dsv41::bf16_gemv::wide_head_calls;
            auto out = vf::dsv41::bf16_gemv::project(x_slice, w_tail);
            if (!out) {
                throw std::runtime_error("bf16_gemv::project declined tail shape");
            }
            if (vf::dsv41::bf16_gemv::wide_head_calls != wide_before) {
                throw std::runtime_error("BF16 tail shape selected the wide head route");
            }
            require_zero_diff(compare_bf16(ref, *out), "bf16_tail_sliced_w" + std::to_string(width));
        }
    }

    // Verify env toggle VESPERFORGE_DSV41_BF16_GEMV=0 and out-of-range guards fall back cleanly.
    {
        auto x = make_distinct_lanes_bf16(2, 1024, 7301);
        auto w_small = make_rand_bf16({1024, 1024}, 7302);
        mx::eval(x, w_small);
        setenv("VESPERFORGE_DSV41_BF16_GEMV", "0", 1);
        const auto bypassed = vf::dsv41::bf16_gemv::project(x, w_small);
        unsetenv("VESPERFORGE_DSV41_BF16_GEMV");
        if (bypassed.has_value()) {
            throw std::runtime_error("VESPERFORGE_DSV41_BF16_GEMV=0 did not disable kernel");
        }
        // W=1, W=129, and small N < 1024 must decline.
        auto x1 = make_distinct_lanes_bf16(1, 1024, 7303);
        auto x129 = make_distinct_lanes_bf16(129, 1024, 7305);
        auto w_tiny = make_rand_bf16({64, 1024}, 7304);
        mx::eval(x1, x129, w_tiny);
        if (vf::dsv41::bf16_gemv::project(x1, w_small).has_value()) {
            throw std::runtime_error("W=1 must fall back to stock");
        }
        if (vf::dsv41::bf16_gemv::project(x129, w_small).has_value()) {
            throw std::runtime_error("W=129 must fall back to stock");
        }
        if (vf::dsv41::bf16_gemv::project(x, w_tiny).has_value()) {
            throw std::runtime_error("N < 1024 must fall back to stock");
        }
    }
    mx::clear_cache();
    std::printf("PASS [bf16_head_parity]: W=2..128 x 129280 logits 0-ULP + route + qNaN reuse + tail + env toggle\n");
}

void test_bf16_woa_grouped_parity() {
    const int groups = 8;
    const int n = 1024;
    const int k = 4096;
    auto w_2d = make_rand_bf16({groups * n, k}, 7401);
    auto w_3d = mx::reshape(w_2d, {groups, n, k});
    auto w_3d_t = mx::transpose(w_3d, {0, 2, 1});
    mx::eval(w_2d);

    for (int width : {2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15, 16, 17, 24, 31, 32, 48, 64, 96, 127, 128}) {
        auto x_flat = make_distinct_lanes_bf16(width, groups * k, 7500u + static_cast<uint64_t>(width));
        auto o = mx::reshape(x_flat, {width, groups, k});
        mx::eval(o);

        // Reference: independent W=1 stock grouped matmul per lane, reshaped to [W, G * N].
        std::vector<array> ref_lanes;
        ref_lanes.reserve(static_cast<size_t>(width));
        for (int l = 0; l < width; ++l) {
            auto o_l = mx::slice(o, {l, 0, 0}, {l + 1, groups, k});
            auto o_g = mx::transpose(o_l, {1, 0, 2});
            auto y_g = mx::matmul(o_g, w_3d_t);
            ref_lanes.push_back(mx::reshape(mx::transpose(y_g, {1, 0, 2}), {1, groups * n}));
        }
        auto ref = mx::concatenate(std::move(ref_lanes), 0);

        auto out = vf::dsv41::bf16_gemv::project_grouped_wgn(o, w_2d);
        if (!out) {
            throw std::runtime_error("project_grouped_wgn declined grouped wo_a shape");
        }
        require_zero_diff(compare_bf16(ref, *out), "wo_a_grouped_w" + std::to_string(width));
        if (width >= 32) {
            mx::clear_cache();
        }
    }

    // Verify W=129 declines grouped BF16 GEMV cleanly.
    {
        auto o129 = make_rand_bf16({129, groups, k}, 7599u);
        mx::eval(o129);
        if (vf::dsv41::bf16_gemv::project_grouped_wgn(o129, w_2d).has_value()) {
            throw std::runtime_error("project_grouped_wgn accepted W=129");
        }
    }

    // Verify decode_linear routes BF16 head via bf16_gemv when exact_lanes=true.
    {
        vf::Weights weights;
        auto w_head = make_rand_bf16({1024, 1024}, 7601);
        mx::eval(w_head);
        weights.tensors.emplace("head.weight", w_head);
        for (int width : {4, 16, 17, 32, 128}) {
            auto x = make_distinct_lanes_bf16(width, 1024, 7602u + static_cast<uint64_t>(width));
            mx::eval(x);

            const auto before = vf::dsv41::bf16_gemv::calls;
            auto got = vf::dsv41::decode_linear(weights, x, "head", true);
            if (vf::dsv41::bf16_gemv::calls != before + 1) {
                throw std::runtime_error("decode_linear did not route exact BF16 to bf16_gemv");
            }
            auto ref = mx::squeeze(mx::matmul(mx::expand_dims(x, 1), mx::expand_dims(mx::transpose(w_head), 0)), 1);
            require_zero_diff(compare_bf16(ref, got), "decode_linear_bf16_w" + std::to_string(width));
        }
    }

    mx::clear_cache();
    std::printf("PASS [bf16_woa_grouped_parity]: W=2..128 x 8x[1024,4096] 0-ULP + decode_linear\n");
}

void test_affine_decode_row_exact_routing() {
    vf::precision::Context decode;
    decode.phase = vf::precision::Phase::decode;
    decode.default_row_exact_qmv = true;
    const vf::precision::Scope scope(decode);
    const bool nax = mx::metal::is_nax_available();

    struct Projection {
        std::string key;
        int k, n, bits;
        std::vector<int> widths;
    };
    constexpr int group = 64;
    for (const auto& [key, k, n, bits, widths] : std::vector<Projection>{
             {"head", 5120, 129280, 8, {5, 6, 8, 14, 15, 16}},
             {"layers.0.attn.wo_b", 8192, 5120, 4, {7, 8, 9, 12}},
             {"layers.0.attn.wo_b", 8192, 5120, 8, {8}}}) {
        vf::Weights weights;
        weights.defaults = {group, bits};
        const int packed_k = k * bits / 32;
        auto words = mx::arange(n * packed_k, mx::uint32);
        auto w = mx::reshape(words * array(uint32_t{2654435761}) + array(uint32_t{17431}), {n, packed_k});
        auto affine = mx::arange(n * (k / group), mx::float32);
        auto scales = mx::reshape(mx::astype(0.003f + 0.001f * mx::sin(affine), mx::bfloat16), {n, k / group});
        auto biases = mx::astype(scales * -0.43f, mx::bfloat16);
        mx::eval(w, scales, biases);
        weights.tensors.emplace(key + ".weight", w);
        weights.tensors.emplace(key + ".scales", scales);
        weights.tensors.emplace(key + ".biases", biases);

        for (const int rows : widths) {
            auto x = make_distinct_lanes_bf16(rows, k, 8731u + rows);
            mx::eval(x);
            const std::string label = key + " Q" + std::to_string(bits) + " R=" + std::to_string(rows);
            const bool expect_shared = nax && (key == "head" ? (rows == 6 || rows == 15) : (bits == 4 && rows == 8));
            const auto launch = [&] {
                const auto shared_before = vf::row_exact_qmv::calls[rows];
                const auto affine_before = vf::dsv41::affine_gemv::calls;
                auto out = vf::dsv41::decode_linear(weights, x, key, true);
                if (vf::row_exact_qmv::calls[rows] != shared_before + expect_shared ||
                    vf::dsv41::affine_gemv::calls != affine_before + !expect_shared) {
                    throw std::runtime_error("incorrect affine decode dispatch for " + label);
                }
                return out;
            };

            std::vector<array> individual;
            for (int row = 0; row < rows; ++row) {
                individual.push_back(mx::quantized_matmul(mx::slice(x, {row, 0}, {row + 1, k}),
                                                          w, scales, biases, true, group, bits));
            }
            auto ref = mx::concatenate(std::move(individual), 0);
            mx::eval(ref);
            std::vector<const uint16_t*> poisoned_addresses;
            if (expect_shared) {
                std::vector<array> poisoned;
                for (int i = 0; i < 4; ++i) {
                    poisoned.push_back(launch());
                    mx::eval(poisoned.back());
                    mx::synchronize();
                    auto* data = poisoned.back().data<uint16_t>();
                    std::fill_n(data, poisoned.back().size(), uint16_t{0x7fc0});
                    poisoned_addresses.push_back(data);
                }
            }
            auto out = launch();
            mx::eval(out);
            mx::synchronize();
            if (expect_shared &&
                std::find(poisoned_addresses.begin(), poisoned_addresses.end(), out.data<uint16_t>()) ==
                    poisoned_addresses.end()) {
                throw std::runtime_error("affine decode did not reuse a poisoned output buffer for " + label);
            }
            require_zero_diff(compare_bf16(ref, out), label);
            std::printf("PASS [affine_decode] %s %s 0-ULP\n", label.c_str(),
                        expect_shared ? "row-exact with qNaN buffer reuse" : "affine GEMV fallback");
        }
    }
    mx::synchronize();
    mx::clear_cache();
}

// Exhaustively verify all 256 E4M3 codes (including +/-0, subnormals, max, NaN)
// and all 256 E8M0 scales (including 0x00=2^-127, 0xFE=2^127, 0xFF=NaN).
void test_mxfp8_special_codes_parity() {
    const int n = 256;
    const int k = 256;
    std::vector<uint8_t> w_bytes(static_cast<size_t>(n) * k, 0);
    std::vector<uint8_t> sc_bytes(static_cast<size_t>(n) * (k / 32), 127);

    // Row r tests all 256 E4M3 byte codes across k=0..255 with scale = r.
    // Put non-NaN rows first (r=0..254) and NaN scale row at r=255.
    for (int r = 0; r < n; ++r) {
        const uint8_t s_code = static_cast<uint8_t>(r);
        for (int g = 0; g < k / 32; ++g) {
            // Mix extreme scales: target scale s_code, 0x00, 0x01, 0x7F, 0x80, 0xFE.
            uint8_t sc = s_code;
            if (r < 254 && g == 1) sc = 0x00;
            if (r < 254 && g == 2) sc = 0x7F;
            sc_bytes[static_cast<size_t>(r) * (k / 32) + static_cast<size_t>(g)] = sc;
        }
        for (int c = 0; c < k; ++c) {
            // Avoid NaN code (0x7F/0xFF) on normal rows except explicitly on rows 252..255.
            uint8_t code = static_cast<uint8_t>((c + r * 13) & 0xFF);
            if (r < 252 && (code == 0x7F || code == 0xFF)) {
                code = 0x7E;
            }
            w_bytes[static_cast<size_t>(r) * k + static_cast<size_t>(c)] = code;
        }
    }

    auto w = mx::contiguous(mx::view(array(w_bytes.data(), {n, k}, mx::uint8), mx::uint32));
    auto sc = mx::contiguous(array(sc_bytes.data(), {n, k / 32}, mx::uint8));
    mx::eval(w, sc);

    for (int width : {1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15, 16, 17, 24, 31, 32, 48, 64, 96, 127, 128}) {
        auto x = make_distinct_lanes_bf16(width, k, 7700u + static_cast<uint64_t>(width));
        mx::eval(x);
        auto ref = mx::squeeze(mx::quantized_matmul(
            mx::expand_dims(x, 1), mx::expand_dims(w, 0), mx::expand_dims(sc, 0),
            std::nullopt, true, 32, 8, "mxfp8"), 1);
        auto out = vf::dsv41::mxfp8_gemv::project(x, w, sc, vf::Quant{32, 8}, vf::QuantMode::mxfp8, false);
        if (!out) {
            throw std::runtime_error("mxfp8_gemv::project declined special-code matrix");
        }
        auto a = mx::contiguous(mx::astype(ref, mx::bfloat16));
        auto b = mx::contiguous(mx::astype(*out, mx::bfloat16));
        mx::eval(a, b);
        const auto* pa = reinterpret_cast<const uint16_t*>(a.data<mx::bfloat16_t>());
        const auto* pb = reinterpret_cast<const uint16_t*>(b.data<mx::bfloat16_t>());
        for (size_t i = 0; i < a.size(); ++i) {
            const bool a_nan = ((pa[i] & 0x7F80u) == 0x7F80u) && ((pa[i] & 0x007Fu) != 0);
            const bool b_nan = ((pb[i] & 0x7F80u) == 0x7F80u) && ((pb[i] & 0x007Fu) != 0);
            if (a_nan && b_nan) continue;
            if (pa[i] != pb[i]) {
                std::fprintf(stderr, "FAIL [mxfp8_special W=%d idx=%zu]: ref=0x%04x got=0x%04x\n",
                             width, i, pa[i], pb[i]);
                throw std::runtime_error("mxfp8 special code mismatch");
            }
        }
    }
    mx::clear_cache();
    std::printf("PASS [mxfp8_special_codes_parity]: all 256 E4M3 x 256 E8M0 codes W=1..128 0-ULP\n");
}

void test_mxfp8_shapes_parity() {
    struct ShapeSpec {
        const char* name;
        int k;
        int n;
    };
    const std::vector<ShapeSpec> shapes = {
        {"wq_a", 5120, 1280},
        {"wq_b", 1280, 32768},
        {"wkv", 5120, 512},
        {"wo_b", 8192, 5120},
        {"shared.w13", 5120, 2304},
        {"shared.w2", 2304, 5120},
        {"indexer.wq_b", 1280, 4096},
    };
    for (const auto& s : shapes) {
        auto raw = make_rand_bf16({s.n, s.k}, 7800u + static_cast<uint64_t>(s.n) * 7u);
        auto q = mx::quantize(raw, 32, 8, "mxfp8");
        auto w = mx::contiguous(q[0]);
        auto sc = mx::contiguous(q[1]);
        mx::eval(w, sc);
        for (int width : {1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 17, 24, 31, 32, 48, 64, 96, 127, 128}) {
            auto x = make_distinct_lanes_bf16(width, s.k, 7850u + static_cast<uint64_t>(width));
            mx::eval(x);
            std::vector<array> ref_lanes;
            ref_lanes.reserve(static_cast<size_t>(width));
            for (int l = 0; l < width; ++l) {
                ref_lanes.push_back(mx::quantized_matmul(
                    mx::slice(x, {l, 0}, {l + 1, s.k}), w, sc, std::nullopt, true, 32, 8, "mxfp8"));
            }
            auto ref = mx::concatenate(std::move(ref_lanes), 0);
            // Verify kernel 0-ULP on every shape and width.
            auto out = vf::dsv41::mxfp8_gemv::project(x, w, sc, vf::Quant{32, 8}, vf::QuantMode::mxfp8, false);
            if (!out) {
                throw std::runtime_error(std::string("mxfp8_gemv declined ") + s.name);
            }
            require_zero_diff(compare_bf16(ref, *out),
                              std::string("mxfp8_") + s.name + "_w" + std::to_string(width));
            if (width >= 64) {
                mx::clear_cache();
            }
        }
        mx::clear_cache();
    }

    // Verify tail N not divisible by 8, sliced non-contiguous x, decode_linear routing, and env toggle.
    {
        const int tail_n = 519;
        const int tail_k = 1024;
        auto q = mx::quantize(make_rand_bf16({tail_n, tail_k}, 7901), 32, 8, "mxfp8");
        auto w = mx::contiguous(q[0]);
        auto sc = mx::contiguous(q[1]);
        auto x_pad = make_distinct_lanes_bf16(4, tail_k + 16, 7902);
        auto x_slice = mx::slice(x_pad, {0, 8}, {4, tail_k + 8});
        mx::eval(w, sc, x_pad);

        auto ref = mx::squeeze(mx::quantized_matmul(
            mx::expand_dims(x_slice, 1), mx::expand_dims(w, 0), mx::expand_dims(sc, 0),
            std::nullopt, true, 32, 8, "mxfp8"), 1);

        vf::Weights weights;
        weights.tensors.emplace("proj.weight", w);
        weights.tensors.emplace("proj.scales", sc);
        weights.overrides.emplace("proj", vf::Quant{32, 8});
        weights.modes.emplace("proj", vf::QuantMode::mxfp8);

        const auto before = vf::dsv41::mxfp8_gemv::calls;
        auto got = vf::dsv41::decode_linear(weights, x_slice, "proj", true);
        if (vf::dsv41::mxfp8_gemv::calls != before + 1) {
            throw std::runtime_error("decode_linear did not route exact MXFP8 to mxfp8_gemv");
        }
        require_zero_diff(compare_bf16(ref, got), "mxfp8_tail_sliced_decode_linear");

        setenv("VESPERFORGE_DSV41_MXFP8_GEMV", "0", 1);
        const auto calls_before_off = vf::dsv41::mxfp8_gemv::calls;
        auto got_off = vf::dsv41::decode_linear(weights, x_slice, "proj", true);
        unsetenv("VESPERFORGE_DSV41_MXFP8_GEMV");
        if (vf::dsv41::mxfp8_gemv::calls != calls_before_off) {
            throw std::runtime_error("VESPERFORGE_DSV41_MXFP8_GEMV=0 did not disable kernel");
        }
        require_zero_diff(compare_bf16(ref, got_off), "mxfp8_env_off_fallback");

        // Verify non-divisible tail N on SG=4 (N=519) and SG=8 (N=2049, 5121) across single and tiled widths.
        for (int n_tail : {519, 2049, 5121}) {
            auto qt = mx::quantize(make_rand_bf16({n_tail, tail_k}, 7910u + static_cast<uint64_t>(n_tail)),
                                   32, 8, "mxfp8");
            auto wt = mx::contiguous(qt[0]);
            auto sct = mx::contiguous(qt[1]);
            mx::eval(wt, sct);
            for (int width : {4, 5, 6, 7, 16, 17, 31, 32, 127, 128}) {
                auto x_pad_t = make_distinct_lanes_bf16(width, tail_k + 16,
                                                        7920u + static_cast<uint64_t>(n_tail + width));
                auto xt = mx::slice(x_pad_t, {0, 8}, {width, tail_k + 8});
                mx::eval(x_pad_t);
                auto ref_t = mx::squeeze(mx::quantized_matmul(
                    mx::expand_dims(xt, 1), mx::expand_dims(wt, 0), mx::expand_dims(sct, 0),
                    std::nullopt, true, 32, 8, "mxfp8"), 1);
                auto got_t = vf::dsv41::mxfp8_gemv::project(xt, wt, sct, vf::Quant{32, 8}, vf::QuantMode::mxfp8);
                if (!got_t) {
                    throw std::runtime_error("mxfp8_gemv declined tail-N SG=4/8 shape");
                }
                require_zero_diff(compare_bf16(ref_t, *got_t),
                                  "mxfp8_tail_n" + std::to_string(n_tail) + "_w" + std::to_string(width));
            }
        }

        // W=1 and W=129 stay on stock MLX.
        auto x1 = make_distinct_lanes_bf16(1, tail_k, 7903);
        auto x129 = make_distinct_lanes_bf16(129, tail_k, 7904);
        mx::eval(x1, x129);
        if (vf::dsv41::mxfp8_gemv::project(x1, w, sc, vf::Quant{32, 8}, vf::QuantMode::mxfp8).has_value()) {
            throw std::runtime_error("W=1 MXFP8 must stay on stock MLX");
        }
        if (vf::dsv41::mxfp8_gemv::project(x129, w, sc, vf::Quant{32, 8}, vf::QuantMode::mxfp8).has_value()) {
            throw std::runtime_error("W=129 MXFP8 must stay on stock MLX");
        }
    }
    mx::clear_cache();
    std::printf("PASS [mxfp8_shapes_parity]: all 7 DeepSeek shapes W=1..128 0-ULP + tail + env toggle\n");
}

// Exhaustively verify all non-NaN E4M3 codes x 8 E8M0 exponents including e=0
// BF16 subnormals, signed zero and extreme cancellation against stock BF16.
void test_woa8_special_codes_parity() {
    constexpr int groups = 1;
    constexpr int n = 1024;
    constexpr int k = 4096;
    std::vector<uint8_t> codes(static_cast<size_t>(n) * k, 0u);
    std::vector<uint8_t> scales(static_cast<size_t>(n) * (k / 32), 127u);
    const uint8_t test_exps[8] = {0u, 1u, 2u, 115u, 120u, 127u, 130u, 135u};

    for (int r = 0; r < n; ++r) {
        for (int g = 0; g < k / 32; ++g) {
            scales[static_cast<size_t>(r) * (k / 32) + g] = test_exps[(r + g) % 8];
        }
        if (r < 16) {
            // Stress extreme positive/negative cancellation, signed zeros and e=0 subnormals.
            for (int c = 0; c < k; ++c) {
                uint8_t code = 0u;
                if ((c % 8) == 0) code = 0x7Eu;       // +448.0
                else if ((c % 8) == 1) code = 0xFEu;  // -448.0
                else if ((c % 8) == 2) code = 0x00u;  // +0.0
                else if ((c % 8) == 3) code = 0x80u;  // -0.0
                else if ((c % 8) == 4) code = 0x01u;  // +min subnormal
                else if ((c % 8) == 5) code = 0x81u;  // -min subnormal
                else code = static_cast<uint8_t>((r * 17 + c) & 0x7Eu);
                codes[static_cast<size_t>(r) * k + c] = code;
            }
        } else {
            for (int c = 0; c < k; ++c) {
                uint8_t code = static_cast<uint8_t>((r * 31 + c) & 0xFF);
                if ((code & 0x7Fu) == 0x7Fu) {
                    code &= 0xFEu;
                }
                codes[static_cast<size_t>(r) * k + c] = code;
            }
        }
    }

    auto w_u32 = mx::contiguous(mx::view(array(codes.data(), {n, k}, mx::uint8), mx::uint32));
    auto sc_u8 = mx::contiguous(array(scales.data(), {n, k / 32}, mx::uint8));
    auto w_bf16 = mx::contiguous(
        mx::dequantize(w_u32, sc_u8, std::nullopt, 32, 8, "mxfp8", std::nullopt, mx::bfloat16));
    mx::eval(w_u32, sc_u8, w_bf16);

    for (int width : {1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 17, 24, 31, 32, 48, 64, 96, 127, 128}) {
        auto x = mx::reshape(make_distinct_lanes_bf16(width, groups * k, 5100u + static_cast<uint64_t>(width)),
                             {width, groups, k});
        mx::eval(x);
        auto ref = vf::dsv41::woa8_stock_bf16_reference(x, w_bf16, groups, n, k, true);
        const uint64_t before = vf::dsv41::bf16_gemv::woa8_calls;
        auto got = vf::dsv41::bf16_gemv::project_grouped_woa8_wgn(x, w_u32, sc_u8);
        if (!got) {
            throw std::runtime_error("project_grouped_woa8_wgn declined special_codes shape");
        }
        if (vf::dsv41::bf16_gemv::woa8_calls != before + 1) {
            throw std::runtime_error("woa8_calls did not increment");
        }
        require_zero_diff(compare_bf16(ref, *got), "woa8_special_codes_w" + std::to_string(width));
    }

    mx::clear_cache();
    std::printf("PASS [woa8_special_codes_parity]: all 254 non-NaN E4M3 x 8 E8M0 + subnormals + cancellation W=1..128 0-ULP\n");
}

// Verify WOA8 grouped GEMV under non-divisible tail rows (N_OUT % (SG*RPS) != 0),
// non-256-multiple K_IN (k4 % 64 == 32), and a NaN-poisoned allocator pool.
void test_woa8_tail_and_nan_pool_parity() {
    struct TailShape {
        const char* name;
        int groups;
        int n;
        int k;
    };
    const TailShape shapes[] = {
        {"tail_n1025_k1024", 2, 1025, 1024},
        {"tail_n1031_k1152", 2, 1031, 1152},
        {"tail_n1039_k4096", 2, 1039, 4096},
    };

    // Seed the MLX GPU allocator cache with NaN-filled buffers so recycled allocations
    // catch any out-of-bounds read or skipped tail write.
    {
        std::vector<array> poison;
        for (int i = 0; i < 6; ++i) {
            poison.push_back(mx::full({4096, 1024}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16));
        }
        mx::eval(poison);
        mx::synchronize();
    }

    for (const auto& s : shapes) {
        auto raw = make_rand_bf16({s.groups * s.n, s.k}, 98500u + static_cast<uint64_t>(s.n) * 13u);
        auto q = mx::quantize(raw, 32, 8, "mxfp8");
        auto w_u32 = mx::contiguous(q[0]);
        auto sc_u8 = mx::contiguous(q[1]);
        auto w_bf16 = mx::contiguous(
            mx::dequantize(w_u32, sc_u8, std::nullopt, 32, 8, "mxfp8", std::nullopt, mx::bfloat16));
        mx::eval(w_u32, sc_u8, w_bf16);

        for (int r : {1, 2, 4, 5, 6, 8, 12, 16, 17}) {
            auto x = mx::reshape(
                make_distinct_lanes_bf16(r, s.groups * s.k, 98700u + static_cast<uint64_t>(s.n + r)),
                {r, s.groups, s.k});
            mx::eval(x);
            auto ref = vf::dsv41::woa8_stock_bf16_reference(x, w_bf16, s.groups, s.n, s.k, true);
            const uint64_t before = vf::dsv41::bf16_gemv::woa8_calls;
            auto got = vf::dsv41::bf16_gemv::project_grouped_woa8_wgn(x, w_u32, sc_u8);
            if (!got) {
                throw std::runtime_error(std::string("project_grouped_woa8_wgn declined ") + s.name);
            }
            if (vf::dsv41::bf16_gemv::woa8_calls != before + 1) {
                throw std::runtime_error("woa8_calls did not increment on tail shape");
            }
            require_zero_diff(compare_bf16(ref, *got),
                              std::string("woa8_") + s.name + "_r" + std::to_string(r));
        }
    }
    mx::clear_cache();
    std::printf("PASS [woa8_tail_and_nan_pool_parity]: non-divisible tail rows + k4%%64==32 + NaN pool R=1..17 0-ULP\n");
}

// Full M-range, transposed-stride, exact_lanes=true/false, probe rejection,
// and attention_output_proj_cohort 0-ULP regression for 3-tier WOA8 dispatch.
void test_woa8_dispatch_full_range_parity() {
    // 1. Production grouped geometry 8 x [1024, 4096] across M in {1..2049}.
    {
        constexpr int groups = 8;
        constexpr int n = 1024;
        constexpr int k = 4096;
        auto raw = make_rand_bf16({groups * n, k}, 9501u);
        auto q = mx::quantize(raw, 32, 8, "mxfp8");
        auto w_u32 = mx::contiguous(q[0]);
        auto sc_u8 = mx::contiguous(q[1]);
        auto w_bf16 = mx::contiguous(
            mx::dequantize(w_u32, sc_u8, std::nullopt, 32, 8, "mxfp8", std::nullopt, mx::bfloat16));
        mx::eval(w_u32, sc_u8, w_bf16);

        const auto make_probe = [&](int width) {
            auto pattern = mx::arange(groups * width * k);
            auto phases = mx::multiply(mx::astype(pattern, mx::float32), array(0.113f));
            return mx::astype(mx::reshape(mx::sin(phases), {width, groups, k}), mx::bfloat16);
        };
        const auto policy_opt = vf::dsv41::woa8_probe_policy(
            w_u32, sc_u8, w_bf16, groups, n, k, make_probe);
        if (!policy_opt) {
            throw std::runtime_error("woa8_probe_policy rejected bit-exact E4M3*E8M0 weights");
        }
        const vf::dsv41::Woa8Policy policy = *policy_opt;

        // Verify non-exact BF16 weights are honestly rejected.
        if (vf::dsv41::woa8_probe_policy(w_u32, sc_u8, raw, groups, n, k, make_probe).has_value()) {
            throw std::runtime_error("woa8_probe_policy accepted non-exact BF16 weights");
        }

        // Verify exact_lanes=true for M in {1..129}, including non-contiguous transposed stride.
        for (int m : {1, 4, 6, 8, 12, 16, 17, 24, 31, 32, 48, 64, 96, 127, 128, 129}) {
            auto x_gmk = make_rand_bf16({groups, m, k}, 9600u + static_cast<uint64_t>(m));
            // Non-contiguous transposed [M, G, K] view exercising real transpose strides.
            auto x_trans = mx::transpose(x_gmk, {1, 0, 2});
            mx::eval(x_gmk);

            vf::dsv41::Woa8Route route = vf::dsv41::Woa8Route::dequant_bf16_fallback;
            auto ref = vf::dsv41::woa8_stock_bf16_reference(x_trans, w_bf16, groups, n, k, true);
            auto got = vf::dsv41::woa8_dispatch(x_trans, w_u32, sc_u8, groups, n, k, true, policy, &route);
            if (m <= 128 && route != vf::dsv41::Woa8Route::gemv_q8_to_bf16) {
                throw std::runtime_error("exact_lanes W<=128 did not route to gemv_q8_to_bf16");
            }
            if (m == 129 && route != vf::dsv41::Woa8Route::dequant_bf16_fallback) {
                throw std::runtime_error("exact_lanes M=129 did not route to dequant_bf16_fallback");
            }
            require_zero_diff(compare_bf16(ref, got), "woa8_exact_transposed_m" + std::to_string(m));
            if (m >= 32) {
                mx::clear_cache();
            }
        }

        // Verify prefill routing at 16 and around the 32-row threshold.
        for (int m : {1, 2, 3, 4, 5, 15, 16, 31, 32, 33, 63, 64, 65, 256, 1024, 2047, 2048, 2049}) {
            auto x_gmk = make_rand_bf16({groups, m, k}, 9700u + static_cast<uint64_t>(m));
            auto x_trans = mx::transpose(x_gmk, {1, 0, 2});
            mx::eval(x_gmk);

            vf::dsv41::Woa8Route route = vf::dsv41::Woa8Route::dequant_bf16_fallback;
            auto ref = vf::dsv41::woa8_stock_bf16_reference(x_trans, w_bf16, groups, n, k, false);
            auto got = vf::dsv41::woa8_dispatch(x_trans, w_u32, sc_u8, groups, n, k, false, policy, &route);
            if (m == 1 && route != vf::dsv41::Woa8Route::gemv_q8_to_bf16) {
                throw std::runtime_error("non-exact M=1 did not route to gemv_q8_to_bf16");
            }
            if (m >= 5 && m <= 31 && route != vf::dsv41::Woa8Route::dequant_bf16_fallback) {
                throw std::runtime_error("5<=M<=31 did not route to dequant_bf16_fallback");
            }
            if (m >= 32 && policy.allow_mxfp8_prefill &&
                route != vf::dsv41::Woa8Route::mxfp8_qmm_prefill) {
                throw std::runtime_error("M>=32 with certified policy did not route to mxfp8_qmm_prefill");
            }
            if (m >= 32 && !policy.allow_mxfp8_prefill &&
                route != vf::dsv41::Woa8Route::dequant_bf16_fallback) {
                throw std::runtime_error("M>=32 without certified policy did not keep dequant_bf16_fallback");
            }
            require_zero_diff(compare_bf16(ref, got), "woa8_prefill_m" + std::to_string(m));
            mx::clear_cache();
        }

        // Verify attention_output_proj_cohort uses per-model WOA8 policy via woa8_dispatch
        // and releases policy state automatically across repeated model load/unload cycles.
        {
            vf::dsv41::Config cfg = vf::dsv41::Config::production_40();
            vf::Weights w_stock;
            vf::Weights w_woa8;
            auto wo_b = make_rand_bf16({cfg.hidden_size, groups * n}, 9801u);
            mx::eval(wo_b);
            w_stock.tensors.emplace("attn.wo_a.weight", w_bf16);
            w_stock.tensors.emplace("attn.wo_b.weight", wo_b);

            w_woa8.tensors.emplace("attn.wo_a.weight", w_u32);
            w_woa8.tensors.emplace("attn.wo_a.scales", sc_u8);
            w_woa8.overrides.emplace("attn.wo_a", vf::Quant{32, 8});
            w_woa8.modes.emplace("attn.wo_a", vf::QuantMode::mxfp8);
            w_woa8.tensors.emplace("attn.wo_b.weight", wo_b);

            for (int cycle = 0; cycle < 3; ++cycle) {
                vf::dsv41::Model model(cfg, vf::Weights{});
                if (model.woa8_policy(0).has_value() || model.woa8_policy(1).has_value() ||
                    model.woa8_policy(-1).has_value() || model.woa8_policy(cfg.num_layers).has_value()) {
                    throw std::runtime_error("fresh model must start with empty woa8 policies");
                }
                // Adopt layer 0 only, simulating partial adoption before an early unload.
                model.set_woa8_policy(0, policy);
                if (!model.woa8_policy(0).has_value() || model.woa8_policy(1).has_value()) {
                    throw std::runtime_error("model woa8_policy state did not match adopted layers");
                }
                if (cycle == 0) {
                    for (auto [m, exact] : std::vector<std::pair<int, bool>>{
                             {1, false}, {2, true}, {4, true}, {4, false}, {8, true}, {16, true},
                             {17, true}, {32, true}, {64, true}, {128, true}, {32, false}, {65, false}}) {
                        auto o_all = make_distinct_lanes_bf16(m, groups * k, 9810u + static_cast<uint64_t>(m));
                        mx::eval(o_all);
                        const uint64_t before = vf::dsv41::bf16_gemv::woa8_calls;
                        auto ref_out = vf::dsv41::attention_output_proj_cohort(o_all, w_stock, "attn", cfg, exact);
                        auto got_out = vf::dsv41::attention_output_proj_cohort(
                            o_all, w_woa8, "attn", cfg, exact, model.woa8_policy(0));
                        if ((exact && m <= 128) && vf::dsv41::bf16_gemv::woa8_calls != before + 1) {
                            throw std::runtime_error("adopted model policy did not dispatch woa8 gemv");
                        }
                        require_zero_diff(
                            compare_bf16(ref_out, got_out),
                            "attn_cohort_woa8_m" + std::to_string(m) + "_ex" + std::to_string(exact ? 1 : 0));
                    }
                    // Unadopted layer passes std::nullopt and must not dispatch the WOA8 GEMV kernel.
                    auto o_one = make_distinct_lanes_bf16(1, groups * k, 9899u);
                    mx::eval(o_one);
                    const uint64_t before_unadopted = vf::dsv41::bf16_gemv::woa8_calls;
                    auto unadopted_out = vf::dsv41::attention_output_proj_cohort(
                        o_one, w_woa8, "attn", cfg, true, model.woa8_policy(1));
                    mx::eval(unadopted_out);
                    if (vf::dsv41::bf16_gemv::woa8_calls != before_unadopted) {
                        throw std::runtime_error("unadopted layer unexpectedly dispatched woa8 gemv");
                    }
                }
            }
        }

        // Verify env toggle VESPERFORGE_DSV41_WOA8=0 disables WOA8 adoption cleanly.
        setenv("VESPERFORGE_DSV41_WOA8", "0", 1);
        if (vf::dsv41::woa8_enabled()) {
            unsetenv("VESPERFORGE_DSV41_WOA8");
            throw std::runtime_error("VESPERFORGE_DSV41_WOA8=0 did not disable woa8_enabled");
        }
        unsetenv("VESPERFORGE_DSV41_WOA8");
        if (!vf::dsv41::woa8_enabled()) {
            throw std::runtime_error("woa8_enabled must default to true");
        }

        std::printf("PASS [woa8_dispatch_prod]: policy(mxfp8_prefill=%d) M=1..2049 + cohort 0-ULP\n",
                    policy.allow_mxfp8_prefill ? 1 : 0);
    }
    mx::clear_cache();

    // 2. Large-M boundary M in {8191, 8192} at full production N=1024, K=4096 (G=1 for zero swap).
    {
        constexpr int groups = 1;
        constexpr int n = 1024;
        constexpr int k = 4096;
        auto raw = make_rand_bf16({groups * n, k}, 9901u);
        auto q = mx::quantize(raw, 32, 8, "mxfp8");
        auto w_u32 = mx::contiguous(q[0]);
        auto sc_u8 = mx::contiguous(q[1]);
        auto w_bf16 = mx::contiguous(
            mx::dequantize(w_u32, sc_u8, std::nullopt, 32, 8, "mxfp8", std::nullopt, mx::bfloat16));
        mx::eval(w_u32, sc_u8, w_bf16);

        const auto make_probe = [&](int width) {
            auto pattern = mx::arange(groups * width * k);
            auto phases = mx::multiply(mx::astype(pattern, mx::float32), array(0.113f));
            return mx::astype(mx::reshape(mx::sin(phases), {width, groups, k}), mx::bfloat16);
        };
        const auto policy_opt = vf::dsv41::woa8_probe_policy(
            w_u32, sc_u8, w_bf16, groups, n, k, make_probe);
        if (!policy_opt) {
            throw std::runtime_error("woa8_probe_policy failed on G=1 large-M fixture");
        }
        for (int m : {4096, 8191, 8192}) {
            auto x_gmk = make_rand_bf16({groups, m, k}, 9950u + static_cast<uint64_t>(m));
            auto x_trans = mx::transpose(x_gmk, {1, 0, 2});
            mx::eval(x_gmk);
            vf::dsv41::Woa8Route route = vf::dsv41::Woa8Route::dequant_bf16_fallback;
            auto ref = vf::dsv41::woa8_stock_bf16_reference(x_trans, w_bf16, groups, n, k, false);
            auto got = vf::dsv41::woa8_dispatch(x_trans, w_u32, sc_u8, groups, n, k, false, *policy_opt, &route);
            if (policy_opt->allow_mxfp8_prefill && route != vf::dsv41::Woa8Route::mxfp8_qmm_prefill) {
                throw std::runtime_error("large-M with certified policy did not route to mxfp8_qmm_prefill");
            }
            require_zero_diff(compare_bf16(ref, got), "woa8_large_m" + std::to_string(m));
            mx::clear_cache();
        }
        std::printf("PASS [woa8_dispatch_large_m]: M=4096,8191,8192 (1x[1024,4096]) 0-ULP\n");
    }
    mx::clear_cache();
}

void run_bench_bf16() {
    std::printf("\n=== BF16 GEMV pure-GPU benchmark ===\n");
    {
        const int k = 5120;
        const int n = 129280;
        auto w = make_rand_bf16({n, k}, 8001);
        auto wt = mx::transpose(w);
        auto wt_exp = mx::expand_dims(wt, 0);
        mx::eval(w);
        const double gb = static_cast<double>(n) * k * 2.0 / 1e9;
        for (int width : {1, 2, 3, 4, 5, 6}) {
            auto x = make_distinct_lanes_bf16(width, k, 8010u + static_cast<uint64_t>(width));
            mx::eval(x);
            const double us_ex = bench_gpu_us([&](int) {
                return mx::squeeze(mx::matmul(mx::expand_dims(x, 1), wt_exp), 1);
            }, 1, 2, 9);
            const double us_wi = bench_gpu_us([&](int) {
                return mx::matmul(x, wt);
            }, 1, 2, 9);
            double us_ours = us_ex;
            if (width >= 2) {
                us_ours = bench_gpu_us([&](int) {
                    return *vf::dsv41::bf16_gemv::project(x, w);
                }, 1, 2, 9);
            }
            std::printf("head [W=%d, 5120->129280, 1324MB]: stock_exact=%6.1f us (%5.1f GB/s) | "
                        "stock_wide=%6.1f us (%5.1f GB/s) | dsv41_bf16=%6.1f us (%5.1f GB/s, %.2fx)\n",
                        width, us_ex, gb / (us_ex * 1e-6),
                        us_wi, gb / (us_wi * 1e-6),
                        us_ours, gb / (us_ours * 1e-6),
                        us_ex / us_ours);
        }
    }
    mx::clear_cache();
    {
        const int g = 8;
        const int n = 1024;
        const int k = 4096;
        const int ring = 8;
        std::vector<array> w2ds, wts, wt_exps;
        for (int r = 0; r < ring; ++r) {
            auto w2d = make_rand_bf16({g * n, k}, 8100u + static_cast<uint64_t>(r));
            mx::eval(w2d);
            auto w3d = mx::reshape(w2d, {g, n, k});
            auto wt = mx::transpose(w3d, {0, 2, 1});
            w2ds.push_back(w2d);
            wts.push_back(wt);
            wt_exps.push_back(mx::expand_dims(wt, 1));
        }
        const double gb = static_cast<double>(g) * n * k * 2.0 / 1e9;
        for (int width : {1, 2, 3, 4, 5, 6}) {
            auto x_flat = make_distinct_lanes_bf16(width, g * k, 8200u + static_cast<uint64_t>(width));
            auto o = mx::reshape(x_flat, {width, g, k});
            mx::eval(o);
            const double us_ex = bench_gpu_us([&](int i) {
                auto o_g = mx::transpose(o, {1, 0, 2});
                auto y_g = mx::squeeze(mx::matmul(mx::expand_dims(o_g, 2), wt_exps[i % ring]), 2);
                return mx::reshape(mx::transpose(y_g, {1, 0, 2}), {width, g * n});
            }, ring, 2, 9);
            const double us_wi = bench_gpu_us([&](int i) {
                auto o_g = mx::transpose(o, {1, 0, 2});
                auto y_g = mx::matmul(o_g, wts[i % ring]);
                return mx::reshape(mx::transpose(y_g, {1, 0, 2}), {width, g * n});
            }, ring, 2, 9);
            double us_ours = us_ex;
            if (width >= 2) {
                us_ours = bench_gpu_us([&](int i) {
                    return *vf::dsv41::bf16_gemv::project_grouped_wgn(o, w2ds[i % ring]);
                }, ring, 2, 9);
            }
            std::printf("wo_a [W=%d, 8x4096->1024, 67.1MB]: stock_exact=%6.1f us (%5.1f GB/s) | "
                        "stock_wide=%6.1f us (%5.1f GB/s) | dsv41_bf16=%6.1f us (%5.1f GB/s, %.2fx)\n",
                        width, us_ex, gb / (us_ex * 1e-6),
                        us_wi, gb / (us_wi * 1e-6),
                        us_ours, gb / (us_ours * 1e-6),
                        us_ex / us_ours);
        }
    }
    mx::clear_cache();
}

void run_woa8_diag() {
    std::printf("\n=== WOA8 root-cause diagnostic (exact E4M3*2^e weights vs text.cpp probe) ===\n");
    const int g = 8;
    const int n = 1024;
    const int k = 4096;
    auto raw = make_rand_bf16({g, n, k}, 9001);
    auto q = mx::quantize(raw, 32, 8, "mxfp8");
    auto bf16_exact = mx::dequantize(q[0], q[1], std::nullopt, 32, 8, "mxfp8", std::nullopt, mx::bfloat16);
    auto unpacked = mx::dequantize(q[0], q[1], std::nullopt, 32, 8, "mxfp8", std::nullopt, mx::bfloat16);
    mx::eval(q[0], q[1], bf16_exact, unpacked);

    const BitDiff wdiff = compare_bf16(bf16_exact, unpacked);
    std::printf("Step 1 weight roundtrip (bf16 vs dequant(E4M3*2^e)): diff=%zu/%zu max_ulp=%d\n",
                wdiff.count, bf16_exact.size(), wdiff.max_ulp);

    // Check raw BF16 representability: fraction of random BF16 values exact in E4M3*2^e.
    auto raw_q = mx::quantize(raw, 32, 8, "mxfp8");
    auto raw_rt = mx::dequantize(raw_q[0], raw_q[1], std::nullopt, 32, 8, "mxfp8", std::nullopt, mx::bfloat16);
    const BitDiff raw_diff = compare_bf16(raw, raw_rt);
    std::printf("General BF16 (7-bit mantissa) roundtrip to E4M3 (3-bit mantissa): diff=%zu/%zu (%.2f%% non-exact)\n",
                raw_diff.count, raw.size(), 100.0 * static_cast<double>(raw_diff.count) / static_cast<double>(raw.size()));

    // Step 2: test vf_dsv41_try_woa8 exact probe (native/text.cpp:3949-3962) on 100% E4M3-exact weights.
    vf::dsv41::Woa8View view{q[0], q[1]};
    auto wt = mx::swapaxes(bf16_exact, -2, -1);
    const auto check_case = [&](int width, bool exact_rows, bool heavy) {
        array probe(0.0f);
        if (!heavy) {
            auto pattern = mx::arange(g * width * k);
            auto phases = mx::multiply(mx::astype(pattern, mx::float32), array(0.113f));
            probe = mx::astype(mx::reshape(mx::sin(phases), {g, width, k}), mx::bfloat16);
        } else {
            auto flat = make_distinct_lanes_bf16(width, g * k, 9100u + static_cast<uint64_t>(width));
            probe = mx::transpose(mx::reshape(flat, {width, g, k}), {1, 0, 2});
        }
        mx::eval(probe);
        const bool view_ok = view.matches_stock(probe, bf16_exact, {}, exact_rows);
        auto ref = exact_rows
            ? mx::squeeze(mx::matmul(mx::expand_dims(probe, 2), mx::expand_dims(wt, 1)), 2)
            : mx::matmul(probe, wt);
        auto proj = exact_rows
            ? mx::squeeze(mx::quantized_matmul(mx::expand_dims(probe, 2),
                                               mx::expand_dims(q[0], 1),
                                               mx::expand_dims(q[1], 1),
                                               std::nullopt, true, 32, 8, "mxfp8"), 2)
            : view.project(probe);
        const BitDiff d = compare_bf16(ref, proj);
        std::printf("  probe=%-6s exact_rows=%d W=%2d: matches_stock=%d diff=%6zu/%6zu max_ulp=%d\n",
                    heavy ? "heavy" : "sin", exact_rows ? 1 : 0, width,
                    view_ok ? 1 : 0, d.count, ref.size(), d.max_ulp);
    };
    for (bool heavy : {false, true}) {
        for (int w : {1, 2, 3, 4}) check_case(w, true, heavy);
        for (int w : {1, 16, 64}) check_case(w, false, heavy);
    }
    mx::clear_cache();
}

void run_bench_mxfp8() {
    std::printf("\n=== MXFP8 (b8/g32) pure-GPU cold-DRAM benchmark (all 7 DeepSeek shapes) ===\n");
    struct ShapeSpec {
        const char* name;
        int k;
        int n;
        int ring;
    };
    const std::vector<ShapeSpec> shapes = {
        {"wq_a", 5120, 1280, 48},
        {"wq_b", 1280, 32768, 8},
        {"wkv", 5120, 512, 96},
        {"wo_b", 8192, 5120, 8},
        {"shared.w13", 5120, 2304, 28},
        {"shared.w2", 2304, 5120, 28},
        {"indexer.wq_b", 1280, 4096, 56},
    };
    for (const auto& s : shapes) {
        std::vector<array> ws, scs;
        ws.reserve(static_cast<size_t>(s.ring));
        scs.reserve(static_cast<size_t>(s.ring));
        for (int r = 0; r < s.ring; ++r) {
            auto raw = make_rand_bf16({s.n, s.k}, 8400u + static_cast<uint64_t>(s.n) * 13u + static_cast<uint64_t>(r));
            auto q = mx::quantize(raw, 32, 8, "mxfp8");
            auto w = mx::contiguous(q[0]);
            auto sc = mx::contiguous(q[1]);
            mx::eval(w, sc);
            ws.push_back(std::move(w));
            scs.push_back(std::move(sc));
        }
        const double gb = static_cast<double>(ws[0].nbytes() + scs[0].nbytes()) / 1e9;
        for (int width : {1, 2, 4, 5, 6}) {
            auto x = make_distinct_lanes_bf16(width, s.k, 8500u + static_cast<uint64_t>(width));
            mx::eval(x);
            const double us_ex = bench_gpu_us([&](int i) {
                const int idx = i % s.ring;
                return mx::squeeze(mx::quantized_matmul(
                    mx::expand_dims(x, 1), mx::expand_dims(ws[idx], 0), mx::expand_dims(scs[idx], 0),
                    std::nullopt, true, 32, 8, "mxfp8"), 1);
            }, s.ring, 1, 7);
            const double us_wi = bench_gpu_us([&](int i) {
                const int idx = i % s.ring;
                return mx::quantized_matmul(x, ws[idx], scs[idx], std::nullopt, true, 32, 8, "mxfp8");
            }, s.ring, 1, 7);
            const double us_r1 = bench_gpu_us([&](int i) {
                const int idx = i % s.ring;
                return vf::dsv41::mxfp8_gemv::launch(x, ws[idx], scs[idx], 1, 1);
            }, s.ring, 1, 7);
            const double us_r2 = bench_gpu_us([&](int i) {
                const int idx = i % s.ring;
                return vf::dsv41::mxfp8_gemv::launch(x, ws[idx], scs[idx], 1, 2);
            }, s.ring, 1, 7);
            const bool gated = vf::dsv41::mxfp8_gemv::shape_qualified(width, s.k, s.n);
            const double us_sel = gated ? bench_gpu_us([&](int i) {
                const int idx = i % s.ring;
                return *vf::dsv41::mxfp8_gemv::project(
                    x, ws[idx], scs[idx], vf::Quant{32, 8}, vf::QuantMode::mxfp8);
            }, s.ring, 1, 7) : us_ex;
            std::printf("%-12s (%4dx%5d, %4.1fMB) W=%d: ex=%5.1fus(%5.1f) wi=%5.1fus(%5.1f) | "
                        "r1=%5.1fus(%5.1f, %.2fx) r2=%5.1fus(%5.1f, %.2fx) | active=%s %5.1fus(%.2fx)\n",
                        s.name, s.k, s.n, gb * 1e3, width,
                        us_ex, gb / (us_ex * 1e-6),
                        us_wi, gb / (us_wi * 1e-6),
                        us_r1, gb / (us_r1 * 1e-6), us_ex / us_r1,
                        us_r2, gb / (us_r2 * 1e-6), us_ex / us_r2,
                        gated ? "mxfp8" : "stock", us_sel, us_ex / us_sel);
            std::fflush(stdout);
        }
        ws.clear();
        scs.clear();
        mx::clear_cache();
    }
}

// Diagnostic probe for DeepSeek-V4.1 routed MoE decode (384 experts, topk=6,
// K=5120, N=2304, affine 2-bit w1/w3 g64, affine 3-bit w2 g64).
void run_bench_moe() {
    std::printf("\n=== Routed MoE diagnostic probe (384 experts, topk=6, K=5120, N=2304, 2/3-bit g64) ===\n");
    constexpr int num_experts = 384;
    constexpr int topk = 6;
    constexpr int hidden = 5120;
    constexpr int inter = 2304;
    constexpr int group_size = 64;

    // Allocate packed weights directly to keep peak memory under 5 GB (no dense BF16 staging).
    const auto make_packed = [](const mx::Shape& shape, uint64_t seed) {
        auto key = mx::random::key(seed);
        return mx::contiguous(mx::random::randint(0, 1 << 30, shape, mx::uint32, key));
    };
    const auto make_sb = [](const mx::Shape& shape, uint64_t seed) {
        auto key = mx::random::key(seed);
        auto v = mx::random::normal(shape, mx::float32, 0.0f, 0.05f, key);
        return mx::contiguous(mx::astype(v, mx::bfloat16));
    };

    // 2-bit g64: 16 values per uint32 -> 5120 / 16 = 320 words, 5120 / 64 = 80 groups.
    auto w1_w = make_packed({num_experts, inter, hidden / 16}, 9201);
    auto w1_s = make_sb({num_experts, inter, hidden / group_size}, 9202);
    auto w1_b = make_sb({num_experts, inter, hidden / group_size}, 9203);
    auto w3_w = make_packed({num_experts, inter, hidden / 16}, 9204);
    auto w3_s = make_sb({num_experts, inter, hidden / group_size}, 9205);
    auto w3_b = make_sb({num_experts, inter, hidden / group_size}, 9206);
    // 3-bit g64: 32 values per 3 uint32 -> 2304 * 3 / 32 = 216 words, 2304 / 64 = 36 groups.
    auto w2_w = make_packed({num_experts, hidden, (inter * 3) / 32}, 9207);
    auto w2_s = make_sb({num_experts, hidden, inter / group_size}, 9208);
    auto w2_b = make_sb({num_experts, hidden, inter / group_size}, 9209);
    mx::eval(w1_w, w1_s, w1_b, w3_w, w3_s, w3_b, w2_w, w2_s, w2_b);

    const double w1_exp_mb = static_cast<double>(w1_w.nbytes() + w1_s.nbytes() + w1_b.nbytes()) /
                             (static_cast<double>(num_experts) * 1e6);
    const double w2_exp_mb = static_cast<double>(w2_w.nbytes() + w2_s.nbytes() + w2_b.nbytes()) /
                             (static_cast<double>(num_experts) * 1e6);
    std::printf("Per-expert bytes: w1=%.2f MB (2-bit g64), w3=%.2f MB (2-bit g64), w2=%.2f MB (3-bit g64), total=%.2f MB\n",
                w1_exp_mb, w1_exp_mb, w2_exp_mb, 2.0 * w1_exp_mb + w2_exp_mb);

    const auto make_indices = [&](int width, int target_unique, int step_seed) -> std::pair<array, int> {
        std::vector<uint32_t> host(static_cast<size_t>(width) * topk);
        std::set<uint32_t> uniq;
        for (int l = 0; l < width; ++l) {
            std::set<uint32_t> row_seen;
            for (int t = 0; t < topk; ++t) {
                uint32_t id = 0;
                if (target_unique <= 0) {
                    // Uniform across all 384 experts.
                    uint32_t h = static_cast<uint32_t>((step_seed * 131 + l * 37 + t * 17) * 2654435761u);
                    id = h % static_cast<uint32_t>(num_experts);
                } else {
                    // Draw from a rotating window of `target_unique` experts to measure coalescing ceiling.
                    const uint32_t base = static_cast<uint32_t>((step_seed * 29) % num_experts);
                    const uint32_t span = static_cast<uint32_t>(std::max(topk, target_unique));
                    id = (base + static_cast<uint32_t>((l * (span - topk) / std::max(1, width - 1) + t) % span)) %
                         static_cast<uint32_t>(num_experts);
                }
                while (!row_seen.insert(id).second) {
                    id = (id + 1u) % static_cast<uint32_t>(num_experts);
                }
                host[static_cast<size_t>(l) * topk + static_cast<size_t>(t)] = id;
                uniq.insert(id);
            }
        }
        return {array(host.data(), {width, topk}, mx::uint32), static_cast<int>(uniq.size())};
    };

    const auto swiglu_clamped = [](const array& g_in, const array& u_in, float limit) {
        auto g = mx::astype(g_in, mx::float32);
        auto u = mx::astype(u_in, mx::float32);
        auto gc = mx::minimum(g, array(limit));
        auto uc = mx::clip(u, array(-limit), array(limit));
        return mx::multiply(mx::multiply(gc, mx::sigmoid(gc)), uc);
    };

    // Measure W=1 and W=4 full breakdown across cycling expert sets (cold DRAM per step).
    for (int width : {1, 4}) {
        auto x = make_distinct_lanes_bf16(width, hidden, 9300u + static_cast<uint64_t>(width));
        auto x_exp = mx::expand_dims(mx::expand_dims(x, 1), 2);
        auto route_w = mx::full({width, topk}, 1.0f / static_cast<float>(topk), mx::float32);
        mx::eval(x, route_w);

        constexpr int steps = 12;
        std::vector<array> idx_ring;
        std::vector<array> sorted_idx_ring;
        std::vector<array> sorted_w_ring;
        std::vector<array> g_ring;
        std::vector<array> u_ring;
        std::vector<array> wact_ring;
        std::vector<array> down_ring;
        int uniq_sum = 0;
        for (int s = 0; s < steps; ++s) {
            auto [idx, uniq] = make_indices(width, 0, s + 1);
            uniq_sum += uniq;
            auto ord = mx::argsort(idx, -1);
            auto sidx = mx::take_along_axis(idx, ord, -1);
            auto sw = mx::take_along_axis(route_w, ord, -1);
            auto g = mx::gather_qmm(x_exp, w1_w, w1_s, w1_b, std::nullopt, sidx, true, group_size, 2);
            auto u = mx::gather_qmm(x_exp, w3_w, w3_s, w3_b, std::nullopt, sidx, true, group_size, 2);
            auto act = swiglu_clamped(g, u, 10.0f);
            auto wact = mx::astype(mx::multiply(act, mx::expand_dims(mx::expand_dims(sw, -1), -1)), mx::bfloat16);
            auto down = mx::squeeze(mx::gather_qmm(wact, w2_w, w2_s, w2_b, std::nullopt, sidx, true, group_size, 3), 2);
            mx::eval(idx, sidx, sw, g, u, wact, down);
            idx_ring.push_back(std::move(idx));
            sorted_idx_ring.push_back(std::move(sidx));
            sorted_w_ring.push_back(std::move(sw));
            g_ring.push_back(std::move(g));
            u_ring.push_back(std::move(u));
            wact_ring.push_back(std::move(wact));
            down_ring.push_back(std::move(down));
        }
        const double avg_uniq = static_cast<double>(uniq_sum) / static_cast<double>(steps);

        const double us_sort = bench_gpu_us([&](int i) {
            const int s = i % steps;
            auto ord = mx::argsort(idx_ring[s], -1);
            auto sidx = mx::take_along_axis(idx_ring[s], ord, -1);
            auto sw = mx::take_along_axis(route_w, ord, -1);
            return mx::add(mx::astype(sidx, mx::float32), sw);
        }, steps, 2, 7);

        const double us_w1 = bench_gpu_us([&](int i) {
            const int s = i % steps;
            return mx::gather_qmm(x_exp, w1_w, w1_s, w1_b, std::nullopt, sorted_idx_ring[s], true, group_size, 2);
        }, steps, 2, 7);

        const double us_w3 = bench_gpu_us([&](int i) {
            const int s = i % steps;
            return mx::gather_qmm(x_exp, w3_w, w3_s, w3_b, std::nullopt, sorted_idx_ring[s], true, group_size, 2);
        }, steps, 2, 7);

        const double us_act = bench_gpu_us([&](int i) {
            const int s = i % steps;
            auto act = swiglu_clamped(g_ring[s], u_ring[s], 10.0f);
            return mx::astype(mx::multiply(act, mx::expand_dims(mx::expand_dims(sorted_w_ring[s], -1), -1)),
                              mx::bfloat16);
        }, steps, 2, 7);

        const double us_w2 = bench_gpu_us([&](int i) {
            const int s = i % steps;
            return mx::squeeze(mx::gather_qmm(wact_ring[s], w2_w, w2_s, w2_b, std::nullopt,
                                              sorted_idx_ring[s], true, group_size, 3), 2);
        }, steps, 2, 7);

        const double us_reduce = bench_gpu_us([&](int i) {
            const int s = i % steps;
            return mx::astype(mx::sum(mx::astype(down_ring[s], mx::float32), 1), mx::bfloat16);
        }, steps, 2, 7);

        const double us_full = bench_gpu_us([&](int i) {
            const int s = i % steps;
            auto ord = mx::argsort(idx_ring[s], -1);
            auto sidx = mx::take_along_axis(idx_ring[s], ord, -1);
            auto sw = mx::take_along_axis(route_w, ord, -1);
            auto g = mx::gather_qmm(x_exp, w1_w, w1_s, w1_b, std::nullopt, sidx, true, group_size, 2);
            auto u = mx::gather_qmm(x_exp, w3_w, w3_s, w3_b, std::nullopt, sidx, true, group_size, 2);
            auto act = swiglu_clamped(g, u, 10.0f);
            auto wact = mx::astype(mx::multiply(act, mx::expand_dims(mx::expand_dims(sw, -1), -1)), mx::bfloat16);
            auto down = mx::squeeze(mx::gather_qmm(wact, w2_w, w2_s, w2_b, std::nullopt, sidx, true, group_size, 3), 2);
            return mx::astype(mx::sum(mx::astype(down, mx::float32), 1), mx::bfloat16);
        }, steps, 2, 7);

        const double uniq_mb = avg_uniq * (2.0 * w1_exp_mb + w2_exp_mb);
        const double total_mb = static_cast<double>(width * topk) * (2.0 * w1_exp_mb + w2_exp_mb);
        std::printf("W=%d (avg_unique=%.1f/%d, unique_bytes=%.1f MB, logical_bytes=%.1f MB):\n",
                    width, avg_uniq, width * topk, uniq_mb, total_mb);
        std::printf("  sort=%5.1f us | w1=%6.1f us (%.1f GB/s) | w3=%6.1f us (%.1f GB/s) | "
                    "swiglu+rw+cast=%5.1f us | w2=%6.1f us (%.1f GB/s) | reduce=%5.1f us\n",
                    us_sort,
                    us_w1, (avg_uniq * w1_exp_mb * 1e-3) / (us_w1 * 1e-6),
                    us_w3, (avg_uniq * w1_exp_mb * 1e-3) / (us_w3 * 1e-6),
                    us_act,
                    us_w2, (avg_uniq * w2_exp_mb * 1e-3) / (us_w2 * 1e-6),
                    us_reduce);
        std::printf("  full_layer=%6.1f us (40L=%.2f ms, eff_bw=%.1f GB/s on unique bytes)\n",
                    us_full, us_full * 40.0 / 1000.0, (uniq_mb * 1e-3) / (us_full * 1e-6));
        std::fflush(stdout);
    }

    // W=4 sweep across controlled unique expert union sizes U in {6, 12, 18, 24}.
    std::printf("W=4 unique-expert union sweep (U=6..24 out of 24 slots):\n");
    {
        auto x = make_distinct_lanes_bf16(4, hidden, 9400);
        auto x_exp = mx::expand_dims(mx::expand_dims(x, 1), 2);
        auto act_in = mx::reshape(make_distinct_lanes_bf16(4 * topk, inter, 9410), {4, topk, 1, inter});
        mx::eval(x, act_in);
        for (int target_u : {6, 12, 18, 24}) {
            constexpr int steps = 10;
            std::vector<array> sidx_ring;
            int actual_u = 0;
            for (int s = 0; s < steps; ++s) {
                auto [idx, uniq] = make_indices(4, target_u, s + 1);
                actual_u = uniq;
                auto sidx = mx::take_along_axis(idx, mx::argsort(idx, -1), -1);
                mx::eval(sidx);
                sidx_ring.push_back(std::move(sidx));
            }
            const double us_w1 = bench_gpu_us([&](int i) {
                return mx::gather_qmm(x_exp, w1_w, w1_s, w1_b, std::nullopt, sidx_ring[i % steps], true, group_size, 2);
            }, steps, 2, 7);
            const double us_w2 = bench_gpu_us([&](int i) {
                return mx::gather_qmm(act_in, w2_w, w2_s, w2_b, std::nullopt,
                                      sidx_ring[i % steps], true, group_size, 3);
            }, steps, 2, 7);
            const double uniq_w1_gb = static_cast<double>(actual_u) * w1_exp_mb * 1e-3;
            const double uniq_w2_gb = static_cast<double>(actual_u) * w2_exp_mb * 1e-3;
            std::printf("  U=%2d/24: w1=%6.1f us (%.1f GB/s uniq) | w2=%6.1f us (%.1f GB/s uniq)\n",
                        actual_u, us_w1, uniq_w1_gb / (us_w1 * 1e-6), us_w2, uniq_w2_gb / (us_w2 * 1e-6));
            std::fflush(stdout);
        }
    }
    mx::clear_cache();
}

void run_bench_w16() {
    std::printf("\n=== Cold-DRAM M=6,8,12,16 benchmark (before fallback vs after shared-weight kernel) ===\n");
    // 1. WOA8 grouped 8 x [1024, 4096] (34.6 MB packed+scales per layer, ring=12 -> 415 MB cold DRAM)
    {
        constexpr int g = 8;
        constexpr int n = 1024;
        constexpr int k = 4096;
        constexpr int ring = 12;
        std::vector<array> ws, scs;
        ws.reserve(ring);
        scs.reserve(ring);
        for (int r = 0; r < ring; ++r) {
            auto raw = make_rand_bf16({g * n, k}, 99000u + static_cast<uint64_t>(r));
            auto q = mx::quantize(raw, 32, 8, "mxfp8");
            auto w = mx::contiguous(q[0]);
            auto sc = mx::contiguous(q[1]);
            mx::eval(w, sc);
            ws.push_back(std::move(w));
            scs.push_back(std::move(sc));
        }
        const double gb = static_cast<double>(ws[0].nbytes() + scs[0].nbytes()) / 1e9;
        for (int m : {6, 8, 12, 16}) {
            auto x = mx::reshape(make_distinct_lanes_bf16(m, g * k, 99100u + static_cast<uint64_t>(m)),
                                 {m, g, k});
            mx::eval(x);
            const double us_gemv = bench_gpu_us([&](int i) {
                const int idx = i % ring;
                return *vf::dsv41::bf16_gemv::project_grouped_woa8_wgn(x, ws[idx], scs[idx]);
            }, ring, 1, 7);
            if (m <= 6) {
                std::printf("woa8   [M=%2d, 8x4096->1024, %5.1fMB]: current=%7.1f us (%5.1f us/row, %5.1f GB/s)\n",
                            m, gb * 1e3, us_gemv, us_gemv / m, gb / (us_gemv * 1e-6));
            } else {
                const double us_tier3 = bench_gpu_us([&](int i) {
                    const int idx = i % ring;
                    auto w_bf16 = mx::dequantize(ws[idx], scs[idx], std::nullopt, 32, 8, "mxfp8",
                                                 std::nullopt, mx::bfloat16);
                    auto woa = mx::reshape(w_bf16, {g, n, k});
                    auto woa_t = mx::transpose(woa, {0, 2, 1});
                    auto o_g = mx::transpose(x, {1, 0, 2});
                    auto o_proj = mx::squeeze(mx::matmul(mx::expand_dims(o_g, 2), mx::expand_dims(woa_t, 1)), 2);
                    return mx::reshape(mx::transpose(o_proj, {1, 0, 2}), {m, g * n});
                }, ring, 1, 7);
                std::printf("woa8   [M=%2d, 8x4096->1024, %5.1fMB]: before=%7.1f us (%5.1f us/row) | "
                            "after=%7.1f us (%5.1f us/row, %5.1f GB/s) | speedup=%.2fx\n",
                            m, gb * 1e3,
                            us_tier3, us_tier3 / m,
                            us_gemv, us_gemv / m, gb / (us_gemv * 1e-6),
                            us_tier3 / us_gemv);
            }
            std::fflush(stdout);
        }
        ws.clear();
        scs.clear();
        mx::clear_cache();
    }
    // 2. MXFP8 key DeepSeek-V4.1 projections
    {
        struct ShapeSpec { const char* name; int k; int n; int ring; };
        const std::vector<ShapeSpec> shapes = {
            {"wq_a", 5120, 1280, 48},
            {"wq_b", 1280, 32768, 8},
            {"wo_b", 8192, 5120, 8},
            {"shared.w13", 5120, 2304, 28},
        };
        for (const auto& s : shapes) {
            std::vector<array> ws, scs;
            ws.reserve(static_cast<size_t>(s.ring));
            scs.reserve(static_cast<size_t>(s.ring));
            for (int r = 0; r < s.ring; ++r) {
                auto raw = make_rand_bf16({s.n, s.k}, 99200u + static_cast<uint64_t>(s.n) * 7u + static_cast<uint64_t>(r));
                auto q = mx::quantize(raw, 32, 8, "mxfp8");
                auto w = mx::contiguous(q[0]);
                auto sc = mx::contiguous(q[1]);
                mx::eval(w, sc);
                ws.push_back(std::move(w));
                scs.push_back(std::move(sc));
            }
            const double gb = static_cast<double>(ws[0].nbytes() + scs[0].nbytes()) / 1e9;
            for (int m : {6, 8, 12, 16}) {
                auto x = make_distinct_lanes_bf16(m, s.k, 99300u + static_cast<uint64_t>(m));
                mx::eval(x);
                const double us_ours = bench_gpu_us([&](int i) {
                    const int idx = i % s.ring;
                    return *vf::dsv41::mxfp8_gemv::project(x, ws[idx], scs[idx], vf::Quant{32, 8}, vf::QuantMode::mxfp8);
                }, s.ring, 1, 7);
                if (m <= 6) {
                    std::printf("mxfp8  %-10s [M=%2d, %4dx%5d, %4.1fMB]: current=%7.1f us (%5.1f us/row, %5.1f GB/s)\n",
                                s.name, m, s.k, s.n, gb * 1e3, us_ours, us_ours / m, gb / (us_ours * 1e-6));
                } else {
                    const double us_ex = bench_gpu_us([&](int i) {
                        const int idx = i % s.ring;
                        return mx::squeeze(mx::quantized_matmul(
                            mx::expand_dims(x, 1), mx::expand_dims(ws[idx], 0), mx::expand_dims(scs[idx], 0),
                            std::nullopt, true, 32, 8, "mxfp8"), 1);
                    }, s.ring, 1, 7);
                    std::printf("mxfp8  %-10s [M=%2d, %4dx%5d, %4.1fMB]: before=%7.1f us (%5.1f us/row) | "
                                "after=%7.1f us (%5.1f us/row, %5.1f GB/s) | speedup=%.2fx\n",
                                s.name, m, s.k, s.n, gb * 1e3,
                                us_ex, us_ex / m,
                                us_ours, us_ours / m, gb / (us_ours * 1e-6),
                                us_ex / us_ours);
                }
                std::fflush(stdout);
            }
            ws.clear();
            scs.clear();
            mx::clear_cache();
        }
    }
    // 3. BF16 head (5120 -> 129280, 1324 MB cold DRAM)
    {
        constexpr int k = 5120;
        constexpr int n = 129280;
        auto w = make_rand_bf16({n, k}, 99401);
        auto wt = mx::transpose(w);
        auto wt_exp = mx::expand_dims(wt, 0);
        mx::eval(w);
        const double gb = static_cast<double>(n) * k * 2.0 / 1e9;
        for (int m : {6, 8, 12, 16}) {
            auto x = make_distinct_lanes_bf16(m, k, 99500u + static_cast<uint64_t>(m));
            mx::eval(x);
            const double us_ours = bench_gpu_us([&](int) {
                return *vf::dsv41::bf16_gemv::project(x, w);
            }, 1, 1, 7);
            if (m <= 6) {
                std::printf("bf16   head       [M=%2d, 5120->129280, %6.1fMB]: current=%7.1f us (%5.1f us/row, %5.1f GB/s)\n",
                            m, gb * 1e3, us_ours, us_ours / m, gb / (us_ours * 1e-6));
            } else {
                const double us_ex = bench_gpu_us([&](int) {
                    return mx::squeeze(mx::matmul(mx::expand_dims(x, 1), wt_exp), 1);
                }, 1, 1, 7);
                std::printf("bf16   head       [M=%2d, 5120->129280, %6.1fMB]: before=%7.1f us (%5.1f us/row) | "
                            "after=%7.1f us (%5.1f us/row, %5.1f GB/s) | speedup=%.2fx\n",
                            m, gb * 1e3,
                            us_ex, us_ex / m,
                            us_ours, us_ours / m, gb / (us_ours * 1e-6),
                            us_ex / us_ours);
            }
            std::fflush(stdout);
        }
        mx::clear_cache();
    }
}

void run_bench_w128() {
    std::printf("\n=== Cold-DRAM M=4,16,32,64,128 benchmark (old fallback vs tiled shared-weight kernel) ===\n");
    // 1. WOA8 grouped 8 x [1024, 4096] (34.6 MB packed+scales per layer, ring=12 -> 415 MB cold DRAM)
    {
        constexpr int g = 8;
        constexpr int n = 1024;
        constexpr int k = 4096;
        constexpr int ring = 12;
        std::vector<array> ws, scs;
        ws.reserve(ring);
        scs.reserve(ring);
        for (int r = 0; r < ring; ++r) {
            auto raw = make_rand_bf16({g * n, k}, 99600u + static_cast<uint64_t>(r));
            auto q = mx::quantize(raw, 32, 8, "mxfp8");
            auto w = mx::contiguous(q[0]);
            auto sc = mx::contiguous(q[1]);
            mx::eval(w, sc);
            ws.push_back(std::move(w));
            scs.push_back(std::move(sc));
        }
        const double gb = static_cast<double>(ws[0].nbytes() + scs[0].nbytes()) / 1e9;
        for (int m : {4, 16, 32, 64, 128}) {
            auto x = mx::reshape(make_distinct_lanes_bf16(m, g * k, 99650u + static_cast<uint64_t>(m)),
                                 {m, g, k});
            mx::eval(x);
            const double us_gemv = bench_gpu_us([&](int i) {
                const int idx = i % ring;
                return *vf::dsv41::bf16_gemv::project_grouped_woa8_wgn(x, ws[idx], scs[idx]);
            }, ring, 1, 7);
            if (m <= 16) {
                std::printf("woa8   [M=%3d, 8x4096->1024, %5.1fMB]: current=%8.1f us (%5.1f us/row, %5.1f GB/s)\n",
                            m, gb * 1e3, us_gemv, us_gemv / m, gb / (us_gemv * 1e-6));
            } else {
                const double us_tier3 = bench_gpu_us([&](int i) {
                    const int idx = i % ring;
                    auto w_bf16 = mx::dequantize(ws[idx], scs[idx], std::nullopt, 32, 8, "mxfp8",
                                                 std::nullopt, mx::bfloat16);
                    auto woa = mx::reshape(w_bf16, {g, n, k});
                    auto woa_t = mx::transpose(woa, {0, 2, 1});
                    auto o_g = mx::transpose(x, {1, 0, 2});
                    auto o_proj = mx::squeeze(mx::matmul(mx::expand_dims(o_g, 2), mx::expand_dims(woa_t, 1)), 2);
                    return mx::reshape(mx::transpose(o_proj, {1, 0, 2}), {m, g * n});
                }, ring, 1, 5);
                std::printf("woa8   [M=%3d, 8x4096->1024, %5.1fMB]: before=%8.1f us (%5.1f us/row) | "
                            "after=%8.1f us (%5.1f us/row, %5.1f GB/s) | speedup=%.2fx\n",
                            m, gb * 1e3,
                            us_tier3, us_tier3 / m,
                            us_gemv, us_gemv / m, gb / (us_gemv * 1e-6),
                            us_tier3 / us_gemv);
            }
            std::fflush(stdout);
        }
        ws.clear();
        scs.clear();
        mx::clear_cache();
    }
    // 2. MXFP8 wo_b and wq_b
    {
        struct ShapeSpec { const char* name; int k; int n; int ring; };
        const std::vector<ShapeSpec> shapes = {
            {"wo_b", 8192, 5120, 8},
            {"wq_b", 1280, 32768, 8},
        };
        for (const auto& s : shapes) {
            std::vector<array> ws, scs;
            ws.reserve(static_cast<size_t>(s.ring));
            scs.reserve(static_cast<size_t>(s.ring));
            for (int r = 0; r < s.ring; ++r) {
                auto raw = make_rand_bf16({s.n, s.k}, 99700u + static_cast<uint64_t>(s.n) * 7u + static_cast<uint64_t>(r));
                auto q = mx::quantize(raw, 32, 8, "mxfp8");
                auto w = mx::contiguous(q[0]);
                auto sc = mx::contiguous(q[1]);
                mx::eval(w, sc);
                ws.push_back(std::move(w));
                scs.push_back(std::move(sc));
            }
            const double gb = static_cast<double>(ws[0].nbytes() + scs[0].nbytes()) / 1e9;
            for (int m : {4, 16, 32, 64, 128}) {
                auto x = make_distinct_lanes_bf16(m, s.k, 99750u + static_cast<uint64_t>(m));
                mx::eval(x);
                const double us_ours = bench_gpu_us([&](int i) {
                    const int idx = i % s.ring;
                    return *vf::dsv41::mxfp8_gemv::project(x, ws[idx], scs[idx], vf::Quant{32, 8}, vf::QuantMode::mxfp8);
                }, s.ring, 1, 7);
                if (m <= 16) {
                    std::printf("mxfp8  %-10s [M=%3d, %4dx%5d, %4.1fMB]: current=%8.1f us (%5.1f us/row, %5.1f GB/s)\n",
                                s.name, m, s.k, s.n, gb * 1e3, us_ours, us_ours / m, gb / (us_ours * 1e-6));
                } else {
                    const double us_ex = bench_gpu_us([&](int i) {
                        const int idx = i % s.ring;
                        return mx::squeeze(mx::quantized_matmul(
                            mx::expand_dims(x, 1), mx::expand_dims(ws[idx], 0), mx::expand_dims(scs[idx], 0),
                            std::nullopt, true, 32, 8, "mxfp8"), 1);
                    }, s.ring, 1, 5);
                    std::printf("mxfp8  %-10s [M=%3d, %4dx%5d, %4.1fMB]: before=%8.1f us (%5.1f us/row) | "
                                "after=%8.1f us (%5.1f us/row, %5.1f GB/s) | speedup=%.2fx\n",
                                s.name, m, s.k, s.n, gb * 1e3,
                                us_ex, us_ex / m,
                                us_ours, us_ours / m, gb / (us_ours * 1e-6),
                                us_ex / us_ours);
                }
                std::fflush(stdout);
            }
            ws.clear();
            scs.clear();
            mx::clear_cache();
        }
    }
    // 3. BF16 head (5120 -> 129280, 1324 MB cold DRAM)
    {
        constexpr int k = 5120;
        constexpr int n = 129280;
        auto w = make_rand_bf16({n, k}, 99801);
        auto wt = mx::transpose(w);
        auto wt_exp = mx::expand_dims(wt, 0);
        mx::eval(w);
        const double gb = static_cast<double>(n) * k * 2.0 / 1e9;
        for (int m : {4, 16, 32, 64, 128}) {
            auto x = make_distinct_lanes_bf16(m, k, 99850u + static_cast<uint64_t>(m));
            mx::eval(x);
            const double us_ours = bench_gpu_us([&](int) {
                return *vf::dsv41::bf16_gemv::project(x, w);
            }, 1, 1, 7);
            if (m <= 16) {
                std::printf("bf16   head       [M=%3d, 5120->129280, %6.1fMB]: current=%8.1f us (%5.1f us/row, %5.1f GB/s)\n",
                            m, gb * 1e3, us_ours, us_ours / m, gb / (us_ours * 1e-6));
            } else {
                const double us_ex = bench_gpu_us([&](int) {
                    return mx::squeeze(mx::matmul(mx::expand_dims(x, 1), wt_exp), 1);
                }, 1, 1, 3);
                std::printf("bf16   head       [M=%3d, 5120->129280, %6.1fMB]: before=%8.1f us (%5.1f us/row) | "
                            "after=%8.1f us (%5.1f us/row, %5.1f GB/s) | speedup=%.2fx\n",
                            m, gb * 1e3,
                            us_ex, us_ex / m,
                            us_ours, us_ours / m, gb / (us_ours * 1e-6),
                            us_ex / us_ours);
            }
            std::fflush(stdout);
        }
        mx::clear_cache();
    }
}

array act_quant_bf16_serial_ref(const array& x, int gs = 32) {
    auto cont = mx::contiguous(x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16));
    const int dim = cont.shape(-1);
    const int rows = dim > 0 ? static_cast<int>(cont.size() / static_cast<size_t>(dim)) : 0;
    if (rows == 0 || dim == 0) return cont;
    const int groups = (dim + gs - 1) / gs;
    const int total_g = rows * groups;
    const bool aligned = (dim % gs) == 0;
    auto flat = mx::reshape(cont, {rows, dim});

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_act_quant_bf16_serial_ref",
        {"x", "total_g"},
        {"out"},
        R"metal(
        const uint gid = thread_position_in_grid.x;
        if (gid >= uint(total_g)) return;
        if (ALIGNED != 0) {
            const uint base = gid * GS;
            float amax = 1e-4f;
            for (uint j = 0; j < GS; ++j) {
                amax = max(amax, fabs(float(x[base + j])));
            }
            const uchar sc_u8 = dsv41_f32_ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
            const float sc = dsv41_ue8m0_to_f32(sc_u8);
            for (uint j = 0; j < GS; ++j) {
                const uchar q = dsv41_f32_to_e4m3fn(clamp(float(x[base + j]) / sc, -448.0f, 448.0f));
                out[base + j] = bfloat(dsv41_e4m3fn_to_f32(q) * sc);
            }
        } else {
            const uint row = gid / GROUPS;
            const uint g = gid % GROUPS;
            const uint col_base = g * GS;
            const uint group_len = min(uint(GS), uint(DIM) - col_base);
            const uint base = row * DIM + col_base;
            float amax = 1e-4f;
            for (uint j = 0; j < group_len; ++j) {
                amax = max(amax, fabs(float(x[base + j])));
            }
            const uchar sc_u8 = dsv41_f32_ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
            const float sc = dsv41_ue8m0_to_f32(sc_u8);
            for (uint j = 0; j < group_len; ++j) {
                const uchar q = dsv41_f32_to_e4m3fn(clamp(float(x[base + j]) / sc, -448.0f, 448.0f));
                out[base + j] = bfloat(dsv41_e4m3fn_to_f32(q) * sc);
            }
        }
        )metal",
        vf::dsv41::quant::kQuantMetalHeader);

    auto y = kernel({flat, array(total_g, mx::int32)},
                    {{rows, dim}}, {mx::bfloat16},
                    {((total_g + 127) / 128) * 128, 1, 1}, {128, 1, 1},
                    {{"GS", gs},
                     {"ALIGNED", aligned ? 1 : 0},
                     {"DIM", aligned ? 1 : dim},
                     {"GROUPS", aligned ? 1 : groups}},
                    std::nullopt, false, {})[0];
    return mx::reshape(std::move(y), cont.shape());
}

void test_act_quant_simd_parity() {
    std::printf("[act_quant_simd] Testing 32-lane SIMD amax 0-ULP parity on all boundary cases...\n");
    const auto check_exact = [](const std::string& label, const array& x, int gs) {
        auto ref = act_quant_bf16_serial_ref(x, gs);
        auto got = vf::dsv41::quant::act_quant_bf16_gpu(x, gs);
        const auto diff = compare_bf16(ref, got);
        if (diff.count != 0) {
            char hex_buf[64];
            std::snprintf(hex_buf, sizeof(hex_buf), " ref=0x%04x got=0x%04x",
                          diff.first_a, diff.first_b);
            throw std::runtime_error(label + ": mismatch count=" + std::to_string(diff.count) +
                                     " first_idx=" + std::to_string(diff.first_idx) + hex_buf);
        }
    };

    // 1. Edge raw BF16 bit patterns: +-0.0, subnormals, <1e-4f, max finite, NaN, +-Inf, mixed groups.
    {
        constexpr int rows = 12;
        constexpr int dim = 32;
        std::vector<uint16_t> bits(static_cast<size_t>(rows * dim), 0x0000u);
        auto row_ptr = [&](int r) { return bits.data() + static_cast<size_t>(r * dim); };
        // Row 0: all +0.0f
        std::fill_n(row_ptr(0), dim, uint16_t{0x0000u});
        // Row 1: all -0.0f
        std::fill_n(row_ptr(1), dim, uint16_t{0x8000u});
        // Row 2: alternating +0.0f / -0.0f
        for (int j = 0; j < dim; ++j) row_ptr(2)[j] = (j & 1) ? 0x8000u : 0x0000u;
        // Row 3: BF16 subnormals (+ and -)
        for (int j = 0; j < dim; ++j) row_ptr(3)[j] = static_cast<uint16_t>((j & 1 ? 0x8000u : 0x0000u) | (1u + (j % 127)));
        // Row 4: subnormals + tiny normals below 1e-4f floor
        for (int j = 0; j < dim; ++j) row_ptr(4)[j] = static_cast<uint16_t>(0x3800u + j);
        // Row 5: BF16 max finite (+ and -) mixed with tiny values
        for (int j = 0; j < dim; ++j) row_ptr(5)[j] = (j == 17) ? 0x7F7Fu : (j == 29 ? 0xFF7Fu : uint16_t{0x0001u});
        // Row 6: single qNaN mixed with normal values
        for (int j = 0; j < dim; ++j) row_ptr(6)[j] = (j == 13) ? 0x7FC0u : uint16_t{0x4120u};
        // Row 7: all qNaN and negative qNaN
        for (int j = 0; j < dim; ++j) row_ptr(7)[j] = (j & 1) ? 0xFFC0u : 0x7FC0u;
        // Row 8: +Inf mixed with normal values
        for (int j = 0; j < dim; ++j) row_ptr(8)[j] = (j == 7) ? 0x7F80u : uint16_t{0x3F80u};
        // Row 9: -Inf mixed with normal values
        for (int j = 0; j < dim; ++j) row_ptr(9)[j] = (j == 23) ? 0xFF80u : uint16_t{0xBF80u};
        // Row 10: NaN + +Inf + -Inf + max finite + +-0.0f
        row_ptr(10)[0] = 0x7FC0u;
        row_ptr(10)[1] = 0xFFC1u;
        row_ptr(10)[2] = 0x7F80u;
        row_ptr(10)[3] = 0xFF80u;
        row_ptr(10)[4] = 0x7F7Fu;
        row_ptr(10)[5] = 0xFF7Fu;
        row_ptr(10)[6] = 0x0000u;
        row_ptr(10)[7] = 0x8000u;
        for (int j = 8; j < dim; ++j) row_ptr(10)[j] = static_cast<uint16_t>(0x3F80u + j * 13);
        // Row 11: single peak at lane 31 with all other lanes -0.0f
        std::fill_n(row_ptr(11), dim, uint16_t{0x8000u});
        row_ptr(11)[31] = 0x4480u;  // 1024.0f

        auto buf = mx::allocator::malloc(bits.size() * sizeof(uint16_t));
        std::memcpy(buf.buffer().raw_ptr(), bits.data(), bits.size() * sizeof(uint16_t));
        array edge(std::move(buf), {rows, dim}, mx::bfloat16);
        check_exact("act_quant_simd edge patterns gs=32", edge, 32);
        check_exact("act_quant_simd edge patterns gs=16", edge, 16);
    }

    // 2. Odd and 4-byte offset contiguous BF16 slices (2/4/6-byte buffer offset, aligned gs=32 path).
    {
        auto buf36 = mx::reshape(make_distinct_lanes_bf16(1, 36, 77051u), {36});
        mx::eval(buf36);
        for (int off : {1, 2, 3}) {
            auto sliced = mx::reshape(mx::slice(buf36, {off}, {off + 32}), {1, 32});
            check_exact("act_quant_simd offset slice [" + std::to_string(off) + ":" +
                            std::to_string(off + 32) + "] gs=32",
                        sliced, 32);
        }
    }

    // 3. Non-32-aligned tail columns and non-multiple-of-4/128 group counts.
    for (const auto& [rows, dim, gs] : std::vector<std::tuple<int, int, int>>{
             {1, 32, 32}, {3, 96, 32}, {5, 160, 32}, {7, 1, 32}, {7, 17, 32},
             {7, 31, 32}, {7, 33, 32}, {7, 50, 32}, {7, 95, 32},
             {4, 128, 64}, {5, 70, 64}, {5, 25, 16}}) {
        auto x = make_distinct_lanes_bf16(rows, dim, 77100u + static_cast<uint64_t>(rows * 97 + dim * 13 + gs));
        check_exact("act_quant_simd shape(" + std::to_string(rows) + "," + std::to_string(dim) +
                        ") gs=" + std::to_string(gs),
                    x, gs);
    }

    // 3. Full DeepSeek-V4.1 WOA8 activation shape: R=32 x 8 x 4096 (32,768 groups).
    {
        auto x = mx::reshape(make_distinct_lanes_bf16(32, 8 * 4096, 77901u), {32, 8, 4096});
        check_exact("act_quant_simd WOA8 R=32 [32,8,4096]", x, 32);
    }
    std::printf("  [act_quant_simd] PASSED (0-ULP bit-exact across all boundary and shape tests)\n");
}

void run_bench_act_quant() {
    std::printf("\n=== WOA8 act_quant_bf16_gpu microbenchmark (serial vs vectorized SIMD amax) ===\n");
    constexpr int o_groups = 8;
    constexpr int group_dim = 4096;
    // Pre-warm GPU clocks before timing.
    {
        auto warm = mx::reshape(make_distinct_lanes_bf16(64, o_groups * group_dim, 88099u),
                                {64, o_groups, group_dim});
        mx::eval(warm);
        (void)bench_gpu_us([&](int) { return vf::dsv41::quant::act_quant_bf16_gpu(warm, 32); }, 16, 4, 8);
    }
    for (int r : {32, 64, 128}) {
        auto x = mx::reshape(make_distinct_lanes_bf16(r, o_groups * group_dim, 88100u + static_cast<uint64_t>(r)),
                             {r, o_groups, group_dim});
        mx::eval(x);
        const double bytes = static_cast<double>(x.nbytes()) * 2.0;  // read BF16 + write BF16
        const double gb = bytes / 1e9;
        const double us_serial = bench_gpu_us([&](int) {
            return act_quant_bf16_serial_ref(x, 32);
        }, 16, 4, 21);
        const double us_simd = bench_gpu_us([&](int) {
            return vf::dsv41::quant::act_quant_bf16_gpu(x, 32);
        }, 16, 4, 21);
        const int groups = r * o_groups * (group_dim / 32);
        std::printf("act_quant [R=%3d, %6d groups, %5.1fMB R+W]: serial=%7.1f us (%5.1f GB/s) | "
                    "simd=%7.1f us (%5.1f GB/s) | speedup=%.2fx | 40L_delta=%+.2f ms\n",
                    r, groups, gb * 1e3,
                    us_serial, gb / (us_serial * 1e-6),
                    us_simd, gb / (us_simd * 1e-6),
                    us_serial / us_simd,
                    (us_simd - us_serial) * 40.0 / 1000.0);
        std::fflush(stdout);
    }
}

array offset_bf16(const array& x) {
    auto padded = mx::concatenate({mx::zeros({1}, mx::bfloat16), mx::flatten(x)}, 0);
    auto offset = mx::reshape(mx::slice(padded, {1}, {static_cast<int>(x.size()) + 1}), x.shape());
    mx::eval(offset);
    if (reinterpret_cast<uintptr_t>(offset.data<mx::bfloat16_t>()) % 8 != 2) {
        throw std::runtime_error("expected a contiguous BF16 input at a two-byte offset");
    }
    return offset;
}

array stock_mxfp8_rows(const array& x, const array& w, const array& sc) {
    return mx::squeeze(mx::quantized_matmul(mx::expand_dims(x, 1), mx::expand_dims(w, 0),
                                           mx::expand_dims(sc, 0), std::nullopt, true, 32, 8, "mxfp8"), 1);
}

void test_mxfp8_indexer_parity() {
    using namespace vf::dsv41;
    for (const auto& [n, k] : {std::pair{32, 5120}, std::pair{128, 512}, std::pair{512, 1024}}) {
        auto q = mx::quantize(make_rand_bf16({n, k}, 90211 + n), 32, 8, "mxfp8");
        mx::eval(q);
        vf::Weights weights;
        weights.defaults = {32, 8};
        weights.default_mode = vf::QuantMode::mxfp8;
        weights.tensors.emplace("indexer.weight", q[0]);
        weights.tensors.emplace("indexer.scales", q[1]);
        auto w_padded = mx::concatenate({mx::zeros({1}, mx::uint32), mx::flatten(q[0])}, 0);
        const auto w_offset = mx::reshape(
            mx::slice(w_padded, {1}, {static_cast<int>(q[0].size()) + 1}), q[0].shape());
        mx::eval(w_offset);
        if (!w_offset.flags().row_contiguous || reinterpret_cast<uintptr_t>(w_offset.data<uint32_t>()) % 8 != 4) {
            throw std::runtime_error("expected contiguous MXFP8 weights at a four-byte offset");
        }
        for (int w : {2, 4, 8, 16, 32}) {
            auto x = make_distinct_lanes_bf16(w, k, 90231 + w);
            auto unaligned = offset_bf16(x);
            auto ref = stock_mxfp8_rows(x, q[0], q[1]);
            const bool expect_fused = n >= 512 || w <= 8;
            for (const auto& [input, packed] : {std::pair{x, q[0]}, std::pair{unaligned, q[0]},
                                                 std::pair{unaligned, w_offset}}) {
                weights.tensors.at("indexer.weight") = packed;
                const auto calls = mxfp8_gemv::calls;
                auto got = decode_linear(weights, input, "indexer", true);
                const auto label = "indexer_mxfp8_n" + std::to_string(n) + "_w" + std::to_string(w);
                if (mxfp8_gemv::calls - calls != static_cast<uint64_t>(expect_fused)) {
                    throw std::runtime_error(label + ": unexpected decode route");
                }
                require_zero_diff(compare_bf16(ref, got), label);
            }
        }
    }
    std::puts("PASS [mxfp8_indexer_parity]: small W=2/4/8 fused, W=16/32 stock, wide tiled, 2-byte activation and 4-byte weight offsets");
}

void test_engram_merge_parity() {
    using namespace vf::dsv41;
    Config cfg;
    cfg.hidden_size = 5120;
    cfg.hc_mult = 4;
    cfg.norm_eps = 1e-20f;
    const int dim = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    constexpr int emb_dim = 32;
    vf::Weights weights;
    weights.tensors.emplace("layer.engram.wkv.weight",
                            make_rand_bf16({(hc + 1) * dim, emb_dim}, 91000));
    const auto& qw = weights.tensors.emplace("layer.engram.q_weight",
                                             make_rand_bf16({hc, dim}, 91001)).first->second;
    const auto& kw = weights.tensors.emplace("layer.engram.k_weight",
                                             make_rand_bf16({hc, dim}, 91002)).first->second;
    for (int w : {1, 4, 16, 32}) {
        const auto h = offset_bf16(make_rand_bf16({w, hc, dim}, 91003 + w));
        EngramLayerInput in;
        in.embeddings_bf16 = make_rand_bf16({w, emb_dim}, 91040 + w);
        const auto kv = decode_linear(weights, *in.embeddings_bf16, "layer.engram.wkv", true);
        const auto mask = mx::equal(mx::remainder(mx::arange(w), array(2)), array(1));
        for (const auto& token_mask : {std::optional<array>{}, std::optional<array>{mask}}) {
            in.token_mask = token_mask;
            auto got = apply_engram(h, in, weights, "layer", cfg, true);
            if (std::string_view(got.primitive().name()) != "CustomKernel") {
                throw std::runtime_error("apply_engram declined fusion");
            }
            auto ref = detail::engram_merge_stock(h, kv, qw, kw, token_mask, hc, dim, cfg.norm_eps);
            require_zero_diff(compare_bf16(ref, got), "apply_engram_w" + std::to_string(w));
        }
    }

    // A lazy slice of a row-contiguous parent uses the row reduction after its
    // layout is packed. A dense transpose preserves a different reduction layout.
    {
        constexpr int w = 4;
        auto padded = make_rand_bf16({w, hc, dim + 4}, 91080);
        mx::eval(padded);
        const auto sliced = mx::slice(padded, {0, 0, 0}, {w, hc, dim});
        const auto transposed = mx::transpose(make_rand_bf16({dim, hc, w}, 91081), {2, 1, 0});
        mx::eval(transposed);
        if (sliced.status() != array::unscheduled || transposed.flags().row_contiguous ||
            !transposed.flags().col_contiguous) {
            throw std::runtime_error("expected a lazy slice and a dense column-contiguous transpose");
        }
        EngramLayerInput in;
        in.embeddings_bf16 = make_rand_bf16({w, emb_dim}, 91082);
        const auto kv = decode_linear(weights, *in.embeddings_bf16, "layer.engram.wkv", true);
        for (const auto& [h, expect_fused] : {std::pair{sliced, true}, std::pair{transposed, false}}) {
            auto got = apply_engram(h, in, weights, "layer", cfg, true);
            const bool fused = std::string_view(got.primitive().name()) == "CustomKernel";
            const char* label = expect_fused ? "apply_engram_lazy_slice" : "apply_engram_dense_transpose";
            if (fused != expect_fused) throw std::runtime_error(std::string(label) + ": unexpected merge route");
            auto ref = detail::engram_merge_stock(h, kv, qw, kw, std::nullopt, hc, dim, cfg.norm_eps);
            require_zero_diff(compare_bf16(ref, got), label);
        }
    }

    // A large value in each norm at disjoint positions makes the scaled dot
    // underflow for stream 1. The positive/negative small dots in streams 2/3
    // remain nonzero. Channel 3 places the residual on a BF16 rounding midpoint.
    std::vector<float> query(static_cast<size_t>(hc) * dim, 0.0f);
    std::vector<float> projection(static_cast<size_t>(hc + 1) * dim, 0.0f);
    const float q_small[] = {0.0f, -0x1p-50f, 0x1p-10f, -0x1p-10f};
    for (int c = 0; c < hc; ++c) {
        query[c * dim] = 0x1p53f;
        query[c * dim + 2] = q_small[c];
        query[c * dim + 3] = 0.03125f;
        projection[c * dim + 1] = 0x1p53f;
        projection[c * dim + 2] = c < 2 ? 0x1p-50f : 0x1p-10f;
    }
    projection[hc * dim + 3] = 16.0f;
    weights.tensors.at("layer.engram.wkv.weight") =
        mx::astype(array(projection.data(), {(hc + 1) * dim, 1}), mx::bfloat16);
    weights.tensors.at("layer.engram.q_weight") = mx::ones({hc, dim}, mx::bfloat16);
    weights.tensors.at("layer.engram.k_weight") = mx::ones({hc, dim}, mx::bfloat16);
    const auto h = offset_bf16(mx::astype(array(query.data(), {1, hc, dim}), mx::bfloat16));
    EngramLayerInput in;
    in.embeddings_bf16 = mx::ones({1, 1}, mx::bfloat16);
    auto got = apply_engram(h, in, weights, "layer", cfg, true);
    const auto kv = decode_linear(weights, *in.embeddings_bf16, "layer.engram.wkv", true);
    auto ref = detail::engram_merge_stock(h, kv, qw, kw, std::nullopt, hc, dim, cfg.norm_eps);
    require_zero_diff(compare_bf16(ref, got), "apply_engram_signed_small_dot");
    auto f32 = mx::astype(ref, mx::float32);
    mx::eval(f32);
    const auto* val = f32.data<float>();
    if (val[3] != 8.0625f || val[dim + 3] != 8.0f ||
        val[2 * dim + 3] != 8.0625f || val[3 * dim + 3] != 8.0f) {
        throw std::runtime_error("stock Engram did not distinguish the signed zero and small dot cases");
    }
    // Materialized zero inputs used by load-time warmup must dispatch the custom kernel.
    {
        auto h_zero = mx::zeros({1, hc, dim}, mx::bfloat16);
        auto kv_zero = mx::zeros({1, (hc + 1) * dim}, mx::bfloat16);
        auto qw_zero = mx::zeros({hc, dim}, mx::bfloat16);
        auto kw_zero = mx::zeros({hc, dim}, mx::bfloat16);
        auto mask_zero = array({true}, {1}, mx::bool_);
        mx::eval({h_zero, kv_zero, qw_zero, kw_zero, mask_zero});
        auto no_mask = detail::engram_merge(h_zero, kv_zero, qw_zero, kw_zero, std::nullopt, hc, dim, cfg.norm_eps);
        auto with_mask = detail::engram_merge(h_zero, kv_zero, qw_zero, kw_zero, mask_zero, hc, dim, cfg.norm_eps);
        if (std::string_view(no_mask.primitive().name()) != "CustomKernel" ||
            std::string_view(with_mask.primitive().name()) != "CustomKernel") {
            throw std::runtime_error("materialized zero engram_merge warmup declined CustomKernel");
        }
        mx::eval({no_mask, with_mask});
    }

    std::puts("PASS [engram_merge_parity]: W=1/4/16/32, token mask, signed zero and small dots, 2-byte offset, lazy slice, dense transpose and materialized zero warmup");
}

void test_engram_fp8_dequant_parity() {
    constexpr int cols = 256;
    std::vector<uint8_t> bytes(cols + 1);
    std::vector<uint8_t> scales(cols / 32);
    std::vector<float> expected(cols);
    for (int i = 0; i < cols; ++i) {
        const int b = (i & 127) == 127 ? i - 1 : i;
        bytes[i + 1] = static_cast<uint8_t>(b);
        scales[i / 32] = static_cast<uint8_t>(124 + i / 32);
        const int exp = (b >> 3) & 15;
        const int mant = b & 7;
        const float mag = std::ldexp(static_cast<float>(exp == 0 ? mant : mant + 8),
                                     (exp == 0 ? -9 : exp - 10) + scales[i / 32] - 127);
        expected[i] = b & 128 ? -mag : mag;
    }
    auto x = mx::reshape(mx::slice(array(bytes.data(), {cols + 1}, mx::uint8), {1}, {cols + 1}), {1, cols});
    auto s = array(scales.data(), {1, cols / 32}, mx::uint8);
    auto got = vf::dsv41::detail::dequantize_engram_fp8_gpu(x, s);
    require_zero_diff(compare_bf16(array(expected.data(), {1, cols}), got), "engram_fp8_dequant");
    constexpr int large_rows = 1 << 20;
    constexpr int large_cols = 8192;
    const auto oversized = mx::broadcast_to(array(0, mx::uint8), {large_rows, large_cols});
    const auto oversized_scales = mx::broadcast_to(array(127, mx::uint8), {large_rows, large_cols / 32});
    bool grid_rejected = false;
    try {
        (void)vf::dsv41::detail::dequantize_engram_fp8_gpu(oversized, oversized_scales);
    } catch (const std::length_error&) {
        grid_rejected = true;
    }
    if (!grid_rejected) throw std::runtime_error("engram fp8 accepted an oversized grid");
    std::puts("PASS [engram_fp8_dequant_parity]: all finite FP8 codes, 1-byte offset, oversized grid rejected");
}

void run_bench_engram_indexer() {
    using namespace vf::dsv41;
    const auto report = [](const char* op, int w, const std::function<array(int)>& stock,
                           const std::function<array(int)>& candidate) {
        (void)bench_gpu_us(stock, 1, 3, 3);
        (void)bench_gpu_us(candidate, 1, 3, 3);
        for (bool reverse : {false, true}) {
            const double first = bench_gpu_us(reverse ? candidate : stock, 1, 3, 21);
            const double second = bench_gpu_us(reverse ? stock : candidate, 1, 3, 21);
            const double a = reverse ? second : first;
            const double b = reverse ? first : second;
            if (a <= 0.0 || b <= 0.0) throw std::runtime_error("missing GPU timestamps");
            std::printf("%s W=%d %s stock=%.6f ms candidate=%.6f ms delta=%+.2f%%\n",
                        op, w, reverse ? "BA" : "AB", a / 1e3, b / 1e3, 100.0 * (b - a) / a);
        }
    };

    constexpr int dim = 5120;
    constexpr int hc = 4;
    constexpr int emb_dim = 24 * 256;
    Config cfg;
    cfg.hidden_size = dim;
    cfg.hc_mult = hc;
    cfg.norm_eps = 1e-20f;
    vf::Weights weights;
    auto q = mx::quantize(make_rand_bf16({(hc + 1) * dim, emb_dim}, 92100), 32, 8, "mxfp8");
    auto w_proj = mx::quantize(make_rand_bf16({32, dim}, 92101), 32, 8, "mxfp8");
    const auto qw = make_rand_bf16({hc, dim}, 92102);
    const auto kw = make_rand_bf16({hc, dim}, 92103);
    mx::eval(q);
    mx::eval(w_proj);
    mx::eval(qw, kw);
    weights.defaults = {32, 8};
    weights.default_mode = vf::QuantMode::mxfp8;
    weights.tensors.emplace("layer.engram.wkv.weight", q[0]);
    weights.tensors.emplace("layer.engram.wkv.scales", q[1]);
    weights.tensors.emplace("layer.engram.q_weight", qw);
    weights.tensors.emplace("layer.engram.k_weight", kw);
    weights.tensors.emplace("indexer.weight", w_proj[0]);
    weights.tensors.emplace("indexer.scales", w_proj[1]);

    for (int w : {1, 4, 16, 32}) {
        const auto h = make_rand_bf16({w, hc, dim}, 92110 + w);
        EngramLayerInput in;
        in.embeddings_bf16 = make_rand_bf16({w, emb_dim}, 92150 + w);
        in.token_mask = mx::full({w}, true, mx::bool_);
        auto kv = decode_linear(weights, *in.embeddings_bf16, "layer.engram.wkv", w > 1);
        mx::eval(h, kv, *in.embeddings_bf16, *in.token_mask);
        report("engram_merge", w,
               [&](int) { return detail::engram_merge_stock(h, kv, qw, kw, in.token_mask, hc, dim, cfg.norm_eps); },
               [&](int) { return detail::engram_merge(h, kv, qw, kw, in.token_mask, hc, dim, cfg.norm_eps); });
        report("apply_engram", w,
               [&](int) {
                   auto projected = decode_linear(weights, *in.embeddings_bf16, "layer.engram.wkv", w > 1);
                   return detail::engram_merge_stock(h, projected, qw, kw, in.token_mask, hc, dim, cfg.norm_eps);
               },
               [&](int) { return apply_engram(h, in, weights, "layer", cfg, w > 1); });
    }
    for (int w : {2, 4, 8, 16, 32}) {
        auto x = make_rand_bf16({w, dim}, 92200 + w);
        mx::eval(x);
        report("mxfp8_n32_k5120", w,
               [&](int) { return stock_mxfp8_rows(x, w_proj[0], w_proj[1]); },
               [&](int) { return decode_linear(weights, x, "indexer", true); });
    }
}

void test_woa_staged_wide_parity() {
    const auto check_bf16_bits_or_nan = [](const array& ref_in, const array& got_in, const std::string& label) {
        auto a = mx::contiguous(mx::astype(ref_in, mx::bfloat16));
        auto b = mx::contiguous(mx::astype(got_in, mx::bfloat16));
        mx::eval(a, b);
        if (a.shape() != b.shape()) {
            throw std::runtime_error(label + ": shape mismatch");
        }
        const auto* pa = reinterpret_cast<const uint16_t*>(a.data<mx::bfloat16_t>());
        const auto* pb = reinterpret_cast<const uint16_t*>(b.data<mx::bfloat16_t>());
        for (size_t i = 0; i < a.size(); ++i) {
            const bool a_nan = ((pa[i] & 0x7F80u) == 0x7F80u) && ((pa[i] & 0x007Fu) != 0);
            const bool b_nan = ((pb[i] & 0x7F80u) == 0x7F80u) && ((pb[i] & 0x007Fu) != 0);
            if (a_nan && b_nan) continue;
            if (pa[i] != pb[i]) {
                std::fprintf(stderr, "FAIL [%s idx=%zu]: ref=0x%04x got=0x%04x\n",
                             label.c_str(), i, pa[i], pb[i]);
                throw std::runtime_error("0-ULP mismatch in " + label);
            }
        }
    };

    const auto make_offset_slice = [](const array& x, int elem_offset) {
        auto pad = mx::zeros({elem_offset}, mx::bfloat16);
        auto flat = mx::concatenate({pad, mx::flatten(x)}, 0);
        auto out = mx::reshape(mx::slice(flat, {elem_offset}, {elem_offset + static_cast<int>(x.size())}), x.shape());
        mx::eval(out);
        if (!out.flags().row_contiguous ||
            reinterpret_cast<uintptr_t>(out.data<mx::bfloat16_t>()) % 8 != static_cast<uintptr_t>((elem_offset * 2) % 8)) {
            throw std::runtime_error("expected contiguous BF16 slice at requested offset");
        }
        return out;
    };

    // 1. Full width 1..32 plus 33, 48, 64, 127, 128 parity for WOA8 and BF16 (transposed view).
    {
        constexpr int groups = 2;
        constexpr int n = 1031;
        constexpr int k = 1152;  // k4 = 288, k4 % 64 == 32 tail block
        auto raw = make_rand_bf16({groups * n, k}, 93101u);
        auto q = mx::quantize(raw, 32, 8, "mxfp8");
        auto w_u32 = mx::contiguous(q[0]);
        auto sc_u8 = mx::contiguous(q[1]);
        auto w_bf16 = mx::contiguous(
            mx::dequantize(w_u32, sc_u8, std::nullopt, 32, 8, "mxfp8", std::nullopt, mx::bfloat16));
        mx::eval(w_u32, sc_u8, w_bf16);

        // Poison allocator cache with qNaN buffers.
        {
            std::vector<array> poison;
            for (int i = 0; i < 6; ++i) {
                poison.push_back(mx::full({4096, 1024}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16));
            }
            mx::eval(poison);
            mx::synchronize();
        }

        std::vector<int> widths;
        for (int w = 1; w <= 32; ++w) widths.push_back(w);
        for (int w : {33, 48, 64, 127, 128}) widths.push_back(w);

        for (int width : widths) {
            auto x_gmk = make_rand_bf16({groups, width, k}, 93200u + static_cast<uint64_t>(width));
            auto x_trans = mx::transpose(x_gmk, {1, 0, 2});
            mx::eval(x_gmk);

            auto ref = vf::dsv41::woa8_stock_bf16_reference(x_trans, w_bf16, groups, n, k, true);
            auto got_woa8 = vf::dsv41::bf16_gemv::project_grouped_woa8_wgn(x_trans, w_u32, sc_u8);
            if (!got_woa8) {
                throw std::runtime_error("project_grouped_woa8_wgn declined width " + std::to_string(width));
            }
            require_zero_diff(compare_bf16(ref, *got_woa8), "woa8_staged_wide_w" + std::to_string(width));

            if (width >= 2) {
                auto got_bf16 = vf::dsv41::bf16_gemv::project_grouped_wgn(x_trans, w_bf16);
                if (!got_bf16) {
                    throw std::runtime_error("project_grouped_wgn declined width " + std::to_string(width));
                }
                require_zero_diff(compare_bf16(ref, *got_bf16), "bf16_staged_wide_w" + std::to_string(width));
            }
            if (width >= 48) {
                mx::clear_cache();
            }
        }
    }

    // 2. Tail N_OUT = 1025, 1031, 1039 with K_IN = 1152 across staged single-pass and tiled widths.
    {
        for (int tail_n : {1025, 1031, 1039}) {
            constexpr int groups = 2;
            constexpr int k = 1152;
            auto raw = make_rand_bf16({groups * tail_n, k}, 93500u + static_cast<uint64_t>(tail_n));
            auto q = mx::quantize(raw, 32, 8, "mxfp8");
            auto w_u32 = mx::contiguous(q[0]);
            auto sc_u8 = mx::contiguous(q[1]);
            auto w_bf16 = mx::contiguous(
                mx::dequantize(w_u32, sc_u8, std::nullopt, 32, 8, "mxfp8", std::nullopt, mx::bfloat16));
            mx::eval(w_u32, sc_u8, w_bf16);
            for (int width : {5, 6, 8, 9, 12, 18, 24, 25, 32, 33, 64}) {
                auto x = mx::reshape(
                    make_distinct_lanes_bf16(width, groups * k, 93600u + static_cast<uint64_t>(tail_n + width)),
                    {width, groups, k});
                mx::eval(x);
                auto ref = vf::dsv41::woa8_stock_bf16_reference(x, w_bf16, groups, tail_n, k, true);
                auto got_woa8 = vf::dsv41::bf16_gemv::project_grouped_woa8_wgn(x, w_u32, sc_u8);
                auto got_bf16 = vf::dsv41::bf16_gemv::project_grouped_wgn(x, w_bf16);
                if (!got_woa8 || !got_bf16) {
                    throw std::runtime_error("staged grouped gemv declined tail shape");
                }
                require_zero_diff(compare_bf16(ref, *got_woa8),
                                  "woa8_tail_n" + std::to_string(tail_n) + "_w" + std::to_string(width));
                require_zero_diff(compare_bf16(ref, *got_bf16),
                                  "bf16_tail_n" + std::to_string(tail_n) + "_w" + std::to_string(width));
            }
        }
        mx::clear_cache();
    }

    // 3. 2B (offset=1) and 4B (offset=2) unaligned BF16 slices for both WOA8 and BF16.
    {
        constexpr int groups = 2;
        constexpr int n = 1025;
        constexpr int k = 1152;
        auto raw = make_rand_bf16({groups * n, k}, 93701u);
        auto q = mx::quantize(raw, 32, 8, "mxfp8");
        auto w_u32 = mx::contiguous(q[0]);
        auto sc_u8 = mx::contiguous(q[1]);
        auto w_bf16 = mx::contiguous(
            mx::dequantize(w_u32, sc_u8, std::nullopt, 32, 8, "mxfp8", std::nullopt, mx::bfloat16));
        auto w_bf16_off1 = make_offset_slice(w_bf16, 1);
        auto w_bf16_off2 = make_offset_slice(w_bf16, 2);
        mx::eval(w_u32, sc_u8, w_bf16);

        for (int width : {4, 6, 12, 24, 32, 33}) {
            auto x = mx::reshape(make_distinct_lanes_bf16(width, groups * k, 93750u + static_cast<uint64_t>(width)),
                                 {width, groups, k});
            mx::eval(x);
            auto ref = vf::dsv41::woa8_stock_bf16_reference(x, w_bf16, groups, n, k, true);
            for (int off : {1, 2}) {
                auto x_off = make_offset_slice(x, off);
                auto got_woa8 = vf::dsv41::bf16_gemv::project_grouped_woa8_wgn(x_off, w_u32, sc_u8);
                auto got_bf16 = vf::dsv41::bf16_gemv::project_grouped_wgn(
                    x_off, off == 1 ? w_bf16_off1 : w_bf16_off2);
                if (!got_woa8 || !got_bf16) {
                    throw std::runtime_error("grouped gemv declined unaligned BF16 slice");
                }
                require_zero_diff(compare_bf16(ref, *got_woa8),
                                  "woa8_off" + std::to_string(off) + "_w" + std::to_string(width));
                require_zero_diff(compare_bf16(ref, *got_bf16),
                                  "bf16_off" + std::to_string(off) + "_w" + std::to_string(width));
            }
        }
        mx::clear_cache();
    }

    // 4. Single-lane injection of qNaN, +Inf, -Inf, -0.0f, and BF16 subnormal: zero cross-lane contamination.
    {
        constexpr int groups = 2;
        constexpr int n = 1024;
        constexpr int k = 1024;
        auto raw = make_rand_bf16({groups * n, k}, 93801u);
        auto q = mx::quantize(raw, 32, 8, "mxfp8");
        auto w_u32 = mx::contiguous(q[0]);
        auto sc_u8 = mx::contiguous(q[1]);
        auto w_bf16 = mx::contiguous(
            mx::dequantize(w_u32, sc_u8, std::nullopt, 32, 8, "mxfp8", std::nullopt, mx::bfloat16));
        mx::eval(w_u32, sc_u8, w_bf16);

        const uint16_t special_bits[] = {0x7FC0u, 0x7F80u, 0xFF80u, 0x8000u, 0x0001u};
        for (int width : {6, 24, 32, 33}) {
            auto x = mx::reshape(make_distinct_lanes_bf16(width, groups * k, 93850u + static_cast<uint64_t>(width)),
                                 {width, groups, k});
            mx::eval(x);
            std::vector<uint16_t> x_bits(x.size());
            std::memcpy(x_bits.data(), x.data<mx::bfloat16_t>(), x.nbytes());
            const int poison_lane = width / 2;
            const size_t lane_elems = static_cast<size_t>(groups) * k;
            for (size_t s = 0; s < 5; ++s) {
                x_bits[static_cast<size_t>(poison_lane) * lane_elems + s * 37u] = special_bits[s];
            }
            auto buf = mx::allocator::malloc(x_bits.size() * sizeof(uint16_t));
            std::memcpy(buf.buffer().raw_ptr(), x_bits.data(), x_bits.size() * sizeof(uint16_t));
            array x_poison(std::move(buf), {width, groups, k}, mx::bfloat16);

            auto ref = vf::dsv41::woa8_stock_bf16_reference(x_poison, w_bf16, groups, n, k, true);
            auto got_woa8 = vf::dsv41::bf16_gemv::project_grouped_woa8_wgn(x_poison, w_u32, sc_u8);
            auto got_bf16 = vf::dsv41::bf16_gemv::project_grouped_wgn(x_poison, w_bf16);
            if (!got_woa8 || !got_bf16) {
                throw std::runtime_error("grouped gemv declined special-value lane test");
            }
            check_bf16_bits_or_nan(ref, *got_woa8, "woa8_special_lane_w" + std::to_string(width));
            check_bf16_bits_or_nan(ref, *got_bf16, "bf16_special_lane_w" + std::to_string(width));
            // Verify every non-injected lane matches reference bit-for-bit with zero NaN leakage.
            for (int l = 0; l < width; ++l) {
                if (l == poison_lane) continue;
                auto ref_l = mx::slice(ref, {l, 0}, {l + 1, groups * n});
                auto woa8_l = mx::slice(*got_woa8, {l, 0}, {l + 1, groups * n});
                auto bf16_l = mx::slice(*got_bf16, {l, 0}, {l + 1, groups * n});
                require_zero_diff(compare_bf16(ref_l, woa8_l),
                                  "woa8_clean_lane_w" + std::to_string(width) + "_l" + std::to_string(l));
                require_zero_diff(compare_bf16(ref_l, bf16_l),
                                  "bf16_clean_lane_w" + std::to_string(width) + "_l" + std::to_string(l));
            }
        }
        mx::clear_cache();
    }

    // 5. VESPERFORGE_DSV41_WOA_STAGED_WIDE=0 fallback toggle 0-ULP parity.
    {
        constexpr int groups = 2;
        constexpr int n = 1025;
        constexpr int k = 1152;
        auto raw = make_rand_bf16({groups * n, k}, 93901u);
        auto q = mx::quantize(raw, 32, 8, "mxfp8");
        auto w_u32 = mx::contiguous(q[0]);
        auto sc_u8 = mx::contiguous(q[1]);
        auto w_bf16 = mx::contiguous(
            mx::dequantize(w_u32, sc_u8, std::nullopt, 32, 8, "mxfp8", std::nullopt, mx::bfloat16));
        mx::eval(w_u32, sc_u8, w_bf16);

        for (int width : {4, 6, 12, 18, 24, 32, 33}) {
            auto x = mx::reshape(make_distinct_lanes_bf16(width, groups * k, 93950u + static_cast<uint64_t>(width)),
                                 {width, groups, k});
            mx::eval(x);
            auto ref = vf::dsv41::woa8_stock_bf16_reference(x, w_bf16, groups, n, k, true);

            setenv("VESPERFORGE_DSV41_WOA_STAGED_WIDE", "0", 1);
            if (vf::dsv41::bf16_gemv::woa_staged_wide_enabled()) {
                unsetenv("VESPERFORGE_DSV41_WOA_STAGED_WIDE");
                throw std::runtime_error("VESPERFORGE_DSV41_WOA_STAGED_WIDE=0 did not disable staged path");
            }
            auto got_woa8_off = vf::dsv41::bf16_gemv::project_grouped_woa8_wgn(x, w_u32, sc_u8);
            auto got_bf16_off = vf::dsv41::bf16_gemv::project_grouped_wgn(x, w_bf16);
            unsetenv("VESPERFORGE_DSV41_WOA_STAGED_WIDE");
            if (!got_woa8_off || !got_bf16_off) {
                throw std::runtime_error("fallback grouped gemv declined valid shape");
            }
            require_zero_diff(compare_bf16(ref, *got_woa8_off), "woa8_fallback_w" + std::to_string(width));
            require_zero_diff(compare_bf16(ref, *got_bf16_off), "bf16_fallback_w" + std::to_string(width));
        }
        mx::clear_cache();
    }

    std::puts("PASS [woa_staged_wide_parity]: W=1..32,33,48,64,127,128 + tail + 2B/4B slices + special lanes + env fallback 0-ULP");
}

void run_bench_woa_staged(const std::string& csv_path) {
    constexpr int g = 8;
    constexpr int n = 1024;
    constexpr int k = 4096;
    constexpr int layers = 40;
    constexpr int abba_rounds = 8;

    FILE* csv = nullptr;
    if (!csv_path.empty()) {
        csv = std::fopen(csv_path.c_str(), "w");
        if (!csv) {
            throw std::runtime_error("failed to open CSV output path: " + csv_path);
        }
        std::fprintf(csv, "kind,lanes,a_40l_ms,b_40l_ms,speedup_pct,time_delta_pct,max_ulp,peak_a_bytes,peak_b_bytes,delta_peak_bytes\n");
    }

    const auto median_of = [](std::vector<double> vals) {
        std::sort(vals.begin(), vals.end());
        const size_t m = vals.size();
        return (m % 2 == 1) ? vals[m / 2] : 0.5 * (vals[m / 2 - 1] + vals[m / 2]);
    };

    std::printf("\n=== Grouped WOA8/BF16 40-layer ring 8xABBA benchmark (G=%d, N=%d, K=%d) ===\n", g, n, k);
    std::printf("%-6s %5s %10s %10s %10s %10s %7s %12s\n",
                "kind", "lanes", "A_40L_ms", "B_40L_ms", "speedup%", "delta%", "max_ulp", "dPeak_B");
    std::fflush(stdout);

    auto measure_cell = [&](const char* kind, int lanes, const std::function<array(int)>& run_layer) {
        // Warmup A and B pipelines and verify 0-ULP parity on layer 0.
        setenv("VESPERFORGE_DSV41_WOA_STAGED_WIDE", "0", 1);
        auto out_a0 = run_layer(0);
        mx::eval(out_a0);
        (void)bench_gpu_us(run_layer, layers, 1, 1);

        setenv("VESPERFORGE_DSV41_WOA_STAGED_WIDE", "1", 1);
        auto out_b0 = run_layer(0);
        mx::eval(out_b0);
        (void)bench_gpu_us(run_layer, layers, 1, 1);

        const auto diff = compare_bf16(out_a0, out_b0);
        mx::synchronize();
        mx::clear_cache();

        // Measure peak memory for A and B cleanly.
        setenv("VESPERFORGE_DSV41_WOA_STAGED_WIDE", "0", 1);
        mx::reset_peak_memory();
        {
            std::vector<array> outs;
            outs.reserve(layers);
            for (int r = 0; r < layers; ++r) outs.push_back(run_layer(r));
            mx::eval(outs);
        }
        mx::synchronize();
        const size_t peak_a = mx::get_peak_memory();
        mx::clear_cache();

        setenv("VESPERFORGE_DSV41_WOA_STAGED_WIDE", "1", 1);
        mx::reset_peak_memory();
        {
            std::vector<array> outs;
            outs.reserve(layers);
            for (int r = 0; r < layers; ++r) outs.push_back(run_layer(r));
            mx::eval(outs);
        }
        mx::synchronize();
        const size_t peak_b = mx::get_peak_memory();
        mx::clear_cache();

        // 8xABBA interleaved timing (16 samples each).
        std::vector<double> samples_a;
        std::vector<double> samples_b;
        samples_a.reserve(abba_rounds * 2);
        samples_b.reserve(abba_rounds * 2);
        const int order[4] = {0, 1, 1, 0};
        for (int round = 0; round < abba_rounds; ++round) {
            for (int slot = 0; slot < 4; ++slot) {
                const bool is_b = (order[slot] == 1);
                setenv("VESPERFORGE_DSV41_WOA_STAGED_WIDE", is_b ? "1" : "0", 1);
                const double us_per_layer = bench_gpu_us(run_layer, layers, 0, 1);
                const double ms_40l = us_per_layer * static_cast<double>(layers) / 1000.0;
                if (is_b) {
                    samples_b.push_back(ms_40l);
                } else {
                    samples_a.push_back(ms_40l);
                }
            }
        }
        unsetenv("VESPERFORGE_DSV41_WOA_STAGED_WIDE");

        const double a_ms = median_of(samples_a);
        const double b_ms = median_of(samples_b);
        const double speedup_pct = (a_ms / b_ms - 1.0) * 100.0;
        const double time_delta_pct = (b_ms - a_ms) / a_ms * 100.0;
        const int64_t delta_peak = static_cast<int64_t>(peak_b) - static_cast<int64_t>(peak_a);

        std::printf("%-6s %5d %10.3f %10.3f %+9.2f%% %+9.2f%% %7d %+12lld\n",
                    kind, lanes, a_ms, b_ms, speedup_pct, time_delta_pct,
                    diff.max_ulp, static_cast<long long>(delta_peak));
        std::fflush(stdout);
        if (csv) {
            std::fprintf(csv, "%s,%d,%.6f,%.6f,%.4f,%.4f,%d,%zu,%zu,%lld\n",
                         kind, lanes, a_ms, b_ms, speedup_pct, time_delta_pct,
                         diff.max_ulp, peak_a, peak_b, static_cast<long long>(delta_peak));
            std::fflush(csv);
        }
    };

    // 1. WOA8 40-layer non-repeating ring (1.384 GB total).
    {
        std::vector<array> ws;
        std::vector<array> scs;
        ws.reserve(layers);
        scs.reserve(layers);
        for (int r = 0; r < layers; ++r) {
            auto raw = make_rand_bf16({g * n, k}, 94000u + static_cast<uint64_t>(r));
            auto q = mx::quantize(raw, 32, 8, "mxfp8");
            auto w = mx::contiguous(q[0]);
            auto sc = mx::contiguous(q[1]);
            mx::eval(w, sc);
            ws.push_back(std::move(w));
            scs.push_back(std::move(sc));
        }
        mx::synchronize();
        mx::clear_cache();

        for (int lanes : {1, 4, 6, 12, 18, 24, 32}) {
            auto x = mx::reshape(make_distinct_lanes_bf16(lanes, g * k, 94100u + static_cast<uint64_t>(lanes)),
                                 {lanes, g, k});
            mx::eval(x);
            measure_cell("WOA8", lanes, [&](int i) {
                const int idx = i % layers;
                return *vf::dsv41::bf16_gemv::project_grouped_woa8_wgn(x, ws[idx], scs[idx]);
            });
        }
        ws.clear();
        scs.clear();
        mx::synchronize();
        mx::clear_cache();
    }

    // 2. BF16 40-layer non-repeating ring (2.684 GB total).
    {
        std::vector<array> ws;
        ws.reserve(layers);
        for (int r = 0; r < layers; ++r) {
            auto w = make_rand_bf16({g * n, k}, 94200u + static_cast<uint64_t>(r));
            mx::eval(w);
            ws.push_back(std::move(w));
        }
        mx::synchronize();
        mx::clear_cache();

        for (int lanes : {6, 24}) {
            auto x = mx::reshape(make_distinct_lanes_bf16(lanes, g * k, 94300u + static_cast<uint64_t>(lanes)),
                                 {lanes, g, k});
            mx::eval(x);
            measure_cell("BF16", lanes, [&](int i) {
                const int idx = i % layers;
                return *vf::dsv41::bf16_gemv::project_grouped_wgn(x, ws[idx]);
            });
        }
        ws.clear();
        mx::synchronize();
        mx::clear_cache();
    }

    if (csv) {
        std::fclose(csv);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        mx::set_default_device(mx::Device::gpu);
        mx::set_cache_limit(128 << 20);
        bool bench_bf16 = false;
        bool bench_mxfp8 = false;
        bool bench_moe = false;
        bool bench_w16 = false;
        bool bench_w128 = false;
        bool bench_act_quant = false;
        bool woa8_diag = false;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "--bench-engram-indexer") {
                run_bench_engram_indexer();
                return 0;
            } else if (arg == "--bench-woa-staged") {
                std::string csv_path;
                if (i + 1 < argc && argv[i + 1][0] != '-') {
                    csv_path = argv[++i];
                }
                run_bench_woa_staged(csv_path);
                return 0;
            } else if (arg == "--woa-staged-parity") {
                test_bf16_woa_grouped_parity();
                test_woa8_special_codes_parity();
                test_woa8_tail_and_nan_pool_parity();
                test_woa8_dispatch_full_range_parity();
                test_woa_staged_wide_parity();
                return 0;
            } else if (arg == "--bench-bf16") {
                bench_bf16 = true;
            } else if (arg == "--bench-mxfp8") {
                bench_mxfp8 = true;
            } else if (arg == "--bench-moe") {
                bench_moe = true;
            } else if (arg == "--bench-w16") {
                bench_w16 = true;
            } else if (arg == "--bench-w128") {
                bench_w128 = true;
            } else if (arg == "--bench-act-quant") {
                bench_act_quant = true;
            } else if (arg == "--woa8-diag") {
                woa8_diag = true;
            } else {
                std::fprintf(stderr, "unknown option: %s\n", argv[i]);
                return 2;
            }
        }
        test_affine_decode_row_exact_routing();
        test_router_four_row_parity();
        test_draft_seg_route_maps_parity();
        test_engram_fp8_dequant_parity();
        test_engram_merge_parity();
        test_mxfp8_indexer_parity();
        test_bf16_head_parity();
        test_bf16_woa_grouped_parity();
        test_mxfp8_special_codes_parity();
        test_mxfp8_shapes_parity();
        test_woa8_special_codes_parity();
        test_woa8_tail_and_nan_pool_parity();
        test_woa8_dispatch_full_range_parity();
        test_woa_staged_wide_parity();
        test_act_quant_simd_parity();
        if (bench_bf16) {
            run_bench_bf16();
        }
        if (bench_mxfp8) {
            run_bench_mxfp8();
        }
        if (bench_moe) {
            run_bench_moe();
        }
        if (bench_w16) {
            run_bench_w16();
        }
        if (bench_w128) {
            run_bench_w128();
        }
        if (bench_act_quant) {
            run_bench_act_quant();
        }
        if (woa8_diag) {
            run_woa8_diag();
        }
        return 0;
    } catch (const std::exception& err) {
        std::fprintf(stderr, "ERROR: %s\n", err.what());
        return 1;
    }
}
