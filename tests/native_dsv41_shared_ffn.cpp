// DeepSeek-V4.1 shared_experts (w1 + w3 + SwiGLU) parity tests and 40-layer cold-DRAM probes.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native \
//     -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/native_dsv41_shared_ffn.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework Foundation -framework Metal -framework Accelerate \
//     -o /tmp/native_dsv41_shared_ffn
//   /tmp/native_dsv41_shared_ffn
//   /tmp/native_dsv41_shared_ffn --bench-ab
//   /tmp/native_dsv41_shared_ffn --bench-moe-sum-hc-post

#include "deepseek41_block.hpp"
#include "dsv41_shared_ffn.hpp"
#include "metal_pipeline_counter.hpp"
#include "row_exact_qmv.hpp"

#include <mlx/backend/metal/device.h>
#include <mlx/primitives.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <iterator>
#include <limits>
#include <memory>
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

    const char* name() const override { return "Dsv41SharedFfnGpuEndMarker"; }

private:
    std::shared_ptr<std::promise<double>> end_;
};

double bench_40l_ms(const std::function<std::vector<array>()>& fn, int warmup, int iters,
                    const std::function<void()>& before_sample = {}) {
    for (int i = 0; i < warmup; ++i) {
        auto outs = fn();
        mx::eval(outs);
    }
    mx::synchronize();
    const auto stream = mx::default_stream(mx::Device::gpu);
    std::vector<double> times;
    times.reserve(static_cast<size_t>(iters));
    for (int it = 0; it < iters; ++it) {
        if (before_sample) before_sample();
        auto outs = fn();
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
            times.push_back((e - s) * 1e3);
        }
    }
    std::sort(times.begin(), times.end());
    return times.empty() ? 0.0 : times[times.size() / 2];
}

struct QuantLinear {
    array w;
    array s;
    array b;
};

struct SharedLayer {
    QuantLinear w1;
    QuantLinear w3;
    QuantLinear w2;
};

QuantLinear make_quant_linear(int out_dim, int in_dim, int group, int bits, uint64_t seed) {
    auto key = mx::random::key(seed);
    auto wf = mx::astype(mx::random::normal({out_dim, in_dim}, mx::float32, 0.0f, 0.05f, key),
                         mx::bfloat16);
    auto q = mx::quantize(wf, group, bits, "affine");
    mx::eval(q[0], q[1], q[2]);
    return {q[0], q[1], q[2]};
}

array make_distinct_lanes_bf16(int lanes, int cols, uint64_t seed) {
    std::vector<array> rows;
    rows.reserve(static_cast<size_t>(lanes));
    for (int l = 0; l < lanes; ++l) {
        auto key = mx::random::key(seed + static_cast<uint64_t>(l) * 9973u);
        auto u = mx::random::normal({1, cols}, mx::float32, 0.0f, 1.0f, key);
        auto idx = mx::arange(cols, mx::int32);
        auto spike = mx::equal(mx::remainder(idx + array(l * 5), array(19)), array(0));
        const float scale = std::ldexp(1.0f, 2 + (l % 6));
        auto row = mx::where(spike, u * array(scale), u * array(0.125f * static_cast<float>((l % 8) + 1)));
        rows.push_back(mx::astype(row, mx::bfloat16));
    }
    return mx::contiguous(mx::concatenate(std::move(rows), 0));
}

struct BitDiff {
    size_t count = 0;
    int max_ulp = 0;
    size_t first_idx = 0;
    uint16_t first_a = 0;
    uint16_t first_b = 0;
};

BitDiff compare_bf16_exact(const array& a_in, const array& b_in) {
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
            const bool a_nan = (pa[i] & 0x7fffu) > 0x7f80u;
            const bool b_nan = (pb[i] & 0x7fffu) > 0x7f80u;
            if (a_nan && b_nan) {
                continue;
            }
            if (diff.count == 0) {
                diff.first_idx = i;
                diff.first_a = pa[i];
                diff.first_b = pb[i];
            }
            ++diff.count;
            auto ordered = [](uint16_t u) -> int32_t {
                return (u & 0x8000u) ? -static_cast<int32_t>(u & 0x7fffu) : static_cast<int32_t>(u);
            };
            const int ulp = std::abs(ordered(pa[i]) - ordered(pb[i]));
            if (ulp > diff.max_ulp) diff.max_ulp = ulp;
        }
    }
    return diff;
}

array run_linear_mode(const array& x, const QuantLinear& q, int group, int bits, bool exact_lanes) {
    if (!exact_lanes) {
        return mx::quantized_matmul(x, q.w, q.s, q.b, true, group, bits);
    }
    if (x.shape(0) >= 2 && vf::row_exact_qmv::enabled()) {
        if (auto out = vf::row_exact_qmv::project(x, q.w, q.s, q.b, group, bits, false)) {
            return *out;
        }
    }
    if (x.shape(0) == 1) {
        return mx::quantized_matmul(x, q.w, q.s, q.b, true, group, bits);
    }
    auto lanes = mx::quantized_matmul(mx::expand_dims(x, 1), mx::expand_dims(q.w, 0),
                                      mx::expand_dims(q.s, 0), mx::expand_dims(q.b, 0),
                                      true, group, bits);
    return mx::squeeze(lanes, 1);
}

array run_stock_w13_swiglu(const array& x,
                           const QuantLinear& w1,
                           const QuantLinear& w3,
                           int group,
                           int bits,
                           float limit) {
    auto g = run_linear_mode(x, w1, group, bits, true);
    auto u = run_linear_mode(x, w3, group, bits, true);
    return vf::dsv41::swiglu_clamped_bf16(g, u, limit, mx::bfloat16);
}

void assert_zero_ulp(const char* label, const array& ref, const array& got) {
    const auto d = compare_bf16_exact(ref, got);
    if (d.count != 0) {
        std::fprintf(stderr,
                     "FAIL %s: %zu diffs (max_ulp=%d first_idx=%zu ref=0x%04x got=0x%04x)\n",
                     label, d.count, d.max_ulp, d.first_idx, d.first_a, d.first_b);
        std::exit(1);
    }
}

struct MoePostInputs {
    array down;
    array shared;
    array residual;
    array post;
    array comb;
};

array random_input(const mx::Shape& shape, mx::Dtype dtype, uint64_t seed) {
    return mx::astype(mx::random::normal(shape, mx::float32, 0.0f, 0.5f, mx::random::key(seed)), dtype);
}

MoePostInputs make_moe_post_inputs(int rows, int dim, int topk, int streams, uint64_t seed) {
    MoePostInputs in{
        random_input({rows, topk, dim}, mx::bfloat16, seed),
        random_input({rows, dim}, mx::bfloat16, seed + 1),
        random_input({rows, streams, dim}, mx::bfloat16, seed + 2),
        random_input({rows, streams}, mx::float32, seed + 3),
        random_input({rows, streams, streams}, mx::float32, seed + 4),
    };
    mx::eval(in.down, in.shared, in.residual, in.post, in.comb);
    return in;
}

array moe_post_baseline(const MoePostInputs& in) {
    using namespace vf::dsv41;
    return hc_post(moe_sum_routed_shared(in.down, in.shared), in.residual, in.post, in.comb);
}

std::optional<array> moe_post_fused(const MoePostInputs& in) {
    return vf::dsv41::moe_sum_routed_shared_hc_post(in.down, in.shared, in.residual, in.post, in.comb);
}

void test_moe_sum_hc_post_zero_ulp() {
    using namespace vf::dsv41;
    const auto check = [](const MoePostInputs& in, const std::string& label) {
        auto fused = moe_post_fused(in);
        if (!fused) throw std::runtime_error(label + " fusion unavailable");
        assert_zero_ulp(label.c_str(), moe_post_baseline(in), *fused);
        assert_zero_ulp(label.c_str(), hc_post_stock(moe_sum_routed_shared_stock(in.down, in.shared),
                                                     in.residual, in.post, in.comb), *fused);
        std::printf("PASS %s 0 ULP\n", label.c_str());
    };
    for (const int dim : {4608, 5120}) {
        const int topk = dim == 4608 ? 8 : 6;
        for (const int rows : {1, 2, 4, 16, 32}) {
            check(make_moe_post_inputs(rows, dim, topk, 4, 21000u + rows),
                  "moe_sum_hc_post dim=" + std::to_string(dim) + " R=" + std::to_string(rows));
        }
    }

    constexpr int dim = 4608;
    constexpr int topk = 8;
    auto in = make_moe_post_inputs(1, dim, topk, 4, 22000u);
    const auto offset_view = [](const array& a, int offset, uint64_t seed) {
        const int size = static_cast<int>(a.size());
        auto buffer = random_input({size + offset}, mx::bfloat16, seed);
        mx::eval(buffer);
        return mx::reshape(mx::slice(buffer, {offset}, {size + offset}), a.shape());
    };
    for (const int offset : {1, 2, 3}) {
        in.down = offset_view(in.down, offset, 22011u);
        in.shared = offset_view(in.shared, offset, 22012u);
        in.residual = offset_view(in.residual, offset, 22013u);
        check(in, "moe_sum_hc_post lazy slice offset=" + std::to_string(2 * offset));
        mx::eval(in.down, in.shared, in.residual);
        const int64_t bytes = 2 * offset;
        if (in.down.offset() != bytes || in.shared.offset() != bytes || in.residual.offset() != bytes) {
            throw std::runtime_error("moe_sum_hc_post fixture lost its BF16 view offset");
        }
        check(in, "moe_sum_hc_post evaluated slice offset=" + std::to_string(bytes));
    }

    // The small term rounds away before cancellation. The shared term then lands on a BF16 midpoint.
    auto ordered = mx::reshape(array({0x1p24f, 1.0f, -0x1p24f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f}),
                               {1, topk, 1});
    in.down = mx::astype(mx::broadcast_to(ordered, {1, topk, dim}), mx::bfloat16);
    in.shared = mx::full({1, dim}, 0x1p-8f, mx::bfloat16);
    in.residual = mx::ones({1, 4, dim}, mx::bfloat16);
    in.post = mx::full({1, 4}, 1.5f, mx::float32);
    in.comb = mx::full({1, 4, 4}, 0x1p-10f, mx::float32);
    check(in, "moe_sum_hc_post ordered sum and BF16 midpoint");

    auto non_bf16 = in;
    non_bf16.residual = mx::astype(in.residual, mx::float32);
    if (moe_post_fused(make_moe_post_inputs(2, 513, topk, 4, 22020u)) ||
        moe_post_fused(make_moe_post_inputs(2, dim, topk, 3, 22030u)) ||
        moe_post_fused(non_bf16)) {
        throw std::runtime_error("moe_sum_hc_post accepted an unsupported input");
    }
    std::printf("PASS moe_sum_hc_post dimension, stream count and dtype fallback\n");
}

void test_moe_sum_hc_post_forward() {
    using namespace vf::dsv41;
    constexpr int dim = 4608;
    constexpr int experts = 8;
    constexpr int inner = 256;
    const std::string prefix = "layers.0.ffn";
    vf::Weights weights;
    const auto add = [&](const std::string& name, const mx::Shape& shape, int bits, uint64_t seed) {
        const auto quant = mx::quantize(random_input(shape, mx::bfloat16, seed), 64, bits, "affine");
        mx::eval(quant);
        weights.tensors.emplace(name + ".weight", quant[0]);
        weights.tensors.emplace(name + ".scales", quant[1]);
        weights.tensors.emplace(name + ".biases", quant[2]);
        weights.overrides[name] = {64, bits};
    };
    add(prefix + ".experts.w1", {experts, inner, dim}, 2, 23001u);
    add(prefix + ".experts.w3", {experts, inner, dim}, 2, 23002u);
    add(prefix + ".experts.w2", {experts, dim, inner}, 2, 23003u);
    add(prefix + ".shared_experts.w1", {inner, dim}, 4, 23004u);
    add(prefix + ".shared_experts.w3", {inner, dim}, 4, 23005u);
    add(prefix + ".shared_experts.w2", {dim, inner}, 4, 23006u);

    vf::precision::Context context{};
    context.plan = vf::precision::exact;  // Auto uses the exact plan on DeepSeek-V4.1.
    context.default_row_exact_qmv = true;
    vf::precision::Scope scope(context);
    Config cfg{};
    cfg.hidden_size = dim;
    cfg.moe_experts = experts;
    cfg.moe_topk = experts;
    for (const int rows : {1, 2, 4, 16, 32}) {
        auto in = make_moe_post_inputs(rows, dim, experts, 4, 23100u + rows);
        const GateSelection selection{
            mx::broadcast_to(mx::arange(experts, mx::uint32), {rows, experts}),
            mx::full({rows, experts}, 0.125f, mx::float32),
        };
        const auto calls_before = moe_fused::calls;
        auto baseline = moe_forward_routed(in.shared, selection, weights, prefix, cfg, true);
        const HcPostInput hc{in.residual, in.post, in.comb};
        auto fused = moe_forward_routed(in.shared, selection, weights, prefix, cfg, true, -1, nullptr,
                                        false, &hc);
        if (moe_fused::calls != calls_before + 2) {
            throw std::runtime_error("moe_sum_hc_post forward fixture missed project_routed");
        }
        const auto label = "moe_sum_hc_post forward R=" + std::to_string(rows);
        assert_zero_ulp(label.c_str(), hc_post(baseline, in.residual, in.post, in.comb), fused);
        std::printf("PASS %s 0 ULP\n", label.c_str());
    }
}

void run_parity_tests() {
    std::printf("Running 0-ULP parity tests for dsv41_shared_ffn...\n");

    // 1. Main width and bit-width matrix (W = 1 bypass, W = 2, 4, 7, 16, 32, 64; bits = 4, 8; limit = 7.0 and 0.0).
    for (int bits : {4, 8}) {
        const int k = 1024;
        const int n = 260;  // Non-power-of-two N.
        const int group = 64;
        auto w1 = make_quant_linear(n, k, group, bits, 1001u + bits);
        auto w3 = make_quant_linear(n, k, group, bits, 2001u + bits);

        // W = 1 stays on stock MLX qmv_fast.
        {
            auto x1 = make_distinct_lanes_bf16(1, k, 2900u + bits);
            auto bypassed = vf::dsv41::shared_ffn::project_w13_swiglu(
                x1, w1.w, w1.s, w1.b, w3.w, w3.s, w3.b, group, bits, 7.0f);
            if (bypassed) {
                throw std::runtime_error("W=1 must bypass fused shared_ffn kernel");
            }
        }

        for (int w : {2, 4, 7, 16, 32, 64}) {
            auto x = make_distinct_lanes_bf16(w, k, 3000u + w * 17 + bits);
            for (float lim : {7.0f, 0.0f}) {
                auto ref = run_stock_w13_swiglu(x, w1, w3, group, bits, lim);
                auto got = vf::dsv41::shared_ffn::project_w13_swiglu(
                    x, w1.w, w1.s, w1.b, w3.w, w3.s, w3.b, group, bits, lim);
                if (!got) {
                    throw std::runtime_error("project_w13_swiglu unexpectedly returned nullopt");
                }
                char buf[128];
                std::snprintf(buf, sizeof(buf), "b%d_g%d_W%d_lim%.1f", bits, group, w, lim);
                assert_zero_ulp(buf, ref, *got);

                // Also verify each row matches singleton M=1 MLX qmv_fast at 0 ULP.
                if (w <= 16) {
                    std::vector<array> single_rows;
                    single_rows.reserve(static_cast<size_t>(w));
                    for (int r = 0; r < w; ++r) {
                        auto xr = mx::slice(x, {r, 0}, {r + 1, k});
                        auto g1 = mx::quantized_matmul(xr, w1.w, w1.s, w1.b, true, group, bits);
                        auto u1 = mx::quantized_matmul(xr, w3.w, w3.s, w3.b, true, group, bits);
                        single_rows.push_back(vf::dsv41::swiglu_clamped_bf16(g1, u1, lim, mx::bfloat16));
                    }
                    auto ref_m1 = mx::concatenate(std::move(single_rows), 0);
                    std::snprintf(buf, sizeof(buf), "m1_b%d_g%d_W%d_lim%.1f", bits, group, w, lim);
                    assert_zero_ulp(buf, ref_m1, *got);
                }
            }
        }
    }

    // 2. Odd-offset sliced input (2-byte aligned device pointer) for packed_bfloat4 alignment safety.
    for (int bits : {4, 8}) {
        const int k = 512;
        const int n = 131;  // Odd N to exercise partial tail guard.
        const int group = 64;
        auto w1 = make_quant_linear(n, k, group, bits, 5001u + bits);
        auto w3 = make_quant_linear(n, k, group, bits, 6001u + bits);

        for (int w : {2, 4, 16}) {
            auto flat = mx::contiguous(mx::astype(
                mx::random::normal({w * k + 3}, mx::float32, 0.0f, 1.0f, mx::random::key(7000u + w + bits)),
                mx::bfloat16));
            mx::eval(flat);
            auto x_odd = mx::reshape(mx::slice(flat, {1}, {1 + w * k}), {w, k});
            auto ref = run_stock_w13_swiglu(x_odd, w1, w3, group, bits, 7.0f);
            auto got = vf::dsv41::shared_ffn::project_w13_swiglu(
                x_odd, w1.w, w1.s, w1.b, w3.w, w3.s, w3.b, group, bits, 7.0f);
            if (!got) {
                throw std::runtime_error("odd-offset slice returned nullopt");
            }
            char buf[128];
            std::snprintf(buf, sizeof(buf), "odd_offset_b%d_W%d", bits, w);
            assert_zero_ulp(buf, ref, *got);
        }
    }

    // 3. Group sizes 32 and 128 parity.
    for (int group : {32, 128}) {
        for (int bits : {4, 8}) {
            const int k = 512;
            const int n = 128;
            auto w1 = make_quant_linear(n, k, group, bits, 8001u + group + bits);
            auto w3 = make_quant_linear(n, k, group, bits, 9001u + group + bits);
            auto x = make_distinct_lanes_bf16(4, k, 9500u + group + bits);
            auto ref = run_stock_w13_swiglu(x, w1, w3, group, bits, 7.0f);
            auto got = vf::dsv41::shared_ffn::project_w13_swiglu(
                x, w1.w, w1.s, w1.b, w3.w, w3.s, w3.b, group, bits, 7.0f);
            if (!got) {
                throw std::runtime_error("group 32/128 returned nullopt");
            }
            char buf[128];
            std::snprintf(buf, sizeof(buf), "group%d_b%d_W4", group, bits);
            assert_zero_ulp(buf, ref, *got);
        }
    }

    // 4. Production shape N=2304, K=5120 at W=4, 16, 32 for 4-bit and 8-bit.
    for (int bits : {4, 8}) {
        auto w1 = make_quant_linear(2304, 5120, 64, bits, 11001u + bits);
        auto w3 = make_quant_linear(2304, 5120, 64, bits, 12001u + bits);
        for (int w : {4, 16, 32}) {
            auto x = make_distinct_lanes_bf16(w, 5120, 13000u + w + bits);
            auto ref = run_stock_w13_swiglu(x, w1, w3, 64, bits, 7.0f);
            auto got = vf::dsv41::shared_ffn::project_w13_swiglu(
                x, w1.w, w1.s, w1.b, w3.w, w3.s, w3.b, 64, bits, 7.0f);
            if (!got) {
                throw std::runtime_error("production shape returned nullopt");
            }
            char buf[128];
            std::snprintf(buf, sizeof(buf), "prod_b%d_W%d", bits, w);
            assert_zero_ulp(buf, ref, *got);
        }
    }

    // 5. Weights dispatch integration and use_verify_nax / W=1 bypass checks.
    {
        vf::Weights weights;
        auto w1 = make_quant_linear(128, 512, 64, 4, 14001u);
        auto w3 = make_quant_linear(128, 512, 64, 4, 14002u);
        const std::string sp = "layers.0.ffn.shared_experts";
        weights.tensors.emplace(sp + ".w1.weight", w1.w);
        weights.tensors.emplace(sp + ".w1.scales", w1.s);
        weights.tensors.emplace(sp + ".w1.biases", w1.b);
        weights.tensors.emplace(sp + ".w3.weight", w3.w);
        weights.tensors.emplace(sp + ".w3.scales", w3.s);
        weights.tensors.emplace(sp + ".w3.biases", w3.b);
        weights.overrides[sp + ".w1"] = {64, 4};
        weights.overrides[sp + ".w3"] = {64, 4};
        auto x = make_distinct_lanes_bf16(4, 512, 14003u);
        auto ref = run_stock_w13_swiglu(x, w1, w3, 64, 4, 7.0f);
        auto got = vf::dsv41::shared_ffn::project_shared_w13_swiglu(weights, x, sp, 7.0f, true, false);
        if (!got) {
            throw std::runtime_error("project_shared_w13_swiglu returned nullopt on supported weights");
        }
        assert_zero_ulp("weights_dispatch_b4_W4", ref, *got);
        if (vf::dsv41::shared_ffn::project_shared_w13_swiglu(weights, x, sp, 7.0f, true, true)) {
            throw std::runtime_error("project_shared_w13_swiglu must bypass when use_verify_nax is true");
        }
        auto x1 = make_distinct_lanes_bf16(1, 512, 14004u);
        if (vf::dsv41::shared_ffn::project_shared_w13_swiglu(weights, x1, sp, 7.0f, true, false)) {
            throw std::runtime_error("project_shared_w13_swiglu must bypass at W=1");
        }
        auto x2 = make_distinct_lanes_bf16(2, 512, 14005u);
        auto got2 = vf::dsv41::shared_ffn::project_shared_w13_swiglu(weights, x2, sp, 7.0f, true, false);
        if (!got2) {
            throw std::runtime_error("project_shared_w13_swiglu must dispatch 4-bit at W=2");
        }
        assert_zero_ulp("weights_dispatch_b4_W2", run_stock_w13_swiglu(x2, w1, w3, 64, 4, 7.0f), *got2);
        auto x3 = make_distinct_lanes_bf16(3, 512, 14006u);
        auto got3 = vf::dsv41::shared_ffn::project_shared_w13_swiglu(weights, x3, sp, 7.0f, true, false);
        if (!got3) {
            throw std::runtime_error("project_shared_w13_swiglu must dispatch 4-bit at W=3");
        }
        assert_zero_ulp("weights_dispatch_b4_W3", run_stock_w13_swiglu(x3, w1, w3, 64, 4, 7.0f), *got3);

        vf::Weights weights8;
        auto w1_8 = make_quant_linear(128, 512, 64, 8, 14011u);
        auto w3_8 = make_quant_linear(128, 512, 64, 8, 14012u);
        weights8.tensors.emplace(sp + ".w1.weight", w1_8.w);
        weights8.tensors.emplace(sp + ".w1.scales", w1_8.s);
        weights8.tensors.emplace(sp + ".w1.biases", w1_8.b);
        weights8.tensors.emplace(sp + ".w3.weight", w3_8.w);
        weights8.tensors.emplace(sp + ".w3.scales", w3_8.s);
        weights8.tensors.emplace(sp + ".w3.biases", w3_8.b);
        weights8.overrides[sp + ".w1"] = {64, 8};
        weights8.overrides[sp + ".w3"] = {64, 8};
        if (vf::dsv41::shared_ffn::project_shared_w13_swiglu(weights8, x1, sp, 7.0f, true, false)) {
            throw std::runtime_error("project_shared_w13_swiglu must bypass 8-bit at W=1");
        }
        auto got8_2 = vf::dsv41::shared_ffn::project_shared_w13_swiglu(weights8, x2, sp, 7.0f, true, false);
        if (!got8_2) {
            throw std::runtime_error("project_shared_w13_swiglu must dispatch 8-bit at W=2");
        }
        assert_zero_ulp("weights_dispatch_b8_W2", run_stock_w13_swiglu(x2, w1_8, w3_8, 64, 8, 7.0f), *got8_2);
        if (vf::dsv41::shared_ffn::project_shared_w13_swiglu(weights8, x3, sp, 7.0f, true, false)) {
            throw std::runtime_error("project_shared_w13_swiglu must bypass 8-bit at W=3");
        }
    }

    // 6. Small scale/bias tensor (N=1, K=512, GS=128 -> 4 elements, bound to constant address space).
    for (int bits : {4, 8}) {
        const int n = 1;
        const int k = 512;
        const int group = 128;
        auto w1 = make_quant_linear(n, k, group, bits, 15001u + bits);
        auto w3 = make_quant_linear(n, k, group, bits, 15101u + bits);
        auto x = make_distinct_lanes_bf16(4, k, 15201u + bits);
        auto ref = run_stock_w13_swiglu(x, w1, w3, group, bits, 7.0f);
        auto got = vf::dsv41::shared_ffn::project_w13_swiglu(
            x, w1.w, w1.s, w1.b, w3.w, w3.s, w3.b, group, bits, 7.0f);
        if (!got) {
            throw std::runtime_error("small constant-address-space scale/bias case returned nullopt");
        }
        char buf[128];
        std::snprintf(buf, sizeof(buf), "const_addr_N1_K512_g128_b%d", bits);
        assert_zero_ulp(buf, ref, *got);
    }

    // 7. End-to-end moe_forward_routed check toggling VESPERFORGE_DSV41_SHARED_FFN_FUSED=0/1.
    for (int bits : {4, 8}) {
        vf::precision::Context ctx{};
        ctx.phase = vf::precision::Phase::decode;
        ctx.default_row_exact_qmv = true;
        vf::precision::Scope scope(ctx);

        const int w = 4;
        const int dim = 512;
        const int inner = 128;
        const int experts = 4;
        const int topk = 2;
        vf::Weights weights;
        const std::string fp = "layers.0.ffn";
        const std::string ep = fp + ".experts";
        const std::string sp = fp + ".shared_experts";

        weights.tensors.emplace(ep + ".w1.weight", mx::contiguous(mx::astype(
            mx::random::normal({experts, inner, dim}, mx::float32, 0.0f, 0.05f, mx::random::key(16001u + bits)),
            mx::bfloat16)));
        weights.tensors.emplace(ep + ".w3.weight", mx::contiguous(mx::astype(
            mx::random::normal({experts, inner, dim}, mx::float32, 0.0f, 0.05f, mx::random::key(16002u + bits)),
            mx::bfloat16)));
        weights.tensors.emplace(ep + ".w2.weight", mx::contiguous(mx::astype(
            mx::random::normal({experts, dim, inner}, mx::float32, 0.0f, 0.05f, mx::random::key(16003u + bits)),
            mx::bfloat16)));

        auto sw1 = make_quant_linear(inner, dim, 64, bits, 16101u + bits);
        auto sw3 = make_quant_linear(inner, dim, 64, bits, 16102u + bits);
        auto sw2 = make_quant_linear(dim, inner, 64, bits, 16103u + bits);
        weights.tensors.emplace(sp + ".w1.weight", sw1.w);
        weights.tensors.emplace(sp + ".w1.scales", sw1.s);
        weights.tensors.emplace(sp + ".w1.biases", sw1.b);
        weights.tensors.emplace(sp + ".w3.weight", sw3.w);
        weights.tensors.emplace(sp + ".w3.scales", sw3.s);
        weights.tensors.emplace(sp + ".w3.biases", sw3.b);
        weights.tensors.emplace(sp + ".w2.weight", sw2.w);
        weights.tensors.emplace(sp + ".w2.scales", sw2.s);
        weights.tensors.emplace(sp + ".w2.biases", sw2.b);
        weights.overrides[sp + ".w1"] = {64, bits};
        weights.overrides[sp + ".w3"] = {64, bits};
        weights.overrides[sp + ".w2"] = {64, bits};

        vf::dsv41::Config cfg{};
        cfg.swiglu_limit = 7.0f;
        cfg.moe_experts = experts;

        auto x = make_distinct_lanes_bf16(w, dim, 16201u + bits);
        const std::vector<uint32_t> idx_data = {0, 2, 1, 3, 0, 1, 2, 3};
        const std::vector<float> wt_data = {0.6f, 0.4f, 0.7f, 0.3f, 0.5f, 0.5f, 0.25f, 0.75f};
        vf::dsv41::GateSelection sel{
            mx::array(idx_data.data(), {w, topk}, mx::uint32),
            mx::array(wt_data.data(), {w, topk}, mx::float32),
        };

        setenv("VESPERFORGE_DSV41_SHARED_FFN_FUSED", "0", 1);
        const uint64_t calls_before_off = vf::dsv41::shared_ffn::calls;
        auto ref = vf::dsv41::moe_forward_routed(x, sel, weights, fp, cfg, true);
        mx::eval(ref);
        if (vf::dsv41::shared_ffn::calls != calls_before_off) {
            throw std::runtime_error("moe_forward_routed hit fused shared_ffn when disabled");
        }

        setenv("VESPERFORGE_DSV41_SHARED_FFN_FUSED", "1", 1);
        const uint64_t calls_before_on = vf::dsv41::shared_ffn::calls;
        auto got = vf::dsv41::moe_forward_routed(x, sel, weights, fp, cfg, true);
        mx::eval(got);
        unsetenv("VESPERFORGE_DSV41_SHARED_FFN_FUSED");
        if (vf::dsv41::shared_ffn::calls != calls_before_on + 1) {
            throw std::runtime_error("moe_forward_routed did not hit fused shared_ffn when enabled");
        }
        char buf[128];
        std::snprintf(buf, sizeof(buf), "moe_forward_routed_e2e_b%d_W%d", bits, w);
        assert_zero_ulp(buf, ref, got);
    }

    std::printf("PASS all 0-ULP parity tests (calls=%llu)\n",
                static_cast<unsigned long long>(vf::dsv41::shared_ffn::calls));
}

constexpr int kSharedK = 5120;
constexpr int kSharedN = 2304;
const std::string kSharedPrefix = "shared_experts";

vf::Weights make_packed_shared(int bits, vf::QuantMode mode, uint64_t seed, int affine_group = 64) {
    const bool mxfp4 = mode == vf::QuantMode::mxfp4;
    const int group = mxfp4 ? 32 : affine_group;
    vf::Weights weights;
    for (const std::string& key : {kSharedPrefix + ".w1", kSharedPrefix + ".w3"}) {
        auto wf = random_input({kSharedN, kSharedK}, mx::bfloat16, seed++) * array(0.05f, mx::bfloat16);
        auto q = mx::quantize(wf, group, bits, mxfp4 ? "mxfp4" : "affine");
        mx::eval(q);
        weights.tensors.emplace(key + ".weight", q[0]);
        weights.tensors.emplace(key + ".scales", q[1]);
        if (!mxfp4) weights.tensors.emplace(key + ".biases", q[2]);
        weights.overrides[key] = {group, bits};
        weights.modes[key] = mode;
    }
    return weights;
}

array stock_packed_shared(const vf::Weights& weights, const array& x, float limit) {
    return vf::dsv41::swiglu_clamped_bf16(
        vf::dsv41::decode_linear(weights, x, kSharedPrefix + ".w1", true),
        vf::dsv41::decode_linear(weights, x, kSharedPrefix + ".w3", true), limit, mx::bfloat16);
}

array slice_with_four_byte_offset(const array& a) {
    const int start = static_cast<int>(4 / a.itemsize());
    const int size = static_cast<int>(a.size());
    auto backing = mx::concatenate({mx::zeros({start}, a.dtype()), mx::reshape(a, {size})});
    auto view = mx::reshape(mx::slice(backing, {start}, {start + size}), a.shape());
    mx::eval(view);
    if (view.offset() != 4 || view.size() < 8 || !view.flags().row_contiguous) {
        throw std::runtime_error("packed shared FFN fixture lost its device buffer view");
    }
    return view;
}

void test_packed_shared_dispatch() {
    vf::precision::Context ctx{};
    ctx.phase = vf::precision::Phase::decode;
    ctx.default_row_exact_qmv = true;
    vf::precision::Scope scope(ctx);
    constexpr float limit = 7.0f;
    // Keep the prior dispatch matrix as a separate expectation, including static rows.
    const struct {
        int bits;
        int group;
        std::vector<int> existing_widths;
        int first_candidate;
        std::vector<int> rejected_widths;
        int wide_first = 0;
        int wide_last = 0;
    } formats[] = {
        {2, 32, {4, 6, 8, 12, 16, 24, 32}, 4, {37, 38, 40, 43, 44, 47, 58, 63}, 65, 256},
        {2, 64, {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 24, 32, 48, 64}, 18, {44, 46, 57, 58, 63}, 65, 256},
        {2, 128, {4, 6, 8, 12, 16, 24, 32}, 4, {38, 39, 40, 46, 50, 53, 54, 58, 61, 64}, 65, 256},
        {3, 32, {4, 6, 8, 12, 16, 24, 32}, 4, {34, 37}, 65, 256},
        {3, 64, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 24, 32, 48, 64}, 18, {45, 63}, 65, 256},
        {3, 128, {4, 6, 8, 12, 16, 24, 32}, 4, {52, 56, 59, 62, 63}, 65, 256},
        {4, 32, {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 24, 32, 48, 64}, 18, {}, 65, 256},
        {5, 32, {4, 6, 8, 12, 16, 24, 32}, 4, {47, 48, 49, 59}, 65, 256},
        {5, 64, {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 24, 32, 48, 64}, 18, {34}, 65, 256},
        {5, 128, {4, 6, 8, 12, 16, 24, 32}, 4, {27, 44, 49, 62}, 65, 256},
        {6, 32, {4, 6, 8, 12, 16, 24, 32}, 4, {33, 54}, 65, 256},
        {6, 64, {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 24, 32, 48, 64}, 18, {}, 65, 256},
        {6, 128, {6, 8, 16, 24, 32}, 4, {4}, 65, 256},
    };
    constexpr int wide_samples[] = {65, 80, 96, 112, 128, 129, 160, 192, 224, 256};
    for (const auto& [bits, group, existing_widths, first_candidate, rejected_widths,
                      wide_first, wide_last] : formats) {
        const auto mode = bits == 4 ? vf::QuantMode::mxfp4 : vf::QuantMode::affine;
        auto weights = make_packed_shared(bits, mode, 58000 + bits, group);
        size_t weight_bytes = 0;
        for (auto& [key, tensor] : weights.tensors) {
            weight_bytes += tensor.nbytes();
            tensor = slice_with_four_byte_offset(tensor);
        }
        bool wide_pipeline_built = false;
        for (int rows = 1; rows <= 257; ++rows) {
            const auto dispatch = [&](const array& x, bool verify_nax = false) {
                return vf::dsv41::shared_ffn::project_shared_w13_swiglu(
                    weights, x, kSharedPrefix, limit, true, verify_nax);
            };
            const bool existing = std::find(existing_widths.begin(), existing_widths.end(), rows) !=
                existing_widths.end();
            const bool added = rows >= first_candidate && rows <= 64 &&
                std::find(rejected_widths.begin(), rejected_widths.end(), rows) == rejected_widths.end();
            const bool wide = rows >= wide_first && rows <= wide_last;
            const bool expected = existing || added || wide;
            const auto label = "packed shared FFN bits=" + std::to_string(bits) + " g=" +
                std::to_string(group) + " W=" + std::to_string(rows);
            if (!expected) {
                const auto x = mx::zeros({rows, kSharedK}, mx::bfloat16);
                if (dispatch(x)) throw std::runtime_error(label + " unexpectedly fused");
                continue;
            }
            if (wide && std::find(std::begin(wide_samples), std::end(wide_samples), rows) ==
                std::end(wide_samples)) {
                const auto x = mx::zeros({rows, kSharedK}, mx::bfloat16);
                if (!dispatch(x)) throw std::runtime_error(label + " did not fuse");
                continue;
            }
            const auto x = make_distinct_lanes_bf16(rows, kSharedK, 30000 + rows);
            const auto view = slice_with_four_byte_offset(x);
            const auto before = vf::dsv41::shared_ffn::calls;
            auto fused = dispatch(view);
            if (fused.has_value() != expected || vf::dsv41::shared_ffn::calls != before + expected) {
                throw std::runtime_error(label + " dispatch mismatch");
            }
            if (!fused) continue;
            pipeline_counter::take();
            mx::eval(*fused);
            const auto built = pipeline_counter::take();
            const std::string name = bits == 4 ? "vf_dsv41_shared_ffn_mxfp4" :
                "vf_dsv41_shared_ffn_b" + std::to_string(bits);
            const auto builds = std::count_if(built.begin(), built.end(), [&](const std::string& kernel) {
                return kernel.find(name) != std::string::npos;
            });
            if (rows >= 4) {
                if ((wide_pipeline_built && builds != 0) || (!wide_pipeline_built && builds == 0)) {
                    throw std::runtime_error(label + " wide Metal pipeline reuse mismatch");
                }
                wide_pipeline_built = true;
            } else if (builds == 0) {
                throw std::runtime_error(label + " missing Metal pipeline creation");
            }
            auto stock = stock_packed_shared(weights, view, limit);
            assert_zero_ulp(label.c_str(), stock, slice_with_four_byte_offset(*fused));
            if (stock.nbytes() != fused->nbytes()) {
                throw std::runtime_error(label + " changed output bytes");
            }

            if (dispatch(view, true)) throw std::runtime_error(label + " fused NAX control");
            setenv("VESPERFORGE_DSV41_SHARED_FFN_FUSED", "0", 1);
            const bool fused_disabled = dispatch(view).has_value();
            unsetenv("VESPERFORGE_DSV41_SHARED_FFN_FUSED");
            mx::set_default_device(mx::Device::cpu);
            const bool fused_cpu = dispatch(view).has_value();
            mx::set_default_device(mx::Device::gpu);
            if (fused_disabled || fused_cpu) throw std::runtime_error(label + " bypass mismatch");

            for (const float special : {std::numeric_limits<float>::quiet_NaN(),
                                        std::numeric_limits<float>::infinity(),
                                        -std::numeric_limits<float>::infinity()}) {
                const auto poisoned = mx::concatenate({
                    mx::full({1, kSharedK}, array(special), mx::bfloat16),
                    mx::slice(view, {1, 0}, {rows, kSharedK})}, 0);
                mx::eval(poisoned);
                pipeline_counter::take();
                auto with_poison = dispatch(poisoned);
                if (!with_poison) throw std::runtime_error(label + " rejected nonfinite test input");
                mx::eval(*with_poison);
                if (!pipeline_counter::take().empty()) {
                    throw std::runtime_error(label + " rebuilt a warmed pipeline");
                }
                assert_zero_ulp(label.c_str(), stock_packed_shared(weights, poisoned, limit), *with_poison);
                if (rows > 1) {
                    assert_zero_ulp(label.c_str(), mx::slice(*fused, {1, 0}, {rows, kSharedN}),
                                    mx::slice(*with_poison, {1, 0}, {rows, kSharedN}));
                }
            }
        }
        size_t final_weight_bytes = 0;
        for (const auto& [key, tensor] : weights.tensors) {
            final_weight_bytes += tensor.nbytes();
        }
        if (weight_bytes != final_weight_bytes) {
            throw std::runtime_error("packed shared FFN changed weight bytes");
        }
    }
    std::puts("PASS packed shared FFN dispatch, four-byte views, nonfinite isolation and pipeline reuse");
}

template<int Bits>
void run_packed_abba() {
    constexpr bool mxfp4 = Bits == 4;
    constexpr int k = kSharedK;
    constexpr float limit = 7.0f;
    vf::precision::Context ctx{};
    ctx.phase = vf::precision::Phase::decode;
    ctx.default_row_exact_qmv = true;
    vf::precision::Scope scope(ctx);
    std::vector<vf::Weights> layers;
    layers.reserve(61);
    for (size_t l = 0; l < 61; ++l) {
        layers.push_back(make_packed_shared(Bits, mxfp4 ? vf::QuantMode::mxfp4 : vf::QuantMode::affine,
                                           123000 + 2 * l));
    }
    mx::synchronize();
    for (int rows : {1, 2, 3, 4, 8, 12, 16}) {
        const auto x = make_distinct_lanes_bf16(rows, k, 4481 + rows);
        mx::eval(x);
        auto stock = [&] {
            std::vector<array> out;
            for (const auto& w : layers) {
                out.push_back(stock_packed_shared(w, x, limit));
            }
            return out;
        };
        auto fused = [&] {
            std::vector<array> out;
            for (const auto& w : layers) {
                const auto g = kSharedPrefix + ".w1", u = kSharedPrefix + ".w3";
                out.push_back(vf::dsv41::shared_ffn::detail::launch_packed<Bits>(
                    x, w.get(g + ".weight"), w.get(g + ".scales"), w.biases(g),
                    w.get(u + ".weight"), w.get(u + ".scales"), w.biases(u), limit));
            }
            return out;
        };
        size_t peak_stock, mismatches = 0;
        long long nbytes_delta = 0;
        int max_ulp = 0;
        {
            mx::reset_peak_memory();
            auto a = stock();
            mx::eval(a);
            mx::synchronize();
            peak_stock = mx::get_peak_memory();
            auto b = fused();
            mx::eval(b);
            for (size_t l = 0; l < a.size(); ++l) {
                const auto diff = compare_bf16_exact(a[l], b[l]);
                mismatches += diff.count;
                nbytes_delta += static_cast<long long>(b[l].nbytes()) - static_cast<long long>(a[l].nbytes());
                max_ulp = std::max(max_ulp, diff.max_ulp);
            }
        }
        mx::synchronize();
        mx::reset_peak_memory();
        mx::eval(fused());
        mx::synchronize();
        const size_t peak_fused = mx::get_peak_memory();
        std::printf("format=%s bits=%d rows=%d mismatches=%zu max_ulp=%d stock_peak=%zu fused_peak=%zu delta_peak=%lld nbytes_delta=%lld\n",
                    mxfp4 ? "mxfp4" : "affine", Bits, rows, mismatches, max_ulp, peak_stock, peak_fused,
                    static_cast<long long>(peak_fused) - static_cast<long long>(peak_stock), nbytes_delta);
        int ab = 0, ba = 0;
        for (int rep = 0; rep < 8; ++rep) {
            const double a0 = bench_40l_ms(stock, 0, 1);
            const double b0 = bench_40l_ms(fused, 0, 1);
            const double b1 = bench_40l_ms(fused, 0, 1);
            const double a1 = bench_40l_ms(stock, 0, 1);
            ab += b0 > 0 && b0 < a0;
            ba += b1 > 0 && b1 < a1;
            std::printf("  rep=%d stock_AB=%.6f fused_AB=%.6f fused_BA=%.6f stock_BA=%.6f ms\n",
                        rep + 1, a0, b0, b1, a1);
        }
        std::printf("  wins AB=%d/8 BA=%d/8\n", ab, ba);
        std::fflush(stdout);
    }
}

void run_bench_ab() {
    vf::precision::Context ctx{};
    ctx.phase = vf::precision::Phase::decode;
    ctx.default_row_exact_qmv = true;
    vf::precision::Scope scope(ctx);

    constexpr int kLayers = 40;
    constexpr int kN = 2304;
    constexpr int kK = 5120;
    constexpr int kGroup = 64;
    constexpr float kLimit = 7.0f;
    std::printf("40-layer cold DRAM AB/BA benchmark vs production row_exact_qmv: N=%d K=%d g%d (row_exact_qmv_enabled=%d)\n",
                kN, kK, kGroup, vf::row_exact_qmv::enabled() ? 1 : 0);
    std::printf("%-4s %-3s %-10s %10s %10s %10s %10s %9s %10s\n",
                "bits", "W", "scope", "stock_AB", "fused_AB", "fused_BA", "stock_BA", "gain_%", "reqmv_hits");

    for (int bits : {4, 8}) {
        std::vector<SharedLayer> layers;
        layers.reserve(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            const uint64_t base = static_cast<uint64_t>(bits) * 300000u + static_cast<uint64_t>(l) * 10u;
            layers.push_back({
                make_quant_linear(kN, kK, kGroup, bits, base + 1),
                make_quant_linear(kN, kK, kGroup, bits, base + 2),
                make_quant_linear(kK, kN, kGroup, bits, base + 3),
            });
        }
        mx::synchronize();

        for (int w : {2, 4, 16, 32}) {
            auto x = make_distinct_lanes_bf16(w, kK, 500u + w + bits);
            mx::eval(x);

            auto run_abba = [&](const char* scope_name,
                                const std::function<std::vector<array>()>& stock_fn,
                                const std::function<std::vector<array>()>& fused_fn) {
                const uint64_t hits_before = vf::row_exact_qmv::calls[w];
                const double s_ab = bench_40l_ms(stock_fn, 3, 13);
                const uint64_t hits_after_stock = vf::row_exact_qmv::calls[w];
                const uint64_t reqmv_hits = hits_after_stock - hits_before;
                if (reqmv_hits == 0) {
                    std::fprintf(stderr, "FAIL: baseline did not hit row_exact_qmv for W=%d\n", w);
                    std::exit(1);
                }
                const double f_ab = bench_40l_ms(fused_fn, 3, 13);
                const double f_ba = bench_40l_ms(fused_fn, 3, 13);
                const double s_ba = bench_40l_ms(stock_fn, 3, 13);
                const double s_avg = 0.5 * (s_ab + s_ba);
                const double f_avg = 0.5 * (f_ab + f_ba);
                const double gain_pct = (s_avg - f_avg) / s_avg * 100.0;
                std::printf("%-4d %-3d %-10s %10.3f %10.3f %10.3f %10.3f %+8.2f%% %10llu\n",
                            bits, w, scope_name, s_ab, f_ab, f_ba, s_ba, gain_pct,
                            static_cast<unsigned long long>(reqmv_hits));
                std::fflush(stdout);
            };

            run_abba("w13+swi",
                [&]() {
                    std::vector<array> outs;
                    outs.reserve(kLayers);
                    for (int l = 0; l < kLayers; ++l) {
                        outs.push_back(run_stock_w13_swiglu(x, layers[l].w1, layers[l].w3, kGroup, bits, kLimit));
                    }
                    return outs;
                },
                [&]() {
                    std::vector<array> outs;
                    outs.reserve(kLayers);
                    for (int l = 0; l < kLayers; ++l) {
                        outs.push_back(*vf::dsv41::shared_ffn::project_w13_swiglu(
                            x, layers[l].w1.w, layers[l].w1.s, layers[l].w1.b,
                            layers[l].w3.w, layers[l].w3.s, layers[l].w3.b,
                            kGroup, bits, kLimit));
                    }
                    return outs;
                });

            run_abba("full_sh",
                [&]() {
                    std::vector<array> outs;
                    outs.reserve(kLayers);
                    for (int l = 0; l < kLayers; ++l) {
                        auto act = run_stock_w13_swiglu(x, layers[l].w1, layers[l].w3, kGroup, bits, kLimit);
                        outs.push_back(run_linear_mode(act, layers[l].w2, kGroup, bits, true));
                    }
                    return outs;
                },
                [&]() {
                    std::vector<array> outs;
                    outs.reserve(kLayers);
                    for (int l = 0; l < kLayers; ++l) {
                        auto act = *vf::dsv41::shared_ffn::project_w13_swiglu(
                            x, layers[l].w1.w, layers[l].w1.s, layers[l].w1.b,
                            layers[l].w3.w, layers[l].w3.s, layers[l].w3.b,
                            kGroup, bits, kLimit);
                        outs.push_back(run_linear_mode(act, layers[l].w2, kGroup, bits, true));
                    }
                    return outs;
                });
        }

        layers.clear();
        mx::synchronize();
        mx::clear_cache();
    }
}

void run_bench_moe_sum_hc_post() {
    constexpr int layers = 40;
    constexpr int scrub_words = 128 * 1024 * 1024 / sizeof(uint32_t);
    auto scrub = mx::arange(scrub_words, mx::uint32);
    mx::eval(scrub);
    // Evict cache lines outside the timed interval, including at R=1 where all layer inputs can fit.
    const auto evict_cache = [&] { mx::eval(mx::sum(scrub)); };
    std::printf("40-layer cold-input GPU medians (ms), 13 samples per leg, 128 MiB cache sweep\n");
    std::printf("dim topk R stock_AB fused_AB fused_BA stock_BA saved_ms gain_pct\n");
    for (const int dim : {4608, 5120}) {
        const int topk = dim == 4608 ? 8 : 6;
        for (const int rows : {1, 4, 16, 32}) {
            std::vector<MoePostInputs> inputs;
            inputs.reserve(layers);
            for (int layer = 0; layer < layers; ++layer) {
                inputs.push_back(make_moe_post_inputs(rows, dim, topk, 4, 24000u + 10u * layer));
            }
            const auto run = [&](bool fuse) {
                std::vector<array> outputs;
                outputs.reserve(layers);
                for (const auto& in : inputs) {
                    outputs.push_back(fuse ? moe_post_fused(in).value() : moe_post_baseline(in));
                }
                return outputs;
            };
            const auto stock = [&] { return run(false); };
            const auto fused = [&] { return run(true); };
            const double stock_ab = bench_40l_ms(stock, 3, 13, evict_cache);
            const double fused_ab = bench_40l_ms(fused, 3, 13, evict_cache);
            const double fused_ba = bench_40l_ms(fused, 3, 13, evict_cache);
            const double stock_ba = bench_40l_ms(stock, 3, 13, evict_cache);
            if (std::min({stock_ab, fused_ab, fused_ba, stock_ba}) <= 0.0) {
                throw std::runtime_error("40-layer MoE benchmark did not record valid GPU timings");
            }
            const double stock_avg = (stock_ab + stock_ba) * 0.5;
            const double saved = stock_avg - (fused_ab + fused_ba) * 0.5;
            std::printf("%d %d %d %.6f %.6f %.6f %.6f %+.6f %+.2f%%\n",
                        dim, topk, rows, stock_ab, fused_ab, fused_ba, stock_ba,
                        saved, 100.0 * saved / stock_avg);
            std::fflush(stdout);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    mx::set_default_device(mx::Device::gpu);
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--packed-2") { run_packed_abba<2>(); return 0; }
        if (arg == "--packed-3") { run_packed_abba<3>(); return 0; }
        if (arg == "--packed-4") { run_packed_abba<4>(); return 0; }
        if (arg == "--packed-5") { run_packed_abba<5>(); return 0; }
        if (arg == "--packed-6") { run_packed_abba<6>(); return 0; }
        if (arg == "--bench-ab") {
            run_bench_ab();
            return 0;
        }
        if (std::string_view(argv[i]) == "--bench-moe-sum-hc-post") {
            run_bench_moe_sum_hc_post();
            return 0;
        }
    }
    pipeline_counter::install();
    test_packed_shared_dispatch();
    run_parity_tests();
    test_moe_sum_hc_post_zero_ulp();
    test_moe_sum_hc_post_forward();
    return 0;
}
