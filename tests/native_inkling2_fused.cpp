// Standalone Metal parity and ABBA microbenchmarks for the Inkling 2 fused kernels.
// clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_inkling2_fused.cpp \
//   -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_inkling2_fused
// /tmp/native_inkling2_fused [--bench]

#include "inkling2_moe.hpp"

#include <mlx/config.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace vf::inkling2;

void check(bool okay, const char* message) {
    if (!okay) throw std::runtime_error(message);
}

Array sample(const mx::Shape& shape, uint64_t seed, mx::Dtype dtype = mx::bfloat16) {
    return mx::random::uniform(-0.25f, 0.25f, shape, dtype, mx::random::key(seed));
}

bool bits_equal(const Array& a, const Array& b) {
    if (a.dtype() != b.dtype() || a.shape() != b.shape()) return false;
    const auto word = a.dtype().size() == 2 ? mx::uint16 : mx::uint32;
    auto equal = mx::array_equal(mx::view(a, word), mx::view(b, word));
    mx::eval(equal);
    return equal.item<bool>();
}

float max_error(const Array& actual, const Array& expected) {
    auto e = mx::max(mx::abs(mx::astype(actual, mx::float32) - mx::astype(expected, mx::float32)));
    mx::eval(e);
    return e.item<float>();
}

Array block_reference(const std::vector<Array>& blocks, const Array& query, float eps) {
    auto normalized = unweighted_rms_norm_f32(mx::stack(blocks, 1), eps);
    const int width = normalized.shape(2);
    auto q = mx::reshape(query, {-1, width});
    auto scores = mx::matmul(normalized, mx::transpose(q)) / Array(std::sqrt(float(width)));
    auto out = mx::matmul(mx::transpose(mx::softmax(scores, 1), {0, 2, 1}), normalized);
    return query.ndim() == 1 ? mx::squeeze(out, 1) : out;
}

Array reduce_reference(const Array& sorted, const Array& order, const Array& weights,
                       const Array& experts, const std::optional<Array>& alpha) {
    const int rows = weights.shape(0), topk = weights.shape(1);
    auto inverse = mx::argsort(order);
    auto grouped = mx::reshape(mx::take(mx::squeeze(sorted, 1), inverse, 0), {rows, topk, sorted.shape(2)});
    auto scales = alpha ? weights * mx::take(*alpha, experts, 0) : weights;
    return mx::astype(mx::sum(mx::astype(grouped, mx::float32) * mx::expand_dims(scales, -1), 1), mx::bfloat16);
}

void test_pack() {
    for (bool shared : {false, true}) {
        Inkling2AttentionWeights w;
        w.wq_du = sample({64, 96}, 40);
        w.wr_du = sample({16, 96}, 41);
        w.gate_attn = sample({64, 96}, 42);
        w.attn_sink_proj = sample({2, 96}, 43);
        w.wk_dv = sample({32, 96}, 44);
        w.wv_dv = sample({32, 96}, 45);
        const auto clean = w;
        const auto bytes = w.nbytes();
        w.pack(shared);
        mx::eval({w.wq_du, w.wr_du, w.wk_dv, w.wv_dv});
        check(w.nbytes() == bytes && w.packed_kv == shared, "packing changed weight bytes or the KV layout");
        check(bits_equal(w.wq_du, clean.wq_du) && bits_equal(w.wr_du, clean.wr_du) &&
              bits_equal(w.wk_dv, clean.wk_dv) && bits_equal(w.wv_dv, clean.wv_dv),
              "packing changed weights");
        const auto* p = w.packed_q_projection->data<uint16_t>();
        check(w.wq_du.data<uint16_t>() == p && w.wr_du.data<uint16_t>() == p + 64 * 96,
              "packed weights did not share storage");
        if (shared) check(w.wk_dv.data<uint16_t>() == p + 146 * 96, "packed KV did not share storage");
    }
    auto cfg = Inkling2Config::mini_synthetic();
    cfg.has_mtp = false;
    Inkling2Model model(cfg);
    auto& attn = model.layers.front().attn;
    attn.wq_du = sample({64, 96}, 141);
    attn.wr_du = sample({16, 96}, 142);
    attn.gate_attn = sample({64, 96}, 143);
    attn.attn_sink_proj = sample({2, 96}, 144);
    attn.wk_dv = sample({32, 96}, 145);
    attn.wv_dv = sample({32, 96}, 146);
    auto& core = model.layers[cfg.core_start].attn;
    core = attn;
    const auto total = model.weight_bytes();
    model.prepare_derived_weights();
    check(model.weight_bytes() == total && core.packed_kv, "packing the core changed weight accounting");
    auto core_q = mx::slice(*core.packed_q_projection, {0, 0}, {146, 96});
    mx::eval({core_q, core.wk_dv, core.wv_dv});
    check(core_q.flags().row_contiguous && core.wk_dv.flags().row_contiguous && core.wv_dv.flags().row_contiguous,
          "message-controlled projections must use contiguous rows of the packed weights");
    model.prepare_derived_weights();
    check(model.weight_bytes() == total, "preparing a packed model changed its weight accounting");
    MessageControllerWeights w;
    w.down_weight = sample({16, 128}, 47);
    w.forget_weight = sample({64, 16}, 48);
    w.gain_weight = sample({64, 16}, 49);
    const auto bytes = w.nbytes();
    const auto before = w;
    w.pack();
    mx::eval({w.forget_weight, w.gain_weight});
    check(w.nbytes() == bytes && bits_equal(before.forget_weight, w.forget_weight) &&
          bits_equal(before.gain_weight, w.gain_weight), "packed controller changed its weights");
    check(w.gain_weight.data<uint16_t>() == w.forget_gain->data<uint16_t>() + 64 * 16,
          "packed controller did not share storage");
}

void test_residual_and_norm() {
    constexpr int rows = 10, d = 2304;
    std::vector<Array> blocks;
    for (int i = 0; i < 6; ++i) blocks.push_back(sample({rows, d}, 50 + i, mx::float32));
    float error = 0.0f;
    for (int n : {1, 4, 6}) {
        std::vector<Array> active(blocks.begin(), blocks.begin() + n);
        for (int nq : {1, 3, 4}) {
            auto q = sample(nq == 1 ? mx::Shape{d} : mx::Shape{nq, d}, 61 + nq, mx::float32);
            auto fused = block_attn_res_metal(active, q, 1e-6f);
            error = std::max(error, max_error(fused, block_reference(active, q, 1e-6f)));
            for (int row = 0; row < rows; ++row) {
                std::vector<Array> one;
                for (const auto& b : active) one.push_back(mx::slice(b, {row, 0}, {row + 1, d}));
                auto fused_row = mx::split(fused, rows, 0)[row];
                check(bits_equal(fused_row, block_attn_res_metal(one, q, 1e-6f)), "residual depends on batch width");
            }
        }
    }
    check(error < 1e-4f, "residual tolerance exceeded");
    auto w = sample({d}, 66);
    auto fast = rms_norm_v2(blocks[0], w, 1e-6f);
    auto slow = rms_norm(blocks[0], w, 1e-6f);
    auto delta = mx::astype(fast, mx::float32) - mx::astype(slow, mx::float32);
    auto norm = mx::sqrt(mx::sum(delta * delta) / mx::sum(mx::square(mx::astype(slow, mx::float32))));
    mx::eval(norm);
    check(norm.item<float>() < 1e-4f, "RMSNorm relative L2 tolerance exceeded");
    std::cout << std::scientific << "residual_max_abs=" << error
              << " rms_norm_relative_l2=" << norm.item<float>() << std::fixed << "\n";
}

void test_prep_and_sconv() {
    auto cfg = Inkling2Config::mini_synthetic();
    cfg.qk_l2_clip_threshold = 0.6f;
    cfg.rel_l2_clip_threshold = 0.3f;
    constexpr int rows = 13;
    const int nq = cfg.num_attention_heads, nkv = cfg.num_key_value_heads;
    const int hd = cfg.head_dim, dr = cfg.d_rel;
    auto q = sample({rows, nq * hd}, 71);
    auto k = sample({rows, nkv * hd}, 72);
    auto v = sample({rows, nkv * hd}, 73);
    auto r = sample({rows, nq * dr}, 74);
    auto qs = sample({nq, hd}, 75);
    auto rs = sample({nq, dr}, 76);
    auto tau = compute_log_scaling_tau(8192, rows, cfg.log_scaling_n_floor, cfg.log_scaling_alpha);
    auto sink = sample({rows, nq}, 70);
    auto out = qkv_r_prep(q, k, v, r, sink, qs, rs, tau, cfg);
    check(bits_equal(out[4], sink), "QKVR changed the attention sink");
    const std::vector<Array> refs{
        apply_l2_clip(mx::reshape(q, {rows, nq, hd}), qs, cfg.qk_l2_clip_threshold, tau, cfg.rms_norm_eps),
        apply_l2_clip(mx::reshape(k, {rows, nkv, hd}), std::nullopt, cfg.qk_l2_clip_threshold, std::nullopt, cfg.rms_norm_eps),
        mx::astype(unweighted_rms_norm_f32(mx::reshape(v, {rows, nkv, hd}), cfg.rms_norm_eps), mx::bfloat16),
        apply_l2_clip(mx::reshape(r, {rows, nq, dr}), rs, cfg.rel_l2_clip_threshold, tau, cfg.rms_norm_eps),
    };
    float prep_error = 0.0f;
    for (size_t i = 0; i < refs.size(); ++i) prep_error = std::max(prep_error, max_error(out[i], refs[i]));
    check(prep_error <= 0.0078125f, "QKVR tolerance exceeded");
    for (int row = 0; row < rows; ++row) {
        const auto one = [row](const Array& x) {
            return mx::slice(x, {row, 0}, {row + 1, x.shape(1)});
        };
        const auto one_tau = mx::slice(tau, {row, 0, 0}, {row + 1, 1, 1});
        const auto actual = qkv_r_prep(one(q), one(k), one(v), one(r), one(sink), qs, rs, one_tau, cfg);
        check(bits_equal(actual[4], one(sink)), "QKVR sink depends on lane width");
        for (size_t i = 0; i < refs.size(); ++i) {
            const auto expected = mx::slice(out[i], {row, 0, 0}, {row + 1, out[i].shape(1), out[i].shape(2)});
            check(bits_equal(actual[i], expected), "QKVR depends on lane width");
        }
    }
    std::cout << "qkvr_max_abs=" << prep_error << "\n";

    const int cols = nkv * hd, d = cfg.hidden_size;
    std::array<int32_t, 5> offsets{0, 1, 4, 8, rows};
    Array ends(offsets.data(), {5}, mx::int32);
    auto h = sample({rows, d}, 77);
    std::vector<Array> state;
    for (int i = 0; i < 4; ++i) state.push_back(sample({3, cols}, 78 + i));
    StaticSconvWeights sw;
    sw.weight = sample({cols, 1, 4}, 84);
    DynamicSconvWeights dw;
    dw.static_w = sample({4, cols}, 85);
    dw.weight_proj = sample({nkv * 4, d}, 86);
    auto static_batch = static_sconv_batch(k, state, ends, sw);
    auto dynamic_batch = dynamic_sconv_batch(k, h, state, ends, dw, nkv, hd, true);
    for (int lane = 0; lane < 4; ++lane) {
        auto x = mx::slice(k, {offsets[lane], 0}, {offsets[lane + 1], cols});
        auto h_lane = mx::slice(h, {offsets[lane], 0}, {offsets[lane + 1], d});
        const auto [sy, sh] = static_sconv_forward(x, state[lane], sw);
        const auto [dy, dh] = dynamic_sconv_forward(x, h_lane, state[lane], dw, nkv, hd, true);
        const auto lane_output = [&](const SconvBatch& batch) {
            return mx::slice(batch.output, {offsets[lane], 0}, {offsets[lane + 1], cols});
        };
        check(bits_equal(sy, lane_output(static_batch)) && bits_equal(sh, static_batch.state(lane)),
              "static SConv changed output or state");
        check(bits_equal(dy, lane_output(dynamic_batch)) && bits_equal(dh, dynamic_batch.state(lane)),
              "dynamic SConv changed output or state");
    }
}

struct Routes {
    Array sorted;
    Array order;
    Array weights;
    Array experts;
    Array alpha;
};

Routes make_routes(int rows, int width) {
    constexpr int top_k = 8;
    const int routes = rows * top_k;
    auto ids = mx::reshape(mx::remainder(mx::arange(routes, mx::int32) * 9217 +
                                      mx::floor_divide(mx::arange(routes, mx::int32), Array(37)),
                                      Array(128)), {rows, top_k});
    auto order = mx::argsort(mx::reshape(ids, {routes}));
    return {sample({routes, 1, width}, 90), order, mx::abs(sample({rows, top_k}, 91, mx::float32)),
            ids, mx::abs(sample({128}, 92, mx::float32))};
}

void test_moe_reduction() {
    auto route = make_routes(33, 2304);
    for (bool nvfp4 : {false, true}) {
        const std::optional<Array> alpha = nvfp4 ? std::optional<Array>(route.alpha) : std::nullopt;
        auto old = reduce_reference(route.sorted, route.order, route.weights, route.experts, alpha);
        auto fused = inkling2_reduce_sorted_routes(route.sorted, route.order, route.weights, route.experts, alpha);
        const float error = max_error(old, fused);
        check(error < 0.001f, "sorted MoE reduction tolerance exceeded");
        std::cout << "moe_reduce_" << (nvfp4 ? "nvfp4" : "mxfp8") << "_max_abs=" << error << "\n";
    }
}

template<class A, class B>
void abba(const char* name, A old, B fused, size_t bytes = 0) {
    const auto sample_ms = [](const auto& call) {
        const auto start = std::chrono::steady_clock::now();
        mx::eval(call());
        mx::synchronize();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };
    (void)sample_ms(old);
    (void)sample_ms(fused);
    std::array<double, 12> a{}, b{};
    for (size_t i = 0; i < a.size(); i += 2) {
        a[i] = sample_ms(old);
        b[i] = sample_ms(fused);
        b[i + 1] = sample_ms(fused);
        a[i + 1] = sample_ms(old);
    }
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    const double ref = (a[5] + a[6]) / 2, fast = (b[5] + b[6]) / 2;
    std::cout << name << " old_ms=" << ref << " new_ms=" << fast << " speedup=" << ref / fast;
    if (bytes) std::cout << " old_GB/s=" << bytes / ref / 1e6 << " new_GB/s=" << bytes / fast / 1e6;
    std::cout << "\n";
}

void test_packed_consumers(bool bench) {
    const auto cfg = Inkling2Config::inkling2_mini();
    const int q = cfg.q_dim(), r = cfg.rel_proj_in_dim(), sink = cfg.num_attention_heads, kv = cfg.kv_dim();
    for (int rows : {4, 1024}) {
        const int width = 2 * q + r + sink + 2 * kv;
        auto packed = sample({rows, width}, 151);
        auto attention = sample({rows, q}, 152);
        auto qs = sample({sink, cfg.head_dim}, 153);
        auto rs = sample({sink, cfg.d_rel}, 154);
        StaticSconvWeights sw;
        sw.weight = sample({kv, 1, 4}, 155);
        std::array<int32_t, 5> offsets{0, rows / 4, rows / 2, 3 * rows / 4, rows};
        Array ends(offsets.data(), {5}, mx::int32);
        std::vector<Array> states;
        for (int i = 0; i < 4; ++i) states.push_back(sample({3, kv}, 156 + i));
        const std::array<ProjectionSlice, 6> parts{
            ProjectionSlice(packed, 0, q), ProjectionSlice(packed, q, r),
            ProjectionSlice(packed, q + r, q), ProjectionSlice(packed, 2 * q + r, sink),
            ProjectionSlice(packed, 2 * q + r + sink, kv), ProjectionSlice(packed, 2 * q + r + sink + kv, kv),
        };
        auto view = parts[4].view();
        mx::eval({packed, attention, qs, rs, sw.weight, view});
        mx::eval(states);
        check(!view.flags().row_contiguous && packed.flags().row_contiguous,
              "control must have strided columns and the direct path must pass contiguous storage");
        check(view.data<uint16_t>() == packed.data<uint16_t>() + parts[4].offset,
              "fixture view must alias the packed allocation");
        Array rebuilt = next_sconv_state(states[0], view);
        mx::eval(rebuilt);
        check(rebuilt.flags().row_contiguous,
              "next_sconv_state from a strided packed view must be row-contiguous");
        const auto run = [&](bool copy) {
            const auto input = [&](size_t index) {
                const auto& part = parts[index];
                return copy ? ProjectionSlice(mx::contiguous(part.view())) : part;
            };
            const auto k = static_sconv_batch(input(4), states, ends, sw);
            const auto v = static_sconv_batch(input(5), states, ends, sw);
            auto out = qkv_r_prep(input(0), k.output, v.output, input(1), input(3), qs, rs, std::nullopt, cfg);
            out.insert(out.end(), {gate_attn_metal(attention, input(2)), k.history, v.history});
            return out;
        };
        const auto ref = run(true);
        const auto direct = run(false);
        for (size_t i = 0; i < ref.size(); ++i) {
            check(bits_equal(ref[i], direct[i]), "strided packed consumer differs from its contiguous control");
        }
        std::cout << "packed consumers " << rows << " rows: 0 ULP and contiguous kernel inputs\n";
        if (bench) {
            const auto name = "packed_sconv_qkv_r_gate_" + std::to_string(rows);
            abba(name.c_str(), [&] { return run(true); }, [&] { return run(false); });
        }
    }
}

void test_message_controller_and_sconv_residual_zero_ulp() {
    constexpr int d = 2304;
    auto memcmp_equal = [](const Array& a, const Array& b) {
        if (a.dtype() != b.dtype() || a.shape() != b.shape()) return false;
        Array ac = a.flags().row_contiguous ? a : mx::contiguous(a);
        Array bc = b.flags().row_contiguous ? b : mx::contiguous(b);
        mx::eval({ac, bc});
        return std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0;
    };

    for (int rows : {1, 8, 64, 1024}) {
        // 1. A1-narrow: fused post-projection gating vs unfused mx::tanh + slice + mix (0-ULP).
        auto raw_gates = mx::random::uniform(-6.0f, 6.0f, {rows, 2 * d}, mx::float32,
                                             mx::random::key(200 + rows));
        auto x_f = mx::random::uniform(-3.0f, 3.0f, {rows, d}, mx::float32,
                                       mx::random::key(300 + rows));
        auto m_f = mx::random::uniform(-3.0f, 3.0f, {rows, d}, mx::float32,
                                       mx::random::key(400 + rows));
        Array ref_gates = mx::tanh(raw_gates);
        Array ref_forget = mx::slice(ref_gates, {0, 0}, {rows, d});
        Array ref_gain = mx::slice(ref_gates, {0, d}, {rows, 2 * d});
        Array ref_mix = (Array(1.0f, mx::float32) - ref_forget) * x_f + ref_gain * m_f;
        Array fused_mix = message_controller_gate_mix_metal(raw_gates, x_f, m_f);
        check(memcmp_equal(fused_mix, ref_mix),
              "A1-narrow message_controller_gate_mix_metal diverged from unfused reference");

        // 2. A3-narrow: fused static SConv + BF16 round + FP32 residual vs unfused (0-ULP).
        auto x = sample({rows, d}, 500 + rows);
        auto residual = mx::random::uniform(-2.0f, 2.0f, {rows, d}, mx::float32,
                                            mx::random::key(600 + rows));
        StaticSconvWeights sw;
        sw.weight = sample({d, 1, 4}, 700 + rows);
        std::vector<int32_t> ends_vec;
        int lanes = 1;
        if (rows == 1) {
            ends_vec = {0, 1};
            lanes = 1;
        } else if (rows == 8) {
            ends_vec = {0, 1, 3, 5, 8};
            lanes = 4;
        } else if (rows == 64) {
            ends_vec = {0, 7, 23, 64};
            lanes = 3;
        } else {
            ends_vec = {0, 127, 511, 768, 1024};
            lanes = 4;
        }
        Array ends(ends_vec.data(), {static_cast<int>(ends_vec.size())}, mx::int32);
        std::vector<Array> states;
        for (int l = 0; l < lanes; ++l) {
            states.push_back(sample({3, d}, 800 + rows + l));
        }
        auto ref_conv = static_sconv_batch(x, states, ends, sw);
        Array ref_res = residual + mx::astype(ref_conv.output, mx::float32);
        auto fused_res = static_sconv_batch_add_residual(x, states, ends, sw, residual);
        check(memcmp_equal(fused_res.output, ref_res),
              "A3-narrow static_sconv_batch_add_residual output diverged from unfused reference");
        check(memcmp_equal(fused_res.history, ref_conv.history),
              "A3-narrow static_sconv_batch_add_residual history diverged from unfused reference");
    }
    std::cout << "PASS: A1-narrow message_controller_gate_mix and A3-narrow static_sconv_add_res 0-ULP\n";
}

void benchmark() {
    {
        constexpr int d = 2304;
        std::vector<Array> weights;
        for (int n : {3072, 384, 3072, 24}) weights.push_back(sample({n, d}, 117 + n));
        auto packed = mx::concatenate(weights, 0);
        mx::eval(weights);
        mx::eval(packed);
        for (int rows : {1, 4}) {
            auto x = sample({rows, d}, 118 + rows);
            mx::eval(x);
            const auto name = "joined_q_r_gate_sink_w" + std::to_string(rows);
            abba(name.c_str(), [&] {
                std::vector<Array> out;
                for (const auto& weight : weights) out.push_back(dense_linear_exact_metal(x, weight));
                return out;
            }, [&] { return dense_linear_exact_metal(x, packed); }, packed.nbytes());
        }
    }
    std::vector<Array> blocks;
    for (int i = 0; i < 6; ++i) blocks.push_back(sample({1024, 2304}, 120 + i, mx::float32));
    auto q = sample({4, 2304}, 130, mx::float32);
    mx::eval(blocks);
    mx::eval(q);
    abba("block_residual_1024x2304_m6_q4", [&] { return block_reference(blocks, q, 1e-6f); },
         [&] { return block_attn_res_metal(blocks, q, 1e-6f); });
    auto route = make_routes(4096, 2304);
    mx::eval({route.sorted, route.order, route.weights, route.experts, route.alpha});
    abba("moe_reduce_4096x8x2304", [&] {
        return reduce_reference(route.sorted, route.order, route.weights, route.experts, route.alpha);
    }, [&] {
        return inkling2_reduce_sorted_routes(route.sorted, route.order, route.weights, route.experts, route.alpha);
    });
}
}

int main(int argc, char** argv) {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    std::cout << std::fixed << std::setprecision(6);
    try {
        test_pack();
        test_residual_and_norm();
        test_prep_and_sconv();
        test_message_controller_and_sconv_residual_zero_ulp();
        test_moe_reduction();
        const bool bench = argc > 1 && std::string_view(argv[1]) == "--bench";
        test_packed_consumers(bench);
        std::cout << "PASS: Inkling 2 packed storage, residual, QKVR, SConv, and MoE parity\n";
        if (bench) benchmark();
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
