// Standalone Metal parity and ABBA microbenchmarks for the Inkling 2 fused kernels.
// clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" native/inkling2.cpp tests/native_inkling2_fused.cpp \
//   -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_inkling2_fused
// /tmp/native_inkling2_fused [--bench]

#include "inkling2.hpp"

#include <mlx/config.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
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
    auto dynamic_batch = sconv_batch(k, state, ends, dw.static_w, linear_project(h, dw.weight_proj, true), hd, nkv);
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
    std::array<double, 16> a{}, b{};
    for (size_t i = 0; i < a.size(); i += 2) {
        a[i] = sample_ms(old);
        b[i] = sample_ms(fused);
        b[i + 1] = sample_ms(fused);
        a[i + 1] = sample_ms(old);
    }
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    const double ref = (a[7] + a[8]) / 2, fast = (b[7] + b[8]) / 2;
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

struct ScopedEnv {
    std::string name;
    std::string prev;
    bool had_prev = false;
    ScopedEnv(const char* key, const char* value) : name(key) {
        if (const char* old = std::getenv(key)) {
            had_prev = true;
            prev = old;
        }
        if (value) setenv(key, value, 1);
        else unsetenv(key);
    }
    ~ScopedEnv() {
        if (had_prev) setenv(name.c_str(), prev.c_str(), 1);
        else unsetenv(name.c_str());
    }
};

struct ScopedDevice {
    mx::Device prev;
    explicit ScopedDevice(mx::Device dev) : prev(mx::default_device()) {
        mx::set_default_device(dev);
    }
    ~ScopedDevice() { mx::set_default_device(prev); }
};

std::vector<Array> qkv_r_prep_two_pass_ref(const ProjectionSlice& q, const ProjectionSlice& k,
                                           const ProjectionSlice& v, const ProjectionSlice& r,
                                           const ProjectionSlice& sink, const Array& q_scale,
                                           const Array& r_scale, const std::optional<Array>& tau,
                                           const Inkling2Config& cfg) {
    static const auto kernel = vf::metal_kernel(
        "vf_test_inkling2_qkv_r_prep_2p", {"q", "k", "v", "r", "sink", "qs", "rs", "tau", "dims", "params"},
        {"qo", "ko", "vo", "ro", "sink_out"}, R"metal(
        const uint nq = dims[0], nkv = dims[1], hd = dims[2], dr = dims[3];
        uint h = threadgroup_position_in_grid.x;
        const uint t = threadgroup_position_in_grid.y;
        const uint lid = thread_index_in_simdgroup;
        const device bfloat16_t* src;
        const device bfloat16_t* scale = nullptr;
        device bfloat16_t* dst;
        uint heads, width, part;
        bool is_value = false;
        float limit = params[0];
        if (h < nq) {
            src = q; dst = qo; scale = qs; heads = nq; width = hd; part = 0;
            if (lid == 0) sink_out[size_t(t) * nq + h] = sink[size_t(t) * dims[12] + dims[13] + h];
        } else if ((h -= nq) < nkv) {
            src = k; dst = ko; heads = nkv; width = hd; part = 1;
        } else if ((h -= nkv) < nkv) {
            src = v; dst = vo; heads = nkv; width = hd; part = 2; is_value = true;
        } else {
            h -= nkv; src = r; dst = ro; scale = rs; heads = nq; width = dr; part = 3; limit = params[1];
        }
        const size_t off = size_t(t) * dims[4 + 2 * part] + dims[5 + 2 * part] + h * width;
        const size_t out_off = (size_t(t) * heads + h) * width;
        float sq = 0.0f;
        for (uint i = lid; i < width; i += 32u) {
            float x = float(src[off + i]);
            if (scale != nullptr) x *= float(scale[h * width + i]);
            sq += x * x;
        }
        const float total = simd_sum(sq);
        const float factor = is_value ? rsqrt(total / float(width) + params[2])
                                      : min(1.0f, limit / (sqrt(total) + params[2]));
        for (uint i = lid; i < width; i += 32u) {
            float x = float(src[off + i]);
            if (scale != nullptr) x *= float(scale[h * width + i]);
            x *= factor;
            if constexpr (TAU) if (scale != nullptr) x *= tau[t];
            dst[out_off + i] = bfloat16_t(x);
        }
        )metal", "", true);
    const int rows = q.source.shape(0), nq = cfg.num_attention_heads, nkv = cfg.num_key_value_heads;
    const int hd = cfg.head_dim, dr = cfg.d_rel;
    const int32_t dims_data[] = {nq, nkv, hd, dr, q.stride(), q.offset, k.stride(), k.offset,
                                 v.stride(), v.offset, r.stride(), r.offset, sink.stride(), sink.offset};
    const float p[] = {cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold, cfg.rms_norm_eps};
    Array dims(dims_data, {14}, mx::int32);
    Array params(p, {3}, mx::float32);
    return kernel({q.source, k.source, v.source, r.source, sink.source,
                   q_scale, r_scale, tau ? *tau : params, dims, params},
                  {{rows, nq, hd}, {rows, nkv, hd}, {rows, nkv, hd}, {rows, nq, dr}, {rows, nq}},
                  {mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16},
                  {(2 * nq + 2 * nkv) * 32, rows, 1}, {32, 1, 1}, {{"TAU", tau.has_value()}},
                  std::nullopt, false, {});
}

void test_prep_1p_reduce_vec_and_softcap_zero_ulp() {
    auto memcmp_equal = [](const Array& a, const Array& b) {
        if (a.dtype() != b.dtype() || a.shape() != b.shape()) return false;
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval({ac, bc});
        return std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0;
    };
    auto make_unaligned = [](const Array& src, const mx::Shape& shape) {
        Array flat = mx::reshape(mx::contiguous(src), {static_cast<int>(src.size())});
        Array cat = mx::concatenate({mx::zeros({1}, src.dtype()), flat}, 0);
        mx::eval(cat);
        return mx::reshape(mx::slice(cat, {1}, {1 + static_cast<int>(src.size())}), shape);
    };

    // 1. Attention prep single-pass cache vs frozen 2-pass reference across hd/d_rel and tau.
    for (auto [hd, dr] : std::vector<std::pair<int, int>>{{128, 16}, {160, 16}, {128, 160}}) {
        Inkling2Config cfg;
        cfg.head_dim = hd;
        cfg.d_rel = dr;
        const int rows = 4;
        Array q = sample({rows, cfg.num_attention_heads * hd}, 901 + hd + dr);
        Array k = sample({rows, cfg.num_key_value_heads * hd}, 902 + hd + dr);
        Array v = sample({rows, cfg.num_key_value_heads * hd}, 903 + hd + dr);
        Array r = sample({rows, cfg.num_attention_heads * dr}, 904 + hd + dr);
        Array s = sample({rows, cfg.num_attention_heads}, 905 + hd + dr);
        Array qs = sample({cfg.num_attention_heads, hd}, 906 + hd + dr);
        Array rs = sample({cfg.num_attention_heads, dr}, 907 + hd + dr);
        Array tau_arr = mx::random::uniform(0.5f, 1.5f, {rows}, mx::float32, mx::random::key(908 + hd));

        for (bool use_tau : {false, true}) {
            const std::optional<Array> tau = use_tau ? std::optional<Array>(tau_arr) : std::nullopt;
            const auto ref = qkv_r_prep_two_pass_ref(q, k, v, r, s, qs, rs, tau, cfg);

            const uint64_t qkv_b = qkv_r_prep_1p_calls.load(std::memory_order_relaxed);
            const uint64_t kv_b = kv_prep_1p_calls.load(std::memory_order_relaxed);
            const uint64_t qr_b = qr_sink_prep_1p_calls.load(std::memory_order_relaxed);
            auto full = qkv_r_prep(q, k, v, r, s, qs, rs, tau, cfg);
            auto kv = kv_prep_metal(k, v, cfg);
            auto qr = qr_sink_prep_metal(q, r, s, qs, rs, tau, cfg);

            const uint64_t expect_qkv = (hd <= 128 && dr <= 128) ? 1u : 0u;
            const uint64_t expect_kv = (hd <= 128) ? 1u : 0u;
            const uint64_t expect_qr = (hd <= 128 && dr <= 128) ? 1u : 0u;
            check(qkv_r_prep_1p_calls.load(std::memory_order_relaxed) == qkv_b + expect_qkv,
                  "qkv_r_prep single-pass counter mismatch");
            check(kv_prep_1p_calls.load(std::memory_order_relaxed) == kv_b + expect_kv,
                  "kv_prep single-pass counter mismatch");
            check(qr_sink_prep_1p_calls.load(std::memory_order_relaxed) == qr_b + expect_qr,
                  "qr_sink_prep single-pass counter mismatch");

            for (size_t i = 0; i < ref.size(); ++i) {
                check(memcmp_equal(full[i], ref[i]), "qkv_r_prep diverged from 2-pass reference");
            }
            check(memcmp_equal(kv.first, ref[1]) && memcmp_equal(kv.second, ref[2]),
                  "kv_prep_metal diverged from 2-pass reference");
            check(memcmp_equal(qr[0], ref[0]) && memcmp_equal(qr[1], ref[3]) && memcmp_equal(qr[2], ref[4]),
                  "qr_sink_prep_metal diverged from 2-pass reference");
        }
    }

    // 2. Expert route reduction: <8 element constant buffer, empty shape, tail widths, and edge cases.
    {
        // sorted.size() < 8 forces MLX constant address space binding on sorted.
        const int rows = 1, top_k = 2, d = 3;
        Array sorted = sample({rows * top_k, 1, d}, 920);
        Array order = mx::array({1u, 0u}, {2}, mx::uint32);
        Array w = mx::array({0.4f, 0.6f}, {1, 2}, mx::float32);
        Array experts = mx::array({0u, 1u}, {1, 2}, mx::uint32);
        Array alpha = mx::array({0.5f, 1.5f}, {2}, mx::float32);
        const uint64_t before = reduce_expert_routes_vec_calls;
        Array got = inkling2_reduce_sorted_routes(sorted, order, w, experts, alpha);
        check(reduce_expert_routes_vec_calls == before, "sorted.size() < 8 must use scalar path");
        Array ref = reduce_reference(sorted, order, w, experts, alpha);
        check(memcmp_equal(got, ref), "reduce_expert_routes sorted.size() < 8 0-ULP mismatch");

        // Empty shapes must return cleanly without dispatching.
        Array empty_sorted = mx::zeros({0, 1, 16}, mx::bfloat16);
        Array empty_order = mx::zeros({0}, mx::uint32);
        Array empty_w = mx::zeros({0, 8}, mx::float32);
        Array empty_e = mx::zeros({0, 8}, mx::uint32);
        Array empty_out = inkling2_reduce_sorted_routes(empty_sorted, empty_order, empty_w, empty_e, std::nullopt);
        mx::eval(empty_out);
        check(empty_out.shape() == mx::Shape{0, 16} && reduce_expert_routes_vec_calls == before,
              "empty reduce_expert_routes must return zero-row output cleanly");
    }

    for (int d : {6, 13, 14, 15, 2304, 2306}) {
        auto route = make_routes(8, d);
        for (bool use_alpha : {false, true}) {
            for (int mode = 0; mode < 4; ++mode) {
                Array sorted = route.sorted;
                Array w = route.weights;
                Array alpha_arr = route.alpha;
                mx::eval(sorted, w, alpha_arr);
                if (mode == 0 || mode == 1) {
                    std::vector<uint16_t> u16(sorted.size());
                    std::memcpy(u16.data(), sorted.data<void>(), sorted.nbytes());
                    u16[0] = 0x7f7fu;
                    u16[1] = 0xff7fu;
                    u16[2] = 0x0001u;
                    u16[3] = 0x8000u;
                    if (mode == 1 && u16.size() > 5) {
                        u16[5] = 0x7fc0u;
                        u16.back() = 0x7fc0u;
                    }
                    sorted = mx::view(Array(u16.data(), sorted.shape(), mx::uint16), mx::bfloat16);
                    mx::eval(sorted);
                } else if (mode == 2) {
                    std::vector<uint16_t> nz(sorted.size(), 0x8000u);
                    sorted = mx::view(Array(nz.data(), sorted.shape(), mx::uint16), mx::bfloat16);
                    std::vector<float> wp(w.size(), 0.25f);
                    w = Array(wp.data(), w.shape(), mx::float32);
                    std::vector<float> ap(alpha_arr.size(), 0.5f);
                    alpha_arr = Array(ap.data(), alpha_arr.shape(), mx::float32);
                    mx::eval(sorted, w, alpha_arr);
                } else if (mode == 3) {
                    sorted = make_unaligned(sorted, sorted.shape());
                }
                const std::optional<Array> alpha = use_alpha ? std::optional<Array>(alpha_arr) : std::nullopt;
                const uint64_t before = reduce_expert_routes_vec_calls;
                Array got = inkling2_reduce_sorted_routes(sorted, route.order, w, route.experts, alpha);
                if (d >= 8) {
                    check(reduce_expert_routes_vec_calls == before + 1,
                          "reduce_expert_routes must dispatch vectorized path for d>=8");
                } else {
                    check(reduce_expert_routes_vec_calls == before,
                          "reduce_expert_routes must dispatch scalar path for d<8");
                }
                Array ref = reduce_reference(sorted, route.order, w, route.experts, alpha);
                check(memcmp_equal(got, ref), "reduce_expert_routes 0-ULP mismatch");
                if (mode == 2) {
                    Array gc = mx::contiguous(got);
                    mx::eval(gc);
                    for (size_t i = 0; i < gc.size(); ++i) {
                        check(gc.data<uint16_t>()[i] == 0x0000u,
                              "positive weights with all -0.0 sorted input must yield +0.0");
                    }
                }
            }
        }
    }

    // 3. Softcap logits fused kernel: non-4-multiple tails, lazy non-contiguous inputs, and guard negatives.
    {
        constexpr float cap = 30.0f;
        auto ref_softcap = [&](const Array& raw) {
            return Array(cap, mx::float32) * mx::tanh(raw / Array(cap, mx::float32));
        };

        {
            ScopedEnv env_on("VESPERFORGE_INKLING2_SOFTCAP_FUSED", "1");
            // Non-4-multiple total sizes (%4 == 1, 2, 3), production vocab 200058, and <8 scalar.
            for (auto shape : std::vector<mx::Shape>{
                     {1, 5}, {1, 1025}, {1, 1027}, {1, 200058}, {3, 200058}}) {
                Array raw = mx::random::normal(shape, mx::float32, 0.0f, 40.0f,
                                               mx::random::key(950 + shape[0] * 17 + shape[1]));
                mx::eval(raw);
                std::vector<float> vals(raw.size());
                std::memcpy(vals.data(), raw.data<void>(), raw.nbytes());
                if (vals.size() >= 8) {
                    vals[0] = 0.0f;
                    vals[1] = -0.0f;
                    vals[2] = std::numeric_limits<float>::infinity();
                    vals[3] = -std::numeric_limits<float>::infinity();
                    vals[4] = std::numeric_limits<float>::quiet_NaN();
                    vals[5] = 1e20f;
                    vals[6] = -1e20f;
                    // Distinct finite values and -0.0f in the last 1..3 tail elements.
                    vals[vals.size() - 3] = 17.25f;
                    vals[vals.size() - 2] = -42.5f;
                    vals[vals.size() - 1] = -0.0f;
                }
                Array edge = Array(vals.data(), shape, mx::float32);
                mx::eval(edge);
                const uint64_t before = softcap_logits_fused_calls;
                Array got = softcap_logits_metal(edge, cap);
                if (edge.size() >= 8) {
                    check(softcap_logits_fused_calls == before + 1,
                          "softcap_logits_metal must dispatch fused kernel");
                } else {
                    check(softcap_logits_fused_calls == before,
                          "softcap_logits_metal <8 must use stock path");
                }
                check(memcmp_equal(got, ref_softcap(edge)), "softcap_logits_metal 0-ULP mismatch");

                if (edge.size() >= 8 && edge.size() <= 10000) {
                    Array unaligned = make_unaligned(edge, shape);
                    check(memcmp_equal(softcap_logits_metal(unaligned, cap), ref_softcap(unaligned)),
                          "softcap_logits_metal unaligned slice 0-ULP mismatch");
                }
            }

            // Unevaluated lazy transpose and lazy stride-2 slice under env=1.
            Array base_t = mx::random::normal({37, 4}, mx::float32, 0.0f, 30.0f, mx::random::key(960));
            mx::eval(base_t);
            Array lazy_t = mx::transpose(base_t);
            check(!lazy_t.is_available(), "lazy transpose must remain unevaluated before call");
            const uint64_t t_before = softcap_logits_fused_calls;
            Array got_t = softcap_logits_metal(lazy_t, cap);
            check(softcap_logits_fused_calls == t_before + 1, "lazy transpose must hit fused softcap");
            check(memcmp_equal(got_t, ref_softcap(lazy_t)), "lazy transpose softcap 0-ULP mismatch");

            Array base_s = mx::random::normal({4, 65}, mx::float32, 0.0f, 30.0f, mx::random::key(961));
            mx::eval(base_s);
            Array lazy_s = mx::slice(base_s, {0, 1}, {4, 65}, {1, 2});
            check(!lazy_s.is_available(), "lazy stride-2 slice must remain unevaluated before call");
            const uint64_t s_before = softcap_logits_fused_calls;
            Array got_s = softcap_logits_metal(lazy_s, cap);
            check(softcap_logits_fused_calls == s_before + 1, "lazy stride-2 slice must hit fused softcap");
            check(memcmp_equal(got_s, ref_softcap(lazy_s)), "lazy stride-2 slice softcap 0-ULP mismatch");

            // All -0.0 input.
            std::vector<float> all_nz(257, -0.0f);
            Array nz_arr(all_nz.data(), {1, 257}, mx::float32);
            check(memcmp_equal(softcap_logits_metal(nz_arr, cap), ref_softcap(nz_arr)),
                  "softcap_logits_metal all -0.0 0-ULP mismatch");

            // Guard negative cases: non-positive cap, non-FP32 dtype, and CPU device.
            Array small_f32 = mx::random::normal({2, 32}, mx::float32, 0.0f, 10.0f, mx::random::key(962));
            Array small_bf16 = mx::astype(small_f32, mx::bfloat16);
            mx::eval(small_f32, small_bf16);
            const uint64_t neg_before = softcap_logits_fused_calls;
            (void)softcap_logits_metal(small_f32, 0.0f);
            (void)softcap_logits_metal(small_f32, -30.0f);
            (void)softcap_logits_metal(small_bf16, cap);
            {
                ScopedDevice cpu_dev(mx::Device::cpu);
                (void)softcap_logits_metal(small_f32, cap);
            }
            check(softcap_logits_fused_calls == neg_before,
                  "non-positive cap, BF16, and CPU must bypass fused softcap");
        }

        // Dynamic toggle fallback check.
        {
            ScopedEnv env_off("VESPERFORGE_INKLING2_SOFTCAP_FUSED", "0");
            Array raw = mx::random::normal({1, 200058}, mx::float32, 0.0f, 25.0f, mx::random::key(970));
            const uint64_t off_before = softcap_logits_fused_calls;
            Array fb = softcap_logits_metal(raw, cap);
            check(softcap_logits_fused_calls == off_before,
                  "VESPERFORGE_INKLING2_SOFTCAP_FUSED=0 must bypass fused kernel");
            check(memcmp_equal(fb, ref_softcap(raw)), "softcap_logits_metal fallback mismatch");
        }
    }

    std::cout << "PASS: prep 1-pass, reduce_expert_routes vec, and softcap_logits 0-ULP\n";
}

Inkling2Model build_fused_synthetic_model(const Inkling2Config& cfg, uint64_t seed) {
    Inkling2Model m(cfg);
    const int d = cfg.hidden_size;
    uint64_t s = seed;
    auto bf16 = [&](const mx::Shape& sh) { return sample(sh, s++, mx::bfloat16); };
    auto f32 = [&](const mx::Shape& sh) { return sample(sh, s++, mx::float32); };
    auto make_bank = [&](int e, int out_dim, int in_dim, bool nvfp4) {
        std::vector<Array> wl, sl;
        std::vector<float> amax(static_cast<size_t>(e), 2688.0f * 0.25f);
        for (int i = 0; i < e; ++i) {
            auto q = mx::quantize(bf16({out_dim, in_dim}), nvfp4 ? 16 : 32, nvfp4 ? 4 : 8,
                                  nvfp4 ? "nvfp4" : "mxfp8");
            wl.push_back(mx::view(mx::contiguous(q[0]), mx::uint8));
            sl.push_back(mx::view(mx::contiguous(q[1]), mx::uint8));
        }
        Array w_u8 = mx::stack(wl, 0);
        Array s_u8 = mx::stack(sl, 0);
        if (nvfp4) {
            Array a_arr(amax.data(), {e}, mx::float32);
            mx::eval({w_u8, s_u8, a_arr});
            return ExpertBank::make_nvfp4(w_u8, s_u8, a_arr, 2688.0f);
        }
        mx::eval({w_u8, s_u8});
        return ExpertBank::make_mxfp8(w_u8, s_u8);
    };

    m.embed = bf16({cfg.vocab_size, d});
    m.embed_norm = bf16({d}) + Array(1.0f, mx::bfloat16);
    m.norm = bf16({d}) + Array(1.0f, mx::bfloat16);
    m.unembed = bf16({cfg.unpadded_vocab_size, d});
    for (int l = 1; l < cfg.num_hidden_layers; ++l) {
        const mx::Shape sh = cfg.is_global_physical_layer(l) ? mx::Shape{3, d} : mx::Shape{d};
        m.attn_res_attn_queries[static_cast<size_t>(l - 1)] = f32(sh);
    }
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        m.attn_res_mlp_queries[static_cast<size_t>(l)] = f32({d});
    }
    m.attn_res_output_query = f32({d});
    m.middle_cycle_cross_pass_queries = f32({2 * cfg.core_len(), d});
    m.middle_cycle_cross_pass_kv_queries = f32({2 * cfg.core_len(), d});
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = m.layers[static_cast<size_t>(l)];
        const bool is_global = cfg.is_global_physical_layer(l);
        if (is_global) {
            lw.q_input_norm = bf16({d}) + Array(1.0f, mx::bfloat16);
            lw.k_input_norm = bf16({d}) + Array(1.0f, mx::bfloat16);
            lw.v_input_norm = bf16({d}) + Array(1.0f, mx::bfloat16);
        } else {
            lw.attn_norm = bf16({d}) + Array(1.0f, mx::bfloat16);
        }
        lw.mlp_norm = bf16({d}) + Array(1.0f, mx::bfloat16);
        lw.attn_sconv.weight = bf16({d, 1, cfg.sconv_kernel_size});
        lw.mlp_sconv.weight = bf16({d, 1, cfg.sconv_kernel_size});
        lw.attn.wq_du = bf16({cfg.q_dim(), d});
        lw.attn.wk_dv = bf16({cfg.kv_dim(), d});
        lw.attn.wv_dv = bf16({cfg.kv_dim(), d});
        lw.attn.wr_du = bf16({cfg.rel_proj_in_dim(), d});
        lw.attn.gate_attn = bf16({cfg.q_dim(), d});
        lw.attn.attn_sink_proj = bf16({cfg.num_attention_heads, d});
        lw.attn.wo_ud = bf16({d, cfg.q_dim()});
        lw.attn.q_l2_clip_scale = bf16({cfg.num_attention_heads, cfg.head_dim}) + Array(1.0f, mx::bfloat16);
        lw.attn.rel_l2_clip_scale = bf16({cfg.num_attention_heads, cfg.d_rel}) + Array(1.0f, mx::bfloat16);
        lw.attn.rel_logits_proj = bf16({cfg.d_rel, cfg.rel_extent});
        if (is_global) {
            lw.attn.k_sconv_dynamic->static_w = bf16({cfg.sconv_kernel_size, cfg.kv_dim()});
            lw.attn.k_sconv_dynamic->weight_proj = bf16({cfg.num_key_value_heads * cfg.sconv_kernel_size, d});
            lw.attn.v_sconv_dynamic->static_w = bf16({cfg.sconv_kernel_size, cfg.kv_dim()});
            lw.attn.v_sconv_dynamic->weight_proj = bf16({cfg.num_key_value_heads * cfg.sconv_kernel_size, d});
        } else {
            lw.attn.k_sconv_static->weight = bf16({cfg.kv_dim(), 1, cfg.sconv_kernel_size});
            lw.attn.v_sconv_static->weight = bf16({cfg.kv_dim(), 1, cfg.sconv_kernel_size});
        }
        if (lw.controllers) {
            auto fill_mc = [&](MessageControllerWeights& mc) {
                mc.down_weight = bf16({cfg.gate_rank, 2 * d});
                mc.gain_weight = bf16({d, cfg.gate_rank});
                mc.forget_weight = bf16({d, cfg.gate_rank});
            };
            fill_mc(lw.controllers->attn);
            fill_mc(lw.controllers->k);
            fill_mc(lw.controllers->v);
            fill_mc(lw.controllers->mlp);
        }
        lw.moe.gate_weight = bf16({cfg.n_routed_experts, d});
        lw.moe.gate_bias = f32({cfg.n_routed_experts});
        const bool nvfp4 = cfg.is_nvfp4_layer(l);
        lw.moe.w13 = make_bank(cfg.n_routed_experts, 2 * cfg.intermediate_size, d, nvfp4);
        lw.moe.w2 = make_bank(cfg.n_routed_experts, d, cfg.intermediate_size, nvfp4);
    }
    m.prepare_derived_weights();
    return m;
}

void test_bar_norm_and_mc_triple_zero_ulp() {
    auto memcmp_equal = [](const Array& a, const Array& b) {
        if (a.dtype() != b.dtype() || a.shape() != b.shape()) return false;
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval({ac, bc});
        return std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0;
    };
    auto make_unaligned = [](const Array& src, const mx::Shape& shape) {
        Array flat = mx::reshape(mx::contiguous(src), {static_cast<int>(src.size())});
        Array cat = mx::concatenate({mx::zeros({1}, src.dtype()), flat}, 0);
        mx::eval(cat);
        return mx::reshape(mx::slice(cat, {1}, {1 + static_cast<int>(src.size())}), shape);
    };

    auto all_finite = [](const Array& a) {
        auto ok = mx::all(mx::isfinite(mx::astype(a, mx::float32)));
        mx::eval(ok);
        return ok.item<bool>();
    };

    // 1. BlockAttnRes + RMSNorm_v2 fused kernel: 0-ULP across d, M, rows, unaligned slices,
    //    rows==0 guard, isolated special-value rows, and negative guard fallbacks.
    for (int d : {128, 2304, 2560}) {
        Array q = sample({d}, 1001 + d, mx::float32);
        Array w = sample({d}, 1002 + d, mx::bfloat16) + Array(1.0f, mx::bfloat16);
        for (int rows : {1, 8}) {
            std::vector<Array> all_blocks;
            for (int i = 0; i < 6; ++i) {
                all_blocks.push_back(sample({rows, d}, 1010 + d + rows * 7 + i, mx::float32));
            }
            for (int m : {1, 2, 4, 6}) {
                std::vector<Array> active(all_blocks.begin(), all_blocks.begin() + m);
                Array ref(0.0f);
                {
                    ScopedEnv env_off("VESPERFORGE_INKLING2_FUSED_BAR_NORM", "0");
                    const uint64_t b0 = block_attn_res_rms_norm_calls;
                    ref = block_attn_res_rms_norm_bf16_metal(active, q, w, 1e-6f);
                    check(block_attn_res_rms_norm_calls == b0,
                          "VESPERFORGE_INKLING2_FUSED_BAR_NORM=0 must bypass fused BAR+norm");
                }
                const uint64_t b1 = block_attn_res_rms_norm_calls;
                Array got = block_attn_res_rms_norm_bf16_metal(active, q, w, 1e-6f);
                check(block_attn_res_rms_norm_calls == b1 + 1,
                      "block_attn_res_rms_norm_bf16_metal must increment dispatch counter");
                check(memcmp_equal(got, ref),
                      "block_attn_res_rms_norm_bf16_metal 0-ULP mismatch");

                // Unaligned row_contiguous slices (packed_float4 / packed_bfloat4 alignment check).
                if (rows == 1 && (m == 1 || m == 6)) {
                    std::vector<Array> unaligned;
                    for (const auto& blk : active) unaligned.push_back(make_unaligned(blk, {rows, d}));
                    Array w_u = make_unaligned(w, {d});
                    const uint64_t bu = block_attn_res_rms_norm_calls;
                    Array got_u = block_attn_res_rms_norm_bf16_metal(unaligned, q, w_u, 1e-6f);
                    check(block_attn_res_rms_norm_calls == bu + 1,
                          "block_attn_res_rms_norm_bf16_metal unaligned slice must hit fused kernel");
                    check(memcmp_equal(got_u, ref),
                          "block_attn_res_rms_norm_bf16_metal unaligned slice 0-ULP mismatch");
                }
            }
        }

        // rows == 0 guard must return empty {0, d} BF16 without dispatching.
        {
            std::vector<Array> empty_blocks{mx::zeros({0, d}, mx::float32)};
            const uint64_t b0 = block_attn_res_rms_norm_calls;
            Array empty_out = block_attn_res_rms_norm_bf16_metal(empty_blocks, q, w, 1e-6f);
            mx::eval(empty_out);
            check(empty_out.shape() == mx::Shape{0, d} && empty_out.dtype() == mx::bfloat16 &&
                      block_attn_res_rms_norm_calls == b0,
                  "block_attn_res_rms_norm_bf16_metal rows==0 must return cleanly without dispatch");
        }

        // Isolated special-value rows: row 0 = qNaN, row 1 = +/-Inf, row 2 = subnormals,
        // row 3 = -0.0f/+0.0f, row 4 = normal finite.
        {
            constexpr int srows = 5;
            std::vector<Array> sblocks;
            for (int m_i = 0; m_i < 3; ++m_i) {
                std::vector<float> vals(static_cast<size_t>(srows * d), 0.125f * float(m_i + 1));
                for (int c = 0; c < d; ++c) {
                    vals[0 * d + c] = (c == 7) ? std::numeric_limits<float>::quiet_NaN() : 0.25f;
                    vals[1 * d + c] = (c % 2 == 0) ? std::numeric_limits<float>::infinity()
                                                   : -std::numeric_limits<float>::infinity();
                    vals[2 * d + c] = (c % 2 == 0) ? 1e-40f : -1e-40f;
                    vals[3 * d + c] = (c % 2 == 0) ? -0.0f : 0.0f;
                    vals[4 * d + c] = ((c % 7) - 3) * 0.125f * float(m_i + 1);
                }
                sblocks.emplace_back(vals.data(), mx::Shape{srows, d}, mx::float32);
            }
            Array ref_s(0.0f);
            {
                ScopedEnv env_off("VESPERFORGE_INKLING2_FUSED_BAR_NORM", "0");
                ref_s = block_attn_res_rms_norm_bf16_metal(sblocks, q, w, 1e-6f);
            }
            const uint64_t bs = block_attn_res_rms_norm_calls;
            Array got_s = block_attn_res_rms_norm_bf16_metal(sblocks, q, w, 1e-6f);
            check(block_attn_res_rms_norm_calls == bs + 1,
                  "block_attn_res_rms_norm_bf16_metal special-value rows must hit fused kernel");
            check(memcmp_equal(got_s, ref_s),
                  "block_attn_res_rms_norm_bf16_metal isolated special-value rows 0-ULP mismatch");
            check(all_finite(mx::slice(got_s, {2, 0}, {srows, d})),
                  "block_attn_res_rms_norm_bf16_metal finite special rows must stay finite");

            // M=1 isolated -0.0f and single-block qNaN parity.
            std::vector<Array> m1_blocks{sblocks[0]};
            Array ref_m1(0.0f);
            {
                ScopedEnv env_off("VESPERFORGE_INKLING2_FUSED_BAR_NORM", "0");
                ref_m1 = block_attn_res_rms_norm_bf16_metal(m1_blocks, q, w, 1e-6f);
            }
            const uint64_t bm1 = block_attn_res_rms_norm_calls;
            Array got_m1 = block_attn_res_rms_norm_bf16_metal(m1_blocks, q, w, 1e-6f);
            check(block_attn_res_rms_norm_calls == bm1 + 1,
                  "block_attn_res_rms_norm_bf16_metal M=1 special rows must hit fused kernel");
            check(memcmp_equal(got_m1, ref_m1),
                  "block_attn_res_rms_norm_bf16_metal M=1 special rows 0-ULP mismatch");
            check(all_finite(mx::slice(got_m1, {2, 0}, {srows, d})),
                  "block_attn_res_rms_norm_bf16_metal M=1 finite special rows must stay finite");
        }
    }

    // Negative guard checks: FP32 norm_weight, non-128-multiple width, mismatched shapes,
    // master toggle, lazy transpose, and direct CPU device fallback.
    {
        Array b128 = sample({2, 128}, 1101, mx::float32);
        Array q128 = sample({128}, 1102, mx::float32);
        Array w_f32 = sample({128}, 1103, mx::float32);
        Array w_bf16 = sample({128}, 1104, mx::bfloat16) + Array(1.0f, mx::bfloat16);
        Array b64 = sample({2, 64}, 1105, mx::float32);
        Array q64 = sample({64}, 1106, mx::float32);
        Array w64 = sample({64}, 1107, mx::bfloat16) + Array(1.0f, mx::bfloat16);
        std::vector<Array> v128{b128};
        std::vector<Array> v64{b64};

        Array ref_r1 = rms_norm_v2(block_attn_res_metal(v128, q128, 1e-6f), w_f32, 1e-6f);
        Array ref_r2 = rms_norm_v2(block_attn_res_metal(v64, q64, 1e-6f), w64, 1e-6f);
        const uint64_t b0 = block_attn_res_rms_norm_calls;
        Array r1 = block_attn_res_rms_norm_bf16_metal(v128, q128, w_f32, 1e-6f);
        Array r2 = block_attn_res_rms_norm_bf16_metal(v64, q64, w64, 1e-6f);
        check(memcmp_equal(r1, ref_r1), "FP32 weight BAR+norm fallback mismatch");
        check(memcmp_equal(r2, ref_r2), "non-128 width BAR+norm fallback mismatch");
        {
            ScopedEnv env_mix("VESPERFORGE_INKLING2_FUSED_MIXING", "0");
            Array r_mix = block_attn_res_rms_norm_bf16_metal(v128, q128, w_bf16, 1e-6f);
            Array ref_mix = rms_norm_v2(block_attn_res_metal(v128, q128, 1e-6f), w_bf16, 1e-6f);
            check(memcmp_equal(r_mix, ref_mix), "FUSED_MIXING=0 BAR+norm fallback mismatch");
        }
        {
            ScopedDevice cpu_dev(mx::Device::cpu);
            Array r3 = block_attn_res_rms_norm_bf16_metal(v128, q128, w_bf16, 1e-6f);
            Array ref_cpu = rms_norm_v2(block_attn_res(v128, std::nullopt, q128, 1e-6f), w_bf16, 1e-6f);
            check(memcmp_equal(r3, ref_cpu), "CPU fallback BAR+norm mismatch");
        }
        check(block_attn_res_rms_norm_calls == b0,
              "FP32 weight, non-128 width, FUSED_MIXING=0, and CPU must bypass fused BAR+norm");

        // Mismatched block shape guard must throw std::invalid_argument.
        bool threw = false;
        try {
            std::vector<Array> bad{b128, sample({3, 128}, 1110, mx::float32)};
            (void)block_attn_res_rms_norm_bf16_metal(bad, q128, w_bf16, 1e-6f);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "mismatched block shapes must throw std::invalid_argument");

        // Lazy non-contiguous (transposed) distinct blocks must hit fused kernel at 0 ULP.
        Array base_t0 = sample({128, 3}, 1108, mx::float32);
        Array base_t1 = sample({128, 3}, 1109, mx::float32);
        mx::eval({base_t0, base_t1});
        Array lazy_t0 = mx::transpose(base_t0);
        Array lazy_t1 = mx::transpose(base_t1);
        check(!lazy_t0.is_available() && !lazy_t1.is_available(),
              "lazy transposed BAR+norm inputs must remain unevaluated before call");
        std::vector<Array> vt{lazy_t0, lazy_t1};
        const uint64_t bt = block_attn_res_rms_norm_calls;
        Array got_t = block_attn_res_rms_norm_bf16_metal(vt, q128, w_bf16, 1e-6f);
        check(block_attn_res_rms_norm_calls == bt + 1,
              "lazy transpose BAR+norm must dispatch fused kernel");
        Array ref_t(0.0f);
        {
            ScopedEnv env_off("VESPERFORGE_INKLING2_FUSED_BAR_NORM", "0");
            ref_t = block_attn_res_rms_norm_bf16_metal(vt, q128, w_bf16, 1e-6f);
        }
        check(memcmp_equal(got_t, ref_t),
              "block_attn_res_rms_norm_bf16_metal lazy transpose 0-ULP mismatch");
    }

    // 2. Triple MC RMS scale+concat kernel: 0-ULP across d, rows, unaligned slices,
    //    rows==0, isolated special-value rows (including single-lane qNaN), lazy transpose,
    //    and negative guard fallbacks.
    for (int d : {128, 2304}) {
        for (int rows : {1, 8}) {
            Array xf = sample({rows, d}, 1201 + d + rows, mx::float32);
            Array mq = sample({rows, d}, 1202 + d + rows, mx::float32);
            Array mk = sample({rows, d}, 1203 + d + rows, mx::float32);
            Array mv = sample({rows, d}, 1204 + d + rows, mx::float32);
            std::array<Array, 3> ref{Array(0.0f), Array(0.0f), Array(0.0f)};
            {
                ScopedEnv env_off("VESPERFORGE_INKLING2_FUSED_MC_TRIPLE", "0");
                const uint64_t b0 = mc_rms_scale_concat_triple_calls;
                ref = mc_rms_scale_concat_triple_bf16_metal(xf, mq, mk, mv, 1e-6f);
                check(mc_rms_scale_concat_triple_calls == b0,
                      "VESPERFORGE_INKLING2_FUSED_MC_TRIPLE=0 must bypass fused triple kernel");
            }
            const uint64_t b1 = mc_rms_scale_concat_triple_calls;
            auto got = mc_rms_scale_concat_triple_bf16_metal(xf, mq, mk, mv, 1e-6f);
            check(mc_rms_scale_concat_triple_calls == b1 + 1,
                  "mc_rms_scale_concat_triple_bf16_metal must increment dispatch counter");
            for (int k = 0; k < 3; ++k) {
                check(memcmp_equal(got[k], ref[k]),
                      "mc_rms_scale_concat_triple_bf16_metal 0-ULP mismatch");
            }
            if (rows == 1) {
                const uint64_t bu = mc_rms_scale_concat_triple_calls;
                auto got_u = mc_rms_scale_concat_triple_bf16_metal(
                    make_unaligned(xf, {rows, d}), make_unaligned(mq, {rows, d}),
                    make_unaligned(mk, {rows, d}), make_unaligned(mv, {rows, d}), 1e-6f);
                check(mc_rms_scale_concat_triple_calls == bu + 1,
                      "mc_rms_scale_concat_triple_bf16_metal unaligned slice must hit fused kernel");
                for (int k = 0; k < 3; ++k) {
                    check(memcmp_equal(got_u[k], ref[k]),
                          "mc_rms_scale_concat_triple_bf16_metal unaligned slice 0-ULP mismatch");
                }
            }
        }
        // rows == 0 guard.
        {
            Array z = mx::zeros({0, d}, mx::float32);
            const uint64_t b0 = mc_rms_scale_concat_triple_calls;
            auto got = mc_rms_scale_concat_triple_bf16_metal(z, z, z, z, 1e-6f);
            mx::eval({got[0], got[1], got[2]});
            check(got[0].shape() == mx::Shape{0, d * 2} && got[0].dtype() == mx::bfloat16 &&
                      mc_rms_scale_concat_triple_calls == b0,
                  "mc_rms_scale_concat_triple_bf16_metal rows==0 must return cleanly");
        }
        // Isolated special-value rows + single-lane qNaN (only mk row 0 has qNaN; x/mq/mv finite).
        {
            constexpr int srows = 5;
            auto make_special = [&](float scale, bool inject_nan) {
                std::vector<float> vals(static_cast<size_t>(srows * d), 0.1f * scale);
                for (int c = 0; c < d; ++c) {
                    vals[0 * d + c] = (inject_nan && c == 5)
                        ? std::numeric_limits<float>::quiet_NaN()
                        : 0.25f * scale;
                    vals[1 * d + c] = (c % 2 == 0) ? std::numeric_limits<float>::infinity()
                                                   : -std::numeric_limits<float>::infinity();
                    vals[2 * d + c] = (c % 2 == 0) ? 1e-40f : -1e-40f;
                    vals[3 * d + c] = (c % 2 == 0) ? -0.0f : 0.0f;
                    vals[4 * d + c] = ((c % 5) - 2) * 0.2f * scale;
                }
                return Array(vals.data(), mx::Shape{srows, d}, mx::float32);
            };
            Array sx = make_special(1.0f, false);
            Array sq = make_special(1.5f, false);
            Array sk = make_special(2.0f, true);
            Array sv = make_special(2.5f, false);
            std::array<Array, 3> ref{Array(0.0f), Array(0.0f), Array(0.0f)};
            {
                ScopedEnv env_off("VESPERFORGE_INKLING2_FUSED_MC_TRIPLE", "0");
                ref = mc_rms_scale_concat_triple_bf16_metal(sx, sq, sk, sv, 1e-6f);
            }
            const uint64_t bs = mc_rms_scale_concat_triple_calls;
            auto got = mc_rms_scale_concat_triple_bf16_metal(sx, sq, sk, sv, 1e-6f);
            check(mc_rms_scale_concat_triple_calls == bs + 1,
                  "mc_rms_scale_concat_triple_bf16_metal special-value rows must hit fused kernel");
            for (int k = 0; k < 3; ++k) {
                check(memcmp_equal(got[k], ref[k]),
                      "mc_rms_scale_concat_triple_bf16_metal isolated special-value rows 0-ULP mismatch");
                check(all_finite(mx::slice(got[k], {2, 0}, {srows, d * 2})),
                      "mc_rms_scale_concat_triple_bf16_metal finite special rows must stay finite");
            }
            check(all_finite(mx::slice(got[0], {0, 0}, {1, d * 2})) &&
                      all_finite(mx::slice(got[2], {0, 0}, {1, d * 2})),
                  "single-lane qNaN in mk row 0 must not contaminate oq or ov row 0");
        }
    }
    // Negative guard checks and lazy transpose for triple MC kernel.
    {
        Array x64 = sample({2, 64}, 1250, mx::float32);
        Array x128 = sample({2, 128}, 1251, mx::float32);
        const uint64_t b0 = mc_rms_scale_concat_triple_calls;
        auto r1 = mc_rms_scale_concat_triple_bf16_metal(x64, x64, x64, x64, 1e-6f);
        mx::eval({r1[0], r1[1], r1[2]});
        {
            ScopedEnv env_mix("VESPERFORGE_INKLING2_FUSED_MIXING", "0");
            auto r_mix = mc_rms_scale_concat_triple_bf16_metal(x128, x128, x128, x128, 1e-6f);
            mx::eval({r_mix[0], r_mix[1], r_mix[2]});
        }
        {
            ScopedDevice cpu_dev(mx::Device::cpu);
            auto r2 = mc_rms_scale_concat_triple_bf16_metal(x128, x128, x128, x128, 1e-6f);
            mx::eval({r2[0], r2[1], r2[2]});
        }
        check(mc_rms_scale_concat_triple_calls == b0,
              "unsupported width, FUSED_MIXING=0, and CPU must bypass fused triple MC kernel");

        Array bx = sample({128, 3}, 1260, mx::float32);
        Array bq = sample({128, 3}, 1261, mx::float32);
        Array bk = sample({128, 3}, 1262, mx::float32);
        Array bv = sample({128, 3}, 1263, mx::float32);
        mx::eval({bx, bq, bk, bv});
        Array lx = mx::transpose(bx), lq = mx::transpose(bq),
              lk = mx::transpose(bk), lv = mx::transpose(bv);
        check(!lx.is_available() && !lq.is_available() && !lk.is_available() && !lv.is_available(),
              "lazy transposed triple MC inputs must remain unevaluated before call");
        const uint64_t bt = mc_rms_scale_concat_triple_calls;
        auto got_t = mc_rms_scale_concat_triple_bf16_metal(lx, lq, lk, lv, 1e-6f);
        check(mc_rms_scale_concat_triple_calls == bt + 1,
              "lazy transpose triple MC must dispatch fused kernel");
        std::array<Array, 3> ref_t{Array(0.0f), Array(0.0f), Array(0.0f)};
        {
            ScopedEnv env_off("VESPERFORGE_INKLING2_FUSED_MC_TRIPLE", "0");
            ref_t = mc_rms_scale_concat_triple_bf16_metal(lx, lq, lk, lv, 1e-6f);
        }
        for (int k = 0; k < 3; ++k) {
            check(memcmp_equal(got_t[k], ref_t[k]),
                  "mc_rms_scale_concat_triple_bf16_metal lazy transpose 0-ULP mismatch");
        }
    }

    // 3. Real production call chain (inkling2.cpp forward_prefill full + pruned last visit + decode):
    //    assert counters increment, env=0 stays at 0, and end-to-end logits match at 0 ULP.
    {
        Inkling2Config cfg = Inkling2Config::mini_synthetic();
        cfg.has_mtp = false;
        Inkling2Model model = build_fused_synthetic_model(cfg, 1300);
        const std::vector<int32_t> prompt = {3, 17, 42, 9, 88, 12, 55, 7};
        const std::vector<int32_t> long_prompt = {
            3, 17, 42, 9, 88, 12, 55, 7, 19, 64, 5, 31, 77, 14, 28, 93, 41, 6, 52, 11};

        Inkling2Session sess_ref(cfg), sess_ref_pruned(cfg);
        Array ref_prefill(0.0f), ref_decode(0.0f), ref_pruned(0.0f);
        {
            ScopedEnv env_bar("VESPERFORGE_INKLING2_FUSED_BAR_NORM", "0");
            ScopedEnv env_mc("VESPERFORGE_INKLING2_FUSED_MC_TRIPLE", "0");
            ScopedEnv env_bar_mc("VESPERFORGE_INKLING2_FUSED_BAR_MC", "0");
            const uint64_t bar0 = block_attn_res_rms_norm_calls;
            const uint64_t mc0 = mc_rms_scale_concat_triple_calls;
            ref_prefill = forward_prefill(model, sess_ref, prompt, vf::precision::exact, true);
            ref_decode = forward_prefill(model, sess_ref, std::vector<int32_t>{24}, vf::precision::exact, false);
            ref_pruned = forward_prefill(model, sess_ref_pruned, long_prompt, vf::precision::exact, false);
            mx::eval({ref_prefill, ref_decode, ref_pruned});
            check(block_attn_res_rms_norm_calls == bar0 && mc_rms_scale_concat_triple_calls == mc0,
                  "env=0 must keep both fused counters unchanged on production forward path");
        }

        const ScopedEnv separate("VESPERFORGE_INKLING2_FUSED_BAR_MC", "0");
        Inkling2Session sess_fused(cfg), sess_fused_pruned(cfg);
        const uint64_t bar1 = block_attn_res_rms_norm_calls;
        const uint64_t mc1 = mc_rms_scale_concat_triple_calls;
        Array got_prefill = forward_prefill(model, sess_fused, prompt, vf::precision::exact, true);
        Array got_decode = forward_prefill(model, sess_fused, std::vector<int32_t>{24}, vf::precision::exact, false);
        Array got_pruned = forward_prefill(model, sess_fused_pruned, long_prompt, vf::precision::exact, false);
        mx::eval({got_prefill, got_decode, got_pruned});
        check(block_attn_res_rms_norm_calls > bar1,
              "production forward path must dispatch block_attn_res_rms_norm_bf16_metal");
        check(mc_rms_scale_concat_triple_calls > mc1,
              "production forward path must dispatch mc_rms_scale_concat_triple_bf16_metal");
        check(memcmp_equal(got_prefill, ref_prefill),
              "production forward_prefill logits diverged from env=0 baseline");
        check(memcmp_equal(got_decode, ref_decode),
              "production forward_decode logits diverged from env=0 baseline");
        check(memcmp_equal(got_pruned, ref_pruned),
              "production pruned last-visit forward_prefill logits diverged from env=0 baseline");
    }

    std::cout << "PASS: block_attn_res_rms_norm and mc_rms_scale_concat_triple 0-ULP\n";
}

void test_sconv_qkv_r_prep_zero_ulp() {
    auto memcmp_equal = [](const Array& a, const Array& b) {
        if (a.dtype() != b.dtype() || a.shape() != b.shape()) return false;
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval({ac, bc});
        return std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0;
    };
    auto all_finite = [](const Array& a) {
        auto ok = mx::all(mx::isfinite(mx::astype(a, mx::float32)));
        mx::eval(ok);
        return ok.item<bool>();
    };
    // Build a 1D-flattened view whose underlying byte offset is exactly 4u (2 BF16 / 1 FP32 element).
    auto make_offset4 = [](const Array& src, const mx::Shape& shape) {
        const int pad = (src.dtype().size() == 2) ? 2 : 1;
        Array flat = mx::reshape(mx::contiguous(src), {static_cast<int>(src.size())});
        Array cat = mx::concatenate({mx::zeros({pad}, src.dtype()), flat}, 0);
        mx::eval(cat);
        Array sliced = mx::reshape(mx::slice(cat, {pad}, {pad + static_cast<int>(src.size())}), shape);
        mx::eval(sliced);
        check(sliced.flags().row_contiguous, "offset4 view must stay row_contiguous");
        check(reinterpret_cast<uintptr_t>(sliced.data<uint8_t>()) -
                  reinterpret_cast<uintptr_t>(cat.data<uint8_t>()) == 4u,
              "offset4 view must have exact 4-byte offset");
        check(reinterpret_cast<uintptr_t>(sliced.data<uint8_t>()) % 16u == 4u,
              "offset4 view must satisfy uintptr_t % 16u == 4u");
        return sliced;
    };

    // 1. Both production head_dim=128 (vec128 static_1l, static_ml, tiled_8, dynamic)
    //    and generic head_dim=32 across rows {1, 4, 8, 70} and lanes {1, 4}.
    for (int hd_mode : {128, 32}) {
        Inkling2Config cfg = (hd_mode == 128) ? Inkling2Config::inkling2_mini()
                                              : Inkling2Config::mini_synthetic();
        const int nq = cfg.num_attention_heads;
        const int nkv = cfg.num_key_value_heads;
        const int hd = cfg.head_dim;
        const int dr = cfg.d_rel;
        const int q_dim = cfg.q_dim();
        const int kv_dim = cfg.kv_dim();
        const int r_dim = cfg.rel_proj_in_dim();
        Array qs = sample({nq, hd}, 1400 + hd) + Array(1.0f, mx::bfloat16);
        Array rs = sample({nq, dr}, 1401 + hd) + Array(1.0f, mx::bfloat16);
        Array sw_k = sample({kv_dim, 1, 4}, 1402 + hd);
        Array sw_v = sample({kv_dim, 1, 4}, 1403 + hd);
        Array dw_k = sample({4, kv_dim}, 1404 + hd);
        Array dw_v = sample({4, kv_dim}, 1405 + hd);

        for (int rows : {1, 4, 8, 70}) {
            const int lanes = (rows == 1) ? 1 : 4;
            std::vector<int32_t> ends_vec =
                (rows == 1) ? std::vector<int32_t>{0, 1} :
                (rows == 4) ? std::vector<int32_t>{0, 1, 2, 3, 4} :
                (rows == 8) ? std::vector<int32_t>{0, 0, 3, 3, 8} :
                              std::vector<int32_t>{0, 5, 21, 43, 70};
            Array ends(ends_vec.data(), {static_cast<int>(ends_vec.size())}, mx::int32);
            const int packed_width = 2 * q_dim + r_dim + nq + 2 * kv_dim;
            Array packed = sample({rows, packed_width}, 1410 + hd + rows);
            ProjectionSlice q_sl(packed, 0, q_dim);
            ProjectionSlice r_sl(packed, q_dim, r_dim);
            ProjectionSlice sink_sl(packed, 2 * q_dim + r_dim, nq);
            ProjectionSlice k_sl(packed, 2 * q_dim + r_dim + nq, kv_dim);
            ProjectionSlice v_sl(packed, 2 * q_dim + r_dim + nq + kv_dim, kv_dim);
            Array k_dyn = sample({rows, nkv * 4}, 1420 + hd + rows);
            Array v_dyn = sample({rows, nkv * 4}, 1421 + hd + rows);
            Array tau = mx::random::uniform(0.6f, 1.4f, {rows}, mx::float32, mx::random::key(1422 + hd + rows));
            std::vector<Array> ks, vs;
            for (int l = 0; l < lanes; ++l) {
                ks.push_back(sample({3, kv_dim}, 1430 + hd + rows + l));
                vs.push_back(sample({3, kv_dim}, 1440 + hd + rows + l));
            }

            for (bool is_dyn : {false, true}) {
                for (bool use_tau : {false, true}) {
                    if (!is_dyn && use_tau && rows == 70) continue;
                    const Array& kw = is_dyn ? dw_k : sw_k;
                    const Array& vw = is_dyn ? dw_v : sw_v;
                    const std::optional<Array> kd = is_dyn ? std::optional<Array>(k_dyn) : std::nullopt;
                    const std::optional<Array> vd = is_dyn ? std::optional<Array>(v_dyn) : std::nullopt;
                    const std::optional<Array> t = use_tau ? std::optional<Array>(tau) : std::nullopt;

                    SconvQkvRPrepResult ref{Array(0.0f), Array(0.0f), Array(0.0f),
                                            Array(0.0f), Array(0.0f), Array(0.0f), lanes};
                    {
                        ScopedEnv env_off("VESPERFORGE_INKLING2_FUSED_SCONV_PREP", "0");
                        const uint64_t b0 = sconv_qkv_r_prep_calls.load(std::memory_order_relaxed);
                        ref = sconv_qkv_r_prep(q_sl, k_sl, v_sl, r_sl, sink_sl, ks, vs, ends,
                                               kw, vw, kd, vd, qs, rs, t, cfg);
                        check(sconv_qkv_r_prep_calls.load(std::memory_order_relaxed) == b0,
                              "VESPERFORGE_INKLING2_FUSED_SCONV_PREP=0 must bypass fused kernel");
                    }
                    const uint64_t b1 = sconv_qkv_r_prep_calls.load(std::memory_order_relaxed);
                    auto got = sconv_qkv_r_prep(q_sl, k_sl, v_sl, r_sl, sink_sl, ks, vs, ends,
                                                kw, vw, kd, vd, qs, rs, t, cfg);
                    check(sconv_qkv_r_prep_calls.load(std::memory_order_relaxed) == b1 + 1,
                          "sconv_qkv_r_prep must increment dispatch counter");
                    check(memcmp_equal(got.q, ref.q) && memcmp_equal(got.k, ref.k) &&
                              memcmp_equal(got.v, ref.v) && memcmp_equal(got.r, ref.r) &&
                              memcmp_equal(got.sink, ref.sink) &&
                              memcmp_equal(got.kv_history, ref.kv_history),
                          "sconv_qkv_r_prep 0-ULP mismatch against unfused baseline");
                    for (int l = 0; l < lanes; ++l) {
                        check(memcmp_equal(got.k_state(l), ref.k_state(l)) &&
                                  memcmp_equal(got.v_state(l), ref.v_state(l)),
                              "sconv_qkv_r_prep per-lane history state mismatch");
                    }
                }
            }
        }

        // 2. 1D flat offset == 4u + mx::eval parity check on all inputs across static_1l, static_ml, and dynamic.
        if (hd_mode == 128) {
            Array qs_u = make_offset4(qs, {nq, hd});
            Array rs_u = make_offset4(rs, {nq, dr});
            Array sw_k_u = make_offset4(sw_k, {kv_dim, 1, 4});
            Array sw_v_u = make_offset4(sw_v, {kv_dim, 1, 4});
            Array dw_k_u = make_offset4(dw_k, {4, kv_dim});
            Array dw_v_u = make_offset4(dw_v, {4, kv_dim});

            auto run_offset4_case = [&](int rows, int lanes, const std::vector<int32_t>& ev,
                                        bool is_dyn, bool use_tau, uint64_t seed_base,
                                        const char* label) {
                Array ends = make_offset4(Array(ev.data(), {static_cast<int>(ev.size())}, mx::int32),
                                          {static_cast<int>(ev.size())});
                Array q_u = make_offset4(sample({rows, q_dim}, seed_base + 0), {rows, q_dim});
                Array k_u = make_offset4(sample({rows, kv_dim}, seed_base + 1), {rows, kv_dim});
                Array v_u = make_offset4(sample({rows, kv_dim}, seed_base + 2), {rows, kv_dim});
                Array r_u = make_offset4(sample({rows, r_dim}, seed_base + 3), {rows, r_dim});
                Array s_u = make_offset4(sample({rows, nq}, seed_base + 4), {rows, nq});
                std::optional<Array> kd_u, vd_u, tau_u;
                if (is_dyn) {
                    kd_u = make_offset4(sample({rows, nkv * 4}, seed_base + 5), {rows, nkv * 4});
                    vd_u = make_offset4(sample({rows, nkv * 4}, seed_base + 6), {rows, nkv * 4});
                }
                if (use_tau) {
                    tau_u = make_offset4(
                        mx::random::uniform(0.7f, 1.3f, {rows}, mx::float32,
                                            mx::random::key(seed_base + 7)),
                        {rows});
                }
                std::vector<Array> ks_u, vs_u;
                for (int l = 0; l < lanes; ++l) {
                    ks_u.push_back(make_offset4(sample({3, kv_dim}, seed_base + 8 + l), {3, kv_dim}));
                    vs_u.push_back(make_offset4(sample({3, kv_dim}, seed_base + 12 + l), {3, kv_dim}));
                }
                const Array& kw_u = is_dyn ? dw_k_u : sw_k_u;
                const Array& vw_u = is_dyn ? dw_v_u : sw_v_u;

                SconvQkvRPrepResult ref_u{Array(0.0f), Array(0.0f), Array(0.0f),
                                          Array(0.0f), Array(0.0f), Array(0.0f), lanes};
                {
                    ScopedEnv env_off("VESPERFORGE_INKLING2_FUSED_SCONV_PREP", "0");
                    ref_u = sconv_qkv_r_prep(q_u, k_u, v_u, r_u, s_u, ks_u, vs_u, ends,
                                             kw_u, vw_u, kd_u, vd_u, qs_u, rs_u, tau_u, cfg);
                }
                const uint64_t b = sconv_qkv_r_prep_calls.load(std::memory_order_relaxed);
                auto got_u = sconv_qkv_r_prep(q_u, k_u, v_u, r_u, s_u, ks_u, vs_u, ends,
                                              kw_u, vw_u, kd_u, vd_u, qs_u, rs_u, tau_u, cfg);
                check(sconv_qkv_r_prep_calls.load(std::memory_order_relaxed) == b + 1, label);
                check(memcmp_equal(got_u.q, ref_u.q) && memcmp_equal(got_u.k, ref_u.k) &&
                          memcmp_equal(got_u.v, ref_u.v) && memcmp_equal(got_u.r, ref_u.r) &&
                          memcmp_equal(got_u.sink, ref_u.sink) &&
                          memcmp_equal(got_u.kv_history, ref_u.kv_history),
                      label);
            };

            run_offset4_case(1, 1, {0, 1}, false, false, 1480,
                             "sconv_qkv_r_prep static_1l 1D offset==4u dispatch/0-ULP mismatch");
            run_offset4_case(4, 2, {0, 2, 4}, false, false, 1490,
                             "sconv_qkv_r_prep static_ml 1D offset==4u dispatch/0-ULP mismatch");
            run_offset4_case(4, 2, {0, 2, 4}, true, true, 1500,
                             "sconv_qkv_r_prep dynamic 1D offset==4u dispatch/0-ULP mismatch");
        }

        // 3. Row-isolated qNaN / +/-Inf / subnormal / -0.0f across 4 lanes (no cross-lane contamination).
        {
            const int rows = 4, lanes = 4;
            const std::array<int32_t, 5> ev{0, 1, 2, 3, 4};
            Array ends(ev.data(), {5}, mx::int32);
            auto make_poisoned = [&](int width, uint64_t seed) {
                Array base = sample({rows, width}, seed);
                mx::eval(base);
                std::vector<uint16_t> u16(base.size());
                std::memcpy(u16.data(), base.data<void>(), base.nbytes());
                // Lane 0 (row 0): qNaN in element 5
                u16[0 * width + std::min(5, width - 1)] = 0x7fc0u;
                // Lane 1 (row 1): +Inf / -Inf
                u16[1 * width + 0] = 0x7f80u;
                u16[1 * width + std::min(1, width - 1)] = 0xff80u;
                // Lane 2 (row 2): -0.0 and subnormal
                for (int c = 0; c < width; ++c) {
                    u16[2 * width + c] = (c % 2 == 0) ? 0x8000u : 0x0001u;
                }
                // Lane 3 (row 3): normal finite values from sample()
                return mx::view(Array(u16.data(), {rows, width}, mx::uint16), mx::bfloat16);
            };
            Array qp = make_poisoned(q_dim, 1520 + hd);
            Array kp = make_poisoned(kv_dim, 1521 + hd);
            Array vp = make_poisoned(kv_dim, 1522 + hd);
            Array rp = make_poisoned(r_dim, 1523 + hd);
            Array sp = sample({rows, nq}, 1524 + hd);
            std::vector<Array> ks, vs;
            for (int l = 0; l < lanes; ++l) {
                ks.push_back(sample({3, kv_dim}, 1530 + hd + l));
                vs.push_back(sample({3, kv_dim}, 1540 + hd + l));
            }
            for (bool is_dyn : {false, true}) {
                Array kd = sample({rows, nkv * 4}, 1550 + hd);
                Array vd = sample({rows, nkv * 4}, 1551 + hd);
                const Array& kw = is_dyn ? dw_k : sw_k;
                const Array& vw = is_dyn ? dw_v : sw_v;
                SconvQkvRPrepResult ref_p{Array(0.0f), Array(0.0f), Array(0.0f),
                                          Array(0.0f), Array(0.0f), Array(0.0f), lanes};
                {
                    ScopedEnv env_off("VESPERFORGE_INKLING2_FUSED_SCONV_PREP", "0");
                    ref_p = sconv_qkv_r_prep(
                        qp, kp, vp, rp, sp, ks, vs, ends, kw, vw,
                        is_dyn ? std::optional<Array>(kd) : std::nullopt,
                        is_dyn ? std::optional<Array>(vd) : std::nullopt,
                        qs, rs, std::nullopt, cfg);
                }
                auto got_p = sconv_qkv_r_prep(
                    qp, kp, vp, rp, sp, ks, vs, ends, kw, vw,
                    is_dyn ? std::optional<Array>(kd) : std::nullopt,
                    is_dyn ? std::optional<Array>(vd) : std::nullopt,
                    qs, rs, std::nullopt, cfg);
                check(memcmp_equal(got_p.q, ref_p.q) && memcmp_equal(got_p.k, ref_p.k) &&
                          memcmp_equal(got_p.v, ref_p.v) && memcmp_equal(got_p.r, ref_p.r) &&
                          memcmp_equal(got_p.sink, ref_p.sink) &&
                          memcmp_equal(got_p.kv_history, ref_p.kv_history),
                      "sconv_qkv_r_prep poisoned special-value rows 0-ULP mismatch");
                // Lane 2 (-0.0 / subnormal) and Lane 3 (normal finite) must remain 100% finite.
                check(all_finite(mx::slice(got_p.q, {2, 0, 0}, {4, nq, hd})) &&
                          all_finite(mx::slice(got_p.k, {2, 0, 0}, {4, nkv, hd})) &&
                          all_finite(mx::slice(got_p.v, {2, 0, 0}, {4, nkv, hd})) &&
                          all_finite(mx::slice(got_p.r, {2, 0, 0}, {4, nq, dr})) &&
                          all_finite(got_p.k_state(3)) && all_finite(got_p.v_state(3)),
                      "qNaN/Inf in lane 0..1 contaminated finite lanes 2..3");
            }
        }
    }

    // 4. Negative guards (rows==0, hd>128, FUSED_MIXING=0, CPU device) + production call chain.
    {
        Inkling2Config cfg = Inkling2Config::mini_synthetic();
        const int nq = cfg.num_attention_heads, nkv = cfg.num_key_value_heads;
        const int hd = cfg.head_dim, dr = cfg.d_rel;
        const std::array<int32_t, 2> e0{0, 0}, e1{0, 2};
        std::vector<Array> st{sample({3, nkv * hd}, 1600)};
        Array qs = sample({nq, hd}, 1601), rs = sample({nq, dr}, 1602);
        Array sw = sample({nkv * hd, 1, 4}, 1603);
        const uint64_t b0 = sconv_qkv_r_prep_calls.load(std::memory_order_relaxed);
        auto z = sconv_qkv_r_prep(
            mx::zeros({0, nq * hd}, mx::bfloat16), mx::zeros({0, nkv * hd}, mx::bfloat16),
            mx::zeros({0, nkv * hd}, mx::bfloat16), mx::zeros({0, nq * dr}, mx::bfloat16),
            mx::zeros({0, nq}, mx::bfloat16), st, st, Array(e0.data(), {2}, mx::int32),
            sw, sw, std::nullopt, std::nullopt, qs, rs, std::nullopt, cfg);
        mx::eval({z.q, z.k, z.v, z.r, z.sink, z.kv_history});
        check(z.q.shape() == mx::Shape{0, nq, hd} &&
                  sconv_qkv_r_prep_calls.load(std::memory_order_relaxed) == b0,
              "rows==0 must return cleanly without dispatching");
        {
            ScopedEnv env_mix("VESPERFORGE_INKLING2_FUSED_MIXING", "0");
            auto fb = sconv_qkv_r_prep(
                sample({2, nq * hd}, 1610), sample({2, nkv * hd}, 1611),
                sample({2, nkv * hd}, 1612), sample({2, nq * dr}, 1613),
                sample({2, nq}, 1614), st, st, Array(e1.data(), {2}, mx::int32),
                sw, sw, std::nullopt, std::nullopt, qs, rs, std::nullopt, cfg);
            mx::eval({fb.q, fb.k, fb.v, fb.r, fb.sink, fb.kv_history});
        }
        check(sconv_qkv_r_prep_calls.load(std::memory_order_relaxed) == b0,
              "FUSED_MIXING=0 must bypass sconv_qkv_r_prep");

        // hd = 160 (> 128) GPU fallback must bypass fused kernel and stay 0-ULP vs env=0.
        {
            Inkling2Config cfg160 = cfg;
            cfg160.head_dim = 160;
            const int hd160 = cfg160.head_dim;
            std::vector<Array> st160{sample({3, nkv * hd160}, 1615)};
            Array q160 = sample({2, nq * hd160}, 1616);
            Array k160 = sample({2, nkv * hd160}, 1617);
            Array v160 = sample({2, nkv * hd160}, 1618);
            Array r160 = sample({2, nq * dr}, 1619);
            Array s160 = sample({2, nq}, 1620);
            Array qs160 = sample({nq, hd160}, 1621);
            Array sw160 = sample({nkv * hd160, 1, 4}, 1622);
            SconvQkvRPrepResult ref160{Array(0.0f), Array(0.0f), Array(0.0f),
                                       Array(0.0f), Array(0.0f), Array(0.0f), 1};
            {
                ScopedEnv env_off("VESPERFORGE_INKLING2_FUSED_SCONV_PREP", "0");
                ref160 = sconv_qkv_r_prep(q160, k160, v160, r160, s160, st160, st160,
                                          Array(e1.data(), {2}, mx::int32), sw160, sw160,
                                          std::nullopt, std::nullopt, qs160, rs, std::nullopt, cfg160);
            }
            auto got160 = sconv_qkv_r_prep(q160, k160, v160, r160, s160, st160, st160,
                                           Array(e1.data(), {2}, mx::int32), sw160, sw160,
                                           std::nullopt, std::nullopt, qs160, rs, std::nullopt, cfg160);
            check(sconv_qkv_r_prep_calls.load(std::memory_order_relaxed) == b0,
                  "hd=160 must bypass sconv_qkv_r_prep on GPU");
            check(memcmp_equal(got160.q, ref160.q) && memcmp_equal(got160.k, ref160.k) &&
                      memcmp_equal(got160.v, ref160.v) && memcmp_equal(got160.r, ref160.r) &&
                      memcmp_equal(got160.sink, ref160.sink) &&
                      memcmp_equal(got160.kv_history, ref160.kv_history),
                  "hd=160 GPU fallback 0-ULP mismatch");
        }

        // CPU device guard must bypass fused Metal kernel.
        {
            ScopedDevice cpu_dev(mx::Device::cpu);
            auto fb_cpu = sconv_qkv_r_prep(
                sample({2, nq * hd}, 1625), sample({2, nkv * hd}, 1626),
                sample({2, nkv * hd}, 1627), sample({2, nq * dr}, 1628),
                sample({2, nq}, 1629), st, st, Array(e1.data(), {2}, mx::int32),
                sw, sw, std::nullopt, std::nullopt, qs, rs, std::nullopt, cfg);
            mx::eval({fb_cpu.q, fb_cpu.k, fb_cpu.v, fb_cpu.r, fb_cpu.sink, fb_cpu.kv_history});
        }
        check(sconv_qkv_r_prep_calls.load(std::memory_order_relaxed) == b0,
              "CPU device must bypass sconv_qkv_r_prep");

        // Production forward_prefill + forward_decode_batch 0-ULP parity + prewarm_decode counter guard.
        cfg.has_mtp = false;
        Inkling2Model model = build_fused_synthetic_model(cfg, 1620);
        {
            const uint64_t sconv_before = sconv_qkv_r_prep_calls.load(std::memory_order_relaxed);
            const uint64_t qkv_before = qkv_r_prep_1p_calls.load(std::memory_order_relaxed);
            prewarm_decode(model);
            check(sconv_qkv_r_prep_calls.load(std::memory_order_relaxed) == sconv_before &&
                      qkv_r_prep_1p_calls.load(std::memory_order_relaxed) == qkv_before,
                  "prewarm_decode must not perturb sconv_qkv_r_prep / qkv_r_prep_1p counters");
        }
        const std::vector<int32_t> prompt = {4, 15, 29, 7, 61, 11, 38, 2};
        Inkling2Session s_ref0(cfg), s_ref1(cfg);
        Array ref_p(0.0f), ref_d(0.0f);
        {
            ScopedEnv env_off("VESPERFORGE_INKLING2_FUSED_SCONV_PREP", "0");
            const uint64_t c0 = sconv_qkv_r_prep_calls.load(std::memory_order_relaxed);
            ref_p = forward_prefill(model, s_ref0, prompt, vf::precision::exact, true);
            (void)forward_prefill(model, s_ref1, std::vector<int32_t>{9, 22, 5}, vf::precision::exact, false);
            std::vector<Inkling2Session*> batch_ref{&s_ref0, &s_ref1};
            ref_d = forward_decode_batch(model, batch_ref, std::vector<int32_t>{13, 27}, vf::precision::exact);
            mx::eval({ref_p, ref_d});
            check(sconv_qkv_r_prep_calls.load(std::memory_order_relaxed) == c0,
                  "env=0 must keep sconv_qkv_r_prep_calls unchanged on production path");
        }
        Inkling2Session s_got0(cfg), s_got1(cfg);
        const uint64_t c1 = sconv_qkv_r_prep_calls.load(std::memory_order_relaxed);
        Array got_p = forward_prefill(model, s_got0, prompt, vf::precision::exact, true);
        (void)forward_prefill(model, s_got1, std::vector<int32_t>{9, 22, 5}, vf::precision::exact, false);
        std::vector<Inkling2Session*> batch_got{&s_got0, &s_got1};
        Array got_d = forward_decode_batch(model, batch_got, std::vector<int32_t>{13, 27}, vf::precision::exact);
        mx::eval({got_p, got_d});
        check(sconv_qkv_r_prep_calls.load(std::memory_order_relaxed) > c1,
              "production forward path must dispatch sconv_qkv_r_prep");
        check(memcmp_equal(got_p, ref_p),
              "production forward_prefill diverged with fused sconv_qkv_r_prep");
        check(memcmp_equal(got_d, ref_d),
              "production forward_decode_batch diverged with fused sconv_qkv_r_prep");
    }

    std::cout << "PASS: sconv_qkv_r_prep 0-ULP (offset==4u, row-isolated qNaN, guards, production)\n";
}

void test_gate_attn_lanes_and_sconv_f32_zero_ulp() {
    auto memcmp_equal = [](const Array& a, const Array& b) {
        if (a.dtype() != b.dtype() || a.shape() != b.shape()) return false;
        Array ac = a.flags().row_contiguous ? a : mx::contiguous(a);
        Array bc = b.flags().row_contiguous ? b : mx::contiguous(b);
        mx::eval({ac, bc});
        return std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0;
    };
    auto all_finite = [](const Array& a) {
        auto ok = mx::all(mx::isfinite(mx::astype(a, mx::float32)));
        mx::eval(ok);
        return ok.item<bool>();
    };
    auto make_offset4 = [](const Array& src, const mx::Shape& shape) {
        const int pad = (src.dtype().size() == 2) ? 2 : 1;
        Array flat = mx::reshape(mx::contiguous(src), {static_cast<int>(src.size())});
        Array cat = mx::concatenate({mx::zeros({pad}, src.dtype()), flat}, 0);
        mx::eval(cat);
        Array sliced = mx::reshape(mx::slice(cat, {pad}, {pad + static_cast<int>(src.size())}), shape);
        mx::eval(sliced);
        check(sliced.flags().row_contiguous, "offset4 view must stay row_contiguous");
        check(sliced.offset() == 4u, "offset4 view must have arr.offset() == 4u");
        check(reinterpret_cast<uintptr_t>(sliced.data<uint8_t>()) % 16u == 4u,
              "offset4 view must satisfy uintptr_t % 16u == 4u");
        return sliced;
    };

    // 1. gate_attn_lanes_metal parity across W=1..5, ragged rows, empty lane, and packed gate offset.
    {
        constexpr int cols = 64;
        constexpr int gate_stride = 96;
        constexpr int gate_offset = 16;
        const std::vector<std::vector<int>> lane_configs = {
            {7},
            {5, 9},
            {3, 0, 11},
            {4, 7, 13, 6},
            {0, 5, 0, 8},
            {2, 3, 4, 5, 6},
        };
        uint64_t seed = 3100;
        for (const auto& lens : lane_configs) {
            std::vector<Array> lanes;
            int total = 0;
            for (int r : lens) {
                lanes.push_back(r > 0 ? sample({r, cols}, seed++) : mx::zeros({0, cols}, mx::bfloat16));
                total += r;
            }
            Array gate_buf = sample({total, gate_stride}, seed++);
            ProjectionSlice gate(gate_buf, gate_offset, cols);
            Array ref = gate_attn_metal(
                lanes.size() == 1 ? lanes[0] : mx::concatenate(lanes, 0), gate);
            const uint64_t before = gate_attn_lanes_calls;
            Array got = gate_attn_lanes_metal(lanes, gate);
            mx::eval({ref, got});
            const bool expect_fused = (lens.size() >= 2 && lens.size() <= 4);
            check((gate_attn_lanes_calls - before) == (expect_fused ? 1u : 0u),
                  "gate_attn_lanes_metal dispatch counter mismatch");
            check(memcmp_equal(got, ref), "gate_attn_lanes_metal 0-ULP mismatch");
        }

        // Dynamic ENV=0 escape hatch and CPU ScopedDevice fallback.
        std::vector<Array> lanes4;
        for (int i = 0; i < 4; ++i) lanes4.push_back(sample({4 + i, cols}, 3200 + i));
        Array gate4_buf = sample({22, gate_stride}, 3210);
        ProjectionSlice gate4(gate4_buf, gate_offset, cols);
        Array ref_gpu = gate_attn_metal(mx::concatenate(lanes4, 0), gate4);
        {
            ScopedEnv env_off("VESPERFORGE_INKLING2_GATE_LANES", "0");
            const uint64_t b0 = gate_attn_lanes_calls;
            Array fb = gate_attn_lanes_metal(lanes4, gate4);
            mx::eval(fb);
            check(gate_attn_lanes_calls == b0, "VESPERFORGE_INKLING2_GATE_LANES=0 must bypass fused kernel");
            check(memcmp_equal(fb, ref_gpu), "VESPERFORGE_INKLING2_GATE_LANES=0 0-ULP mismatch");
        }
        {
            ScopedEnv env_mix("VESPERFORGE_INKLING2_FUSED_MIXING", "0");
            const uint64_t b0 = gate_attn_lanes_calls;
            Array fb = gate_attn_lanes_metal(lanes4, gate4);
            mx::eval(fb);
            check(gate_attn_lanes_calls == b0, "VESPERFORGE_INKLING2_FUSED_MIXING=0 must bypass gate_attn_lanes");
            check(memcmp_equal(fb, ref_gpu), "VESPERFORGE_INKLING2_FUSED_MIXING=0 gate_attn_lanes mismatch");
        }
        {
            ScopedDevice cpu_dev(mx::Device::cpu);
            const uint64_t b0 = gate_attn_lanes_calls;
            Array cpu_out = gate_attn_lanes_metal(lanes4, gate4);
            mx::eval(cpu_out);
            check(gate_attn_lanes_calls == b0, "CPU device must bypass gate_attn_lanes_metal");
            check(memcmp_equal(cpu_out, ref_gpu), "CPU gate_attn_lanes_metal 0-ULP mismatch");
        }

        // True 4B 1D flat slice alignment check (offset() == 4u && ptr % 16 == 4u).
        {
            std::vector<Array> lanes_u;
            for (int i = 0; i < 4; ++i) {
                lanes_u.push_back(make_offset4(lanes4[static_cast<size_t>(i)], {4 + i, cols}));
            }
            Array gate_u_buf = make_offset4(gate4_buf, {22, gate_stride});
            ProjectionSlice gate_u(gate_u_buf, gate_offset, cols);
            const uint64_t b0 = gate_attn_lanes_calls;
            Array got_u = gate_attn_lanes_metal(lanes_u, gate_u);
            mx::eval(got_u);
            check(gate_attn_lanes_calls == b0 + 1, "gate_attn_lanes_metal offset==4u must dispatch fused");
            check(memcmp_equal(got_u, ref_gpu), "gate_attn_lanes_metal offset==4u 0-ULP mismatch");
        }

        // Lane 1 qNaN / +-Inf / -0.0f / subnormal isolation.
        {
            std::vector<float> bad(static_cast<size_t>(5 * cols), 0.0f);
            const float specials[5] = {
                std::numeric_limits<float>::quiet_NaN(),
                std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity(),
                -0.0f,
                1e-38f,
            };
            for (size_t i = 0; i < bad.size(); ++i) bad[i] = specials[i % 5];
            Array poison_lane = mx::astype(Array(bad.data(), {5, cols}, mx::float32), mx::bfloat16);
            std::vector<Array> poisoned = lanes4;
            poisoned[1] = poison_lane;
            Array got_p = gate_attn_lanes_metal(poisoned, gate4);
            mx::eval(got_p);
            // Clean lanes: lane 0 [0, 4), lane 2 [9, 15), lane 3 [15, 22).
            Array l0 = mx::slice(got_p, {0, 0}, {4, cols});
            Array l23 = mx::slice(got_p, {9, 0}, {22, cols});
            Array r0 = mx::slice(ref_gpu, {0, 0}, {4, cols});
            Array r23 = mx::slice(ref_gpu, {9, 0}, {22, cols});
            check(all_finite(l0) && all_finite(l23), "Lane 1 qNaN/Inf leaked into clean lanes of gate_attn_lanes");
            check(memcmp_equal(l0, r0) && memcmp_equal(l23, r23),
                  "Clean lanes diverged when Lane 1 was poisoned in gate_attn_lanes");
        }

        // Negative guards: empty lanes, bad shape, empty 0-row lanes.
        bool threw_empty = false;
        try {
            std::vector<Array> none;
            (void)gate_attn_lanes_metal(none, gate4);
        } catch (const std::invalid_argument&) {
            threw_empty = true;
        }
        check(threw_empty, "gate_attn_lanes_metal must throw on empty lanes");

        bool threw_mismatch = false;
        try {
            std::vector<Array> bad_cols{sample({2, cols}, 3220), sample({2, cols + 4}, 3221)};
            (void)gate_attn_lanes_metal(bad_cols, ProjectionSlice(sample({4, cols}, 3222)));
        } catch (const std::invalid_argument&) {
            threw_mismatch = true;
        }
        check(threw_mismatch, "gate_attn_lanes_metal must throw on mismatched lane cols");

        std::vector<Array> zero_lanes{mx::zeros({0, cols}, mx::bfloat16), mx::zeros({0, cols}, mx::bfloat16)};
        Array zero_out = gate_attn_lanes_metal(zero_lanes, ProjectionSlice(mx::zeros({0, cols}, mx::bfloat16)));
        mx::eval(zero_out);
        check(zero_out.shape(0) == 0 && zero_out.shape(1) == cols && zero_out.dtype() == mx::bfloat16,
              "gate_attn_lanes_metal 0-row output shape/dtype mismatch");
    }

    // 2. static_sconv_batch_f32 parity across scalar (rows < 64) and vectorized (rows >= 64),
    //    4B 1D slice, Lane 1 qNaN isolation, ENV=0, CPU fallback, and negative guards.
    {
        constexpr int cols = 64;
        constexpr int x_stride = 96;
        constexpr int x_offset = 12;
        StaticSconvWeights sw;
        sw.weight = sample({cols, 1, 4}, 3300);

        for (int base_rows : {12, 72}) {
            const int l0 = base_rows / 4;
            const int l1 = base_rows / 4 + 1;
            const int l2 = base_rows / 4 - 1;
            const std::array<int32_t, 5> ends_vec{0, l0, l0 + l1, l0 + l1 + l2, base_rows};
            Array ends(ends_vec.data(), {5}, mx::int32);
            Array x_buf = sample({base_rows, x_stride}, 3310 + base_rows);
            ProjectionSlice x_slice(x_buf, x_offset, cols);
            std::vector<Array> states;
            for (int i = 0; i < 4; ++i) states.push_back(sample({3, cols}, 3320 + base_rows + i));

            SconvBatch ref_bf16 = static_sconv_batch(x_slice, states, ends, sw);
            Array ref_f32 = mx::astype(ref_bf16.output, mx::float32);
            const uint64_t b0 = sconv_f32_calls;
            SconvBatch got = static_sconv_batch_f32(x_slice, states, ends, sw);
            mx::eval({ref_f32, ref_bf16.history, got.output, got.history});
            check(sconv_f32_calls == b0 + 1, "static_sconv_batch_f32 must increment sconv_f32_calls");
            check(got.output.dtype() == mx::float32 && got.history.dtype() == mx::bfloat16,
                  "static_sconv_batch_f32 output dtypes mismatch");
            check(memcmp_equal(got.output, ref_f32) && memcmp_equal(got.history, ref_bf16.history),
                  "static_sconv_batch_f32 0-ULP mismatch");

            // ENV=0 escape hatch.
            {
                ScopedEnv env_off("VESPERFORGE_INKLING2_SCONV_F32", "0");
                const uint64_t c0 = sconv_f32_calls;
                SconvBatch fb = static_sconv_batch_f32(x_slice, states, ends, sw);
                mx::eval({fb.output, fb.history});
                check(sconv_f32_calls == c0, "VESPERFORGE_INKLING2_SCONV_F32=0 must bypass sconv_f32");
                check(memcmp_equal(fb.output, ref_f32) && memcmp_equal(fb.history, ref_bf16.history),
                      "VESPERFORGE_INKLING2_SCONV_F32=0 0-ULP mismatch");
            }
            // CPU ScopedDevice fallback.
            {
                ScopedDevice cpu_dev(mx::Device::cpu);
                const uint64_t c0 = sconv_f32_calls;
                SconvBatch cpu_r = static_sconv_batch_f32(x_slice, states, ends, sw);
                mx::eval({cpu_r.output, cpu_r.history});
                check(sconv_f32_calls == c0, "CPU device must bypass static_sconv_batch_f32 Metal kernel");
                check(memcmp_equal(cpu_r.output, ref_f32) && memcmp_equal(cpu_r.history, ref_bf16.history),
                      "CPU static_sconv_batch_f32 0-ULP mismatch");
            }
            // True 4B 1D flat slice alignment check.
            {
                Array x_u = make_offset4(x_buf, {base_rows, x_stride});
                std::vector<Array> st_u;
                for (const auto& s : states) st_u.push_back(make_offset4(s, {3, cols}));
                StaticSconvWeights sw_u;
                sw_u.weight = make_offset4(sw.weight, {cols, 1, 4});
                SconvBatch got_u = static_sconv_batch_f32(ProjectionSlice(x_u, x_offset, cols), st_u, ends, sw_u);
                mx::eval({got_u.output, got_u.history});
                check(memcmp_equal(got_u.output, ref_f32) && memcmp_equal(got_u.history, ref_bf16.history),
                      "static_sconv_batch_f32 offset==4u 0-ULP mismatch");
            }
            // Lane 1 qNaN / +-Inf / -0.0f / subnormal isolation.
            {
                std::vector<float> bad_s(static_cast<size_t>(3 * cols), 0.0f);
                const float specials[5] = {
                    std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::infinity(),
                    -std::numeric_limits<float>::infinity(),
                    -0.0f,
                    1e-38f,
                };
                for (size_t i = 0; i < bad_s.size(); ++i) bad_s[i] = specials[i % 5];
                std::vector<Array> st_p = states;
                st_p[1] = mx::astype(Array(bad_s.data(), {3, cols}, mx::float32), mx::bfloat16);
                SconvBatch got_p = static_sconv_batch_f32(x_slice, st_p, ends, sw);
                mx::eval({got_p.output, got_p.history});
                Array o0 = mx::slice(got_p.output, {0, 0}, {l0, cols});
                Array o23 = mx::slice(got_p.output, {l0 + l1, 0}, {base_rows, cols});
                Array r0 = mx::slice(ref_f32, {0, 0}, {l0, cols});
                Array r23 = mx::slice(ref_f32, {l0 + l1, 0}, {base_rows, cols});
                check(all_finite(o0) && all_finite(o23),
                      "Lane 1 qNaN/Inf leaked into clean lanes of static_sconv_batch_f32");
                check(memcmp_equal(o0, r0) && memcmp_equal(o23, r23),
                      "Clean lanes diverged when Lane 1 was poisoned in static_sconv_batch_f32");
                check(memcmp_equal(got_p.state(0), ref_bf16.state(0)) &&
                          memcmp_equal(got_p.state(2), ref_bf16.state(2)) &&
                          memcmp_equal(got_p.state(3), ref_bf16.state(3)),
                      "Clean lane history diverged when Lane 1 was poisoned in static_sconv_batch_f32");
            }
        }

        // Negative guard: invalid lanes count.
        bool threw_lanes = false;
        try {
            std::vector<Array> five(5, sample({3, cols}, 3399));
            const int32_t e5[] = {0, 1, 2, 3, 4, 5};
            (void)static_sconv_batch_f32(
                ProjectionSlice(sample({5, cols}, 3398)), five, Array(e5, {6}, mx::int32), sw);
        } catch (const std::invalid_argument&) {
            threw_lanes = true;
        }
        check(threw_lanes, "static_sconv_batch_f32 must throw when lanes > 4");
    }

    // 3. Production forward_prefill_cohort (run_logical_visit + run_pruned_last_visit)
    //    0-ULP parity and prewarm_decode counter restoration.
    {
        auto cfg = Inkling2Config::mini_synthetic();
        cfg.has_mtp = false;
        Inkling2Model model = build_fused_synthetic_model(cfg, 3400);

        // prewarm_decode must restore all gate_attn / sconv counters with zero delta.
        {
            const uint64_t gl0 = gate_attn_lanes_calls;
            const uint64_t gv0 = gate_attn_vec_calls;
            const uint64_t sv0 = sconv_vec_calls;
            const uint64_t sf0 = sconv_f32_calls;
            prewarm_decode(model);
            check(gate_attn_lanes_calls == gl0 && gate_attn_vec_calls == gv0 &&
                      sconv_vec_calls == sv0 && sconv_f32_calls == sf0,
                  "prewarm_decode must restore gate_attn_lanes / gate_attn_vec / sconv_vec / sconv_f32 counters");
        }

        const std::vector<int32_t> p0 = {4, 15, 29, 7, 61, 11, 38, 2, 19, 44};
        const std::vector<int32_t> p1 = {9, 22, 5, 31, 14, 27};
        const std::vector<int32_t> p2 = {1, 8, 17, 25, 33, 41, 49, 57};

        auto run_cohort = [&](bool full_logits) {
            Inkling2Session s0(cfg), s1(cfg), s2(cfg);
            const std::array<PrefillLane, 3> lanes{{
                {&s0, p0, 0, true},
                {&s1, p1, 0, true},
                {&s2, p2, 0, true},
            }};
            Array logits = forward_prefill_cohort(model, lanes, vf::precision::exact, full_logits);
            mx::eval(logits);
            return logits;
        };

        for (bool full_logits : {false, true}) {
            Array ref(0.0f);
            {
                ScopedEnv off_gate("VESPERFORGE_INKLING2_GATE_LANES", "0");
                ScopedEnv off_sconv("VESPERFORGE_INKLING2_SCONV_F32", "0");
                const uint64_t gl0 = gate_attn_lanes_calls;
                const uint64_t sf0 = sconv_f32_calls;
                ref = run_cohort(full_logits);
                check(gate_attn_lanes_calls == gl0 && sconv_f32_calls == sf0,
                      "ENV=0 must keep gate_attn_lanes_calls and sconv_f32_calls unchanged in cohort prefill");
            }
            const uint64_t gl1 = gate_attn_lanes_calls;
            const uint64_t sf1 = sconv_f32_calls;
            Array got = run_cohort(full_logits);
            check(gate_attn_lanes_calls > gl1 && sconv_f32_calls > sf1,
                  "production forward_prefill_cohort must dispatch gate_attn_lanes_metal and static_sconv_batch_f32");
            check(memcmp_equal(got, ref),
                  "production forward_prefill_cohort diverged with gate_attn_lanes / static_sconv_batch_f32");
        }
    }

    std::cout << "PASS: gate_attn_lanes + static_sconv_batch_f32 0-ULP (offset==4u, Lane1 qNaN, prewarm, cohort)\n";
}

template <typename Call>
size_t transient_peak(const Call& call) {
    mx::synchronize();
    mx::clear_cache();
    const size_t base = mx::get_active_memory();
    mx::reset_peak_memory();
    {
        auto out = call();
        mx::eval(out);
        mx::synchronize();
    }
    return mx::get_peak_memory() - base;
}

std::vector<Array> global_mix(std::span<const Array> blocks, const Array& queries,
                              std::span<const Array> norms, bool fused) {
    ScopedEnv env("VESPERFORGE_INKLING2_FUSED_BAR_NORM", fused ? "1" : "0");
    return block_attn_res_multi_rms_norm_bf16_metal(blocks, queries, norms, 1e-6f);
}

// Global layer weights and inputs for the K/V projection and preparation probes.
struct GlobalPrepInputs {
    Inkling2Config cfg = Inkling2Config::inkling2_mini();
    Inkling2AttentionWeights w;
    Array h_k, h_v, ends;
    std::vector<Array> k_states, v_states;

    GlobalPrepInputs(int rows, int d, int kv_heads, uint64_t seed)
        : h_k(sample({rows, d}, seed)), h_v(sample({rows, d}, seed + 1)),
          ends(std::array<int32_t, 2>{0, rows}.data(), {2}, mx::int32) {
        cfg.hidden_size = d;
        cfg.num_key_value_heads = kv_heads;
        const int kv_dim = cfg.kv_dim();
        w.wq_du = sample({8, d}, seed + 2);
        w.wr_du = sample({8, d}, seed + 3);
        w.gate_attn = sample({8, d}, seed + 4);
        w.attn_sink_proj = sample({8, d}, seed + 5);
        w.wk_dv = sample({kv_dim, d}, seed + 6);
        w.wv_dv = sample({kv_dim, d}, seed + 7);
        w.k_sconv_dynamic.emplace();
        w.v_sconv_dynamic.emplace();
        w.k_sconv_dynamic->static_w = sample({4, kv_dim}, seed + 8);
        w.v_sconv_dynamic->static_w = sample({4, kv_dim}, seed + 9);
        w.k_sconv_dynamic->weight_proj = sample({4 * kv_heads, d}, seed + 10);
        w.v_sconv_dynamic->weight_proj = sample({4 * kv_heads, d}, seed + 11);
        w.pack(false);
        k_states.push_back(sample({3, kv_dim}, seed + 12));
        v_states.push_back(sample({3, kv_dim}, seed + 13));
        mx::eval({h_k, h_v, ends, w.k_sconv_dynamic->static_w, w.v_sconv_dynamic->static_w,
                  k_states[0], v_states[0]});
    }

    std::vector<Array> run(bool packed, bool fused) const {
        ScopedEnv pack_env("VESPERFORGE_INKLING2_PACKED_DYNAMIC", packed ? "1" : "0");
        ScopedEnv prep_env("VESPERFORGE_INKLING2_FUSED_SCONV_PREP", fused ? "1" : "0");
        const auto k = project_dynamic(h_k, w.wk_dv, w.k_sconv_dynamic->weight_proj, w.packed_k_dynamic, true);
        const auto v = project_dynamic(h_v, w.wv_dv, w.v_sconv_dynamic->weight_proj, w.packed_v_dynamic, true);
        auto out = sconv_kv_prep(k.kv, v.kv, k_states, v_states, ends, w.k_sconv_dynamic->static_w,
                                 w.v_sconv_dynamic->static_w, k.dynamic, v.dynamic, cfg);
        return {out.k, out.v, out.kv_history};
    }
};

Array offset4(const Array& src) {
    const int pad = static_cast<int>(4 / src.dtype().size()), size = static_cast<int>(src.size());
    Array flat = mx::concatenate({mx::zeros({pad}, src.dtype()), mx::reshape(src, {size})}, 0);
    Array view = mx::reshape(mx::slice(flat, {pad}, {pad + size}), src.shape());
    mx::eval({flat, view});
    const auto address = reinterpret_cast<uintptr_t>(view.data<uint8_t>());
    check(address - reinterpret_cast<uintptr_t>(flat.data<uint8_t>()) == 4u && address % 16u == 4u,
          "test view must start four bytes into its buffer");
    return view;
}

void all_equal(const std::vector<Array>& a, const std::vector<Array>& b, const char* message) {
    check(a.size() == b.size(), message);
    for (size_t i = 0; i < a.size(); ++i) {
        const Array x = mx::contiguous(a[i]), y = mx::contiguous(b[i]);
        mx::eval({x, y});
        check(x.dtype() == y.dtype() && x.shape() == y.shape() &&
                  std::memcmp(x.data<uint8_t>(), y.data<uint8_t>(), x.nbytes()) == 0, message);
    }
}

bool finite(const Array& a) {
    Array ok = mx::all(mx::isfinite(mx::astype(a, mx::float32)));
    mx::eval(ok);
    return ok.item<bool>();
}

// Fill rows 0 to 3 with NaN, infinities, signed zeros and subnormals. Later rows stay normal.
Array poison(const Array& src) {
    const int rows = src.shape(0), width = src.shape(1);
    const Array nan(std::numeric_limits<float>::quiet_NaN()), inf(std::numeric_limits<float>::infinity());
    Array sign = mx::reshape(mx::where(mx::arange(width, mx::int32) % Array(2) == Array(0), Array(-1.0f),
                                       Array(1.0f)), {1, width});
    const Array fill = mx::concatenate({
        mx::broadcast_to(nan, {1, width}), sign * inf, sign * Array(0.0f), sign * Array(1e-40f),
        mx::astype(mx::slice(src, {4, 0}, {rows, width}), mx::float32)}, 0);
    Array out = mx::astype(fill, src.dtype());
    mx::eval(out);
    return out;
}

void test_global_visit_zero_ulp() {
    for (int d : {128, 2304, 4096}) {
        const Array q3 = sample({3, d}, 5000 + d, mx::float32);
        std::vector<Array> norms;
        for (int i = 0; i < 3; ++i) norms.push_back(sample({d}, 5010 + i) + Array(1.0f, mx::bfloat16));
        for (int rows : {1, 8}) {
            std::vector<Array> states;
            for (int i = 0; i < 6; ++i) states.push_back(sample({rows, d}, 5020 + rows + i, mx::float32));
            for (int m : {1, 2, 5, 6}) {
                const auto blocks = std::span<const Array>(states).first(static_cast<size_t>(m));
                for (int nq : {2, 3}) {
                    const Array q = mx::slice(q3, {3 - nq, 0}, {3, d});
                    const auto w = std::span<const Array>(norms).last(static_cast<size_t>(nq));
                    const uint64_t before = block_attn_res_multi_rms_norm_calls;
                    const auto ref = global_mix(blocks, q, w, false);
                    check(block_attn_res_multi_rms_norm_calls == before, "FUSED_BAR_NORM=0 must skip the joined mix");
                    all_equal(global_mix(blocks, q, w, true), ref, "joined mix and norms 0-ULP mismatch");
                    check(block_attn_res_multi_rms_norm_calls == before + 1, "joined mix must launch once");
                }
            }
            std::vector<Array> shifted, shifted_norms;
            for (const auto& state : states) shifted.push_back(offset4(state));
            for (const auto& norm : norms) shifted_norms.push_back(offset4(norm));
            all_equal(global_mix(shifted, offset4(q3), shifted_norms, true), global_mix(states, q3, norms, false),
                      "joined mix 4-byte offset 0-ULP mismatch");
        }
        std::vector<Array> special;
        for (int i = 0; i < 3; ++i) special.push_back(poison(sample({8, d}, 5040 + i, mx::float32)));
        const auto got = global_mix(special, q3, norms, true);
        all_equal(got, global_mix(special, q3, norms, false), "joined mix special-value 0-ULP mismatch");
        for (const auto& part : got) {
            check(finite(mx::slice(part, {2, 0}, {8, d})), "special values reached another row of the joined mix");
        }
    }

    // Guards must take the separate kernels, and invalid shapes must throw.
    {
        const std::vector<Array> states{sample({2, 128}, 5100, mx::float32), sample({2, 128}, 5101, mx::float32)};
        const Array q = sample({2, 128}, 5102, mx::float32);
        const Array norm = sample({128}, 5103) + Array(1.0f, mx::bfloat16);
        const std::vector<Array> norms{norm, norm};
        const uint64_t before = block_attn_res_multi_rms_norm_calls;
        const auto each = [&](const std::vector<Array>& blocks, const Array& queries, const std::vector<Array>& w) {
            std::vector<Array> out;
            const int width = queries.shape(1);
            for (int qi = 0; qi < 2; ++qi) {
                out.push_back(block_attn_res_rms_norm_bf16_metal(
                    blocks, mx::reshape(mx::slice(queries, {qi, 0}, {qi + 1, width}), {width}), w[qi], 1e-6f));
            }
            return out;
        };
        const std::vector<Array> wide{mx::astype(norm, mx::float32), mx::astype(norm, mx::float32)};
        all_equal(global_mix(states, q, wide, true), each(states, q, wide), "FP32 norm fallback mismatch");
        const std::vector<Array> narrow{sample({2, 64}, 5104, mx::float32)};
        const Array q64 = sample({2, 64}, 5105, mx::float32);
        const std::vector<Array> norms64{sample({64}, 5106), sample({64}, 5107)};
        all_equal(global_mix(narrow, q64, norms64, true), each(narrow, q64, norms64), "64-wide fallback mismatch");
        {
            ScopedEnv env("VESPERFORGE_INKLING2_FUSED_MIXING", "0");
            all_equal(global_mix(states, q, norms, true), each(states, q, norms), "FUSED_MIXING=0 fallback mismatch");
        }
        {
            ScopedDevice cpu(mx::Device::cpu);
            all_equal(global_mix(states, q, norms, true), each(states, q, norms), "CPU fallback mismatch");
        }
        const std::vector<Array> none{mx::zeros({0, 128}, mx::float32)};
        const auto empty = global_mix(none, q, norms, true);
        check(empty.size() == 2 && empty[0].shape() == mx::Shape{0, 128} && empty[0].dtype() == mx::bfloat16,
              "zero rows must return empty BF16 outputs");
        check(block_attn_res_multi_rms_norm_calls == before, "guards must not launch the joined mix");
        bool threw = false;
        try {
            (void)global_mix(std::vector<Array>{states[0], sample({3, 128}, 5108, mx::float32)}, q, norms, true);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "mismatched block shapes must throw");
    }

    // Packed weights keep their bytes, share storage and drop with clear_pack.
    {
        GlobalPrepInputs in(1, 128, 2, 5200);
        const int kv_dim = in.cfg.kv_dim();
        const size_t packed_bytes = in.w.nbytes();
        mx::eval({in.w.wk_dv, in.w.k_sconv_dynamic->weight_proj, in.w.v_sconv_dynamic->weight_proj});
        check(in.w.wk_dv.data<uint16_t>() == in.w.packed_k_dynamic->data<uint16_t>() &&
                  in.w.k_sconv_dynamic->weight_proj.data<uint16_t>() ==
                      in.w.packed_k_dynamic->data<uint16_t>() + kv_dim * 128 &&
                  in.w.v_sconv_dynamic->weight_proj.data<uint16_t>() ==
                      in.w.packed_v_dynamic->data<uint16_t>() + kv_dim * 128,
              "packed dynamic weights did not share storage");
        in.w.clear_pack();
        check(!in.w.packed_k_dynamic && !in.w.packed_v_dynamic && in.w.nbytes() == packed_bytes,
              "packing dynamic weights changed the weight bytes");
    }

    // K/V projection and preparation: row-exact widths join, larger chunks project twice.
    for (int kv_heads : {4, 8}) {
        for (int rows : {1, 8, 20, 70, 1088}) {
            GlobalPrepInputs in(rows, 128, kv_heads, 5300 + rows);
            const int kv_dim = in.cfg.kv_dim();
            for (int variant = 0; variant < 3; ++variant) {
                if (variant > 0 && rows != 8 && rows != 70) continue;
                if (variant == 1) {
                    in.h_k = offset4(in.h_k);
                    in.h_v = offset4(in.h_v);
                    in.k_states[0] = offset4(in.k_states[0]);
                    in.v_states[0] = offset4(in.v_states[0]);
                    in.w.k_sconv_dynamic->static_w = offset4(in.w.k_sconv_dynamic->static_w);
                    in.w.v_sconv_dynamic->static_w = offset4(in.w.v_sconv_dynamic->static_w);
                } else if (variant == 2) {
                    in.h_k = poison(in.h_k);
                    in.h_v = poison(in.h_v);
                    const int32_t ends[] = {0, 4, rows};
                    in.ends = Array(ends, {3}, mx::int32);
                    in.k_states.push_back(sample({3, kv_dim}, 5400));
                    in.v_states.push_back(sample({3, kv_dim}, 5401));
                }
                const auto ref = in.run(false, false);
                const uint64_t packed = packed_dynamic_projection_calls;
                const uint64_t fused = sconv_kv_prep_calls.load(std::memory_order_relaxed);
                const auto got = in.run(true, true);
                check(packed_dynamic_projection_calls == packed + (rows <= 32 ? 2 : 0),
                      "only row-exact widths may join the dynamic projection");
                check(sconv_kv_prep_calls.load(std::memory_order_relaxed) == fused + 1,
                      "K/V preparation must launch once");
                all_equal(got, ref, "global K/V preparation 0-ULP mismatch");
                all_equal(in.run(true, false), ref, "joined projection with separate preparation mismatch");
                if (variant == 2) {
                    for (int i : {0, 1}) {
                        check(finite(mx::slice(got[i], {4, 0, 0}, {rows, kv_heads, 128})),
                              "special values reached another lane of the K/V preparation");
                    }
                }
            }
        }
    }

    // Every slot of the Q/K/V/R preparation must read a dynamic slice with its own stride and offset.
    {
        const GlobalPrepInputs in(4, 128, 8, 5500);
        const auto& cfg = in.cfg;
        const int nq = cfg.num_attention_heads, kv_dim = cfg.kv_dim();
        const Array q = sample({4, cfg.q_dim()}, 5501), r = sample({4, cfg.rel_proj_in_dim()}, 5502);
        const Array sink = sample({4, nq}, 5503), joined = sample({4, kv_dim + 32}, 5504);
        const Array qs = sample({nq, 128}, 5505), rs = sample({nq, cfg.d_rel}, 5506);
        const Array tau = mx::ones({8}, mx::float32);
        const ProjectionSlice kv(joined, 0, kv_dim), dyn(joined, kv_dim, 32);
        const auto prep = [&](const ProjectionSlice& k, const ProjectionSlice& kd) {
            auto out = sconv_qkv_r_prep(q, k, k, r, sink, in.k_states, in.v_states, in.ends,
                                        in.w.k_sconv_dynamic->static_w, in.w.v_sconv_dynamic->static_w,
                                        kd, kd, qs, rs, tau, cfg);
            return std::vector<Array>{out.q, out.k, out.v, out.r, out.sink, out.kv_history};
        };
        all_equal(prep(kv, dyn), prep(mx::contiguous(kv.view()), mx::contiguous(dyn.view())),
                  "dynamic slice mismatch in the Q/K/V/R preparation");
    }

    // Production prefill with and without a Q tail, decode and prewarm.
    {
        auto cfg = Inkling2Config::mini_synthetic();
        cfg.has_mtp = false;
        const Inkling2Model model = build_fused_synthetic_model(cfg, 5600);
        const uint64_t mixes = block_attn_res_multi_rms_norm_calls, joins = packed_dynamic_projection_calls;
        const uint64_t preps = sconv_kv_prep_calls.load(std::memory_order_relaxed);
        prewarm_decode(model);
        check(block_attn_res_multi_rms_norm_calls == mixes && packed_dynamic_projection_calls == joins &&
                  sconv_kv_prep_calls.load(std::memory_order_relaxed) == preps,
              "prewarm_decode must restore the global visit counters");
        const auto run = [&](bool on) {
            const char* value = on ? "1" : "0";
            ScopedEnv mix("VESPERFORGE_INKLING2_FUSED_BAR_NORM", value);
            ScopedEnv pack("VESPERFORGE_INKLING2_PACKED_DYNAMIC", value);
            ScopedEnv prep("VESPERFORGE_INKLING2_FUSED_SCONV_PREP", value);
            Inkling2Session a(cfg), b(cfg);
            std::vector<int32_t> prompt(40);
            for (int i = 0; i < 40; ++i) prompt[static_cast<size_t>(i)] = (i * 37 + 5) % 120;
            const std::span<const int32_t> tokens(prompt);
            (void)forward_prefill(model, a, tokens.first(20), vf::precision::exact, false, 20, false);
            std::vector<Array> out{forward_prefill(model, a, tokens.last(20), vf::precision::exact, false),
                                   forward_prefill(model, b, tokens.first(5), vf::precision::exact, false)};
            std::vector<Inkling2Session*> batch{&a, &b};
            for (int step = 0; step < 2; ++step) {
                out.push_back(forward_decode_batch(model, batch, std::vector<int32_t>{13 + step, 27 + step},
                                                   vf::precision::exact));
            }
            mx::eval(out);
            return out;
        };
        const auto ref = run(false);
        check(block_attn_res_multi_rms_norm_calls == mixes && packed_dynamic_projection_calls == joins &&
                  sconv_kv_prep_calls.load(std::memory_order_relaxed) == preps,
              "environment controls must select the separate kernels");
        const auto got = run(true);
        check(block_attn_res_multi_rms_norm_calls > mixes && packed_dynamic_projection_calls > joins &&
                  sconv_kv_prep_calls.load(std::memory_order_relaxed) >= preps + 2,
              "production global visits must use the joined kernels");
        all_equal(got, ref, "production global visits 0-ULP mismatch");
    }
    std::cout << "PASS: global visit mix, packed projection and K/V preparation 0-ULP\n";
}

// Mixed states followed by the controller inputs, from one launch or from the separate kernels.
std::vector<Array> message_mix(std::span<const Array> blocks, const Array& query,
                               std::span<const Array> messages, bool joined) {
    constexpr float eps = 1e-6f;
    if (joined) {
        auto out = block_attn_res_mc_rms_scale_concat_bf16_metal(blocks, query, messages, eps);
        out.mixed.insert(out.mixed.end(), out.inputs.begin(), out.inputs.end());
        return out.mixed;
    }
    auto out = block_attn_res_multi_metal(blocks, query, eps);
    if (query.ndim() == 1 && messages.size() == 3) {
        const Array x = out[0];
        for (auto& u : mc_rms_scale_concat_triple_bf16_metal(x, messages[0], messages[1], messages[2], eps)) {
            out.push_back(std::move(u));
        }
        return out;
    }
    const std::vector<Array> mixed = out;
    for (size_t i = 0; i < messages.size(); ++i) {
        out.push_back(mc_rms_scale_concat_bf16_metal(mixed[i], messages[i], eps));
    }
    return out;
}

void test_message_visit_zero_ulp() {
    struct Visit {
        bool own_queries;
        size_t messages;
    };
    const std::array<Visit, 3> visits{{{false, 1}, {false, 3}, {true, 3}}};
    for (int d : {128, 1152, 2304, 4096}) {
        const Array q3 = sample({3, d}, 6000 + d, mx::float32), q1 = sample({d}, 6001 + d, mx::float32);
        for (int rows : {1, 4, 9}) {
            std::vector<Array> states, messages;
            for (int i = 0; i < 6; ++i) states.push_back(sample({rows, d}, 6010 + rows + i, mx::float32));
            for (int i = 0; i < 3; ++i) messages.push_back(sample({rows, d}, 6030 + rows + i, mx::float32));
            std::vector<Array> shifted, shifted_messages;
            for (const auto& a : states) shifted.push_back(offset4(a));
            for (const auto& a : messages) shifted_messages.push_back(offset4(a));
            for (const auto& visit : visits) {
                const Array& q = visit.own_queries ? q3 : q1;
                const auto msgs = std::span<const Array>(messages).first(visit.messages);
                for (size_t m = 1; m <= 6; ++m) {
                    const auto blocks = std::span<const Array>(states).first(m);
                    const uint64_t before = block_attn_res_mc_calls;
                    const auto ref = message_mix(blocks, q, msgs, false);
                    check(block_attn_res_mc_calls == before, "separate kernels must not launch the joined one");
                    all_equal(message_mix(blocks, q, msgs, true), ref, "joined message mix 0-ULP mismatch");
                    check(block_attn_res_mc_calls == before + 1, "joined message mix must launch once");
                }
                all_equal(message_mix(shifted, offset4(q),
                                      std::span<const Array>(shifted_messages).first(visit.messages), true),
                          message_mix(states, q, msgs, false), "joined message mix 4-byte offset 0-ULP mismatch");
            }
        }
        // Special values in the states, in every message, or in one message must stay in their rows and outputs.
        std::vector<Array> clean, special, clean_messages, special_messages;
        for (int i = 0; i < 4; ++i) {
            clean.push_back(sample({8, d}, 6050 + i, mx::float32));
            special.push_back(poison(clean.back()));
        }
        for (int i = 0; i < 3; ++i) {
            clean_messages.push_back(sample({8, d}, 6060 + i, mx::float32));
            special_messages.push_back(poison(clean_messages.back()));
        }
        std::vector<Array> one_special{clean_messages[0], special_messages[1], clean_messages[2]};
        for (const auto& visit : visits) {
            const Array& q = visit.own_queries ? q3 : q1;
            for (const auto* blocks : {&clean, &special}) {
                for (const auto* source : {&clean_messages, &special_messages, &one_special}) {
                    const auto msgs = std::span<const Array>(*source).first(visit.messages);
                    const auto got = message_mix(*blocks, q, msgs, true);
                    all_equal(got, message_mix(*blocks, q, msgs, false), "joined message mix special-value mismatch");
                    for (const auto& part : got) {
                        check(finite(mx::slice(part, {4, 0}, {8, part.shape(1)})),
                              "special values reached another row of the joined message mix");
                    }
                    if (blocks == &clean && source == &one_special && visit.messages == 3) {
                        const size_t first = visit.own_queries ? 3 : 1;
                        check(finite(got[first]) && !finite(got[first + 1]) && finite(got[first + 2]),
                              "special values reached another message of the joined mix");
                    }
                }
            }
        }
    }

    // Guards must refuse the launch and leave the visit to the separate kernels.
    {
        const mx::Shape shape{2, 128};
        check(block_attn_res_mc_supported(1, shape) && block_attn_res_mc_supported(6, shape),
              "one to six states must join");
        check(!block_attn_res_mc_supported(0, shape) && !block_attn_res_mc_supported(7, shape) &&
                  !block_attn_res_mc_supported(2, {0, 128}) && !block_attn_res_mc_supported(2, {2, 256}) &&
                  !block_attn_res_mc_supported(2, {2, 1156}) && !block_attn_res_mc_supported(2, {2, 4224}),
              "unsupported state counts, rows and widths must not join");
        for (const char* key : {"VESPERFORGE_INKLING2_FUSED_BAR_MC", "VESPERFORGE_INKLING2_FUSED_MIXING"}) {
            ScopedEnv env(key, "0");
            check(!block_attn_res_mc_supported(2, shape), "environment controls must refuse the joined launch");
        }
        {
            ScopedDevice cpu(mx::Device::cpu);
            check(!block_attn_res_mc_supported(2, shape), "the CPU must refuse the joined launch");
        }
        const Array state = sample(shape, 6100, mx::float32), other = sample({3, 128}, 6101, mx::float32);
        const Array q = sample({128}, 6102, mx::float32), q3 = sample({3, 128}, 6103, mx::float32);
        const auto throws = [](const std::vector<Array>& blocks, const Array& query, const std::vector<Array>& msgs) {
            try {
                (void)message_mix(blocks, query, msgs, true);
            } catch (const std::invalid_argument&) {
                return true;
            }
            return false;
        };
        const uint64_t before = block_attn_res_mc_calls;
        check(throws({}, q, {state}) && throws({state, other}, q, {state}) && throws({state}, q, {other}) &&
                  throws({state}, q, {state, state}) && throws({state}, q3, {state}) &&
                  throws({state}, other, {state}),
              "invalid counts and shapes must throw");
        check(block_attn_res_mc_calls == before, "a refused launch must not count");
    }

    // Production prefill, decode and prewarm.
    {
        auto cfg = Inkling2Config::mini_synthetic();
        cfg.has_mtp = false;
        const Inkling2Model model = build_fused_synthetic_model(cfg, 6200);
        const uint64_t start = block_attn_res_mc_calls;
        prewarm_decode(model);
        check(block_attn_res_mc_calls == start, "prewarm_decode must restore the message mix counter");
        const uint64_t visits_per_pass = 2u * static_cast<uint64_t>((cfg.num_passes - 1) * cfg.core_len());
        const auto run = [&](const char* key) {
            std::optional<ScopedEnv> env;
            if (key) env.emplace(key, "0");
            Inkling2Session a(cfg), b(cfg);
            std::vector<int32_t> prompt(40);
            for (int i = 0; i < 40; ++i) prompt[static_cast<size_t>(i)] = (i * 29 + 3) % 120;
            const std::span<const int32_t> tokens(prompt);
            std::vector<Array> out;
            const auto step = [&](const auto& call) {
                const uint64_t before = block_attn_res_mc_calls;
                out.push_back(call());
                check(block_attn_res_mc_calls == before + (key ? 0 : visits_per_pass),
                      "every message visit must launch one attention mix and one MLP mix");
            };
            step([&] { return forward_prefill(model, a, tokens, vf::precision::exact, true); });
            step([&] { return forward_prefill(model, b, tokens.first(5), vf::precision::exact, false); });
            std::vector<Inkling2Session*> batch{&a, &b};
            for (int i = 0; i < 2; ++i) {
                step([&] {
                    return forward_decode_batch(model, batch, std::vector<int32_t>{13 + i, 27 + i},
                                                vf::precision::exact);
                });
            }
            mx::eval(out);
            for (const auto& logits : out) check(finite(logits), "message visit logits must be finite");
            return out;
        };
        const auto got = run(nullptr);
        all_equal(got, run("VESPERFORGE_INKLING2_FUSED_BAR_MC"), "production message visits 0-ULP mismatch");
        all_equal(got, run("VESPERFORGE_INKLING2_FUSED_MIXING"), "production stock mixing 0-ULP mismatch");
    }
    std::cout << "PASS: message visit residual mix and controller inputs 0-ULP\n";
}

void benchmark_message_visit() {
    constexpr int d = 2304;
    for (int rows : {4096, 4, 1}) {
        const int sites = rows == 4096 ? 4 : 24;
        std::vector<Array> blocks, messages;
        for (int i = 0; i < 4; ++i) blocks.push_back(sample({rows, d}, 6300 + i, mx::float32));
        for (int i = 0; i < 3; ++i) messages.push_back(sample({rows, d}, 6310 + i, mx::float32));
        const Array q3 = sample({3, d}, 6320, mx::float32), q1 = sample({d}, 6321, mx::float32);
        mx::eval(blocks);
        mx::eval(messages);
        mx::eval({q3, q1});
        const auto report = [&](const char* visit, const Array& query, size_t count) {
            const auto msgs = std::span<const Array>(messages).first(count);
            const auto mix = [&](bool joined) {
                std::vector<Array> out;
                for (int site = 0; site < sites; ++site) {
                    for (auto& part : message_mix(blocks, query, msgs, joined)) out.push_back(std::move(part));
                }
                return out;
            };
            const auto old = [&] { return mix(false); };
            const auto joined = [&] { return mix(true); };
            const std::string name = std::string("message_mix_") + visit + "_r" + std::to_string(rows);
            abba(name.c_str(), old, joined);
            std::cout << name << " old_peak_MiB=" << transient_peak(old) / 1048576.0
                      << " new_peak_MiB=" << transient_peak(joined) / 1048576.0 << "\n";
        };
        report("mlp", q1, 1);
        report("swa", q1, 3);
        report("global", q3, 3);
    }
}

void benchmark_global_visit() {
    // Six block states at d=4096 bound the kernel. Two to five states at d=2304 are the
    // global visits without messages in one Inkling-2-Mini pass.
    for (int d : {4096, 2304}) {
        const std::vector<int> counts = d == 4096 ? std::vector<int>{6} : std::vector<int>{2, 3, 4, 5};
        for (int rows : {1, 8, 2048}) {
            const int sites = rows == 2048 ? 1 : 8;
            std::vector<Array> blocks;
            for (int i = 0; i < 6; ++i) blocks.push_back(sample({rows, d}, 4000 + i, mx::float32));
            std::vector<Array> norms;
            for (int i = 0; i < 3; ++i) norms.push_back(sample({d}, 4010 + i) + Array(1.0f, mx::bfloat16));
            const Array queries = sample({3, d}, 4020, mx::float32);
            mx::eval(blocks);
            mx::eval(norms);
            mx::eval(queries);
            const std::string shape = "_r" + std::to_string(rows) + "_d" + std::to_string(d);
            const auto mix = [&](bool fused) {
                std::vector<Array> out;
                for (int site = 0; site < sites; ++site) {
                    for (int m : counts) {
                        const auto states = std::span<const Array>(blocks).first(static_cast<size_t>(m));
                        for (auto& part : global_mix(states, queries, norms, fused)) out.push_back(std::move(part));
                    }
                }
                return out;
            };
            const auto report = [](const std::string& name, const auto& old, const auto& fused) {
                abba(name.c_str(), old, fused);
                std::cout << name << " old_peak_MiB=" << transient_peak(old) / 1048576.0
                          << " new_peak_MiB=" << transient_peak(fused) / 1048576.0 << "\n";
            };
            report("multi_rms_norm_q3" + shape, [&] { return mix(false); }, [&] { return mix(true); });
            if (rows == 2048) {
                // A final visit without a Q tail used to mix Q and drop it.
                const auto states = std::span<const Array>(blocks).first(static_cast<size_t>(counts.back()));
                const auto kv_norms = std::span<const Array>(norms).last(2);
                report("multi_rms_norm_no_q_tail" + shape, [&] {
                    auto parts = block_attn_res_multi_metal(states, queries, 1e-6f);
                    return std::vector<Array>{rms_norm_v2(parts[1], norms[1], 1e-6f),
                                              rms_norm_v2(parts[2], norms[2], 1e-6f)};
                }, [&] { return global_mix(states, mx::slice(queries, {1, 0}, {3, d}), kv_norms, true); });
            }
            for (int kv_heads : {4, 8}) {
                std::vector<GlobalPrepInputs> layers;
                for (int site = 0; site < sites; ++site) layers.emplace_back(rows, d, kv_heads, 4100 + 100 * site);
                const auto run = [&](bool packed, bool fused) {
                    std::vector<Array> out;
                    for (const auto& layer : layers) {
                        for (auto& part : layer.run(packed, fused)) out.push_back(std::move(part));
                    }
                    return out;
                };
                const std::string suffix = "_kv" + std::to_string(kv_heads * 128) + shape;
                if (rows <= 32) {
                    report("global_packed_dynamic" + suffix, [&] { return run(false, true); },
                           [&] { return run(true, true); });
                }
                report("global_kv_prep" + suffix, [&] { return run(false, false); }, [&] { return run(true, true); });
            }
        }
    }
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

    // ABBA microprobe for fused BlockAttnRes + RMSNorm v2 and triple MC concat
    // at width d=2304 across prefill (rows=4096), verify (rows=8), and decode (rows=1).
    for (int rows : {4096, 8, 1}) {
        constexpr int d = 2304;
        std::vector<Array> b_states;
        for (int i = 0; i < 6; ++i) b_states.push_back(sample({rows, d}, 2000 + rows + i, mx::float32));
        Array q_bar = sample({d}, 2100 + rows, mx::float32);
        Array w_norm = sample({d}, 2101 + rows, mx::bfloat16) + Array(1.0f, mx::bfloat16);
        Array a_f = sample({rows, d}, 2102 + rows, mx::float32);
        Array m_q = sample({rows, d}, 2103 + rows, mx::float32);
        Array m_k = sample({rows, d}, 2104 + rows, mx::float32);
        Array m_v = sample({rows, d}, 2105 + rows, mx::float32);
        mx::eval(b_states);
        mx::eval({q_bar, w_norm, a_f, m_q, m_k, m_v});

        const auto run_bar_norm_48v = [&](bool fused) {
            std::vector<Array> outs;
            outs.reserve(50);
            for (int site = 0; site < 50; ++site) {
                const int m = 2 + (site % 5);
                std::span<const Array> span(b_states.data(), static_cast<size_t>(m));
                if (fused) {
                    outs.push_back(block_attn_res_rms_norm_bf16_metal(span, q_bar, w_norm, 1e-6f));
                } else {
                    outs.push_back(rms_norm_v2(block_attn_res_metal(span, q_bar, 1e-6f), w_norm, 1e-6f));
                }
            }
            return outs;
        };
        const auto run_mc_triple_12v = [&](bool fused) {
            std::vector<Array> outs;
            outs.reserve(36);
            for (int site = 0; site < 12; ++site) {
                if (fused) {
                    auto t = mc_rms_scale_concat_triple_bf16_metal(a_f, m_q, m_k, m_v, 1e-6f);
                    outs.push_back(t[0]);
                    outs.push_back(t[1]);
                    outs.push_back(t[2]);
                } else {
                    outs.push_back(mc_rms_scale_concat_bf16_metal(a_f, m_q, 1e-6f));
                    outs.push_back(mc_rms_scale_concat_bf16_metal(a_f, m_k, 1e-6f));
                    outs.push_back(mc_rms_scale_concat_bf16_metal(a_f, m_v, 1e-6f));
                }
            }
            return outs;
        };
        const std::string bar_name = "bar_norm_50sites_r" + std::to_string(rows) + "_d2304";
        const std::string mc_name = "mc_triple_12sites_r" + std::to_string(rows) + "_d2304";
        abba(bar_name.c_str(), [&] { return run_bar_norm_48v(false); }, [&] { return run_bar_norm_48v(true); });
        abba(mc_name.c_str(), [&] { return run_mc_triple_12v(false); }, [&] { return run_mc_triple_12v(true); });
    }

    // ABBA microprobes for 7-slot gate_attn_lanes_metal and OUT_F32 static_sconv_batch_f32.
    for (int cols : {3072, 4096, 6144}) {
        std::vector<Array> lanes;
        for (int i = 0; i < 4; ++i) lanes.push_back(sample({1024, cols}, 3500 + cols + i));
        Array gate = sample({4096, cols}, 3600 + cols);
        mx::eval(lanes);
        mx::eval(gate);
        const std::string name = "gate_attn_lanes_4x1024_c" + std::to_string(cols);
        abba(
            name.c_str(),
            [&] { return gate_attn_metal(mx::concatenate(lanes, 0), ProjectionSlice(gate)); },
            [&] { return gate_attn_lanes_metal(lanes, ProjectionSlice(gate)); });
    }
    for (int cols : {2304, 4096}) {
        Array x = sample({4096, cols}, 3700 + cols);
        std::vector<Array> states;
        for (int i = 0; i < 4; ++i) states.push_back(sample({3, cols}, 3800 + cols + i));
        const int32_t ends_data[] = {0, 1024, 2048, 3072, 4096};
        Array ends(ends_data, {5}, mx::int32);
        StaticSconvWeights sw;
        sw.weight = sample({cols, 1, 4}, 3900 + cols);
        mx::eval(states);
        mx::eval({x, ends, sw.weight});
        const std::string name = "static_sconv_f32_4x1024_c" + std::to_string(cols);
        abba(
            name.c_str(),
            [&] { return mx::astype(static_sconv_batch(ProjectionSlice(x), states, ends, sw).output, mx::float32); },
            [&] { return static_sconv_batch_f32(ProjectionSlice(x), states, ends, sw).output; });
    }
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
        test_prep_1p_reduce_vec_and_softcap_zero_ulp();
        test_bar_norm_and_mc_triple_zero_ulp();
        test_sconv_qkv_r_prep_zero_ulp();
        test_gate_attn_lanes_and_sconv_f32_zero_ulp();
        test_global_visit_zero_ulp();
        test_message_visit_zero_ulp();
        test_moe_reduction();
        const bool bench = argc > 1 && std::string_view(argv[1]) == "--bench";
        test_packed_consumers(bench);
        std::cout << "PASS: Inkling 2 packed storage, residual, QKVR, SConv, and MoE parity\n";
        if (bench) {
            benchmark_message_visit();
            benchmark_global_visit();
            benchmark();
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
