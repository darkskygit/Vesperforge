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
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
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
        test_prep_1p_reduce_vec_and_softcap_zero_ulp();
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
