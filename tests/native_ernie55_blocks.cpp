// Build on Apple silicon with MLX_ROOT set.
// clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_ernie55_blocks.cpp \
//   -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_ernie55_blocks

#include "ernie55.cpp"
#include "ernie55_blocks.hpp"
#include "metal_pipeline_counter.hpp"
#include <mlx/config.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {

using namespace vf::ernie55;

void check(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

template <typename Fn>
void check_throws(Fn&& fn, const char* msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw) {
        throw std::runtime_error(msg);
    }
}

Array make_f32(const mx::Shape& shape, uint32_t seed, float amplitude = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-amplitude, amplitude);
    const size_t n = mx::zeros(shape).size();
    std::vector<float> buf(n);
    for (float& v : buf) {
        v = dist(rng);
    }
    return Array(buf.data(), shape, mx::float32);
}

Array make_bf16(const mx::Shape& shape, uint32_t seed, float amplitude = 1.0f) {
    return mx::astype(make_f32(shape, seed, amplitude), mx::bfloat16);
}

Array make_fp8_bytes(const mx::Shape& shape, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 253);
    const size_t n = mx::zeros(shape).size();
    std::vector<uint8_t> buf(n);
    for (uint8_t& v : buf) {
        const int code = dist(rng);
        v = static_cast<uint8_t>(code >= 127 ? code + 1 : code);
    }
    return Array(buf.data(), shape, mx::uint8);
}

Array make_fp8_scales(const mx::Shape& shape, uint32_t seed, float scale = 0.005f) {
    return mx::add(mx::abs(make_f32(shape, seed, scale)), Array(scale * 0.1f, mx::float32));
}

Mxfp4ExpertBank3D make_mxfp4_bank(int num_experts, int out_dim, int in_dim, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> u32_dist(0u, 0xFFFFFFFFu);
    std::uniform_int_distribution<int> exp_dist(121, 125);  // 2^-6 .. 2^-2

    const int packed_k = in_dim / kMxfp4ValsPerU32;
    const int scale_k = in_dim / kMxfp4GroupSize;
    std::vector<uint32_t> packed(static_cast<size_t>(num_experts) * out_dim * packed_k);
    std::vector<uint8_t> scales(static_cast<size_t>(num_experts) * out_dim * scale_k);
    for (uint32_t& p : packed) {
        p = u32_dist(rng);
    }
    for (uint8_t& s : scales) {
        s = static_cast<uint8_t>(exp_dist(rng));
    }
    return Mxfp4ExpertBank3D::make(
        Array(packed.data(), {num_experts, out_dim, packed_k}, mx::uint32),
        Array(scales.data(), {num_experts, out_dim, scale_k}, mx::uint8));
}

bool bits_equal(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    Array ac = mx::contiguous(a);
    Array bc = mx::contiguous(b);
    mx::eval(ac, bc);
    return std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0;
}

float max_abs_diff(const Array& a, const Array& b) {
    Array diff = mx::max(mx::abs(mx::subtract(mx::astype(a, mx::float32),
                                              mx::astype(b, mx::float32))));
    mx::eval(diff);
    return diff.item<float>();
}

Array slice_rows(const Array& x, int begin, int end) {
    mx::Shape start(x.ndim(), 0);
    mx::Shape stop = x.shape();
    start[0] = begin;
    stop[0] = end;
    return mx::slice(x, start, stop);
}

void test_config_validation() {
    Ernie55Config cfg;
    cfg.validate();
    check(cfg.num_hidden_layers == 43, "default layers");
    check(cfg.first_k_dense_replace == 1, "default dense replace");
    check(cfg.hc_mult == 4, "default hc_mult");
    check(cfg.hc_sinkhorn_iters == 20, "default sinkhorn iters");
    check(cfg.o_groups == 8 && cfg.o_lora_rank == 1024, "default WO-A groups");
    check(cfg.moe_latent_size == 2048 && cfg.moe_intermediate_size == 2048, "default MoE dims");
    check(cfg.n_routed_experts == 512 && cfg.num_experts_per_tok == 10, "default expert counts");
    check(cfg.vocab_size == 201216 && cfg.max_position_embeddings == 1048576, "default vocab/ctx");

    int hca_count = 0;
    int mla_count = 0;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.is_hca_layer(l)) ++hca_count;
        if (cfg.is_mla_layer(l)) ++mla_count;
    }
    check(hca_count == 37 && mla_count == 6, "37 HCA + 6 MLA schedule");
    for (int l : {7, 14, 21, 28, 35, 42}) {
        check(cfg.is_mla_layer(l), "MLA layer index");
    }
    check(!cfg.is_moe_layer(0) && cfg.is_moe_layer(1) && cfg.is_moe_layer(42), "MoE layer mask");

    check_throws([&]() {
        Ernie55Config bad = cfg;
        bad.compress_ratios.pop_back();
        bad.validate();
    }, "reject short compress_ratios");
    check_throws([&]() {
        Ernie55Config bad = cfg;
        bad.o_groups = 6;
        bad.validate();
    }, "reject non-divisible o_groups");
    check_throws([&]() {
        Ernie55Config bad = cfg;
        bad.moe_latent_size = 2050;
        bad.validate();
    }, "reject non-32-aligned moe_latent_size");
    check_throws([&]() {
        Ernie55Config bad = cfg;
        bad.num_experts_per_tok = 600;
        bad.validate();
    }, "reject topk > experts");
    std::cout << "PASS config validation\n";
}

void test_mhc_asymmetric_and_eps() {
    Ernie55Config cfg;
    cfg.hidden_size = 16;
    cfg.hc_mult = 4;
    cfg.hc_eps = 1e-6f;
    cfg.hc_sinkhorn_iters = 20;

    const int n = 4;
    const int hc = cfg.hc_mult;
    const int d = cfg.hidden_size;
    const int k_dim = cfg.mhc_flat_dim();
    const int mix_hc = cfg.mhc_proj_dim();

    Array x = make_f32({n, hc, d}, 101, 0.5f);
    Array branch_y = make_f32({n, d}, 102, 0.4f);

    MhcWeights w;
    w.mapping_proj = make_f32({k_dim, mix_hc}, 103, 0.2f);
    const float ap = 0.7f;
    const float aq = 1.1f;
    const float ar = 0.9f;
    w.alpha_pre = Array(&ap, {1}, mx::float32);
    w.alpha_post = Array(&aq, {1}, mx::float32);
    w.alpha_res = Array(&ar, {1}, mx::float32);

    // Construct strongly asymmetric bias on C so A and A^T diverge cleanly.
    std::vector<float> bias_vec(static_cast<size_t>(mix_hc), 0.0f);
    for (int i = 0; i < hc; ++i) {
        bias_vec[static_cast<size_t>(i)] = -0.3f + 0.2f * static_cast<float>(i);
        bias_vec[static_cast<size_t>(hc + i)] = 0.1f - 0.15f * static_cast<float>(i);
    }
    // Cyclic shift pattern: stream i -> stream (i + 1) % 4 dominates A[i, j].
    for (int i = 0; i < hc; ++i) {
        for (int j = 0; j < hc; ++j) {
            const bool shifted = (j == (i + 1) % hc);
            bias_vec[static_cast<size_t>(2 * hc + i * hc + j)] = shifted ? 3.5f : -1.2f;
        }
    }
    w.bias = Array(bias_vec.data(), {mix_hc}, mx::float32);

    MhcMixes mixes = mhc_compute_mixes(x, w, cfg, true);
    Array u = mhc_pre_mix(x, mixes.pre);
    Array x_next = mhc_post_combine(x, branch_y, mixes.post, mixes.comb);
    mx::eval(mixes.pre, mixes.post, mixes.comb, u, x_next);

    // Host FP32 reference implementation.
    Array xc = mx::contiguous(x);
    Array yc = mx::contiguous(branch_y);
    Array mpc = mx::contiguous(w.mapping_proj);
    mx::eval(xc, yc, mpc);
    const float* xd = xc.data<float>();
    const float* yd = yc.data<float>();
    const float* mpd = mpc.data<float>();

    std::vector<float> ref_pre(static_cast<size_t>(n) * hc);
    std::vector<float> ref_post(static_cast<size_t>(n) * hc);
    std::vector<float> ref_comb(static_cast<size_t>(n) * hc * hc);
    std::vector<float> ref_u(static_cast<size_t>(n) * d, 0.0f);
    std::vector<float> ref_next(static_cast<size_t>(n) * hc * d, 0.0f);
    std::vector<float> ref_next_transposed(static_cast<size_t>(n) * hc * d, 0.0f);

    for (int t = 0; t < n; ++t) {
        const float* v = xd + static_cast<size_t>(t) * k_dim;
        double sum_sq = 0.0;
        for (int k = 0; k < k_dim; ++k) {
            sum_sq += static_cast<double>(v[k]) * static_cast<double>(v[k]);
        }
        const float r = 1.0f / (std::sqrt(static_cast<float>(sum_sq / k_dim)) + cfg.hc_eps);

        std::vector<float> m(static_cast<size_t>(mix_hc), 0.0f);
        for (int col = 0; col < mix_hc; ++col) {
            float acc = 0.0f;
            for (int k = 0; k < k_dim; ++k) {
                acc += v[k] * mpd[static_cast<size_t>(k) * mix_hc + col];
            }
            m[static_cast<size_t>(col)] = acc * r;
        }
        for (int j = 0; j < hc; ++j) {
            const float a = m[static_cast<size_t>(j)] * ap + bias_vec[static_cast<size_t>(j)];
            ref_pre[static_cast<size_t>(t) * hc + j] = 1.0f / (1.0f + std::exp(-a)) + cfg.hc_eps;
            const float b = m[static_cast<size_t>(hc + j)] * aq + bias_vec[static_cast<size_t>(hc + j)];
            ref_post[static_cast<size_t>(t) * hc + j] = 2.0f / (1.0f + std::exp(-b));
        }

        float mat[16];
        for (int i = 0; i < hc; ++i) {
            float rmax = -1e30f;
            for (int j = 0; j < hc; ++j) {
                const int idx = 2 * hc + i * hc + j;
                mat[i * hc + j] = m[static_cast<size_t>(idx)] * ar + bias_vec[static_cast<size_t>(idx)];
                rmax = std::max(rmax, mat[i * hc + j]);
            }
            float s = 0.0f;
            for (int j = 0; j < hc; ++j) {
                mat[i * hc + j] = std::exp(mat[i * hc + j] - rmax);
                s += mat[i * hc + j];
            }
            for (int j = 0; j < hc; ++j) {
                mat[i * hc + j] = mat[i * hc + j] / s + cfg.hc_eps;
            }
        }
        for (int j = 0; j < hc; ++j) {
            float cs = 0.0f;
            for (int i = 0; i < hc; ++i) cs += mat[i * hc + j];
            for (int i = 0; i < hc; ++i) mat[i * hc + j] /= (cs + cfg.hc_eps);
        }
        for (int it = 0; it < cfg.hc_sinkhorn_iters - 1; ++it) {
            for (int i = 0; i < hc; ++i) {
                float rs = 0.0f;
                for (int j = 0; j < hc; ++j) rs += mat[i * hc + j];
                for (int j = 0; j < hc; ++j) mat[i * hc + j] /= (rs + cfg.hc_eps);
            }
            for (int j = 0; j < hc; ++j) {
                float cs = 0.0f;
                for (int i = 0; i < hc; ++i) cs += mat[i * hc + j];
                for (int i = 0; i < hc; ++i) mat[i * hc + j] /= (cs + cfg.hc_eps);
            }
        }
        for (int idx = 0; idx < hc * hc; ++idx) {
            ref_comb[static_cast<size_t>(t) * hc * hc + idx] = mat[idx];
        }

        // u = sum_i pre_i * X_i
        for (int c = 0; c < d; ++c) {
            float acc = 0.0f;
            for (int i = 0; i < hc; ++i) {
                acc += ref_pre[static_cast<size_t>(t) * hc + i] *
                       xd[(static_cast<size_t>(t) * hc + i) * d + c];
            }
            ref_u[static_cast<size_t>(t) * d + c] = acc;
        }
        // X'_j = sum_i A_{i,j} * X_i + post_j * y (and transposed control A_{j,i})
        for (int j = 0; j < hc; ++j) {
            for (int c = 0; c < d; ++c) {
                float acc = ref_post[static_cast<size_t>(t) * hc + j] * yd[static_cast<size_t>(t) * d + c];
                float acc_t = acc;
                for (int i = 0; i < hc; ++i) {
                    const float x_ic = xd[(static_cast<size_t>(t) * hc + i) * d + c];
                    acc += mat[i * hc + j] * x_ic;
                    acc_t += mat[j * hc + i] * x_ic;
                }
                ref_next[(static_cast<size_t>(t) * hc + j) * d + c] = acc;
                ref_next_transposed[(static_cast<size_t>(t) * hc + j) * d + c] = acc_t;
            }
        }
    }

    check(max_abs_diff(mixes.pre, Array(ref_pre.data(), {n, hc}, mx::float32)) < 1e-5f,
          "mHC pre parity");
    check(max_abs_diff(mixes.post, Array(ref_post.data(), {n, hc}, mx::float32)) < 1e-5f,
          "mHC post parity");
    check(max_abs_diff(mixes.comb, Array(ref_comb.data(), {n, hc, hc}, mx::float32)) < 1e-5f,
          "mHC comb Sinkhorn-20 parity");
    check(max_abs_diff(u, Array(ref_u.data(), {n, d}, mx::float32)) < 1e-5f,
          "mHC pre_mix parity");
    check(max_abs_diff(x_next, Array(ref_next.data(), {n, hc, d}, mx::float32)) < 1e-5f,
          "mHC post_combine A_{i,j} parity");

    // Verify asymmetric fixture truly distinguishes A from A^T.
    const float transpose_gap = max_abs_diff(
        x_next, Array(ref_next_transposed.data(), {n, hc, d}, mx::float32));
    check(transpose_gap > 0.25f, "mHC asymmetric fixture must distinguish A from A^T");

    // Verify exact row independence across batch size.
    for (int i = 0; i < n; ++i) {
        MhcMixes one = mhc_compute_mixes(slice_rows(x, i, i + 1), w, cfg, true);
        check(bits_equal(slice_rows(mixes.comb, i, i + 1), one.comb), "mHC row exactness");
    }
    std::cout << "PASS mHC Sinkhorn-20 + asymmetric A vs A^T (gap=" << transpose_gap << ")\n";
}

void test_mhc_contract_dual_mode() {
    Ernie55Config cfg;
    cfg.hidden_size = 16;
    cfg.hc_mult = 4;
    cfg.rms_norm_eps = 1e-6f;
    cfg.hc_eps = 1e-6f;

    const int n = 3;
    const int hc = cfg.hc_mult;
    const int d = cfg.hidden_size;
    const int k_dim = cfg.mhc_flat_dim();

    // Low-amplitude non-zero residual so sqrt(mean(v^2)) ~ 1e-6 cleanly separates
    // eps outside sqrt (denom ~ 2e-6) from eps inside sqrt (denom ~ 1.414e-6).
    Array x = make_f32({n, hc, d}, 201, 2e-6f);
    MhcContractWeights w;
    w.hc_head_fn = make_f32({k_dim, hc}, 202, 0.5f);
    w.hc_head_base = make_f32({hc}, 203, 0.1f);
    const float sc = 1.5f;
    w.hc_head_scale = Array(&sc, {1}, mx::float32);

    Array s_out = mhc_contract_scores(x, w, cfg, true, true);
    Array s_in = mhc_contract_scores(x, w, cfg, false, true);
    mx::eval(s_out, s_in);

    // Host reference for both modes.
    Array xc = mx::contiguous(x);
    Array fnc = mx::contiguous(w.hc_head_fn);
    Array basec = mx::contiguous(w.hc_head_base);
    mx::eval(xc, fnc, basec);
    const float* xd = xc.data<float>();
    const float* fnd = fnc.data<float>();
    const float* bd = basec.data<float>();

    std::vector<float> ref_out(static_cast<size_t>(n) * hc);
    std::vector<float> ref_in(static_cast<size_t>(n) * hc);
    for (int t = 0; t < n; ++t) {
        const float* v = xd + static_cast<size_t>(t) * k_dim;
        double sum_sq = 0.0;
        for (int k = 0; k < k_dim; ++k) sum_sq += static_cast<double>(v[k]) * v[k];
        const float mean_sq = static_cast<float>(sum_sq / k_dim);
        const float d_out = std::sqrt(mean_sq) + cfg.rms_norm_eps;
        const float d_in = std::sqrt(mean_sq + cfg.rms_norm_eps);
        for (int j = 0; j < hc; ++j) {
            float dot = 0.0f;
            for (int k = 0; k < k_dim; ++k) dot += v[k] * fnd[static_cast<size_t>(k) * hc + j];
            const float lo = sc * dot / d_out + bd[j];
            const float li = sc * dot / d_in + bd[j];
            ref_out[static_cast<size_t>(t) * hc + j] = 1.0f / (1.0f + std::exp(-lo)) + cfg.hc_eps;
            ref_in[static_cast<size_t>(t) * hc + j] = 1.0f / (1.0f + std::exp(-li)) + cfg.hc_eps;
        }
    }

    check(max_abs_diff(s_out, Array(ref_out.data(), {n, hc}, mx::float32)) < 1e-6f,
          "mhc_contract eps_outside_sqrt=true parity");
    check(max_abs_diff(s_in, Array(ref_in.data(), {n, hc}, mx::float32)) < 1e-6f,
          "mhc_contract eps_outside_sqrt=false parity");
    const float mode_diff = max_abs_diff(s_out, s_in);
    check(mode_diff > 1e-2f, "mhc_contract modes must differ on low-amplitude residuals");

    Array norm_w = make_bf16({d}, 204, 1.0f);
    Array h_norm = mhc_contract_norm(mx::astype(x, mx::bfloat16), w, norm_w, cfg, true, true);
    Array h_raw = mhc_contract_collapse(mx::astype(x, mx::bfloat16), w, cfg, true, true);
    Array h_exp = mx::fast::rms_norm(h_raw, norm_w, cfg.rms_norm_eps);
    check(bits_equal(h_norm, h_exp), "mhc_contract_norm matches collapse + rms_norm");
    std::cout << "PASS mhc_contract dual eps modes (mode_diff=" << mode_diff << ")\n";
}

void test_situ_glu_and_dense_mlp() {
    const std::vector<float> g_vals = {-50.0f, -8.0f, -2.0f, -0.25f, 0.0f, 0.25f, 2.0f, 8.0f, 50.0f};
    const std::vector<float> u_vals = {-100.0f, -25.0f, -5.0f, -0.5f, 0.0f, 0.5f, 5.0f, 25.0f, 100.0f};
    const int n = static_cast<int>(g_vals.size());

    Array g_f32(g_vals.data(), {1, n}, mx::float32);
    Array u_f32(u_vals.data(), {1, n}, mx::float32);
    Array y_f32 = situ_glu(g_f32, u_f32, 4.0f, 25.0f);
    mx::eval(y_f32);
    check(y_f32.dtype() == mx::float32, "situ_glu preserves f32 dtype");

    std::vector<float> ref(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const float g = g_vals[static_cast<size_t>(i)];
        const float u = u_vals[static_cast<size_t>(i)];
        const float sig = 1.0f / (1.0f + std::exp(-g));
        ref[static_cast<size_t>(i)] = 4.0f * std::tanh(g / 4.0f) * sig * 25.0f * std::tanh(u / 25.0f);
    }
    check(max_abs_diff(y_f32, Array(ref.data(), {1, n}, mx::float32)) < 1e-5f,
          "situ_glu f32 parity");

    Array g_bf = mx::astype(g_f32, mx::bfloat16);
    Array u_bf = mx::astype(u_f32, mx::bfloat16);
    Array y_bf = situ_glu(g_bf, u_bf, 4.0f, 25.0f);
    check(y_bf.dtype() == mx::bfloat16, "situ_glu preserves bf16 dtype");

    // Layer-0 dense SiTU-GLU MLP with FP8 [128, 128] weights.
    Ernie55Config cfg;
    cfg.hidden_size = 256;
    cfg.intermediate_size = 512;
    DenseSituMlpWeights mlp;
    mlp.gate_proj = LinearWeight::make_fp8_block(
        make_fp8_bytes({cfg.intermediate_size, cfg.hidden_size}, 301),
        make_fp8_scales({4, 2}, 302));
    mlp.up_proj = LinearWeight::make_fp8_block(
        make_fp8_bytes({cfg.intermediate_size, cfg.hidden_size}, 303),
        make_fp8_scales({4, 2}, 304));
    mlp.down_proj = LinearWeight::make_fp8_block(
        make_fp8_bytes({cfg.hidden_size, cfg.intermediate_size}, 305),
        make_fp8_scales({2, 4}, 306));

    Array x = make_bf16({4, cfg.hidden_size}, 307, 0.5f);
    Array out = dense_situ_mlp_forward(x, mlp, cfg, true);
    mx::eval(out);
    auto packed = mlp;
    vf::bailing::pack_fp8_parts(packed.packed_gate_up, std::array{&packed.gate_proj, &packed.up_proj});
    check(packed.nbytes() == mlp.nbytes() && packed.packed_gate_up.out_dim == 2 * cfg.intermediate_size,
          "dense gate and up pack without increasing resident bytes");
    check(bits_equal(dense_situ_mlp_forward(x, packed, cfg, true), out),
          "dense packed gate and up projections match at 0 ULP");
    for (int i = 0; i < 4; ++i) {
        Array single = dense_situ_mlp_forward(slice_rows(x, i, i + 1), mlp, cfg, true);
        check(bits_equal(slice_rows(out, i, i + 1), single), "dense SiTU MLP row exactness");
    }
    std::cout << "PASS SiTU-GLU + L0 dense FP8 MLP\n";
}

void test_multimax_real_bf16() {
    // Official checkpoint BF16 values decoded from model.lm_head.multimax_{ranges,ts}.
    const std::array<float, 4> r_vals = {15.625f, 15.9375f, 8.75f, 0.3671875f};
    const std::array<float, 4> t_vals = {-0.1337890625f, 0.279296875f, -0.09765625f, -0.0301513671875f};

    MultiMaxWeights w;
    w.ranges = mx::astype(Array(r_vals.data(), {4}, mx::float32), mx::bfloat16);
    w.ts = mx::astype(Array(t_vals.data(), {4}, mx::float32), mx::bfloat16);

    // Verify BF16 round-trip is exact for these real checkpoint constants.
    check(max_abs_diff(w.ranges, Array(r_vals.data(), {4}, mx::float32)) == 0.0f,
          "multimax ranges exact bf16");
    check(max_abs_diff(w.ts, Array(t_vals.data(), {4}, mx::float32)) == 0.0f,
          "multimax ts exact bf16");

    // Probe all 5 piecewise regions plus boundary points.
    const std::vector<float> logits_vec = {
        -10.0f, 0.0f, 0.3671875f, 4.0f, 8.75f, 12.0f, 15.625f, 15.8f, 15.9375f, 25.0f
    };
    Array l_f32(logits_vec.data(), {2, 5}, mx::float32);
    Array stock_f32 = multimax_apply_stock(l_f32, w);
    Array fused_f32 = multimax_apply(l_f32, w);
    check(bits_equal(stock_f32, fused_f32), "multimax f32 0-ULP stock vs fused");

    std::vector<float> ref(logits_vec.size());
    for (size_t i = 0; i < logits_vec.size(); ++i) {
        const float l = logits_vec[i];
        const float d0 = std::max(r_vals[0] - l, 0.0f);
        const float d1 = std::max(l - r_vals[1], 0.0f);
        const float d2 = std::max(r_vals[2] - l, 0.0f);
        const float d3 = std::max(l - r_vals[3], 0.0f);
        ref[i] = l + t_vals[0] * d0 + t_vals[1] * d1 + t_vals[2] * (d2 * d2) + t_vals[3] * (d3 * d3);
    }
    check(max_abs_diff(fused_f32, Array(ref.data(), {2, 5}, mx::float32)) < 1e-5f,
          "multimax scalar CPU reference parity");

    Array l_bf = mx::astype(l_f32, mx::bfloat16);
    check(bits_equal(multimax_apply_stock(l_bf, w), multimax_apply(l_bf, w)),
          "multimax bf16 0-ULP stock vs fused");
    std::cout << "PASS MultiMax real BF16 constants (0 ULP stock vs fused)\n";
}

void test_latent_moe_mxfp4_decode() {
    if (mx::default_device() != mx::Device::gpu) {
        return;
    }
    constexpr int width = 2048;
    Ernie55Config cfg;
    LatentMoeWeights w;
    const auto make_bank = [](unsigned seed) {
        auto packed = mx::random::bits({512, 2048, 256}, mx::random::key(seed));
        auto scales = mx::random::randint(121, 126, {512, 2048, 64}, mx::uint8, mx::random::key(seed + 1));
        mx::eval(packed, scales);
        return Mxfp4ExpertBank3D::make(packed, scales);
    };
    w.w1_bank = make_bank(801);
    w.w2_bank = make_bank(803);
    w.w3_bank = make_bank(805);
    const auto w1_storage = w.w1_bank.packed.data_shared_ptr();
    const auto w3_storage = w.w3_bank.packed.data_shared_ptr();
    const auto w1_nbytes = w.w1_bank.nbytes();
    const auto w3_nbytes = w.w3_bank.nbytes();
    check(w1_storage != w3_storage, "SiTU projections must use independent weight banks");
    check(latent_moe_situ_params(cfg).size() >= 8, "SiTU params must use device address space");

    const auto make_ids = [](int rows) {
        // Rotate a small expert set to exercise reuse and preserve the original route order.
        std::vector<uint32_t> data(rows * 10 + 1);
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < 10; ++k) {
                data[1 + r * 10 + k] = (k + r * 3) % 11;
            }
        }
        auto storage = Array(data.data(), {rows * 10 + 1}, mx::uint32);
        return mx::reshape(mx::slice(storage, {1}, {rows * 10 + 1}), {rows, 10});
    };
    const auto run = [&](const Array& z, const Array& ids, bool exact) {
        std::optional<Array> inverse;
        Array stock = project_latent_moe_stock(z, ids, w, cfg, exact, inverse);
        if (inverse) {
            stock = mx::take(stock, *inverse, 0);
        }
        std::optional<Array> fused_inverse;
        auto fused = project_latent_moe_routes(z, ids, w, cfg, exact, fused_inverse);
        check(!fused_inverse, "fused projection must preserve route order");
        check(bits_equal(fused, stock), "SiTU MXFP4 decode must match stock routes at 0 ULP");
    };

    // Cover the original widths and the endpoints and midpoints between them.
    for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32,
                     33, 48, 63, 64, 65, 96, 127, 128, 129, 160, 204}) {
        auto storage = make_bf16({rows * width + 2}, static_cast<uint32_t>(820 + rows), 0.5f);
        auto z = mx::reshape(mx::slice(storage, {2}, {rows * width + 2}), {rows, width});
        auto ids = make_ids(rows);
        mx::eval(z, ids);
        check(z.offset() == 4 && reinterpret_cast<uintptr_t>(z.data<mx::bfloat16_t>()) % 16 == 4 &&
              ids.offset() == 4 && reinterpret_cast<uintptr_t>(ids.data<uint32_t>()) % 16 == 4,
              "SiTU MXFP4 inputs must use true 4-byte offset slices");
        for (bool exact : {false, true}) {
            const bool expected = exact || rows != 8;
            check(latent_moe_mxfp4_decode_supported(z, ids, w, exact) == expected,
                  "SiTU MXFP4 decode must use only measured winning rows");
            if (expected) {
                run(z, ids, exact);
            }
        }
    }

    for (int rows : {0, 205, 513}) {
        auto outside_z = mx::zeros({rows, width}, mx::bfloat16);
        auto outside_ids = mx::zeros({rows, 10}, mx::uint32);
        for (bool exact : {false, true}) {
            if (rows == 205 && exact) continue;
            check(!latent_moe_mxfp4_decode_supported(outside_z, outside_ids, w, exact),
                  "SiTU MXFP4 decode must reject rows outside the kernel range");
        }
    }

    const auto ids = make_ids(2);
    const auto z = make_bf16({2, width}, 857);
    {
        const char* previous = std::getenv("VESPERFORGE_ERNIE55_MXFP4_DECODE");
        const auto restore = previous ? std::optional<std::string>(previous) : std::nullopt;
        ::setenv("VESPERFORGE_ERNIE55_MXFP4_DECODE", "0", 1);
        std::optional<Array> inverse;
        auto fallback = project_latent_moe_routes(z, ids, w, cfg, false, inverse);
        if (restore) {
            ::setenv("VESPERFORGE_ERNIE55_MXFP4_DECODE", restore->c_str(), 1);
        } else {
            ::unsetenv("VESPERFORGE_ERNIE55_MXFP4_DECODE");
        }
        check(inverse.has_value(), "ENV=0 must use sorted MLX projection");
        std::optional<Array> stock_inverse;
        check(bits_equal(fallback, project_latent_moe_stock(z, ids, w, cfg, false, stock_inverse)),
              "ENV=0 must match stock at 0 ULP");
    }
    {
        const auto previous = mx::default_device();
        mx::set_default_device(mx::Device::cpu);
        const bool supported = latent_moe_mxfp4_decode_supported(z, ids, w, true);
        mx::set_default_device(previous);
        check(!supported, "CPU must use the stock projection");
    }
    for (float value : {std::numeric_limits<float>::quiet_NaN(), INFINITY, -INFINITY}) {
        auto edge = mx::concatenate({mx::full({1, width}, value, mx::bfloat16),
                                     mx::slice(z, {1, 0}, {2, width})}, 0);
        std::optional<Array> inverse;
        auto stock = project_latent_moe_stock(edge, ids, w, cfg, true, inverse);
        auto fused = project_latent_moe_mxfp4(edge, ids, w, cfg);
        check(bits_equal(mx::isnan(fused), mx::isnan(stock)) &&
              bits_equal(mx::isinf(fused), mx::isinf(stock)), "SiTU MXFP4 must preserve nonfinite classifications");
        check(bits_equal(mx::where(mx::isnan(fused), mx::zeros_like(fused), fused),
                         mx::where(mx::isnan(stock), mx::zeros_like(stock), stock)),
              "SiTU MXFP4 must preserve non-NaN bits beside nonfinite inputs");
    }
    check(w.w1_bank.packed.data_shared_ptr() == w1_storage &&
          w.w3_bank.packed.data_shared_ptr() == w3_storage &&
          w.w1_bank.nbytes() == w1_nbytes && w.w3_bank.nbytes() == w3_nbytes,
          "SiTU MXFP4 decode must preserve both weight banks");
    std::cout << "PASS latent MoE MXFP4 decode: route bits, offsets, guards, and nonfinite inputs\n";
}

void test_latent_moe_mxfp4() {
    Ernie55Config cfg;
    cfg.hidden_size = 256;
    cfg.moe_latent_size = 128;
    cfg.moe_intermediate_size = 128;
    cfg.n_routed_experts = 32;
    cfg.num_experts_per_tok = 10;
    cfg.routed_scaling_factor = 3.0f;
    cfg.routed_scaling_factor_learnable = true;
    cfg.norm_topk_prob = true;
    cfg.latent_moe_use_norm = true;

    LatentMoeWeights w;
    w.gate = LinearWeight::make_dense(make_bf16({cfg.n_routed_experts, cfg.hidden_size}, 401, 0.25f));
    w.gate_1 = LinearWeight::make_dense(make_bf16({cfg.n_routed_experts, cfg.hidden_size}, 402, 0.25f));
    w.e_score_correction_bias = make_f32({cfg.n_routed_experts}, 403, 0.4f);
    w.routed_scaling_factor_param = mx::add(
        mx::abs(make_f32({cfg.n_routed_experts}, 404, 1.5f)), Array(0.5f, mx::float32));

    w.fc1_latent_proj = LinearWeight::make_fp8_block(
        make_fp8_bytes({cfg.moe_latent_size, cfg.hidden_size}, 405),
        make_fp8_scales({1, 2}, 406));
    w.fc2_latent_proj = LinearWeight::make_fp8_block(
        make_fp8_bytes({cfg.hidden_size, cfg.moe_latent_size}, 407),
        make_fp8_scales({2, 1}, 408));
    w.latent_norm = make_bf16({cfg.moe_latent_size}, 409, 1.0f);

    w.w1_bank = make_mxfp4_bank(cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.moe_latent_size, 410);
    w.w2_bank = make_mxfp4_bank(cfg.n_routed_experts, cfg.moe_latent_size, cfg.moe_intermediate_size, 411);
    w.w3_bank = make_mxfp4_bank(cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.moe_latent_size, 412);

    w.shared_w1 = LinearWeight::make_fp8_block(
        make_fp8_bytes({cfg.moe_intermediate_size, cfg.hidden_size}, 413),
        make_fp8_scales({1, 2}, 414));
    w.shared_w2 = LinearWeight::make_fp8_block(
        make_fp8_bytes({cfg.hidden_size, cfg.moe_intermediate_size}, 415),
        make_fp8_scales({2, 1}, 416));
    w.shared_w3 = LinearWeight::make_fp8_block(
        make_fp8_bytes({cfg.moe_intermediate_size, cfg.hidden_size}, 417),
        make_fp8_scales({1, 2}, 418));

    auto packed = w;
    packed.pack_shared_projections();
    check(packed.packed_latent_shared.out_dim == 384 && packed.nbytes() == w.nbytes(),
          "latent and shared FP8 weights pack without increasing resident bytes");
    const char* previous_sort = std::getenv("VESPERFORGE_ERNIE55_SORT_ROUTES");
    const std::optional<std::string> original_sort =
        previous_sort ? std::optional<std::string>(previous_sort) : std::nullopt;
    for (int m : {4, 8}) {
        auto x = make_bf16({m, cfg.hidden_size}, static_cast<uint32_t>(420 + m), 0.5f);
        const auto before = latent_moe_weighted_sum_dispatches;
        setenv("VESPERFORGE_ERNIE55_SORT_ROUTES", "0", 1);
        const auto unsorted = latent_moe_forward(x, w, cfg, true);
        check(latent_moe_weighted_sum_dispatches == before + 1, "unsorted MoE dispatches the weighted sum");
        setenv("VESPERFORGE_ERNIE55_SORT_ROUTES", "1", 1);
        check(bits_equal(latent_moe_forward(x, w, cfg, true), unsorted),
              "exact sorted routes match unsorted routes at 0 ULP");
        check(latent_moe_weighted_sum_dispatches == before + 2, "sorted MoE dispatches the weighted sum");
        check(bits_equal(latent_moe_forward(x, packed, cfg, true), unsorted),
              "packed latent and shared projections match separate projections at 0 ULP");
    }
    if (original_sort) setenv("VESPERFORGE_ERNIE55_SORT_ROUTES", original_sort->c_str(), 1);
    else unsetenv("VESPERFORGE_ERNIE55_SORT_ROUTES");

    for (int m : {16, 64}) {
        const auto x = make_bf16({m, cfg.hidden_size}, static_cast<uint32_t>(430 + m), 0.5f);
        const auto [routed, shared] = latent_moe_forward_split(x, packed, cfg, false);
        const auto [routed_ref, shared_ref] = latent_moe_forward_split(x, w, cfg, false);
        check(bits_equal(routed, routed_ref) && bits_equal(shared, shared_ref),
              "packed latent MoE prefill matches separate projections at 0 ULP");
    }

    // Pre-dequantize the small synthetic MXFP4 banks once for reference comparison.
    Array w1_deq = mx::dequantize(
        w.w1_bank.packed, w.w1_bank.scales, std::nullopt, 32, 4, "mxfp4", std::nullopt, mx::float32);
    Array w2_deq = mx::dequantize(
        w.w2_bank.packed, w.w2_bank.scales, std::nullopt, 32, 4, "mxfp4", std::nullopt, mx::float32);
    Array w3_deq = mx::dequantize(
        w.w3_bank.packed, w.w3_bank.scales, std::nullopt, 32, 4, "mxfp4", std::nullopt, mx::float32);
    mx::eval(w1_deq, w2_deq, w3_deq);

    // Test router bias-only ranking and learned scaling without extra 3.0 factor.
    Array x_route = make_bf16({4, cfg.hidden_size}, 420, 0.4f);
    MoeRouteOutput r = ernie55_moe_route(x_route, w, cfg, true);
    mx::eval(r.expert_ids, r.weights, r.raw_scores);
    Array s_sel = mx::take_along_axis(r.raw_scores, r.expert_ids, -1);
    Array expected_w = mx::multiply(
        mx::divide(s_sel, mx::maximum(mx::sum(s_sel, -1, true), Array(1e-20f, mx::float32))),
        mx::take(w.routed_scaling_factor_param, r.expert_ids, 0));
    check(max_abs_diff(r.weights, expected_w) < 1e-6f,
          "router weights use unbiased s and learned per-expert scale");

    // Verify deterministic tie-breaking to smaller expert indices when all biased scores match.
    {
        LatentMoeWeights zero_w = w;
        zero_w.e_score_correction_bias = mx::zeros({cfg.n_routed_experts}, mx::float32);
        MoeRouteOutput tie_r = ernie55_moe_route(mx::zeros({2, cfg.hidden_size}, mx::bfloat16), zero_w, cfg, true);
        mx::eval(tie_r.expert_ids);
        const uint32_t* ids = tie_r.expert_ids.data<uint32_t>();
        for (int row = 0; row < 2; ++row) {
            for (int k = 0; k < cfg.num_experts_per_tok; ++k) {
                check(ids[row * cfg.num_experts_per_tok + k] == static_cast<uint32_t>(k),
                      "router tie-break selects smaller expert indices");
            }
        }
    }

    // Verify MXFP4 low-nibble-even / high-nibble-odd E2M1 x UE8M0 decoding across all 16 codes.
    {
        constexpr std::array<float, 8> mag{0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        std::array<uint8_t, 16> raw_bytes{};
        for (size_t i = 0; i < 16; ++i) {
            const uint8_t lo = static_cast<uint8_t>((2 * i) & 15u);
            const uint8_t hi = static_cast<uint8_t>((2 * i + 1) & 15u);
            raw_bytes[i] = static_cast<uint8_t>(lo | (hi << 4));
        }
        auto packed_u32 = std::bit_cast<std::array<uint32_t, 4>>(raw_bytes);
        const uint8_t scale_byte = 126u;  // 2^-1 = 0.5
        Mxfp4ExpertBank3D mini = Mxfp4ExpertBank3D::make(
            Array(packed_u32.data(), {1, 1, 4}, mx::uint32),
            Array(&scale_byte, {1, 1, 1}, mx::uint8));
        std::vector<float> eye(32 * 32, 0.0f);
        for (int i = 0; i < 32; ++i) eye[static_cast<size_t>(i) * 32 + i] = 1.0f;
        Array basis(eye.data(), {32, 32}, mx::float32);
        Array eids = mx::zeros({32, 1}, mx::uint32);
        Array proj = mxfp4_expert_bank_project(basis, mini, eids, mx::float32);
        mx::eval(proj);
        const float* pdata = proj.data<float>();
        for (int i = 0; i < 32; ++i) {
            const uint32_t nib = static_cast<uint32_t>(i & 15);
            const float expected = std::ldexp((nib & 8u) ? -mag[nib & 7u] : mag[nib & 7u], -1);
            check(pdata[i] == expected, "MXFP4 E2M1 nibble order and UE8M0 scale");
        }
    }

    // Test T = 1, 4, 33, 64 for both mxfp4_expert_bank_project and full latent_moe_forward.
    for (int t : {1, 4, 33, 64}) {
        Array x = make_bf16({t, cfg.hidden_size}, 500 + static_cast<uint32_t>(t), 0.35f);
        Array actual = latent_moe_forward(x, w, cfg, true);
        mx::eval(actual);

        // Explicit dequantize reference path.
        MoeRouteOutput rt = ernie55_moe_route(x, w, cfg, true);
        Array z = vf::bailing::linear_project(x, w.fc1_latent_proj, true, x.dtype());
        Array z_f = mx::astype(z, mx::float32);
        Array e_flat = mx::reshape(rt.expert_ids, {t * cfg.num_experts_per_tok});
        Array z_rep = mx::reshape(
            mx::broadcast_to(mx::expand_dims(z_f, 1), {t, cfg.num_experts_per_tok, cfg.moe_latent_size}),
            {t * cfg.num_experts_per_tok, 1, cfg.moe_latent_size});

        Array g_ref = mx::gather_mm(z_rep, mx::swapaxes(w1_deq, -2, -1), std::nullopt, e_flat);
        Array u_ref = mx::gather_mm(z_rep, mx::swapaxes(w3_deq, -2, -1), std::nullopt, e_flat);
        Array act_ref = situ_glu(
            mx::astype(g_ref, x.dtype()), mx::astype(u_ref, x.dtype()),
            cfg.activation_situ_beta, cfg.activation_situ_linear_beta, x.dtype());
        Array e_ref = mx::gather_mm(
            mx::astype(act_ref, mx::float32), mx::swapaxes(w2_deq, -2, -1), std::nullopt, e_flat);
        Array e_ref_3d = mx::astype(
            mx::reshape(mx::squeeze(e_ref, 1), {t, cfg.num_experts_per_tok, cfg.moe_latent_size}),
            x.dtype());

        Array routed_lat = mx::sum(
            mx::multiply(mx::astype(e_ref_3d, mx::float32), mx::expand_dims(rt.weights, -1)), 1);
        routed_lat = mx::fast::rms_norm(mx::astype(routed_lat, x.dtype()), w.latent_norm, cfg.rms_norm_eps);
        Array routed_y = vf::bailing::linear_project(routed_lat, w.fc2_latent_proj, true, x.dtype());

        Array sg = vf::bailing::linear_project(x, w.shared_w1, true, x.dtype());
        Array su = vf::bailing::linear_project(x, w.shared_w3, true, x.dtype());
        Array sh = situ_glu(sg, su, cfg.activation_situ_beta, cfg.activation_situ_linear_beta, x.dtype());
        Array shared_y = vf::bailing::linear_project(sh, w.shared_w2, true, x.dtype());
        Array ref_out = mx::astype(
            mx::add(mx::astype(routed_y, mx::float32), mx::astype(shared_y, mx::float32)),
            x.dtype());
        mx::eval(ref_out);

        const float err = max_abs_diff(actual, ref_out);
        Array bank_out_f32 = mxfp4_expert_bank_project(z_f, w.w1_bank, rt.expert_ids, mx::float32);
        Array bank_ref = mx::reshape(mx::squeeze(g_ref, 1), {t, cfg.num_experts_per_tok, cfg.moe_intermediate_size});
        const float bank_err_f32 = max_abs_diff(bank_out_f32, bank_ref);
        Array bank_out_bf16 = mxfp4_expert_bank_project(z, w.w1_bank, rt.expert_ids, mx::bfloat16);
        const float bank_err_bf16 = max_abs_diff(bank_out_bf16, mx::astype(bank_ref, mx::bfloat16));
        check(err < 1e-1f, "latent MoE MXFP4 vs dequantize reference");
        check(bank_err_f32 < 1e-4f, "mxfp4_expert_bank_project f32 vs dequantize");
        check(bank_err_bf16 < 1e-1f, "mxfp4_expert_bank_project bf16 vs dequantize");
        std::cout << "PASS Latent MoE MXFP4 T=" << t
                  << " (full_err=" << err
                  << ", bank_f32_err=" << bank_err_f32
                  << ", bank_bf16_err=" << bank_err_bf16 << ")\n";
    }
}

void test_grouped_wo_a_and_tail_fp8() {
    // Grouped WO-A: [8, 1024, 4096] FP8 with [8, 8, 32] scales (stacked [8192, 4096] + [64, 32]).
    constexpr int o_groups = 8;
    constexpr int o_lora_rank = 1024;
    constexpr int group_in_dim = 4096;
    constexpr int heads = 64;
    constexpr int v_dim = 512;

    Array w_stacked_u8 = make_fp8_bytes({o_groups * o_lora_rank, group_in_dim}, 601);
    Array s_stacked = make_fp8_scales({o_groups * (o_lora_rank / 128), group_in_dim / 128}, 602, 0.002f);
    LinearWeight stacked_lw = LinearWeight::make_fp8_block(w_stacked_u8, s_stacked);

    GroupedLinearWeight gw_from_stacked = GroupedLinearWeight::make_from_stacked(stacked_lw, o_groups);
    GroupedLinearWeight gw_from_3d = GroupedLinearWeight::make_fp8_grouped(
        mx::reshape(w_stacked_u8, {o_groups, o_lora_rank, group_in_dim}),
        mx::reshape(s_stacked, {o_groups, o_lora_rank / 128, group_in_dim / 128}));

    Array x_hca = make_bf16({4, heads, v_dim}, 603, 0.3f);
    Array y_stacked = grouped_wo_a_project(x_hca, gw_from_stacked, true, mx::float32);
    Array y_3d = grouped_wo_a_project(x_hca, gw_from_3d, true, mx::float32);
    check(bits_equal(y_stacked, y_3d), "grouped WO-A stacked vs 3D 0-ULP");

    for (int m : {1, 4, 7, 8}) {
        const auto x = make_bf16({m, heads, v_dim}, static_cast<uint32_t>(603 + m), 0.3f);
        check(bits_equal(grouped_wo_a_project(x, gw_from_stacked, true, mx::bfloat16),
                         grouped_wo_a_project(x, gw_from_3d, true, mx::bfloat16)),
              "grouped 3D Metal WO-A matches separate FP8 projections at 0 ULP");
    }

    // Verify against explicit per-group FP8 dequantization.
    Array x_g = mx::reshape(mx::astype(x_hca, mx::float32), {4, o_groups, group_in_dim});
    std::vector<Array> ref_parts;
    for (int g = 0; g < o_groups; ++g) {
        Array wg_f32 = gw_from_stacked.groups[static_cast<size_t>(g)].dequantize_f32();
        Array xg_i = mx::squeeze(mx::slice(x_g, {0, g, 0}, {4, g + 1, group_in_dim}), 1);
        ref_parts.push_back(mx::matmul(xg_i, mx::transpose(wg_f32), mx::Device::cpu));
    }
    Array y_ref = mx::concatenate(ref_parts, -1);
    const float wo_a_err = max_abs_diff(y_stacked, y_ref);
    check(wo_a_err < 1e-3f, "grouped WO-A FP8 vs dequantized reference");
    for (int i = 0; i < 4; ++i) {
        Array one = grouped_wo_a_project(slice_rows(x_hca, i, i + 1), gw_from_stacked, true, mx::float32);
        check(bits_equal(slice_rows(y_stacked, i, i + 1), one), "grouped WO-A row exactness");
    }
    std::cout << "PASS grouped WO-A [8, 1024, 4096] (err=" << wo_a_err << ")\n";

    // Tail-block FP8: MLA kv_a_proj_with_mqa [576, 4096] with [5, 32] scale_inv (5th block has 64 rows).
    constexpr int tail_out = 576;
    constexpr int tail_in = 4096;
    Array w_tail = make_fp8_bytes({tail_out, tail_in}, 701);
    Array s_tail = make_fp8_scales({5, 32}, 702, 0.002f);
    LinearWeight lw_tail = LinearWeight::make_fp8_block(w_tail, s_tail);

    Array x_tail = make_bf16({4, tail_in}, 703, 0.3f);
    Array y_tail = vf::bailing::linear_project(x_tail, lw_tail, true, mx::float32);
    Array y_tail_ref = mx::matmul(
        mx::astype(x_tail, mx::float32), mx::transpose(lw_tail.dequantize_f32()), mx::Device::cpu);
    const float tail_err = max_abs_diff(y_tail, y_tail_ref);
    check(tail_err < 1e-3f, "576x4096 tail-block FP8 full parity");
    // Specifically check tail rows 512..575.
    const float fifth_block_err = max_abs_diff(
        mx::slice(y_tail, {0, 512}, {4, 576}),
        mx::slice(y_tail_ref, {0, 512}, {4, 576}));
    check(fifth_block_err < 1e-3f, "576x4096 5th tail block parity");
    for (int i = 0; i < 4; ++i) {
        Array one = vf::bailing::linear_project(slice_rows(x_tail, i, i + 1), lw_tail, true, mx::float32);
        check(bits_equal(slice_rows(y_tail, i, i + 1), one), "576x4096 tail-block row exactness");
    }
    std::cout << "PASS 576x4096 tail-block FP8 (err=" << tail_err
              << ", 5th_block_err=" << fifth_block_err << ")\n";
}

void test_mhc_compute_mixes() {
    const Ernie55Config cfg;
    MhcWeights w;
    w.mapping_proj = make_f32({cfg.mhc_flat_dim(), cfg.mhc_proj_dim()}, 1901, 0.025f);
    w.alpha_pre = Array({0.8f});
    w.alpha_post = Array({1.1f});
    w.alpha_res = Array({0.9f});
    w.bias = make_f32({cfg.mhc_proj_dim()}, 1902, 0.1f);
    std::vector<Array> roots;
    w.pretranspose(roots);

    for (int n : {1, 4, 7, 8, 65}) {
        auto x = make_bf16({n, cfg.hc_mult, cfg.hidden_size}, static_cast<uint32_t>(1903 + n), 0.4f);
        const auto fused = mhc_compute_mixes(x, w, cfg, true);
        const auto stock = mhc_compute_mixes_stock(x, w, cfg, true);
        check(bits_equal(fused.pre, stock.pre) && bits_equal(fused.post, stock.post) &&
              bits_equal(fused.comb, stock.comb), "mHC exact decode and prefill match FP32 reference at 0 ULP");
    }

    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    auto x = make_bf16({65, cfg.hc_mult, cfg.hidden_size}, 1970, 0.4f);
    const auto full = mhc_compute_mixes(x, w, cfg, false);
    for (int n : {16, 65}) {
        const auto input = slice_rows(x, 0, n);
        const auto fused = n == 65 ? full : mhc_compute_mixes(input, w, cfg, false);
        const auto stock = mhc_compute_mixes_stock(input, w, cfg, false);
        check(max_abs_diff(fused.pre, stock.pre) < 2e-5f &&
              max_abs_diff(fused.post, stock.post) < 2e-5f &&
              max_abs_diff(fused.comb, stock.comb) < 2e-5f, "mHC fused prefill matches FP32 reference");
    }
    const auto moved = mx::concatenate({slice_rows(x, 64, 65), slice_rows(x, 0, 64)}, 0);
    const auto reordered = mhc_compute_mixes(moved, w, cfg, false);
    check(bits_equal(slice_rows(full.pre, 64, 65), slice_rows(reordered.pre, 0, 1)) &&
          bits_equal(slice_rows(full.post, 64, 65), slice_rows(reordered.post, 0, 1)) &&
          bits_equal(slice_rows(full.comb, 64, 65), slice_rows(reordered.comb, 0, 1)),
          "mHC prefill tail row is independent of threadgroup position");
    check(bits_equal(slice_rows(full.pre, 0, 64), slice_rows(reordered.pre, 1, 65)) &&
          bits_equal(slice_rows(full.post, 0, 64), slice_rows(reordered.post, 1, 65)) &&
          bits_equal(slice_rows(full.comb, 0, 64), slice_rows(reordered.comb, 1, 65)),
          "mHC prefill rows are independent at 0 ULP");

    const auto old_device = mx::default_device();
    const auto first = slice_rows(x, 0, 1);
    const auto gpu = mhc_compute_mixes(first, w, cfg);
    mx::eval(gpu.pre, gpu.post, gpu.comb);
    mx::set_default_device(mx::Device::cpu);
    const auto cpu = mhc_compute_mixes(first, w, cfg);
    const bool cpu_matches = max_abs_diff(cpu.pre, gpu.pre) < 2e-5f &&
                             max_abs_diff(cpu.post, gpu.post) < 2e-5f &&
                             max_abs_diff(cpu.comb, gpu.comb) < 2e-5f;
    mx::set_default_device(old_device);
    check(cpu_matches, "mHC CPU fallback matches GPU reference within tolerance");
}

void test_fused_spine_and_moe_zero_ulp() {
    for (int d : {16, 64, 256, 4096}) {
        for (int n : {1, 8, 64}) {
            Array pre = make_f32({n, 4}, static_cast<uint32_t>(800 + d + n), 0.5f);
            Array post = make_f32({n, 4}, static_cast<uint32_t>(900 + d + n), 0.5f);
            Array comb = make_f32({n, 4, 4}, static_cast<uint32_t>(1000 + d + n), 0.5f);
            Array xb = make_bf16({n, 4, d}, static_cast<uint32_t>(1100 + d + n), 0.5f);
            Array yb = make_bf16({n, d}, static_cast<uint32_t>(1200 + d + n), 0.5f);
            Array nwb = make_bf16({d}, static_cast<uint32_t>(1300 + d + n), 1.0f);
            Array xf = make_f32({n, 4, d}, static_cast<uint32_t>(1400 + d + n), 0.5f);
            Array yf = make_f32({n, d}, static_cast<uint32_t>(1500 + d + n), 0.5f);
            Array nwf = make_f32({d}, static_cast<uint32_t>(1600 + d + n), 1.0f);
            check(bits_equal(mhc_pre_norm(xb, pre, nwb, 1e-6f), mhc_pre_norm_stock(xb, pre, nwb, 1e-6f)) &&
                  bits_equal(mhc_pre_norm(xf, pre, nwf, 1e-6f), mhc_pre_norm_stock(xf, pre, nwf, 1e-6f)),
                  "mhc_pre_norm 0-ULP vs stock");
            check(bits_equal(mhc_post_combine(xb, yb, post, comb), mhc_post_combine_stock(xb, yb, post, comb)) &&
                  bits_equal(mhc_post_combine(xf, yf, post, comb), mhc_post_combine_stock(xf, yf, post, comb)) &&
                  bits_equal(mhc_post_combine(xb, yf, post, comb), mhc_post_combine_stock(xb, yf, post, comb)),
                  "mhc_post_combine 0-ULP vs stock");
        }
    }
    for (int n : {9, 255, 2048}) {
        Array g = make_bf16({n, 8}, static_cast<uint32_t>(1700 + n), 3.0f);
        Array u = make_bf16({n, 8}, static_cast<uint32_t>(1800 + n), 6.0f);
        check(bits_equal(situ_glu(g, u, 4.0f, 25.0f), situ_glu_stock(g, u, 4.0f, 25.0f)) &&
              bits_equal(situ_glu(g, u, 4.0f, 25.0f, mx::float32), situ_glu_stock(g, u, 4.0f, 25.0f, mx::float32)),
              "situ_glu 0-ULP vs stock");
    }
    {
        Ernie55Config cfg;
        cfg.hidden_size = 64;
        cfg.hc_mult = 4;
        MhcWeights mw_t;
        mw_t.mapping_proj_t = mx::contiguous(mx::transpose(make_f32({cfg.mhc_flat_dim(), cfg.mhc_proj_dim()}, 1901, 0.25f)));
        mw_t.alpha_pre = Array({0.8f});
        mw_t.alpha_post = Array({1.1f});
        mw_t.alpha_res = Array({0.9f});
        mw_t.bias = make_f32({cfg.mhc_proj_dim()}, 1902, 0.1f);
        Array x = make_bf16({8, cfg.hc_mult, cfg.hidden_size}, 1903, 0.4f);
        MhcMixes full = mhc_compute_mixes(x, mw_t, cfg, true);
        for (int i = 0; i < 8; ++i) {
            MhcMixes single = mhc_compute_mixes(slice_rows(x, i, i + 1), mw_t, cfg, true);
            check(bits_equal(slice_rows(full.pre, i, i + 1), single.pre) &&
                  bits_equal(slice_rows(full.post, i, i + 1), single.post) &&
                  bits_equal(slice_rows(full.comb, i, i + 1), single.comb),
                  "pretransposed mHC W=8 row exactness 0-ULP");
        }
    }
    for (auto [m, e, k, norm_prob, learnable] : {std::tuple{1, 4, 2, true, true},
                                                {8, 32, 10, true, false},
                                                {16, 512, 10, false, true},
                                                {16, 512, 10, true, true}}) {
        Ernie55Config cfg;
        cfg.hidden_size = 64;
        cfg.n_routed_experts = e;
        cfg.num_experts_per_tok = k;
        cfg.norm_topk_prob = norm_prob;
        cfg.routed_scaling_factor_learnable = learnable;
        LatentMoeWeights w;
        w.gate = LinearWeight::make_dense(make_bf16({e, 64}, static_cast<uint32_t>(2000 + e), 0.25f));
        w.gate_1 = LinearWeight::make_dense(make_bf16({e, 64}, static_cast<uint32_t>(2100 + e), 0.25f));
        w.e_score_correction_bias = make_f32({e}, static_cast<uint32_t>(2200 + e), 0.3f);
        w.routed_scaling_factor_param = make_f32({e}, static_cast<uint32_t>(2300 + e), 1.0f);
        Array x = make_bf16({m, 64}, static_cast<uint32_t>(2400 + m), 0.5f);
        MoeRouteOutput fus = ernie55_moe_route(x, w, cfg, true);
        MoeRouteOutput stk = ernie55_moe_route_stock(x, w, cfg, true);
        check(bits_equal(fus.expert_ids, stk.expert_ids) &&
              bits_equal(fus.weights, stk.weights) &&
              bits_equal(fus.raw_scores, stk.raw_scores),
              "fused ernie55_moe_route 0-ULP vs stock");
    }
    {
        Ernie55Config cfg;
        cfg.hidden_size = 64;
        cfg.n_routed_experts = 64;
        cfg.num_experts_per_tok = 10;
        LatentMoeWeights w;
        w.gate = LinearWeight::make_dense(mx::zeros({64, 64}, mx::bfloat16));
        w.gate_1 = LinearWeight::make_dense(mx::zeros({64, 64}, mx::bfloat16));
        std::vector<float> bias(64, 0.0f);
        bias[0] = std::numeric_limits<float>::quiet_NaN();
        bias[17] = std::numeric_limits<float>::quiet_NaN();
        w.e_score_correction_bias = Array(bias.data(), {64}, mx::float32);
        w.routed_scaling_factor_param = make_f32({64}, 2500, 1.0f);
        Array x = mx::zeros({2, 64}, mx::bfloat16);
        MoeRouteOutput fus = ernie55_moe_route(x, w, cfg, true);
        MoeRouteOutput stk = ernie55_moe_route_stock(x, w, cfg, true);
        check(bits_equal(fus.expert_ids, stk.expert_ids) && bits_equal(fus.weights, stk.weights),
              "fused ernie55_moe_route NaN/tie-break 0-ULP vs stock");

        // Edge cases: NaN vs -INF, -0.0f vs +0.0f, and NaN logit normalization propagation.
        LatentMoeWeights edge_w = w;
        Array l_zero = mx::zeros({1, 64}, mx::float32);
        std::vector<float> edge_bias(64, -std::numeric_limits<float>::infinity());
        edge_bias[5] = std::numeric_limits<float>::quiet_NaN();
        edge_w.e_score_correction_bias = Array(edge_bias.data(), {64}, mx::float32);
        MoeRouteOutput f1 = ernie55_moe_route_from_logits(l_zero, l_zero, edge_w, cfg);
        MoeRouteOutput s1 = ernie55_moe_route_from_logits_stock(l_zero, l_zero, edge_w, cfg);
        check(bits_equal(f1.expert_ids, s1.expert_ids) && bits_equal(f1.weights, s1.weights),
              "router NaN vs -INF 0-ULP");

        std::vector<float> sz_bias(64, -0.0f);
        sz_bias[3] = 0.0f;
        sz_bias[9] = 0.0f;
        edge_w.e_score_correction_bias = Array(sz_bias.data(), {64}, mx::float32);
        Array l_neg = mx::full({1, 64}, -1000.0f, mx::float32);
        MoeRouteOutput f2 = ernie55_moe_route_from_logits(l_neg, l_neg, edge_w, cfg);
        MoeRouteOutput s2 = ernie55_moe_route_from_logits_stock(l_neg, l_neg, edge_w, cfg);
        check(bits_equal(f2.expert_ids, s2.expert_ids) && bits_equal(f2.weights, s2.weights),
              "router -0.0f vs +0.0f 0-ULP");

        std::vector<float> l_nan_vec(64, std::numeric_limits<float>::quiet_NaN());
        for (int i = 1; i < cfg.num_experts_per_tok; ++i) l_nan_vec[static_cast<size_t>(i)] = 0.0f;
        Array l_nan(l_nan_vec.data(), {1, 64}, mx::float32);
        edge_w.e_score_correction_bias = mx::zeros({64}, mx::float32);
        MoeRouteOutput f3 = ernie55_moe_route_from_logits(l_nan, l_zero, edge_w, cfg);
        MoeRouteOutput s3 = ernie55_moe_route_from_logits_stock(l_nan, l_zero, edge_w, cfg);
        check(bits_equal(f3.expert_ids, s3.expert_ids) && bits_equal(f3.weights, s3.weights),
              "router NaN norm_topk_prob propagation 0-ULP");
        check(std::isnan(f3.weights.data<float>()[0]), "router NaN norm_topk_prob propagates NaN");
    }
    std::cout << "PASS fused spine and MoE 0-ULP parity\n";
}

Array latent_weighted_sum_reference(Array experts, const Array& weights, const mx::Shape& shape,
                                    const std::optional<Array>& order) {
    if (order) experts = mx::take(experts, mx::argsort(*order), 0);
    return mx::sum(mx::multiply(mx::astype(mx::reshape(experts, shape), mx::float32),
                                mx::expand_dims(weights, -1)), 1);
}

void test_latent_moe_weighted_sum_bits() {
    check(mx::is_available(mx::Device::gpu) && mx::default_device() == mx::Device::gpu,
          "latent weighted sum parity requires Metal");

    for (int rows : {1, 4, 17, 64, 512, 1024}) {
        constexpr int width = 2048;
        const mx::Shape shape{rows, 10, width};
        const auto experts = make_bf16({rows * 10, width}, 200u + rows, 8.0f);
        const auto weights = make_f32({rows, 10}, 300u + rows, 1.0f);
        std::optional<Array> order;
        if (rows > 1) {
            std::vector<uint32_t> indices(static_cast<size_t>(rows) * 10);
            std::iota(indices.begin(), indices.end(), 0u);
            std::mt19937 rng(400u + rows);
            std::shuffle(indices.begin(), indices.end(), rng);
            order = Array(indices.data(), {rows * 10}, mx::uint32);
        }
        const auto before = latent_moe_weighted_sum_dispatches;
        auto result = latent_moe_weighted_sum(experts, weights, shape, order);
        check(bits_equal(result, latent_weighted_sum_reference(experts, weights, shape, order)),
              "latent weighted sum FP32 bits match stock");
        check(latent_moe_weighted_sum_dispatches == before + 1,
              "latent weighted sum dispatches once");
    }

    // Offset both rows and columns. Include the smallest eligible width, a
    // partial quad, and a full quad followed by a partial quad.
    for (int width : {2, 3, 7}) {
        constexpr int rows = 4, stride = 12;
        std::vector<float> values((rows * 10 + 2) * stride, 0.25f);
        const float nan = std::numeric_limits<float>::quiet_NaN();
        for (int r = 0; r < rows * 10; ++r) values[(r + 1) * stride + 1] = -0.0f;
        values[stride + 2] = nan;
        if (width == 7) {
            // Sequential summation would lose the 1 in the middle of this lane.
            for (int k = 0; k < 10; ++k) values[(k + 1) * stride + 3] = 0.0f;
            values[stride + 3] = 1.0e20f;
            values[2 * stride + 3] = 1.0f;
            values[9 * stride + 3] = -1.0e20f;
        }
        const auto padded = mx::astype(Array(values.data(), {rows * 10 + 2, stride}), mx::bfloat16);
        const auto experts = mx::slice(padded, {1, 1}, {rows * 10 + 1, width + 1});
        const auto weights = mx::slice(mx::ones({rows + 2, 12}), {1, 1}, {rows + 1, 11});
        const mx::Shape shape{rows, 10, width};
        const auto before = latent_moe_weighted_sum_dispatches;
        auto result = latent_moe_weighted_sum(experts, weights, shape, std::nullopt);
        check(bits_equal(result, latent_weighted_sum_reference(experts, weights, shape, std::nullopt)),
              "latent weighted sum offset view, signed zero, qNaN and tail match stock");
        check(std::isnan(result.data<float>()[1]), "latent weighted sum propagates qNaN");
        if (width == 7) check(result.data<float>()[2] == 1.0f, "latent weighted sum preserves eight partials");
        check(latent_moe_weighted_sum_dispatches == before + 1, "offset view dispatches fused kernel");
    }

    const auto before = latent_moe_weighted_sum_dispatches;
    auto one = latent_moe_weighted_sum(mx::astype(Array({-0.0f, 1.0f}, {1, 2}), mx::bfloat16),
                                       mx::ones({1, 1}), {1, 1, 2}, std::nullopt);
    mx::eval(one);
    check(std::bit_cast<uint32_t>(one.data<float>()[0]) == 0x80000000u,
          "K=1 stock path preserves negative zero");
    for (const auto& [rows, k, width, dtype] : {std::tuple{3, 10, 1, mx::bfloat16},
                                               {3, 8, 4, mx::bfloat16},
                                               {3, 10, 4, mx::float32}}) {
        const auto x = make_bf16({rows * k, width}, 881u, 0.7f);
        const auto experts = mx::astype(x, dtype);
        const auto weights = mx::ones({rows, k});
        const mx::Shape shape{rows, k, width};
        check(bits_equal(latent_moe_weighted_sum(experts, weights, shape, std::nullopt),
                         latent_weighted_sum_reference(experts, weights, shape, std::nullopt)),
              "latent weighted sum fallback retains stock bits");
    }
    auto empty = latent_moe_weighted_sum(mx::zeros({0, 8}, mx::bfloat16), mx::zeros({0, 10}),
                                         {0, 10, 8}, std::nullopt);
    mx::eval(empty);
    check(empty.shape() == mx::Shape{0, 8}, "empty weighted sum retains stock shape");
    check(latent_moe_weighted_sum_dispatches == before, "ineligible shapes and dtypes never dispatch");
    std::cout << "PASS latent weighted sum FP32 bit parity and dispatch guards\n";
}

void test_latent_moe_weighted_sum_poison_and_peak() {
    constexpr int rows = 128, width = 2048;
    const mx::Shape shape{rows, 10, width};
    const Array experts = make_bf16({rows * 10, width}, 921u);
    const Array weights = make_f32({rows, 10}, 922u);
    const Array order = mx::argsort(make_f32({rows * 10}, 923u));
    mx::eval(experts, weights, order);
    mx::synchronize();

    {
        auto reference = latent_weighted_sum_reference(experts, weights, shape, std::nullopt);
        mx::eval(reference);
        mx::synchronize();
        mx::clear_cache();
        uintptr_t poisoned;
        {
            std::vector<float> nan(static_cast<size_t>(rows) * width,
                                   std::numeric_limits<float>::quiet_NaN());
            const Array buffer(nan.data(), {rows, width}, mx::float32);
            poisoned = reinterpret_cast<uintptr_t>(buffer.data<float>());
        }
        const auto result = latent_moe_weighted_sum(experts, weights, shape, std::nullopt);
        mx::eval(result);
        mx::synchronize();
        check(reinterpret_cast<uintptr_t>(result.data<float>()) == poisoned,
              "latent weighted sum reuses the qNaN poisoned output allocation");
        check(bits_equal(result, reference), "latent weighted sum overwrites the entire poisoned output");
    }

    // Evaluated inputs and a small graph keep each arm within a single Metal command buffer.
    const auto net_peak = [&](bool fused) {
        mx::synchronize();
        mx::clear_cache();
        const auto active = mx::get_active_memory();
        mx::reset_peak_memory();
        const auto result = fused ? latent_moe_weighted_sum(experts, weights, shape, order)
                                  : latent_weighted_sum_reference(experts, weights, shape, order);
        mx::eval(result);
        mx::synchronize();
        return mx::get_peak_memory() - active;
    };
    check(bits_equal(latent_moe_weighted_sum(experts, weights, shape, order),
                     latent_weighted_sum_reference(experts, weights, shape, order)),
          "latent weighted sum sorted peak fixture also matches stock bits");
    const auto reference = net_peak(false);
    const auto fused = net_peak(true);
    std::cout << "latent weighted sum net MLX peak: " << reference << " -> " << fused << " bytes\n";
    check(reference >= fused + 10 * 1024 * 1024, "fused weighted sum removes the expert FP32 intermediate");
}

Array mhc_bf16_rinv_reference(const Array& v, float eps) {
    Array vf = v.dtype() == mx::float32 ? v : mx::astype(v, mx::float32);
    Array mean_sq = mx::mean(mx::square(vf), -1, true);
    Array denom = mx::add(mx::sqrt(mean_sq), Array(eps, mx::float32));
    return mx::reshape(mx::divide(Array(1.0f, mx::float32), denom), {v.shape(0)});
}

void test_mhc_bf16_rinv_bits_and_guards() {
    check(mx::default_device() == mx::Device::gpu, "mHC r_inv test requires Metal GPU");
    constexpr float eps = 1e-6f;

    // One-time launch probe must succeed on Metal GPU without polluting the dispatch counter.
    {
        const uint64_t before = mhc_bf16_rinv_dispatches;
        check(mhc_bf16_rinv_launches(), "mHC r_inv 1024-thread launch probe must pass on GPU");
        check(mhc_bf16_rinv_dispatches == before, "launch probe must not increment dispatch counter");
    }

    for (int rows : {1, 4, 17, 64, 512, 1024}) {
        const Array v = mx::astype(
            mx::random::normal({rows, 16384}, mx::float32, 0.f, 2.f,
                               mx::random::key(0x87020000u + static_cast<uint32_t>(rows))),
            mx::bfloat16);
        mx::eval(v);
        const uint64_t before = mhc_bf16_rinv_dispatches;
        const Array got = mhc_bf16_rinv(v, eps);
        const Array ref = mhc_bf16_rinv_reference(v, eps);
        check(mhc_bf16_rinv_dispatches == before + 1,
              "mHC r_inv dispatches fused kernel");
        check(bits_equal(got, ref),
              "mHC r_inv matches stock FP32 graph bitwise");
    }

    // Offset view, finite values, signed zero and qNaN propagation.
    {
        constexpr int stride = 16388;
        std::vector<float> buf(5u * stride, 0.5f);
        for (size_t i = 0; i < buf.size(); ++i) {
            buf[i] = std::cos(static_cast<float>(i) * 0.07f) * 2.5f;
        }
        // Sliced row 0: all -0.0f.
        for (int c = 0; c < 16384; ++c) buf[1u * stride + 2u + c] = -0.0f;
        // Sliced row 1: qNaN in element 7.
        buf[2u * stride + 9u] = std::numeric_limits<float>::quiet_NaN();
        const Array padded = mx::astype(Array(buf.data(), {5, stride}, mx::float32), mx::bfloat16);
        const Array sliced = mx::slice(padded, {1, 2}, {4, 16386});
        mx::eval(padded, sliced);
        const uint64_t before = mhc_bf16_rinv_dispatches;
        const Array got = mhc_bf16_rinv(sliced, eps);
        const Array ref = mhc_bf16_rinv_reference(sliced, eps);
        mx::eval(got, ref);
        mx::synchronize();
        check(mhc_bf16_rinv_dispatches == before + 1, "offset view dispatches fused mHC r_inv");
        check(bits_equal(got, ref), "mHC r_inv offset view, -0.0f and qNaN match stock bitwise");
        check(std::isnan(got.data<float>()[1]), "mHC r_inv propagates qNaN");
    }

    // Ineligible shapes, dtypes and empty inputs must not dispatch.
    {
        const uint64_t before = mhc_bf16_rinv_dispatches;
        const Array v256 = make_bf16({4, 256}, 8721u);
        const Array vf32 = make_f32({4, 16384}, 8722u);
        const Array empty = mx::zeros({0, 16384}, mx::bfloat16);
        mx::eval(v256, vf32, empty);
        check(bits_equal(mhc_bf16_rinv(v256, eps), mhc_bf16_rinv_reference(v256, eps)),
              "width=256 mHC r_inv retains stock bits");
        check(bits_equal(mhc_bf16_rinv(vf32, eps), mhc_bf16_rinv_reference(vf32, eps)),
              "FP32 mHC r_inv retains stock bits");
        const Array empty_out = mhc_bf16_rinv(empty, eps);
        mx::eval(empty_out);
        check(empty_out.shape() == mx::Shape{0}, "empty mHC r_inv retains stock shape");
        check(mhc_bf16_rinv_dispatches == before,
              "ineligible shapes, dtypes and empty inputs never dispatch mHC r_inv");
    }

    // Poisoned qNaN output buffer address reuse and single-CB deterministic peak reduction.
    {
        constexpr int rows = 256;
        const Array v = mx::astype(
            mx::random::normal({rows, 16384}, mx::float32, 0.f, 2.f, mx::random::key(0x87029999u)),
            mx::bfloat16);
        mx::eval(v);
        mx::synchronize();

        const Array ref = mhc_bf16_rinv_reference(v, eps);
        mx::eval(ref);
        mx::synchronize();
        mx::clear_cache();

        uintptr_t poisoned = 0;
        {
            const std::vector<float> qnan(rows, std::numeric_limits<float>::quiet_NaN());
            const Array buf(qnan.data(), {rows}, mx::float32);
            poisoned = reinterpret_cast<uintptr_t>(buf.data<float>());
        }
        const Array got = mhc_bf16_rinv(v, eps);
        mx::eval(got);
        mx::synchronize();
        check(reinterpret_cast<uintptr_t>(got.data<float>()) == poisoned,
              "mHC r_inv reuses the qNaN poisoned output allocation");
        check(bits_equal(got, ref), "mHC r_inv overwrites the entire poisoned output");

        const auto net_peak = [&](bool fused) {
            mx::synchronize();
            mx::clear_cache();
            const size_t active = mx::get_active_memory();
            mx::reset_peak_memory();
            const Array out = fused ? mhc_bf16_rinv(v, eps) : mhc_bf16_rinv_reference(v, eps);
            mx::eval(out);
            mx::synchronize();
            return mx::get_peak_memory() - active;
        };
        const size_t ref_peak = net_peak(false);
        const size_t fused_peak = net_peak(true);
        std::cout << "mHC r_inv net MLX peak: " << ref_peak << " -> " << fused_peak << " bytes\n";
        check(ref_peak >= fused_peak + 14u * 1024u * 1024u,
              "fused mHC r_inv removes FP32 square intermediate in single CB");
    }
    std::cout << "PASS mHC r_inv FP32 bit parity, dispatch guards, poison and peak\n";
}

struct ScopedEnv {
    const char* name;
    bool had_prev = false;
    std::string prev;

    ScopedEnv(const char* key, const char* value) : name(key) {
        if (const char* cur = std::getenv(key); cur != nullptr) {
            had_prev = true;
            prev = cur;
        }
        if (value != nullptr) {
            setenv(key, value, 1);
        } else {
            unsetenv(key);
        }
    }

    ~ScopedEnv() {
        if (had_prev) {
            setenv(name, prev.c_str(), 1);
        } else {
            unsetenv(name);
        }
    }
};

struct ScopedDevice {
    mx::Device prev;
    explicit ScopedDevice(mx::Device dev) : prev(mx::default_device()) {
        mx::set_default_device(dev);
    }
    ~ScopedDevice() { mx::set_default_device(prev); }
};

bool memcmp_equal(const Array& a, const Array& b) {
    Array ac = mx::contiguous(a);
    Array bc = mx::contiguous(b);
    mx::eval(ac, bc);
    mx::synchronize();
    if (ac.shape() != bc.shape() || ac.dtype() != bc.dtype() || ac.nbytes() != bc.nbytes()) {
        return false;
    }
    if (ac.nbytes() == 0) return true;
    return std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
}

void test_mhc_prefill_bm8_and_post_combine_add2() {
    check(mx::default_device() == mx::Device::gpu,
          "mHC BM=8 and post_combine_add2 tests require Metal GPU");

    // ------------------------------------------------------------------
    // mhc_bm8: mhc_compute_mixes_prefill_bm8
    // ------------------------------------------------------------------
    {
        Ernie55Config cfg;
        cfg.hidden_size = 64;
        cfg.hc_mult = 4;
        cfg.hc_sinkhorn_iters = 20;
        cfg.hc_eps = 1e-6f;

        const int k_dim = cfg.mhc_flat_dim();
        const int mix_hc = cfg.mhc_proj_dim();
        MhcWeights w;
        w.mapping_proj = make_f32({k_dim, mix_hc}, 9101u, 0.2f);
        w.mapping_proj_t = mx::contiguous(mx::transpose(w.mapping_proj));
        w.alpha_pre = Array(0.31f, mx::float32);
        w.alpha_post = Array(0.27f, mx::float32);
        w.alpha_res = Array(0.43f, mx::float32);
        w.bias = make_f32({mix_hc}, 9102u, 0.17f);
        mx::eval(w.mapping_proj, *w.mapping_proj_t, w.bias);

        // Env toggle off -> 0 dispatches.
        {
            ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
            const Array x16 = make_bf16({16, 4, 64}, 9103u, 1.3f);
            const uint64_t before = mhc_prefill_bm8_dispatches;
            MhcMixes off_out = mhc_compute_mixes(x16, w, cfg, false);
            mx::eval(off_out.pre, off_out.post, off_out.comb);
            check(mhc_prefill_bm8_dispatches == before,
                  "VESPERFORGE_ERNIE55_FUSED_OPS=0 must not dispatch mHC BM=8");
        }

        // CPU default device -> 0 dispatches.
        {
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            ScopedDevice cpu_dev(mx::Device::cpu);
            const Array x16 = make_bf16({16, 4, 64}, 9104u, 1.3f);
            const uint64_t before = mhc_prefill_bm8_dispatches;
            MhcMixes cpu_out = mhc_compute_mixes(x16, w, cfg, false);
            mx::eval(cpu_out.pre, cpu_out.post, cpu_out.comb);
            check(mhc_prefill_bm8_dispatches == before,
                  "CPU device must not dispatch mHC BM=8");
        }

        // Strict !exact_lanes && n >= 16 guard -> 0 dispatches when exact or n < 16.
        {
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            const uint64_t before = mhc_prefill_bm8_dispatches;
            for (int rows : {1, 2, 3, 7, 15}) {
                const Array xr = make_bf16({rows, 4, 64}, 9110u + static_cast<uint32_t>(rows), 1.3f);
                MhcMixes out = mhc_compute_mixes(xr, w, cfg, false);
                mx::eval(out.pre, out.post, out.comb);
            }
            const Array x16 = make_bf16({16, 4, 64}, 9129u, 1.3f);
            MhcMixes exact_out = mhc_compute_mixes(x16, w, cfg, true);
            mx::eval(exact_out.pre, exact_out.post, exact_out.comb);
            check(mhc_prefill_bm8_dispatches == before,
                  "mHC BM=8 must not dispatch for exact_lanes=true or n < 16");
        }

        // Enabled on GPU for n >= 16 (including non-multiple-of-8 tails): exact counter + 0-ULP.
        {
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            const uint64_t before = mhc_prefill_bm8_dispatches;
            for (int rows : {16, 17, 24, 33}) {
                const Array xr = make_bf16({rows, 4, 64}, 9130u + static_cast<uint32_t>(rows), 1.37f);
                mx::eval(xr);
                MhcMixes fused = mhc_compute_mixes(xr, w, cfg, false);
                MhcMixes ref = [&] {
                    ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
                    return mhc_compute_mixes(xr, w, cfg, false);
                }();
                check(memcmp_equal(fused.pre, ref.pre) &&
                      memcmp_equal(fused.post, ref.post) &&
                      memcmp_equal(fused.comb, ref.comb),
                      "mHC BM=8 0-ULP mismatch vs unfused prefill");
            }
            check(mhc_prefill_bm8_dispatches == before + 4u,
                  "mHC BM=8 dispatch counter must match explicit expected count 4");
        }

        // Extremes: non-pow2 mantissas, +-0.0, +-Inf, qNaN at rows=17.
        {
            std::vector<float> raw(17u * 4u * 64u, 0.37f);
            for (size_t i = 0; i < raw.size(); ++i) {
                raw[i] = std::sin(static_cast<float>(i) * 0.19f + 0.11f) * 2.73f;
            }
            for (size_t c = 0; c < 4u * 64u; ++c) raw[c] = (c & 1u) ? -0.0f : 0.0f;
            raw[1u * 256u + 3u] = std::numeric_limits<float>::infinity();
            raw[2u * 256u + 5u] = -std::numeric_limits<float>::infinity();
            raw[3u * 256u + 7u] = std::numeric_limits<float>::quiet_NaN();
            const Array x_ext = mx::astype(Array(raw.data(), {17, 4, 64}, mx::float32), mx::bfloat16);
            mx::eval(x_ext);

            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            const uint64_t before = mhc_prefill_bm8_dispatches;
            MhcMixes fused = mhc_compute_mixes(x_ext, w, cfg, false);
            check(mhc_prefill_bm8_dispatches == before + 1u, "mHC BM=8 dispatches on extremes");
            MhcMixes ref = [&] {
                ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
                return mhc_compute_mixes(x_ext, w, cfg, false);
            }();
            check(memcmp_equal(fused.pre, ref.pre) &&
                  memcmp_equal(fused.post, ref.post) &&
                  memcmp_equal(fused.comb, ref.comb),
                  "mHC BM=8 extremes (+-0.0, +-Inf, qNaN) must match unfused at 0 ULP");
        }

        // Different-address qNaN-poisoned pool reuse for comb output (unique size 17*16*4).
        {
            const Array x17 = make_bf16({17, 4, 64}, 9199u, 1.13f);
            mx::eval(x17);
            MhcMixes ref = [&] {
                ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
                return mhc_compute_mixes(x17, w, cfg, false);
            }();
            mx::eval(ref.pre, ref.post, ref.comb);
            mx::synchronize();
            mx::clear_cache();

            const void* poisoned_comb = nullptr;
            {
                const std::vector<float> qnan(17u * 4u * 4u, std::numeric_limits<float>::quiet_NaN());
                const Array buf(qnan.data(), {17, 4, 4}, mx::float32);
                mx::eval(buf);
                mx::synchronize();
                poisoned_comb = static_cast<const void*>(buf.data<float>());
            }
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            MhcMixes got = mhc_compute_mixes(x17, w, cfg, false);
            mx::eval(got.pre, got.post, got.comb);
            mx::synchronize();
            check(static_cast<const void*>(got.comb.data<float>()) == poisoned_comb,
                  "mHC BM=8 reuses qNaN-poisoned comb allocation");
            check(memcmp_equal(got.pre, ref.pre) &&
                  memcmp_equal(got.post, ref.post) &&
                  memcmp_equal(got.comb, ref.comb),
                  "mHC BM=8 overwrites poisoned output at 0 ULP");
        }
    }

    // ------------------------------------------------------------------
    // mhc_post_add2: mhc_post_combine_add2
    // ------------------------------------------------------------------
    {
        const auto run_ref = [](const Array& x, const Array& y0, const Array& y1,
                                const Array& post, const Array& comb) {
            ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
            return mhc_post_combine_add2(x, y0, y1, post, comb);
        };

        // Env toggle off -> 0 dispatches.
        {
            ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
            const Array x = make_bf16({4, 4, 64}, 9201u, 1.2f);
            const Array y0 = make_bf16({4, 64}, 9202u, 0.9f);
            const Array y1 = make_bf16({4, 64}, 9203u, 0.8f);
            const Array post = make_f32({4, 4}, 9204u, 0.5f);
            const Array comb = make_f32({4, 4, 4}, 9205u, 0.5f);
            const uint64_t before = mhc_post_combine_add2_dispatches;
            Array out = mhc_post_combine_add2(x, y0, y1, post, comb);
            mx::eval(out);
            check(mhc_post_combine_add2_dispatches == before,
                  "VESPERFORGE_ERNIE55_FUSED_OPS=0 must not dispatch mhc_post_combine_add2");
        }

        // CPU default device -> 0 dispatches.
        {
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            ScopedDevice cpu_dev(mx::Device::cpu);
            const Array x = make_bf16({4, 4, 64}, 9206u, 1.2f);
            const Array y0 = make_bf16({4, 64}, 9207u, 0.9f);
            const Array y1 = make_bf16({4, 64}, 9208u, 0.8f);
            const Array post = make_f32({4, 4}, 9209u, 0.5f);
            const Array comb = make_f32({4, 4, 4}, 9210u, 0.5f);
            const uint64_t before = mhc_post_combine_add2_dispatches;
            Array out = mhc_post_combine_add2(x, y0, y1, post, comb);
            mx::eval(out);
            check(mhc_post_combine_add2_dispatches == before,
                  "CPU device must not dispatch mhc_post_combine_add2");
        }

        // Ineligible shapes/dtypes fallback -> 0 dispatches.
        {
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            const uint64_t before = mhc_post_combine_add2_dispatches;
            // d=4 (< 8)
            {
                const Array x = make_bf16({2, 4, 4}, 9211u, 1.0f);
                const Array y0 = make_bf16({2, 4}, 9212u, 1.0f);
                const Array y1 = make_bf16({2, 4}, 9213u, 1.0f);
                const Array post = make_f32({2, 4}, 9214u, 0.5f);
                const Array comb = make_f32({2, 4, 4}, 9215u, 0.5f);
                check(memcmp_equal(mhc_post_combine_add2(x, y0, y1, post, comb),
                                   run_ref(x, y0, y1, post, comb)),
                      "mhc_post_combine_add2 d=4 fallback parity");
            }
            // d=10 (not multiple of 4)
            {
                const Array x = make_bf16({2, 4, 10}, 9216u, 1.0f);
                const Array y0 = make_bf16({2, 10}, 9217u, 1.0f);
                const Array y1 = make_bf16({2, 10}, 9218u, 1.0f);
                const Array post = make_f32({2, 4}, 9219u, 0.5f);
                const Array comb = make_f32({2, 4, 4}, 9220u, 0.5f);
                check(memcmp_equal(mhc_post_combine_add2(x, y0, y1, post, comb),
                                   run_ref(x, y0, y1, post, comb)),
                      "mhc_post_combine_add2 d=10 fallback parity");
            }
            // Broadcast y1 shape {1, 16} vs {3, 16}
            {
                const Array x = make_bf16({3, 4, 16}, 9221u, 1.0f);
                const Array y0 = make_bf16({3, 16}, 9222u, 1.0f);
                const Array y1 = make_bf16({1, 16}, 9223u, 1.0f);
                const Array post = make_f32({3, 4}, 9224u, 0.5f);
                const Array comb = make_f32({3, 4, 4}, 9225u, 0.5f);
                check(memcmp_equal(mhc_post_combine_add2(x, y0, y1, post, comb),
                                   run_ref(x, y0, y1, post, comb)),
                      "mhc_post_combine_add2 broadcast y1 fallback parity");
            }
            // FP32 y0
            {
                const Array x = make_bf16({2, 4, 16}, 9226u, 1.0f);
                const Array y0 = make_f32({2, 16}, 9227u, 1.0f);
                const Array y1 = make_bf16({2, 16}, 9228u, 1.0f);
                const Array post = make_f32({2, 4}, 9229u, 0.5f);
                const Array comb = make_f32({2, 4, 4}, 9230u, 0.5f);
                check(memcmp_equal(mhc_post_combine_add2(x, y0, y1, post, comb),
                                   run_ref(x, y0, y1, post, comb)),
                      "mhc_post_combine_add2 FP32 y0 fallback parity");
            }
            check(mhc_post_combine_add2_dispatches == before,
                  "ineligible mhc_post_combine_add2 shapes/dtypes must not dispatch");
        }

        // Enabled on GPU for rows in {1, 2, 3, 7, 16, 17}: explicit expected count + 0-ULP.
        {
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            const uint64_t before = mhc_post_combine_add2_dispatches;
            for (int rows : {1, 2, 3, 7, 16, 17}) {
                const uint32_t s = 9240u + static_cast<uint32_t>(rows) * 7u;
                const Array x = make_bf16({rows, 4, 128}, s, 1.37f);
                const Array y0 = make_bf16({rows, 128}, s + 1u, 1.13f);
                const Array y1 = make_bf16({rows, 128}, s + 2u, 0.91f);
                const Array post = make_f32({rows, 4}, s + 3u, 0.77f);
                const Array comb = make_f32({rows, 4, 4}, s + 4u, 0.53f);
                const Array got = mhc_post_combine_add2(x, y0, y1, post, comb);
                const Array ref = run_ref(x, y0, y1, post, comb);
                check(memcmp_equal(got, ref),
                      ("mhc_post_combine_add2 0-ULP mismatch at rows=" + std::to_string(rows)).c_str());
            }
            check(mhc_post_combine_add2_dispatches == before + 6u,
                  "mhc_post_combine_add2 dispatch counter must match explicit expected count 6");
        }

        // Extremes: non-pow2 mantissas, +-0.0, +-Inf, qNaN.
        {
            std::vector<float> y0v(7u * 64u, 0.37f), y1v(7u * 64u, -0.19f);
            y0v[0] = -0.0f; y1v[0] = -0.0f;
            y0v[1] = 0.0f; y1v[1] = -0.0f;
            y0v[2] = std::numeric_limits<float>::infinity(); y1v[2] = 1.3f;
            y0v[3] = -std::numeric_limits<float>::infinity(); y1v[3] = -2.7f;
            y0v[4] = std::numeric_limits<float>::quiet_NaN(); y1v[4] = 0.5f;
            const Array x = make_bf16({7, 4, 64}, 9280u, 1.7f);
            const Array y0 = mx::astype(Array(y0v.data(), {7, 64}, mx::float32), mx::bfloat16);
            const Array y1 = mx::astype(Array(y1v.data(), {7, 64}, mx::float32), mx::bfloat16);
            const Array post = make_f32({7, 4}, 9281u, 0.6f);
            const Array comb = make_f32({7, 4, 4}, 9282u, 0.4f);
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            check(memcmp_equal(mhc_post_combine_add2(x, y0, y1, post, comb),
                               run_ref(x, y0, y1, post, comb)),
                  "mhc_post_combine_add2 extremes must match unfused at 0 ULP");
        }

        // Actual different-address qNaN-poisoned pool reuse.
        {
            const Array x = make_bf16({17, 4, 256}, 9290u, 1.1f);
            const Array y0 = make_bf16({17, 256}, 9291u, 0.9f);
            const Array y1 = make_bf16({17, 256}, 9292u, 0.7f);
            const Array post = make_f32({17, 4}, 9293u, 0.5f);
            const Array comb = make_f32({17, 4, 4}, 9294u, 0.3f);
            mx::eval(x, y0, y1, post, comb);
            const Array ref = run_ref(x, y0, y1, post, comb);
            mx::eval(ref);
            mx::synchronize();
            mx::clear_cache();

            const void* poisoned = nullptr;
            {
                const std::vector<uint16_t> qnan(17u * 4u * 256u, 0x7fc1u);
                const Array buf = mx::view(Array(qnan.data(), {17, 4, 256}, mx::uint16), mx::bfloat16);
                mx::eval(buf);
                mx::synchronize();
                poisoned = static_cast<const void*>(buf.data<uint16_t>());
            }
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            const Array got = mhc_post_combine_add2(x, y0, y1, post, comb);
            mx::eval(got);
            mx::synchronize();
            check(static_cast<const void*>(got.data<uint16_t>()) == poisoned,
                  "mhc_post_combine_add2 reuses qNaN-poisoned allocation");
            check(memcmp_equal(got, ref),
                  "mhc_post_combine_add2 overwrites poisoned output at 0 ULP");
        }
    }

    std::cout << "PASS mHC BM=8 and post_combine_add2 0-ULP parity, guards, and poison\n";
}

void test_grouped_o_proj_3d_wide_16_isolation_and_poison() {
    // g_out = 1024 triggers SG = 8 (>= 8 * 128) across W_LANES = 4..16.
    constexpr int o_groups = 2;
    constexpr int g_out = 1024;
    constexpr int g_in = 256;
    const int total_out = o_groups * g_out;

    std::mt19937 rng(9301u);
    std::uniform_int_distribution<int> byte_dist(0, 253);
    std::vector<uint8_t> w_bytes(static_cast<size_t>(total_out) * g_in);
    for (auto& b : w_bytes) {
        const int code = byte_dist(rng);
        b = static_cast<uint8_t>(code >= 127 ? code + 1 : code);
    }
    const Array w_u8(w_bytes.data(), {total_out, g_in}, mx::uint8);
    const Array scales = mx::abs(make_f32({total_out / 128, g_in / 128}, 9302u, 0.02f)) + Array(0.002f);
    mx::eval(w_u8, scales);
    const LinearWeight stacked = LinearWeight::make_fp8_block(w_u8, scales);
    std::vector<LinearWeight> groups;
    groups.reserve(o_groups);
    for (int g = 0; g < o_groups; ++g) {
        groups.push_back(vf::bailing::fp8_part_view(stacked, g * g_out, (g + 1) * g_out));
    }

    const Array x_big = make_bf16({22, o_groups, g_in}, 9303u, 0.7f);
    mx::eval(x_big);

    const auto slice_rows = [](const Array& a, int begin, int end) {
        mx::Shape start(a.ndim(), 0);
        mx::Shape stop = a.shape();
        start[0] = begin;
        stop[0] = end;
        return mx::slice(a, start, stop);
    };

    // Exact 0-ULP parity across M = 1, 4, 8, 9, 12, 15, 16, 17 against M = 1 baseline.
    for (int m : {1, 4, 8, 9, 12, 15, 16, 17}) {
        const Array xm = slice_rows(x_big, 0, m);
        const Array got = detail::grouped_o_proj_3d(xm, stacked, groups, o_groups, g_out, g_in, true);
        mx::eval(got);
        for (int r = 0; r < m; ++r) {
            const Array xr = slice_rows(x_big, r, r + 1);
            const Array ref = detail::grouped_o_proj_3d(xr, stacked, groups, o_groups, g_out, g_in, true);
            check(memcmp_equal(slice_rows(got, r, r + 1), ref),
                  "grouped_o_proj_3d 16-row parity against single row");
        }
    }

    // Unevaluated lazy mx::slice input parity at M = 12 and M = 17.
    for (int m : {12, 17}) {
        const Array lazy_x = mx::slice(x_big, {3, 0, 0}, {3 + m, o_groups, g_in});
        check(!lazy_x.is_available(), "grouped_o_proj_3d lazy slice must remain unevaluated before call");
        const Array got = detail::grouped_o_proj_3d(lazy_x, stacked, groups, o_groups, g_out, g_in, true);
        mx::eval(got);
        for (int r = 0; r < m; ++r) {
            const Array xr = slice_rows(x_big, 3 + r, 4 + r);
            const Array ref = detail::grouped_o_proj_3d(xr, stacked, groups, o_groups, g_out, g_in, true);
            check(memcmp_equal(slice_rows(got, r, r + 1), ref),
                  "grouped_o_proj_3d lazy slice parity");
        }
    }

    // IEEE extreme values and qNaN single-row isolation at M = 12, 15, and 18.
    const float qnan = std::bit_cast<float>(0x7fc01234u);
    const float pos_inf = std::bit_cast<float>(0x7f800000u);
    const float neg_inf = std::bit_cast<float>(0xff800000u);
    const float bf16_max = std::bit_cast<float>(0x7f7f0000u);
    const float subnorm = std::bit_cast<float>(0x00010000u);
    const std::array<float, 7> extremes{0.0f, -0.0f, pos_inf, neg_inf, qnan, subnorm, bf16_max};
    const int row_elems = o_groups * g_in;
    for (int m : {12, 15, 18}) {
        std::vector<uint16_t> ext_u16(static_cast<size_t>(m) * row_elems);
        for (int r = 0; r < m; ++r) {
            for (int k = 0; k < row_elems; ++k) {
                const float v = (r < static_cast<int>(extremes.size()) && k < 8)
                    ? extremes[static_cast<size_t>(r)]
                    : 0.125f * static_cast<float>((r + k) % 7 - 3);
                ext_u16[static_cast<size_t>(r) * row_elems + k] =
                    static_cast<uint16_t>(std::bit_cast<uint32_t>(v) >> 16);
            }
        }
        const Array x_ext = mx::view(Array(ext_u16.data(), {m, o_groups, g_in}, mx::uint16), mx::bfloat16);
        mx::eval(x_ext);
        check(x_ext.data<uint16_t>()[static_cast<size_t>(5) * row_elems] == 0x0001u,
              "grouped_o_proj_3d BF16 subnormal input must remain non-zero");
        const Array got_ext = detail::grouped_o_proj_3d(x_ext, stacked, groups, o_groups, g_out, g_in, true);
        mx::eval(got_ext);
        for (int r = 0; r < m; ++r) {
            const Array xr = slice_rows(x_ext, r, r + 1);
            const Array ref = detail::grouped_o_proj_3d(xr, stacked, groups, o_groups, g_out, g_in, true);
            check(memcmp_equal(slice_rows(got_ext, r, r + 1), ref),
                  "grouped_o_proj_3d extreme row parity");
        }

        for (int poison_row : {5, m - 1}) {
            std::vector<float> clean_v(static_cast<size_t>(m) * row_elems, 0.25f);
            for (size_t i = 0; i < clean_v.size(); ++i) {
                clean_v[i] = 0.0625f * static_cast<float>(static_cast<int>(i % 11) - 5);
            }
            std::vector<float> poison_v = clean_v;
            for (int k = 0; k < row_elems; ++k) {
                poison_v[static_cast<size_t>(poison_row) * row_elems + k] = qnan;
            }
            const Array xc = mx::astype(Array(clean_v.data(), {m, o_groups, g_in}, mx::float32), mx::bfloat16);
            const Array xp = mx::astype(Array(poison_v.data(), {m, o_groups, g_in}, mx::float32), mx::bfloat16);
            const Array yc = detail::grouped_o_proj_3d(xc, stacked, groups, o_groups, g_out, g_in, true);
            const Array yp = detail::grouped_o_proj_3d(xp, stacked, groups, o_groups, g_out, g_in, true);
            const Array yp_poison = mx::astype(slice_rows(yp, poison_row, poison_row + 1), mx::float32);
            mx::eval(yc, yp, yp_poison);
            for (int c = 0; c < total_out; ++c) {
                check(std::isnan(yp_poison.data<float>()[c]),
                      "grouped_o_proj_3d poison row must produce NaN");
            }
            for (int r = 0; r < m; ++r) {
                if (r == poison_row) continue;
                check(memcmp_equal(slice_rows(yc, r, r + 1), slice_rows(yp, r, r + 1)),
                      "grouped_o_proj_3d qNaN injection must not contaminate other rows");
            }
        }
    }

    // Real qNaN buffer pool poisoning reuse for M = 15 and M = 17.
    for (int m : {15, 17}) {
        const Array xm = mx::contiguous(slice_rows(x_big, 0, m));
        mx::eval(xm);
        std::vector<Array> ref_rows;
        for (int r = 0; r < m; ++r) {
            ref_rows.push_back(detail::grouped_o_proj_3d(
                slice_rows(xm, r, r + 1), stacked, groups, o_groups, g_out, g_in, true));
        }
        const Array ref = mx::concatenate(ref_rows, 0);
        mx::eval(ref);
        mx::synchronize();
        mx::clear_cache();

        const void* poisoned = nullptr;
        {
            const std::vector<uint16_t> qnan_u16(static_cast<size_t>(m) * total_out, 0x7fc1u);
            const Array buf = mx::view(Array(qnan_u16.data(), {m, total_out}, mx::uint16), mx::bfloat16);
            mx::eval(buf);
            mx::synchronize();
            poisoned = static_cast<const void*>(buf.data<uint16_t>());
        }
        const Array got = detail::grouped_o_proj_3d(xm, stacked, groups, o_groups, g_out, g_in, true);
        mx::eval(got);
        mx::synchronize();
        check(static_cast<const void*>(got.data<uint16_t>()) == poisoned,
              "grouped_o_proj_3d reuses qNaN-poisoned output buffer");
        check(memcmp_equal(got, ref),
              "grouped_o_proj_3d overwrites poisoned output at 0 ULP");
    }

    std::cout << "PASS grouped_o_proj_3d 16-row parity, isolation, lazy slice, and qNaN pool poison\n";
}

void test_latent_moe_wsum_fused_bf16_and_rms_norm() {
    if (mx::default_device() != mx::Device::gpu) {
        return;
    }
    auto make_unaligned = [](const Array& src, const mx::Shape& shape) {
        Array flat = mx::reshape(mx::contiguous(src), {static_cast<int>(src.size())});
        Array cat = mx::concatenate({mx::zeros({1}, src.dtype()), flat}, 0);
        mx::eval(cat);
        return mx::reshape(mx::slice(cat, {1}, {1 + static_cast<int>(src.size())}), shape);
    };

    // 1. Standard sorted and unsorted shapes across widths with per-kernel dispatch assertions.
    for (int width : {4, 12, 13, 14, 15, 96, 1536, 2048, 3072, 4096}) {
        const bool expect_bf16 = (width >= 8);
        for (bool sorted : {false, true}) {
            const bool launch_1024_ok = (width <= 2048) ||
                (sorted ? latent_moe_wsum_rms_norm_1024_launches<true>()
                        : latent_moe_wsum_rms_norm_1024_launches<false>());
            const bool expect_rms = (width >= 8 && width <= 4096 && (width % 4) == 0) && launch_1024_ok;
            const int rows = (width >= 2048) ? 4 : 3;
            const int n_routes = rows * 10;
            Array eo = mx::astype(
                mx::random::normal({n_routes, width}, mx::float32, 0.0f, 1.5f, mx::random::key(4100 + width + rows)),
                mx::bfloat16);
            Array w = mx::random::normal({rows, 10}, mx::float32, 0.0f, 0.25f, mx::random::key(4200 + width + rows));
            Array nw = mx::astype(
                mx::random::normal({width}, mx::float32, 1.0f, 0.2f, mx::random::key(4300 + width)),
                mx::bfloat16);
            std::optional<Array> order;
            if (sorted) {
                order = mx::argsort(mx::random::uniform(0.0f, 1.0f, {n_routes}, mx::float32, mx::random::key(4400 + width)));
            }
            mx::eval(eo, w, nw);
            if (order) mx::eval(*order);

            Array ref_f32 = latent_weighted_sum_reference(eo, w, {rows, 10, width}, order);
            Array ref_bf16 = mx::astype(ref_f32, mx::bfloat16);
            Array ref_norm = mx::fast::rms_norm(ref_bf16, nw, 1e-6f);

            {
                ScopedEnv env_on("VESPERFORGE_ERNIE55_LATENT_MOE_FUSED", "1");
                const uint64_t bf16_before = latent_moe_wsum_bf16_dispatches;
                const uint64_t rms_before = latent_moe_wsum_rms_norm_dispatches;
                Array got_bf16 = latent_moe_weighted_sum_bf16(eo, w, {rows, 10, width}, order);
                check(latent_moe_wsum_bf16_dispatches == bf16_before + (expect_bf16 ? 1u : 0u) &&
                      latent_moe_wsum_rms_norm_dispatches == rms_before,
                      "latent_moe_weighted_sum_bf16 dispatch count mismatch");
                check(memcmp_equal(got_bf16, ref_bf16),
                      "latent_moe_weighted_sum_bf16 must match reference at 0 ULP");

                const uint64_t bf16_b2 = latent_moe_wsum_bf16_dispatches;
                const uint64_t rms_b2 = latent_moe_wsum_rms_norm_dispatches;
                Array got_norm = latent_moe_weighted_sum_rms_norm(eo, w, {rows, 10, width}, order, nw, 1e-6f);
                check(latent_moe_wsum_rms_norm_dispatches == rms_b2 + (expect_rms ? 1u : 0u) &&
                      latent_moe_wsum_bf16_dispatches == bf16_b2 + ((!expect_rms && expect_bf16) ? 1u : 0u),
                      "latent_moe_weighted_sum_rms_norm dispatch count mismatch");
                check(memcmp_equal(got_norm, ref_norm),
                      "latent_moe_weighted_sum_rms_norm must match reference at 0 ULP");
            }
            if (width == 2048) {
                ScopedEnv env_off("VESPERFORGE_ERNIE55_LATENT_MOE_FUSED", "0");
                const uint64_t bf16_off = latent_moe_wsum_bf16_dispatches;
                const uint64_t rms_off = latent_moe_wsum_rms_norm_dispatches;
                Array fb_bf16 = latent_moe_weighted_sum_bf16(eo, w, {rows, 10, width}, order);
                Array fb_norm = latent_moe_weighted_sum_rms_norm(eo, w, {rows, 10, width}, order, nw, 1e-6f);
                check(latent_moe_wsum_bf16_dispatches == bf16_off &&
                      latent_moe_wsum_rms_norm_dispatches == rms_off,
                      "VESPERFORGE_ERNIE55_LATENT_MOE_FUSED=0 must bypass fused kernels");
                check(memcmp_equal(fb_bf16, ref_bf16) && memcmp_equal(fb_norm, ref_norm),
                      "fallback path must match reference at 0 ULP");
            }
        }
    }

    // 2. Edge cases: extremes, qNaN, positive weights with all -0.0 input, and unaligned slices.
    {
        ScopedEnv env_on("VESPERFORGE_ERNIE55_LATENT_MOE_FUSED", "1");
        for (int width : {4, 14, 2048}) {
            const int rows = 4, n_routes = rows * 10;
            Array order = mx::argsort(mx::random::uniform(0.0f, 1.0f, {n_routes}, mx::float32, mx::random::key(4500 + width)));
            Array nw = mx::astype(mx::random::normal({width}, mx::float32, 1.0f, 0.2f, mx::random::key(4700 + width)), mx::bfloat16);
            mx::eval(order, nw);

            for (int mode = 0; mode < 4; ++mode) {
                Array w = mx::random::normal({rows, 10}, mx::float32, 0.0f, 0.25f, mx::random::key(4600 + width + mode));
                Array eo = mx::astype(
                    mx::random::normal({n_routes, width}, mx::float32, 0.0f, 1.5f, mx::random::key(4800 + width + mode)),
                    mx::bfloat16);
                mx::eval(eo, w);
                if (mode == 0 || mode == 1) {
                    std::vector<uint16_t> u16(eo.size());
                    std::memcpy(u16.data(), eo.data<void>(), eo.nbytes());
                    u16[0] = 0x7f7fu;
                    u16[1] = 0xff7fu;
                    u16[2] = 0x0001u;
                    u16[3] = 0x8000u;
                    if (mode == 1 && u16.size() > 5) {
                        u16[5] = 0x7fc0u;
                        u16.back() = 0x7fc0u;
                    }
                    eo = mx::view(Array(u16.data(), {n_routes, width}, mx::uint16), mx::bfloat16);
                    mx::eval(eo);
                } else if (mode == 2) {
                    std::vector<uint16_t> nz(eo.size(), 0x8000u);
                    eo = mx::view(Array(nz.data(), {n_routes, width}, mx::uint16), mx::bfloat16);
                    std::vector<float> wp(w.size(), 0.25f);
                    w = Array(wp.data(), {rows, 10}, mx::float32);
                    std::vector<uint16_t> nw_pos(static_cast<size_t>(width), 0x3f80u);
                    nw = mx::view(Array(nw_pos.data(), {width}, mx::uint16), mx::bfloat16);
                    mx::eval(eo, w, nw);
                } else if (mode == 3) {
                    eo = make_unaligned(eo, {n_routes, width});
                }
                Array ref_bf16 = mx::astype(latent_weighted_sum_reference(eo, w, {rows, 10, width}, order), mx::bfloat16);
                Array ref_norm = mx::fast::rms_norm(ref_bf16, nw, 1e-6f);
                Array got_bf16 = latent_moe_weighted_sum_bf16(eo, w, {rows, 10, width}, order);
                Array got_norm = latent_moe_weighted_sum_rms_norm(eo, w, {rows, 10, width}, order, nw, 1e-6f);
                check(memcmp_equal(got_bf16, ref_bf16),
                      "latent_moe_weighted_sum_bf16 edge-case parity");
                check(memcmp_equal(got_norm, ref_norm),
                      "latent_moe_weighted_sum_rms_norm edge-case parity");
                if (mode == 2) {
                    Array gb = mx::contiguous(got_bf16);
                    Array gn = mx::contiguous(got_norm);
                    mx::eval(gb, gn);
                    for (size_t i = 0; i < gb.size(); ++i) {
                        check(gb.data<uint16_t>()[i] == 0x0000u && gn.data<uint16_t>()[i] == 0x0000u,
                              "positive weights with all -0.0 inputs must yield +0.0");
                    }
                }
            }
        }
    }

    // 3. C=12 BF16 rounding boundary and dual-qNaN payload precedence (weight on left).
    {
        ScopedEnv env_on("VESPERFORGE_ERNIE55_LATENT_MOE_FUSED", "1");
        constexpr int width = 12;
        constexpr int rows = 2;
        std::vector<uint16_t> eo_u16(static_cast<size_t>(rows * 10 * width), 0x3f80u);
        // Row 0: dual qNaN with input payload 0x7fc0u vs weight payload 0x7fc5u.
        for (int c = 0; c < width; ++c) eo_u16[static_cast<size_t>(c)] = 0x7fc0u;
        // Row 1: alternating near-unity values across routes and columns.
        for (int k = 0; k < 10; ++k) {
            for (int c = 0; c < width; ++c) {
                eo_u16[static_cast<size_t>((10 + k) * width + c)] =
                    static_cast<uint16_t>(0x3f80u + ((k + c) % 5));
            }
        }
        Array eo = mx::view(Array(eo_u16.data(), {rows * 10, width}, mx::uint16), mx::bfloat16);
        std::vector<float> wv(static_cast<size_t>(rows * 10), 0.125f);
        wv[10] = 0.00390625f;
        Array w = Array(wv.data(), {rows, 10}, mx::float32);
        std::vector<uint16_t> nw_u16(width, 0x3f80u);
        nw_u16[0] = 0x7fc5u;
        nw_u16[1] = 0x7fc5u;
        nw_u16[2] = 0x7fc5u;
        nw_u16[3] = 0x7fc5u;
        Array nw = mx::view(Array(nw_u16.data(), {width}, mx::uint16), mx::bfloat16);
        mx::eval(eo, w, nw);

        Array ref_bf16 = mx::astype(latent_weighted_sum_reference(eo, w, {rows, 10, width}, std::nullopt), mx::bfloat16);
        Array ref_norm = mx::fast::rms_norm(ref_bf16, nw, 1e-6f);
        const uint64_t rms_before = latent_moe_wsum_rms_norm_dispatches;
        Array got_norm = latent_moe_weighted_sum_rms_norm(eo, w, {rows, 10, width}, std::nullopt, nw, 1e-6f);
        check(latent_moe_wsum_rms_norm_dispatches == rms_before + 1,
              "C=12 dual-qNaN test must hit fused RMSNorm kernel");
        check(memcmp_equal(got_norm, ref_norm),
              "C=12 dual-qNaN payload and rounding boundary must match MLX rms_norm at 0 ULP");
        Array gn = mx::contiguous(got_norm);
        Array rn = mx::contiguous(ref_norm);
        mx::eval(gn, rn);
        check(gn.data<uint16_t>()[0] == rn.data<uint16_t>()[0] &&
              (gn.data<uint16_t>()[0] & 0x7f80u) == 0x7f80u &&
              (gn.data<uint16_t>()[0] & 0x007fu) != 0u,
              "dual-qNaN BF16 output must be qNaN and match MLX rms_norm bits");

        // Boundary row where sum / 12.0f and sum * round32(1.0f / 12.0f) diverge in final BF16 bits.
        const float boundary_eps = std::bit_cast<float>(0x3e2eadadu);
        const float sum_ten = 10.0f;
        const float inv12 = 1.0f / 12.0f;
        Array bf_div = mx::astype(mx::rsqrt(Array({sum_ten / 12.0f + boundary_eps}, {1}, mx::float32)), mx::bfloat16);
        Array bf_mul = mx::astype(mx::rsqrt(Array({sum_ten * inv12 + boundary_eps}, {1}, mx::float32)), mx::bfloat16);
        mx::eval(bf_div, bf_mul);
        check(bf_div.data<uint16_t>()[0] != bf_mul.data<uint16_t>()[0],
              "C=12 boundary row must separate sum / 12.0f from sum * round32(1.0f / 12.0f) in BF16");

        std::vector<uint16_t> b_eo_u16(10 * width, 0x0000u);
        for (int c = 0; c < 10; ++c) b_eo_u16[static_cast<size_t>(c)] = 0x3f80u;
        Array b_eo = mx::view(Array(b_eo_u16.data(), {10, width}, mx::uint16), mx::bfloat16);
        std::vector<float> b_wv(10, 0.0f);
        b_wv[0] = 1.0f;
        Array b_w = Array(b_wv.data(), {1, 10}, mx::float32);
        Array b_nw = mx::ones({width}, mx::bfloat16);
        mx::eval(b_eo, b_w, b_nw);

        Array b_ref_bf16 = mx::astype(latent_weighted_sum_reference(b_eo, b_w, {1, 10, width}, std::nullopt), mx::bfloat16);
        Array b_ref_norm = mx::fast::rms_norm(b_ref_bf16, b_nw, boundary_eps);
        const uint64_t b_rms_before = latent_moe_wsum_rms_norm_dispatches;
        Array b_got_norm = latent_moe_weighted_sum_rms_norm(b_eo, b_w, {1, 10, width}, std::nullopt, b_nw, boundary_eps);
        check(latent_moe_wsum_rms_norm_dispatches == b_rms_before + 1,
              "C=12 division boundary row must hit fused RMSNorm kernel");
        check(memcmp_equal(b_got_norm, b_ref_norm),
              "C=12 division boundary row must match MLX rms_norm at 0 ULP");
    }

    // 4. Unevaluated lazy stride-2 slices and 1D broadcast_to norm weight under env=1.
    {
        ScopedEnv env_on("VESPERFORGE_ERNIE55_LATENT_MOE_FUSED", "1");
        constexpr int rows = 4, width = 96;
        Array eo_big = mx::astype(
            mx::random::normal({rows * 20, width * 2}, mx::float32, 0.0f, 1.0f, mx::random::key(4901)),
            mx::bfloat16);
        Array w_big = mx::random::normal({rows * 2, 20}, mx::float32, 0.0f, 0.25f, mx::random::key(4902));
        Array nw_big = mx::astype(
            mx::random::normal({width * 2}, mx::float32, 1.0f, 0.2f, mx::random::key(4903)),
            mx::bfloat16);
        mx::eval(eo_big, w_big, nw_big);

        Array eo_lazy = mx::slice(eo_big, {0, 0}, {rows * 20, width * 2}, {2, 2});
        Array w_lazy = mx::slice(w_big, {0, 0}, {rows * 2, 20}, {2, 2});
        Array nw_lazy = mx::slice(nw_big, {0}, {width * 2}, {2});
        check(!eo_lazy.is_available() && !w_lazy.is_available() && !nw_lazy.is_available(),
              "lazy stride-2 slices must remain unevaluated before call");
        const uint64_t rms_before = latent_moe_wsum_rms_norm_dispatches;
        Array got_lazy = latent_moe_weighted_sum_rms_norm(eo_lazy, w_lazy, {rows, 10, width}, std::nullopt, nw_lazy, 1e-6f);
        check(latent_moe_wsum_rms_norm_dispatches == rms_before + 1,
              "lazy stride-2 inputs must hit fused RMSNorm kernel");
        Array ref_lazy = mx::fast::rms_norm(
            mx::astype(latent_weighted_sum_reference(eo_lazy, w_lazy, {rows, 10, width}, std::nullopt), mx::bfloat16),
            nw_lazy, 1e-6f);
        check(memcmp_equal(got_lazy, ref_lazy), "lazy stride-2 slice 0-ULP mismatch");

        Array nw_bcast = mx::broadcast_to(mx::astype(Array({1.25f}, {1}, mx::float32), mx::bfloat16), {width});
        const uint64_t rms_b2 = latent_moe_wsum_rms_norm_dispatches;
        Array got_bcast = latent_moe_weighted_sum_rms_norm(eo_lazy, w_lazy, {rows, 10, width}, std::nullopt, nw_bcast, 1e-6f);
        check(latent_moe_wsum_rms_norm_dispatches == rms_b2 + 1,
              "1D broadcast_to norm weight must hit fused RMSNorm kernel");
        Array ref_bcast = mx::fast::rms_norm(
            mx::astype(latent_weighted_sum_reference(eo_lazy, w_lazy, {rows, 10, width}, std::nullopt), mx::bfloat16),
            nw_bcast, 1e-6f);
        check(memcmp_equal(got_bcast, ref_bcast), "1D broadcast_to norm weight 0-ULP mismatch");
    }

    // 5. Guard negative cases: CPU device, width > 4096, non-1D or FP32 norm_weight, experts != 10, rows == 0.
    {
        ScopedEnv env_on("VESPERFORGE_ERNIE55_LATENT_MOE_FUSED", "1");
        {
            ScopedDevice cpu_dev(mx::Device::cpu);
            Array eo = mx::zeros({10, 64}, mx::bfloat16);
            Array w = mx::ones({1, 10}, mx::float32);
            Array nw = mx::ones({64}, mx::bfloat16);
            const uint64_t b0 = latent_moe_wsum_bf16_dispatches;
            const uint64_t r0 = latent_moe_wsum_rms_norm_dispatches;
            (void)latent_moe_weighted_sum_bf16(eo, w, {1, 10, 64}, std::nullopt);
            (void)latent_moe_weighted_sum_rms_norm(eo, w, {1, 10, 64}, std::nullopt, nw, 1e-6f);
            check(latent_moe_wsum_bf16_dispatches == b0 && latent_moe_wsum_rms_norm_dispatches == r0,
                  "CPU device must not dispatch fused latent MoE kernels");
        }
        {
            Array eo = mx::zeros({10, 4100}, mx::bfloat16);
            Array w = mx::ones({1, 10}, mx::float32);
            Array nw = mx::ones({4100}, mx::bfloat16);
            const uint64_t r0 = latent_moe_wsum_rms_norm_dispatches;
            (void)latent_moe_weighted_sum_rms_norm(eo, w, {1, 10, 4100}, std::nullopt, nw, 1e-6f);
            check(latent_moe_wsum_rms_norm_dispatches == r0, "width > 4096 must bypass fused RMSNorm");
        }
        {
            Array eo = mx::zeros({10, 64}, mx::bfloat16);
            Array w = mx::ones({1, 10}, mx::float32);
            Array nw_f32 = mx::ones({64}, mx::float32);
            Array nw_2d = mx::ones({1, 64}, mx::bfloat16);
            const uint64_t r0 = latent_moe_wsum_rms_norm_dispatches;
            (void)latent_moe_weighted_sum_rms_norm(eo, w, {1, 10, 64}, std::nullopt, nw_f32, 1e-6f);
            bool threw_2d = false;
            try {
                (void)latent_moe_weighted_sum_rms_norm(eo, w, {1, 10, 64}, std::nullopt, nw_2d, 1e-6f);
            } catch (const std::invalid_argument&) {
                threw_2d = true;
            }
            check(threw_2d && latent_moe_wsum_rms_norm_dispatches == r0,
                  "FP32 or non-1D norm weight must bypass fused RMSNorm");
        }
        {
            Array eo8 = mx::zeros({8, 64}, mx::bfloat16);
            Array w8 = mx::ones({1, 8}, mx::float32);
            Array nw = mx::ones({64}, mx::bfloat16);
            const uint64_t b0 = latent_moe_wsum_bf16_dispatches;
            const uint64_t r0 = latent_moe_wsum_rms_norm_dispatches;
            (void)latent_moe_weighted_sum_bf16(eo8, w8, {1, 8, 64}, std::nullopt);
            (void)latent_moe_weighted_sum_rms_norm(eo8, w8, {1, 8, 64}, std::nullopt, nw, 1e-6f);
            check(latent_moe_wsum_bf16_dispatches == b0 && latent_moe_wsum_rms_norm_dispatches == r0,
                  "experts != 10 must bypass fused kernels");
        }
        {
            Array eo0 = mx::zeros({0, 64}, mx::bfloat16);
            Array w0 = mx::zeros({0, 10}, mx::float32);
            Array nw = mx::ones({64}, mx::bfloat16);
            const uint64_t b0 = latent_moe_wsum_bf16_dispatches;
            const uint64_t r0 = latent_moe_wsum_rms_norm_dispatches;
            Array o1 = latent_moe_weighted_sum_bf16(eo0, w0, {0, 10, 64}, std::nullopt);
            Array o2 = latent_moe_weighted_sum_rms_norm(eo0, w0, {0, 10, 64}, std::nullopt, nw, 1e-6f);
            mx::eval(o1, o2);
            check(latent_moe_wsum_bf16_dispatches == b0 && latent_moe_wsum_rms_norm_dispatches == r0 &&
                  o1.shape() == mx::Shape{0, 64} && o2.shape() == mx::Shape{0, 64},
                  "rows == 0 must bypass fused kernels cleanly");
        }
    }

    std::cout << "PASS latent_moe_wsum_bf16 and latent_moe_wsum_rms_norm 0 ULP, guards, and edge cases\n";
}

void test_mhc_decode_proj_and_rinv_sinkhorn() {
    check(mx::default_device() == mx::Device::gpu,
          "mHC decode proj and rinv+sinkhorn tests require Metal GPU");

    Ernie55Config cfg;
    cfg.hidden_size = 4096;
    cfg.hc_mult = 4;
    cfg.hc_sinkhorn_iters = 20;
    cfg.hc_eps = 1e-6f;
    const int k_dim = cfg.mhc_flat_dim();
    const int mix_hc = cfg.mhc_proj_dim();

    MhcWeights w_pre;
    w_pre.mapping_proj = make_f32({k_dim, mix_hc}, 9601u, 0.02f);
    w_pre.alpha_pre = Array(0.31f, mx::float32);
    w_pre.alpha_post = Array(0.27f, mx::float32);
    w_pre.alpha_res = Array(0.43f, mx::float32);
    w_pre.bias = make_f32({mix_hc}, 9602u, 0.17f);
    std::vector<Array> roots;
    w_pre.pretranspose(roots);
    check(w_pre.mapping_proj_t.has_value() && w_pre.alpha_pre_f32.has_value() &&
          w_pre.alpha_post_f32.has_value() && w_pre.alpha_res_f32.has_value() &&
          w_pre.bias_f32.has_value(),
          "MhcWeights::pretranspose must materialize FP32 alpha and bias tensors");
    mx::eval(roots);

    // Raw struct with mapping_proj_t set but without pre-materialized alpha/bias.
    MhcWeights w_raw;
    w_raw.mapping_proj = w_pre.mapping_proj;
    w_raw.mapping_proj_t = w_pre.mapping_proj_t;
    w_raw.alpha_pre = w_pre.alpha_pre;
    w_raw.alpha_post = w_pre.alpha_post;
    w_raw.alpha_res = w_pre.alpha_res;
    w_raw.bias = w_pre.bias;

    // 1. Row-count sweep across small (n<=8), tiled (9..32), and overflow (n=33) with exact counters.
    {
        ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
        const uint64_t proj_start = mhc_proj_exact_dispatches;
        const uint64_t rs_start = mhc_rinv_sinkhorn_dispatches;
        uint64_t expected_proj = 0;
        uint64_t expected_rs = 0;
        for (int n : {1, 2, 4, 5, 6, 8, 12, 16, 17, 18, 24, 32, 33}) {
            const Array x = mx::astype(
                mx::random::normal({n, 4, 4096}, mx::float32, 0.0f, 1.25f,
                                   mx::random::key(9610u + static_cast<uint32_t>(n))),
                mx::bfloat16);
            mx::eval(x);

            MhcMixes ref = [&] {
                ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
                const uint64_t p0 = mhc_proj_exact_dispatches;
                const uint64_t r0 = mhc_rinv_sinkhorn_dispatches;
                MhcMixes out = mhc_compute_mixes(x, w_pre, cfg, true);
                check(mhc_proj_exact_dispatches == p0 && mhc_rinv_sinkhorn_dispatches == r0,
                      "VESPERFORGE_ERNIE55_FUSED_OPS=0 must bypass decode mHC fused kernels");
                return out;
            }();

            MhcMixes got_pre = mhc_compute_mixes(x, w_pre, cfg, true);
            expected_proj += (n <= 32 ? 1u : 0u);
            expected_rs += 1u;
            check(memcmp_equal(got_pre.pre, ref.pre) &&
                  memcmp_equal(got_pre.post, ref.post) &&
                  memcmp_equal(got_pre.comb, ref.comb),
                  "decode mHC fused path (pretransposed) must match ENV=0 at 0 ULP");

            if (n == 4 || n == 24) {
                MhcMixes got_raw = mhc_compute_mixes(x, w_raw, cfg, true);
                expected_proj += 1u;
                expected_rs += 1u;
                check(memcmp_equal(got_raw.pre, ref.pre) &&
                      memcmp_equal(got_raw.post, ref.post) &&
                      memcmp_equal(got_raw.comb, ref.comb),
                      "decode mHC fused path (raw alpha/bias) must match ENV=0 at 0 ULP");
            }
        }
        check(mhc_proj_exact_dispatches == proj_start + expected_proj &&
              mhc_rinv_sinkhorn_dispatches == rs_start + expected_rs,
              "decode mHC fused dispatch counters must match exact expected counts");
    }

    // 2. 4B non-16B-aligned mx::slice offset views at n=6 (small) and n=18 (tiled).
    for (int n : {6, 18}) {
        const int total = n * k_dim;
        const Array padded = mx::astype(
            mx::random::normal({total + 4}, mx::float32, 0.0f, 1.5f,
                               mx::random::key(9700u + static_cast<uint32_t>(n))),
            mx::bfloat16);
        // 2 BF16 elements = 4-byte offset (row-contiguous, not 16-byte aligned).
        const Array sliced = mx::reshape(mx::slice(padded, {2}, {2 + total}), {n, 4, 4096});
        mx::eval(padded, sliced);
        check(sliced.flags().row_contiguous && sliced.offset() == 4u,
              "4B-offset mx::slice view must remain row-contiguous with offset == 4");

        MhcMixes ref = [&] {
            ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
            return mhc_compute_mixes(sliced, w_pre, cfg, true);
        }();
        ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
        const uint64_t p0 = mhc_proj_exact_dispatches;
        const uint64_t r0 = mhc_rinv_sinkhorn_dispatches;
        MhcMixes got = mhc_compute_mixes(sliced, w_pre, cfg, true);
        check(mhc_proj_exact_dispatches == p0 + 1u &&
              mhc_rinv_sinkhorn_dispatches == r0 + 1u,
              "4B-offset mx::slice view must hit fused decode mHC kernels");
        check(memcmp_equal(got.pre, ref.pre) &&
              memcmp_equal(got.post, ref.post) &&
              memcmp_equal(got.comb, ref.comb),
              "4B-offset mx::slice view must match ENV=0 at 0 ULP");
    }

    // 3. Row-isolated special values: +0.0, -0.0, BF16 subnormal 0x0001, +-Inf, and isolated qNaN.
    for (int n : {8, 18}) {
        std::vector<uint16_t> raw(static_cast<size_t>(n) * static_cast<size_t>(k_dim));
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < k_dim; ++c) {
                const float v = 0.125f * static_cast<float>(((r * 13 + c) % 9) - 4);
                raw[static_cast<size_t>(r) * k_dim + c] =
                    static_cast<uint16_t>(std::bit_cast<uint32_t>(v) >> 16);
            }
        }
        // Row 0: +0.0f; Row 1: -0.0f; Row 2: true BF16 subnormal 0x0001;
        // Row 3: +Inf; Row 4: -Inf; Row 5: qNaN (isolated from finite special rows).
        std::fill_n(raw.data() + 0u * k_dim, k_dim, uint16_t{0x0000u});
        std::fill_n(raw.data() + 1u * k_dim, k_dim, uint16_t{0x8000u});
        std::fill_n(raw.data() + 2u * k_dim, k_dim, uint16_t{0x0001u});
        raw[3u * k_dim + 5u] = 0x7f80u;
        raw[4u * k_dim + 7u] = 0xff80u;

        std::vector<uint16_t> raw_poison = raw;
        raw_poison[5u * k_dim + 11u] = 0x7fc0u;

        const Array x_clean = mx::view(Array(raw.data(), {n, 4, 4096}, mx::uint16), mx::bfloat16);
        const Array x_poison = mx::view(Array(raw_poison.data(), {n, 4, 4096}, mx::uint16), mx::bfloat16);
        mx::eval(x_clean, x_poison);
        check(x_poison.data<uint16_t>()[2u * k_dim] == 0x0001u,
              "BF16 subnormal 0x0001 must remain non-zero");

        MhcMixes ref_p = [&] {
            ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
            return mhc_compute_mixes(x_poison, w_pre, cfg, true);
        }();
        ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
        MhcMixes got_c = mhc_compute_mixes(x_clean, w_pre, cfg, true);
        MhcMixes got_p = mhc_compute_mixes(x_poison, w_pre, cfg, true);
        check(memcmp_equal(got_p.pre, ref_p.pre) &&
              memcmp_equal(got_p.post, ref_p.post) &&
              memcmp_equal(got_p.comb, ref_p.comb),
              "row-isolated extremes (+-0.0, 0x0001 subnormal, +-Inf, qNaN) must match ENV=0 at 0 ULP");
        Array p5 = mx::contiguous(slice_rows(got_p.comb, 5, 6));
        mx::eval(p5);
        for (int idx = 0; idx < 16; ++idx) {
            check(std::isnan(p5.data<float>()[idx]), "qNaN poison row must produce NaN comb");
        }
        for (int r = 0; r < n; ++r) {
            if (r == 5) continue;
            check(memcmp_equal(slice_rows(got_c.pre, r, r + 1), slice_rows(got_p.pre, r, r + 1)) &&
                  memcmp_equal(slice_rows(got_c.post, r, r + 1), slice_rows(got_p.post, r, r + 1)) &&
                  memcmp_equal(slice_rows(got_c.comb, r, r + 1), slice_rows(got_p.comb, r, r + 1)),
                  "isolated qNaN row must not contaminate any other row");
        }
    }

    // 4. Empty input (n=0), non-default dtype (FP32), and CPU device fallback guards.
    {
        ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
        const uint64_t p0 = mhc_proj_exact_dispatches;
        const uint64_t r0 = mhc_rinv_sinkhorn_dispatches;

        const Array x_empty = mx::zeros({0, 4, 4096}, mx::bfloat16);
        MhcMixes m_empty = mhc_compute_mixes(x_empty, w_pre, cfg, true);
        mx::eval(m_empty.pre, m_empty.post, m_empty.comb);
        check(m_empty.pre.shape() == mx::Shape{0, 4} &&
              m_empty.post.shape() == mx::Shape{0, 4} &&
              m_empty.comb.shape() == mx::Shape{0, 4, 4},
              "n=0 empty input must return empty mHC shapes");

        const Array x_f32 = make_f32({4, 4, 4096}, 9801u, 0.5f);
        MhcMixes m_f32 = mhc_compute_mixes(x_f32, w_pre, cfg, true);
        MhcMixes m_f32_off = [&] {
            ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
            return mhc_compute_mixes(x_f32, w_pre, cfg, true);
        }();
        check(memcmp_equal(m_f32.pre, m_f32_off.pre) &&
              memcmp_equal(m_f32.post, m_f32_off.post) &&
              memcmp_equal(m_f32.comb, m_f32_off.comb),
              "FP32 input fallback must match ENV=0 at 0 ULP");

        {
            ScopedDevice cpu_dev(mx::Device::cpu);
            const Array x_cpu = make_bf16({4, 4, 4096}, 9802u, 0.5f);
            MhcMixes m_cpu = mhc_compute_mixes(x_cpu, w_pre, cfg, true);
            MhcMixes m_cpu_off = [&] {
                ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
                return mhc_compute_mixes(x_cpu, w_pre, cfg, true);
            }();
            mx::eval(m_cpu.pre, m_cpu.post, m_cpu.comb, m_cpu_off.pre, m_cpu_off.post, m_cpu_off.comb);
            check(m_cpu.comb.shape() == mx::Shape{4, 4, 4},
                  "CPU fallback must produce valid mHC shapes");
            check(memcmp_equal(m_cpu.pre, m_cpu_off.pre) &&
                  memcmp_equal(m_cpu.post, m_cpu_off.post) &&
                  memcmp_equal(m_cpu.comb, m_cpu_off.comb),
                  "CPU fallback must match ENV=0 at 0 ULP");
            Array row_sums = mx::sum(m_cpu.comb, -1);
            Array col_sums = mx::sum(m_cpu.comb, -2);
            mx::eval(row_sums, col_sums);
            check(max_abs_diff(row_sums, mx::ones({4, 4}, mx::float32)) < 1e-4f &&
                  max_abs_diff(col_sums, mx::ones({4, 4}, mx::float32)) < 1e-4f,
                  "CPU fallback comb must remain finite and doubly stochastic");
        }

        check(mhc_proj_exact_dispatches == p0 && mhc_rinv_sinkhorn_dispatches == r0,
              "n=0, FP32 dtype, and CPU device must not dispatch fused decode mHC kernels");
    }

    std::cout << "PASS mHC decode proj_exact + 128T rinv_sinkhorn 0 ULP, 4B offset, isolation, and guards\n";
}

void test_mhc_branch_and_contract_norm() {
    Ernie55Config cfg;
    MhcWeights w;
    w.mapping_proj = make_f32({16384, 24}, 9901u, 0.02f);
    w.alpha_pre = Array(0.31f);
    w.alpha_post = Array(0.27f);
    w.alpha_res = Array(0.43f);
    w.bias = make_f32({24}, 9902u, 0.17f);
    MhcContractWeights c;
    c.hc_head_fn = make_f32({16384, 4}, 9903u, 0.02f);
    c.hc_head_base = make_f32({4}, 9904u, 0.3f);
    c.hc_head_scale = Array({0.8f});
    std::vector<Array> roots;
    w.pretranspose(roots);
    c.pretranspose(roots);
    const Array nw = make_bf16({4096}, 9905u, 1.0f);
    roots.push_back(nw);
    mx::eval(roots);
    MhcWeights packed = w;
    packed.bias_f32 = mhc_coefficients(w);
    MhcContractWeights packed_c = c;
    packed_c.hc_head_base = mhc_contract_coefficients(c);
    mx::eval(*packed.bias_f32, packed_c.hc_head_base);
    check(packed.bias_f32->shape() == mx::Shape{32} && packed_c.hc_head_base.shape() == mx::Shape{8},
          "mHC coefficients must pack to device sized buffers");

    using Outputs = std::vector<Array>;
    const auto outputs = [&](const Array& x, const MhcWeights& mix, const MhcContractWeights& head) {
        const auto b = mhc_branch(x, mix, nw, cfg);
        Outputs out{b.input, mx::contiguous(mx::slice(b.post, {0, 0}, {x.shape(0), 4})), b.comb,
                    mhc_post_combine(x, b.input, b.post, b.comb),
                    mhc_post_combine_add2(x, b.input, b.input, b.post, b.comb)};
        for (const bool outside : {true, false}) out.push_back(mhc_contract_norm(x, head, nw, cfg, outside));
        mx::eval(out);
        return out;
    };
    const auto stock = [&](const Array& x) {
        ScopedEnv off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
        const uint64_t branch = mhc_branch_dispatches, contract = mhc_contract_norm_dispatches;
        auto out = outputs(x, w, c);
        check(mhc_branch_dispatches == branch && mhc_contract_norm_dispatches == contract,
              "VESPERFORGE_ERNIE55_FUSED_OPS=0 must bypass the mHC row kernels");
        return out;
    };
    const auto same = [&](const Outputs& a, const Outputs& b, const char* what) {
        for (size_t i = 0; i < a.size(); ++i) {
            if (!memcmp_equal(a[i], b[i])) {
                throw std::runtime_error(std::string(what) + " differs in output " + std::to_string(i));
            }
        }
    };
    const auto fused = [&](const Array& x, const MhcWeights& mix, const MhcContractWeights& head) {
        const uint64_t branch = mhc_branch_dispatches, contract = mhc_contract_norm_dispatches;
        auto out = outputs(x, mix, head);
        check(mhc_branch_dispatches == branch + 1u && mhc_contract_norm_dispatches == contract + 2u,
              "BF16 rows must run the mHC row kernels");
        return out;
    };

    for (const int n : {1, 2, 3, 5, 8, 9, 16, 31, 32, 33}) {
        const Array x = make_bf16({n, 4, 4096}, 9910u + static_cast<uint32_t>(n), 1.5f);
        const auto ref = stock(x);
        same(fused(x, packed, packed_c), ref, "packed coefficients");
        if (n == 3) same(fused(x, w, c), ref, "raw coefficients");
    }

    // A row-contiguous view 4 bytes into its buffer, and a transposed view.
    for (const int n : {1, 7, 18}) {
        const int total = n * 16384;
        const Array flat = make_bf16({total + 8}, 9950u + static_cast<uint32_t>(n), 1.5f);
        const Array view = mx::reshape(mx::slice(flat, {2}, {2 + total}), {n, 4, 4096});
        mx::eval(flat, view);
        check(view.flags().row_contiguous && view.offset() == 4u, "view must start 4 bytes into its buffer");
        same(fused(view, packed, packed_c), stock(view), "4 byte offset view");
    }
    const Array swapped = mx::transpose(make_bf16({4, 5, 4096}, 9960u, 1.5f), {1, 0, 2});
    same(fused(swapped, packed, packed_c), stock(mx::contiguous(swapped)), "transposed view");

    // Zeros, a subnormal, infinities and a NaN stay in their own rows.
    {
        constexpr int n = 9, k = 16384;
        const Array base = make_bf16({n, 4, 4096}, 9970u, 1.5f);
        mx::eval(base);
        std::vector<uint16_t> raw(base.data<uint16_t>(), base.data<uint16_t>() + n * k);
        std::fill_n(raw.data(), k, uint16_t{0x0000u});
        std::fill_n(raw.data() + k, k, uint16_t{0x8000u});
        std::fill_n(raw.data() + 2 * k, k, uint16_t{0x0001u});
        const Array clean = mx::view(Array(raw.data(), {n, 4, 4096}, mx::uint16), mx::bfloat16);
        raw[3 * k + 5] = 0x7f80u;
        raw[4 * k + 7] = 0xff80u;
        raw[5 * k + 11] = 0x7fc0u;
        const Array poison = mx::view(Array(raw.data(), {n, 4, 4096}, mx::uint16), mx::bfloat16);
        const auto got = fused(poison, packed, packed_c), ref = stock(poison);
        const auto expected = fused(clean, packed, packed_c);
        same(expected, stock(clean), "finite special rows");
        for (size_t i = 0; i < got.size(); ++i) {
            check(mx::array_equal(got[i], ref[i], true).item<bool>(), "nonfinite rows must match stock");
            check(mx::all(mx::isnan(slice_rows(got[i], 5, 6))).item<bool>(), "NaN row must stay NaN");
            for (const int row : {0, 1, 2, 6, 7, 8}) {
                check(memcmp_equal(slice_rows(got[i], row, row + 1), slice_rows(expected[i], row, row + 1)),
                      "nonfinite rows must not reach other rows");
            }
        }
    }

    // Empty input, FP32 rows, another width and the CPU keep the stock path.
    {
        const uint64_t branch = mhc_branch_dispatches, contract = mhc_contract_norm_dispatches;
        const auto empty = mhc_branch(mx::zeros({0, 4, 4096}, mx::bfloat16), packed, nw, cfg);
        const Array empty_out = mhc_contract_norm(mx::zeros({0, 4, 4096}, mx::bfloat16), packed_c, nw, cfg);
        mx::eval(empty.input, empty.post, empty.comb, empty_out);
        check(empty.input.shape() == mx::Shape{0, 4096} && empty.comb.shape() == mx::Shape{0, 4, 4} &&
              empty_out.shape() == mx::Shape{0, 4096}, "empty input must keep its shape");
        const Array x = make_f32({3, 4, 4096}, 9980u, 1.5f);
        const Array nw32 = mx::astype(nw, mx::float32);
        const auto wide = mhc_branch(x, packed, nw32, cfg);
        const auto mix = mhc_compute_mixes_stock(x, w, cfg);
        check(memcmp_equal(wide.input, mhc_pre_norm_stock(x, mix.pre, nw32, cfg.rms_norm_eps)) &&
              memcmp_equal(wide.post, mix.post) && memcmp_equal(wide.comb, mix.comb) &&
              memcmp_equal(mhc_contract_norm(x, packed_c, nw32, cfg), mhc_contract_norm(x, c, nw32, cfg)),
              "FP32 rows must match stock");
        {
            ScopedDevice cpu(mx::Device::cpu);
            const Array rows = mx::astype(x, mx::bfloat16);
            same(outputs(rows, packed, packed_c), stock(rows), "CPU rows");
        }
        check(mhc_branch_dispatches == branch && mhc_contract_norm_dispatches == contract,
              "stock paths must not run the mHC row kernels");
    }

    // Prewarm restores every counter.
    {
        const std::array before{mhc_proj_exact_dispatches, mhc_branch_dispatches, mhc_contract_norm_dispatches,
                                mhc_post_combine_add2_dispatches, mhc_rinv_sinkhorn_dispatches,
                                mhc_bf16_rinv_dispatches, mhc_prefill_bm8_dispatches,
                                mhc_post_branch_prefill_bm8_dispatches};
        prewarm_mhc_rows(packed, nw, packed_c, nw, cfg);
        check(before == std::array{mhc_proj_exact_dispatches, mhc_branch_dispatches, mhc_contract_norm_dispatches,
                                   mhc_post_combine_add2_dispatches, mhc_rinv_sinkhorn_dispatches,
                                   mhc_bf16_rinv_dispatches, mhc_prefill_bm8_dispatches,
                                   mhc_post_branch_prefill_bm8_dispatches},
              "prewarm_mhc_rows must restore dispatch counters");
    }
    std::cout << "PASS mHC branch and contract norm row kernels match stock\n";
}

void test_multimax_verify_readout() {
    constexpr int width = 8196;
    constexpr int rows = 5;
    MultiMaxWeights w;
    const float ranges[] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float ts[] = {0.0f, 0.0f, 0.0f, -0.25f};
    w.ranges = Array(ranges, {4}, mx::bfloat16);
    w.ts = Array(ts, {4}, mx::bfloat16);
    w.params_f32 = w.metal_params();
    mx::eval(*w.params_f32);
    check(w.params_f32->size() == 8, "MultiMax uses 8 FP32 device parameters");

    const float short_values[] = {-1.0f, 2.0f, 1.0f, -3.0f, 4.0f, 5.0f, 0.0f, 2.0f, -2.0f};
    for (const int cols : {4, 8, 9}) {
        const Array short_input(short_values, {1, cols}, mx::float32);
        check(bits_equal(multimax_verify_readout(short_input, w),
                         vf::verify_readout(multimax_apply_stock(short_input, w))),
              "MultiMax short input matches stock across the fused dispatch boundary");
    }
    const auto empty = multimax_verify_readout(mx::zeros({0, 8}, mx::float32), w);
    mx::eval(empty);
    check(empty.shape() == mx::Shape{0, 2} && empty.dtype() == mx::uint32,
          "MultiMax empty input returns an empty uint32 readout");

    std::vector<float> values(1 + rows * width, -1.0f);
    values[1] = -0.0f;
    values[2] = 0.0f;
    values[1 + 4097] = 0.0f;
    values[1 + width + 4095] = std::numeric_limits<float>::quiet_NaN();
    values[1 + 2 * width + 4096] = std::numeric_limits<float>::infinity();
    values[1 + 3 * width + width - 1] = -std::numeric_limits<float>::infinity();
    // The negative quadratic makes 2.0 the peak. Values 1.0 and 3.0 tie.
    values[1 + 4 * width + 3] = 1.0f;
    values[1 + 4 * width + 4096] = 3.0f;
    values[1 + 4 * width + width - 1] = 4.0f;

    Array storage(values.data(), {1 + rows * width}, mx::float32);
    mx::eval(storage);
    auto offset = mx::slice(storage, {1}, {1 + rows * width});
    mx::eval(offset);
    check(offset.offset() == 4u &&
              reinterpret_cast<uintptr_t>(offset.data<void>()) % 16u == 4u,
          "MultiMax uses a true 1D 4-byte-offset input");
    auto input = mx::reshape(offset, {rows, width});
    mx::eval(input);
    check(input.offset() == 4u, "MultiMax keeps the input offset after reshape");

    const auto expected = vf::verify_readout(multimax_apply_stock(input, w));
    const auto readout = multimax_verify_readout(input, w);
    check(bits_equal(readout, expected), "MultiMax fused verify matches stock on special values");
    const auto* pairs = readout.data<uint32_t>();
    check(pairs[0] == 1 && pairs[1] == 0 && pairs[2] == 0 && pairs[4] == 0 &&
              pairs[6] == 0 && pairs[8] == 1 && pairs[9] == 3,
          "MultiMax preserves finite rows and selects the lowest tied ID across tiles");

    {
        ScopedEnv disabled("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
        check(bits_equal(multimax_verify_readout(input, w), expected),
              "MultiMax fused-ops switch preserves the verify readout");
    }
    {
        ScopedDevice cpu(mx::Device::cpu);
        auto finite = Array(values.data() + 1, {1, width}, mx::float32);
        check(bits_equal(multimax_verify_readout(finite, w),
                         vf::verify_readout(multimax_apply_stock(finite, w))),
              "MultiMax CPU fallback matches the stock graph");
    }
}

void test_moe_route_no_raw_and_fast_sort_mechanical_gates() {
    struct ScopedEnv {
        const char* name;
        ScopedEnv(const char* n, const char* v) : name(n) { ::setenv(name, v, 1); }
        ~ScopedEnv() { ::unsetenv(name); }
    };
    struct ScopedDevice {
        mx::Device prev = mx::default_device();
        explicit ScopedDevice(mx::Device next) { mx::set_default_device(next); }
        ~ScopedDevice() { mx::set_default_device(prev); }
    };

    std::mt19937 rng(3801u);

    // 1. 1D 4B-offset slices (mx::eval + hard assertions on offset==4u and uintptr_t%16u==4u),
    //    dispatch counters, ENV=0 bit parity, and full latent_moe_forward 0-ULP.
    for (const int n_exp : {64, 256, 512}) {
        const int m = 17;
        const int top_k = 10;
        const int n_routes = m * top_k;
        std::vector<uint32_t> backing(static_cast<size_t>(n_routes + 4));
        std::uniform_int_distribution<uint32_t> edist(0u, static_cast<uint32_t>(n_exp - 1));
        for (size_t i = 0; i < backing.size(); ++i) {
            backing[i] = edist(rng);
        }
        backing[1] = 5u;
        backing[2] = 5u;
        backing[3] = 5u;
        backing[1 + static_cast<size_t>(n_routes - 1)] = 0u;

        Array ids_full(backing.data(), {n_routes + 4}, mx::uint32);
        mx::eval(ids_full);
        Array ids_view = mx::slice(ids_full, {1}, {1 + n_routes});
        mx::eval(ids_view);
        const uintptr_t ptr = reinterpret_cast<uintptr_t>(ids_view.data<void>());
        check(ids_view.flags().row_contiguous && ids_view.offset() == 4u && (ptr % 16u) == 4u,
              "expected row-contiguous 1D uint32 view with offset==4u and uintptr_t%16u==4u");

        Ernie55SortedRoutes fast{Array(0.0f), Array(0.0f), Array(0.0f)};
        Ernie55SortedRoutes stock{Array(0.0f), Array(0.0f), Array(0.0f)};
        {
            ScopedEnv on("VESPERFORGE_ERNIE55_FAST_ROUTE_SORT", "1");
            const uint64_t c0 = ernie55_fast_route_sort_calls.load(std::memory_order_relaxed);
            fast = ernie55_sort_routes_metal(ids_view, n_exp, top_k, false);
            check(ernie55_fast_route_sort_calls.load(std::memory_order_relaxed) == c0 + 1,
                  "fast route sort must increment call counter by 1 on 4B-offset view");
        }
        {
            ScopedEnv off("VESPERFORGE_ERNIE55_FAST_ROUTE_SORT", "0");
            const uint64_t c0 = ernie55_fast_route_sort_calls.load(std::memory_order_relaxed);
            stock = ernie55_sort_routes_metal(ids_view, n_exp, top_k, false);
            check(ernie55_fast_route_sort_calls.load(std::memory_order_relaxed) == c0,
                  "ENV=0 must bypass fast route sort kernel");
        }
        check(bits_equal(fast.sorted_e, stock.sorted_e) &&
              bits_equal(fast.tok_idx, stock.tok_idx) &&
              bits_equal(fast.inverse, stock.inverse),
              "fast route sort must match stock at 0 ULP on 4B-offset view");

        // Router 2-output kernel on 4B-offset logits0/logits1 views.
        Ernie55Config rcfg;
        rcfg.n_routed_experts = n_exp;
        rcfg.num_experts_per_tok = top_k;
        rcfg.routed_scaling_factor = 3.0f;
        rcfg.routed_scaling_factor_learnable = true;
        rcfg.norm_topk_prob = true;

        LatentMoeWeights rw;
        rw.e_score_correction_bias = make_f32({n_exp}, static_cast<uint32_t>(3810 + n_exp), 0.4f);
        rw.routed_scaling_factor_param = mx::add(
            mx::abs(make_f32({n_exp}, static_cast<uint32_t>(3820 + n_exp), 1.5f)),
            Array(0.5f, mx::float32));

        Array l0_backing = make_f32({m * n_exp + 4}, static_cast<uint32_t>(3830 + n_exp), 2.0f);
        Array l1_backing = make_f32({m * n_exp + 4}, static_cast<uint32_t>(3840 + n_exp), 2.0f);
        mx::eval(l0_backing, l1_backing);
        Array l0_view = mx::reshape(mx::slice(l0_backing, {1}, {1 + m * n_exp}), {m, n_exp});
        Array l1_view = mx::reshape(mx::slice(l1_backing, {1}, {1 + m * n_exp}), {m, n_exp});
        mx::eval(l0_view, l1_view);
        const uintptr_t p0 = reinterpret_cast<uintptr_t>(l0_view.data<void>());
        const uintptr_t p1 = reinterpret_cast<uintptr_t>(l1_view.data<void>());
        check(l0_view.flags().row_contiguous && l0_view.offset() == 4u && (p0 % 16u) == 4u,
              "expected row-contiguous logits0 view with offset==4u and uintptr_t%16u==4u");
        check(l1_view.flags().row_contiguous && l1_view.offset() == 4u && (p1 % 16u) == 4u,
              "expected row-contiguous logits1 view with offset==4u and uintptr_t%16u==4u");

        const uint64_t rc0 = ernie55_moe_route_no_raw_scores_calls.load(std::memory_order_relaxed);
        MoeRouteOutput r_no_raw = ernie55_moe_route_from_logits(l0_view, l1_view, rw, rcfg, false);
        check(ernie55_moe_route_no_raw_scores_calls.load(std::memory_order_relaxed) == rc0 + 1,
              "emit_raw_scores=false must increment 2-output router counter by 1");
        MoeRouteOutput r_with_raw = ernie55_moe_route_from_logits(l0_view, l1_view, rw, rcfg, true);
        check(ernie55_moe_route_no_raw_scores_calls.load(std::memory_order_relaxed) == rc0 + 1,
              "emit_raw_scores=true must not increment 2-output router counter");
        MoeRouteOutput r_stock = ernie55_moe_route_from_logits_stock(l0_view, l1_view, rw, rcfg);
        check(r_no_raw.raw_scores.ndim() == 0, "emit_raw_scores=false must not allocate raw_scores");
        check(bits_equal(r_no_raw.expert_ids, r_with_raw.expert_ids) &&
              bits_equal(r_no_raw.weights, r_with_raw.weights),
              "2-output router must match 3-output router at 0 ULP");
        check(bits_equal(r_no_raw.expert_ids, r_stock.expert_ids) &&
              bits_equal(r_no_raw.weights, r_stock.weights),
              "2-output router must match stock router at 0 ULP");
    }

    // Full latent_moe_forward 0-ULP parity (ENV=1 vs ENV=0) across exact and prefill modes.
    {
        Ernie55Config cfg;
        cfg.hidden_size = 256;
        cfg.moe_latent_size = 128;
        cfg.moe_intermediate_size = 128;
        cfg.n_routed_experts = 64;
        cfg.num_experts_per_tok = 10;
        cfg.routed_scaling_factor = 3.0f;
        cfg.routed_scaling_factor_learnable = true;
        cfg.norm_topk_prob = true;
        cfg.latent_moe_use_norm = true;

        LatentMoeWeights w;
        w.gate = LinearWeight::make_dense(make_bf16({cfg.n_routed_experts, cfg.hidden_size}, 3901, 0.25f));
        w.gate_1 = LinearWeight::make_dense(make_bf16({cfg.n_routed_experts, cfg.hidden_size}, 3902, 0.25f));
        w.e_score_correction_bias = make_f32({cfg.n_routed_experts}, 3903, 0.4f);
        w.routed_scaling_factor_param = mx::add(
            mx::abs(make_f32({cfg.n_routed_experts}, 3904, 1.5f)), Array(0.5f, mx::float32));
        w.fc1_latent_proj = LinearWeight::make_fp8_block(
            make_fp8_bytes({cfg.moe_latent_size, cfg.hidden_size}, 3905),
            make_fp8_scales({1, 2}, 3906));
        w.fc2_latent_proj = LinearWeight::make_fp8_block(
            make_fp8_bytes({cfg.hidden_size, cfg.moe_latent_size}, 3907),
            make_fp8_scales({2, 1}, 3908));
        w.latent_norm = make_bf16({cfg.moe_latent_size}, 3909, 1.0f);
        w.w1_bank = make_mxfp4_bank(cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.moe_latent_size, 3910);
        w.w2_bank = make_mxfp4_bank(cfg.n_routed_experts, cfg.moe_latent_size, cfg.moe_intermediate_size, 3911);
        w.w3_bank = make_mxfp4_bank(cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.moe_latent_size, 3912);
        w.shared_w1 = LinearWeight::make_fp8_block(
            make_fp8_bytes({cfg.moe_intermediate_size, cfg.hidden_size}, 3913),
            make_fp8_scales({1, 2}, 3914));
        w.shared_w2 = LinearWeight::make_fp8_block(
            make_fp8_bytes({cfg.hidden_size, cfg.moe_intermediate_size}, 3915),
            make_fp8_scales({2, 1}, 3916));
        w.shared_w3 = LinearWeight::make_fp8_block(
            make_fp8_bytes({cfg.moe_intermediate_size, cfg.hidden_size}, 3917),
            make_fp8_scales({1, 2}, 3918));

        for (int m : {4, 17, 64}) {
            Array x = make_bf16({m, cfg.hidden_size}, static_cast<uint32_t>(3920 + m), 0.4f);
            for (bool exact_lanes : {true, false}) {
                Array y_fast(0.0f);
                Array y_stock(0.0f);
                {
                    ScopedEnv on("VESPERFORGE_ERNIE55_FAST_ROUTE_SORT", "1");
                    const uint64_t r0 = ernie55_moe_route_no_raw_scores_calls.load(std::memory_order_relaxed);
                    const uint64_t s0 = ernie55_fast_route_sort_calls.load(std::memory_order_relaxed);
                    y_fast = latent_moe_forward(x, w, cfg, exact_lanes);
                    check(ernie55_moe_route_no_raw_scores_calls.load(std::memory_order_relaxed) == r0 + 1,
                          "latent_moe_forward must dispatch 2-output router when enabled");
                    check(ernie55_fast_route_sort_calls.load(std::memory_order_relaxed) == s0 + 1,
                          "latent_moe_forward must dispatch fast route sort when enabled");
                }
                {
                    ScopedEnv off("VESPERFORGE_ERNIE55_FAST_ROUTE_SORT", "0");
                    const uint64_t r0 = ernie55_moe_route_no_raw_scores_calls.load(std::memory_order_relaxed);
                    const uint64_t s0 = ernie55_fast_route_sort_calls.load(std::memory_order_relaxed);
                    y_stock = latent_moe_forward(x, w, cfg, exact_lanes);
                    check(ernie55_moe_route_no_raw_scores_calls.load(std::memory_order_relaxed) == r0,
                          "ENV=0 must disable 2-output router in latent_moe_forward");
                    check(ernie55_fast_route_sort_calls.load(std::memory_order_relaxed) == s0,
                          "ENV=0 must disable fast route sort in latent_moe_forward");
                }
                check(bits_equal(y_fast, y_stock),
                      "latent_moe_forward fast route+sort must match stock at 0 ULP");
            }
        }
    }

    // 2. Multi-tile (n_routes > 256), all-same-expert collision, exact upper bound (65535),
    //    and oversized fallback (65536 and E=513).
    {
        struct MultiTileCase {
            int m;
            int top_k;
            int n_exp;
            bool all_same;
        };
        const MultiTileCase cases[] = {
            {1, 10, 64, false},
            {27, 10, 64, false},       // n_routes = 270 (> 256, non-multiple)
            {64, 10, 256, true},       // n_routes = 640 all colliding on one expert
            {1024, 10, 256, false},    // n_routes = 10240 (ERNIE-5.5 prefill chunk)
            {4096, 10, 512, false},    // n_routes = 40960
            {6553, 10, 512, false},    // n_routes = 65530 (max top_k=10 <= 65535)
            {13107, 5, 256, false},    // n_routes = 65535 (exact upper bound)
        };
        for (const auto& tc : cases) {
            const int n_routes = tc.m * tc.top_k;
            std::vector<uint32_t> ids_buf(static_cast<size_t>(n_routes));
            std::uniform_int_distribution<uint32_t> edist(0u, static_cast<uint32_t>(tc.n_exp - 1));
            for (int i = 0; i < n_routes; ++i) {
                if (tc.all_same) {
                    ids_buf[static_cast<size_t>(i)] = 17u;
                } else {
                    ids_buf[static_cast<size_t>(i)] =
                        (i % 2 == 0) ? static_cast<uint32_t>((i / 2) % 4) : edist(rng);
                }
            }
            if (!tc.all_same && n_routes > 260) {
                ids_buf[254] = 11u;
                ids_buf[255] = 11u;
                ids_buf[256] = 11u;
                ids_buf[257] = 11u;
            }
            if (!tc.all_same && n_routes > 513) {
                ids_buf[511] = static_cast<uint32_t>(tc.n_exp - 1);
                ids_buf[512] = static_cast<uint32_t>(tc.n_exp - 1);
            }

            Array ids(ids_buf.data(), {n_routes}, mx::uint32);
            mx::eval(ids);
            Ernie55SortedRoutes fast{Array(0.0f), Array(0.0f), Array(0.0f)};
            Ernie55SortedRoutes stock{Array(0.0f), Array(0.0f), Array(0.0f)};
            {
                ScopedEnv on("VESPERFORGE_ERNIE55_FAST_ROUTE_SORT", "1");
                const uint64_t c0 = ernie55_fast_route_sort_calls.load(std::memory_order_relaxed);
                fast = ernie55_sort_routes_metal(ids, tc.n_exp, tc.top_k, true);
                check(ernie55_fast_route_sort_calls.load(std::memory_order_relaxed) == c0 + 1,
                      "multi-tile and 65535 upper-bound cases must dispatch fast sort");
            }
            {
                ScopedEnv off("VESPERFORGE_ERNIE55_FAST_ROUTE_SORT", "0");
                stock = ernie55_sort_routes_metal(ids, tc.n_exp, tc.top_k, true);
            }
            check(bits_equal(fast.sorted_e, stock.sorted_e) &&
                  bits_equal(fast.tok_idx, stock.tok_idx) &&
                  bits_equal(fast.inverse, stock.inverse),
                  "multi-tile and 65535 upper-bound fast sort must match stock at 0 ULP");
        }

        // Oversized n_routes=65536 (> 65535) and E=513 (> 512) must fall back to stock.
        {
            ScopedEnv on("VESPERFORGE_ERNIE55_FAST_ROUTE_SORT", "1");
            const uint64_t c0 = ernie55_fast_route_sort_calls.load(std::memory_order_relaxed);
            std::vector<uint32_t> big_buf(65536u);
            for (uint32_t i = 0; i < 65536u; ++i) big_buf[i] = i & 255u;
            Array big_ids(big_buf.data(), {65536}, mx::uint32);
            auto big_got = ernie55_sort_routes_metal(big_ids, 256, 8, false);
            auto big_ref = ernie55_sort_routes_stock(big_ids, 8);
            check(ernie55_fast_route_sort_calls.load(std::memory_order_relaxed) == c0,
                  "n_routes=65536 (> 65535) must bypass fast sort kernel");
            check(bits_equal(big_got.sorted_e, big_ref.sorted_e) &&
                  bits_equal(big_got.tok_idx, big_ref.tok_idx) &&
                  bits_equal(big_got.inverse, big_ref.inverse),
                  "n_routes=65536 fallback must match stock at 0 ULP");

            std::vector<uint32_t> e513_buf(100u);
            for (uint32_t i = 0; i < 100u; ++i) e513_buf[i] = (i * 7u) % 513u;
            Array e513_ids(e513_buf.data(), {100}, mx::uint32);
            auto e513_got = ernie55_sort_routes_metal(e513_ids, 513, 10, false);
            auto e513_ref = ernie55_sort_routes_stock(e513_ids, 10);
            check(ernie55_fast_route_sort_calls.load(std::memory_order_relaxed) == c0,
                  "E=513 (> 512) must bypass fast sort kernel");
            check(bits_equal(e513_got.sorted_e, e513_ref.sorted_e) &&
                  bits_equal(e513_got.tok_idx, e513_ref.tok_idx) &&
                  bits_equal(e513_got.inverse, e513_ref.inverse),
                  "E=513 fallback must match stock at 0 ULP");
        }
    }

    // 3. m==0 empty guard, eid>=E out-of-bounds fallback, ENV=0, and CPU device fallback.
    {
        ScopedEnv on("VESPERFORGE_ERNIE55_FAST_ROUTE_SORT", "1");
        const uint64_t r0 = ernie55_moe_route_no_raw_scores_calls.load(std::memory_order_relaxed);
        const uint64_t s0 = ernie55_fast_route_sort_calls.load(std::memory_order_relaxed);

        // m == 0 router & sort.
        Ernie55Config cfg;
        cfg.n_routed_experts = 256;
        cfg.num_experts_per_tok = 10;
        LatentMoeWeights w;
        w.e_score_correction_bias = mx::zeros({256}, mx::float32);
        w.routed_scaling_factor_param = mx::ones({256}, mx::float32);
        MoeRouteOutput r_empty = ernie55_moe_route_from_logits(
            mx::zeros({0, 256}, mx::float32), mx::zeros({0, 256}, mx::float32), w, cfg, false);
        check(r_empty.expert_ids.shape() == mx::Shape{0, 10} &&
              r_empty.weights.shape() == mx::Shape{0, 10} &&
              r_empty.raw_scores.ndim() == 0,
              "m==0 router must return empty shapes");

        Ernie55SortedRoutes s_empty = ernie55_sort_routes_metal(mx::zeros({0}, mx::uint32), 256, 10, false);
        check(s_empty.sorted_e.shape() == mx::Shape{0} &&
              s_empty.tok_idx.shape() == mx::Shape{0} &&
              s_empty.inverse.shape() == mx::Shape{0},
              "m==0 sort must return empty shapes");

        // eid >= E out-of-bounds safe fallback.
        std::vector<uint32_t> oob_buf(40u, 3u);
        oob_buf[17] = 256u;   // == E
        oob_buf[39] = 9999u;  // > E
        Array oob_ids(oob_buf.data(), {40}, mx::uint32);
        Ernie55SortedRoutes oob_got = ernie55_sort_routes_metal(oob_ids, 256, 10, false);
        Ernie55SortedRoutes oob_ref = ernie55_sort_routes_stock(oob_ids, 10);
        check(bits_equal(oob_got.sorted_e, oob_ref.sorted_e) &&
              bits_equal(oob_got.tok_idx, oob_ref.tok_idx) &&
              bits_equal(oob_got.inverse, oob_ref.inverse),
              "eid>=E out-of-bounds input must safely fall back to stock");

        // CPU device fallback for both router and route sort.
        {
            ScopedDevice cpu_dev(mx::Device::cpu);
            Array l0_cpu = make_f32({4, 256}, 3951, 1.5f);
            Array l1_cpu = make_f32({4, 256}, 3952, 1.5f);
            MoeRouteOutput r_cpu = ernie55_moe_route_from_logits(l0_cpu, l1_cpu, w, cfg, false);
            MoeRouteOutput r_cpu_ref = ernie55_moe_route_from_logits_stock(l0_cpu, l1_cpu, w, cfg);
            check(r_cpu.raw_scores.ndim() == 0 &&
                  bits_equal(r_cpu.expert_ids, r_cpu_ref.expert_ids) &&
                  bits_equal(r_cpu.weights, r_cpu_ref.weights),
                  "CPU router fallback must match stock at 0 ULP");

            Array ids_cpu = mx::reshape(r_cpu.expert_ids, {40});
            Ernie55SortedRoutes s_cpu = ernie55_sort_routes_metal(ids_cpu, 256, 10, false);
            Ernie55SortedRoutes s_cpu_ref = ernie55_sort_routes_stock(ids_cpu, 10);
            check(bits_equal(s_cpu.sorted_e, s_cpu_ref.sorted_e) &&
                  bits_equal(s_cpu.tok_idx, s_cpu_ref.tok_idx) &&
                  bits_equal(s_cpu.inverse, s_cpu_ref.inverse),
                  "CPU route sort fallback must match stock at 0 ULP");
        }

        check(ernie55_moe_route_no_raw_scores_calls.load(std::memory_order_relaxed) == r0 &&
              ernie55_fast_route_sort_calls.load(std::memory_order_relaxed) == s0,
              "m==0, eid>=E, and CPU fallbacks must not increment fast kernel counters");
    }

    // 4. Row-isolated special values (qNaN, +/-Inf, -0.0f, subnormal) in router + sort.
    {
        const int m = 8;
        const int n_exp = 256;
        const int top_k = 10;
        Ernie55Config cfg;
        cfg.n_routed_experts = n_exp;
        cfg.num_experts_per_tok = top_k;
        cfg.routed_scaling_factor = 3.0f;
        cfg.routed_scaling_factor_learnable = true;
        cfg.norm_topk_prob = true;

        LatentMoeWeights w;
        w.e_score_correction_bias = make_f32({n_exp}, 3961, 0.3f);
        w.routed_scaling_factor_param = mx::add(
            mx::abs(make_f32({n_exp}, 3962, 1.0f)), Array(0.5f, mx::float32));

        Array l0_clean = make_f32({m, n_exp}, 3963, 2.0f);
        Array l1_clean = make_f32({m, n_exp}, 3964, 2.0f);
        mx::eval(l0_clean, l1_clean);

        std::vector<float> l0_vec(l0_clean.data<float>(), l0_clean.data<float>() + m * n_exp);
        std::vector<float> l1_vec(l1_clean.data<float>(), l1_clean.data<float>() + m * n_exp);
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pos_inf = std::numeric_limits<float>::infinity();
        const float neg_inf = -std::numeric_limits<float>::infinity();
        const float subnorm = std::bit_cast<float>(0x00000001u);

        // Poison row 1 (qNaN), row 3 (+/-Inf), row 5 (-0.0f & subnormal).
        for (int e = 0; e < n_exp; ++e) {
            l0_vec[static_cast<size_t>(1 * n_exp + e)] = qnan;
            l0_vec[static_cast<size_t>(3 * n_exp + e)] = (e % 2 == 0) ? pos_inf : neg_inf;
            l1_vec[static_cast<size_t>(3 * n_exp + e)] = (e % 3 == 0) ? neg_inf : pos_inf;
            l0_vec[static_cast<size_t>(5 * n_exp + e)] = (e % 2 == 0) ? -0.0f : subnorm;
            l1_vec[static_cast<size_t>(5 * n_exp + e)] = (e % 2 == 0) ? subnorm : -0.0f;
        }
        Array l0_poison(l0_vec.data(), {m, n_exp}, mx::float32);
        Array l1_poison(l1_vec.data(), {m, n_exp}, mx::float32);

        MoeRouteOutput r_clean = ernie55_moe_route_from_logits(l0_clean, l1_clean, w, cfg, false);
        MoeRouteOutput r_poison_2out = ernie55_moe_route_from_logits(l0_poison, l1_poison, w, cfg, false);
        MoeRouteOutput r_poison_3out = ernie55_moe_route_from_logits(l0_poison, l1_poison, w, cfg, true);
        MoeRouteOutput r_poison_stock = ernie55_moe_route_from_logits_stock(l0_poison, l1_poison, w, cfg);

        check(bits_equal(r_poison_2out.expert_ids, r_poison_3out.expert_ids) &&
              bits_equal(r_poison_2out.weights, r_poison_3out.weights),
              "2-output router must match 3-output router on poisoned rows");
        check(bits_equal(r_poison_2out.expert_ids, r_poison_stock.expert_ids) &&
              bits_equal(r_poison_2out.weights, r_poison_stock.weights),
              "2-output router must match stock router on poisoned rows");

        for (int r : {0, 2, 4, 6, 7}) {
            check(bits_equal(slice_rows(r_poison_2out.expert_ids, r, r + 1),
                             slice_rows(r_clean.expert_ids, r, r + 1)) &&
                  bits_equal(slice_rows(r_poison_2out.weights, r, r + 1),
                             slice_rows(r_clean.weights, r, r + 1)),
                  "special-value poisoned rows must not contaminate clean rows");
        }

        // Verify fast route sort handles the resulting expert_ids (all valid < E) bit-identically.
        Array e_poison = mx::reshape(r_poison_2out.expert_ids, {m * top_k});
        ScopedEnv on("VESPERFORGE_ERNIE55_FAST_ROUTE_SORT", "1");
        auto s_fast = ernie55_sort_routes_metal(e_poison, n_exp, top_k, false);
        auto s_stock = ernie55_sort_routes_stock(e_poison, top_k);
        check(bits_equal(s_fast.sorted_e, s_stock.sorted_e) &&
              bits_equal(s_fast.tok_idx, s_stock.tok_idx) &&
              bits_equal(s_fast.inverse, s_stock.inverse),
              "fast route sort must match stock on special-value routed expert IDs");
    }

    std::cout << "PASS ERNIE 5.5 MoE 2-output router + single-TG stable counting sort mechanical gates\n";
}

Ernie55Model make_tiny_ernie55_model_for_readout_test(
    int max_pos, const Mxfp4ExpertBank3D* decode_bank = nullptr) {
    Ernie55Config cfg;
    cfg.vocab_size = 96;
    cfg.hidden_size = 64;
    cfg.num_hidden_layers = 2;
    cfg.intermediate_size = 128;
    cfg.max_position_embeddings = max_pos;
    cfg.compress_ratios = {128, 128};
    cfg.num_attention_heads = 4;
    cfg.head_dim = cfg.v_head_dim = 64;
    cfg.qk_nope_head_dim = cfg.qk_rope_head_dim = 32;
    cfg.q_lora_rank = 64;
    cfg.kv_lora_rank = 64;
    cfg.o_groups = 2;
    cfg.o_lora_rank = 128;
    cfg.vha_rank = 4;
    cfg.hybrid_mla_num_attention_heads = cfg.hybrid_mla_num_key_value_heads = 4;
    cfg.hybrid_mla_q_lora_rank = cfg.hybrid_mla_kv_lora_rank = 64;
    cfg.hybrid_mla_qk_nope_head_dim = cfg.hybrid_mla_qk_rope_head_dim = 32;
    cfg.hybrid_mla_v_head_dim = 32;
    cfg.index_n_heads = 4;
    cfg.index_head_dim = 64;
    cfg.index_topk = 4;
    cfg.sliding_window = 12;
    cfg.moe_latent_size = cfg.moe_intermediate_size = 64;
    cfg.n_routed_experts = 4;
    cfg.num_experts_per_tok = 2;
    cfg.dspark_num_stages = 0;

    if (decode_bank) {
        cfg.moe_latent_size = decode_bank->in_dim;
        cfg.moe_intermediate_size = decode_bank->out_dim;
        cfg.n_routed_experts = decode_bank->num_experts;
        cfg.num_experts_per_tok = 10;
    }

    Ernie55Model model(cfg, false);
    std::mt19937 rng(8101u);
    const int d = cfg.hidden_size;
    const int m = cfg.mhc_proj_dim();
    const auto rand_arr = [&](const mx::Shape& shape, mx::Dtype dtype = mx::bfloat16) {
        size_t count = 1;
        for (int dim : shape) count *= static_cast<size_t>(dim);
        std::vector<float> vals(count);
        for (float& v : vals) v = (static_cast<int>(rng() % 1025) - 512) * (0.11f / 512.0f);
        return mx::astype(Array(vals.data(), shape, mx::float32), dtype);
    };
    const auto load = [&](std::string key, const mx::Shape& shape, mx::Dtype dtype = mx::bfloat16) {
        model.load_tensor(std::move(key), rand_arr(shape, dtype));
    };
    const auto norm = [&](std::string key, int dim) {
        model.load_tensor(std::move(key), mx::ones({dim}, mx::bfloat16));
    };
    const auto fp8 = [&](std::string key, int out, int in) {
        std::vector<uint8_t> vals(static_cast<size_t>(out) * static_cast<size_t>(in));
        const std::array<uint8_t, 8> codes = {0x14, 0x18, 0x20, 0x22, 0x94, 0x98, 0xA0, 0xA2};
        for (uint8_t& v : vals) v = codes[rng() % codes.size()];
        model.load_tensor(key + "_scale_inv", mx::full({(out + 127) / 128, (in + 127) / 128}, 0.3f));
        model.load_tensor(std::move(key), Array(vals.data(), {out, in}, mx::uint8));
    };

    load("model.embed_tokens.weight", {cfg.vocab_size, d});
    load("lm_head.weight", {cfg.vocab_size, d});
    load("model.mhc_contract.hc_head_fn", {cfg.mhc_flat_dim(), cfg.hc_mult}, mx::float32);
    load("model.mhc_contract.hc_head_base", {cfg.hc_mult}, mx::float32);
    model.load_tensor("model.mhc_contract.hc_head_scale", Array({0.8f}));
    norm("model.norm.weight", d);
    model.load_tensor("model.lm_head.multimax_ranges",
                      mx::astype(Array({0.1f, 0.25f, 0.3f, 0.0f}), mx::bfloat16));
    model.load_tensor("model.lm_head.multimax_ts",
                      mx::astype(Array({-0.13f, 0.28f, -0.10f, -0.03f}), mx::bfloat16));

    for (int layer = 0; layer < cfg.num_hidden_layers; ++layer) {
        const std::string prefix = "model.layers." + std::to_string(layer) + ".";
        const auto attn = prefix + "self_attn.";
        const auto core = attn + "core_attention.";
        for (const std::string_view branch :
             {"self_attention_hyper_connection.", "mlp_hyper_connection."}) {
            const auto mix = prefix + std::string(branch);
            load(mix + "mapping_proj.weight", {cfg.mhc_flat_dim(), m}, mx::float32);
            load(mix + "bias", {m}, mx::float32);
            for (const char* alpha : {"alpha_pre", "alpha_post", "alpha_res"}) {
                model.load_tensor(mix + alpha, Array({1.0f}));
            }
        }
        norm(prefix + "input_layernorm.weight", d);
        norm(prefix + "post_attention_layernorm.weight", d);
        load(attn + "vha_postmix_U", {4, 4});
        load(attn + "vha_postmix_V", {4, 4});
        load(attn + "linear_q_down_proj.weight", {64, d});
        norm(attn + "q_layernorm.weight", 64);
        fp8(attn + "linear_q_up_proj.weight", 256, 64);
        load(attn + "linear_kv_proj.weight", {64, d});
        norm(attn + "kv_layernorm.weight", 64);
        load(core + "attn_sink", {4}, mx::float32);
        load(core + "compressor.ape", {128, 64}, mx::float32);
        load(core + "compressor.linear_wkv.weight", {64, d});
        load(core + "compressor.linear_wgate.weight", {64, d});
        norm(core + "compressor.norm.weight", 64);
        fp8(attn + "linear_o_group_proj", 256, 128);
        load(attn + "gate_proj.weight", {256, 64});
        load(attn + "o_proj.weight", {d, 256});
        if (cfg.is_moe_layer(layer)) {
            const auto moe = prefix + "block_sparse_moe.";
            load(moe + "gate.weight", {cfg.n_routed_experts, d});
            load(moe + "gate.weight_1", {cfg.n_routed_experts, d});
            load(moe + "e_score_correction_bias", {cfg.n_routed_experts}, mx::float32);
            if (decode_bank) {
                model.load_tensor(moe + "gate.routed_scaling_factor_param",
                                  mx::ones({cfg.n_routed_experts}, mx::float32));
            } else {
                model.load_tensor(moe + "gate.routed_scaling_factor_param",
                                  Array({1.0f, 1.7f, 2.1f, 3.0f}));
            }
            load(moe + "fc1_latent_proj.weight", {cfg.moe_latent_size, d});
            load(moe + "fc2_latent_proj.weight", {d, cfg.moe_latent_size});
            norm(moe + "latent_norm.weight", cfg.moe_latent_size);
            load(moe + "shared_experts.w1.weight", {64, d});
            load(moe + "shared_experts.w2.weight", {d, 64});
            load(moe + "shared_experts.w3.weight", {64, d});
            for (int projection = 0; projection < 3; ++projection) {
                if (decode_bank) {
                    model.load_expert_bank(layer, projection, decode_bank->packed, decode_bank->scales);
                } else {
                    std::vector<uint32_t> packed(4 * 64 * 8);
                    for (auto& word : packed) word = rng();
                    const auto scales = mx::full({4, 64, 2}, Array(uint8_t{122}), mx::uint8);
                    model.load_expert_bank(layer, projection, Array(packed.data(), {4, 64, 8}), scales);
                }
            }
        } else {
            fp8(prefix + "mlp.gate_proj.weight", 128, d);
            load(prefix + "mlp.up_proj.weight", {128, d});
            load(prefix + "mlp.down_proj.weight", {d, 128});
        }
    }
    model.finish_weights();
    return model;
}

void test_latent_moe_mxfp4_load_prewarm() {
    if (mx::default_device() != mx::Device::gpu) return;

    pipeline_counter::install();
    auto packed = mx::full({512, 2048, 256}, Array(0x11111111u), mx::uint32);
    auto scales = mx::full({512, 2048, 64}, Array(uint8_t{122}), mx::uint8);
    mx::eval(packed, scales);
    const auto bank = Mxfp4ExpertBank3D::make(packed, scales);
    (void)pipeline_counter::take();

    const auto counters = [] {
        return std::array{latent_moe_weighted_sum_dispatches, latent_moe_wsum_bf16_dispatches,
                          latent_moe_wsum_rms_norm_dispatches};
    };
    const auto before = counters();
    auto model = make_tiny_ernie55_model_for_readout_test(2500, &bank);
    check(counters() == before, "finish_weights must restore the latent MoE dispatch counters");
    const auto built = pipeline_counter::take();
    const auto has_pipeline = [&](std::string_view name) {
        return std::ranges::any_of(built, [&](const auto& kernel) { return kernel.find(name) != std::string::npos; });
    };
    check(has_pipeline("vf_dsv41_moe_expert_union_compact") &&
          has_pipeline("vf_ernie55_moe_w13_mxfp4_union_compact") &&
          has_pipeline("vf_dsv41_moe_w2_mxfp4_union_compact"),
          "finish_weights must build all compact MXFP4 MoE pipelines");

    const auto& w = std::get<LatentMoeWeights>(model.layers.back().mlp);
    for (int run = 0; run < 2; ++run) {
        for (int rows : {1, 2, 8, 16, 129, 160, 204}) {
            const bool exact = rows != 1;
            auto z = mx::zeros({rows, 2048}, mx::bfloat16);
            auto ids = mx::zeros({rows, 10}, mx::uint32);
            auto weights = mx::ones({rows, 10}, mx::float32);
            mx::eval(z, ids, weights);
            (void)pipeline_counter::take();
            std::optional<Array> inverse;
            auto routes = project_latent_moe_routes(z, ids, w, model.config, exact, inverse);
            check(!inverse, "prewarmed MXFP4 MoE must preserve route order");
            mx::eval(latent_moe_reduce_bf16(std::move(routes), weights, w, model.config));
            mx::synchronize();
            for (const auto& kernel : pipeline_counter::take()) {
                throw std::runtime_error("prewarmed MXFP4 MoE rebuilt " + kernel +
                                         " at rows=" + std::to_string(rows));
            }
        }
    }
    check(counters() != before, "MXFP4 MoE execution must record dispatches after prewarm");
    std::cout << "PASS MXFP4 MoE load prewarm counters and pipeline reuse\n";
}

void test_packed_moe_router() {
    if (mx::default_device() != mx::Device::gpu) return;

    Ernie55Config cfg;
    const int e = cfg.n_routed_experts;
    const int d = cfg.hidden_size;
    LatentMoeWeights separate;
    separate.gate = LinearWeight::make_dense(make_bf16({e, d}, 3540, 0.25f));
    separate.gate_1 = LinearWeight::make_dense(make_bf16({e, d}, 3541, 0.25f));
    separate.e_score_correction_bias = make_f32({e}, 3542, 0.1f);
    separate.routed_scaling_factor_param = mx::abs(make_f32({e}, 3543, 1.0f));

    auto packed = separate;
    {
        ScopedEnv pack_off("VESPERFORGE_ERNIE55_PACK_MOE_BANKS", "0");
        packed.pack_router();
        check(packed.packed_gate.out_dim == 0, "router pack control keeps separate weights");
    }
    {
        ScopedEnv pack_on("VESPERFORGE_ERNIE55_PACK_MOE_BANKS", "1");
        packed.pack_router();
    }
    check(packed.packed_gate.out_dim == 2 * e &&
          packed.gate.weight.data<uint16_t>() == packed.packed_gate.weight.data<uint16_t>() &&
          packed.gate_1.weight.data<uint16_t>() ==
              packed.packed_gate.weight.data<uint16_t>() + e * d &&
          packed.nbytes() == separate.nbytes(), "router packing replaces equal weight bytes");

    for (int m : {1, 2, 4, 8, 16, 64, 1023, 1024, 2048, 4096}) {
        auto clean = make_bf16({m, d}, 3544 + m, 0.25f);
        const std::vector<float> poison = {std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
        auto toxic = mx::slice_update(clean,
            mx::astype(Array(poison.data(), {1, 3}, mx::float32), mx::bfloat16),
            {0, 0}, {1, 3});
        for (bool exact : {true, false}) {
            if (exact && m > 64) continue;
            for (bool raw : {true, false}) {
                const auto before = ernie55_moe_packed_gate_calls.load();
                auto ref = ernie55_moe_route(toxic, separate, cfg, exact, raw);
                auto got = ernie55_moe_route(toxic, packed, cfg, exact, raw);
                const bool fused = !exact && m >= 1024 && mx::metal::is_nax_available() &&
                    mx::config::get("MLX_ENABLE_TF32", 1);
                check(ernie55_moe_packed_gate_calls.load() == before + fused,
                      "MoE router selects the packed prefill projection");
                check(bits_equal(got.expert_ids, ref.expert_ids) &&
                      bits_equal(got.weights, ref.weights) &&
                      bits_equal(got.raw_scores, ref.raw_scores),
                      "packed router preserves ids, weights and raw scores bitwise");
                if (m > 1) {
                    auto healthy = ernie55_moe_route(clean, packed, cfg, exact, raw);
                    check(bits_equal(slice_rows(got.expert_ids, 1, m),
                                     slice_rows(healthy.expert_ids, 1, m)) &&
                          bits_equal(slice_rows(got.weights, 1, m),
                                     slice_rows(healthy.weights, 1, m)),
                          "packed router isolates non-finite input across rows");
                }
            }
        }
    }
}

void test_stacked_o_dequant_and_prefill_readout_pruning() {
    if (mx::default_device() != mx::Device::gpu) {
        return;
    }

    // Helper: slice a 1D flat buffer at exactly 4-byte offset (offset() == 4u && byte_addr % 16 == 4).
    auto make_4b_sliced_1d = [](const Array& src, const mx::Shape& shape) -> Array {
        Array c = mx::contiguous(src);
        mx::eval(c);
        const int elem_bytes = static_cast<int>(c.itemsize());
        check(4 % elem_bytes == 0, "4B slice helper requires itemsize dividing 4");
        const int pad = 4 / elem_bytes;
        const int n = static_cast<int>(c.size());
        Array flat = mx::reshape(c, {n});
        Array backed = mx::concatenate({mx::zeros({pad}, c.dtype()), flat}, 0);
        mx::eval(backed);
        Array sliced = mx::slice(backed, {pad}, {pad + n});
        Array reshaped = mx::reshape(sliced, shape);
        mx::eval(reshaped);
        check(reshaped.offset() == 4u, "4B 1D slice must have offset() == 4u");
        const uintptr_t addr = reinterpret_cast<uintptr_t>(reshaped.data<uint8_t>());
        check((addr % 16u) == 4u, "4B 1D slice must have byte_addr % 16 == 4");
        return reshaped;
    };

    // 1. True 4B 1D slice (offset==4u && %16==4) 0-ULP parity on grouped_o_proj_3d.
    {
        constexpr int o_groups = 4;
        constexpr int g_out = 256;
        constexpr int g_in = 256;
        constexpr int seq = 24;
        const int total_out = o_groups * g_out;

        const Array w_raw = make_fp8_bytes({total_out, g_in}, 9801u);
        const Array s_raw = make_fp8_scales({total_out / 128, g_in / 128}, 9802u, 0.02f);
        const Array x_raw = make_bf16({seq, o_groups, g_in}, 9803u, 0.6f);

        const Array w_4b = make_4b_sliced_1d(w_raw, {total_out, g_in});
        const Array s_4b = make_4b_sliced_1d(s_raw, {total_out / 128, g_in / 128});
        const Array x_4b = make_4b_sliced_1d(x_raw, {seq, o_groups, g_in});

        const LinearWeight stacked = LinearWeight::make_fp8_block(w_4b, s_4b);
        std::vector<LinearWeight> groups;
        groups.reserve(o_groups);
        for (int g = 0; g < o_groups; ++g) {
            groups.push_back(vf::bailing::fp8_part_view(stacked, g * g_out, (g + 1) * g_out));
        }

        Array ref(0.0f);
        {
            ScopedEnv off("VESPERFORGE_ERNIE55_STACKED_O_DEQUANT", "0");
            const uint64_t d0 = ernie55_stacked_o_dequant_dispatches();
            ref = detail::grouped_o_proj_3d(x_4b, stacked, groups, o_groups, g_out, g_in, false);
            mx::eval(ref);
            check(ernie55_stacked_o_dequant_dispatches() == d0,
                  "ENV=0 must not dispatch stacked o_proj FP8 dequant");
        }
        Array got(0.0f);
        {
            ScopedEnv on("VESPERFORGE_ERNIE55_STACKED_O_DEQUANT", "1");
            const uint64_t d0 = ernie55_stacked_o_dequant_dispatches();
            got = detail::grouped_o_proj_3d(x_4b, stacked, groups, o_groups, g_out, g_in, false);
            mx::eval(got);
            check(ernie55_stacked_o_dequant_dispatches() == d0 + 1,
                  "ENV=1 must dispatch stacked o_proj FP8 dequant");
        }
        check(memcmp_equal(got, ref),
              "stacked o_proj FP8 dequant 4B-sliced 0-ULP parity failed");
    }

    // 2. Row & group isolation with qNaN / +-Inf / -0.0f / subnormal.
    {
        constexpr int o_groups = 4;
        constexpr int g_out = 256;
        constexpr int g_in = 256;
        constexpr int seq = 20;
        const int total_out = o_groups * g_out;

        const Array w_u8 = make_fp8_bytes({total_out, g_in}, 9811u);
        const Array scales = make_fp8_scales({total_out / 128, g_in / 128}, 9812u, 0.02f);
        mx::eval(w_u8, scales);
        const LinearWeight stacked = LinearWeight::make_fp8_block(w_u8, scales);
        std::vector<LinearWeight> groups;
        groups.reserve(o_groups);
        for (int g = 0; g < o_groups; ++g) {
            groups.push_back(vf::bailing::fp8_part_view(stacked, g * g_out, (g + 1) * g_out));
        }

        const float qnan = std::bit_cast<float>(0x7fc01234u);
        const float pos_inf = std::bit_cast<float>(0x7f800000u);
        const float neg_inf = std::bit_cast<float>(0xff800000u);
        const float subnorm = std::bit_cast<float>(0x00010000u);
        const int row_elems = o_groups * g_in;

        std::vector<uint16_t> clean_u16(static_cast<size_t>(seq) * row_elems);
        for (size_t i = 0; i < clean_u16.size(); ++i) {
            const float v = 0.0625f * static_cast<float>(static_cast<int>(i % 11) - 5);
            clean_u16[i] = static_cast<uint16_t>(std::bit_cast<uint32_t>(v) >> 16);
        }
        std::vector<uint16_t> poison_u16 = clean_u16;
        const auto put = [&](int r, int g, int k, float v) {
            poison_u16[static_cast<size_t>(r) * row_elems + static_cast<size_t>(g) * g_in + k] =
                static_cast<uint16_t>(std::bit_cast<uint32_t>(v) >> 16);
        };
        // Poison only group 1 on rows 2, 5, 9, 13, 17 with special values.
        put(2, 1, 0, qnan);
        put(5, 1, 3, pos_inf);
        put(9, 1, 7, neg_inf);
        put(13, 1, 11, -0.0f);
        put(17, 1, 15, subnorm);

        const Array x_clean = mx::view(Array(clean_u16.data(), {seq, o_groups, g_in}, mx::uint16), mx::bfloat16);
        const Array x_poison = mx::view(Array(poison_u16.data(), {seq, o_groups, g_in}, mx::uint16), mx::bfloat16);
        mx::eval(x_clean, x_poison);

        Array y_clean_on(0.0f), y_poison_on(0.0f), y_poison_off(0.0f);
        {
            ScopedEnv on("VESPERFORGE_ERNIE55_STACKED_O_DEQUANT", "1");
            y_clean_on = detail::grouped_o_proj_3d(x_clean, stacked, groups, o_groups, g_out, g_in, false);
            y_poison_on = detail::grouped_o_proj_3d(x_poison, stacked, groups, o_groups, g_out, g_in, false);
            mx::eval(y_clean_on, y_poison_on);
        }
        {
            ScopedEnv off("VESPERFORGE_ERNIE55_STACKED_O_DEQUANT", "0");
            y_poison_off = detail::grouped_o_proj_3d(x_poison, stacked, groups, o_groups, g_out, g_in, false);
            mx::eval(y_poison_off);
        }
        check(memcmp_equal(y_poison_on, y_poison_off),
              "stacked o_proj FP8 dequant special-value parity failed");

        // Verify group 0, 2, 3 are uncontaminated even on poisoned rows, and non-poisoned rows are uncontaminated everywhere.
        for (int r = 0; r < seq; ++r) {
            if (r == 2 || r == 5 || r == 9 || r == 13 || r == 17) {
                for (int g : {0, 2, 3}) {
                    Array cg = mx::slice(y_clean_on, {r, g * g_out}, {r + 1, (g + 1) * g_out});
                    Array pg = mx::slice(y_poison_on, {r, g * g_out}, {r + 1, (g + 1) * g_out});
                    check(memcmp_equal(cg, pg),
                          "stacked o_proj FP8 dequant must isolate qNaN/Inf across groups");
                }
            } else {
                check(memcmp_equal(slice_rows(y_clean_on, r, r + 1),
                                   slice_rows(y_poison_on, r, r + 1)),
                      "stacked o_proj FP8 dequant must isolate qNaN/Inf across rows");
            }
        }
    }

    // 3. Fallbacks (!stacked, g_out%128!=0, CPU), prewarm numel>=8 zero counter leak, and W=4 cohort readout pruning.
    {
        // Fallback: g_out % 128 != 0 and !stacked and CPU.
        {
            const Array x16 = make_bf16({16, 2, 128}, 9821u, 0.5f);
            const Array w_bad = make_fp8_bytes({2 * 192, 128}, 9822u);
            const Array s_bad = make_fp8_scales({(2 * 192 + 127) / 128, 1}, 9823u, 0.02f);
            GroupedLinearWeight gw_bad;
            gw_bad.num_groups = 2;
            gw_bad.group_out_dim = 192;
            gw_bad.group_in_dim = 128;
            gw_bad.stacked = LinearWeight::make_fp8_block(w_bad, s_bad);
            for (int g = 0; g < 2; ++g) {
                gw_bad.groups.push_back(LinearWeight::make_fp8_block(
                    make_fp8_bytes({192, 128}, 9824u + static_cast<uint32_t>(g)),
                    make_fp8_scales({2, 1}, 9826u + static_cast<uint32_t>(g), 0.02f)));
            }
            const uint64_t d0 = ernie55_stacked_o_dequant_dispatches();
            Array out_bad = grouped_wo_a_project(x16, gw_bad, false, mx::bfloat16);
            mx::eval(out_bad);
            check(ernie55_stacked_o_dequant_dispatches() == d0,
                  "g_out % 128 != 0 must not dispatch stacked o_proj FP8 dequant");

            GroupedLinearWeight gw_dense;
            gw_dense.num_groups = 2;
            gw_dense.group_out_dim = 128;
            gw_dense.group_in_dim = 128;
            gw_dense.stacked = LinearWeight::make_dense(make_bf16({256, 128}, 9828u, 0.2f));
            for (int g = 0; g < 2; ++g) {
                gw_dense.groups.push_back(LinearWeight::make_dense(
                    make_bf16({128, 128}, 9829u + static_cast<uint32_t>(g), 0.2f)));
            }
            Array out_dense = grouped_wo_a_project(x16, gw_dense, false, mx::bfloat16);
            mx::eval(out_dense);
            check(ernie55_stacked_o_dequant_dispatches() == d0,
                  "non-FP8 stacked weight must not dispatch stacked o_proj FP8 dequant");

            // CPU device fallback.
            const Array w_cpu = make_fp8_bytes({256, 128}, 9831u);
            const Array s_cpu = make_fp8_scales({2, 1}, 9832u, 0.02f);
            LinearWeight st_cpu = LinearWeight::make_fp8_block(w_cpu, s_cpu);
            std::vector<LinearWeight> gr_cpu;
            for (int g = 0; g < 2; ++g) gr_cpu.push_back(vf::bailing::fp8_part_view(st_cpu, g * 128, (g + 1) * 128));
            const mx::Device prev_dev = mx::default_device();
            mx::set_default_device(mx::Device::cpu);
            Array out_cpu = detail::grouped_o_proj_3d(x16, st_cpu, gr_cpu, 2, 128, 128, false);
            mx::set_default_device(prev_dev);
            check(out_cpu.ndim() == 0 && ernie55_stacked_o_dequant_dispatches() == d0,
                  "CPU device must fall back with +0 stacked o_proj dispatches");
        }

        // Prewarm numel>=8 zero counter leak + W=4 heterogeneous cohort readout pruning.
        const uint64_t d_before_load = ernie55_stacked_o_dequant_dispatches();
        Ernie55Model model = make_tiny_ernie55_model_for_readout_test(2500);
        check(ernie55_stacked_o_dequant_dispatches() == d_before_load,
              "finish_weights prewarm must not leak stacked_o_dequant dispatch counter");

        auto make_tokens = [](int len, int seed) {
            std::vector<int32_t> toks(static_cast<size_t>(len));
            for (int i = 0; i < len; ++i) toks[static_cast<size_t>(i)] = (seed + i * 7) % 96;
            return toks;
        };
        const std::vector<int32_t> t0 = make_tokens(512, 3);
        const std::vector<int32_t> t1 = make_tokens(1536, 11);
        const std::vector<int32_t> t2 = make_tokens(1024, 23);
        const std::vector<int32_t> t3 = make_tokens(2048, 37);

        for (bool exact_prefill : {false, true}) {
            Ernie55Session s0_off(model), s1_off(model), s2_off(model), s3_off(model);
            Ernie55Session s0_on(model), s1_on(model), s2_on(model), s3_on(model);
            const std::array<PrefillLane, 4> lanes_off{{
                {&s0_off, t0, true},
                {&s1_off, t1, true},
                {&s2_off, t2, true},
                {&s3_off, t3, true},
            }};
            const std::array<PrefillLane, 4> lanes_on{{
                {&s0_on, t0, true},
                {&s1_on, t1, true},
                {&s2_on, t2, true},
                {&s3_on, t3, true},
            }};

            Array logits_off(0.0f);
            uint64_t lm_off = 0;
            {
                ScopedEnv off("VESPERFORGE_ERNIE55_PRUNE_PREFILL_READOUT", "0");
                const uint64_t l0 = ernie55_prefill_lm_head_dispatches();
                logits_off = forward_prefill_cohort(model, lanes_off, vf::precision::exact, false, exact_prefill);
                mx::eval(logits_off);
                lm_off = ernie55_prefill_lm_head_dispatches() - l0;
            }
            Array logits_on(0.0f);
            uint64_t lm_on = 0;
            uint64_t pruned_rows = 0;
            {
                ScopedEnv on("VESPERFORGE_ERNIE55_PRUNE_PREFILL_READOUT", "1");
                const uint64_t l0 = ernie55_prefill_lm_head_dispatches();
                const uint64_t p0 = ernie55_prefill_readout_pruned_rows();
                logits_on = forward_prefill_cohort(model, lanes_on, vf::precision::exact, false, exact_prefill);
                mx::eval(logits_on);
                lm_on = ernie55_prefill_lm_head_dispatches() - l0;
                pruned_rows = ernie55_prefill_readout_pruned_rows() - p0;
            }
            check(memcmp_equal(logits_on, logits_off),
                  "W=4 heterogeneous prefill readout pruning must be 0-ULP bit-identical");
            check(s0_on.position() == 512 && s1_on.position() == 1536 &&
                  s2_on.position() == 1024 && s3_on.position() == 2048,
                  "W=4 heterogeneous prefill must advance all session positions");
            check(lm_off == 8u && lm_on == 4u && pruned_rows == 16u,
                  "W=4 heterogeneous prefill must skip lm_head on all 4 intermediate chunks and prune 16 rows");
        }

        // All want_readout=false must skip lm_head on every chunk (0 dispatches).
        {
            Ernie55Session s0(model), s1(model), s2(model), s3(model);
            const std::array<PrefillLane, 4> lanes{{
                {&s0, t0, false},
                {&s1, t1, false},
                {&s2, t2, false},
                {&s3, t3, false},
            }};
            ScopedEnv on("VESPERFORGE_ERNIE55_PRUNE_PREFILL_READOUT", "1");
            const uint64_t l0 = ernie55_prefill_lm_head_dispatches();
            Array out = forward_prefill_cohort(model, lanes, vf::precision::exact, false, false);
            mx::eval(out);
            check(out.shape(0) == 0 && ernie55_prefill_lm_head_dispatches() == l0,
                  "want_readout=false cohort must dispatch 0 lm_head evaluations");
        }
    }

    // 4. Full production size peak memory hard assertion: peak_on + 60 MiB <= peak_off.
    {
        constexpr int o_groups = 8;
        constexpr int g_out = 1024;
        constexpr int g_in = 4096;
        constexpr int seq = 1024;
        const int total_out = o_groups * g_out;

        const Array w_u8 = make_fp8_bytes({total_out, g_in}, 9851u);
        const Array scales = make_fp8_scales({total_out / 128, g_in / 128}, 9852u, 0.02f);
        const Array x = make_bf16({seq, o_groups, g_in}, 9853u, 0.5f);
        mx::eval(w_u8, scales, x);
        const LinearWeight stacked = LinearWeight::make_fp8_block(w_u8, scales);
        std::vector<LinearWeight> groups;
        groups.reserve(o_groups);
        for (int g = 0; g < o_groups; ++g) {
            groups.push_back(vf::bailing::fp8_part_view(stacked, g * g_out, (g + 1) * g_out));
        }
        for (auto& g : groups) mx::eval(g.weight, g.scales);
        mx::synchronize();

        auto measure_peak = [&](const char* env_val) -> size_t {
            ScopedEnv env("VESPERFORGE_ERNIE55_STACKED_O_DEQUANT", env_val);
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            {
                Array out = detail::grouped_o_proj_3d(x, stacked, groups, o_groups, g_out, g_in, false);
                mx::eval(out);
                mx::synchronize();
            }
            const size_t peak = mx::get_peak_memory();
            mx::clear_cache();
            return peak;
        };

        const size_t peak_off = measure_peak("0");
        const size_t peak_on = measure_peak("1");
        check(peak_on + 60u * 1024u * 1024u <= peak_off,
              "stacked o_proj FP8 dequant must reduce full-size peak memory by at least 60 MiB");
    }

    std::cout << "PASS stacked o_proj FP8 dequant (-64 MiB Peak) and prefill readout pruning mechanical gates\n";
}

void test_mhc_post_branch_prefill_bm8() {
    if (mx::default_device() != mx::Device::gpu) {
        return;
    }

    auto make_4b_sliced_1d = [](const Array& src, const mx::Shape& shape) -> Array {
        Array c = mx::contiguous(src);
        mx::eval(c);
        const int elem_bytes = static_cast<int>(c.itemsize());
        check(4 % elem_bytes == 0, "4B slice helper requires itemsize dividing 4");
        const int pad = 4 / elem_bytes;
        const int n = static_cast<int>(c.size());
        Array flat = mx::reshape(c, {n});
        Array backed = mx::concatenate({mx::zeros({pad}, c.dtype()), flat}, 0);
        mx::eval(backed);
        Array sliced = mx::slice(backed, {pad}, {pad + n});
        Array reshaped = mx::reshape(sliced, shape);
        mx::eval(reshaped);
        check(reshaped.offset() == 4u, "4B 1D slice must have offset() == 4u");
        const uintptr_t addr = reinterpret_cast<uintptr_t>(reshaped.data<uint8_t>());
        check((addr % 16u) == 4u, "4B 1D slice must have byte_addr % 16 == 4");
        return reshaped;
    };

    auto make_mhc_weights = [](int d, uint32_t seed) -> MhcWeights {
        MhcWeights w;
        w.mapping_proj = make_f32({4 * d, 24}, seed, 0.05f);
        w.alpha_pre = Array({0.7f}, {1}, mx::float32);
        w.alpha_post = Array({1.1f}, {1}, mx::float32);
        w.alpha_res = Array({0.9f}, {1}, mx::float32);
        w.bias = make_f32({24}, seed + 1u, 0.3f);
        std::vector<Array> ev;
        w.pretranspose(ev);
        w.bias_f32 = mhc_coefficients(w);
        ev.push_back(*w.bias_f32);
        mx::eval(ev);
        return w;
    };

    auto check_pb_equal = [](const MhcPostBranch& a, const MhcPostBranch& b, const char* msg) {
        check(memcmp_equal(a.x, b.x), msg);
        check(memcmp_equal(a.branch.input, b.branch.input), msg);
        check(memcmp_equal(a.branch.post, b.branch.post), msg);
        check(memcmp_equal(a.branch.comb, b.branch.comb), msg);
    };

    // 1. Boundary row counts (N=16, 17, 2048, 4096) at production D=4096, HAS_Y1=0/1, strict 0-ULP.
    {
        Ernie55Config cfg;
        cfg.hidden_size = 4096;
        cfg.hc_mult = 4;
        cfg.hc_sinkhorn_iters = 20;
        cfg.hc_eps = 1e-6f;
        cfg.rms_norm_eps = 1e-6f;

        const MhcWeights w = make_mhc_weights(4096, 9901u);
        const Array nw = make_bf16({4096}, 9903u, 0.8f);
        mx::eval(nw);
        check(mhc_coefficients(w).size() >= 8u && mhc_row_params(cfg).size() >= 8u,
              "all mhc_post_branch parameter slots must have size() >= 8 for device binding");

        for (const int n : {16, 17, 2048, 4096}) {
            const Array x = make_bf16({n, 4, 4096}, 9910u + static_cast<uint32_t>(n), 0.5f);
            const Array y0 = make_bf16({n, 4096}, 9920u + static_cast<uint32_t>(n), 0.4f);
            const Array y1 = make_bf16({n, 4096}, 9930u + static_cast<uint32_t>(n), 0.4f);
            const Array post_in = make_f32({n, 4}, 9940u + static_cast<uint32_t>(n), 0.8f);
            const Array comb_in = make_f32({n, 4, 4}, 9950u + static_cast<uint32_t>(n), 0.3f);
            mx::eval(x, y0, y1, post_in, comb_in);

            for (const bool has_y1 : {false, true}) {
                const std::optional<Array> opt_y1 = has_y1 ? std::optional<Array>(y1) : std::nullopt;
                MhcPostBranch ref{Array(0.0f), {Array(0.0f), Array(0.0f), Array(0.0f)}};
                {
                    ScopedEnv off("VESPERFORGE_ERNIE55_MHC_CHAIN", "0");
                    const uint64_t d0 = mhc_post_branch_prefill_bm8_dispatches;
                    ref = mhc_post_branch(x, y0, opt_y1, post_in, comb_in, w, nw, cfg, false);
                    mx::eval(ref.x, ref.branch.input, ref.branch.post, ref.branch.comb);
                    check(mhc_post_branch_prefill_bm8_dispatches == d0,
                          "VESPERFORGE_ERNIE55_MHC_CHAIN=0 must not dispatch chained kernel");
                }
                MhcPostBranch got{Array(0.0f), {Array(0.0f), Array(0.0f), Array(0.0f)}};
                {
                    ScopedEnv on("VESPERFORGE_ERNIE55_MHC_CHAIN", "1");
                    const uint64_t d0 = mhc_post_branch_prefill_bm8_dispatches;
                    got = mhc_post_branch(x, y0, opt_y1, post_in, comb_in, w, nw, cfg, false);
                    mx::eval(got.x, got.branch.input, got.branch.post, got.branch.comb);
                    check(mhc_post_branch_prefill_bm8_dispatches == d0 + 1u,
                          "chained mhc_post_branch must dispatch once");
                }
                check_pb_equal(got, ref, "mhc_post_branch_prefill_bm8 0-ULP parity failed");
            }
        }
    }

    // 2. True 1D 4B slice (offset==4u && %16==4) on all tensor slots, HAS_Y1=0/1.
    {
        Ernie55Config cfg;
        cfg.hidden_size = 128;
        cfg.hc_mult = 4;
        cfg.hc_sinkhorn_iters = 20;
        cfg.hc_eps = 1e-6f;
        cfg.rms_norm_eps = 1e-6f;
        const int n = 19;

        MhcWeights w = make_mhc_weights(128, 9961u);
        w.mapping_proj_t = make_4b_sliced_1d(*w.mapping_proj_t, {24, 512});
        const Array nw = make_4b_sliced_1d(make_bf16({128}, 9963u, 0.8f), {128});
        const Array x = make_4b_sliced_1d(make_bf16({n, 4, 128}, 9964u, 0.5f), {n, 4, 128});
        const Array y0 = make_4b_sliced_1d(make_bf16({n, 128}, 9965u, 0.4f), {n, 128});
        const Array y1 = make_4b_sliced_1d(make_bf16({n, 128}, 9966u, 0.4f), {n, 128});
        const Array post_in = make_4b_sliced_1d(make_f32({n, 4}, 9967u, 0.8f), {n, 4});
        const Array comb_in = make_4b_sliced_1d(make_f32({n, 4, 4}, 9968u, 0.3f), {n, 4, 4});

        for (const bool has_y1 : {false, true}) {
            const std::optional<Array> opt_y1 = has_y1 ? std::optional<Array>(y1) : std::nullopt;
            MhcPostBranch ref{Array(0.0f), {Array(0.0f), Array(0.0f), Array(0.0f)}};
            {
                ScopedEnv off("VESPERFORGE_ERNIE55_MHC_CHAIN", "0");
                ref = mhc_post_branch(x, y0, opt_y1, post_in, comb_in, w, nw, cfg, false);
                mx::eval(ref.x, ref.branch.input, ref.branch.post, ref.branch.comb);
            }
            const uint64_t d0 = mhc_post_branch_prefill_bm8_dispatches;
            auto got = mhc_post_branch(x, y0, opt_y1, post_in, comb_in, w, nw, cfg, false);
            mx::eval(got.x, got.branch.input, got.branch.post, got.branch.comb);
            check(mhc_post_branch_prefill_bm8_dispatches == d0 + 1u,
                  "4B-sliced mhc_post_branch must dispatch");
            check_pb_equal(got, ref, "mhc_post_branch 4B-sliced 0-ULP parity failed");
        }
    }

    // 3. Cross-row qNaN / +-Inf / -0.0f isolation inside BM=8 tiles (HAS_Y1=0/1).
    {
        Ernie55Config cfg;
        cfg.hidden_size = 128;
        cfg.hc_mult = 4;
        cfg.hc_sinkhorn_iters = 20;
        cfg.hc_eps = 1e-6f;
        cfg.rms_norm_eps = 1e-6f;
        const int n = 19;
        const MhcWeights w = make_mhc_weights(128, 9971u);
        const Array nw = make_bf16({128}, 9973u, 0.8f);
        const Array post_in = make_f32({n, 4}, 9974u, 0.8f);
        const Array comb_in = make_f32({n, 4, 4}, 9975u, 0.3f);

        const float qnan = std::bit_cast<float>(0x7fc01234u);
        const float pos_inf = std::bit_cast<float>(0x7f800000u);
        const float neg_inf = std::bit_cast<float>(0xff800000u);

        std::vector<uint16_t> clean_x(static_cast<size_t>(n) * 4 * 128);
        std::vector<uint16_t> clean_y0(static_cast<size_t>(n) * 128);
        std::vector<uint16_t> clean_y1(static_cast<size_t>(n) * 128);
        for (size_t i = 0; i < clean_x.size(); ++i) {
            const float v = 0.0625f * static_cast<float>(static_cast<int>(i % 13) - 6);
            clean_x[i] = static_cast<uint16_t>(std::bit_cast<uint32_t>(v) >> 16);
        }
        for (size_t i = 0; i < clean_y0.size(); ++i) {
            const float v0 = 0.0625f * static_cast<float>(static_cast<int>(i % 9) - 4);
            const float v1 = 0.0625f * static_cast<float>(static_cast<int>(i % 7) - 3);
            clean_y0[i] = static_cast<uint16_t>(std::bit_cast<uint32_t>(v0) >> 16);
            clean_y1[i] = static_cast<uint16_t>(std::bit_cast<uint32_t>(v1) >> 16);
        }
        auto poison_x = clean_x;
        auto poison_y0 = clean_y0;
        auto poison_y1 = clean_y1;
        auto put_x = [&](int r, int s, int c, float v) {
            poison_x[(static_cast<size_t>(r) * 4u + static_cast<size_t>(s)) * 128u + c] =
                static_cast<uint16_t>(std::bit_cast<uint32_t>(v) >> 16);
        };
        auto put_y = [](std::vector<uint16_t>& buf, int r, int c, float v) {
            buf[static_cast<size_t>(r) * 128u + c] =
                static_cast<uint16_t>(std::bit_cast<uint32_t>(v) >> 16);
        };
        // Poison rows 1, 5 (tile 0), 9 (tile 1), 17 (tail tile 2) with qNaN, +Inf, -Inf, -0.0f.
        put_x(1, 0, 0, qnan);
        put_x(5, 2, 7, pos_inf);
        put_y(poison_y0, 9, 3, neg_inf);
        for (int s = 0; s < 4; ++s) {
            for (int c = 0; c < 128; ++c) put_x(17, s, c, -0.0f);
        }
        for (int c = 0; c < 128; ++c) {
            put_y(poison_y0, 17, c, -0.0f);
            put_y(poison_y1, 17, c, -0.0f);
        }

        const Array xc = mx::view(Array(clean_x.data(), {n, 4, 128}, mx::uint16), mx::bfloat16);
        const Array xp = mx::view(Array(poison_x.data(), {n, 4, 128}, mx::uint16), mx::bfloat16);
        const Array y0c = mx::view(Array(clean_y0.data(), {n, 128}, mx::uint16), mx::bfloat16);
        const Array y0p = mx::view(Array(poison_y0.data(), {n, 128}, mx::uint16), mx::bfloat16);
        const Array y1c = mx::view(Array(clean_y1.data(), {n, 128}, mx::uint16), mx::bfloat16);
        const Array y1p = mx::view(Array(poison_y1.data(), {n, 128}, mx::uint16), mx::bfloat16);
        mx::eval(xc, xp, y0c, y0p, y1c, y1p, nw, post_in, comb_in);

        for (const bool has_y1 : {false, true}) {
            const std::optional<Array> opt_c = has_y1 ? std::optional<Array>(y1c) : std::nullopt;
            const std::optional<Array> opt_p = has_y1 ? std::optional<Array>(y1p) : std::nullopt;
            auto clean_on = mhc_post_branch(xc, y0c, opt_c, post_in, comb_in, w, nw, cfg, false);
            auto poison_on = mhc_post_branch(xp, y0p, opt_p, post_in, comb_in, w, nw, cfg, false);
            mx::eval(clean_on.x, clean_on.branch.input, clean_on.branch.post, clean_on.branch.comb,
                     poison_on.x, poison_on.branch.input, poison_on.branch.post, poison_on.branch.comb);

            MhcPostBranch poison_off{Array(0.0f), {Array(0.0f), Array(0.0f), Array(0.0f)}};
            {
                ScopedEnv off("VESPERFORGE_ERNIE55_MHC_CHAIN", "0");
                poison_off = mhc_post_branch(xp, y0p, opt_p, post_in, comb_in, w, nw, cfg, false);
                mx::eval(poison_off.x, poison_off.branch.input, poison_off.branch.post, poison_off.branch.comb);
            }
            check_pb_equal(poison_on, poison_off, "mhc_post_branch special-value 0-ULP parity failed");

            for (int r = 0; r < n; ++r) {
                if (r == 1 || r == 5 || r == 9 || r == 17) continue;
                check(memcmp_equal(slice_rows(clean_on.x, r, r + 1), slice_rows(poison_on.x, r, r + 1)),
                      "mhc_post_branch must isolate NaN/Inf/-0.0f across rows in x_out");
                check(memcmp_equal(slice_rows(clean_on.branch.input, r, r + 1),
                                   slice_rows(poison_on.branch.input, r, r + 1)),
                      "mhc_post_branch must isolate NaN/Inf/-0.0f across rows in branch_out");
                check(memcmp_equal(slice_rows(clean_on.branch.post, r, r + 1),
                                   slice_rows(poison_on.branch.post, r, r + 1)),
                      "mhc_post_branch must isolate NaN/Inf/-0.0f across rows in post_out");
                check(memcmp_equal(slice_rows(clean_on.branch.comb, r, r + 1),
                                   slice_rows(poison_on.branch.comb, r, r + 1)),
                      "mhc_post_branch must isolate NaN/Inf/-0.0f across rows in comb_out");
            }
        }
    }

    // 4. Fallbacks: VESPERFORGE_ERNIE55_FUSED_OPS=0, exact_lanes=true, N=15, CPU device.
    {
        Ernie55Config cfg;
        cfg.hidden_size = 128;
        cfg.hc_mult = 4;
        cfg.hc_sinkhorn_iters = 20;
        cfg.hc_eps = 1e-6f;
        cfg.rms_norm_eps = 1e-6f;
        const MhcWeights w = make_mhc_weights(128, 9981u);
        const Array nw = make_bf16({128}, 9983u, 0.8f);
        const Array x16 = make_bf16({16, 4, 128}, 9984u, 0.5f);
        const Array y16 = make_bf16({16, 128}, 9985u, 0.4f);
        const Array p16 = make_f32({16, 4}, 9986u, 0.8f);
        const Array c16 = make_f32({16, 4, 4}, 9987u, 0.3f);
        const Array x15 = make_bf16({15, 4, 128}, 9988u, 0.5f);
        const Array y15 = make_bf16({15, 128}, 9989u, 0.4f);
        const Array p15 = make_f32({15, 4}, 9990u, 0.8f);
        const Array c15 = make_f32({15, 4, 4}, 9991u, 0.3f);
        mx::eval(nw, x16, y16, p16, c16, x15, y15, p15, c15);

        const uint64_t d0 = mhc_post_branch_prefill_bm8_dispatches;
        {
            ScopedEnv off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
            auto r = mhc_post_branch(x16, y16, std::nullopt, p16, c16, w, nw, cfg, false);
            mx::eval(r.x, r.branch.input, r.branch.post, r.branch.comb);
        }
        {
            auto r = mhc_post_branch(x16, y16, std::nullopt, p16, c16, w, nw, cfg, true);
            mx::eval(r.x, r.branch.input, r.branch.post, r.branch.comb);
        }
        {
            auto r = mhc_post_branch(x15, y15, std::nullopt, p15, c15, w, nw, cfg, false);
            mx::eval(r.x, r.branch.input, r.branch.post, r.branch.comb);
        }
        {
            ScopedDevice cpu(mx::Device::cpu);
            auto r = mhc_post_branch(x16, y16, std::nullopt, p16, c16, w, nw, cfg, false);
            mx::eval(r.x, r.branch.input, r.branch.post, r.branch.comb);
        }
        check(mhc_post_branch_prefill_bm8_dispatches == d0,
              "ENV=0 / exact_lanes / N<16 / CPU fallbacks must not dispatch chained mHC kernel");
    }

    // 5. End-to-end production prefill 0-ULP (full_logits=false/true + cohort pruning) and prewarm counter.
    {
        const uint64_t d_before_load = mhc_post_branch_prefill_bm8_dispatches;
        Ernie55Model model = make_tiny_ernie55_model_for_readout_test(2500);
        check(mhc_post_branch_prefill_bm8_dispatches == d_before_load,
              "finish_weights prewarm must not leak mhc_post_branch_prefill_bm8_dispatches");

        std::vector<int32_t> toks(24);
        for (int i = 0; i < 24; ++i) toks[static_cast<size_t>(i)] = (17 + i * 5) % 96;
        const uint64_t expected_sites = static_cast<uint64_t>(2 * model.layers.size() - 1);

        for (const bool full_logits : {false, true}) {
            Ernie55Session s_off(model), s_on(model);
            Array logits_off(0.0f), logits_on(0.0f);
            {
                ScopedEnv off("VESPERFORGE_ERNIE55_MHC_CHAIN", "0");
                const uint64_t d0 = mhc_post_branch_prefill_bm8_dispatches;
                logits_off = forward_prefill(model, s_off, toks, vf::precision::exact, full_logits, false);
                mx::eval(logits_off);
                check(mhc_post_branch_prefill_bm8_dispatches == d0,
                      "prefill with VESPERFORGE_ERNIE55_MHC_CHAIN=0 must dispatch 0 chained kernels");
            }
            {
                ScopedEnv on("VESPERFORGE_ERNIE55_MHC_CHAIN", "1");
                const uint64_t d0 = mhc_post_branch_prefill_bm8_dispatches;
                logits_on = forward_prefill(model, s_on, toks, vf::precision::exact, full_logits, false);
                mx::eval(logits_on);
                check(mhc_post_branch_prefill_bm8_dispatches == d0 + expected_sites,
                      "prefill must dispatch 2*layers - 1 chained mhc_post_branch sites");
            }
            check(memcmp_equal(logits_on, logits_off),
                  "end-to-end prefill with chained mHC must be 0-ULP bit-identical");
        }

        // Cohort prefill with want_readout=false (exercises readout_pruned_empty + defer_last_combine).
        {
            Ernie55Session s0_off(model), s1_off(model), s0_on(model), s1_on(model);
            const std::array<PrefillLane, 2> lanes_off{{{&s0_off, toks, false}, {&s1_off, toks, true}}};
            const std::array<PrefillLane, 2> lanes_on{{{&s0_on, toks, false}, {&s1_on, toks, true}}};
            Array lo_off(0.0f), lo_on(0.0f);
            {
                ScopedEnv off("VESPERFORGE_ERNIE55_MHC_CHAIN", "0");
                lo_off = forward_prefill_cohort(model, lanes_off, vf::precision::exact, false, false);
                mx::eval(lo_off);
            }
            {
                ScopedEnv on("VESPERFORGE_ERNIE55_MHC_CHAIN", "1");
                const uint64_t d0 = mhc_post_branch_prefill_bm8_dispatches;
                lo_on = forward_prefill_cohort(model, lanes_on, vf::precision::exact, false, false);
                mx::eval(lo_on);
                check(mhc_post_branch_prefill_bm8_dispatches == d0 + expected_sites,
                      "cohort prefill must dispatch 2*layers - 1 chained mhc_post_branch sites");
            }
            check(memcmp_equal(lo_on, lo_off),
                  "cohort prefill with chained mHC and readout pruning must be 0-ULP bit-identical");
        }
    }

    std::cout << "PASS mHC chained post_branch_prefill_bm8 0-ULP and end-to-end prefill gates\n";
}

void test_streamed_embedding_bounds() {
    auto model = make_tiny_ernie55_model_for_readout_test(128);
    auto& source = model.streamed_embed;
    source.vocab_size = model.config.vocab_size;
    source.hidden_size = model.config.hidden_size;
    source.bits = 0;
    source.stream_tables = &model;
    source.stream_lookup = [](const void* context, const uint32_t*, size_t count,
                              uint8_t* weights, uint8_t*, uint8_t*) {
        const auto& model = *static_cast<const Ernie55Model*>(context);
        std::fill_n(weights, count * model.config.hidden_size * 2, 0);
        return true;
    };
    for (const int32_t id : {-1, source.vocab_size}) {
        Ernie55Session session(model);
        bool rejected = false;
        const PrefillLane lane{&session, {&id, 1}, true};
        try {
            (void)run_chunk(model, {&lane, 1}, false, true, true);
        } catch (const std::out_of_range& error) {
            rejected = std::string_view(error.what()) == "ERNIE 5.5 token is outside the vocabulary";
        }
        if (!rejected) throw std::runtime_error("invalid ERNIE 5.5 embedding ID was accepted");
    }
    Ernie55Session session(model);
    const int32_t last = source.vocab_size - 1;
    const PrefillLane lane{&session, {&last, 1}, true};
    mx::eval(run_chunk(model, {&lane, 1}, false, true, true));
}

}  // namespace

int main() {
    test_streamed_embedding_bounds();
    test_latent_moe_mxfp4_load_prewarm();
    test_config_validation();
    test_mhc_asymmetric_and_eps();
    test_mhc_contract_dual_mode();
    test_mhc_compute_mixes();
    test_situ_glu_and_dense_mlp();
    test_multimax_real_bf16();
    test_multimax_verify_readout();
    test_latent_moe_mxfp4();
    test_latent_moe_mxfp4_decode();
    test_grouped_wo_a_and_tail_fp8();
    test_fused_spine_and_moe_zero_ulp();
    test_latent_moe_weighted_sum_bits();
    test_latent_moe_weighted_sum_poison_and_peak();
    test_mhc_bf16_rinv_bits_and_guards();
    test_mhc_prefill_bm8_and_post_combine_add2();
    test_grouped_o_proj_3d_wide_16_isolation_and_poison();
    test_latent_moe_wsum_fused_bf16_and_rms_norm();
    test_mhc_decode_proj_and_rinv_sinkhorn();
    test_mhc_branch_and_contract_norm();
    test_moe_route_no_raw_and_fast_sort_mechanical_gates();
    test_packed_moe_router();
    test_stacked_o_dequant_and_prefill_readout_pruning();
    test_mhc_post_branch_prefill_bm8();
    mx::synchronize();
    std::cout << "ALL ERNIE 5.5 CORE BLOCK TESTS PASSED\n";
    return 0;
}
