// ERNIE 5.5 Flash Preview native attention parity suite:
//   - 37L HCA-C128 (16x YaRN interleaved RoPE, FP32 block-128 compressor,
//     127/128/129 and 255/256/257 boundaries, rollback, attn_sink, VHA, inv_rope)
//   - 6L MLA-DSA (interleaved plain RoPE, NeoX+Hadamard Lightning Indexer,
//     top-2048 + near-128 dedup + tie-break + <=2176 bypass, absorbed sparse MLA,
//     softmax_offset sink, VHA, multi-page >16 batches)
//   - W=1 vs W=4 ragged batch independence and 0-ULP parity
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/native_ernie55_attn.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework Foundation -framework Metal -o /tmp/native_ernie55_attn
//   DYLD_LIBRARY_PATH="$MLX_ROOT/lib" /tmp/native_ernie55_attn

#include "ernie55_attn.hpp"
#include <mlx/memory.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace vf::ernie55;
using vf::bailing::LinearWeight;
using vf::bailing::quantize_fp8_block_128;

int failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++failures;
        std::cerr << "FAIL: " << msg << "\n";
    }
}

Array rand_f32(const mx::Shape& shape, std::mt19937& rng, float scale = 0.25f) {
    size_t count = 1;
    for (int d : shape) count *= static_cast<size_t>(d);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> buf(count);
    for (size_t i = 0; i < count; ++i) buf[i] = dist(rng);
    return Array(buf.data(), shape, mx::float32);
}

Array rand_bf16(const mx::Shape& shape, std::mt19937& rng, float scale = 0.25f) {
    return mx::astype(rand_f32(shape, rng, scale), mx::bfloat16);
}

LinearWeight rand_dense_lw(int out_dim, int in_dim, std::mt19937& rng, float scale = 0.15f) {
    Array w = rand_bf16({out_dim, in_dim}, rng, scale);
    mx::eval(w);
    return LinearWeight::make_dense(w);
}

LinearWeight rand_fp8_lw(int out_dim, int in_dim, std::mt19937& rng, float scale = 0.15f) {
    Array w = rand_f32({out_dim, in_dim}, rng, scale);
    auto [wu8, sc] = quantize_fp8_block_128(w);
    mx::eval({wu8, sc});
    return LinearWeight::make_fp8_block(wu8, sc);
}

bool bits_equal(const Array& a, const Array& b) {
    Array ac = mx::contiguous(a);
    Array bc = mx::contiguous(b);
    mx::eval({ac, bc});
    if (ac.shape() != bc.shape() || ac.dtype() != bc.dtype()) return false;
    if (ac.dtype() == mx::float32) {
        return mx::array_equal(mx::view(ac, mx::uint32), mx::view(bc, mx::uint32)).item<bool>();
    }
    if (ac.dtype() == mx::bfloat16) {
        return mx::array_equal(mx::view(ac, mx::uint16), mx::view(bc, mx::uint16)).item<bool>();
    }
    return mx::array_equal(ac, bc).item<bool>();
}

float max_abs_diff(const Array& a, const Array& b) {
    Array diff = mx::max(mx::abs(mx::astype(a, mx::float32) - mx::astype(b, mx::float32)));
    mx::eval(diff);
    return diff.item<float>();
}

std::vector<float> to_f32_vec(const Array& a) {
    Array f = mx::contiguous(mx::astype(a, mx::float32));
    mx::eval(f);
    const float* p = f.data<float>();
    return std::vector<float>(p, p + f.size());
}

std::vector<int32_t> to_i32_vec(const Array& a) {
    Array c = mx::contiguous(mx::astype(a, mx::int32));
    mx::eval(c);
    const int32_t* p = c.data<int32_t>();
    return std::vector<int32_t>(p, p + c.size());
}

std::vector<float> host_fwht_128(const std::vector<float>& x) {
    constexpr int B = 128;
    const float norm = 1.0f / std::sqrt(static_cast<float>(B));
    std::vector<float> out = x;
    for (size_t base = 0; base < out.size(); base += B) {
        for (int stride = 1; stride < B; stride <<= 1) {
            for (int i = 0; i < B; ++i) {
                if ((i & stride) == 0) {
                    const float a = out[base + i];
                    const float b = out[base + i + stride];
                    out[base + i] = a + b;
                    out[base + i + stride] = a - b;
                }
            }
        }
        for (int i = 0; i < B; ++i) {
            out[base + i] *= norm;
        }
    }
    return out;
}

std::vector<float> host_rms_norm(const std::vector<float>& x, int rows, int dim,
                                 const float* w, float eps) {
    std::vector<float> out(x.size());
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int d = 0; d < dim; ++d) {
            const double v = x[static_cast<size_t>(r) * dim + d];
            ss += v * v;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
        for (int d = 0; d < dim; ++d) {
            const float scale = w ? w[d] : 1.0f;
            out[static_cast<size_t>(r) * dim + d] =
                x[static_cast<size_t>(r) * dim + d] * inv * scale;
        }
    }
    return out;
}

std::vector<float> host_yarn_freqs(int rope_dim, float base, int orig_max, float factor,
                                   int beta_fast, int beta_slow) {
    const int half = rope_dim / 2;
    std::vector<float> freqs(static_cast<size_t>(half));
    for (int i = 0; i < half; ++i) {
        freqs[static_cast<size_t>(i)] =
            static_cast<float>(1.0 / std::pow(static_cast<double>(base),
                                              static_cast<double>(2 * i) / rope_dim));
    }
    if (factor > 1.0f && orig_max > 0) {
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        auto corr = [&](double rot) -> double {
            return static_cast<double>(rope_dim) *
                   std::log(static_cast<double>(orig_max) / (rot * kTwoPi)) /
                   (2.0 * std::log(static_cast<double>(base)));
        };
        const float low = std::max(std::floor(static_cast<float>(corr(beta_fast))), 0.0f);
        const float high = std::min(std::ceil(static_cast<float>(corr(beta_slow))),
                                    static_cast<float>(rope_dim - 1));
        const float span = std::max(high - low, 1e-3f);
        for (int i = 0; i < half; ++i) {
            const float ramp = std::clamp((static_cast<float>(i) - low) / span, 0.0f, 1.0f);
            const float smooth = 1.0f - ramp;
            const float f = freqs[static_cast<size_t>(i)];
            freqs[static_cast<size_t>(i)] = (f / factor) * (1.0f - smooth) + f * smooth;
        }
    }
    return freqs;
}

void host_apply_rope(std::vector<float>& vec, int rows, int heads, int dim,
                     int pos_start, int pos_stride, const std::vector<float>& freqs,
                     int rope_offset, int rope_dim, bool interleaved, bool inverse) {
    const int half = rope_dim / 2;
    for (int t = 0; t < rows; ++t) {
        const float pos = static_cast<float>(pos_start + t * pos_stride);
        for (int h = 0; h < heads; ++h) {
            float* ptr = vec.data() + (static_cast<size_t>(t) * heads + h) * dim + rope_offset;
            for (int i = 0; i < half; ++i) {
                const float ang = pos * freqs[static_cast<size_t>(i)];
                const float c = std::cos(ang);
                const float s = inverse ? -std::sin(ang) : std::sin(ang);
                const int i0 = interleaved ? (2 * i) : i;
                const int i1 = interleaved ? (2 * i + 1) : (i + half);
                const float re = ptr[i0];
                const float im = ptr[i1];
                ptr[i0] = re * c - im * s;
                ptr[i1] = re * s + im * c;
            }
        }
    }
}

std::vector<float> host_matmul_nt(const std::vector<float>& a, int m, int k,
                                  const std::vector<float>& w, int n) {
    std::vector<float> y(static_cast<size_t>(m) * n, 0.0f);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            double acc = 0.0;
            for (int p = 0; p < k; ++p) {
                acc += static_cast<double>(a[static_cast<size_t>(i) * k + p]) *
                       static_cast<double>(w[static_cast<size_t>(j) * k + p]);
            }
            y[static_cast<size_t>(i) * n + j] = static_cast<float>(acc);
        }
    }
    return y;
}

// ---------------------------------------------------------------------------
// Test 1: Config and zero preallocation
// ---------------------------------------------------------------------------
void test_config_and_zero_prealloc() {
    std::cout << "[1/10] Config topology and zero-preallocation...\n";
    auto prod = Ernie55AttnConfig::production();
    prod.validate();
    int hca_count = 0;
    int mla_count = 0;
    for (int l = 0; l < prod.num_hidden_layers; ++l) {
        if (prod.is_hca_layer(l)) ++hca_count;
        if (prod.is_mla_layer(l)) ++mla_count;
    }
    check(hca_count == 37, "production must have 37 HCA layers");
    check(mla_count == 6, "production must have 6 MLA-DSA layers");
    check(prod.max_position_embeddings == 1048576, "max_position_embeddings must be 1048576");
    for (int l : {7, 14, 21, 28, 35, 42}) {
        check(prod.is_mla_layer(l), "expected MLA-DSA layer");
    }

    Ernie55HcaState hca_state(prod);
    Ernie55MlaDsaState mla_state(prod);
    check(hca_state.global_pool.page_count() == 0, "HCA global pool must start with 0 pages");
    check(hca_state.global_pool.allocated_bytes() == 0, "HCA global pool must start at 0 bytes");
    check(hca_state.staging_bytes() == 2ull * 128ull * 512ull * 4ull,
          "HCA staging must hold 2 x 128 x 512 FP32 rows");
    check(mla_state.latent_pool.page_count() == 0, "MLA latent pool must start with 0 pages");
    check(mla_state.index_k_pool.page_count() == 0, "MLA index pool must start with 0 pages");

    mla_state.latent_pool.append(mx::zeros({10, 576}, mx::bfloat16));
    mla_state.index_k_pool.append(mx::zeros({10, 128}, mx::bfloat16));
    check(mla_state.latent_pool.page_count() == 1, "MLA latent pool must grow by 1 page");
    check(mla_state.latent_pool.capacity_rows() == prod.mla_page_rows,
          "MLA latent pool capacity must equal 1 page_rows, not 1M");
}

// ---------------------------------------------------------------------------
// Test 2: RoPE (16x YaRN interleaved + inv_rope + NeoX) and Hadamard-128
// ---------------------------------------------------------------------------
void test_rope_and_hadamard_parity() {
    std::cout << "[2/10] RoPE (YaRN interleaved/inv, NeoX) and Hadamard-128...\n";
    std::mt19937 rng(102);

    // 16x YaRN interleaved + inverse RoPE round-trip
    Array x = rand_bf16({5, 8, 512}, rng, 1.0f);
    Array freqs = detail::yarn_inv_freqs_gpu(64, 160000.0f, 65536, 16.0f, 32, 1);
    Array rot = apply_partial_rope_range(x, freqs, 128000, 1, 448, 64, true, false);
    Array back = apply_partial_rope_range(rot, freqs, 128000, 1, 448, 64, true, true);

    auto h_vec = to_f32_vec(x);
    auto h_freqs = host_yarn_freqs(64, 160000.0f, 65536, 16.0f, 32, 1);
    host_apply_rope(h_vec, 5, 8, 512, 128000, 1, h_freqs, 448, 64, true, false);
    Array ref_rot = mx::astype(Array(h_vec.data(), {5, 8, 512}, mx::float32), mx::bfloat16);
    check(max_abs_diff(rot, ref_rot) <= 1e-2f, "YaRN interleaved RoPE vs host");
    check(max_abs_diff(back, x) <= 2e-2f, "inv_rope(rope(x)) round-trip");

    // Non-rotary prefix [0..447] must be bit-identical
    check(bits_equal(mx::slice(rot, {0, 0, 0}, {5, 8, 448}),
                     mx::slice(x, {0, 0, 0}, {5, 8, 448})),
          "YaRN RoPE non-rotary prefix must be bit-identical");

    // NeoX plain RoPE on first 64 dims of 128-dim tensor
    Array ix = rand_bf16({4, 16, 128}, rng, 1.0f);
    Array p_freqs = detail::plain_inv_freqs_gpu(64, 8000000.0f);
    Array ix_rot = apply_partial_rope_range(ix, p_freqs, 5000, 1, 0, 64, false, false);
    auto ix_vec = to_f32_vec(ix);
    auto hp_freqs = host_yarn_freqs(64, 8000000.0f, 0, 1.0f, 0, 0);
    host_apply_rope(ix_vec, 4, 16, 128, 5000, 1, hp_freqs, 0, 64, false, false);
    Array ref_ix = mx::astype(Array(ix_vec.data(), {4, 16, 128}, mx::float32), mx::bfloat16);
    check(max_abs_diff(ix_rot, ref_ix) <= 1e-2f, "NeoX plain RoPE vs host");
    check(bits_equal(mx::slice(ix_rot, {0, 0, 64}, {4, 16, 128}),
                     mx::slice(ix, {0, 0, 64}, {4, 16, 128})),
          "NeoX RoPE trailing non-rotary dims must be bit-identical");

    // Orthogonal Hadamard-128: bit-exact 0-ULP vs host sequential FP32 Sylvester transform
    Array hx = rand_bf16({7, 16, 128}, rng, 1.0f);
    Array hy = apply_orthogonal_hadamard(hx);
    auto hx_f = to_f32_vec(hx);
    auto hy_ref_f = host_fwht_128(hx_f);
    Array hy_ref = mx::astype(Array(hy_ref_f.data(), {7, 16, 128}, mx::float32), mx::bfloat16);
    check(bits_equal(hy, hy_ref), "Hadamard-128 must match host FP32 Sylvester at 0 ULP");
    Array h_back = apply_orthogonal_hadamard(hy);
    check(max_abs_diff(h_back, hx) <= 2e-2f, "Hadamard-128 involution orthogonality");
}

// ---------------------------------------------------------------------------
// Test 3: VHA postmix + row-invariance
// ---------------------------------------------------------------------------
void test_vha_and_output_inv_rope() {
    std::cout << "[3/10] VHA postmix and W=1 vs W=4 row invariance...\n";
    std::mt19937 rng(203);
    Array o = rand_bf16({4, 64, 512}, rng, 0.5f);
    Array u = rand_bf16({64, 16}, rng, 0.25f);
    Array v = rand_bf16({64, 16}, rng, 0.25f);

    Array out4 = apply_vha_postmix(o, u, v);
    for (int t = 0; t < 4; ++t) {
        Array o1 = mx::slice(o, {t, 0, 0}, {t + 1, 64, 512});
        Array out1 = apply_vha_postmix(o1, u, v);
        Array out4_t = mx::slice(out4, {t, 0, 0}, {t + 1, 64, 512});
        check(bits_equal(out4_t, out1), "VHA W=4 must match W=1 at 0 ULP");
    }

    Array ref = mx::astype(
        mx::astype(o, mx::float32) +
            mx::matmul(mx::astype(v, mx::float32),
                       mx::matmul(mx::transpose(mx::astype(u, mx::float32)),
                                  mx::astype(o, mx::float32))),
        mx::bfloat16);
    check(max_abs_diff(out4, ref) <= 1e-2f, "VHA postmix vs FP32 reference");
}

// ---------------------------------------------------------------------------
// Helper: Construct deterministic HCA weights and host reference
// ---------------------------------------------------------------------------
Ernie55HcaWeights make_hca_weights(const Ernie55AttnConfig& cfg, bool use_fp8, uint32_t seed) {
    std::mt19937 rng(seed);
    Ernie55HcaWeights w;
    auto mk = [&](int m, int k) {
        return use_fp8 ? rand_fp8_lw(m, k, rng, 0.12f) : rand_dense_lw(m, k, rng, 0.12f);
    };
    w.linear_q_down_proj = mk(cfg.q_lora_rank, cfg.hidden_size);
    w.q_layernorm = rand_bf16({cfg.q_lora_rank}, rng, 0.5f);
    w.linear_q_up_proj = mk(cfg.num_attention_heads * cfg.head_dim, cfg.q_lora_rank);
    w.linear_kv_proj = mk(cfg.head_dim, cfg.hidden_size);
    w.kv_layernorm = rand_bf16({cfg.head_dim}, rng, 0.5f);
    w.attn_sink = rand_f32({cfg.num_attention_heads}, rng, 0.8f);
    w.compressor_ape = rand_f32({cfg.compress_ratio, cfg.head_dim}, rng, 0.4f);
    w.compressor_linear_wgate = rand_dense_lw(cfg.head_dim, cfg.hidden_size, rng, 0.12f);
    w.compressor_linear_wkv = rand_dense_lw(cfg.head_dim, cfg.hidden_size, rng, 0.12f);
    w.compressor_norm = rand_bf16({cfg.head_dim}, rng, 0.5f);
    w.vha_postmix_U = rand_bf16({cfg.num_attention_heads, cfg.vha_rank}, rng, 0.2f);
    w.vha_postmix_V = rand_bf16({cfg.num_attention_heads, cfg.vha_rank}, rng, 0.2f);
    w.linear_o_group_proj = mk(cfg.o_groups * cfg.o_lora_rank, cfg.hca_o_group_in_dim());
    w.gate_proj = mk(cfg.o_groups * cfg.o_lora_rank, cfg.q_lora_rank);
    w.o_proj = mk(cfg.hidden_size, cfg.o_groups * cfg.o_lora_rank);
    mx::eval({w.q_layernorm, w.kv_layernorm, w.attn_sink, w.compressor_ape,
              w.compressor_norm, w.vha_postmix_U, w.vha_postmix_V});
    return w;
}

std::vector<float> host_hca_full_ref(const Ernie55AttnConfig& cfg,
                                     const Ernie55HcaWeights& w,
                                     const Array& x_in) {
    const int T = x_in.shape(0);
    const int D = cfg.hidden_size;
    const int H = cfg.num_attention_heads;
    const int HD = cfg.head_dim;
    const int C = cfg.compress_ratio;
    const int W = cfg.sliding_window;

    auto xf = to_f32_vec(x_in);
    auto w_qd = to_f32_vec(w.linear_q_down_proj.dequantize_f32());
    auto q_ln = to_f32_vec(w.q_layernorm);
    auto w_qu = to_f32_vec(w.linear_q_up_proj.dequantize_f32());
    auto w_kv = to_f32_vec(w.linear_kv_proj.dequantize_f32());
    auto kv_ln = to_f32_vec(w.kv_layernorm);
    auto sink = to_f32_vec(w.attn_sink);
    auto ape = to_f32_vec(w.compressor_ape);
    auto w_cg = to_f32_vec(w.compressor_linear_wgate.dequantize_f32());
    auto w_ckv = to_f32_vec(w.compressor_linear_wkv.dequantize_f32());
    auto c_norm = to_f32_vec(w.compressor_norm);
    auto U = to_f32_vec(w.vha_postmix_U);
    auto V = to_f32_vec(w.vha_postmix_V);
    auto w_oa = to_f32_vec(w.linear_o_group_proj.dequantize_f32());
    auto w_gate = to_f32_vec(w.gate_proj.dequantize_f32());
    auto w_ob = to_f32_vec(w.o_proj.dequantize_f32());
    auto freqs = host_yarn_freqs(cfg.qk_rope_head_dim, cfg.compress_rope_theta,
                                 cfg.original_max_position_embeddings, cfg.yarn_factor,
                                 cfg.yarn_beta_fast, cfg.yarn_beta_slow);

    auto qr = host_rms_norm(host_matmul_nt(xf, T, D, w_qd, cfg.q_lora_rank),
                            T, cfg.q_lora_rank, q_ln.data(), cfg.rms_norm_eps);
    auto q_raw = host_matmul_nt(qr, T, cfg.q_lora_rank, w_qu, H * HD);
    auto q = host_rms_norm(q_raw, T * H, HD, nullptr, cfg.rms_norm_eps);
    host_apply_rope(q, T, H, HD, 0, 1, freqs, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, true, false);

    auto raw_kv = host_rms_norm(host_matmul_nt(xf, T, D, w_kv, HD),
                                T, HD, kv_ln.data(), cfg.rms_norm_eps);
    host_apply_rope(raw_kv, T, 1, HD, 0, 1, freqs, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, true, false);

    // Compressor blocks
    const int n_blocks = T / C;
    auto cg = host_matmul_nt(xf, T, D, w_cg, HD);
    auto ckv = host_matmul_nt(xf, T, D, w_ckv, HD);
    std::vector<float> comp_kv(static_cast<size_t>(n_blocks) * HD, 0.0f);
    for (int b = 0; b < n_blocks; ++b) {
        std::vector<float> pooled(HD, 0.0f);
        for (int d = 0; d < HD; ++d) {
            float m = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < C; ++k) {
                const float g = cg[static_cast<size_t>(b * C + k) * HD + d] +
                                ape[static_cast<size_t>(k) * HD + d];
                m = std::max(m, g);
            }
            float s = 0.0f;
            for (int k = 0; k < C; ++k) {
                const float g = cg[static_cast<size_t>(b * C + k) * HD + d] +
                                ape[static_cast<size_t>(k) * HD + d];
                s += std::exp(g - m);
            }
            float sum_v = 0.0f;
            for (int k = 0; k < C; ++k) {
                const float g = cg[static_cast<size_t>(b * C + k) * HD + d] +
                                ape[static_cast<size_t>(k) * HD + d];
                const float alpha = std::exp(g - m) / s;
                sum_v += alpha * ckv[static_cast<size_t>(b * C + k) * HD + d];
            }
            pooled[static_cast<size_t>(d)] = sum_v;
        }
        auto normed = host_rms_norm(pooled, 1, HD, c_norm.data(), cfg.rms_norm_eps);
        host_apply_rope(normed, 1, 1, HD, b * C, 1, freqs, cfg.qk_nope_head_dim,
                        cfg.qk_rope_head_dim, true, false);
        std::copy(normed.begin(), normed.end(), comp_kv.begin() + static_cast<size_t>(b) * HD);
    }

    // Attention + sink
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    std::vector<float> attn_o(static_cast<size_t>(T) * H * HD, 0.0f);
    for (int t = 0; t < T; ++t) {
        const int ng = (t + 1) / C;
        const int swa0 = std::max(0, t - W + 1);
        for (int h = 0; h < H; ++h) {
            const float* qp = q.data() + (static_cast<size_t>(t) * H + h) * HD;
            std::vector<float> scores;
            std::vector<const float*> ptrs;
            for (int g = 0; g < ng; ++g) {
                const float* kp = comp_kv.data() + static_cast<size_t>(g) * HD;
                double dot = 0.0;
                for (int d = 0; d < HD; ++d) dot += qp[d] * kp[d];
                scores.push_back(static_cast<float>(dot) * sm_scale);
                ptrs.push_back(kp);
            }
            for (int k = swa0; k <= t; ++k) {
                const float* kp = raw_kv.data() + static_cast<size_t>(k) * HD;
                double dot = 0.0;
                for (int d = 0; d < HD; ++d) dot += qp[d] * kp[d];
                scores.push_back(static_cast<float>(dot) * sm_scale);
                ptrs.push_back(kp);
            }
            float m = sink[static_cast<size_t>(h)];
            for (float s : scores) m = std::max(m, s);
            float denom = std::exp(sink[static_cast<size_t>(h)] - m);
            float* op = attn_o.data() + (static_cast<size_t>(t) * H + h) * HD;
            for (size_t idx = 0; idx < scores.size(); ++idx) {
                const float wt = std::exp(scores[idx] - m);
                denom += wt;
                for (int d = 0; d < HD; ++d) op[d] += wt * ptrs[idx][d];
            }
            for (int d = 0; d < HD; ++d) op[d] /= denom;
        }
    }

    // VHA + inv_rope
    std::vector<float> o_mix = attn_o;
    const int R = cfg.vha_rank;
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < HD; ++d) {
            std::vector<float> ut_o(R, 0.0f);
            for (int r = 0; r < R; ++r) {
                for (int h = 0; h < H; ++h) {
                    ut_o[r] += U[static_cast<size_t>(h) * R + r] *
                               attn_o[(static_cast<size_t>(t) * H + h) * HD + d];
                }
            }
            for (int h = 0; h < H; ++h) {
                float add = 0.0f;
                for (int r = 0; r < R; ++r) {
                    add += V[static_cast<size_t>(h) * R + r] * ut_o[r];
                }
                o_mix[(static_cast<size_t>(t) * H + h) * HD + d] += add;
            }
        }
    }
    host_apply_rope(o_mix, T, H, HD, 0, 1, freqs, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, true, true);

    // Grouped WO-A + gate + WO-B
    const int g_in = cfg.hca_o_group_in_dim();
    const int g_out = cfg.o_lora_rank;
    std::vector<float> woa_all(static_cast<size_t>(T) * cfg.o_groups * g_out, 0.0f);
    for (int g = 0; g < cfg.o_groups; ++g) {
        for (int t = 0; t < T; ++t) {
            const float* xp = o_mix.data() + static_cast<size_t>(t) * H * HD + g * g_in;
            for (int r = 0; r < g_out; ++r) {
                const float* wp = w_oa.data() + static_cast<size_t>(g * g_out + r) * g_in;
                double acc = 0.0;
                for (int c = 0; c < g_in; ++c) acc += xp[c] * wp[c];
                woa_all[static_cast<size_t>(t) * cfg.o_groups * g_out + g * g_out + r] =
                    static_cast<float>(acc);
            }
        }
    }
    auto g_log = host_matmul_nt(qr, T, cfg.q_lora_rank, w_gate, cfg.o_groups * g_out);
    for (size_t i = 0; i < woa_all.size(); ++i) {
        const float sig = 1.0f / (1.0f + std::exp(-g_log[i]));
        woa_all[i] *= sig;
    }
    return host_matmul_nt(woa_all, T, cfg.o_groups * g_out, w_ob, D);
}

// ---------------------------------------------------------------------------
// Test 4: HCA C128 boundaries (127/128/129 and 255/256/257), chunked vs decode vs rollback
// ---------------------------------------------------------------------------
void test_hca_c128_boundaries_and_rollback() {
    std::cout << "[4/10] HCA C128 boundaries (127/128/129, 255/256/257) and rollback...\n";
    auto cfg = Ernie55AttnConfig::mini_synthetic(128, 128, 2048);
    cfg.hca_global_page_rows = 2;
    cfg.validate();
    auto w = make_hca_weights(cfg, true, 404);

    constexpr int T = 260;
    std::mt19937 rng(405);
    Array x_all = rand_bf16({T, cfg.hidden_size}, rng, 0.4f);
    mx::eval(x_all);

    // 4a. Full prefill vs host FP32 oracle
    Ernie55HcaState st_full(cfg);
    Array out_full = hca_forward(cfg, w, st_full, x_all, 0, true);
    check(st_full.total_tokens == T, "HCA full prefill total_tokens");
    check(st_full.global_count() == 2, "HCA T=260 must complete 2 blocks");
    check(st_full.pending_count() == 4, "HCA T=260 must have 4 pending tokens");

    auto h_ref = host_hca_full_ref(cfg, w, x_all);
    Array ref_arr(h_ref.data(), {T, cfg.hidden_size}, mx::float32);
    const float err_full = max_abs_diff(out_full, ref_arr);
    check(err_full <= 2e-2f, "HCA full prefill vs host FP32 oracle (err=" + std::to_string(err_full) + ")");

    // 4b. Chunked prefill hitting 127 / 128 / 129 / 255 / 256 / 257 boundaries
    Ernie55HcaState st_chunk(cfg);
    const std::vector<int> chunk_sizes = {127, 1, 1, 126, 1, 1, 3};
    std::vector<Array> chunk_outs;
    int pos = 0;
    for (int clen : chunk_sizes) {
        Array xc = mx::slice(x_all, {pos, 0}, {pos + clen, cfg.hidden_size});
        chunk_outs.push_back(hca_forward(cfg, w, st_chunk, xc, pos, true));
        pos += clen;
        if (pos == 127) {
            check(st_chunk.global_count() == 0 && st_chunk.pending_count() == 127, "boundary 127");
        } else if (pos == 128) {
            check(st_chunk.global_count() == 1 && st_chunk.pending_count() == 0, "boundary 128");
        } else if (pos == 129) {
            check(st_chunk.global_count() == 1 && st_chunk.pending_count() == 1, "boundary 129");
        } else if (pos == 255) {
            check(st_chunk.global_count() == 1 && st_chunk.pending_count() == 127, "boundary 255");
        } else if (pos == 256) {
            check(st_chunk.global_count() == 2 && st_chunk.pending_count() == 0, "boundary 256");
        } else if (pos == 257) {
            check(st_chunk.global_count() == 2 && st_chunk.pending_count() == 1, "boundary 257");
        }
    }
    Array out_chunk = mx::concatenate(chunk_outs, 0);
    check(bits_equal(out_chunk, out_full), "HCA chunked prefill must match full prefill at 0 ULP");
    check(bits_equal(st_chunk.global_pool.read_prefix_eval(2),
                     st_full.global_pool.read_prefix_eval(2)),
          "HCA global pool must match at 0 ULP across boundaries");

    // 4c. Token-by-token decode across 127..260
    Ernie55HcaState st_tok(cfg);
    Array prefix126 = mx::slice(x_all, {0, 0}, {126, cfg.hidden_size});
    std::vector<Array> tok_outs;
    tok_outs.push_back(hca_forward(cfg, w, st_tok, prefix126, 0, true));
    for (int t = 126; t < T; ++t) {
        Array xt = mx::slice(x_all, {t, 0}, {t + 1, cfg.hidden_size});
        tok_outs.push_back(hca_forward(cfg, w, st_tok, xt, t, true));
    }
    Array out_tok = mx::concatenate(tok_outs, 0);
    check(bits_equal(out_tok, out_full), "HCA token-by-token decode must match full prefill at 0 ULP");

    // 4d. Truncate rollback across 127/128/129 and 255/256/257
    Ernie55HcaState st_rb(cfg);
    (void)hca_forward(cfg, w, st_rb, mx::slice(x_all, {0, 0}, {130, cfg.hidden_size}), 0, true);
    st_rb.truncate(129);
    check(st_rb.global_count() == 1 && st_rb.pending_count() == 1, "truncate to 129");
    st_rb.truncate(128);
    check(st_rb.global_count() == 1 && st_rb.pending_count() == 0, "truncate to 128");
    st_rb.truncate(127);
    check(st_rb.global_count() == 0 && st_rb.pending_count() == 127, "truncate back across 128 to 127");
    Array resumed_127 = hca_forward(
        cfg, w, st_rb, mx::slice(x_all, {127, 0}, {259, cfg.hidden_size}), 127, true);
    check(bits_equal(resumed_127, mx::slice(out_full, {127, 0}, {259, cfg.hidden_size})),
          "HCA resume after truncate(127) must match at 0 ULP");

    st_rb.truncate(257);
    check(st_rb.global_count() == 2 && st_rb.pending_count() == 1, "truncate to 257");
    st_rb.truncate(256);
    check(st_rb.global_count() == 2 && st_rb.pending_count() == 0, "truncate to 256");
    st_rb.truncate(255);
    check(st_rb.global_count() == 1 && st_rb.pending_count() == 127, "truncate back across 256 to 255");
    Array resumed_255 = hca_forward(
        cfg, w, st_rb, mx::slice(x_all, {255, 0}, {260, cfg.hidden_size}), 255, true);
    check(bits_equal(resumed_255, mx::slice(out_full, {255, 0}, {260, cfg.hidden_size})),
          "HCA resume after truncate(255) must match at 0 ULP");

    // 4e. Mark capture/restore across long speculative span
    Ernie55HcaState st_mark(cfg);
    (void)hca_forward(cfg, w, st_mark, mx::slice(x_all, {0, 0}, {120, cfg.hidden_size}), 0, true);
    auto mark = st_mark.capture_mark();
    (void)hca_forward(cfg, w, st_mark, mx::slice(x_all, {120, 0}, {260, cfg.hidden_size}), 120, true);
    st_mark.restore_mark(mark);
    check(st_mark.total_tokens == 120 && st_mark.global_count() == 0 && st_mark.pending_count() == 120,
          "HCA mark restore state");
    Array tail_from_mark = hca_forward(
        cfg, w, st_mark, mx::slice(x_all, {120, 0}, {260, cfg.hidden_size}), 120, true);
    check(bits_equal(tail_from_mark, mx::slice(out_full, {120, 0}, {260, cfg.hidden_size})),
          "HCA resume after restore_mark must match at 0 ULP");

    // 4f. Production head geometry check (64 heads, head_dim=512, o_groups=8)
    auto cfg64 = Ernie55AttnConfig::production();
    cfg64.hidden_size = 256;
    cfg64.q_lora_rank = 128;
    cfg64.o_lora_rank = 128;
    cfg64.compress_ratio = 8;
    cfg64.sliding_window = 8;
    cfg64.validate();
    auto w64 = make_hca_weights(cfg64, true, 409);
    Ernie55HcaState st64(cfg64);
    Array x64 = rand_bf16({20, cfg64.hidden_size}, rng, 0.3f);
    Array out64 = hca_forward(cfg64, w64, st64, x64, 0, true);
    auto h64_ref = host_hca_full_ref(cfg64, w64, x64);
    check(max_abs_diff(out64, Array(h64_ref.data(), {20, cfg64.hidden_size}, mx::float32)) <= 2e-2f,
          "HCA 64-head D=512 parity vs host FP32 oracle");
}

// ---------------------------------------------------------------------------
// Test 5: MLA-DSA Indexer top-2048, near-128 dedup, tie-break, and <=2176 bypass
// ---------------------------------------------------------------------------
void test_mla_dsa_indexer_top2048_and_dedup() {
    std::cout << "[5/10] MLA-DSA Indexer top-2048, near-128 dedup, tie-break...\n";
    auto cfg = Ernie55AttnConfig::production();
    cfg.mla_page_rows = 64;  // 40 pages at N=2500 without page concatenation
    std::mt19937 rng(505);

    constexpr int N = 2500;
    PagedBf16Pool idx_pool(128, cfg.mla_page_rows, cfg.max_position_embeddings);
    Array k_all = rand_bf16({N, 128}, rng, 0.5f);
    // Force a tie region at indices [100..150] with identical rows to exercise tie-breaking
    Array tie_row = rand_bf16({1, 128}, rng, 0.5f);
    Array tie_block = mx::broadcast_to(tie_row, {51, 128});
    k_all = mx::slice_update(k_all, tie_block, {100, 0}, {151, 128});
    idx_pool.append(k_all);

    // Query at positions {2175 (bypass boundary), 2176 (first >2176), 2400, 2499}
    const std::vector<int> q_pos = {2175, 2176, 2400, 2499};
    Array iq = rand_bf16({4, 64, 128}, rng, 0.5f);
    Array u = rand_f32({4, 64}, rng, 0.5f);
    Array sel = select_mla_dsa_indices(cfg, iq, u, idx_pool, q_pos);
    mx::eval(sel);

    auto sel_v = to_i32_vec(sel);
    const int width = sel.shape(1);
    check(width == 2048 + 128, "selected width must be 2176");

    auto iq_f = to_f32_vec(iq);
    auto k_f = to_f32_vec(k_all);
    auto u_f = to_f32_vec(u);

    for (int qi = 0; qi < 4; ++qi) {
        const int p = q_pos[static_cast<size_t>(qi)];
        const int old_cnt = std::max(0, p + 1 - 128);
        std::vector<int32_t> row(sel_v.begin() + static_cast<size_t>(qi) * width,
                                 sel_v.begin() + static_cast<size_t>(qi + 1) * width);

        // Verify exact reference top-2048 over [0, old_cnt) with lower-index tie-breaking
        std::vector<std::pair<float, int>> scored;
        scored.reserve(static_cast<size_t>(old_cnt));
        for (int j = 0; j < old_cnt; ++j) {
            float sum = 0.0f;
            for (int h = 0; h < 64; ++h) {
                float dot = 0.0f;
                const float* qp = iq_f.data() + (static_cast<size_t>(qi) * 64 + h) * 128;
                const float* kp = k_f.data() + static_cast<size_t>(j) * 128;
                for (int d = 0; d < 128; ++d) dot += qp[d] * kp[d];
                if (dot > 0.0f) sum += dot * u_f[static_cast<size_t>(qi) * 64 + h];
            }
            scored.push_back({sum, j});
        }
        const int take_old = std::min(2048, old_cnt);
        std::partial_sort(scored.begin(), scored.begin() + take_old, scored.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        std::vector<int> ref_old(static_cast<size_t>(take_old));
        for (int i = 0; i < take_old; ++i) ref_old[static_cast<size_t>(i)] = scored[static_cast<size_t>(i)].second;
        std::sort(ref_old.begin(), ref_old.end());

        std::vector<int> got_old;
        std::vector<int> got_near;
        for (int i = 0; i < 2048; ++i) {
            if (row[static_cast<size_t>(i)] >= 0) got_old.push_back(row[static_cast<size_t>(i)]);
        }
        for (int i = 2048; i < width; ++i) {
            if (row[static_cast<size_t>(i)] >= 0) got_near.push_back(row[static_cast<size_t>(i)]);
        }

        // Verify near-128 exactness and zero duplicates
        std::vector<int> ref_near;
        for (int j = old_cnt; j <= p; ++j) ref_near.push_back(j);
        check(got_near == ref_near, "near-128 window mismatch at p=" + std::to_string(p));

        std::set<int> uniq(got_old.begin(), got_old.end());
        uniq.insert(got_near.begin(), got_near.end());
        check(uniq.size() == got_old.size() + got_near.size(), "duplicate index found");
        check(uniq.count(p) == 1, "current token p must be selected");
        check(got_old == ref_old, "top-2048 mismatch vs host FP32 oracle (including ties) at p=" +
                                      std::to_string(p));
    }

    // Pure tie-break check: all IK rows equal -> strictly [0..2047] must win
    PagedBf16Pool tie_pool(128, 64, cfg.max_position_embeddings);
    tie_pool.append(mx::broadcast_to(tie_row, {2300, 128}));
    Array tie_sel = select_mla_dsa_indices(cfg, mx::slice(iq, {0, 0, 0}, {1, 64, 128}),
                                           mx::slice(u, {0, 0}, {1, 64}), tie_pool, {2299});
    auto tie_v = to_i32_vec(tie_sel);
    bool tie_ok = true;
    for (int i = 0; i < 2048; ++i) {
        if (tie_v[static_cast<size_t>(i)] != i) tie_ok = false;
    }
    for (int i = 0; i < 128; ++i) {
        if (tie_v[static_cast<size_t>(2048 + i)] != (2299 - 127 + i)) tie_ok = false;
    }
    check(tie_ok, "pure tie-break must select lowest indices [0..2047] + [2172..2299]");
}

// ---------------------------------------------------------------------------
// Helper: Construct deterministic MLA-DSA weights
// ---------------------------------------------------------------------------
Ernie55MlaDsaWeights make_mla_weights(const Ernie55AttnConfig& cfg, bool use_fp8, uint32_t seed) {
    std::mt19937 rng(seed);
    Ernie55MlaDsaWeights w;
    auto mk = [&](int m, int k) {
        return use_fp8 ? rand_fp8_lw(m, k, rng, 0.12f) : rand_dense_lw(m, k, rng, 0.12f);
    };
    w.q_a_proj = mk(cfg.mla_q_lora_rank, cfg.hidden_size);
    w.q_a_layernorm = rand_bf16({cfg.mla_q_lora_rank}, rng, 0.5f);
    w.q_b_proj = mk(cfg.mla_num_attention_heads * (cfg.mla_qk_nope_head_dim + cfg.mla_qk_rope_head_dim),
                    cfg.mla_q_lora_rank);
    w.kv_a_proj_with_mqa = mk(cfg.mla_kv_lora_rank + cfg.mla_qk_rope_head_dim, cfg.hidden_size);
    w.kv_a_layernorm = rand_bf16({cfg.mla_kv_lora_rank}, rng, 0.5f);
    w.kv_b_proj = mk(cfg.mla_num_attention_heads * (cfg.mla_qk_nope_head_dim + cfg.mla_v_head_dim),
                     cfg.mla_kv_lora_rank);
    w.softmax_offset = rand_bf16({cfg.mla_num_attention_heads}, rng, 0.5f);
    w.indexer_wq_b = mk(cfg.index_n_heads * cfg.index_head_dim, cfg.mla_q_lora_rank);
    w.indexer_wk = rand_dense_lw(cfg.index_head_dim, cfg.hidden_size, rng, 0.12f);
    w.indexer_k_norm_weight = rand_bf16({cfg.index_head_dim}, rng, 0.5f);
    w.indexer_k_norm_bias = rand_bf16({cfg.index_head_dim}, rng, 0.1f);
    w.indexer_weights_proj = rand_dense_lw(cfg.index_n_heads, cfg.hidden_size, rng, 0.12f);
    w.vha_postmix_U = rand_bf16({cfg.mla_num_attention_heads, cfg.vha_rank}, rng, 0.2f);
    w.vha_postmix_V = rand_bf16({cfg.mla_num_attention_heads, cfg.vha_rank}, rng, 0.2f);
    w.gate_proj = mk(cfg.mla_num_attention_heads * cfg.mla_v_head_dim, cfg.mla_q_lora_rank);
    w.o_proj = mk(cfg.hidden_size, cfg.mla_num_attention_heads * cfg.mla_v_head_dim);
    mx::eval({w.q_a_layernorm, w.kv_a_layernorm, w.softmax_offset,
              w.indexer_k_norm_weight, w.indexer_k_norm_bias,
              w.vha_postmix_U, w.vha_postmix_V});
    return w;
}

std::vector<float> host_mla_dense_ref(const Ernie55AttnConfig& cfg,
                                      const Ernie55MlaDsaWeights& w,
                                      const Array& x_in) {
    const int T = x_in.shape(0);
    const int D = cfg.hidden_size;
    const int H = cfg.mla_num_attention_heads;
    const int nope = cfg.mla_qk_nope_head_dim;
    const int rdim = cfg.mla_qk_rope_head_dim;
    const int vdim = cfg.mla_v_head_dim;
    const int rkv = cfg.mla_kv_lora_rank;

    auto xf = to_f32_vec(x_in);
    auto w_qa = to_f32_vec(w.q_a_proj.dequantize_f32());
    auto qa_ln = to_f32_vec(w.q_a_layernorm);
    auto w_qb = to_f32_vec(w.q_b_proj.dequantize_f32());
    auto w_kva = to_f32_vec(w.kv_a_proj_with_mqa.dequantize_f32());
    auto kva_ln = to_f32_vec(w.kv_a_layernorm);
    auto w_kvb = to_f32_vec(w.kv_b_proj.dequantize_f32());
    auto sink = to_f32_vec(w.softmax_offset);
    auto U = to_f32_vec(w.vha_postmix_U);
    auto V = to_f32_vec(w.vha_postmix_V);
    auto w_gate = to_f32_vec(w.gate_proj.dequantize_f32());
    auto w_o = to_f32_vec(w.o_proj.dequantize_f32());
    auto freqs = host_yarn_freqs(rdim, cfg.mla_rope_theta, 0, 1.0f, 0, 0);

    auto qr = host_rms_norm(host_matmul_nt(xf, T, D, w_qa, cfg.mla_q_lora_rank),
                            T, cfg.mla_q_lora_rank, qa_ln.data(), cfg.rms_norm_eps);
    auto q_all = host_matmul_nt(qr, T, cfg.mla_q_lora_rank, w_qb, H * (nope + rdim));
    auto kv_a = host_matmul_nt(xf, T, D, w_kva, rkv + rdim);

    // Split Q into q_nope and q_rope, rotate q_rope
    std::vector<float> q_nope(static_cast<size_t>(T) * H * nope);
    std::vector<float> q_rope(static_cast<size_t>(T) * H * rdim);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            const float* src = q_all.data() + (static_cast<size_t>(t) * H + h) * (nope + rdim);
            std::copy(src, src + nope, q_nope.data() + (static_cast<size_t>(t) * H + h) * nope);
            std::copy(src + nope, src + nope + rdim,
                      q_rope.data() + (static_cast<size_t>(t) * H + h) * rdim);
        }
    }
    host_apply_rope(q_rope, T, H, rdim, 0, 1, freqs, 0, rdim, true, false);

    // Split kv_a into c_kv (normed) and k_rope (rotated)
    std::vector<float> c_kv_raw(static_cast<size_t>(T) * rkv);
    std::vector<float> k_rope(static_cast<size_t>(T) * rdim);
    for (int t = 0; t < T; ++t) {
        const float* src = kv_a.data() + static_cast<size_t>(t) * (rkv + rdim);
        std::copy(src, src + rkv, c_kv_raw.data() + static_cast<size_t>(t) * rkv);
        std::copy(src + rkv, src + rkv + rdim, k_rope.data() + static_cast<size_t>(t) * rdim);
    }
    auto c_kv = host_rms_norm(c_kv_raw, T, rkv, kva_ln.data(), cfg.rms_norm_eps);
    host_apply_rope(k_rope, T, 1, rdim, 0, 1, freqs, 0, rdim, true, false);

    // Unabsorbed dense K_nope, V expansion from kv_b_proj
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(nope + rdim));
    std::vector<float> attn_o(static_cast<size_t>(T) * H * vdim, 0.0f);
    for (int h = 0; h < H; ++h) {
        const float* wk_h = w_kvb.data() + static_cast<size_t>(h) * (nope + vdim) * rkv;
        const float* wv_h = wk_h + static_cast<size_t>(nope) * rkv;
        std::vector<float> k_exp(static_cast<size_t>(T) * nope, 0.0f);
        std::vector<float> v_exp(static_cast<size_t>(T) * vdim, 0.0f);
        for (int j = 0; j < T; ++j) {
            for (int d = 0; d < nope; ++d) {
                double acc = 0.0;
                for (int r = 0; r < rkv; ++r) {
                    acc += static_cast<double>(c_kv[static_cast<size_t>(j) * rkv + r]) *
                           static_cast<double>(wk_h[static_cast<size_t>(d) * rkv + r]);
                }
                k_exp[static_cast<size_t>(j) * nope + d] = static_cast<float>(acc);
            }
            for (int d = 0; d < vdim; ++d) {
                double acc = 0.0;
                for (int r = 0; r < rkv; ++r) {
                    acc += static_cast<double>(c_kv[static_cast<size_t>(j) * rkv + r]) *
                           static_cast<double>(wv_h[static_cast<size_t>(d) * rkv + r]);
                }
                v_exp[static_cast<size_t>(j) * vdim + d] = static_cast<float>(acc);
            }
        }
        for (int t = 0; t < T; ++t) {
            const float* qnp = q_nope.data() + (static_cast<size_t>(t) * H + h) * nope;
            const float* qrp = q_rope.data() + (static_cast<size_t>(t) * H + h) * rdim;
            std::vector<float> scores(static_cast<size_t>(t + 1));
            float m = sink[static_cast<size_t>(h)];
            for (int j = 0; j <= t; ++j) {
                double dot = 0.0;
                for (int d = 0; d < nope; ++d) {
                    dot += qnp[d] * k_exp[static_cast<size_t>(j) * nope + d];
                }
                for (int d = 0; d < rdim; ++d) {
                    dot += qrp[d] * k_rope[static_cast<size_t>(j) * rdim + d];
                }
                scores[static_cast<size_t>(j)] = static_cast<float>(dot) * sm_scale;
                m = std::max(m, scores[static_cast<size_t>(j)]);
            }
            float denom = std::exp(sink[static_cast<size_t>(h)] - m);
            float* op = attn_o.data() + (static_cast<size_t>(t) * H + h) * vdim;
            for (int j = 0; j <= t; ++j) {
                const float wt = std::exp(scores[static_cast<size_t>(j)] - m);
                denom += wt;
                for (int d = 0; d < vdim; ++d) op[d] += wt * v_exp[static_cast<size_t>(j) * vdim + d];
            }
            for (int d = 0; d < vdim; ++d) op[d] /= denom;
        }
    }

    // VHA
    std::vector<float> o_mix = attn_o;
    const int R = cfg.vha_rank;
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < vdim; ++d) {
            std::vector<float> ut_o(R, 0.0f);
            for (int r = 0; r < R; ++r) {
                for (int h = 0; h < H; ++h) {
                    ut_o[r] += U[static_cast<size_t>(h) * R + r] *
                               attn_o[(static_cast<size_t>(t) * H + h) * vdim + d];
                }
            }
            for (int h = 0; h < H; ++h) {
                float add = 0.0f;
                for (int r = 0; r < R; ++r) {
                    add += V[static_cast<size_t>(h) * R + r] * ut_o[r];
                }
                o_mix[(static_cast<size_t>(t) * H + h) * vdim + d] += add;
            }
        }
    }

    auto g_log = host_matmul_nt(qr, T, cfg.mla_q_lora_rank, w_gate, H * vdim);
    for (size_t i = 0; i < o_mix.size(); ++i) {
        o_mix[i] *= 1.0f / (1.0f + std::exp(-g_log[i]));
    }
    return host_matmul_nt(o_mix, T, H * vdim, w_o, D);
}

std::vector<float> host_mla_sparse_ref(const Ernie55AttnConfig& cfg,
                                       const Ernie55MlaDsaWeights& w,
                                       const Array& x_in) {
    const int T = x_in.shape(0);
    const int D = cfg.hidden_size;
    const int H = cfg.mla_num_attention_heads;
    const int nope = cfg.mla_qk_nope_head_dim;
    const int rdim = cfg.mla_qk_rope_head_dim;
    const int vdim = cfg.mla_v_head_dim;
    const int rkv = cfg.mla_kv_lora_rank;
    const int ih = cfg.index_n_heads;
    const int id = cfg.index_head_dim;
    const int ird = cfg.index_rope_dim;

    auto xf = to_f32_vec(x_in);
    auto w_qa = to_f32_vec(w.q_a_proj.dequantize_f32());
    auto qa_ln = to_f32_vec(w.q_a_layernorm);
    auto w_qb = to_f32_vec(w.q_b_proj.dequantize_f32());
    auto w_kva = to_f32_vec(w.kv_a_proj_with_mqa.dequantize_f32());
    auto kva_ln = to_f32_vec(w.kv_a_layernorm);
    auto w_kvb = to_f32_vec(w.kv_b_proj.dequantize_f32());
    auto sink = to_f32_vec(w.softmax_offset);
    auto w_iq = to_f32_vec(w.indexer_wq_b.dequantize_f32());
    auto w_ik = to_f32_vec(w.indexer_wk.dequantize_f32());
    auto ik_g = to_f32_vec(w.indexer_k_norm_weight);
    auto ik_b = to_f32_vec(w.indexer_k_norm_bias);
    auto w_iw = to_f32_vec(w.indexer_weights_proj.dequantize_f32());
    auto U = to_f32_vec(w.vha_postmix_U);
    auto V = to_f32_vec(w.vha_postmix_V);
    auto w_gate = to_f32_vec(w.gate_proj.dequantize_f32());
    auto w_o = to_f32_vec(w.o_proj.dequantize_f32());
    auto freqs = host_yarn_freqs(rdim, cfg.mla_rope_theta, 0, 1.0f, 0, 0);
    auto idx_freqs = host_yarn_freqs(ird, cfg.mla_rope_theta, 0, 1.0f, 0, 0);

    auto qr = host_rms_norm(host_matmul_nt(xf, T, D, w_qa, cfg.mla_q_lora_rank),
                            T, cfg.mla_q_lora_rank, qa_ln.data(), cfg.rms_norm_eps);
    auto q_all = host_matmul_nt(qr, T, cfg.mla_q_lora_rank, w_qb, H * (nope + rdim));
    auto kv_a = host_matmul_nt(xf, T, D, w_kva, rkv + rdim);

    std::vector<float> q_nope(static_cast<size_t>(T) * H * nope);
    std::vector<float> q_rope(static_cast<size_t>(T) * H * rdim);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            const float* src = q_all.data() + (static_cast<size_t>(t) * H + h) * (nope + rdim);
            std::copy(src, src + nope, q_nope.data() + (static_cast<size_t>(t) * H + h) * nope);
            std::copy(src + nope, src + nope + rdim,
                      q_rope.data() + (static_cast<size_t>(t) * H + h) * rdim);
        }
    }
    host_apply_rope(q_rope, T, H, rdim, 0, 1, freqs, 0, rdim, true, false);

    std::vector<float> c_kv_raw(static_cast<size_t>(T) * rkv);
    std::vector<float> k_rope(static_cast<size_t>(T) * rdim);
    for (int t = 0; t < T; ++t) {
        const float* src = kv_a.data() + static_cast<size_t>(t) * (rkv + rdim);
        std::copy(src, src + rkv, c_kv_raw.data() + static_cast<size_t>(t) * rkv);
        std::copy(src + rkv, src + rkv + rdim, k_rope.data() + static_cast<size_t>(t) * rdim);
    }
    auto c_kv = host_rms_norm(c_kv_raw, T, rkv, kva_ln.data(), cfg.rms_norm_eps);
    host_apply_rope(k_rope, T, 1, rdim, 0, 1, freqs, 0, rdim, true, false);

    // Indexer IQ, IK, u
    auto iq = host_matmul_nt(qr, T, cfg.mla_q_lora_rank, w_iq, ih * id);
    host_apply_rope(iq, T, ih, id, 0, 1, idx_freqs, 0, ird, false, false);
    iq = host_fwht_128(iq);

    auto ik_raw = host_matmul_nt(xf, T, D, w_ik, id);
    std::vector<float> ik_ln(ik_raw.size());
    for (int t = 0; t < T; ++t) {
        double mean = 0.0;
        for (int d = 0; d < id; ++d) mean += ik_raw[static_cast<size_t>(t) * id + d];
        mean /= id;
        double var = 0.0;
        for (int d = 0; d < id; ++d) {
            const double diff = ik_raw[static_cast<size_t>(t) * id + d] - mean;
            var += diff * diff;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(var / id) + cfg.index_layer_norm_eps);
        for (int d = 0; d < id; ++d) {
            const float z = (ik_raw[static_cast<size_t>(t) * id + d] - static_cast<float>(mean)) * inv;
            ik_ln[static_cast<size_t>(t) * id + d] = z * ik_g[d] + ik_b[d];
        }
    }
    host_apply_rope(ik_ln, T, 1, id, 0, 1, idx_freqs, 0, ird, false, false);
    auto ik = host_fwht_128(ik_ln);

    auto u = host_matmul_nt(xf, T, D, w_iw, ih);
    const float iw_scale = 1.0f / std::sqrt(static_cast<float>(id * ih));
    for (float& v : u) v *= iw_scale;

    // Select sparse indices per token
    std::vector<std::vector<int>> sel_per_t(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
        if (t + 1 <= cfg.mla_max_selected()) {
            for (int j = 0; j <= t; ++j) sel_per_t[static_cast<size_t>(t)].push_back(j);
        } else {
            const int old_cnt = t + 1 - cfg.mla_sliding_window;
            std::vector<std::pair<float, int>> scored;
            for (int j = 0; j < old_cnt; ++j) {
                float sum = 0.0f;
                for (int h = 0; h < ih; ++h) {
                    float dot = 0.0f;
                    for (int d = 0; d < id; ++d) {
                        dot += iq[(static_cast<size_t>(t) * ih + h) * id + d] *
                               ik[static_cast<size_t>(j) * id + d];
                    }
                    if (dot > 0.0f) sum += dot * u[static_cast<size_t>(t) * ih + h];
                }
                scored.push_back({sum, j});
            }
            std::partial_sort(scored.begin(), scored.begin() + cfg.index_topk, scored.end(),
                              [](const auto& a, const auto& b) {
                                  return a.first != b.first ? a.first > b.first : a.second < b.second;
                              });
            for (int i = 0; i < cfg.index_topk; ++i) {
                sel_per_t[static_cast<size_t>(t)].push_back(scored[static_cast<size_t>(i)].second);
            }
            std::sort(sel_per_t[static_cast<size_t>(t)].begin(),
                      sel_per_t[static_cast<size_t>(t)].end());
            for (int j = old_cnt; j <= t; ++j) {
                sel_per_t[static_cast<size_t>(t)].push_back(j);
            }
        }
    }

    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(nope + rdim));
    std::vector<float> attn_o(static_cast<size_t>(T) * H * vdim, 0.0f);
    for (int h = 0; h < H; ++h) {
        const float* wk_h = w_kvb.data() + static_cast<size_t>(h) * (nope + vdim) * rkv;
        const float* wv_h = wk_h + static_cast<size_t>(nope) * rkv;
        std::vector<float> k_exp(static_cast<size_t>(T) * nope, 0.0f);
        std::vector<float> v_exp(static_cast<size_t>(T) * vdim, 0.0f);
        for (int j = 0; j < T; ++j) {
            for (int d = 0; d < nope; ++d) {
                double acc = 0.0;
                for (int r = 0; r < rkv; ++r) {
                    acc += static_cast<double>(c_kv[static_cast<size_t>(j) * rkv + r]) *
                           static_cast<double>(wk_h[static_cast<size_t>(d) * rkv + r]);
                }
                k_exp[static_cast<size_t>(j) * nope + d] = static_cast<float>(acc);
            }
            for (int d = 0; d < vdim; ++d) {
                double acc = 0.0;
                for (int r = 0; r < rkv; ++r) {
                    acc += static_cast<double>(c_kv[static_cast<size_t>(j) * rkv + r]) *
                           static_cast<double>(wv_h[static_cast<size_t>(d) * rkv + r]);
                }
                v_exp[static_cast<size_t>(j) * vdim + d] = static_cast<float>(acc);
            }
        }
        for (int t = 0; t < T; ++t) {
            const float* qnp = q_nope.data() + (static_cast<size_t>(t) * H + h) * nope;
            const float* qrp = q_rope.data() + (static_cast<size_t>(t) * H + h) * rdim;
            const auto& sel = sel_per_t[static_cast<size_t>(t)];
            std::vector<float> scores(sel.size());
            float m = sink[static_cast<size_t>(h)];
            for (size_t idx = 0; idx < sel.size(); ++idx) {
                const int j = sel[idx];
                double dot = 0.0;
                for (int d = 0; d < nope; ++d) dot += qnp[d] * k_exp[static_cast<size_t>(j) * nope + d];
                for (int d = 0; d < rdim; ++d) dot += qrp[d] * k_rope[static_cast<size_t>(j) * rdim + d];
                scores[idx] = static_cast<float>(dot) * sm_scale;
                m = std::max(m, scores[idx]);
            }
            float denom = std::exp(sink[static_cast<size_t>(h)] - m);
            float* op = attn_o.data() + (static_cast<size_t>(t) * H + h) * vdim;
            for (size_t idx = 0; idx < sel.size(); ++idx) {
                const int j = sel[idx];
                const float wt = std::exp(scores[idx] - m);
                denom += wt;
                for (int d = 0; d < vdim; ++d) op[d] += wt * v_exp[static_cast<size_t>(j) * vdim + d];
            }
            for (int d = 0; d < vdim; ++d) op[d] /= denom;
        }
    }

    std::vector<float> o_mix = attn_o;
    const int R = cfg.vha_rank;
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < vdim; ++d) {
            std::vector<float> ut_o(R, 0.0f);
            for (int r = 0; r < R; ++r) {
                for (int h = 0; h < H; ++h) {
                    ut_o[r] += U[static_cast<size_t>(h) * R + r] *
                               attn_o[(static_cast<size_t>(t) * H + h) * vdim + d];
                }
            }
            for (int h = 0; h < H; ++h) {
                float add = 0.0f;
                for (int r = 0; r < R; ++r) {
                    add += V[static_cast<size_t>(h) * R + r] * ut_o[r];
                }
                o_mix[(static_cast<size_t>(t) * H + h) * vdim + d] += add;
            }
        }
    }
    auto g_log = host_matmul_nt(qr, T, cfg.mla_q_lora_rank, w_gate, H * vdim);
    for (size_t i = 0; i < o_mix.size(); ++i) {
        o_mix[i] *= 1.0f / (1.0f + std::exp(-g_log[i]));
    }
    return host_matmul_nt(o_mix, T, H * vdim, w_o, D);
}

// ---------------------------------------------------------------------------
// Test 6: Absorbed Sparse MLA vs Dense Reference + Straddle + Rollback
// ---------------------------------------------------------------------------
void test_mla_dsa_sparse_vs_dense_and_full_pipeline() {
    std::cout << "[6/10] MLA-DSA dense bypass, straddling boundary, sparse vs dense, rollback...\n";
    // 6a. Dense bypass (T=40 <= bypass) with FP8 kv_a tail block [576, 128] -> [5, 1] scale
    auto cfg = Ernie55AttnConfig::mini_synthetic(128, 12, 24);
    cfg.mla_num_attention_heads = 64;
    cfg.mla_kv_lora_rank = 512;
    cfg.mla_qk_nope_head_dim = 192;
    cfg.mla_qk_rope_head_dim = 64;
    cfg.mla_v_head_dim = 256;
    cfg.mla_page_rows = 16;
    cfg.validate();

    auto w = make_mla_weights(cfg, true, 606);
    std::mt19937 rng(607);
    constexpr int T = 36;
    Array x_all = rand_bf16({T, cfg.hidden_size}, rng, 0.35f);
    mx::eval(x_all);

    // bypass_limit = 24 + 12 = 36 (full prefix covered)
    Ernie55MlaDsaState st_dense(cfg);
    Array out_dense = mla_dsa_forward(cfg, w, st_dense, x_all, 0, true);
    auto h_ref = host_mla_dense_ref(cfg, w, x_all);
    Array ref_arr(h_ref.data(), {T, cfg.hidden_size}, mx::float32);
    const float err_dense = max_abs_diff(out_dense, ref_arr);
    check(err_dense <= 2e-2f, "MLA-DSA 64-head absorbed vs unabsorbed dense FP32 ref (err=" +
                                  std::to_string(err_dense) + ")");

    // 6b. Sparse + straddling bypass boundary (index_topk=8, window=8 => bypass=16, T=36)
    auto cfg_sp = Ernie55AttnConfig::mini_synthetic(128, 8, 8);
    cfg_sp.mla_page_rows = 8;
    auto w_sp = make_mla_weights(cfg_sp, false, 608);
    Array x_sp = rand_bf16({36, cfg_sp.hidden_size}, rng, 0.35f);
    mx::eval(x_sp);

    // Straddling chunk [10..24) crosses bypass=16
    Ernie55MlaDsaState st_straddle(cfg_sp);
    Array o0 = mla_dsa_forward(cfg_sp, w_sp, st_straddle,
                               mx::slice(x_sp, {0, 0}, {10, cfg_sp.hidden_size}), 0, true);
    Array o1 = mla_dsa_forward(cfg_sp, w_sp, st_straddle,
                               mx::slice(x_sp, {10, 0}, {24, cfg_sp.hidden_size}), 10, true);
    Array o2 = mla_dsa_forward(cfg_sp, w_sp, st_straddle,
                               mx::slice(x_sp, {24, 0}, {36, cfg_sp.hidden_size}), 24, true);
    Array out_straddle = mx::concatenate({o0, o1, o2}, 0);

    // Compare against full single-shot prefill
    Ernie55MlaDsaState st_single(cfg_sp);
    Array out_single = mla_dsa_forward(cfg_sp, w_sp, st_single, x_sp, 0, true);
    check(bits_equal(out_straddle, out_single),
          "MLA-DSA straddling prefill must match single-shot at 0 ULP");

    // Verify truly sparse absorbed MLA (positions 16..35 with topk=8, window=8)
    // against independent host FP32 sparse unabsorbed reference
    auto h_sp_oracle = host_mla_sparse_ref(cfg_sp, w_sp, x_sp);
    const float err_sparse = max_abs_diff(
        out_single, Array(h_sp_oracle.data(), {36, cfg_sp.hidden_size}, mx::float32));
    check(err_sparse <= 2e-2f,
          "MLA-DSA sparse absorbed vs host sparse unabsorbed FP32 oracle (err=" +
              std::to_string(err_sparse) + ")");

    // Verify fast auto prefill path (exact_lanes=false) matches oracle within tolerance
    Ernie55MlaDsaState st_fast(cfg_sp);
    Array out_fast = mla_dsa_forward(cfg_sp, w_sp, st_fast, x_sp, 0, false);
    check(max_abs_diff(out_fast, Array(h_sp_oracle.data(), {36, cfg_sp.hidden_size}, mx::float32)) <=
              3e-2f,
          "MLA-DSA fast prefill (exact_lanes=false) vs host sparse FP32 oracle");

    // Verify sparse decode against dense reference when topk covers all keys (topk=32 >= 36-8)
    auto cfg_full = cfg_sp;
    cfg_full.index_topk = 32;  // bypass=40 >= 36
    Ernie55MlaDsaState st_full(cfg_full);
    Array out_cov = mla_dsa_forward(cfg_full, w_sp, st_full, x_sp, 0, true);
    auto h_sp_ref = host_mla_dense_ref(cfg_full, w_sp, x_sp);
    check(max_abs_diff(out_cov, Array(h_sp_ref.data(), {36, cfg_sp.hidden_size}, mx::float32)) <= 2e-2f,
          "MLA-DSA full coverage vs host dense FP32 oracle");

    // 6c. Rollback via truncate and capture_mark/restore_mark
    auto mark = st_single.capture_mark();
    (void)mla_dsa_forward(cfg_sp, w_sp, st_single,
                          mx::slice(x_sp, {0, 0}, {6, cfg_sp.hidden_size}), 36, true);
    check(st_single.total_tokens == 42, "MLA advance to 42");
    st_single.truncate(38);
    check(st_single.total_tokens == 38 && st_single.latent_pool.length() == 38, "MLA truncate to 38");
    st_single.restore_mark(mark);
    check(st_single.total_tokens == 36 && st_single.latent_pool.length() == 36, "MLA restore mark to 36");
    Array tok36_a = mla_dsa_forward(cfg_sp, w_sp, st_single,
                                    mx::slice(x_sp, {0, 0}, {1, cfg_sp.hidden_size}), 36, true);
    st_single.restore_mark(mark);
    Array tok36_b = mla_dsa_forward(cfg_sp, w_sp, st_single,
                                    mx::slice(x_sp, {0, 0}, {1, cfg_sp.hidden_size}), 36, true);
    check(bits_equal(tok36_a, tok36_b), "MLA-DSA rollback repeatability at 0 ULP");
}

// ---------------------------------------------------------------------------
// Test 7: W=1 vs W=4 ragged batch independence and 0-ULP parity
// ---------------------------------------------------------------------------
void test_batch_w4_independence_and_parity() {
    std::cout << "[7/10] W=1 vs W=4 ragged batch state independence and 0-ULP parity...\n";
    std::mt19937 rng(707);

    // 7a. HCA W=4 at ragged positions {5, 127, 128, 257}
    auto cfg = Ernie55AttnConfig::mini_synthetic(128, 128, 2048);
    auto wh = make_hca_weights(cfg, true, 708);
    const std::vector<int> h_pos = {5, 127, 128, 257};
    std::vector<Ernie55HcaState> h_ref_states;
    std::vector<Ernie55HcaState> h_bat_states;
    for (int i = 0; i < 4; ++i) {
        h_ref_states.emplace_back(cfg);
        h_bat_states.emplace_back(cfg);
        Array pre = rand_bf16({h_pos[static_cast<size_t>(i)], cfg.hidden_size}, rng, 0.3f);
        (void)hca_forward(cfg, wh, h_ref_states.back(), pre, 0, true);
        (void)hca_forward(cfg, wh, h_bat_states.back(), pre, 0, true);
    }

    Array x_h4 = rand_bf16({4, cfg.hidden_size}, rng, 0.35f);
    std::vector<Ernie55HcaState*> h_ptrs{&h_bat_states[0], &h_bat_states[1],
                                         &h_bat_states[2], &h_bat_states[3]};
    Array y_h4 = hca_forward_batch(cfg, wh, h_ptrs, x_h4, h_pos, true);
    for (int i = 0; i < 4; ++i) {
        Array x_l = mx::slice(x_h4, {i, 0}, {i + 1, cfg.hidden_size});
        Array y_l = hca_forward(cfg, wh, h_ref_states[static_cast<size_t>(i)],
                                x_l, h_pos[static_cast<size_t>(i)], true);
        Array y_4l = mx::slice(y_h4, {i, 0}, {i + 1, cfg.hidden_size});
        check(bits_equal(y_4l, y_l), "HCA W=4 lane " + std::to_string(i) + " must match W=1 at 0 ULP");
        check(h_bat_states[static_cast<size_t>(i)].total_tokens == h_pos[static_cast<size_t>(i)] + 1,
              "HCA W=4 lane state token count");
    }

    // 7b. MLA-DSA W=4 at ragged positions {10, 64, 2175, 2300}
    auto cfg_m = Ernie55AttnConfig::mini_synthetic(128, 128, 2048);
    cfg_m.mla_page_rows = 256;
    auto wm = make_mla_weights(cfg_m, true, 709);
    const std::vector<int> m_pos = {10, 64, 2175, 2300};
    std::vector<Ernie55MlaDsaState> m_ref_states;
    std::vector<Ernie55MlaDsaState> m_bat_states;
    for (int i = 0; i < 4; ++i) {
        m_ref_states.emplace_back(cfg_m);
        m_bat_states.emplace_back(cfg_m);
        Array pre = rand_bf16({m_pos[static_cast<size_t>(i)], cfg_m.hidden_size}, rng, 0.3f);
        (void)mla_dsa_forward(cfg_m, wm, m_ref_states.back(), pre, 0, true);
        (void)mla_dsa_forward(cfg_m, wm, m_bat_states.back(), pre, 0, true);
    }

    Array x_m4 = rand_bf16({4, cfg_m.hidden_size}, rng, 0.35f);
    std::vector<Ernie55MlaDsaState*> m_ptrs{&m_bat_states[0], &m_bat_states[1],
                                            &m_bat_states[2], &m_bat_states[3]};
    Array y_m4 = mla_dsa_forward_batch(cfg_m, wm, m_ptrs, x_m4, m_pos, true);
    for (int i = 0; i < 4; ++i) {
        Array x_l = mx::slice(x_m4, {i, 0}, {i + 1, cfg_m.hidden_size});
        Array y_l = mla_dsa_forward(cfg_m, wm, m_ref_states[static_cast<size_t>(i)],
                                    x_l, m_pos[static_cast<size_t>(i)], true);
        Array y_4l = mx::slice(y_m4, {i, 0}, {i + 1, cfg_m.hidden_size});
        check(bits_equal(y_4l, y_l), "MLA-DSA W=4 lane " + std::to_string(i) + " must match W=1 at 0 ULP");
        check(m_bat_states[static_cast<size_t>(i)].total_tokens == m_pos[static_cast<size_t>(i)] + 1,
              "MLA-DSA W=4 lane state token count");
    }
}

// ---------------------------------------------------------------------------
// Test 8: Multi-page (>16 pages) batch handoff for both HCA and MLA-DSA
// ---------------------------------------------------------------------------
void test_multi_page_16_plus_boundary() {
    std::cout << "[8/10] Multi-page (>16 pages) online-softmax handoff...\n";
    std::mt19937 rng(808);

    // 8a. HCA with 19 pages (page_rows=1, c_ratio=4, T=80 => 20 global rows = 20 pages > 16)
    auto cfg_h1 = Ernie55AttnConfig::mini_synthetic(4, 8, 16);
    cfg_h1.hca_global_page_rows = 1;
    auto cfg_h2 = cfg_h1;
    cfg_h2.hca_global_page_rows = 64;
    auto wh = make_hca_weights(cfg_h1, false, 809);
    Array xh = rand_bf16({80, cfg_h1.hidden_size}, rng, 0.3f);
    Ernie55HcaState st_h1(cfg_h1), st_h2(cfg_h2);
    Array yh1 = hca_forward(cfg_h1, wh, st_h1, xh, 0, true);
    Array yh2 = hca_forward(cfg_h2, wh, st_h2, xh, 0, true);
    check(st_h1.global_pool.page_count() == 20, "expected 20 HCA global pages");
    check(bits_equal(yh1, yh2), "HCA 20-page multi-batch must match 1-page at 0 ULP");

    // 8b. MLA-DSA with 18 pages (page_rows=8, T=140 => 18 pages > 16, both dense and sparse)
    auto cfg_m1 = Ernie55AttnConfig::mini_synthetic(128, 16, 32);
    cfg_m1.mla_page_rows = 8;
    auto cfg_m2 = cfg_m1;
    cfg_m2.mla_page_rows = 256;
    auto wm = make_mla_weights(cfg_m1, false, 810);
    Array xm = rand_bf16({140, cfg_m1.hidden_size}, rng, 0.3f);
    Ernie55MlaDsaState st_m1(cfg_m1), st_m2(cfg_m2);
    Array ym1 = mla_dsa_forward(cfg_m1, wm, st_m1, xm, 0, true);
    Array ym2 = mla_dsa_forward(cfg_m2, wm, st_m2, xm, 0, true);
    check(st_m1.latent_pool.page_count() == 18, "expected 18 MLA latent pages");
    check(bits_equal(ym1, ym2), "MLA-DSA 18-page multi-batch must match 1-page at 0 ULP");

    // 8c. Multi-batch sparse MLA (>16 pages, page_rows=4, T=96 => 24 pages across 2 batches)
    // with 32 heads (4 head groups) and sparse indices spanning both batches so many 8-slot
    // chunks hit any_ok == false. Verify 0-ULP parity vs 1-page and exact FP32 kernel oracle.
    auto cfg_sp1 = Ernie55AttnConfig::mini_synthetic(128, 8, 12);
    cfg_sp1.mla_num_attention_heads = 32;
    cfg_sp1.mla_page_rows = 4;
    cfg_sp1.validate();
    auto cfg_sp2 = cfg_sp1;
    cfg_sp2.mla_page_rows = 256;
    auto w_sp = make_mla_weights(cfg_sp1, false, 811);
    Array x_sp = rand_bf16({96, cfg_sp1.hidden_size}, rng, 0.35f);
    mx::eval(x_sp);
    Ernie55MlaDsaState st_sp1(cfg_sp1), st_sp2(cfg_sp2);
    Array y_sp1 = mla_dsa_forward(cfg_sp1, w_sp, st_sp1, x_sp, 0, true);
    Array y_sp2 = mla_dsa_forward(cfg_sp2, w_sp, st_sp2, x_sp, 0, true);
    check(st_sp1.latent_pool.page_count() == 24, "expected 24 MLA latent pages (page_rows=4, T=96)");
    check(bits_equal(y_sp1, y_sp2),
          "MLA-DSA 24-page sparse multi-batch must match 1-page at 0 ULP");
    {
        constexpr int kT = 96;
        constexpr int kH = 32;
        constexpr int kRkv = 128;
        constexpr int kRope = 64;
        constexpr int kPageRows = 4;
        constexpr int kMSel = 20;
        Array qa = rand_bf16({kT, kH, kRkv}, rng, 0.3f);
        Array qr = rand_bf16({kT, kH, kRope}, rng, 0.3f);
        Array sink = rand_f32({kH}, rng, 0.5f);
        Array kv = rand_bf16({kT, kRkv + kRope}, rng, 0.3f);
        mx::eval({qa, qr, sink, kv});

        PagedBf16Pool pool(kRkv + kRope, kPageRows, 1024);
        pool.append(kv);
        std::vector<const PagedBf16Page*> pages;
        for (size_t p = 0; p < pool.page_count(); ++p) pages.push_back(pool.page_ptr(p));
        check(pages.size() == 24, "expected 24 pages in direct sparse multi-batch pool");

        std::vector<int32_t> sel(static_cast<size_t>(kT) * kMSel, -1);
        std::vector<int32_t> pos(kT);
        for (int t = 0; t < kT; ++t) {
            pos[static_cast<size_t>(t)] = t;
            int k = 0;
            for (int j : {0, 3, 17, 29, 41, 55, 66, 72, 80, 91}) {
                if (j <= t && k < kMSel) sel[static_cast<size_t>(t) * kMSel + k++] = j;
            }
            if (k < kMSel) sel[static_cast<size_t>(t) * kMSel + k++] = t;
        }
        Array sel_arr(sel.data(), {kT, kMSel}, mx::int32);
        Array pos_arr(pos.data(), {kT}, mx::int32);
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(64 + kRope));

        std::optional<Array> m_run, l_run, acc_run;
        Array out(0.0f);
        for (size_t p0 = 0; p0 < pages.size(); p0 += 16) {
            const bool first_b = (p0 == 0);
            const bool last_b = (p0 + 16 >= pages.size());
            const int b_start = static_cast<int>(p0) * kPageRows;
            int b_rows = 0;
            for (size_t p = p0; p < std::min(pages.size(), p0 + 16); ++p) {
                b_rows += pool.page_valid_rows(p, kT);
            }
            std::optional<Array> m_n, l_n, a_n;
            Array res = detail::run_mla_sparse_batch(
                qa, qr, sink, sel_arr, pos_arr, pages, p0, b_rows, b_start,
                kRkv, kRope, sm_scale, false, first_b, last_b,
                m_run ? &*m_run : nullptr, l_run ? &*l_run : nullptr,
                acc_run ? &*acc_run : nullptr, m_n, l_n, a_n);
            if (last_b) {
                out = std::move(res);
            } else {
                m_run = std::move(m_n);
                l_run = std::move(l_n);
                acc_run = std::move(a_n);
            }
        }
        auto qa_f = to_f32_vec(qa);
        auto qr_f = to_f32_vec(qr);
        auto kv_f = to_f32_vec(kv);
        auto sk_f = to_f32_vec(sink);
        auto op_f = to_f32_vec(out);
        float max_err = 0.0f;
        for (int t = 0; t < kT; ++t) {
            for (int h = 0; h < kH; ++h) {
                float m = sk_f[static_cast<size_t>(h)];
                std::vector<int> valid;
                std::vector<float> scores;
                for (int s = 0; s < kMSel; ++s) {
                    const int j = sel[static_cast<size_t>(t) * kMSel + s];
                    if (j < 0 || j > t) continue;
                    double dot = 0.0;
                    for (int d = 0; d < kRkv; ++d) {
                        dot += qa_f[(static_cast<size_t>(t) * kH + h) * kRkv + d] *
                               kv_f[static_cast<size_t>(j) * (kRkv + kRope) + d];
                    }
                    for (int d = 0; d < kRope; ++d) {
                        dot += qr_f[(static_cast<size_t>(t) * kH + h) * kRope + d] *
                               kv_f[static_cast<size_t>(j) * (kRkv + kRope) + kRkv + d];
                    }
                    const float sc = static_cast<float>(dot) * sm_scale;
                    m = std::max(m, sc);
                    valid.push_back(j);
                    scores.push_back(sc);
                }
                float denom = std::exp(sk_f[static_cast<size_t>(h)] - m);
                std::vector<float> acc(kRkv, 0.0f);
                for (size_t i = 0; i < valid.size(); ++i) {
                    const float wt = std::exp(scores[i] - m);
                    denom += wt;
                    for (int d = 0; d < kRkv; ++d) {
                        acc[static_cast<size_t>(d)] +=
                            wt * kv_f[static_cast<size_t>(valid[i]) * (kRkv + kRope) + d];
                    }
                }
                for (int d = 0; d < kRkv; ++d) {
                    const float err = std::abs(
                        op_f[(static_cast<size_t>(t) * kH + h) * kRkv + d] -
                        acc[static_cast<size_t>(d)] / denom);
                    max_err = std::max(max_err, err);
                }
            }
        }
        check(max_err <= 2e-3f,
              "MLA-DSA 24-page sparse multi-batch kernel vs FP32 reference (err=" +
                  std::to_string(max_err) + ")");
    }

    // 8d. Indexer NaN guard for both SIMD (h_idx=16) and scalar fallback (h_idx=4) kernels.
    for (int h_idx : {16, 4}) {
        constexpr int d_idx = 64;
        constexpr int rows_p = 12;
        Array iq_nan = mx::ones({1, h_idx, d_idx}, mx::bfloat16);
        std::vector<float> u_vals(static_cast<size_t>(h_idx), 1.0f);
        u_vals[0] = std::numeric_limits<float>::quiet_NaN();
        Array u_nan(u_vals.data(), {1, h_idx}, mx::float32);
        Array page_k = mx::ones({rows_p, d_idx}, mx::bfloat16);
        const int32_t old_cnt = rows_p;
        Array old_arr(&old_cnt, {1}, mx::int32);
        Array keys = detail::indexer_page_keys(iq_nan, u_nan, page_k, old_arr, 0);
        Array keys_c = mx::contiguous(keys);
        mx::eval(keys_c);
        const uint64_t* kptr = keys_c.data<uint64_t>();
        bool all_max = true;
        for (int i = 0; i < rows_p; ++i) {
            if (kptr[i] != 0xFFFFFFFFFFFFFFFFULL) all_max = false;
        }
        // Verify all 8d checks passed.
        check(all_max, "indexer_page_keys must map NaN sum to UINT64_MAX for h_idx=" +
                           std::to_string(h_idx));
    }
}

// ---------------------------------------------------------------------------
// Test 9: Reference 0-ULP parity, multi-page Split-K W=4, NaN-poisoned tail pool
// ---------------------------------------------------------------------------
void test_ref_parity_splitk_and_nan_pool() {
    std::cout << "[9/10] Reference 0-ULP parity, multi-page Split-K W=4, NaN tail pool...\n";
    std::mt19937 rng(909);

    // 9a. Reference per-group loop vs 3D fused grouped_o_proj_3d at 0 ULP.
    {
        auto cfg = Ernie55AttnConfig::mini_synthetic(128, 16, 32);
        cfg.num_attention_heads = 32; cfg.head_dim = 128; cfg.o_groups = 4; cfg.o_lora_rank = 128;
        cfg.validate();
        auto w = make_hca_weights(cfg, true, 910);
        const auto& groups = w.o_group_weights(cfg);
        Array o_mix = rand_bf16({5, cfg.num_attention_heads, cfg.head_dim}, rng, 0.4f);
        Array qr = rand_bf16({5, cfg.q_lora_rank}, rng, 0.4f);
        mx::eval({o_mix, qr});
        const int g_in = cfg.hca_o_group_in_dim();
        Array grouped = mx::reshape(o_mix, {5, cfg.o_groups, g_in});
        std::vector<Array> ref_parts;
        for (int g = 0; g < cfg.o_groups; ++g) {
            ref_parts.push_back(ernie55_linear(mx::squeeze(mx::slice(grouped, {0, g, 0}, {5, g + 1, g_in}), 1),
                                               groups[static_cast<size_t>(g)], true, mx::bfloat16));
        }
        Array ref_gate = mx::astype(mx::sigmoid(ernie55_linear(qr, w.gate_proj, true, mx::float32)), mx::bfloat16);
        Array ref = ernie55_linear(mx::multiply(mx::concatenate(ref_parts, -1), ref_gate), w.o_proj, true, mx::bfloat16);
        check(bits_equal(hca_output_from_mixed(cfg, w, o_mix, qr, true), ref),
              "3D o_group projection must match per-group reference loop at 0 ULP");
    }

    // 9b. Multi-split HCA (n_global > 128) and 20-page MLA Split-K (m_sel > 128) W=4 vs W=1 at 0 ULP.
    {
        auto cfg = Ernie55AttnConfig::mini_synthetic(4, 16, 160);
        cfg.hca_global_page_rows = 128; cfg.mla_page_rows = 32; cfg.validate();
        auto wh = make_hca_weights(cfg, true, 911);
        const std::vector<int> h_pos{200, 560, 600, 680};
        std::vector<Ernie55HcaState> href, hbat;
        for (int l = 0; l < 4; ++l) {
            href.emplace_back(cfg); hbat.emplace_back(cfg);
            const int ng = h_pos[static_cast<size_t>(l)] / cfg.compress_ratio;
            for (int r0 = 0; r0 < ng; r0 += 128) {
                Array gp = rand_bf16({std::min(128, ng - r0), cfg.head_dim}, rng, 0.25f);
                mx::eval(gp); href.back().global_pool.append(gp); hbat.back().global_pool.append(mx::copy(gp));
            }
            Array sw = rand_bf16({cfg.sliding_window, cfg.head_dim}, rng, 0.25f);
            mx::eval(sw);
            href.back().swa_ring.write_rows(h_pos[static_cast<size_t>(l)] - cfg.sliding_window, sw);
            hbat.back().swa_ring.write_rows(h_pos[static_cast<size_t>(l)] - cfg.sliding_window, mx::copy(sw));
            href.back().total_tokens = hbat.back().total_tokens = h_pos[static_cast<size_t>(l)];
        }
        Array x4 = rand_bf16({4, cfg.hidden_size}, rng, 0.3f);
        Array yh4 = hca_forward_batch(cfg, wh, {&hbat[0], &hbat[1], &hbat[2], &hbat[3]}, x4, h_pos, true);
        for (int l = 0; l < 4; ++l)
            check(bits_equal(mx::slice(yh4, {l, 0}, {l + 1, cfg.hidden_size}),
                             hca_forward(cfg, wh, href[static_cast<size_t>(l)],
                                         mx::slice(x4, {l, 0}, {l + 1, cfg.hidden_size}), h_pos[static_cast<size_t>(l)], true)),
                  "HCA multi-split W=4 == W=1");
        auto wm = make_mla_weights(cfg, true, 912);
        const std::vector<int> m_pos{600, 610, 620, 630};
        std::vector<Ernie55MlaDsaState> mref, mbat;
        for (int l = 0; l < 4; ++l) {
            mref.emplace_back(cfg); mbat.emplace_back(cfg);
            const int n = m_pos[static_cast<size_t>(l)];
            for (int r0 = 0; r0 < n; r0 += 32) {
                const int take = std::min(32, n - r0);
                Array lp = rand_bf16({take, cfg.mla_latent_stride()}, rng, 0.2f), ip = rand_bf16({take, cfg.index_head_dim}, rng, 0.2f);
                mx::eval({lp, ip});
                mref.back().latent_pool.append(lp); mref.back().index_k_pool.append(ip);
                mbat.back().latent_pool.append(mx::copy(lp)); mbat.back().index_k_pool.append(mx::copy(ip));
            }
            mref.back().total_tokens = mbat.back().total_tokens = n;
        }
        Array ym4 = mla_dsa_forward_batch(cfg, wm, {&mbat[0], &mbat[1], &mbat[2], &mbat[3]}, x4, m_pos, true);
        for (int l = 0; l < 4; ++l)
            check(bits_equal(mx::slice(ym4, {l, 0}, {l + 1, cfg.hidden_size}),
                             mla_dsa_forward(cfg, wm, mref[static_cast<size_t>(l)],
                                             mx::slice(x4, {l, 0}, {l + 1, cfg.hidden_size}), m_pos[static_cast<size_t>(l)], true)),
                  "MLA 20-page Split-K W=4 == W=1");

        // MLA 14->15 page boundary (pos=447, page_rows=32, window=160 > 128): seq=1, 8, 20 exact 0-ULP at anchor.
        auto cfg_b = Ernie55AttnConfig::mini_synthetic(128, 160, 160);
        cfg_b.mla_page_rows = 32; cfg_b.validate();
        auto wb = make_mla_weights(cfg_b, true, 913);
        Ernie55MlaDsaState st_b0(cfg_b);
        for (int r0 = 0; r0 < 447; r0 += 32) {
            const int take = std::min(32, 447 - r0);
            Array lp = rand_bf16({take, cfg_b.mla_latent_stride()}, rng, 0.2f), ip = rand_bf16({take, cfg_b.index_head_dim}, rng, 0.2f);
            mx::eval({lp, ip}); st_b0.latent_pool.append(lp); st_b0.index_k_pool.append(ip);
        }
        st_b0.total_tokens = 447;
        auto mark_b = st_b0.capture_mark();
        Array xb20 = rand_bf16({20, cfg_b.hidden_size}, rng, 0.3f);
        mx::eval(xb20);
        Array y_s1 = mla_dsa_forward(cfg_b, wb, st_b0, mx::slice(xb20, {0, 0}, {1, cfg_b.hidden_size}), 447, true);
        st_b0.restore_mark(mark_b);
        Array y_s8 = mx::slice(mla_dsa_forward(cfg_b, wb, st_b0, mx::slice(xb20, {0, 0}, {8, cfg_b.hidden_size}), 447, true),
                               {0, 0}, {1, cfg_b.hidden_size});
        st_b0.restore_mark(mark_b);
        Array y_s20 = mx::slice(mla_dsa_forward(cfg_b, wb, st_b0, xb20, 447, true), {0, 0}, {1, cfg_b.hidden_size});
        check(bits_equal(y_s1, y_s8) && bits_equal(y_s1, y_s20),
              "MLA 14->15 page boundary (window=160) seq=1/8/20 must match at 0 ULP");
    }

    // 9c. NaN-poisoned tail pool regression across step=1..64.
    {
        auto cfg = Ernie55AttnConfig::mini_synthetic(128, 4, 8);
        cfg.index_n_heads = 16; cfg.index_head_dim = 128; cfg.mla_page_rows = 64;
        PagedBf16Pool pool(128, 64, 1024);
        Array nan_page = mx::full({64, 128}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
        mx::eval(nan_page);
        for (int step : {1, 7, 16, 31, 32, 33, 48, 64}) {
            pool.reset();
            Array valid = rand_bf16({step, 128}, rng, 0.3f);
            Array page = (step < 64) ? mx::slice_update(nan_page, valid, {0, 0}, {step, 128}) : valid;
            mx::eval(page); pool.append(page); pool.truncate(step);
            const int qn = std::max(1, std::min(step, 20));
            Array iq = rand_bf16({qn, 16, 128}, rng, 0.3f), u = rand_f32({qn, 16}, rng, 0.3f);
            std::vector<int> qpos(static_cast<size_t>(qn));
            for (int i = 0; i < qn; ++i) qpos[static_cast<size_t>(i)] = step - qn + i;
            check(bits_equal(select_mla_dsa_indices(cfg, iq, u, pool, qpos, true),
                             select_mla_dsa_indices(cfg, iq, u, pool, qpos, false)),
                  "NaN-poisoned pool exact vs fast mismatch at step=" + std::to_string(step));
        }
    }
}

Array rms_norm_reference(const Array& x, const std::optional<Array>& weight, float eps,
                         mx::Dtype out_dtype) {
    Array xf = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    Array var = mx::mean(mx::square(xf), -1, true);
    Array normed = mx::multiply(xf, mx::rsqrt(mx::add(var, Array(eps, mx::float32))));
    if (weight.has_value()) {
        Array wf = weight->dtype() == mx::float32 ? *weight : mx::astype(*weight, mx::float32);
        normed = mx::multiply(normed, wf);
    }
    return normed.dtype() == out_dtype ? normed : mx::astype(normed, out_dtype);
}

void test_hca_q_rms_norm_bits_and_guards() {
    check(mx::default_device() == mx::Device::gpu, "HCA Q RMSNorm test requires Metal GPU");
    constexpr float eps = 1e-6f;
    std::mt19937 rng(8701u);

    // Production 3D shapes, lazy 3D reshape, and single-row [1, 512] 2D shape.
    {
        const Array x1 = mx::astype(
            mx::random::normal({1, 512}, mx::float32, 0.f, 2.f, mx::random::key(0x87010000u)),
            mx::bfloat16);
        mx::eval(x1);
        const uint64_t before = hca_q_rms_norm_dispatches;
        const Array got = rms_norm_hca_q_512(x1, eps);
        const Array ref = rms_norm_reference(x1, std::nullopt, eps, mx::bfloat16);
        check(hca_q_rms_norm_dispatches == before + 1, "HCA Q RMSNorm dispatches on [1, 512]");
        check(bits_equal(got, ref), "HCA Q RMSNorm matches stock bitwise on [1, 512]");
    }
    {
        // Lazy 3D reshape from a matmul mirrors the production q_up -> q_heads path.
        const Array a = rand_bf16({4, 64}, rng, 0.5f);
        const Array b = rand_bf16({64, 4 * 512}, rng, 0.5f);
        mx::eval(a, b);
        const Array q_heads_lazy = mx::reshape(mx::matmul(a, b), {4, 4, 512});
        const uint64_t before = hca_q_rms_norm_dispatches;
        const Array got = rms_norm_hca_q_512(q_heads_lazy, eps);
        const Array ref = rms_norm_reference(q_heads_lazy, std::nullopt, eps, mx::bfloat16);
        check(hca_q_rms_norm_dispatches == before + 1, "HCA Q RMSNorm dispatches on lazy 3D reshape");
        check(bits_equal(got, ref), "HCA Q RMSNorm matches stock bitwise on lazy 3D reshape");
    }
    for (int rows : {1, 4, 17, 64, 512, 1024}) {
        const int heads = (rows >= 512) ? 64 : 4;
        const Array x = mx::astype(
            mx::random::normal({rows, heads, 512}, mx::float32, 0.f, 2.f,
                               mx::random::key(0x87010000u + static_cast<uint32_t>(rows))),
            mx::bfloat16);
        mx::eval(x);
        const uint64_t before = hca_q_rms_norm_dispatches;
        const Array got = rms_norm_hca_q_512(x, eps);
        const Array ref = rms_norm_reference(x, std::nullopt, eps, mx::bfloat16);
        check(hca_q_rms_norm_dispatches == before + 1,
              "HCA Q RMSNorm dispatches fused kernel at M=" + std::to_string(rows));
        check(bits_equal(got, ref),
              "HCA Q RMSNorm matches stock bitwise at M=" + std::to_string(rows));
    }

    // Offset view, finite values, signed zero and qNaN propagation.
    {
        std::vector<float> buf(6u * 516u, 0.5f);
        for (size_t i = 0; i < buf.size(); ++i) {
            buf[i] = std::sin(static_cast<float>(i) * 0.13f) * 3.0f;
        }
        // Row 1 (sliced row 0): signed zero at col 0 (sliced col 0).
        buf[1u * 516u + 2u] = -0.0f;
        // Row 2 (sliced row 1): qNaN at col 5 (sliced col 3).
        buf[2u * 516u + 5u] = std::numeric_limits<float>::quiet_NaN();
        const Array padded = mx::astype(Array(buf.data(), {6, 516}, mx::float32), mx::bfloat16);
        const Array sliced = mx::slice(padded, {1, 2}, {5, 514});
        mx::eval(padded, sliced);
        const uint64_t before = hca_q_rms_norm_dispatches;
        const Array got = rms_norm_hca_q_512(sliced, eps);
        const Array ref = rms_norm_reference(sliced, std::nullopt, eps, mx::bfloat16);
        mx::eval(got, ref);
        mx::synchronize();
        check(hca_q_rms_norm_dispatches == before + 1, "offset view dispatches fused HCA Q RMSNorm");
        check(bits_equal(got, ref), "offset view, -0.0f and qNaN match stock bitwise");
        const auto* raw = got.data<uint16_t>();
        check(raw[0] == 0x8000u, "HCA Q RMSNorm preserves -0.0f sign bit");
        check((raw[512] & 0x7fffu) > 0x7f80u, "HCA Q RMSNorm propagates qNaN across the row");
    }

    // Ineligible shapes, 1D inputs, transposed views, dtypes, weighted calls and empty inputs must not dispatch.
    {
        const uint64_t before = hca_q_rms_norm_dispatches;
        const Array w512 = rand_bf16({512}, rng, 0.5f);
        const Array x1d = rand_bf16({512}, rng, 0.5f);
        const Array x512 = rand_bf16({4, 512}, rng, 0.5f);
        const Array x256 = rand_bf16({4, 256}, rng, 0.5f);
        const Array xf32 = rand_f32({4, 512}, rng, 0.5f);
        const Array empty = mx::zeros({0, 64, 512}, mx::bfloat16);
        const Array t_src = rand_bf16({512, 4}, rng, 0.5f);
        mx::eval(w512, x1d, x512, x256, xf32, empty, t_src);
        const Array t_eval = mx::transpose(t_src);
        mx::eval(t_eval);
        const Array t_lazy = mx::transpose(mx::add(t_src, mx::zeros({512, 4}, mx::bfloat16)));

        check(bits_equal(rms_norm_hca_q_512(x1d, eps),
                         rms_norm_reference(x1d, std::nullopt, eps, mx::bfloat16)),
              "1D [512] HCA Q RMSNorm falls back to stock bits");
        check(bits_equal(rms_norm(x1d, std::nullopt, eps, mx::bfloat16),
                         rms_norm_reference(x1d, std::nullopt, eps, mx::bfloat16)),
              "1D [512] generic rms_norm retains stock bits");
        check(bits_equal(rms_norm_hca_q_512(t_eval, eps),
                         rms_norm_reference(t_eval, std::nullopt, eps, mx::bfloat16)),
              "evaluated transpose([512, 4]) falls back to stock bits");
        check(bits_equal(rms_norm(t_eval, std::nullopt, eps, mx::bfloat16),
                         rms_norm_reference(t_eval, std::nullopt, eps, mx::bfloat16)),
              "evaluated transpose([512, 4]) generic rms_norm retains stock bits");
        check(bits_equal(rms_norm(t_lazy, std::nullopt, eps, mx::bfloat16),
                         rms_norm_reference(t_lazy, std::nullopt, eps, mx::bfloat16)),
              "lazy transpose([512, 4]) generic rms_norm retains stock bits");
        check(bits_equal(rms_norm(x512, w512, eps, mx::bfloat16),
                         rms_norm_reference(x512, w512, eps, mx::bfloat16)),
              "weighted RMSNorm retains stock bits");
        check(bits_equal(rms_norm_hca_q_512(x256, eps),
                         rms_norm_reference(x256, std::nullopt, eps, mx::bfloat16)),
              "head_dim=256 HCA Q RMSNorm retains stock bits");
        check(bits_equal(rms_norm_hca_q_512(xf32, eps),
                         rms_norm_reference(xf32, std::nullopt, eps, mx::bfloat16)),
              "FP32 input HCA Q RMSNorm retains stock bits");
        check(bits_equal(rms_norm(x512, std::nullopt, eps, mx::float32),
                         rms_norm_reference(x512, std::nullopt, eps, mx::float32)),
              "FP32 output RMSNorm retains stock bits");
        const Array empty_out = rms_norm_hca_q_512(empty, eps);
        mx::eval(empty_out);
        check(empty_out.shape() == mx::Shape{0, 64, 512}, "empty HCA Q RMSNorm retains shape");
        check(hca_q_rms_norm_dispatches == before,
              "ineligible shapes, 1D, transposed views, dtypes, weights and empty inputs never dispatch");
    }

    // Poisoned qNaN output buffer address reuse and single-CB deterministic peak reduction.
    {
        constexpr int rows = 64;
        const Array x = mx::astype(
            mx::random::normal({rows, 64, 512}, mx::float32, 0.f, 2.f, mx::random::key(0x87019999u)),
            mx::bfloat16);
        mx::eval(x);
        mx::synchronize();

        const Array ref = rms_norm_reference(x, std::nullopt, eps, mx::bfloat16);
        mx::eval(ref);
        mx::synchronize();
        mx::clear_cache();

        uintptr_t poisoned = 0;
        {
            const std::vector<uint16_t> qnan_bits(static_cast<size_t>(rows) * 64u * 512u, 0x7fc1u);
            const Array bits_arr(qnan_bits.data(), {rows, 64, 512}, mx::uint16);
            const Array buf = mx::view(bits_arr, mx::bfloat16);
            mx::eval(buf);
            mx::synchronize();
            check(buf.data<uint16_t>()[0] == 0x7fc1u, "poison buffer holds real BF16 qNaN bits");
            poisoned = reinterpret_cast<uintptr_t>(buf.data<uint16_t>());
        }
        const Array got = rms_norm_hca_q_512(x, eps);
        mx::eval(got);
        mx::synchronize();
        check(reinterpret_cast<uintptr_t>(got.data<uint16_t>()) == poisoned,
              "HCA Q RMSNorm reuses the qNaN poisoned output allocation");
        check(bits_equal(got, ref), "HCA Q RMSNorm overwrites the entire poisoned output");

        const auto net_peak = [&](bool fused) {
            mx::synchronize();
            mx::clear_cache();
            const size_t active = mx::get_active_memory();
            mx::reset_peak_memory();
            const Array out = fused ? rms_norm_hca_q_512(x, eps)
                                    : rms_norm_reference(x, std::nullopt, eps, mx::bfloat16);
            mx::eval(out);
            mx::synchronize();
            return mx::get_peak_memory() - active;
        };
        const size_t ref_peak = net_peak(false);
        const size_t fused_peak = net_peak(true);
        std::cout << "HCA Q RMSNorm net MLX peak: " << ref_peak << " -> " << fused_peak << " bytes\n";
        check(ref_peak >= fused_peak + 20u * 1024u * 1024u,
              "fused HCA Q RMSNorm removes FP32 intermediates in single CB");
    }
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
    mx::eval({ac, bc});
    mx::synchronize();
    if (ac.shape() != bc.shape() || ac.dtype() != bc.dtype() || ac.nbytes() != bc.nbytes()) {
        return false;
    }
    if (ac.nbytes() == 0) return true;
    return std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
}

void test_fused_vha_q_rms_rope_and_gate_mul() {
    std::cout << "[10/10] Fused VHA+invRoPE, HCA Q RMSNorm+RoPE, gate_sigmoid_bf16_mul...\n";
    check(mx::default_device() == mx::Device::gpu, "fused attention tests require Metal GPU");
    std::mt19937 rng(10701u);

    const Array yarn_freqs = detail::yarn_inv_freqs_gpu(64, 160000.0f, 65536, 16.0f, 32, 1);
    const Array u64 = rand_bf16({64, 16}, rng, 0.37f);
    const Array v64 = rand_bf16({64, 16}, rng, 0.31f);
    mx::eval({yarn_freqs, u64, v64});

    // ------------------------------------------------------------------
    // vha_rope: apply_vha_coalesced_opt_rope
    // ------------------------------------------------------------------
    {
        // Env off -> 0 dispatches.
        {
            ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
            const Array o = rand_bf16({4, 64, 512}, rng, 0.6f);
            const std::vector<int> pos{1000000, 1000001, 1000002, 1000003};
            const uint64_t before = vha_fused_dispatches;
            Array out = apply_vha_coalesced_opt_rope(o, u64, v64, &yarn_freqs, &pos, 448, 64, true, true);
            mx::eval(out);
            check(vha_fused_dispatches == before,
                  "VESPERFORGE_ERNIE55_FUSED_OPS=0 must not dispatch fused VHA");
        }

        // CPU device -> 0 dispatches (GPU-only stock fallback is built lazily without CPU eval).
        {
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            ScopedDevice cpu_dev(mx::Device::cpu);
            const Array o = rand_bf16({2, 64, 512}, rng, 0.6f);
            const std::vector<int> pos{1000000, 1000001};
            const uint64_t before = vha_fused_dispatches;
            Array out = apply_vha_coalesced_opt_rope(o, u64, v64, &yarn_freqs, &pos, 448, 64, true, true);
            check(out.shape() == o.shape(), "CPU device fused VHA fallback keeps output shape");
            check(vha_fused_dispatches == before,
                  "CPU device must not dispatch fused VHA");
        }

        // Signed-zero reduction parity: all-(-0.0f) o with +1.0f U and V, no RoPE.
        {
            const std::vector<float> neg_zero(2u * 64u * 16u, -0.0f);
            const Array o_nz = mx::astype(Array(neg_zero.data(), {2, 64, 16}, mx::float32), mx::bfloat16);
            const Array u_one = mx::ones({64, 16}, mx::bfloat16);
            const Array v_one = mx::ones({64, 16}, mx::bfloat16);
            mx::eval({o_nz, u_one, v_one});
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            const uint64_t before = vha_fused_dispatches;
            const Array got = apply_vha_coalesced_opt_rope(o_nz, u_one, v_one);
            check(vha_fused_dispatches == before + 1u, "vha_rope dispatches on signed-zero fixture");
            const Array ref = [&] {
                ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
                return apply_vha_coalesced_opt_rope(o_nz, u_one, v_one);
            }();
            check(memcmp_equal(got, ref),
                  "vha_rope all-(-0.0f) with +1.0f U/V must match stock at 0 ULP");
        }

        // Short inv_freqs table and invalid RoPE bounds must throw std::invalid_argument under both env states.
        for (const char* flag : {"1", "0"}) {
            ScopedEnv env("VESPERFORGE_ERNIE55_FUSED_OPS", flag);
            const Array o = rand_bf16({2, 64, 512}, rng, 0.5f);
            const Array short_freqs = detail::yarn_inv_freqs_gpu(62, 160000.0f, 65536, 16.0f, 32, 1);
            const std::vector<int> pos{10, 11};
            auto expect_invalid = [&](auto&& fn, const std::string& label) {
                bool threw = false;
                try {
                    auto y = fn();
                    (void)y;
                } catch (const std::invalid_argument&) {
                    threw = true;
                }
                check(threw, label + " (VESPERFORGE_ERNIE55_FUSED_OPS=" + std::string(flag) + ")");
            };
            expect_invalid(
                [&] { return apply_partial_rope_positions(o, short_freqs, pos, 448, 64, true, true); },
                "apply_partial_rope_positions rejects short inv_freqs (31 < 32)");
            expect_invalid(
                [&] { return apply_vha_coalesced_opt_rope(o, u64, v64, &short_freqs, &pos, 448, 64, true, true); },
                "vha_rope rejects short inv_freqs (31 < 32)");
            expect_invalid(
                [&] { return rms_norm_hca_q_512_rope(o, short_freqs, pos, 448, 64, true, false, 1e-6f); },
                "hca_q_rms_rope rejects short inv_freqs (31 < 32)");
            expect_invalid(
                [&] { return apply_partial_rope_positions(o, yarn_freqs, pos, 500, 64, true, false); },
                "apply_partial_rope_positions rejects out-of-bounds rope_offset");
            expect_invalid(
                [&] { return apply_vha_coalesced_opt_rope(o, u64, v64, &yarn_freqs, &pos, 2147483632, 64, true, true); },
                "vha_rope rejects overflowing rope_offset (2147483632 + 64)");
            expect_invalid(
                [&] { return apply_vha_coalesced_opt_rope(o, u64, v64, &yarn_freqs, &pos, 448, -16, true, true); },
                "vha_rope rejects negative rope_dim (-16)");
        }

        // Ineligible shapes -> 0 dispatches.
        {
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            const uint64_t before = vha_fused_dispatches;
            const Array u32 = rand_bf16({32, 16}, rng, 0.3f);
            const Array v32 = rand_bf16({32, 16}, rng, 0.3f);
            const Array o32 = rand_bf16({2, 32, 64}, rng, 0.5f);
            const Array o24 = rand_bf16({2, 64, 24}, rng, 0.5f);
            const Array o_empty = mx::zeros({0, 64, 512}, mx::bfloat16);
            const Array o_non_inter = rand_bf16({2, 64, 512}, rng, 0.5f);
            const std::vector<int> pos2{10, 11};
            mx::eval(apply_vha_coalesced_opt_rope(o32, u32, v32));
            mx::eval(apply_vha_coalesced_opt_rope(o24, u64, v64));
            mx::eval(apply_vha_coalesced_opt_rope(o_empty, u64, v64));
            mx::eval(apply_vha_coalesced_opt_rope(o_non_inter, u64, v64, &yarn_freqs, &pos2, 448, 64, false, true));
            check(vha_fused_dispatches == before,
                  "ineligible VHA shapes (h!=64, d%16!=0, empty, non-interleaved) must not dispatch");
        }

        // Enabled on GPU for rows in {1, 2, 3, 7, 16, 17} at start_pos = 1000000: VHA-only + VHA+invRoPE.
        {
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            const uint64_t before = vha_fused_dispatches;
            for (int rows : {1, 2, 3, 7, 16, 17}) {
                std::vector<int> pos(static_cast<size_t>(rows));
                for (int i = 0; i < rows; ++i) pos[static_cast<size_t>(i)] = 1000000 + i;

                const Array o_mla = rand_bf16({rows, 64, 256}, rng, 0.73f);
                const Array got_mla = apply_vha_coalesced_opt_rope(o_mla, u64, v64);
                const Array ref_mla = [&] {
                    ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
                    return apply_vha_coalesced_opt_rope(o_mla, u64, v64);
                }();
                check(memcmp_equal(got_mla, ref_mla),
                      "VHA-only MLA 0-ULP mismatch at rows=" + std::to_string(rows));

                const Array o_hca = rand_bf16({rows, 64, 512}, rng, 0.73f);
                const Array got_hca = apply_vha_coalesced_opt_rope(
                    o_hca, u64, v64, &yarn_freqs, &pos, 448, 64, true, true);
                const Array ref_hca = [&] {
                    ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
                    return apply_vha_coalesced_opt_rope(
                        o_hca, u64, v64, &yarn_freqs, &pos, 448, 64, true, true);
                }();
                check(memcmp_equal(got_hca, ref_hca),
                      "VHA+invRoPE HCA 0-ULP mismatch at 1M pos rows=" + std::to_string(rows));
            }
            check(vha_fused_dispatches == before + 12u,
                  "VHA dispatch counter must match explicit expected count 12");
        }

        // Extremes (+-0.0, +-Inf, qNaN, non-pow2) at start_pos = 1000000.
        {
            std::vector<float> buf(3u * 64u * 512u, 0.37f);
            for (size_t i = 0; i < buf.size(); ++i) {
                buf[i] = std::cos(static_cast<float>(i) * 0.13f + 0.07f) * 1.93f;
            }
            buf[0] = -0.0f;
            buf[448] = -0.0f;
            buf[449] = 0.0f;
            buf[512u + 450u] = std::numeric_limits<float>::infinity();
            buf[2u * 512u + 452u] = -std::numeric_limits<float>::infinity();
            buf[3u * 512u + 454u] = std::numeric_limits<float>::quiet_NaN();
            const Array o_ext = mx::astype(Array(buf.data(), {3, 64, 512}, mx::float32), mx::bfloat16);
            const std::vector<int> pos{1000000, 1000001, 1000002};
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            const Array got = apply_vha_coalesced_opt_rope(
                o_ext, u64, v64, &yarn_freqs, &pos, 448, 64, true, true);
            const Array ref = [&] {
                ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
                return apply_vha_coalesced_opt_rope(
                    o_ext, u64, v64, &yarn_freqs, &pos, 448, 64, true, true);
            }();
            check(memcmp_equal(got, ref), "VHA+invRoPE extremes at 1M pos must match at 0 ULP");
        }

        // Actual qNaN-poisoned output buffer reuse.
        {
            const Array o = rand_bf16({7, 64, 512}, rng, 0.61f);
            const std::vector<int> pos{1000000, 1000001, 1000002, 1000003, 1000004, 1000005, 1000006};
            mx::eval(o);
            const Array ref = [&] {
                ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
                return apply_vha_coalesced_opt_rope(o, u64, v64, &yarn_freqs, &pos, 448, 64, true, true);
            }();
            mx::eval(ref);
            mx::synchronize();
            mx::clear_cache();

            const void* poisoned = nullptr;
            {
                const std::vector<uint16_t> qnan(7u * 64u * 512u, 0x7fc1u);
                const Array buf = mx::view(Array(qnan.data(), {7, 64, 512}, mx::uint16), mx::bfloat16);
                mx::eval(buf);
                mx::synchronize();
                poisoned = static_cast<const void*>(buf.data<uint16_t>());
            }
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            const Array got = apply_vha_coalesced_opt_rope(
                o, u64, v64, &yarn_freqs, &pos, 448, 64, true, true);
            mx::eval(got);
            mx::synchronize();
            check(static_cast<const void*>(got.data<uint16_t>()) == poisoned,
                  "VHA+invRoPE reuses qNaN-poisoned output allocation");
            check(memcmp_equal(got, ref), "VHA+invRoPE overwrites poisoned output at 0 ULP");
        }
    }

    // ------------------------------------------------------------------
    // hca_q_rms_rope: rms_norm_hca_q_512_rope
    // ------------------------------------------------------------------
    {
        constexpr float eps = 1e-6f;
        // Env off -> 0 dispatches.
        {
            ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
            const Array q = rand_bf16({4, 64, 512}, rng, 0.8f);
            const std::vector<int> pos{1000000, 1000001, 1000002, 1000003};
            const uint64_t before = hca_q_rms_rope_dispatches;
            Array out = rms_norm_hca_q_512_rope(q, yarn_freqs, pos, 448, 64, true, false, eps);
            mx::eval(out);
            check(hca_q_rms_rope_dispatches == before,
                  "VESPERFORGE_ERNIE55_FUSED_OPS=0 must not dispatch fused HCA Q RMS+RoPE");
        }

        // CPU device -> 0 dispatches (GPU-only RoPE fallback is built lazily without CPU eval).
        {
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            ScopedDevice cpu_dev(mx::Device::cpu);
            const Array q = rand_bf16({2, 4, 512}, rng, 0.8f);
            const std::vector<int> pos{1000000, 1000001};
            const uint64_t before = hca_q_rms_rope_dispatches;
            Array out = rms_norm_hca_q_512_rope(q, yarn_freqs, pos, 448, 64, true, false, eps);
            check(out.shape() == q.shape(), "CPU device hca_q_rms_rope fallback keeps output shape");
            check(hca_q_rms_rope_dispatches == before,
                  "CPU device must not dispatch fused HCA Q RMS+RoPE");
        }

        // Ineligible shapes/flags -> 0 dispatches.
        {
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            const uint64_t before = hca_q_rms_rope_dispatches;
            const std::vector<int> pos2{10, 11};
            const Array q256 = rand_bf16({2, 4, 256}, rng, 0.5f);
            const Array q512 = rand_bf16({2, 4, 512}, rng, 0.5f);
            const Array t_src = rand_bf16({512, 4, 2}, rng, 0.5f);
            mx::eval(t_src);
            const Array t_view = mx::transpose(t_src, {2, 1, 0});
            mx::eval(t_view);
            mx::eval(rms_norm_hca_q_512_rope(q256, yarn_freqs, pos2, 192, 64, true, false, eps));
            mx::eval(rms_norm_hca_q_512_rope(q512, yarn_freqs, pos2, 448, 64, true, true, eps));
            mx::eval(rms_norm_hca_q_512_rope(q512, yarn_freqs, pos2, 448, 64, false, false, eps));
            mx::eval(rms_norm_hca_q_512_rope(t_view, yarn_freqs, pos2, 448, 64, true, false, eps));
            check(hca_q_rms_rope_dispatches == before,
                  "ineligible HCA Q RMS+RoPE shapes/flags/transposed view must not dispatch");
        }

        // Enabled on GPU for rows in {1, 2, 3, 7, 16, 17} at start_pos = 1000000.
        {
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            const uint64_t before = hca_q_rms_rope_dispatches;
            for (int rows : {1, 2, 3, 7, 16, 17}) {
                std::vector<int> pos(static_cast<size_t>(rows));
                for (int i = 0; i < rows; ++i) pos[static_cast<size_t>(i)] = 1000000 + i;
                const Array q = rand_bf16({rows, 64, 512}, rng, 1.37f);
                const Array got = rms_norm_hca_q_512_rope(q, yarn_freqs, pos, 448, 64, true, false, eps);
                const Array ref = [&] {
                    ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
                    return rms_norm_hca_q_512_rope(q, yarn_freqs, pos, 448, 64, true, false, eps);
                }();
                check(memcmp_equal(got, ref),
                      "HCA Q RMS+RoPE 0-ULP mismatch at 1M pos rows=" + std::to_string(rows));
            }
            check(hca_q_rms_rope_dispatches == before + 6u,
                  "HCA Q RMS+RoPE dispatch counter must match explicit expected count 6");
        }

        // Extremes (+-0.0, +-Inf, qNaN) at start_pos = 1000000.
        {
            std::vector<float> buf(3u * 4u * 512u, 0.29f);
            for (size_t i = 0; i < buf.size(); ++i) {
                buf[i] = std::sin(static_cast<float>(i) * 0.17f + 0.03f) * 2.13f;
            }
            for (int c = 0; c < 512; ++c) buf[static_cast<size_t>(c)] = (c & 1) ? -0.0f : 0.0f;
            buf[1u * 512u + 450u] = std::numeric_limits<float>::infinity();
            buf[2u * 512u + 452u] = -std::numeric_limits<float>::infinity();
            buf[3u * 512u + 454u] = std::numeric_limits<float>::quiet_NaN();
            const Array q_ext = mx::astype(Array(buf.data(), {3, 4, 512}, mx::float32), mx::bfloat16);
            const std::vector<int> pos{1000000, 1000001, 1000002};
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            const Array got = rms_norm_hca_q_512_rope(q_ext, yarn_freqs, pos, 448, 64, true, false, eps);
            const Array ref = [&] {
                ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
                return rms_norm_hca_q_512_rope(q_ext, yarn_freqs, pos, 448, 64, true, false, eps);
            }();
            check(memcmp_equal(got, ref), "HCA Q RMS+RoPE extremes at 1M pos must match at 0 ULP");
        }

        // Actual qNaN-poisoned output buffer reuse.
        {
            const Array q = rand_bf16({7, 64, 512}, rng, 1.11f);
            const std::vector<int> pos{1000000, 1000001, 1000002, 1000003, 1000004, 1000005, 1000006};
            mx::eval(q);
            const Array ref = [&] {
                ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
                return rms_norm_hca_q_512_rope(q, yarn_freqs, pos, 448, 64, true, false, eps);
            }();
            mx::eval(ref);
            mx::synchronize();
            mx::clear_cache();

            const void* poisoned = nullptr;
            {
                const std::vector<uint16_t> qnan(7u * 64u * 512u, 0x7fc1u);
                const Array buf = mx::view(Array(qnan.data(), {7, 64, 512}, mx::uint16), mx::bfloat16);
                mx::eval(buf);
                mx::synchronize();
                poisoned = static_cast<const void*>(buf.data<uint16_t>());
            }
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            const Array got = rms_norm_hca_q_512_rope(q, yarn_freqs, pos, 448, 64, true, false, eps);
            mx::eval(got);
            mx::synchronize();
            check(static_cast<const void*>(got.data<uint16_t>()) == poisoned,
                  "HCA Q RMS+RoPE reuses qNaN-poisoned output allocation");
            check(memcmp_equal(got, ref), "HCA Q RMS+RoPE overwrites poisoned output at 0 ULP");
        }
    }

    // ------------------------------------------------------------------
    // gate_sig_mul: gate_sigmoid_bf16_mul
    // ------------------------------------------------------------------
    {
        // Env off -> 0 dispatches.
        {
            ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
            const Array wo = rand_bf16({4, 64}, rng, 1.2f);
            const Array gl = rand_f32({4, 64}, rng, 3.5f);
            const uint64_t before = gate_sigmoid_mul_dispatches;
            Array out = gate_sigmoid_bf16_mul(wo, gl);
            mx::eval(out);
            check(gate_sigmoid_mul_dispatches == before,
                  "VESPERFORGE_ERNIE55_FUSED_OPS=0 must not dispatch gate_sigmoid_bf16_mul");
        }

        // CPU device -> 0 dispatches.
        {
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            ScopedDevice cpu_dev(mx::Device::cpu);
            const Array wo = rand_bf16({4, 64}, rng, 1.2f);
            const Array gl = rand_f32({4, 64}, rng, 3.5f);
            const uint64_t before = gate_sigmoid_mul_dispatches;
            Array out = gate_sigmoid_bf16_mul(wo, gl);
            mx::eval(out);
            check(gate_sigmoid_mul_dispatches == before,
                  "CPU device must not dispatch gate_sigmoid_bf16_mul");
        }

        // Ineligible shapes/dtypes fallback -> 0 dispatches.
        {
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            const uint64_t before = gate_sigmoid_mul_dispatches;
            // total=4 (< 8)
            const Array wo4 = rand_bf16({1, 4}, rng, 1.0f);
            const Array gl4 = rand_f32({1, 4}, rng, 2.0f);
            // Broadcast shape mismatch {4, 8} vs {1, 8}
            const Array wo_b = rand_bf16({4, 8}, rng, 1.0f);
            const Array gl_b = rand_f32({1, 8}, rng, 2.0f);
            // Wrong dtype (bf16 gate_logits)
            const Array gl_bf16 = rand_bf16({4, 8}, rng, 2.0f);
            mx::eval(gate_sigmoid_bf16_mul(wo4, gl4));
            mx::eval(gate_sigmoid_bf16_mul(wo_b, gl_b));
            mx::eval(gate_sigmoid_bf16_mul(wo_b, gl_bf16));
            check(gate_sigmoid_mul_dispatches == before,
                  "ineligible gate_sigmoid_bf16_mul (<8, broadcast, dtype) must not dispatch");
        }

        // Enabled on GPU for rows in {1, 2, 3, 7, 16, 17} (aligned cols=128 and tail cols=13).
        {
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            const uint64_t before = gate_sigmoid_mul_dispatches;
            for (int rows : {1, 2, 3, 7, 16, 17}) {
                for (int cols : {128, 13}) {
                    const Array wo = rand_bf16({rows, cols}, rng, 1.73f);
                    const Array gl = rand_f32({rows, cols}, rng, 12.0f);
                    const Array got = gate_sigmoid_bf16_mul(wo, gl);
                    const Array ref = [&] {
                        ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
                        return gate_sigmoid_bf16_mul(wo, gl);
                    }();
                    check(memcmp_equal(got, ref),
                          "gate_sigmoid_bf16_mul 0-ULP mismatch at " +
                              std::to_string(rows) + "x" + std::to_string(cols));
                }
            }
            check(gate_sigmoid_mul_dispatches == before + 12u,
                  "gate_sigmoid_bf16_mul dispatch counter must match explicit expected count 12");
        }

        // Extremes (+-0.0, +-Inf, qNaN, large +-logits).
        {
            const std::vector<float> wv{-0.0f, 0.0f, 1.37f, -2.73f,
                                        std::numeric_limits<float>::infinity(),
                                        -std::numeric_limits<float>::infinity(),
                                        std::numeric_limits<float>::quiet_NaN(), 0.19f,
                                        1.11f, -0.33f, 3.14f};
            const std::vector<float> gv{-0.0f, 0.0f, 100.0f, -100.0f,
                                        std::numeric_limits<float>::infinity(),
                                        -std::numeric_limits<float>::infinity(),
                                        std::numeric_limits<float>::quiet_NaN(), 0.77f,
                                        -88.0f, 88.0f, -0.13f};
            const Array wo = mx::astype(Array(wv.data(), {1, 11}, mx::float32), mx::bfloat16);
            const Array gl(gv.data(), {1, 11}, mx::float32);
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            const Array got = gate_sigmoid_bf16_mul(wo, gl);
            const Array ref = [&] {
                ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
                return gate_sigmoid_bf16_mul(wo, gl);
            }();
            check(memcmp_equal(got, ref), "gate_sigmoid_bf16_mul extremes must match at 0 ULP");
        }

        // Actual qNaN-poisoned output buffer reuse.
        {
            const Array wo = rand_bf16({17, 1024}, rng, 1.2f);
            const Array gl = rand_f32({17, 1024}, rng, 5.0f);
            mx::eval({wo, gl});
            const Array ref = [&] {
                ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
                return gate_sigmoid_bf16_mul(wo, gl);
            }();
            mx::eval(ref);
            mx::synchronize();
            mx::clear_cache();

            const void* poisoned = nullptr;
            {
                const std::vector<uint16_t> qnan(17u * 1024u, 0x7fc1u);
                const Array buf = mx::view(Array(qnan.data(), {17, 1024}, mx::uint16), mx::bfloat16);
                mx::eval(buf);
                mx::synchronize();
                poisoned = static_cast<const void*>(buf.data<uint16_t>());
            }
            ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
            const Array got = gate_sigmoid_bf16_mul(wo, gl);
            mx::eval(got);
            mx::synchronize();
            check(static_cast<const void*>(got.data<uint16_t>()) == poisoned,
                  "gate_sigmoid_bf16_mul reuses qNaN-poisoned output allocation");
            check(memcmp_equal(got, ref), "gate_sigmoid_bf16_mul overwrites poisoned output at 0 ULP");
        }
    }
}

void test_vec_decode_and_indexer_bk32_0ulp() {
    std::cout << "[12/12] Vectorized decode attention and BK=32 indexer 0-ULP parity...\n";
    std::mt19937 rng(1212);

    // Build a 4-query BF16 tensor with isolated extreme categories per query row so
    // qNaN in query 3 never masks +-0, +-subnormal / +-max_bf16, or +-inf in queries 0..2.
    auto make_isolated_extreme_q_bf16 = [](int heads, int dim, std::mt19937& g) {
        constexpr int seq = 4;
        const size_t row_elems = static_cast<size_t>(heads) * static_cast<size_t>(dim);
        std::vector<uint16_t> raw(static_cast<size_t>(seq) * row_elems, 0x3f80u);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        auto f2bf = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(u));
            return static_cast<uint16_t>(u >> 16);
        };
        // Query 0: pure +-0.0 (first half of heads all -0.0 to test -0.0f -> +0.0f).
        for (int h = 0; h < heads; ++h) {
            const uint16_t z = (h < heads / 2) ? 0x8000u : 0x0000u;
            for (int d = 0; d < dim; ++d) {
                raw[static_cast<size_t>(h) * dim + d] = z;
            }
        }
        // Query 1: +-subnormal (0x0001 / 0x8001) and +-max finite bf16 (0x7f7f / 0xff7f, ~+-3.3895e38).
        for (size_t i = 0; i < row_elems; ++i) {
            raw[row_elems + i] = f2bf(dist(g));
        }
        for (int h = 0; h < heads; ++h) {
            const size_t base = row_elems + static_cast<size_t>(h) * dim;
            raw[base + 0] = 0x0001u;  // +min subnormal bf16
            raw[base + 1] = 0x8001u;  // -min subnormal bf16
            raw[base + 2] = 0x7f7fu;  // +max finite bf16 (~3.3895e38)
            raw[base + 3] = 0xff7fu;  // -max finite bf16 (~-3.3895e38)
        }
        // Query 2: pure +-inf with finite non-zero counterparts (no qNaN).
        for (size_t i = 0; i < row_elems; ++i) {
            raw[2u * row_elems + i] = f2bf(dist(g));
        }
        for (int h = 0; h < heads; ++h) {
            const size_t base = 2u * row_elems + static_cast<size_t>(h) * dim;
            raw[base + 0] = (h & 1) ? 0xff80u : 0x7f80u;  // -inf / +inf
        }
        // Query 3: qNaN injected on every head.
        for (size_t i = 0; i < row_elems; ++i) {
            raw[3u * row_elems + i] = f2bf(dist(g));
        }
        for (int h = 0; h < heads; ++h) {
            const size_t base = 3u * row_elems + static_cast<size_t>(h) * dim;
            raw[base + 0] = 0x7fc1u;  // qNaN
        }
        Array out = mx::view(Array(raw.data(), {seq, heads, dim}, mx::uint16), mx::bfloat16);
        mx::eval(out);
        return out;
    };

    // ------------------------------------------------------------------
    // 1. Lightning Indexer score_pages_simd_bk32
    // ------------------------------------------------------------------
    {
        constexpr int page_rows = 512;
        constexpr int tail_rows = 1013;  // non-32-multiple tail across 2 pages
        constexpr int h_idx = 64;
        constexpr int d_idx = 128;

        const Array p0 = rand_bf16({page_rows, d_idx}, rng, 0.7f);
        const Array p1 = rand_bf16({page_rows, d_idx}, rng, 0.7f);
        mx::eval({p0, p1});
        const std::vector<Array> pages{p0, p1};

        // Boundary: q_len == 0 and batch_rows == 0 -> 0 dispatches.
        {
            const uint64_t before = indexer_detail::indexer_bk32_dispatches;
            const Array iq0 = mx::zeros({0, h_idx, d_idx}, mx::bfloat16);
            const Array u0 = mx::zeros({0, h_idx}, mx::float32);
            const Array oc0 = mx::zeros({0}, mx::int32);
            const Array out_q0 = indexer_detail::score_pages_simd(iq0, u0, pages, oc0, page_rows, tail_rows, 0);
            check(out_q0.shape() == mx::Shape({0, tail_rows}), "indexer q_len==0 shape");

            const Array iq1 = rand_bf16({1, h_idx, d_idx}, rng, 0.5f);
            const Array u1 = rand_f32({1, h_idx}, rng, 0.5f);
            const int32_t oc1_v[1] = {100};
            const Array oc1 = indexer_detail::make_i32_arr(oc1_v, {1});
            const Array out_b0 = indexer_detail::score_pages_simd(iq1, u1, pages, oc1, page_rows, 0, 0);
            check(out_b0.shape() == mx::Shape({1, 0}), "indexer batch_rows==0 shape");
            check(indexer_detail::indexer_bk32_dispatches == before,
                  "indexer q_len==0 and batch_rows==0 must not dispatch bk32");
        }

        // Unevaluated lazy views (1-BF16 offset slice, mx::copy(lazy_slice), transpose, broadcast)
        // -> 0 bk32 dispatches + 0-ULP parity against an independently allocated aligned page.
        {
            const Array iq = rand_bf16({2, h_idx, d_idx}, rng, 0.5f);
            const Array u = rand_f32({2, h_idx}, rng, 0.5f);
            const int32_t oc_v[2] = {64, 37};
            const Array oc = indexer_detail::make_i32_arr(oc_v, {2});
            const Array flat_pad = rand_bf16({64 * d_idx + 4}, rng, 0.5f);
            const Array pt_src = rand_bf16({d_idx, 64}, rng, 0.5f);
            const Array row1 = rand_bf16({1, d_idx}, rng, 0.5f);
            mx::eval({iq, u, oc, flat_pad, pt_src, row1});

            // Build independent freshly-allocated aligned reference pages via host memcpy.
            auto make_aligned_ref = [&](const Array& src) {
                Array c = mx::contiguous(src);
                mx::eval(c);
                auto buf = mx::allocator::malloc(c.nbytes());
                std::memcpy(buf.buffer().raw_ptr(), c.data<void>(), c.nbytes());
                return Array(std::move(buf), c.shape(), c.dtype());
            };
            const Array ref_slice_pg = make_aligned_ref(mx::as_strided(flat_pad, {64, d_idx}, {d_idx, 1}, 1));
            const Array ref_trans_pg = make_aligned_ref(mx::transpose(pt_src, {1, 0}));
            const Array ref_bcast_pg = make_aligned_ref(mx::broadcast_to(row1, {64, d_idx}));

            // Intentionally DO NOT call mx::eval on lazy views (including mx::copy(lazy_slice)) before passing.
            const Array lazy_slice = mx::as_strided(flat_pad, {64, d_idx}, {d_idx, 1}, 1);
            const Array lazy_copy = mx::copy(mx::as_strided(flat_pad, {64, d_idx}, {d_idx, 1}, 1));
            const Array lazy_trans = mx::transpose(pt_src, {1, 0});
            const Array lazy_bcast = mx::broadcast_to(row1, {64, d_idx});
            const std::pair<Array, Array> cases[] = {
                {lazy_slice, ref_slice_pg},
                {lazy_copy, ref_slice_pg},
                {lazy_trans, ref_trans_pg},
                {lazy_bcast, ref_bcast_pg},
            };
            const uint64_t before = indexer_detail::indexer_bk32_dispatches;
            for (const auto& [view, aligned_ref_pg] : cases) {
                const Array got = indexer_detail::score_pages_simd(iq, u, {view}, oc, 64, 64, 0);
                const Array ref = [&] {
                    ScopedEnv env_off("VESPERFORGE_ERNIE55_VEC_DECODE", "0");
                    return indexer_detail::score_pages_simd(iq, u, {aligned_ref_pg}, oc, 64, 64, 0);
                }();
                check(memcmp_equal(got, ref),
                      "indexer lazy-view fallback must match independently aligned reference at 0 ULP");
            }
            check(indexer_detail::indexer_bk32_dispatches == before,
                  "unevaluated lazy indexer views (slice/copy/transpose/broadcast) must not dispatch bk32");
        }

        // Short page must throw std::invalid_argument on BOTH default and =0 paths.
        {
            const Array iq = rand_bf16({1, h_idx, d_idx}, rng, 0.5f);
            const Array u = rand_f32({1, h_idx}, rng, 0.5f);
            const int32_t oc_v[1] = {64};
            const Array oc = indexer_detail::make_i32_arr(oc_v, {1});
            const Array short_pg = rand_bf16({32, d_idx}, rng, 0.5f);
            mx::eval({iq, u, oc, short_pg});
            auto expect_short_throws = [&](const char* env_val, const std::string& label) {
                ScopedEnv env("VESPERFORGE_ERNIE55_VEC_DECODE", env_val);
                bool threw = false;
                try {
                    (void)indexer_detail::score_pages_simd(iq, u, {short_pg}, oc, 64, 64, 0);
                } catch (const std::invalid_argument&) {
                    threw = true;
                }
                check(threw, label);
            };
            expect_short_throws("1", "indexer short page must throw invalid_argument when enabled");
            expect_short_throws("0", "indexer short page must throw invalid_argument when disabled");
        }

        // Default GPU path vs VESPERFORGE_ERNIE55_VEC_DECODE=0 across tail_rows=1013 and q_len={1,3,4,7}.
        {
            const uint64_t before_on = indexer_detail::indexer_bk32_dispatches;
            for (int q_len : {1, 3, 4, 7}) {
                const Array iq = rand_bf16({q_len, h_idx, d_idx}, rng, 0.85f);
                const Array u = rand_f32({q_len, h_idx}, rng, 0.6f);
                std::vector<int32_t> oc_v(static_cast<size_t>(q_len));
                for (int i = 0; i < q_len; ++i) {
                    oc_v[static_cast<size_t>(i)] = (i == 0) ? 0 : ((i == 1) ? 17 : tail_rows);
                }
                const Array oc = indexer_detail::make_i32_arr(oc_v.data(), {q_len});
                const Array got = indexer_detail::score_pages_simd(iq, u, pages, oc, page_rows, tail_rows, 0);
                const uint64_t mid = indexer_detail::indexer_bk32_dispatches;
                const Array ref = [&] {
                    ScopedEnv env_off("VESPERFORGE_ERNIE55_VEC_DECODE", "0");
                    return indexer_detail::score_pages_simd(iq, u, pages, oc, page_rows, tail_rows, 0);
                }();
                check(indexer_detail::indexer_bk32_dispatches == mid,
                      "VESPERFORGE_ERNIE55_VEC_DECODE=0 must not dispatch indexer bk32");
                check(memcmp_equal(got, ref),
                      "indexer bk32 0-ULP mismatch at tail_rows=1013 q_len=" + std::to_string(q_len));
            }
            check(indexer_detail::indexer_bk32_dispatches == before_on + 4u,
                  "indexer bk32 dispatch counter must equal 4");
        }

        // Isolated extremes per query: q0=+-0.0, q1=subnormal+max_bf16, q2=+-inf, q3=qNaN (finite KV pages).
        {
            const uint64_t before = indexer_detail::indexer_bk32_dispatches;
            const Array iq_ext = make_isolated_extreme_q_bf16(h_idx, d_idx, rng);
            std::vector<float> u_v(4u * static_cast<size_t>(h_idx), 0.5f);
            for (int h = 0; h < h_idx; ++h) {
                u_v[3u * static_cast<size_t>(h_idx) + static_cast<size_t>(h)] =
                    std::numeric_limits<float>::quiet_NaN();
            }
            const Array u_ext(u_v.data(), {4, h_idx}, mx::float32);
            const int32_t oc_v[4] = {1013, 1013, 1013, 1013};
            const Array oc = indexer_detail::make_i32_arr(oc_v, {4});
            const Array got = indexer_detail::score_pages_simd(iq_ext, u_ext, pages, oc, page_rows, tail_rows, 0);
            check(indexer_detail::indexer_bk32_dispatches == before + 1u,
                  "indexer bk32 isolated extremes must dispatch bk32");
            const Array ref = [&] {
                ScopedEnv env_off("VESPERFORGE_ERNIE55_VEC_DECODE", "0");
                return indexer_detail::score_pages_simd(iq_ext, u_ext, pages, oc, page_rows, tail_rows, 0);
            }();
            check(memcmp_equal(got, ref), "indexer bk32 isolated extremes must match at 0 ULP");
            // Verify q0 (+-0.0) produced canonical +0.0 sortable key (0x7FFFFFFFu), not NaN sentinel (0xFFFFFFFFu).
            Array got_c = mx::contiguous(got);
            mx::eval(got_c);
            check(got_c.data<uint32_t>()[0] == 0x7FFFFFFFu,
                  "indexer bk32 query 0 (-0.0) must canonicalize to +0.0 key");
            check(got_c.data<uint32_t>()[3u * tail_rows] == 0xFFFFFFFFu,
                  "indexer bk32 query 3 (qNaN) must produce NaN sentinel key");
        }

        // True qNaN output buffer pool poisoning with probe reuse verification.
        {
            const Array iq = rand_bf16({4, h_idx, d_idx}, rng, 0.7f);
            const Array u = rand_f32({4, h_idx}, rng, 0.5f);
            const int32_t oc_v[4] = {1013, 500, 33, 0};
            const Array oc = indexer_detail::make_i32_arr(oc_v, {4});
            mx::eval({iq, u, oc});
            const Array ref = [&] {
                ScopedEnv env_off("VESPERFORGE_ERNIE55_VEC_DECODE", "0");
                return indexer_detail::score_pages_simd(iq, u, pages, oc, page_rows, tail_rows, 0);
            }();
            mx::eval(ref);
            mx::synchronize();
            mx::clear_cache();

            const void* poisoned = nullptr;
            {
                const std::vector<uint32_t> qnan(4u * static_cast<size_t>(tail_rows), 0x7fc17fc1u);
                const Array buf(qnan.data(), {4, tail_rows}, mx::uint32);
                mx::eval(buf);
                mx::synchronize();
                poisoned = static_cast<const void*>(buf.data<uint32_t>());
            }
            {
                const std::vector<uint32_t> qnan(4u * static_cast<size_t>(tail_rows), 0x7fc17fc1u);
                const Array probe(qnan.data(), {4, tail_rows}, mx::uint32);
                mx::eval(probe);
                mx::synchronize();
                check(static_cast<const void*>(probe.data<uint32_t>()) == poisoned,
                      "indexer bk32 probe reuses poisoned pool address");
            }
            const Array got = indexer_detail::score_pages_simd(iq, u, pages, oc, page_rows, tail_rows, 0);
            mx::eval(got);
            mx::synchronize();
            check(static_cast<const void*>(got.data<uint32_t>()) == poisoned,
                  "indexer bk32 reuses qNaN-poisoned output allocation");
            check(memcmp_equal(got, ref), "indexer bk32 overwrites poisoned output at 0 ULP");
        }
    }

    // ------------------------------------------------------------------
    // 2. HCA Split-K + SWA Merge vec<bfloat, 4>
    // ------------------------------------------------------------------
    {
        constexpr int seq = 4;
        constexpr int num_heads = 64;
        constexpr int head_dim = 512;
        constexpr int page_rows = 256;
        constexpr int compress_ratio = 128;
        constexpr int swa_window = 128;
        constexpr int ring_size = 144;
        constexpr int n_splits = 3;

        const Array q = rand_bf16({seq, num_heads, head_dim}, rng, 0.4f);
        const Array sink = rand_f32({num_heads}, rng, 0.5f);
        const int32_t pos_v[seq] = {45000, 32000, 128, 3};
        const int32_t lane_v[seq] = {0, 1, 2, 3};
        const int32_t lane_pg_off_v[seq] = {0, 2, 4, 6};
        const int32_t swa_meta_v[seq * 2] = {1, 0, 1, 0, 0, 0, 0, 0};
        const Array pos = detail::make_int32_array(pos_v, {seq});
        const Array lane_of_q = detail::make_int32_array(lane_v, {seq});
        const Array lane_pg_off = detail::make_int32_array(lane_pg_off_v, {seq});
        const Array swa_meta = detail::make_int32_array(swa_meta_v, {seq, 2});

        std::vector<Array> hca_pages;
        for (int i = 0; i < 8; ++i) {
            hca_pages.push_back(rand_bf16({page_rows, head_dim}, rng, 0.35f));
            mx::eval(hca_pages.back());
        }
        std::vector<Array> swa_arrs;
        for (int i = 0; i < 4; ++i) {
            swa_arrs.push_back(rand_bf16({ring_size, head_dim}, rng, 0.35f));
            mx::eval(swa_arrs.back());
        }
        mx::eval({q, sink});

        // Default GPU path vs VESPERFORGE_ERNIE55_VEC_DECODE=0 (global split-K + SWA merge).
        {
            const uint64_t g_before = detail::hca_global_vec_dispatches;
            const uint64_t s_before = detail::hca_swa_vec_dispatches;

            Array m_got(0.0f), l_got(0.0f);
            const Array acc_got = detail::run_hca_global_splitk(
                q, sink, pos, lane_of_q, lane_pg_off, hca_pages,
                page_rows, compress_ratio, head_dim, n_splits, 0, 384,
                nullptr, nullptr, nullptr, m_got, l_got);
            const Array out_got = detail::run_hca_swa_merge(
                q, sink, pos, lane_of_q, swa_meta, swa_arrs,
                swa_window, ring_size, head_dim, n_splits, &m_got, &l_got, &acc_got);

            check(detail::hca_global_vec_dispatches == g_before + 1u,
                  "HCA global splitk vec must dispatch on default GPU path");
            check(detail::hca_swa_vec_dispatches == s_before + 1u,
                  "HCA SWA merge vec must dispatch on default GPU path");

            const uint64_t g_mid = detail::hca_global_vec_dispatches;
            const uint64_t s_mid = detail::hca_swa_vec_dispatches;
            Array m_ref(0.0f), l_ref(0.0f);
            Array acc_ref(0.0f), out_ref(0.0f);
            {
                ScopedEnv env_off("VESPERFORGE_ERNIE55_VEC_DECODE", "0");
                acc_ref = detail::run_hca_global_splitk(
                    q, sink, pos, lane_of_q, lane_pg_off, hca_pages,
                    page_rows, compress_ratio, head_dim, n_splits, 0, 384,
                    nullptr, nullptr, nullptr, m_ref, l_ref);
                out_ref = detail::run_hca_swa_merge(
                    q, sink, pos, lane_of_q, swa_meta, swa_arrs,
                    swa_window, ring_size, head_dim, n_splits, &m_ref, &l_ref, &acc_ref);
            }
            check(detail::hca_global_vec_dispatches == g_mid,
                  "VESPERFORGE_ERNIE55_VEC_DECODE=0 must not dispatch HCA global vec");
            check(detail::hca_swa_vec_dispatches == s_mid,
                  "VESPERFORGE_ERNIE55_VEC_DECODE=0 must not dispatch HCA SWA vec");
            check(memcmp_equal(m_got, m_ref), "HCA global splitk vec m_out 0-ULP mismatch");
            check(memcmp_equal(l_got, l_ref), "HCA global splitk vec l_out 0-ULP mismatch");
            check(memcmp_equal(acc_got, acc_ref), "HCA global splitk vec acc_out 0-ULP mismatch");
            check(memcmp_equal(out_got, out_ref), "HCA SWA merge vec out 0-ULP mismatch");
        }

        // HAS_PREV=true chained HCA Split-K + SWA merge 0-ULP + dispatch count check.
        {
            const uint64_t g_before = detail::hca_global_vec_dispatches;
            const uint64_t s_before = detail::hca_swa_vec_dispatches;

            Array m1(0.0f), l1(0.0f);
            const Array a1 = detail::run_hca_global_splitk(
                q, sink, pos, lane_of_q, lane_pg_off, hca_pages,
                page_rows, compress_ratio, head_dim, 1, 0, 128,
                nullptr, nullptr, nullptr, m1, l1);
            const Array m1_sq = mx::squeeze(m1, 2);
            const Array l1_sq = mx::squeeze(l1, 2);
            const Array a1_sq = mx::squeeze(a1, 2);
            Array m2_got(0.0f), l2_got(0.0f);
            const Array a2_got = detail::run_hca_global_splitk(
                q, sink, pos, lane_of_q, lane_pg_off, hca_pages,
                page_rows, compress_ratio, head_dim, 1, 128, 384,
                &m1_sq, &l1_sq, &a1_sq, m2_got, l2_got);
            const Array out_got = detail::run_hca_swa_merge(
                q, sink, pos, lane_of_q, swa_meta, swa_arrs,
                swa_window, ring_size, head_dim, 1, &m2_got, &l2_got, &a2_got);
            check(detail::hca_global_vec_dispatches == g_before + 2u,
                  "HCA HAS_PREV=true chain must dispatch global vec twice");
            check(detail::hca_swa_vec_dispatches == s_before + 1u,
                  "HCA HAS_PREV=true chain must dispatch SWA vec once");

            Array m2_ref(0.0f), l2_ref(0.0f), a2_ref(0.0f), out_ref(0.0f);
            {
                ScopedEnv env_off("VESPERFORGE_ERNIE55_VEC_DECODE", "0");
                Array m1r(0.0f), l1r(0.0f);
                const Array a1r = detail::run_hca_global_splitk(
                    q, sink, pos, lane_of_q, lane_pg_off, hca_pages,
                    page_rows, compress_ratio, head_dim, 1, 0, 128,
                    nullptr, nullptr, nullptr, m1r, l1r);
                const Array m1r_sq = mx::squeeze(m1r, 2);
                const Array l1r_sq = mx::squeeze(l1r, 2);
                const Array a1r_sq = mx::squeeze(a1r, 2);
                a2_ref = detail::run_hca_global_splitk(
                    q, sink, pos, lane_of_q, lane_pg_off, hca_pages,
                    page_rows, compress_ratio, head_dim, 1, 128, 384,
                    &m1r_sq, &l1r_sq, &a1r_sq, m2_ref, l2_ref);
                out_ref = detail::run_hca_swa_merge(
                    q, sink, pos, lane_of_q, swa_meta, swa_arrs,
                    swa_window, ring_size, head_dim, 1, &m2_ref, &l2_ref, &a2_ref);
            }
            check(memcmp_equal(m2_got, m2_ref), "HCA HAS_PREV=true m_out 0-ULP mismatch");
            check(memcmp_equal(l2_got, l2_ref), "HCA HAS_PREV=true l_out 0-ULP mismatch");
            check(memcmp_equal(a2_got, a2_ref), "HCA HAS_PREV=true acc_out 0-ULP mismatch");
            check(memcmp_equal(out_got, out_ref), "HCA HAS_PREV=true out 0-ULP mismatch");
        }

        // Unevaluated lazy views (1-BF16 offset slice, transpose, broadcast) -> 0 vec dispatches + 0-ULP parity.
        {
            const Array flat_pad = rand_bf16({ring_size * head_dim + 4}, rng, 0.3f);
            const Array st_src = rand_bf16({head_dim, ring_size}, rng, 0.3f);
            const Array srow1 = rand_bf16({1, head_dim}, rng, 0.3f);
            mx::eval({flat_pad, st_src, srow1});

            // Intentionally DO NOT call mx::eval on lazy views before passing.
            const Array lazy_slice = mx::as_strided(flat_pad, {ring_size, head_dim}, {head_dim, 1}, 1);
            const Array lazy_trans = mx::transpose(st_src, {1, 0});
            const Array lazy_bcast = mx::broadcast_to(srow1, {ring_size, head_dim});
            const uint64_t s_before = detail::hca_swa_vec_dispatches;
            for (const Array& view : {lazy_slice, lazy_trans, lazy_bcast}) {
                std::vector<Array> view_swa{view, swa_arrs[1], swa_arrs[2], swa_arrs[3]};
                const Array got = detail::run_hca_swa_merge(
                    q, sink, pos, lane_of_q, swa_meta, view_swa,
                    swa_window, ring_size, head_dim, 0, nullptr, nullptr, nullptr);
                const Array ref = [&] {
                    ScopedEnv env_off("VESPERFORGE_ERNIE55_VEC_DECODE", "0");
                    return detail::run_hca_swa_merge(
                        q, sink, pos, lane_of_q, swa_meta, view_swa,
                        swa_window, ring_size, head_dim, 0, nullptr, nullptr, nullptr);
                }();
                check(memcmp_equal(got, ref), "HCA SWA lazy-view fallback must match stock at 0 ULP");
            }
            check(detail::hca_swa_vec_dispatches == s_before,
                  "unevaluated lazy SWA views (slice/transpose/broadcast) must fall back to stock");
        }

        // Isolated extremes per query: q0=+-0.0, q1=subnormal+max_bf16, q2=+-inf, q3=qNaN (finite KV).
        // Use valid SWA metadata for pos=45000 on all 4 lanes (lanes 0..1 ring, lanes 2..3 linear base=44873).
        {
            const uint64_t g_before = detail::hca_global_vec_dispatches;
            const uint64_t s_before = detail::hca_swa_vec_dispatches;
            const Array q_ext = make_isolated_extreme_q_bf16(num_heads, head_dim, rng);
            const int32_t vis_pos_v[seq] = {45000, 45000, 45000, 45000};
            const Array vis_pos = detail::make_int32_array(vis_pos_v, {seq});
            const int32_t ext_swa_meta_v[seq * 2] = {1, 0, 1, 0, 0, 44873, 0, 44873};
            const Array ext_swa_meta = detail::make_int32_array(ext_swa_meta_v, {seq, 2});

            Array m_g(0.0f), l_g(0.0f), m_r(0.0f), l_r(0.0f);
            const Array a_g = detail::run_hca_global_splitk(
                q_ext, sink, vis_pos, lane_of_q, lane_pg_off, hca_pages,
                page_rows, compress_ratio, head_dim, n_splits, 0, 384,
                nullptr, nullptr, nullptr, m_g, l_g);
            const Array o_g = detail::run_hca_swa_merge(
                q_ext, sink, vis_pos, lane_of_q, ext_swa_meta, swa_arrs,
                swa_window, ring_size, head_dim, n_splits, &m_g, &l_g, &a_g);
            check(detail::hca_global_vec_dispatches == g_before + 1u,
                  "HCA isolated extremes must dispatch global vec");
            check(detail::hca_swa_vec_dispatches == s_before + 1u,
                  "HCA isolated extremes must dispatch SWA vec");

            Array a_r(0.0f), o_r(0.0f);
            {
                ScopedEnv env_off("VESPERFORGE_ERNIE55_VEC_DECODE", "0");
                a_r = detail::run_hca_global_splitk(
                    q_ext, sink, vis_pos, lane_of_q, lane_pg_off, hca_pages,
                    page_rows, compress_ratio, head_dim, n_splits, 0, 384,
                    nullptr, nullptr, nullptr, m_r, l_r);
                o_r = detail::run_hca_swa_merge(
                    q_ext, sink, vis_pos, lane_of_q, ext_swa_meta, swa_arrs,
                    swa_window, ring_size, head_dim, n_splits, &m_r, &l_r, &a_r);
            }
            check(memcmp_equal(m_g, m_r), "HCA vec isolated extremes m_out 0-ULP mismatch");
            check(memcmp_equal(l_g, l_r), "HCA vec isolated extremes l_out 0-ULP mismatch");
            check(memcmp_equal(a_g, a_r), "HCA vec isolated extremes acc_out 0-ULP mismatch");
            check(memcmp_equal(o_g, o_r), "HCA vec isolated extremes out 0-ULP mismatch");
            // Verify q0 (+-0.0) produced finite non-NaN output (not contaminated by q3 qNaN).
            const auto o_f = to_f32_vec(o_g);
            check(std::isfinite(o_f[0]), "HCA query 0 (+-0.0) must remain finite");
            check(std::isnan(o_f[3u * num_heads * head_dim]), "HCA query 3 (qNaN) must propagate NaN");
        }

        // True qNaN output buffer pool poisoning for Split-K f32 (m, l, acc) AND SWA bf16 out.
        {
            Array m_ref(0.0f), l_ref(0.0f), a_ref(0.0f), out_ref(0.0f);
            {
                ScopedEnv env_off("VESPERFORGE_ERNIE55_VEC_DECODE", "0");
                a_ref = detail::run_hca_global_splitk(
                    q, sink, pos, lane_of_q, lane_pg_off, hca_pages,
                    page_rows, compress_ratio, head_dim, n_splits, 0, 384,
                    nullptr, nullptr, nullptr, m_ref, l_ref);
                out_ref = detail::run_hca_swa_merge(
                    q, sink, pos, lane_of_q, swa_meta, swa_arrs,
                    swa_window, ring_size, head_dim, n_splits, &m_ref, &l_ref, &a_ref);
            }
            mx::eval({m_ref, l_ref, a_ref, out_ref});
            mx::synchronize();
            mx::clear_cache();

            const size_t ml_elems = static_cast<size_t>(seq) * num_heads * n_splits;
            const size_t acc_elems = ml_elems * head_dim;
            const size_t out_elems = static_cast<size_t>(seq) * num_heads * head_dim;
            std::set<const void*> poisoned_ml;
            const void* poisoned_acc = nullptr;
            const void* poisoned_out = nullptr;
            {
                const std::vector<uint32_t> qnan_ml(ml_elems, 0x7fc17fc1u);
                const std::vector<uint32_t> qnan_acc(acc_elems, 0x7fc17fc1u);
                const std::vector<uint16_t> qnan_out(out_elems, 0x7fc1u);
                const Array b_ml0 = mx::view(Array(qnan_ml.data(), {seq, num_heads, n_splits}, mx::uint32), mx::float32);
                const Array b_ml1 = mx::view(Array(qnan_ml.data(), {seq, num_heads, n_splits}, mx::uint32), mx::float32);
                const Array b_acc = mx::view(Array(qnan_acc.data(), {seq, num_heads, n_splits, head_dim}, mx::uint32), mx::float32);
                const Array b_out = mx::view(Array(qnan_out.data(), {seq, num_heads, head_dim}, mx::uint16), mx::bfloat16);
                mx::eval({b_ml0, b_ml1, b_acc, b_out});
                mx::synchronize();
                poisoned_ml.insert(static_cast<const void*>(b_ml0.data<float>()));
                poisoned_ml.insert(static_cast<const void*>(b_ml1.data<float>()));
                poisoned_acc = static_cast<const void*>(b_acc.data<float>());
                poisoned_out = static_cast<const void*>(b_out.data<uint16_t>());
            }
            {
                const std::vector<uint32_t> qnan_ml(ml_elems, 0x7fc17fc1u);
                const std::vector<uint32_t> qnan_acc(acc_elems, 0x7fc17fc1u);
                const std::vector<uint16_t> qnan_out(out_elems, 0x7fc1u);
                const Array p_ml0 = mx::view(Array(qnan_ml.data(), {seq, num_heads, n_splits}, mx::uint32), mx::float32);
                const Array p_ml1 = mx::view(Array(qnan_ml.data(), {seq, num_heads, n_splits}, mx::uint32), mx::float32);
                const Array p_acc = mx::view(Array(qnan_acc.data(), {seq, num_heads, n_splits, head_dim}, mx::uint32), mx::float32);
                const Array p_out = mx::view(Array(qnan_out.data(), {seq, num_heads, head_dim}, mx::uint16), mx::bfloat16);
                mx::eval({p_ml0, p_ml1, p_acc, p_out});
                mx::synchronize();
                std::set<const void*> probe_ml{
                    static_cast<const void*>(p_ml0.data<float>()),
                    static_cast<const void*>(p_ml1.data<float>())};
                check(probe_ml == poisoned_ml && probe_ml.size() == 2u,
                      "HCA splitk f32 m/l probes reuse poisoned pool addresses");
                check(static_cast<const void*>(p_acc.data<float>()) == poisoned_acc,
                      "HCA splitk f32 acc probe reuses poisoned pool address");
                check(static_cast<const void*>(p_out.data<uint16_t>()) == poisoned_out,
                      "HCA SWA bf16 out probe reuses poisoned pool address");
            }
            // Do NOT call clear_cache() before running candidate Split-K + SWA merge.
            const uint64_t g_before = detail::hca_global_vec_dispatches;
            const uint64_t s_before = detail::hca_swa_vec_dispatches;
            Array m_got(0.0f), l_got(0.0f);
            const Array a_got = detail::run_hca_global_splitk(
                q, sink, pos, lane_of_q, lane_pg_off, hca_pages,
                page_rows, compress_ratio, head_dim, n_splits, 0, 384,
                nullptr, nullptr, nullptr, m_got, l_got);
            const Array out_got = detail::run_hca_swa_merge(
                q, sink, pos, lane_of_q, swa_meta, swa_arrs,
                swa_window, ring_size, head_dim, n_splits, &m_got, &l_got, &a_got);
            mx::eval({m_got, l_got, a_got, out_got});
            mx::synchronize();
            check(detail::hca_global_vec_dispatches == g_before + 1u,
                  "HCA qNaN pool test must dispatch global splitk vec");
            check(detail::hca_swa_vec_dispatches == s_before + 1u,
                  "HCA qNaN pool test must dispatch SWA merge vec");
            std::set<const void*> got_ml{
                static_cast<const void*>(m_got.data<float>()),
                static_cast<const void*>(l_got.data<float>())};
            check(got_ml == poisoned_ml,
                  "HCA global splitk vec reuses qNaN-poisoned f32 m/l allocations");
            check(static_cast<const void*>(a_got.data<float>()) == poisoned_acc,
                  "HCA global splitk vec reuses qNaN-poisoned f32 acc allocation");
            check(static_cast<const void*>(out_got.data<uint16_t>()) == poisoned_out,
                  "HCA SWA vec reuses qNaN-poisoned bf16 output allocation");
            check(memcmp_equal(m_got, m_ref), "HCA global splitk vec overwrites poisoned m_out at 0 ULP");
            check(memcmp_equal(l_got, l_ref), "HCA global splitk vec overwrites poisoned l_out at 0 ULP");
            check(memcmp_equal(a_got, a_ref), "HCA global splitk vec overwrites poisoned acc_out at 0 ULP");
            check(memcmp_equal(out_got, out_ref), "HCA SWA vec overwrites poisoned out at 0 ULP");
        }
    }

    // ------------------------------------------------------------------
    // 3. MLA Sparse Split-K Decode vec<bfloat, 4>
    // ------------------------------------------------------------------
    {
        constexpr int seq = 4;
        constexpr int num_heads = 64;
        constexpr int r_kv = 512;
        constexpr int rope_dim = 64;
        constexpr int stride = r_kv + rope_dim;
        constexpr int page_rows = 256;
        constexpr int max_vis = 1013;  // non-page-multiple tail
        constexpr int topk_w = 256;
        constexpr int near_w = 64;
        constexpr int m_sel = topk_w + near_w;
        constexpr int splits_per_batch = (m_sel + 255) / 256;
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(r_kv + rope_dim));

        const Array q_abs = rand_bf16({seq, num_heads, r_kv}, rng, 0.35f);
        const Array q_rope = rand_bf16({seq, num_heads, rope_dim}, rng, 0.35f);
        const Array sink_f32 = rand_f32({num_heads}, rng, 0.4f);
        const int32_t pos_v[seq] = {1012, 777, 300, 19};
        const Array positions = detail::make_int32_array(pos_v, {seq});

        std::vector<int32_t> sel_v(static_cast<size_t>(seq) * m_sel, -1);
        for (int t = 0; t < seq; ++t) {
            const int p = pos_v[t];
            const int old_cnt = std::max(0, p + 1 - near_w);
            const int take_top = std::min(topk_w, old_cnt);
            for (int k = 0; k < take_top; ++k) {
                sel_v[static_cast<size_t>(t) * m_sel + k] = (k * old_cnt) / std::max(1, take_top);
            }
            for (int k = 0; k < near_w && old_cnt + k <= p; ++k) {
                sel_v[static_cast<size_t>(t) * m_sel + topk_w + k] = old_cnt + k;
            }
        }
        const Array selected_ids = detail::make_int32_array(sel_v.data(), {seq, m_sel});

        std::vector<PagedBf16Page> page_objs;
        page_objs.reserve(4);
        for (int i = 0; i < 4; ++i) {
            PagedBf16Page pg(page_rows, stride);
            pg.rows = rand_bf16({page_rows, stride}, rng, 0.3f);
            mx::eval(pg.rows);
            page_objs.push_back(std::move(pg));
        }
        std::vector<const PagedBf16Page*> page_ptrs;
        for (const auto& pg : page_objs) page_ptrs.push_back(&pg);
        mx::eval({q_abs, q_rope, sink_f32});

        // Default GPU path vs VESPERFORGE_ERNIE55_VEC_DECODE=0.
        {
            const uint64_t before = detail::mla_sparse_vec_dispatches;
            const Array got = detail::run_mla_sparse_splitk_decode(
                q_abs, q_rope, sink_f32, selected_ids, positions,
                page_ptrs, page_rows, max_vis, topk_w, r_kv, rope_dim, sm_scale);
            check(detail::mla_sparse_vec_dispatches == before + 1u,
                  "MLA sparse splitk vec must dispatch on default GPU path");
            const uint64_t mid = detail::mla_sparse_vec_dispatches;
            const Array ref = [&] {
                ScopedEnv env_off("VESPERFORGE_ERNIE55_VEC_DECODE", "0");
                return detail::run_mla_sparse_splitk_decode(
                    q_abs, q_rope, sink_f32, selected_ids, positions,
                    page_ptrs, page_rows, max_vis, topk_w, r_kv, rope_dim, sm_scale);
            }();
            check(detail::mla_sparse_vec_dispatches == mid,
                  "VESPERFORGE_ERNIE55_VEC_DECODE=0 must not dispatch MLA sparse vec");
            check(memcmp_equal(got, ref), "MLA sparse splitk vec 0-ULP mismatch at max_vis=1013");
        }

        // Unevaluated lazy views (1-BF16 offset slice, transpose, broadcast) -> 0 vec dispatches + 0-ULP parity.
        {
            const Array flat_pad = rand_bf16({page_rows * stride + 4}, rng, 0.3f);
            const Array mt_src = rand_bf16({stride, page_rows}, rng, 0.3f);
            const Array mrow1 = rand_bf16({1, stride}, rng, 0.3f);
            mx::eval({flat_pad, mt_src, mrow1});

            // Intentionally DO NOT call mx::eval on lazy views before passing.
            const Array lazy_slice = mx::as_strided(flat_pad, {page_rows, stride}, {stride, 1}, 1);
            const Array lazy_trans = mx::transpose(mt_src, {1, 0});
            const Array lazy_bcast = mx::broadcast_to(mrow1, {page_rows, stride});
            const uint64_t before = detail::mla_sparse_vec_dispatches;
            for (const Array& view : {lazy_slice, lazy_trans, lazy_bcast}) {
                PagedBf16Page pg_view = page_objs[0];
                pg_view.rows = view;
                std::vector<const PagedBf16Page*> v_ptrs{&pg_view, &page_objs[1], &page_objs[2], &page_objs[3]};
                const Array got = detail::run_mla_sparse_splitk_decode(
                    q_abs, q_rope, sink_f32, selected_ids, positions,
                    v_ptrs, page_rows, max_vis, topk_w, r_kv, rope_dim, sm_scale);
                const Array ref = [&] {
                    ScopedEnv env_off("VESPERFORGE_ERNIE55_VEC_DECODE", "0");
                    return detail::run_mla_sparse_splitk_decode(
                        q_abs, q_rope, sink_f32, selected_ids, positions,
                        v_ptrs, page_rows, max_vis, topk_w, r_kv, rope_dim, sm_scale);
                }();
                check(memcmp_equal(got, ref), "MLA sparse lazy-view fallback must match stock at 0 ULP");
            }
            check(detail::mla_sparse_vec_dispatches == before,
                  "unevaluated lazy MLA page views (slice/transpose/broadcast) must fall back to stock");
        }

        // Isolated extremes per query: q0=+-0.0 (pos=19), q1=subnormal+max_bf16 (pos=300),
        // q2=+-inf (pos=777), q3=qNaN (pos=1012, exclusive qNaN KV row 1012).
        {
            const uint64_t before = detail::mla_sparse_vec_dispatches;
            const Array qa_ext = make_isolated_extreme_q_bf16(num_heads, r_kv, rng);
            const Array qr_ext = make_isolated_extreme_q_bf16(num_heads, rope_dim, rng);
            const int32_t ext_pos_v[seq] = {19, 300, 777, 1012};
            const Array ext_positions = detail::make_int32_array(ext_pos_v, {seq});
            std::vector<int32_t> ext_sel_v(static_cast<size_t>(seq) * m_sel, -1);
            for (int t = 0; t < seq; ++t) {
                const int p = ext_pos_v[t];
                const int old_cnt = std::max(0, p + 1 - near_w);
                const int take_top = std::min(topk_w, old_cnt);
                for (int k = 0; k < take_top; ++k) {
                    ext_sel_v[static_cast<size_t>(t) * m_sel + k] = (k * old_cnt) / std::max(1, take_top);
                }
                for (int k = 0; k < near_w && old_cnt + k <= p; ++k) {
                    ext_sel_v[static_cast<size_t>(t) * m_sel + topk_w + k] = old_cnt + k;
                }
            }
            const Array ext_sel = detail::make_int32_array(ext_sel_v.data(), {seq, m_sel});
            // Put qNaN only in KV row 1012 (page 3, local row 244), visible exclusively to query 3.
            PagedBf16Page pg3_ext = page_objs[3];
            Array pg3_u16 = mx::contiguous(mx::view(page_objs[3].rows, mx::uint16));
            mx::eval(pg3_u16);
            std::vector<uint16_t> pg3_raw(pg3_u16.data<uint16_t>(), pg3_u16.data<uint16_t>() + pg3_u16.size());
            const int local_1012 = 1012 - 3 * page_rows;
            for (int d = 0; d < r_kv; ++d) {
                pg3_raw[static_cast<size_t>(local_1012) * stride + d] = 0x7fc1u;
            }
            pg3_ext.rows = mx::view(Array(pg3_raw.data(), {page_rows, stride}, mx::uint16), mx::bfloat16);
            mx::eval(pg3_ext.rows);
            std::vector<const PagedBf16Page*> ext_ptrs{&page_objs[0], &page_objs[1], &page_objs[2], &pg3_ext};

            // Give query 3 finite q so score(1012) is finite and w * qNaN propagates into acc_out.
            Array qa_q3_fin = rand_bf16({1, num_heads, r_kv}, rng, 0.35f);
            Array qr_q3_fin = rand_bf16({1, num_heads, rope_dim}, rng, 0.35f);
            Array qa_iso = mx::concatenate({mx::slice(qa_ext, {0, 0, 0}, {3, num_heads, r_kv}), qa_q3_fin}, 0);
            Array qr_iso = mx::concatenate({mx::slice(qr_ext, {0, 0, 0}, {3, num_heads, rope_dim}), qr_q3_fin}, 0);
            mx::eval({qa_iso, qr_iso});

            const Array got = detail::run_mla_sparse_splitk_decode(
                qa_iso, qr_iso, sink_f32, ext_sel, ext_positions,
                ext_ptrs, page_rows, max_vis, topk_w, r_kv, rope_dim, sm_scale);
            check(detail::mla_sparse_vec_dispatches == before + 1u,
                  "MLA sparse isolated extremes must dispatch vec");
            const Array ref = [&] {
                ScopedEnv env_off("VESPERFORGE_ERNIE55_VEC_DECODE", "0");
                return detail::run_mla_sparse_splitk_decode(
                    qa_iso, qr_iso, sink_f32, ext_sel, ext_positions,
                    ext_ptrs, page_rows, max_vis, topk_w, r_kv, rope_dim, sm_scale);
            }();
            check(memcmp_equal(got, ref), "MLA sparse splitk vec isolated extremes must match at 0 ULP");
            const auto o_f = to_f32_vec(got);
            check(std::isfinite(o_f[0]), "MLA query 0 (+-0.0) must remain finite");
            check(std::isfinite(o_f[3u * num_heads * r_kv]),
                  "MLA query 3 must skip NaN split 1 and keep finite split 0 matching stock");
        }

        // Short MLA page (both mismatched rows and genuine short first page capacity_rows=16)
        // must throw std::invalid_argument on BOTH default and =0 paths.
        {
            PagedBf16Page short_rows_pg(page_rows, stride);
            short_rows_pg.rows = rand_bf16({16, stride}, rng, 0.3f);
            mx::eval(short_rows_pg.rows);
            PagedBf16Page short_cap_pg(16, stride);
            short_cap_pg.rows = rand_bf16({16, stride}, rng, 0.3f);
            mx::eval(short_cap_pg.rows);
            std::vector<const PagedBf16Page*> short_rows_ptrs{&short_rows_pg, &page_objs[1], &page_objs[2], &page_objs[3]};
            std::vector<const PagedBf16Page*> short_cap_ptrs{&short_cap_pg, &page_objs[1], &page_objs[2], &page_objs[3]};
            auto expect_short_throws = [&](const std::vector<const PagedBf16Page*>& ptrs,
                                           const char* env_val, const std::string& label) {
                ScopedEnv env("VESPERFORGE_ERNIE55_VEC_DECODE", env_val);
                bool threw = false;
                try {
                    (void)detail::run_mla_sparse_splitk_decode(
                        q_abs, q_rope, sink_f32, selected_ids, positions,
                        ptrs, page_rows, max_vis, topk_w, r_kv, rope_dim, sm_scale);
                } catch (const std::invalid_argument&) {
                    threw = true;
                }
                check(threw, label);
            };
            expect_short_throws(short_rows_ptrs, "1", "MLA short rows page must throw invalid_argument when enabled");
            expect_short_throws(short_rows_ptrs, "0", "MLA short rows page must throw invalid_argument when disabled");
            expect_short_throws(short_cap_ptrs, "1", "MLA short first page (cap=16) must throw invalid_argument when enabled");
            expect_short_throws(short_cap_ptrs, "0", "MLA short first page (cap=16) must throw invalid_argument when disabled");
        }

        // True qNaN output buffer pool poisoning for Split-K f32 (m, l, acc) AND final bf16 out.
        {
            Array m_ref(0.0f), l_ref(0.0f), a_ref(0.0f);
            const Array ref = [&] {
                ScopedEnv env_off("VESPERFORGE_ERNIE55_VEC_DECODE", "0");
                return detail::run_mla_sparse_splitk_decode(
                    q_abs, q_rope, sink_f32, selected_ids, positions,
                    page_ptrs, page_rows, max_vis, topk_w, r_kv, rope_dim, sm_scale,
                    &m_ref, &l_ref, &a_ref);
            }();
            mx::eval({m_ref, l_ref, a_ref, ref});
            mx::synchronize();
            mx::clear_cache();

            const size_t ml_elems = static_cast<size_t>(seq) * num_heads * splits_per_batch;
            const size_t acc_elems = ml_elems * r_kv;
            const size_t out_elems = static_cast<size_t>(seq) * num_heads * r_kv;
            std::set<const void*> poisoned_ml;
            const void* poisoned_acc = nullptr;
            const void* poisoned_out = nullptr;
            {
                const std::vector<uint32_t> qnan_ml(ml_elems, 0x7fc17fc1u);
                const std::vector<uint32_t> qnan_acc(acc_elems, 0x7fc17fc1u);
                const std::vector<uint16_t> qnan_out(out_elems, 0x7fc1u);
                const Array b_ml0 = mx::view(Array(qnan_ml.data(), {seq, num_heads, splits_per_batch}, mx::uint32), mx::float32);
                const Array b_ml1 = mx::view(Array(qnan_ml.data(), {seq, num_heads, splits_per_batch}, mx::uint32), mx::float32);
                const Array b_acc = mx::view(Array(qnan_acc.data(), {seq, num_heads, splits_per_batch, r_kv}, mx::uint32), mx::float32);
                const Array b_out = mx::view(Array(qnan_out.data(), {seq, num_heads, r_kv}, mx::uint16), mx::bfloat16);
                mx::eval({b_ml0, b_ml1, b_acc, b_out});
                mx::synchronize();
                poisoned_ml.insert(static_cast<const void*>(b_ml0.data<float>()));
                poisoned_ml.insert(static_cast<const void*>(b_ml1.data<float>()));
                poisoned_acc = static_cast<const void*>(b_acc.data<float>());
                poisoned_out = static_cast<const void*>(b_out.data<uint16_t>());
            }
            {
                const std::vector<uint32_t> qnan_ml(ml_elems, 0x7fc17fc1u);
                const std::vector<uint32_t> qnan_acc(acc_elems, 0x7fc17fc1u);
                const std::vector<uint16_t> qnan_out(out_elems, 0x7fc1u);
                const Array p_ml0 = mx::view(Array(qnan_ml.data(), {seq, num_heads, splits_per_batch}, mx::uint32), mx::float32);
                const Array p_ml1 = mx::view(Array(qnan_ml.data(), {seq, num_heads, splits_per_batch}, mx::uint32), mx::float32);
                const Array p_acc = mx::view(Array(qnan_acc.data(), {seq, num_heads, splits_per_batch, r_kv}, mx::uint32), mx::float32);
                const Array p_out = mx::view(Array(qnan_out.data(), {seq, num_heads, r_kv}, mx::uint16), mx::bfloat16);
                mx::eval({p_ml0, p_ml1, p_acc, p_out});
                mx::synchronize();
                std::set<const void*> probe_ml{
                    static_cast<const void*>(p_ml0.data<float>()),
                    static_cast<const void*>(p_ml1.data<float>())};
                check(probe_ml == poisoned_ml && probe_ml.size() == 2u,
                      "MLA splitk f32 m/l probes reuse poisoned pool addresses");
                check(static_cast<const void*>(p_acc.data<float>()) == poisoned_acc,
                      "MLA splitk f32 acc probe reuses poisoned pool address");
                check(static_cast<const void*>(p_out.data<uint16_t>()) == poisoned_out,
                      "MLA sparse bf16 out probe reuses poisoned pool address");
            }
            // Do NOT call clear_cache() before running candidate.
            const uint64_t before = detail::mla_sparse_vec_dispatches;
            Array m_got(0.0f), l_got(0.0f), a_got(0.0f);
            const Array got = detail::run_mla_sparse_splitk_decode(
                q_abs, q_rope, sink_f32, selected_ids, positions,
                page_ptrs, page_rows, max_vis, topk_w, r_kv, rope_dim, sm_scale,
                &m_got, &l_got, &a_got);
            mx::eval({m_got, l_got, a_got, got});
            mx::synchronize();
            check(detail::mla_sparse_vec_dispatches == before + 1u,
                  "MLA qNaN pool test must dispatch sparse splitk vec");
            std::set<const void*> got_ml{
                static_cast<const void*>(m_got.data<float>()),
                static_cast<const void*>(l_got.data<float>())};
            check(got_ml == poisoned_ml,
                  "MLA sparse splitk vec reuses qNaN-poisoned f32 m/l allocations");
            check(static_cast<const void*>(a_got.data<float>()) == poisoned_acc,
                  "MLA sparse splitk vec reuses qNaN-poisoned f32 acc allocation");
            check(static_cast<const void*>(got.data<uint16_t>()) == poisoned_out,
                  "MLA sparse vec reuses qNaN-poisoned bf16 output allocation");
            check(memcmp_equal(m_got, m_ref), "MLA sparse splitk vec overwrites poisoned m_out at 0 ULP");
            check(memcmp_equal(l_got, l_ref), "MLA sparse splitk vec overwrites poisoned l_out at 0 ULP");
            check(memcmp_equal(a_got, a_ref), "MLA sparse splitk vec overwrites poisoned acc_out at 0 ULP");
            check(memcmp_equal(got, ref), "MLA sparse vec overwrites poisoned bf16 output at 0 ULP");
        }
    }
}

void test_indexer_tile_pipeline_and_nax_guards() {
    std::mt19937 rng(0x51a9e2u);

    // ------------------------------------------------------------------
    // 1. Multi-tile 1-lag pipeline counter, 0-ULP parity, qNaN pool reuse,
    //    and CPU/env=0 zero-dispatch guard.
    // ------------------------------------------------------------------
    {
        Ernie55AttnConfig cfg;
        cfg.mla_sliding_window = 128;
        cfg.index_n_heads = 64;
        cfg.index_head_dim = 128;
        cfg.index_topk = 2048;
        cfg.mla_page_rows = 4096;

        constexpr int seq = 512;   // q_tile=128 -> 4 tiles -> 3 lag evals
        constexpr int start_pos = 4096;
        constexpr int total_k = start_pos + seq;
        const int topk_w = cfg.index_topk;
        const int near_w = cfg.mla_sliding_window;
        const int sel_w = topk_w + near_w;

        PagedBf16Pool idx_pool(cfg.index_head_dim, cfg.mla_page_rows,
                               ((total_k + cfg.mla_page_rows - 1) / cfg.mla_page_rows) * cfg.mla_page_rows);
        for (int off = 0; off < total_k; off += cfg.mla_page_rows) {
            const int take = std::min(cfg.mla_page_rows, total_k - off);
            Array page = rand_bf16({take, cfg.index_head_dim}, rng, 0.3f);
            mx::eval(page);
            idx_pool.append(page);
        }
        std::vector<Array> pool_roots;
        idx_pool.collect_roots(pool_roots);
        mx::eval(pool_roots);

        const Array iq = rand_bf16({seq, cfg.index_n_heads, cfg.index_head_dim}, rng, 0.3f);
        const Array u = rand_f32({seq, cfg.index_n_heads}, rng, 0.3f);
        mx::eval({iq, u});
        std::vector<int> q_positions(static_cast<size_t>(seq));
        for (int i = 0; i < seq; ++i) q_positions[static_cast<size_t>(i)] = start_pos + i;

        // Default GPU path: exact 1-lag count (num_tiles - 1 = 3).
        const uint64_t before_gpu = indexer_detail::indexer_pipe_lag_evals;
        const Array got_gpu = select_mla_dsa_indices(cfg, iq, u, idx_pool, q_positions, false);
        mx::eval(got_gpu);
        mx::synchronize();
        check(indexer_detail::indexer_pipe_lag_evals == before_gpu + 3u,
              "select_mla_dsa_indices 1-lag must record num_tiles - 1 lag evals on GPU");

        // VESPERFORGE_ERNIE55_INDEXER_PIPE=0: 0 lag evals and 0-ULP memcmp parity.
        const uint64_t before_off = indexer_detail::indexer_pipe_lag_evals;
        const Array ref_off = [&] {
            ScopedEnv env_off("VESPERFORGE_ERNIE55_INDEXER_PIPE", "0");
            Array out = select_mla_dsa_indices(cfg, iq, u, idx_pool, q_positions, false);
            mx::eval(out);
            mx::synchronize();
            return out;
        }();
        check(indexer_detail::indexer_pipe_lag_evals == before_off,
              "VESPERFORGE_ERNIE55_INDEXER_PIPE=0 must not run 1-lag evals");
        check(memcmp_equal(got_gpu, ref_off),
              "select_mla_dsa_indices 1-lag must match unpipelined output at 0 ULP");

        // CPU device guard: 0 lag evals and shape preserved lazily.
        {
            ScopedEnv env_on("VESPERFORGE_ERNIE55_INDEXER_PIPE", "1");
            ScopedDevice cpu_dev(mx::Device::cpu);
            const uint64_t before_cpu = indexer_detail::indexer_pipe_lag_evals;
            const Array out_cpu = select_mla_dsa_indices(cfg, iq, u, idx_pool, q_positions, false);
            check(out_cpu.shape() == mx::Shape({seq, sel_w}),
                  "CPU select_mla_dsa_indices must keep expected output shape");
            check(indexer_detail::indexer_pipe_lag_evals == before_cpu,
                  "CPU device must not run GPU 1-lag tile evals");
        }

        // True qNaN output buffer pool poisoning: synchronize + clear_cache, poison target
        // final output shape [seq, sel_w], verify reuse, and run candidate WITHOUT clear_cache.
        {
            mx::synchronize();
            mx::clear_cache();
            const size_t out_elems = static_cast<size_t>(seq) * static_cast<size_t>(sel_w);
            const void* poisoned_out = nullptr;
            {
                const std::vector<uint32_t> qnan_u32(out_elems, 0x7fc17fc1u);
                const Array b_out(qnan_u32.data(), {seq, sel_w}, mx::uint32);
                mx::eval(b_out);
                mx::synchronize();
                poisoned_out = static_cast<const void*>(b_out.data<uint32_t>());
            }
            {
                const std::vector<uint32_t> qnan_u32(out_elems, 0x7fc17fc1u);
                const Array p_out(qnan_u32.data(), {seq, sel_w}, mx::uint32);
                mx::eval(p_out);
                mx::synchronize();
                check(static_cast<const void*>(p_out.data<uint32_t>()) == poisoned_out,
                      "select_mla_dsa_indices qNaN probe must reuse poisoned pool address");
            }
            // Do NOT call clear_cache() before running candidate.
            const uint64_t before_poison = indexer_detail::indexer_pipe_lag_evals;
            const Array got_poison = select_mla_dsa_indices(cfg, iq, u, idx_pool, q_positions, false);
            mx::eval(got_poison);
            mx::synchronize();
            check(indexer_detail::indexer_pipe_lag_evals == before_poison + 3u,
                  "qNaN pool test must exercise 1-lag pipeline");
            check(static_cast<const void*>(got_poison.data<int32_t>()) == poisoned_out,
                  "select_mla_dsa_indices 1-lag must reuse qNaN-poisoned output allocation");
            check(memcmp_equal(got_poison, ref_off),
                  "select_mla_dsa_indices 1-lag must overwrite poisoned output at 0 ULP");
        }
    }

    // ------------------------------------------------------------------
    // 2. Multi-tile peak memory hard assertion: 1-lag strictly bounds peak
    //    delta well below unpipelined scheduling.
    // ------------------------------------------------------------------
    {
        Ernie55AttnConfig cfg;
        cfg.mla_sliding_window = 128;
        cfg.index_n_heads = 64;
        cfg.index_head_dim = 128;
        cfg.index_topk = 2048;
        cfg.mla_page_rows = 4096;

        constexpr int seq = 1024;   // q_tile=128 -> 8 tiles
        constexpr int start_pos = 32768;
        constexpr int total_k = start_pos + seq;

        PagedBf16Pool idx_pool(cfg.index_head_dim, cfg.mla_page_rows,
                               ((total_k + cfg.mla_page_rows - 1) / cfg.mla_page_rows) * cfg.mla_page_rows);
        for (int off = 0; off < total_k; off += cfg.mla_page_rows) {
            const int take = std::min(cfg.mla_page_rows, total_k - off);
            Array page = rand_bf16({take, cfg.index_head_dim}, rng, 0.3f);
            mx::eval(page);
            idx_pool.append(page);
        }
        std::vector<Array> pool_roots;
        idx_pool.collect_roots(pool_roots);
        mx::eval(pool_roots);

        const Array iq = rand_bf16({seq, cfg.index_n_heads, cfg.index_head_dim}, rng, 0.3f);
        const Array u = rand_f32({seq, cfg.index_n_heads}, rng, 0.3f);
        mx::eval({iq, u});
        mx::synchronize();
        std::vector<int> q_positions(static_cast<size_t>(seq));
        for (int i = 0; i < seq; ++i) q_positions[static_cast<size_t>(i)] = start_pos + i;

        auto measure_peak_delta = [&](const char* env_val) -> size_t {
            ScopedEnv env("VESPERFORGE_ERNIE55_INDEXER_PIPE", env_val);
            mx::synchronize();
            mx::clear_cache();
            const size_t base = mx::get_active_memory();
            mx::reset_peak_memory();
            Array out = select_mla_dsa_indices(cfg, iq, u, idx_pool, q_positions, false);
            mx::eval(out);
            mx::synchronize();
            const size_t peak = mx::get_peak_memory();
            return peak > base ? (peak - base) : 0u;
        };

        // Warmup once before measuring peak deltas.
        (void)measure_peak_delta("1");
        const size_t peak_off = measure_peak_delta("0");
        const size_t peak_on = measure_peak_delta("1");
        check(peak_on + (48u * 1024u * 1024u) <= peak_off,
              "select_mla_dsa_indices 1-lag must reduce multi-tile peak delta by >= 48 MiB at 32K");
    }

    // ------------------------------------------------------------------
    // 3. score_pages_nax_or_simd unevaluated 1-BF16 offset Slice &
    //    mx::copy(lazy_slice) alignment guard + short-page rejection.
    // ------------------------------------------------------------------
    {
        constexpr int q_len = 32;  // > 16 to enter NAX path when available
        constexpr int h_idx = 64;
        constexpr int d_idx = 128;
        constexpr int page_rows = 256;
        constexpr int batch_rows = 256;

        const Array iq = rand_bf16({q_len, h_idx, d_idx}, rng, 0.3f);
        const Array u = rand_f32({q_len, h_idx}, rng, 0.3f);
        const std::vector<int32_t> oc_v(static_cast<size_t>(q_len), batch_rows);
        const Array old_counts = detail::make_int32_array(oc_v.data(), {q_len});

        // Build flat padded buffer and extract an independent 8B-aligned reference page.
        const Array flat_pad = rand_bf16({page_rows * (d_idx + 2) + 4}, rng, 0.3f);
        mx::eval({iq, u, flat_pad});

        const Array ref_aligned = [&] {
            Array c = mx::contiguous(mx::as_strided(flat_pad, {page_rows, d_idx}, {d_idx, 1}, 1));
            mx::eval(c);
            auto buf = mx::allocator::malloc(c.nbytes());
            std::memcpy(buf.buffer().raw_ptr(), c.data<void>(), c.nbytes());
            return Array(std::move(buf), c.shape(), c.dtype());
        }();
        check(indexer_detail::is_bf16_vec4_aligned_2d(ref_aligned, d_idx),
              "independent reference page must be 8B aligned");

        const bool expect_nax = mx::metal::is_nax_available();
        const uint64_t nax_before_ref = indexer_detail::indexer_nax_dispatches;
        const Array ref_keys = indexer_detail::score_pages_nax_or_simd(
            iq, u, {ref_aligned}, old_counts, page_rows, batch_rows, 0, true);
        mx::eval(ref_keys);
        if (expect_nax) {
            check(indexer_detail::indexer_nax_dispatches == nax_before_ref + 1u,
                  "score_pages_nax_or_simd must dispatch NAX kernel on ref_aligned");
        }

        // Intentionally DO NOT call mx::eval on lazy_slice, lazy_strided, or their
        // independent copy sources before passing to score_pages_nax_or_simd.
        const Array pad_2d = mx::reshape(mx::slice(flat_pad, {0}, {page_rows * (d_idx + 2)}),
                                         {page_rows, d_idx + 2});
        mx::eval(pad_2d);
        const Array ref_slice_aligned = [&] {
            Array c = mx::contiguous(mx::slice(pad_2d, {0, 1}, {page_rows, d_idx + 1}));
            mx::eval(c);
            auto buf = mx::allocator::malloc(c.nbytes());
            std::memcpy(buf.buffer().raw_ptr(), c.data<void>(), c.nbytes());
            return Array(std::move(buf), c.shape(), c.dtype());
        }();
        const uint64_t nax_before_sref = indexer_detail::indexer_nax_dispatches;
        const Array ref_slice_keys = indexer_detail::score_pages_nax_or_simd(
            iq, u, {ref_slice_aligned}, old_counts, page_rows, batch_rows, 0, true);
        mx::eval(ref_slice_keys);
        if (expect_nax) {
            check(indexer_detail::indexer_nax_dispatches == nax_before_sref + 1u,
                  "score_pages_nax_or_simd must dispatch NAX kernel on ref_slice_aligned");
        }

        const Array lazy_slice = mx::slice(pad_2d, {0, 1}, {page_rows, d_idx + 1});
        const Array lazy_slice_copy = mx::copy(mx::slice(pad_2d, {0, 1}, {page_rows, d_idx + 1}));
        const Array lazy_strided = mx::as_strided(flat_pad, {page_rows, d_idx}, {d_idx, 1}, 1);
        const Array lazy_strided_copy = mx::copy(mx::as_strided(flat_pad, {page_rows, d_idx}, {d_idx, 1}, 1));
        check(!indexer_detail::is_bf16_vec4_aligned_2d(lazy_slice, d_idx),
              "1-BF16 offset lazy Slice must be rejected by vec4 alignment guard");
        check(!indexer_detail::is_bf16_vec4_aligned_2d(lazy_slice_copy, d_idx),
              "mx::copy(lazy_slice) must be rejected by recursive Copy alignment guard");
        check(!indexer_detail::is_bf16_vec4_aligned_2d(lazy_strided, d_idx),
              "1-BF16 offset lazy AsStrided must be rejected by vec4 alignment guard");
        check(!indexer_detail::is_bf16_vec4_aligned_2d(lazy_strided_copy, d_idx),
              "mx::copy(lazy_strided) must be rejected by recursive Copy alignment guard");

        const uint64_t nax_before_lazy = indexer_detail::indexer_nax_dispatches;
        const Array got_slice = indexer_detail::score_pages_nax_or_simd(
            iq, u, {lazy_slice}, old_counts, page_rows, batch_rows, 0, true);
        const Array got_slice_copy = indexer_detail::score_pages_nax_or_simd(
            iq, u, {lazy_slice_copy}, old_counts, page_rows, batch_rows, 0, true);
        const Array got_strided = indexer_detail::score_pages_nax_or_simd(
            iq, u, {lazy_strided}, old_counts, page_rows, batch_rows, 0, true);
        const Array got_strided_copy = indexer_detail::score_pages_nax_or_simd(
            iq, u, {lazy_strided_copy}, old_counts, page_rows, batch_rows, 0, true);
        if (expect_nax) {
            check(indexer_detail::indexer_nax_dispatches == nax_before_lazy + 4u,
                  "score_pages_nax_or_simd must dispatch NAX kernel on all four materialized lazy views");
        }
        check(memcmp_equal(got_slice, ref_slice_keys),
              "score_pages_nax_or_simd lazy 1-BF16 Slice must match independent aligned ref at 0 ULP");
        check(memcmp_equal(got_slice_copy, ref_slice_keys),
              "score_pages_nax_or_simd mx::copy(lazy_slice) must match independent aligned ref at 0 ULP");
        check(memcmp_equal(got_strided, ref_keys),
              "score_pages_nax_or_simd lazy 1-BF16 AsStrided must match independent aligned ref at 0 ULP");
        check(memcmp_equal(got_strided_copy, ref_keys),
              "score_pages_nax_or_simd mx::copy(lazy_strided) must match independent aligned ref at 0 ULP");

        // AsType and Full reuse a donated input buffer with its offset. The page owns the only
        // reference to a 2-byte offset input, so the guard must reject the lazy page.
        const Array ref_i16 = mx::view(ref_aligned, mx::int16);
        const Array ref_cast = mx::astype(ref_i16, mx::bfloat16);
        mx::eval(ref_i16, ref_cast);
        check(indexer_detail::is_bf16_vec4_aligned_2d(ref_cast, d_idx),
              "cast reference page must be 8B aligned");
        // An empty cache gives `flat` a buffer of its own size, so MLX can donate it.
        auto offset_input = [&](const Array& values) {
            mx::synchronize();
            mx::clear_cache();
            const Array flat = mx::concatenate({mx::zeros({1}, values.dtype()), mx::flatten(values)});
            mx::eval(flat);
            Array view = mx::reshape(mx::slice(flat, {1}, {1 + page_rows * d_idx}), {page_rows, d_idx});
            mx::eval(view);
            return view;
        };
        struct DonatedPage {
            const char* name;
            Array expected;
            std::function<Array()> make;
        };
        const std::vector<DonatedPage> donated_pages{
            {"AsType", ref_cast, [&] {
                 Array in = offset_input(ref_i16);
                 mx::synchronize();
                 return mx::astype(std::move(in), mx::bfloat16);
             }},
            {"Full", ref_aligned, [&] {
                 Array in = offset_input(ref_aligned);
                 mx::synchronize();
                 return mx::full({page_rows, d_idx}, std::move(in), mx::bfloat16, mx::Device::cpu);
             }},
        };
        for (const DonatedPage& c : donated_pages) {
            const std::string name = c.name;
            Array evaluated = c.make();
            mx::eval(evaluated);
            check(evaluated.flags().row_contiguous &&
                      (reinterpret_cast<uintptr_t>(evaluated.data<void>()) % 8u) == 2u,
                  name + " must inherit the 2-byte offset of a donated input");
            check(!indexer_detail::is_bf16_vec4_aligned_2d(c.make(), d_idx),
                  name + " of a 2-byte offset input must be rejected by the vec4 alignment guard");
            for (const bool nax : {false, true}) {
                const uint64_t bk32_before = indexer_detail::indexer_bk32_dispatches;
                const uint64_t nax_before = indexer_detail::indexer_nax_dispatches;
                auto score = [&](const Array& page) {
                    return nax ? indexer_detail::score_pages_nax_or_simd(
                                     iq, u, {page}, old_counts, page_rows, batch_rows, 0, true)
                               : indexer_detail::score_pages_simd(
                                     iq, u, {page}, old_counts, page_rows, batch_rows, 0);
                };
                const Array got = score(c.make());
                mx::eval(got);
                if (!nax) {
                    check(indexer_detail::indexer_bk32_dispatches == bk32_before,
                          name + " page with an unknown offset must not enter the BK32 kernel");
                }
                const Array want = score(c.expected);
                mx::eval(want);
                check(memcmp_equal(got, want),
                      name + " page with a donated offset must match the aligned page at 0 ULP");
                if (nax && expect_nax) {
                    check(indexer_detail::indexer_nax_dispatches == nax_before + 2u,
                          name + " page must keep the NAX kernel");
                }
                if (!nax) {
                    check(indexer_detail::indexer_bk32_dispatches == bk32_before + 1u,
                          name + " aligned reference page must enter the BK32 kernel");
                }
            }
        }

        // A lazy page passes the guard only when its evaluated layout is dense and 8B aligned.
        const Array f32 = mx::astype(ref_aligned, mx::float32);
        const Array f32_cols = mx::contiguous(mx::transpose(f32));
        const Array bf16_cols = mx::contiguous(mx::transpose(ref_aligned));
        const Array f32_wide = mx::concatenate({f32, f32}, 1);
        mx::eval({f32, f32_cols, bf16_cols, f32_wide});
        const auto first_row = [&](const Array& values) { return mx::slice(values, {0, 0}, {1, d_idx}); };
        struct LazyPage {
            const char* name;
            Array page;
            bool accepted;
        };
        const std::vector<LazyPage> lazy_pages{
            {"AsType of dense FP32", mx::astype(f32, mx::bfloat16), true},
            {"AsType of offset FP32", mx::astype(offset_input(f32), mx::bfloat16), true},
            {"AsType of transposed FP32", mx::astype(mx::transpose(f32_cols), mx::bfloat16), false},
            {"AsType of broadcast FP32",
             mx::astype(mx::broadcast_to(first_row(f32), {page_rows, d_idx}), mx::bfloat16), false},
            {"AsType of strided FP32",
             mx::astype(mx::slice(f32_wide, {0, 0}, {page_rows, 2 * d_idx}, {1, 2}), mx::bfloat16), false},
            {"AsType of dense INT16", mx::astype(ref_i16, mx::bfloat16), true},
            {"Contiguous of dense BF16", mx::contiguous(ref_aligned, true), true},
            {"Contiguous of transposed BF16", mx::contiguous(mx::transpose(bf16_cols), true), false},
            {"Full of one element", mx::full({page_rows, d_idx}, Array(1.5f), mx::bfloat16), true},
            {"Full of dense BF16", mx::full({page_rows, d_idx}, ref_aligned, mx::bfloat16), true},
            {"Full of transposed BF16", mx::full({page_rows, d_idx}, mx::transpose(bf16_cols), mx::bfloat16), false},
            {"Full of one row", mx::full({page_rows, d_idx}, first_row(ref_aligned), mx::bfloat16), false},
            {"SliceUpdate on zeros",
             mx::slice_update(mx::zeros({page_rows, d_idx}, mx::bfloat16), first_row(ref_aligned), {2, 0}, {3, d_idx}),
             true},
        };
        for (const LazyPage& c : lazy_pages) {
            const std::string name = c.name;
            Array page = c.page;
            check(page.status() == Array::Status::unscheduled, name + " page must be lazy");
            const bool accepted = indexer_detail::is_bf16_vec4_aligned_2d(page, d_idx);
            check(accepted == c.accepted, name + " page alignment verdict");
            mx::eval(page);
            check(!accepted || indexer_detail::is_bf16_vec4_aligned_2d(page, d_idx),
                  name + " page must stay aligned after evaluation");
        }

        // Short page, two-page valid short-tail pass, two-page tail-1-row-short reject,
        // and >16-page batch reject.
        const Array short_page = rand_bf16({16, d_idx}, rng, 0.3f);
        mx::eval(short_page);
        bool threw = false;
        try {
            (void)indexer_detail::score_pages_nax_or_simd(
                iq, u, {short_page}, old_counts, page_rows, batch_rows, 0, true);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "score_pages_nax_or_simd must reject short page with invalid_argument");

        // Two-page valid short tail (page0=256, page1=44, batch_rows=300) must pass and
        // match a full two-page reference at 0 ULP. A tail with 43 rows must throw.
        constexpr int tail_rows = 44;
        constexpr int two_batch = page_rows + tail_rows;
        const std::vector<int32_t> oc_two(static_cast<size_t>(q_len), two_batch);
        const Array old_two = detail::make_int32_array(oc_two.data(), {q_len});
        const Array p0 = rand_bf16({page_rows, d_idx}, rng, 0.3f);
        const Array p1_full = rand_bf16({page_rows, d_idx}, rng, 0.3f);
        const Array p1_tail = mx::contiguous(mx::slice(p1_full, {0, 0}, {tail_rows, d_idx}));
        const Array p1_short = mx::contiguous(mx::slice(p1_full, {0, 0}, {tail_rows - 1, d_idx}));
        mx::eval({p0, p1_full, p1_tail, p1_short});

        const Array two_ref = indexer_detail::score_pages_nax_or_simd(
            iq, u, {p0, p1_full}, old_two, page_rows, two_batch, 0, true);
        const uint64_t nax_before_tail = indexer_detail::indexer_nax_dispatches;
        const Array two_got = indexer_detail::score_pages_nax_or_simd(
            iq, u, {p0, p1_tail}, old_two, page_rows, two_batch, 0, true);
        if (expect_nax) {
            check(indexer_detail::indexer_nax_dispatches == nax_before_tail + 1u,
                  "score_pages_nax_or_simd must dispatch NAX kernel on valid two-page short tail");
        }
        check(memcmp_equal(two_got, two_ref),
              "two-page valid short tail must match full two-page reference at 0 ULP");

        bool threw_tail_short = false;
        try {
            (void)indexer_detail::score_pages_nax_or_simd(
                iq, u, {p0, p1_short}, old_two, page_rows, two_batch, 0, true);
        } catch (const std::invalid_argument&) {
            threw_tail_short = true;
        }
        check(threw_tail_short,
              "score_pages_nax_or_simd must reject two-page tail missing one row");

        // 17-page batch (> kIndexerMaxPages) must throw on both NAX and SIMD entry points.
        std::vector<Array> pages_17(17u, p0);
        constexpr int batch_17 = 17 * page_rows;
        const std::vector<int32_t> oc_17(static_cast<size_t>(q_len), batch_17);
        const Array old_17 = detail::make_int32_array(oc_17.data(), {q_len});
        bool threw_17_nax = false;
        try {
            (void)indexer_detail::score_pages_nax_or_simd(
                iq, u, pages_17, old_17, page_rows, batch_17, 0, true);
        } catch (const std::invalid_argument&) {
            threw_17_nax = true;
        }
        check(threw_17_nax,
              "score_pages_nax_or_simd must reject 17-page batch exceeding kIndexerMaxPages");
        bool threw_17_simd = false;
        try {
            (void)indexer_detail::score_pages_simd(
                iq, u, pages_17, old_17, page_rows, batch_17, 0);
        } catch (const std::invalid_argument&) {
            threw_17_simd = true;
        }
        check(threw_17_simd,
              "score_pages_simd must reject 17-page batch exceeding kIndexerMaxPages");
    }
}

void test_mla_splitk_direct_reduce_0ulp() {
    std::cout << "[test] MLA Split-K direct reduction: offset, special rows, guards, and batch tails\n";
    constexpr int heads = 8, rank = 64, rope = 32, page_rows = 8, stride = rank + rope;
    constexpr int candidates = 1025, max_seq = 16;
    constexpr float scale = 0.125f;
    std::mt19937 rng(322);
    const Array flat_sink = rand_f32({heads + 4}, rng);
    Array sink = mx::slice(flat_sink, {1}, {heads + 1});
    mx::eval(sink);
    check(sink.flags().row_contiguous && sink.offset() == 4u &&
              reinterpret_cast<uintptr_t>(sink.data<void>()) % 16u == 4u,
          "MLA direct reduction sink is a flat 4-byte-offset slice");

    std::vector<uint16_t> kv_bits(page_rows * stride);
    for (uint16_t& value : kv_bits) {
        value = static_cast<uint16_t>(0x3d00u + (rng() % 256u) + ((rng() & 1u) << 15u));
    }
    PagedBf16Page normal(page_rows, stride), poisoned(page_rows, stride);
    normal.rows = mx::view(Array(kv_bits.data(), {page_rows, stride}, mx::uint16), mx::bfloat16);
    std::fill_n(kv_bits.end() - stride, rank, uint16_t{0x7fc1u});
    poisoned.rows = mx::view(Array(kv_bits.data(), {page_rows, stride}, mx::uint16), mx::bfloat16);
    mx::eval({normal.rows, poisoned.rows});

    std::vector<uint16_t> q_bits(max_seq * heads * rank, 0x3d00u);
    for (int h = 0; h < heads; ++h) {
        const int inf = (heads + h) * rank;
        q_bits[inf] = 0x7f80u;
        q_bits[inf + 1] = 0xff80u;
        const int subnormal_and_zero = (2 * heads + h) * rank;
        q_bits[subnormal_and_zero] = 0x0001u;
        q_bits[subnormal_and_zero + 1] = 0x8001u;
        q_bits[subnormal_and_zero + 2] = 0x8000u;
        q_bits[subnormal_and_zero + 3] = 0x0000u;
    }
    const Array all_q = mx::view(Array(q_bits.data(), {max_seq, heads, rank}, mx::uint16), mx::bfloat16);
    const Array all_rope = rand_bf16({max_seq, heads, rope}, rng);
    mx::eval({all_q, all_rope});

    for (const int batches : {1, 4, 5, 8, 9, 19}) {
        std::vector<const PagedBf16Page*> pages(14 * batches, &normal);
        pages.back() = &poisoned;
        const int total = static_cast<int>(pages.size()) * page_rows;
        for (const int seq : {1, 4, 8, 16}) {
            const std::string cell = " batches=" + std::to_string(batches) + " seq=" + std::to_string(seq);
            std::vector<int32_t> selected(seq * candidates, -1), positions(seq, total - 2);
            positions.front() = total - 1;  // Only query zero can see the qNaN row.
            for (int row = 0; row < seq; ++row) {
                const int count = std::min(candidates, positions[row] + 1);
                for (int i = 0; i < count; ++i) {
                    selected[row * candidates + i] = count == 1 ? 0 : i * positions[row] / (count - 1);
                }
            }
            const Array q = mx::slice(all_q, {0, 0, 0}, {seq, heads, rank});
            const Array qr = mx::slice(all_rope, {0, 0, 0}, {seq, heads, rope});
            const Array ids(selected.data(), {seq, candidates}, mx::int32);
            const Array pos(positions.data(), {seq}, mx::int32);
            const uint64_t before = detail::mla_splitk_reduce_dispatches;
            std::vector<Array> stock_rows;
            for (int row = 0; row < seq; ++row) {
                Array stock_partials(0.0f);
                stock_rows.push_back(detail::run_mla_sparse_splitk_decode(
                    mx::slice(q, {row, 0, 0}, {row + 1, heads, rank}),
                    mx::slice(qr, {row, 0, 0}, {row + 1, heads, rope}), sink,
                    mx::slice(ids, {row, 0}, {row + 1, candidates}),
                    mx::slice(pos, {row}, {row + 1}), pages,
                    page_rows, total, candidates, rank, rope, scale, &stock_partials));
            }
            check(detail::mla_splitk_reduce_dispatches == before, "MLA stock reducer dispatch" + cell);
            const Array got = detail::run_mla_sparse_splitk_decode(
                q, qr, sink, ids, pos, pages, page_rows, total, candidates, rank, rope, scale);
            const size_t partial_bytes = static_cast<size_t>(seq) * static_cast<size_t>(heads) *
                                         static_cast<size_t>(batches) * 5u *
                                         static_cast<size_t>(rank + 2) * sizeof(float);
            const bool pipe_groups = detail::splitk_pipe_should_fence(partial_bytes, false) &&
                                     batches > 3 && seq * batches * 5 > 512;
            const int group = pipe_groups ? 3 : 4;
            const uint64_t expected = static_cast<uint64_t>((batches + group - 1) / group);
            check(detail::mla_splitk_reduce_dispatches == before + expected,
                  "MLA direct reducer dispatch count" + cell);
            check(memcmp_equal(got, mx::concatenate(stock_rows, 0)), "MLA direct reducer 0-ULP" + cell);
        }
    }

    const std::vector<const PagedBf16Page*> one_page{&normal};
    const Array ids = mx::zeros({1, 1}, mx::int32);
    const Array pos = mx::zeros({1}, mx::int32);
    const Array small_q = mx::slice(all_q, {0, 0, 0}, {1, 7, rank});
    const Array small_rope = mx::slice(all_rope, {0, 0, 0}, {1, 7, rope});
    const Array small_sink = mx::slice(sink, {0}, {7});
    const uint64_t before = detail::mla_splitk_reduce_dispatches;
    const Array guarded = detail::run_mla_sparse_splitk_decode(
        small_q, small_rope, small_sink, ids, pos, one_page, page_rows, page_rows, 1, rank, rope, scale);
    Array stock_partials(0.0f);
    const Array ref = detail::run_mla_sparse_splitk_decode(
        small_q, small_rope, small_sink, ids, pos, one_page, page_rows, page_rows, 1, rank, rope, scale,
        &stock_partials);
    check(detail::mla_splitk_reduce_dispatches == before && memcmp_equal(guarded, ref),
          "MLA undersized Metal inputs stay on the stock reducer at 0 ULP");

    const mx::Device saved = mx::default_device();
    mx::set_default_device(mx::Device::cpu);
    const Array empty = detail::run_mla_sparse_splitk_decode(
        mx::zeros({0, heads, rank}, mx::bfloat16), mx::zeros({0, heads, rope}, mx::bfloat16),
        sink, ids, pos, {}, page_rows, 0, 1, rank, rope, scale);
    mx::set_default_device(saved);
    check(empty.shape() == mx::Shape{0, heads, rank} && empty.size() == 0 &&
              detail::mla_splitk_reduce_dispatches == before,
          "MLA empty CPU call has no Metal reducer dispatch");
}

void test_splitk_chunked_pipe_0ulp_nan_pool_and_peak() {
    std::cout << "[test] splitk chunked tile 1-lag pipeline: counters, 0-ULP, qNaN pool, peak\n";

    struct ScopedEnv {
        const char* name;
        bool had_prev = false;
        std::string prev;
        explicit ScopedEnv(const char* n) : name(n) {
            if (const char* cur = std::getenv(name)) {
                had_prev = true;
                prev = cur;
            }
        }
        void set(const char* val) const { setenv(name, val, 1); }
        void unset() const { unsetenv(name); }
        ~ScopedEnv() {
            if (had_prev) setenv(name, prev.c_str(), 1);
            else unsetenv(name);
        }
    };

    struct ScopedDevice {
        mx::Device prev;
        explicit ScopedDevice(mx::Device d) : prev(mx::default_device()) { mx::set_default_device(d); }
        ~ScopedDevice() { mx::set_default_device(prev); }
    };

    ScopedEnv pipe_env("VESPERFORGE_ERNIE55_SPLITK_PIPE");

    // 1. CPU device guard for splitk_pipe_enabled() gate only (underlying HCA/MLA Split-K
    //    kernels are Metal GPU-only, so no CPU multi-tile kernel loop is executed here).
    {
        pipe_env.unset();
        const uint64_t hca_before = detail::hca_splitk_pipe_fences;
        const uint64_t mla_before = detail::mla_splitk_pipe_fences;
        ScopedDevice cpu_guard(mx::Device::cpu);
        check(!detail::splitk_pipe_enabled(), "splitk_pipe_enabled gate must return false on CPU device");
        check(detail::hca_splitk_pipe_fences == hca_before, "HCA splitk pipe counter unchanged by CPU gate check");
        check(detail::mla_splitk_pipe_fences == mla_before, "MLA splitk pipe counter unchanged by CPU gate check");
    }

    // 2. HCA chunked splitk multi-tile (ctx=200K -> max_global=1600, n_sp=13, q_step=39, seq=1024 -> 27 tiles).
    {
        Ernie55AttnConfig cfg;
        const int H = cfg.num_attention_heads;
        const int D = cfg.head_dim;
        const int page_rows = cfg.hca_global_page_rows;
        const int ctx = 204800;
        const int seq = 1024;
        const int start_pos = ctx - seq;
        const int max_global = ctx / cfg.compress_ratio;
        const int n_pages = (max_global + page_rows - 1) / page_rows;
        const int n_sp_total = std::max(1, (max_global + 127) / 128);
        const int q_step = std::max(1, 512 / n_sp_total);
        const uint64_t expected_fences = static_cast<uint64_t>((seq + q_step - 1) / q_step - 1);

        mx::random::seed(55121);
        Array q_rot = mx::astype(mx::random::normal({seq, H, D}) * 0.1f, mx::bfloat16);
        Array sink_f32 = mx::zeros({H}, mx::float32);
        std::vector<int32_t> pos_v(seq), lq_v(seq, 0);
        for (int i = 0; i < seq; ++i) pos_v[static_cast<size_t>(i)] = start_pos + i;
        Array pos_arr(pos_v.data(), {seq}, mx::int32);
        Array lq_arr(lq_v.data(), {seq}, mx::int32);

        const int swa_len = cfg.sliding_window - 1 + seq;
        Array swa_src = mx::astype(mx::random::normal({swa_len, D}) * 0.1f, mx::bfloat16);
        const int32_t sm_v[2] = {0, start_pos - (cfg.sliding_window - 1)};
        Array swa_meta_arr(sm_v, {2}, mx::int32);
        std::vector<Array> swa_arrs{swa_src};

        std::vector<Array> page_arrays;
        page_arrays.reserve(static_cast<size_t>(n_pages));
        for (int p = 0; p < n_pages; ++p) {
            page_arrays.push_back(mx::astype(mx::random::normal({page_rows, D}) * 0.1f, mx::bfloat16));
        }
        const int32_t lpo_v[2] = {0, n_pages};
        Array lane_page_off(lpo_v, {2}, mx::int32);
        mx::eval({q_rot, sink_f32, pos_arr, lq_arr, swa_src, swa_meta_arr, lane_page_off});
        mx::eval(page_arrays);
        mx::synchronize();

        auto run_hca = [&]() {
            return hca_run_chunked_splitk_swa(
                cfg, q_rot, sink_f32, pos_arr, lq_arr, swa_meta_arr, swa_arrs,
                page_arrays, lane_page_off, page_rows, 0, max_global);
        };

        // Baseline: VESPERFORGE_ERNIE55_SPLITK_PIPE=0
        pipe_env.set("0");
        check(!detail::splitk_pipe_enabled(), "HCA splitk_pipe_enabled must be false when env=0");
        mx::synchronize();
        mx::clear_cache();
        mx::reset_peak_memory();
        const uint64_t f_base_before = detail::hca_splitk_pipe_fences;
        Array ref = run_hca();
        mx::eval(ref);
        mx::synchronize();
        const uint64_t base_peak = mx::get_peak_memory();
        check(detail::hca_splitk_pipe_fences == f_base_before,
              "HCA splitk pipe fences must stay 0 when VESPERFORGE_ERNIE55_SPLITK_PIPE=0");

        // True qNaN buffer-pool poisoning before candidate run (no clear_cache after poison).
        pipe_env.unset();
        check(detail::splitk_pipe_enabled(), "HCA splitk_pipe_enabled must be true by default on GPU");
        mx::synchronize();
        mx::clear_cache();
        const void* poisoned_out = nullptr;
        const size_t out_elems = static_cast<size_t>(seq) * static_cast<size_t>(H) * static_cast<size_t>(D);
        {
            Array b_out = mx::zeros({seq, H, D}, mx::bfloat16);
            mx::eval(b_out);
            mx::synchronize();
            poisoned_out = static_cast<const void*>(b_out.data<uint16_t>());
        }
        {
            const std::vector<uint16_t> qnan_out(out_elems, 0x7fc1u);
            Array p_out = mx::view(Array(qnan_out.data(), {seq, H, D}, mx::uint16), mx::bfloat16);
            mx::eval(p_out);
            mx::synchronize();
            check(static_cast<const void*>(p_out.data<uint16_t>()) == poisoned_out,
                  "HCA qNaN pool probe reuses poisoned output buffer address");
        }
        check(mx::get_cache_memory() >= out_elems * sizeof(uint16_t),
              "HCA qNaN buffer remains in MLX cache before candidate run");

        const uint64_t f_pipe_before = detail::hca_splitk_pipe_fences;
        Array got_poison = run_hca();
        mx::eval(got_poison);
        mx::synchronize();
        check(detail::hca_splitk_pipe_fences == f_pipe_before + expected_fences,
              "HCA default GPU run must hit exact 1-lag fence count");
        check(got_poison.data<void>() == poisoned_out,
              "HCA 1-lag candidate output must reuse qNaN-poisoned pool buffer");
        check(memcmp_equal(got_poison, ref),
              "HCA 1-lag pipeline matches env=0 at 0 ULP after qNaN pool poisoning");

        // Peak memory hard assertion on clean pool.
        mx::synchronize();
        mx::clear_cache();
        mx::reset_peak_memory();
        Array got_peak = run_hca();
        mx::eval(got_peak);
        mx::synchronize();
        const uint64_t pipe_peak = mx::get_peak_memory();
        check(memcmp_equal(got_peak, ref), "HCA 1-lag peak run matches env=0 at 0 ULP");
        check(pipe_peak + (128ull << 20) < base_peak,
              "HCA 1-lag pipeline must reduce multi-tile peak memory by > 128 MiB");
    }

    // 3. MLA sparse splitk multi-tile (ctx=200K -> 50 pages, n_batches=4, splits=9, q_step=14, seq=560 -> 40 tiles).
    {
        Ernie55AttnConfig cfg;
        const int H = cfg.mla_num_attention_heads;
        const int r_kv = cfg.mla_kv_lora_rank;
        const int rope_dim = cfg.mla_qk_rope_head_dim;
        const int topk_w = cfg.index_topk;
        const int near_w = cfg.mla_sliding_window;
        const int m_sel = topk_w + near_w;
        const int page_rows = kDefaultMlaPageRows;
        const int ctx = 204800;
        const int seq = 560;
        const int start_pos = ctx - seq;
        const int n_pages = (ctx + page_rows - 1) / page_rows;
        const int splits_per_batch = std::max(1, (m_sel + 255) / 256);
        const int n_batches = std::max(1, (n_pages + 13) / 14);
        const int q_step = std::max(1, 512 / (n_batches * splits_per_batch));
        const uint64_t expected_fences = static_cast<uint64_t>((seq + q_step - 1) / q_step - 1);
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(cfg.mla_qk_nope_head_dim + rope_dim));

        mx::random::seed(55122);
        Array q_abs = mx::astype(mx::random::normal({seq, H, r_kv}) * 0.1f, mx::bfloat16);
        Array q_rope = mx::astype(mx::random::normal({seq, H, rope_dim}) * 0.1f, mx::bfloat16);
        Array sink_f32 = mx::zeros({H}, mx::float32);

        std::vector<int32_t> pos_v(seq);
        std::vector<int32_t> sel_v(static_cast<size_t>(seq) * static_cast<size_t>(m_sel));
        for (int i = 0; i < seq; ++i) {
            const int pos = start_pos + i;
            pos_v[static_cast<size_t>(i)] = pos;
            const int old_lim = std::max(1, pos - near_w);
            const int stride = std::max(1, old_lim / topk_w);
            for (int j = 0; j < topk_w; ++j) {
                sel_v[static_cast<size_t>(i) * static_cast<size_t>(m_sel) + static_cast<size_t>(j)] =
                    std::min(old_lim - 1, j * stride);
            }
            for (int j = 0; j < near_w; ++j) {
                sel_v[static_cast<size_t>(i) * static_cast<size_t>(m_sel) + static_cast<size_t>(topk_w + j)] =
                    pos - near_w + 1 + j;
            }
        }
        Array pos_arr(pos_v.data(), {seq}, mx::int32);
        Array sel_arr(sel_v.data(), {seq, m_sel}, mx::int32);
        Array proto = mx::astype(mx::random::normal({page_rows, r_kv + rope_dim}) * 0.1f, mx::bfloat16);
        mx::eval({q_abs, q_rope, sink_f32, pos_arr, sel_arr, proto});
        mx::synchronize();

        std::vector<std::unique_ptr<PagedBf16Page>> owned_pages;
        std::vector<const PagedBf16Page*> page_ptrs;
        owned_pages.reserve(static_cast<size_t>(n_pages));
        page_ptrs.reserve(static_cast<size_t>(n_pages));
        for (int p = 0; p < n_pages; ++p) {
            auto pg = std::make_unique<PagedBf16Page>(page_rows, r_kv + rope_dim);
            pg->rows = proto;
            page_ptrs.push_back(pg.get());
            owned_pages.push_back(std::move(pg));
        }

        auto run_mla = [&]() {
            return detail::run_mla_sparse_splitk_decode(
                q_abs, q_rope, sink_f32, sel_arr, pos_arr, page_ptrs,
                page_rows, ctx, topk_w, r_kv, rope_dim, sm_scale);
        };

        // Baseline: VESPERFORGE_ERNIE55_SPLITK_PIPE=0
        pipe_env.set("0");
        mx::synchronize();
        mx::clear_cache();
        mx::reset_peak_memory();
        const uint64_t f_base_before = detail::mla_splitk_pipe_fences;
        Array ref = run_mla();
        mx::eval(ref);
        mx::synchronize();
        const uint64_t base_peak = mx::get_peak_memory();
        check(detail::mla_splitk_pipe_fences == f_base_before,
              "MLA splitk pipe fences must stay 0 when VESPERFORGE_ERNIE55_SPLITK_PIPE=0");

        // True qNaN buffer-pool poisoning before candidate run (no clear_cache after poison).
        pipe_env.unset();
        mx::synchronize();
        mx::clear_cache();
        const void* poisoned_out = nullptr;
        const size_t out_elems = static_cast<size_t>(seq) * static_cast<size_t>(H) * static_cast<size_t>(r_kv);
        {
            Array b_out = mx::zeros({seq, H, r_kv}, mx::bfloat16);
            mx::eval(b_out);
            mx::synchronize();
            poisoned_out = static_cast<const void*>(b_out.data<uint16_t>());
        }
        {
            const std::vector<uint16_t> qnan_out(out_elems, 0x7fc1u);
            Array p_out = mx::view(Array(qnan_out.data(), {seq, H, r_kv}, mx::uint16), mx::bfloat16);
            mx::eval(p_out);
            mx::synchronize();
            check(static_cast<const void*>(p_out.data<uint16_t>()) == poisoned_out,
                  "MLA qNaN pool probe reuses poisoned output buffer address");
        }
        check(mx::get_cache_memory() >= out_elems * sizeof(uint16_t),
              "MLA qNaN buffer remains in MLX cache before candidate run");

        const uint64_t f_pipe_before = detail::mla_splitk_pipe_fences;
        Array got_poison = run_mla();
        mx::eval(got_poison);
        mx::synchronize();
        check(detail::mla_splitk_pipe_fences == f_pipe_before + expected_fences,
              "MLA default GPU run must hit exact 1-lag fence count");
        check(got_poison.data<void>() == poisoned_out,
              "MLA 1-lag candidate output must reuse qNaN-poisoned pool buffer");
        check(memcmp_equal(got_poison, ref),
              "MLA 1-lag pipeline matches env=0 at 0 ULP after qNaN pool poisoning");

        // Peak memory hard assertion on clean pool.
        mx::synchronize();
        mx::clear_cache();
        mx::reset_peak_memory();
        Array got_peak = run_mla();
        mx::eval(got_peak);
        mx::synchronize();
        const uint64_t pipe_peak = mx::get_peak_memory();
        check(memcmp_equal(got_peak, ref), "MLA 1-lag peak run matches env=0 at 0 ULP");
        check(pipe_peak + (128ull << 20) < base_peak,
              "MLA 1-lag pipeline must reduce multi-tile peak memory by > 128 MiB");
    }
}

}  // namespace

static void test_radix_capture_boundaries_0ulp() {
    struct Env {
        std::optional<std::string> old;
        Env(const char* value) {
            if (const char* p = std::getenv("VESPERFORGE_ERNIE55_RADIX_TG_CAPTURE")) old = p;
            setenv("VESPERFORGE_ERNIE55_RADIX_TG_CAPTURE", value, 1);
        }
        ~Env() {
            if (old) setenv("VESPERFORGE_ERNIE55_RADIX_TG_CAPTURE", old->c_str(), 1);
            else unsetenv("VESPERFORGE_ERNIE55_RADIX_TG_CAPTURE");
        }
    };
    constexpr int qn = 1;
    constexpr int topk = 2048;
    constexpr int near_w = 128;
    auto equal = [](const Array& a, const Array& b) {
        Array ac = mx::contiguous(a), bc = mx::contiguous(b);
        mx::eval(ac, bc);
        return ac.shape() == bc.shape() && ac.dtype() == bc.dtype() && ac.nbytes() == bc.nbytes() &&
               std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };
    auto run = [&](const std::vector<int>& lengths, int visible, bool offset, const char* label) {
        std::vector<Array> chunks;
        for (size_t i = 0; i < lengths.size(); ++i) {
            std::vector<uint32_t> data(static_cast<size_t>(qn) * (lengths[i] + (offset ? 1 : 0)),
                                       i == 1 ? 0u : 0xFFFFFFFFu);
            Array base(data.data(), {qn, lengths[i] + (offset ? 1 : 0)}, mx::uint32);
            chunks.push_back(offset ? mx::slice(base, {0, 1}, {qn, lengths[i] + 1}) : base);
        }
        int32_t old = visible, pos = visible + 3;
        Array old_a(&old, {1}, mx::int32), pos_a(&pos, {1}, mx::int32);
        mx::eval(chunks);
        mx::eval(old_a, pos_a);
        mx::synchronize();
        Array captured(0), stock(0);
        uint64_t h0;
        {
            Env env("1");
            h0 = indexer_detail::indexer_radix_chunk_loop_hit_count();
            captured = indexer_detail::radix_select_chunks(chunks, old_a, pos_a, lengths[0], topk, topk, near_w);
            mx::eval(captured);
            mx::synchronize();
        }
        const uint64_t hits = indexer_detail::indexer_radix_chunk_loop_hit_count() - h0;
        {
            Env env("0");
            stock = indexer_detail::radix_select_chunks(chunks, old_a, pos_a, lengths[0], topk, topk, near_w);
            mx::eval(stock);
            mx::synchronize();
        }
        check(equal(captured, stock), std::string(label) + " capture/fallback must match at 0-ULP");
        const bool should_capture = lengths.size() > 1 && lengths.back() >= 8;
        check((hits != 0) == should_capture, std::string(label) + " capture boundary route");
    };
    for (int visible : {2047, 2048, 2049}) {
        run({1280, 1280}, visible, false, "visible boundary");
        run({1280, 1280, 1}, visible, false, "capture_count 2561");
    }
    run({1280, 1280}, 2048, true, "+4B offset");
    run({2560}, 2048, false, "single chunk");
    run({2560, 1}, 2048, false, "small chunk fallback");
    run({320, 320, 320, 320, 320, 320, 320, 320, 320}, 2048, false, "nine chunks");
}

static void test_radix_chunk_loop_0ulp_and_guards() {
    struct ScopedEnvRadix {
        std::string key;
        std::optional<std::string> prev;
        ScopedEnvRadix(const char* k, const char* v) : key(k) {
            if (const char* p = std::getenv(k)) prev = std::string(p);
            if (v) setenv(k, v, 1);
            else unsetenv(k);
        }
        ~ScopedEnvRadix() {
            if (prev) setenv(key.c_str(), prev->c_str(), 1);
            else unsetenv(key.c_str());
        }
    };

    constexpr int qn = 4;
    constexpr int stride = 4096;
    constexpr int tail = 1777;
    constexpr int visible = stride * 2 + tail;
    constexpr int topk = 256;
    constexpr int near_w = 16;

    std::vector<Array> chunks{
        mx::random::randint(0, 0x7fffffff, {qn, stride}, mx::uint32, mx::random::key(9201)),
        mx::random::randint(0, 0x7fffffff, {qn, stride}, mx::uint32, mx::random::key(9202)),
        mx::random::randint(0, 0x7fffffff, {qn, tail}, mx::uint32, mx::random::key(9203)),
    };
    std::vector<uint32_t> tie_row(static_cast<size_t>(qn) * tail, 0x12345678u);
    for (int i = 0; i < 64; ++i) tie_row[static_cast<size_t>(tail) + i] = 0xFFFFFFFFu;
    tie_row[static_cast<size_t>(tail) + 70] = 0x00000010u;
    tie_row[static_cast<size_t>(tail) + 71] = 0x00000010u;
    Array tie_chunk(tie_row.data(), {qn, tail}, mx::uint32);
    std::vector<Array> chunks_tie{chunks[0], chunks[1], tie_chunk};

    int32_t oc_vals[qn] = {visible, visible - 33, stride + 17, 128};
    int32_t qp_vals[qn] = {visible + 10, visible - 25, stride + 20, 130};
    Array old_counts(oc_vals, {qn}, mx::int32);
    Array q_pos(qp_vals, {qn}, mx::int32);
    mx::eval(chunks);
    mx::eval(tie_chunk, old_counts, q_pos);
    mx::synchronize();

    auto bytes_eq = [](const Array& a, const Array& b) {
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval(ac, bc);
        mx::synchronize();
        return ac.shape() == bc.shape() && ac.dtype() == bc.dtype() && ac.nbytes() == bc.nbytes() &&
               std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };

    for (const auto* cs : {&chunks, &chunks_tie}) {
        Array got(0), ref(0);
        uint64_t hits = 0;
        {
            ScopedEnvRadix en("VESPERFORGE_ERNIE55_RADIX_CHUNK_LOOP", "1");
            const uint64_t h0 = indexer_detail::indexer_radix_chunk_loop_hit_count();
            got = indexer_detail::radix_select_chunks(*cs, old_counts, q_pos, stride, topk, topk, near_w);
            hits = indexer_detail::indexer_radix_chunk_loop_hit_count() - h0;
        }
        {
            ScopedEnvRadix dis("VESPERFORGE_ERNIE55_RADIX_CHUNK_LOOP", "0");
            const uint64_t h0 = indexer_detail::indexer_radix_chunk_loop_hit_count();
            ref = indexer_detail::radix_select_chunks(*cs, old_counts, q_pos, stride, topk, topk, near_w);
            check(indexer_detail::indexer_radix_chunk_loop_hit_count() == h0,
                  "radix chunk loop env=0 must record 0 hits");
        }
        check(hits == 1 && bytes_eq(got, ref),
              "radix chunk loop must match stock at 0-ULP with 1 hit");
    }

    // 8-block poison pool reuse check.
    {
        mx::synchronize();
        mx::clear_cache();
        std::vector<uintptr_t> poisoned;
        {
            std::vector<Array> blocks;
            for (int i = 0; i < 8; ++i) {
                blocks.push_back(mx::full({qn, topk + near_w}, -777777, mx::int32));
            }
            mx::eval(blocks);
            mx::synchronize();
            for (const auto& b : blocks) {
                poisoned.push_back(reinterpret_cast<uintptr_t>(b.data<void>()));
            }
        }
        mx::synchronize();
        ScopedEnvRadix en("VESPERFORGE_ERNIE55_RADIX_CHUNK_LOOP", "1");
        const uint64_t h0 = indexer_detail::indexer_radix_chunk_loop_hit_count();
        Array got = indexer_detail::radix_select_chunks(chunks, old_counts, q_pos, stride, topk, topk, near_w);
        const uint64_t hits = indexer_detail::indexer_radix_chunk_loop_hit_count() - h0;
        mx::eval(got);
        mx::synchronize();
        const uintptr_t addr = reinterpret_cast<uintptr_t>(got.data<void>());
        const bool reused = std::find(poisoned.begin(), poisoned.end(), addr) != poisoned.end();
        Array ref(0);
        {
            ScopedEnvRadix dis("VESPERFORGE_ERNIE55_RADIX_CHUNK_LOOP", "0");
            ref = indexer_detail::radix_select_chunks(chunks, old_counts, q_pos, stride, topk, topk, near_w);
        }
        check(hits == 1 && reused && bytes_eq(got, ref),
              "radix chunk loop must reuse poisoned pool address at 0-ULP");
    }

    // Fresh lazy strided slice must fall back with 0 hits and 0-ULP parity.
    {
        auto make_lazy = [&]() -> std::vector<Array> {
            return {
                mx::slice(chunks[0], {0, 0}, {qn, 2048}, {1, 2}),
                mx::slice(chunks[1], {0, 0}, {qn, 2048}, {1, 2}),
            };
        };
        int32_t oc2[qn] = {2000, 1500, 1000, 500};
        int32_t qp2[qn] = {2010, 1510, 1010, 510};
        Array oc_a(oc2, {qn}, mx::int32);
        Array qp_a(qp2, {qn}, mx::int32);
        mx::eval(oc_a, qp_a);
        mx::synchronize();
        ScopedEnvRadix en("VESPERFORGE_ERNIE55_RADIX_CHUNK_LOOP", "1");
        auto lazy_cs = make_lazy();
        check(!lazy_cs[0].is_available() && lazy_cs[0].status() == Array::Status::unscheduled,
              "radix lazy strided chunk must be unscheduled");
        const uint64_t h0 = indexer_detail::indexer_radix_chunk_loop_hit_count();
        Array got = indexer_detail::radix_select_chunks(lazy_cs, oc_a, qp_a, 1024, topk, topk, near_w);
        const uint64_t hits = indexer_detail::indexer_radix_chunk_loop_hit_count() - h0;
        Array ref(0);
        {
            ScopedEnvRadix dis("VESPERFORGE_ERNIE55_RADIX_CHUNK_LOOP", "0");
            ref = indexer_detail::radix_select_chunks(make_lazy(), oc_a, qp_a, 1024, topk, topk, near_w);
        }
        check(hits == 0 && bytes_eq(got, ref),
              "radix lazy strided chunk must fall back with 0 hits and 0-ULP");
    }

    // Single-chunk negative guard must record 0 chunk-loop hits.
    {
        ScopedEnvRadix en("VESPERFORGE_ERNIE55_RADIX_CHUNK_LOOP", "1");
        int32_t oc1[qn] = {stride, stride - 10, 512, 64};
        int32_t qp1[qn] = {stride + 4, stride, 520, 70};
        Array oc_a(oc1, {qn}, mx::int32);
        Array qp_a(qp1, {qn}, mx::int32);
        const uint64_t h0 = indexer_detail::indexer_radix_chunk_loop_hit_count();
        Array g1 = indexer_detail::radix_select_chunks({chunks[0]}, oc_a, qp_a, stride, topk, topk, near_w);
        mx::eval(g1);
        check(indexer_detail::indexer_radix_chunk_loop_hit_count() == h0,
              "single chunk must not increment chunk-loop hit counter");
    }

    // qn >= 8 (device-pointer pipeline), 4B offset slice, top == 0, CPU, {1,1} tail, malformed width, lazy pos/neg.
    {
        constexpr int qn_lg = 10;
        std::vector<Array> lg_chunks{
            mx::random::randint(0, 0x7fffffff, {qn_lg, 2048}, mx::uint32, mx::random::key(9210)),
            mx::random::randint(0, 0x7fffffff, {qn_lg, 1111}, mx::uint32, mx::random::key(9211)),
        };
        std::vector<int32_t> oc_lg(qn_lg, 3000), qp_lg(qn_lg, 3010);
        oc_lg[0] = 0; // top == 0 row
        Array oc_a(oc_lg.data(), {qn_lg}, mx::int32);
        Array qp_a(qp_lg.data(), {qn_lg}, mx::int32);
        mx::eval(lg_chunks);
        mx::eval(oc_a, qp_a);
        mx::synchronize();
        {
            ScopedEnvRadix en("VESPERFORGE_ERNIE55_RADIX_CHUNK_LOOP", "1");
            const uint64_t h0 = indexer_detail::indexer_radix_chunk_loop_hit_count();
            Array got = indexer_detail::radix_select_chunks(lg_chunks, oc_a, qp_a, 2048, 128, 128, 16);
            const uint64_t hits = indexer_detail::indexer_radix_chunk_loop_hit_count() - h0;
            Array ref(0);
            {
                ScopedEnvRadix dis("VESPERFORGE_ERNIE55_RADIX_CHUNK_LOOP", "0");
                ref = indexer_detail::radix_select_chunks(lg_chunks, oc_a, qp_a, 2048, 128, 128, 16);
            }
            check(hits == 1 && bytes_eq(got, ref),
                  "radix chunk loop qn>=8 with top==0 row must hit and match at 0-ULP");
        }

        // 4B offset slice (ptr % 8 == 4).
        {
            Array base = mx::random::randint(0, 0x7fffffff, {1 + 2 * 1024}, mx::uint32, mx::random::key(9212));
            mx::eval(base);
            mx::synchronize();
            Array off_c = mx::reshape(mx::slice(base, {1}, {1 + 2 * 1024}), {2, 1024});
            mx::eval(off_c);
            mx::synchronize();
            const uintptr_t p = reinterpret_cast<uintptr_t>(off_c.data<void>());
            check(off_c.flags().row_contiguous && (p % 8u) == 4u,
                  "radix 4B offset slice must have ptr%8==4");
            int32_t oc2[2] = {1800, 1200};
            int32_t qp2[2] = {1808, 1208};
            Array oc2_a(oc2, {2}, mx::int32), qp2_a(qp2, {2}, mx::int32);
            ScopedEnvRadix en("VESPERFORGE_ERNIE55_RADIX_CHUNK_LOOP", "1");
            const uint64_t h0 = indexer_detail::indexer_radix_chunk_loop_hit_count();
            Array got = indexer_detail::radix_select_chunks({off_c, off_c}, oc2_a, qp2_a, 1024, 64, 64, 8);
            const uint64_t hits = indexer_detail::indexer_radix_chunk_loop_hit_count() - h0;
            Array ref(0);
            {
                ScopedEnvRadix dis("VESPERFORGE_ERNIE55_RADIX_CHUNK_LOOP", "0");
                ref = indexer_detail::radix_select_chunks({off_c, off_c}, oc2_a, qp2_a, 1024, 64, 64, 8);
            }
            check(hits == 1 && bytes_eq(got, ref),
                  "radix 4B offset slice must hit and match at 0-ULP");
        }

        // {1, 1} tail chunk (<8 elements), malformed non-last chunk width, and CPU negative guards.
        {
            int32_t oc1[1] = {10};
            int32_t qp1[1] = {12};
            Array oc1_a(oc1, {1}, mx::int32), qp1_a(qp1, {1}, mx::int32);
            Array c_full = mx::random::randint(0, 0x7fffffff, {1, 16}, mx::uint32, mx::random::key(9213));
            Array c_tiny = mx::random::randint(0, 0x7fffffff, {1, 1}, mx::uint32, mx::random::key(9214));
            Array c_bad = mx::random::randint(0, 0x7fffffff, {1, 12}, mx::uint32, mx::random::key(9215));
            mx::eval(oc1_a, qp1_a, c_full, c_tiny, c_bad);
            mx::synchronize();
            {
                ScopedEnvRadix en("VESPERFORGE_ERNIE55_RADIX_CHUNK_LOOP", "1");
                const uint64_t h0 = indexer_detail::indexer_radix_chunk_loop_hit_count();
                Array g_tiny = indexer_detail::radix_select_chunks({c_full, c_tiny}, oc1_a, qp1_a, 16, 4, 4, 2);
                mx::eval(g_tiny);
                bool bad_threw = false;
                try {
                    (void)indexer_detail::radix_select_chunks({c_bad, c_full}, oc1_a, qp1_a, 16, 4, 4, 2);
                } catch (const std::invalid_argument&) {
                    bad_threw = true;
                }
                check(bad_threw && indexer_detail::indexer_radix_chunk_loop_hit_count() == h0,
                      "radix {1,1} tail falls back with 0 hits and malformed chunk width throws invalid_argument");
            }
            {
                struct ScopedDevRadix {
                    mx::Device prev;
                    explicit ScopedDevRadix(mx::Device next) : prev(mx::default_device()) {
                        mx::set_default_device(next);
                    }
                    ~ScopedDevRadix() { mx::set_default_device(prev); }
                };
                ScopedEnvRadix en("VESPERFORGE_ERNIE55_RADIX_CHUNK_LOOP", "1");
                ScopedDevRadix cpu_dev(mx::Device::cpu);
                const uint64_t h0 = indexer_detail::indexer_radix_chunk_loop_hit_count();
                try {
                    (void)indexer_detail::radix_select_chunks({c_full, c_full}, oc1_a, qp1_a, 16, 4, 4, 2);
                } catch (const std::exception&) {
                }
                check(indexer_detail::indexer_radix_chunk_loop_hit_count() == h0,
                      "radix CPU guard must prevent chunk-loop dispatch");
            }
        }

        // Unevaluated lazy positive Slice (hits==1) and non-Slice lazy negative views (0 hits).
        {
            auto make_pos = [&]() -> std::vector<Array> {
                return {mx::slice(lg_chunks[0], {0, 0}, {4, 2048}),
                        mx::slice(lg_chunks[1], {0, 0}, {4, 1111})};
            };
            int32_t oc4[4] = {3000, 2500, 2000, 1000};
            int32_t qp4[4] = {3008, 2508, 2008, 1008};
            Array oc4_a(oc4, {4}, mx::int32), qp4_a(qp4, {4}, mx::int32);
            int32_t oc4_neg[4] = {1800, 1500, 1200, 900};
            int32_t qp4_neg[4] = {1808, 1508, 1208, 908};
            Array oc4_neg_a(oc4_neg, {4}, mx::int32), qp4_neg_a(qp4_neg, {4}, mx::int32);
            mx::eval(oc4_a, qp4_a, oc4_neg_a, qp4_neg_a);
            mx::synchronize();
            {
                ScopedEnvRadix en("VESPERFORGE_ERNIE55_RADIX_CHUNK_LOOP", "1");
                auto lp = make_pos();
                check(!lp[0].is_available() && lp[0].status() == Array::Status::unscheduled,
                      "radix lazy positive slice must be unscheduled");
                const uint64_t h0 = indexer_detail::indexer_radix_chunk_loop_hit_count();
                Array gp = indexer_detail::radix_select_chunks(lp, oc4_a, qp4_a, 2048, 64, 64, 8);
                const uint64_t hits = indexer_detail::indexer_radix_chunk_loop_hit_count() - h0;
                Array rp(0);
                {
                    ScopedEnvRadix dis("VESPERFORGE_ERNIE55_RADIX_CHUNK_LOOP", "0");
                    rp = indexer_detail::radix_select_chunks(make_pos(), oc4_a, qp4_a, 2048, 64, 64, 8);
                }
                check(hits == 1 && bytes_eq(gp, rp),
                      "radix lazy positive slice must hit at 0-ULP");
            }
            auto check_neg = [&](auto factory, int c_s, const char* msg) {
                ScopedEnvRadix en("VESPERFORGE_ERNIE55_RADIX_CHUNK_LOOP", "1");
                auto ln = factory();
                check(!ln[0].is_available() && ln[0].status() == Array::Status::unscheduled,
                      "radix lazy negative view must be unscheduled");
                const uint64_t h0 = indexer_detail::indexer_radix_chunk_loop_hit_count();
                Array gn = indexer_detail::radix_select_chunks(ln, oc4_neg_a, qp4_neg_a, c_s, 64, 64, 8);
                const uint64_t hits = indexer_detail::indexer_radix_chunk_loop_hit_count() - h0;
                Array rn(0);
                {
                    ScopedEnvRadix dis("VESPERFORGE_ERNIE55_RADIX_CHUNK_LOOP", "0");
                    rn = indexer_detail::radix_select_chunks(factory(), oc4_neg_a, qp4_neg_a, c_s, 64, 64, 8);
                }
                check(hits == 0 && bytes_eq(gn, rn), msg);
            };
            check_neg([&]() -> std::vector<Array> {
                return {mx::copy(mx::slice(chunks[0], {0, 0}, {4, 2048}, {1, 2})),
                        mx::copy(mx::slice(chunks[1], {0, 0}, {4, 2048}, {1, 2}))};
            }, 1024, "radix lazy copy(strided) must fall back with 0 hits");
            check_neg([&]() -> std::vector<Array> {
                return {mx::full({4, 1024}, mx::slice(chunks[0], {0, 0}, {1, 1024}), mx::uint32),
                        mx::full({4, 1024}, mx::slice(chunks[1], {0, 0}, {1, 1024}), mx::uint32)};
            }, 1024, "radix lazy full of one row must fall back with 0 hits");
            check_neg([&]() -> std::vector<Array> {
                auto sp = mx::split(chunks[0], 2, 1);
                return {sp[0], sp[1]};
            }, 2048, "radix lazy split must fall back with 0 hits");
            check_neg([&]() -> std::vector<Array> {
                Array t0 = mx::astype(mx::transpose(mx::random::randint(0, 1000, {1024, 4}, mx::int32, mx::random::key(9216)), {1, 0}), mx::uint32);
                Array t1 = mx::astype(mx::transpose(mx::random::randint(0, 1000, {1024, 4}, mx::int32, mx::random::key(9217)), {1, 0}), mx::uint32);
                return {t0, t1};
            }, 1024, "radix lazy astype(transpose) must fall back with 0 hits");
        }
    }
    std::cout << "[PASS] test_radix_chunk_loop_0ulp_and_guards\n";
}

void test_fused_kv_latent_hca_and_indexer_k_prep() {
    struct ScopedEnv {
        std::string name;
        std::optional<std::string> prev;
        ScopedEnv(std::string n, const char* val) : name(std::move(n)) {
            if (const char* old = std::getenv(name.c_str())) {
                prev = std::string(old);
            }
            ::setenv(name.c_str(), val, 1);
        }
        ~ScopedEnv() {
            if (prev) {
                ::setenv(name.c_str(), prev->c_str(), 1);
            } else {
                ::unsetenv(name.c_str());
            }
        }
    };
    struct ScopedDev {
        mx::Device prev;
        explicit ScopedDev(mx::Device next) : prev(mx::default_device()) {
            mx::set_default_device(next);
        }
        ~ScopedDev() { mx::set_default_device(prev); }
    };
    auto make_neg_zero = [](const mx::Shape& shape) {
        size_t n = 1;
        for (int d : shape) n *= static_cast<size_t>(d);
        std::vector<uint16_t> bits(n, 0x8000u);
        Array out = mx::view(Array(bits.data(), shape, mx::uint16), mx::bfloat16);
        mx::eval(out);
        return out;
    };

    std::mt19937 rng(9301);
    const Array plain_freqs = detail::plain_inv_freqs_gpu(64, 10000.0f);
    const Array yarn_freqs = detail::yarn_inv_freqs_gpu(64, 10000.0f, 32768, 16.0f, 32, 1);
    constexpr float eps = 1e-6f;

    // 1. MLA-DSA KV latent prep (rms_norm + partial interleaved RoPE + concat).
    {
        Array kw = rand_bf16({512}, rng, 0.5f) + Array(1.0f, mx::bfloat16);
        mx::eval(kw);
        for (int seq : {1, 7, 64}) {
            Array kv_a = rand_bf16({seq, 576}, rng, 1.5f);
            mx::eval(kv_a);
            std::vector<int> pos(static_cast<size_t>(seq));
            for (int i = 0; i < seq; ++i) pos[static_cast<size_t>(i)] = 400 + i;

            Array got(0.0f);
            {
                ScopedEnv en("VESPERFORGE_ERNIE55_FUSED_MLA_KV_PREP", "1");
                const uint64_t c0 = mla_kv_latent_prep_dispatch_count();
                got = mla_kv_latent_prep(kv_a, kw, plain_freqs, pos, 512, 64, eps);
                mx::eval(got);
                check(mla_kv_latent_prep_dispatch_count() == c0 + 1,
                      "mla_kv_latent_prep must dispatch fused kernel");
            }
            Array ref(0.0f);
            {
                ScopedEnv dis("VESPERFORGE_ERNIE55_FUSED_MLA_KV_PREP", "0");
                const uint64_t c0 = mla_kv_latent_prep_dispatch_count();
                ref = mla_kv_latent_prep(kv_a, kw, plain_freqs, pos, 512, 64, eps);
                mx::eval(ref);
                check(mla_kv_latent_prep_dispatch_count() == c0,
                      "mla_kv_latent_prep disabled must record zero dispatches");
            }
            check(bits_equal(got, ref), "mla_kv_latent_prep 0-ULP mismatch");
        }
        // Negative zero input with positive weights, lazy non-contiguous view, and negative guards.
        {
            constexpr int seq = 8;
            std::vector<int> pos(seq, 11);
            Array kv_nz = make_neg_zero({seq, 576});
            Array pw = mx::abs(rand_bf16({512}, rng, 0.5f)) + Array(0.5f, mx::bfloat16);
            Array base = rand_bf16({576, seq}, rng, 1.0f);
            mx::eval({pw, base});
            ScopedEnv en("VESPERFORGE_ERNIE55_FUSED_MLA_KV_PREP", "1");
            const uint64_t c0 = mla_kv_latent_prep_dispatch_count();
            Array got_nz = mla_kv_latent_prep(kv_nz, pw, plain_freqs, pos, 512, 64, eps);
            Array ref_nz = mla_kv_latent_prep_stock(kv_nz, pw, plain_freqs, pos, 512, 64, eps);
            check(mla_kv_latent_prep_dispatch_count() == c0 + 1 && bits_equal(got_nz, ref_nz),
                  "mla_kv_latent_prep negative zero must dispatch and match at 0-ULP");

            Array lazy_t = mx::transpose(base, {1, 0});
            const uint64_t c1 = mla_kv_latent_prep_dispatch_count();
            Array got_lt = mla_kv_latent_prep(lazy_t, kw, plain_freqs, pos, 512, 64, eps);
            Array ref_lt = mla_kv_latent_prep_stock(lazy_t, kw, plain_freqs, pos, 512, 64, eps);
            check(mla_kv_latent_prep_dispatch_count() == c1 + 1 && bits_equal(got_lt, ref_lt),
                  "mla_kv_latent_prep lazy transpose must hit and match at 0-ULP");

            const uint64_t c2 = mla_kv_latent_prep_dispatch_count();
            Array fb_f32 = mla_kv_latent_prep(mx::astype(kv_nz, mx::float32), kw, plain_freqs, pos, 512, 64, eps);
            mx::eval(fb_f32);
            check(mla_kv_latent_prep_dispatch_count() == c2,
                  "mla_kv_latent_prep float32 input must fall back with 0 hits");
            {
                ScopedDev cpu_dev(mx::Device::cpu);
                Array fb_cpu = mla_kv_latent_prep(kv_nz, kw, plain_freqs, pos, 512, 64, eps);
                check(fb_cpu.shape() == mx::Shape({seq, 576}) && fb_cpu.dtype() == mx::bfloat16,
                      "mla_kv_latent_prep CPU fallback must preserve shape and BF16 dtype");
                check(mla_kv_latent_prep_dispatch_count() == c2,
                      "mla_kv_latent_prep CPU device must fall back with 0 hits");
            }
        }
    }

    // 2. HCA KV RMSNorm + partial interleaved RoPE (offset 448, dim 64).
    {
        Array kw = rand_bf16({512}, rng, 0.5f) + Array(1.0f, mx::bfloat16);
        mx::eval(kw);
        for (int seq : {1, 7, 64}) {
            Array kv = rand_bf16({seq, 512}, rng, 1.5f);
            mx::eval(kv);
            std::vector<int> pos(static_cast<size_t>(seq));
            for (int i = 0; i < seq; ++i) pos[static_cast<size_t>(i)] = 500 + i;

            Array got(0.0f);
            {
                ScopedEnv en("VESPERFORGE_ERNIE55_FUSED_HCA_KV_ROPE", "1");
                const uint64_t c0 = hca_kv_rms_norm_rope_dispatch_count();
                got = hca_kv_rms_norm_rope(kv, kw, yarn_freqs, pos, 448, 64, true, eps);
                mx::eval(got);
                check(hca_kv_rms_norm_rope_dispatch_count() == c0 + 1,
                      "hca_kv_rms_norm_rope must dispatch fused kernel");
            }
            Array ref(0.0f);
            {
                ScopedEnv dis("VESPERFORGE_ERNIE55_FUSED_HCA_KV_ROPE", "0");
                const uint64_t c0 = hca_kv_rms_norm_rope_dispatch_count();
                ref = hca_kv_rms_norm_rope(kv, kw, yarn_freqs, pos, 448, 64, true, eps);
                mx::eval(ref);
                check(hca_kv_rms_norm_rope_dispatch_count() == c0,
                      "hca_kv_rms_norm_rope disabled must record zero dispatches");
            }
            check(bits_equal(got, ref), "hca_kv_rms_norm_rope 0-ULP mismatch");
        }
        {
            constexpr int seq = 8;
            std::vector<int> pos(seq, 13);
            Array kv_nz = make_neg_zero({seq, 512});
            Array pw = mx::abs(rand_bf16({512}, rng, 0.5f)) + Array(0.5f, mx::bfloat16);
            Array base = rand_bf16({512, seq}, rng, 1.0f);
            mx::eval({pw, base});
            ScopedEnv en("VESPERFORGE_ERNIE55_FUSED_HCA_KV_ROPE", "1");
            const uint64_t c0 = hca_kv_rms_norm_rope_dispatch_count();
            Array got_nz = hca_kv_rms_norm_rope(kv_nz, pw, yarn_freqs, pos, 448, 64, true, eps);
            Array ref_nz = hca_kv_rms_norm_rope_stock(kv_nz, pw, yarn_freqs, pos, 448, 64, true, eps);
            check(hca_kv_rms_norm_rope_dispatch_count() == c0 + 1 && bits_equal(got_nz, ref_nz),
                  "hca_kv_rms_norm_rope negative zero must dispatch and match at 0-ULP");

            Array lazy_t = mx::transpose(base, {1, 0});
            const uint64_t c1 = hca_kv_rms_norm_rope_dispatch_count();
            Array got_lt = hca_kv_rms_norm_rope(lazy_t, kw, yarn_freqs, pos, 448, 64, true, eps);
            Array ref_lt = hca_kv_rms_norm_rope_stock(lazy_t, kw, yarn_freqs, pos, 448, 64, true, eps);
            check(hca_kv_rms_norm_rope_dispatch_count() == c1 + 1 && bits_equal(got_lt, ref_lt),
                  "hca_kv_rms_norm_rope lazy transpose must hit and match at 0-ULP");

            const uint64_t c2 = hca_kv_rms_norm_rope_dispatch_count();
            Array fb_neox = hca_kv_rms_norm_rope(kv_nz, kw, yarn_freqs, pos, 448, 64, false, eps);
            mx::eval(fb_neox);
            check(hca_kv_rms_norm_rope_dispatch_count() == c2,
                  "hca_kv_rms_norm_rope non-interleaved must fall back with 0 hits");
            {
                ScopedDev cpu_dev(mx::Device::cpu);
                Array fb_cpu = hca_kv_rms_norm_rope(kv_nz, kw, yarn_freqs, pos, 448, 64, true, eps);
                check(fb_cpu.shape() == mx::Shape({seq, 512}) && fb_cpu.dtype() == mx::bfloat16,
                      "hca_kv_rms_norm_rope CPU fallback must preserve shape and BF16 dtype");
                check(hca_kv_rms_norm_rope_dispatch_count() == c2,
                      "hca_kv_rms_norm_rope CPU device must fall back with 0 hits");
            }
        }
    }

    // 3. Indexer K LayerNorm + NeoX partial RoPE + FWHT-128.
    {
        Array ln_w = rand_bf16({128}, rng, 0.5f) + Array(1.0f, mx::bfloat16);
        Array ln_b = rand_bf16({128}, rng, 0.2f);
        mx::eval({ln_w, ln_b});
        for (int seq : {1, 7, 64}) {
            Array ik = rand_bf16({seq, 128}, rng, 1.5f);
            mx::eval(ik);
            std::vector<int> pos(static_cast<size_t>(seq));
            for (int i = 0; i < seq; ++i) pos[static_cast<size_t>(i)] = 600 + i;

            Array got(0.0f);
            {
                ScopedEnv en("VESPERFORGE_ERNIE55_FUSED_IK_PREP", "1");
                const uint64_t c0 = indexer_k_ln_rope_hadamard_dispatch_count();
                got = indexer_k_ln_rope_hadamard(ik, ln_w, ln_b, plain_freqs, pos, 64, eps);
                mx::eval(got);
                check(indexer_k_ln_rope_hadamard_dispatch_count() == c0 + 1,
                      "indexer_k_ln_rope_hadamard must dispatch fused kernel");
            }
            Array ref(0.0f);
            {
                ScopedEnv dis("VESPERFORGE_ERNIE55_FUSED_IK_PREP", "0");
                const uint64_t c0 = indexer_k_ln_rope_hadamard_dispatch_count();
                ref = indexer_k_ln_rope_hadamard(ik, ln_w, ln_b, plain_freqs, pos, 64, eps);
                mx::eval(ref);
                check(indexer_k_ln_rope_hadamard_dispatch_count() == c0,
                      "indexer_k_ln_rope_hadamard disabled must record zero dispatches");
            }
            check(bits_equal(got, ref), "indexer_k_ln_rope_hadamard 0-ULP mismatch");
        }
        {
            constexpr int seq = 8;
            std::vector<int> pos(seq, 17);
            Array ik_nz = make_neg_zero({seq, 128});
            Array pw = mx::abs(rand_bf16({128}, rng, 0.5f)) + Array(0.5f, mx::bfloat16);
            Array zb = mx::zeros({128}, mx::bfloat16);
            Array base = rand_bf16({128, seq}, rng, 1.0f);
            mx::eval({pw, zb, base});
            ScopedEnv en("VESPERFORGE_ERNIE55_FUSED_IK_PREP", "1");
            const uint64_t c0 = indexer_k_ln_rope_hadamard_dispatch_count();
            Array got_nz = indexer_k_ln_rope_hadamard(ik_nz, pw, zb, plain_freqs, pos, 64, eps);
            Array ref_nz = indexer_k_ln_rope_hadamard_stock(ik_nz, pw, zb, plain_freqs, pos, 64, eps);
            check(indexer_k_ln_rope_hadamard_dispatch_count() == c0 + 1 && bits_equal(got_nz, ref_nz),
                  "indexer_k_ln_rope_hadamard negative zero must dispatch and match at 0-ULP");

            Array lazy_t = mx::transpose(base, {1, 0});
            const uint64_t c1 = indexer_k_ln_rope_hadamard_dispatch_count();
            Array got_lt = indexer_k_ln_rope_hadamard(lazy_t, ln_w, ln_b, plain_freqs, pos, 64, eps);
            Array ref_lt = indexer_k_ln_rope_hadamard_stock(lazy_t, ln_w, ln_b, plain_freqs, pos, 64, eps);
            check(indexer_k_ln_rope_hadamard_dispatch_count() == c1 + 1 && bits_equal(got_lt, ref_lt),
                  "indexer_k_ln_rope_hadamard lazy transpose must hit and match at 0-ULP");

            const uint64_t c2 = indexer_k_ln_rope_hadamard_dispatch_count();
            Array fb_f32 = indexer_k_ln_rope_hadamard(
                mx::astype(ik_nz, mx::float32), ln_w, ln_b, plain_freqs, pos, 64, eps);
            mx::eval(fb_f32);
            check(indexer_k_ln_rope_hadamard_dispatch_count() == c2,
                  "indexer_k_ln_rope_hadamard float32 input must fall back with 0 hits");
            {
                ScopedDev cpu_dev(mx::Device::cpu);
                Array fb_cpu = indexer_k_ln_rope_hadamard(ik_nz, ln_w, ln_b, plain_freqs, pos, 64, eps);
                check(fb_cpu.shape() == mx::Shape({seq, 128}) && fb_cpu.dtype() == mx::bfloat16,
                      "indexer_k_ln_rope_hadamard CPU fallback must preserve shape and BF16 dtype");
                check(indexer_k_ln_rope_hadamard_dispatch_count() == c2,
                      "indexer_k_ln_rope_hadamard CPU device must fall back with 0 hits");
            }
        }
    }
    std::cout << "[PASS] test_fused_kv_latent_hca_and_indexer_k_prep\n";
}

void test_fused_indexer_q_and_strided_rope_0ulp() {
    std::mt19937 rng(701u);
    const Array plain_freqs = detail::plain_inv_freqs_gpu(64, 10000.0f);
    mx::eval(plain_freqs);

    auto make_neg_zero = [](const mx::Shape& shape) {
        size_t n = 1;
        for (int d : shape) n *= static_cast<size_t>(d);
        std::vector<uint16_t> raw(n, 0x8000u);
        return mx::view(Array(raw.data(), shape, mx::uint16), mx::bfloat16);
    };
    auto make_finite_special_bf16 = [](const mx::Shape& shape) {
        size_t n = 1;
        for (int d : shape) n *= static_cast<size_t>(d);
        std::vector<uint16_t> raw(n);
        const uint16_t patterns[8] = {
            0x0000u,  // +0.0
            0x8000u,  // -0.0
            0x0001u,  // smallest positive subnormal
            0x8001u,  // smallest negative subnormal
            0x3f80u,  // 1.0
            0xbf80u,  // -1.0
            0x447au,  // 1000.0
            0xc47au,  // -1000.0
        };
        for (size_t i = 0; i < n; ++i) {
            raw[i] = patterns[i & 7u];
        }
        return mx::view(Array(raw.data(), shape, mx::uint16), mx::bfloat16);
    };
    auto make_nan_isolated_bf16 = [&](const mx::Shape& shape) {
        // Place quiet NaN only in row 0 so finite rows remain uncontaminated.
        size_t n = 1;
        for (int d : shape) n *= static_cast<size_t>(d);
        const size_t row_elems = n / static_cast<size_t>(shape[0]);
        std::vector<uint16_t> raw(n);
        const uint16_t patterns[4] = {0x0000u, 0x8000u, 0x3f80u, 0xbf80u};
        for (size_t i = 0; i < n; ++i) {
            raw[i] = (i < row_elems && (i % 17u == 0u)) ? 0x7fc0u : patterns[i & 3u];
        }
        return mx::view(Array(raw.data(), shape, mx::uint16), mx::bfloat16);
    };

    // 1. 64-head Indexer Q NeoX partial RoPE + FWHT-128 fused kernel.
    for (int seq : {1, 7, 64, 1024}) {
        const int heads = (seq == 1024) ? 64 : 16;
        Array iq = rand_bf16({seq, heads, 128}, rng, 1.5f);
        mx::eval(iq);
        std::vector<int> pos(static_cast<size_t>(seq));
        for (int i = 0; i < seq; ++i) pos[static_cast<size_t>(i)] = 204000 + i;

        Array got(0.0f);
        {
            ScopedEnv en("VESPERFORGE_ERNIE55_FUSED_IQ_ROPE_HAD", "1");
            const uint64_t c0 = indexer_q_rope_hadamard_dispatch_count();
            got = indexer_q_rope_hadamard(iq, plain_freqs, pos, 64);
            mx::eval(got);
            check(indexer_q_rope_hadamard_dispatch_count() == c0 + 1,
                  "indexer_q_rope_hadamard must dispatch fused kernel");
        }
        Array ref(0.0f);
        {
            ScopedEnv dis("VESPERFORGE_ERNIE55_FUSED_IQ_ROPE_HAD", "0");
            const uint64_t c0 = indexer_q_rope_hadamard_dispatch_count();
            ref = indexer_q_rope_hadamard(iq, plain_freqs, pos, 64);
            mx::eval(ref);
            check(indexer_q_rope_hadamard_dispatch_count() == c0,
                  "indexer_q_rope_hadamard disabled must record zero dispatches");
        }
        check(bits_equal(got, ref), "indexer_q_rope_hadamard 0-ULP mismatch");
    }
    {
        constexpr int seq = 8;
        constexpr int heads = 8;
        std::vector<int> pos(seq);
        for (int i = 0; i < seq; ++i) pos[static_cast<size_t>(i)] = 204800 + i * 17;
        Array iq_nz = make_neg_zero({seq, heads, 128});
        Array iq_fin = make_finite_special_bf16({seq, heads, 128});
        Array iq_nan = make_nan_isolated_bf16({seq, heads, 128});
        Array base = rand_bf16({heads, seq, 128}, rng, 1.0f);
        mx::eval({iq_nz, iq_fin, iq_nan, base});

        ScopedEnv en("VESPERFORGE_ERNIE55_FUSED_IQ_ROPE_HAD", "1");
        const uint64_t c0 = indexer_q_rope_hadamard_dispatch_count();
        Array got_nz = indexer_q_rope_hadamard(iq_nz, plain_freqs, pos, 64);
        Array ref_nz = indexer_q_rope_hadamard_stock(iq_nz, plain_freqs, pos, 64);
        check(indexer_q_rope_hadamard_dispatch_count() == c0 + 1 && bits_equal(got_nz, ref_nz),
              "indexer_q_rope_hadamard negative zero must dispatch and match at 0-ULP");

        const uint64_t c1 = indexer_q_rope_hadamard_dispatch_count();
        Array got_fin = indexer_q_rope_hadamard(iq_fin, plain_freqs, pos, 64);
        Array ref_fin = indexer_q_rope_hadamard_stock(iq_fin, plain_freqs, pos, 64);
        check(indexer_q_rope_hadamard_dispatch_count() == c1 + 1 && bits_equal(got_fin, ref_fin),
              "indexer_q_rope_hadamard finite special values must dispatch and match at 0-ULP");

        const uint64_t c1b = indexer_q_rope_hadamard_dispatch_count();
        Array got_nan = indexer_q_rope_hadamard(iq_nan, plain_freqs, pos, 64);
        Array ref_nan = indexer_q_rope_hadamard_stock(iq_nan, plain_freqs, pos, 64);
        check(indexer_q_rope_hadamard_dispatch_count() == c1b + 1 && bits_equal(got_nan, ref_nan),
              "indexer_q_rope_hadamard isolated NaN row must dispatch and match at 0-ULP");

        Array lazy_t = mx::transpose(base, {1, 0, 2});
        const uint64_t c2 = indexer_q_rope_hadamard_dispatch_count();
        Array got_lt = indexer_q_rope_hadamard(lazy_t, plain_freqs, pos, 64);
        Array ref_lt = indexer_q_rope_hadamard_stock(lazy_t, plain_freqs, pos, 64);
        check(indexer_q_rope_hadamard_dispatch_count() == c2 + 1 && bits_equal(got_lt, ref_lt),
              "indexer_q_rope_hadamard lazy transpose must dispatch and match at 0-ULP");

        const uint64_t c3 = indexer_q_rope_hadamard_dispatch_count();
        Array fb_f32 = indexer_q_rope_hadamard(
            mx::astype(iq_nz, mx::float32), plain_freqs, pos, 64);
        mx::eval(fb_f32);
        check(indexer_q_rope_hadamard_dispatch_count() == c3,
              "indexer_q_rope_hadamard float32 input must fall back with 0 hits");
        {
            struct ScopedDev {
                mx::Device prev{mx::default_device()};
                explicit ScopedDev(mx::Device d) { mx::set_default_device(d); }
                ~ScopedDev() { mx::set_default_device(prev); }
            };
            Array fb_cpu(0.0f);
            {
                ScopedDev cpu_dev(mx::Device::cpu);
                fb_cpu = indexer_q_rope_hadamard(iq_nz, plain_freqs, pos, 64);
                check(fb_cpu.shape() == mx::Shape({seq, heads, 128}) && fb_cpu.dtype() == mx::bfloat16,
                      "indexer_q_rope_hadamard CPU fallback must preserve shape and BF16 dtype");
                check(indexer_q_rope_hadamard_dispatch_count() == c3,
                      "indexer_q_rope_hadamard CPU device must fall back with 0 hits");
            }
            mx::eval(fb_cpu);
            check(bits_equal(fb_cpu, ref_nz),
                  "indexer_q_rope_hadamard CPU fallback must match stock at 0-ULP");
        }
    }

    // 2. Strided partial RoPE direct read (q_rope slice from [rows, 64, 256] without contiguous copy).
    for (int seq : {1, 7, 64, 1024}) {
        const int heads = (seq == 1024) ? 64 : 16;
        Array q_all = rand_bf16({seq, heads, 256}, rng, 1.5f);
        mx::eval(q_all);
        Array q_rope_slice = mx::slice(q_all, {0, 0, 192}, {seq, heads, 256});
        std::vector<int> pos(static_cast<size_t>(seq));
        for (int i = 0; i < seq; ++i) pos[static_cast<size_t>(i)] = 204000 + i;

        for (bool interleaved : {true, false}) {
            for (bool inverse : {false, true}) {
                Array got(0.0f);
                {
                    ScopedEnv en("VESPERFORGE_ERNIE55_STRIDED_ROPE", "1");
                    const uint64_t c0 = partial_rope_strided_dispatch_count();
                    got = apply_partial_rope_positions(
                        q_rope_slice, plain_freqs, pos, 0, 64, interleaved, inverse);
                    mx::eval(got);
                    check(partial_rope_strided_dispatch_count() == c0 + 1,
                          "apply_partial_rope_positions must dispatch strided kernel");
                }
                Array ref(0.0f);
                {
                    ScopedEnv dis("VESPERFORGE_ERNIE55_STRIDED_ROPE", "0");
                    const uint64_t c0 = partial_rope_strided_dispatch_count();
                    ref = apply_partial_rope_positions(
                        q_rope_slice, plain_freqs, pos, 0, 64, interleaved, inverse);
                    mx::eval(ref);
                    check(partial_rope_strided_dispatch_count() == c0,
                          "apply_partial_rope_positions disabled must record zero strided dispatches");
                }
                check(bits_equal(got, ref), "strided partial RoPE 0-ULP mismatch");
            }
        }
    }
    {
        // Pass-through prefix + finite special + isolated NaN + 2D slice + transpose(s_d!=1)
        // + non-unit step + broadcast + fp32 + negative-stride fallback + <8 elem fallback + empty/rope_dim=0.
        constexpr int seq = 8;
        std::vector<int> pos(seq);
        for (int i = 0; i < seq; ++i) pos[static_cast<size_t>(i)] = 199990 + i;

        auto compare_strided_vs_stock = [&](const Array& inp, int offset, int rdim,
                                            bool interleaved, bool inverse,
                                            bool expect_strided, const char* msg) {
            Array got(0.0f), ref(0.0f);
            {
                ScopedEnv en("VESPERFORGE_ERNIE55_STRIDED_ROPE", "1");
                const uint64_t c0 = partial_rope_strided_dispatch_count();
                got = apply_partial_rope_positions(
                    inp, plain_freqs, pos, offset, rdim, interleaved, inverse);
                mx::eval(got);
                check(partial_rope_strided_dispatch_count() == c0 + (expect_strided ? 1u : 0u),
                      std::string(msg) + " dispatch count mismatch");
            }
            {
                ScopedEnv dis("VESPERFORGE_ERNIE55_STRIDED_ROPE", "0");
                ref = apply_partial_rope_positions(
                    inp, plain_freqs, pos, offset, rdim, interleaved, inverse);
                mx::eval(ref);
            }
            check(bits_equal(got, ref), std::string(msg) + " 0-ULP mismatch");
        };

        Array fin_full = make_finite_special_bf16({seq, 4, 160});
        Array nan_full = make_nan_isolated_bf16({seq, 4, 160});
        Array base2d = rand_bf16({seq, 256}, rng, 1.0f);
        Array tr_base = rand_bf16({4, 64, seq}, rng, 1.0f);
        Array step_base = rand_bf16({seq, 4, 128}, rng, 1.0f);
        Array fp32_base = mx::astype(rand_bf16({seq, 4, 128}, rng, 1.0f), mx::float32);
        mx::eval({fin_full, nan_full, base2d, tr_base, step_base, fp32_base});

        compare_strided_vs_stock(
            mx::slice(fin_full, {0, 0, 32}, {seq, 4, 160}), 64, 64, true, false, true,
            "strided partial RoPE pass-through finite special");
        compare_strided_vs_stock(
            mx::slice(nan_full, {0, 0, 32}, {seq, 4, 160}), 64, 64, true, false, true,
            "strided partial RoPE pass-through isolated NaN");
        compare_strided_vs_stock(
            mx::slice(base2d, {0, 128}, {seq, 256}), 32, 64, false, false, true,
            "strided partial RoPE 2D slice");
        compare_strided_vs_stock(
            mx::transpose(tr_base, {2, 0, 1}), 0, 64, true, false, true,
            "strided partial RoPE transpose s_d!=1");
        compare_strided_vs_stock(
            mx::slice(step_base, {0, 0, 0}, {seq, 4, 128}, {1, 1, 2}), 0, 64, false, false, true,
            "strided partial RoPE non-unit step");
        compare_strided_vs_stock(
            mx::broadcast_to(rand_bf16({1, 4, 64}, rng, 1.0f), {seq, 4, 64}), 0, 64, true, false, true,
            "strided partial RoPE broadcast");
        compare_strided_vs_stock(
            mx::slice(fp32_base, {0, 0, 64}, {seq, 4, 128}), 0, 64, true, false, true,
            "strided partial RoPE fp32");
        compare_strided_vs_stock(
            mx::slice(step_base, {0, 0, 127}, {seq, 4, 63}, {1, 1, -1}), 0, 64, true, false, false,
            "strided partial RoPE negative stride fallback");

        // < 8 elements non-contiguous slice must fall back to contiguous.
        Array tiny_base = rand_bf16({1, 1, 8}, rng, 1.0f);
        mx::eval(tiny_base);
        Array tiny_slice = mx::slice(tiny_base, {0, 0, 4}, {1, 1, 8});
        std::vector<int> pos1{42};
        Array got_tiny(0.0f), ref_tiny(0.0f);
        {
            ScopedEnv en("VESPERFORGE_ERNIE55_STRIDED_ROPE", "1");
            const uint64_t c0 = partial_rope_strided_dispatch_count();
            got_tiny = apply_partial_rope_positions(tiny_slice, plain_freqs, pos1, 0, 4, true, false);
            mx::eval(got_tiny);
            check(partial_rope_strided_dispatch_count() == c0,
                  "strided partial RoPE <8 elements must fall back with 0 hits");
        }
        {
            ScopedEnv dis("VESPERFORGE_ERNIE55_STRIDED_ROPE", "0");
            ref_tiny = apply_partial_rope_positions(tiny_slice, plain_freqs, pos1, 0, 4, true, false);
            mx::eval(ref_tiny);
        }
        check(bits_equal(got_tiny, ref_tiny), "strided partial RoPE <8 elements 0-ULP mismatch");

        // Empty (zero-head) and rope_dim == 0 guards.
        Array zero_heads = mx::zeros({seq, 0, 64}, mx::bfloat16);
        Array out_zh = apply_partial_rope_positions(zero_heads, plain_freqs, pos, 0, 64, true, false);
        check(out_zh.shape() == zero_heads.shape() && out_zh.size() == 0,
              "apply_partial_rope_positions must guard zero-size input");
        Array rdim0 = apply_partial_rope_positions(
            mx::slice(fin_full, {0, 0, 32}, {seq, 4, 160}), plain_freqs, pos, 0, 0, true, false);
        check(bits_equal(rdim0, mx::slice(fin_full, {0, 0, 32}, {seq, 4, 160})),
              "apply_partial_rope_positions rope_dim==0 must return input at 0-ULP");
    }

    // 3. Real call-chain mla_dsa_forward_cohort (64-head sparse branch): fused+strided vs pure stock.
    {
        auto cfg_sp = Ernie55AttnConfig::mini_synthetic(128, 8, 8);
        cfg_sp.mla_num_attention_heads = 64;
        cfg_sp.mla_kv_lora_rank = 512;
        cfg_sp.mla_qk_nope_head_dim = 192;
        cfg_sp.mla_qk_rope_head_dim = 64;
        cfg_sp.mla_v_head_dim = 256;
        cfg_sp.index_n_heads = 64;
        cfg_sp.index_head_dim = 128;
        cfg_sp.index_rope_dim = 64;
        cfg_sp.mla_page_rows = 8;
        cfg_sp.validate();

        auto w_sp = make_mla_weights(cfg_sp, false, 702);
        Array x_prefill = rand_bf16({20, cfg_sp.hidden_size}, rng, 0.35f);
        Array x_cohort = rand_bf16({12, cfg_sp.hidden_size}, rng, 0.35f);
        mx::eval({x_prefill, x_cohort});

        Ernie55MlaDsaState st_f0(cfg_sp), st_f1(cfg_sp), st_s0(cfg_sp), st_s1(cfg_sp);
        (void)mla_dsa_forward(cfg_sp, w_sp, st_f1, x_prefill, 0, true);
        (void)mla_dsa_forward(cfg_sp, w_sp, st_s1, x_prefill, 0, true);

        const int starts[2] = {0, 20};
        const int counts[2] = {8, 4};
        Array out_fused(0.0f), out_stock(0.0f);
        {
            ScopedEnv e1("VESPERFORGE_ERNIE55_FUSED_IQ_ROPE_HAD", "1");
            ScopedEnv e2("VESPERFORGE_ERNIE55_STRIDED_ROPE", "1");
            const uint64_t iq0 = indexer_q_rope_hadamard_dispatch_count();
            const uint64_t sr0 = partial_rope_strided_dispatch_count();
            out_fused = mla_dsa_forward_cohort(
                cfg_sp, w_sp, {&st_f0, &st_f1}, x_cohort, starts, counts, true);
            mx::eval(out_fused);
            check(indexer_q_rope_hadamard_dispatch_count() > iq0,
                  "mla_dsa_forward_cohort 64-head sparse must dispatch fused iq kernel");
            check(partial_rope_strided_dispatch_count() > sr0,
                  "mla_dsa_forward_cohort 64-head sparse must dispatch strided q_rope kernel");
        }
        {
            ScopedEnv e1("VESPERFORGE_ERNIE55_FUSED_IQ_ROPE_HAD", "0");
            ScopedEnv e2("VESPERFORGE_ERNIE55_STRIDED_ROPE", "0");
            const uint64_t iq0 = indexer_q_rope_hadamard_dispatch_count();
            const uint64_t sr0 = partial_rope_strided_dispatch_count();
            out_stock = mla_dsa_forward_cohort(
                cfg_sp, w_sp, {&st_s0, &st_s1}, x_cohort, starts, counts, true);
            mx::eval(out_stock);
            check(indexer_q_rope_hadamard_dispatch_count() == iq0,
                  "mla_dsa_forward_cohort pure stock must record zero fused iq dispatches");
            check(partial_rope_strided_dispatch_count() == sr0,
                  "mla_dsa_forward_cohort pure stock must record zero strided rope dispatches");
        }
        check(bits_equal(out_fused, out_stock),
              "mla_dsa_forward_cohort 64-head sparse fused+strided must match pure stock at 0-ULP");
    }
    std::cout << "[PASS] test_fused_indexer_q_and_strided_rope_0ulp\n";
}

void test_packed_fp8_prefill_projections() {
    if (!mx::metal::is_nax_available()) return;

    constexpr auto control = "VESPERFORGE_ERNIE55_FP8_PACKED_PREFILL";
    ScopedEnv packed_attn("VESPERFORGE_ERNIE55_PACKED_ATTN_PROJ", "1");
    std::mt19937 rng(243);
    const auto verify = [&](int rows, const LinearWeight& weight, bool check_fallbacks, const auto& project) {
        const int cols = weight.in_dim;
        const Array clean = rand_bf16({rows, cols}, rng);
        std::vector<uint16_t> special(2 * cols, 0x7fc0u);
        for (int i = 0; i < cols; ++i) special[cols + i] = i % 2 == 0 ? 0x7f80u : 0xff80u;
        const auto poisoned = mx::concatenate({
            mx::view(Array(special.data(), {2, cols}, mx::uint16), mx::bfloat16),
            mx::slice(clean, {2, 0}, {rows, cols})}, 0);

        auto enabled = [&](const Array& x, bool exact, const char* value) {
            ScopedEnv mode(control, value);
            auto result = project(x, exact);
            for (auto& part : result) mx::eval(part);
            return result;
        };
        const auto fused = enabled(clean, false, nullptr);
        const auto split = enabled(clean, false, "0");
        const auto toxic = enabled(poisoned, false, "1");
        for (size_t i = 0; i < fused.size(); ++i) {
            const int width = fused[i].shape(1);
            check(fused[i].strides(0) == weight.out_dim && split[i].strides(0) != weight.out_dim,
                  "packed FP8 prefill returns slices of the packed output");
            check(bits_equal(fused[i], split[i]), "packed FP8 prefill preserves split matmul bits");
            const Array nan_row = mx::slice(toxic[i], {0, 0}, {1, width});
            const Array inf_row = mx::slice(toxic[i], {1, 0}, {2, width});
            check(mx::all(mx::isnan(nan_row)).item<bool>() && !mx::all(mx::isfinite(inf_row)).item<bool>(),
                  "packed FP8 prefill propagates non-finite inputs in their own rows");
            check(bits_equal(mx::slice(fused[i], {2, 0}, {rows, width}),
                             mx::slice(toxic[i], {2, 0}, {rows, width})),
                  "packed FP8 prefill isolates qNaN and infinite inputs across rows");
        }

        if (check_fallbacks) {
            const auto exact = enabled(clean, true, "1");
            const auto exact_ref = enabled(clean, true, "0");
            for (size_t i = 0; i < exact.size(); ++i) {
                check(bits_equal(exact[i], exact_ref[i]), "exact FP8 projection ignores prefill control");
            }
            ScopedDevice cpu(mx::Device::cpu);
            const auto cpu_on = enabled(clean, false, "1");
            const auto cpu_off = enabled(clean, false, "0");
            for (size_t i = 0; i < cpu_on.size(); ++i) {
                check(bits_equal(cpu_on[i], cpu_off[i]), "CPU FP8 projection ignores prefill control");
            }
        }
    };

    const auto cfg = Ernie55AttnConfig::production();
    Ernie55HcaWeights hca;
    hca.packed_qkv = rand_fp8_lw(1536, 4096, rng);
    for (int rows : {16, 64, 2048, 4096}) {
        verify(rows, hca.packed_qkv, rows == 16, [&](const Array& x, bool exact) {
            return ernie55_project_hca_qkv(x, hca, cfg, exact);
        });
    }
    Ernie55MlaDsaWeights mla;
    mla.packed_qkv = rand_fp8_lw(1728, 4096, rng);
    for (int rows : {16, 64, 4096}) {
        verify(rows, mla.packed_qkv, rows == 16, [&](const Array& x, bool exact) {
            return ernie55_project_mla_qkv_ik(x, mla, cfg, exact);
        });
    }
    mla.packed_q_b_idx = rand_fp8_lw(24576, 1024, rng);
    for (int rows : {512, 2048}) {
        verify(rows, mla.packed_q_b_idx, rows == 512, [&](const Array& x, bool exact) {
            auto [q, iq] = ernie55_project_mla_qb_idx(x, mla, 16384, true, exact);
            return std::array{std::move(q), std::move(*iq)};
        });
    }
}

void test_packed_dense_hca_compressor() {
    if (!mx::metal::is_nax_available() || !mx::config::get("MLX_ENABLE_TF32", 1)) return;

    constexpr char flag[] = "VESPERFORGE_ERNIE55_PACK_DENSE_COMPRESSOR";
    constexpr int rows = 1024, hidden = 4096, dim = 512;
    ScopedEnv enabled(flag, "1");
    std::mt19937 rng(1409);
    Ernie55HcaWeights plain;
    plain.compressor_linear_wkv = rand_dense_lw(dim, hidden, rng);
    plain.compressor_linear_wgate = rand_dense_lw(dim, hidden, rng);
    plain.compressor_ape = rand_f32({128, dim}, rng);
    plain.compressor_norm = rand_bf16({dim}, rng);
    auto packed = plain;
    Array x = rand_bf16({rows, hidden}, rng);

    {
        ScopedEnv disabled(flag, "0");
        auto off = plain;
        off.pack_dense_compressor();
        check(off.packed_dense_compressor.out_dim == 0, "HCA dense pack must honor ENV=0");
    }
    {
        ScopedDevice cpu(mx::Device::cpu);
        auto cpu_weights = plain;
        cpu_weights.pack_dense_compressor();
        check(cpu_weights.packed_dense_compressor.out_dim == 0, "HCA dense pack must skip CPU");
    }
    packed.pack_dense_compressor();
    check(packed.packed_dense_compressor.out_dim == 2 * dim, "HCA dense pack must join both BF16 weights");
    if (packed.packed_dense_compressor.out_dim != 2 * dim) return;
    const auto& kv = packed.compressor_linear_wkv.weight;
    const auto& gate = packed.compressor_linear_wgate.weight;
    const auto& joined = packed.packed_dense_compressor.weight;
    check(kv.data_shared_ptr() == joined.data_shared_ptr() &&
          gate.data_shared_ptr() == joined.data_shared_ptr() &&
          mx::get_array_buffer_size({joined, kv, gate}) ==
              mx::get_array_buffer_size({plain.compressor_linear_wkv.weight, plain.compressor_linear_wgate.weight}),
          "HCA dense pack and both row views must preserve backing bytes");
    check(bits_equal(kv, plain.compressor_linear_wkv.weight) &&
          bits_equal(gate, plain.compressor_linear_wgate.weight), "HCA dense pack must preserve weight bits");

    check(hca_use_packed_dense_compressor(x, packed, false), "HCA dense prefill must use packed projection");
    auto compare = [&](const Array& input, bool exact, bool expect_packed) {
        const bool fast = hca_use_packed_dense_compressor(input, packed, exact);
        check(fast == expect_packed, "HCA dense packed dispatch differs from expected route");
        const auto [v_ref, g_ref] = ernie55_project_hca_compressor(input, plain, exact);
        const auto [v, g] = hca_project_compressor_for_pool(input, packed, exact, fast);
        const int n = input.shape(0);
        check(bits_equal(v_ref, fast ? mx::slice(v, {0, 0}, {n, dim}) : v) &&
              bits_equal(g_ref, fast ? mx::slice(g, {0, dim}, {n, 2 * dim}) : g),
              "HCA dense compressor projections must match at 0 ULP with isolated nonfinite rows");
    };

    const uint16_t specials[] = {0x7fc0u, 0x7f80u, 0xff80u};
    x = mx::slice_update(x, mx::view(Array(specials, {3, 1}, mx::uint16), mx::bfloat16),
                         {127, 0}, {130, 1});
    compare(x, false, true);
    compare(mx::slice(x, {126, 0}, {131, hidden}), true, false);
    {
        ScopedEnv disabled(flag, "0");
        compare(x, false, false);
    }
    {
        ScopedDevice cpu(mx::Device::cpu);
        compare(mx::slice(x, {126, 0}, {131, hidden}), false, false);
        check(!hca_use_packed_dense_compressor(x, packed, false), "HCA packed prefill must skip CPU");
    }

    const Ernie55AttnConfig cfg;
    const Array swa = rand_bf16({rows, dim}, rng);
    const Array yarn = detail::yarn_inv_freqs_gpu(64, cfg.compress_rope_theta,
        cfg.original_max_position_embeddings, cfg.yarn_factor, cfg.yarn_beta_fast, cfg.yarn_beta_slow);
    Ernie55HcaState ref(cfg), got(cfg);
    const auto [vr, gr] = ernie55_project_hca_compressor(x, plain, false);
    const auto [vp, gp] = hca_project_compressor_for_pool(x, packed, false, true);
    hca_update_state_from_proj(cfg, plain, ref, vr, gr, swa, yarn, 0, rows);
    hca_update_state_from_proj(cfg, packed, got, vp, gp, swa, yarn, 0, rows, true);
    check(bits_equal(ref.global_pool.page_ptr(0)->rows, got.global_pool.page_ptr(0)->rows),
          "HCA fused pool must read both packed columns at 0 ULP");
}

void test_packed_hca_compressor_and_mla_indexer_0ulp() {
    std::mt19937 rng(20261225);

    auto make_row_isolated_special_bf16 = [&](int cols) {
        std::vector<uint16_t> bits(static_cast<size_t>(4) * cols, 0);
        // Row 0: finite special values (+0.0, -0.0, subnormals, small/normal values)
        const uint16_t fin_vals[] = {0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x3c00u, 0xbc00u, 0x3f80u, 0xbf80u};
        for (int c = 0; c < cols; ++c) bits[static_cast<size_t>(0) * cols + c] = fin_vals[c % 8];
        // Row 1: isolated qNaN
        for (int c = 0; c < cols; ++c) bits[static_cast<size_t>(1) * cols + c] = (c % 7 == 0) ? 0x7fc0u : 0x3f00u;
        // Row 2: +/-Inf mixed with finite
        for (int c = 0; c < cols; ++c) bits[static_cast<size_t>(2) * cols + c] = (c % 11 == 0) ? 0x7f80u : ((c % 11 == 1) ? 0xff80u : 0x3e80u);
        // Row 3: normal finite
        for (int c = 0; c < cols; ++c) bits[static_cast<size_t>(3) * cols + c] = (c & 1) ? 0x3e00u : 0xbe00u;
        Array u16(bits.data(), {4, cols}, mx::uint16);
        Array bf = mx::view(u16, mx::bfloat16);
        mx::eval(bf);
        return bf;
    };

    // 1. HCA packed_compressor + MLA 3-way packed_qkv + MLA packed_q_b_idx:
    //    exact nbytes delta == 0, zero-copy fp8_part_view data_shared_ptr, and real call-chain 0-ULP.
    {
        auto hca_cfg = Ernie55AttnConfig::mini_synthetic(256, 8, 8);
        hca_cfg.hidden_size = 512;
        hca_cfg.head_dim = 256;
        hca_cfg.qk_nope_head_dim = 192;
        hca_cfg.qk_rope_head_dim = 64;
        hca_cfg.v_head_dim = 256;
        hca_cfg.q_lora_rank = 256;
        hca_cfg.num_attention_heads = 8;
        hca_cfg.o_groups = 2;
        hca_cfg.o_lora_rank = 128;
        hca_cfg.validate();

        auto w_hca_unpacked = make_hca_weights(hca_cfg, true, 8101);
        w_hca_unpacked.compressor_linear_wkv = rand_fp8_lw(hca_cfg.head_dim, hca_cfg.hidden_size, rng, 0.12f);
        w_hca_unpacked.compressor_linear_wgate = rand_fp8_lw(hca_cfg.head_dim, hca_cfg.hidden_size, rng, 0.12f);
        auto w_hca_packed = w_hca_unpacked;

        auto mla_cfg = Ernie55AttnConfig::mini_synthetic(128, 8, 8);
        mla_cfg.hidden_size = 512;
        mla_cfg.mla_q_lora_rank = 256;
        mla_cfg.mla_kv_lora_rank = 128;
        mla_cfg.mla_qk_nope_head_dim = 64;
        mla_cfg.mla_qk_rope_head_dim = 64;
        mla_cfg.mla_v_head_dim = 128;
        mla_cfg.mla_num_attention_heads = 4;
        mla_cfg.index_n_heads = 4;
        mla_cfg.index_head_dim = 128;
        mla_cfg.index_rope_dim = 64;
        mla_cfg.mla_page_rows = 8;
        mla_cfg.validate();

        const int q_b_width = mla_cfg.mla_num_attention_heads * (mla_cfg.mla_qk_nope_head_dim + mla_cfg.mla_qk_rope_head_dim);
        const int idx_qb_width = mla_cfg.index_n_heads * mla_cfg.index_head_dim;
        const int kv_a_width = mla_cfg.mla_kv_lora_rank + mla_cfg.mla_qk_rope_head_dim;

        auto w_mla_unpacked = make_mla_weights(mla_cfg, true, 8102);
        w_mla_unpacked.indexer_wk = rand_fp8_lw(mla_cfg.index_head_dim, mla_cfg.hidden_size, rng, 0.12f);
        w_mla_unpacked.indexer_wq_b = rand_fp8_lw(idx_qb_width, mla_cfg.mla_q_lora_rank, rng, 0.12f);
        auto w_mla_packed = w_mla_unpacked;

        // Measure true active GPU memory release on standalone weights (no external Array refs).
        {
            Ernie55HcaWeights hca_mem;
            hca_mem.compressor_linear_wkv = rand_fp8_lw(hca_cfg.head_dim, hca_cfg.hidden_size, rng, 0.12f);
            hca_mem.compressor_linear_wgate = rand_fp8_lw(hca_cfg.head_dim, hca_cfg.hidden_size, rng, 0.12f);
            Ernie55MlaDsaWeights mla_mem;
            mla_mem.q_a_proj = rand_fp8_lw(mla_cfg.mla_q_lora_rank, mla_cfg.hidden_size, rng, 0.12f);
            mla_mem.indexer_wk = rand_fp8_lw(mla_cfg.index_head_dim, mla_cfg.hidden_size, rng, 0.12f);
            mla_mem.kv_a_proj_with_mqa = rand_fp8_lw(kv_a_width, mla_cfg.hidden_size, rng, 0.12f);
            mla_mem.q_b_proj = rand_fp8_lw(q_b_width, mla_cfg.mla_q_lora_rank, rng, 0.12f);
            mla_mem.indexer_wq_b = rand_fp8_lw(idx_qb_width, mla_cfg.mla_q_lora_rank, rng, 0.12f);

            mx::synchronize();
            mx::clear_cache();
            const size_t active_before = mx::get_active_memory();

            vf::bailing::pack_fp8_parts(
                hca_mem.packed_compressor,
                std::array{&hca_mem.compressor_linear_wkv, &hca_mem.compressor_linear_wgate});
            vf::bailing::pack_fp8_parts(
                mla_mem.packed_qkv,
                std::array{&mla_mem.q_a_proj, &mla_mem.indexer_wk, &mla_mem.kv_a_proj_with_mqa},
                false);
            vf::bailing::pack_fp8_parts(
                mla_mem.packed_q_b_idx,
                std::array{&mla_mem.q_b_proj, &mla_mem.indexer_wq_b},
                false);

            mx::synchronize();
            mx::clear_cache();
            const size_t active_after = mx::get_active_memory();
            check(active_after <= active_before + 256,
                  "FP8 packing active memory must not grow beyond placeholder scalar handles");
        }

        const size_t nbytes_before =
            w_hca_packed.compressor_linear_wkv.nbytes() +
            w_hca_packed.compressor_linear_wgate.nbytes() +
            w_mla_packed.q_a_proj.nbytes() +
            w_mla_packed.indexer_wk.nbytes() +
            w_mla_packed.kv_a_proj_with_mqa.nbytes() +
            w_mla_packed.q_b_proj.nbytes() +
            w_mla_packed.indexer_wq_b.nbytes();

        vf::bailing::pack_fp8_parts(
            w_hca_packed.packed_compressor,
            std::array{&w_hca_packed.compressor_linear_wkv, &w_hca_packed.compressor_linear_wgate});
        vf::bailing::pack_fp8_parts(
            w_mla_packed.packed_qkv,
            std::array{&w_mla_packed.q_a_proj, &w_mla_packed.indexer_wk, &w_mla_packed.kv_a_proj_with_mqa},
            false);
        vf::bailing::pack_fp8_parts(
            w_mla_packed.packed_q_b_idx,
            std::array{&w_mla_packed.q_b_proj, &w_mla_packed.indexer_wq_b},
            false);

        const size_t nbytes_after =
            w_hca_packed.packed_compressor.nbytes() +
            w_mla_packed.packed_qkv.nbytes() +
            w_mla_packed.packed_q_b_idx.nbytes();

        check(w_hca_packed.packed_compressor.out_dim == 2 * hca_cfg.head_dim &&
              w_hca_packed.compressor_linear_wkv.out_dim == 0 &&
              w_hca_packed.compressor_linear_wgate.out_dim == 0,
              "HCA packed_compressor must pack and release original weights");
        check(w_mla_packed.packed_qkv.out_dim == mla_cfg.mla_q_lora_rank + mla_cfg.index_head_dim + kv_a_width &&
              w_mla_packed.q_a_proj.out_dim == 0 &&
              w_mla_packed.indexer_wk.out_dim == 0 &&
              w_mla_packed.kv_a_proj_with_mqa.out_dim == 0,
              "MLA 3-way packed_qkv must pack and release original weights");
        check(w_mla_packed.packed_q_b_idx.out_dim == q_b_width + idx_qb_width &&
              w_mla_packed.q_b_proj.out_dim == 0 &&
              w_mla_packed.indexer_wq_b.out_dim == 0,
              "MLA packed_q_b_idx must pack and release original weights");
        check(nbytes_after == nbytes_before,
              "FP8 packing must preserve exact weight nbytes (delta == 0 B)");

        // Zero-copy fp8_part_view check for !any_sparse q_b_only
        auto qb_view = vf::bailing::fp8_part_view(w_mla_packed.packed_q_b_idx, 0, q_b_width);
        mx::eval(qb_view.weight, qb_view.scales);
        mx::synchronize();
        check(qb_view.weight.data_shared_ptr() == w_mla_packed.packed_q_b_idx.weight.data_shared_ptr() &&
              qb_view.scales.data_shared_ptr() == w_mla_packed.packed_q_b_idx.scales.data_shared_ptr(),
              "fp8_part_view for q_b_only must share data_shared_ptr with packed_q_b_idx");

        // Real call-chain HCA forward (exact_lanes=true & false, rows=1, 8, 24, plus float32 input)
        for (int rows : {1, 8, 24}) {
            for (bool exact : {true, false}) {
                Array x = (rows == 8 && exact)
                    ? rand_f32({rows, hca_cfg.hidden_size}, rng, 0.25f)
                    : rand_bf16({rows, hca_cfg.hidden_size}, rng, 0.25f);
                mx::eval(x);
                Ernie55HcaState st_u(hca_cfg), st_p1(hca_cfg), st_p0(hca_cfg);
                const int sp[1] = {0};
                const int rc[1] = {rows};
                Array out_u = hca_forward_cohort(hca_cfg, w_hca_unpacked, {&st_u}, x, sp, rc, exact);
                Array out_p1(0.0f), out_p0(0.0f);
                {
                    ScopedEnv en("VESPERFORGE_ERNIE55_PACKED_ATTN_PROJ", "1");
                    const uint64_t c0 = hca_packed_compressor_dispatch_count();
                    out_p1 = hca_forward_cohort(hca_cfg, w_hca_packed, {&st_p1}, x, sp, rc, exact);
                    mx::eval(out_p1);
                    const uint64_t expected = (exact || rows < 16) ? 1u : 0u;
                    check(hca_packed_compressor_dispatch_count() == c0 + expected,
                          "HCA packed_compressor dispatch count mismatch");
                }
                {
                    ScopedEnv dis("VESPERFORGE_ERNIE55_PACKED_ATTN_PROJ", "0");
                    const uint64_t c0 = hca_packed_compressor_dispatch_count();
                    out_p0 = hca_forward_cohort(hca_cfg, w_hca_packed, {&st_p0}, x, sp, rc, exact);
                    mx::eval(out_p0);
                    check(hca_packed_compressor_dispatch_count() == c0,
                          "HCA packed_compressor must record 0 dispatches when env=0");
                }
                check(bits_equal(out_p1, out_u), "HCA packed vs unpacked 0-ULP mismatch");
                check(bits_equal(out_p1, out_p0), "HCA packed env=1 vs env=0 0-ULP mismatch");
            }
        }

        // Direct hca_core_attention call-chain parity and dispatch check
        {
            Array x_core = rand_bf16({4, hca_cfg.hidden_size}, rng, 0.25f);
            Array q_core = rand_bf16({4, hca_cfg.num_attention_heads, hca_cfg.head_dim}, rng, 0.25f);
            mx::eval({x_core, q_core});
            Ernie55HcaState st_u(hca_cfg), st_p1(hca_cfg), st_p0(hca_cfg);
            Array out_u = hca_core_attention(hca_cfg, w_hca_unpacked, st_u, x_core, q_core, 0, true);
            Array out_p1(0.0f), out_p0(0.0f);
            {
                ScopedEnv en("VESPERFORGE_ERNIE55_PACKED_ATTN_PROJ", "1");
                const uint64_t c0 = hca_packed_compressor_dispatch_count();
                out_p1 = hca_core_attention(hca_cfg, w_hca_packed, st_p1, x_core, q_core, 0, true);
                mx::eval(out_p1);
                check(hca_packed_compressor_dispatch_count() == c0 + 1u,
                      "hca_core_attention must dispatch packed_compressor");
            }
            {
                ScopedEnv dis("VESPERFORGE_ERNIE55_PACKED_ATTN_PROJ", "0");
                const uint64_t c0 = hca_packed_compressor_dispatch_count();
                out_p0 = hca_core_attention(hca_cfg, w_hca_packed, st_p0, x_core, q_core, 0, true);
                mx::eval(out_p0);
                check(hca_packed_compressor_dispatch_count() == c0,
                      "hca_core_attention env=0 must record 0 packed_compressor dispatches");
            }
            check(bits_equal(out_p1, out_u), "hca_core_attention packed vs unpacked 0-ULP mismatch");
            check(bits_equal(out_p1, out_p0), "hca_core_attention packed env=1 vs env=0 0-ULP mismatch");
        }

        // Real call-chain MLA forward: both !any_sparse (short) and any_sparse (long)
        {
            Array x_prefill = rand_bf16({20, mla_cfg.hidden_size}, rng, 0.25f);
            Array x_dec = rand_bf16({4, mla_cfg.hidden_size}, rng, 0.25f);
            mx::eval({x_prefill, x_dec});

            // !any_sparse (short: start=0, rows=4 <= bypass_limit=16)
            {
                Ernie55MlaDsaState st_u(mla_cfg), st_p1(mla_cfg), st_p0(mla_cfg);
                const int sp[1] = {0};
                const int rc[1] = {4};
                Array out_u = mla_dsa_forward_cohort(mla_cfg, w_mla_unpacked, {&st_u}, x_dec, sp, rc, true);
                Array out_p1(0.0f), out_p0(0.0f);
                {
                    ScopedEnv en("VESPERFORGE_ERNIE55_PACKED_ATTN_PROJ", "1");
                    const uint64_t q3_0 = mla_packed_qkv3_dispatch_count();
                    const uint64_t qb_0 = mla_packed_qb_idx_dispatch_count();
                    out_p1 = mla_dsa_forward_cohort(mla_cfg, w_mla_packed, {&st_p1}, x_dec, sp, rc, true);
                    mx::eval(out_p1);
                    check(mla_packed_qkv3_dispatch_count() == q3_0 + 1u,
                          "MLA !any_sparse must dispatch packed_qkv3");
                    check(mla_packed_qb_idx_dispatch_count() == qb_0,
                          "MLA !any_sparse must NOT dispatch packed_q_b_idx");
                }
                {
                    ScopedEnv dis("VESPERFORGE_ERNIE55_PACKED_ATTN_PROJ", "0");
                    const uint64_t q3_0 = mla_packed_qkv3_dispatch_count();
                    out_p0 = mla_dsa_forward_cohort(mla_cfg, w_mla_packed, {&st_p0}, x_dec, sp, rc, true);
                    mx::eval(out_p0);
                    check(mla_packed_qkv3_dispatch_count() == q3_0,
                          "MLA !any_sparse env=0 must record 0 packed_qkv3 dispatches");
                }
                check(bits_equal(out_p1, out_u), "MLA !any_sparse packed vs unpacked 0-ULP mismatch");
                check(bits_equal(out_p1, out_p0), "MLA !any_sparse packed env=1 vs env=0 0-ULP mismatch");
            }

            // any_sparse (long: prefill 20 > bypass_limit=16, then decode 4 rows)
            {
                Ernie55MlaDsaState st_u(mla_cfg), st_p1(mla_cfg), st_p0(mla_cfg);
                (void)mla_dsa_forward(mla_cfg, w_mla_unpacked, st_u, x_prefill, 0, true);
                (void)mla_dsa_forward(mla_cfg, w_mla_packed, st_p1, x_prefill, 0, true);
                (void)mla_dsa_forward(mla_cfg, w_mla_packed, st_p0, x_prefill, 0, true);
                const int sp[1] = {20};
                const int rc[1] = {4};
                Array out_u = mla_dsa_forward_cohort(mla_cfg, w_mla_unpacked, {&st_u}, x_dec, sp, rc, true);
                Array out_p1(0.0f), out_p0(0.0f);
                {
                    ScopedEnv en("VESPERFORGE_ERNIE55_PACKED_ATTN_PROJ", "1");
                    const uint64_t q3_0 = mla_packed_qkv3_dispatch_count();
                    const uint64_t qb_0 = mla_packed_qb_idx_dispatch_count();
                    out_p1 = mla_dsa_forward_cohort(mla_cfg, w_mla_packed, {&st_p1}, x_dec, sp, rc, true);
                    mx::eval(out_p1);
                    check(mla_packed_qkv3_dispatch_count() == q3_0 + 1u,
                          "MLA any_sparse must dispatch packed_qkv3");
                    check(mla_packed_qb_idx_dispatch_count() == qb_0 + 1u,
                          "MLA any_sparse must dispatch packed_q_b_idx");
                }
                {
                    ScopedEnv dis("VESPERFORGE_ERNIE55_PACKED_ATTN_PROJ", "0");
                    const uint64_t q3_0 = mla_packed_qkv3_dispatch_count();
                    const uint64_t qb_0 = mla_packed_qb_idx_dispatch_count();
                    out_p0 = mla_dsa_forward_cohort(mla_cfg, w_mla_packed, {&st_p0}, x_dec, sp, rc, true);
                    mx::eval(out_p0);
                    check(mla_packed_qkv3_dispatch_count() == q3_0 &&
                          mla_packed_qb_idx_dispatch_count() == qb_0,
                          "MLA any_sparse env=0 must record 0 packed dispatches");
                }
                check(bits_equal(out_p1, out_u), "MLA any_sparse packed vs unpacked 0-ULP mismatch");
                check(bits_equal(out_p1, out_p0), "MLA any_sparse packed env=1 vs env=0 0-ULP mismatch");
            }

            // Prefill non-exact (rows=20, exact_lanes=false): must bypass packed decode split (+0) and match at 0-ULP
            {
                Ernie55MlaDsaState st_u(mla_cfg), st_p1(mla_cfg), st_p0(mla_cfg);
                const int sp[1] = {0};
                const int rc[1] = {20};
                Array out_u = mla_dsa_forward_cohort(mla_cfg, w_mla_unpacked, {&st_u}, x_prefill, sp, rc, false);
                Array out_p1(0.0f), out_p0(0.0f);
                {
                    ScopedEnv en("VESPERFORGE_ERNIE55_PACKED_ATTN_PROJ", "1");
                    const uint64_t q3_0 = mla_packed_qkv3_dispatch_count();
                    const uint64_t qb_0 = mla_packed_qb_idx_dispatch_count();
                    out_p1 = mla_dsa_forward_cohort(mla_cfg, w_mla_packed, {&st_p1}, x_prefill, sp, rc, false);
                    mx::eval(out_p1);
                    check(mla_packed_qkv3_dispatch_count() == q3_0 &&
                          mla_packed_qb_idx_dispatch_count() == qb_0,
                          "MLA rows=20 exact_lanes=false must record 0 packed dispatches");
                }
                {
                    ScopedEnv dis("VESPERFORGE_ERNIE55_PACKED_ATTN_PROJ", "0");
                    out_p0 = mla_dsa_forward_cohort(mla_cfg, w_mla_packed, {&st_p0}, x_prefill, sp, rc, false);
                    mx::eval(out_p0);
                }
                check(bits_equal(out_p1, out_u), "MLA rows=20 non-exact packed vs unpacked 0-ULP mismatch");
                check(bits_equal(out_p1, out_p0), "MLA rows=20 non-exact packed env=1 vs env=0 0-ULP mismatch");
            }

            // Mixed short/long width=2 cohort (lane 0 short <= bypass, lane 1 long > bypass -> any_sparse=true)
            {
                Array x_mix = rand_bf16({8, mla_cfg.hidden_size}, rng, 0.25f);
                mx::eval(x_mix);
                Ernie55MlaDsaState st_u0(mla_cfg), st_u1(mla_cfg);
                Ernie55MlaDsaState st_p1_0(mla_cfg), st_p1_1(mla_cfg);
                Ernie55MlaDsaState st_p0_0(mla_cfg), st_p0_1(mla_cfg);
                (void)mla_dsa_forward(mla_cfg, w_mla_unpacked, st_u1, x_prefill, 0, true);
                (void)mla_dsa_forward(mla_cfg, w_mla_packed, st_p1_1, x_prefill, 0, true);
                (void)mla_dsa_forward(mla_cfg, w_mla_packed, st_p0_1, x_prefill, 0, true);
                const int sp[2] = {0, 20};
                const int rc[2] = {4, 4};
                Array out_u = mla_dsa_forward_cohort(mla_cfg, w_mla_unpacked, {&st_u0, &st_u1}, x_mix, sp, rc, true);
                Array out_p1(0.0f), out_p0(0.0f);
                {
                    ScopedEnv en("VESPERFORGE_ERNIE55_PACKED_ATTN_PROJ", "1");
                    const uint64_t q3_0 = mla_packed_qkv3_dispatch_count();
                    const uint64_t qb_0 = mla_packed_qb_idx_dispatch_count();
                    out_p1 = mla_dsa_forward_cohort(mla_cfg, w_mla_packed, {&st_p1_0, &st_p1_1}, x_mix, sp, rc, true);
                    mx::eval(out_p1);
                    check(mla_packed_qkv3_dispatch_count() == q3_0 + 1u &&
                          mla_packed_qb_idx_dispatch_count() == qb_0 + 1u,
                          "MLA mixed width=2 cohort must dispatch packed_qkv3 and packed_q_b_idx");
                }
                {
                    ScopedEnv dis("VESPERFORGE_ERNIE55_PACKED_ATTN_PROJ", "0");
                    out_p0 = mla_dsa_forward_cohort(mla_cfg, w_mla_packed, {&st_p0_0, &st_p0_1}, x_mix, sp, rc, true);
                    mx::eval(out_p0);
                }
                check(bits_equal(out_p1, out_u), "MLA mixed width=2 cohort packed vs unpacked 0-ULP mismatch");
                check(bits_equal(out_p1, out_p0), "MLA mixed width=2 cohort packed env=1 vs env=0 0-ULP mismatch");
            }
        }

        // 2. Row-isolated special values (finite special, qNaN, +/-Inf, normal) at 0-ULP + dispatch counts
        {
            Array x_sp = make_row_isolated_special_bf16(hca_cfg.hidden_size);
            Array qr_sp = make_row_isolated_special_bf16(mla_cfg.mla_q_lora_rank);
            ScopedEnv en("VESPERFORGE_ERNIE55_PACKED_ATTN_PROJ", "1");
            const uint64_t c0 = hca_packed_compressor_dispatch_count();
            auto [vu, gu] = ernie55_project_hca_compressor(x_sp, w_hca_unpacked, true);
            auto [vp, gp] = ernie55_project_hca_compressor(x_sp, w_hca_packed, true);
            check(hca_packed_compressor_dispatch_count() == c0 + 1u,
                  "HCA packed_compressor special values must increment dispatch count");
            check(bits_equal(vp, vu) && bits_equal(gp, gu),
                  "HCA packed_compressor row-isolated special values 0-ULP mismatch");

            const uint64_t q3_0 = mla_packed_qkv3_dispatch_count();
            auto [qau, iku, kvau] = ernie55_project_mla_qkv_ik(x_sp, w_mla_unpacked, mla_cfg, true);
            auto [qap, ikp, kvap] = ernie55_project_mla_qkv_ik(x_sp, w_mla_packed, mla_cfg, true);
            check(mla_packed_qkv3_dispatch_count() == q3_0 + 1u,
                  "MLA packed_qkv3 special values must increment dispatch count");
            check(bits_equal(qap, qau) && bits_equal(ikp, iku) && bits_equal(kvap, kvau),
                  "MLA packed_qkv3 row-isolated special values 0-ULP mismatch");

            const uint64_t qb_0 = mla_packed_qb_idx_dispatch_count();
            auto [qbu, iqu] = ernie55_project_mla_qb_idx(qr_sp, w_mla_unpacked, q_b_width, true, true);
            auto [qbp, iqp] = ernie55_project_mla_qb_idx(qr_sp, w_mla_packed, q_b_width, true, true);
            check(mla_packed_qb_idx_dispatch_count() == qb_0 + 1u,
                  "MLA packed_q_b_idx special values must increment dispatch count");
            check(bits_equal(qbp, qbu) && bits_equal(*iqp, *iqu),
                  "MLA packed_q_b_idx row-isolated special values 0-ULP mismatch");
        }

        // 3. Empty (rows==0 -> 0 dispatches) and strided inputs (+1 dispatches for all 3 helpers)
        {
            Array empty_x = mx::zeros({0, hca_cfg.hidden_size}, mx::bfloat16);
            Array empty_qr = mx::zeros({0, mla_cfg.mla_q_lora_rank}, mx::bfloat16);
            const uint64_t c0_e = hca_packed_compressor_dispatch_count();
            const uint64_t q3_e = mla_packed_qkv3_dispatch_count();
            const uint64_t qb_e = mla_packed_qb_idx_dispatch_count();
            auto [ve, ge] = ernie55_project_hca_compressor(empty_x, w_hca_packed, true);
            check(ve.shape() == mx::Shape({0, hca_cfg.head_dim}) && ve.dtype() == mx::float32 &&
                  ge.shape() == mx::Shape({0, hca_cfg.head_dim}) && ge.dtype() == mx::float32,
                  "HCA packed_compressor rows==0 guard failed");
            auto [qae, ike, kvae] = ernie55_project_mla_qkv_ik(empty_x, w_mla_packed, mla_cfg, true);
            check(qae.shape() == mx::Shape({0, mla_cfg.mla_q_lora_rank}) &&
                  ike.shape() == mx::Shape({0, mla_cfg.index_head_dim}) &&
                  kvae.shape() == mx::Shape({0, kv_a_width}),
                  "MLA packed_qkv3 rows==0 guard failed");
            auto [qbe, iqe] = ernie55_project_mla_qb_idx(empty_qr, w_mla_packed, q_b_width, true, true);
            check(qbe.shape() == mx::Shape({0, q_b_width}) &&
                  iqe.has_value() && iqe->shape() == mx::Shape({0, idx_qb_width}),
                  "MLA packed_q_b_idx rows==0 guard failed");
            check(hca_packed_compressor_dispatch_count() == c0_e &&
                  mla_packed_qkv3_dispatch_count() == q3_e &&
                  mla_packed_qb_idx_dispatch_count() == qb_e,
                  "rows==0 must not increment packed dispatch counters");

            Array big_x = rand_bf16({8, hca_cfg.hidden_size}, rng, 0.25f);
            Array big_qr = rand_bf16({8, mla_cfg.mla_q_lora_rank}, rng, 0.25f);
            mx::eval({big_x, big_qr});
            Array strided_x = mx::slice(big_x, {0, 0}, {8, hca_cfg.hidden_size}, {2, 1});
            Array strided_qr = mx::slice(big_qr, {0, 0}, {8, mla_cfg.mla_q_lora_rank}, {2, 1});

            const uint64_t c0_s = hca_packed_compressor_dispatch_count();
            auto [vs_u, gs_u] = ernie55_project_hca_compressor(strided_x, w_hca_unpacked, true);
            auto [vs_p, gs_p] = ernie55_project_hca_compressor(strided_x, w_hca_packed, true);
            check(hca_packed_compressor_dispatch_count() == c0_s + 1u,
                  "HCA packed_compressor strided must increment dispatch count");
            check(bits_equal(vs_p, vs_u) && bits_equal(gs_p, gs_u),
                  "HCA packed_compressor strided input 0-ULP mismatch");

            const uint64_t q3_s = mla_packed_qkv3_dispatch_count();
            auto [qas_u, iks_u, kvas_u] = ernie55_project_mla_qkv_ik(strided_x, w_mla_unpacked, mla_cfg, true);
            auto [qas_p, iks_p, kvas_p] = ernie55_project_mla_qkv_ik(strided_x, w_mla_packed, mla_cfg, true);
            check(mla_packed_qkv3_dispatch_count() == q3_s + 1u,
                  "MLA packed_qkv3 strided must increment dispatch count");
            check(bits_equal(qas_p, qas_u) && bits_equal(iks_p, iks_u) && bits_equal(kvas_p, kvas_u),
                  "MLA packed_qkv3 strided input 0-ULP mismatch");

            const uint64_t qb_s = mla_packed_qb_idx_dispatch_count();
            auto [qbs_u, iqs_u] = ernie55_project_mla_qb_idx(strided_qr, w_mla_unpacked, q_b_width, true, true);
            auto [qbs_p, iqs_p] = ernie55_project_mla_qb_idx(strided_qr, w_mla_packed, q_b_width, true, true);
            check(mla_packed_qb_idx_dispatch_count() == qb_s + 1u,
                  "MLA packed_q_b_idx strided must increment dispatch count");
            check(bits_equal(qbs_p, qbs_u) && bits_equal(*iqs_p, *iqs_u),
                  "MLA packed_q_b_idx strided input 0-ULP mismatch");
        }

        // 4. Negative fallbacks: Dense weights (HCA + MLA) + CPU device (dense & packed) + non-128-aligned indexer_wk
        {
            auto w_hca_dense = make_hca_weights(hca_cfg, false, 8103);
            vf::bailing::pack_fp8_parts(
                w_hca_dense.packed_compressor,
                std::array{&w_hca_dense.compressor_linear_wkv, &w_hca_dense.compressor_linear_wgate});
            check(w_hca_dense.packed_compressor.out_dim == 0,
                  "Dense HCA compressor must not pack into packed_compressor");

            auto w_mla_dense = make_mla_weights(mla_cfg, false, 8105);
            vf::bailing::pack_fp8_parts(
                w_mla_dense.packed_qkv,
                std::array{&w_mla_dense.q_a_proj, &w_mla_dense.indexer_wk, &w_mla_dense.kv_a_proj_with_mqa},
                false);
            vf::bailing::pack_fp8_parts(
                w_mla_dense.packed_q_b_idx,
                std::array{&w_mla_dense.q_b_proj, &w_mla_dense.indexer_wq_b},
                false);
            check(w_mla_dense.packed_qkv.out_dim == 0 && w_mla_dense.packed_q_b_idx.out_dim == 0,
                  "Dense MLA weights must not pack into packed_qkv or packed_q_b_idx");

            ScopedDevice cpu_guard(mx::Device::cpu);
            Array x_cpu = rand_bf16({2, hca_cfg.hidden_size}, rng, 0.25f);
            Array qr_cpu = rand_bf16({2, mla_cfg.mla_q_lora_rank}, rng, 0.25f);
            mx::eval({x_cpu, qr_cpu});
            const uint64_t c0 = hca_packed_compressor_dispatch_count();
            const uint64_t q3_0 = mla_packed_qkv3_dispatch_count();
            const uint64_t qb_0 = mla_packed_qb_idx_dispatch_count();
            auto [vc, gc] = ernie55_project_hca_compressor(x_cpu, w_hca_dense, true);
            auto [vp_cpu, gp_cpu] = ernie55_project_hca_compressor(x_cpu, w_hca_packed, true);
            auto [qap_cpu, ikp_cpu, kvap_cpu] = ernie55_project_mla_qkv_ik(x_cpu, w_mla_packed, mla_cfg, true);
            auto [qbp_cpu, iqp_cpu] = ernie55_project_mla_qb_idx(qr_cpu, w_mla_packed, q_b_width, true, true);
            mx::eval({vc, gc, vp_cpu, gp_cpu, qap_cpu, ikp_cpu, kvap_cpu, qbp_cpu, *iqp_cpu});
            check(hca_packed_compressor_dispatch_count() == c0 &&
                  mla_packed_qkv3_dispatch_count() == q3_0 &&
                  mla_packed_qb_idx_dispatch_count() == qb_0 &&
                  vc.shape() == mx::Shape({2, hca_cfg.head_dim}) &&
                  gc.shape() == mx::Shape({2, hca_cfg.head_dim}) &&
                  vp_cpu.shape() == mx::Shape({2, hca_cfg.head_dim}) &&
                  qap_cpu.shape() == mx::Shape({2, mla_cfg.mla_q_lora_rank}) &&
                  qbp_cpu.shape() == mx::Shape({2, q_b_width}),
                  "CPU default device fallback must record 0 packed dispatches for dense and packed weights");
        }
        {
            auto mla_unaligned = mla_cfg;
            mla_unaligned.index_head_dim = 64;
            auto w_unaligned = make_mla_weights(mla_unaligned, true, 8104);
            w_unaligned.indexer_wk = rand_fp8_lw(64, mla_unaligned.hidden_size, rng, 0.12f);
            auto w_unaligned_ref = w_unaligned;
            vf::bailing::pack_fp8_parts(
                w_unaligned.packed_qkv,
                std::array{&w_unaligned.q_a_proj, &w_unaligned.indexer_wk, &w_unaligned.kv_a_proj_with_mqa},
                false);
            check(w_unaligned.packed_qkv.out_dim == 0,
                  "Non-128-aligned indexer_wk must decline 3-way pack_fp8_parts");
            vf::bailing::pack_fp8_parts(
                w_unaligned.packed_qkv,
                std::array{&w_unaligned.q_a_proj, &w_unaligned.kv_a_proj_with_mqa},
                false);
            check(w_unaligned.packed_qkv.out_dim == mla_unaligned.mla_q_lora_rank + kv_a_width,
                  "2-way fallback must pack q_a_proj + kv_a_proj_with_mqa");
            Array x = rand_bf16({2, mla_unaligned.hidden_size}, rng, 0.25f);
            mx::eval(x);
            const uint64_t q3_0 = mla_packed_qkv3_dispatch_count();
            auto [qa, ik, kva] = ernie55_project_mla_qkv_ik(x, w_unaligned, mla_unaligned, true);
            auto [qa_ref, ik_ref, kva_ref] = ernie55_project_mla_qkv_ik(x, w_unaligned_ref, mla_unaligned, true);
            mx::eval({qa, ik, kva, qa_ref, ik_ref, kva_ref});
            check(mla_packed_qkv3_dispatch_count() == q3_0 &&
                  ik.shape() == mx::Shape({2, 64}) &&
                  bits_equal(qa, qa_ref) && bits_equal(ik, ik_ref) && bits_equal(kva, kva_ref),
                  "2-way fallback must record 0 packed_qkv3 dispatches and match unpacked at 0-ULP");
        }
    }

    std::cout << "[PASS] test_packed_hca_compressor_and_mla_indexer_0ulp\n";
}

void test_mla_absorb_rows_0ulp_and_guards() {
    std::mt19937 rng(9101);
    constexpr int nope = 192;
    constexpr int latent = 512;
    constexpr int vdim = 256;

    // 1. 0-ULP parity across R in {2..8, 11, 16, 24, 32} (both strided q_nope and contiguous o_lat),
    //    plus R=1 / R=33 / ENV=0 / PauseMlaAbsorbRowsDispatchCounter guards.
    {
        constexpr int heads = 8;
        Array w_uk = rand_f32({heads, nope, latent}, rng, 0.125f);
        Array w_uv_t = rand_f32({heads, latent, vdim}, rng, 0.125f);
        mx::eval({w_uk, w_uv_t});

        for (const int r : {2, 3, 4, 5, 6, 7, 8, 11, 16, 24, 32}) {
            Array q_full = rand_bf16({r, heads, nope + 64}, rng, 0.5f);
            Array q_nope = mx::slice(q_full, {0, 0, 0}, {r, heads, nope});
            Array o_lat = rand_bf16({r, heads, latent}, rng, 0.5f);
            mx::eval({q_full, q_nope, o_lat});
            check(!q_nope.flags().row_contiguous && q_nope.strides(2) == 1,
                  "q_nope must exercise strided direct BF16 load");

            const uint64_t uk0 = mla_absorb_rows_uk_dispatch_count();
            const uint64_t uv0 = mla_absorb_rows_uv_dispatch_count();
            Array got_uk = mla_absorb_matmul(q_nope, w_uk, true);
            Array got_uv = mla_absorb_matmul(o_lat, w_uv_t, true);
            mx::eval({got_uk, got_uv});
            check(mla_absorb_rows_uk_dispatch_count() == uk0 + 1u &&
                      mla_absorb_rows_uv_dispatch_count() == uv0 + 1u,
                  "mla_absorb_matmul must dispatch fused uk and uv for R=" + std::to_string(r));

            Array ref_uk(0.0f), ref_uv(0.0f);
            {
                ScopedEnv off("VESPERFORGE_ERNIE55_MLA_ABSORB_ROWS", "0");
                const uint64_t off0 = mla_absorb_rows_dispatch_count();
                ref_uk = mla_absorb_matmul(q_nope, w_uk, true);
                ref_uv = mla_absorb_matmul(o_lat, w_uv_t, true);
                mx::eval({ref_uk, ref_uv});
                check(mla_absorb_rows_dispatch_count() == off0,
                      "VESPERFORGE_ERNIE55_MLA_ABSORB_ROWS=0 must record 0 fused dispatches");
            }
            check(bits_equal(got_uk, ref_uk),
                  "mla_absorb_uk_rows 0-ULP mismatch R=" + std::to_string(r));
            check(bits_equal(got_uv, ref_uv),
                  "mla_absorb_uv_rows 0-ULP mismatch R=" + std::to_string(r));
        }

        for (const int skip_r : {1, 33}) {
            Array qn = rand_bf16({skip_r, heads, nope}, rng, 0.5f);
            Array ol = rand_bf16({skip_r, heads, latent}, rng, 0.5f);
            mx::eval({qn, ol});
            const uint64_t c0 = mla_absorb_rows_dispatch_count();
            check(!mla_absorb_uk_rows(qn, w_uk).has_value() &&
                      !mla_absorb_uv_rows(ol, w_uv_t).has_value(),
                  "R=" + std::to_string(skip_r) + " must decline fused mla_absorb_rows");
            check(mla_absorb_rows_dispatch_count() == c0,
                  "declined R must record +0 dispatches");
        }

        const uint64_t p0 = mla_absorb_rows_dispatch_count();
        {
            const PauseMlaAbsorbRowsDispatchCounter pause;
            Array qn = rand_bf16({4, heads, nope}, rng, 0.5f);
            Array ol = rand_bf16({4, heads, latent}, rng, 0.5f);
            mx::eval({qn, ol});
            auto ok = mla_absorb_uk_rows(qn, w_uk);
            auto ov = mla_absorb_uv_rows(ol, w_uv_t);
            check(ok.has_value() && ov.has_value(), "paused guard must still dispatch");
            mx::eval({*ok, *ov});
        }
        check(mla_absorb_rows_dispatch_count() == p0,
              "PauseMlaAbsorbRowsDispatchCounter must preserve dispatch count");

        // exact_lanes=false negative guard: must decline fused exact path (+0 dispatches).
        {
            Array qn = rand_bf16({8, heads, nope}, rng, 0.5f);
            Array ol = rand_bf16({8, heads, latent}, rng, 0.5f);
            mx::eval({qn, ol});
            const uint64_t ne0 = mla_absorb_rows_dispatch_count();
            Array out_uk = mla_absorb_matmul(qn, w_uk, false);
            Array out_uv = mla_absorb_matmul(ol, w_uv_t, false);
            mx::eval({out_uk, out_uv});
            check(mla_absorb_rows_dispatch_count() == ne0,
                  "exact_lanes=false must record +0 fused mla_absorb_rows dispatches");
            check(out_uk.shape() == mx::Shape({8, heads, latent}) &&
                      out_uv.shape() == mx::Shape({8, heads, vdim}),
                  "exact_lanes=false output shape mismatch");
        }

        // Unevaluated lazy slice, lazy transpose (dim 0<->1 and dim 1<->2), and non-adjacent strided slice.
        {
            constexpr int r = 6;
            Array q_base = rand_bf16({r * 2, heads * 2, nope + 64}, rng, 0.5f);
            Array ol_base = rand_bf16({heads, r, latent}, rng, 0.5f);
            Array q_last_base = rand_bf16({r, nope, heads}, rng, 0.5f);
            mx::eval({q_base, ol_base, q_last_base});

            Array lazy_slice_uk = mx::slice(q_base, {0, 0, 0}, {r, heads, nope});
            Array lazy_step_uk = mx::slice(q_base, {1, 1, 16}, {1 + r * 2, 1 + heads * 2, 16 + nope}, {2, 2, 1});
            Array lazy_tr01_uv = mx::transpose(ol_base, {1, 0, 2});
            Array lazy_tr12_uk = mx::transpose(q_last_base, {0, 2, 1});
            check(!lazy_slice_uk.is_available() && !lazy_step_uk.is_available() &&
                      !lazy_tr01_uv.is_available() && !lazy_tr12_uk.is_available(),
                  "lazy slice/transpose inputs must stay unevaluated before launch");

            const uint64_t c0 = mla_absorb_rows_dispatch_count();
            Array got_ls = mla_absorb_matmul(lazy_slice_uk, w_uk, true);
            Array got_step = mla_absorb_matmul(lazy_step_uk, w_uk, true);
            Array got_tr01 = mla_absorb_matmul(lazy_tr01_uv, w_uv_t, true);
            Array got_tr12 = mla_absorb_matmul(lazy_tr12_uk, w_uk, true);
            mx::eval({got_ls, got_step, got_tr01, got_tr12});
            check(mla_absorb_rows_dispatch_count() == c0 + 4u,
                  "lazy slice/transpose inputs must all dispatch fused mla_absorb_rows");

            Array ref_ls(0.0f), ref_step(0.0f), ref_tr01(0.0f), ref_tr12(0.0f);
            {
                ScopedEnv off("VESPERFORGE_ERNIE55_MLA_ABSORB_ROWS", "0");
                ref_ls = mla_absorb_matmul(lazy_slice_uk, w_uk, true);
                ref_step = mla_absorb_matmul(lazy_step_uk, w_uk, true);
                ref_tr01 = mla_absorb_matmul(lazy_tr01_uv, w_uv_t, true);
                ref_tr12 = mla_absorb_matmul(lazy_tr12_uk, w_uk, true);
                mx::eval({ref_ls, ref_step, ref_tr01, ref_tr12});
            }
            check(bits_equal(got_ls, ref_ls), "lazy slice uk 0-ULP mismatch");
            check(bits_equal(got_step, ref_step), "non-adjacent strided slice uk 0-ULP mismatch");
            check(bits_equal(got_tr01, ref_tr01), "lazy transpose(1,0,2) uv 0-ULP mismatch");
            check(bits_equal(got_tr12, ref_tr12), "lazy transpose(0,2,1) uk 0-ULP mismatch");
        }
    }

    // 2. True 1D flat 4-byte-offset slices (offset()==4u, uintptr_t%16u==4u) on both x and w.
    {
        constexpr int heads = 8;
        const int uk_elems = heads * nope * latent;
        const int uv_elems = heads * latent * vdim;
        Array w_uk_flat = rand_f32({uk_elems + 4}, rng, 0.125f);
        Array w_uv_flat = rand_f32({uv_elems + 4}, rng, 0.125f);
        mx::eval({w_uk_flat, w_uv_flat});
        Array w_uk_4b = mx::reshape(mx::slice(w_uk_flat, {1}, {1 + uk_elems}), {heads, nope, latent});
        Array w_uv_4b = mx::reshape(mx::slice(w_uv_flat, {1}, {1 + uv_elems}), {heads, latent, vdim});
        mx::eval({w_uk_4b, w_uv_4b});
        check(w_uk_4b.flags().row_contiguous && w_uk_4b.offset() == 4u &&
                  (reinterpret_cast<uintptr_t>(w_uk_4b.data<uint8_t>()) % 16u) == 4u,
              "w_uk_4b must be row_contiguous with offset()==4u and uintptr_t%16u==4u");
        check(w_uv_4b.flags().row_contiguous && w_uv_4b.offset() == 4u &&
                  (reinterpret_cast<uintptr_t>(w_uv_4b.data<uint8_t>()) % 16u) == 4u,
              "w_uv_4b must be row_contiguous with offset()==4u and uintptr_t%16u==4u");

        for (const int r : {4, 8, 11, 16}) {
            const int qn_elems = r * heads * nope;
            const int ol_elems = r * heads * latent;
            Array qn_flat = rand_bf16({qn_elems + 8}, rng, 0.5f);
            Array ol_flat = rand_bf16({ol_elems + 8}, rng, 0.5f);
            mx::eval({qn_flat, ol_flat});
            Array qn_4b = mx::reshape(mx::slice(qn_flat, {2}, {2 + qn_elems}), {r, heads, nope});
            Array ol_4b = mx::reshape(mx::slice(ol_flat, {2}, {2 + ol_elems}), {r, heads, latent});
            mx::eval({qn_4b, ol_4b});
            check(qn_4b.flags().row_contiguous && qn_4b.offset() == 4u &&
                      (reinterpret_cast<uintptr_t>(qn_4b.data<uint8_t>()) % 16u) == 4u,
                  "qn_4b must be row_contiguous with offset()==4u and uintptr_t%16u==4u");
            check(ol_4b.flags().row_contiguous && ol_4b.offset() == 4u &&
                      (reinterpret_cast<uintptr_t>(ol_4b.data<uint8_t>()) % 16u) == 4u,
                  "ol_4b must be row_contiguous with offset()==4u and uintptr_t%16u==4u");

            auto got_uk = mla_absorb_uk_rows(qn_4b, w_uk_4b);
            auto got_uv = mla_absorb_uv_rows(ol_4b, w_uv_4b);
            check(got_uk.has_value() && got_uv.has_value(), "4B-offset absorb must dispatch");
            mx::eval({*got_uk, *got_uv});

            Array ref_uk(0.0f), ref_uv(0.0f);
            {
                ScopedEnv off("VESPERFORGE_ERNIE55_MLA_ABSORB_ROWS", "0");
                ref_uk = mla_absorb_matmul(qn_4b, w_uk_4b, true);
                ref_uv = mla_absorb_matmul(ol_4b, w_uv_4b, true);
                mx::eval({ref_uk, ref_uv});
            }
            check(bits_equal(*got_uk, ref_uk), "4B-offset uk 0-ULP mismatch R=" + std::to_string(r));
            check(bits_equal(*got_uv, ref_uv), "4B-offset uv 0-ULP mismatch R=" + std::to_string(r));
        }
    }

    // 3. qNaN and +/-Inf row isolation across tiles, CPU negative guard, and dActive == 0 B.
    {
        constexpr int heads = 8;
        constexpr int r = 16;
        Array w_uk = rand_f32({heads, nope, latent}, rng, 0.125f);
        Array w_uv_t = rand_f32({heads, latent, vdim}, rng, 0.125f);
        mx::eval({w_uk, w_uv_t});

        std::vector<float> qn_host(static_cast<size_t>(r * heads * nope));
        std::vector<float> ol_host(static_cast<size_t>(r * heads * latent));
        for (size_t i = 0; i < qn_host.size(); ++i) {
            qn_host[i] = static_cast<float>(static_cast<int>(i % 29) - 14) * 0.04f;
        }
        for (size_t i = 0; i < ol_host.size(); ++i) {
            ol_host[i] = static_cast<float>(static_cast<int>(i % 31) - 15) * 0.04f;
        }
        for (int h = 0; h < heads; ++h) {
            qn_host[static_cast<size_t>((1 * heads + h) * nope)] = std::numeric_limits<float>::quiet_NaN();
            qn_host[static_cast<size_t>((2 * heads + h) * nope)] = std::numeric_limits<float>::infinity();
            qn_host[static_cast<size_t>((2 * heads + h) * nope + 1)] = -std::numeric_limits<float>::infinity();
            qn_host[static_cast<size_t>((9 * heads + h) * nope)] = std::numeric_limits<float>::quiet_NaN();
            ol_host[static_cast<size_t>((1 * heads + h) * latent)] = std::numeric_limits<float>::quiet_NaN();
            ol_host[static_cast<size_t>((2 * heads + h) * latent)] = std::numeric_limits<float>::infinity();
            ol_host[static_cast<size_t>((2 * heads + h) * latent + 1)] = -std::numeric_limits<float>::infinity();
            ol_host[static_cast<size_t>((9 * heads + h) * latent)] = std::numeric_limits<float>::quiet_NaN();
        }
        Array qn = mx::astype(Array(qn_host.data(), {r, heads, nope}, mx::float32), mx::bfloat16);
        Array ol = mx::astype(Array(ol_host.data(), {r, heads, latent}, mx::float32), mx::bfloat16);
        mx::eval({qn, ol});

        auto got_uk = mla_absorb_uk_rows(qn, w_uk);
        auto got_uv = mla_absorb_uv_rows(ol, w_uv_t);
        check(got_uk.has_value() && got_uv.has_value(), "qNaN/Inf absorb must dispatch");
        mx::eval({*got_uk, *got_uv});

        for (const int clean_r : {0, 3, 7, 8, 10, 15}) {
            Array got_uk_r = mx::slice(*got_uk, {clean_r, 0, 0}, {clean_r + 1, heads, latent});
            Array got_uv_r = mx::slice(*got_uv, {clean_r, 0, 0}, {clean_r + 1, heads, vdim});
            Array ref_uk_r = mla_absorb_matmul(
                mx::slice(qn, {clean_r, 0, 0}, {clean_r + 1, heads, nope}), w_uk, true);
            Array ref_uv_r = mla_absorb_matmul(
                mx::slice(ol, {clean_r, 0, 0}, {clean_r + 1, heads, latent}), w_uv_t, true);
            mx::eval({got_uk_r, got_uv_r, ref_uk_r, ref_uv_r});
            check(mx::all(mx::isfinite(got_uk_r)).item<bool>() &&
                      mx::all(mx::isfinite(got_uv_r)).item<bool>(),
                  "clean row must stay finite under qNaN/Inf siblings");
            check(bits_equal(got_uk_r, ref_uk_r) && bits_equal(got_uv_r, ref_uv_r),
                  "clean row must match singleton M=1 mla_absorb_matmul at 0-ULP");
        }

        {
            ScopedDevice cpu_guard(mx::Device::cpu);
            const uint64_t c0 = mla_absorb_rows_dispatch_count();
            check(!mla_absorb_uk_rows(qn, w_uk).has_value() &&
                      !mla_absorb_uv_rows(ol, w_uv_t).has_value(),
                  "CPU device must decline mla_absorb_uk/uv_rows");
            check(mla_absorb_rows_dispatch_count() == c0,
                  "CPU device must record +0 absorb dispatches");
        }

        mx::synchronize();
        const size_t active_before = mx::get_active_memory();
        {
            auto ok = mla_absorb_uk_rows(qn, w_uk);
            auto ov = mla_absorb_uv_rows(ol, w_uv_t);
            check(ok.has_value() && ov.has_value(), "active-memory check absorb must dispatch");
            mx::eval({*ok, *ov});
            mx::synchronize();
        }
        const size_t active_after = mx::get_active_memory();
        check(active_after == active_before,
              "mla_absorb_rows leaked active memory: delta=" +
                  std::to_string(static_cast<int64_t>(active_after) -
                                 static_cast<int64_t>(active_before)));
    }

    std::cout << "[PASS] test_mla_absorb_rows_0ulp_and_guards\n";
}

void test_vha_and_mla_absorb_lanes_0ulp_and_guards() {
    std::mt19937 rng(20261226);

    // 1. VHA lanes: true 4B 1D flat slice (offset()==4u && uintptr_t%16u==4u),
    //    W in {2,3,4}, heterogeneous rows, FUSE_ROPE in {false,true}, and ENV=0/CPU guards.
    {
        constexpr int h = 64;
        const Array yarn_freqs = detail::yarn_inv_freqs_gpu(64, 160000.0f, 65536, 16.0f, 32, 1);
        mx::eval(yarn_freqs);

        auto make_4b_slice_3d = [&](int r, int heads, int dim) -> Array {
            const size_t n = static_cast<size_t>(r) * static_cast<size_t>(heads) * static_cast<size_t>(dim);
            Array flat = rand_bf16({static_cast<int>(n + 4)}, rng);
            mx::eval(flat);
            Array sl = mx::reshape(mx::slice(flat, {2}, {static_cast<int>(n + 2)}), {r, heads, dim});
            mx::eval(sl);
            check(sl.flags().row_contiguous && sl.offset() == 4u &&
                      (reinterpret_cast<uintptr_t>(sl.data<uint8_t>()) % 16u) == 4u,
                  "vha_lanes 4B slice must be row_contiguous with offset()==4u and uintptr_t%16u==4u");
            return sl;
        };

        const std::vector<std::vector<int>> row_sets = {
            {1, 2},          // seq=3 < 8 (verifies padded pos_arr device binding with fuse_rope=true)
            {1, 1, 2},       // seq=4 < 8
            {1, 17},
            {1, 17, 64},
            {1, 17, 64, 256},
        };
        for (const auto& rc : row_sets) {
            for (const int d : {256, 512}) {
                const int rank = (d == 512) ? 16 : 8;
                Array u = rand_f32({h, rank}, rng, 0.125f);
                Array v = rand_f32({h, rank}, rng, 0.125f);
                mx::eval({u, v});
                std::vector<Array> lanes;
                int total_r = 0;
                for (int r : rc) {
                    lanes.push_back(make_4b_slice_3d(r, h, d));
                    total_r += r;
                }
                std::vector<int> pos(static_cast<size_t>(total_r));
                for (int i = 0; i < total_r; ++i) pos[static_cast<size_t>(i)] = 300 + i * 3;

                for (const bool fuse_rope : {false, true}) {
                    const uint64_t b0 = vha_lanes_dispatches;
                    Array got = fuse_rope
                        ? apply_vha_coalesced_opt_rope_lanes(
                              lanes, u, v, &yarn_freqs, &pos, d - 64, 64, true, true)
                        : apply_vha_coalesced_opt_rope_lanes(lanes, u, v);
                    mx::eval(got);
                    check(vha_lanes_dispatches == b0 + 1u,
                          "vha_lanes must dispatch for W=" + std::to_string(rc.size()));

                    Array ref(0.0f);
                    {
                        ScopedEnv off("VESPERFORGE_ERNIE55_VHA_LANES", "0");
                        const uint64_t off0 = vha_lanes_dispatches;
                        ref = fuse_rope
                            ? apply_vha_coalesced_opt_rope_lanes(
                                  lanes, u, v, &yarn_freqs, &pos, d - 64, 64, true, true)
                            : apply_vha_coalesced_opt_rope_lanes(lanes, u, v);
                        mx::eval(ref);
                        check(vha_lanes_dispatches == off0,
                              "VESPERFORGE_ERNIE55_VHA_LANES=0 must record +0 dispatches");
                    }
                    check(bits_equal(got, ref),
                          "vha_lanes 4B-slice 0-ULP mismatch W=" + std::to_string(rc.size()) +
                              " D=" + std::to_string(d) +
                              " rope=" + std::to_string(fuse_rope ? 1 : 0));
                }
            }
        }

        // Empty / W=1 / W=5 / CPU negative guards.
        {
            Array u = rand_f32({h, 16}, rng, 0.125f);
            Array v = rand_f32({h, 16}, rng, 0.125f);
            Array o1 = rand_bf16({4, h, 512}, rng);
            mx::eval({u, v, o1});
            const uint64_t b0 = vha_lanes_dispatches;
            mx::eval(apply_vha_coalesced_opt_rope_lanes({}, u, v));
            mx::eval(apply_vha_coalesced_opt_rope_lanes({o1}, u, v));
            mx::eval(apply_vha_coalesced_opt_rope_lanes({o1, o1, o1, o1, o1}, u, v));
            check(vha_lanes_dispatches == b0, "W in {0,1,5} must not dispatch vha_lanes");
            {
                ScopedDevice cpu_guard(mx::Device::cpu);
                Array got_cpu = apply_vha_coalesced_opt_rope_lanes({o1, o1}, u, v);
                mx::eval(got_cpu);
                check(vha_lanes_dispatches == b0, "CPU device must record +0 vha_lanes dispatches");
            }
            {
                const PauseVhaLanesDispatchCounter pause;
                const std::vector<int> pos8(8, 7);
                Array pw = apply_vha_coalesced_opt_rope_lanes(
                    {o1, o1}, u, v, &yarn_freqs, &pos8, 448, 64, true, true);
                mx::eval(pw);
                check(vha_lanes_dispatches == b0,
                      "PauseVhaLanesDispatchCounter must preserve vha_lanes_dispatches");
            }
            {
                Array post = apply_vha_coalesced_opt_rope_lanes({o1, o1}, u, v);
                mx::eval(post);
                check(vha_lanes_dispatches == b0 + 1u,
                      "vha_lanes_dispatches must resume incrementing after PauseVhaLanesDispatchCounter");
            }
        }

        // Cross-lane qNaN / +/-Inf / -0.0f / subnormal physical isolation.
        {
            Array u = rand_f32({h, 16}, rng, 0.125f);
            Array v = rand_f32({h, 16}, rng, 0.125f);
            mx::eval({u, v});
            std::vector<Array> lanes;
            for (int l = 0; l < 4; ++l) {
                if (l == 1) {
                    std::vector<float> bad(static_cast<size_t>(4 * h * 512), 0.0f);
                    for (int hh = 0; hh < h; ++hh) {
                        bad[static_cast<size_t>((0 * h + hh) * 512 + 0)] = std::numeric_limits<float>::quiet_NaN();
                        bad[static_cast<size_t>((1 * h + hh) * 512 + 0)] = std::numeric_limits<float>::infinity();
                        bad[static_cast<size_t>((2 * h + hh) * 512 + 0)] = -std::numeric_limits<float>::infinity();
                        bad[static_cast<size_t>((3 * h + hh) * 512 + 0)] = -0.0f;
                        bad[static_cast<size_t>((3 * h + hh) * 512 + 1)] = 1e-40f;
                    }
                    lanes.push_back(mx::astype(Array(bad.data(), {4, h, 512}, mx::float32), mx::bfloat16));
                } else {
                    lanes.push_back(rand_bf16({4, h, 512}, rng));
                }
                mx::eval(lanes.back());
            }
            std::vector<int> pos(16);
            for (int i = 0; i < 16; ++i) pos[static_cast<size_t>(i)] = 500 + i;
            Array got = apply_vha_coalesced_opt_rope_lanes(
                lanes, u, v, &yarn_freqs, &pos, 448, 64, true, true);
            mx::eval(got);
            for (const int clean_l : {0, 2, 3}) {
                Array got_l = mx::slice(got, {clean_l * 4, 0, 0}, {(clean_l + 1) * 4, h, 512});
                std::vector<int> pos_l(pos.begin() + clean_l * 4, pos.begin() + (clean_l + 1) * 4);
                Array ref_l = apply_vha_coalesced_opt_rope(
                    lanes[static_cast<size_t>(clean_l)], u, v, &yarn_freqs, &pos_l, 448, 64, true, true);
                mx::eval({got_l, ref_l});
                check(mx::all(mx::isfinite(got_l)).item<bool>(),
                      "vha_lanes clean lane must stay finite under Lane 1 qNaN/Inf");
                check(bits_equal(got_l, ref_l),
                      "vha_lanes clean lane must match singleton at 0-ULP");
            }
        }

        // Peak memory hard assertion: 4x256 ([1024, 64, 512], R=16) must save >= 56 MiB.
        {
            std::vector<Array> lanes;
            for (int i = 0; i < 4; ++i) {
                lanes.push_back(rand_bf16({256, h, 512}, rng));
                mx::eval(lanes.back());
            }
            Array u = rand_f32({h, 16}, rng, 0.125f);
            Array v = rand_f32({h, 16}, rng, 0.125f);
            std::vector<int> pos(1024);
            for (int i = 0; i < 1024; ++i) pos[static_cast<size_t>(i)] = 1000 + i;
            mx::eval({u, v});
            mx::synchronize();

            // Warmup PSO compilation before peak measurement.
            {
                Array w1 = apply_vha_coalesced_opt_rope_lanes(
                    lanes, u, v, &yarn_freqs, &pos, 448, 64, true, true);
                mx::eval(w1);
                ScopedEnv off("VESPERFORGE_ERNIE55_VHA_LANES", "0");
                Array w0 = apply_vha_coalesced_opt_rope_lanes(
                    lanes, u, v, &yarn_freqs, &pos, 448, 64, true, true);
                mx::eval(w0);
            }
            mx::synchronize();
            mx::clear_cache();

            const size_t active_before = mx::get_active_memory();
            mx::reset_peak_memory();
            {
                ScopedEnv off("VESPERFORGE_ERNIE55_VHA_LANES", "0");
                Array out_off = apply_vha_coalesced_opt_rope_lanes(
                    lanes, u, v, &yarn_freqs, &pos, 448, 64, true, true);
                mx::eval(out_off);
                mx::synchronize();
            }
            const size_t peak_off = mx::get_peak_memory();

            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            {
                Array out_on = apply_vha_coalesced_opt_rope_lanes(
                    lanes, u, v, &yarn_freqs, &pos, 448, 64, true, true);
                mx::eval(out_on);
                mx::synchronize();
            }
            const size_t peak_on = mx::get_peak_memory();
            const size_t active_after = mx::get_active_memory();
            check(peak_on + (56u << 20) <= peak_off,
                  "vha_lanes 4x256 must save >= 56 MiB peak: on=" + std::to_string(peak_on) +
                      " off=" + std::to_string(peak_off));
            check(active_after == active_before,
                  "vha_lanes leaked active memory: delta=" +
                      std::to_string(static_cast<int64_t>(active_after) -
                                     static_cast<int64_t>(active_before)));
        }
    }

    // 2. MLA absorb UV lanes: true 4B 1D slice, lazy/strided inputs, W in {2,3,4},
    //    HAS_TAIL in {false,true}, Lane 1 qNaN/Inf/-0.0/subnormal isolation,
    //    PauseMlaAbsorbRowsDispatchCounter, ENV=0, CPU guard, and dActive == 0 B.
    {
        constexpr int heads = 8;
        constexpr int latent = 512;
        constexpr int vdim = 256;
        Array w_uv_t = rand_f32({heads, latent, vdim}, rng, 0.125f);
        mx::eval(w_uv_t);

        auto make_4b_slice_mla = [&](int r) -> Array {
            const size_t n = static_cast<size_t>(r) * static_cast<size_t>(heads) * static_cast<size_t>(latent);
            Array flat = rand_bf16({static_cast<int>(n + 4)}, rng);
            mx::eval(flat);
            Array sl = mx::reshape(mx::slice(flat, {2}, {static_cast<int>(n + 2)}), {r, heads, latent});
            mx::eval(sl);
            check(sl.flags().row_contiguous && sl.offset() == 4u &&
                      (reinterpret_cast<uintptr_t>(sl.data<uint8_t>()) % 16u) == 4u,
                  "mla_absorb_uv_rows_lanes 4B slice must have offset()==4u and uintptr_t%16u==4u");
            return sl;
        };

        const std::vector<std::vector<int>> mla_row_sets = {
            {1, 3},          // W=2, R=4 (HAS_TAIL=false)
            {2, 2, 2, 2},    // W=4, R=8 (HAS_TAIL=false)
            {1, 2, 3, 5},    // W=4, R=11 (HAS_TAIL=true)
            {1, 4, 7},       // W=3, R=12 (HAS_TAIL=true)
            {4, 4, 4, 4},    // W=4, R=16 (HAS_TAIL=false)
            {3, 6, 8, 10},   // W=4, R=27 (HAS_TAIL=true)
            {8, 8, 8, 8},    // W=4, R=32 (HAS_TAIL=false)
        };
        for (const auto& rc : mla_row_sets) {
            std::vector<Array> lanes;
            for (int r : rc) lanes.push_back(make_4b_slice_mla(r));

            const uint64_t uv_l0 = mla_absorb_rows_uv_lanes_dispatch_count();
            auto got = mla_absorb_uv_rows_lanes(lanes, w_uv_t);
            check(got.has_value(), "mla_absorb_uv_rows_lanes must dispatch");
            check(mla_absorb_rows_uv_lanes_dispatch_count() == uv_l0 + 1u,
                  "mla_absorb_uv_rows_lanes dispatch counter must increment by 1");
            mx::eval(*got);

            Array ref(0.0f);
            {
                ScopedEnv off("VESPERFORGE_ERNIE55_MLA_ABSORB_ROWS_LANES", "0");
                const uint64_t off0 = mla_absorb_rows_uv_lanes_dispatch_count();
                check(!mla_absorb_uv_rows_lanes(lanes, w_uv_t).has_value(),
                      "ENV=0 must decline mla_absorb_uv_rows_lanes");
                check(mla_absorb_rows_uv_lanes_dispatch_count() == off0,
                      "ENV=0 must record +0 mla_absorb_uv_rows_lanes dispatches");
                ref = mla_absorb_matmul(mx::concatenate(lanes, 0), w_uv_t, true);
                mx::eval(ref);
            }
            check(bits_equal(*got, ref), "mla_absorb_uv_rows_lanes 4B-slice 0-ULP mismatch");
        }

        // Lazy non-contiguous slice + transposed lane inputs.
        {
            Array big = rand_bf16({6, heads + 2, latent}, rng);
            Array t_src = rand_bf16({heads, 3, latent}, rng);
            mx::eval({big, t_src});
            Array sl0 = mx::slice(big, {1, 1, 0}, {3, heads + 1, latent});  // lazy non-contiguous slice
            Array tr1 = mx::transpose(t_src, {1, 0, 2});                    // transposed stride
            auto got = mla_absorb_uv_rows_lanes({sl0, tr1}, w_uv_t);
            check(got.has_value(), "lazy slice/transpose must dispatch mla_absorb_uv_rows_lanes");
            Array ref = mla_absorb_matmul(mx::concatenate({sl0, tr1}, 0), w_uv_t, true);
            mx::eval({*got, ref});
            check(bits_equal(*got, ref), "lazy slice/transpose mla_absorb_uv_rows_lanes 0-ULP mismatch");
        }

        // PauseMlaAbsorbRowsDispatchCounter, decline guards (W=1/5, R>32), ENV=0, CPU.
        {
            Array l1 = rand_bf16({2, heads, latent}, rng);
            Array l9 = rand_bf16({9, heads, latent}, rng);
            mx::eval({l1, l9});
            const uint64_t p0 = mla_absorb_rows_dispatch_count();
            {
                const PauseMlaAbsorbRowsDispatchCounter pause;
                auto g = mla_absorb_uv_rows_lanes({l1, l1}, w_uv_t);
                check(g.has_value(), "paused mla_absorb_uv_rows_lanes must still run");
                mx::eval(*g);
            }
            check(mla_absorb_rows_dispatch_count() == p0,
                  "PauseMlaAbsorbRowsDispatchCounter must preserve lanes dispatch count");

            check(!mla_absorb_uv_rows_lanes({l1}, w_uv_t).has_value() &&
                      !mla_absorb_uv_rows_lanes({l1, l1, l1, l1, l1}, w_uv_t).has_value() &&
                      !mla_absorb_uv_rows_lanes({l9, l9, l9, l9}, w_uv_t).has_value(),
                  "W in {1,5} and total_rows=36 must decline mla_absorb_uv_rows_lanes");
            {
                ScopedEnv off("VESPERFORGE_ERNIE55_MLA_ABSORB_ROWS", "0");
                check(!mla_absorb_uv_rows_lanes({l1, l1}, w_uv_t).has_value(),
                      "VESPERFORGE_ERNIE55_MLA_ABSORB_ROWS=0 must decline lanes");
            }
            {
                ScopedDevice cpu_guard(mx::Device::cpu);
                check(!mla_absorb_uv_rows_lanes({l1, l1}, w_uv_t).has_value(),
                      "CPU device must decline mla_absorb_uv_rows_lanes");
            }
            check(mla_absorb_rows_dispatch_count() == p0,
                  "negative guards must record +0 mla_absorb_rows dispatches");
        }

        // Cross-lane qNaN / +/-Inf / -0.0f / subnormal isolation + dActive == 0 B.
        {
            std::vector<Array> lanes;
            for (int l = 0; l < 4; ++l) {
                if (l == 1) {
                    std::vector<float> bad(static_cast<size_t>(3 * heads * latent), 0.0f);
                    for (int hh = 0; hh < heads; ++hh) {
                        bad[static_cast<size_t>((0 * heads + hh) * latent + 0)] = std::numeric_limits<float>::quiet_NaN();
                        bad[static_cast<size_t>((1 * heads + hh) * latent + 0)] = std::numeric_limits<float>::infinity();
                        bad[static_cast<size_t>((1 * heads + hh) * latent + 1)] = -std::numeric_limits<float>::infinity();
                        bad[static_cast<size_t>((2 * heads + hh) * latent + 0)] = -0.0f;
                        bad[static_cast<size_t>((2 * heads + hh) * latent + 1)] = 1e-40f;
                    }
                    lanes.push_back(mx::astype(Array(bad.data(), {3, heads, latent}, mx::float32), mx::bfloat16));
                } else {
                    lanes.push_back(rand_bf16({3, heads, latent}, rng));
                }
                mx::eval(lanes.back());
            }
            mx::synchronize();
            const size_t active_before = mx::get_active_memory();
            {
                auto got = mla_absorb_uv_rows_lanes(lanes, w_uv_t);
                check(got.has_value(), "qNaN/Inf mla_absorb_uv_rows_lanes must dispatch");
                mx::eval(*got);
                for (const int clean_l : {0, 2, 3}) {
                    Array got_l = mx::slice(*got, {clean_l * 3, 0, 0}, {(clean_l + 1) * 3, heads, vdim});
                    Array ref_l = mla_absorb_matmul(lanes[static_cast<size_t>(clean_l)], w_uv_t, true);
                    mx::eval({got_l, ref_l});
                    check(mx::all(mx::isfinite(got_l)).item<bool>(),
                          "mla_absorb_uv_rows_lanes clean lane must stay finite under Lane 1 qNaN/Inf");
                    check(bits_equal(got_l, ref_l),
                          "mla_absorb_uv_rows_lanes clean lane must match singleton at 0-ULP");
                }
                mx::synchronize();
            }
            const size_t active_after = mx::get_active_memory();
            check(active_after == active_before,
                  "mla_absorb_uv_rows_lanes leaked active memory: delta=" +
                      std::to_string(static_cast<int64_t>(active_after) -
                                     static_cast<int64_t>(active_before)));
        }
    }

    // 3. Production cohort entry points: hca_forward_cohort (!can_merge via prefer_nax_prefill)
    //    and mla_dsa_forward_cohort (exact_lanes=true).
    {
        // HCA cohort with H=64, D=512, exact_lanes=false, rc >= 16 -> triggers vha_lanes.
        Ernie55AttnConfig hcfg = Ernie55AttnConfig::mini_synthetic();
        hcfg.num_attention_heads = 64;
        hcfg.head_dim = 512;
        hcfg.qk_nope_head_dim = 448;
        hcfg.qk_rope_head_dim = 64;
        hcfg.v_head_dim = 512;
        hcfg.o_groups = 8;
        hcfg.o_lora_rank = 64;
        hcfg.q_lora_rank = 64;
        hcfg.hidden_size = 128;
        hcfg.vha_rank = 8;
        auto wh = make_hca_weights(hcfg, false, 9401);

        const std::vector<int> sp = {0, 0, 0, 0};
        const std::vector<int> rc = {16, 20, 18, 22};
        Array x = rand_bf16({76, hcfg.hidden_size}, rng);
        mx::eval(x);

        std::vector<Ernie55HcaState> st_on(4, Ernie55HcaState(hcfg));
        std::vector<Ernie55HcaState> st_off(4, Ernie55HcaState(hcfg));
        std::vector<Ernie55HcaState*> p_on = {&st_on[0], &st_on[1], &st_on[2], &st_on[3]};
        std::vector<Ernie55HcaState*> p_off = {&st_off[0], &st_off[1], &st_off[2], &st_off[3]};

        const uint64_t vh0 = vha_lanes_dispatches;
        Array out_on = hca_forward_cohort(hcfg, wh, p_on, x, sp, rc, false);
        mx::eval(out_on);
        if (mx::metal::is_nax_available()) {
            check(vha_lanes_dispatches == vh0 + 1u,
                  "production hca_forward_cohort (prefer_nax_prefill) must dispatch vha_lanes");
        }
        Array out_off(0.0f);
        {
            ScopedEnv off("VESPERFORGE_ERNIE55_VHA_LANES", "0");
            const uint64_t vh_off0 = vha_lanes_dispatches;
            out_off = hca_forward_cohort(hcfg, wh, p_off, x, sp, rc, false);
            mx::eval(out_off);
            check(vha_lanes_dispatches == vh_off0,
                  "VESPERFORGE_ERNIE55_VHA_LANES=0 in hca_forward_cohort must record +0");
        }
        check(bits_equal(out_on, out_off),
              "production hca_forward_cohort vha_lanes must match ENV=0 at 0-ULP");
    }

    {
        // MLA-DSA cohort with exact_lanes=true, W=4, total_rows=11 -> triggers mla_absorb_uv_rows_lanes.
        Ernie55AttnConfig mcfg = Ernie55AttnConfig::mini_synthetic();
        mcfg.mla_num_attention_heads = 8;
        mcfg.mla_q_lora_rank = 64;
        mcfg.mla_kv_lora_rank = 512;
        mcfg.mla_qk_nope_head_dim = 192;
        mcfg.mla_qk_rope_head_dim = 64;
        mcfg.mla_v_head_dim = 256;
        mcfg.hidden_size = 128;
        mcfg.vha_rank = 4;
        auto wm = make_mla_weights(mcfg, false, 9402);

        const std::vector<int> sp = {0, 0, 0, 0};
        const std::vector<int> rc = {2, 3, 2, 4};
        Array x = rand_bf16({11, mcfg.hidden_size}, rng);
        mx::eval(x);

        std::vector<Ernie55MlaDsaState> st_on(4, Ernie55MlaDsaState(mcfg));
        std::vector<Ernie55MlaDsaState> st_off(4, Ernie55MlaDsaState(mcfg));
        std::vector<Ernie55MlaDsaState*> p_on = {&st_on[0], &st_on[1], &st_on[2], &st_on[3]};
        std::vector<Ernie55MlaDsaState*> p_off = {&st_off[0], &st_off[1], &st_off[2], &st_off[3]};

        const uint64_t ml0 = mla_absorb_rows_uv_lanes_dispatch_count();
        Array out_on = mla_dsa_forward_cohort(mcfg, wm, p_on, x, sp, rc, true);
        mx::eval(out_on);
        check(mla_absorb_rows_uv_lanes_dispatch_count() == ml0 + 1u,
              "production mla_dsa_forward_cohort must dispatch mla_absorb_uv_rows_lanes");

        Array out_off(0.0f);
        {
            ScopedEnv off("VESPERFORGE_ERNIE55_MLA_ABSORB_ROWS_LANES", "0");
            const uint64_t ml_off0 = mla_absorb_rows_uv_lanes_dispatch_count();
            out_off = mla_dsa_forward_cohort(mcfg, wm, p_off, x, sp, rc, true);
            mx::eval(out_off);
            check(mla_absorb_rows_uv_lanes_dispatch_count() == ml_off0,
                  "ENV=0 in mla_dsa_forward_cohort must record +0 lanes dispatches");
        }
        check(bits_equal(out_on, out_off),
              "production mla_dsa_forward_cohort mla_absorb_uv_rows_lanes must match ENV=0 at 0-ULP");
    }

    std::cout << "[PASS] test_vha_and_mla_absorb_lanes_0ulp_and_guards\n";
}

void test_vha_head_major_and_mla_prefill_uv_lanes() {
    std::mt19937 rng(20261226);
    constexpr int h = 64;
    const Array yarn_freqs = detail::yarn_inv_freqs_gpu(64, 160000.0f, 65536, 16.0f, 32, 1);
    mx::eval(yarn_freqs);

    auto make_4b_slice_hm = [&](int heads, int r, int dim) -> Array {
        const size_t n = static_cast<size_t>(heads) * static_cast<size_t>(r) * static_cast<size_t>(dim);
        Array flat = rand_bf16({static_cast<int>(n + 4)}, rng);
        mx::eval(flat);
        Array sl = mx::reshape(mx::slice(flat, {2}, {static_cast<int>(n + 2)}), {heads, r, dim});
        mx::eval(sl);
        check(sl.flags().row_contiguous && sl.offset() == 4u &&
                  (reinterpret_cast<uintptr_t>(sl.data<uint8_t>()) % 16u) == 4u,
              "vha head_major 4B slice must be row_contiguous with offset()==4u and uintptr_t%16u==4u");
        return sl;
    };

    // 1. Single-lane apply_vha_coalesced_opt_rope(head_major=true) with 4B slices and seq < 8.
    for (const int seq : {1, 3, 17, 64}) {
        for (const int d : {256, 512}) {
            const int rank = (d == 512) ? 16 : 8;
            Array u = rand_f32({h, rank}, rng, 0.125f);
            Array v = rand_f32({h, rank}, rng, 0.125f);
            Array o_hm = make_4b_slice_hm(h, seq, d);
            Array o_tm = mx::contiguous(mx::transpose(o_hm, {1, 0, 2}));
            mx::eval({u, v, o_tm});
            std::vector<int> pos(static_cast<size_t>(seq));
            for (int i = 0; i < seq; ++i) pos[static_cast<size_t>(i)] = 200 + i * 5;

            for (const bool fuse_rope : {false, true}) {
                Array got = fuse_rope
                    ? apply_vha_coalesced_opt_rope(o_hm, u, v, &yarn_freqs, &pos, d - 64, 64, true, true, true)
                    : apply_vha_coalesced_opt_rope(o_hm, u, v, nullptr, nullptr, 0, 0, true, true, true);
                Array ref = fuse_rope
                    ? apply_vha_coalesced_opt_rope(o_tm, u, v, &yarn_freqs, &pos, d - 64, 64, true, true, false)
                    : apply_vha_coalesced_opt_rope(o_tm, u, v, nullptr, nullptr, 0, 0, true, true, false);
                mx::eval({got, ref});
                check(bits_equal(got, ref),
                      "vha single head_major 4B-slice 0-ULP mismatch seq=" + std::to_string(seq) +
                          " D=" + std::to_string(d) + " rope=" + std::to_string(fuse_rope ? 1 : 0));
            }
        }
    }

    // 2. Multi-lane apply_vha_coalesced_opt_rope_lanes(head_major=true) with 4B slices + ENV=0.
    const std::vector<std::vector<int>> row_sets = {
        {1, 2},
        {1, 1, 2},
        {1, 17},
        {1, 17, 64},
        {1, 17, 64, 256},
    };
    for (const auto& rc : row_sets) {
        for (const int d : {256, 512}) {
            const int rank = (d == 512) ? 16 : 8;
            Array u = rand_f32({h, rank}, rng, 0.125f);
            Array v = rand_f32({h, rank}, rng, 0.125f);
            mx::eval({u, v});
            std::vector<Array> lanes_hm;
            std::vector<Array> lanes_tm;
            int total_r = 0;
            for (int r : rc) {
                Array sl = make_4b_slice_hm(h, r, d);
                lanes_hm.push_back(sl);
                lanes_tm.push_back(mx::contiguous(mx::transpose(sl, {1, 0, 2})));
                total_r += r;
            }
            mx::eval(lanes_tm);
            std::vector<int> pos(static_cast<size_t>(total_r));
            for (int i = 0; i < total_r; ++i) pos[static_cast<size_t>(i)] = 350 + i * 3;

            for (const bool fuse_rope : {false, true}) {
                const uint64_t b0 = vha_lanes_dispatches;
                Array got = fuse_rope
                    ? apply_vha_coalesced_opt_rope_lanes(
                          lanes_hm, u, v, &yarn_freqs, &pos, d - 64, 64, true, true, true)
                    : apply_vha_coalesced_opt_rope_lanes(
                          lanes_hm, u, v, nullptr, nullptr, 0, 0, true, true, true);
                mx::eval(got);
                check(vha_lanes_dispatches == b0 + 1u,
                      "vha_lanes head_major must dispatch for W=" + std::to_string(rc.size()));

                Array ref_tm = fuse_rope
                    ? apply_vha_coalesced_opt_rope_lanes(
                          lanes_tm, u, v, &yarn_freqs, &pos, d - 64, 64, true, true, false)
                    : apply_vha_coalesced_opt_rope_lanes(
                          lanes_tm, u, v, nullptr, nullptr, 0, 0, true, true, false);
                mx::eval(ref_tm);
                check(bits_equal(got, ref_tm),
                      "vha_lanes head_major must match token_major at 0-ULP W=" +
                          std::to_string(rc.size()) + " D=" + std::to_string(d));

                Array ref_off(0.0f);
                {
                    ScopedEnv off("VESPERFORGE_ERNIE55_VHA_LANES", "0");
                    const uint64_t off0 = vha_lanes_dispatches;
                    ref_off = fuse_rope
                        ? apply_vha_coalesced_opt_rope_lanes(
                              lanes_hm, u, v, &yarn_freqs, &pos, d - 64, 64, true, true, true)
                        : apply_vha_coalesced_opt_rope_lanes(
                              lanes_hm, u, v, nullptr, nullptr, 0, 0, true, true, true);
                    mx::eval(ref_off);
                    check(vha_lanes_dispatches == off0,
                          "VESPERFORGE_ERNIE55_VHA_LANES=0 head_major must record +0 dispatches");
                }
                check(bits_equal(got, ref_off),
                      "vha_lanes head_major must match ENV=0 at 0-ULP");
            }
        }
    }

    // 3. Cross-lane qNaN / +/-Inf / -0.0f / subnormal isolation under head_major=true.
    {
        Array u = rand_f32({h, 8}, rng, 0.125f);
        Array v = rand_f32({h, 8}, rng, 0.125f);
        mx::eval({u, v});
        std::vector<Array> lanes_hm;
        for (int l = 0; l < 4; ++l) {
            if (l == 1) {
                std::vector<float> bad(static_cast<size_t>(h * 4 * 256), 0.0f);
                for (int hh = 0; hh < h; ++hh) {
                    bad[static_cast<size_t>((hh * 4 + 0) * 256 + 0)] = std::numeric_limits<float>::quiet_NaN();
                    bad[static_cast<size_t>((hh * 4 + 1) * 256 + 0)] = std::numeric_limits<float>::infinity();
                    bad[static_cast<size_t>((hh * 4 + 2) * 256 + 0)] = -std::numeric_limits<float>::infinity();
                    bad[static_cast<size_t>((hh * 4 + 3) * 256 + 0)] = -0.0f;
                    bad[static_cast<size_t>((hh * 4 + 3) * 256 + 1)] = 1e-40f;
                }
                lanes_hm.push_back(mx::astype(Array(bad.data(), {h, 4, 256}, mx::float32), mx::bfloat16));
            } else {
                lanes_hm.push_back(rand_bf16({h, 4, 256}, rng));
            }
            mx::eval(lanes_hm.back());
        }
        Array got = apply_vha_coalesced_opt_rope_lanes(
            lanes_hm, u, v, nullptr, nullptr, 0, 0, true, true, true);
        mx::eval(got);
        for (const int clean_l : {0, 2, 3}) {
            Array got_l = mx::slice(got, {clean_l * 4, 0, 0}, {(clean_l + 1) * 4, h, 256});
            Array ref_l = apply_vha_coalesced_opt_rope(
                lanes_hm[static_cast<size_t>(clean_l)], u, v, nullptr, nullptr, 0, 0, true, true, true);
            mx::eval({got_l, ref_l});
            check(mx::all(mx::isfinite(got_l)).item<bool>(),
                  "vha_lanes head_major clean lane must stay finite under Lane 1 qNaN/Inf");
            check(bits_equal(got_l, ref_l),
                  "vha_lanes head_major clean lane must match singleton at 0-ULP");
        }
    }

    // 4. CPU fallback and empty/W=1/W=5 guards under head_major=true.
    {
        Array u = rand_f32({h, 8}, rng, 0.125f);
        Array v = rand_f32({h, 8}, rng, 0.125f);
        Array o1 = rand_bf16({h, 4, 256}, rng);
        Array o_empty = mx::zeros({h, 0, 256}, mx::bfloat16);
        mx::eval({u, v, o1, o_empty});
        Array empty_out = apply_vha_coalesced_opt_rope(
            o_empty, u, v, nullptr, nullptr, 0, 0, true, true, true);
        check(empty_out.shape() == mx::Shape{0, h, 256},
              "empty head_major VHA must preserve [0, H, D] shape");
        const uint64_t b0 = vha_lanes_dispatches;
        mx::eval(apply_vha_coalesced_opt_rope_lanes(
            {o1}, u, v, nullptr, nullptr, 0, 0, true, true, true));
        mx::eval(apply_vha_coalesced_opt_rope_lanes(
            {o1, o1, o1, o1, o1}, u, v, nullptr, nullptr, 0, 0, true, true, true));
        check(vha_lanes_dispatches == b0, "head_major W in {1,5} must not dispatch vha_lanes");
        {
            ScopedDevice cpu_guard(mx::Device::cpu);
            Array cpu_out = apply_vha_coalesced_opt_rope_lanes(
                {o1, o1}, u, v, nullptr, nullptr, 0, 0, true, true, true);
            mx::eval(cpu_out);
            check(vha_lanes_dispatches == b0, "CPU head_major must record +0 vha_lanes dispatches");
            check(cpu_out.shape() == mx::Shape{8, h, 256}, "CPU head_major shape mismatch");
        }
    }

    // 5. Private stream probe + real production mla_dsa_forward_cohort (exact_lanes=false).
    {
        check(mla_absorb_detail::qualified_uv_head_major_lanes(),
              "qualified_uv_head_major_lanes probe must pass on Metal GPU");
        Ernie55AttnConfig mcfg = Ernie55AttnConfig::mini_synthetic();
        mcfg.mla_num_attention_heads = 64;
        mcfg.mla_q_lora_rank = 64;
        mcfg.mla_kv_lora_rank = 512;
        mcfg.mla_qk_nope_head_dim = 192;
        mcfg.mla_qk_rope_head_dim = 64;
        mcfg.mla_v_head_dim = 256;
        mcfg.hidden_size = 128;
        mcfg.vha_rank = 8;
        auto wm = make_mla_weights(mcfg, false, 9501);

        // W=4 heterogeneous rc >= 32 -> dispatches vha_lanes head_major at 0-ULP.
        {
            const std::vector<int> sp = {0, 0, 0, 0};
            const std::vector<int> rc = {32, 33, 48, 64};
            Array x = rand_bf16({177, mcfg.hidden_size}, rng);
            mx::eval(x);
            std::vector<Ernie55MlaDsaState> st_on(4, Ernie55MlaDsaState(mcfg));
            std::vector<Ernie55MlaDsaState> st_off(4, Ernie55MlaDsaState(mcfg));
            std::vector<Ernie55MlaDsaState*> p_on = {&st_on[0], &st_on[1], &st_on[2], &st_on[3]};
            std::vector<Ernie55MlaDsaState*> p_off = {&st_off[0], &st_off[1], &st_off[2], &st_off[3]};

            const uint64_t vh0 = vha_lanes_dispatches;
            Array out_on = mla_dsa_forward_cohort(mcfg, wm, p_on, x, sp, rc, false);
            mx::eval(out_on);
            check(vha_lanes_dispatches == vh0 + 1u,
                  "production mla_dsa_forward_cohort (!exact_lanes, W=4, rc>=32) must dispatch vha_lanes");

            Array out_off(0.0f);
            {
                ScopedEnv off("VESPERFORGE_ERNIE55_VHA_LANES", "0");
                const uint64_t vh_off0 = vha_lanes_dispatches;
                out_off = mla_dsa_forward_cohort(mcfg, wm, p_off, x, sp, rc, false);
                mx::eval(out_off);
                check(vha_lanes_dispatches == vh_off0,
                      "ENV=0 in mla_dsa_forward_cohort (!exact_lanes) must record +0 vha_lanes dispatches");
            }
            check(bits_equal(out_on, out_off),
                  "production mla_dsa_forward_cohort (!exact_lanes, W=4) head_major must match ENV=0 at 0-ULP");
        }

        // W=1 prefill (rc=32) -> head_major single-lane 0-ULP.
        {
            const std::vector<int> sp = {0};
            const std::vector<int> rc = {32};
            Array x = rand_bf16({32, mcfg.hidden_size}, rng);
            mx::eval(x);
            Ernie55MlaDsaState st_on(mcfg), st_off(mcfg);
            Array out_on = mla_dsa_forward_cohort(mcfg, wm, {&st_on}, x, sp, rc, false);
            mx::eval(out_on);
            Array out_off(0.0f);
            {
                ScopedEnv off("VESPERFORGE_ERNIE55_VHA_LANES", "0");
                out_off = mla_dsa_forward_cohort(mcfg, wm, {&st_off}, x, sp, rc, false);
                mx::eval(out_off);
            }
            check(bits_equal(out_on, out_off),
                  "production mla_dsa_forward_cohort (!exact_lanes, W=1) head_major must match ENV=0 at 0-ULP");
        }

        // Tail cohort with a lane < 32 (rc={16, 32}) -> falls back without vha_lanes dispatch, 0-ULP.
        {
            const std::vector<int> sp = {0, 0};
            const std::vector<int> rc = {16, 32};
            Array x = rand_bf16({48, mcfg.hidden_size}, rng);
            mx::eval(x);
            Ernie55MlaDsaState s0(mcfg), s1(mcfg), r0(mcfg), r1(mcfg);
            const uint64_t vh0 = vha_lanes_dispatches;
            Array out_on = mla_dsa_forward_cohort(mcfg, wm, {&s0, &s1}, x, sp, rc, false);
            mx::eval(out_on);
            check(vha_lanes_dispatches == vh0,
                  "tail cohort with lane < 32 must fall back without vha_lanes dispatch");
            Array out_off(0.0f);
            {
                ScopedEnv off("VESPERFORGE_ERNIE55_VHA_LANES", "0");
                out_off = mla_dsa_forward_cohort(mcfg, wm, {&r0, &r1}, x, sp, rc, false);
                mx::eval(out_off);
            }
            check(bits_equal(out_on, out_off),
                  "tail cohort fallback must match ENV=0 at 0-ULP");
        }
    }

    std::cout << "[PASS] test_vha_head_major_and_mla_prefill_uv_lanes\n";
}

static void test_radix_seg_multi_tg_0ulp_and_boundaries() {
    struct ScopedEnvSeg {
        std::string key;
        std::optional<std::string> prev;
        ScopedEnvSeg(const char* k, const char* v) : key(k) {
            if (const char* p = std::getenv(k)) prev = std::string(p);
            if (v) setenv(k, v, 1);
            else unsetenv(k);
        }
        ~ScopedEnvSeg() {
            if (prev) setenv(key.c_str(), prev->c_str(), 1);
            else unsetenv(key.c_str());
        }
    };

    auto bytes_eq = [](const Array& a, const Array& b) {
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval(ac, bc);
        mx::synchronize();
        return ac.shape() == bc.shape() && ac.dtype() == bc.dtype() && ac.nbytes() == bc.nbytes() &&
               std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };

    constexpr int topk = 2048;
    constexpr int near_w = 128;

    auto verify_case = [&](const std::vector<Array>& chunks, const Array& old_a, const Array& pos_a,
                           int stride, int tk, bool expect_seg, const std::string& label) {
        Array got(0), ref(0);
        uint64_t hits_on = 0, hits_off = 0;
        {
            ScopedEnvSeg en("VESPERFORGE_ERNIE55_RADIX_SEG", "1");
            const uint64_t h0 = indexer_detail::indexer_radix_seg_hit_count();
            got = indexer_detail::radix_select_chunks(chunks, old_a, pos_a, stride, tk, topk, near_w);
            mx::eval(got);
            mx::synchronize();
            hits_on = indexer_detail::indexer_radix_seg_hit_count() - h0;
        }
        {
            ScopedEnvSeg dis("VESPERFORGE_ERNIE55_RADIX_SEG", "0");
            const uint64_t h0 = indexer_detail::indexer_radix_seg_hit_count();
            ref = indexer_detail::radix_select_chunks(chunks, old_a, pos_a, stride, tk, topk, near_w);
            mx::eval(ref);
            mx::synchronize();
            hits_off = indexer_detail::indexer_radix_seg_hit_count() - h0;
        }
        check(hits_off == 0, label + " ENV=0 must record 0 seg hits");
        check((hits_on == 1) == expect_seg, label + " seg dispatch route mismatch");
        check(bytes_eq(got, ref), label + " must match ENV=0 at 0-ULP");
    };

    // 1. 200K (4 chunks, stride=65536) across qn=1,2,4 (hit) and qn=8,16 (fallback) with uniform/peaked/all-tie.
    {
        constexpr int stride = 65536;
        constexpr int total_200k = 204800;
        for (int qn : {1, 2, 4, 8, 16}) {
            const bool expect_seg = (qn <= 4);
            std::vector<Array> u_chunks{
                mx::random::randint(0, 0x7fffffff, {qn, stride}, mx::uint32, mx::random::key(9601 + qn)),
                mx::random::randint(0, 0x7fffffff, {qn, stride}, mx::uint32, mx::random::key(9611 + qn)),
                mx::random::randint(0, 0x7fffffff, {qn, stride}, mx::uint32, mx::random::key(9621 + qn)),
                mx::random::randint(0, 0x7fffffff, {qn, total_200k - 3 * stride}, mx::uint32, mx::random::key(9631 + qn)),
            };
            std::vector<int32_t> oc(qn, total_200k), qp(qn, total_200k + 32);
            Array oc_a(oc.data(), {qn}, mx::int32), qp_a(qp.data(), {qn}, mx::int32);
            mx::eval(u_chunks);
            mx::eval(oc_a, qp_a);
            verify_case(u_chunks, oc_a, qp_a, stride, topk, expect_seg,
                        "radix_seg 200K uniform qn=" + std::to_string(qn));
        }
        // Peaked (zero-hit early exit on most segments) & all-equal-tie overflow at 200K qn=2.
        {
            constexpr int qn = 2;
            std::vector<Array> p_chunks{
                mx::full({qn, stride}, uint32_t{0x70000000u}, mx::uint32),
                mx::full({qn, stride}, uint32_t{0x70000000u}, mx::uint32),
                mx::full({qn, stride}, uint32_t{0x70000000u}, mx::uint32),
                mx::random::randint(0, 0x1fffffff, {qn, total_200k - 3 * stride}, mx::uint32, mx::random::key(9640)),
            };
            std::vector<Array> t_chunks{
                mx::full({qn, stride}, uint32_t{0x3F800000u}, mx::uint32),
                mx::full({qn, stride}, uint32_t{0x3F800000u}, mx::uint32),
                mx::full({qn, stride}, uint32_t{0x3F800000u}, mx::uint32),
                mx::full({qn, total_200k - 3 * stride}, uint32_t{0x3F800000u}, mx::uint32),
            };
            std::vector<int32_t> oc(qn, total_200k), qp(qn, total_200k + 16);
            Array oc_a(oc.data(), {qn}, mx::int32), qp_a(qp.data(), {qn}, mx::int32);
            mx::eval(p_chunks);
            mx::eval(t_chunks);
            mx::eval(oc_a, qp_a);
            verify_case(p_chunks, oc_a, qp_a, stride, topk, true, "radix_seg 200K peaked qn=2");
            verify_case(t_chunks, oc_a, qp_a, stride, topk, true, "radix_seg 200K all-tie qn=2");
        }
    }

    // 2. 1M (16 chunks, stride=65536) across qn=1,2,4,8 (hit) and qn=16 (fallback).
    {
        constexpr int stride = 65536;
        constexpr int total_1m = 16 * stride;
        for (int qn : {1, 2, 4, 8, 16}) {
            const bool expect_seg = (qn <= 8);
            Array c_bg = mx::full({qn, stride}, uint32_t{0x70000000u}, mx::uint32);
            Array c_hot = mx::random::randint(0, 0x2fffffff, {qn, stride}, mx::uint32, mx::random::key(9650 + qn));
            mx::eval(c_bg, c_hot);
            std::vector<Array> chunks(16, c_bg);
            chunks[0] = c_hot;
            chunks[15] = c_hot;
            std::vector<int32_t> oc(qn, total_1m), qp(qn, total_1m + 10);
            Array oc_a(oc.data(), {qn}, mx::int32), qp_a(qp.data(), {qn}, mx::int32);
            mx::eval(oc_a, qp_a);
            verify_case(chunks, oc_a, qp_a, stride, topk, expect_seg,
                        "radix_seg 1M peaked qn=" + std::to_string(qn));
        }
    }

    // 3. Exact 2560 (fast capture) vs 2561 (overflow fallback) cutoff bin boundary, plus exact-done (need==0).
    {
        constexpr int stride = 32768;
        constexpr int total_cols = 2 * stride;
        auto make_bin_boundary = [&](int bin_cnt, int strict_cnt) {
            std::vector<uint32_t> d0(stride, 0x80000000u);
            std::vector<uint32_t> d1(stride, 0x80000000u);
            for (int i = 0; i < strict_cnt; ++i) d0[static_cast<size_t>(i * 3)] = 0x00000010u + static_cast<uint32_t>(i);
            for (int i = 0; i < bin_cnt; ++i) {
                const uint32_t key = (1u << 21u) | static_cast<uint32_t>((i * 37) & 0x1FFFFFu);
                if (i < bin_cnt / 2) d0[static_cast<size_t>(10000 + i)] = key;
                else d1[static_cast<size_t>(100 + (i - bin_cnt / 2))] = key;
            }
            Array c0(d0.data(), {1, stride}, mx::uint32);
            Array c1(d1.data(), {1, stride}, mx::uint32);
            mx::eval(c0, c1);
            return std::vector<Array>{c0, c1};
        };
        int32_t oc1[1] = {total_cols}, qp1[1] = {total_cols + 5};
        Array oc_a(oc1, {1}, mx::int32), qp_a(qp1, {1}, mx::int32);
        mx::eval(oc_a, qp_a);
        verify_case(make_bin_boundary(2560, 1000), oc_a, qp_a, stride, topk, true,
                    "radix_seg bin_count==2560 exact capture");
        verify_case(make_bin_boundary(2561, 1000), oc_a, qp_a, stride, topk, true,
                    "radix_seg bin_count==2561 overflow fallback");
        verify_case(make_bin_boundary(1048, 1000), oc_a, qp_a, stride, topk, true,
                    "radix_seg exact_done need==0 boundary");
    }

    // 4. Ragged mixed old_counts (normal, visible==top, visible<top, old==0) + topk==0 + 4B non-aligned (+4B) slice.
    {
        constexpr int stride = 32768;
        constexpr int qn = 4;
        // Build +4B offset (ptr % 8 == 4) chunks
        Array base0 = mx::random::randint(0, 0x7fffffff, {1 + qn * stride}, mx::uint32, mx::random::key(9680));
        Array base1 = mx::random::randint(0, 0x7fffffff, {1 + qn * stride}, mx::uint32, mx::random::key(9681));
        mx::eval(base0, base1);
        mx::synchronize();
        Array off0 = mx::reshape(mx::slice(base0, {1}, {1 + qn * stride}), {qn, stride});
        Array off1 = mx::reshape(mx::slice(base1, {1}, {1 + qn * stride}), {qn, stride});
        mx::eval(off0, off1);
        mx::synchronize();
        check((reinterpret_cast<uintptr_t>(off0.data<void>()) % 8u) == 4u &&
                  (reinterpret_cast<uintptr_t>(off1.data<void>()) % 8u) == 4u,
              "radix_seg +4B offset slices must have ptr%8==4");

        int32_t oc_rag[qn] = {2 * stride, topk, 513, 0};
        int32_t qp_rag[qn] = {2 * stride + 20, topk + 10, 520, 4};
        Array oc_a(oc_rag, {qn}, mx::int32), qp_a(qp_rag, {qn}, mx::int32);
        mx::eval(oc_a, qp_a);
        verify_case({off0, off1}, oc_a, qp_a, stride, topk, true,
                    "radix_seg ragged mixed old_counts +4B offset");
        verify_case({off0, off1}, oc_a, qp_a, stride, 0, true,
                    "radix_seg top==0 guard");
    }

    std::cout << "[PASS] test_radix_seg_multi_tg_0ulp_and_boundaries\n";
}

static void test_radix_seg_refine_bin_and_core_aware_0ulp() {
    struct ScopedEnvVar {
        std::string key;
        std::optional<std::string> prev;
        ScopedEnvVar(const char* k, const char* v) : key(k) {
            if (const char* p = std::getenv(k)) prev = std::string(p);
            if (v) setenv(k, v, 1);
            else unsetenv(k);
        }
        ~ScopedEnvVar() {
            if (prev) setenv(key.c_str(), prev->c_str(), 1);
            else unsetenv(key.c_str());
        }
    };

    auto bytes_eq = [](const Array& a, const Array& b) {
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval(ac, bc);
        mx::synchronize();
        return ac.shape() == bc.shape() && ac.dtype() == bc.dtype() && ac.nbytes() == bc.nbytes() &&
               std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };

    auto score_to_key = [](float s) -> uint32_t {
        if (std::isnan(s)) return 0xFFFFFFFFu;
        if (s == 0.0f) s = 0.0f;
        uint32_t bits = 0u;
        std::memcpy(&bits, &s, sizeof(bits));
        return ~((bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u));
    };

    auto host_hi_bin = [](uint32_t hi) -> uint32_t {
        if (hi < 0x37000000u) return hi >> 23u;
        if (hi < 0x45000000u) return 110u + ((hi - 0x37000000u) >> 17u);
        if (hi < 0x80000000u) return 1902u + ((hi - 0x45000000u) >> 24u);
        return 1961u + ((hi - 0x80000000u) >> 25u);
    };

    constexpr int topk = 2048;
    constexpr int near_w = 128;

    auto verify_modes = [&](const std::vector<Array>& chunks, const Array& old_a, const Array& pos_a,
                            int stride, int tk, const std::string& label) {
        Array ref(0);
        {
            ScopedEnvVar dis("VESPERFORGE_ERNIE55_RADIX_SEG", "0");
            ref = indexer_detail::radix_select_chunks(chunks, old_a, pos_a, stride, tk, topk, near_w);
            mx::eval(ref);
            mx::synchronize();
        }
        for (const char* seg_mode : {"0", "1"}) {
            for (const char* refine : {"1", "0"}) {
                ScopedEnvVar en("VESPERFORGE_ERNIE55_RADIX_SEG", "1");
                ScopedEnvVar sm("VESPERFORGE_ERNIE55_RADIX_SEG_MODE", seg_mode);
                ScopedEnvVar rb("VESPERFORGE_ERNIE55_RADIX_REFINE_BIN", refine);
                const uint64_t h0 = indexer_detail::indexer_radix_seg_hit_count();
                Array got = indexer_detail::radix_select_chunks(chunks, old_a, pos_a, stride, tk, topk, near_w);
                mx::eval(got);
                mx::synchronize();
                const uint64_t hits = indexer_detail::indexer_radix_seg_hit_count() - h0;
                check(hits == 1, label + " mode=" + seg_mode + " refine=" + refine + " must hit seg path");
                check(bytes_eq(got, ref),
                      label + " mode=" + seg_mode + " refine=" + refine + " must match RADIX_SEG=0 at 0-ULP");
            }
        }
    };

    // 1. Clustered LLM scores at 200K and 1M: verify old >>21 overflows (>2560) while refined stays <=2560.
    {
        auto make_clustered = [&](int qn, int total_cols, int stride, uint32_t seed,
                                  uint32_t& old_cutoff_cnt, uint32_t& ref_cutoff_cnt) {
            std::mt19937 rng(seed);
            std::normal_distribution<float> bulk(10.0f, 1.5f);
            std::uniform_real_distribution<float> spike(14.0f, 18.0f);
            std::uniform_int_distribution<int> coin(0, 999);
            const int n_chunks = (total_cols + stride - 1) / stride;
            std::vector<Array> chunks;
            chunks.reserve(static_cast<size_t>(n_chunks));
            std::array<uint32_t, 2048> old_hist{}, ref_hist{};
            for (int c = 0; c < n_chunks; ++c) {
                const int clen = std::min(stride, total_cols - c * stride);
                std::vector<uint32_t> buf(static_cast<size_t>(qn) * clen);
                for (int r = 0; r < qn; ++r) {
                    for (int j = 0; j < clen; ++j) {
                        const float s = (coin(rng) < 1) ? spike(rng) : bulk(rng);
                        const uint32_t k = score_to_key(s);
                        buf[static_cast<size_t>(r) * clen + j] = k;
                        if (r == 0) {
                            ++old_hist[k >> 21u];
                            ++ref_hist[host_hi_bin(k)];
                        }
                    }
                }
                Array ch(buf.data(), {qn, clen}, mx::uint32);
                mx::eval(ch);
                chunks.push_back(std::move(ch));
            }
            auto cutoff_count = [&](const std::array<uint32_t, 2048>& h) -> uint32_t {
                uint32_t acc = 0u;
                for (uint32_t b = 0u; b < 2048u; ++b) {
                    if (acc < static_cast<uint32_t>(topk) && static_cast<uint32_t>(topk) <= acc + h[b]) {
                        return h[b];
                    }
                    acc += h[b];
                }
                return 0u;
            };
            old_cutoff_cnt = cutoff_count(old_hist);
            ref_cutoff_cnt = cutoff_count(ref_hist);
            return chunks;
        };

        constexpr int stride = 65536;
        for (int total_cols : {204800, 1048576}) {
            const std::vector<int> qns = (total_cols >= 524288) ? std::vector<int>{1, 2, 4, 8}
                                                                : std::vector<int>{1, 2, 4};
            for (int qn : qns) {
                uint32_t old_cnt = 0u, ref_cnt = 0u;
                auto chunks = make_clustered(qn, total_cols, stride, 20261228u + total_cols + qn, old_cnt, ref_cnt);
                if (total_cols == 1048576 && qn == 1) {
                    check(old_cnt > 2560u, "clustered 1M old >>21 cutoff bin should overflow (>2560), got " +
                                               std::to_string(old_cnt));
                    check(ref_cnt <= 2560u, "clustered 1M refined cutoff bin should stay fast (<=2560), got " +
                                                std::to_string(ref_cnt));
                }
                std::vector<int32_t> oc(qn, total_cols), qp(qn, total_cols + 32);
                Array oc_a(oc.data(), {qn}, mx::int32), qp_a(qp.data(), {qn}, mx::int32);
                mx::eval(oc_a, qp_a);
                verify_modes(chunks, oc_a, qp_a, stride, topk,
                             "clustered total=" + std::to_string(total_cols) + " qn=" + std::to_string(qn));
            }
        }
    }

    // 2. Heavy ties & all-equal extremes at 1,048,576 (seg_span=65,536 u32 guard) and 1,048,560 (exact 65,535 u16 max).
    {
        constexpr int stride = 65536;
        const std::vector<uint32_t> band_keys{
            0x20000000u,  // band 0 (bits_done=9)
            0x3E800000u,  // band 1 (bits_done=15)
            0x60000000u,  // band 2 (bits_done=8)
            0xA0000000u,  // band 3 (bits_done=7)
            0xFFFFFFFFu,  // last refined bin 2024
        };
        for (uint32_t fill_key : band_keys) {
            constexpr int total_1m = 1048576;
            Array c_fill = mx::full({2, stride}, fill_key, mx::uint32);
            mx::eval(c_fill);
            std::vector<Array> chunks(16, c_fill);
            std::vector<int32_t> oc{total_1m, total_1m}, qp{total_1m + 16, total_1m + 16};
            Array oc_a(oc.data(), {2}, mx::int32), qp_a(qp.data(), {2}, mx::int32);
            mx::eval(oc_a, qp_a);
            verify_modes(chunks, oc_a, qp_a, stride, topk,
                         "1M all-equal key=0x" + std::to_string(fill_key));
        }

        // Exact uint16 max boundary: total_cols = 16 * 65535 = 1,048,560 -> S=16 gives seg_span == 65,535.
        {
            constexpr int total_u16_max = 16 * 65535;
            constexpr int last_len = total_u16_max - 15 * stride;
            Array c_full = mx::full({1, stride}, uint32_t{0x3E800000u}, mx::uint32);
            Array c_last = mx::full({1, last_len}, uint32_t{0x3E800000u}, mx::uint32);
            mx::eval(c_full, c_last);
            std::vector<Array> chunks(15, c_full);
            chunks.push_back(c_last);
            int32_t oc1[1] = {total_u16_max}, qp1[1] = {total_u16_max + 8};
            Array oc_a(oc1, {1}, mx::int32), qp_a(qp1, {1}, mx::int32);
            mx::eval(oc_a, qp_a);
            verify_modes(chunks, oc_a, qp_a, stride, topk, "exact_u16_max_65535 all-equal");
        }

        // Partial heavy ties across all 4 bands exercising dynamic bits_done overflow loop (bits_done in {7,8,9,15}).
        {
            constexpr int s2 = 32768;
            constexpr int total_cols = 2 * s2;
            for (uint32_t tie_key : {0x24001234u, 0x3C025678u, 0x52009ABCu, 0xB400DEF0u}) {
                std::vector<uint32_t> d0(s2, tie_key), d1(s2, tie_key);
                for (int i = 0; i < 1500; ++i) {
                    d0[static_cast<size_t>(i * 19)] = tie_key - 0x04000000u + static_cast<uint32_t>(i);
                }
                for (int i = 0; i < 4000; ++i) {
                    d1[static_cast<size_t>(i * 7)] = (tie_key & 0xFE000000u) | static_cast<uint32_t>(i * 3);
                }
                Array c0(d0.data(), {1, s2}, mx::uint32), c1(d1.data(), {1, s2}, mx::uint32);
                int32_t oc1[1] = {total_cols}, qp1[1] = {total_cols + 4};
                Array oc_a(oc1, {1}, mx::int32), qp_a(qp1, {1}, mx::int32);
                mx::eval(c0, c1, oc_a, qp_a);
                verify_modes({c0, c1}, oc_a, qp_a, s2, topk,
                             "partial_heavy_tie key=" + std::to_string(tie_key));
            }
        }
    }

    // 3. Four-segment float extremes (+-inf, NaN, +-0.0, subnormal) and exact_done at 0x37000000/0x45000000/0x80000000/bin2024.
    {
        constexpr int stride = 32768;
        constexpr int total_cols = 2 * stride;
        int32_t oc1[1] = {total_cols}, qp1[1] = {total_cols + 12};
        Array oc_a(oc1, {1}, mx::int32), qp_a(qp1, {1}, mx::int32);
        mx::eval(oc_a, qp_a);

        // 3a. Mixed float extremes + keys straddling all 3 segment boundaries.
        {
            const std::vector<uint32_t> specials{
                score_to_key(std::numeric_limits<float>::infinity()),
                score_to_key(-std::numeric_limits<float>::infinity()),
                score_to_key(std::numeric_limits<float>::quiet_NaN()),
                score_to_key(-0.0f),
                score_to_key(0.0f),
                score_to_key(std::numeric_limits<float>::denorm_min()),
                score_to_key(-std::numeric_limits<float>::denorm_min()),
                score_to_key(std::numeric_limits<float>::max()),
                score_to_key(-std::numeric_limits<float>::max()),
                0x36FFFFFFu, 0x37000000u, 0x37000001u,
                0x44FFFFFFu, 0x45000000u, 0x45000001u,
                0x7FFFFFFFu, 0x80000000u, 0x80000001u,
                0xFDFFFFFFu, 0xFE000000u, 0xFFFFFFFEu, 0xFFFFFFFFu,
            };
            std::vector<uint32_t> d0(stride), d1(stride);
            std::mt19937 rng(9777);
            for (int i = 0; i < stride; ++i) {
                d0[static_cast<size_t>(i)] = specials[rng() % specials.size()];
                d1[static_cast<size_t>(i)] = specials[rng() % specials.size()];
            }
            Array c0(d0.data(), {1, stride}, mx::uint32), c1(d1.data(), {1, stride}, mx::uint32);
            mx::eval(c0, c1);
            verify_modes({c0, c1}, oc_a, qp_a, stride, topk, "float_extremes_and_4seg_boundaries");
        }

        // 3b. Exact_done (need==0) right at each segment transition (109->110, 1901->1902, 1960->1961) and bin 2024.
        struct BoundaryCase {
            const char* name;
            uint32_t below_key;
            uint32_t above_key;
        };
        const std::vector<BoundaryCase> bcases{
            {"exact_done_0x37000000", 0x36800000u, 0x37000000u},
            {"exact_done_0x45000000", 0x44FE0000u, 0x45000000u},
            {"exact_done_0x80000000", 0x7F000000u, 0x80000000u},
            {"cutoff_last_bin_2024",  0xFE000000u, 0xFFFFFFFFu},
        };
        for (const auto& bc : bcases) {
            std::vector<uint32_t> d0(stride, bc.above_key), d1(stride, bc.above_key);
            for (int i = 0; i < 1024; ++i) {
                d0[static_cast<size_t>(i * 23)] = bc.below_key + static_cast<uint32_t>(i);
                d1[static_cast<size_t>(i * 29)] = bc.below_key + static_cast<uint32_t>(1024 + i);
            }
            Array c0(d0.data(), {1, stride}, mx::uint32), c1(d1.data(), {1, stride}, mx::uint32);
            mx::eval(c0, c1);
            verify_modes({c0, c1}, oc_a, qp_a, stride, topk, bc.name);
        }
    }

    std::cout << "[PASS] test_radix_seg_refine_bin_and_core_aware_0ulp\n";
}

// ---------------------------------------------------------------------------
// Test: PagedBf16Pool single-pass page initialization & zero-tail invariant
// ---------------------------------------------------------------------------
void test_paged_bf16_pool_single_pass_page_init() {
    std::cout << "[PASS-CHECK] PagedBf16Pool single-pass page init, 0-ULP, NaN-pool, alignment, COW...\n";
    std::mt19937 rng(60300);

    struct EnvGuard {
        std::optional<std::string> prev;
        EnvGuard() {
            if (const char* v = std::getenv("VESPERFORGE_ERNIE55_FUSED_PAGE_INIT")) {
                prev = std::string(v);
            }
        }
        ~EnvGuard() {
            if (prev.has_value()) {
                setenv("VESPERFORGE_ERNIE55_FUSED_PAGE_INIT", prev->c_str(), 1);
            } else {
                unsetenv("VESPERFORGE_ERNIE55_FUSED_PAGE_INIT");
            }
        }
    } env_guard;

    auto run_pool_single = [](const Array& src, int page_rows, int max_rows, bool fused) -> Array {
        setenv("VESPERFORGE_ERNIE55_FUSED_PAGE_INIT", fused ? "1" : "0", 1);
        PagedBf16Pool pool(src.shape(1), page_rows, max_rows);
        pool.append(src);
        Array out = pool.page_ptr(0)->rows;
        mx::eval(out);
        return out;
    };

    // 1. Matrix of dim in {576, 128, 512, 38} x take in {1, 37, 1024, 4096}
    //    covering both take < alloc_rows (kernel) and take == alloc_rows (direct fast path).
    for (int dim : {576, 128, 512, 38}) {
        const int page_rows = (dim == 512) ? 1024 : (dim == 38 ? 64 : 4096);
        for (int take : {1, 37, 1024, 4096}) {
            if (take > page_rows) continue;
            Array src = rand_bf16({take, dim}, rng, 2.0f);
            mx::eval(src);
            const uint64_t d0 = paged_bf16_init_dispatches;
            Array ref = run_pool_single(src, page_rows, 1048576, false);
            const uint64_t d1 = paged_bf16_init_dispatches;
            Array got = run_pool_single(src, page_rows, 1048576, true);
            const uint64_t d2 = paged_bf16_init_dispatches;
            check(d1 == d0, "ENV=0 must not dispatch fused page init kernel");
            if (take < page_rows) {
                check(d2 == d1 + 1, "GPU fused path must dispatch once for take < page_rows");
            } else {
                check(d2 == d1, "take == page_rows row-contiguous must take zero-copy fast path");
            }
            check(bits_equal(got, ref),
                  "0-ULP mismatch for dim=" + std::to_string(dim) + " take=" + std::to_string(take));
        }
    }

    // 2. Poisoned qNaN buffer reuse: verify every tail uint16 is exact 0x0000.
    for (int dim : {576, 128, 512, 38}) {
        const int page_rows = (dim == 512) ? 1024 : (dim == 38 ? 64 : 4096);
        const int take = (dim == 38) ? 7 : 37;
        {
            std::vector<uint16_t> poison_bits(static_cast<size_t>(page_rows) * static_cast<size_t>(dim),
                                              uint16_t{0x7FC1u});
            Array poison = mx::view(Array(poison_bits.data(), {page_rows, dim}, mx::uint16), mx::bfloat16);
            mx::eval(poison);
            mx::synchronize();
        }
        Array src = rand_bf16({take, dim}, rng, 1.5f);
        mx::eval(src);
        setenv("VESPERFORGE_ERNIE55_FUSED_PAGE_INIT", "1", 1);
        PagedBf16Pool pool(dim, page_rows, 1048576);
        pool.append(src);
        Array page = mx::contiguous(pool.page_ptr(0)->rows);
        mx::eval(page);
        Array tail_u16 = mx::view(mx::slice(page, {take, 0}, {page_rows, dim}), mx::uint16);
        Array max_tail = mx::max(tail_u16);
        mx::eval(max_tail);
        check(max_tail.item<uint16_t>() == 0u,
              "qNaN poisoned pool tail must be exact 0x0000 for dim=" + std::to_string(dim));
    }

    // 3. Special IEEE BF16 bit patterns (qNaN payloads, sNaN, +/-Inf, -0.0, +0.0, subnormals).
    {
        const std::vector<uint16_t> specials = {
            0x0000u, 0x8000u, 0x0001u, 0x007Fu, 0x8001u, 0x807Fu,
            0x7F80u, 0xFF80u, 0x7FC1u, 0x7FFFu, 0xFFC3u, 0x7F81u,
            0x3F80u, 0xBF80u, 0x0080u, 0x7F7Fu
        };
        for (int dim : {576, 38}) {
            const int take = 5;
            const int page_rows = 16;
            std::vector<uint16_t> bits(static_cast<size_t>(take) * static_cast<size_t>(dim));
            for (size_t i = 0; i < bits.size(); ++i) {
                bits[i] = specials[i % specials.size()];
            }
            Array src = mx::view(Array(bits.data(), {take, dim}, mx::uint16), mx::bfloat16);
            mx::eval(src);
            Array ref = run_pool_single(src, page_rows, 1024, false);
            Array got = run_pool_single(src, page_rows, 1024, true);
            check(bits_equal(got, ref),
                  "special BF16 bit preservation failed for dim=" + std::to_string(dim));
        }
    }

    // 4. +2B / +4B / +6B unaligned column slices and transposed non-contiguous views.
    for (int offset_elems : {1, 2, 3}) {
        for (int dim : {512, 38}) {
            const int take = 9;
            const int page_rows = 32;
            Array base = rand_bf16({take, dim + 8}, rng, 1.0f);
            mx::eval(base);
            mx::synchronize();
            Array sliced = mx::slice(base, {0, offset_elems}, {take, offset_elems + dim});
            mx::eval(sliced);
            mx::synchronize();
            const uintptr_t addr = reinterpret_cast<uintptr_t>(sliced.data<void>());
            check((addr % 8u) == static_cast<uintptr_t>(offset_elems * 2),
                  "expected +2B/+4B/+6B slice alignment");
            Array ref = run_pool_single(sliced, page_rows, 1024, false);
            Array got = run_pool_single(sliced, page_rows, 1024, true);
            check(bits_equal(got, ref),
                  "unaligned slice +" + std::to_string(offset_elems * 2) + "B mismatch for dim=" +
                      std::to_string(dim));

            // Full-page non-contiguous slice (take == page_rows)
            Array full_ref = run_pool_single(sliced, take, 1024, false);
            Array full_got = run_pool_single(sliced, take, 1024, true);
            check(bits_equal(full_got, full_ref),
                  "full-page unaligned slice mismatch for dim=" + std::to_string(dim));
        }
    }
    for (int dim : {512, 38}) {
        const int take = 11;
        const int page_rows = 32;
        Array base_t = rand_bf16({dim, take}, rng, 1.0f);
        mx::eval(base_t);
        Array transposed = mx::transpose(base_t);  // [take, dim], s1 != 1
        Array ref = run_pool_single(transposed, page_rows, 1024, false);
        Array got = run_pool_single(transposed, page_rows, 1024, true);
        check(bits_equal(got, ref), "transposed non-contiguous mismatch for dim=" + std::to_string(dim));

        Array full_ref = run_pool_single(transposed, take, 1024, false);
        Array full_got = run_pool_single(transposed, take, 1024, true);
        check(bits_equal(full_got, full_ref),
              "full-page transposed mismatch for dim=" + std::to_string(dim));
    }

    // 5. Small tensor (< 8 elements) and CPU device fallback guards.
    {
        Array tiny = rand_bf16({1, 4}, rng, 1.0f);  // size = 4 < 8
        mx::eval(tiny);
        const uint64_t d0 = paged_bf16_init_dispatches;
        Array ref = run_pool_single(tiny, 8, 64, false);
        Array got = run_pool_single(tiny, 8, 64, true);
        check(paged_bf16_init_dispatches == d0, "size < 8 must fall back without kernel dispatch");
        check(bits_equal(got, ref), "size < 8 fallback 0-ULP mismatch");
    }
    {
        struct DeviceGuard {
            mx::Device prev;
            DeviceGuard() : prev(mx::default_device()) {}
            ~DeviceGuard() { mx::set_default_device(prev); }
        } dev_guard;
        mx::set_default_device(mx::Device::cpu);
        Array src_cpu = rand_bf16({4, 32}, rng, 1.0f);
        mx::eval(src_cpu);
        const uint64_t d0 = paged_bf16_init_dispatches;
        Array ref_cpu = run_pool_single(src_cpu, 16, 128, false);
        Array got_cpu = run_pool_single(src_cpu, 16, 128, true);
        check(paged_bf16_init_dispatches == d0, "CPU device must fall back without GPU kernel dispatch");
        check(bits_equal(got_cpu, ref_cpu), "CPU fallback 0-ULP mismatch");
    }

    // 6. Cross-page overflow, max_rows truncation, length_error, and truncate/mark COW isolation.
    {
        constexpr int dim = 128;
        constexpr int page_rows = 16;
        constexpr int max_rows = 38;  // pages: 16, 16, 6
        Array c0 = rand_bf16({10, dim}, rng, 1.0f);
        Array c1 = rand_bf16({15, dim}, rng, 1.0f);  // fills page 0 [10..16), creates page 1 [0..9)
        Array c2 = rand_bf16({13, dim}, rng, 1.0f);  // fills page 1 [9..16), creates truncated page 2 [0..6)
        Array c_alt = rand_bf16({5, dim}, rng, 1.0f);
        mx::eval({c0, c1, c2, c_alt});

        auto build_seq = [&](bool fused) -> PagedBf16Pool {
            setenv("VESPERFORGE_ERNIE55_FUSED_PAGE_INIT", fused ? "1" : "0", 1);
            PagedBf16Pool p(dim, page_rows, max_rows);
            p.append(c0);
            p.append(c1);
            p.append(c2);
            return p;
        };

        PagedBf16Pool p_ref = build_seq(false);
        PagedBf16Pool p_got = build_seq(true);
        check(p_got.length() == 38 && p_got.page_count() == 3, "cross-page + max_rows length/pages");
        check(p_got.page_ptr(2)->capacity_rows == 6, "final page must truncate to max_rows remainder");
        for (size_t i = 0; i < 3; ++i) {
            check(bits_equal(p_got.page_ptr(i)->rows, p_ref.page_ptr(i)->rows),
                  "cross-page full page 0-ULP mismatch at page " + std::to_string(i));
        }

        // Exceeding max_rows must throw std::length_error without mutating length
        setenv("VESPERFORGE_ERNIE55_FUSED_PAGE_INIT", "1", 1);
        bool threw = false;
        try {
            p_got.append(rand_bf16({1, dim}, rng, 1.0f));
        } catch (const std::length_error&) {
            threw = true;
        }
        check(threw && p_got.length() == 38, "append past max_rows must throw std::length_error");

        // Capture mark at 38, truncate back to page boundary 16, append c_alt (replaces page 1 via fused init)
        const PagedPoolMark mark38 = p_got.capture_mark();
        const Array orig_page1 = mx::copy(p_got.page_ptr(1)->rows);
        mx::eval(orig_page1);

        p_got.truncate(16);
        p_got.append(c_alt);
        check(p_got.length() == 21, "length after truncate(16) + append(5)");
        // Verify mark38's page 1 was NOT mutated (COW isolation)
        check(bits_equal(mark38.pages[1]->rows, orig_page1),
              "capture_mark COW isolation violated on fresh-page replacement");
        // Verify new page 1 has c_alt in [0..5) and exact 0x0000 in [5..16)
        Array new_p1 = mx::contiguous(p_got.page_ptr(1)->rows);
        mx::eval(new_p1);
        check(bits_equal(mx::slice(new_p1, {0, 0}, {5, dim}), c_alt),
              "replaced page 1 prefix must match c_alt");
        Array tail_max = mx::max(mx::view(mx::slice(new_p1, {5, 0}, {16, dim}), mx::uint16));
        mx::eval(tail_max);
        check(tail_max.item<uint16_t>() == 0u, "replaced page 1 tail must be exact 0x0000");

        // Restore mark38 and verify full pool matches p_ref at 0-ULP
        p_got.restore_mark(mark38);
        check(p_got.length() == 38, "restore_mark must restore length");
        check(bits_equal(p_got.read_prefix_eval(38), p_ref.read_prefix_eval(38)),
              "restore_mark full content must match original at 0-ULP");
    }

    std::cout << "[PASS] test_paged_bf16_pool_single_pass_page_init\n";
}

void test_decode_vec8_reg_reuse_0ulp_and_guards() {
    std::cout << "[PASS-CHECK] Decode 16B uint4 + register reuse: alignment, bf16/fp32, H-sweep, extremes, prewarm...\n";
    std::mt19937 rng(2026122701u);

    auto make_extreme_q_bf16 = [](int heads, int dim, std::mt19937& g) {
        std::vector<uint16_t> raw(static_cast<size_t>(4) * heads * dim, 0u);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        auto to_bf16_u16 = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(u));
            return static_cast<uint16_t>(u >> 16);
        };
        for (int h = 0; h < heads; ++h) {
            for (int d = 0; d < dim; ++d) {
                const size_t hd = static_cast<size_t>(h) * dim + d;
                raw[0u * heads * dim + hd] = (d & 1) ? 0x8000u : 0x0000u;           // +-0.0
                raw[1u * heads * dim + hd] = (d & 1) ? 0x0001u : 0x7f7fu;           // subnormal + max_bf16
                raw[2u * heads * dim + hd] = (d & 1) ? 0xff80u : 0x7f80u;           // +-Inf
                raw[3u * heads * dim + hd] = (d == 0) ? 0x7fc1u : to_bf16_u16(dist(g));  // qNaN
            }
        }
        Array a = mx::view(Array(raw.data(), {4, heads, dim}, mx::uint16), mx::bfloat16);
        mx::eval(a);
        return a;
    };

    // 1. Prewarm must warm PSOs with numel >= 8 tensors without polluting any dispatch counter.
    {
        const uint64_t hg_v = detail::hca_global_vec_dispatches;
        const uint64_t hg_v8 = detail::hca_global_vec8_dispatches;
        const uint64_t hs_v = detail::hca_swa_vec_dispatches;
        const uint64_t hs_v8 = detail::hca_swa_vec8_dispatches;
        const uint64_t m_v = detail::mla_sparse_vec_dispatches;
        const uint64_t m_v8 = detail::mla_sparse_vec8_dispatches;
        const uint64_t m_red = detail::mla_splitk_reduce_dispatches;
        prewarm_ernie55_decode_attn();
        mx::synchronize();
        check(detail::hca_global_vec_dispatches == hg_v, "prewarm must not increment hca_global_vec_dispatches");
        check(detail::hca_global_vec8_dispatches == hg_v8, "prewarm must not increment hca_global_vec8_dispatches");
        check(detail::hca_swa_vec_dispatches == hs_v, "prewarm must not increment hca_swa_vec_dispatches");
        check(detail::hca_swa_vec8_dispatches == hs_v8, "prewarm must not increment hca_swa_vec8_dispatches");
        check(detail::mla_sparse_vec_dispatches == m_v, "prewarm must not increment mla_sparse_vec_dispatches");
        check(detail::mla_sparse_vec8_dispatches == m_v8, "prewarm must not increment mla_sparse_vec8_dispatches");
        check(detail::mla_splitk_reduce_dispatches == m_red, "prewarm must not increment mla_splitk_reduce_dispatches");
    }

    // 2. Non-16B-aligned row-contiguous slices (+2B, +4B, +8B) vs 16B-aligned across HCA global, HCA SWA, MLA sparse.
    {
        constexpr int seq = 2, H = 16, D = 512, page_rows = 32, ring_size = 32;
        constexpr int R_KV = 512, ROPE = 64, STRIDE = R_KV + ROPE;
        const Array q_hca = rand_bf16({seq, H, D}, rng, 0.3f);
        const Array sink = rand_f32({H}, rng, 0.25f);
        const int32_t pos_v[seq] = {4096, 4097};
        const int32_t lq_v[seq] = {0, 0};
        const int32_t lpo_v[2] = {0, 1};
        const int32_t swa_meta_v[2] = {1, 0};
        const Array pos = detail::make_int32_array(pos_v, {seq});
        const Array lq = detail::make_int32_array(lq_v, {seq});
        const Array lpo = detail::make_int32_array(lpo_v, {2});
        const Array swa_meta = detail::make_int32_array(swa_meta_v, {1, 2});
        const Array flat_hca = rand_bf16({page_rows * D + 16}, rng, 0.3f);
        const Array flat_mla = rand_bf16({page_rows * STRIDE + 16}, rng, 0.3f);
        const Array qa = rand_bf16({seq, H, R_KV}, rng, 0.3f);
        const Array qr = rand_bf16({seq, H, ROPE}, rng, 0.3f);
        const int32_t mpos_v[seq] = {31, 27};
        const Array mpos = detail::make_int32_array(mpos_v, {seq});
        std::vector<int32_t> sel_v(static_cast<size_t>(seq) * 16, -1);
        for (int t = 0; t < seq; ++t) {
            for (int k = 0; k < 16; ++k) sel_v[static_cast<size_t>(t) * 16 + k] = k;
        }
        const Array sel = detail::make_int32_array(sel_v.data(), {seq, 16});
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(R_KV + ROPE));
        mx::eval({q_hca, sink, flat_hca, flat_mla, qa, qr});

        // Unevaluated lazy slice must never claim 16B alignment.
        const Array lazy_hca_slice = mx::as_strided(flat_hca, {page_rows, D}, {D, 1}, 8);
        check(!detail::is_bf16_vec8_aligned_2d(lazy_hca_slice, D),
              "unevaluated lazy slice must not pass is_bf16_vec8_aligned_2d");

        for (const int elem_off : {1, 2, 4, 8}) {
            const int64_t expected_byte_off = static_cast<int64_t>(elem_off) * 2;
            const bool expect_vec4 = (expected_byte_off % 8) == 0;
            const bool expect_vec8 = (expected_byte_off % 16) == 0;

            Array hca_slice = mx::as_strided(flat_hca, {page_rows, D}, {D, 1}, elem_off);
            Array mla_slice = mx::as_strided(flat_mla, {page_rows, STRIDE}, {STRIDE, 1}, elem_off);
            mx::eval({hca_slice, mla_slice});
            check(hca_slice.flags().row_contiguous && hca_slice.offset() == expected_byte_off,
                  "HCA slice must be row_contiguous with exact byte offset " + std::to_string(expected_byte_off));
            check(mla_slice.flags().row_contiguous && mla_slice.offset() == expected_byte_off,
                  "MLA slice must be row_contiguous with exact byte offset " + std::to_string(expected_byte_off));
            check(detail::is_bf16_vec8_aligned_2d(hca_slice, D) == expect_vec8,
                  "HCA is_bf16_vec8_aligned_2d mismatch at +" + std::to_string(expected_byte_off) + "B");
            check(detail::is_bf16_vec8_aligned_2d(mla_slice, STRIDE) == expect_vec8,
                  "MLA is_bf16_vec8_aligned_2d mismatch at +" + std::to_string(expected_byte_off) + "B");

            const uint64_t hg_v0 = detail::hca_global_vec_dispatches;
            const uint64_t hg_v80 = detail::hca_global_vec8_dispatches;
            const uint64_t hs_v0 = detail::hca_swa_vec_dispatches;
            const uint64_t hs_v80 = detail::hca_swa_vec8_dispatches;
            Array mg(0.0f), lg(0.0f);
            Array ag = detail::run_hca_global_splitk(
                q_hca, sink, pos, lq, lpo, {hca_slice}, page_rows, 128, D, 1, 0, page_rows,
                nullptr, nullptr, nullptr, mg, lg);
            Array og = detail::run_hca_swa_merge(
                q_hca, sink, pos, lq, swa_meta, {hca_slice}, 16, ring_size, D, 1, &mg, &lg, &ag);
            check(detail::hca_global_vec_dispatches == hg_v0 + (expect_vec4 ? 1u : 0u),
                  "HCA global vec dispatch count mismatch at +" + std::to_string(expected_byte_off) + "B");
            check(detail::hca_global_vec8_dispatches == hg_v80 + (expect_vec8 ? 1u : 0u),
                  "HCA global vec8 dispatch count mismatch at +" + std::to_string(expected_byte_off) + "B");
            check(detail::hca_swa_vec_dispatches == hs_v0 + (expect_vec4 ? 1u : 0u),
                  "HCA SWA vec dispatch count mismatch at +" + std::to_string(expected_byte_off) + "B");
            check(detail::hca_swa_vec8_dispatches == hs_v80 + (expect_vec8 ? 1u : 0u),
                  "HCA SWA vec8 dispatch count mismatch at +" + std::to_string(expected_byte_off) + "B");

            Array mr(0.0f), lr(0.0f), ar(0.0f), o_ref(0.0f);
            {
                ScopedEnv env_fast_off("VESPERFORGE_ERNIE55_DECODE_FAST", "0");
                ar = detail::run_hca_global_splitk(
                    q_hca, sink, pos, lq, lpo, {hca_slice}, page_rows, 128, D, 1, 0, page_rows,
                    nullptr, nullptr, nullptr, mr, lr);
                o_ref = detail::run_hca_swa_merge(
                    q_hca, sink, pos, lq, swa_meta, {hca_slice}, 16, ring_size, D, 1, &mr, &lr, &ar);
            }
            check(memcmp_equal(mg, mr) && memcmp_equal(lg, lr) && memcmp_equal(ag, ar) && memcmp_equal(og, o_ref),
                  "HCA 0-ULP mismatch at +" + std::to_string(expected_byte_off) + "B");

            PagedBf16Page pg(page_rows, STRIDE);
            pg.rows = mla_slice;
            const uint64_t m_v0 = detail::mla_sparse_vec_dispatches;
            const uint64_t m_v80 = detail::mla_sparse_vec8_dispatches;
            Array m_got = detail::run_mla_sparse_splitk_decode(
                qa, qr, sink, sel, mpos, {&pg}, page_rows, page_rows, 8, R_KV, ROPE, sm_scale);
            check(detail::mla_sparse_vec_dispatches == m_v0 + (expect_vec4 ? 1u : 0u),
                  "MLA vec dispatch count mismatch at +" + std::to_string(expected_byte_off) + "B");
            check(detail::mla_sparse_vec8_dispatches == m_v80 + (expect_vec8 ? 1u : 0u),
                  "MLA vec8 dispatch count mismatch at +" + std::to_string(expected_byte_off) + "B");
            Array m_ref = [&] {
                ScopedEnv env_fast_off("VESPERFORGE_ERNIE55_DECODE_FAST", "0");
                return detail::run_mla_sparse_splitk_decode(
                    qa, qr, sink, sel, mpos, {&pg}, page_rows, page_rows, 8, R_KV, ROPE, sm_scale);
            }();
            check(memcmp_equal(m_got, m_ref),
                  "MLA 0-ULP mismatch at +" + std::to_string(expected_byte_off) + "B");
        }
    }

    // 3. Head-count sweep H in {1, 8, 9, 16, 17, 64} x q dtype in {bf16, fp32} vs VESPERFORGE_ERNIE55_DECODE_FAST=0.
    {
        constexpr int seq = 2, D = 512, R_KV = 512, ROPE = 64, STRIDE = R_KV + ROPE;
        constexpr int page_rows = 32, ring_size = 32;
        const int32_t pos_v[seq] = {4096, 4097};
        const int32_t lq_v[seq] = {0, 0};
        const int32_t lpo_v[2] = {0, 1};
        const int32_t swa_meta_v[2] = {1, 0};
        const Array pos = detail::make_int32_array(pos_v, {seq});
        const Array lq = detail::make_int32_array(lq_v, {seq});
        const Array lpo = detail::make_int32_array(lpo_v, {2});
        const Array swa_meta = detail::make_int32_array(swa_meta_v, {1, 2});
        const Array hca_pg = rand_bf16({page_rows, D}, rng, 0.3f);
        const Array hca_swa = rand_bf16({ring_size, D}, rng, 0.3f);
        PagedBf16Page mla_pg(page_rows, STRIDE);
        mla_pg.rows = rand_bf16({page_rows, STRIDE}, rng, 0.3f);
        const int32_t mpos_v[seq] = {31, 23};
        const Array mpos = detail::make_int32_array(mpos_v, {seq});
        std::vector<int32_t> sel_v(static_cast<size_t>(seq) * 16, -1);
        for (int t = 0; t < seq; ++t) {
            for (int k = 0; k < 16; ++k) sel_v[static_cast<size_t>(t) * 16 + k] = k;
        }
        const Array sel = detail::make_int32_array(sel_v.data(), {seq, 16});
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(R_KV + ROPE));
        mx::eval({hca_pg, hca_swa, mla_pg.rows});

        for (const int H : {1, 8, 9, 16, 17, 64}) {
            const Array sink = rand_f32({H}, rng, 0.3f);
            mx::eval(sink);
            for (const bool use_fp32_q : {false, true}) {
                const Array q_hca = use_fp32_q ? rand_f32({seq, H, D}, rng, 0.3f)
                                               : rand_bf16({seq, H, D}, rng, 0.3f);
                const Array qa = use_fp32_q ? rand_f32({seq, H, R_KV}, rng, 0.3f)
                                            : rand_bf16({seq, H, R_KV}, rng, 0.3f);
                const Array qr = use_fp32_q ? rand_f32({seq, H, ROPE}, rng, 0.3f)
                                            : rand_bf16({seq, H, ROPE}, rng, 0.3f);
                mx::eval({q_hca, qa, qr});
                const std::string tag = "H=" + std::to_string(H) + (use_fp32_q ? " fp32" : " bf16");

                Array m1(0.0f), l1(0.0f), m2(0.0f), l2(0.0f);
                Array a1 = detail::run_hca_global_splitk(
                    q_hca, sink, pos, lq, lpo, {hca_pg}, page_rows, 128, D, 1, 0, 16,
                    nullptr, nullptr, nullptr, m1, l1);
                Array m1s = mx::squeeze(m1, 2), l1s = mx::squeeze(l1, 2), a1s = mx::squeeze(a1, 2);
                Array a2 = detail::run_hca_global_splitk(
                    q_hca, sink, pos, lq, lpo, {hca_pg}, page_rows, 128, D, 1, 16, 32,
                    &m1s, &l1s, &a1s, m2, l2);
                Array o_got = detail::run_hca_swa_merge(
                    q_hca, sink, pos, lq, swa_meta, {hca_swa}, 16, ring_size, D, 1, &m2, &l2, &a2);

                Array m2r(0.0f), l2r(0.0f), a2r(0.0f), o_ref(0.0f);
                {
                    ScopedEnv env_fast_off("VESPERFORGE_ERNIE55_DECODE_FAST", "0");
                    Array m1r(0.0f), l1r(0.0f);
                    Array a1r = detail::run_hca_global_splitk(
                        q_hca, sink, pos, lq, lpo, {hca_pg}, page_rows, 128, D, 1, 0, 16,
                        nullptr, nullptr, nullptr, m1r, l1r);
                    Array m1rs = mx::squeeze(m1r, 2), l1rs = mx::squeeze(l1r, 2), a1rs = mx::squeeze(a1r, 2);
                    a2r = detail::run_hca_global_splitk(
                        q_hca, sink, pos, lq, lpo, {hca_pg}, page_rows, 128, D, 1, 16, 32,
                        &m1rs, &l1rs, &a1rs, m2r, l2r);
                    o_ref = detail::run_hca_swa_merge(
                        q_hca, sink, pos, lq, swa_meta, {hca_swa}, 16, ring_size, D, 1, &m2r, &l2r, &a2r);
                }
                check(memcmp_equal(m2, m2r) && memcmp_equal(l2, l2r) &&
                      memcmp_equal(a2, a2r) && memcmp_equal(o_got, o_ref),
                      "HCA FAST vs DECODE_FAST=0 0-ULP mismatch for " + tag);

                Array mo_got = detail::run_mla_sparse_splitk_decode(
                    qa, qr, sink, sel, mpos, {&mla_pg}, page_rows, page_rows, 8, R_KV, ROPE, sm_scale);
                Array mo_ref = [&] {
                    ScopedEnv env_fast_off("VESPERFORGE_ERNIE55_DECODE_FAST", "0");
                    return detail::run_mla_sparse_splitk_decode(
                        qa, qr, sink, sel, mpos, {&mla_pg}, page_rows, page_rows, 8, R_KV, ROPE, sm_scale);
                }();
                check(memcmp_equal(mo_got, mo_ref),
                      "MLA FAST vs DECODE_FAST=0 0-ULP mismatch for " + tag);
            }
        }
    }

    // 4. Extreme values (qNaN / +-Inf / -0.0 / subnormal) row isolation vs VESPERFORGE_ERNIE55_DECODE_FAST=0.
    {
        constexpr int seq = 4, H = 64, D = 512, R_KV = 512, ROPE = 64, STRIDE = R_KV + ROPE;
        constexpr int page_rows = 32, ring_size = 32;
        const Array q_ext = make_extreme_q_bf16(H, D, rng);
        const Array qa_ext = make_extreme_q_bf16(H, R_KV, rng);
        const Array qr_ext = make_extreme_q_bf16(H, ROPE, rng);
        const Array sink = rand_f32({H}, rng, 0.3f);
        const int32_t pos_v[seq] = {4096, 4096, 4096, 4096};
        const int32_t lq_v[seq] = {0, 0, 0, 0};
        const int32_t lpo_v[2] = {0, 1};
        const int32_t swa_meta_v[2] = {1, 0};
        const Array pos = detail::make_int32_array(pos_v, {seq});
        const Array lq = detail::make_int32_array(lq_v, {seq});
        const Array lpo = detail::make_int32_array(lpo_v, {2});
        const Array swa_meta = detail::make_int32_array(swa_meta_v, {1, 2});
        const Array hca_pg = rand_bf16({page_rows, D}, rng, 0.3f);
        const Array hca_swa = rand_bf16({ring_size, D}, rng, 0.3f);
        PagedBf16Page mla_pg(page_rows, STRIDE);
        mla_pg.rows = rand_bf16({page_rows, STRIDE}, rng, 0.3f);
        // Put qNaN exclusively in MLA KV row 31 (visible only to query 3) with finite query 3 so w * qNaN propagates.
        Array mla_pg_u16 = mx::contiguous(mx::view(mla_pg.rows, mx::uint16));
        mx::eval(mla_pg_u16);
        std::vector<uint16_t> mla_raw(mla_pg_u16.data<uint16_t>(), mla_pg_u16.data<uint16_t>() + mla_pg_u16.size());
        for (int d = 0; d < R_KV; ++d) mla_raw[static_cast<size_t>(31) * STRIDE + d] = 0x7fc1u;
        mla_pg.rows = mx::view(Array(mla_raw.data(), {page_rows, STRIDE}, mx::uint16), mx::bfloat16);
        Array qa_q3_fin = rand_bf16({1, H, R_KV}, rng, 0.3f);
        Array qr_q3_fin = rand_bf16({1, H, ROPE}, rng, 0.3f);
        Array qa_iso = mx::concatenate({mx::slice(qa_ext, {0, 0, 0}, {3, H, R_KV}), qa_q3_fin}, 0);
        Array qr_iso = mx::concatenate({mx::slice(qr_ext, {0, 0, 0}, {3, H, ROPE}), qr_q3_fin}, 0);
        const int32_t mpos_v[seq] = {15, 20, 25, 31};
        const Array mpos = detail::make_int32_array(mpos_v, {seq});
        std::vector<int32_t> sel_v(static_cast<size_t>(seq) * 16, -1);
        for (int t = 0; t < seq; ++t) {
            for (int k = 0; k < 15 && k <= mpos_v[t]; ++k) sel_v[static_cast<size_t>(t) * 16 + k] = k;
            sel_v[static_cast<size_t>(t) * 16 + 15] = (t == 3) ? 31 : 15;
        }
        const Array sel = detail::make_int32_array(sel_v.data(), {seq, 16});
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(R_KV + ROPE));
        mx::eval({sink, hca_pg, hca_swa, mla_pg.rows, qa_iso, qr_iso});

        Array mg(0.0f), lg(0.0f), mr(0.0f), lr(0.0f);
        Array ag = detail::run_hca_global_splitk(
            q_ext, sink, pos, lq, lpo, {hca_pg}, page_rows, 128, D, 1, 0, page_rows,
            nullptr, nullptr, nullptr, mg, lg);
        Array og = detail::run_hca_swa_merge(
            q_ext, sink, pos, lq, swa_meta, {hca_swa}, 16, ring_size, D, 1, &mg, &lg, &ag);
        Array ar(0.0f), o_ref(0.0f);
        {
            ScopedEnv env_fast_off("VESPERFORGE_ERNIE55_DECODE_FAST", "0");
            ar = detail::run_hca_global_splitk(
                q_ext, sink, pos, lq, lpo, {hca_pg}, page_rows, 128, D, 1, 0, page_rows,
                nullptr, nullptr, nullptr, mr, lr);
            o_ref = detail::run_hca_swa_merge(
                q_ext, sink, pos, lq, swa_meta, {hca_swa}, 16, ring_size, D, 1, &mr, &lr, &ar);
        }
        check(memcmp_equal(mg, mr) && memcmp_equal(lg, lr) && memcmp_equal(ag, ar) && memcmp_equal(og, o_ref),
              "HCA extreme-row FAST vs DECODE_FAST=0 0-ULP mismatch");
        const auto og_f = to_f32_vec(og);
        check(std::isfinite(og_f[0]), "HCA extreme row 0 (+-0.0) must remain finite");
        check(std::isnan(og_f[3u * H * D]), "HCA extreme row 3 (qNaN) must propagate NaN");

        Array mo_m(0.0f), mo_l(0.0f), mo_a(0.0f);
        Array mo_got = detail::run_mla_sparse_splitk_decode(
            qa_iso, qr_iso, sink, sel, mpos, {&mla_pg}, page_rows, page_rows, 8, R_KV, ROPE, sm_scale,
            &mo_m, &mo_l, &mo_a);
        Array mo_mr(0.0f), mo_lr(0.0f), mo_ar(0.0f);
        Array mo_ref = [&] {
            ScopedEnv env_fast_off("VESPERFORGE_ERNIE55_DECODE_FAST", "0");
            return detail::run_mla_sparse_splitk_decode(
                qa_iso, qr_iso, sink, sel, mpos, {&mla_pg}, page_rows, page_rows, 8, R_KV, ROPE, sm_scale,
                &mo_mr, &mo_lr, &mo_ar);
        }();
        check(memcmp_equal(mo_m, mo_mr) && memcmp_equal(mo_l, mo_lr) &&
              memcmp_equal(mo_a, mo_ar) && memcmp_equal(mo_got, mo_ref),
              "MLA extreme-row FAST vs DECODE_FAST=0 0-ULP mismatch");
        const auto mo_f = to_f32_vec(mo_got);
        const auto mo_lf = to_f32_vec(mo_l);
        check(std::isfinite(mo_f[0]) && std::isfinite(mo_lf[0]), "MLA extreme row 0 (+-0.0) must remain finite");
        check(std::isnan(mo_lf[3u * H]), "MLA extreme row 3 (qNaN KV) must produce NaN split l_out");
    }

    std::cout << "[PASS] test_decode_vec8_reg_reuse_0ulp_and_guards\n";
}

void test_splitk_pipe_working_set_gate_and_0ulp() {
    struct ScopedEnv {
        const char* name;
        std::string prev;
        bool had_prev = false;
        explicit ScopedEnv(const char* n) : name(n) {
            if (const char* v = std::getenv(n)) {
                prev = v;
                had_prev = true;
            }
        }
        void set(const char* val) const { setenv(name, val, 1); }
        void unset() const { unsetenv(name); }
        ~ScopedEnv() {
            if (had_prev) setenv(name, prev.c_str(), 1);
            else unsetenv(name);
        }
    };

    struct ScopedDevice {
        mx::Device prev;
        explicit ScopedDevice(mx::Device d) : prev(mx::default_device()) { mx::set_default_device(d); }
        ~ScopedDevice() { mx::set_default_device(prev); }
    };

    constexpr size_t kMiB = 1024ull * 1024;
    constexpr size_t kGiB = 1024ull * 1024 * 1024;
    constexpr size_t kLow = 48ull * kMiB;
    constexpr size_t kMidHca = 128ull * kMiB;
    constexpr size_t kMidMla = 256ull * kMiB;
    constexpr size_t kHigh = 384ull * kMiB;
    constexpr size_t kTightWs = 36ull * kGiB;
    constexpr size_t kLargeWs = 64ull * kGiB;

    // 1. Threshold table across mode, working-set size, and HCA vs MLA.
    struct MinBytesCase {
        int mode;
        size_t ws;
        bool is_hca;
        size_t expected;
        const char* label;
    };
    const MinBytesCase cases[] = {
        {1, 0, false, kLow, "mode=1 ws=0 MLA -> 48 MiB"},
        {1, 0, true, kLow, "mode=1 ws=0 HCA -> 48 MiB"},
        {1, 24ull * kGiB, false, kLow, "mode=1 ws=24GiB MLA -> 48 MiB"},
        {1, 24ull * kGiB, true, kLow, "mode=1 ws=24GiB HCA -> 48 MiB"},
        {1, 36ull * kGiB, false, kLow, "mode=1 ws=36GiB MLA -> 48 MiB"},
        {1, 36ull * kGiB, true, kLow, "mode=1 ws=36GiB HCA -> 48 MiB"},
        {1, 48ull * kGiB, false, kLow, "mode=1 ws=48GiB MLA -> 48 MiB"},
        {1, 48ull * kGiB, true, kLow, "mode=1 ws=48GiB HCA -> 48 MiB"},
        {1, 64ull * kGiB, false, kLow, "mode=1 ws=64GiB MLA -> 48 MiB"},
        {1, 64ull * kGiB, true, kLow, "mode=1 ws=64GiB HCA -> 48 MiB"},
        {1, 192ull * kGiB, false, kLow, "mode=1 ws=192GiB MLA -> 48 MiB"},
        {1, 192ull * kGiB, true, kLow, "mode=1 ws=192GiB HCA -> 48 MiB"},
        {-1, 24ull * kGiB, false, kLow, "mode=-1 ws=24GiB MLA -> 48 MiB"},
        {-1, 24ull * kGiB, true, kLow, "mode=-1 ws=24GiB HCA -> 48 MiB"},
        {-1, kTightWs - 1, false, kLow, "mode=-1 ws=36GiB-1 MLA -> 48 MiB"},
        {-1, kTightWs - 1, true, kLow, "mode=-1 ws=36GiB-1 HCA -> 48 MiB"},
        {-1, 36ull * kGiB, false, kMidMla, "mode=-1 ws=36GiB MLA -> 256 MiB"},
        {-1, 36ull * kGiB, true, kMidHca, "mode=-1 ws=36GiB HCA -> 128 MiB"},
        {-1, 48ull * kGiB, false, kMidMla, "mode=-1 ws=48GiB MLA -> 256 MiB"},
        {-1, 48ull * kGiB, true, kMidHca, "mode=-1 ws=48GiB HCA -> 128 MiB"},
        {-1, kLargeWs - 1, false, kMidMla, "mode=-1 ws=64GiB-1 MLA -> 256 MiB"},
        {-1, kLargeWs - 1, true, kMidHca, "mode=-1 ws=64GiB-1 HCA -> 128 MiB"},
        {-1, 64ull * kGiB, false, kHigh, "mode=-1 ws=64GiB MLA -> 384 MiB"},
        {-1, 64ull * kGiB, true, kHigh, "mode=-1 ws=64GiB HCA -> 384 MiB"},
        {-1, 192ull * kGiB, false, kHigh, "mode=-1 ws=192GiB MLA -> 384 MiB"},
        {-1, 192ull * kGiB, true, kHigh, "mode=-1 ws=192GiB HCA -> 384 MiB"},
        {-1, 0, false, kHigh, "mode=-1 ws=0 MLA -> 384 MiB"},
        {-1, 0, true, kHigh, "mode=-1 ws=0 HCA -> 384 MiB"},
    };
    for (const auto& c : cases) {
        check(detail::splitk_pipe_min_bytes(c.mode, c.ws, c.is_hca) == c.expected, c.label);
    }

    // 2. Three-state env x working_set_bytes x HCA/MLA x partial_bytes boundary matrix.
    ScopedEnv pipe_env("VESPERFORGE_ERNIE55_SPLITK_PIPE");
    {
        pipe_env.set("0");
        check(detail::splitk_pipe_mode() == 0, "splitk_pipe_mode == 0 when env=0");
        for (const size_t ws : {24ull * kGiB, 36ull * kGiB, 48ull * kGiB, 64ull * kGiB, 192ull * kGiB}) {
            check(!detail::splitk_pipe_should_fence(kHigh, false, ws), "env=0 disables MLA fencing");
            check(!detail::splitk_pipe_should_fence(kHigh, true, ws), "env=0 disables HCA fencing");
        }

        pipe_env.set("1");
        check(detail::splitk_pipe_mode() == 1, "splitk_pipe_mode == 1 when env=1");
        for (const size_t ws : {24ull * kGiB, 36ull * kGiB, 48ull * kGiB, 64ull * kGiB, 192ull * kGiB}) {
            check(!detail::splitk_pipe_should_fence(kLow - 1, false, ws), "env=1 MLA below 48 MiB");
            check(detail::splitk_pipe_should_fence(kLow, false, ws), "env=1 MLA at 48 MiB");
            check(!detail::splitk_pipe_should_fence(kLow - 1, true, ws), "env=1 HCA below 48 MiB");
            check(detail::splitk_pipe_should_fence(kLow, true, ws), "env=1 HCA at 48 MiB");
        }

        pipe_env.unset();
        check(detail::splitk_pipe_mode() == -1, "splitk_pipe_mode == -1 when unset");
        check(!detail::splitk_pipe_should_fence(kLow - 1, false, 24ull * kGiB), "unset 24GiB MLA below 48 MiB");
        check(detail::splitk_pipe_should_fence(kLow, false, 24ull * kGiB), "unset 24GiB MLA at 48 MiB");
        check(!detail::splitk_pipe_should_fence(kLow - 1, true, 24ull * kGiB), "unset 24GiB HCA below 48 MiB");
        check(detail::splitk_pipe_should_fence(kLow, true, 24ull * kGiB), "unset 24GiB HCA at 48 MiB");

        for (const size_t ws : {36ull * kGiB, 48ull * kGiB}) {
            check(!detail::splitk_pipe_should_fence(kMidMla - 1, false, ws), "unset 36-48GiB MLA below 256 MiB");
            check(detail::splitk_pipe_should_fence(kMidMla, false, ws), "unset 36-48GiB MLA at 256 MiB");
            check(!detail::splitk_pipe_should_fence(kMidHca - 1, true, ws), "unset 36-48GiB HCA below 128 MiB");
            check(detail::splitk_pipe_should_fence(kMidHca, true, ws), "unset 36-48GiB HCA at 128 MiB");
        }

        for (const size_t ws : {64ull * kGiB, 192ull * kGiB}) {
            check(!detail::splitk_pipe_should_fence(kHigh - 1, false, ws), "unset >=64GiB MLA below 384 MiB");
            check(detail::splitk_pipe_should_fence(kHigh, false, ws), "unset >=64GiB MLA at 384 MiB");
            check(!detail::splitk_pipe_should_fence(kHigh - 1, true, ws), "unset >=64GiB HCA below 384 MiB");
            check(detail::splitk_pipe_should_fence(kHigh, true, ws), "unset >=64GiB HCA at 384 MiB");
        }

        pipe_env.set("auto");
        check(detail::splitk_pipe_mode() == -1, "splitk_pipe_mode == -1 when env=auto");
        check(!detail::splitk_pipe_should_fence(kMidMla - 1, false, 48ull * kGiB), "auto 48GiB MLA below 256 MiB");
        check(detail::splitk_pipe_should_fence(kMidHca, true, 48ull * kGiB), "auto 48GiB HCA at 128 MiB");
        check(!detail::splitk_pipe_should_fence(kHigh - 1, true, 64ull * kGiB), "auto 64GiB HCA below 384 MiB");
        check(detail::splitk_pipe_should_fence(kHigh, true, 64ull * kGiB), "auto 64GiB HCA at 384 MiB");

        ScopedDevice cpu_guard(mx::Device::cpu);
        pipe_env.set("1");
        check(!detail::splitk_pipe_should_fence(kHigh, false, 24ull * kGiB), "CPU device never fences MLA");
        check(!detail::splitk_pipe_should_fence(kHigh, true, 24ull * kGiB), "CPU device never fences HCA");
    }

    const size_t host_ws = detail::splitk_working_set_bytes();
    const bool host_mla_wide = (host_ws == 0 || host_ws >= kTightWs);
    const bool host_hca_wide = (host_ws == 0 || host_ws >= kLargeWs);

    // 3. Live GPU 1M seq=8 Sparse MLA (171.67 MiB): PIPE=1 fences > 0, unset fences == 0 on >=36GiB, 0-ULP.
    {
        Ernie55AttnConfig cfg;
        const int H = cfg.mla_num_attention_heads;
        const int r_kv = cfg.mla_kv_lora_rank;
        const int rope_dim = cfg.mla_qk_rope_head_dim;
        const int topk_w = cfg.index_topk;
        const int near_w = cfg.mla_sliding_window;
        const int m_sel = topk_w + near_w;
        const int page_rows = kDefaultMlaPageRows;
        const int ctx = 1048576;
        const int seq = 8;
        const int start_pos = ctx - seq;
        const int n_pages = (ctx + page_rows - 1) / page_rows;
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(cfg.mla_qk_nope_head_dim + rope_dim));

        mx::random::seed(55650);
        Array q_abs = mx::astype(mx::random::normal({seq, H, r_kv}) * 0.1f, mx::bfloat16);
        Array q_rope = mx::astype(mx::random::normal({seq, H, rope_dim}) * 0.1f, mx::bfloat16);
        Array sink_f32 = mx::zeros({H}, mx::float32);
        std::vector<int32_t> pos_v(seq);
        std::vector<int32_t> sel_v(static_cast<size_t>(seq) * static_cast<size_t>(m_sel));
        for (int i = 0; i < seq; ++i) {
            const int pos = start_pos + i;
            pos_v[static_cast<size_t>(i)] = pos;
            const int old_lim = std::max(1, pos - near_w);
            const int stride = std::max(1, old_lim / topk_w);
            for (int j = 0; j < topk_w; ++j) {
                sel_v[static_cast<size_t>(i) * static_cast<size_t>(m_sel) + static_cast<size_t>(j)] =
                    std::min(old_lim - 1, j * stride);
            }
            for (int j = 0; j < near_w; ++j) {
                sel_v[static_cast<size_t>(i) * static_cast<size_t>(m_sel) + static_cast<size_t>(topk_w + j)] =
                    pos - near_w + 1 + j;
            }
        }
        Array pos_arr(pos_v.data(), {seq}, mx::int32);
        Array sel_arr(sel_v.data(), {seq, m_sel}, mx::int32);
        Array proto = mx::astype(mx::random::normal({page_rows, r_kv + rope_dim}) * 0.1f, mx::bfloat16);
        mx::eval({q_abs, q_rope, sink_f32, pos_arr, sel_arr, proto});
        mx::synchronize();

        std::vector<std::unique_ptr<PagedBf16Page>> owned_pages;
        std::vector<const PagedBf16Page*> page_ptrs;
        owned_pages.reserve(static_cast<size_t>(n_pages));
        page_ptrs.reserve(static_cast<size_t>(n_pages));
        for (int p = 0; p < n_pages; ++p) {
            auto pg = std::make_unique<PagedBf16Page>(page_rows, r_kv + rope_dim);
            pg->rows = proto;
            page_ptrs.push_back(pg.get());
            owned_pages.push_back(std::move(pg));
        }

        auto run_mla = [&]() {
            return detail::run_mla_sparse_splitk_decode(
                q_abs, q_rope, sink_f32, sel_arr, pos_arr, page_ptrs,
                page_rows, ctx, topk_w, r_kv, rope_dim, sm_scale);
        };

        pipe_env.set("0");
        const uint64_t f0_before = detail::mla_splitk_pipe_fences;
        Array out0 = run_mla();
        mx::eval(out0);
        mx::synchronize();
        check(detail::mla_splitk_pipe_fences == f0_before, "1M seq=8 MLA PIPE=0 fences == 0");

        pipe_env.set("1");
        const uint64_t f1_before = detail::mla_splitk_pipe_fences;
        Array out1 = run_mla();
        mx::eval(out1);
        mx::synchronize();
        check(detail::mla_splitk_pipe_fences > f1_before, "1M seq=8 MLA PIPE=1 fences > 0");
        check(memcmp_equal(out1, out0), "1M seq=8 MLA PIPE=1 matches PIPE=0 at 0 ULP");

        pipe_env.unset();
        const uint64_t fa_before = detail::mla_splitk_pipe_fences;
        Array outa = run_mla();
        mx::eval(outa);
        mx::synchronize();
        if (host_mla_wide) {
            check(detail::mla_splitk_pipe_fences == fa_before, "1M seq=8 MLA unset fences == 0 on >=36GiB");
        } else {
            check(detail::mla_splitk_pipe_fences > fa_before, "1M seq=8 MLA unset fences > 0 on <36GiB");
        }
        check(memcmp_equal(outa, out0), "1M seq=8 MLA unset matches PIPE=0 at 0 ULP");
        check(memcmp_equal(outa, out1), "1M seq=8 MLA unset matches PIPE=1 at 0 ULP");
    }

    // 4. Live GPU 1M seq=16 HCA (128.50 MiB): PIPE=1 fences > 0, unset fences == 0 on >=36GiB, 0-ULP.
    {
        Ernie55AttnConfig cfg;
        const int H = cfg.num_attention_heads;
        const int D = cfg.head_dim;
        const int page_rows = cfg.hca_global_page_rows;
        const int ctx = 1048576;
        const int seq = 16;
        const int start_pos = ctx - seq;
        const int max_global = ctx / cfg.compress_ratio;
        const int n_pages = (max_global + page_rows - 1) / page_rows;

        mx::random::seed(55651);
        Array q_rot = mx::astype(mx::random::normal({seq, H, D}) * 0.1f, mx::bfloat16);
        Array sink_f32 = mx::zeros({H}, mx::float32);
        std::vector<int32_t> pos_v(seq), lq_v(seq, 0);
        for (int i = 0; i < seq; ++i) pos_v[static_cast<size_t>(i)] = start_pos + i;
        Array pos_arr(pos_v.data(), {seq}, mx::int32);
        Array lq_arr(lq_v.data(), {seq}, mx::int32);

        const int swa_len = cfg.sliding_window - 1 + seq;
        Array swa_src = mx::astype(mx::random::normal({swa_len, D}) * 0.1f, mx::bfloat16);
        const int32_t sm_v[2] = {0, start_pos - (cfg.sliding_window - 1)};
        Array swa_meta_arr(sm_v, {2}, mx::int32);
        std::vector<Array> swa_arrs{swa_src};

        Array proto = mx::astype(mx::random::normal({page_rows, D}) * 0.1f, mx::bfloat16);
        std::vector<Array> page_arrays(static_cast<size_t>(n_pages), proto);
        const int32_t lpo_v[2] = {0, n_pages};
        Array lane_page_off(lpo_v, {2}, mx::int32);
        mx::eval({q_rot, sink_f32, pos_arr, lq_arr, swa_src, swa_meta_arr, proto, lane_page_off});
        mx::synchronize();

        auto run_hca = [&]() {
            return hca_run_chunked_splitk_swa(
                cfg, q_rot, sink_f32, pos_arr, lq_arr, swa_meta_arr, swa_arrs,
                page_arrays, lane_page_off, page_rows, 0, max_global);
        };

        pipe_env.set("0");
        const uint64_t f0_before = detail::hca_splitk_pipe_fences;
        Array out0 = run_hca();
        mx::eval(out0);
        mx::synchronize();
        check(detail::hca_splitk_pipe_fences == f0_before, "1M seq=16 HCA PIPE=0 fences == 0");

        pipe_env.set("1");
        const uint64_t f1_before = detail::hca_splitk_pipe_fences;
        Array out1 = run_hca();
        mx::eval(out1);
        mx::synchronize();
        check(detail::hca_splitk_pipe_fences > f1_before, "1M seq=16 HCA PIPE=1 fences > 0");
        check(memcmp_equal(out1, out0), "1M seq=16 HCA PIPE=1 matches PIPE=0 at 0 ULP");

        pipe_env.unset();
        const uint64_t fa_before = detail::hca_splitk_pipe_fences;
        Array outa = run_hca();
        mx::eval(outa);
        mx::synchronize();
        if (host_hca_wide) {
            check(detail::hca_splitk_pipe_fences == fa_before, "1M seq=16 HCA unset fences == 0 on >=64GiB");
        } else {
            check(detail::hca_splitk_pipe_fences > fa_before, "1M seq=16 HCA unset fences > 0 on <64GiB");
        }
        check(memcmp_equal(outa, out0), "1M seq=16 HCA unset matches PIPE=0 at 0 ULP");
        check(memcmp_equal(outa, out1), "1M seq=16 HCA unset matches PIPE=1 at 0 ULP");
    }

    std::cout << "[PASS] test_splitk_pipe_working_set_gate_and_0ulp\n";
}

int bench_splitk_pipe_gate(const char* cell_filter = nullptr) {
    using Clock = std::chrono::steady_clock;
    constexpr int kRounds = 8;  // 8x ABBA => 16 samples per arm.
    constexpr double kMiB = 1024.0 * 1024.0;

    auto median_ms = [](std::vector<double> v) -> double {
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    };

    struct Cell {
        const char* label;
        int ctx;
        int seq;
    };
    const Cell cells[] = {
        {"200K_seq8", 204800, 8},
        {"200K_seq16", 204800, 16},
        {"200K_seq32", 204800, 32},
        {"1M_seq4", 1048576, 4},
        {"1M_seq8", 1048576, 8},
        {"1M_seq16", 1048576, 16},
        {"1M_seq32", 1048576, 32},
    };

    std::cout << "cell,workload,ctx,seq,med_a_ms,med_b_ms,speedup,peak_a_mib,peak_b_mib,delta_peak_mib,fences_a,fences_b,ulp\n";

    Ernie55AttnConfig cfg;
    const int H_hca = cfg.num_attention_heads;
    const int D_hca = cfg.head_dim;
    const int hca_page_rows = cfg.hca_global_page_rows;
    const int H_mla = cfg.mla_num_attention_heads;
    const int r_kv = cfg.mla_kv_lora_rank;
    const int rope_dim = cfg.mla_qk_rope_head_dim;
    const int topk_w = cfg.index_topk;
    const int near_w = cfg.mla_sliding_window;
    const int m_sel = topk_w + near_w;
    const int mla_page_rows = kDefaultMlaPageRows;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(cfg.mla_qk_nope_head_dim + rope_dim));

    for (const auto& cell : cells) {
        if (cell_filter != nullptr && std::string_view(cell.label) != cell_filter) {
            continue;
        }
        const int ctx = cell.ctx;
        const int seq = cell.seq;
        const int start_pos = ctx - seq;
        const int max_global = ctx / cfg.compress_ratio;
        const int hca_n_pages = (max_global + hca_page_rows - 1) / hca_page_rows;
        const int mla_n_pages = (ctx + mla_page_rows - 1) / mla_page_rows;

        mx::random::seed(55700 + seq + (ctx / 1024));
        Array q_rot = mx::astype(mx::random::normal({seq, H_hca, D_hca}) * 0.1f, mx::bfloat16);
        Array hca_sink = mx::zeros({H_hca}, mx::float32);
        std::vector<int32_t> pos_v(seq), lq_v(seq, 0);
        for (int i = 0; i < seq; ++i) pos_v[static_cast<size_t>(i)] = start_pos + i;
        Array pos_arr(pos_v.data(), {seq}, mx::int32);
        Array lq_arr(lq_v.data(), {seq}, mx::int32);
        const int swa_len = cfg.sliding_window - 1 + seq;
        Array swa_src = mx::astype(mx::random::normal({swa_len, D_hca}) * 0.1f, mx::bfloat16);
        const int32_t sm_v[2] = {0, start_pos - (cfg.sliding_window - 1)};
        Array swa_meta_arr(sm_v, {2}, mx::int32);
        std::vector<Array> swa_arrs{swa_src};
        Array hca_proto = mx::astype(mx::random::normal({hca_page_rows, D_hca}) * 0.1f, mx::bfloat16);
        std::vector<Array> hca_pages(static_cast<size_t>(hca_n_pages), hca_proto);
        const int32_t lpo_v[2] = {0, hca_n_pages};
        Array lane_page_off(lpo_v, {2}, mx::int32);

        Array q_abs = mx::astype(mx::random::normal({seq, H_mla, r_kv}) * 0.1f, mx::bfloat16);
        Array q_rope = mx::astype(mx::random::normal({seq, H_mla, rope_dim}) * 0.1f, mx::bfloat16);
        Array mla_sink = mx::zeros({H_mla}, mx::float32);
        std::vector<int32_t> sel_v(static_cast<size_t>(seq) * static_cast<size_t>(m_sel));
        for (int i = 0; i < seq; ++i) {
            const int pos = start_pos + i;
            const int old_lim = std::max(1, pos - near_w);
            const int stride = std::max(1, old_lim / topk_w);
            for (int j = 0; j < topk_w; ++j) {
                sel_v[static_cast<size_t>(i) * static_cast<size_t>(m_sel) + static_cast<size_t>(j)] =
                    std::min(old_lim - 1, j * stride);
            }
            for (int j = 0; j < near_w; ++j) {
                sel_v[static_cast<size_t>(i) * static_cast<size_t>(m_sel) + static_cast<size_t>(topk_w + j)] =
                    pos - near_w + 1 + j;
            }
        }
        Array sel_arr(sel_v.data(), {seq, m_sel}, mx::int32);
        Array mla_proto = mx::astype(mx::random::normal({mla_page_rows, r_kv + rope_dim}) * 0.1f, mx::bfloat16);
        mx::eval({q_rot, hca_sink, pos_arr, lq_arr, swa_src, swa_meta_arr, hca_proto, lane_page_off,
                  q_abs, q_rope, mla_sink, sel_arr, mla_proto});
        mx::synchronize();

        std::vector<std::unique_ptr<PagedBf16Page>> owned_pages;
        std::vector<const PagedBf16Page*> mla_pages;
        owned_pages.reserve(static_cast<size_t>(mla_n_pages));
        mla_pages.reserve(static_cast<size_t>(mla_n_pages));
        for (int p = 0; p < mla_n_pages; ++p) {
            auto pg = std::make_unique<PagedBf16Page>(mla_page_rows, r_kv + rope_dim);
            pg->rows = mla_proto;
            mla_pages.push_back(pg.get());
            owned_pages.push_back(std::move(pg));
        }

        auto run_chain = [&](int n_hca, int n_mla) -> Array {
            Array last(0.0f);
            bool has_last = false;
            for (int l = 0; l < n_hca; ++l) {
                Array q_in = has_last ? mx::depends({q_rot}, {last})[0] : q_rot;
                last = hca_run_chunked_splitk_swa(
                    cfg, q_in, hca_sink, pos_arr, lq_arr, swa_meta_arr, swa_arrs,
                    hca_pages, lane_page_off, hca_page_rows, 0, max_global);
                has_last = true;
            }
            for (int l = 0; l < n_mla; ++l) {
                Array qa_in = has_last ? mx::depends({q_abs}, {last})[0] : q_abs;
                last = detail::run_mla_sparse_splitk_decode(
                    qa_in, q_rope, mla_sink, sel_arr, pos_arr, mla_pages,
                    mla_page_rows, ctx, topk_w, r_kv, rope_dim, sm_scale);
                has_last = true;
            }
            return last;
        };

        auto bench_workload = [&](const char* wname, int n_hca, int n_mla) -> bool {
            auto run_arm = [&](bool arm_b, uint64_t& fences_out, Array* out_save) -> double {
                if (arm_b) unsetenv("VESPERFORGE_ERNIE55_SPLITK_PIPE");
                else setenv("VESPERFORGE_ERNIE55_SPLITK_PIPE", "1", 1);
                mx::synchronize();
                const uint64_t fb = detail::hca_splitk_pipe_fences + detail::mla_splitk_pipe_fences;
                const auto t0 = Clock::now();
                Array out = run_chain(n_hca, n_mla);
                mx::eval(out);
                mx::synchronize();
                const auto t1 = Clock::now();
                fences_out = (detail::hca_splitk_pipe_fences + detail::mla_splitk_pipe_fences) - fb;
                if (out_save) *out_save = out;
                return std::chrono::duration<double, std::milli>(t1 - t0).count();
            };

            // Warmup + 0-ULP + clean peak memory probe.
            uint64_t fa = 0, fb = 0;
            Array out_a(0.0f), out_b(0.0f);
            run_arm(false, fa, nullptr);
            run_arm(true, fb, nullptr);

            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            run_arm(false, fa, &out_a);
            const uint64_t peak_a = mx::get_peak_memory();

            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            run_arm(true, fb, &out_b);
            const uint64_t peak_b = mx::get_peak_memory();

            const int ulp = memcmp_equal(out_a, out_b) ? 0 : 1;

            std::vector<double> samples_a, samples_b;
            samples_a.reserve(kRounds * 2);
            samples_b.reserve(kRounds * 2);
            for (int r = 0; r < kRounds; ++r) {
                uint64_t tmp = 0;
                samples_a.push_back(run_arm(false, tmp, nullptr));
                samples_b.push_back(run_arm(true, tmp, nullptr));
                samples_b.push_back(run_arm(true, tmp, nullptr));
                samples_a.push_back(run_arm(false, tmp, nullptr));
            }

            const double med_a = median_ms(samples_a);
            const double med_b = median_ms(samples_b);
            const double speedup = med_a / med_b;
            const double peak_a_mib = static_cast<double>(peak_a) / kMiB;
            const double peak_b_mib = static_cast<double>(peak_b) / kMiB;
            const double delta_peak_mib = peak_b_mib - peak_a_mib;

            std::cout << std::fixed << std::setprecision(3)
                      << cell.label << "," << wname << "," << ctx << "," << seq << ","
                      << med_a << "," << med_b << "," << speedup << ","
                      << peak_a_mib << "," << peak_b_mib << "," << delta_peak_mib << ","
                      << fa << "," << fb << "," << ulp << "\n"
                      << std::flush;
            return ulp == 0;
        };

        if (!bench_workload("mla_6l", 0, 6)) return 1;
        if (ctx >= 1048576 && seq >= 16) {
            if (!bench_workload("hca_37l", 37, 0)) return 1;
        }
        if (!bench_workload("full_43l", 37, 6)) return 1;
    }

    unsetenv("VESPERFORGE_ERNIE55_SPLITK_PIPE");
    return 0;
}

void test_indexer_exact_nax_0ulp_and_adversarial() {
    std::cout << "[test] ERNIE 5.5 zero-ULP NAX sparse indexer parity and adversarial cases\n";
    std::mt19937 rng(8472027);

    auto count_diffs = [](const Array& a, const Array& b) -> uint64_t {
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval({ac, bc});
        if (ac.shape() != bc.shape() || ac.dtype() != bc.dtype()) return UINT64_MAX;
        const int32_t* pa = ac.data<int32_t>();
        const int32_t* pb = bc.data<int32_t>();
        uint64_t diffs = 0;
        const size_t n = ac.size();
        for (size_t i = 0; i < n; ++i) {
            if (pa[i] != pb[i]) ++diffs;
        }
        return diffs;
    };

    auto run_and_check = [&](const std::string& label,
                             const Ernie55AttnConfig& cfg,
                             const Array& iq,
                             const Array& u,
                             const PagedBf16Pool& pool,
                             const std::vector<int>& q_pos,
                             bool exact_lanes,
                             bool expect_dispatch) {
        const uint64_t before_off = indexer_detail::indexer_exact_nax_dispatches;
        Array ref_out = [&] {
            ScopedEnv env_off("VESPERFORGE_ERNIE55_INDEXER_NAX", "0");
            Array out = select_mla_dsa_indices(cfg, iq, u, pool, q_pos, exact_lanes);
            mx::eval(out);
            mx::synchronize();
            return out;
        }();
        check(indexer_detail::indexer_exact_nax_dispatches == before_off,
              label + " must not dispatch exact NAX when VESPERFORGE_ERNIE55_INDEXER_NAX=0");

        const uint64_t before_on = indexer_detail::indexer_exact_nax_dispatches;
        Array got_out = [&] {
            ScopedEnv env_on("VESPERFORGE_ERNIE55_INDEXER_NAX", "1");
            Array out = select_mla_dsa_indices(cfg, iq, u, pool, q_pos, exact_lanes);
            mx::eval(out);
            mx::synchronize();
            return out;
        }();
        if (expect_dispatch && mx::metal::is_nax_available()) {
            check(indexer_detail::indexer_exact_nax_dispatches > before_on,
                  label + " must dispatch exact NAX kernel by default");
        }
        const uint64_t diffs = count_diffs(got_out, ref_out);
        check(diffs == 0u, label + " exact NAX must match SIMD reference with 0 differences");
    };

    // 1. Multi-shape parity: rows = 1, 8, 16, 17, 64, 128 across single-chunk,
    //    multi-chunk (>16 pages), non-aligned tail pages, and causal boundaries.
    struct ShapeCase {
        const char* name;
        int rows;
        int h_idx;
        int page_rows;
        int start_pos;
        int topk;
        int win;
    };
    const std::vector<ShapeCase> shape_cases{
        {"rows1_1page_short", 1, 64, 256, 300, 2048, 128},
        {"rows1_multi_tail", 1, 64, 256, 4371, 2048, 128},
        {"rows8_nonaligned", 8, 64, 256, 2613, 2048, 128},
        {"rows16_exact_boundary", 16, 64, 256, 2170, 2048, 128},
        {"rows17_straddle_topk", 17, 64, 256, 2168, 2048, 128},
        {"rows64_h64_17pages", 64, 64, 256, 4219, 2048, 128},
        {"rows128_h16_nonaligned", 128, 16, 192, 3107, 2048, 128},
        {"rows17_topk64_small", 17, 64, 64, 1111, 64, 32},
    };
    for (const ShapeCase& sc : shape_cases) {
        Ernie55AttnConfig cfg;
        cfg.mla_sliding_window = sc.win;
        cfg.index_n_heads = sc.h_idx;
        cfg.index_head_dim = 128;
        cfg.index_topk = sc.topk;
        cfg.mla_page_rows = sc.page_rows;

        const int total_k = sc.start_pos + sc.rows;
        PagedBf16Pool pool(128, sc.page_rows,
                           ((total_k + sc.page_rows - 1) / sc.page_rows) * sc.page_rows);
        for (int off = 0; off < total_k; off += sc.page_rows) {
            const int take = std::min(sc.page_rows, total_k - off);
            Array pg = rand_bf16({take, 128}, rng, 0.35f);
            mx::eval(pg);
            pool.append(pg);
        }
        std::vector<Array> roots;
        pool.collect_roots(roots);
        mx::eval(roots);

        Array iq = rand_bf16({sc.rows, sc.h_idx, 128}, rng, 0.35f);
        Array u = rand_f32({sc.rows, sc.h_idx}, rng, 0.35f);
        mx::eval({iq, u});
        std::vector<int> q_pos(static_cast<size_t>(sc.rows));
        for (int i = 0; i < sc.rows; ++i) q_pos[static_cast<size_t>(i)] = sc.start_pos + i;

        run_and_check(std::string(sc.name) + "_exact", cfg, iq, u, pool, q_pos, true, true);
        run_and_check(std::string(sc.name) + "_auto", cfg, iq, u, pool, q_pos, false, true);
    }

    // 2. Adversarial cases across both single-chunk and 17-page multi-chunk pools.
    for (const bool multi_chunk : {false, true}) {
        const std::string tag = multi_chunk ? "multi17p_" : "single_";
        Ernie55AttnConfig cfg;
        cfg.mla_sliding_window = 64;
        cfg.index_n_heads = 64;
        cfg.index_head_dim = 128;
        cfg.index_topk = 256;
        cfg.mla_page_rows = multi_chunk ? 64 : 256;

        constexpr int rows = 17;
        const int start_pos = multi_chunk ? (16 * 64 + 37) : 600;
        const int total_k = start_pos + rows;
        std::vector<int> q_pos(static_cast<size_t>(rows));
        for (int i = 0; i < rows; ++i) q_pos[static_cast<size_t>(i)] = start_pos + i;

        auto make_pool = [&](const std::vector<float>& k_f32) {
            PagedBf16Pool pool(128, cfg.mla_page_rows,
                               ((total_k + cfg.mla_page_rows - 1) / cfg.mla_page_rows) * cfg.mla_page_rows);
            Array k_all = mx::astype(Array(k_f32.data(), {total_k, 128}, mx::float32), mx::bfloat16);
            mx::eval(k_all);
            for (int off = 0; off < total_k; off += cfg.mla_page_rows) {
                const int take = std::min(cfg.mla_page_rows, total_k - off);
                Array pg = mx::contiguous(mx::slice(k_all, {off, 0}, {off + take, 128}));
                mx::eval(pg);
                pool.append(pg);
            }
            std::vector<Array> roots;
            pool.collect_roots(roots);
            mx::eval(roots);
            return pool;
        };

        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<float> base_k(static_cast<size_t>(total_k) * 128u);
        for (float& v : base_k) v = dist(rng);
        PagedBf16Pool base_pool = make_pool(base_k);
        Array base_iq = rand_bf16({rows, 64, 128}, rng, 0.4f);
        Array base_u = rand_f32({rows, 64}, rng, 0.4f);
        mx::eval({base_iq, base_u});

        // 2a. Metal FTZ underflow weight u = 2^-70 (lossy_k == 0, lossy_q == 1).
        {
            std::vector<float> u_ftz(static_cast<size_t>(rows) * 64u, std::ldexp(1.0f, -70));
            Array u_arr(u_ftz.data(), {rows, 64}, mx::float32);
            mx::eval(u_arr);
            run_and_check(tag + "ftz_u_2m70", cfg, base_iq, u_arr, base_pool, q_pos, true, true);
        }

        // 2b. Large scale |x| > 2^60 on q, u, and k.
        {
            std::vector<float> q_big(static_cast<size_t>(rows) * 64u * 128u, 0.25f);
            q_big[0] = std::ldexp(1.0f, 62);
            Array iq_big = mx::astype(Array(q_big.data(), {rows, 64, 128}, mx::float32), mx::bfloat16);
            mx::eval(iq_big);
            run_and_check(tag + "scale_q_2p62", cfg, iq_big, base_u, base_pool, q_pos, true, true);

            std::vector<float> u_big(static_cast<size_t>(rows) * 64u, 0.25f);
            u_big[5] = std::ldexp(1.0f, 62);
            Array u_big_arr(u_big.data(), {rows, 64}, mx::float32);
            mx::eval(u_big_arr);
            run_and_check(tag + "scale_u_2p62", cfg, base_iq, u_big_arr, base_pool, q_pos, true, true);

            std::vector<float> k_big = base_k;
            k_big[128u * 17u + 3u] = std::ldexp(1.0f, 62);
            PagedBf16Pool big_pool = make_pool(k_big);
            run_and_check(tag + "scale_k_2p62", cfg, base_iq, base_u, big_pool, q_pos, true, true);
        }

        // 2c. Severe positive and negative cancellation around ReLU(0).
        {
            std::vector<float> q_can(static_cast<size_t>(rows) * 64u * 128u, 0.0f);
            std::vector<float> k_can(static_cast<size_t>(total_k) * 128u, 0.0f);
            for (int r = 0; r < rows; ++r) {
                for (int h = 0; h < 64; ++h) {
                    for (int d = 0; d < 128; ++d) {
                        const float s = (d < 64) ? 16.0f : -16.0f;
                        q_can[(static_cast<size_t>(r) * 64u + static_cast<size_t>(h)) * 128u +
                              static_cast<size_t>(d)] = s;
                    }
                }
            }
            for (int p = 0; p < total_k; ++p) {
                for (int d = 0; d < 128; ++d) {
                    float v = 1.0f;
                    if (d == 0) v = (p % 3 == 0) ? 1.0f : ((p % 3 == 1) ? 1.0078125f : 0.9921875f);
                    k_can[static_cast<size_t>(p) * 128u + static_cast<size_t>(d)] = v;
                }
            }
            Array iq_can = mx::astype(Array(q_can.data(), {rows, 64, 128}, mx::float32), mx::bfloat16);
            mx::eval(iq_can);
            PagedBf16Pool can_pool = make_pool(k_can);
            run_and_check(tag + "relu_cancellation", cfg, iq_can, base_u, can_pool, q_pos, true, true);
        }

        // 2d. Exact tie-break with identical scores (forces band overflow fallback).
        {
            std::vector<float> k_tie(static_cast<size_t>(total_k) * 128u, 0.25f);
            PagedBf16Pool tie_pool = make_pool(k_tie);
            Array iq_tie = mx::full({rows, 64, 128}, 0.5f, mx::bfloat16);
            Array u_tie = mx::full({rows, 64}, 1.0f, mx::float32);
            mx::eval({iq_tie, u_tie});
            run_and_check(tag + "all_ties", cfg, iq_tie, u_tie, tie_pool, q_pos, true, true);
        }

        // 2e. NaN and Inf poisoning in q, u, and k.
        {
            std::vector<float> q_nan(static_cast<size_t>(rows) * 64u * 128u, 0.25f);
            q_nan[128u * 3u + 7u] = std::numeric_limits<float>::quiet_NaN();
            q_nan[128u * 64u * 2u + 5u] = std::numeric_limits<float>::infinity();
            Array iq_nan = mx::astype(Array(q_nan.data(), {rows, 64, 128}, mx::float32), mx::bfloat16);
            mx::eval(iq_nan);
            run_and_check(tag + "nan_inf_q", cfg, iq_nan, base_u, base_pool, q_pos, true, true);

            std::vector<float> u_nan(static_cast<size_t>(rows) * 64u, 0.25f);
            u_nan[64u * 1u + 9u] = std::numeric_limits<float>::quiet_NaN();
            u_nan[64u * 4u + 2u] = -std::numeric_limits<float>::infinity();
            Array u_nan_arr(u_nan.data(), {rows, 64}, mx::float32);
            mx::eval(u_nan_arr);
            run_and_check(tag + "nan_inf_u", cfg, base_iq, u_nan_arr, base_pool, q_pos, true, true);

            std::vector<float> k_nan = base_k;
            k_nan[128u * 11u + 4u] = std::numeric_limits<float>::quiet_NaN();
            k_nan[128u * 29u + 8u] = std::numeric_limits<float>::infinity();
            PagedBf16Pool nan_pool = make_pool(k_nan);
            run_and_check(tag + "nan_inf_k", cfg, base_iq, base_u, nan_pool, q_pos, true, true);
        }

        // 2f. Non-contiguous lazy-sliced iq and u inputs.
        {
            Array iq_big = rand_bf16({rows * 2, 64, 128}, rng, 0.35f);
            Array u_big = rand_f32({rows * 2, 64}, rng, 0.35f);
            mx::eval({iq_big, u_big});
            Array iq_strided = mx::slice(iq_big, {0, 0, 0}, {rows * 2, 64, 128}, {2, 1, 1});
            Array u_strided = mx::slice(u_big, {0, 0}, {rows * 2, 64}, {2, 1});
            run_and_check(tag + "noncontig_qu", cfg, iq_strided, u_strided, base_pool, q_pos, true, true);
        }
    }

    std::cout << "[PASS] test_indexer_exact_nax_0ulp_and_adversarial\n";
}

int bench_indexer_nax_gate() {
    if (!mx::metal::is_nax_available()) {
        std::cerr << "FAIL: NAX GPU is required for indexer gate benchmark\n";
        return 1;
    }
    constexpr double kMiB = 1024.0 * 1024.0;
    constexpr int kRounds = 3;
    std::mt19937 rng(20270101);

    auto median_ms = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    struct Cell {
        const char* label;
        int v_len;
        int q_len;
    };
    const std::vector<Cell> cells{
        {"64K_Q1024", 65536, 1024},
        {"64K_Q2048", 65536, 2048},
        {"200K_Q1024", 200000, 1024},
        {"200K_Q2048", 200000, 2048},
    };

    std::cout << "cell,v_len,q_len,simd_ms,nax_ms,speedup,peak_simd_mib,peak_nax_mib,delta_peak_mib,diffs\n"
              << std::flush;

    for (const Cell& cell : cells) {
        Ernie55AttnConfig cfg;
        cfg.mla_sliding_window = 128;
        cfg.index_n_heads = 64;
        cfg.index_head_dim = 128;
        cfg.index_topk = 2048;
        cfg.mla_page_rows = 4096;

        const int total_k = cell.v_len + cell.q_len;
        PagedBf16Pool pool(128, cfg.mla_page_rows,
                           ((total_k + cfg.mla_page_rows - 1) / cfg.mla_page_rows) * cfg.mla_page_rows);
        for (int off = 0; off < total_k; off += cfg.mla_page_rows) {
            const int take = std::min(cfg.mla_page_rows, total_k - off);
            Array pg = rand_bf16({take, 128}, rng, 0.3f);
            mx::eval(pg);
            pool.append(pg);
        }
        std::vector<Array> roots;
        pool.collect_roots(roots);
        mx::eval(roots);

        Array iq = rand_bf16({cell.q_len, 64, 128}, rng, 0.3f);
        Array u = rand_f32({cell.q_len, 64}, rng, 0.3f);
        mx::eval({iq, u});
        std::vector<int> q_pos(static_cast<size_t>(cell.q_len));
        for (int i = 0; i < cell.q_len; ++i) q_pos[static_cast<size_t>(i)] = cell.v_len + i;

        auto run_arm = [&](bool nax_on, Array* capture_out) -> double {
            ScopedEnv env("VESPERFORGE_ERNIE55_INDEXER_NAX", nax_on ? "1" : "0");
            mx::synchronize();
            const auto t0 = std::chrono::steady_clock::now();
            Array out = select_mla_dsa_indices(cfg, iq, u, pool, q_pos, true);
            mx::eval(out);
            mx::synchronize();
            const auto t1 = std::chrono::steady_clock::now();
            if (capture_out != nullptr) *capture_out = std::move(out);
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };

        // Warmup both arms.
        (void)run_arm(false, nullptr);
        (void)run_arm(true, nullptr);

        Array out_simd(0.0f), out_nax(0.0f);
        mx::synchronize();
        mx::clear_cache();
        const uint64_t base_simd = mx::get_active_memory();
        mx::reset_peak_memory();
        (void)run_arm(false, &out_simd);
        const uint64_t peak_simd = mx::get_peak_memory();
        const uint64_t delta_simd = (peak_simd > base_simd) ? (peak_simd - base_simd) : 0u;

        mx::synchronize();
        mx::clear_cache();
        const uint64_t base_nax = mx::get_active_memory();
        mx::reset_peak_memory();
        (void)run_arm(true, &out_nax);
        const uint64_t peak_nax = mx::get_peak_memory();
        const uint64_t delta_nax = (peak_nax > base_nax) ? (peak_nax - base_nax) : 0u;

        uint64_t diffs = 0;
        {
            Array ac = mx::contiguous(out_simd);
            Array bc = mx::contiguous(out_nax);
            mx::eval({ac, bc});
            const int32_t* pa = ac.data<int32_t>();
            const int32_t* pb = bc.data<int32_t>();
            for (size_t i = 0; i < ac.size(); ++i) {
                if (pa[i] != pb[i]) ++diffs;
            }
        }
        out_simd = Array(0.0f);
        out_nax = Array(0.0f);

        std::vector<double> simd_ms, nax_ms;
        simd_ms.reserve(kRounds * 2);
        nax_ms.reserve(kRounds * 2);
        for (int r = 0; r < kRounds; ++r) {
            simd_ms.push_back(run_arm(false, nullptr));
            nax_ms.push_back(run_arm(true, nullptr));
            nax_ms.push_back(run_arm(true, nullptr));
            simd_ms.push_back(run_arm(false, nullptr));
        }

        const double med_simd = median_ms(simd_ms);
        const double med_nax = median_ms(nax_ms);
        const double speedup = med_simd / med_nax;
        const double peak_simd_mib = static_cast<double>(delta_simd) / kMiB;
        const double peak_nax_mib = static_cast<double>(delta_nax) / kMiB;
        std::cout << std::fixed << std::setprecision(3)
                  << cell.label << "," << cell.v_len << "," << cell.q_len << ","
                  << med_simd << "," << med_nax << "," << speedup << ","
                  << peak_simd_mib << "," << peak_nax_mib << "," << (peak_nax_mib - peak_simd_mib) << ","
                  << diffs << "\n"
                  << std::flush;
        if (diffs != 0u) return 1;
    }
    return 0;
}

int main(int argc, char** argv) {
    if (mx::default_device() != mx::Device::gpu) {
        std::cerr << "FAIL: Metal GPU device is required\n";
        return 1;
    }

    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench-splitk-pipe-gate") {
            const char* filter = (i + 1 < argc) ? argv[i + 1] : nullptr;
            return bench_splitk_pipe_gate(filter);
        }
        if (std::string_view(argv[i]) == "--bench-indexer-nax-gate") {
            return bench_indexer_nax_gate();
        }
    }

    test_config_and_zero_prealloc();
    test_paged_bf16_pool_single_pass_page_init();
    test_decode_vec8_reg_reuse_0ulp_and_guards();
    test_rope_and_hadamard_parity();
    test_vha_and_output_inv_rope();
    test_hca_c128_boundaries_and_rollback();
    test_mla_dsa_indexer_top2048_and_dedup();
    test_mla_dsa_sparse_vs_dense_and_full_pipeline();
    test_batch_w4_independence_and_parity();
    test_multi_page_16_plus_boundary();
    test_ref_parity_splitk_and_nan_pool();
    test_hca_q_rms_norm_bits_and_guards();
    test_fused_vha_q_rms_rope_and_gate_mul();
    test_vec_decode_and_indexer_bk32_0ulp();
    test_indexer_tile_pipeline_and_nax_guards();
    test_mla_splitk_direct_reduce_0ulp();
    test_splitk_chunked_pipe_0ulp_nan_pool_and_peak();
    test_splitk_pipe_working_set_gate_and_0ulp();
    test_radix_capture_boundaries_0ulp();
    test_radix_chunk_loop_0ulp_and_guards();
    test_radix_seg_multi_tg_0ulp_and_boundaries();
    test_radix_seg_refine_bin_and_core_aware_0ulp();
    test_fused_kv_latent_hca_and_indexer_k_prep();
    test_fused_indexer_q_and_strided_rope_0ulp();
    test_packed_hca_compressor_and_mla_indexer_0ulp();
    test_packed_fp8_prefill_projections();
    test_packed_dense_hca_compressor();
    test_mla_absorb_rows_0ulp_and_guards();
    test_vha_and_mla_absorb_lanes_0ulp_and_guards();
    test_vha_head_major_and_mla_prefill_uv_lanes();
    test_indexer_exact_nax_0ulp_and_adversarial();

    mx::synchronize();

    if (failures > 0) {
        std::cerr << "FAILED: " << failures << " checks failed\n";
        return 1;
    }
    std::cout << "ALL PASS: native_ernie55_attn\n";
    return 0;
}
