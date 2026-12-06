// Build on Apple silicon with MLX 0.32.5:
//   c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/moss_fp16_nax.cpp -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework Metal -framework Foundation -framework Accelerate \
//     -o target/moss_fp16_nax

#include "moss_fp16.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace mx = mlx::core;
using namespace vf::moss::fp16_nax;

namespace {

double rel_l2_vs_f64(const mx::array& cand, const std::vector<double>& ref_f64) {
    const auto c = mx::contiguous(mx::astype(cand, mx::float32));
    mx::eval(c);
    const float* cp = c.data<float>();
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < ref_f64.size(); ++i) {
        const double d = static_cast<double>(cp[i]) - ref_f64[i];
        num += d * d;
        den += ref_f64[i] * ref_f64[i];
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
}

std::vector<double> cpu_matmul_f64(const mx::array& a, const mx::array& b) {
    const auto a32 = mx::contiguous(mx::astype(a, mx::float32));
    const auto b32 = mx::contiguous(mx::astype(b, mx::float32));
    mx::eval(a32, b32);
    const int M = a32.shape(0), K = a32.shape(1), N = b32.shape(0);
    const float* ap = a32.data<float>();
    const float* bp = b32.data<float>();
    std::vector<double> out(static_cast<size_t>(M) * N, 0.0);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(ap[static_cast<size_t>(m) * K + k])
                    * static_cast<double>(bp[static_cast<size_t>(n) * K + k]);
            }
            out[static_cast<size_t>(m) * N + n] = acc;
        }
    }
    return out;
}

bool check_proj_case(const char* label, const mx::array& x, const mx::array& w,
                     int expected_ok, double max_rel_err) {
    std::vector<vf::Array> status_flags;
    const auto y = project_fp16_nax(x, w, nullptr, &status_flags);
    mx::eval(y, status_flags[0]);
    const int got_ok = status_flags[0].item<int32_t>();
    const auto ref = cpu_matmul_f64(x, w);
    const double err = rel_l2_vs_f64(y, ref);
    std::printf("proj %-32s ok=%d (want %d) rel_l2_f64=%.3e\n", label, got_ok, expected_ok, err);
    if (got_ok != expected_ok) {
        std::fprintf(stderr, "FAIL %s: status=%d want=%d\n", label, got_ok, expected_ok);
        return false;
    }
    if (!std::isfinite(err) || err > max_rel_err) {
        std::fprintf(stderr, "FAIL %s: rel_l2=%.3e > %.3e\n", label, err, max_rel_err);
        return false;
    }
    return true;
}

bool check_sdpa_case(const char* label, const mx::array& q, const mx::array& k, const mx::array& v,
                     int expected_ok, double max_rel_err) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(q.shape(2)));
    std::vector<vf::Array> ok_flags;
    const auto out = sdpa_prescaled_f16(q, k, v, scale, &ok_flags);
    mx::eval(out, ok_flags[0]);
    const int got_ok = ok_flags[0].item<int32_t>();
    if (got_ok != expected_ok) {
        std::fprintf(stderr, "FAIL %s: sdpa ok=%d want=%d\n", label, got_ok, expected_ok);
        return false;
    }
    const auto out_check = (got_ok == 0)
        ? sdpa_prescaled_f16(q, k, v, scale, nullptr)
        : out;
    const auto pack = [](const mx::array& a) {
        return mx::transpose(mx::expand_dims(a, 0), {0, 2, 1, 3});
    };
    const auto ref = mx::reshape(
        mx::transpose(mx::fast::scaled_dot_product_attention(pack(q), pack(k), pack(v), scale), {0, 2, 1, 3}),
        {q.shape(0), q.shape(1) * v.shape(2)});
    mx::eval(out_check, ref);
    const auto rel = mx::sqrt(mx::sum(mx::square(out_check - ref)))
        / mx::maximum(mx::sqrt(mx::sum(mx::square(ref))), mx::array(1e-30f));
    mx::eval(rel);
    const float err = rel.item<float>();
    std::printf("sdpa %-32s ok=%d (want %d) rel_l2_f32=%.3e\n", label, got_ok, expected_ok, err);
    if (!std::isfinite(err) || err > max_rel_err) {
        std::fprintf(stderr, "FAIL %s: rel_l2=%.3e > %.3e\n", label, err, max_rel_err);
        return false;
    }
    return true;
}

} // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    if (!available(mx::Device::gpu) || !sdpa_available(mx::Device::gpu)) {
        std::fprintf(stderr, "FP16 NAX not available on GPU\n");
        return 1;
    }

    bool ok = true;
    // 1. Edge tile shape + BF16/FP32 weights
    ok = ok && check_proj_case(
        "edge_67x128_bf16",
        mx::random::normal({67, 128}, mx::float32, mx::random::key(1)),
        mx::astype(mx::random::normal({96, 128}, mx::float32, mx::random::key(2)), mx::bfloat16),
        1, 5e-3);
    // 2. Overflow prevention: x ~ 1e5, w ~ 1e5 (each overflows FP16 without prescaling)
    ok = ok && check_proj_case(
        "overflow_1e5_x_1e5",
        mx::random::normal({64, 128}, mx::float32, mx::random::key(3)) * 1e5f,
        mx::random::normal({64, 128}, mx::float32, mx::random::key(4)) * 1e5f,
        1, 2e-3);
    // 3. Underflow & subnormal prevention: x ~ 1e-7, w ~ 1e-7
    ok = ok && check_proj_case(
        "underflow_1e-7_x_1e-7",
        mx::random::normal({64, 128}, mx::float32, mx::random::key(5)) * 1e-7f,
        mx::random::normal({64, 128}, mx::float32, mx::random::key(6)) * 1e-7f,
        1, 2e-3);
    // 4. High dynamic range across rows -> must fall back without clamping
    {
        auto w = mx::random::normal({64, 128}, mx::float32, mx::random::key(7)) * 1e-4f;
        auto big_row = mx::random::normal({1, 128}, mx::float32, mx::random::key(8)) * 1e5f;
        w = mx::slice_update(w, big_row, {0, 0}, {1, 128});
        auto x = mx::random::normal({64, 128}, mx::float32, mx::random::key(9));
        ok = ok && check_proj_case("oob_row_disparity_1e9", x, w, 0, 1e-5);
    }
    // 5. Extreme spike within a single row -> must fall back without clamping
    {
        auto w = mx::random::normal({64, 128}, mx::float32, mx::random::key(10)) * 1e-4f;
        w = mx::slice_update(w, mx::array({1e7f}, {1, 1}, mx::float32), {0, 0}, {1, 1});
        auto x = mx::random::normal({64, 128}, mx::float32, mx::random::key(11));
        ok = ok && check_proj_case("oob_single_spike_1e11", x, w, 0, 1e-5);
    }
    // 6. Extreme exponent outside safe FP32 ldexp bounds (w ~ 1e-35 -> exp < -110) -> fallback
    ok = ok && check_proj_case(
        "oob_exp_extreme_1e35_1e-35",
        mx::random::normal({64, 128}, mx::float32, mx::random::key(12)) * 1e35f,
        mx::random::normal({64, 128}, mx::float32, mx::random::key(13)) * 1e-35f,
        0, 1e-5);

    // 7. SDPA cases
    ok = ok && check_sdpa_case(
        "sdpa_normal",
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(20)),
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(21)),
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(22)),
        1, 2e-3);
    ok = ok && check_sdpa_case(
        "sdpa_v_huge_1e5_qk_balanced",
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(23)) * 1e5f,
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(24)) * 1e-5f,
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(25)) * 1e5f,
        1, 2e-3);
    ok = ok && check_sdpa_case(
        "sdpa_v_tiny_1e-7",
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(26)),
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(27)),
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(28)) * 1e-7f,
        1, 2e-3);
    ok = ok && check_sdpa_case(
        "sdpa_oob_qk_both_1e5",
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(29)) * 1e5f,
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(30)) * 1e5f,
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(31)),
        0, 1e-5);

    if (!ok) return 1;

    // Microbenchmark: MOSS 512x512 paired shape (2*1024 + 256 ~ 2304 rows) & 1024x1024 (4352 / 8450 rows)
    const int bench_shapes[3][3] = {
        {4352, 9216, 3072},
        {4352, 3072, 8192},
        {8450, 16384, 3072},
    };
    for (auto& s : bench_shapes) {
        const int M = s[0], N = s[1], K = s[2];
        const auto x = mx::random::normal({M, K}, mx::float32, mx::random::key(40));
        const auto w = mx::astype(mx::random::normal({N, K}, mx::float32, mx::random::key(41)), mx::bfloat16);
        const auto w_cached = prescale_2d(w);
        mx::eval(x, w, w_cached.fp16, w_cached.meta);

        for (int i = 0; i < 3; ++i) {
            auto r0 = mx::matmul(x, mx::transpose(mx::astype(w, mx::float32)));
            auto r1 = project_fp16_nax(x, w, &w_cached);
            mx::eval(r0, r1);
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 10; ++i) {
            auto r0 = mx::matmul(x, mx::transpose(mx::astype(w, mx::float32)));
            mx::eval(r0);
        }
        double ms_fp32 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10.0;

        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 10; ++i) {
            auto r1 = project_fp16_nax(x, w, &w_cached);
            mx::eval(r1);
        }
        double ms_fp16 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10.0;
        std::printf("bench proj [%d x %d x %d]: stock_tf32=%.3f ms (%.2f TF/s) | prescaled_fp16=%.3f ms (%.2f TF/s) | speedup=%.3fx\n",
                    M, N, K, ms_fp32, (2.0 * M * N * K) / (ms_fp32 * 1e9),
                    ms_fp16, (2.0 * M * N * K) / (ms_fp16 * 1e9), ms_fp32 / ms_fp16);
    }

    // Bench SDPA [4352, 24, 128] (one paired branch or 1024^2 branch)
    {
        const int L = 4352, H = 24, D = 128;
        const auto q = mx::random::normal({L, H, D}, mx::float32, mx::random::key(50));
        const auto k = mx::random::normal({L, H, D}, mx::float32, mx::random::key(51));
        const auto v = mx::random::normal({L, H, D}, mx::float32, mx::random::key(52));
        const float scale = 1.0f / std::sqrt(float(D));
        mx::eval(q, k, v);
        auto pack = [](const mx::array& a) { return mx::transpose(mx::expand_dims(a, 0), {0, 2, 1, 3}); };
        for (int i = 0; i < 3; ++i) {
            std::vector<vf::Array> flags;
            auto y0 = mx::fast::scaled_dot_product_attention(pack(q), pack(k), pack(v), scale);
            auto y1 = sdpa_prescaled_f16(q, k, v, scale, &flags);
            mx::eval(y0, y1, flags[0]);
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 10; ++i) {
            auto y0 = mx::fast::scaled_dot_product_attention(pack(q), pack(k), pack(v), scale);
            mx::eval(y0);
        }
        double ms32 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10.0;
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 10; ++i) {
            std::vector<vf::Array> flags;
            auto y1 = sdpa_prescaled_f16(q, k, v, scale, &flags);
            mx::eval(y1, flags[0]);
        }
        double ms16 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10.0;
        std::printf("bench sdpa [%d x %d x %d]: stock_f32=%.3f ms | prescaled_f16=%.3f ms | speedup=%.3fx\n",
                    L, H, D, ms32, ms16, ms32 / ms16);
    }

    // Compact 2-layer stock-geometry DiT block ablation benchmark (512^2 paired rows = 2176, hidden=3072, ffn=8192, 24x128).
    {
        const int R = 2176, H_DIM = 3072, FFN = 8192, HEADS = 24, D_HEAD = 128, NLAYERS = 2;
        struct BlockW {
            mx::array w_qkv, w_o, w_gu, w_down;
            mx::array n1, n2, s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp;
            PrescaledTensor c_qkv, c_o, c_gu, c_down;
        };
        std::vector<BlockW> blocks;
        blocks.reserve(NLAYERS);
        auto mk_bf16 = [](const mx::Shape& sh, uint64_t seed, float sc) {
            return mx::astype(mx::random::normal(sh, mx::float32, mx::random::key(seed)) * sc, mx::bfloat16);
        };
        for (int l = 0; l < NLAYERS; ++l) {
            const uint64_t b = 1000 + l * 32;
            auto w_qkv = mk_bf16({3 * H_DIM, H_DIM}, b + 0, 0.02f);
            auto w_o = mk_bf16({H_DIM, H_DIM}, b + 1, 0.02f);
            auto w_gu = mk_bf16({2 * FFN, H_DIM}, b + 2, 0.02f);
            auto w_down = mk_bf16({H_DIM, FFN}, b + 3, 0.02f);
            auto c_qkv = prescale_2d(w_qkv);
            auto c_o = prescale_2d(w_o);
            auto c_gu = prescale_2d(w_gu);
            auto c_down = prescale_2d(w_down);
            BlockW bw{
                std::move(w_qkv),
                std::move(w_o),
                std::move(w_gu),
                std::move(w_down),
                mx::ones({H_DIM}, mx::float32),
                mx::ones({H_DIM}, mx::float32),
                mx::random::normal({1, H_DIM}, mx::float32, mx::random::key(b + 4)) * 0.05f,
                mx::random::normal({1, H_DIM}, mx::float32, mx::random::key(b + 5)) * 0.05f,
                mx::ones({1, H_DIM}, mx::float32) * 0.25f,
                mx::random::normal({1, H_DIM}, mx::float32, mx::random::key(b + 6)) * 0.05f,
                mx::random::normal({1, H_DIM}, mx::float32, mx::random::key(b + 7)) * 0.05f,
                mx::ones({1, H_DIM}, mx::float32) * 0.25f,
                std::move(c_qkv),
                std::move(c_o),
                std::move(c_gu),
                std::move(c_down),
            };
            mx::eval(bw.w_qkv, bw.w_o, bw.w_gu, bw.w_down,
                     bw.c_qkv.fp16, bw.c_qkv.meta, bw.c_o.fp16, bw.c_o.meta,
                     bw.c_gu.fp16, bw.c_gu.meta, bw.c_down.fp16, bw.c_down.meta,
                     bw.s_msa, bw.sc_msa, bw.g_msa, bw.s_mlp, bw.sc_mlp, bw.g_mlp);
            blocks.push_back(std::move(bw));
        }
        const auto x0 = mx::random::normal({R, H_DIM}, mx::float32, mx::random::key(2026));
        mx::eval(x0);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D_HEAD));

        auto run_stack = [&](bool use_proj, bool use_sdpa) {
            mx::array x = x0;
            std::vector<vf::Array> proj_flags;
            std::vector<vf::Array> sdpa_flags;
            for (const auto& bw : blocks) {
                const auto h1 = mx::fast::rms_norm(x, bw.n1, 1e-6f) * (1.0f + bw.sc_msa) + bw.s_msa;
                const auto qkv = use_proj
                    ? project_fp16_nax(h1, bw.w_qkv, &bw.c_qkv, &proj_flags)
                    : mx::matmul(h1, mx::transpose(mx::astype(bw.w_qkv, mx::float32)));
                const auto q = mx::reshape(mx::slice(qkv, {0, 0}, {R, H_DIM}), {R, HEADS, D_HEAD});
                const auto k = mx::reshape(mx::slice(qkv, {0, H_DIM}, {R, 2 * H_DIM}), {R, HEADS, D_HEAD});
                const auto v = mx::reshape(mx::slice(qkv, {0, 2 * H_DIM}, {R, 3 * H_DIM}), {R, HEADS, D_HEAD});
                mx::array attn_out = use_sdpa
                    ? sdpa_prescaled_f16(q, k, v, attn_scale, &sdpa_flags)
                    : mx::reshape(
                        mx::transpose(
                            mx::fast::scaled_dot_product_attention(
                                mx::transpose(mx::expand_dims(q, 0), {0, 2, 1, 3}),
                                mx::transpose(mx::expand_dims(k, 0), {0, 2, 1, 3}),
                                mx::transpose(mx::expand_dims(v, 0), {0, 2, 1, 3}),
                                attn_scale),
                            {0, 2, 1, 3}),
                        {R, H_DIM});
                const auto o = use_proj
                    ? project_fp16_nax(attn_out, bw.w_o, &bw.c_o, &proj_flags)
                    : mx::matmul(attn_out, mx::transpose(mx::astype(bw.w_o, mx::float32)));
                x = x + bw.g_msa * o;
                const auto h2 = mx::fast::rms_norm(x, bw.n2, 1e-6f) * (1.0f + bw.sc_mlp) + bw.s_mlp;
                const auto gu = use_proj
                    ? project_fp16_nax(h2, bw.w_gu, &bw.c_gu, &proj_flags)
                    : mx::matmul(h2, mx::transpose(mx::astype(bw.w_gu, mx::float32)));
                const auto gate = mx::slice(gu, {0, 0}, {R, FFN});
                const auto up = mx::slice(gu, {0, FFN}, {R, 2 * FFN});
                const auto silu_up = (gate * mx::sigmoid(gate)) * up;
                const auto down = use_proj
                    ? project_fp16_nax(silu_up, bw.w_down, &bw.c_down, &proj_flags)
                    : mx::matmul(silu_up, mx::transpose(mx::astype(bw.w_down, mx::float32)));
                x = x + bw.g_mlp * down;
            }
            if (!sdpa_flags.empty()) {
                mx::eval(x, mx::all(mx::concatenate(sdpa_flags, 0)));
            } else if (!proj_flags.empty()) {
                mx::eval(x, mx::concatenate(proj_flags, 0));
            } else {
                mx::eval(x);
            }
            return x;
        };

        const auto ref_out = run_stack(false, false);
        struct AblMode { const char* name; bool proj; bool sdpa; };
        const AblMode modes[] = {
            {"stock_fp32", false, false},
            {"fp16_proj_only", true, false},
            {"fp16_sdpa_only", false, true},
            {"fp16_proj_and_sdpa", true, true},
        };
        double baseline_ms = 0.0;
        for (const auto& m : modes) {
            for (int i = 0; i < 2; ++i) {
                (void)run_stack(m.proj, m.sdpa);
            }
            auto t0 = std::chrono::steady_clock::now();
            mx::array last(0.0f);
            for (int i = 0; i < 5; ++i) {
                last = run_stack(m.proj, m.sdpa);
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 5.0;
            if (!m.proj && !m.sdpa) {
                baseline_ms = ms;
            }
            const auto rel = mx::sqrt(mx::sum(mx::square(last - ref_out)))
                / mx::maximum(mx::sqrt(mx::sum(mx::square(ref_out))), mx::array(1e-30f));
            const auto fin = mx::all(mx::isfinite(last));
            mx::eval(rel, fin);
            const float err = rel.item<float>();
            const bool is_fin = fin.item<bool>();
            std::printf("dit_2layer_%-18s ms=%.3f speedup=%.3fx rel_l2=%.3e finite=%d\n",
                        m.name, ms, baseline_ms / ms, err, is_fin ? 1 : 0);
            if (!is_fin || err > 1e-2f) {
                std::fprintf(stderr, "FAIL dit_2layer_%s\n", m.name);
                return 1;
            }
        }
    }

    std::printf("ALL moss_fp16_nax checks PASSED\n");
    return 0;
}
