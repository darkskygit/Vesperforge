// Synthetic parity suite for the shared image projection and Conference-4
// W8A8 INT8 engine (Radix-4 H_256 rotation, fused per-row quantization across
// register single-pass and wide two-pass paths, Metal SIMD and Metal 4 NAX
// W8A8 matmul, shared activations, unrotated LoRA bypass, inverse-H_256
// embedding gather, and fail-closed metadata checks).
//
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_image_projection.cpp \
//     native/image_projection.cpp -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" \
//     -lmlx -lobjc -framework Foundation -framework Metal -o target/native_image_projection
//   target/native_image_projection

#include "image_projection.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace vf;
using namespace vf::image_proj;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    } else {
        std::printf("PASS %s\n", what);
    }
}

Array make_comfy_quant_u8(const std::string& json) {
    std::vector<uint8_t> bytes(json.begin(), json.end());
    return Array(bytes.data(), {static_cast<int>(bytes.size())}, mx::uint8);
}

Array default_comfy_quant() {
    return make_comfy_quant_u8(
        R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256})");
}

bool bit_equal_f32(const Array& a, const Array& b) {
    if (a.shape() != b.shape()) {
        return false;
    }
    const auto ac = mx::contiguous(mx::astype(a, mx::float32));
    const auto bc = mx::contiguous(mx::astype(b, mx::float32));
    mx::eval(ac, bc);
    return std::memcmp(ac.data<float>(), bc.data<float>(), ac.size() * sizeof(float)) == 0;
}

float max_abs_diff_f32(const Array& a, const Array& b) {
    const auto diff = mx::abs(mx::astype(a, mx::float32) - mx::astype(b, mx::float32));
    const auto m = mx::max(diff);
    mx::eval(m);
    return m.item<float>();
}

// Independent CPU FP64 Conference-4 H_256 = (1/16) H_4^{\otimes 4} reference.
std::vector<double> cpu_conference_h256(const float* src, int rows, int k) {
    const int groups = k / 256;
    std::vector<double> out(static_cast<size_t>(rows) * static_cast<size_t>(k));
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < groups; ++g) {
            const size_t base = (static_cast<size_t>(r) * groups + g) * 256;
            double buf[256];
            for (int i = 0; i < 256; ++i) {
                buf[i] = static_cast<double>(src[base + i]);
            }
            for (int stride : {1, 4, 16, 64}) {
                const int block = stride * 4;
                for (int off = 0; off < 256; off += block) {
                    for (int j = 0; j < stride; ++j) {
                        const int i0 = off + j;
                        const int i1 = i0 + stride;
                        const int i2 = i1 + stride;
                        const int i3 = i2 + stride;
                        const double x0 = buf[i0];
                        const double x1 = buf[i1];
                        const double x2 = buf[i2];
                        const double x3 = buf[i3];
                        const double s = x0 + x1 + x2 + x3;
                        buf[i0] = s - 2.0 * x3;
                        buf[i1] = s - 2.0 * x2;
                        buf[i2] = s - 2.0 * x1;
                        buf[i3] = s - 2.0 * x0;
                    }
                }
            }
            for (int i = 0; i < 256; ++i) {
                out[base + i] = buf[i] * 0.0625;
            }
        }
    }
    return out;
}

// Independent CPU FP64 Sylvester H_2^{\otimes 8} / 16 reference (must differ from Conference-4).
std::vector<double> cpu_sylvester_h256(const float* src, int rows, int k) {
    const int groups = k / 256;
    std::vector<double> out(static_cast<size_t>(rows) * static_cast<size_t>(k));
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < groups; ++g) {
            const size_t base = (static_cast<size_t>(r) * groups + g) * 256;
            double buf[256];
            for (int i = 0; i < 256; ++i) {
                buf[i] = static_cast<double>(src[base + i]);
            }
            for (int stride = 1; stride < 256; stride <<= 1) {
                for (int i = 0; i < 256; ++i) {
                    if ((i & stride) == 0) {
                        const double a = buf[i];
                        const double b = buf[i + stride];
                        buf[i] = a + b;
                        buf[i + stride] = a - b;
                    }
                }
            }
            for (int i = 0; i < 256; ++i) {
                out[base + i] = buf[i] * 0.0625;
            }
        }
    }
    return out;
}

// Exact CPU int64/double reference for per-row W8A8 matmul.
std::vector<float> cpu_w8a8_ref(const int8_t* a, const float* x_scale, const int8_t* b,
                                const float* w_scale, const float* bias, int M, int N, int K) {
    std::vector<float> out(static_cast<size_t>(M) * static_cast<size_t>(N));
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            int64_t dot = 0;
            const int8_t* ap = a + static_cast<size_t>(m) * K;
            const int8_t* bp = b + static_cast<size_t>(n) * K;
            for (int c = 0; c < K; ++c) {
                dot += static_cast<int64_t>(ap[c]) * static_cast<int64_t>(bp[c]);
            }
            double val = (static_cast<double>(dot) * static_cast<double>(x_scale[m])) * static_cast<double>(w_scale[n]);
            if (bias != nullptr) {
                val += static_cast<double>(bias[n]);
            }
            out[static_cast<size_t>(m) * N + n] = static_cast<float>(val);
        }
    }
    return out;
}

struct ScopedEnvVar {
    const char* name;
    bool had_old = false;
    std::string old_val;

    ScopedEnvVar(const char* n, const char* v) : name(n) {
        if (const char* cur = std::getenv(name)) {
            had_old = true;
            old_val = cur;
        }
        if (v != nullptr) {
            setenv(name, v, 1);
        } else {
            unsetenv(name);
        }
    }

    ~ScopedEnvVar() {
        if (had_old) {
            setenv(name, old_val.c_str(), 1);
        } else {
            unsetenv(name);
        }
    }
};

void test_conference_h256_math_and_involutory() {
    const Array x = mx::random::normal({3, 2, 1024}, mx::float32, 0.0f, 1.5f, mx::random::key(101));
    const Array y = apply_conference_h256(x);
    const Array inv = apply_conference_h256(y);
    const Array xc = mx::contiguous(x);
    const Array yc = mx::contiguous(y);
    mx::eval(xc, yc, inv);

    const auto cpu_conf = cpu_conference_h256(xc.data<float>(), 6, 1024);
    const auto cpu_sylv = cpu_sylvester_h256(xc.data<float>(), 6, 1024);

    double max_err_fp64 = 0.0;
    double max_diff_sylv = 0.0;
    const float* yp = yc.data<float>();
    for (size_t i = 0; i < cpu_conf.size(); ++i) {
        max_err_fp64 = std::max(max_err_fp64, std::fabs(static_cast<double>(yp[i]) - cpu_conf[i]));
        max_diff_sylv = std::max(max_diff_sylv, std::fabs(static_cast<double>(yp[i]) - cpu_sylv[i]));
    }
    const float inv_err = max_abs_diff_f32(x, inv);

    check(max_err_fp64 <= 1e-5, "conference_h256_matches_cpu_fp64_1e-5");
    check(inv_err <= 1e-6f, "conference_h256_involutory_1e-6");
    check(max_diff_sylv > 0.2, "conference_h256_explicitly_differs_from_sylvester");

    // Verify BF16 3D input parity through both apply_conference_h256 and rotate_quantize_h256
    const Array x_bf16 = mx::astype(
        mx::random::normal({2, 7, 512}, mx::float32, 0.0f, 0.75f, mx::random::key(102)),
        mx::bfloat16);
    const Array y_bf16 = apply_conference_h256(x_bf16);
    const Array y_f32_ref = apply_conference_h256(mx::astype(x_bf16, mx::float32));
    const auto qx_bf16 = rotate_quantize_h256(x_bf16);
    const auto qx_f32 = rotate_quantize_h256(mx::astype(x_bf16, mx::float32));
    check(bit_equal_f32(y_bf16, y_f32_ref) &&
              bit_equal_f32(qx_bf16.x_q, qx_f32.x_q) &&
              bit_equal_f32(qx_bf16.x_scale, qx_f32.x_scale),
          "conference_h256_and_rotate_quantize_bf16_3d_0ulp");
}

void test_rotate_quantize_h256_parity_and_zero_row() {
    // Cover odd group count (G=1, 3), standard register path (G=4, 24),
    // and wide two-pass path (G=38 K=9728, G=64 K=16384).
    const int ks[] = {256, 768, 1024, 6144, 9728, 16384};
    float max_scale_err = 0.0f;
    int max_q_diff = 0;
    bool zero_row_ok = true;
    bool shape_ok = true;

    for (int k : ks) {
        const int rows = 4;
        std::vector<float> x_vals(static_cast<size_t>(rows * k));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < k; ++c) {
                if (r == 2) {
                    x_vals[static_cast<size_t>(r * k + c)] = 0.0f;
                } else {
                    const float angle = static_cast<float>((r * 131 + c * 17) % 997) * 0.013f;
                    x_vals[static_cast<size_t>(r * k + c)] =
                        std::sin(angle) * (0.25f + 0.1f * static_cast<float>((c / 256) % 7));
                }
            }
        }
        const Array x(x_vals.data(), {rows, k}, mx::float32);
        const auto qx = rotate_quantize_h256(x);
        if (qx.x_q.shape() != mx::Shape{rows, k} || qx.x_scale.shape() != mx::Shape{rows, 1}) {
            shape_ok = false;
            break;
        }
        const Array qc = mx::contiguous(qx.x_q);
        const Array sc = mx::contiguous(qx.x_scale);
        mx::eval(qc, sc);

        const auto rot_ref = cpu_conference_h256(x_vals.data(), rows, k);
        const int8_t* qp = qc.data<int8_t>();
        const float* sp = sc.data<float>();

        for (int r = 0; r < rows; ++r) {
            const size_t base = static_cast<size_t>(r) * k;
            double amax = 0.0;
            for (int c = 0; c < k; ++c) {
                amax = std::max(amax, std::fabs(rot_ref[base + c]));
            }
            const float ref_scale = std::max(static_cast<float>(amax / 127.0), 1e-12f);
            max_scale_err = std::max(max_scale_err, std::fabs(sp[r] - ref_scale));
            for (int c = 0; c < k; ++c) {
                const float qf = std::clamp(std::rint(static_cast<float>(rot_ref[base + c]) / ref_scale),
                                            -127.0f, 127.0f);
                const int q_ref = static_cast<int>(qf);
                const int q_got = static_cast<int>(qp[base + c]);
                max_q_diff = std::max(max_q_diff, std::abs(q_got - q_ref));
                if (r == 2 && (q_got != 0 || sp[r] != 1e-12f)) {
                    zero_row_ok = false;
                }
            }
        }
    }
    check(shape_ok && max_scale_err <= 1e-6f && max_q_diff <= 1,
          "rotate_quantize_h256_reg_and_twopass_matches_cpu_fp64");
    check(zero_row_ok, "rotate_quantize_h256_zero_row_safe_floor");
}

void test_rms_modulate_rotate_quantize_matches_unfused() {
    bool exact = true;
    for (const int width : {256, 768, 4096, 6144, 8192}) {
        const auto x = mx::random::normal({9, width}, mx::float32, mx::random::key(601));
        const auto weight = 1.0f + mx::random::normal({width}, mx::float32, mx::random::key(604));
        const auto normed = mx::fast::rms_norm(x, weight, 1e-6f);
        const auto gain = 1.0f + mx::random::normal({1, width}, mx::float32, mx::random::key(602));
        const auto shift = mx::random::normal({1, width}, mx::float32, mx::random::key(603));
        for (const mx::Dtype dtype : {mx::float32, mx::bfloat16, mx::float16}) {
            const auto modulated = mx::astype(gain * normed + shift, dtype);
            const auto stock = rotate_quantize_h256(modulated);
            const auto fused = rms_modulate_rotate_quantize_h256(x, weight, gain, shift, 1e-6f, modulated);
            exact &= mx::array_equal(stock.x_q, fused.x_q).item<bool>();
            exact &= mx::array_equal(mx::view(stock.x_scale, mx::uint32),
                                     mx::view(fused.x_scale, mx::uint32)).item<bool>();
        }
    }
    check(exact, "rms_adaln_rotation_quantization_matches_unfused_at_0_ulp");
}

void test_swiglu_and_mul_gate_rotate_quantize_0_ulp() {
    bool swiglu_ok = true;
    bool mul_gate_ok = true;
    uint32_t seed = 620;

    // Cover reg single-pass (K <= 8192) and wide two-pass (K > 8192), 2D and 3D,
    // across float32, bfloat16, and float16.
    const std::vector<std::pair<mx::Shape, mx::Dtype>> cases = {
        {{7, 256}, mx::float32},
        {{7, 768}, mx::bfloat16},
        {{5, 6144}, mx::bfloat16},
        {{3, 9728}, mx::bfloat16},
        {{2, 16384}, mx::bfloat16},
        {{2, 3, 512}, mx::float16},
        {{2, 2, 9728}, mx::float32},
    };
    for (const auto& [shape, dt] : cases) {
        const Array g_raw = mx::random::normal(shape, mx::float32, 0.0f, 1.5f, mx::random::key(seed++));
        const Array u_raw = mx::random::normal(shape, mx::float32, 0.0f, 1.2f, mx::random::key(seed++));
        const Array gate = dt == mx::float32 ? g_raw : mx::astype(g_raw, dt);
        const Array up = dt == mx::float32 ? u_raw : mx::astype(u_raw, dt);

        const Array swiglu_unfused = (gate * mx::sigmoid(gate)) * up;
        const auto swiglu_ref = rotate_quantize_h256(swiglu_unfused);
        const auto swiglu_fused = swiglu_rotate_quantize_h256(gate, up, dt);
        swiglu_ok &= mx::array_equal(swiglu_ref.x_q, swiglu_fused.x_q).item<bool>();
        swiglu_ok &= mx::array_equal(mx::view(swiglu_ref.x_scale, mx::uint32),
                                     mx::view(swiglu_fused.x_scale, mx::uint32)).item<bool>();

        const Array sig_gate = mx::sigmoid(gate);
        const Array mul_unfused = up * sig_gate;
        const auto mul_ref = rotate_quantize_h256(mul_unfused);
        const auto mul_fused = mul_gate_rotate_quantize_h256(up, sig_gate, dt);
        mul_gate_ok &= mx::array_equal(mul_ref.x_q, mul_fused.x_q).item<bool>();
        mul_gate_ok &= mx::array_equal(mx::view(mul_ref.x_scale, mx::uint32),
                                       mx::view(mul_fused.x_scale, mx::uint32)).item<bool>();
    }
    check(swiglu_ok, "swiglu_rotate_quantize_h256_matches_unfused_0_ulp");
    check(mul_gate_ok, "mul_gate_rotate_quantize_h256_matches_unfused_0_ulp");

    // Non-finite propagation on both reg (K=512) and twopass (K=9728) fused paths.
    bool nonfinite_ok = true;
    for (int k : {512, 9728}) {
        std::vector<float> gv(static_cast<size_t>(3 * k), 0.5f);
        std::vector<float> uv(static_cast<size_t>(3 * k), 0.25f);
        gv[17] = std::numeric_limits<float>::quiet_NaN();
        uv[static_cast<size_t>(k + 33)] = std::numeric_limits<float>::infinity();
        const Array g(gv.data(), {3, k}, mx::float32);
        const Array u(uv.data(), {3, k}, mx::float32);
        for (const auto& q : {swiglu_rotate_quantize_h256(g, u, mx::float32),
                              mul_gate_rotate_quantize_h256(g, u, mx::float32)}) {
            const Array sc = mx::contiguous(q.x_scale);
            mx::eval(sc);
            const float* sp = sc.data<float>();
            if (!std::isnan(sp[0]) || !std::isnan(sp[1]) || !std::isfinite(sp[2])) {
                nonfinite_ok = false;
            }
        }
    }
    check(nonfinite_ok, "fused_swiglu_and_mul_gate_propagate_nonfinite");

    // Passing unpopulated x_orig from fused quantization into linear_w8a8 with LoRA must fail closed.
    bool lora_guard_ok = false;
    {
        const Array g = mx::ones({4, 256}, mx::bfloat16);
        const Array u = mx::ones({4, 256}, mx::bfloat16);
        const auto qx = swiglu_rotate_quantize_h256(g, u, mx::bfloat16);
        Weights w;
        w.tensors.emplace("lg.weight", mx::ones({32, 256}, mx::int8));
        w.tensors.emplace("lg.weight_scale", mx::ones({32}, mx::float32));
        w.tensors.emplace("lg.comfy_quant", default_comfy_quant());
        const std::vector<LoraBypass> loras{
            LoraBypass(mx::ones({4, 256}, mx::float32), mx::ones({32, 4}, mx::float32), 1.0f),
        };
        try {
            (void)linear_w8a8(qx, w, "lg", mx::bfloat16, loras);
        } catch (const std::runtime_error&) {
            lora_guard_ok = true;
        }
    }
    check(lora_guard_ok, "linear_w8a8_rejects_fused_quant_with_lora_bypass");
}

void test_w8a8_offset_and_nan_poison_0_ulp() {
    if (mx::metal::is_nax_available()) {
        check(w8a8_nax_available(mx::Device::gpu), "w8a8_nax_probe_passed_on_nax_gpu");
    }

    auto verify_default_0ulp = [](const RotatedQuantActivation& qx,
                                  const Weights& w,
                                  const std::string& prefix,
                                  mx::Dtype out_dt) -> bool {
        const Array y_default = linear_w8a8(qx, w, prefix, out_dt);
        Array y_ref(0.0f);
        {
            ScopedEnvVar force_ref("VESPERFORGE_W8A8_REF", "1");
            y_ref = linear_w8a8(qx, w, prefix, out_dt);
        }
        const Array dc = mx::contiguous(mx::astype(y_default, mx::float32));
        const Array rc = mx::contiguous(mx::astype(y_ref, mx::float32));
        mx::eval(dc, rc);
        const size_t nbytes = rc.size() * sizeof(float);
        const float* dp = dc.data<float>();
        for (size_t i = 0; i < dc.size(); ++i) {
            if (!std::isfinite(dp[i])) {
                return false;
            }
        }
        return std::memcmp(dc.data<float>(), rc.data<float>(), nbytes) == 0;
    };

    // 1. M = 35, 64, 129, 256 x K = 256, 512, 768 across float32, bfloat16, and float16,
    // with and without bias (decoupled), verifying default against VESPERFORGE_W8A8_REF=1 at 0 ULP.
    bool grid_ok = true;
    uint32_t seed = 910;
    const int ms[] = {35, 64, 129, 256};
    const int ks[] = {256, 512, 768};
    const mx::Dtype dts[] = {mx::float32, mx::bfloat16, mx::float16};
    for (int mi = 0; mi < 4 && grid_ok; ++mi) {
        const int M = ms[mi];
        const int N = (M == 35) ? 37 : ((M == 129) ? 65 : 64);
        for (int ki = 0; ki < 3 && grid_ok; ++ki) {
            const int K = ks[ki];
            const Array a = mx::astype(
                mx::clip(mx::round(mx::random::normal({M, K}, mx::float32, 0.0f, 35.0f, mx::random::key(seed++))),
                         Array(-127.0f), Array(127.0f)),
                mx::int8);
            const Array b = mx::astype(
                mx::clip(mx::round(mx::random::normal({N, K}, mx::float32, 0.0f, 35.0f, mx::random::key(seed++))),
                         Array(-127.0f), Array(127.0f)),
                mx::int8);
            RotatedQuantActivation qx;
            qx.x_q = a;
            qx.x_scale = mx::abs(mx::random::normal({M, 1}, mx::float32, 0.0f, 0.02f, mx::random::key(seed++))) + 0.005f;
            qx.x_orig = mx::zeros({M, K}, mx::float32);

            const Array ws = mx::abs(mx::random::normal({N}, mx::float32, 0.0f, 0.02f, mx::random::key(seed++))) + 0.005f;
            const Array bias_f32 = mx::random::normal({N}, mx::float32, 0.0f, 0.1f, mx::random::key(seed++));
            for (const mx::Dtype dt : dts) {
                for (const bool with_bias : {false, true}) {
                    Weights w;
                    w.tensors.emplace("p.weight", b);
                    w.tensors.emplace("p.weight_scale", ws);
                    w.tensors.emplace("p.comfy_quant", default_comfy_quant());
                    if (with_bias) {
                        w.tensors.emplace("p.bias", dt == mx::float32 ? bias_f32 : mx::astype(bias_f32, dt));
                    }
                    if (!verify_default_0ulp(qx, w, "p", dt)) {
                        std::printf("  [w8a8 grid fail] M=%d N=%d K=%d bias=%d\n", M, N, K, with_bias ? 1 : 0);
                        grid_ok = false;
                        break;
                    }
                }
                if (!grid_ok) {
                    break;
                }
            }
        }
    }
    check(grid_ok, "w8a8_m35_64_129_256_k256_512_768_0_ulp");

    // 2. Non-zero offset() slices, including 1-byte/3-byte unaligned int8 buffer offsets
    // across SIMD (M=17) and NAX (M=35, 64, 129) paths.
    bool offset_ok = true;
    for (const auto [M, N, K] : std::vector<std::tuple<int, int, int>>{
             {17, 37, 256}, {35, 37, 256}, {64, 65, 512}, {129, 67, 768}}) {
        const Array a_flat = mx::astype(
            mx::clip(mx::round(mx::random::normal({M * K + 5}, mx::float32, 0.0f, 32.0f, mx::random::key(seed++))),
                     Array(-127.0f), Array(127.0f)),
            mx::int8);
        const Array b_flat = mx::astype(
            mx::clip(mx::round(mx::random::normal({N * K + 7}, mx::float32, 0.0f, 32.0f, mx::random::key(seed++))),
                     Array(-127.0f), Array(127.0f)),
            mx::int8);
        // Slice at byte offsets 1 and 3 to exercise non-4B-aligned device pointers.
        const Array a_slice = mx::reshape(mx::slice(a_flat, {1}, {1 + M * K}), {M, K});
        const Array b_slice = mx::reshape(mx::slice(b_flat, {3}, {3 + N * K}), {N, K});
        const Array xs_big = mx::abs(mx::random::normal({M + 3, 1}, mx::float32, 0.0f, 0.02f, mx::random::key(seed++))) + 0.005f;
        const Array ws_big = mx::abs(mx::random::normal({N + 3}, mx::float32, 0.0f, 0.02f, mx::random::key(seed++))) + 0.005f;
        const Array bias_big = mx::random::normal({N + 3}, mx::bfloat16, 0.0f, 0.1f, mx::random::key(seed++));
        mx::eval(a_flat, b_flat, xs_big, ws_big, bias_big);

        RotatedQuantActivation qx;
        qx.x_q = a_slice;
        qx.x_scale = mx::slice(xs_big, {2, 0}, {2 + M, 1});
        qx.x_orig = mx::zeros({M, K}, mx::float32);

        Weights w;
        w.tensors.emplace("off.weight", b_slice);
        w.tensors.emplace("off.weight_scale", mx::slice(ws_big, {1}, {1 + N}));
        w.tensors.emplace("off.bias", mx::slice(bias_big, {2}, {2 + N}));
        w.tensors.emplace("off.comfy_quant", default_comfy_quant());

        if (!verify_default_0ulp(qx, w, "off", mx::bfloat16) ||
            !verify_default_0ulp(qx, w, "off", mx::float16) ||
            !verify_default_0ulp(qx, w, "off", mx::float32)) {
            std::printf("  [offset fail] M=%d N=%d K=%d\n", M, N, K);
            offset_ok = false;
            break;
        }
    }
    check(offset_ok, "w8a8_nonzero_unaligned_offset_slices_0_ulp");

    // 3. NaN-poisoned Metal allocator pool: populate and release NaN buffers so recycled
    // allocations sit adjacent to NaN bytes, then verify edge-padded tiles stay finite and 0-ULP.
    {
        std::vector<Array> poison;
        for (int i = 0; i < 6; ++i) {
            poison.push_back(mx::full({256, 768}, std::numeric_limits<float>::quiet_NaN(), mx::float32));
        }
        mx::eval(poison);
        mx::synchronize();
        poison.clear();
    }
    bool poison_ok = true;
    for (const auto [M, N, K] : std::vector<std::tuple<int, int, int>>{
             {35, 33, 256}, {64, 65, 512}, {129, 65, 768}, {256, 67, 512}}) {
        const Array a = mx::astype(
            mx::clip(mx::round(mx::random::normal({M, K}, mx::float32, 0.0f, 30.0f, mx::random::key(seed++))),
                     Array(-127.0f), Array(127.0f)),
            mx::int8);
        const Array b = mx::astype(
            mx::clip(mx::round(mx::random::normal({N, K}, mx::float32, 0.0f, 30.0f, mx::random::key(seed++))),
                     Array(-127.0f), Array(127.0f)),
            mx::int8);
        RotatedQuantActivation qx;
        qx.x_q = a;
        qx.x_scale = mx::full({M, 1}, 0.0625f, mx::float32);
        qx.x_orig = mx::zeros({M, K}, mx::float32);
        Weights w;
        w.tensors.emplace("nan.weight", b);
        w.tensors.emplace("nan.weight_scale", mx::full({N}, 0.125f, mx::float32));
        w.tensors.emplace("nan.comfy_quant", default_comfy_quant());
        if (!verify_default_0ulp(qx, w, "nan", mx::float32) ||
            !verify_default_0ulp(qx, w, "nan", mx::bfloat16)) {
            std::printf("  [nan poison fail] M=%d N=%d K=%d\n", M, N, K);
            poison_ok = false;
            break;
        }
    }
    check(poison_ok, "w8a8_nan_poisoned_pool_0_ulp");
}

void test_saturated_k_sweep_zero_overflow() {
    const int ks[] = {256, 1024, 2048, 6144, 9728, 16384};
    // Cover SIMD (M=4, N=12), SIMD small-N (M=33, N=16), NAX SG1 (M=33, N=37),
    // and NAX SG4 (M=129, N=65) across K > 1024 up to 16384.
    const std::vector<std::pair<int, int>> mns = {{4, 12}, {33, 16}, {33, 37}, {129, 65}};
    bool all_ok = true;
    for (const auto [M, N] : mns) {
    for (int K : ks) {
        const int G = K / 256;

        std::vector<int8_t> a_buf(static_cast<size_t>(M * K));
        std::vector<int8_t> b_buf(static_cast<size_t>(N * K));
        std::vector<float> xs_buf(static_cast<size_t>(M));
        std::vector<float> ws_buf(static_cast<size_t>(N));

        for (int m = 0; m < M; ++m) {
            xs_buf[static_cast<size_t>(m)] = (m == 0) ? 0.0625f : (0.03125f * static_cast<float>((m % 4) + 1));
            for (int g = 0; g < G; ++g) {
                for (int j = 0; j < 256; ++j) {
                    int8_t av = 127;
                    if (m == 1) {
                        av = -127;
                    } else if (m == 2 || (m >= 4 && (m & 1) == 0)) {
                        av = ((g + j) & 1) ? 127 : -127;
                    } else if (m >= 3) {
                        av = (g & 1) ? 127 : -127;
                    }
                    a_buf[static_cast<size_t>(m) * K + g * 256 + j] = av;
                }
            }
        }
        for (int n = 0; n < N; ++n) {
            ws_buf[static_cast<size_t>(n)] = 0.0625f * static_cast<float>((n % 3) + 1);
            for (int c = 0; c < K; ++c) {
                int8_t bv = 127;
                if (n == 1) {
                    bv = -127;
                } else if (n >= 2) {
                    bv = (((c / 256) + n) & 1) ? 127 : -127;
                }
                b_buf[static_cast<size_t>(n) * K + c] = bv;
            }
        }

        RotatedQuantActivation qx;
        qx.x_q = Array(a_buf.data(), {M, K}, mx::int8);
        qx.x_scale = Array(xs_buf.data(), {M, 1}, mx::float32);
        qx.x_orig = mx::zeros({M, K}, mx::float32);

        Weights w;
        w.tensors.emplace("lin.weight", Array(b_buf.data(), {N, K}, mx::int8));
        w.tensors.emplace("lin.weight_scale", Array(ws_buf.data(), {N, 1}, mx::float32));
        w.tensors.emplace("lin.comfy_quant", default_comfy_quant());

        const Array y_fast = linear_w8a8(qx, w, "lin", mx::float32);
        Array y_ref(0.0f);
        {
            ScopedEnvVar env("VESPERFORGE_W8A8_REF", "1");
            y_ref = linear_w8a8(qx, w, "lin", mx::float32);
        }
        const Array yc = mx::contiguous(y_fast);
        const Array rc = mx::contiguous(y_ref);
        mx::eval(yc, rc);

        const auto cpu = cpu_w8a8_ref(a_buf.data(), xs_buf.data(), b_buf.data(), ws_buf.data(), nullptr, M, N, K);
        const float* yp = yc.data<float>();
        const float* rp = rc.data<float>();
        for (size_t i = 0; i < cpu.size(); ++i) {
            const float denom = std::max(1.0f, std::fabs(cpu[i]));
            const float rel_cpu = std::fabs(yp[i] - cpu[i]) / denom;
            if (!std::isfinite(yp[i]) || rel_cpu > 1e-6f || yp[i] != rp[i]) {
                std::printf("  [overflow detail] M=%d N=%d K=%d idx=%zu got=%.6f cpu=%.6f ref=%.6f\n",
                            M, N, K, i, yp[i], cpu[i], rp[i]);
                all_ok = false;
                break;
            }
        }
        mx::clear_cache();
        if (!all_ok) {
            break;
        }
    }
    if (!all_ok) {
        break;
    }
    }
    check(all_ok, "w8a8_saturated_127_k_256_to_16384_zero_overflow_vs_int64");
}

void test_shape_matrix_scale_variants_bias_and_ref_parity() {
    struct Case {
        int M;
        int N;
        int K;
        int scale_mode; // 0 = [N, 1], 1 = [N], 2 = [], 3 = [1]
        bool with_bias;
        mx::Dtype out_dt;
    };
    const std::vector<Case> cases = {
        {1, 64, 256, 0, true, mx::float32},
        {1, 1536, 512, 0, false, mx::bfloat16},
        {1, 4096, 256, 1, true, mx::float32},
        {17, 37, 512, 0, true, mx::float32},
        {17, 1536, 512, 2, false, mx::bfloat16},
        {33, 16, 512, 0, true, mx::float32},
        {33, 37, 512, 3, true, mx::float32},
        {33, 64, 512, 3, true, mx::float32},
        {64, 64, 512, 0, false, mx::float32},
        {67, 65, 512, 0, true, mx::bfloat16},
        {64, 1536, 512, 1, true, mx::bfloat16},
        {128, 64, 512, 0, false, mx::bfloat16},
        {129, 65, 512, 0, true, mx::float32},
        {129, 4096, 256, 0, false, mx::bfloat16},
        {130, 128, 8192, 1, true, mx::bfloat16},
        {4096, 128, 256, 0, false, mx::bfloat16},
        {4160, 131, 256, 0, false, mx::bfloat16},
    };

    bool matrix_ok = true;
    uint32_t seed = 500;
    for (const auto& tc : cases) {
        const Array x = mx::random::normal({tc.M, tc.K}, mx::float32, 0.0f, 0.5f, mx::random::key(seed++));
        const auto qx = rotate_quantize_h256(x);
        const Array w_f = mx::random::normal({tc.N, tc.K}, mx::float32, 0.0f, 40.0f, mx::random::key(seed++));
        const Array w_i8 = mx::astype(mx::clip(mx::round(w_f), Array(-127.0f), Array(127.0f)), mx::int8);

        Array w_scale(0.0f);
        if (tc.scale_mode == 0) {
            w_scale = mx::abs(mx::random::normal({tc.N, 1}, mx::float32, 0.0f, 0.02f, mx::random::key(seed++))) + 0.005f;
        } else if (tc.scale_mode == 1) {
            w_scale = mx::abs(mx::random::normal({tc.N}, mx::float32, 0.0f, 0.02f, mx::random::key(seed++))) + 0.005f;
        } else if (tc.scale_mode == 2) {
            w_scale = Array(0.015625f, mx::float32);
        } else {
            w_scale = Array({0.015625f}, {1}, mx::float32);
        }

        Weights w;
        w.tensors.emplace("proj.weight", w_i8);
        w.tensors.emplace("proj.weight_scale", w_scale);
        w.tensors.emplace("proj.comfy_quant", default_comfy_quant());
        if (tc.with_bias) {
            const Array b = mx::random::normal({tc.N}, tc.out_dt, 0.0f, 0.1f, mx::random::key(seed++));
            w.tensors.emplace("proj.bias", b);
        }

        const Array y_fast = linear_w8a8(qx, w, "proj", tc.out_dt);
        Array y_ref(0.0f);
        {
            ScopedEnvVar env("VESPERFORGE_W8A8_REF", "1");
            y_ref = linear_w8a8(qx, w, "proj", tc.out_dt);
        }
        mx::eval(y_fast, y_ref);
        if (y_fast.shape() != mx::Shape{tc.M, tc.N} || y_fast.dtype() != tc.out_dt) {
            matrix_ok = false;
            std::printf("  [shape/dtype mismatch] M=%d N=%d K=%d\n", tc.M, tc.N, tc.K);
            break;
        }
        const float diff = max_abs_diff_f32(y_fast, y_ref);
        const auto ref_max = mx::max(mx::abs(mx::astype(y_ref, mx::float32)));
        mx::eval(ref_max);
        const float denom = std::max(1.0f, ref_max.item<float>());
        const float rel = diff / denom;
        const float tol = tc.out_dt == mx::bfloat16 ? 1e-2f : 1e-5f;
        if (!std::isfinite(diff) || rel > tol) {
            std::printf("  [parity fail] M=%d N=%d K=%d mode=%d bias=%d diff=%.6e rel=%.6e tol=%.6e\n",
                        tc.M, tc.N, tc.K, tc.scale_mode, tc.with_bias ? 1 : 0, diff, rel, tol);
            matrix_ok = false;
            break;
        }
    }
    check(matrix_ok, "w8a8_shape_matrix_scales_bias_and_ref_parity");

    // Exact 0-ULP check against VESPERFORGE_W8A8_REF=1 covering SIMD (M=17),
    // NAX SG1 (M=35, N=37), NAX SG4-64 (M=64, N=64), and NAX SG4-128 (M=129, N=65)
    {
        bool exact_ok = true;
        for (const auto [M, N] : std::vector<std::pair<int, int>>{{17, 64}, {35, 37}, {64, 64}, {129, 65}}) {
            const int K = 2048;
            const Array a = mx::astype(
                mx::clip(mx::round(mx::random::normal({M, K}, mx::float32, 0.0f, 30.0f, mx::random::key(701 + M))),
                         Array(-127.0f), Array(127.0f)),
                mx::int8);
            const Array b = mx::astype(
                mx::clip(mx::round(mx::random::normal({N, K}, mx::float32, 0.0f, 30.0f, mx::random::key(702 + M))),
                         Array(-127.0f), Array(127.0f)),
                mx::int8);
            RotatedQuantActivation qx;
            qx.x_q = a;
            qx.x_scale = mx::full({M, 1}, 0.125f, mx::float32);
            qx.x_orig = mx::zeros({M, K}, mx::float32);

            Weights w;
            w.tensors.emplace("p.weight", b);
            w.tensors.emplace("p.weight_scale", mx::full({N, 1}, 0.25f, mx::float32));
            w.tensors.emplace("p.comfy_quant", default_comfy_quant());
            if (M == 17 || M == 129) {
                check(prepare_convrot_weights(w) == 1 && w.get("p.weight_scale").ndim() == 1 &&
                          w.validated_convrot_prefixes.contains("p"),
                      M == 17 ? "prepare_convrot_weights_normalizes_scale_simd"
                              : "prepare_convrot_weights_normalizes_scale_nax");
            }

            const Array y_fast = linear_w8a8(qx, w, "p", mx::float32);
            Array y_ref(0.0f);
            {
                ScopedEnvVar env("VESPERFORGE_W8A8_REF", "1");
                y_ref = linear_w8a8(qx, w, "p", mx::float32);
            }
            if (!bit_equal_f32(y_fast, y_ref)) {
                exact_ok = false;
            }
        }
        check(exact_ok, "w8a8_0ulp_vs_ref_on_exact_scales");
    }
}

void test_shared_activation_lora_bypass_and_embed_take() {
    const int M = 19;
    const int K = 512;
    const int N = 256;
    const Array x = mx::random::normal({M, K}, mx::float32, 0.0f, 0.4f, mx::random::key(800));

    auto make_i8_layer = [](Weights& w, const std::string& p, int n, int k, uint32_t s) {
        const Array wf = mx::random::normal({n, k}, mx::float32, 0.0f, 35.0f, mx::random::key(s));
        w.tensors.emplace(p + ".weight",
                          mx::astype(mx::clip(mx::round(wf), Array(-127.0f), Array(127.0f)), mx::int8));
        w.tensors.emplace(p + ".weight_scale",
                          mx::abs(mx::random::normal({n, 1}, mx::float32, 0.0f, 0.01f, mx::random::key(s + 1))) + 0.004f);
        w.tensors.emplace(p + ".comfy_quant", default_comfy_quant());
    };

    Weights w;
    make_i8_layer(w, "q", N, K, 810);
    make_i8_layer(w, "k", N, K, 820);
    make_i8_layer(w, "v", N, K, 830);

    // 1. Shared RotatedQuantActivation 0-ULP vs unshared linear_auto
    const auto qx = rotate_quantize_h256(x);
    const Array sq = linear_auto_shared(x, &qx, w, "q");
    const Array sk = linear_auto_shared(x, &qx, w, "k");
    const Array sv = linear_auto_shared(x, &qx, w, "v");
    const Array uq = linear_auto(x, w, "q");
    const Array uk = linear_auto(x, w, "k");
    const Array uv = linear_auto(x, w, "v");
    check(bit_equal_f32(sq, uq) && bit_equal_f32(sk, uk) && bit_equal_f32(sv, uv),
          "shared_rotated_quant_activation_0ulp");

    // 2. Unrotated LoRA bypass exact match + sub-LSB preservation
    const Array down = mx::random::normal({8, K}, mx::float32, 0.0f, 0.002f, mx::random::key(840));
    const Array up = mx::random::normal({N, 8}, mx::float32, 0.0f, 0.002f, mx::random::key(841));
    const float coeff = 0.5f;
    const std::vector<LoraBypass> loras{LoraBypass(down, up, coeff)};

    const Array base = linear_w8a8(qx, w, "q", mx::float32);
    const Array with_lora = linear_w8a8(qx, w, "q", mx::float32, loras);
    const Array delta_ref = Array(coeff, mx::float32) * mx::matmul(mx::matmul(x, mx::transpose(down)), mx::transpose(up));
    const Array expected = base + delta_ref;
    const float lora_err = max_abs_diff_f32(with_lora, expected);
    const float lora_delta_mag = max_abs_diff_f32(with_lora, base);
    check(lora_err <= 1e-6f && lora_delta_mag > 1e-5f,
          "unrotated_lora_bypass_exact_and_preserves_sub_lsb");

    // Dense biased layer + LoRA bypass via linear_auto
    w.tensors.emplace("dense.weight", mx::random::normal({64, 128}, mx::float32, 0.0f, 0.1f, mx::random::key(845)));
    w.tensors.emplace("dense.bias", mx::random::normal({64}, mx::float32, 0.0f, 0.1f, mx::random::key(846)));
    const Array xd = mx::random::normal({5, 128}, mx::float32, 0.0f, 0.3f, mx::random::key(847));
    const Array dd = mx::random::normal({4, 128}, mx::float32, 0.0f, 0.1f, mx::random::key(848));
    const Array du = mx::random::normal({64, 4}, mx::float32, 0.0f, 0.1f, mx::random::key(849));
    const std::vector<LoraBypass> dense_loras{LoraBypass(dd, du, 0.75f)};
    const Array yd = linear_auto(xd, w, "dense", dense_loras);
    const Array yd_ref = mx::matmul(xd, mx::transpose(w.get("dense.weight"))) + w.get("dense.bias") +
                         Array(0.75f, mx::float32) * mx::matmul(mx::matmul(xd, mx::transpose(dd)), mx::transpose(du));
    check(max_abs_diff_f32(yd, yd_ref) <= 1e-6f, "linear_auto_dense_with_bias_and_lora");

    // 3. take_dequant_embed_h256 0-ULP vs full-table FP32 inverse H_256
    const int vocab = 128;
    const int dim = 512;
    make_i8_layer(w, "embed", vocab, dim, 860);
    const Array ids({3, 17, 127, 0, 42}, {5}, mx::int32);
    const Array gathered = take_dequant_embed_h256(w, "embed", ids, mx::bfloat16);

    const Array full_deq = mx::astype(w.get("embed.weight"), mx::float32) * w.get("embed.weight_scale");
    const Array full_unrot = apply_conference_h256(full_deq);
    const Array full_ref = mx::astype(mx::take(full_unrot, ids, 0), mx::bfloat16);
    check(bit_equal_f32(gathered, full_ref), "take_dequant_embed_h256_0ulp_vs_full_table");
}

void test_fail_closed_validation() {
    // Valid with optional "per_row": true must pass
    bool per_row_ok = false;
    try {
        const auto spec = parse_comfy_quant(
            make_comfy_quant_u8(
                R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256, "per_row": true})"),
            "ok_layer");
        per_row_ok = (spec.group_size == 256);
    } catch (const std::exception&) {
        per_row_ok = false;
    }
    check(per_row_ok, "comfy_quant_accepts_optional_per_row_true");

    const std::vector<std::string> bad_jsons = {
        R"({"format": "fp8_e4m3fn", "convrot": true, "convrot_groupsize": 256})",
        R"({"format": "int8_tensorwise", "convrot": false, "convrot_groupsize": 256})",
        R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 128})",
        R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 2560})",
        R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256, "per_row": false})",
        R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256, "extra": 1})",
        R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256} trailing)",
        R"(not json)",
    };
    bool all_bad_json_rejected = true;
    for (const auto& j : bad_jsons) {
        bool threw = false;
        try {
            (void)parse_comfy_quant(make_comfy_quant_u8(j), "bad_layer");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        if (!threw) {
            all_bad_json_rejected = false;
            std::printf("  [missed bad json] %s\n", j.c_str());
        }
    }
    // Non-uint8 dtype must also fail closed
    {
        bool threw = false;
        try {
            (void)parse_comfy_quant(mx::zeros({16}, mx::int32), "bad_dtype");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        all_bad_json_rejected = all_bad_json_rejected && threw;
    }
    check(all_bad_json_rejected, "comfy_quant_invalid_specs_fail_closed");

    // Invalid weight_scale shapes and dtypes must fail closed
    bool all_bad_scales_rejected = true;
    const std::vector<Array> bad_scales = {
        mx::ones({1, 64}, mx::float32),
        mx::ones({64, 2}, mx::float32),
        mx::ones({63}, mx::float32),
        mx::ones({1, 1, 1}, mx::float32),
        mx::ones({64, 1}, mx::int8),
    };
    for (const auto& sc : bad_scales) {
        bool threw = false;
        try {
            (void)normalize_weight_scale(sc, 64, "bad_scale");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        if (!threw) {
            all_bad_scales_rejected = false;
        }
    }
    check(all_bad_scales_rejected, "weight_scale_invalid_shapes_fail_closed");

    // K not divisible by 256 must fail closed
    bool bad_k_rejected = true;
    {
        bool t1 = false;
        try {
            (void)apply_conference_h256(mx::zeros({2, 128}, mx::float32));
        } catch (const std::runtime_error&) {
            t1 = true;
        }
        bool t2 = false;
        try {
            (void)rotate_quantize_h256(mx::zeros({2, 300}, mx::float32));
        } catch (const std::runtime_error&) {
            t2 = true;
        }
        bad_k_rejected = t1 && t2;
    }
    check(bad_k_rejected, "non_multiple_256_dim_fail_closed");

    // NaN / +Inf activation inputs must propagate NaN through both reg (K=1024)
    // and twopass (K=9728) rotate_quantize_h256 paths and into linear_w8a8.
    bool nonfinite_propagated = true;
    for (int k : {1024, 9728}) {
        std::vector<float> xv(static_cast<size_t>(3 * k), 0.25f);
        xv[static_cast<size_t>(0 * k + 17)] = std::numeric_limits<float>::quiet_NaN();
        xv[static_cast<size_t>(1 * k + 300)] = std::numeric_limits<float>::infinity();
        const Array x(xv.data(), {3, k}, mx::float32);
        const auto qx = rotate_quantize_h256(x);
        const Array sc = mx::contiguous(qx.x_scale);
        mx::eval(sc);
        const float* sp = sc.data<float>();
        if (!std::isnan(sp[0]) || !std::isnan(sp[1]) || !std::isfinite(sp[2])) {
            nonfinite_propagated = false;
        }
        Weights w;
        w.tensors.emplace("nf.weight", mx::ones({8, k}, mx::int8));
        w.tensors.emplace("nf.weight_scale", mx::ones({8}, mx::float32));
        w.tensors.emplace("nf.comfy_quant", default_comfy_quant());
        prepare_convrot_weights(w);
        const Array y = mx::contiguous(linear_w8a8(qx, w, "nf", mx::float32));
        mx::eval(y);
        const float* yp = y.data<float>();
        if (!std::isnan(yp[0]) || !std::isnan(yp[8]) || !std::isfinite(yp[16])) {
            nonfinite_propagated = false;
        }
    }
    check(nonfinite_propagated, "rotate_quantize_and_linear_w8a8_propagate_nonfinite");

    // Replacing .comfy_quant after prepare_convrot_weights must fail closed (id mismatch).
    bool tamper_rejected = false;
    {
        Weights w;
        w.tensors.emplace("t.weight", mx::ones({8, 256}, mx::int8));
        w.tensors.emplace("t.weight_scale", mx::ones({8}, mx::float32));
        w.tensors.emplace("t.comfy_quant", default_comfy_quant());
        prepare_convrot_weights(w);
        w.tensors.insert_or_assign(
            "t.comfy_quant",
            make_comfy_quant_u8(R"({"format": "fp8_e4m3fn", "convrot": true, "convrot_groupsize": 256})"));
        const auto qx = rotate_quantize_h256(mx::ones({2, 256}, mx::float32));
        try {
            (void)linear_w8a8(qx, w, "t", mx::float32);
        } catch (const std::runtime_error&) {
            tamper_rejected = true;
        }
    }
    check(tamper_rejected, "validated_convrot_cache_tamper_fails_closed");

    // K > 130816 safety ceiling must fail closed.
    bool ceiling_rejected = false;
    {
        const int big_k = 131072;
        Weights w;
        w.tensors.emplace("big.weight", mx::zeros({1, big_k}, mx::int8));
        w.tensors.emplace("big.weight_scale", mx::ones({1}, mx::float32));
        w.tensors.emplace("big.comfy_quant", default_comfy_quant());
        RotatedQuantActivation qx;
        qx.x_q = mx::zeros({1, big_k}, mx::int8);
        qx.x_scale = mx::ones({1, 1}, mx::float32);
        qx.x_orig = mx::zeros({1, big_k}, mx::float32);
        try {
            (void)linear_w8a8(qx, w, "big", mx::float32);
        } catch (const std::runtime_error&) {
            ceiling_rejected = true;
        }
    }
    check(ceiling_rejected, "linear_w8a8_k_above_130816_fails_closed");
}

void test_w8a8_small_apple11_tile_boundaries_0_ulp() {
    uint32_t seed = 1200;

    auto make_inputs = [&](int M, int N, int K, mx::Dtype dt, bool with_bias, int scale_mode) {
        const Array a = mx::astype(
            mx::clip(mx::round(mx::random::normal({M, K}, mx::float32, 0.0f, 35.0f, mx::random::key(seed++))),
                     Array(-127.0f), Array(127.0f)),
            mx::int8);
        const Array b = mx::astype(
            mx::clip(mx::round(mx::random::normal({N, K}, mx::float32, 0.0f, 35.0f, mx::random::key(seed++))),
                     Array(-127.0f), Array(127.0f)),
            mx::int8);
        RotatedQuantActivation qx;
        qx.x_q = a;
        qx.x_scale = mx::abs(mx::random::normal({M, 1}, mx::float32, 0.0f, 0.03f, mx::random::key(seed++))) + 0.004f;
        qx.x_orig = mx::random::normal({M, K}, mx::float32, 0.0f, 0.25f, mx::random::key(seed++));

        Array ws(0.0f);
        if (scale_mode == 0) {
            ws = mx::abs(mx::random::normal({N, 1}, mx::float32, 0.0f, 0.03f, mx::random::key(seed++))) + 0.003f;
        } else if (scale_mode == 1) {
            ws = mx::abs(mx::random::normal({N}, mx::float32, 0.0f, 0.03f, mx::random::key(seed++))) + 0.003f;
        } else {
            ws = Array(0.015625f, mx::float32);
        }

        Weights w;
        w.tensors.emplace("t.weight", b);
        w.tensors.emplace("t.weight_scale", ws);
        w.tensors.emplace("t.comfy_quant", default_comfy_quant());
        if (with_bias) {
            const Array bias_f32 = mx::random::normal({N}, mx::float32, 0.0f, 0.2f, mx::random::key(seed++));
            w.tensors.emplace("t.bias", dt == mx::float32 ? bias_f32 : mx::astype(bias_f32, dt));
        }
        return std::pair<RotatedQuantActivation, Weights>(std::move(qx), std::move(w));
    };

    auto check_0ulp_pair = [](const Array& got, const Array& ref) -> bool {
        if (got.shape() != ref.shape() || got.dtype() != ref.dtype()) {
            return false;
        }
        const Array gc = mx::contiguous(mx::astype(got, mx::float32));
        const Array rc = mx::contiguous(mx::astype(ref, mx::float32));
        mx::eval(gc, rc);
        const float* gp = gc.data<float>();
        for (size_t i = 0; i < gc.size(); ++i) {
            if (!std::isfinite(gp[i])) {
                return false;
            }
        }
        return std::memcmp(gc.data<float>(), rc.data<float>(), rc.size() * sizeof(float)) == 0;
    };

    // 1. Full boundary matrix covering N in {64, 127, 128, 129, 255, 256},
    // M in {63, 64, 65, 129}, K in {512, 6144}, across BF16/FP16/FP32,
    // with/without bias and non-uniform scales, comparing 64x128 vs stock vs REF at 0 ULP.
    bool boundary_ok = true;
    const int ms[] = {63, 64, 65, 129};
    const int ns[] = {64, 127, 128, 129, 255, 256};
    const int ks[] = {512, 6144};
    const mx::Dtype dts[] = {mx::bfloat16, mx::float16, mx::float32};

    for (int K : ks) {
        for (int M : ms) {
            for (int N : ns) {
                const mx::Dtype dt = dts[(M + N + K / 512) % 3];
                const bool with_bias = ((M + N) & 1) == 0;
                const int scale_mode = (M + N) % 3;
                auto [qx, w] = make_inputs(M, N, K, dt, with_bias, scale_mode);
                Array y_64x128(0.0f);
                Array y_stock(0.0f);
                Array y_ref(0.0f);
                {
                    ScopedEnvVar mode("VESPERFORGE_W8A8_TILE_MODE", "64x128");
                    y_64x128 = linear_w8a8(qx, w, "t", dt);
                }
                {
                    ScopedEnvVar mode("VESPERFORGE_W8A8_TILE_MODE", "stock");
                    y_stock = linear_w8a8(qx, w, "t", dt);
                }
                {
                    ScopedEnvVar ref_env("VESPERFORGE_W8A8_REF", "1");
                    y_ref = linear_w8a8(qx, w, "t", dt);
                }
                if (!check_0ulp_pair(y_64x128, y_ref) || !check_0ulp_pair(y_64x128, y_stock)) {
                    std::printf("  [64x128 boundary fail] M=%d N=%d K=%d bias=%d mode=%d\n",
                                M, N, K, with_bias ? 1 : 0, scale_mode);
                    boundary_ok = false;
                    break;
                }
            }
            if (!boundary_ok) {
                break;
            }
        }
        if (!boundary_ok) {
            break;
        }
    }
    check(boundary_ok, "w8a8_64x128_boundary_m63_64_65_129_n64_127_128_129_255_256_k512_6144_0_ulp");

    // 2. All three dtypes + bias + LoRA on N=127 (BN=64 guard), N=128 (BN=128 interior),
    // and N=129 (BN=128 edge clamp).
    bool dtype_lora_ok = true;
    for (int N : {127, 128, 129}) {
        for (mx::Dtype dt : dts) {
            auto [qx, w] = make_inputs(65, N, 512, dt, true, 0);
            const Array down = mx::random::normal({8, 512}, mx::float32, 0.0f, 0.01f, mx::random::key(seed++));
            const Array up = mx::random::normal({N, 8}, mx::float32, 0.0f, 0.01f, mx::random::key(seed++));
            const std::vector<LoraBypass> loras{LoraBypass(down, up, 0.5f)};
            Array y_64x128(0.0f);
            Array y_stock(0.0f);
            {
                ScopedEnvVar mode("VESPERFORGE_W8A8_TILE_MODE", "64x128");
                y_64x128 = linear_w8a8(qx, w, "t", dt, loras);
            }
            {
                ScopedEnvVar mode("VESPERFORGE_W8A8_TILE_MODE", "stock");
                y_stock = linear_w8a8(qx, w, "t", dt, loras);
            }
            if (!check_0ulp_pair(y_64x128, y_stock)) {
                std::printf("  [64x128 lora fail] N=%d\n", N);
                dtype_lora_ok = false;
                break;
            }
        }
        if (!dtype_lora_ok) {
            break;
        }
    }
    check(dtype_lora_ok, "w8a8_64x128_bf16_fp16_fp32_bias_lora_0_ulp");

    // 3. Swizzle parity: swz=0 (K=16384, tiles_n=12 -> N=1536) and swz=1 vs stock swz=3 compact (M=4096).
    bool swizzle_ok = true;
    {
        auto [qx0, w0] = make_inputs(129, 1536, 16384, mx::bfloat16, true, 1);
        Array y_swz0(0.0f);
        Array y_stock0(0.0f);
        {
            ScopedEnvVar mode("VESPERFORGE_W8A8_TILE_MODE", "64x128");
            y_swz0 = linear_w8a8(qx0, w0, "t", mx::bfloat16);
        }
        {
            ScopedEnvVar mode("VESPERFORGE_W8A8_TILE_MODE", "stock");
            y_stock0 = linear_w8a8(qx0, w0, "t", mx::bfloat16);
        }
        swizzle_ok &= check_0ulp_pair(y_swz0, y_stock0);
        mx::clear_cache();
    }
    {
        auto [qx3, w3] = make_inputs(4096, 255, 512, mx::bfloat16, true, 0);
        Array y_swz1(0.0f);
        Array y_swz3(0.0f);
        {
            ScopedEnvVar mode("VESPERFORGE_W8A8_TILE_MODE", "64x128");
            y_swz1 = linear_w8a8(qx3, w3, "t", mx::bfloat16);
        }
        {
            ScopedEnvVar mode("VESPERFORGE_W8A8_TILE_MODE", "stock");
            y_swz3 = linear_w8a8(qx3, w3, "t", mx::bfloat16);
        }
        swizzle_ok &= check_0ulp_pair(y_swz1, y_swz3);
        mx::clear_cache();
    }
    check(swizzle_ok, "w8a8_64x128_swz0_swz1_vs_swz3_0_ulp");
}

} // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    test_conference_h256_math_and_involutory();
    test_rotate_quantize_h256_parity_and_zero_row();
    test_rms_modulate_rotate_quantize_matches_unfused();
    test_swiglu_and_mul_gate_rotate_quantize_0_ulp();
    test_w8a8_offset_and_nan_poison_0_ulp();
    test_saturated_k_sweep_zero_overflow();
    test_shape_matrix_scale_variants_bias_and_ref_parity();
    test_shared_activation_lora_bypass_and_embed_take();
    test_fail_closed_validation();
    test_w8a8_small_apple11_tile_boundaries_0_ulp();

    mx::synchronize();
    const size_t peak_bytes = mx::get_peak_memory();
    std::printf("Peak MLX memory: %.2f MiB\n", static_cast<double>(peak_bytes) / (1024.0 * 1024.0));
    if (failures != 0) {
        std::printf("FAILED %d checks\n", failures);
        return 1;
    }
    std::printf("ALL CHECKS PASSED\n");
    return 0;
}
