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
#include "metal41_nax.hpp"

#include <algorithm>
#include <bit>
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
    // Cover odd groups, the last register width and the first wide fallback.
    const int ks[] = {256, 768, 1024, 6144, 9728, 16384, 16640};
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

void test_rotate_quantize_h256_sg_nr8_guards() {
    constexpr const char* control = "VESPERFORGE_ROTATE_QUANT_H256_SG_NR8";
    const ScopedEnvVar enabled(control, nullptr);
    const auto legacy = [](const Array& x) {
        const ScopedEnvVar disabled(control, "0");
        return rotate_quantize_h256(x);
    };
    const auto equal = [](const RotatedQuantActivation& a, const RotatedQuantActivation& b) {
        return mx::array_equal(a.x_q, b.x_q).item<bool>() && bit_equal_f32(a.x_scale, b.x_scale);
    };

    std::vector<mx::bfloat16_t> all_bits;
    all_bits.reserve(65536);
    for (uint32_t bits = 0; bits < 65536; ++bits) {
        all_bits.push_back(std::bit_cast<mx::bfloat16_t>(static_cast<uint16_t>(bits)));
    }
    const Array exhaustive(all_bits.data(), {256, 256}, mx::bfloat16);
    check(equal(rotate_quantize_h256(exhaustive), legacy(exhaustive)),
          "rotate_quantize_h256_sg_nr8_all65536_bf16_0_ulp");

    bool slice_ok = true;
    for (const auto dtype : {mx::bfloat16, mx::float16, mx::float32}) {
        const int skip = dtype == mx::float32 ? 1 : 2;
        for (const int k : {768, 12288, 16384, 16640}) {
            const Array flat = mx::astype(
                mx::random::normal({k + skip}, mx::float32, mx::random::key(k)), dtype);
            mx::eval(flat);
            const Array slice = mx::slice(flat, {skip}, {k + skip});
            mx::eval(slice);
            slice_ok &= slice.offset() == 4u &&
                (reinterpret_cast<uintptr_t>(slice.data<void>()) % 16u) == 4u &&
                equal(rotate_quantize_h256(slice), legacy(slice));
        }
    }
    check(slice_ok, "rotate_quantize_h256_sg_nr8_env0_and_4b_slice_0_ulp");

    constexpr int k = 12288;
    std::vector<float> values(5 * k, 0.375f);
    values[17] = std::numeric_limits<float>::quiet_NaN();
    values[k + 4097] = std::numeric_limits<float>::infinity();
    values[2 * k + 8193] = -std::numeric_limits<float>::infinity();
    std::fill(values.begin() + 4 * k, values.end(), 0.0f);
    const Array x(values.data(), {5, k}, mx::float32);
    const auto got = rotate_quantize_h256(x);
    const auto finite = rotate_quantize_h256(mx::slice(x, {3, 0}, {5, k}));
    mx::eval(got.x_q, got.x_scale, finite.x_q, finite.x_scale);
    const auto* scales = got.x_scale.data<float>();
    const auto* bytes = got.x_q.data<int8_t>();
    check(equal(got, legacy(x)) &&
          std::isnan(scales[0]) && std::isnan(scales[1]) && std::isnan(scales[2]) &&
          std::all_of(bytes, bytes + 3 * k, [](int8_t b) { return b == 0; }) &&
          std::memcmp(bytes + 3 * k, finite.x_q.data<int8_t>(), 2 * k) == 0 &&
          std::memcmp(scales + 3, finite.x_scale.data<float>(), 2 * sizeof(float)) == 0,
          "rotate_quantize_h256_sg_nr8_qnan_and_inf_row_isolation");

    const auto previous = mx::default_device();
    mx::set_default_device(mx::Device::cpu);
    const Array cpu_x = mx::ones({2, 768}, mx::bfloat16);
    const auto cpu = rotate_quantize_h256(cpu_x);
    const auto rotated = apply_conference_h256(cpu_x);
    const auto scale = mx::maximum(mx::max(mx::abs(rotated), -1, true) / Array(127.0f), Array(1e-12f));
    const auto q = mx::astype(mx::clip(mx::round(rotated / scale), Array(-127.0f), Array(127.0f)), mx::int8);
    const bool cpu_ok = equal(cpu, legacy(cpu_x)) && bit_equal_f32(cpu.x_scale, scale) &&
        mx::array_equal(cpu.x_q, q).item<bool>();
    mx::set_default_device(previous);
    check(cpu_ok, "rotate_quantize_h256_cpu_fallback_matches_stock_0_ulp");
}

void test_rms_modulate_rotate_quantize_matches_unfused() {
    bool exact = true;
    for (const int width : {256, 768, 4096, 6144, 8192, 9728, 16384}) {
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

    // Cover packed single-pass and wide two-pass paths, 2D and 3D,
    // across float32, bfloat16, and float16.
    const std::vector<std::pair<mx::Shape, mx::Dtype>> cases = {
        {{7, 256}, mx::float32},
        {{7, 768}, mx::bfloat16},
        {{5, 6144}, mx::bfloat16},
        {{3, 9728}, mx::bfloat16},
        {{2, 16384}, mx::bfloat16},
        {{2, 16640}, mx::bfloat16},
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

    // Non-finite propagation on packed single-pass and wide two-pass paths.
    bool nonfinite_ok = true;
    for (int k : {512, 9728, 16640}) {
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

void test_sig_gate_rotate_quantize_h256_0_ulp_and_guards() {
    struct ScopedDev {
        mx::Device prev;
        explicit ScopedDev(mx::Device d) : prev(mx::default_device()) { mx::set_default_device(d); }
        ~ScopedDev() { mx::set_default_device(prev); }
    };

    auto bit_equal_q = [](const RotatedQuantActivation& a, const RotatedQuantActivation& b) {
        return mx::array_equal(a.x_q, b.x_q).item<bool>() &&
               mx::array_equal(mx::view(a.x_scale, mx::uint32),
                               mx::view(b.x_scale, mx::uint32)).item<bool>();
    };

    // 1. 0 ULP across both schedules, 2D/3D, and f32/bf16/fp16.
    bool grid_ok = true;
    uint32_t seed = 660;
    const std::vector<std::pair<mx::Shape, mx::Dtype>> cases = {
        {{7, 256}, mx::float32},
        {{7, 768}, mx::bfloat16},
        {{5, 3072}, mx::bfloat16},
        {{3, 5120}, mx::float16},
        {{5, 6144}, mx::bfloat16},
        {{3, 9728}, mx::bfloat16},
        {{2, 16384}, mx::bfloat16},
        {{2, 16640}, mx::bfloat16},
        {{2, 3, 512}, mx::float16},
        {{2, 2, 9728}, mx::float32},
    };
    {
        ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_SIG_ROT_QUANT", nullptr);
        for (const auto& [shape, dt] : cases) {
            const Array a_raw = mx::random::normal(shape, mx::float32, 0.0f, 1.2f, mx::random::key(seed++));
            const Array g_raw = mx::random::normal(shape, mx::float32, 0.0f, 1.5f, mx::random::key(seed++));
            const Array attn = dt == mx::float32 ? a_raw : mx::astype(a_raw, dt);
            const Array gate = dt == mx::float32 ? g_raw : mx::astype(g_raw, dt);
            mx::eval(attn, gate);

            const uint64_t c0 = sig_gate_rotate_quantize_h256_dispatch_count();
            const auto fused = sig_gate_rotate_quantize_h256(attn, gate, dt);
            const uint64_t hits = sig_gate_rotate_quantize_h256_dispatch_count() - c0;
            const auto ref = mul_gate_rotate_quantize_h256(attn, mx::sigmoid(gate), dt);
            grid_ok &= (hits == 1u) && bit_equal_q(fused, ref);
        }
    }
    check(grid_ok, "sig_gate_rotate_quantize_h256_grid_0_ulp_and_hits");

    // 2. Exhaustive 65,536 BF16 gate values (positive, negative, -0.0, subnormal, Inf, qNaN).
    {
        ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_SIG_ROT_QUANT", nullptr);
        std::vector<uint16_t> all_u16(65536);
        for (int i = 0; i < 65536; ++i) {
            all_u16[static_cast<size_t>(i)] = static_cast<uint16_t>(i);
        }
        const Array attn = mx::ones({256, 256}, mx::bfloat16);
        const Array gate(reinterpret_cast<const mx::bfloat16_t*>(all_u16.data()), {256, 256}, mx::bfloat16);
        mx::eval(attn, gate);
        const auto fused = sig_gate_rotate_quantize_h256(attn, gate, mx::bfloat16);
        const auto ref = mul_gate_rotate_quantize_h256(attn, mx::sigmoid(gate), mx::bfloat16);
        check(bit_equal_q(fused, ref), "sig_gate_rotate_quantize_h256_all65536_bf16_0_ulp");
    }

    // 3. True 4-byte offset on packed single-pass and wide two-pass paths.
    {
        ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_SIG_ROT_QUANT", nullptr);
        bool slice4b_ok = true;
        for (int k : {512, 6144, 9728, 16640}) {
            const Array flat_a = mx::astype(
                mx::random::normal({2 + k}, mx::float32, 0.0f, 1.0f, mx::random::key(seed++)), mx::bfloat16);
            const Array flat_g = mx::astype(
                mx::random::normal({2 + k}, mx::float32, 0.0f, 1.5f, mx::random::key(seed++)), mx::bfloat16);
            mx::eval(flat_a, flat_g);
            const Array a_4b = mx::slice(flat_a, {2}, {2 + k});
            const Array g_4b = mx::slice(flat_g, {2}, {2 + k});
            mx::eval(a_4b, g_4b);
            const bool aligned_assert =
                a_4b.ndim() == 1 && g_4b.ndim() == 1 && a_4b.offset() == 4u &&
                (reinterpret_cast<uintptr_t>(a_4b.data<mx::bfloat16_t>()) % 16u) == 4u &&
                g_4b.offset() == 4u &&
                (reinterpret_cast<uintptr_t>(g_4b.data<mx::bfloat16_t>()) % 16u) == 4u;
            const auto fused = sig_gate_rotate_quantize_h256(a_4b, g_4b, mx::bfloat16);
            const auto ref = mul_gate_rotate_quantize_h256(a_4b, mx::sigmoid(g_4b), mx::bfloat16);
            slice4b_ok &= aligned_assert && bit_equal_q(fused, ref);
        }
        check(slice4b_ok, "sig_gate_rotate_quantize_h256_4b_1d_slice_0_ulp");
    }

    // 4. Row-isolated qNaN / +/-Inf / -0.0f / subnormal non-contamination across both schedules.
    {
        ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_SIG_ROT_QUANT", nullptr);
        bool iso_ok = true;
        for (int k : {512, 6144, 9728, 16640}) {
            const int rows = 5;
            std::vector<float> av(static_cast<size_t>(rows * k), 0.375f);
            std::vector<float> gv(static_cast<size_t>(rows * k), 0.625f);
            gv[17] = std::numeric_limits<float>::quiet_NaN();
            av[static_cast<size_t>(k + 33)] = std::numeric_limits<float>::infinity();
            gv[static_cast<size_t>(2 * k + 5)] = -std::numeric_limits<float>::infinity();
            av[static_cast<size_t>(3 * k + 1)] = -0.0f;
            gv[static_cast<size_t>(3 * k + 2)] = 1e-40f;
            const Array a(av.data(), {rows, k}, mx::float32);
            const Array g(gv.data(), {rows, k}, mx::float32);
            const auto fused = sig_gate_rotate_quantize_h256(a, g, mx::float32);
            const auto ref = mul_gate_rotate_quantize_h256(a, mx::sigmoid(g), mx::float32);
            const Array sc = mx::contiguous(fused.x_scale);
            mx::eval(sc);
            const float* sp = sc.data<float>();
            iso_ok &= std::isnan(sp[0]) && std::isnan(sp[1]) &&
                      std::isfinite(sp[2]) && std::isfinite(sp[3]) && std::isfinite(sp[4]) &&
                      bit_equal_q(fused, ref);
        }
        check(iso_ok, "sig_gate_rotate_quantize_h256_row_isolation_qnan_inf_0_ulp");
    }

    // 5. ENV=0, CPU ScopedDevice, empty rows==0, invalid shape, and LoRA fail-closed guard.
    {
        const Array a = mx::astype(mx::random::normal({4, 512}, mx::float32, mx::random::key(seed++)), mx::bfloat16);
        const Array g = mx::astype(mx::random::normal({4, 512}, mx::float32, mx::random::key(seed++)), mx::bfloat16);
        mx::eval(a, g);
        const auto ref = mul_gate_rotate_quantize_h256(a, mx::sigmoid(g), mx::bfloat16);

        {
            ScopedEnvVar dis("VESPERFORGE_KREA2_FUSED_SIG_ROT_QUANT", "0");
            const uint64_t c0 = sig_gate_rotate_quantize_h256_dispatch_count();
            const auto got = sig_gate_rotate_quantize_h256(a, g, mx::bfloat16);
            check(sig_gate_rotate_quantize_h256_dispatch_count() == c0 && bit_equal_q(got, ref),
                  "sig_gate_rotate_quantize_h256_env0_zero_hits_and_0_ulp");
        }
        {
            ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_SIG_ROT_QUANT", nullptr);
            ScopedDev cpu(mx::Device::cpu);
            const uint64_t c0 = sig_gate_rotate_quantize_h256_dispatch_count();
            const auto got = sig_gate_rotate_quantize_h256(a, g, mx::bfloat16);
            const auto cpu_ref = mul_gate_rotate_quantize_h256(a, mx::sigmoid(g), mx::bfloat16);
            check(sig_gate_rotate_quantize_h256_dispatch_count() == c0 && bit_equal_q(got, cpu_ref),
                  "sig_gate_rotate_quantize_h256_cpu_zero_hits_and_0_ulp");
        }
        {
            const Array empty_a = mx::zeros({0, 256}, mx::bfloat16);
            const Array empty_g = mx::zeros({0, 256}, mx::bfloat16);
            const auto got = sig_gate_rotate_quantize_h256(empty_a, empty_g, mx::bfloat16);
            check(got.x_q.shape() == mx::Shape{0, 256} && got.x_scale.shape() == mx::Shape{0, 1},
                  "sig_gate_rotate_quantize_h256_empty_rows_ok");
        }
        bool bad_shape_threw = false;
        try {
            (void)sig_gate_rotate_quantize_h256(mx::zeros({2, 128}, mx::bfloat16),
                                                mx::zeros({2, 128}, mx::bfloat16), mx::bfloat16);
        } catch (const std::runtime_error&) {
            bad_shape_threw = true;
        }
        check(bad_shape_threw, "sig_gate_rotate_quantize_h256_rejects_bad_width");

        bool lora_guard_ok = false;
        {
            const auto qx = sig_gate_rotate_quantize_h256(a, g, mx::bfloat16);
            Weights w;
            w.tensors.emplace("sg.weight", mx::ones({32, 512}, mx::int8));
            w.tensors.emplace("sg.weight_scale", mx::ones({32}, mx::float32));
            w.tensors.emplace("sg.comfy_quant", default_comfy_quant());
            const std::vector<LoraBypass> loras{
                LoraBypass(mx::ones({4, 512}, mx::float32), mx::ones({32, 4}, mx::float32), 1.0f),
            };
            try {
                (void)linear_w8a8(qx, w, "sg", mx::bfloat16, loras);
            } catch (const std::runtime_error&) {
                lora_guard_ok = true;
            }
        }
        check(lora_guard_ok, "linear_w8a8_rejects_sig_gate_quant_with_lora_bypass");
    }
}

void test_sig_gate_sdpa_layout() {
    bool exact = true;
    bool packed_shared = true;
    for (const int rows : {1, 2, 8, 9, 32}) {
        constexpr int heads = 4;
        constexpr int dim = 64;
        const auto q = mx::random::normal({1, heads, rows, dim}, mx::bfloat16, mx::random::key(701));
        const auto k = mx::random::normal({1, heads, 32, dim}, mx::bfloat16, mx::random::key(702));
        const auto v = mx::random::normal({1, heads, 32, dim}, mx::bfloat16, mx::random::key(703));
        const auto attn = mx::fast::scaled_dot_product_attention(q, k, v, 0.125f, -1, "");
        const auto flat = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {rows, heads * dim});
        const auto packed = mx::contiguous(flat);
        const auto gate = mx::random::normal(flat.shape(), mx::bfloat16, mx::random::key(704));
        const auto got = sig_gate_rotate_quantize_h256(flat, gate, mx::bfloat16);
        const auto ref = rotate_quantize_h256(flat * mx::sigmoid(gate));
        exact &= mx::array_equal(got.x_q, ref.x_q).item<bool>() &&
                 bit_equal_f32(got.x_scale, ref.x_scale);
        mx::eval(attn, flat, packed);
        if (rows == 1 || rows > 8) {
            packed_shared &= packed.data<void>() == attn.data<void>();
        }
    }
    check(exact, "sig_gate_sdpa_layout_0_ulp");
    check(packed_shared, "sig_gate_packed_sdpa_shares_buffer");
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

    // NaN and +Inf must propagate through shared quantization into linear_w8a8.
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

void test_fp8_quantize_decode_and_projection_nan_poison() {
    // 1. Decode parity across all 256 byte codes (including 0x7F and 0xFF NaNs).
    {
        std::vector<uint8_t> all_codes(256);
        for (int i = 0; i < 256; ++i) {
            all_codes[static_cast<size_t>(i)] = static_cast<uint8_t>(i);
        }
        const Array dec = mx::contiguous(decode_fp8_e4m3fn_array(Array(all_codes.data(), {256}, mx::uint8)));
        mx::eval(dec);
        const float* dp = dec.data<float>();
        bool dec_ok = true;
        for (int i = 0; i < 256; ++i) {
            const float want = vf::metal41::decode_fp8_e4m3fn(static_cast<uint8_t>(i));
            if (std::isnan(want)) {
                if (!std::isnan(dp[i])) {
                    dec_ok = false;
                }
            } else {
                uint32_t a_bits = 0, b_bits = 0;
                std::memcpy(&a_bits, &dp[i], 4);
                std::memcpy(&b_bits, &want, 4);
                if (a_bits != b_bits) {
                    dec_ok = false;
                }
            }
        }
        check(dec_ok, "fp8_decode_all_256_codes_bit_exact");
    }

    // 2. Dynamic per-row and block-128 FP8 quantization parity + zero row + NaN/Inf propagation.
    {
        bool q_ok = true;
        for (int k : {128, 192, 512, 6144}) {
            const int rows = 4;
            std::vector<float> xv(static_cast<size_t>(rows) * static_cast<size_t>(k), 0.0f);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < k; ++c) {
                    if (r == 1) {
                        xv[static_cast<size_t>(r) * k + c] = 0.0f;
                    } else {
                        xv[static_cast<size_t>(r) * k + c] =
                            std::sin(static_cast<float>((r * 73 + c * 19) % 509) * 0.017f) * 3.5f;
                    }
                }
            }
            const Array x(xv.data(), {rows, k}, mx::float32);
            const auto qrow = quantize_fp8_per_row(x);
            const auto qblk = quantize_fp8_block128(x);
            const Array rq = mx::contiguous(qrow.x_q);
            const Array rs = mx::contiguous(qrow.x_scale);
            const Array bq = mx::contiguous(qblk.x_q);
            const Array bs = mx::contiguous(qblk.x_scale);
            mx::eval(rq, rs, bq, bs);

            const uint8_t* rqp = rq.data<uint8_t>();
            const float* rsp = rs.data<float>();
            for (int r = 0; r < rows; ++r) {
                float amax = 0.0f;
                for (int c = 0; c < k; ++c) {
                    amax = std::fmax(amax, std::fabs(xv[static_cast<size_t>(r) * k + c]));
                }
                const float want_s = std::fmax(amax / 448.0f, 1e-12f);
                if (std::fabs(rsp[r] - want_s) > 1e-6f * std::fmax(1.0f, want_s)) {
                    q_ok = false;
                }
                const float inv = 1.0f / want_s;
                for (int c = 0; c < k; ++c) {
                    const uint8_t want_q = vf::metal41::encode_fp8_e4m3fn(xv[static_cast<size_t>(r) * k + c] * inv);
                    if (rqp[static_cast<size_t>(r) * k + c] != want_q) {
                        q_ok = false;
                    }
                }
            }

            const int kb_count = (k + 127) / 128;
            const uint8_t* bqp = bq.data<uint8_t>();
            const float* bsp = bs.data<float>();
            for (int r = 0; r < rows; ++r) {
                for (int kb = 0; kb < kb_count; ++kb) {
                    const int c0 = kb * 128;
                    const int c1 = std::min(c0 + 128, k);
                    float amax = 0.0f;
                    for (int c = c0; c < c1; ++c) {
                        amax = std::fmax(amax, std::fabs(xv[static_cast<size_t>(r) * k + c]));
                    }
                    const float want_s = std::fmax(amax / 448.0f, 1e-12f);
                    if (std::fabs(bsp[static_cast<size_t>(r) * kb_count + kb] - want_s) >
                        1e-6f * std::fmax(1.0f, want_s)) {
                        q_ok = false;
                    }
                    const float inv = 1.0f / want_s;
                    for (int c = c0; c < c1; ++c) {
                        const uint8_t want_q = vf::metal41::encode_fp8_e4m3fn(xv[static_cast<size_t>(r) * k + c] * inv);
                        if (bqp[static_cast<size_t>(r) * k + c] != want_q) {
                            q_ok = false;
                        }
                    }
                }
            }
        }
        check(q_ok, "fp8_quantize_per_row_and_block128_bit_exact_vs_cpu");

        // Non-finite propagation for per-row and block-128 quantizers.
        std::vector<float> nf_v(3 * 256, 0.5f);
        nf_v[17] = std::numeric_limits<float>::quiet_NaN();
        nf_v[256 + 130] = std::numeric_limits<float>::infinity();
        const Array nf_x(nf_v.data(), {3, 256}, mx::float32);
        const auto qr_nf = quantize_fp8_per_row(nf_x);
        const auto qb_nf = quantize_fp8_block128(nf_x);
        const Array rsc = mx::contiguous(qr_nf.x_scale);
        const Array bsc = mx::contiguous(qb_nf.x_scale);
        mx::eval(rsc, bsc);
        const float* rsp = rsc.data<float>();
        const float* bsp = bsc.data<float>();
        const bool nf_ok =
            std::isnan(rsp[0]) && std::isnan(rsp[1]) && std::isfinite(rsp[2]) &&
            std::isnan(bsp[0]) && std::isfinite(bsp[1]) &&
            std::isfinite(bsp[2]) && std::isnan(bsp[3]) &&
            std::isfinite(bsp[4]) && std::isfinite(bsp[5]);
        check(nf_ok, "fp8_quantize_propagates_nonfinite");
    }

    // 3. Matrix sweep for single-accumulator (Fp8Scaled / Fp8PerRow) and dual-accumulator
    // (128x128 Block-FP8) with per-shape NaN-poisoned recycling pool and trailing NaN slices.
    {
        const bool is_a11 = vf::apple11_nax_available();
        uint32_t seed = 2100;
        const int ms[] = {63, 64, 65, 129};
        const int ns[] = {64, 127, 128, 129, 255, 256};
        const int ks[] = {128, 512, 6144};
        const mx::Dtype dts[] = {mx::bfloat16, mx::float16, mx::float32};

        auto make_fp8_weight = [&](int N, int K, uint32_t s) {
            const Array wf = mx::random::normal({N, K}, mx::float32, 0.0f, 1.5f, mx::random::key(s));
            return quantize_fp8_per_row(wf).x_q;
        };

        auto ulp_diff_16 = [](uint16_t a, uint16_t b) -> int {
            if (a == b) return 0;
            // Treat +0 and -0 as 0 ULP apart.
            if (((a | b) & 0x7FFFu) == 0u) return 0;
            if ((a & 0x8000u) != (b & 0x8000u)) {
                return int(a & 0x7FFFu) + int(b & 0x7FFFu);
            }
            return std::abs(int(a & 0x7FFFu) - int(b & 0x7FFFu));
        };

        auto check_fp8_outputs = [&](const Array& got, const Array& ref, mx::Dtype dt, bool exact_expected) -> bool {
            if (got.shape() != ref.shape() || got.dtype() != dt || ref.dtype() != dt) {
                return false;
            }
            const Array gc = mx::contiguous(mx::astype(got, mx::float32));
            const Array rc = mx::contiguous(mx::astype(ref, mx::float32));
            mx::eval(gc, rc);
            const float* gp = gc.data<float>();
            const float* rp = rc.data<float>();
            for (size_t i = 0; i < gc.size(); ++i) {
                if (!std::isfinite(gp[i]) || !std::isfinite(rp[i])) {
                    return false;
                }
            }
            if (exact_expected) {
                return std::memcmp(gp, rp, gc.size() * sizeof(float)) == 0;
            }
            if (dt == mx::bfloat16 || dt == mx::float16) {
                const Array g16 = mx::contiguous(mx::view(got, mx::uint16));
                const Array r16 = mx::contiguous(mx::view(ref, mx::uint16));
                mx::eval(g16, r16);
                const uint16_t* g16p = g16.data<uint16_t>();
                const uint16_t* r16p = r16.data<uint16_t>();
                for (size_t i = 0; i < g16.size(); ++i) {
                    const float abs_err = std::fabs(gp[i] - rp[i]);
                    const float tol = std::max(1e-3f * std::fabs(rp[i]), 1e-3f);
                    if (ulp_diff_16(g16p[i], r16p[i]) > 1 && abs_err > tol) {
                        return false;
                    }
                }
                return true;
            }
            for (size_t i = 0; i < gc.size(); ++i) {
                const double tol = std::max(1e-3 * std::fabs(double(rp[i])), 1e-3);
                if (std::fabs(double(gp[i]) - double(rp[i])) > tol) {
                    return false;
                }
            }
            return true;
        };

        bool single_ok = true;
        bool block_ok = true;
        for (int K : ks) {
            for (int M : ms) {
                for (int N : ns) {
                    const mx::Dtype dt = dts[(M + N + K / 128) % 3];
                    const bool with_bias = ((M + N) & 1) == 0;
                    const bool per_tensor = ((M + N) % 3) == 0;

                    // Pre-poison recycling pool with same-size NaN/0x7F buffers for this shape.
                    {
                        Array pf = mx::full({M, N}, std::numeric_limits<float>::quiet_NaN(), mx::float32);
                        Array pu = mx::full({M, K}, uint8_t(0x7F), mx::uint8);
                        mx::eval(pf, pu);
                        mx::synchronize();
                    }

                    // Embed activation in a NaN-poisoned backing buffer (trailing rows & cols = NaN).
                    const Array x_clean = mx::random::normal({M, K}, mx::float32, 0.0f, 0.5f, mx::random::key(seed++));
                    const Array pad_cols = mx::full({M, 7}, std::numeric_limits<float>::quiet_NaN(), mx::float32);
                    const Array x_wide = mx::concatenate({x_clean, pad_cols}, 1);
                    const Array pad_rows = mx::full({5, K + 7}, std::numeric_limits<float>::quiet_NaN(), mx::float32);
                    const Array x_poisoned = mx::concatenate({x_wide, pad_rows}, 0);
                    mx::eval(x_poisoned);
                    const Array x_slice = mx::slice(x_poisoned, {0, 0}, {M, K});
                    const Array x_in = dt == mx::float32 ? x_slice : mx::astype(x_slice, dt);

                    // Single-accumulator (Fp8Scaled / Fp8PerRow): test both linear_fp8 (quantized act)
                    // and linear_auto (high-precision act on Apple10, NAX FP8 on Apple11).
                    {
                        Weights w;
                        w.tensors.emplace("fp8.weight", make_fp8_weight(N, K, seed++));
                        if (per_tensor) {
                            w.tensors.emplace("fp8.weight_scale", Array(0.03125f, mx::float32));
                        } else {
                            w.tensors.emplace(
                                "fp8.weight_scale",
                                mx::abs(mx::random::normal({N, 1}, mx::float32, 0.0f, 0.02f, mx::random::key(seed++))) +
                                    0.005f);
                        }
                        if (with_bias) {
                            const Array b = mx::random::normal({N}, mx::float32, 0.0f, 0.1f, mx::random::key(seed++));
                            w.tensors.emplace("fp8.bias", dt == mx::float32 ? b : mx::astype(b, dt));
                        }
                        if (prepare_fp8_weights(w) != 1) {
                            single_ok = false;
                        }
                        const StorageKind expected_kind = per_tensor ? StorageKind::Fp8Scaled : StorageKind::Fp8PerRow;
                        if (classify_layer(w, "fp8") != expected_kind) {
                            single_ok = false;
                        }
                        const auto qx = quantize_fp8_per_row(x_in);
                        const Array y1 = linear_fp8(qx, w, "fp8", dt);
                        const Array y2 = linear_fp8(qx, w, "fp8", dt);
                        Array y_ref(0.0f);
                        {
                            ScopedEnvVar ref_env("VESPERFORGE_FP8_REF", "1");
                            y_ref = linear_fp8(qx, w, "fp8", dt);
                        }
                        if (!bit_equal_f32(y1, y2) || !check_fp8_outputs(y1, y_ref, dt, !is_a11)) {
                            std::printf("  [fp8 single fail] M=%d N=%d K=%d\n", M, N, K);
                            single_ok = false;
                            break;
                        }
                        // On non-Apple11, linear_auto must preserve high-precision activation (no FP8 act loss).
                        if (!is_a11 && K == 128 && M == 64 && N == 128) {
                            const Array y_auto = linear_auto(x_in, w, "fp8");
                            Array w_deq = decode_fp8_e4m3fn_array(w.get("fp8.weight")) *
                                          mx::reshape(w.get("fp8.weight_scale"), {N, 1});
                            Array dense_ref = mx::matmul(mx::astype(x_in, mx::float32), mx::transpose(w_deq));
                            if (with_bias) {
                                dense_ref = dense_ref + mx::astype(w.get("fp8.bias"), mx::float32);
                            }
                            dense_ref = dt == mx::float32 ? dense_ref : mx::astype(dense_ref, dt);
                            if (!check_fp8_outputs(y_auto, dense_ref, dt, false)) {
                                std::printf("  [fp8 high-prec auto fail] M=%d N=%d K=%d\n", M, N, K);
                                single_ok = false;
                                break;
                            }
                        }
                    }

                    // Dual-accumulator (128x128 Block-FP8)
                    {
                        const int nb = (N + 127) / 128;
                        const int kb = (K + 127) / 128;
                        Weights w;
                        w.tensors.emplace("blk.weight", make_fp8_weight(N, K, seed++));
                        w.tensors.emplace(
                            "blk.weight_scale_inv",
                            mx::abs(mx::random::normal({nb, kb}, mx::float32, 0.0f, 0.02f, mx::random::key(seed++))) +
                                0.005f);
                        if (with_bias) {
                            const Array b = mx::random::normal({N}, mx::float32, 0.0f, 0.1f, mx::random::key(seed++));
                            w.tensors.emplace("blk.bias", dt == mx::float32 ? b : mx::astype(b, dt));
                        }
                        if (classify_layer(w, "blk") != StorageKind::Fp8Block128 || prepare_fp8_weights(w) != 1) {
                            block_ok = false;
                        }
                        const auto qx = quantize_fp8_block128(x_in);
                        const Array y1 = linear_fp8(qx, w, "blk", dt);
                        const Array y2 = linear_fp8(qx, w, "blk", dt);
                        Array y_ref(0.0f);
                        {
                            ScopedEnvVar ref_env("VESPERFORGE_FP8_REF", "1");
                            y_ref = linear_fp8(qx, w, "blk", dt);
                        }
                        if (!bit_equal_f32(y1, y2) || !check_fp8_outputs(y1, y_ref, dt, !is_a11)) {
                            std::printf("  [fp8 block128 fail] M=%d N=%d K=%d\n", M, N, K);
                            block_ok = false;
                            break;
                        }
                    }
                }
                if (!single_ok || !block_ok) {
                    break;
                }
            }
            if (!single_ok || !block_ok) {
                break;
            }
        }
        check(single_ok, "fp8_single_acc_nan_poison_m63_64_65_129_n64_127_128_129_255_256_k128_512_6144");
        check(block_ok, "fp8_block128_dual_acc_nan_poison_m63_64_65_129_n64_127_128_129_255_256_k128_512_6144");

        // End-to-end linear_fp8 / linear_auto NaN propagation at Apple11-eligible shape (M=65, N=128, K=128).
        {
            constexpr int M = 65, N = 128, K = 128;
            std::vector<float> xv(size_t(M) * K, 0.25f);
            xv[size_t(2) * K + 19] = std::numeric_limits<float>::quiet_NaN();
            const Array x(xv.data(), {M, K}, mx::float32);

            Weights ws;
            ws.tensors.emplace("s.weight", mx::full({N, K}, uint8_t(0x38), mx::uint8));
            ws.tensors.emplace("s.weight_scale", Array(0.5f, mx::float32));
            prepare_fp8_weights(ws);

            Weights wb;
            wb.tensors.emplace("b.weight", mx::full({N, K}, uint8_t(0x38), mx::uint8));
            wb.tensors.emplace("b.weight_scale_inv", mx::full({1, 1}, 0.5f, mx::float32));
            prepare_fp8_weights(wb);

            auto check_row2_nan = [&](const Array& y) {
                const Array yc = mx::contiguous(mx::astype(y, mx::float32));
                mx::eval(yc);
                const float* yp = yc.data<float>();
                for (int r = 0; r < M; ++r) {
                    for (int c = 0; c < N; ++c) {
                        const float v = yp[size_t(r) * N + c];
                        if (r == 2) {
                            if (!std::isnan(v)) return false;
                        } else {
                            if (!std::isfinite(v)) return false;
                        }
                    }
                }
                return true;
            };

            const Array ys_auto = linear_auto(x, ws, "s");
            const Array yb_auto = linear_auto(x, wb, "b");
            const Array ys_q = linear_fp8(quantize_fp8_per_row(x), ws, "s", mx::float32);
            const Array yb_q = linear_fp8(quantize_fp8_block128(x), wb, "b", mx::float32);
            check(check_row2_nan(ys_auto) && check_row2_nan(yb_auto) &&
                      check_row2_nan(ys_q) && check_row2_nan(yb_q),
                  "fp8_linear_auto_and_linear_fp8_propagate_nan_m65_n128_k128");
        }

        // Unaligned K=192 safe fallback + high-precision LoRA bypass on BOTH Fp8Scaled and Fp8Block128 (tail slice).
        {
            const int M = 65, N = 129, K = 192;
            const Array x = mx::random::normal({M, K}, mx::float32, 0.0f, 0.4f, mx::random::key(seed++));
            const Array down = mx::random::normal({8, K}, mx::float32, 0.0f, 0.01f, mx::random::key(seed++));
            const Array up = mx::random::normal({N, 8}, mx::float32, 0.0f, 0.01f, mx::random::key(seed++));
            const std::vector<LoraBypass> loras{LoraBypass(down, up, 0.5f)};
            const Array delta_ref = Array(0.5f, mx::float32) * mx::matmul(mx::matmul(x, mx::transpose(down)), mx::transpose(up));

            Weights w;
            w.tensors.emplace("u.weight", make_fp8_weight(N, K, seed++));
            w.tensors.emplace("u.weight_scale", Array(0.02f, mx::float32));
            w.tensors.emplace("ub.weight", make_fp8_weight(N, K, seed++));
            w.tensors.emplace("ub.weight_scale_inv", mx::full({2, 2}, 0.025f, mx::float32));
            prepare_fp8_weights(w);

            const Array base_s = linear_auto(x, w, "u");
            const Array lora_s = linear_auto(x, w, "u", loras);
            const Array base_b = linear_auto(x, w, "ub");
            const Array lora_b = linear_auto(x, w, "ub", loras);
            check(max_abs_diff_f32(lora_s, base_s + delta_ref) <= 1e-5f &&
                      max_abs_diff_f32(lora_b, base_b + delta_ref) <= 1e-5f,
                  "fp8_unaligned_k192_scaled_and_block128_fallback_and_lora_bypass");
        }

        // Fail-closed rejection of MXFP8 (uint8 scale), NVFP4 (weight_scale_2), missing scale,
        // non-positive/NaN scale, and bad comfy_quant.
        {
            auto rejects = [](auto fn) {
                try {
                    (void)fn();
                    return false;
                } catch (const std::runtime_error&) {
                    return true;
                }
            };
            Weights w_mxfp8;
            w_mxfp8.tensors.emplace("m.weight", mx::zeros({128, 128}, mx::uint8));
            w_mxfp8.tensors.emplace("m.weight_scale", mx::zeros({128, 4}, mx::uint8));
            Weights w_nvfp4;
            w_nvfp4.tensors.emplace("n.weight", mx::zeros({128, 128}, mx::uint8));
            w_nvfp4.tensors.emplace("n.weight_scale", mx::ones({128}, mx::float32));
            w_nvfp4.tensors.emplace("n.weight_scale_2", Array(1.0f, mx::float32));
            Weights w_unscaled;
            w_unscaled.tensors.emplace("u.weight", mx::zeros({128, 128}, mx::uint8));
            Weights w_bad_cq;
            w_bad_cq.tensors.emplace("c.weight", mx::zeros({128, 128}, mx::uint8));
            w_bad_cq.tensors.emplace("c.weight_scale", Array(1.0f, mx::float32));
            w_bad_cq.tensors.emplace("c.comfy_quant", make_comfy_quant_u8(R"({"format": "mxfp8"})"));
            Weights w_zero_sc;
            w_zero_sc.tensors.emplace("z.weight", mx::zeros({128, 128}, mx::uint8));
            w_zero_sc.tensors.emplace("z.weight_scale", Array(0.0f, mx::float32));
            Weights w_nan_sc;
            w_nan_sc.tensors.emplace("q.weight", mx::zeros({128, 128}, mx::uint8));
            w_nan_sc.tensors.emplace("q.weight_scale", Array(std::numeric_limits<float>::quiet_NaN(), mx::float32));

            check(rejects([&] { return prepare_fp8_weights(w_mxfp8); }) &&
                      rejects([&] { return prepare_fp8_weights(w_nvfp4); }) &&
                      rejects([&] { return prepare_fp8_weights(w_unscaled); }) &&
                      rejects([&] { return prepare_fp8_weights(w_bad_cq); }) &&
                      rejects([&] { return prepare_fp8_weights(w_zero_sc); }) &&
                      rejects([&] { return prepare_fp8_weights(w_nan_sc); }),
                  "fp8_prepare_rejects_mxfp8_nvfp4_unscaled_nonpositive_nan_and_unknown_comfy_quant");
        }
    }
}

void test_fp4_mxfp4_parity_and_validation() {
    uint32_t seed = 8200;

    // 1. quantize_mxfp4_block32 GPU vs CPU exact parity (including all-zero block,
    // tiny normal block amax = 2^-124 for GPU FTZ immunity, and all 7 +/- RNE midpoints)
    // plus NaN/Inf propagation.
    {
        std::vector<float> xv(size_t(4) * 256, 0.0f);
        // Row 0, block 0: all-zero 32-element block (must encode exp=0 and all-zero nibbles, never 0x77).
        // Row 0, block 1: tiny normal block with amax = 2^-124 (bf16=0x0180 -> 3*2^-126, and 4*2^-126 = 2^-124).
        xv[32 + 0] = std::ldexp(1.0f, -124);
        xv[32 + 1] = -std::ldexp(3.0f, -126);
        xv[32 + 2] = std::ldexp(1.0f, -125);
        // Row 0, block 2: exact scale=1.0 (amax=6.0) with all 7 positive & 7 negative RNE midpoints.
        const float mids[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
        xv[64 + 0] = 6.0f;
        xv[64 + 1] = -6.0f;
        for (int i = 0; i < 7; ++i) {
            xv[64 + 2 + i] = mids[i];
            xv[64 + 9 + i] = -mids[i];
        }
        // Remaining rows: deterministic random values across dynamic range.
        const Array rfill = mx::random::normal({3, 256}, mx::float32, 0.0f, 3.5f, mx::random::key(seed++));
        mx::eval(rfill);
        std::memcpy(xv.data() + 256, rfill.data<float>(), size_t(3) * 256 * sizeof(float));

        const Array x(xv.data(), {4, 256}, mx::float32);
        const auto q_gpu = quantize_mxfp4_block32(x);
        mx::eval(q_gpu.x_q, q_gpu.x_scale);
        mx::set_default_device(mx::Device::cpu);
        const auto q_cpu = quantize_mxfp4_block32(x);
        mx::eval(q_cpu.x_q, q_cpu.x_scale);
        mx::set_default_device(mx::Device::gpu);

        const uint8_t* qp = q_gpu.x_q.data<uint8_t>();
        const uint8_t* sp = q_gpu.x_scale.data<uint8_t>();
        bool zero_blk_ok = (sp[0] == 0u);
        for (int b = 0; b < 16; ++b) {
            if (qp[b] != 0u) zero_blk_ok = false;
        }
        // Tiny normal block amax = 2^-124 = 4 * 2^-126 -> exp_u8 = 1 (scale = 2^-126), element 0 = 4.0 -> nibble 6.
        const bool tiny_blk_ok = (sp[1] == 1u) && ((qp[16] & 0x0Fu) == 6u);
        // RNE midpoints at scale=1.0 (exp_u8 = 127): 0.25->0, 0.75->2, 1.25->2, 1.75->4, 2.5->4, 3.5->6, 5.0->6.
        const uint8_t expected_mid_mag[7] = {0u, 2u, 2u, 4u, 4u, 6u, 6u};
        bool mids_ok = (sp[2] == 127u);
        for (int i = 0; i < 7; ++i) {
            const int pos_idx = 64 + 2 + i;
            const int neg_idx = 64 + 9 + i;
            const uint8_t pos_nib = (qp[pos_idx / 2] >> ((pos_idx & 1) * 4)) & 0x0Fu;
            const uint8_t neg_nib = (qp[neg_idx / 2] >> ((neg_idx & 1) * 4)) & 0x0Fu;
            if (pos_nib != expected_mid_mag[i] || neg_nib != (0x08u | expected_mid_mag[i])) {
                mids_ok = false;
            }
        }
        check(mx::array_equal(q_gpu.x_q, q_cpu.x_q).item<bool>() &&
                  mx::array_equal(q_gpu.x_scale, q_cpu.x_scale).item<bool>() &&
                  zero_blk_ok && tiny_blk_ok && mids_ok,
              "mxfp4_quantize_block32_gpu_matches_cpu_0_ulp_with_zero_tiny_and_rne_midpoints");

        std::vector<float> xnf(size_t(4) * 256, 0.5f);
        xnf[size_t(1) * 256 + 37] = std::numeric_limits<float>::quiet_NaN();
        xnf[size_t(2) * 256 + 100] = std::numeric_limits<float>::infinity();
        const Array x_nf(xnf.data(), {4, 256}, mx::float32);
        const auto q_nf = quantize_mxfp4_block32(x_nf);
        mx::eval(q_nf.x_scale);
        const uint8_t* snf = q_nf.x_scale.data<uint8_t>();
        const bool nan_blk = (snf[1 * 8 + 1] == 0xFFu) && (snf[1 * 8 + 0] != 0xFFu);
        const bool inf_blk = (snf[2 * 8 + 3] == 0xFFu) && (snf[2 * 8 + 0] != 0xFFu);
        const bool ok_row = (snf[0] != 0xFFu) && (snf[3 * 8] != 0xFFu);
        check(nan_blk && inf_blk && ok_row, "mxfp4_quantize_block32_propagates_nan_inf_to_e8m0_0xff");
    }

    // 2. MXFP4 (G=32) matrix sweep (W4A4 linear_mxfp4 vs VESPERFORGE_FP4_REF=1),
    // high-precision compressed MLX mxfp4 fallback vs decoded reference, unaligned K fallback,
    // NaN propagation, and LoRA bypass.
    {
        auto make_mxfp4_layer = [&](Weights& w, const std::string& p, int N, int K, bool with_bias) {
            const Array wf = mx::random::normal({N, K}, mx::float32, 0.0f, 0.5f, mx::random::key(seed++));
            const auto qw = quantize_mxfp4_block32(wf);
            w.tensors.emplace(p + ".weight", qw.x_q);
            w.tensors.emplace(p + ".weight_scale", qw.x_scale);
            w.tensors.emplace(p + ".comfy_quant", make_comfy_quant_u8(R"({"format": "mxfp4", "group_size": 32})"));
            if (with_bias) {
                w.tensors.emplace(p + ".bias", mx::random::normal({N}, mx::float32, 0.0f, 0.25f, mx::random::key(seed++)));
            }
        };

        bool mxfp4_ok = true;
        for (const int K : {256, 512}) {
            for (const int N : {64, 127, 128}) {
                Weights w;
                make_mxfp4_layer(w, "mx", N, K, N == 127);
                prepare_fp4_weights(w);
                for (const int M : {63, 64, 65, 129}) {
                    for (const mx::Dtype dt : {mx::float32, mx::bfloat16}) {
                        const Array x = mx::astype(
                            mx::random::normal({M, K}, mx::float32, 0.0f, 0.6f, mx::random::key(seed++)), dt);
                        const auto qx = quantize_mxfp4_block32(x);
                        const Array y1 = linear_mxfp4(qx, w, "mx", dt);
                        const Array y2 = linear_mxfp4(qx, w, "mx", dt);
                        Array y_ref(0.0f);
                        {
                            ScopedEnvVar ref_env("VESPERFORGE_FP4_REF", "1");
                            y_ref = linear_mxfp4(qx, w, "mx", dt);
                        }
                        if (!bit_equal_f32(y1, y2)) {
                            mxfp4_ok = false;
                            break;
                        }
                        const float diff = max_abs_diff_f32(y1, y_ref);
                        const float mag = mx::max(mx::abs(mx::astype(y_ref, mx::float32))).item<float>();
                        const float tol = (dt == mx::bfloat16) ? std::max(0.125f, 2e-2f * mag)
                                                               : std::max(1e-4f, 1e-4f * mag);
                        if (!(diff <= tol)) {
                            std::printf("  [mxfp4 fail] M=%d N=%d K=%d diff=%g tol=%g\n", M, N, K, diff, tol);
                            mxfp4_ok = false;
                            break;
                        }
                    }
                    if (!mxfp4_ok) break;
                }
                if (!mxfp4_ok) break;
            }
            if (!mxfp4_ok) break;
        }
        check(mxfp4_ok, "mxfp4_matrix_sweep_deterministic_and_matches_ref");

        // High-precision MLX mxfp4 fallback (linear_auto on small/unaligned shapes) directly
        // compared against exact decoded FP32 weight matmul.
        {
            bool high_prec_ok = true;
            for (const int K : {64, 96, 256}) {
                for (const int N : {64, 129}) {
                    Weights w;
                    make_mxfp4_layer(w, "mxhp", N, K, N == 129);
                    prepare_fp4_weights(w);
                    const Array w_f32 = decode_fp4_e2m1fn_array(w.get("mxhp.weight"));
                    const Array s_f32 = decode_e8m0_array(w.get("mxhp.weight_scale"));
                    const Array w_deq = mx::reshape(
                        mx::reshape(w_f32, {N, K / 32, 32}) * mx::expand_dims(s_f32, -1), {N, K});
                    for (const int M : {1, 33}) {
                        for (const mx::Dtype dt : {mx::float32, mx::bfloat16, mx::float16}) {
                            const Array x = mx::astype(
                                mx::random::normal({M, K}, mx::float32, 0.0f, 0.5f, mx::random::key(seed++)), dt);
                            const Array y = linear_auto(x, w, "mxhp");
                            Array y_ref = mx::matmul(mx::astype(x, mx::float32), mx::transpose(w_deq));
                            if (w.has("mxhp.bias")) {
                                y_ref = y_ref + w.get("mxhp.bias");
                            }
                            const float diff = max_abs_diff_f32(y, y_ref);
                            const float mag = mx::max(mx::abs(y_ref)).item<float>();
                            const float tol = (dt == mx::float32)
                                ? std::max(1e-3f, 2e-3f * mag)
                                : std::max(0.125f, 3e-2f * mag);
                            if (!(diff <= tol)) {
                                std::printf("  [mxfp4 high_prec fail] M=%d N=%d K=%d diff=%g tol=%g\n",
                                            M, N, K, diff, tol);
                                high_prec_ok = false;
                                break;
                            }
                        }
                        if (!high_prec_ok) break;
                    }
                    if (!high_prec_ok) break;
                }
                if (!high_prec_ok) break;
            }
            check(high_prec_ok, "mxfp4_high_prec_fallback_matches_decoded_fp32_reference");
        }

        // Unaligned K=96 MXFP4 fallback + high-precision LoRA bypass + NaN propagation.
        {
            const int M = 65, N = 67, K = 96;
            Weights w;
            make_mxfp4_layer(w, "mxu", N, K, true);
            prepare_fp4_weights(w);
            const Array x = mx::random::normal({M, K}, mx::float32, 0.0f, 0.5f, mx::random::key(seed++));
            const Array down = mx::random::normal({4, K}, mx::float32, 0.0f, 0.05f, mx::random::key(seed++));
            const Array up = mx::random::normal({N, 4}, mx::float32, 0.0f, 0.05f, mx::random::key(seed++));
            const std::vector<LoraBypass> loras{LoraBypass(down, up, 0.75f)};
            const Array delta = Array(0.75f, mx::float32) * mx::matmul(mx::matmul(x, mx::transpose(down)), mx::transpose(up));
            const Array base = linear_auto(x, w, "mxu");
            const Array with_lora = linear_auto(x, w, "mxu", loras);
            check(max_abs_diff_f32(with_lora, base + delta) <= 1e-4f,
                  "mxfp4_unaligned_k96_fallback_and_lora_bypass");

            constexpr int Mn = 65, Nn = 64, Kn = 256;
            std::vector<float> xnv(size_t(Mn) * Kn, 0.25f);
            xnv[size_t(3) * Kn + 17] = std::numeric_limits<float>::quiet_NaN();
            const Array x_nan(xnv.data(), {Mn, Kn}, mx::float32);
            Weights wn;
            wn.tensors.emplace("mx.weight", mx::full({Nn, Kn / 2}, uint8_t(0x22), mx::uint8));
            wn.tensors.emplace("mx.weight_scale", mx::full({Nn, Kn / 32}, uint8_t(127), mx::uint8));
            prepare_fp4_weights(wn);

            auto row3_nan_only = [&](const Array& y) {
                const Array yc = mx::contiguous(mx::astype(y, mx::float32));
                mx::eval(yc);
                const float* yp = yc.data<float>();
                for (int r = 0; r < Mn; ++r) {
                    for (int c = 0; c < Nn; ++c) {
                        const float v = yp[size_t(r) * Nn + c];
                        if (r == 3) {
                            if (!std::isnan(v)) return false;
                        } else if (!std::isfinite(v)) {
                            return false;
                        }
                    }
                }
                return true;
            };
            check(row3_nan_only(linear_auto(x_nan, wn, "mx")) &&
                      row3_nan_only(linear_mxfp4(quantize_mxfp4_block32(x_nan), wn, "mx", mx::float32)),
                  "mxfp4_propagates_nan_fail_closed");
        }
    }

        // 3. Fail-closed validation of malformed MXFP4 scales and bad .comfy_quant.
        {
            auto rejects = [](auto fn) {
                try {
                    (void)fn();
                    return false;
                } catch (const std::runtime_error&) {
                    return true;
                }
            };
            Weights w_mx_nan;
            w_mx_nan.tensors.emplace("m.weight", mx::zeros({64, 128}, mx::uint8));
            w_mx_nan.tensors.emplace("m.weight_scale", mx::full({64, 8}, uint8_t(0xFF), mx::uint8));

            Weights w_nvfp4_no_s2;
            w_nvfp4_no_s2.tensors.emplace("n.weight", mx::zeros({64, 128}, mx::uint8));
            w_nvfp4_no_s2.tensors.emplace("n.weight_scale", mx::full({64, 16}, uint8_t(0x38), mx::uint8));

            Weights w_bad_cq_fmt;
            w_bad_cq_fmt.tensors.emplace("c.weight", mx::zeros({64, 128}, mx::uint8));
            w_bad_cq_fmt.tensors.emplace("c.weight_scale", mx::full({64, 8}, uint8_t(127), mx::uint8));
            w_bad_cq_fmt.tensors.emplace("c.comfy_quant", make_comfy_quant_u8(R"({"format": "nvfp4"})"));

            Weights w_bad_cq_key;
            w_bad_cq_key.tensors.emplace("k.weight", mx::zeros({64, 128}, mx::uint8));
            w_bad_cq_key.tensors.emplace("k.weight_scale", mx::full({64, 8}, uint8_t(127), mx::uint8));
            w_bad_cq_key.tensors.emplace("k.comfy_quant", make_comfy_quant_u8(R"({"format": "mxfp4", "per_row": true})"));

            check(rejects([&] { return prepare_fp4_weights(w_mx_nan); }) &&
                      rejects([&] { return prepare_fp4_weights(w_nvfp4_no_s2); }) &&
                      rejects([&] { return prepare_fp4_weights(w_bad_cq_fmt); }) &&
                      rejects([&] { return prepare_fp4_weights(w_bad_cq_key); }),
                  "mxfp4_prepare_rejects_nan_scale_missing_s2_and_invalid_comfy_quant");
        }
}

void test_fp4_nvfp4_comfy_parity_and_validation() {
    uint32_t seed = 8600;

    // Independent comfy-kitchen hi_first=True + cuBLAS to_blocked NVFP4 (G=16) encoder.
    auto to_blocked_host = [](const std::vector<uint8_t>& logical, int n, int k_blocks) -> std::vector<uint8_t> {
        const int n_pad = ((n + 127) / 128) * 128;
        const int k_pad = ((k_blocks + 3) / 4) * 4;
        const int n_cb = k_pad / 4;
        std::vector<uint8_t> blocked(static_cast<size_t>(n_pad) * static_cast<size_t>(k_pad), 0u);
        for (int r = 0; r < n; ++r) {
            const int rb = r / 128;
            const int g4 = (r % 128) / 32;
            const int lane32 = r % 32;
            for (int c = 0; c < k_blocks; ++c) {
                const int cb = c / 4;
                const int k4 = c % 4;
                const size_t dst = (((static_cast<size_t>(rb) * static_cast<size_t>(n_cb) + static_cast<size_t>(cb)) * 32u +
                                     static_cast<size_t>(lane32)) * 4u + static_cast<size_t>(g4)) * 4u + static_cast<size_t>(k4);
                blocked[dst] = logical[static_cast<size_t>(r) * static_cast<size_t>(k_blocks) + static_cast<size_t>(c)];
            }
        }
        return blocked;
    };

    auto encode_nvfp4_comfy = [&](const std::vector<float>& wf, int n, int k, float s2,
                                  Array& w_hi_out, Array& ws_blocked_out, Array& w_deq_ref_out) {
        const int k_blocks = k / 16;
        const int n_pad = ((n + 127) / 128) * 128;
        const int k_pad = ((k_blocks + 3) / 4) * 4;
        std::vector<uint8_t> packed(static_cast<size_t>(n) * static_cast<size_t>(k / 2), 0u);
        std::vector<uint8_t> logical_s(static_cast<size_t>(n) * static_cast<size_t>(k_blocks), 0u);
        std::vector<float> ref(static_cast<size_t>(n) * static_cast<size_t>(k), 0.0f);
        for (int r = 0; r < n; ++r) {
            for (int kb = 0; kb < k_blocks; ++kb) {
                float amax = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    amax = std::fmax(amax, std::fabs(wf[static_cast<size_t>(r) * static_cast<size_t>(k) + static_cast<size_t>(kb * 16 + j)]));
                }
                uint8_t sb = 0u;
                float s_f32 = 0.0f;
                if (amax > 0.0f) {
                    const float target = std::fmin(amax / (6.0f * s2), 448.0f);
                    sb = vf::metal41::encode_fp8_e4m3fn(target);
                    if (sb == 0u) sb = 1u;
                    if (sb > 0x7Eu) sb = 0x7Eu;
                    s_f32 = vf::metal41::decode_fp8_e4m3fn(sb);
                }
                logical_s[static_cast<size_t>(r) * static_cast<size_t>(k_blocks) + static_cast<size_t>(kb)] = sb;
                const float inv = (s_f32 > 0.0f) ? (1.0f / (s_f32 * s2)) : 0.0f;
                for (int j = 0; j < 16; j += 2) {
                    const size_t i0 = static_cast<size_t>(r) * static_cast<size_t>(k) + static_cast<size_t>(kb * 16 + j);
                    const uint8_t n0 = (s_f32 > 0.0f) ? vf::metal41::encode_fp4_e2m1fn(wf[i0] * inv) : 0u;
                    const uint8_t n1 = (s_f32 > 0.0f) ? vf::metal41::encode_fp4_e2m1fn(wf[i0 + 1] * inv) : 0u;
                    // comfy-kitchen hi_first=True: even element in high nibble, odd in low nibble.
                    packed[static_cast<size_t>(r) * static_cast<size_t>(k / 2) + static_cast<size_t>(kb * 8 + j / 2)] =
                        static_cast<uint8_t>(((n0 & 0x0Fu) << 4) | (n1 & 0x0Fu));
                    ref[i0] = vf::metal41::decode_fp4_e2m1fn(n0) * s_f32 * s2;
                    ref[i0 + 1] = vf::metal41::decode_fp4_e2m1fn(n1) * s_f32 * s2;
                }
            }
        }
        const auto blocked = to_blocked_host(logical_s, n, k_blocks);
        w_hi_out = Array(packed.data(), {n, k / 2}, mx::uint8);
        ws_blocked_out = Array(blocked.data(), {n_pad, k_pad}, mx::uint8);
        w_deq_ref_out = Array(ref.data(), {n, k}, mx::float32);
    };

    // 1. Matrix sweep across N % 128 != 0, K % 32 == 16 (K=48, 80) and K % 32 == 0 (K=64, 128),
    // including all-zero 16-element blocks (0x00 scale), float16 activation overflow guard,
    // idempotent prepare_fp4_weights, finalize_nvfp4_weights parity, and VESPERFORGE_FP4_REF=1.
    {
        bool sweep_ok = true;
        for (const int K : {48, 64, 80, 128}) {
            for (const int N : {64, 65, 129}) {
                const Array wf_arr = mx::random::normal({N, K}, mx::float32, 0.0f, 0.5f, mx::random::key(seed++));
                mx::eval(wf_arr);
                std::vector<float> wf(static_cast<size_t>(N) * static_cast<size_t>(K));
                std::memcpy(wf.data(), wf_arr.data<float>(), wf.size() * sizeof(float));
                // Force an all-zero 16-element block in row 0 block 0 (scale == 0x00).
                for (int j = 0; j < 16; ++j) wf[static_cast<size_t>(j)] = 0.0f;

                Array w_hi(0), ws_blk(0), w_ref(0.0f);
                const float s2 = 0.0025f;
                encode_nvfp4_comfy(wf, N, K, s2, w_hi, ws_blk, w_ref);

                Weights w;
                w.tensors.emplace("nv.weight", w_hi);
                w.tensors.emplace("nv.weight_scale", ws_blk);
                w.tensors.emplace("nv.weight_scale_2", Array(s2, mx::float32));
                if (N == 65) {
                    w.tensors.emplace("nv.comfy_quant",
                                      make_comfy_quant_u8(R"({"format": "nvfp4", "full_precision_matrix_mult": true})"));
                    w.tensors.emplace("nv.bias", mx::random::normal({N}, mx::float32, 0.0f, 0.2f, mx::random::key(seed++)));
                }
                prepare_fp4_weights(w);
                prepare_fp4_weights(w); // Must be idempotent (must not double-unswizzle).

                for (const int M : {1, 17, 65}) {
                    for (const mx::Dtype dt : {mx::float32, mx::bfloat16, mx::float16}) {
                        const Array x = mx::astype(
                            mx::random::normal({M, K}, mx::float32, 0.0f, 0.8f, mx::random::key(seed++)), dt);
                        const Array y_unfin = linear_auto(x, w, "nv");
                        Array y_ref_env(0.0f);
                        {
                            ScopedEnvVar ref_env("VESPERFORGE_FP4_REF", "1");
                            y_ref_env = linear_auto(x, w, "nv");
                        }
                        Array y_dense = mx::matmul(mx::astype(x, mx::float32), mx::transpose(w_ref));
                        if (w.has("nv.bias")) {
                            y_dense = y_dense + w.get("nv.bias");
                        }
                        const float diff_dense = max_abs_diff_f32(y_unfin, y_dense);
                        const float diff_ref = max_abs_diff_f32(y_unfin, y_ref_env);
                        const float mag = mx::max(mx::abs(y_dense)).item<float>();
                        const float tol = (dt == mx::float32)
                            ? std::max(1e-3f, 2e-3f * mag)
                            : std::max(0.125f, 3e-2f * mag);
                        if (!(diff_dense <= tol) || !(diff_ref <= tol)) {
                            std::printf("  [nvfp4 fail] M=%d N=%d K=%d dt=%d diff_dense=%g diff_ref=%g tol=%g\n",
                                        M, N, K, static_cast<int>(dt.val()), diff_dense, diff_ref, tol);
                            sweep_ok = false;
                            break;
                        }
                    }
                    if (!sweep_ok) break;
                }
                if (!sweep_ok) break;

                // finalize_nvfp4_weights must match unfinalized path at 0 ULP and be idempotent.
                const Array x_fin = mx::astype(
                    mx::random::normal({8, K}, mx::float32, 0.0f, 0.5f, mx::random::key(seed++)), mx::bfloat16);
                const Array y_before_fin = linear_auto(x_fin, w, "nv");
                const int n_fin1 = finalize_nvfp4_weights(w);
                const int n_fin2 = finalize_nvfp4_weights(w);
                const Array y_after_fin = linear_auto(x_fin, w, "nv");
                if (n_fin1 != 1 || n_fin2 != 0 || !bit_equal_f32(y_before_fin, y_after_fin)) {
                    sweep_ok = false;
                    break;
                }
            }
            if (!sweep_ok) break;
        }
        check(sweep_ok, "nvfp4_comfy_sweep_zero_block_unaligned_k48_f16_and_finalize_parity");
    }

    // 2. Alternating even/odd 16-element block scales (0.5 vs 128.0) and asymmetric even/odd
    // nibbles (6.0 vs 0.5) to catch any hi_first nibble-order or cross-half-block mixing bug.
    {
        constexpr int M = 4, N = 130, K = 64;
        const int k_blocks = K / 16;
        std::vector<uint8_t> packed(static_cast<size_t>(N) * static_cast<size_t>(K / 2));
        std::vector<uint8_t> logical_s(static_cast<size_t>(N) * static_cast<size_t>(k_blocks));
        std::vector<float> ref(static_cast<size_t>(N) * static_cast<size_t>(K));
        const uint8_t s_lo = vf::metal41::encode_fp8_e4m3fn(0.5f);
        const uint8_t s_hi = vf::metal41::encode_fp8_e4m3fn(128.0f);
        const float s2 = 0.01f;
        for (int r = 0; r < N; ++r) {
            for (int kb = 0; kb < k_blocks; ++kb) {
                const uint8_t sb = ((r + kb) & 1) ? s_hi : s_lo;
                const float sf = vf::metal41::decode_fp8_e4m3fn(sb);
                logical_s[static_cast<size_t>(r) * static_cast<size_t>(k_blocks) + static_cast<size_t>(kb)] = sb;
                for (int j = 0; j < 16; j += 2) {
                    // hi_first=True: even element = 6.0 (nib 7), odd element = -0.5 (nib 9)
                    packed[static_cast<size_t>(r) * static_cast<size_t>(K / 2) + static_cast<size_t>(kb * 8 + j / 2)] =
                        static_cast<uint8_t>((7u << 4) | 9u);
                    ref[static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(kb * 16 + j)] = 6.0f * sf * s2;
                    ref[static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(kb * 16 + j + 1)] = -0.5f * sf * s2;
                }
            }
        }
        const auto blocked = to_blocked_host(logical_s, N, k_blocks);
        Weights w;
        w.tensors.emplace("alt.weight", Array(packed.data(), {N, K / 2}, mx::uint8));
        w.tensors.emplace("alt.weight_scale", Array(blocked.data(), {256, 4}, mx::uint8));
        w.tensors.emplace("alt.weight_scale_2", Array(s2, mx::float32));
        prepare_fp4_weights(w);
        const Array x = mx::random::normal({M, K}, mx::float32, 0.0f, 1.0f, mx::random::key(seed++));
        const Array y = linear_auto(x, w, "alt");
        const Array y_ref = mx::matmul(x, mx::transpose(Array(ref.data(), {N, K}, mx::float32)));
        const float diff = max_abs_diff_f32(y, y_ref);
        const float mag = mx::max(mx::abs(y_ref)).item<float>();
        check(diff <= std::max(1e-3f, 2e-3f * mag),
              "nvfp4_alternating_halfblock_scales_0p5_128_and_nibble_order");
    }

    // 3. Tail 0x7F NaN poisoning on backing buffers (K=48 and K=64, N=65) + LoRA bypass.
    {
        bool tail_ok = true;
        for (const int K : {48, 64}) {
            const int N = 65;
            const int k_blocks = K / 16;
            const int n_pad = 128;
            const int k_pad = ((k_blocks + 3) / 4) * 4;
            const Array wf_arr = mx::random::normal({N, K}, mx::float32, 0.0f, 0.4f, mx::random::key(seed++));
            mx::eval(wf_arr);
            std::vector<float> wf(static_cast<size_t>(N) * static_cast<size_t>(K));
            std::memcpy(wf.data(), wf_arr.data<float>(), wf.size() * sizeof(float));
            Array w_hi(0), ws_blk(0), w_ref(0.0f);
            encode_nvfp4_comfy(wf, N, K, 0.02f, w_hi, ws_blk, w_ref);
            mx::eval(w_hi, ws_blk);

            // Place into 0x7F-poisoned backing buffers with trailing poison rows and columns.
            std::vector<uint8_t> w_big(static_cast<size_t>(N + 16) * static_cast<size_t>(K / 2 + 16), 0x7Fu);
            const uint8_t* wp = w_hi.data<uint8_t>();
            for (int r = 0; r < N; ++r) {
                std::memcpy(w_big.data() + static_cast<size_t>(r) * static_cast<size_t>(K / 2 + 16),
                            wp + static_cast<size_t>(r) * static_cast<size_t>(K / 2),
                            static_cast<size_t>(K / 2));
            }
            std::vector<uint8_t> s_big(static_cast<size_t>(n_pad + 16) * static_cast<size_t>(k_pad + 4), 0x7Fu);
            const uint8_t* sp = ws_blk.data<uint8_t>();
            for (int r = 0; r < n_pad; ++r) {
                std::memcpy(s_big.data() + static_cast<size_t>(r) * static_cast<size_t>(k_pad + 4),
                            sp + static_cast<size_t>(r) * static_cast<size_t>(k_pad),
                            static_cast<size_t>(k_pad));
            }
            const Array w_view = mx::slice(Array(w_big.data(), {N + 16, K / 2 + 16}, mx::uint8), {0, 0}, {N, K / 2});
            const Array s_view = mx::slice(Array(s_big.data(), {n_pad + 16, k_pad + 4}, mx::uint8), {0, 0}, {n_pad, k_pad});

            Weights w;
            w.tensors.emplace("p.weight", w_view);
            w.tensors.emplace("p.weight_scale", s_view);
            w.tensors.emplace("p.weight_scale_2", Array(0.02f, mx::float32));
            prepare_fp4_weights(w);

            const Array x = mx::random::normal({12, K}, mx::float32, 0.0f, 0.5f, mx::random::key(seed++));
            const Array down = mx::random::normal({4, K}, mx::float32, 0.0f, 0.05f, mx::random::key(seed++));
            const Array up = mx::random::normal({N, 4}, mx::float32, 0.0f, 0.05f, mx::random::key(seed++));
            const std::vector<LoraBypass> loras{LoraBypass(down, up, 0.5f)};
            const Array base = linear_auto(x, w, "p");
            const Array with_lora = linear_auto(x, w, "p", loras);
            const Array y_ref = mx::matmul(x, mx::transpose(w_ref));
            const Array delta = Array(0.5f, mx::float32) * mx::matmul(mx::matmul(x, mx::transpose(down)), mx::transpose(up));
            const float diff = max_abs_diff_f32(base, y_ref);
            const float mag = mx::max(mx::abs(y_ref)).item<float>();
            const float tol = std::max(1e-3f, 2e-3f * mag);
            const float lora_diff = max_abs_diff_f32(with_lora, base + delta);
            const bool finite_ok = mx::all(mx::isfinite(base)).item<bool>() &&
                                   mx::all(mx::isfinite(with_lora)).item<bool>();
            if (!finite_ok || !(diff <= tol) || !(lora_diff <= 1e-4f)) {
                std::printf("  [nvfp4 tail fail] K=%d finite=%d diff=%g tol=%g lora_diff=%g\n",
                            K, int(finite_ok), diff, tol, lora_diff);
                tail_ok = false;
                break;
            }
        }
        check(tail_ok, "nvfp4_tail_0x7f_poisoned_k48_k64_and_lora_bypass");
    }

    // 4. Fail-closed rejection of 0x7F/0xFF scales, NaN/Inf/0/neg weight_scale_2,
    // unpadded scale shape, missing weight_scale_2, and bad .comfy_quant.
    {
        auto rejects = [](auto fn) {
            try {
                (void)fn();
                return false;
            } catch (const std::runtime_error&) {
                return true;
            }
        };
        auto make_bad = [&](uint8_t s_byte, float s2_val) {
            Weights w;
            w.tensors.emplace("n.weight", mx::zeros({65, 24}, mx::uint8));
            w.tensors.emplace("n.weight_scale", mx::full({128, 4}, s_byte, mx::uint8));
            w.tensors.emplace("n.weight_scale_2", Array(s2_val, mx::float32));
            return w;
        };
        Weights w_nan_s = make_bad(0x7Fu, 1.0f);
        Weights w_neg_s = make_bad(0xFFu, 1.0f);
        Weights w_sign_s = make_bad(0x80u, 1.0f);
        Weights w_s2_nan = make_bad(0x38u, std::numeric_limits<float>::quiet_NaN());
        Weights w_s2_inf = make_bad(0x38u, std::numeric_limits<float>::infinity());
        Weights w_s2_zero = make_bad(0x38u, 0.0f);
        Weights w_s2_neg = make_bad(0x38u, -0.5f);
        Weights w_unpadded;
        w_unpadded.tensors.emplace("n.weight", mx::zeros({65, 24}, mx::uint8));
        w_unpadded.tensors.emplace("n.weight_scale", mx::full({65, 3}, uint8_t(0x38), mx::uint8));
        w_unpadded.tensors.emplace("n.weight_scale_2", Array(1.0f, mx::float32));
        Weights w_bad_cq = make_bad(0x38u, 1.0f);
        w_bad_cq.tensors.emplace("n.comfy_quant", make_comfy_quant_u8(R"({"format": "mxfp4"})"));
        Weights w_bad_cq_convrot = make_bad(0x38u, 1.0f);
        w_bad_cq_convrot.tensors.emplace("n.comfy_quant", make_comfy_quant_u8(R"({"format": "nvfp4", "convrot": true})"));
        Weights w_ok_cq_fp_false = make_bad(0x38u, 1.0f);
        w_ok_cq_fp_false.tensors.emplace(
            "n.comfy_quant",
            make_comfy_quant_u8(R"({"format": "nvfp4", "full_precision_matrix_mult": false})"));

        check(rejects([&] { return prepare_fp4_weights(w_nan_s); }) &&
                  rejects([&] { return prepare_fp4_weights(w_neg_s); }) &&
                  rejects([&] { return prepare_fp4_weights(w_sign_s); }) &&
                  rejects([&] { return prepare_fp4_weights(w_s2_nan); }) &&
                  rejects([&] { return prepare_fp4_weights(w_s2_inf); }) &&
                  rejects([&] { return prepare_fp4_weights(w_s2_zero); }) &&
                  rejects([&] { return prepare_fp4_weights(w_s2_neg); }) &&
                  rejects([&] { return prepare_fp4_weights(w_unpadded); }) &&
                  rejects([&] { return prepare_fp4_weights(w_bad_cq); }) &&
                  rejects([&] { return prepare_fp4_weights(w_bad_cq_convrot); }) &&
                  prepare_fp4_weights(w_ok_cq_fp_false) == 1,
              "nvfp4_prepare_rejects_nan_neg_scales_bad_s2_unpadded_and_bad_comfy_quant");
    }

    // 5. Production Krea 2 shape (N=1536, K=6144, M in {1, 12, 600}, BF16) vs VESPERFORGE_FP4_REF=1.
    {
        constexpr int N = 1536;
        constexpr int K = 6144;
        constexpr int k_blocks = K / 16;
        constexpr int n_pad = ((N + 127) / 128) * 128;
        constexpr int k_pad = ((k_blocks + 3) / 4) * 4;
        const Array w_packed = mx::random::randint(0, 256, {N, K / 2}, mx::uint8, mx::random::key(seed++));
        const Array ws_blk = mx::random::randint(1, 0x60, {n_pad, k_pad}, mx::uint8, mx::random::key(seed++));
        const float s2 = 0.002f;

        Weights w;
        w.tensors.emplace("prod.weight", w_packed);
        w.tensors.emplace("prod.weight_scale", ws_blk);
        w.tensors.emplace("prod.weight_scale_2", Array(s2, mx::float32));
        prepare_fp4_weights(w);
        finalize_nvfp4_weights(w);

        bool prod_ok = true;
        for (const int M : {1, 12, 600}) {
            const Array x = mx::astype(
                mx::random::normal({M, K}, mx::float32, 0.0f, 0.25f, mx::random::key(seed++)),
                mx::bfloat16);
            const Array y_fast = linear_auto(x, w, "prod");
            Array y_ref(0.0f);
            {
                ScopedEnvVar ref_env("VESPERFORGE_FP4_REF", "1");
                y_ref = linear_auto(x, w, "prod");
            }
            const float diff = max_abs_diff_f32(y_fast, y_ref);
            const float mag = mx::max(mx::abs(mx::astype(y_ref, mx::float32))).item<float>();
            const float tol = std::max(0.25f, 3e-2f * mag);
            if (!(diff <= tol) || !mx::all(mx::isfinite(y_fast)).item<bool>()) {
                std::printf("  [nvfp4 prod fail] M=%d N=%d K=%d diff=%g mag=%g tol=%g\n",
                            M, N, K, diff, mag, tol);
                prod_ok = false;
                break;
            }
        }
        check(prod_ok, "nvfp4_production_shape_n1536_k6144_m1_12_600_bf16_matches_ref");
    }

    // 6. NVFP4 AWQ pre_quant_scale (multiply x * pqs before matmul) + fail-closed validation.
    {
        constexpr int M = 6, N = 64, K = 64;
        const Array wf_arr = mx::random::normal({N, K}, mx::float32, 0.0f, 0.4f, mx::random::key(seed++));
        mx::eval(wf_arr);
        std::vector<float> wf(static_cast<size_t>(N) * static_cast<size_t>(K));
        std::memcpy(wf.data(), wf_arr.data<float>(), wf.size() * sizeof(float));
        Array w_hi(0), ws_blk(0), w_ref(0.0f);
        encode_nvfp4_comfy(wf, N, K, 0.02f, w_hi, ws_blk, w_ref);

        const Array pqs_f32 = 0.5f + mx::abs(mx::random::normal({K}, mx::float32, 0.0f, 0.5f, mx::random::key(seed++)));
        const Array pqs_bf16 = mx::astype(pqs_f32, mx::bfloat16);
        const Array x = mx::random::normal({M, K}, mx::float32, 0.0f, 0.5f, mx::random::key(seed++));
        const Array down = mx::random::normal({4, K}, mx::float32, 0.0f, 0.05f, mx::random::key(seed++));
        const Array up = mx::random::normal({N, 4}, mx::float32, 0.0f, 0.05f, mx::random::key(seed++));
        const std::vector<LoraBypass> loras{LoraBypass(down, up, 0.5f)};

        Weights w;
        w.tensors.emplace("awq.weight", w_hi);
        w.tensors.emplace("awq.weight_scale", ws_blk);
        w.tensors.emplace("awq.weight_scale_2", Array(0.02f, mx::float32));
        w.tensors.emplace("awq.pre_quant_scale", pqs_bf16);
        w.tensors.emplace("awq.comfy_quant", make_comfy_quant_u8(R"({"format": "nvfp4"})"));
        prepare_fp4_weights(w);
        finalize_nvfp4_weights(w);

        const Array y_awq = linear_auto(x, w, "awq");
        const Array y_awq_lora = linear_auto(x, w, "awq", loras);
        const Array y_ref = mx::matmul(x * mx::astype(pqs_bf16, mx::float32), mx::transpose(w_ref));
        const Array lora_delta = Array(0.5f, mx::float32) * mx::matmul(mx::matmul(x, mx::transpose(down)), mx::transpose(up));
        const float diff = max_abs_diff_f32(y_awq, y_ref);
        const float mag = mx::max(mx::abs(y_ref)).item<float>();
        const float tol = std::max(1e-3f, 2e-3f * mag);
        const float lora_diff = max_abs_diff_f32(y_awq_lora, y_awq + lora_delta);
        if (!(diff <= tol) || !(lora_diff <= 1e-4f)) {
            std::printf("  [nvfp4 awq fail] diff=%g mag=%g tol=%g lora_diff=%g\n",
                        diff, mag, tol, lora_diff);
        }
        check(diff <= tol && lora_diff <= 1e-4f, "nvfp4_awq_pre_quant_scale_mul_and_unscaled_lora_parity");

        auto rejects = [](auto fn) {
            try {
                (void)fn();
                return false;
            } catch (const std::runtime_error&) {
                return true;
            }
        };
        auto make_pqs_case = [&](Array pqs) {
            Weights wb;
            wb.tensors.emplace("n.weight", mx::zeros({64, 32}, mx::uint8));
            wb.tensors.emplace("n.weight_scale", mx::full({128, 4}, uint8_t(0x38), mx::uint8));
            wb.tensors.emplace("n.weight_scale_2", Array(1.0f, mx::float32));
            wb.tensors.emplace("n.pre_quant_scale", std::move(pqs));
            return wb;
        };
        std::vector<float> nan_v(K, 1.0f);
        nan_v[3] = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> inf_v(K, 1.0f);
        inf_v[5] = std::numeric_limits<float>::infinity();
        Weights w_bad_shape = make_pqs_case(mx::ones({K - 1}, mx::float32));
        Weights w_bad_rank = make_pqs_case(mx::ones({1, K}, mx::float32));
        Weights w_bad_dtype = make_pqs_case(mx::ones({K}, mx::int32));
        Weights w_bad_nan = make_pqs_case(Array(nan_v.data(), {K}, mx::float32));
        Weights w_bad_inf = make_pqs_case(Array(inf_v.data(), {K}, mx::float32));
        check(rejects([&] { return prepare_fp4_weights(w_bad_shape); }) &&
                  rejects([&] { return prepare_fp4_weights(w_bad_rank); }) &&
                  rejects([&] { return prepare_fp4_weights(w_bad_dtype); }) &&
                  rejects([&] { return prepare_fp4_weights(w_bad_nan); }) &&
                  rejects([&] { return prepare_fp4_weights(w_bad_inf); }),
              "nvfp4_awq_pre_quant_scale_rejects_bad_shape_dtype_nan_inf");

        // Direct linear_auto and post-prepare tamper on MXFP4 with pre_quant_scale must fail closed.
        Weights w_mxfp4_direct;
        w_mxfp4_direct.tensors.emplace("m.weight", mx::zeros({64, 32}, mx::uint8));
        w_mxfp4_direct.tensors.emplace("m.weight_scale", mx::full({64, 2}, uint8_t(127), mx::uint8));
        w_mxfp4_direct.tensors.emplace("m.pre_quant_scale", mx::ones({64}, mx::float32));
        Weights w_mxfp4_tamper;
        w_mxfp4_tamper.tensors.emplace("m.weight", mx::zeros({64, 32}, mx::uint8));
        w_mxfp4_tamper.tensors.emplace("m.weight_scale", mx::full({64, 2}, uint8_t(127), mx::uint8));
        w_mxfp4_tamper.tensors.emplace("m.comfy_quant", make_comfy_quant_u8(R"({"format": "mxfp4"})"));
        prepare_fp4_weights(w_mxfp4_tamper);
        w_mxfp4_tamper.tensors.emplace("m.pre_quant_scale", mx::ones({64}, mx::float32));
        const Array x_mx = mx::ones({4, 64}, mx::float32);
        check(rejects([&] { return linear_auto(x_mx, w_mxfp4_direct, "m"); }) &&
                  rejects([&] { return linear_auto(x_mx, w_mxfp4_tamper, "m"); }),
              "mxfp4_runtime_rejects_pre_quant_scale_direct_and_post_prepare");
    }

    // 7. Plain int8_tensorwise embed_tokens (no H256 rotation) + non-embed fail-closed rejection.
    {
        constexpr int V = 16, D = 96; // D not divisible by 256 to prove H256 is bypassed.
        const Array w_i8 = mx::astype(mx::random::randint(-127, 128, {V, D}, mx::int32, mx::random::key(seed++)), mx::int8);
        const Array sc_row = 0.01f + mx::abs(mx::random::normal({V}, mx::float32, 0.0f, 0.02f, mx::random::key(seed++)));
        const Array cq_plain = make_comfy_quant_u8(R"({"format": "int8_tensorwise"})");
        const std::vector<uint32_t> ids_v{0u, 5u, 15u, 2u};
        const Array ids(ids_v.data(), {4}, mx::uint32);

        Weights w_row;
        w_row.tensors.emplace("model.embed_tokens.weight", w_i8);
        w_row.tensors.emplace("model.embed_tokens.weight_scale", sc_row);
        w_row.tensors.emplace("model.embed_tokens.comfy_quant", cq_plain);
        const int n_prep = prepare_convrot_weights(w_row);
        const bool flags_ok = is_int8_tensorwise_embed(w_row, "model.embed_tokens") &&
                              !is_int8_convrot_layer(w_row, "model.embed_tokens");
        const Array got_row = take_dequant_embed_i8(w_row, "model.embed_tokens", ids, mx::float32);
        const Array ref_row = mx::astype(mx::take(w_i8, ids, 0), mx::float32) *
                              mx::expand_dims(mx::take(sc_row, ids, 0), -1);

        Weights w_scalar;
        w_scalar.tensors.emplace("embed_tokens.weight", w_i8);
        w_scalar.tensors.emplace("embed_tokens.weight_scale", Array(0.025f, mx::float32));
        w_scalar.tensors.emplace("embed_tokens.comfy_quant", cq_plain);
        prepare_convrot_weights(w_scalar);
        const Array got_sc = take_dequant_embed_i8(w_scalar, "embed_tokens", ids, mx::float32);
        const Array ref_sc = mx::astype(mx::take(w_i8, ids, 0), mx::float32) * Array(0.025f, mx::float32);

        bool linear_rejected = false;
        try {
            Weights w_bad_lin;
            w_bad_lin.tensors.emplace("layers.0.self_attn.q_proj.weight", mx::zeros({64, 256}, mx::int8));
            w_bad_lin.tensors.emplace("layers.0.self_attn.q_proj.weight_scale", mx::ones({64}, mx::float32));
            w_bad_lin.tensors.emplace("layers.0.self_attn.q_proj.comfy_quant", cq_plain);
            (void)prepare_convrot_weights(w_bad_lin);
        } catch (const std::runtime_error&) {
            linear_rejected = true;
        }
        check(n_prep == 1 && flags_ok &&
                  bit_equal_f32(got_row, ref_row) &&
                  bit_equal_f32(got_sc, ref_sc) &&
                  linear_rejected,
              "int8_tensorwise_plain_embed_scalar_per_row_and_non_embed_fail_closed");
    }
}

} // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    test_conference_h256_math_and_involutory();
    test_rotate_quantize_h256_parity_and_zero_row();
    test_rotate_quantize_h256_sg_nr8_guards();
    test_rms_modulate_rotate_quantize_matches_unfused();
    test_swiglu_and_mul_gate_rotate_quantize_0_ulp();
    test_sig_gate_rotate_quantize_h256_0_ulp_and_guards();
    test_sig_gate_sdpa_layout();
    test_w8a8_offset_and_nan_poison_0_ulp();
    test_saturated_k_sweep_zero_overflow();
    test_shape_matrix_scale_variants_bias_and_ref_parity();
    test_shared_activation_lora_bypass_and_embed_take();
    test_fail_closed_validation();
    test_w8a8_small_apple11_tile_boundaries_0_ulp();
    test_fp8_quantize_decode_and_projection_nan_poison();
    test_fp4_mxfp4_parity_and_validation();
    test_fp4_nvfp4_comfy_parity_and_validation();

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
