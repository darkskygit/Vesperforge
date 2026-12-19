// Launch limits of custom kernels (native/metal_kernel.hpp) on the GPU it runs on.
//
//   L1  a 1,024-thread kernel compiled for a pipeline limit of 896 or 512 threads, the
//       limits of an older GPU, is refused at launch with the MLX error that names it
//   L2  the same kernel with the 1,024-thread attribute launches at 1,024 threads and
//       equals the plain kernel bit for bit, for a register-heavy reduction, a templated
//       kernel (MLX writes an explicit instantiation after it) and a threadgroup-memory sort
//   L3  `full_threadgroup()` adds the attribute on a GPU without NAX only, unless
//       VESPERFORGE_FULL_THREADGROUP selects it, and launches of 256, 512 and 1,024
//       threads map to no bound, 512 and 1,024
//   L4  `vf::metal_kernel` launches at 128, 384 and 1,024 threads and equals the plain
//       MLX kernel bit for bit
//   M1  `vf::apple11_nax_available()` probes Apple11 and Metal 4.1 at runtime and falls
//       back cleanly on older GPUs and macOS 26
//   M2  OCP FP8 E4M3FN and FP4 E2M1FN reference decoders match boundary values and NaNs,
//       and `vf::metal41::matmul` rejects invalid dtypes, enums, CPU streams and unaligned
//       `tensor_inline` inputs before hardware dispatch
//   M3  `int8 x int8 -> int32` (including `K % 4 != 0` multi-tile and non-zero offsets),
//       `uint8` (>= 128 values), `fp8`, `fp4` and `tensor_inline` match references on
//       Apple11, or refuse cleanly without crashing on older GPUs
//   M4  NaN-poisoned recycling pool and trailing `0x7F`/`NaN` boundary slices (`K = 32`
//       with `BK = 64`) produce zero NaNs and exact sums
//   M5  Apple11 Metal 4.1 W8A8-FP8 (`matmul_fp8_scaled` and `matmul_fp8_block128`)
//       validates alignment/shapes, enforces 0 KB TG-SRAM `tensor_inline` source
//       invariants, handles 128B-aligned zero-copy and unaligned `0x7F`-poisoned views
//       with non-uniform data on Apple11, and refuses cleanly on older GPUs
//
// The run prints the device, its NAX support and the reported pipeline limit on refusal.
//
// c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_metal_kernel.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o target/native_metal_kernel
// target/native_metal_kernel

#include "metal41_nax.hpp"
#include "metal_kernel.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace mx = mlx::core;
using Array = mx::array;

constexpr int threads = vf::max_threadgroup_threads;

struct Case {
    const char* name;
    const char* source;
    bool templated;
};

// Each thread keeps 32 values live through a dependent chain, then the threadgroup
// sums the 1,024 partials in a fixed tree order.
constexpr Case cases[] = {
    {"register_reduction", R"metal(
    const uint t = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const device float* src = x + size_t(row) * 32 * 1024;
    float v[32];
    for (int i = 0; i < 32; ++i) {
        v[i] = src[i * 1024 + t];
    }
    for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < 32; ++i) {
            v[i] = fma(v[i], v[(i + 1) & 31], v[(i + 7) & 31] * 0.125f);
        }
    }
    float acc = 0.0f;
    for (int i = 0; i < 32; ++i) {
        acc += v[i];
    }
    threadgroup float partial[1024];
    partial[t] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 512; stride > 0; stride >>= 1) {
        if (t < stride) {
            partial[t] += partial[t + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0) {
        out[row] = partial[0];
    }
)metal", false},
    {"templated_scale", R"metal(
    const uint t = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    threadgroup float partial[1024];
    partial[t] = x[size_t(row) * 32 * 1024 + t] * float(S);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 512; stride > 0; stride >>= 1) {
        if (t < stride) {
            partial[t] += partial[t + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0) {
        out[row] = partial[0];
    }
)metal", true},
    {"threadgroup_sort", R"metal(
    const uint t = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    threadgroup float keys[1024];
    keys[t] = x[size_t(row) * 32 * 1024 + t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint size = 2; size <= 1024; size <<= 1) {
        for (uint stride = size >> 1; stride > 0; stride >>= 1) {
            const uint other = t ^ stride;
            if (other > t) {
                const bool up = (t & size) == 0;
                const float a = keys[t];
                const float b = keys[other];
                if ((a > b) == up) {
                    keys[t] = b;
                    keys[other] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    out[size_t(row) * 1024 + t] = keys[t];
)metal", false},
};

constexpr int rows = 4;

Array input() {
    return mx::random::normal({rows, 32 * threads}, mx::float32, 0.0f, 1.0f, mx::random::key(0x5eed));
}

mx::Shape output_shape(std::string_view name) {
    return name == "threadgroup_sort" ? mx::Shape{rows, threads} : mx::Shape{rows};
}

// The kernel of `c` built for a pipeline limit of `limit` threads, or plain for 0. A
// templated case is an MLX template instance (S = 3). Each limit gets its own name.
Array launch(const Case& c, int limit, const Array& x) {
    const auto built = limit > 0 ? vf::limit_threadgroup(c.source, "", limit) : vf::KernelSource{c.source, ""};
    auto kernel = mx::fast::metal_kernel(std::string("vf_test_") + c.name + "_" + std::to_string(limit), {"x"},
                                         {"out"}, built.source, built.header);
    std::vector<std::pair<std::string, mx::fast::TemplateArg>> args;
    if (c.templated) {
        args.emplace_back("S", 3);
    }
    return kernel({x}, {output_shape(c.name)}, {mx::float32}, {threads, rows, 1}, {threads, 1, 1}, args,
                  std::nullopt, false, {})[0];
}

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += ok ? 0 : 1;
}

bool bit_equal(const Array& a, const Array& b) {
    return mx::array_equal(mx::view(a, mx::uint32), mx::view(b, mx::uint32)).item<bool>();
}

} // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    const bool nax = mx::metal::is_nax_available();
    const auto info = mx::device_info(mx::Device::gpu);
    const auto name = info.find("device_name");
    std::printf("device %s nax %d full_threadgroup %d\n",
                name == info.end() ? "?" : std::get<std::string>(name->second).c_str(), nax ? 1 : 0,
                vf::full_threadgroup() ? 1 : 0);
    const Array x = input();
    mx::eval(x);

    for (const auto& c : cases) {
        // L1: a lower pipeline limit refuses the launch with MLX's message.
        for (const int limit : {896, 512}) {
            std::string error;
            try {
                mx::eval(launch(c, limit, x));
            } catch (const std::exception& e) {
                error = e.what();
            }
            const std::string marker = "maximum allowed threads per threadgroup (";
            const auto pos = error.find(marker);
            int reported = -1;
            if (pos != std::string::npos) {
                const auto start = pos + marker.size();
                const auto end = error.find(')', start);
                if (end != std::string::npos) {
                    reported = std::atoi(error.substr(start, end - start).c_str());
                }
            }
            check(reported > 0 && reported <= limit,
                  std::string("L1 ") + c.name + " limit " + std::to_string(limit) +
                      " refuses 1024 threads (reported " + std::to_string(reported) + ")");
        }

        // L2: the 1,024-thread attribute launches and keeps every bit.
        const Array full = launch(c, threads, x);
        const Array plain = launch(c, 0, x);
        mx::eval(full, plain);
        check(bit_equal(full, plain), std::string("L2 ") + c.name + " 1024 threads, equal to the plain kernel");
    }

    // L3: the attribute follows NAX unless the variable selects it.
    const auto* forced = std::getenv("VESPERFORGE_FULL_THREADGROUP");
    const bool expected = forced && std::string_view(forced) == "1"   ? true
                          : forced && std::string_view(forced) == "0" ? false
                                                                      : !nax;
    check(vf::full_threadgroup() == expected, "L3 full_threadgroup follows NAX and the variable");
    check(vf::threadgroup_bound(1) == 0 && vf::threadgroup_bound(256) == 0 && vf::threadgroup_bound(257) == 512 &&
              vf::threadgroup_bound(512) == 512 && vf::threadgroup_bound(513) == 1024 &&
              vf::threadgroup_bound(1024) == 1024,
          "L3 threadgroup bounds 256 / 512 / 1024");

    // L4: the wrapper picks a build by launch size and keeps every bit.
    constexpr auto scale_source = R"metal(
    const uint i = thread_position_in_grid.x;
    out[i] = fma(x[i], x[i + 1], 0.5f) * float(threads_per_threadgroup.x % 7 + 1);
)metal";
    const auto wrapped = vf::metal_kernel("vf_test_wrapped", {"x"}, {"out"}, scale_source);
    const auto plain = mx::fast::metal_kernel("vf_test_wrapped_plain", {"x"}, {"out"}, scale_source);
    for (const int tg : {128, 384, 1024}) {
        const auto run = [&](const mx::fast::CustomKernelFunction& kernel) {
            return kernel({x}, {{threads * rows}}, {mx::float32}, {threads * rows, 1, 1}, {tg, 1, 1}, {},
                          std::nullopt, false, {})[0];
        };
        const Array got = run(wrapped);
        const Array want = run(plain);
        mx::eval(got, want);
        check(bit_equal(got, want), "L4 vf::metal_kernel at " + std::to_string(tg) + " threads equals the plain kernel");
    }

    // M1: Apple11 / Metal 4.1 runtime probe and M5 / macOS 26 graceful fallback.
    check(!vf::metal41::apple11_gpu_family_supported(nullptr), "M1 null device rejects Apple11 family");
    check(!vf::metal41::metal41_language_supported(nullptr), "M1 null device rejects Metal 4.1 language");
    auto* mtl_dev = mx::metal::device(mx::Device::gpu).mtl_device();
    const bool hw_apple11 = vf::metal41::apple11_gpu_family_supported(mtl_dev);
    const bool hw_m41 = vf::metal41::metal41_language_supported(mtl_dev);
    const auto* forced_a11 = std::getenv("VESPERFORGE_APPLE11_NAX");
    const bool expected_a11 =
        (forced_a11 && std::string_view(forced_a11) == "0") ? false : (nax && hw_apple11 && hw_m41);
    const bool a11_avail = vf::apple11_nax_available();
    std::printf("apple11_family %d metal41_lang %d apple11_nax %d\n", hw_apple11 ? 1 : 0, hw_m41 ? 1 : 0,
                a11_avail ? 1 : 0);
    check(a11_avail == expected_a11, "M1 vf::apple11_nax_available matches hardware probe and fallback");

    // M2: OCP FP8 E4M3FN and FP4 E2M1FN reference decoders.
    {
        const bool e4m3_ok =
            vf::metal41::decode_fp8_e4m3fn(0x00) == 0.0f &&
            vf::metal41::decode_fp8_e4m3fn(0x38) == 1.0f &&
            vf::metal41::decode_fp8_e4m3fn(0xB8) == -1.0f &&
            vf::metal41::decode_fp8_e4m3fn(0x7E) == 448.0f &&
            vf::metal41::decode_fp8_e4m3fn(0xFE) == -448.0f &&
            vf::metal41::decode_fp8_e4m3fn(0x01) == std::ldexp(1.0f, -9) &&
            std::isnan(vf::metal41::decode_fp8_e4m3fn(0x7F)) &&
            std::isnan(vf::metal41::decode_fp8_e4m3fn(0xFF));
        check(e4m3_ok, "M2 OCP FP8 E4M3FN reference decoder");

        bool e4m3_enc_ok =
            vf::metal41::encode_fp8_e4m3fn(1000.0f) == 0x7Eu &&
            vf::metal41::encode_fp8_e4m3fn(-1000.0f) == 0xFEu &&
            vf::metal41::encode_fp8_e4m3fn(std::numeric_limits<float>::quiet_NaN()) == 0x7Fu;
        for (int b = 0; b < 256; ++b) {
            const uint8_t code = static_cast<uint8_t>(b);
            if ((code & 0x7Fu) == 0x7Fu) {
                continue;
            }
            const float val = vf::metal41::decode_fp8_e4m3fn(code);
            const uint8_t rt = vf::metal41::encode_fp8_e4m3fn(val);
            if (rt != code) {
                e4m3_enc_ok = false;
            }
        }
        check(e4m3_enc_ok, "M2 OCP FP8 E4M3FN RNE encoder round-trip and saturation");

        constexpr float fp4_want[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
        };
        bool e2m1_ok = true;
        for (uint8_t nib = 0; nib < 16; ++nib) {
            if (vf::metal41::decode_fp4_e2m1fn(nib) != fp4_want[nib]) {
                e2m1_ok = false;
            }
        }
        check(e2m1_ok, "M2 OCP FP4 E2M1FN reference decoder");

        // Entry validation must reject invalid dtypes, enums, CPU streams and unaligned
        // FP8/FP4 tensor_inline shapes before checking Apple11 availability.
        Array f32_sq = mx::zeros({64, 64}, mx::float32);
        Array i8_sq = mx::zeros({64, 64}, mx::int8);
        Array u8_sq = mx::zeros({64, 64}, mx::uint8);
        mx::eval(f32_sq, i8_sq, u8_sq);
        auto rejects_invalid = [](auto fn) {
            try {
                (void)fn();
                return false;
            } catch (const std::invalid_argument&) {
                return true;
            } catch (...) {
                return false;
            }
        };
        check(rejects_invalid([&] {
                  return vf::metal41::matmul(
                      f32_sq, f32_sq,
                      vf::metal41::MatmulConfig{vf::metal41::MatmulDtype::Int8, vf::metal41::MatmulLayout::TgSram, 64, 4});
              }),
              "M2 rejects float32 input for Int8");
        check(rejects_invalid([&] {
                  return vf::metal41::matmul(
                      i8_sq, i8_sq,
                      vf::metal41::MatmulConfig{vf::metal41::MatmulDtype::Fp8, vf::metal41::MatmulLayout::TgSram, 64, 4});
              }),
              "M2 rejects int8 input for Fp8");
        check(rejects_invalid([&] {
                  return vf::metal41::matmul(
                      u8_sq, u8_sq,
                      vf::metal41::MatmulConfig{static_cast<vf::metal41::MatmulDtype>(99),
                                                vf::metal41::MatmulLayout::TgSram, 64, 4});
              }),
              "M2 rejects out-of-range MatmulDtype enum");
        check(rejects_invalid([&] {
                  return vf::metal41::matmul(
                      i8_sq, i8_sq,
                      vf::metal41::MatmulConfig{vf::metal41::MatmulDtype::Int8,
                                                static_cast<vf::metal41::MatmulLayout>(99), 64, 4});
              }),
              "M2 rejects out-of-range MatmulLayout enum");
        check(rejects_invalid([&] {
                  return vf::metal41::matmul(
                      i8_sq, i8_sq,
                      vf::metal41::MatmulConfig{vf::metal41::MatmulDtype::Int8, vf::metal41::MatmulLayout::TgSram, 64, 4},
                      mx::Device::cpu);
              }),
              "M2 rejects CPU stream");
        check(rejects_invalid([&] {
                  return vf::metal41::matmul(
                      u8_sq, u8_sq,
                      vf::metal41::MatmulConfig{vf::metal41::MatmulDtype::Fp8, vf::metal41::MatmulLayout::TensorInline,
                                                64, 4});
              }),
              "M2 rejects FP8 tensor_inline with row stride not multiple of 128B");
        check(rejects_invalid([&] {
                  return vf::metal41::matmul(
                      u8_sq, u8_sq,
                      vf::metal41::MatmulConfig{vf::metal41::MatmulDtype::Fp4, vf::metal41::MatmulLayout::TensorInline,
                                                64, 4});
              }),
              "M2 rejects FP4 tensor_inline with row stride not multiple of 128B");
        check(rejects_invalid([&] {
                  return vf::metal41::matmul(
                      i8_sq, i8_sq,
                      vf::metal41::MatmulConfig{vf::metal41::MatmulDtype::Int8, vf::metal41::MatmulLayout::TgSram,
                                                128, 4, 128, 64, 3});
              }),
              "M2 rejects TgSram with BK=128 and non-default BM/BN");
        check(rejects_invalid([&] {
                  return vf::metal41::matmul(
                      i8_sq, i8_sq,
                      vf::metal41::MatmulConfig{vf::metal41::MatmulDtype::Int8, vf::metal41::MatmulLayout::TensorInline,
                                                64, 4, 64, 64, 5});
              }),
              "M2 rejects out-of-range swizzle_log");
        check(rejects_invalid([&] {
                  return vf::metal41::matmul(
                      i8_sq, i8_sq,
                      vf::metal41::MatmulConfig{vf::metal41::MatmulDtype::Int8, vf::metal41::MatmulLayout::TensorInline,
                                                64, 4, -64, 64, 0});
              }),
              "M2 rejects negative BM/BN");
        check(rejects_invalid([&] {
                  return vf::metal41::matmul_m40_int8_inline(i8_sq, i8_sq, 128, 64, 128, 3);
              }),
              "M2 rejects unaligned shape for matmul_m40_int8_inline");
        {
            const vf::metal41::MatmulConfig swz_cfg{
                vf::metal41::MatmulDtype::Int8, vf::metal41::MatmulLayout::TensorInline, 128, 4, 128, 64, 3};
            const std::string kname = vf::metal41::matmul_kernel_name(swz_cfg);
            const std::string ksrc = vf::metal41::matmul_kernel_source(swz_cfg);
            check(kname == "vf_m41_mm_i8_inline_sg4_bk128_bm128_bn64_swz3",
                  "M2 encodes non-default BM/BN and swizzle_log in kernel name");
            check(ksrc.find("constexpr int BM = 128;") != std::string::npos &&
                      ksrc.find("constexpr int BN = 64;") != std::string::npos &&
                      ksrc.find("constexpr int BK = 128;") != std::string::npos &&
                      ksrc.find("p.swizzle_log") != std::string::npos,
                  "M2 emits BM/BN/BK and swizzle mapping in kernel source");
        }
    }

    // M3: int8/uint8/fp8/fp4/tensor_inline accuracy on Apple11, or clean fallback refusal on older GPUs.
    {
        // Include K = 67 (K % 4 != 0, multi-tile) and non-zero offset slices.
        constexpr int m = 35, nn = 70, k = 67;
        std::mt19937 rng(4101);
        std::vector<int8_t> ah_pad(size_t(m + 2) * (k + 3), int8_t(127));
        std::vector<int8_t> bh_pad(size_t(nn + 2) * (k + 3), int8_t(-127));
        std::vector<int8_t> ah(size_t(m) * k), bh(size_t(nn) * k);
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < k; ++c) {
                const int8_t v = int8_t(int(rng() % 255) - 127);
                ah[size_t(r) * k + c] = v;
                ah_pad[size_t(r + 1) * (k + 3) + (c + 1)] = v;
            }
        }
        for (int r = 0; r < nn; ++r) {
            for (int c = 0; c < k; ++c) {
                const int8_t v = int8_t(int(rng() % 255) - 127);
                bh[size_t(r) * k + c] = v;
                bh_pad[size_t(r + 1) * (k + 3) + (c + 1)] = v;
            }
        }
        std::vector<int32_t> ref(size_t(m) * nn, 0);
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < nn; ++c) {
                int32_t acc = 0;
                for (int kk = 0; kk < k; ++kk) {
                    acc += int32_t(ah[size_t(r) * k + kk]) * int32_t(bh[size_t(c) * k + kk]);
                }
                ref[size_t(r) * nn + c] = acc;
            }
        }
        Array a_big(ah_pad.data(), {m + 2, k + 3}, mx::int8);
        Array b_big(bh_pad.data(), {nn + 2, k + 3}, mx::int8);
        Array a_arr = mx::slice(a_big, {1, 1}, {1 + m, 1 + k});
        Array b_arr = mx::slice(b_big, {1, 1}, {1 + nn, 1 + k});
        Array ref_arr(ref.data(), {m, nn}, mx::int32);
        mx::eval(a_big, b_big, a_arr, b_arr, ref_arr);

        if (a11_avail) {
            for (const vf::metal41::MatmulConfig cfg : {
                     vf::metal41::MatmulConfig{vf::metal41::MatmulDtype::Int8, vf::metal41::MatmulLayout::TgSram, 64, 4},
                     vf::metal41::MatmulConfig{vf::metal41::MatmulDtype::Int8, vf::metal41::MatmulLayout::TgSram, 32, 4},
                     vf::metal41::MatmulConfig{vf::metal41::MatmulDtype::Int8, vf::metal41::MatmulLayout::TgSram, 64, 1},
                 }) {
                Array got = vf::metal41::matmul(a_arr, b_arr, cfg);
                mx::eval(got);
                check(bit_equal(got, ref_arr),
                      "M3 Apple11 int8xint8->int32 0-ULP K=67 sliced " + vf::metal41::matmul_kernel_name(cfg));
            }

            // Uint8 with >= 128 values to verify unsigned accumulation.
            std::vector<uint8_t> ua(64 * 64, uint8_t(200)), ub(64 * 64, uint8_t(2));
            Array ua_arr(ua.data(), {64, 64}, mx::uint8);
            Array ub_arr(ub.data(), {64, 64}, mx::uint8);
            Array uref_arr = mx::full({64, 64}, int32_t(64 * 200 * 2), mx::int32);
            mx::eval(ua_arr, ub_arr, uref_arr);
            Array ugot = vf::metal41::matmul(
                ua_arr, ub_arr,
                vf::metal41::MatmulConfig{vf::metal41::MatmulDtype::Uint8, vf::metal41::MatmulLayout::TgSram, 64, 4});
            mx::eval(ugot);
            check(bit_equal(ugot, uref_arr), "M3 Apple11 uint8xuint8->int32 >=128 0-ULP");

            // FP4 E2M1FN (packed 0x22 -> two 1.0 nibbles) and FP8 tensor_inline with non-zero offset.
            Array fp4_a = mx::full({64, 128}, uint8_t(0x22), mx::uint8);
            Array fp4_b = mx::full({64, 128}, uint8_t(0x22), mx::uint8);
            mx::eval(fp4_a, fp4_b);
            for (const auto lay : {vf::metal41::MatmulLayout::TgSram, vf::metal41::MatmulLayout::TensorInline}) {
                Array fp4_out = vf::metal41::matmul(
                    fp4_a, fp4_b, vf::metal41::MatmulConfig{vf::metal41::MatmulDtype::Fp4, lay, 64, 4});
                mx::eval(fp4_out);
                const float err = mx::max(mx::abs(fp4_out - Array(256.0f))).item<float>();
                check(err == 0.0f,
                      "M3 Apple11 fp4xfp4->float exact " +
                          vf::metal41::matmul_kernel_name({vf::metal41::MatmulDtype::Fp4, lay, 64, 4}));
            }

            Array fp8_big = mx::full({64 * 128 + 3}, uint8_t(0x38), mx::uint8);
            mx::eval(fp8_big);
            Array fp8_off = mx::reshape(mx::slice(fp8_big, {3}, {3 + 64 * 128}), {64, 128});
            Array fp8_out = vf::metal41::matmul(
                fp8_off, fp8_off,
                vf::metal41::MatmulConfig{vf::metal41::MatmulDtype::Fp8, vf::metal41::MatmulLayout::TensorInline, 64, 4});
            mx::eval(fp8_out);
            const float fp8_err = mx::max(mx::abs(fp8_out - Array(128.0f))).item<float>();
            check(fp8_err == 0.0f, "M3 Apple11 fp8 tensor_inline unaligned offset exact");
        } else {
            bool threw = false;
            try {
                auto ignored = vf::metal41::matmul(
                    a_arr, b_arr,
                    vf::metal41::MatmulConfig{vf::metal41::MatmulDtype::Int8, vf::metal41::MatmulLayout::TgSram, 64, 4});
                mx::eval(ignored);
            } catch (const std::runtime_error& err) {
                threw = std::string_view(err.what()).find("Apple11") != std::string_view::npos;
            }
            check(threw, "M3 non-Apple11 rejects metal41::matmul cleanly without crashing");
        }
    }

    // M3b: Full-matrix 0-ULP GPU check for swizzled INT8 tensor_inline tiles with
    // tiles_m < (1 << swizzle_log) to exercise the swizzle out-of-bounds guard.
    {
        constexpr int sm = 384, sn = 256, sk = 256;
        std::mt19937 rng(4109);
        std::vector<int8_t> ah(size_t(sm) * sk), bh(size_t(sn) * sk);
        for (auto& v : ah) v = int8_t(int(rng() % 31) - 15);
        for (auto& v : bh) v = int8_t(int(rng() % 31) - 15);
        std::vector<int32_t> ref(size_t(sm) * sn, 0);
        for (int r = 0; r < sm; ++r) {
            for (int c = 0; c < sn; ++c) {
                int32_t acc = 0;
                for (int kk = 0; kk < sk; ++kk) {
                    acc += int32_t(ah[size_t(r) * sk + kk]) * int32_t(bh[size_t(c) * sk + kk]);
                }
                ref[size_t(r) * sn + c] = acc;
            }
        }
        Array a_arr(ah.data(), {sm, sk}, mx::int8);
        Array b_arr(bh.data(), {sn, sk}, mx::int8);
        Array ref_arr(ref.data(), {sm, sn}, mx::int32);
        mx::eval(a_arr, b_arr, ref_arr);

        if (a11_avail) {
            for (const vf::metal41::MatmulConfig cfg : {
                     vf::metal41::MatmulConfig{vf::metal41::MatmulDtype::Int8,
                                               vf::metal41::MatmulLayout::TensorInline, 128, 4, 128, 64, 3},
                     vf::metal41::MatmulConfig{vf::metal41::MatmulDtype::Int8,
                                               vf::metal41::MatmulLayout::TensorInline, 128, 4, 64, 128, 3},
                 }) {
                Array got = vf::metal41::matmul(a_arr, b_arr, cfg);
                mx::eval(got);
                check(bit_equal(got, ref_arr),
                      "M3b Apple11 swz3 full-matrix 0-ULP " + vf::metal41::matmul_kernel_name(cfg));
            }
        }
        if (nax) {
            Array got = vf::metal41::matmul_m40_int8_inline(a_arr, b_arr, 128, 64, 128, 3);
            mx::eval(got);
            check(bit_equal(got, ref_arr),
                  "M3b Metal 4.0 swz3 128x64x128 full-matrix 0-ULP matmul_m40_int8_inline");
        }
    }

    // M4: NaN-poisoned recycling pool and trailing 0x7F/NaN slices (K=32 < BK=64, M=35, N=35).
    {
        constexpr int m = 35, nn = 35, k = 32;
        if (a11_avail) {
            {
                Array poison = mx::full({64, 64}, uint8_t(0x7F), mx::uint8);
                mx::eval(poison);
                mx::synchronize();
            }
            std::vector<uint8_t> a_buf(size_t(64) * 64, 0x7Fu);
            std::vector<uint8_t> b_buf(size_t(64) * 64, 0x7Fu);
            for (int r = 0; r < m; ++r) {
                for (int c = 0; c < k; ++c) {
                    a_buf[size_t(r) * 64 + c] = 0x38u; // 1.0 in FP8 E4M3FN
                }
            }
            for (int r = 0; r < nn; ++r) {
                for (int c = 0; c < k; ++c) {
                    b_buf[size_t(r) * 64 + c] = 0x38u; // 1.0 in FP8 E4M3FN
                }
            }
            Array a_full(a_buf.data(), {64, 64}, mx::uint8);
            Array b_full(b_buf.data(), {64, 64}, mx::uint8);
            mx::eval(a_full, b_full);
            Array a_fp8 = mx::slice(a_full, {0, 0}, {m, k});
            Array b_fp8 = mx::slice(b_full, {0, 0}, {nn, k});
            Array out_fp8 = vf::metal41::matmul(
                a_fp8, b_fp8,
                vf::metal41::MatmulConfig{vf::metal41::MatmulDtype::Fp8, vf::metal41::MatmulLayout::TgSram, 64, 4});
            mx::eval(out_fp8);
            const bool finite = mx::all(mx::isfinite(out_fp8)).item<bool>();
            const float max_err = mx::max(mx::abs(out_fp8 - Array(float(k)))).item<float>();
            check(finite && max_err == 0.0f, "M4 Apple11 K=32 NaN-poisoned FP8 boundary block has 0 NaNs and exact sum");
        } else if (nax) {
            constexpr auto nan_tgsram_src = R"metal(
    constexpr int BM = 64, BN = 64, BK = 64, THREADS = 128;
    const int M = dims[0], N = dims[1], K = dims[2];
    const uint tid = thread_index_in_threadgroup;
    alignas(16) threadgroup bfloat smem_a[BM * BK];
    alignas(16) threadgroup bfloat smem_b[BN * BK];
    for (int idx = int(tid); idx < BM * BK; idx += THREADS) {
        const int r = idx / BK, c = idx % BK;
        smem_a[idx] = (r < M && c < K) ? a[r * K + c] : bfloat(0.0f);
    }
    for (int idx = int(tid); idx < BN * BK; idx += THREADS) {
        const int r = idx / BK, c = idx % BK;
        smem_b[idx] = (r < N && c < K) ? b[r * K + c] : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    using ext_t = metal::dextents<int32_t, 2>;
    using tg_t = metal::tensor<threadgroup bfloat, ext_t, metal::tensor_inline>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<tg_t, tg_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;
    tg_t tA(smem_a, ext_t(BK, BM));
    tg_t tB(smem_b, ext_t(BK, BN));
    op.run(tA, tB, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            const auto idx = cT.get_multidimensional_index(i);
            const int gm = int(idx[1]), gn = int(idx[0]);
            if (gm < M && gn < N) out[gm * N + gn] = cT[i];
        }
    }
)metal";
            auto k_nan = vf::metal_kernel(
                "vf_test_nan_boundary_tgsram", {"a", "b", "dims"}, {"out"}, nan_tgsram_src,
                "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n");
            // Return NaN buffers to the MLX recycling pool before allocating the K=32 slices.
            {
                Array poison_a = mx::full({64, 64}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
                Array poison_b = mx::full({64, 64}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
                mx::eval(poison_a, poison_b);
                mx::synchronize();
            }
            // Also keep live trailing NaNs inside the backing GPU buffer via a view slice.
            std::vector<float> host_full(64 * 64, std::numeric_limits<float>::quiet_NaN());
            for (int r = 0; r < m; ++r) {
                for (int c = 0; c < k; ++c) {
                    host_full[size_t(r) * k + c] = 1.0f;
                }
            }
            Array full_bf = mx::astype(Array(host_full.data(), {64 * 64}, mx::float32), mx::bfloat16);
            mx::eval(full_bf);
            Array a_bf = mx::reshape(mx::slice(full_bf, {0}, {m * k}), {m, k});
            Array b_bf = mx::reshape(mx::slice(full_bf, {0}, {nn * k}), {nn, k});
            const int32_t dims_host[3] = {m, nn, k};
            Array dims_arr(dims_host, {3}, mx::int32);
            mx::eval(a_bf, b_bf, dims_arr);
            Array out_bf = k_nan({a_bf, b_bf, dims_arr}, {{m, nn}}, {mx::float32}, {128, 1, 1}, {128, 1, 1}, {},
                                 std::nullopt, false, {})[0];
            mx::eval(out_bf);
            const bool finite = mx::all(mx::isfinite(out_bf)).item<bool>();
            const float max_err = mx::max(mx::abs(out_bf - Array(float(k)))).item<float>();
            check(finite && max_err == 0.0f, "M4 NAX K=32 NaN-poisoned TG-SRAM boundary block has 0 NaNs and exact sum");
        }
    }

    // M5: Production Apple11 Metal 4.1 W8A8-FP8 (scaled + block-128) validation,
    // 0 KB TG-SRAM source invariants, and Apple11 / non-Apple11 dispatch behavior.
    {
        auto rejects_invalid = [](auto fn) {
            try {
                (void)fn();
                return false;
            } catch (const std::invalid_argument&) {
                return true;
            } catch (...) {
                return false;
            }
        };
        Array a_ok = mx::full({64, 128}, uint8_t(0x38), mx::uint8);
        Array b_ok = mx::full({128, 128}, uint8_t(0x38), mx::uint8);
        Array a_bad_k = mx::full({64, 96}, uint8_t(0x38), mx::uint8);
        Array b_bad_k = mx::full({128, 96}, uint8_t(0x38), mx::uint8);
        Array a_small_m = mx::full({63, 128}, uint8_t(0x38), mx::uint8);
        Array xs_row = mx::ones({64}, mx::float32);
        Array ws_row = mx::ones({128}, mx::float32);
        Array xs_blk = mx::ones({64, 1}, mx::float32);
        Array ws_blk = mx::ones({1, 1}, mx::float32);
        mx::eval(a_ok, b_ok, a_bad_k, b_bad_k, a_small_m, xs_row, ws_row, xs_blk, ws_blk);

        check(rejects_invalid([&] {
                  return vf::metal41::matmul_fp8_scaled(a_bad_k, xs_row, b_bad_k, ws_row, std::nullopt, mx::bfloat16);
              }),
              "M5 matmul_fp8_scaled rejects K not divisible by 128");
        check(rejects_invalid([&] {
                  return vf::metal41::matmul_fp8_scaled(a_small_m, mx::ones({63}, mx::float32), b_ok, ws_row,
                                                        std::nullopt, mx::bfloat16);
              }),
              "M5 matmul_fp8_scaled rejects M < 64");
        check(rejects_invalid([&] {
                  return vf::metal41::matmul_fp8_scaled(a_ok, xs_row, b_ok, ws_row, std::nullopt, mx::bfloat16, -1,
                                                        mx::Device::cpu);
              }),
              "M5 matmul_fp8_scaled rejects CPU stream");
        check(rejects_invalid([&] {
                  return vf::metal41::matmul_fp8_block128(a_bad_k, xs_blk, b_bad_k, ws_blk, std::nullopt, mx::bfloat16);
              }),
              "M5 matmul_fp8_block128 rejects K not divisible by 128");
        check(rejects_invalid([&] {
                  return vf::metal41::matmul_fp8_block128(a_ok, xs_row, b_ok, ws_blk, std::nullopt, mx::bfloat16);
              }),
              "M5 matmul_fp8_block128 rejects 1D x_scale");

        const std::string scaled_src = vf::metal41::fp8_scaled_kernel_source(
            vf::metal41::Fp8ScaledConfig{64, 128, 128, 1, true, mx::bfloat16});
        const std::string blk_src = vf::metal41::fp8_block128_kernel_source(
            vf::metal41::Fp8Block128Config{64, 64, 128, 1, true, mx::bfloat16});
        check(scaled_src.find("threadgroup ") == std::string::npos &&
                  scaled_src.find("tensor_inline") != std::string::npos &&
                  scaled_src.find("metal_fp8_e4m3_format") != std::string::npos &&
                  scaled_src.find("constexpr int BM = 64;") != std::string::npos &&
                  scaled_src.find("constexpr int BN = 128;") != std::string::npos &&
                  scaled_src.find("constexpr int BK = 128;") != std::string::npos,
              "M5 fp8_scaled kernel enforces 0 KB TG-SRAM tensor_inline 64x128x128");
        check(blk_src.find("threadgroup ") == std::string::npos &&
                  blk_src.find("tensor_inline") != std::string::npos &&
                  blk_src.find("mode::multiply)") != std::string::npos &&
                  blk_src.find("constexpr int BM = 64;") != std::string::npos &&
                  blk_src.find("constexpr int BN = 64;") != std::string::npos &&
                  blk_src.find("constexpr int BK = 128;") != std::string::npos,
              "M5 fp8_block128 kernel enforces 0 KB TG-SRAM tensor_inline 64x64x128 mode::multiply");

        if (a11_avail) {
            // Non-uniform FP8 data, non-uniform scales and bias embedded in 0x7F-poisoned
            // buffers: test both (a) 128B-aligned zero-copy view (trailing 0x7F untouched)
            // and (b) non-128B-aligned offset (+3 bytes) triggering mx::copy realignment.
            constexpr int fm = 65, fn = 129, fk = 256;
            constexpr int fkb = fk / 128;
            constexpr int fnb = (fn + 127) / 128;
            std::mt19937 rng(4199);
            std::vector<uint8_t> ah(size_t(fm) * fk), bh(size_t(fn) * fk);
            for (auto& v : ah) v = vf::metal41::encode_fp8_e4m3fn(float(int(rng() % 19) - 9) * 0.25f);
            for (auto& v : bh) v = vf::metal41::encode_fp8_e4m3fn(float(int(rng() % 19) - 9) * 0.25f);
            std::vector<float> xsh(fm), wsh(fn), biash(fn), xsbh(size_t(fm) * fkb), wsbh(size_t(fnb) * fkb);
            for (int i = 0; i < fm; ++i) xsh[i] = 0.05f + 0.01f * float(i % 7);
            for (int i = 0; i < fn; ++i) {
                wsh[i] = 0.04f + 0.01f * float(i % 5);
                biash[i] = -0.3f + 0.02f * float(i % 13);
            }
            for (size_t i = 0; i < xsbh.size(); ++i) xsbh[i] = 0.06f + 0.01f * float(i % 5);
            for (size_t i = 0; i < wsbh.size(); ++i) wsbh[i] = 0.05f + 0.015f * float(i % 4);

            std::vector<float> ref_scaled(size_t(fm) * fn, 0.0f);
            std::vector<float> ref_blk(size_t(fm) * fn, 0.0f);
            for (int r = 0; r < fm; ++r) {
                for (int c = 0; c < fn; ++c) {
                    double acc_s = 0.0;
                    double acc_b = 0.0;
                    for (int kb = 0; kb < fkb; ++kb) {
                        double blk = 0.0;
                        for (int kk = kb * 128; kk < (kb + 1) * 128; ++kk) {
                            const double prod = double(vf::metal41::decode_fp8_e4m3fn(ah[size_t(r) * fk + kk])) *
                                                double(vf::metal41::decode_fp8_e4m3fn(bh[size_t(c) * fk + kk]));
                            acc_s += prod;
                            blk += prod;
                        }
                        acc_b += blk * double(xsbh[size_t(r) * fkb + kb]) *
                                 double(wsbh[size_t(c / 128) * fkb + kb]);
                    }
                    ref_scaled[size_t(r) * fn + c] = float(acc_s * double(xsh[r]) * double(wsh[c]) + double(biash[c]));
                    ref_blk[size_t(r) * fn + c] = float(acc_b + double(biash[c]));
                }
            }

            const Array xs_arr(xsh.data(), {fm}, mx::float32);
            const Array ws_arr(wsh.data(), {fn}, mx::float32);
            const Array bias_arr(biash.data(), {fn}, mx::float32);
            const Array xsb_arr(xsbh.data(), {fm, fkb}, mx::float32);
            const Array wsb_arr(wsbh.data(), {fnb, fkb}, mx::float32);
            mx::eval(xs_arr, ws_arr, bias_arr, xsb_arr, wsb_arr);

            for (const int byte_off : {128, 3}) {
                // Poison recycling pool with same-size NaN/0x7F buffers.
                {
                    Array pf = mx::full({fm, fn}, std::numeric_limits<float>::quiet_NaN(), mx::float32);
                    Array pu = mx::full({fm, fk}, uint8_t(0x7F), mx::uint8);
                    mx::eval(pf, pu);
                    mx::synchronize();
                }
                std::vector<uint8_t> a_big(size_t(byte_off) + ah.size() + 256, 0x7Fu);
                std::vector<uint8_t> b_big(size_t(byte_off) + bh.size() + 256, 0x7Fu);
                std::memcpy(a_big.data() + byte_off, ah.data(), ah.size());
                std::memcpy(b_big.data() + byte_off, bh.data(), bh.size());
                Array a_buf(a_big.data(), {int(a_big.size())}, mx::uint8);
                Array b_buf(b_big.data(), {int(b_big.size())}, mx::uint8);
                mx::eval(a_buf, b_buf);
                Array a_view = mx::reshape(mx::slice(a_buf, {byte_off}, {byte_off + int(ah.size())}), {fm, fk});
                Array b_view = mx::reshape(mx::slice(b_buf, {byte_off}, {byte_off + int(bh.size())}), {fn, fk});

                const Array out_s1 = vf::metal41::matmul_fp8_scaled(
                    a_view, xs_arr, b_view, ws_arr, bias_arr, mx::float32);
                const Array out_s2 = vf::metal41::matmul_fp8_scaled(
                    a_view, xs_arr, b_view, ws_arr, bias_arr, mx::float32);
                const Array out_b1 = vf::metal41::matmul_fp8_block128(
                    a_view, xsb_arr, b_view, wsb_arr, bias_arr, mx::float32);
                const Array out_b2 = vf::metal41::matmul_fp8_block128(
                    a_view, xsb_arr, b_view, wsb_arr, bias_arr, mx::float32);
                mx::eval(out_s1, out_s2, out_b1, out_b2);

                auto within_tight = [](const Array& got, const std::vector<float>& ref) {
                    const float* gp = got.data<float>();
                    for (size_t i = 0; i < ref.size(); ++i) {
                        if (!std::isfinite(gp[i])) return false;
                        const double tol = std::max(1e-3 * std::fabs(double(ref[i])), 1e-3);
                        if (std::fabs(double(gp[i]) - double(ref[i])) > tol) return false;
                    }
                    return true;
                };
                const std::string tag = byte_off == 128 ? "aligned128" : "unaligned3";
                check(bit_equal(out_s1, out_s2) && within_tight(out_s1, ref_scaled),
                      "M5 Apple11 matmul_fp8_scaled 0x7F-poisoned " + tag + " 0-ULP deterministic and tight");
                check(bit_equal(out_b1, out_b2) && within_tight(out_b1, ref_blk),
                      "M5 Apple11 matmul_fp8_block128 0x7F-poisoned " + tag + " 0-ULP deterministic and tight");
            }
        } else {
            bool threw_s = false;
            bool threw_b = false;
            try {
                (void)vf::metal41::matmul_fp8_scaled(a_ok, xs_row, b_ok, ws_row, std::nullopt, mx::bfloat16);
            } catch (const std::runtime_error& e) {
                threw_s = std::string_view(e.what()).find("Apple11") != std::string_view::npos;
            }
            try {
                (void)vf::metal41::matmul_fp8_block128(a_ok, xs_blk, b_ok, ws_blk, std::nullopt, mx::bfloat16);
            } catch (const std::runtime_error& e) {
                threw_b = std::string_view(e.what()).find("Apple11") != std::string_view::npos;
            }
            check(threw_s && threw_b, "M5 non-Apple11 rejects metal41 FP8 kernels cleanly");
        }
    }

    // M6: Production Metal 4.1 MXFP4 (G=32) W4A4 kernel guards, 0x7F-poisoned 128B aligned &
    // +3B unaligned views, and FP64 reference parity (or clean non-Apple11 rejection).
    {
        auto throws_invalid = [](auto&& fn) {
            try {
                (void)fn();
                return false;
            } catch (const std::invalid_argument&) {
                return true;
            }
        };
        Array a_ok = mx::zeros({64, 128}, mx::uint8);
        Array b_ok = mx::zeros({64, 128}, mx::uint8);
        Array xs_ok = mx::full({64, 8}, uint8_t(127), mx::uint8);
        Array ws_ok = mx::full({64, 8}, uint8_t(127), mx::uint8);
        Array a_bad_k = mx::zeros({64, 64}, mx::uint8); // K=128 not divisible by 256
        Array b_bad_k = mx::zeros({64, 64}, mx::uint8);
        Array xs_bad_k = mx::full({64, 4}, uint8_t(127), mx::uint8);
        Array ws_bad_k = mx::full({64, 4}, uint8_t(127), mx::uint8);
        Array a_small = mx::zeros({63, 128}, mx::uint8);
        Array xs_small = mx::full({63, 8}, uint8_t(127), mx::uint8);
        Array xs_f32 = mx::ones({64, 8}, mx::float32);

        check(throws_invalid([&] {
                  return vf::metal41::matmul_mxfp4_block32(
                      a_bad_k, xs_bad_k, b_bad_k, ws_bad_k, std::nullopt, mx::float32);
              }) &&
                  throws_invalid([&] {
                      return vf::metal41::matmul_mxfp4_block32(
                          a_small, xs_small, b_ok, ws_ok, std::nullopt, mx::float32);
                  }) &&
                  throws_invalid([&] {
                      return vf::metal41::matmul_mxfp4_block32(
                          a_ok, xs_f32, b_ok, ws_ok, std::nullopt, mx::float32);
                  }),
              "M6 matmul_mxfp4_block32 rejects unaligned K, M<64, and non-uint8 scale");

        // Verify 0 KB TG-SRAM contract in generated Metal 4.1 MXFP4 source and E8M0 edge decodes.
        {
            const vf::metal41::Mxfp4Block32Config src_cfg{64, 64, 32, 1, true, mx::bfloat16};
            const std::string src = vf::metal41::mxfp4_block32_kernel_source(src_cfg);
            const bool zero_tg = (src.find("threadgroup ") == std::string::npos);
            const bool e8m0_edges =
                (vf::metal41::decode_e8m0(0x00u) == std::ldexp(1.0f, -127)) &&
                (vf::metal41::decode_e8m0(0x01u) == std::ldexp(1.0f, -126)) &&
                (vf::metal41::decode_e8m0(0xFEu) == std::ldexp(1.0f, 127)) &&
                std::isnan(vf::metal41::decode_e8m0(0xFFu));
            check(zero_tg && e8m0_edges,
                  "M6 mxfp4_block32_kernel_source uses 0 KB TG-SRAM and E8M0 edges 0x00/0x01/0xFE/0xFF");
        }

        if (a11_avail) {
            // Verify E8M0 0x00, 0x01, 0xFE finite handling and 0xFF NaN propagation on Apple11.
            {
                Array a_e = mx::full({64, 128}, uint8_t(0x22u), mx::uint8);
                Array b_e = mx::full({64, 128}, uint8_t(0x22u), mx::uint8);
                std::vector<uint8_t> xs_e(size_t(64) * 8, 127u);
                std::vector<uint8_t> ws_e(size_t(64) * 8, 127u);
                // Row 0 uses 0x00 (2^-127) with col 0 using 0xFE (2^127) -> product scale 1.0.
                for (int kb = 0; kb < 8; ++kb) {
                    xs_e[size_t(0) * 8 + kb] = 0x00u;
                    xs_e[size_t(1) * 8 + kb] = 0x01u;
                    ws_e[size_t(0) * 8 + kb] = 0xFEu;
                }
                // Row 2 has one 0xFF NaN scale block.
                xs_e[size_t(2) * 8 + 3] = 0xFFu;
                Array xs_ea(xs_e.data(), {64, 8}, mx::uint8);
                Array ws_ea(ws_e.data(), {64, 8}, mx::uint8);
                Array out_e = vf::metal41::matmul_mxfp4_block32(a_e, xs_ea, b_e, ws_ea, std::nullopt, mx::float32);
                mx::eval(out_e);
                const float* ep = out_e.data<float>();
                const bool r0_ok = std::isfinite(ep[0]) && std::fabs(ep[0] - 256.0f) <= 1e-3f;
                const bool r1_ok = std::isfinite(ep[64]) && std::fabs(ep[64] - 512.0f) <= 1e-3f;
                const bool r2_nan = std::isnan(ep[2 * 64]) && std::isnan(ep[2 * 64 + 63]);
                const bool r3_ok = std::isfinite(ep[3 * 64 + 1]);
                check(r0_ok && r1_ok && r2_nan && r3_ok,
                      "M6 Apple11 matmul_mxfp4_block32 handles E8M0 0x00/0x01/0xFE and propagates 0xFF NaN");
            }
            constexpr int fm = 67, fn = 71, fk = 256, fk_bytes = fk / 2, fkb = fk / 32;
            std::mt19937 rng(0x5A170404u);
            std::vector<uint8_t> ah(size_t(fm) * fk_bytes);
            std::vector<uint8_t> bh(size_t(fn) * fk_bytes);
            std::vector<uint8_t> xsh(size_t(fm) * fkb);
            std::vector<uint8_t> wsh(size_t(fn) * fkb);
            std::vector<float> biash(fn);
            for (auto& v : ah) v = static_cast<uint8_t>(rng() & 0xFFu);
            for (auto& v : bh) v = static_cast<uint8_t>(rng() & 0xFFu);
            for (auto& v : xsh) v = static_cast<uint8_t>(124u + (rng() % 7u));
            for (auto& v : wsh) v = static_cast<uint8_t>(124u + (rng() % 7u));
            for (int c = 0; c < fn; ++c) biash[c] = -0.5f + 0.015f * float(c % 59);

            std::vector<float> ref(size_t(fm) * fn, 0.0f);
            for (int r = 0; r < fm; ++r) {
                for (int c = 0; c < fn; ++c) {
                    double acc = 0.0;
                    for (int kb = 0; kb < fkb; ++kb) {
                        double blk = 0.0;
                        for (int j = 0; j < 16; ++j) {
                            const uint8_t ab = ah[size_t(r) * fk_bytes + kb * 16 + j];
                            const uint8_t bb = bh[size_t(c) * fk_bytes + kb * 16 + j];
                            blk += double(vf::metal41::decode_fp4_e2m1fn(ab & 0x0Fu)) *
                                   double(vf::metal41::decode_fp4_e2m1fn(bb & 0x0Fu));
                            blk += double(vf::metal41::decode_fp4_e2m1fn((ab >> 4) & 0x0Fu)) *
                                   double(vf::metal41::decode_fp4_e2m1fn((bb >> 4) & 0x0Fu));
                        }
                        acc += blk * double(vf::metal41::decode_e8m0(xsh[size_t(r) * fkb + kb])) *
                               double(vf::metal41::decode_e8m0(wsh[size_t(c) * fkb + kb]));
                    }
                    ref[size_t(r) * fn + c] = float(acc + double(biash[c]));
                }
            }

            const Array xs_arr(xsh.data(), {fm, fkb}, mx::uint8);
            const Array ws_arr(wsh.data(), {fn, fkb}, mx::uint8);
            const Array bias_arr(biash.data(), {fn}, mx::float32);
            mx::eval(xs_arr, ws_arr, bias_arr);

            for (const int byte_off : {128, 3}) {
                {
                    Array pf = mx::full({fm, fn}, std::numeric_limits<float>::quiet_NaN(), mx::float32);
                    Array pu = mx::full({fm, fk_bytes}, uint8_t(0x7F), mx::uint8);
                    mx::eval(pf, pu);
                    mx::synchronize();
                }
                std::vector<uint8_t> a_big(size_t(byte_off) + ah.size() + 256, 0x7Fu);
                std::vector<uint8_t> b_big(size_t(byte_off) + bh.size() + 256, 0x7Fu);
                std::memcpy(a_big.data() + byte_off, ah.data(), ah.size());
                std::memcpy(b_big.data() + byte_off, bh.data(), bh.size());
                Array a_buf(a_big.data(), {int(a_big.size())}, mx::uint8);
                Array b_buf(b_big.data(), {int(b_big.size())}, mx::uint8);
                mx::eval(a_buf, b_buf);
                Array a_view = mx::reshape(mx::slice(a_buf, {byte_off}, {byte_off + int(ah.size())}), {fm, fk_bytes});
                Array b_view = mx::reshape(mx::slice(b_buf, {byte_off}, {byte_off + int(bh.size())}), {fn, fk_bytes});

                const Array out1 = vf::metal41::matmul_mxfp4_block32(
                    a_view, xs_arr, b_view, ws_arr, bias_arr, mx::float32);
                const Array out2 = vf::metal41::matmul_mxfp4_block32(
                    a_view, xs_arr, b_view, ws_arr, bias_arr, mx::float32);
                mx::eval(out1, out2);

                bool tight = true;
                const float* gp = out1.data<float>();
                for (size_t i = 0; i < ref.size(); ++i) {
                    if (!std::isfinite(gp[i])) {
                        tight = false;
                        break;
                    }
                    const double tol = std::max(1e-5 * std::fabs(double(ref[i])), 1e-4);
                    if (std::fabs(double(gp[i]) - double(ref[i])) > tol) {
                        tight = false;
                        break;
                    }
                }
                const std::string tag = byte_off == 128 ? "aligned128" : "unaligned3";
                check(bit_equal(out1, out2) && tight,
                      "M6 Apple11 matmul_mxfp4_block32 0x7F-poisoned " + tag + " 0-ULP deterministic and tight");
            }
        } else {
            bool threw = false;
            try {
                (void)vf::metal41::matmul_mxfp4_block32(a_ok, xs_ok, b_ok, ws_ok, std::nullopt, mx::bfloat16);
            } catch (const std::runtime_error& e) {
                threw = std::string_view(e.what()).find("Apple11") != std::string_view::npos;
            }
            check(threw, "M6 non-Apple11 rejects metal41 MXFP4 kernel cleanly");
        }
    }

    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
