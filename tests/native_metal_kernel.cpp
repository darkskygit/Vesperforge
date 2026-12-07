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
//
// The run prints the device, its NAX support and the reported pipeline limit on refusal.
//
// c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_metal_kernel.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o target/native_metal_kernel
// target/native_metal_kernel

#include "metal_kernel.hpp"

#include <cstdio>
#include <cstdlib>
#include <optional>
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

    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
