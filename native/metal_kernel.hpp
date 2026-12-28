#pragma once

// Launch limits of custom Metal kernels on every Apple GPU.
//
// Custom kernels dispatch up to 1,024 threads per threadgroup, the limit of every Apple
// GPU. The pipeline limit can be lower: an older GPU without NAX may trade threads for
// registers when it compiles a kernel, and MLX then refuses the launch ("Thread group
// size (1024) is greater than the maximum allowed threads per threadgroup (896)"). On a
// GPU without NAX a launch of more than 256 threads therefore uses a build of the kernel
// with a `max_total_threads_per_threadgroup` attribute of 512 or 1,024, the smallest
// bound that covers the launch, so the compiler keeps the kernel launchable and spills
// registers only if it must. The attribute changes register allocation only, so a kernel
// computes the same values with or without it. Launches of up to 256 threads keep the
// plain build. A GPU with NAX compiles every source unchanged.

#include <mlx/mlx.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

namespace vf {

inline constexpr int max_threadgroup_threads = 1024;

// Launches of up to this many threads keep the plain build on every GPU.
inline constexpr int plain_threadgroup_threads = 256;

// The attribute bound for a launch of `threads` threads, or 0 for the plain build.
inline constexpr int threadgroup_bound(int threads) {
    return threads <= plain_threadgroup_threads ? 0 : threads <= 512 ? 512 : max_threadgroup_threads;
}

// True when kernels get the attribute: on a GPU without NAX.
// `VESPERFORGE_FULL_THREADGROUP=1` adds it on any GPU and `=0` leaves every source unchanged,
// for an A/B run of the same kernels.
inline bool full_threadgroup() {
    static const bool enabled = [] {
        const auto* value = std::getenv("VESPERFORGE_FULL_THREADGROUP");
        if (value && std::string_view(value) == "1") {
            return true;
        }
        if (value && std::string_view(value) == "0") {
            return false;
        }
        return !mlx::core::metal::is_nax_available();
    }();
    return enabled;
}

// Parse whether a Metal GPU device name and architecture support
// `simdgroup_matrix<bfloat, 8, 8>` (Apple GPU Family 9 / M3 `applegpu_g15*` and newer).
inline bool bfloat_simdgroup_matrix_arch_supported(
    std::string_view device_name, std::string_view arch) noexcept {
    if (device_name.find("Paravirtual") != std::string_view::npos) {
        return false;
    }
    const size_t pos = arch.find("_g");
    if (pos == std::string_view::npos || pos + 2 >= arch.size()) {
        return false;
    }
    int gen = 0;
    bool digits = false;
    for (size_t i = pos + 2; i < arch.size(); ++i) {
        const char c = arch[i];
        if (c < '0' || c > '9') {
            break;
        }
        digits = true;
        gen = gen * 10 + (c - '0');
    }
    return digits && gen >= 15;
}

// True when the active Metal GPU supports `simdgroup_matrix<bfloat, 8, 8>`.
// Older M1/M2 GPUs and virtualized Apple Paravirtual GPUs reject bfloat
// simdgroup_matrix kernels at pipeline compilation and fall back to tiled kernels.
inline bool bfloat_simdgroup_matrix_supported() noexcept {
    static const bool supported = []() noexcept -> bool {
        try {
            if (const auto* value = std::getenv("VESPERFORGE_BFLOAT_SIMDGROUP_MATRIX")) {
                if (std::string_view(value) == "0") {
                    return false;
                }
            }
            if (!mlx::core::metal::is_available()) {
                return false;
            }
            if (mlx::core::metal::is_nax_available()) {
                return true;
            }
            const auto& info = mlx::core::device_info(mlx::core::Device::gpu);
            std::string_view device_name;
            if (const auto it = info.find("device_name"); it != info.end()) {
                if (const auto* name = std::get_if<std::string>(&it->second)) {
                    device_name = *name;
                }
            }
            std::string_view arch;
            if (const auto it = info.find("architecture"); it != info.end()) {
                if (const auto* value = std::get_if<std::string>(&it->second)) {
                    arch = *value;
                }
            }
            return bfloat_simdgroup_matrix_arch_supported(device_name, arch);
        } catch (...) {
            return false;
        }
    }();
    return supported;
}

// Return the active Apple GPU core count, or 0 when unavailable.
inline int32_t device_gpu_cores() noexcept {
    static const int32_t cached_cores = []() noexcept -> int32_t {
        try {
            if (!mlx::core::is_available(mlx::core::Device::gpu)) {
                return 0;
            }
            const auto& info = mlx::core::device_info(mlx::core::Device::gpu);
            for (const char* key : {"core_count", "gpu_core_count"}) {
                const auto it = info.find(key);
                if (it == info.end()) {
                    continue;
                }
                const int32_t parsed = std::visit(
                    [](const auto& value) -> int32_t {
                        using T = std::decay_t<decltype(value)>;
                        if constexpr (std::is_same_v<T, size_t>) {
                            const size_t capped = std::min(
                                value, static_cast<size_t>(std::numeric_limits<int32_t>::max()));
                            return static_cast<int32_t>(capped);
                        } else if constexpr (std::is_same_v<T, std::string>) {
                            int32_t out = 0;
                            const char* begin = value.data();
                            const char* end = begin + value.size();
                            const auto [ptr, ec] = std::from_chars(begin, end, out);
                            return (ec == std::errc() && ptr == end && out > 0) ? out : 0;
                        } else {
                            return 0;
                        }
                    },
                    it->second);
                if (parsed > 0) {
                    return parsed;
                }
            }
            int32_t cores = 0;
            if (auto* pipe = popen("/usr/sbin/ioreg -r -c AGXAccelerator -d 1", "r")) {
                char line[4096];
                constexpr std::string_view key = "\"gpu-core-count\" = ";
                while (std::fgets(line, sizeof(line), pipe)) {
                    const std::string_view sv(line);
                    const auto pos = sv.find(key);
                    if (pos != std::string_view::npos) {
                        const char* start = sv.data() + pos + key.size();
                        int32_t parsed = 0;
                        const auto [_, ec] = std::from_chars(start, sv.data() + sv.size(), parsed);
                        if (ec == std::errc() && parsed > 0) {
                            cores = parsed;
                        }
                        break;
                    }
                }
                pclose(pipe);
            }
            return cores > 0 ? cores : 0;
        } catch (...) {
            return 0;
        }
    }();
    return cached_cores;
}

// Return the active Metal GPU recommended working set size in bytes, or 0 when unavailable.
inline uint64_t gpu_working_set_bytes() noexcept {
    static const uint64_t bytes = []() noexcept -> uint64_t {
        try {
            if (!mlx::core::metal::is_available()) {
                return 0;
            }
            const auto& info = mlx::core::device_info(mlx::core::Device::gpu);
            const auto it = info.find("max_recommended_working_set_size");
            if (it == info.end()) {
                return 0;
            }
            return std::visit(
                [](const auto& value) noexcept -> uint64_t {
                    using T = std::decay_t<decltype(value)>;
                    if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
                        return static_cast<uint64_t>(value);
                    }
                    return 0;
                },
                it->second);
        } catch (...) {
            return 0;
        }
    }();
    return bytes;
}

// `[[max_total_threads_per_threadgroup(bound)]] ` for a kernel of `threads` threads declared
// with `kernel void`, or nothing where the plain build serves.
inline std::string threadgroup_attribute(int threads) {
    const int bound = full_threadgroup() ? threadgroup_bound(threads) : 0;
    return bound == 0 ? std::string() : "[[max_total_threads_per_threadgroup(" + std::to_string(bound) + ")]] ";
}

// Body and header of an MLX custom kernel whose pipeline allows `threads` threads per
// threadgroup. The header ends by adding the attribute to the `[[kernel]]` signature that
// MLX writes after it, and the body undefines it again, because the explicit instantiation
// MLX writes after a templated kernel must not carry the attribute. Headers that the kernel
// header includes stay as they are.
struct KernelSource {
    std::string source;
    std::string header;
};

inline KernelSource limit_threadgroup(const std::string& source, const std::string& header, int threads) {
    return {"\n#undef kernel\n" + source,
            header + "\n#define kernel kernel, max_total_threads_per_threadgroup(" + std::to_string(threads) + ")\n"};
}

// `mx::fast::metal_kernel` with the launch limits above. Use it for every custom kernel in
// `native/`. On a GPU with NAX it returns the MLX kernel itself.
inline mlx::core::fast::CustomKernelFunction metal_kernel(
    const std::string& name, const std::vector<std::string>& input_names,
    const std::vector<std::string>& output_names, const std::string& source,
    const std::string& header = "", bool ensure_row_contiguous = true, bool atomic_outputs = false) {
    namespace mx = mlx::core;
    auto plain = mx::fast::metal_kernel(name, input_names, output_names, source, header, ensure_row_contiguous,
                                        atomic_outputs);
    if (!full_threadgroup()) {
        return plain;
    }
    auto bounded = [&](int threads) {
        const auto limited = limit_threadgroup(source, header, threads);
        return mx::fast::metal_kernel(name, input_names, output_names, limited.source, limited.header,
                                      ensure_row_contiguous, atomic_outputs);
    };
    return [plain = std::move(plain), at512 = bounded(512), at1024 = bounded(max_threadgroup_threads)](
               const std::vector<mx::array>& inputs, const std::vector<mx::Shape>& output_shapes,
               const std::vector<mx::Dtype>& output_dtypes, std::tuple<int, int, int> grid,
               std::tuple<int, int, int> threadgroup,
               const std::vector<std::pair<std::string, mx::fast::TemplateArg>>& template_args,
               std::optional<float> init_value, bool verbose, mx::StreamOrDevice stream) {
        const auto [x, y, z] = threadgroup;
        const int bound = threadgroup_bound(x * y * z);
        const auto& kernel = bound == 0 ? plain : bound == 512 ? at512 : at1024;
        return kernel(inputs, output_shapes, output_dtypes, grid, threadgroup, template_args, init_value, verbose,
                      stream);
    };
}

// True when `probe` runs without an error. A route that launches a kernel of more than 512
// threads and has no other check runs this once, so a pipeline that still cannot launch on
// this GPU logs the cause once and sends the route to its stock MLX path instead of failing
// a request.
template <class Probe>
bool launches(const char* route, Probe&& probe) {
    try {
        probe();
        return true;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: %s launch check failed, using the stock path: %s\n", route,
                     error.what());
        return false;
    }
}

// One pipeline holds an unrolled body for each count and picks it from `count` at run time, so a
// batch that narrows needs no new pipeline. A loop bound read at run time takes up to three times
// as long as the unrolled bodies.
inline std::string select_unrolled(int first, int last, const std::string& function,
                                   const std::string& template_args, const std::string& args) {
    std::string select = "switch (count) {\n";
    for (int n = first; n <= last; ++n) {
        select += "case " + std::to_string(n) + ": " + function + "<" + std::to_string(n) + template_args +
                  ">(" + args + "); break;\n";
    }
    return select + "}\n";
}

} // namespace vf
