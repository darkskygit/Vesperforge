#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "flash_moe_epilogue.hpp"
#include "text_weights.hpp"
#include "vendor/omlx_moe/split_gate_up.hpp"

#include <dlfcn.h>
#include <mlx/backend/metal/device.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace vf::flash_prefill_moe {

// Flash-Next 80B; Qwen4-35B-A3B runs the same split gate/up kernel at (H 2048, I 512).
constexpr int hidden = 2560;
constexpr int intermediate = 640;
constexpr int tile_rows = 64;

constexpr bool supported_geometry(int h, int i) {
    return (h == 2560 && i == 640) || (h == 2048 && i == 512);
}
constexpr bool supports_rows(int rows) {
    return rows >= 1024;
}

struct Packed {
    const Array& weight;
    const Array& scales;
    const Array& biases;
};

struct Usage {
    uint64_t probe_passed = 0;
    uint64_t calls = 0;
    uint64_t routed_rows = 0;
};

inline thread_local Usage usage;

inline bool requested() {
    const auto* setting = std::getenv("VESPERFORGE_FLASH_PREFILL_GATE_UP");
    return (!setting || std::string_view(setting) == "1") && mx::default_device() == mx::Device::gpu &&
           mx::metal::is_nax_available();
}

inline bool matches(const Packed& packed, int experts, int hidden = flash_prefill_moe::hidden,
                    int intermediate = flash_prefill_moe::intermediate, int group = 64) {
    const mx::Shape affine_shape{experts, intermediate, hidden / group};
    return packed.weight.dtype() == mx::uint32 &&
           packed.weight.shape() == mx::Shape{experts, intermediate, hidden / 8} &&
           packed.scales.dtype() == mx::bfloat16 && packed.scales.shape() == affine_shape &&
           packed.biases.dtype() == mx::bfloat16 && packed.biases.shape() == affine_shape;
}

inline void append_mlx_header(std::string& code, const std::filesystem::path& include,
                              std::string_view name, std::unordered_set<std::string>& seen) {
    if (!seen.emplace(name).second) {
        return;
    }
    std::ifstream stream(include / name);
    if (!stream) {
        throw std::runtime_error("Missing MLX Metal header " + std::string(name));
    }
    for (std::string line; std::getline(stream, line);) {
        const std::string_view entry(line);
        const auto first = entry.find_first_not_of(" \t");
        const auto trimmed = first == std::string_view::npos ? entry : entry.substr(first);
        constexpr std::string_view lead = "#include \"";
        if (trimmed.starts_with("#include \"mlx/") && trimmed.ends_with('"')) {
            append_mlx_header(code, include, trimmed.substr(lead.size(), trimmed.size() - lead.size() - 1),
                              seen);
        } else if (trimmed != "#pragma once") {
            code += line;
            code += '\n';
        }
    }
}

inline std::string metal_header() {
    Dl_info info{};
    if (!dladdr(reinterpret_cast<const void*>(&mx::default_device), &info)) {
        throw std::runtime_error("Cannot locate linked MLX Metal headers");
    }
    const auto include = std::filesystem::path(info.dli_fname).parent_path().parent_path() / "include";
    // MetalKernel supplies these utility headers in its preamble.
    std::unordered_set<std::string> seen{
        "mlx/backend/metal/kernels/utils.h", "mlx/backend/metal/kernels/bf16.h",
        "mlx/backend/metal/kernels/bf16_math.h", "mlx/backend/metal/kernels/complex.h",
        "mlx/backend/metal/kernels/defines.h", "mlx/backend/metal/kernels/logging.h",
    };
    std::string source;
    for (const auto* name : {"mlx/backend/metal/kernels/steel/gemm/nax.h",
                             "mlx/backend/metal/kernels/unary_ops.h",
                             "mlx/backend/metal/kernels/binary_ops.h"}) {
        append_mlx_header(source, include, name, seen);
    }
    source += omlx_moe::gate_up_header;
    return source;
}

inline std::string grouped_source(std::string source) {
    constexpr std::string_view affine = "AffineQ<T, 64, 4>";
    source.replace(source.find(affine), affine.size(), "AffineQ<T, GS, 4>");
    return source;
}

inline Array mapped_gate_up(const Array& tokens, const Packed& gate, const Packed& up,
                             const Array& ids, const Array& row_map, mx::StreamOrDevice stream = {}, int group = 64) {
    static const auto scan = vf::metal_kernel(
        "vf_flash_prefill_moe_tiles", {"idx", "params"}, {"tiles", "tile_count"},
        omlx_moe::scan_source, omlx_moe::scan_header);
    static const auto project = vf::metal_kernel(
        "vf_flash_prefill_moe_gate_up", {"x", "gate", "gate_scales", "gate_biases", "up",
                                        "up_scales", "up_biases", "tiles", "tile_count",
                                        "params", "row_map"}, {"y"},
        grouped_source(omlx_moe::gate_up_source), metal_header());

    const auto routes = ids.shape(0);
    const auto experts = gate.weight.shape(0);
    const int intermediate = gate.weight.shape(1);
    const int hidden = gate.weight.shape(2) * 8;
    const auto max_tiles = (routes + tile_rows - 1) / tile_rows + std::min(experts, routes);
    auto tiles = scan(
        {ids, Array({routes, experts, max_tiles})},
        {{max_tiles * 4}, {1}}, {mx::uint32, mx::uint32}, {1024, 1, 1}, {1024, 1, 1},
        {{"BM", tile_rows}, {"MAXE", experts}}, std::nullopt, false, stream);

    return project(
        {tokens, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases,
         tiles[0], tiles[1], Array({intermediate * 2, hidden}), row_map},
        {{routes, 1, intermediate}}, {tokens.dtype()},
        {intermediate * 2 / 64 * 32, max_tiles * 2, 2}, {32, 2, 2},
        {{"T", tokens.dtype()}, {"GS", group}}, std::nullopt, false, stream)[0];
}

inline bool qualified(int hidden, int intermediate, int group = 64);

inline std::optional<Array> activate(const Weights& weights, const std::string& prefix,
                                      const Array& tokens, const Array& ids, const Array& row_map) {
    const auto gate = prefix + ".gate_proj";
    const auto up = prefix + ".up_proj";
    const auto gate_quant = weights.quant(gate);
    const auto up_quant = weights.quant(up);
    const int group = gate_quant.group_size;
    if (!weights.affine(gate) || !weights.affine(up) || gate_quant.bits != 4 || (group != 32 && group != 64 && group != 128) || up_quant.bits != 4 ||
        up_quant.group_size != group || !weights.has(gate + ".scales") || !weights.has(up + ".scales")) {
        return std::nullopt;
    }

    const Packed g{weights.get(gate + ".weight"), weights.get(gate + ".scales"),
                   weights.get(gate + ".biases")};
    const Packed u{weights.get(up + ".weight"), weights.get(up + ".scales"),
                   weights.get(up + ".biases")};
    if (g.weight.ndim() != 3) {
        return std::nullopt;
    }
    const int experts = g.weight.shape(0);
    const int inner = g.weight.shape(1);
    const int width = g.weight.shape(2) * 8;
    if (!supported_geometry(width, inner) || tokens.ndim() != 2 || tokens.shape(1) != width ||
        !matches(g, experts, width, inner, group) || !matches(u, experts, width, inner, group) ||
        !qualified(width, inner, group)) {
        return std::nullopt;
    }
    auto result = mapped_gate_up(tokens, g, u, ids, row_map, {}, group);
    ++usage.calls;
    usage.routed_rows += ids.shape(0);
    return result;
}

inline Array reference(const Array& tokens, const Packed& gate, const Packed& up,
                        const Array& ids, const Array& row_map, mx::StreamOrDevice stream = {}, int group = 64) {
    auto sorted = mx::expand_dims(mx::take(tokens, row_map, 0, stream), 1, stream);
    auto qmm = [&](const Packed& packed) {
        return mx::gather_qmm(sorted, packed.weight, packed.scales, packed.biases, std::nullopt,
                              ids, true, group, 4, "affine", std::nullopt, true, stream);
    };
    const auto g = qmm(gate);
    return mx::multiply(mx::multiply(g, mx::sigmoid(g, stream), stream), qmm(up), stream);
}

inline bool exact_probe(mx::Stream stream, int hidden = flash_prefill_moe::hidden,
                        int intermediate = flash_prefill_moe::intermediate, int group = 64) {
    constexpr int experts = 8;
    constexpr int token_rows = 97;
    auto pack = [&](uint32_t basis) {
        auto words = mx::arange(experts * intermediate * (hidden / 8), mx::uint32, stream);
        words = mx::multiply(words, Array(1664525u), stream);
        words = mx::add(words, Array(basis), stream);
        auto groups = mx::arange(experts * intermediate * (hidden / group), mx::int32, stream);
        groups = mx::astype(mx::remainder(groups, Array(31), stream), mx::float32, stream);
        auto scale = mx::multiply(mx::add(groups, Array(1.0f), stream), Array(0.002f), stream);
        auto bias = mx::multiply(scale, Array(-7.5f), stream);
        return std::array{
            mx::reshape(words, {experts, intermediate, hidden / 8}, stream),
            mx::reshape(mx::astype(scale, mx::bfloat16, stream),
                        {experts, intermediate, hidden / group}, stream),
            mx::reshape(mx::astype(bias, mx::bfloat16, stream),
                        {experts, intermediate, hidden / group}, stream)
        };
    };
    const auto gate = pack(33253u);
    const auto up = pack(1013904223u);
    auto sequence = mx::arange(token_rows * hidden, mx::float32, stream);
    auto x = mx::astype(mx::sin(mx::multiply(sequence, Array(0.103f), stream), stream),
                     mx::bfloat16, stream);
    x = mx::reshape(x, {token_rows, hidden}, stream);

    // Cover an empty expert, a split tile and repeated, non-contiguous token routes.
    constexpr std::array counts{0, 65, 31, 67, 1, 13, 120, 4};
    std::vector<uint32_t> route;
    std::vector<uint32_t> rows;
    for (uint32_t expert = 0; expert < counts.size(); ++expert) {
        for (int n = 0; n < counts[expert]; ++n) {
            route.push_back(expert);
            rows.push_back((route.size() * 37 + 9) % token_rows);
        }
    }
    const mx::Shape shape{static_cast<int>(route.size())};
    const Array ids(route.data(), shape, mx::uint32);
    const Array row_map(rows.data(), shape, mx::uint32);
    const Packed packed_gate{gate[0], gate[1], gate[2]};
    const Packed packed_up{up[0], up[1], up[2]};
    auto actual = mapped_gate_up(x, packed_gate, packed_up, ids, row_map, stream, group);
    auto expected = reference(x, packed_gate, packed_up, ids, row_map, stream, group);
    auto equal = mx::equal(mx::view(actual, mx::uint16, stream),
                           mx::view(expected, mx::uint16, stream), stream);
    return mx::all(equal, false, stream).item<bool>();
}

inline bool probe_geometry(int hidden, int intermediate, int group) {
    try {
        return exact_probe(vf::new_stream(mx::default_device()), hidden, intermediate, group);
    } catch (const std::exception&) {
        return false;
    }
}

// The kernel matched the stock gathered QMM bit for bit at this geometry on this device.
inline bool qualified(int hidden, int intermediate, int group) {
    if (!supported_geometry(hidden, intermediate) || (group != 32 && group != 64 && group != 128)) {
        return false;
    }
    if (hidden == 2560) {
        if (group == 32) {
            static const bool wide32 = probe_geometry(2560, 640, 32);
            return wide32;
        }
        if (group == 128) {
            static const bool wide128 = probe_geometry(2560, 640, 128);
            return wide128;
        }
        static const bool wide = probe_geometry(2560, 640, 64);
        return wide;
    }
    if (group == 32) {
        static const bool narrow32 = probe_geometry(2048, 512, 32);
        return narrow32;
    }
    if (group == 128) {
        static const bool narrow128 = probe_geometry(2048, 512, 128);
        return narrow128;
    }
    static const bool narrow = probe_geometry(2048, 512, 64);
    return narrow;
}

inline bool available(int hidden = flash_prefill_moe::hidden,
                      int intermediate = flash_prefill_moe::intermediate) {
    if (!requested()) {
        return false;
    }
    const bool passed = qualified(hidden, intermediate);
    usage.probe_passed = passed;
    return passed;
}

} // namespace vf::flash_prefill_moe
