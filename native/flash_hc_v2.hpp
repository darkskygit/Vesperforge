#pragma once

#include "metal_kernel.hpp"
#include "text_weights.hpp"
#include "vendor/omlx_hc/v2_source.hpp"

#include <cstdlib>
#include <optional>
#include <string_view>

namespace vf::flash_hc_v2 {

// Flash-Next 80B geometry; Qwen4-35B-A3B runs the same kernels at hidden 2048, rank 256.
inline constexpr int hc = 4, hidden = 2560, width = hc * hidden, rank = 320;

// Low rank of a supported hidden width (0 when the kernels are not instantiated for it).
inline constexpr int rank_for(int hidden_width) {
    return hidden_width == 2560 ? 320 : hidden_width == 2048 ? 256 : 0;
}
inline thread_local uint64_t calls = 0, write_calls = 0;
inline thread_local uint64_t calls_by_width[9]{};
inline thread_local uint64_t writes_by_width[9]{};

struct ResidualWrite {
    const Array& branch;
    const Array& gate;
};

struct Result {
    Array mixed;
    Array injection;
    Array residual;
};

inline bool enabled(bool batch_default = false) {
    static const auto flag = []() -> std::optional<bool> {
        const auto* value = std::getenv("VESPERFORGE_FLASH_HC_V2");
        if (value) return std::string_view(value) == "1";
        return std::nullopt;
    }();
    return flag.value_or(batch_default)
           && mx::default_device() == mx::Device::gpu;
}

inline bool cross_write_enabled(bool batch_default) {
    static const auto flag = []() -> std::optional<bool> {
        const auto* value = std::getenv("VESPERFORGE_FLASH_HC_CROSS_WRITE");
        if (value) return std::string_view(value) == "1";
        return std::nullopt;
    }();
    return flag.value_or(batch_default);
}

inline bool affine(const Weights& w, const std::string& key, int in, int out) {
    if (!w.has(key + ".scales") || !w.has(key + ".biases") || w.has(key + ".bias")) {
        return false;
    }
    const auto q = w.quant(key);
    if ((q.group_size != 32 && q.group_size != 64)
        || (q.bits != 4 && q.bits != 5 && q.bits != 6 && q.bits != 8)) {
        return false;
    }
    const auto& packed = w.get(key + ".weight");
    const auto& scales = w.get(key + ".scales");
    const auto& biases = w.get(key + ".biases");
    const mx::Shape affine_shape{out, in / q.group_size};
    return packed.dtype() == mx::uint32 && packed.shape() == mx::Shape{out, in * q.bits / 32}
        && scales.shape() == affine_shape && biases.shape() == affine_shape
        && scales.dtype() == mx::bfloat16 && biases.dtype() == mx::bfloat16;
}

inline std::optional<Result> project(const Weights& w, const std::string& prefix, const Array& x,
                                     bool inject, const ResidualWrite* write = nullptr) {
    const auto dtype = x.dtype();
    if (dtype != mx::bfloat16 || x.ndim() != 2 || x.shape(1) % hc != 0 ||
        x.shape(0) < 1 || x.shape(0) > 8) {
        return std::nullopt;
    }
    const int hidden = x.shape(1) / hc;
    const int width = x.shape(1);
    const int rank = rank_for(hidden);
    if (rank == 0) {
        return std::nullopt;
    }
    const int rows = x.shape(0);
    if (write && (write->branch.shape() != mx::Shape{rows, hidden}
                  || write->gate.shape() != mx::Shape{rows, hc}
                  || write->branch.dtype() != dtype || write->gate.dtype() != dtype)) {
        return std::nullopt;
    }
    const auto down = prefix + ".input_mix_weight_down";
    const auto up = prefix + ".input_mix_weight_up";
    const auto injection = prefix + ".block_inject_weight";
    const auto& norm = w.get(prefix + ".hc_norm.weight");
    if (norm.dtype() != dtype || norm.shape() != mx::Shape{width} ||
        !affine(w, down, width, rank) || !affine(w, up, rank, width)
        || (inject && !affine(w, injection, width, hc))) {
        return std::nullopt;
    }

    static const auto ndn = vf::metal_kernel(
        "vesperforge_omlx_hc_v2_norm_down",
        {"x", "w", "eps", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"},
        {"xn", "parts"}, omlx_hc::norm_down, omlx_hc::header, true);
    static const auto ndnw = vf::metal_kernel(
        "vesperforge_omlx_hc_v2_write_norm_down",
        {"x", "branch", "gate", "w", "eps", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"},
        {"y_out", "xn", "parts"}, omlx_hc::write_norm_down, omlx_hc::header, true);
    static const auto up_kernel = vf::metal_kernel(
        "vesperforge_omlx_hc_v2_up_mix", {"xn", "parts", "up_w", "up_s", "up_b"},
        {"mixed", "inj"}, omlx_hc::up_mix, omlx_hc::header, true);
    static const Array eps({1e-6f});
    const auto& i = inject ? injection : down;
    const auto dq = w.quant(down), iq = w.quant(i), uq = w.quant(up);
    const std::vector<std::pair<std::string, mx::fast::TemplateArg>> specs{
        {"T", dtype}, {"BITS_D", dq.bits}, {"BITS_I", iq.bits}, {"GS_D", dq.group_size},
        {"GS_I", iq.group_size}, {"K", width}, {"H", hidden}, {"R", rank}, {"HC", hc},
        {"INJ", static_cast<int>(inject)}, {"RPS", 1}
    };
    std::vector<Array> inputs{x};
    if (write) {
        inputs.push_back(write->branch);
        inputs.push_back(write->gate);
    }
    inputs.insert(inputs.end(), {norm, eps, w.get(down + ".weight"), w.get(down + ".scales"),
        w.get(down + ".biases"), w.get(i + ".weight"), w.get(i + ".scales"), w.get(i + ".biases")});
    std::vector<mx::Shape> shapes{{rows, width}, {rows, hc, rank + hc}};
    std::vector<mx::Dtype> types{dtype, mx::float32};
    if (write) {
        shapes.insert(shapes.begin(), {rows, width});
        types.insert(types.begin(), dtype);
    }
    const auto parts = (write ? ndnw : ndn)(inputs, shapes, types,
        {256, hc * (rank / 8 + static_cast<int>(inject)), rows},
        {256, 1, 1}, specs, std::nullopt, false, {});
    constexpr int threads = 320, outputs = 32;
    const auto mixed = up_kernel(
        {parts[parts.size() - 2], parts.back(), w.get(up + ".weight"), w.get(up + ".scales"), w.get(up + ".biases")},
        {{rows, hidden}, {rows, hc}}, {dtype, dtype}, {threads, width / outputs, rows}, {threads, 1, 1},
        {{"T", dtype}, {"BITS_U", uq.bits}, {"GS_U", uq.group_size}, {"K", width}, {"R", rank}, {"HC", hc},
         {"H", hidden}, {"INJ", static_cast<int>(inject)}, {"NO", outputs}, {"TGS", threads}},
        std::nullopt, false, {});
    ++calls;
    write_calls += write != nullptr;
    ++calls_by_width[rows];
    writes_by_width[rows] += write != nullptr;
    return Result{mixed[0], mixed[1], write ? parts[0] : x};
}

} // namespace vf::flash_hc_v2
