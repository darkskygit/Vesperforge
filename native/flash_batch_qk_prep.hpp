#pragma once

#include "metal_kernel.hpp"
#include "flash_qk_prep.hpp"

#include <optional>
#include <string>

namespace vf::flash_batch_qk_prep {

inline constexpr int max_width = 16;
inline thread_local std::array<uint64_t, max_width + 1> dispatches{};

inline bool enabled() {
    static const auto requested = []() -> std::optional<bool> {
        if (const auto* flag = std::getenv("VESPERFORGE_FLASH_BATCH_QK_PREP")) {
            return std::string_view(flag) != "0";
        }
        return std::nullopt;
    }();
    // The batched-row kernel matches the existing per-row preparation.
    return requested ? *requested && mx::default_device() == mx::Device::gpu
                     : flash_qk_prep::enabled();
}

inline std::optional<std::vector<Array>> run(
    const Array& q_proj, const Array& k_proj, const Array& index_proj,
    const Array& positions, const Array& axes, const Array& inv_freq,
    bool yarn, float rope_scale, const Array& qw, const Array& kw, const Array& iw,
    std::optional<flash_qk_prep::Scales>& scales) {
    const int width = q_proj.ndim() == 3 ? q_proj.shape(0) : 0;
    const int heads = q_proj.ndim() == 3 ? q_proj.shape(1) : 0;
    if ((width < 2 || width > max_width) || !flash_qk_prep::supported_query_heads(heads) ||
        q_proj.shape() != mx::Shape{width, heads, 512}
        || k_proj.shape() != mx::Shape{width, 2, 256}
        || index_proj.shape() != mx::Shape{width, 5, 128}
        || positions.shape() != mx::Shape{width, 3} || positions.dtype() != mx::int32
        || q_proj.dtype() != mx::bfloat16 || k_proj.dtype() != mx::bfloat16
        || index_proj.dtype() != mx::bfloat16 || qw.shape() != mx::Shape{256}
        || kw.shape() != mx::Shape{256} || iw.shape() != mx::Shape{128}) {
        return std::nullopt;
    }
    if (!scales) {
        scales.emplace(flash_qk_prep::centered_scales(qw, kw, iw));
    }
    static const auto kernel = vf::metal_kernel(
        "vesperforge_flash_batch_prep_qk",
        {"q_proj", "k_proj", "index_proj", "positions", "axes", "inv_freq",
         "q_scale", "k_scale", "index_scale", "rope_scale", "eps"},
        {"queries", "keys", "index_queries"},
        std::string("#define VF_BATCH_QK_PREP 1\n") + flash_qk_prep::source, "", true);
    static const Array eps(1e-6f);
    static const Array unit_scale(1.f);
    auto outputs = kernel({q_proj, k_proj, index_proj, positions, axes, inv_freq,
                           (*scales)[0], (*scales)[1], (*scales)[2],
                           yarn ? Array(rope_scale) : unit_scale, eps},
                          {{width, heads, 256}, {width, 2, 256}, {width, 4, 128}},
                          {mx::bfloat16, mx::bfloat16, mx::bfloat16},
                          {64 * flash_qk_prep::prep_heads(heads), width, 1},
                          {64, 1, 1}, {{"T", mx::bfloat16}, {"YARN", yarn}, {"QH", heads}},
                          std::nullopt, false, {});
    ++dispatches[width];
    return outputs;
}

} // namespace vf::flash_batch_qk_prep
