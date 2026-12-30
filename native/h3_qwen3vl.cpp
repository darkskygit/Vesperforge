// Thin wrapper forwarding MiniMax-H3-Image Qwen3-VL calls to vf::image_text.

#include "h3_qwen3vl.hpp"

namespace vf::h3 {
namespace {

vf::image_text::Qwen3TextConfig to_text_config(const Qwen3VlConfig& cfg) {
    return vf::image_text::Qwen3TextConfig{
        .num_layers = cfg.num_layers,
        .hidden_size = cfg.hidden_size,
        .num_heads = cfg.num_heads,
        .num_kv_heads = cfg.num_kv_heads,
        .head_dim = cfg.head_dim,
        .ffn_size = cfg.ffn_size,
        .rms_eps = cfg.rms_eps,
        .rope_theta = cfg.rope_theta,
        .mrope_section = cfg.mrope_section,
        .apply_final_norm = false,
    };
}

} // namespace

bool should_keep_qwen3vl_tensor(std::string_view name, int keep_layers) {
    return vf::image_text::should_keep_qwen3_tensor(name, keep_layers, false);
}

Weights load_qwen3vl_weights(const std::filesystem::path& path, int keep_layers) {
    return vf::image_text::load_qwen3_weights(path, keep_layers, false);
}

Array build_interleaved_mrope_axes(std::array<int, 3> mrope_section) {
    return vf::image_text::build_interleaved_mrope_axes(mrope_section);
}

Array apply_interleaved_mrope(const Array& x, const Array& positions,
                              std::array<int, 3> mrope_section, float rope_theta) {
    return vf::image_text::apply_interleaved_mrope(x, positions, mrope_section, rope_theta);
}

Array encode_qwen3vl_with_positions(const Weights& w, std::span<const uint32_t> token_ids,
                                    const Array& positions, const Qwen3VlConfig& cfg) {
    return vf::image_text::encode_qwen3_with_positions(w, token_ids, positions, to_text_config(cfg));
}

Array encode_qwen3vl_text(const Weights& w, std::span<const uint32_t> token_ids,
                          const Qwen3VlConfig& cfg) {
    return vf::image_text::encode_qwen3_text(w, token_ids, to_text_config(cfg));
}

Array encode_qwen3vl_text_from_path(const std::filesystem::path& path,
                                    std::span<const uint32_t> token_ids,
                                    const Qwen3VlConfig& cfg,
                                    size_t resident_bytes) {
    return vf::image_text::encode_qwen3_text_from_path(
        path, token_ids, to_text_config(cfg), resident_bytes);
}

} // namespace vf::h3
