#include "moss.hpp"
#include "metal_kernel.hpp"
#include "stream_sync.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string_view>

namespace vf::moss {
namespace {

constexpr int kSpatialCompression = 16;
constexpr int kDefaultTileSize = 512;
constexpr int kDefaultTileOverlap = 64;
constexpr int64_t kUntiledPixelThreshold = 1024LL * 1024LL;

thread_local uint64_t g_moss_vae_pipe_steps = 0;
thread_local uint64_t g_moss_vae_fused_upsample_calls = 0;
thread_local uint64_t g_moss_vae_fused_residual_calls = 0;
thread_local uint64_t g_moss_vae_tiled_decode_calls = 0;

struct VaeTileConfig {
    int tile_size;
    int tile_overlap;
};

int parse_tile_option(const char* name, int fallback) {
    const char* raw = std::getenv(name);
    const std::string_view value = raw ? raw : "";
    if (value.empty()) {
        return fallback;
    }
    int parsed = 0;
    const auto* end = value.data() + value.size();
    const auto [ptr, ec] = std::from_chars(value.data(), end, parsed);
    if (ec != std::errc{} || ptr != end || value.front() == '-') {
        throw std::invalid_argument(std::string("invalid ") + name + " (expected a nonnegative decimal integer)");
    }
    return parsed;
}

VaeTileConfig resolve_moss_vae_tile_config(int64_t out_h, int64_t out_w) {
    // Set the size in output pixels or set it to 0 to force full-image decoding.
    const int tile_size = parse_tile_option("VESPERFORGE_MOSS_VAE_TILE_SIZE",
        out_h * out_w <= kUntiledPixelThreshold ? 0 : kDefaultTileSize);
    if (tile_size == 0) {
        return {0, 0};
    }
    if (tile_size < 32 || tile_size % kSpatialCompression != 0) {
        throw std::invalid_argument("invalid VESPERFORGE_MOSS_VAE_TILE_SIZE (expected 0 or a multiple of 16 at least 32)");
    }

    // Set the overlap in output pixels when tiling is enabled.
    const int default_overlap = tile_size > kDefaultTileOverlap
        ? kDefaultTileOverlap : (tile_size / 2 / kSpatialCompression) * kSpatialCompression;
    const int overlap = parse_tile_option("VESPERFORGE_MOSS_VAE_TILE_OVERLAP", default_overlap);
    if (overlap % kSpatialCompression != 0 || overlap >= tile_size) {
        throw std::invalid_argument("invalid VESPERFORGE_MOSS_VAE_TILE_OVERLAP (expected a multiple of 16 below the tile size)");
    }
    return {tile_size, overlap};
}

// Set VESPERFORGE_MOSS_VAE_FUSED_RESIDUAL=0 to select stock bias and shortcut adds.
bool moss_vae_fused_residual_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const char* value = std::getenv("VESPERFORGE_MOSS_VAE_FUSED_RESIDUAL");
    return !(value && std::string_view(value) == "0");
}

// Set VESPERFORGE_MOSS_VAE_FUSED_UPSAMPLE=0 to select stock repeat upsampling.
bool moss_vae_fused_upsample_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const char* value = std::getenv("VESPERFORGE_MOSS_VAE_FUSED_UPSAMPLE");
    return !(value && std::string_view(value) == "0");
}

// Set VESPERFORGE_MOSS_VAE_PIPE=0 to disable 1-lag pipelined GPU evaluation
// and fall back to per-block synchronous evaluation.
bool moss_vae_pipe_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const char* value = std::getenv("VESPERFORGE_MOSS_VAE_PIPE");
    return !(value && std::string_view(value) == "0");
}

void pipe_stage_step(std::vector<Array>& prev_roots, std::vector<Array> cur) {
    vf::async_eval(cur);
    ++g_moss_vae_pipe_steps;
    if (!prev_roots.empty()) {
        mx::eval(prev_roots);
    }
    prev_roots = std::move(cur);
}

Array conv_no_bias(const Weights& w, const Array& x, const std::string& key) {
    const auto weights = mx::astype(w.get(key + ".weight"), mx::float32);
    const auto kernel = weights.ndim() == 2
        ? mx::reshape(weights, {weights.shape(0), 1, 1, weights.shape(1)})
        : mx::transpose(weights, {0, 2, 3, 1});
    const int padding = kernel.shape(2) / 2;
    return mx::conv2d(x, kernel, {1, 1}, {padding, padding});
}

Array conv(const Weights& w, const Array& x, const std::string& key) {
    return conv_no_bias(w, x, key) + mx::astype(w.get(key + ".bias"), mx::float32);
}

std::vector<Array> group_norm_inputs(const Weights& w, const Array& x, const std::string& key) {
    constexpr int groups = 32;
    const int channels = x.shape(-1);
    if (channels % groups != 0) {
        throw std::invalid_argument("MOSS VAE group norm channels must be divisible by 32");
    }
    const auto grouped = mx::reshape(x, {1, x.shape(1) * x.shape(2), groups, channels / groups});
    const auto mean = mx::mean(grouped, {1, 3}, true);
    // Recompute the centered values in each consumer to avoid storing a full activation.
    static const auto squared_deviation = mx::compile(+[](const std::vector<Array>& inputs) {
        return std::vector<Array>{mx::square(inputs[0] - inputs[1])};
    });
    const auto var = mx::mean(squared_deviation({grouped, mean})[0], {1, 3}, true);
    const mx::Shape affine_shape{1, 1, groups, channels / groups};
    const auto weight = mx::reshape(mx::astype(w.get(key + ".weight"), mx::float32), affine_shape);
    const auto bias = mx::reshape(mx::astype(w.get(key + ".bias"), mx::float32), affine_shape);
    return {grouped, mean, mx::rsqrt(var + 1e-6f), weight, bias};
}

template <bool activate>
Array apply_group_norm(const Weights& w, const Array& x, const std::string& key) {
    static const auto affine = mx::compile(+[](const std::vector<Array>& inputs) {
        const auto y = ((inputs[0] - inputs[1]) * inputs[2]) * inputs[3] + inputs[4];
        if constexpr (activate) {
            return std::vector<Array>{silu(y)};
        }
        return std::vector<Array>{y};
    });
    return mx::reshape(affine(group_norm_inputs(w, x, key))[0], x.shape());
}

Array group_norm(const Weights& w, const Array& x, const std::string& key) {
    return apply_group_norm<false>(w, x, key);
}

Array group_norm_silu(const Weights& w, const Array& x, const std::string& key) {
    return apply_group_norm<true>(w, x, key);
}

Array residual(const Weights& w, const Array& x, const std::string& key, bool diffusers,
               std::vector<Array>* pipe_prev = nullptr) {
    auto y = conv(w, group_norm_silu(w, x, key + ".norm1"), key + ".conv1");
    if (pipe_prev && int64_t{x.shape(1)} * x.shape(2) >= 512LL * 512LL) {
        pipe_stage_step(*pipe_prev, {y});
    }
    const auto shortcut = key + (diffusers ? ".conv_shortcut" : ".nin_shortcut");
    const auto skip = w.has(shortcut + ".weight") ? conv(w, x, shortcut) : x;
    const auto conv2 = key + ".conv2";
    const auto y2 = conv_no_bias(w, group_norm_silu(w, y, key + ".norm2"), conv2);
    return vae_bias_add_shortcut(y2, mx::astype(w.get(conv2 + ".bias"), mx::float32), skip);
}

Array middle_attention(const Weights& w, const Array& x, const std::string& key, bool diffusers) {
    const auto y = group_norm(w, x, key + (diffusers ? ".group_norm" : ".norm"));
    const int d = x.shape(-1);
    const auto pack = [&](const std::string& name) {
        return mx::reshape(conv(w, y, key + "." + name), {x.shape(1) * x.shape(2), 1, d});
    };
    const auto attended = attention_heads(pack(diffusers ? "to_q" : "q"), pack(diffusers ? "to_k" : "k"),
                                          pack(diffusers ? "to_v" : "v"), 1.0f / std::sqrt(static_cast<float>(d)));
    return x + conv(w, mx::reshape(attended, x.shape()), key + (diffusers ? ".to_out.0" : ".proj_out"));
}

Array decode_tile_unclipped(const Weights& w, const Array& latent, std::vector<Array>* pipe_prev) {
    const int h = latent.shape(1);
    const int width = latent.shape(2);
    if (int64_t{h} * width * kSpatialCompression * kSpatialCompression > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("MOSS VAE latent shape exceeds the decoder spatial dimension limit");
    }
    const bool diffusers = !w.has("decoder.post_quant_conv.weight") && w.has("post_quant_conv.weight");
    const std::string dec = !diffusers || w.has("decoder.mid_block.resnets.0.conv1.weight") ? "decoder." : "";
    const auto unnormalized = mx::astype(latent, mx::float32)
        * mx::sqrt(mx::astype(w.get("bn.running_var"), mx::float32) + 1e-4f)
        + mx::astype(w.get("bn.running_mean"), mx::float32);
    const auto packed = mx::reshape(unnormalized, {1, h, width, 32, 2, 2});
    auto x = mx::reshape(mx::transpose(packed, {0, 1, 4, 2, 5, 3}), {1, h * 2, width * 2, 32});
    x = conv(w, x, diffusers ? "post_quant_conv" : "decoder.post_quant_conv");
    x = conv(w, x, dec + "conv_in");
    x = residual(w, x, dec + (diffusers ? "mid_block.resnets.0" : "mid.block_1"), diffusers, pipe_prev);
    x = middle_attention(w, x, dec + (diffusers ? "mid_block.attentions.0" : "mid.attn_1"), diffusers);
    x = residual(w, x, dec + (diffusers ? "mid_block.resnets.1" : "mid.block_2"), diffusers, pipe_prev);
    if (pipe_prev) {
        pipe_stage_step(*pipe_prev, {x});
    } else {
        mx::eval(x);
    }

    for (int stage = 0; stage < 4; ++stage) {
        const auto key = dec + (diffusers ? "up_blocks." + std::to_string(stage) : "up." + std::to_string(3 - stage));
        for (int block = 0; block < 3; ++block) {
            x = residual(w, x, key + (diffusers ? ".resnets." : ".block.") + std::to_string(block),
                         diffusers, pipe_prev);
            if (pipe_prev) {
                pipe_stage_step(*pipe_prev, {x});
            } else {
                mx::eval(x);
            }
        }
        if (stage != 3) {
            x = conv(w, vae_upsample_2x(x),
                     key + (diffusers ? ".upsamplers.0.conv" : ".upsample.conv"));
            if (pipe_prev) {
                pipe_stage_step(*pipe_prev, {x});
            }
        }
    }
    const auto y = group_norm_silu(w, x, dec + (diffusers ? "conv_norm_out" : "norm_out"));
    return (conv(w, y, dec + "conv_out") + 1.0f) / 2.0f;
}

Array slice_nhwc_axis(const Array& a, int axis, int begin, int end) {
    mx::Shape start{0, 0, 0, 0};
    auto stop = a.shape();
    start[axis] = begin;
    stop[axis] = end;
    return mx::slice(a, start, stop);
}

Array blend_nhwc_axis(const Array& a, const Array& b, int blend_extent, int axis) {
    const int ext = std::min({a.shape(axis), b.shape(axis), blend_extent});
    if (ext <= 0) {
        return b;
    }

    std::vector<float> wa(ext), wb(ext);
    for (int k = 0; k < ext; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(ext);
        wa[k] = 1.0f - t;
        wb[k] = t;
    }
    mx::Shape w_shape{1, 1, 1, 1};
    w_shape[axis] = ext;
    const auto slice_a = slice_nhwc_axis(a, axis, a.shape(axis) - ext, a.shape(axis));
    const auto slice_b = slice_nhwc_axis(b, axis, 0, ext);
    const auto blended = slice_a * Array(wa.data(), w_shape, mx::float32)
        + slice_b * Array(wb.data(), w_shape, mx::float32);
    if (ext == b.shape(axis)) {
        return blended;
    }
    return mx::concatenate({blended, slice_nhwc_axis(b, axis, ext, b.shape(axis))}, axis);
}

Array copy_nhwc_axis(const Array& a, int axis, int begin, int end) {
    // Gather into separate storage so the band releases the original tile or row.
    return mx::take(a, mx::arange(begin, end), axis);
}

template <typename DecodeTile>
Array stitch_decoded_tiles(int h_lat, int w_lat, const VaeTileConfig& cfg, const DecodeTile& decode_tile) {
    const int tile_lat = cfg.tile_size / kSpatialCompression;
    const int overlap = cfg.tile_overlap;
    const int stride_lat = tile_lat - overlap / kSpatialCompression;
    const int stride_px = cfg.tile_size - overlap;
    std::optional<Array> prev_bottom;
    std::vector<Array> stitched_rows;
    for (int i = 0; i < h_lat; i += stride_lat) {
        const int i_end = std::min(i + tile_lat, h_lat);
        const bool last_row = i_end == h_lat;
        std::vector<Array> stitched_cols;
        std::optional<Array> prev_right;
        for (int j = 0; j < w_lat; j += stride_lat) {
            const int j_end = std::min(j + tile_lat, w_lat);
            const bool last_col = j_end == w_lat;
            auto tile = decode_tile(i, j, i_end, j_end);
            mx::eval(tile);
            if (prev_right) {
                tile = blend_nhwc_axis(*prev_right, tile, overlap, 2);
            }
            if (last_col) {
                stitched_cols.push_back(std::move(tile));
                break;
            }

            auto kept_col = copy_nhwc_axis(tile, 2, 0, stride_px);
            if (overlap > 0) {
                prev_right = copy_nhwc_axis(tile, 2, tile.shape(2) - overlap, tile.shape(2));
                mx::eval(kept_col, *prev_right);
            } else {
                mx::eval(kept_col);
            }
            stitched_cols.push_back(std::move(kept_col));
        }

        auto full_row = mx::concatenate(stitched_cols, 2);
        mx::eval(full_row);
        stitched_cols.clear();
        prev_right.reset();
        // Blend rows after committing the horizontal ramps so each crossing
        // applies one horizontal and one vertical blend.
        if (prev_bottom) {
            full_row = blend_nhwc_axis(*prev_bottom, full_row, overlap, 1);
        }
        if (last_row) {
            mx::eval(full_row);
            stitched_rows.push_back(std::move(full_row));
            break;
        }
        auto kept_row = copy_nhwc_axis(full_row, 1, 0, stride_px);
        if (overlap > 0) {
            prev_bottom = copy_nhwc_axis(full_row, 1, full_row.shape(1) - overlap, full_row.shape(1));
            mx::eval(kept_row, *prev_bottom);
        } else {
            mx::eval(kept_row);
        }
        stitched_rows.push_back(std::move(kept_row));
    }
    return mx::concatenate(stitched_rows, 1);
}

} // namespace

uint64_t vae_pipe_stage_step_count() noexcept {
    return g_moss_vae_pipe_steps;
}

uint64_t vae_fused_upsample_count() noexcept {
    return g_moss_vae_fused_upsample_calls;
}

uint64_t vae_fused_residual_count() noexcept {
    return g_moss_vae_fused_residual_calls;
}

uint64_t vae_tiled_decode_count() noexcept {
    return g_moss_vae_tiled_decode_calls;
}

Array vae_bias_add_shortcut(const Array& y, const Array& bias, const Array& shortcut) {
    if (moss_vae_fused_residual_enabled() &&
        y.dtype() == mx::float32 && bias.dtype() == mx::float32 && shortcut.dtype() == mx::float32 &&
        y.ndim() == 4 && shortcut.shape() == y.shape() &&
        bias.ndim() == 1 && bias.shape(0) == y.shape(-1)) {
        static const auto compiled = mx::compile(+[](const std::vector<Array>& inputs) {
            return std::vector<Array>{(inputs[0] + inputs[1]) + inputs[2]};
        }, true);
        ++g_moss_vae_fused_residual_calls;
        return compiled({y, bias, shortcut})[0];
    }
    return (y + bias) + shortcut;
}

Array vae_upsample_2x(const Array& x) {
    const auto dt = x.dtype();
    const bool dtype_ok = dt == mx::float32 || dt == mx::bfloat16 || dt == mx::float16;
    if (moss_vae_fused_upsample_enabled() && dtype_ok && x.ndim() == 4 && x.size() >= 8) {
        const int64_t n = x.shape(0);
        const int64_t h = x.shape(1);
        const int64_t w = x.shape(2);
        const int64_t c = x.shape(3);
        const int64_t max_i32 = std::numeric_limits<int32_t>::max();
        if (n > 0 && h > 0 && w > 0 && c > 0 && (c % 4) == 0 &&
            h * 2 <= max_i32 && w * 2 <= max_i32 && n * (h * 2) <= max_i32) {
            static const auto kernel = vf::metal_kernel(
                "vf_moss_vae_upsample2x", {"x"}, {"out"}, R"metal(
                const uint c4 = thread_position_in_grid.x;
                const uint ox = thread_position_in_grid.y;
                const uint n_oy = thread_position_in_grid.z;
                const uint C4 = uint(C) / 4u;
                const uint out_w = uint(W) * 2u;
                const uint out_h = uint(H) * 2u;
                if (c4 >= C4 || ox >= out_w || n_oy >= uint(N) * out_h) return;
                const uint batch = n_oy / out_h;
                const uint oy = n_oy % out_h;
                const size_t src_off = (((size_t(batch) * size_t(H) + size_t(oy >> 1)) * size_t(W)
                    + size_t(ox >> 1)) * size_t(C4) + size_t(c4)) * 4u;
                const size_t dst_off = (((size_t(batch) * size_t(out_h) + size_t(oy)) * size_t(out_w)
                    + size_t(ox)) * size_t(C4) + size_t(c4)) * 4u;
                *(device packed_vec<T, 4>*)(out + dst_off) = *(const device packed_vec<T, 4>*)(x + src_off);
                )metal", "", true);
            const int c4 = static_cast<int>(c / 4);
            const int out_w = static_cast<int>(w * 2);
            const int out_nh = static_cast<int>(n * h * 2);
            const int tg_x = std::min(c4, 64);
            const int tg_y = (out_w >= 4 && tg_x * 4 <= 256) ? 4 : 1;
            ++g_moss_vae_fused_upsample_calls;
            return kernel(
                {x},
                {{static_cast<int>(n), static_cast<int>(h * 2), out_w, static_cast<int>(c)}},
                {dt},
                {c4, out_w, out_nh},
                {tg_x, tg_y, 1},
                {{"T", dt}, {"N", static_cast<int>(n)}, {"H", static_cast<int>(h)},
                 {"W", static_cast<int>(w)}, {"C", static_cast<int>(c)}},
                std::nullopt, false, {})[0];
        }
    }
    return mx::repeat(mx::repeat(x, 2, 1), 2, 2);
}

DecodedImage clip_decoded_image(const Array& unclipped) {
    return {mx::clip(unclipped, Array(0.0f), Array(1.0f)), mx::all(mx::isfinite(unclipped))};
}

DecodedImage decode_image(const Weights& w, const Array& latent) {
    if (latent.ndim() != 4 || latent.shape(0) != 1 || latent.shape(1) <= 0 ||
        latent.shape(2) <= 0 || latent.shape(3) != 128) {
        throw std::invalid_argument("MOSS VAE latent shape must be [1, H, W, 128] with positive H and W");
    }
    const int h_lat = latent.shape(1);
    const int w_lat = latent.shape(2);
    const int64_t out_h = int64_t{h_lat} * kSpatialCompression;
    const int64_t out_w = int64_t{w_lat} * kSpatialCompression;
    constexpr int64_t max_dim = std::numeric_limits<mx::ShapeElem>::max();
    constexpr int64_t bytes_per_pixel = 3 * sizeof(float);
    if (out_h > max_dim || out_w > max_dim ||
        out_h * out_w > std::numeric_limits<int64_t>::max() / bytes_per_pixel) {
        throw std::invalid_argument("MOSS VAE latent shape exceeds the output size limit");
    }
    const auto cfg = resolve_moss_vae_tile_config(out_h, out_w);
    const bool use_pipe = moss_vae_pipe_enabled();
    const auto decode_tile = [&](const Array& input) {
        std::vector<Array> prev_roots;
        auto tile = decode_tile_unclipped(w, input, use_pipe ? &prev_roots : nullptr);
        if (!prev_roots.empty()) {
            mx::eval(prev_roots);
        }
        return tile;
    };
    if (cfg.tile_size == 0 || (out_h <= cfg.tile_size && out_w <= cfg.tile_size)) {
        return clip_decoded_image(decode_tile(latent));
    }

    ++g_moss_vae_tiled_decode_calls;
    const auto stitched = stitch_decoded_tiles(h_lat, w_lat, cfg, [&](int i, int j, int i_end, int j_end) {
        return decode_tile(mx::slice(latent, {0, i, j, 0}, {1, i_end, j_end, 128}));
    });
    return clip_decoded_image(stitched);
}

} // namespace vf::moss
