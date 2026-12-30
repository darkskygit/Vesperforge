// 24-layer 2D ViT-VAE decoder for MiniMax-H3-Image with mandatory 256px
// Round-Robin spatial tiling, SwiGLU FFN, half-dim 2D RoPE and ImageNet
// denormalization.
// Numerical reference: huggingface/diffusers@9e047a04 (Apache-2.0).

#include "h3_vae.hpp"
#include "metal_kernel.hpp"
#include "pinned_fd_reader.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace vf::h3 {

uint64_t vae_pipe_stage_step_count() noexcept;

namespace {

constexpr int kVaePipeChunkLayers = 4;
constexpr int kVaeTileBatch = 5;
std::atomic<uint64_t> g_h3_vae_qk_norm_rope_hits{0};
std::atomic<uint64_t> g_h3_vae_packed_swiglu_hits{0};
std::atomic<uint64_t> g_h3_vae_fused_residual_hits{0};
std::atomic<uint64_t> g_h3_vae_tile_batch_hits{0};

// Set VESPERFORGE_H3_VAE_FUSED=0 to disable fused FP32 H3 VAE Metal kernels.
bool h3_vae_fused_enabled() {
    const char* v = std::getenv("VESPERFORGE_H3_VAE_FUSED");
    return !(v && v[0] == '0' && v[1] == '\0');
}

// Set VESPERFORGE_H3_VAE_FUSED_RESIDUAL=0 to select stock bias, scale, and residual ops.
bool h3_vae_fused_residual_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const char* v = std::getenv("VESPERFORGE_H3_VAE_FUSED_RESIDUAL");
    return !(v && v[0] == '0' && v[1] == '\0');
}

// Set VESPERFORGE_H3_VAE_PIPE_STAGE=0 to disable 4-block 1-lag pipelined GPU
// evaluation in the ViT-VAE decoder and revert to per-layer synchronous eval.
bool h3_vae_pipe_stage_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const char* v = std::getenv("VESPERFORGE_H3_VAE_PIPE_STAGE");
    return !(v && v[0] == '0' && v[1] == '\0');
}

// Set VESPERFORGE_H3_VAE_TILE_BATCH=0 to decode one tile per ViT pass.
bool h3_vae_tile_batch_enabled() {
    if (mx::default_device() != mx::Device::gpu || !mx::metal::is_nax_available()) {
        return false;
    }
    // Without TF32, MLX routes FP32 matmuls through kernels whose K split depends on the row count.
    if (mx::config::get("MLX_ENABLE_TF32", 1) == 0) {
        return false;
    }
    const char* v = std::getenv("VESPERFORGE_H3_VAE_TILE_BATCH");
    return !(v && v[0] == '0' && v[1] == '\0');
}

// True when MLX sums K in the same order for one tile and for a full batch of tiles.
// The NAX matmul splits K into partial sums only when K is large relative to the row and
// column counts, so more rows can change the rounding. In MLX 0.32.5 the partition size
// depends only on K up to 4096. A single row or column uses a different kernel.
bool same_matmul_k_order(int64_t tile_rows, int64_t cols, int64_t k, int batch) {
    const int64_t batch_rows = tile_rows * batch;
    if (tile_rows <= 1 || cols <= 1 || k <= 0 || k > 4096 ||
        std::max(batch_rows, cols) > std::numeric_limits<int>::max()) {
        return false;
    }
    const auto splits_k = [&](int64_t rows) {
        const int64_t side = std::max(rows, cols);
        return k >= 3 * side || (side <= 1024 && k > 2 * side);
    };
    return splits_k(tile_rows) == splits_k(batch_rows);
}

// Number of equally sized tiles per ViT pass. Batching must keep every operator at 0 ULP.
int h3_vae_tile_batch(const Weights& w, const H3VaeConfig& cfg, int latent_channels, int n_spatial,
                      int max_batch) {
    // Fused attention covers 64-dim heads and more than 8 rows. Other shapes use kernels
    // that can change with the batch size.
    const int64_t n_total = static_cast<int64_t>(n_spatial) + cfg.num_registers + 1;
    if (!h3_vae_tile_batch_enabled() || cfg.head_dim != 64 || n_total <= 8) {
        return 1;
    }
    const int64_t d = cfg.hidden_size;
    const int64_t attn = static_cast<int64_t>(cfg.num_heads) * cfg.head_dim;
    const int64_t ffn_inner = d * cfg.ffn_mult;
    const int64_t out_dim = 3 * static_cast<int64_t>(cfg.patch_pixels) * cfg.patch_pixels;
    int64_t proj_in_channels = latent_channels;
    int64_t conv_in_channels = 0;
    const bool has_conv = w.has("post_quant_conv.weight");
    if (has_conv) {
        const auto& conv = w.get("post_quant_conv.weight");
        proj_in_channels = conv.shape(0);
        conv_in_channels = conv.shape(1);
    }
    for (int batch = max_batch; batch > 1; --batch) {
        if ((!has_conv || same_matmul_k_order(n_spatial, proj_in_channels, conv_in_channels, batch)) &&
            same_matmul_k_order(n_spatial, d, proj_in_channels, batch) &&
            same_matmul_k_order(n_total, attn, d, batch) &&
            same_matmul_k_order(n_total, d, attn, batch) &&
            same_matmul_k_order(n_total, 2 * ffn_inner, d, batch) &&
            same_matmul_k_order(n_total, d, ffn_inner, batch) &&
            same_matmul_k_order(n_spatial, out_dim, d, batch)) {
            return batch;
        }
    }
    return 1;
}

thread_local uint64_t g_vae_pipe_stage_steps = 0;

void pipe_stage_step(std::vector<Array>& prev_roots, std::vector<Array> cur) {
    vf::async_eval(cur);
    ++g_vae_pipe_stage_steps;
    if (!prev_roots.empty()) {
        mx::eval(prev_roots);
    }
    prev_roots = std::move(cur);
}

Array silu(const Array& x) {
    return x * mx::sigmoid(x);
}

Array linear_f32_no_bias(const Weights& w, const Array& x, const std::string& prefix) {
    const auto x32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    const auto& wt = w.get(prefix + ".weight");
    const auto wt32 = wt.dtype() == mx::float32 ? wt : mx::astype(wt, mx::float32);
    return mx::matmul(x32, mx::transpose(wt32));
}

Array linear_f32(const Weights& w, const Array& x, const std::string& prefix) {
    auto y = linear_f32_no_bias(w, x, prefix);
    if (w.has(prefix + ".bias")) {
        const auto& b = w.get(prefix + ".bias");
        y = y + (b.dtype() == mx::float32 ? b : mx::astype(b, mx::float32));
    }
    return y;
}

Array apply_post_quant_conv_1x1(const Weights& w, const Array& flat_hw_c) {
    if (!w.has("post_quant_conv.weight")) {
        return flat_hw_c;
    }
    const auto& wt = w.get("post_quant_conv.weight");
    const int out_c = wt.shape(0);
    const int in_c = wt.shape(1);
    const auto wt2d = mx::reshape(wt.dtype() == mx::float32 ? wt : mx::astype(wt, mx::float32), {out_c, in_c});
    auto y = mx::matmul(flat_hw_c, mx::transpose(wt2d));
    if (w.has("post_quant_conv.bias")) {
        const auto& b = w.get("post_quant_conv.bias");
        y = y + (b.dtype() == mx::float32 ? b : mx::astype(b, mx::float32));
    }
    return y;
}

Array apply_partial_2d_rope(const Array& x, const Array& cos, const Array& sin) {
    // x: [N, H, D], cos/sin: [N, 1, rotary_dim / 2]. Rotates leading rotary_dim channels.
    const int n = x.shape(0);
    const int heads = x.shape(1);
    const int dim = x.shape(2);
    const int half_rot = cos.shape(2);
    const int rot_dim = 2 * half_rot;

    const auto x1 = mx::slice(x, {0, 0, 0}, {n, heads, half_rot});
    const auto x2 = mx::slice(x, {0, 0, half_rot}, {n, heads, rot_dim});
    const auto r1 = x1 * cos - x2 * sin;
    const auto r2 = x2 * cos + x1 * sin;
    if (rot_dim == dim) {
        return mx::concatenate({r1, r2}, -1);
    }
    const auto pass = mx::slice(x, {0, 0, rot_dim}, {n, heads, dim});
    return mx::concatenate({r1, r2, pass}, -1);
}

std::vector<std::filesystem::path> collect_vae_shards(const std::filesystem::path& path) {
    if (std::filesystem::is_regular_file(path)) {
        return {path};
    }
    if (!std::filesystem::is_directory(path)) {
        throw std::runtime_error("H3 VAE path does not exist: " + path.string());
    }
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(path)) {
        if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
        throw std::runtime_error("No .safetensors files found in " + path.string());
    }
    return files;
}

// Linear blend along axis (0 = H, 1 = W) matching Diffusers AutoencoderKLMiniMaxH3Image._blend.
Array blend_tiles_axis(const Array& a, const Array& b, int blend_extent, int axis) {
    const int dim_a = a.shape(axis);
    const int dim_b = b.shape(axis);
    const int ext = std::min({dim_a, dim_b, blend_extent});
    if (ext <= 0) {
        return b;
    }

    std::vector<float> wa_host(static_cast<size_t>(ext));
    std::vector<float> wb_host(static_cast<size_t>(ext));
    for (int i = 0; i < ext; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(ext);
        wa_host[static_cast<size_t>(i)] = 1.0f - t;
        wb_host[static_cast<size_t>(i)] = t;
    }
    const mx::Shape w_shape = axis == 0 ? mx::Shape{ext, 1, 1} : mx::Shape{1, ext, 1};
    const Array wa(wa_host.data(), w_shape, mx::float32);
    const Array wb(wb_host.data(), w_shape, mx::float32);

    const int h_a = a.shape(0), w_a = a.shape(1);
    const int h_b = b.shape(0), w_b = b.shape(1);
    Array slice_a(0.0f), slice_b(0.0f);
    if (axis == 0) {
        slice_a = mx::slice(a, {h_a - ext, 0, 0}, {h_a, w_a, 3});
        slice_b = mx::slice(b, {0, 0, 0}, {ext, w_b, 3});
    } else {
        slice_a = mx::slice(a, {0, w_a - ext, 0}, {h_a, w_a, 3});
        slice_b = mx::slice(b, {0, 0, 0}, {h_b, ext, 3});
    }
    const auto blended = slice_a * wa + slice_b * wb;
    if (ext == dim_b) {
        return blended;
    }
    const auto rest = axis == 0
        ? mx::slice(b, {ext, 0, 0}, {h_b, w_b, 3})
        : mx::slice(b, {0, ext, 0}, {h_b, w_b, 3});
    return mx::concatenate({blended, rest}, axis);
}

Array stitch_tiles(const std::vector<std::vector<Array>>& tiles,
                   const std::vector<int>& height_overlaps,
                   const std::vector<int>& width_overlaps) {
    std::vector<Array> result_rows;
    result_rows.reserve(tiles.size());
    for (size_t i = 0; i < tiles.size(); ++i) {
        const auto& row = tiles[i];
        std::vector<Array> result_row;
        result_row.reserve(row.size());
        for (size_t j = 0; j < row.size(); ++j) {
            Array tile = row[j];
            if (i > 0) {
                tile = blend_tiles_axis(tiles[i - 1][j], tile, height_overlaps[i - 1], 0);
            }
            if (j > 0) {
                tile = blend_tiles_axis(row[j - 1], tile, width_overlaps[j - 1], 1);
            }
            const int th = tile.shape(0);
            const int tw = tile.shape(1);
            const int h_end = i + 1 < tiles.size() ? th - height_overlaps[i] : th;
            const int w_end = j + 1 < row.size() ? tw - width_overlaps[j] : tw;
            if (h_end != th || w_end != tw) {
                tile = mx::slice(tile, {0, 0, 0}, {h_end, w_end, 3});
            }
            result_row.push_back(std::move(tile));
        }
        result_rows.push_back(mx::concatenate(result_row, 1));
    }
    return mx::concatenate(result_rows, 0);
}

Array embed_tiles(const Weights& w, const Array& tile_latents, const H3VaeConfig& cfg) {
    const int tiles = tile_latents.shape(0);
    const int c = tile_latents.shape(1);
    const int h_lat = tile_latents.shape(2);
    const int w_lat = tile_latents.shape(3);
    const int n_spatial = h_lat * w_lat;

    if (tiles > 1) {
        g_h3_vae_tile_batch_hits.fetch_add(1, std::memory_order_relaxed);
    }

    // Flatten [T, C, h_lat, w_lat] -> [T * h_lat * w_lat, C], apply post_quant_conv, then proj_in.
    auto flat = mx::reshape(
        mx::transpose(tile_latents, {0, 2, 3, 1}), {tiles * n_spatial, c});
    flat = apply_post_quant_conv_1x1(w, flat);

    const auto spatial_tokens = mx::reshape(
        linear_f32(w, flat, "decoder.proj_in"), {tiles, n_spatial, cfg.hidden_size});

    // Append required num_registers learned register tokens + 1 zero cls token (matching Diffusers).
    const auto reg_tokens = mx::reshape(
        mx::astype(w.get("decoder.register_tokens"), mx::float32),
        {1, cfg.num_registers, cfg.hidden_size});
    const auto cls_token = mx::zeros({1, 1, cfg.hidden_size}, mx::float32);
    const int suffix_tokens = cfg.num_registers + 1;
    const int n_total = n_spatial + suffix_tokens;
    const auto suffix = mx::broadcast_to(
        mx::concatenate({reg_tokens, cls_token}, 1), {tiles, suffix_tokens, cfg.hidden_size});
    return mx::reshape(mx::concatenate({spatial_tokens, suffix}, 1), {tiles * n_total, cfg.hidden_size});
}

Array attend_tiles(const Array& q_proj, const Array& k_proj, const Array& v_proj,
                   const Array& rope_cos, const Array& rope_sin, const H3VaeConfig& cfg,
                   int tiles, int n_total, float attn_scale) {
    const int n_rows = tiles * n_total;
    const auto q = mx::reshape(q_proj, {n_rows, cfg.num_heads, cfg.head_dim});
    const auto k = mx::reshape(k_proj, {n_rows, cfg.num_heads, cfg.head_dim});
    const auto v = mx::reshape(v_proj, {tiles, n_total, cfg.num_heads, cfg.head_dim});

    // Weightless RMSNorm on Q and K (qk_norm_affine=false), partial 2D RoPE, and SDPA pack.
    const auto q_packed = h3_vae_qk_norm_partial_rope_pack(q, rope_cos, rope_sin, cfg.norm_eps, tiles);
    const auto k_packed = h3_vae_qk_norm_partial_rope_pack(k, rope_cos, rope_sin, cfg.norm_eps, tiles);
    const auto v_packed = mx::transpose(v, {0, 2, 1, 3});
    const auto sdpa_out = mx::fast::scaled_dot_product_attention(
        q_packed, k_packed, v_packed, attn_scale, -1, "");
    return mx::reshape(
        mx::transpose(sdpa_out, {0, 2, 1, 3}), {n_rows, cfg.num_heads * cfg.head_dim});
}

Array finish_layer(const Weights& w, const Array& x, const Array& attended,
                   const std::string& blk, const H3VaeConfig& cfg) {
    const int ffn_inner = cfg.hidden_size * cfg.ffn_mult;
    const std::string out_proj = blk + ".attn.to_out.0";
    const std::string scale1_key = blk + ".scale1";
    Array x1(0.0f);
    if (w.has(scale1_key) && w.has(out_proj + ".bias")) {
        const auto mm = linear_f32_no_bias(w, attended, out_proj);
        const auto& b = w.get(out_proj + ".bias");
        const auto b32 = b.dtype() == mx::float32 ? b : mx::astype(b, mx::float32);
        const auto& s1 = w.get(scale1_key);
        const auto s1_32 = s1.dtype() == mx::float32 ? s1 : mx::astype(s1, mx::float32);
        x1 = h3_vae_bias_scale_residual(x, mm, b32, s1_32);
    } else {
        auto attn_out = linear_f32(w, attended, out_proj);
        if (w.has(scale1_key)) {
            attn_out = attn_out * mx::astype(w.get(scale1_key), mx::float32);
        }
        x1 = x + attn_out;
    }

    // Pre-FFN affine RMSNorm + Diffusers SwiGLU ([value, gate] split) + scale2.
    const auto h2 = mx::fast::rms_norm(
        x1, mx::astype(w.get(blk + ".norm2.weight"), mx::float32), cfg.norm_eps);
    const auto uv = linear_f32(w, h2, blk + ".ff.net.0.proj");
    const std::string ff_proj = blk + ".ff.net.2";
    const std::string scale2_key = blk + ".scale2";
    if (w.has(scale2_key) && w.has(ff_proj + ".bias")) {
        const auto mm = linear_f32_no_bias(w, h3_vae_packed_swiglu(uv, ffn_inner), ff_proj);
        const auto& b = w.get(ff_proj + ".bias");
        const auto b32 = b.dtype() == mx::float32 ? b : mx::astype(b, mx::float32);
        const auto& s2 = w.get(scale2_key);
        const auto s2_32 = s2.dtype() == mx::float32 ? s2 : mx::astype(s2, mx::float32);
        return h3_vae_bias_scale_residual(x1, mm, b32, s2_32);
    }
    auto ff_out = linear_f32(w, h3_vae_packed_swiglu(uv, ffn_inner), ff_proj);
    if (w.has(scale2_key)) {
        ff_out = ff_out * mx::astype(w.get(scale2_key), mx::float32);
    }
    return x1 + ff_out;
}

Array project_tiles(const Weights& w, Array x, const H3VaeConfig& cfg,
                    int tiles, int h_lat, int w_lat) {
    const int n_spatial = h_lat * w_lat;
    const int n_total = n_spatial + cfg.num_registers + 1;

    // Required final LayerNorm (decoder.norm_out) -> decoder.proj_out -> drop suffix tokens.
    const auto nw = mx::astype(w.get("decoder.norm_out.weight"), mx::float32);
    if (w.has("decoder.norm_out.bias")) {
        const auto nb = mx::astype(w.get("decoder.norm_out.bias"), mx::float32);
        x = mx::fast::layer_norm(x, nw, nb, cfg.norm_eps);
    } else {
        x = mx::fast::rms_norm(x, nw, cfg.norm_eps);
    }

    const auto spatial_out = mx::reshape(
        mx::slice(mx::reshape(x, {tiles, n_total, cfg.hidden_size}), {0, 0, 0}, {tiles, n_spatial, cfg.hidden_size}),
        {tiles * n_spatial, cfg.hidden_size});
    const auto patches = linear_f32(w, spatial_out, "decoder.proj_out");

    // Unpatchify [T * h_lat * w_lat, 3 * p * p] -> [T, h_lat * p, w_lat * p, 3].
    const int p = cfg.patch_pixels;
    auto img = mx::reshape(patches, {tiles, h_lat, w_lat, 3, p, p});
    img = mx::transpose(img, {0, 1, 4, 2, 5, 3});
    return mx::reshape(img, {tiles, h_lat * p, w_lat * p, 3});
}


Array decode_tiles_impl(const Weights& w, const Array& tile_latents, const H3VaeConfig& cfg,
                        std::vector<Array>* prev_roots) {
    const int tiles = tile_latents.shape(0);
    const int h_lat = tile_latents.shape(2);
    const int w_lat = tile_latents.shape(3);
    const int suffix = cfg.num_registers + 1;
    const int n_total = h_lat * w_lat + suffix;
    auto x = embed_tiles(w, tile_latents, cfg);
    const auto [cos, sin] = build_h3_vae_2d_rope(
        h_lat, w_lat, suffix, cfg.head_dim, cfg.rope_dim_ratio, cfg.rope_theta);
    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    for (int i = 0; i < cfg.num_layers; ++i) {
        {
            const std::string blk = "decoder.transformer_blocks." + std::to_string(i);
            const auto h1 = mx::fast::rms_norm(x, mx::astype(w.get(blk + ".norm1.weight"), mx::float32), cfg.norm_eps);
            const auto q = linear_f32(w, h1, blk + ".attn.to_q");
            const auto k = linear_f32(w, h1, blk + ".attn.to_k");
            const auto v = linear_f32(w, h1, blk + ".attn.to_v");
            x = finish_layer(w, x, attend_tiles(q, k, v, cos, sin, cfg, tiles, n_total, scale), blk, cfg);
        }
        if (prev_roots) {
            if (((i + 1) % kVaePipeChunkLayers) == 0 || i + 1 == cfg.num_layers) {
                pipe_stage_step(*prev_roots, {x});
            }
        } else {
            mx::eval(x);
        }
    }
    return project_tiles(w, x, cfg, tiles, h_lat, w_lat);
}

void promote_weights(const Weights& src, Weights& dst, const std::string& key) {
    if (src.has(key)) {
        dst.tensors.emplace(key, mx::astype(src.get(key), mx::float32));
    }
}

// Visit all groups while each attention projection weight is live. FFN intermediates
// are evaluated one group at a time, with at most one earlier group in flight.
void decode_tile_groups(const Weights& w, std::vector<Array>& groups, const H3VaeConfig& cfg,
                        int h_lat, int w_lat) {
    const int suffix = cfg.num_registers + 1;
    const int n_total = h_lat * w_lat + suffix;
    const auto [cos, sin] = build_h3_vae_2d_rope(
        h_lat, w_lat, suffix, cfg.head_dim, cfg.rope_dim_ratio, cfg.rope_theta);
    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    std::vector<int> tiles;
    for (auto& group : groups) {
        tiles.push_back(group.shape(0));
        group = embed_tiles(w, group, cfg);
    }
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string blk = "decoder.transformer_blocks." + std::to_string(i);
        const auto norm = mx::astype(w.get(blk + ".norm1.weight"), mx::float32);
        std::vector<Array> h1;
        for (const auto& x : groups) {
            h1.push_back(mx::fast::rms_norm(x, norm, cfg.norm_eps));
        }
        const auto project = [&](const std::string& key) {
            Weights fp32;
            promote_weights(w, fp32, key + ".weight");
            promote_weights(w, fp32, key + ".bias");
            std::vector<Array> outputs;
            for (const auto& x : h1) {
                outputs.push_back(linear_f32(fp32, x, key));
            }
            mx::eval(outputs);
            return outputs;
        };
        auto q = project(blk + ".attn.to_q");
        auto k = project(blk + ".attn.to_k");
        auto v = project(blk + ".attn.to_v");
        h1.clear();
        Weights fp32;
        for (const char* key : {".attn.to_out.0", ".ff.net.0.proj", ".ff.net.2"}) {
            promote_weights(w, fp32, blk + key + ".weight");
            promote_weights(w, fp32, blk + key + ".bias");
        }
        for (const char* key : {".scale1", ".scale2", ".norm2.weight"}) {
            promote_weights(w, fp32, blk + key);
        }
        std::vector<Array> prev;
        for (size_t g = 0; g < groups.size(); ++g) {
            auto attended = attend_tiles(q[g], k[g], v[g], cos, sin, cfg, tiles[g], n_total, scale);
            groups[g] = finish_layer(fp32, groups[g], attended, blk, cfg);
            pipe_stage_step(prev, {groups[g]});
        }
        // Drain the final group before dropping this layer's promoted weights.
        mx::eval(prev);
    }
    for (size_t g = 0; g < groups.size(); ++g) {
        groups[g] = project_tiles(w, groups[g], cfg, tiles[g], h_lat, w_lat);
    }
}

} // namespace

uint64_t vae_pipe_stage_step_count() noexcept {
    return g_vae_pipe_stage_steps;
}

uint64_t h3_vae_qk_norm_rope_hits() noexcept {
    return g_h3_vae_qk_norm_rope_hits.load(std::memory_order_relaxed);
}

uint64_t h3_vae_packed_swiglu_hits() noexcept {
    return g_h3_vae_packed_swiglu_hits.load(std::memory_order_relaxed);
}

uint64_t h3_vae_fused_residual_hits() noexcept {
    return g_h3_vae_fused_residual_hits.load(std::memory_order_relaxed);
}

uint64_t h3_vae_tile_batch_hits() noexcept {
    return g_h3_vae_tile_batch_hits.load(std::memory_order_relaxed);
}

Array h3_vae_bias_scale_residual(const Array& x, const Array& mm, const Array& bias, const Array& scale) {
    if (h3_vae_fused_residual_enabled() &&
        x.dtype() == mx::float32 && mm.dtype() == mx::float32 &&
        bias.dtype() == mx::float32 && scale.dtype() == mx::float32 &&
        x.ndim() == 2 && mm.shape() == x.shape() &&
        bias.ndim() == 1 && bias.shape(0) == x.shape(1) &&
        (scale.ndim() == 0 || (scale.ndim() == 1 && scale.shape(0) == x.shape(1)))) {
        static const auto compiled = mx::compile(+[](const std::vector<Array>& inputs) {
            return std::vector<Array>{inputs[0] + (inputs[1] + inputs[2]) * inputs[3]};
        }, true);
        g_h3_vae_fused_residual_hits.fetch_add(1, std::memory_order_relaxed);
        return compiled({x, mm, bias, scale})[0];
    }
    return x + (mm + bias) * scale;
}

Array h3_vae_qk_norm_partial_rope_pack(const Array& x, const Array& cos_t, const Array& sin_t, float eps,
                                       int tiles) {
    if (tiles <= 0 || x.ndim() != 3 || cos_t.ndim() != 3 || cos_t.shape(1) != 1 || sin_t.shape() != cos_t.shape() ||
        static_cast<int64_t>(x.shape(0)) != static_cast<int64_t>(cos_t.shape(0)) * tiles) {
        throw std::invalid_argument("Invalid H3 VAE QK shape, RoPE shape, or tile count");
    }
    const int n = cos_t.shape(0);
    const int heads = x.shape(1);
    const bool grid_safe = heads > 0 &&
        static_cast<int64_t>(heads) * 32LL <= static_cast<int64_t>(std::numeric_limits<int>::max());
    if (h3_vae_fused_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        grid_safe &&
        x.shape(0) > 0 && x.shape(2) == 64 &&
        x.dtype() == mx::float32 &&
        cos_t.shape(2) == 16 &&
        cos_t.dtype() == mx::float32 && sin_t.dtype() == mx::float32 &&
        x.size() >= 8 && cos_t.size() >= 8 && sin_t.size() >= 8) {
        static const auto kernel = vf::metal_kernel(
            "vf_h3_vae_qk_norm_partial_rope_pack_f32",
            {"x", "cos_t", "sin_t", "eps"},
            {"out"},
            R"metal(
            #pragma clang fp contract(off)
            const size_t head = size_t(threadgroup_position_in_grid.x);
            const size_t row = size_t(threadgroup_position_in_grid.y);
            const size_t tile = row / size_t(N);
            const size_t tile_row = row % size_t(N);
            const uint lane = thread_index_in_simdgroup;
            const size_t in_base = (row * size_t(H) + head) * 64ul;
            float4 xv = float4(0.0f);
            float sq = 0.0f;
            if (lane < 16u) {
                xv = *(const device packed_float4*)(x + in_base + size_t(lane) * 4ul);
                sq = metal::fma(xv.x, xv.x, sq);
                sq = metal::fma(xv.y, xv.y, sq);
                sq = metal::fma(xv.z, xv.z, sq);
                sq = metal::fma(xv.w, xv.w, sq);
            }
            const float sum = simd_sum(sq);
            const float inv_rms = metal::precise::rsqrt(sum / 64.0f + eps);

            alignas(16) threadgroup float smem[64];
            if (lane < 16u) {
                const uint col = lane * 4u;
                smem[col + 0u] = xv.x * inv_rms;
                smem[col + 1u] = xv.y * inv_rms;
                smem[col + 2u] = xv.z * inv_rms;
                smem[col + 3u] = xv.w * inv_rms;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (lane < 16u) {
                const size_t out_base = ((tile * size_t(H) + head) * size_t(N) + tile_row) * 64ul;
                const size_t cs_base = tile_row * 16ul;
                const uint col = lane * 4u;
                if (col < 16u) {
                    const float4 x1 = *(const threadgroup float4*)(smem + col);
                    const float4 x2 = *(const threadgroup float4*)(smem + col + 16u);
                    const float4 c = *(const device packed_float4*)(cos_t + cs_base + size_t(col));
                    const float4 s = *(const device packed_float4*)(sin_t + cs_base + size_t(col));
                    *(device packed_float4*)(out + out_base + size_t(col)) = x1 * c - x2 * s;
                } else if (col < 32u) {
                    const uint f = col - 16u;
                    const float4 x1 = *(const threadgroup float4*)(smem + f);
                    const float4 x2 = *(const threadgroup float4*)(smem + col);
                    const float4 c = *(const device packed_float4*)(cos_t + cs_base + size_t(f));
                    const float4 s = *(const device packed_float4*)(sin_t + cs_base + size_t(f));
                    *(device packed_float4*)(out + out_base + size_t(col)) = x2 * c + x1 * s;
                } else {
                    *(device packed_float4*)(out + out_base + size_t(col)) = *(const threadgroup float4*)(smem + col);
                }
            }
            )metal",
            "",
            true,
            false);
        g_h3_vae_qk_norm_rope_hits.fetch_add(1, std::memory_order_relaxed);
        return kernel(
            {x, cos_t, sin_t, Array(eps, mx::float32)},
            {{tiles, heads, n, 64}},
            {mx::float32},
            {heads * 32, tiles * n, 1},
            {32, 1, 1},
            {{"N", n}, {"H", heads}},
            std::nullopt,
            false,
            {})[0];
    }
    const auto normed = mx::fast::rms_norm(x, std::nullopt, eps);
    const auto rot = tiles == 1
        ? apply_partial_2d_rope(normed, cos_t, sin_t)
        : apply_partial_2d_rope(normed, mx::tile(cos_t, {tiles, 1, 1}), mx::tile(sin_t, {tiles, 1, 1}));
    return mx::transpose(mx::reshape(rot, {tiles, n, heads, x.shape(2)}), {0, 2, 1, 3});
}

Array h3_vae_packed_swiglu(const Array& uv, int ffn_inner) {
    if (uv.ndim() != 2 || uv.shape(0) <= 0 || ffn_inner <= 0 ||
        static_cast<int64_t>(uv.shape(1)) != 2LL * static_cast<int64_t>(ffn_inner)) {
        throw std::invalid_argument("Invalid H3 VAE packed SwiGLU input shape or ffn_inner");
    }
    const int n = uv.shape(0);
    if (h3_vae_fused_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        uv.dtype() == mx::float32 &&
        ffn_inner >= 8 && (ffn_inner % 4) == 0 &&
        uv.size() >= 8) {
        const int f4 = ffn_inner / 4;
        const int64_t gx = ((static_cast<int64_t>(f4) + 255LL) / 256LL) * 256LL;
        if (gx <= static_cast<int64_t>(std::numeric_limits<int>::max())) {
            static const auto kernel = vf::metal_kernel(
                "vf_h3_vae_packed_swiglu_f32",
                {"uv"},
                {"out"},
                R"metal(
                #pragma clang fp contract(off)
                const size_t c4 = size_t(thread_position_in_grid.x);
                const size_t row = size_t(thread_position_in_grid.y);
                const size_t col = c4 << 2;
                if (col >= size_t(F) || row >= size_t(N)) return;
                const size_t in_base = row * (size_t(F) * 2ul);
                const float4 val = *(const device packed_float4*)(uv + in_base + col);
                const float4 gate = *(const device packed_float4*)(uv + in_base + size_t(F) + col);
                float4 res;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float g = gate[i];
                    const float y = 1.0f / (1.0f + metal::precise::exp(fabs(g)));
                    const float sig = g < 0.0f ? y : (1.0f - y);
                    res[i] = val[i] * (g * sig);
                }
                *(device packed_float4*)(out + row * size_t(F) + col) = res;
                )metal",
                "",
                true,
                false);
            g_h3_vae_packed_swiglu_hits.fetch_add(1, std::memory_order_relaxed);
            return kernel(
                {uv},
                {{n, ffn_inner}},
                {mx::float32},
                {static_cast<int>(gx), n, 1},
                {256, 1, 1},
                {{"N", n}, {"F", ffn_inner}},
                std::nullopt,
                false,
                {})[0];
        }
    }
    const auto val = mx::slice(uv, {0, 0}, {n, ffn_inner});
    const auto gate = mx::slice(uv, {0, ffn_inner}, {n, 2 * ffn_inner});
    return val * silu(gate);
}

Weights load_h3_vae_weights(const std::filesystem::path& path) {
    Weights raw;
    for (const auto& shard : collect_vae_shards(path)) {
        auto [tensors, metadata] = vf::load_safetensors_nocache(shard, "H3 VAE shard");
        (void)metadata;
        for (auto& [name, tensor] : tensors) {
            // Skip 3D encoder and quant_conv weights during text-to-image decoding.
            if (name.starts_with("encoder.") || name.starts_with("quant_conv.")) {
                continue;
            }
            raw.tensors.emplace(name, std::move(tensor));
        }
    }

    const bool is_comfy_layout =
        raw.has("decoder.x_embedder.weight") ||
        raw.has("decoder.transformer_blocks.0.attn.to_qkv.weight");
    if (!is_comfy_layout) {
        return raw;
    }

    constexpr int kHeadDim = 64;
    Weights weights;
    std::vector<Array> derived;
    auto insert_unique = [&](std::string dst_key, Array value) {
        if (!weights.tensors.emplace(std::move(dst_key), std::move(value)).second) {
            throw std::runtime_error("Duplicate H3 VAE weight key after Comfy remap");
        }
    };

    for (auto& [name, tensor] : raw.tensors) {
        if (name == "decoder.mask_token") {
            continue;
        }
        if (name == "decoder.x_embedder.weight") {
            insert_unique("decoder.proj_in.weight", std::move(tensor));
            continue;
        }
        if (name == "decoder.x_embedder.bias") {
            insert_unique("decoder.proj_in.bias", std::move(tensor));
            continue;
        }

        constexpr std::string_view kBlkPrefix = "decoder.transformer_blocks.";
        if (name.starts_with(kBlkPrefix)) {
            const size_t dot = name.find('.', kBlkPrefix.size());
            if (dot != std::string::npos) {
                const std::string blk = name.substr(0, dot);
                const std::string_view suffix = std::string_view(name).substr(dot + 1);
                if (suffix == "attn.to_qkv.weight" || suffix == "attn.to_qkv.bias") {
                    const bool is_weight = (suffix == "attn.to_qkv.weight");
                    const size_t expected_ndim = is_weight ? 2u : 1u;
                    if (tensor.ndim() != expected_ndim || tensor.shape(0) <= 0 ||
                        (tensor.shape(0) % 3) != 0) {
                        throw std::runtime_error("Invalid Comfy H3 VAE to_qkv shape for " + name);
                    }
                    const int hidden = tensor.shape(0) / 3;
                    if (hidden <= 0 || (hidden % kHeadDim) != 0) {
                        throw std::runtime_error("Comfy H3 VAE to_qkv hidden dim must be a multiple of 64 for " + name);
                    }
                    const int num_heads = hidden / kHeadDim;
                    const std::string tail = is_weight ? ".weight" : ".bias";
                    Array q(0.0f), k(0.0f), v(0.0f);
                    if (is_weight) {
                        const int in_dim = tensor.shape(1);
                        const Array r = mx::reshape(tensor, {num_heads, 3, kHeadDim, in_dim});
                        q = mx::contiguous(mx::reshape(
                            mx::slice(r, {0, 0, 0, 0}, {num_heads, 1, kHeadDim, in_dim}), {hidden, in_dim}));
                        k = mx::contiguous(mx::reshape(
                            mx::slice(r, {0, 1, 0, 0}, {num_heads, 2, kHeadDim, in_dim}), {hidden, in_dim}));
                        v = mx::contiguous(mx::reshape(
                            mx::slice(r, {0, 2, 0, 0}, {num_heads, 3, kHeadDim, in_dim}), {hidden, in_dim}));
                    } else {
                        const Array r = mx::reshape(tensor, {num_heads, 3, kHeadDim});
                        q = mx::contiguous(mx::reshape(
                            mx::slice(r, {0, 0, 0}, {num_heads, 1, kHeadDim}), {hidden}));
                        k = mx::contiguous(mx::reshape(
                            mx::slice(r, {0, 1, 0}, {num_heads, 2, kHeadDim}), {hidden}));
                        v = mx::contiguous(mx::reshape(
                            mx::slice(r, {0, 2, 0}, {num_heads, 3, kHeadDim}), {hidden}));
                    }
                    derived.push_back(q);
                    derived.push_back(k);
                    derived.push_back(v);
                    insert_unique(blk + ".attn.to_q" + tail, std::move(q));
                    insert_unique(blk + ".attn.to_k" + tail, std::move(k));
                    insert_unique(blk + ".attn.to_v" + tail, std::move(v));
                    continue;
                }
                if (suffix == "attn.to_out.weight") {
                    insert_unique(blk + ".attn.to_out.0.weight", std::move(tensor));
                    continue;
                }
                if (suffix == "attn.to_out.bias") {
                    insert_unique(blk + ".attn.to_out.0.bias", std::move(tensor));
                    continue;
                }
                if (suffix == "ff.w1.weight" || suffix == "ff.w1.bias") {
                    const bool is_weight = (suffix == "ff.w1.weight");
                    const size_t expected_ndim = is_weight ? 2u : 1u;
                    if (tensor.ndim() != expected_ndim || tensor.shape(0) <= 0 ||
                        (tensor.shape(0) % 2) != 0) {
                        throw std::runtime_error("Invalid Comfy H3 VAE ff.w1 shape for " + name);
                    }
                    const int half = tensor.shape(0) / 2;
                    Array swapped(0.0f);
                    if (is_weight) {
                        const int cols = tensor.shape(1);
                        const Array gate = mx::slice(tensor, {0, 0}, {half, cols});
                        const Array up = mx::slice(tensor, {half, 0}, {2 * half, cols});
                        swapped = mx::contiguous(mx::concatenate({up, gate}, 0));
                    } else {
                        const Array gate = mx::slice(tensor, {0}, {half});
                        const Array up = mx::slice(tensor, {half}, {2 * half});
                        swapped = mx::contiguous(mx::concatenate({up, gate}, 0));
                    }
                    derived.push_back(swapped);
                    insert_unique(
                        blk + (is_weight ? ".ff.net.0.proj.weight" : ".ff.net.0.proj.bias"),
                        std::move(swapped));
                    continue;
                }
                if (suffix == "ff.w2.weight") {
                    insert_unique(blk + ".ff.net.2.weight", std::move(tensor));
                    continue;
                }
                if (suffix == "ff.w2.bias") {
                    insert_unique(blk + ".ff.net.2.bias", std::move(tensor));
                    continue;
                }
            }
        }
        insert_unique(name, std::move(tensor));
    }

    if (!derived.empty()) {
        mx::eval(derived);
    }
    return weights;
}

std::pair<Array, Array> build_h3_vae_2d_rope(int h_lat, int w_lat, int suffix_tokens,
                                             int head_dim, double rope_dim_ratio,
                                             double theta) {
    const int rotary_dim = static_cast<int>(std::llround(static_cast<double>(head_dim) * rope_dim_ratio));
    if (rotary_dim <= 0 || rotary_dim > head_dim || rotary_dim % 4 != 0) {
        throw std::runtime_error("H3 ViT-VAE rotary_dim must be a positive multiple of 4 <= head_dim");
    }
    const int half_rot = rotary_dim / 2;
    const int freqs = half_rot / 2; // 2 axes (h, w)
    const int n_spatial = h_lat * w_lat;
    const int n_total = n_spatial + suffix_tokens;

    std::vector<double> inv_freq(static_cast<size_t>(freqs));
    for (int m = 0; m < freqs; ++m) {
        const double exponent = static_cast<double>(4 * m) / static_cast<double>(rotary_dim);
        inv_freq[static_cast<size_t>(m)] = 1.0 / std::pow(theta, exponent);
    }

    constexpr double two_pi = 2.0 * std::numbers::pi;
    std::vector<float> cos_host(static_cast<size_t>(n_total * half_rot), 1.0f);
    std::vector<float> sin_host(static_cast<size_t>(n_total * half_rot), 0.0f);

    int idx = 0;
    for (int i = 0; i < h_lat; ++i) {
        const double y = 2.0 * ((static_cast<double>(i) + 0.5) / static_cast<double>(h_lat)) - 1.0;
        for (int j = 0; j < w_lat; ++j) {
            const double x = 2.0 * ((static_cast<double>(j) + 0.5) / static_cast<double>(w_lat)) - 1.0;
            const size_t base = static_cast<size_t>(idx * half_rot);
            for (int m = 0; m < freqs; ++m) {
                const double ay = two_pi * y * inv_freq[static_cast<size_t>(m)];
                const double ax = two_pi * x * inv_freq[static_cast<size_t>(m)];
                cos_host[base + m] = static_cast<float>(std::cos(ay));
                sin_host[base + m] = static_cast<float>(std::sin(ay));
                cos_host[base + freqs + m] = static_cast<float>(std::cos(ax));
                sin_host[base + freqs + m] = static_cast<float>(std::sin(ax));
            }
            ++idx;
        }
    }
    // Suffix tokens [n_spatial .. n_total) keep (0, 0) positions -> cos=1, sin=0.
    return {
        Array(cos_host.data(), {n_total, 1, half_rot}, mx::float32),
        Array(sin_host.data(), {n_total, 1, half_rot}, mx::float32),
    };
}

H3TilePlan h3_vae_split_tiles(int length_px, int tile_px, int min_overlap_px, int patch_pixels) {
    if (length_px <= 0 || tile_px <= 0 || min_overlap_px < 0 || min_overlap_px >= tile_px ||
        patch_pixels <= 0) {
        throw std::runtime_error("Invalid H3 VAE tiling geometry");
    }
    if (tile_px >= length_px) {
        return H3TilePlan{{0}, {length_px}, {}};
    }

    int num_tiles = (length_px + tile_px - 1) / tile_px;
    while (tile_px * num_tiles - min_overlap_px * (num_tiles - 1) - length_px < 0) {
        ++num_tiles;
    }

    std::vector<int> overlaps(static_cast<size_t>(num_tiles - 1), min_overlap_px);
    int overlap_sum = min_overlap_px * (num_tiles - 1);
    const int remaining = tile_px * num_tiles - overlap_sum - length_px;
    const int steps = remaining / patch_pixels;
    for (int i = 0; i < steps; ++i) {
        overlaps[static_cast<size_t>(i % (num_tiles - 1))] += patch_pixels;
    }

    std::vector<int> starts;
    starts.reserve(static_cast<size_t>(num_tiles));
    starts.push_back(0);
    for (int i = 0; i < num_tiles - 1; ++i) {
        starts.push_back(starts.back() + tile_px - overlaps[static_cast<size_t>(i)]);
    }
    return H3TilePlan{std::move(starts), std::vector<int>(static_cast<size_t>(num_tiles), tile_px),
                      std::move(overlaps)};
}

Array h3_imagenet_denormalize(const Array& raw_hwc,
                              std::array<float, 3> mean,
                              std::array<float, 3> std) {
    const auto x = raw_hwc.dtype() == mx::float32 ? raw_hwc : mx::astype(raw_hwc, mx::float32);
    const Array m(mean.data(), {1, 1, 3}, mx::float32);
    const Array s(std.data(), {1, 1, 3}, mx::float32);
    return mx::clip(x * s + m, Array(0.0f), Array(1.0f));
}

Array h3_vae_decode_tile(const Weights& w, const Array& tile_latent, const H3VaeConfig& cfg) {
    if (tile_latent.ndim() != 4 || tile_latent.shape(0) != 1) {
        throw std::invalid_argument("H3 VAE tile latent must have shape [1, C, H, W]");
    }
    if (h3_vae_pipe_stage_enabled()) {
        std::vector<Array> prev_roots;
        auto img = decode_tiles_impl(w, tile_latent, cfg, &prev_roots);
        if (!prev_roots.empty()) {
            mx::eval(prev_roots);
        }
        return mx::squeeze(img, 0);
    }
    return mx::squeeze(decode_tiles_impl(w, tile_latent, cfg, nullptr), 0);
}

Array h3_vae_decode(const Weights& w, const Array& latent, const H3VaeConfig& cfg) {
    auto z = latent.dtype() == mx::float32 ? latent : mx::astype(latent, mx::float32);
    const int c = z.shape(1);
    const int lat_h = z.shape(2);
    const int lat_w = z.shape(3);

    // 24-channel latents_mean / latents_std denormalization (from config.json or weights).
    if (c == 24) {
        const Array std_arr = w.has("latents_std")
            ? mx::reshape(mx::astype(w.get("latents_std"), mx::float32), {1, c, 1, 1})
            : Array(cfg.latents_std.data(), {1, 24, 1, 1}, mx::float32);
        const Array mean_arr = w.has("latents_mean")
            ? mx::reshape(mx::astype(w.get("latents_mean"), mx::float32), {1, c, 1, 1})
            : Array(cfg.latents_mean.data(), {1, 24, 1, 1}, mx::float32);
        z = z * std_arr + mean_arr;
    }

    const int p = cfg.patch_pixels;
    const int out_h = lat_h * p;
    const int out_w = lat_w * p;
    const auto y_plan = h3_vae_split_tiles(out_h, cfg.tile_px, cfg.overlap_px, p);
    const auto x_plan = h3_vae_split_tiles(out_w, cfg.tile_px, cfg.overlap_px, p);

    if (y_plan.starts.size() == 1 && x_plan.starts.size() == 1) {
        const auto raw = h3_vae_decode_tile(w, z, cfg);
        return h3_imagenet_denormalize(raw, cfg.imagenet_mean, cfg.imagenet_std);
    }

    // Every tile has the same shape. Decode them in row-major order, several per ViT pass.
    std::vector<Array> tile_latents;
    tile_latents.reserve(y_plan.starts.size() * x_plan.starts.size());
    const int tile_h = y_plan.lengths[0] / p;
    const int tile_w = x_plan.lengths[0] / p;
    for (const int y_px : y_plan.starts) {
        for (const int x_px : x_plan.starts) {
            const int y0 = y_px / p;
            const int x0 = x_px / p;
            tile_latents.push_back(mx::slice(z, {0, 0, y0, x0}, {1, c, y0 + tile_h, x0 + tile_w}));
        }
    }

    const bool pipe_stage = h3_vae_pipe_stage_enabled();
    // Keep the per-layer synchronous control at its original temporary memory budget.
    const int max_batch = pipe_stage ? kVaeTileBatch : 4;
    const auto batch = static_cast<size_t>(h3_vae_tile_batch(w, cfg, c, tile_h * tile_w, max_batch));
    const auto group_latents = [&](size_t first, size_t last) {
        return last - first == 1
            ? tile_latents[first]
            : mx::concatenate(std::vector<Array>(tile_latents.begin() + static_cast<std::ptrdiff_t>(first),
                                                 tile_latents.begin() + static_cast<std::ptrdiff_t>(last)), 0);
    };
    std::vector<std::vector<Array>> rows(y_plan.starts.size());
    const auto append_tiles = [&](const Array& decoded, size_t first, size_t last) {
        for (size_t i = first; i < last; ++i) {
            const int t = static_cast<int>(i - first);
            rows[i / x_plan.starts.size()].push_back(mx::squeeze(
                mx::slice(decoded, {t, 0, 0, 0}, {t + 1, tile_h * p, tile_w * p, 3}), 0));
        }
    };
    if (batch > 1 && tile_latents.size() > batch && pipe_stage) {
        std::vector<Array> groups;
        for (size_t first = 0; first < tile_latents.size(); first += batch) {
            groups.push_back(group_latents(first, std::min(first + batch, tile_latents.size())));
        }
        decode_tile_groups(w, groups, cfg, tile_h, tile_w);
        for (size_t first = 0; first < tile_latents.size(); first += batch) {
            append_tiles(groups[first / batch], first, std::min(first + batch, tile_latents.size()));
        }
    } else {
        std::vector<Array> prev_roots;
        for (size_t first = 0; first < tile_latents.size(); first += batch) {
            const size_t last = std::min(first + batch, tile_latents.size());
            const auto decoded = decode_tiles_impl(w, group_latents(first, last), cfg,
                                                   pipe_stage ? &prev_roots : nullptr);
            if (!pipe_stage) {
                mx::eval(decoded);
            }
            append_tiles(decoded, first, last);
        }
        if (!prev_roots.empty()) {
            mx::eval(prev_roots);
        }
    }

    const auto stitched = stitch_tiles(rows, y_plan.overlaps, x_plan.overlaps);
    return h3_imagenet_denormalize(stitched, cfg.imagenet_mean, cfg.imagenet_std);
}

} // namespace vf::h3
