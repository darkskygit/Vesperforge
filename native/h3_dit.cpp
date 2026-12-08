// 50-layer single-stream DiT backbone for MiniMax-H3-Image.
// Numerical reference: huggingface/diffusers@9e047a04 (Apache-2.0) and
// sgl-project/sglang@4c7038ea (Apache-2.0, AdaLN precomputation cache).

#include "h3_dit.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string_view>

namespace vf::h3 {
namespace {

Array silu(const Array& x) {
    return x * mx::sigmoid(x);
}

Array affine_rms(const Weights& w, const Array& x, const std::string& prefix, float eps) {
    return mx::fast::rms_norm(x, w.get(prefix + ".weight"), eps);
}

Array linear_bias_fp32(const Weights& w, const Array& x, const std::string& prefix) {
    const auto x32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    const auto& wt = w.get(prefix + ".weight");
    const auto wt32 = wt.dtype() == mx::float32 ? wt : mx::astype(wt, mx::float32);
    auto y = mx::matmul(x32, mx::transpose(wt32));
    if (w.has(prefix + ".bias")) {
        const auto& b = w.get(prefix + ".bias");
        y = y + (b.dtype() == mx::float32 ? b : mx::astype(b, mx::float32));
    }
    return y;
}

Array linear_with_optional_bias(const Weights& w, const Array& x, const std::string& prefix) {
    auto y = w.linear(x, prefix);
    if (w.has(prefix + ".bias")) {
        const auto& b = w.get(prefix + ".bias");
        y = y + (b.dtype() == y.dtype() ? b : mx::astype(b, y.dtype()));
    }
    return y;
}

std::string block_prefix(int index) {
    return "transformer_blocks." + std::to_string(index);
}

std::string refiner_block_prefix(int index) {
    return "token_refiner.refiner_blocks." + std::to_string(index);
}

Array sdpa_bidirectional(const Array& q, const Array& k, const Array& v, float scale) {
    // q/k/v: [N, H, D_h] -> [1, H, N, D_h], never materializing [H, N, N].
    const auto pack = [](const Array& a) {
        return mx::transpose(mx::expand_dims(a, 0), {0, 2, 1, 3});
    };
    const auto y = mx::fast::scaled_dot_product_attention(pack(q), pack(k), pack(v), scale, -1, "");
    return mx::reshape(mx::transpose(y, {0, 2, 1, 3}), {q.shape(0), q.shape(1) * q.shape(2)});
}

// Diffusers SwiGLU FFN: ff.net.0.proj is [value, gate], bias=False.
Array swiglu_ffn(const Weights& w, const Array& x, const std::string& ff_prefix, int ffn_size) {
    const auto uv = w.linear(x, ff_prefix + ".net.0.proj");
    const int rows = uv.shape(0);
    const auto value = mx::slice(uv, {0, 0}, {rows, ffn_size});
    const auto gate = mx::slice(uv, {0, ffn_size}, {rows, 2 * ffn_size});
    return w.linear(value * silu(gate), ff_prefix + ".net.2");
}

Array block_attention(const Weights& w, const Array& x, const std::string& attn_prefix,
                      const H3RopeTable* rope, const H3DitConfig& cfg) {
    const int n = x.shape(0);
    auto q = mx::reshape(w.linear(x, attn_prefix + ".to_q"), {n, cfg.num_heads, cfg.head_dim});
    auto k = mx::reshape(w.linear(x, attn_prefix + ".to_k"), {n, cfg.num_heads, cfg.head_dim});
    const auto v = mx::reshape(w.linear(x, attn_prefix + ".to_v"), {n, cfg.num_heads, cfg.head_dim});

    q = mx::fast::rms_norm(q, w.get(attn_prefix + ".norm_q.weight"), cfg.rms_eps);
    k = mx::fast::rms_norm(k, w.get(attn_prefix + ".norm_k.weight"), cfg.rms_eps);

    if (rope) {
        q = apply_h3_partial_rope(q, *rope, cfg);
        k = apply_h3_partial_rope(k, *rope, cfg);
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    const auto attended = sdpa_bidirectional(q, k, v, scale);
    return w.linear(attended, attn_prefix + ".to_out.0");
}

Array patchify_latent(const Array& latent, int patch_size) {
    // latent: [1, C, H_lat, W_lat] -> [H_p * W_p, C * p * p]
    const int c = latent.shape(1);
    const int h_lat = latent.shape(2);
    const int w_lat = latent.shape(3);
    if (h_lat % patch_size != 0 || w_lat % patch_size != 0) {
        throw std::runtime_error("Latent dimensions must be divisible by patch_size");
    }
    const int hp = h_lat / patch_size;
    const int wp = w_lat / patch_size;
    auto x = mx::reshape(latent, {c, hp, patch_size, wp, patch_size});
    x = mx::transpose(x, {1, 3, 0, 2, 4});
    return mx::reshape(x, {hp * wp, c * patch_size * patch_size});
}

Array unpatchify_latent(const Array& tokens, int c, int lat_h, int lat_w, int patch_size) {
    // tokens: [H_p * W_p, C * p * p] -> [1, C, lat_h, lat_w]
    const int hp = lat_h / patch_size;
    const int wp = lat_w / patch_size;
    auto x = mx::reshape(tokens, {hp, wp, c, patch_size, patch_size});
    x = mx::transpose(x, {2, 0, 3, 1, 4});
    return mx::reshape(x, {1, c, lat_h, lat_w});
}

std::vector<std::filesystem::path> collect_shards(const std::filesystem::path& path) {
    if (std::filesystem::is_regular_file(path)) {
        return {path};
    }
    if (!std::filesystem::is_directory(path)) {
        throw std::runtime_error("H3 DiT path does not exist: " + path.string());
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

} // namespace

int H3AdalnTable::find_timestep(float t) const {
    for (size_t i = 0; i < timesteps.size(); ++i) {
        if (std::fabs(timesteps[i] - t) <= 1e-6f) {
            return static_cast<int>(i);
        }
    }
    throw std::runtime_error("Timestep not found in precomputed H3AdalnTable");
}

Weights load_h3_dit_weights(const std::filesystem::path& path) {
    Weights weights;
    for (const auto& shard : collect_shards(path)) {
        auto [tensors, metadata] = mx::load_safetensors(shard.string());
        (void)metadata;
        for (auto& [name, tensor] : tensors) {
            // Keep BF16 and FP32 weights verbatim without FP32 precasting.
            weights.tensors.emplace(name, std::move(tensor));
        }
    }
    return weights;
}

Array h3_timestep_sinusoidal(const std::vector<float>& timesteps, int freq_dim) {
    if (timesteps.empty() || freq_dim <= 0 || freq_dim % 2 != 0) {
        throw std::runtime_error("Invalid timesteps or time_freq_dim");
    }
    const int half = freq_dim / 2;
    const int u = static_cast<int>(timesteps.size());
    std::vector<float> out(static_cast<size_t>(u * freq_dim));
    for (int i = 0; i < u; ++i) {
        const double t = static_cast<double>(timesteps[static_cast<size_t>(i)]);
        for (int k = 0; k < half; ++k) {
            const double omega = std::pow(10000.0, -static_cast<double>(k) / static_cast<double>(half));
            const double angle = t * omega;
            // cos first, sin second (flip_sin_to_cos=True, downscale_freq_shift=0).
            out[static_cast<size_t>(i * freq_dim + k)] = static_cast<float>(std::cos(angle));
            out[static_cast<size_t>(i * freq_dim + half + k)] = static_cast<float>(std::sin(angle));
        }
    }
    return Array(out.data(), {u, freq_dim}, mx::float32);
}

Array h3_time_embed(const Weights& w, const std::vector<float>& timesteps, const H3DitConfig& cfg) {
    const auto sinu = h3_timestep_sinusoidal(timesteps, cfg.time_freq_dim);
    const auto h = silu(linear_bias_fp32(w, sinu, "time_embedder.linear_1"));
    return linear_bias_fp32(w, h, "time_embedder.linear_2");
}

H3AdalnTable precompute_h3_adaln(Weights& w, const std::vector<float>& unique_timesteps,
                                 const H3DitConfig& cfg, bool unload_projections) {
    H3AdalnTable table;
    table.timesteps = unique_timesteps;
    const int u = static_cast<int>(unique_timesteps.size());
    const auto emb = h3_time_embed(w, unique_timesteps, cfg);
    const auto silu_emb = mx::astype(silu(emb), mx::bfloat16);

    table.blocks.reserve(static_cast<size_t>(cfg.num_layers));
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string prefix = block_prefix(i) + ".adaln_proj.linear";
        auto mod = linear_with_optional_bias(w, silu_emb, prefix);
        mod = mx::reshape(mod, {u, 3, 6, cfg.hidden_size});
        mx::eval(mod);
        table.blocks.push_back(std::move(mod));
        if (unload_projections) {
            w.tensors.erase(prefix + ".weight");
            w.tensors.erase(prefix + ".bias");
        }
    }

    const std::string norm_out_prefix = "norm_out.linear";
    auto norm_mod = linear_with_optional_bias(w, silu_emb, norm_out_prefix);
    norm_mod = mx::reshape(norm_mod, {u, 2, cfg.hidden_size});
    mx::eval(norm_mod);
    table.norm_out = std::move(norm_mod);
    if (unload_projections) {
        w.tensors.erase(norm_out_prefix + ".weight");
        w.tensors.erase(norm_out_prefix + ".bias");
        mx::clear_cache();
    }
    return table;
}

H3RopeTable build_h3_mm_rope(int text_len, int lat_h, int lat_w, const H3DitConfig& cfg) {
    if (lat_h % cfg.patch_size != 0 || lat_w % cfg.patch_size != 0) {
        throw std::runtime_error("Latent dimensions must be divisible by patch_size");
    }
    const int hp = lat_h / cfg.patch_size;
    const int wp = lat_w / cfg.patch_size;
    const int n_img = hp * wp;
    const int total = text_len + n_img;
    const int f = cfg.rope_axes_freqs;
    const int half_rot = 3 * f;

    const double area = std::sqrt(static_cast<double>(lat_h) * static_cast<double>(lat_w));
    const double r_h = static_cast<double>(lat_h) / area;
    const double r_w = static_cast<double>(lat_w) / area;
    const double o_h = (1.0 - r_h) * 0.5;
    const double o_w = (1.0 - r_w) * 0.5;

    std::vector<double> ys(static_cast<size_t>(hp));
    std::vector<double> xs(static_cast<size_t>(wp));
    for (int i = 0; i < hp; ++i) {
        ys[static_cast<size_t>(i)] = 32.0 * (o_h + (static_cast<double>(i) / static_cast<double>(hp)) * r_h);
    }
    for (int j = 0; j < wp; ++j) {
        xs[static_cast<size_t>(j)] = 32.0 * (o_w + (static_cast<double>(j) / static_cast<double>(wp)) * r_w);
    }

    std::vector<double> inv_freq(static_cast<size_t>(f));
    for (int m = 0; m < f; ++m) {
        inv_freq[static_cast<size_t>(m)] = std::pow(
            cfg.rope_theta, -static_cast<double>(m) / static_cast<double>(f));
    }

    std::vector<float> cos_host(static_cast<size_t>(total * half_rot));
    std::vector<float> sin_host(static_cast<size_t>(total * half_rot));
    auto fill_row = [&](int row, double pt, double ph, double pw) {
        const size_t base = static_cast<size_t>(row * half_rot);
        for (int m = 0; m < f; ++m) {
            const double at = pt * inv_freq[static_cast<size_t>(m)];
            const double ah = ph * inv_freq[static_cast<size_t>(m)];
            const double aw = pw * inv_freq[static_cast<size_t>(m)];
            cos_host[base + m] = static_cast<float>(std::cos(at));
            sin_host[base + m] = static_cast<float>(std::sin(at));
            cos_host[base + f + m] = static_cast<float>(std::cos(ah));
            sin_host[base + f + m] = static_cast<float>(std::sin(ah));
            cos_host[base + 2 * f + m] = static_cast<float>(std::cos(aw));
            sin_host[base + 2 * f + m] = static_cast<float>(std::sin(aw));
        }
    };

    for (int k = 0; k < text_len; ++k) {
        fill_row(k, static_cast<double>(k), 0.0, 0.0);
    }
    int idx = text_len;
    for (int i = 0; i < hp; ++i) {
        for (int j = 0; j < wp; ++j) {
            fill_row(idx++, static_cast<double>(text_len), ys[static_cast<size_t>(i)], xs[static_cast<size_t>(j)]);
        }
    }

    return H3RopeTable{
        .cos = Array(cos_host.data(), {total, 1, half_rot}, mx::float32),
        .sin = Array(sin_host.data(), {total, 1, half_rot}, mx::float32),
    };
}

Array apply_h3_partial_rope(const Array& x, const H3RopeTable& rope, const H3DitConfig& cfg) {
    const int n = x.shape(0);
    const int heads = x.shape(1);
    const int dim = x.shape(2);
    const int half_rot = 3 * cfg.rope_axes_freqs;
    const int rot_dim = 2 * half_rot;
    if (rot_dim > dim) {
        throw std::runtime_error("Partial RoPE dimension exceeds head_dim");
    }

    const auto x1 = mx::astype(mx::slice(x, {0, 0, 0}, {n, heads, half_rot}), mx::float32);
    const auto x2 = mx::astype(mx::slice(x, {0, 0, half_rot}, {n, heads, rot_dim}), mx::float32);
    const auto r1 = mx::astype(x1 * rope.cos - x2 * rope.sin, x.dtype());
    const auto r2 = mx::astype(x2 * rope.cos + x1 * rope.sin, x.dtype());
    if (rot_dim == dim) {
        return mx::concatenate({r1, r2}, -1);
    }
    const auto pass = mx::slice(x, {0, 0, rot_dim}, {n, heads, dim});
    return mx::concatenate({r1, r2, pass}, -1);
}

Array run_h3_token_refiner(const Weights& w, const Array& prompt_embeds, const H3DitConfig& cfg) {
    auto x = linear_with_optional_bias(w, mx::astype(prompt_embeds, mx::bfloat16), "context_embedder");
    for (int i = 0; i < cfg.num_refiner_layers; ++i) {
        const std::string blk = refiner_block_prefix(i);
        const auto h1 = affine_rms(w, x, blk + ".norm1", cfg.rms_eps);
        x = x + block_attention(w, h1, blk + ".attn", nullptr, cfg);
        const auto h2 = affine_rms(w, x, blk + ".norm2", cfg.rms_eps);
        x = x + swiglu_ffn(w, h2, blk + ".ff", cfg.ffn_size);
        mx::eval(x);
    }
    x = affine_rms(w, x, "token_refiner.final_norm", cfg.rms_eps);
    mx::eval(x);
    return x;
}

Array h3_dit_forward_step(const Weights& w, const Array& latent, const Array& refined_text,
                          const H3RopeTable& rope, float t_img, float t_text, int step_index,
                          const H3AdalnTable* adaln_table, const H3DitConfig& cfg) {
    const int lat_c = latent.shape(1);
    const int lat_h = latent.shape(2);
    const int lat_w = latent.shape(3);
    const int n_txt = refined_text.shape(0);

    // FP32 proj_in + bias, then enter the BF16 single-stream trunk.
    const auto patches = patchify_latent(latent, cfg.patch_size);
    const auto img_tokens = mx::astype(linear_bias_fp32(w, patches, "proj_in"), mx::bfloat16);
    const int n_img = img_tokens.shape(0);
    auto x = mx::concatenate({mx::astype(refined_text, mx::bfloat16), img_tokens}, 0);

    // Prepare online SiLU(time_embed) only when no precomputed table is passed.
    std::optional<Array> online_silu_emb;
    int u_img = 0;
    int u_txt = 0;
    if (adaln_table) {
        u_img = adaln_table->find_timestep(t_img);
        u_txt = adaln_table->find_timestep(t_text);
    } else {
        std::vector<float> ts = {t_img};
        u_img = 0;
        if (std::fabs(t_text - t_img) <= 1e-6f) {
            u_txt = 0;
        } else {
            ts.push_back(t_text);
            u_txt = 1;
        }
        online_silu_emb = mx::astype(silu(h3_time_embed(w, ts, cfg)), mx::bfloat16);
    }

    auto slice_mod = [&](const Array& mod_u36d, int u_idx, int g_idx, int chunk) {
        auto s = mx::reshape(
            mx::slice(mod_u36d, {u_idx, g_idx, chunk, 0},
                      {u_idx + 1, g_idx + 1, chunk + 1, cfg.hidden_size}),
            {1, cfg.hidden_size});
        return s.dtype() == mx::bfloat16 ? s : mx::astype(s, mx::bfloat16);
    };

    auto apply_mod = [&](const Array& h, const Array& mod_u36d, int beta_c, int gamma_c) {
        const auto h_txt = mx::slice(h, {0, 0}, {n_txt, cfg.hidden_size});
        const auto h_img = mx::slice(h, {n_txt, 0}, {n_txt + n_img, cfg.hidden_size});
        const auto b_txt = slice_mod(mod_u36d, u_txt, 1, beta_c);
        const auto g_txt = slice_mod(mod_u36d, u_txt, 1, gamma_c);
        const auto b_img = slice_mod(mod_u36d, u_img, 0, beta_c);
        const auto g_img = slice_mod(mod_u36d, u_img, 0, gamma_c);
        const auto one = mx::astype(Array(1.0f), mx::bfloat16);
        const auto out_txt = h_txt * (one + g_txt) + b_txt;
        const auto out_img = h_img * (one + g_img) + b_img;
        return mx::concatenate({out_txt, out_img}, 0);
    };

    auto apply_gate = [&](const Array& delta, const Array& mod_u36d, int alpha_c) {
        const auto d_txt = mx::slice(delta, {0, 0}, {n_txt, cfg.hidden_size});
        const auto d_img = mx::slice(delta, {n_txt, 0}, {n_txt + n_img, cfg.hidden_size});
        const auto a_txt = slice_mod(mod_u36d, u_txt, 1, alpha_c);
        const auto a_img = slice_mod(mod_u36d, u_img, 0, alpha_c);
        return mx::concatenate({a_txt * d_txt, a_img * d_img}, 0);
    };

    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string blk = block_prefix(i);
        Array mod_u36d = adaln_table
            ? adaln_table->blocks[static_cast<size_t>(i)]
            : mx::reshape(linear_with_optional_bias(w, *online_silu_emb, blk + ".adaln_proj.linear"),
                          {online_silu_emb->shape(0), 3, 6, cfg.hidden_size});

        const auto h1 = apply_mod(affine_rms(w, x, blk + ".norm1", cfg.rms_eps), mod_u36d, 0, 1);
        const auto attn_out = block_attention(w, h1, blk + ".attn", &rope, cfg);
        x = x + apply_gate(attn_out, mod_u36d, 2);

        const auto h2 = apply_mod(affine_rms(w, x, blk + ".norm2", cfg.rms_eps), mod_u36d, 3, 4);
        const auto ffn_out = swiglu_ffn(w, h2, blk + ".ff", cfg.ffn_size);
        x = x + apply_gate(ffn_out, mod_u36d, 5);
        mx::eval(x);
    }

    // Read out image tokens through affine norm_out.norm + (shift, scale) -> FP32 PDD head.
    const auto x_img = mx::slice(x, {n_txt, 0}, {n_txt + n_img, cfg.hidden_size});
    const Array norm_mod = adaln_table
        ? adaln_table->norm_out
        : mx::reshape(linear_with_optional_bias(w, *online_silu_emb, "norm_out.linear"),
                      {online_silu_emb->shape(0), 2, cfg.hidden_size});
    const auto shift = mx::reshape(
        mx::slice(norm_mod, {u_img, 0, 0}, {u_img + 1, 1, cfg.hidden_size}), {1, cfg.hidden_size});
    const auto scale = mx::reshape(
        mx::slice(norm_mod, {u_img, 1, 0}, {u_img + 1, 2, cfg.hidden_size}), {1, cfg.hidden_size});
    const auto normed_img = affine_rms(w, x_img, "norm_out.norm", cfg.rms_eps)
        * (mx::astype(Array(1.0f), mx::bfloat16) + scale) + shift;

    if (step_index < 0 || step_index >= cfg.num_pdd_heads) {
        throw std::runtime_error("H3 PDD step_index out of range for pdd_proj_out heads");
    }
    const std::string head_prefix = "pdd_proj_out." + std::to_string(step_index);
    const auto vel_tokens = linear_bias_fp32(w, normed_img, head_prefix);
    return unpatchify_latent(vel_tokens, lat_c, lat_h, lat_w, cfg.patch_size);
}

} // namespace vf::h3
