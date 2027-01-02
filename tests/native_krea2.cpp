// Synthetic parity suite for the Krea 2 (Raw and Turbo) engine.
//
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_krea2.cpp \
//     native/krea2.cpp native/image_projection.cpp native/image_text_encoder.cpp \
//     native/image_vae_qwen16.cpp -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" \
//     -lmlx -lobjc -framework Foundation -framework Metal -framework Accelerate \
//     -framework CoreFoundation -framework CoreGraphics -framework ImageIO \
//     -o target/native_krea2
//   target/native_krea2

#include "krea2.hpp"
#include "image_text_encoder.hpp"
#include "image_vae_qwen16.hpp"
#include "metal41_nax.hpp"
#include "stream_sync.hpp"

#include <mlx/primitives.h>

#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace vf::krea2 {
Array swiglu_fused(const Array& gate_raw, const Array& up);
Array adaln_mod_cast_fused(const Array& norm_f32,
                           const Array& gain_f32,
                           const Array& shift_f32,
                           mx::Dtype trunk_dtype);
Array gated_residual_fused(const Array& x,
                           const Array& proj_out,
                           const Array& gate_f32,
                           mx::Dtype trunk_dtype);
Array attn_sig_gate_fused(const Array& attn_flat, const Array& gate_raw);
Array rms_adaln_cast_fused(const Array& x,
                           const Array& norm_weight_f32,
                           const Array& gain_f32,
                           const Array& shift_f32,
                           float eps,
                           mx::Dtype trunk_dtype);
std::pair<Array, Array> gated_residual_rms_adaln_cast_fused(const Array& x,
                                                            const Array& proj_out,
                                                            const Array& gate_f32,
                                                            const Array& norm_weight_f32,
                                                            const Array& gain_f32,
                                                            const Array& shift_f32,
                                                            float eps,
                                                            mx::Dtype trunk_dtype);
uint64_t rms_adaln_cast_fused_hit_count() noexcept;
uint64_t gated_residual_rms_adaln_cast_fused_hit_count() noexcept;
void set_rms_adaln_wide_qualified_override_for_test(std::optional<bool> value) noexcept;
uint64_t dit_pipe_stage_step_count() noexcept;
Array step_mod_6d_fused(const Array& temb_mod_6d, const Array& mod_lin_f32);
uint64_t krea2_step_mod_6d_dispatch_count() noexcept;
uint64_t krea2_resident_mod_norm_cache_hit_count() noexcept;
void clear_krea2_resident_mod_norm_cache() noexcept;
uint64_t krea2_stream_block_materialization_count() noexcept;
Array zero_center_rms_norm(const Array& x, const Array& weight, float eps);
vf::image_proj::RotatedQuantActivation krea2_swiglu_rotate_quantize_h256(
    const Array& gate, const Array& up, mx::Dtype out_dtype);
vf::image_proj::RotatedQuantActivation krea2_rms_adaln_rotate_quantize_h256(
    const Array& x,
    const Array& weight,
    const Array& gain,
    const Array& shift,
    float eps,
    const Array& modulated);
vf::image_proj::RotatedQuantActivation krea2_zero_center_rms_rotate_quantize_h256(
    const Array& x,
    const Array& scale_w,
    float eps,
    const Array& x_orig);
uint64_t krea2_swiglu_h256_nr8_dispatch_count() noexcept;
uint64_t krea2_rms_adaln_h256_nr8_dispatch_count() noexcept;
uint64_t krea2_zero_center_rms_h256_nr8_dispatch_count() noexcept;

} // namespace vf::krea2

namespace {

using namespace vf;
using namespace vf::krea2;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    } else {
        std::printf("PASS %s\n", what);
    }
}

bool bit_equal_f32(const Array& a, const Array& b) {
    if (a.shape() != b.shape()) {
        return false;
    }
    const auto ac = mx::contiguous(mx::astype(a, mx::float32));
    const auto bc = mx::contiguous(mx::astype(b, mx::float32));
    mx::eval(ac, bc);
    return std::memcmp(ac.data<float>(), bc.data<float>(), ac.size() * sizeof(float)) == 0;
}

float max_abs_diff_f32(const Array& a, const Array& b) {
    const auto diff = mx::abs(mx::astype(a, mx::float32) - mx::astype(b, mx::float32));
    const auto m = mx::max(diff);
    mx::eval(m);
    return m.item<float>();
}

Array synth_f32(mx::Shape shape, uint32_t& seed, float scale = 0.06f) {
    return mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed++));
}

Array synth_typed(mx::Shape shape, uint32_t& seed, mx::Dtype dt, float scale = 0.06f) {
    const auto a = synth_f32(std::move(shape), seed, scale);
    return dt == mx::float32 ? a : mx::astype(a, dt);
}

Array synth_zero_norm(int dim, uint32_t& seed, mx::Dtype dt) {
    const auto a = synth_f32({dim}, seed, 0.08f);
    return dt == mx::float32 ? a : mx::astype(a, dt);
}

void add_int8_convrot(std::unordered_map<std::string, Array>& m,
                      const std::string& prefix,
                      int n,
                      int k,
                      uint32_t& seed) {
    const auto raw = mx::random::normal({n, k}, mx::float32, 0.0f, 32.0f, mx::random::key(seed++));
    const auto q = mx::astype(mx::clip(mx::round(raw), Array(-127.0f), Array(127.0f)), mx::int8);
    const auto sc = mx::abs(mx::random::normal({n, 1}, mx::float32, 0.015f, 0.004f, mx::random::key(seed++))) +
                    0.002f;
    static constexpr char kComfyJson[] =
        "{\"format\": \"int8_tensorwise\", \"convrot\": true, \"convrot_groupsize\": 256}";
    std::vector<uint8_t> meta(std::begin(kComfyJson), std::end(kComfyJson) - 1);
    m.emplace(prefix + ".weight", q);
    m.emplace(prefix + ".weight_scale", sc);
    m.emplace(prefix + ".comfy_quant", Array(meta.data(), {static_cast<int>(meta.size())}, mx::uint8));
}

DitConfig make_synth_dit_cfg() {
    DitConfig cfg{};
    cfg.num_layers = 2;
    cfg.hidden_size = 512;
    cfg.num_heads = 4;
    cfg.num_kv_heads = 1; // 4Q:1KV GQA
    cfg.head_dim = 128;
    cfg.ffn_size = 512;
    cfg.text_hidden_size = 256;
    cfg.text_fusion_num_heads = 2;
    cfg.text_fusion_num_kv_heads = 2;
    cfg.text_fusion_head_dim = 128;
    cfg.text_fusion_ffn_size = 256;
    cfg.num_layerwise_blocks = 2;
    cfg.num_refiner_blocks = 2;
    cfg.num_taps = 12;
    cfg.timestep_embed_dim = 256;
    cfg.latent_channels = 16;
    cfg.patch_h = 2;
    cfg.patch_w = 2;
    cfg.norm_eps = 1e-5f;
    cfg.rope_theta = 1000.0;
    cfg.rope_axes_dim = {32, 48, 48};
    return cfg;
}

std::unordered_map<std::string, Array> build_krea2_single_file(const DitConfig& cfg,
                                                              const std::string& root_prefix,
                                                              mx::Dtype trunk_dt,
                                                              mx::Dtype boundary_dt,
                                                              bool quantize_blocks,
                                                              uint32_t seed_base) {
    std::unordered_map<std::string, Array> m;
    uint32_t s = seed_base;
    const int d = cfg.hidden_size;
    const int qd = cfg.num_heads * cfg.head_dim;
    const int kvd = cfg.num_kv_heads * cfg.head_dim;
    const int ff = cfg.ffn_size;
    const int td = cfg.text_hidden_size;
    const int tf_qd = cfg.text_fusion_num_heads * cfg.text_fusion_head_dim;
    const int tf_kvd = cfg.text_fusion_num_kv_heads * cfg.text_fusion_head_dim;
    const int tf_ff = cfg.text_fusion_ffn_size;
    const int pdim = cfg.latent_channels * cfg.patch_h * cfg.patch_w;

    auto add_lin = [&](const std::string& p, int n, int k, mx::Dtype dt, bool bias, bool i8) {
        if (i8) {
            add_int8_convrot(m, root_prefix + p, n, k, s);
        } else {
            m.emplace(root_prefix + p + ".weight", synth_typed({n, k}, s, dt));
        }
        if (bias) {
            m.emplace(root_prefix + p + ".bias", synth_typed({n}, s, dt, 0.02f));
        }
    };

    add_lin("first", d, pdim, boundary_dt, true, false);
    add_lin("tmlp.0", d, cfg.timestep_embed_dim, boundary_dt, true, false);
    add_lin("tmlp.2", d, d, boundary_dt, true, false);
    add_lin("tproj.1", 6 * d, d, boundary_dt, true, false);
    m.emplace(root_prefix + "txtmlp.0.scale", synth_zero_norm(td, s, mx::float32));
    add_lin("txtmlp.1", d, td, boundary_dt, true, false);
    add_lin("txtmlp.3", d, d, boundary_dt, true, false);
    m.emplace(root_prefix + "last.norm.scale", synth_zero_norm(d, s, mx::float32));
    m.emplace(root_prefix + "last.modulation.lin", synth_typed({2, d}, s, mx::float32, 0.04f));
    add_lin("last.linear", pdim, d, boundary_dt, true, false);

    auto add_tf_blocks = [&](const std::string& group, int count) {
        for (int i = 0; i < count; ++i) {
            const std::string p = group + "." + std::to_string(i);
            m.emplace(root_prefix + p + ".prenorm.scale", synth_zero_norm(td, s, mx::float32));
            m.emplace(root_prefix + p + ".postnorm.scale", synth_zero_norm(td, s, mx::float32));
            m.emplace(root_prefix + p + ".attn.qknorm.qnorm.scale", synth_zero_norm(cfg.text_fusion_head_dim, s, mx::float32));
            m.emplace(root_prefix + p + ".attn.qknorm.knorm.scale", synth_zero_norm(cfg.text_fusion_head_dim, s, mx::float32));
            add_lin(p + ".attn.wq", tf_qd, td, trunk_dt, false, false);
            add_lin(p + ".attn.wk", tf_kvd, td, trunk_dt, false, false);
            add_lin(p + ".attn.wv", tf_kvd, td, trunk_dt, false, false);
            add_lin(p + ".attn.gate", tf_qd, td, trunk_dt, false, false);
            add_lin(p + ".attn.wo", td, tf_qd, trunk_dt, false, false);
            add_lin(p + ".mlp.gate", tf_ff, td, trunk_dt, false, false);
            add_lin(p + ".mlp.up", tf_ff, td, trunk_dt, false, false);
            add_lin(p + ".mlp.down", td, tf_ff, trunk_dt, false, false);
        }
    };
    add_tf_blocks("txtfusion.layerwise_blocks", cfg.num_layerwise_blocks);
    m.emplace(root_prefix + "txtfusion.projector.weight", synth_typed({1, cfg.num_taps}, s, boundary_dt, 0.2f));
    add_tf_blocks("txtfusion.refiner_blocks", cfg.num_refiner_blocks);

    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string p = "blocks." + std::to_string(i);
        m.emplace(root_prefix + p + ".prenorm.scale", synth_zero_norm(d, s, mx::float32));
        m.emplace(root_prefix + p + ".postnorm.scale", synth_zero_norm(d, s, mx::float32));
        m.emplace(root_prefix + p + ".attn.qknorm.qnorm.scale", synth_zero_norm(cfg.head_dim, s, mx::float32));
        m.emplace(root_prefix + p + ".attn.qknorm.knorm.scale", synth_zero_norm(cfg.head_dim, s, mx::float32));
        m.emplace(root_prefix + p + ".mod.lin", synth_typed({6 * d}, s, mx::float32, 0.04f));
        add_lin(p + ".attn.wq", qd, d, trunk_dt, false, quantize_blocks);
        add_lin(p + ".attn.wk", kvd, d, trunk_dt, false, quantize_blocks);
        add_lin(p + ".attn.wv", kvd, d, trunk_dt, false, quantize_blocks);
        add_lin(p + ".attn.gate", qd, d, trunk_dt, false, quantize_blocks);
        add_lin(p + ".attn.wo", d, qd, trunk_dt, false, quantize_blocks);
        add_lin(p + ".mlp.gate", ff, d, trunk_dt, false, quantize_blocks);
        add_lin(p + ".mlp.up", ff, d, trunk_dt, false, quantize_blocks);
        add_lin(p + ".mlp.down", d, ff, trunk_dt, false, quantize_blocks);
    }
    return m;
}

std::unordered_map<std::string, Array> remap_single_to_diffusers(
    const std::unordered_map<std::string, Array>& single,
    const std::string& strip_prefix,
    const DitConfig& cfg) {
    std::unordered_map<std::string, Array> d;
    auto mv = [&](const std::string& src, const std::string& dst) {
        d.emplace(dst, single.at(strip_prefix + src));
    };
    mv("first.weight", "img_in.weight");
    mv("first.bias", "img_in.bias");
    mv("tmlp.0.weight", "time_embed.linear_1.weight");
    mv("tmlp.0.bias", "time_embed.linear_1.bias");
    mv("tmlp.2.weight", "time_embed.linear_2.weight");
    mv("tmlp.2.bias", "time_embed.linear_2.bias");
    mv("tproj.1.weight", "time_mod_proj.weight");
    mv("tproj.1.bias", "time_mod_proj.bias");
    mv("txtmlp.0.scale", "txt_in.norm.weight");
    mv("txtmlp.1.weight", "txt_in.linear_1.weight");
    mv("txtmlp.1.bias", "txt_in.linear_1.bias");
    mv("txtmlp.3.weight", "txt_in.linear_2.weight");
    mv("txtmlp.3.bias", "txt_in.linear_2.bias");
    mv("last.norm.scale", "final_layer.norm.weight");
    mv("last.modulation.lin", "final_layer.scale_shift_table");
    mv("last.linear.weight", "final_layer.linear.weight");
    mv("last.linear.bias", "final_layer.linear.bias");
    mv("txtfusion.projector.weight", "text_fusion.projector.weight");

    auto mv_block_common = [&](const std::string& s_blk, const std::string& d_blk) {
        mv(s_blk + ".prenorm.scale", d_blk + ".norm1.weight");
        mv(s_blk + ".postnorm.scale", d_blk + ".norm2.weight");
        mv(s_blk + ".attn.qknorm.qnorm.scale", d_blk + ".attn.norm_q.weight");
        mv(s_blk + ".attn.qknorm.knorm.scale", d_blk + ".attn.norm_k.weight");
        mv(s_blk + ".attn.wq.weight", d_blk + ".attn.to_q.weight");
        mv(s_blk + ".attn.wk.weight", d_blk + ".attn.to_k.weight");
        mv(s_blk + ".attn.wv.weight", d_blk + ".attn.to_v.weight");
        mv(s_blk + ".attn.gate.weight", d_blk + ".attn.to_gate.weight");
        mv(s_blk + ".attn.wo.weight", d_blk + ".attn.to_out.0.weight");
        mv(s_blk + ".mlp.gate.weight", d_blk + ".ff.gate.weight");
        mv(s_blk + ".mlp.up.weight", d_blk + ".ff.up.weight");
        mv(s_blk + ".mlp.down.weight", d_blk + ".ff.down.weight");
    };
    for (int i = 0; i < cfg.num_layerwise_blocks; ++i) {
        mv_block_common("txtfusion.layerwise_blocks." + std::to_string(i),
                        "text_fusion.layerwise_blocks." + std::to_string(i));
    }
    for (int i = 0; i < cfg.num_refiner_blocks; ++i) {
        mv_block_common("txtfusion.refiner_blocks." + std::to_string(i),
                        "text_fusion.refiner_blocks." + std::to_string(i));
    }
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string sb = "blocks." + std::to_string(i);
        const std::string db = "transformer_blocks." + std::to_string(i);
        mv_block_common(sb, db);
        d.emplace(db + ".scale_shift_table", mx::reshape(single.at(strip_prefix + sb + ".mod.lin"), {6, cfg.hidden_size}));
    }
    return d;
}

void test_qwen3vl_preset_and_config_json() {
    const auto preset = krea2_qwen3vl_config();
    check(preset.num_layers == 35 && preset.hidden_size == 2560 && preset.num_heads == 32 &&
              preset.num_kv_heads == 8 && preset.head_dim == 128 && preset.ffn_size == 9728 &&
              preset.rope_theta == 5000000.0f &&
              preset.mrope_section == std::array<int, 3>{24, 20, 20} && !preset.apply_final_norm,
          "qwen3vl_4b_builtin_preset_rope_theta_5m");

    const auto dir = std::filesystem::temp_directory_path() /
        ("vf_krea2_qcfg_" + std::to_string(static_cast<long>(getpid())));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream out(dir / "config.json");
        out << R"({"text_config": {"num_hidden_layers": 36, "hidden_size": 2560, "intermediate_size": 9728, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "rope_theta": 5000000, "rms_norm_eps": 1e-6, "rope_scaling": {"mrope_section": [24, 20, 20]}}})";
    }
    const auto parsed = krea2_qwen3vl_config(dir);
    check(parsed.rope_theta == 5000000.0f && parsed.num_layers == 35 && !parsed.apply_final_norm,
          "qwen3vl_4b_config_json_override");

    {
        std::ofstream out(dir / "config.json");
        out << R"({"text_config": {"num_hidden_layers": 28}})";
    }
    bool threw = false;
    try {
        (void)krea2_qwen3vl_config(dir);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    std::filesystem::remove_all(dir);
    check(threw, "qwen3vl_config_rejects_fewer_than_35_layers");
}

void test_diffusers_vs_single_file_0_ulp() {
    const DitConfig cfg = make_synth_dit_cfg();
    auto raw_single = build_krea2_single_file(cfg, "model.diffusion_model.", mx::float32, mx::float32, false, 100);
    auto raw_diff = remap_single_to_diffusers(raw_single, "model.diffusion_model.", cfg);

    Weights w_single, w_diff;
    DitConfig c_single{}, c_diff{};
    normalize_krea2_tensors(raw_single, w_single, &c_single);
    normalize_krea2_tensors(raw_diff, w_diff, &c_diff);
    check(c_single.num_layers == 2 && c_single.num_heads == 4 && c_single.num_kv_heads == 1 &&
              c_diff.num_layers == 2 && c_diff.num_heads == 4 && c_diff.num_kv_heads == 1,
          "diffusers_and_single_file_infer_4q_1kv_gqa");

    uint32_t seed = 500;
    const Array taps = synth_f32({5, cfg.num_taps, cfg.text_hidden_size}, seed, 0.2f);
    const Array txt_s = run_text_fusion_and_txt_in(w_single, taps, c_single);
    const Array txt_d = run_text_fusion_and_txt_in(w_diff, taps, c_diff);
    check(bit_equal_f32(txt_s, txt_d), "diffusers_vs_single_file_textfusion_0_ulp");

    // Verify Diffusers transformer/config.json uses packed in_channels/out_channels = 16 * 2 * 2 = 64
    const auto cfg_dir = std::filesystem::temp_directory_path() /
        ("vf_krea2_dcfg_" + std::to_string(static_cast<long>(getpid())));
    std::filesystem::remove_all(cfg_dir);
    std::filesystem::create_directories(cfg_dir);
    mx::save_safetensors((cfg_dir / "diffusion_pytorch_model.safetensors").string(), raw_diff);
    {
        std::ofstream out(cfg_dir / "config.json");
        out << R"({"num_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 1, "attention_head_dim": 128, "in_channels": 64, "out_channels": 64, "rope_theta": 1000, "axes_dims_rope": [32, 48, 48]})";
    }
    DitConfig loaded_cfg{};
    (void)load_krea2_dit_weights(cfg_dir, loaded_cfg);
    check(loaded_cfg.latent_channels == 16 && loaded_cfg.num_layers == 2 &&
              loaded_cfg.rope_axes_dim == std::array<int, 3>{32, 48, 48},
          "diffusers_config_json_packed_channels_64_accepted");
    {
        std::ofstream out(cfg_dir / "config.json");
        out << R"({"num_layers": 2, "in_channels": 16, "out_channels": 16})";
    }
    bool bad_channels_threw = false;
    try {
        (void)load_krea2_dit_weights(cfg_dir, loaded_cfg);
    } catch (const std::runtime_error&) {
        bad_channels_threw = true;
    }
    std::filesystem::remove_all(cfg_dir);
    check(bad_channels_threw, "diffusers_config_json_unpacked_channels_16_rejected");

    const Array lat = synth_f32({1, 16, 4, 6}, seed, 0.3f);
    const auto rope = build_3d_interleaved_rope(2, 3, c_single);
    const Array vel_s = dit_forward_step(w_single, lat, txt_s, rope, 0.75f, c_single);
    const Array vel_d = dit_forward_step(w_diff, lat, txt_d, rope, 0.75f, c_diff);
    check(bit_equal_f32(vel_s, vel_d), "diffusers_vs_single_file_dit_0_ulp");

    raw_single.emplace("model.diffusion_model.unknown_tensor.weight", synth_f32({4, 4}, seed));
    bool rejected = false;
    try {
        Weights bad;
        normalize_krea2_tensors(raw_single, bad, nullptr);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    check(rejected, "krea2_unknown_key_fail_closed");
}

void test_compact_vs_padded_masked_vlm_textfusion_dit_0_ulp() {
    // End-to-end FP32 verification: compact [prefix(3) + user(4) + suffix(2)] = 9
    // vs padded [prefix(3) + user(4) + pad(5, mask=0) + suffix(2)] = 14 across VLM -> TextFusion -> DiT.
    const vf::image_text::Qwen3TextConfig qcfg{
        .num_layers = 2,
        .hidden_size = 256,
        .num_heads = 4,
        .num_kv_heads = 2,
        .head_dim = 64,
        .ffn_size = 512,
        .rms_eps = 1e-6f,
        .rope_theta = 5000000.0f,
        .mrope_section = {16, 8, 8},
        .apply_final_norm = false,
    };
    uint32_t seed = 800;
    std::unordered_map<std::string, Array> qmap;
    const std::string qroot = "language_model.";
    qmap.emplace(qroot + "embed_tokens.weight", synth_f32({32, qcfg.hidden_size}, seed, 0.1f));
    for (int i = 0; i < qcfg.num_layers; ++i) {
        const std::string l = qroot + "layers." + std::to_string(i);
        qmap.emplace(l + ".input_layernorm.weight", 1.0f + synth_f32({qcfg.hidden_size}, seed, 0.05f));
        qmap.emplace(l + ".self_attn.q_proj.weight", synth_f32({qcfg.num_heads * qcfg.head_dim, qcfg.hidden_size}, seed));
        qmap.emplace(l + ".self_attn.k_proj.weight", synth_f32({qcfg.num_kv_heads * qcfg.head_dim, qcfg.hidden_size}, seed));
        qmap.emplace(l + ".self_attn.v_proj.weight", synth_f32({qcfg.num_kv_heads * qcfg.head_dim, qcfg.hidden_size}, seed));
        qmap.emplace(l + ".self_attn.o_proj.weight", synth_f32({qcfg.hidden_size, qcfg.num_heads * qcfg.head_dim}, seed));
        qmap.emplace(l + ".self_attn.q_norm.weight", 1.0f + synth_f32({qcfg.head_dim}, seed, 0.05f));
        qmap.emplace(l + ".self_attn.k_norm.weight", 1.0f + synth_f32({qcfg.head_dim}, seed, 0.05f));
        qmap.emplace(l + ".post_attention_layernorm.weight", 1.0f + synth_f32({qcfg.hidden_size}, seed, 0.05f));
        qmap.emplace(l + ".mlp.gate_proj.weight", synth_f32({qcfg.ffn_size, qcfg.hidden_size}, seed));
        qmap.emplace(l + ".mlp.up_proj.weight", synth_f32({qcfg.ffn_size, qcfg.hidden_size}, seed));
        qmap.emplace(l + ".mlp.down_proj.weight", synth_f32({qcfg.hidden_size, qcfg.ffn_size}, seed));
    }
    Weights qw;
    qw.tensors = std::move(qmap);

    DitConfig dcfg = make_synth_dit_cfg();
    dcfg.num_taps = 2; // taps {1, 2} from the 2-layer Qwen3-VL
    auto dmap = build_krea2_single_file(dcfg, "", mx::float32, mx::float32, false, 1100);
    Weights dw;
    normalize_krea2_tensors(dmap, dw, &dcfg);

    // Compact path: 3 prefix + 4 user + 2 suffix = 9 tokens
    const std::vector<uint32_t> compact_ids = {1, 2, 3, 10, 11, 12, 13, 20, 21};
    const int n_compact = static_cast<int>(compact_ids.size());
    const int prefix_drop = 3;
    const auto p_c = mx::arange(n_compact, mx::int32);
    const auto pos_c = mx::stack({p_c, p_c, p_c}, 1);
    const std::vector<int> tap_idx = {1, 2};
    auto taps_c_vec = vf::image_text::encode_qwen3_taps(qw, compact_ids, pos_c, tap_idx, qcfg);
    for (auto& t : taps_c_vec) {
        t = mx::slice(t, {prefix_drop, 0}, {n_compact, qcfg.hidden_size});
    }
    const Array vlm_c = mx::stack(taps_c_vec, 1); // [6, 2, 256]
    const Array txt_c = run_text_fusion_and_txt_in(dw, vlm_c, dcfg);
    const Array lat = synth_f32({1, 16, 4, 4}, seed, 0.25f);
    const auto rope = build_3d_interleaved_rope(2, 2, dcfg);
    const Array vel_c = dit_forward_step(dw, lat, txt_c, rope, 0.65f, dcfg);

    // Padded masked reference: [3 prefix | 4 user | 5 pad (id=0, mask=0) | 2 suffix] = 14 tokens
    const std::vector<uint32_t> pad_ids = {1, 2, 3, 10, 11, 12, 13, 0, 0, 0, 0, 0, 20, 21};
    const std::vector<int> mask = {1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1};
    const std::vector<int32_t> pos_1d = {0, 1, 2, 3, 4, 5, 6, 6, 6, 6, 6, 6, 7, 8};
    const int n_pad = static_cast<int>(pad_ids.size());
    const Array p_p(pos_1d.data(), {n_pad}, mx::int32);
    const Array pos_p = mx::stack({p_p, p_p, p_p}, 1);

    // Build [n_pad, n_pad] causal + mask additive float32 attention mask for VLM
    std::vector<float> vlm_mask_buf(static_cast<size_t>(n_pad * n_pad), 0.0f);
    for (int q_i = 0; q_i < n_pad; ++q_i) {
        for (int k_i = 0; k_i < n_pad; ++k_i) {
            if (k_i > q_i || mask[static_cast<size_t>(k_i)] == 0) {
                vlm_mask_buf[static_cast<size_t>(q_i * n_pad + k_i)] =
                    -std::numeric_limits<float>::infinity();
            }
        }
    }
    const Array vlm_mask(vlm_mask_buf.data(), {1, 1, n_pad, n_pad}, mx::float32);
    const auto pack = [](const Array& a) { return mx::transpose(mx::expand_dims(a, 0), {0, 2, 1, 3}); };

    Array x_vlm = qw.embedding(Array(pad_ids.data(), {n_pad}, mx::uint32), qroot + "embed_tokens");
    std::vector<Array> taps_p_vec;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(qcfg.head_dim));
    for (int i = 0; i < qcfg.num_layers; ++i) {
        const std::string l = qroot + "layers." + std::to_string(i);
        const auto h = mx::fast::rms_norm(x_vlm, qw.get(l + ".input_layernorm.weight"), qcfg.rms_eps);
        const std::string a = l + ".self_attn";
        auto q = mx::reshape(qw.linear(h, a + ".q_proj"), {n_pad, qcfg.num_heads, qcfg.head_dim});
        auto k = mx::reshape(qw.linear(h, a + ".k_proj"), {n_pad, qcfg.num_kv_heads, qcfg.head_dim});
        const auto v = mx::reshape(qw.linear(h, a + ".v_proj"), {n_pad, qcfg.num_kv_heads, qcfg.head_dim});
        q = vf::image_text::apply_interleaved_mrope(
            mx::fast::rms_norm(q, qw.get(a + ".q_norm.weight"), qcfg.rms_eps),
            pos_p, qcfg.mrope_section, qcfg.rope_theta);
        k = vf::image_text::apply_interleaved_mrope(
            mx::fast::rms_norm(k, qw.get(a + ".k_norm.weight"), qcfg.rms_eps),
            pos_p, qcfg.mrope_section, qcfg.rope_theta);
        const auto att = mx::fast::scaled_dot_product_attention(
            pack(q), pack(k), pack(v), q_scale, -1, "", vlm_mask, std::nullopt);
        x_vlm = x_vlm + qw.linear(mx::reshape(mx::transpose(att, {0, 2, 1, 3}),
                                              {n_pad, qcfg.num_heads * qcfg.head_dim}),
                                  a + ".o_proj");
        const auto h2 = mx::fast::rms_norm(x_vlm, qw.get(l + ".post_attention_layernorm.weight"), qcfg.rms_eps);
        const auto g = qw.linear(h2, l + ".mlp.gate_proj");
        const auto u = qw.linear(h2, l + ".mlp.up_proj");
        x_vlm = x_vlm + qw.linear((g * mx::sigmoid(g)) * u, l + ".mlp.down_proj");
        mx::eval(x_vlm);
        taps_p_vec.push_back(mx::slice(x_vlm, {prefix_drop, 0}, {n_pad, qcfg.hidden_size}));
    }
    const Array vlm_p_full = mx::stack(taps_p_vec, 1); // [11, 2, 256]

    // Compare VLM valid rows (indices 0,1,2,3, 9,10 after prefix drop)
    const Array valid_rows({0, 1, 2, 3, 9, 10}, {6}, mx::int32);
    const Array vlm_p_valid = mx::take(vlm_p_full, valid_rows, 0);
    const float vlm_diff = max_abs_diff_f32(vlm_c, vlm_p_valid);
    check(vlm_diff <= 1e-5f, "compact_vs_padded_vlm_taps_parity");

    // Run padded TextFusion with refiner key mask on pad positions (indices 4..8 after prefix drop)
    const int n_txt_p = n_pad - prefix_drop; // 11
    std::vector<float> ref_key_mask_buf(static_cast<size_t>(n_txt_p), 0.0f);
    for (int i = 4; i < 9; ++i) {
        ref_key_mask_buf[static_cast<size_t>(i)] = -std::numeric_limits<float>::infinity();
    }
    const Array ref_key_mask(ref_key_mask_buf.data(), {1, 1, 1, n_txt_p}, mx::float32);

    auto ref_linear = [&](const Array& in, const std::string& p) {
        Array y = dw.linear(in, p);
        if (dw.has(p + ".bias")) {
            y = y + dw.get(p + ".bias");
        }
        return y;
    };

    auto run_masked_fusion_blk = [&](Array x_in, const std::string& blk,
                                     const std::optional<Array>& kmask) {
        const int b = x_in.shape(0);
        const int s = x_in.shape(1);
        const float sc = 1.0f / std::sqrt(static_cast<float>(dcfg.text_fusion_head_dim));
        const auto h = zero_center_rms_norm(x_in, dw.get(blk + ".prenorm.scale"), dcfg.norm_eps);
        auto q = mx::reshape(ref_linear(h, blk + ".attn.wq"), {b, s, dcfg.text_fusion_num_heads, dcfg.text_fusion_head_dim});
        auto k = mx::reshape(ref_linear(h, blk + ".attn.wk"), {b, s, dcfg.text_fusion_num_kv_heads, dcfg.text_fusion_head_dim});
        const auto v = mx::reshape(ref_linear(h, blk + ".attn.wv"), {b, s, dcfg.text_fusion_num_kv_heads, dcfg.text_fusion_head_dim});
        const auto g = mx::sigmoid(ref_linear(h, blk + ".attn.gate"));
        q = zero_center_rms_norm(q, dw.get(blk + ".attn.qnorm.scale"), dcfg.norm_eps);
        k = zero_center_rms_norm(k, dw.get(blk + ".attn.knorm.scale"), dcfg.norm_eps);
        const auto pk = [](const Array& t) { return mx::transpose(t, {0, 2, 1, 3}); };
        const auto att = mx::fast::scaled_dot_product_attention(
            pk(q), pk(k), pk(v), sc, -1, "", kmask, std::nullopt);
        const auto flat = mx::reshape(mx::transpose(att, {0, 2, 1, 3}),
                                      {b, s, dcfg.text_fusion_num_heads * dcfg.text_fusion_head_dim});
        x_in = x_in + ref_linear(flat * g, blk + ".attn.wo");
        const auto u = zero_center_rms_norm(x_in, dw.get(blk + ".postnorm.scale"), dcfg.norm_eps);
        const auto fg = ref_linear(u, blk + ".mlp.gate");
        const auto fu = ref_linear(u, blk + ".mlp.up");
        return x_in + ref_linear((fg * mx::sigmoid(fg)) * fu, blk + ".mlp.down");
    };

    Array tf_p = vlm_p_full;
    for (int i = 0; i < dcfg.num_layerwise_blocks; ++i) {
        tf_p = run_masked_fusion_blk(tf_p, "txtfusion.layerwise_blocks." + std::to_string(i), std::nullopt);
    }
    tf_p = mx::squeeze(ref_linear(mx::transpose(tf_p, {0, 2, 1}), "txtfusion.projector"), -1);
    tf_p = mx::expand_dims(tf_p, 0);
    for (int i = 0; i < dcfg.num_refiner_blocks; ++i) {
        tf_p = run_masked_fusion_blk(tf_p, "txtfusion.refiner_blocks." + std::to_string(i), ref_key_mask);
    }
    tf_p = mx::squeeze(tf_p, 0);
    tf_p = zero_center_rms_norm(tf_p, dw.get("txtmlp.0.scale"), dcfg.norm_eps);
    tf_p = gelu_tanh(ref_linear(tf_p, "txtmlp.1"));
    const Array txt_p = ref_linear(tf_p, "txtmlp.3");

    const Array txt_p_valid = mx::take(txt_p, valid_rows, 0);
    const float txt_diff = max_abs_diff_f32(txt_c, txt_p_valid);
    check(txt_diff <= 1e-5f, "compact_vs_padded_textfusion_parity");

    // Masked DiT reference with padded text key mask
    const int l_img = 4;
    const int seq_p = n_txt_p + l_img;
    std::vector<float> dit_kmask_buf(static_cast<size_t>(seq_p), 0.0f);
    for (int i = 4; i < 9; ++i) {
        dit_kmask_buf[static_cast<size_t>(i)] = -std::numeric_limits<float>::infinity();
    }
    const Array dit_kmask(dit_kmask_buf.data(), {1, 1, 1, seq_p}, mx::float32);

    const Array ts = timestep_sinusoidal_cos_sin(0.65f, dcfg.timestep_embed_dim);
    const Array temb = ref_linear(gelu_tanh(ref_linear(ts, "tmlp.0")), "tmlp.2");
    const Array temb_mod = mx::reshape(ref_linear(gelu_tanh(temb), "tproj.1"), {6, dcfg.hidden_size});

    Array x_d = mx::concatenate({txt_p, ref_linear(patchify_symmetric(lat), "first")}, 0);
    const float d_scale = 1.0f / std::sqrt(static_cast<float>(dcfg.head_dim));
    for (int i = 0; i < dcfg.num_layers; ++i) {
        const std::string blk = "blocks." + std::to_string(i);
        const auto mod = temb_mod + mx::reshape(dw.get(blk + ".mod.lin"), {6, dcfg.hidden_size});
        const auto sc1 = mx::slice(mod, {0, 0}, {1, dcfg.hidden_size});
        const auto sh1 = mx::slice(mod, {1, 0}, {2, dcfg.hidden_size});
        const auto gt1 = mx::slice(mod, {2, 0}, {3, dcfg.hidden_size});
        const auto sc2 = mx::slice(mod, {3, 0}, {4, dcfg.hidden_size});
        const auto sh2 = mx::slice(mod, {4, 0}, {5, dcfg.hidden_size});
        const auto gt2 = mx::slice(mod, {5, 0}, {6, dcfg.hidden_size});

        const auto h1 = (1.0f + sc1) * zero_center_rms_norm(x_d, dw.get(blk + ".prenorm.scale"), dcfg.norm_eps) + sh1;
        auto q = mx::reshape(ref_linear(h1, blk + ".attn.wq"), {seq_p, dcfg.num_heads, dcfg.head_dim});
        auto k = mx::reshape(ref_linear(h1, blk + ".attn.wk"), {seq_p, dcfg.num_kv_heads, dcfg.head_dim});
        const auto v = mx::reshape(ref_linear(h1, blk + ".attn.wv"), {seq_p, dcfg.num_kv_heads, dcfg.head_dim});
        const auto sig_g = mx::sigmoid(ref_linear(h1, blk + ".attn.gate"));
        q = zero_center_rms_norm(q, dw.get(blk + ".attn.qnorm.scale"), dcfg.norm_eps);
        k = zero_center_rms_norm(k, dw.get(blk + ".attn.knorm.scale"), dcfg.norm_eps);
        q = mx::concatenate({mx::slice(q, {0, 0, 0}, {n_txt_p, dcfg.num_heads, dcfg.head_dim}),
                             apply_3d_interleaved_rope_fp32(
                                 mx::slice(q, {n_txt_p, 0, 0}, {seq_p, dcfg.num_heads, dcfg.head_dim}), rope)},
                            0);
        k = mx::concatenate({mx::slice(k, {0, 0, 0}, {n_txt_p, dcfg.num_kv_heads, dcfg.head_dim}),
                             apply_3d_interleaved_rope_fp32(
                                 mx::slice(k, {n_txt_p, 0, 0}, {seq_p, dcfg.num_kv_heads, dcfg.head_dim}), rope)},
                            0);
        const auto att = mx::fast::scaled_dot_product_attention(
            pack(q), pack(k), pack(v), d_scale, -1, "", dit_kmask, std::nullopt);
        const auto flat = mx::reshape(mx::transpose(att, {0, 2, 1, 3}),
                                      {seq_p, dcfg.num_heads * dcfg.head_dim});
        x_d = x_d + gt1 * ref_linear(flat * sig_g, blk + ".attn.wo");

        const auto h2 = (1.0f + sc2) * zero_center_rms_norm(x_d, dw.get(blk + ".postnorm.scale"), dcfg.norm_eps) + sh2;
        const auto fg = ref_linear(h2, blk + ".mlp.gate");
        const auto fu = ref_linear(h2, blk + ".mlp.up");
        x_d = x_d + gt2 * ref_linear((fg * mx::sigmoid(fg)) * fu, blk + ".mlp.down");
    }
    const auto x_img_p = mx::slice(x_d, {n_txt_p, 0}, {seq_p, dcfg.hidden_size});
    const auto fm = temb + mx::reshape(dw.get("last.modulation.lin"), {2, dcfg.hidden_size});
    const auto hf = (1.0f + mx::slice(fm, {0, 0}, {1, dcfg.hidden_size})) *
                        zero_center_rms_norm(x_img_p, dw.get("last.norm.scale"), dcfg.norm_eps) +
                    mx::slice(fm, {1, 0}, {2, dcfg.hidden_size});
    const Array vel_p = unpatchify_symmetric(ref_linear(hf, "last.linear"), 16, 4, 4);

    const float diff = max_abs_diff_f32(vel_c, vel_p);
    check(diff <= 1e-5f, "compact_vs_padded_masked_dit_parity");
}

void test_hoisted_vs_inloop_textfusion_0_ulp() {
    DitConfig cfg = make_synth_dit_cfg();
    auto raw = build_krea2_single_file(cfg, "", mx::bfloat16, mx::bfloat16, false, 1500);
    Weights w_hoisted, w_inloop;
    normalize_krea2_tensors(raw, w_hoisted, &cfg);
    normalize_krea2_tensors(raw, w_inloop, &cfg);

    uint32_t seed = 1600;
    const Array taps = synth_typed({5, cfg.num_taps, cfg.text_hidden_size}, seed, mx::bfloat16, 0.2f);
    Array lat_h = synth_f32({1, 16, 4, 4}, seed, 0.3f);
    Array lat_i = lat_h;
    const auto rope = build_3d_interleaved_rope(2, 2, cfg);

    // Hoisted path: run once then unload txtfusion.* and txtmlp.*
    const Array hoisted_txt = run_text_fusion_and_txt_in(w_hoisted, taps, cfg);
    mx::eval(hoisted_txt);
    unload_text_fusion(w_hoisted);
    check(!w_hoisted.has("txtfusion.projector.weight") && !w_hoisted.has("txtmlp.1.weight") &&
              !w_hoisted.has("txtfusion.layerwise_blocks.0.attn.wq.weight"),
          "hoisted_unloads_textfusion_and_txtmlp");

    const float sigmas[3] = {1.0f, 0.5f, 0.0f};
    for (int step = 0; step < 2; ++step) {
        const Array vh = dit_forward_step(w_hoisted, lat_h, hoisted_txt, rope, sigmas[step], cfg);
        lat_h = euler_step(lat_h, vh, sigmas[step], sigmas[step + 1]);

        const Array inloop_txt = run_text_fusion_and_txt_in(w_inloop, taps, cfg);
        const Array vi = dit_forward_step(w_inloop, lat_i, inloop_txt, rope, sigmas[step], cfg);
        lat_i = euler_step(lat_i, vi, sigmas[step], sigmas[step + 1]);
    }
    check(bit_equal_f32(lat_h, lat_i), "hoisted_vs_inloop_textfusion_0_ulp");
}

void test_cfg_offset_and_paired_0_ulp() {
    DitConfig cfg = make_synth_dit_cfg();
    auto raw = build_krea2_single_file(cfg, "", mx::float32, mx::float32, false, 1800);
    Weights w;
    normalize_krea2_tensors(raw, w, &cfg);

    uint32_t seed = 1900;
    const Array cond_txt = synth_f32({4, cfg.hidden_size}, seed, 0.2f);
    const Array uncond_txt = synth_f32({3, cfg.hidden_size}, seed, 0.2f);
    const Array lat = synth_f32({1, 16, 4, 4}, seed, 0.3f);
    const auto rope = build_3d_interleaved_rope(2, 2, cfg);

    const Array vc = dit_forward_step(w, lat, cond_txt, rope, 0.8f, cfg);
    const Array vu = dit_forward_step(w, lat, uncond_txt, rope, 0.8f, cfg);
    const auto [pc, pu] = dit_forward_pair(w, lat, cond_txt, uncond_txt, rope,
                                           compute_timestep_mod(w, 0.8f, cfg), cfg);
    check(bit_equal_f32(vc, pc) && bit_equal_f32(vu, pu), "dit_forward_pair_0_ulp_vs_single");

    const float g = 3.5f;
    const Array cfg_vel = pc + Array(g, mx::float32) * (pc - pu);
    const Array cfg_ref = vc + Array(3.5f, mx::float32) * (vc - vu);
    check(bit_equal_f32(cfg_vel, cfg_ref), "cfg_offset_1_0_formula_exact");
}

void test_symmetric_patchify_rope_modulation_and_final_raw_temb() {
    // 1. Symmetric (c, p_h, p_w) patchify/unpatchify on non-square 3x5 patch grid
    uint32_t seed = 2100;
    const Array lat = synth_f32({1, 16, 6, 10}, seed, 0.5f);
    const Array packed = patchify_symmetric(lat, 2, 2);
    const Array roundtrip = unpatchify_symmetric(packed, 16, 6, 10, 2, 2);
    check(bit_equal_f32(lat, roundtrip), "symmetric_patchify_unpatchify_0_ulp");

    // 2. Interleaved complex 3D RoPE ([32, 48, 48], theta=1000.0) vs float64 scalar ref
    DitConfig cfg = make_synth_dit_cfg();
    const int hp = 2;
    const int wp = 3;
    const auto rope = build_3d_interleaved_rope(hp, wp, cfg);
    const Array x = synth_f32({hp * wp, 2, 128}, seed, 0.4f);
    const Array y = apply_3d_interleaved_rope_fp32(x, rope);
    mx::eval(x, y);
    const float* xp = x.data<float>();
    const float* yp = y.data<float>();
    bool axis0_id = true;
    float max_rope_err = 0.0f;
    for (int ph = 0; ph < hp; ++ph) {
        for (int pw = 0; pw < wp; ++pw) {
            const int tok = ph * wp + pw;
            for (int hd = 0; hd < 2; ++hd) {
                const size_t base = static_cast<size_t>((tok * 2 + hd) * 128);
                for (int k = 0; k < 32; ++k) {
                    if (yp[base + k] != xp[base + k]) {
                        axis0_id = false;
                    }
                }
                for (int m = 0; m < 24; ++m) {
                    const double ah = ph / std::pow(1000.0, static_cast<double>(2 * m) / 48.0);
                    const float ch = static_cast<float>(std::cos(ah));
                    const float sh = static_cast<float>(std::sin(ah));
                    const float u0 = xp[base + 32 + 2 * m];
                    const float u1 = xp[base + 32 + 2 * m + 1];
                    max_rope_err = std::max(max_rope_err, std::fabs(yp[base + 32 + 2 * m] - (u0 * ch - u1 * sh)));
                    max_rope_err = std::max(max_rope_err, std::fabs(yp[base + 32 + 2 * m + 1] - (u1 * ch + u0 * sh)));

                    const double aw = pw / std::pow(1000.0, static_cast<double>(2 * m) / 48.0);
                    const float cw = static_cast<float>(std::cos(aw));
                    const float sw = static_cast<float>(std::sin(aw));
                    const float v0 = xp[base + 80 + 2 * m];
                    const float v1 = xp[base + 80 + 2 * m + 1];
                    max_rope_err = std::max(max_rope_err, std::fabs(yp[base + 80 + 2 * m] - (v0 * cw - v1 * sw)));
                    max_rope_err = std::max(max_rope_err, std::fabs(yp[base + 80 + 2 * m + 1] - (v1 * cw + v0 * sw)));
                }
            }
        }
    }
    check(axis0_id && max_rope_err <= 1e-6f, "interleaved_3d_rope_axes_32_48_48_theta_1000");

    // 3. Timestep sinusoidal 1000 * float(bf16(sigma)) with [cos, sin] ordering
    const float sigma_raw = 0.7314159f;
    const Array ts = timestep_sinusoidal_cos_sin(sigma_raw, 256);
    mx::eval(ts);
    const float* tp = ts.data<float>();
    const double t_bf16 = 1000.0 * static_cast<double>(static_cast<float>(mx::bfloat16_t(sigma_raw)));
    float max_ts_err = 0.0f;
    for (int k = 0; k < 128; ++k) {
        const double ang = t_bf16 * std::exp(-std::log(10000.0) * k / 128.0);
        max_ts_err = std::max(max_ts_err, std::fabs(tp[k] - static_cast<float>(std::cos(ang))));
        max_ts_err = std::max(max_ts_err, std::fabs(tp[128 + k] - static_cast<float>(std::sin(ang))));
    }
    check(max_ts_err <= 1e-6f, "timestep_1000_bf16_sigma_cos_sin");

    // 4. Verify block gate has no tanh (gate > 1.0 preserved) and final_layer uses raw temb (not tproj)
    auto raw = build_krea2_single_file(cfg, "", mx::float32, mx::float32, false, 2300);
    // Set large gate1/gate2 in mod.lin (> 3.0) and zero all block outputs? Instead, compare
    // changing tproj.1.bias on the 2-block net while keeping blocks residual-sensitive, OR zero
    // blocks.*.attn.wo / mlp.down and first.bias so final_layer depends cleanly on temb vs tproj!
    auto raw_mod = raw;
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string b = "blocks." + std::to_string(i);
        raw_mod.insert_or_assign(b + ".attn.wo.weight", mx::zeros({cfg.hidden_size, cfg.hidden_size}, mx::float32));
        raw_mod.insert_or_assign(b + ".mlp.down.weight", mx::zeros({cfg.hidden_size, cfg.ffn_size}, mx::float32));
    }
    Weights w_a, w_b;
    normalize_krea2_tensors(raw_mod, w_a, &cfg);
    auto raw_mod_perturbed_tproj = raw_mod;
    raw_mod_perturbed_tproj.insert_or_assign(
        "tproj.1.bias", raw_mod.at("tproj.1.bias") + Array(5.0f, mx::float32));
    normalize_krea2_tensors(raw_mod_perturbed_tproj, w_b, &cfg);

    const Array txt = synth_f32({2, cfg.hidden_size}, seed, 0.2f);
    const Array lat_s = synth_f32({1, 16, 4, 4}, seed, 0.2f);
    const Array r_a = dit_forward_step(w_a, lat_s, txt, build_3d_interleaved_rope(2, 2, cfg), 0.5f, cfg);
    const Array r_b = dit_forward_step(w_b, lat_s, txt, build_3d_interleaved_rope(2, 2, cfg), 0.5f, cfg);
    check(bit_equal_f32(r_a, r_b), "final_layer_uses_raw_temb_independent_of_tproj");

    // Verify block gate has no tanh clamping (setting mod.lin gate1=3.0 produces 3x residual vs 1.0)
    auto raw_gate1 = raw;
    auto raw_gate3 = raw;
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string b = "blocks." + std::to_string(i);
        raw_gate1.insert_or_assign(b + ".mod.lin", mx::ones({6 * cfg.hidden_size}, mx::float32));
        raw_gate3.insert_or_assign(b + ".mod.lin", mx::full({6 * cfg.hidden_size}, 3.0f, mx::float32));
        if (i == 1) {
            raw_gate1.insert_or_assign(b + ".attn.wo.weight", mx::zeros({cfg.hidden_size, cfg.hidden_size}, mx::float32));
            raw_gate1.insert_or_assign(b + ".mlp.down.weight", mx::zeros({cfg.hidden_size, cfg.ffn_size}, mx::float32));
            raw_gate3.insert_or_assign(b + ".attn.wo.weight", mx::zeros({cfg.hidden_size, cfg.hidden_size}, mx::float32));
            raw_gate3.insert_or_assign(b + ".mlp.down.weight", mx::zeros({cfg.hidden_size, cfg.ffn_size}, mx::float32));
        }
    }
    raw_gate1.insert_or_assign("tproj.1.weight", mx::zeros({6 * cfg.hidden_size, cfg.hidden_size}, mx::float32));
    raw_gate1.insert_or_assign("tproj.1.bias", mx::zeros({6 * cfg.hidden_size}, mx::float32));
    raw_gate3.insert_or_assign("tproj.1.weight", mx::zeros({6 * cfg.hidden_size, cfg.hidden_size}, mx::float32));
    raw_gate3.insert_or_assign("tproj.1.bias", mx::zeros({6 * cfg.hidden_size}, mx::float32));
    Weights wg1, wg3;
    normalize_krea2_tensors(raw_gate1, wg1, &cfg);
    normalize_krea2_tensors(raw_gate3, wg3, &cfg);
    const Array rg1 = dit_forward_step(wg1, lat_s, txt, build_3d_interleaved_rope(2, 2, cfg), 0.5f, cfg);
    const Array rg3 = dit_forward_step(wg3, lat_s, txt, build_3d_interleaved_rope(2, 2, cfg), 0.5f, cfg);
    check(max_abs_diff_f32(rg1, rg3) > 0.05f, "block_gate_unclamped_no_tanh");
}

void test_three_lora_dialects_and_7_diff_b_bf16_and_i8() {
    DitConfig cfg = make_synth_dit_cfg();
    // Mixed BF16 boundary weights (as in krea2_*_int8_convrot) + BF16 dense vs INT8 convrot blocks
    auto raw_bf16 = build_krea2_single_file(cfg, "", mx::bfloat16, mx::bfloat16, false, 2600);
    auto raw_i8 = build_krea2_single_file(cfg, "", mx::bfloat16, mx::bfloat16, true, 2600);

    Weights w_bf16, w_i8;
    normalize_krea2_tensors(raw_bf16, w_bf16, &cfg);
    normalize_krea2_tensors(raw_i8, w_i8, &cfg);

    uint32_t seed = 2800;
    const int d = cfg.hidden_size;
    const int r = 4;

    // 1. Diffusers LoRA (transformer.* + lora_A/B, no .alpha -> alpha = rank = 4)
    std::unordered_map<std::string, Array> lora_diffusers;
    const Array d_img_a = synth_f32({r, 64}, seed);
    const Array d_img_b = synth_f32({d, r}, seed);
    const Array d_blk_a = synth_f32({r, d}, seed);
    const Array d_blk_b = synth_f32({d, r}, seed);
    const Array d_tf_a = synth_f32({r, cfg.text_hidden_size}, seed);
    const Array d_tf_b = synth_f32({cfg.text_hidden_size, r}, seed);
    lora_diffusers.emplace("transformer.img_in.lora_A.weight", d_img_a);
    lora_diffusers.emplace("transformer.img_in.lora_B.weight", d_img_b);
    lora_diffusers.emplace("transformer.transformer_blocks.0.attn.to_q.lora_A.weight", d_blk_a);
    lora_diffusers.emplace("transformer.transformer_blocks.0.attn.to_q.lora_B.weight", d_blk_b);
    lora_diffusers.emplace("transformer.text_fusion.refiner_blocks.0.attn.to_q.lora_A.weight", d_tf_a);
    lora_diffusers.emplace("transformer.text_fusion.refiner_blocks.0.attn.to_q.lora_B.weight", d_tf_b);

    // 2. Turbo LoRA (diffusion_model.* + lora_down/up + all 7 .diff_b biases)
    std::unordered_map<std::string, Array> lora_turbo;
    const Array t_blk_dn = synth_f32({r, cfg.ffn_size}, seed);
    const Array t_blk_up = synth_f32({d, r}, seed);
    lora_turbo.emplace("diffusion_model.blocks.1.mlp.down.lora_down.weight", t_blk_dn);
    lora_turbo.emplace("diffusion_model.blocks.1.mlp.down.lora_up.weight", t_blk_up);
    lora_turbo.emplace("diffusion_model.blocks.1.mlp.down.alpha", Array(8.0f, mx::float32));
    const std::array<std::string, 7> diff_b_targets = {
        "first", "last.linear", "tmlp.0", "tmlp.2", "tproj.1", "txtmlp.1", "txtmlp.3",
    };
    std::unordered_map<std::string, Array> expected_bias_before;
    std::unordered_map<std::string, Array> diff_b_vecs;
    for (const auto& t : diff_b_targets) {
        const Array& orig_b = w_bf16.get(t + ".bias");
        expected_bias_before.emplace(t, orig_b);
        const Array db = synth_typed({orig_b.shape(0)}, seed, mx::bfloat16, 0.05f);
        diff_b_vecs.emplace(t, db);
        lora_turbo.emplace("diffusion_model." + t + ".diff_b", db);
    }

    // 3. Style Ref LoRA (diffusion_model.blocks.* + lora_A/B)
    std::unordered_map<std::string, Array> lora_style;
    const Array s_a = synth_f32({r, d}, seed);
    const Array s_b = synth_f32({cfg.num_kv_heads * cfg.head_dim, r}, seed);
    lora_style.emplace("diffusion_model.blocks.0.attn.wk.lora_A.weight", s_a);
    lora_style.emplace("diffusion_model.blocks.0.attn.wk.lora_B.weight", s_b);

    const Array orig_first_bf16 = w_bf16.get("first.weight");
    const Array orig_wq0_bf16 = w_bf16.get("blocks.0.attn.wq.weight");
    const Array orig_wk0_bf16 = w_bf16.get("blocks.0.attn.wk.weight");
    const Array orig_down1_bf16 = w_bf16.get("blocks.1.mlp.down.weight");
    const Array orig_wq0_i8 = w_i8.get("blocks.0.attn.wq.weight");

    LoraBypassMap bypass_bf16, bypass_i8;
    const float scale = 0.5f;
    apply_lora_tensors(w_bf16, lora_diffusers, scale, &bypass_bf16);
    apply_lora_tensors(w_bf16, lora_turbo, scale, &bypass_bf16);
    apply_lora_tensors(w_bf16, lora_style, scale, &bypass_bf16);

    apply_lora_tensors(w_i8, lora_diffusers, scale, &bypass_i8);
    apply_lora_tensors(w_i8, lora_turbo, scale, &bypass_i8);
    apply_lora_tensors(w_i8, lora_style, scale, &bypass_i8);

    check(bypass_bf16.empty(), "bf16_lora_uses_static_merge_no_bypass");
    check(bypass_i8.size() == 3 &&
              bypass_i8.at("blocks.0.attn.wq").size() == 1 &&
              bypass_i8.at("blocks.0.attn.wk").size() == 1 &&
              bypass_i8.at("blocks.1.mlp.down").size() == 1,
          "i8_lora_attaches_unrotated_bypass_all_3_dialects");
    check(mx::array_equal(w_i8.get("blocks.0.attn.wq.weight"), orig_wq0_i8).item<bool>(),
          "i8_lora_keeps_int8_weight_untouched");

    // Verify BF16 static merge & all 7 diff_b (b += scale * diff_b without alpha/rank)
    const auto ref_first = mx::astype(
        mx::astype(orig_first_bf16, mx::float32) + Array(scale) * mx::matmul(d_img_b, d_img_a),
        mx::bfloat16);
    const auto ref_down1 = mx::astype(
        mx::astype(orig_down1_bf16, mx::float32) + Array(scale * 2.0f) * mx::matmul(t_blk_up, t_blk_dn),
        mx::bfloat16);
    const auto ref_wk0 = mx::astype(
        mx::astype(orig_wk0_bf16, mx::float32) + Array(scale) * mx::matmul(s_b, s_a),
        mx::bfloat16);
    check(bit_equal_f32(w_bf16.get("first.weight"), ref_first) &&
              bit_equal_f32(w_bf16.get("blocks.1.mlp.down.weight"), ref_down1) &&
              bit_equal_f32(w_bf16.get("blocks.0.attn.wk.weight"), ref_wk0),
          "bf16_three_lora_dialects_exact_merge");
    (void)orig_wq0_bf16;

    bool all_diff_b_ok = true;
    for (const auto& t : diff_b_targets) {
        const auto ref_b = mx::astype(
            mx::astype(expected_bias_before.at(t), mx::float32) +
                Array(scale) * mx::astype(diff_b_vecs.at(t), mx::float32),
            mx::bfloat16);
        if (!bit_equal_f32(w_bf16.get(t + ".bias"), ref_b) ||
            !bit_equal_f32(w_i8.get(t + ".bias"), ref_b)) {
            all_diff_b_ok = false;
        }
    }
    check(all_diff_b_ok, "turbo_lora_7_diff_b_direct_scale_bf16_and_i8");

    // Verify sub-LSB I8 LoRA perturbation changes forward output on I8 DiT
    Weights w_i8_base;
    normalize_krea2_tensors(raw_i8, w_i8_base, &cfg);
    const Array taps = synth_typed({4, cfg.num_taps, cfg.text_hidden_size}, seed, mx::bfloat16, 0.2f);
    const Array txt_base = run_text_fusion_and_txt_in(w_i8_base, taps, cfg);
    const Array txt_lora = run_text_fusion_and_txt_in(w_i8, taps, cfg, &bypass_i8);
    const Array lat = synth_f32({1, 16, 4, 4}, seed, 0.3f);
    const auto rope = build_3d_interleaved_rope(2, 2, cfg);
    const Array v_base = dit_forward_step(w_i8_base, lat, txt_base, rope, 0.5f, cfg);
    const Array v_lora = dit_forward_step(w_i8, lat, txt_lora, rope, 0.5f, cfg, &bypass_i8);
    check(max_abs_diff_f32(v_base, v_lora) > 1e-4f, "i8_unrotated_bypass_active_in_dit_forward");
}

void build_minimal_qwen16_vae(const std::filesystem::path& path, uint32_t seed_base) {
    // Minimal 4-stage Qwen16 VAE matching vf::image_vae16::load_qwen16_vae schema.
    std::unordered_map<std::string, Array> m;
    uint32_t s = seed_base;
    const int base_dim = 8; // [8, 16, 32, 32]
    const int z_dim = 16;
    const std::array<int, 4> chs = {32, 32, 16, 8};

    auto add_conv3d = [&](const std::string& p, int oc, int ic, int kh, int kw) {
        m.emplace(p + ".weight", synth_f32({oc, ic, 1, kh, kw}, s, 0.02f));
        m.emplace(p + ".bias", synth_f32({oc}, s, 0.01f));
    };
    auto add_res = [&](const std::string& p, int ic, int oc) {
        m.emplace(p + ".norm1.gamma", 1.0f + synth_f32({ic, 1, 1, 1}, s, 0.05f));
        add_conv3d(p + ".conv1", oc, ic, 3, 3);
        m.emplace(p + ".norm2.gamma", 1.0f + synth_f32({oc, 1, 1, 1}, s, 0.05f));
        add_conv3d(p + ".conv2", oc, oc, 3, 3);
        if (ic != oc) {
            add_conv3d(p + ".conv_shortcut", oc, ic, 1, 1);
        }
    };

    add_conv3d("post_quant_conv", z_dim, z_dim, 1, 1);
    add_conv3d("decoder.conv_in", chs[0], z_dim, 3, 3);
    add_res("decoder.mid_block.resnets.0", chs[0], chs[0]);
    m.emplace("decoder.mid_block.attentions.0.norm.gamma", 1.0f + synth_f32({chs[0], 1, 1}, s, 0.05f));
    m.emplace("decoder.mid_block.attentions.0.to_qkv.weight", synth_f32({3 * chs[0], chs[0], 1, 1}, s, 0.02f));
    m.emplace("decoder.mid_block.attentions.0.to_qkv.bias", synth_f32({3 * chs[0]}, s, 0.01f));
    m.emplace("decoder.mid_block.attentions.0.proj.weight", synth_f32({chs[0], chs[0], 1, 1}, s, 0.02f));
    m.emplace("decoder.mid_block.attentions.0.proj.bias", synth_f32({chs[0]}, s, 0.01f));
    add_res("decoder.mid_block.resnets.1", chs[0], chs[0]);

    int cur = chs[0];
    for (int st = 0; st < 4; ++st) {
        const int target = chs[static_cast<size_t>(st)];
        for (int r = 0; r < 3; ++r) {
            add_res("decoder.up_blocks." + std::to_string(st) + ".resnets." + std::to_string(r),
                    cur, target);
            cur = target;
        }
        if (st < 3) {
            const std::string up = "decoder.up_blocks." + std::to_string(st) + ".upsamplers.0.resample.1";
            m.emplace(up + ".weight", synth_f32({cur / 2, cur, 3, 3}, s, 0.02f));
            m.emplace(up + ".bias", synth_f32({cur / 2}, s, 0.01f));
            cur = cur / 2;
        }
    }
    m.emplace("decoder.norm_out.gamma", 1.0f + synth_f32({base_dim, 1, 1, 1}, s, 0.05f));
    add_conv3d("decoder.conv_out", 3, base_dim, 3, 3);
    mx::save_safetensors(path.string(), m);
}

void test_vf_krea2_generate_e2e_and_isfinite_fail_closed() {
    const auto dir = std::filesystem::temp_directory_path() /
        ("vf_krea2_e2e_" + std::to_string(static_cast<long>(getpid())));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir / "te");
    std::filesystem::create_directories(dir / "dump");

    // 1. Synthetic Qwen3-VL text encoder (35 layers? Keep 12 taps on 12 layers or 35 layers?
    // vf_krea2_generate uses kKrea2TapIndices={2..35}, so build a lightweight 35-layer tiny hidden=256?
    // To stay fast and <= 512 MiB, use hidden=256, num_heads=2, num_kv_heads=1, head_dim=128, ffn=256!)
    const int te_h = 256;
    const int te_layers = 35;
    uint32_t seed = 3100;
    {
        std::ofstream cfg(dir / "te" / "config.json");
        cfg << R"({"text_config": {"num_hidden_layers": 36, "hidden_size": 256, "intermediate_size": 256, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128, "rope_theta": 5000000, "rms_norm_eps": 1e-6, "rope_scaling": {"mrope_section": [24, 20, 20]}}})";
    }
    {
        std::unordered_map<std::string, Array> qmap;
        const std::string r = "model.language_model.";
        add_int8_convrot(qmap, r + "embed_tokens", 16, te_h, seed);
        for (int i = 0; i < te_layers; ++i) {
            const std::string l = r + "layers." + std::to_string(i);
            qmap.emplace(l + ".input_layernorm.weight", 1.0f + synth_typed({te_h}, seed, mx::bfloat16, 0.02f));
            add_int8_convrot(qmap, l + ".self_attn.q_proj", 256, te_h, seed);
            add_int8_convrot(qmap, l + ".self_attn.k_proj", 128, te_h, seed);
            add_int8_convrot(qmap, l + ".self_attn.v_proj", 128, te_h, seed);
            add_int8_convrot(qmap, l + ".self_attn.o_proj", te_h, 256, seed);
            qmap.emplace(l + ".self_attn.q_norm.weight", 1.0f + synth_typed({128}, seed, mx::bfloat16, 0.02f));
            qmap.emplace(l + ".self_attn.k_norm.weight", 1.0f + synth_typed({128}, seed, mx::bfloat16, 0.02f));
            qmap.emplace(l + ".post_attention_layernorm.weight", 1.0f + synth_typed({te_h}, seed, mx::bfloat16, 0.02f));
            add_int8_convrot(qmap, l + ".mlp.gate_proj", 256, te_h, seed);
            add_int8_convrot(qmap, l + ".mlp.up_proj", 256, te_h, seed);
            add_int8_convrot(qmap, l + ".mlp.down_proj", te_h, 256, seed);
        }
        mx::save_safetensors((dir / "te" / "model.safetensors").string(), qmap);
    }

    DitConfig dcfg = make_synth_dit_cfg();
    const auto dmap = build_krea2_single_file(dcfg, "model.diffusion_model.", mx::bfloat16, mx::bfloat16, true, 3900);
    const auto dit_path = dir / "dit.safetensors";
    mx::save_safetensors(dit_path.string(), dmap);

    const auto vae_path = dir / "vae.safetensors";
    build_minimal_qwen16_vae(vae_path, 4500);

    // Build minimal Turbo LoRA targeting one INT8 block + one diff_b
    const auto lora_path = dir / "turbo_lora.safetensors";
    {
        std::unordered_map<std::string, Array> lmap;
        lmap.emplace("diffusion_model.blocks.0.attn.wq.lora_down.weight", synth_typed({4, dcfg.hidden_size}, seed, mx::bfloat16));
        lmap.emplace("diffusion_model.blocks.0.attn.wq.lora_up.weight", synth_typed({dcfg.hidden_size, 4}, seed, mx::bfloat16));
        lmap.emplace("diffusion_model.first.diff_b", synth_typed({dcfg.hidden_size}, seed, mx::bfloat16, 0.01f));
        mx::save_safetensors(lora_path.string(), lmap);
    }

    const std::vector<uint32_t> pos_ids = {1, 2, 3, 4, 5, 6};
    const float sigmas[3] = {1.0f, 0.5f, 0.0f};
    const VfKrea2Lora loras[1] = {{lora_path.c_str(), 1.0f}};
    const auto out_png = dir / "out.png";

    const std::string te_str = (dir / "te").string();
    const std::string dit_str = dit_path.string();
    const std::string vae_str = vae_path.string();
    const std::string out_str = out_png.string();
    const std::string dump_str = (dir / "dump").string();

    VfKrea2Request req{};
    req.text_encoder = te_str.c_str();
    req.transformer = dit_str.c_str();
    req.vae = vae_str.c_str();
    req.output = out_str.c_str();
    req.dump_stages_dir = dump_str.c_str();
    req.pos_ids = pos_ids.data();
    req.pos_ids_len = pos_ids.size();
    req.pos_prefix_drop = 2;
    req.sigmas = sigmas;
    req.sigmas_len = 3;
    req.loras = loras;
    req.loras_len = 1;
    req.width = 32;
    req.height = 32;
    req.steps = 2;
    req.sampler_kind = 0;
    req.krea_guidance_scale = 0.0f;
    req.seed = 42;

    VfKrea2Receipt receipt{};
    char err[512] = {};
    const int rc = vf_krea2_generate(&req, &receipt, err, sizeof(err));
    if (rc != 0) {
        std::printf("  [e2e err] %s\n", err);
    }
    check(rc == 0 && std::filesystem::is_regular_file(out_png) &&
              receipt.dit_layers == 2 && receipt.text_layers == 35 &&
              receipt.quantized_dit_layers == 2 && receipt.quantized_text_layers == 35 &&
              receipt.total_seconds > 0.0,
          "vf_krea2_generate_e2e_i8_turbo_png_and_receipt");

    const auto stages_file = dir / "dump" / "krea2_stages.safetensors";
    check(std::filesystem::is_regular_file(stages_file), "vf_krea2_generate_dump_stages_exists");
    if (std::filesystem::is_regular_file(stages_file)) {
        auto [st, meta] = mx::load_safetensors(stages_file.string());
        (void)meta;
        check(st.contains("token_ids") && st.contains("vlm_taps") &&
                  st.contains("txtfusion_out") && st.contains("initial_noise") &&
                  st.contains("step_0_velocity") && st.contains("final_latent") &&
                  st.contains("vae_rgb"),
              "vf_krea2_generate_dump_stages_all_keys");
    }

    // Streaming the last blocks from the checkpoint keeps the stages bit-exact.
    check(receipt.resident_dit_layers == 2, "vf_krea2_generate_resident_layers_default_all");
    for (const char* resident : {"1", "0"}) {
        const auto stream_dump = dir / (std::string("dump_r") + resident);
        std::filesystem::create_directories(stream_dump);
        const std::string stream_dump_str = stream_dump.string();
        const std::string stream_png = (dir / (std::string("out_r") + resident + ".png")).string();
        VfKrea2Request stream_req = req;
        stream_req.output = stream_png.c_str();
        stream_req.dump_stages_dir = stream_dump_str.c_str();
        setenv("VESPERFORGE_KREA2_RESIDENT_LAYERS", resident, 1);
        VfKrea2Receipt stream_receipt{};
        std::memset(err, 0, sizeof(err));
        const int stream_rc = vf_krea2_generate(&stream_req, &stream_receipt, err, sizeof(err));
        unsetenv("VESPERFORGE_KREA2_RESIDENT_LAYERS");
        bool same = false;
        if (stream_rc == 0) {
            auto [a, ma] = mx::load_safetensors(stages_file.string());
            auto [b, mb] = mx::load_safetensors((stream_dump / "krea2_stages.safetensors").string());
            (void)ma;
            (void)mb;
            same = bit_equal_f32(a.at("step_0_velocity"), b.at("step_0_velocity")) &&
                bit_equal_f32(a.at("final_latent"), b.at("final_latent")) &&
                bit_equal_f32(a.at("vae_rgb"), b.at("vae_rgb"));
        } else {
            std::printf("  [stream err] %s\n", err);
        }
        const std::string name = std::string("vf_krea2_generate_lora_streamed_r") + resident + "_stages_0_ulp";
        check(same && stream_receipt.resident_dit_layers == std::atoi(resident), name.c_str());
    }
    setenv("VESPERFORGE_KREA2_RESIDENT_LAYERS", "3", 1);
    VfKrea2Receipt over_receipt{};
    std::memset(err, 0, sizeof(err));
    const auto over_png = (dir / "out_over.png").string();
    VfKrea2Request over_req = req;
    over_req.output = over_png.c_str();
    over_req.dump_stages_dir = nullptr;
    const int over_rc = vf_krea2_generate(&over_req, &over_receipt, err, sizeof(err));
    unsetenv("VESPERFORGE_KREA2_RESIDENT_LAYERS");
    check(over_rc != 0 && std::string(err).find("VESPERFORGE_KREA2_RESIDENT_LAYERS") != std::string::npos,
          "vf_krea2_generate_resident_layers_out_of_range_rejected");

    // Exercise ER-SDE-3 + CFG > 0.0 branch in vf_krea2_generate
    const std::vector<uint32_t> neg_ids = {1, 2, 5, 6};
    const VfKrea2ErSde3StepCoeffs er_coeffs[2] = {
        {0.8f, 0.2f, 0.0f, 0.0f, 0.0f},
        {0.5f, 0.4f, 0.1f, 0.0f, 0.05f},
    };
    const auto cfg_png = dir / "cfg_ersde.png";
    const std::string cfg_out_str = cfg_png.string();
    const auto cfg_dump = dir / "dump_cfg";
    std::filesystem::create_directories(cfg_dump);
    const std::string cfg_dump_str = cfg_dump.string();
    VfKrea2Request cfg_req = req;
    cfg_req.output = cfg_out_str.c_str();
    cfg_req.dump_stages_dir = cfg_dump_str.c_str();
    cfg_req.neg_ids = neg_ids.data();
    cfg_req.neg_ids_len = neg_ids.size();
    cfg_req.neg_prefix_drop = 2;
    cfg_req.sampler_kind = 1;
    cfg_req.er_sde3_coeffs = er_coeffs;
    cfg_req.er_sde3_len = 2;
    cfg_req.krea_guidance_scale = 3.5f;
    std::memset(err, 0, sizeof(err));
    const int cfg_rc = vf_krea2_generate(&cfg_req, &receipt, err, sizeof(err));
    check(cfg_rc == 0 && std::filesystem::is_regular_file(cfg_png),
          "vf_krea2_generate_cfg_and_ersde3");

    // Streamed CFG (dit_forward_pair) stays 0-ULP bit-exact against fully resident CFG.
    {
        const auto cfg_stream_dump = dir / "dump_cfg_r0";
        std::filesystem::create_directories(cfg_stream_dump);
        const std::string cfg_stream_dump_str = cfg_stream_dump.string();
        const std::string cfg_stream_png = (dir / "cfg_ersde_r0.png").string();
        VfKrea2Request cfg_stream_req = cfg_req;
        cfg_stream_req.output = cfg_stream_png.c_str();
        cfg_stream_req.dump_stages_dir = cfg_stream_dump_str.c_str();
        setenv("VESPERFORGE_KREA2_RESIDENT_LAYERS", "0", 1);
        VfKrea2Receipt cfg_stream_receipt{};
        std::memset(err, 0, sizeof(err));
        const int cfg_stream_rc = vf_krea2_generate(&cfg_stream_req, &cfg_stream_receipt, err, sizeof(err));
        unsetenv("VESPERFORGE_KREA2_RESIDENT_LAYERS");
        bool same = false;
        if (cfg_stream_rc == 0) {
            auto [a, ma] = mx::load_safetensors((cfg_dump / "krea2_stages.safetensors").string());
            auto [b, mb] = mx::load_safetensors((cfg_stream_dump / "krea2_stages.safetensors").string());
            (void)ma;
            (void)mb;
            same = bit_equal_f32(a.at("step_0_velocity"), b.at("step_0_velocity")) &&
                bit_equal_f32(a.at("final_latent"), b.at("final_latent")) &&
                bit_equal_f32(a.at("vae_rgb"), b.at("vae_rgb"));
        } else {
            std::printf("  [cfg stream err] %s\n", err);
        }
        check(same && cfg_stream_receipt.resident_dit_layers == 0,
              "vf_krea2_generate_cfg_streamed_r0_stages_0_ulp");
    }

    // Fail-closed on non-finite NaN output
    auto bad_dmap = dmap;
    bad_dmap.insert_or_assign(
        "model.diffusion_model.last.linear.bias",
        mx::full({64}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16));
    const auto bad_dit_path = dir / "bad_dit.safetensors";
    mx::save_safetensors(bad_dit_path.string(), bad_dmap);
    const std::string bad_dit_str = bad_dit_path.string();
    const auto bad_png = dir / "bad_out.png";
    const std::string bad_out_str = bad_png.string();
    req.transformer = bad_dit_str.c_str();
    req.output = bad_out_str.c_str();
    req.dump_stages_dir = nullptr;
    std::memset(err, 0, sizeof(err));
    const int bad_rc = vf_krea2_generate(&req, &receipt, err, sizeof(err));
    check(bad_rc != 0 && err[0] != '\0' && !std::filesystem::exists(bad_png),
          "vf_krea2_generate_isfinite_fail_closed");

    std::filesystem::remove_all(dir);
}

void test_streamed_blocks_and_unloaded_timestep_mlp_0_ulp() {
    DitConfig cfg = make_synth_dit_cfg();
    cfg.num_layers = 5;
    const auto raw = build_krea2_single_file(cfg, "model.diffusion_model.", mx::bfloat16, mx::bfloat16, true, 5100);
    const auto dir = std::filesystem::temp_directory_path() /
        ("vf_krea2_stream_" + std::to_string(static_cast<long>(getpid())));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto dit_path = dir / "dit.safetensors";
    mx::save_safetensors(dit_path.string(), raw);

    uint32_t seed = 5200;
    std::unordered_map<std::string, Array> lora;
    for (const char* target : {"blocks.0.mlp.up", "blocks.3.attn.wq", "blocks.4.mlp.down"}) {
        const std::string t(target);
        const bool down = t.ends_with("mlp.down");
        const int in = down ? cfg.ffn_size : cfg.hidden_size;
        const int out = t.ends_with("attn.wq") ? cfg.num_heads * cfg.head_dim : cfg.hidden_size;
        lora.emplace("diffusion_model." + t + ".lora_down.weight", synth_typed({4, in}, seed, mx::bfloat16));
        lora.emplace("diffusion_model." + t + ".lora_up.weight", synth_typed({out, 4}, seed, mx::bfloat16));
    }

    const Array cond_txt = synth_typed({5, cfg.hidden_size}, seed, mx::bfloat16, 0.2f);
    const Array uncond_txt = synth_typed({3, cfg.hidden_size}, seed, mx::bfloat16, 0.2f);
    const Array lat0 = synth_f32({1, 16, 4, 6}, seed, 0.3f);
    const auto rope = build_3d_interleaved_rope(2, 3, cfg);
    const float sigmas[3] = {1.0f, 0.6f, 0.0f};

    struct Run {
        Array latent;
        Array pair_delta;
        int streamed_sources;
        bool sources_unevaluated;
        bool timestep_mlp_dropped;
    };
    const auto run = [&](int resident, bool with_lora) {
        DitConfig c = cfg;
        Weights w = load_krea2_dit_weights(dit_path, c);
        LoraBypassMap bypass;
        if (with_lora) {
            apply_lora_tensors(w, lora, 0.75f, &bypass);
        }
        std::vector<TimestepMod> mods;
        for (int k = 0; k < 2; ++k) {
            mods.push_back(compute_timestep_mod(w, sigmas[k], c, &bypass));
            mx::eval(mods.back().temb, mods.back().temb_mod);
        }
        unload_timestep_mlp(w, &bypass);
        const bool dropped = !w.has("tmlp.0.weight") && !w.has("tmlp.2.weight") && !w.has("tproj.1.weight");
        auto stream = split_streamed_layers(w, c, resident);
        Array lat = lat0;
        Array pair_delta(0.0f);
        for (int k = 0; k < 2; ++k) {
            const Array v = dit_forward_with_mod(w, lat, cond_txt, rope, mods[k], c, &bypass, &stream);
            lat = euler_step(lat, v, sigmas[k], sigmas[k + 1]);
            mx::eval(lat);
        }
        const auto [pc, pu] = dit_forward_pair(w, lat, cond_txt, uncond_txt, rope, mods[1], c, &bypass, &stream);
        pair_delta = pc - pu;
        mx::eval(pair_delta);
        int count = 0;
        bool unevaluated = true;
        for (const auto& layer : stream.sources) {
            for (const auto& [key, source] : layer) {
                ++count;
                unevaluated = unevaluated && !source.is_available();
            }
        }
        return Run{lat, pair_delta, count, unevaluated, dropped};
    };

    for (const bool with_lora : {false, true}) {
        const Run full = run(cfg.num_layers, with_lora);
        check(full.streamed_sources == 0 && full.timestep_mlp_dropped,
              with_lora ? "resident_lora_drops_timestep_mlp" : "resident_drops_timestep_mlp");
        for (const int resident : {4, 3, 2, 1, 0}) {
            const Run streamed = run(resident, with_lora);
            const bool ok = bit_equal_f32(full.latent, streamed.latent) &&
                bit_equal_f32(full.pair_delta, streamed.pair_delta) &&
                streamed.streamed_sources == 8 * (cfg.num_layers - resident) &&
                streamed.sources_unevaluated;
            const std::string name = std::string(with_lora ? "lora_" : "") + "streamed_r" +
                std::to_string(resident) + "_vs_resident_0_ulp_sources_unevaluated";
            check(ok, name.c_str());
        }
    }

    // Precomputed TimestepMod with the MLP dropped matches the in-loop sigma path.
    {
        DitConfig c = cfg;
        Weights w_ref = load_krea2_dit_weights(dit_path, c);
        const Array v_ref = dit_forward_step(w_ref, lat0, cond_txt, rope, sigmas[0], c);
        Weights w = load_krea2_dit_weights(dit_path, c);
        const auto tm = compute_timestep_mod(w, sigmas[0], c);
        mx::eval(tm.temb, tm.temb_mod);
        unload_timestep_mlp(w);
        const Array v = dit_forward_with_mod(w, lat0, cond_txt, rope, tm, c);
        check(bit_equal_f32(v_ref, v), "precomputed_timestep_mod_after_unload_0_ulp");
    }

    // Skipping h1/h2 construction when no LoRA targets a fused int8 block matches the
    // explicit h1/h2 path (forced via zero-scale LoRA bypasses) at 0 ULP.
    {
        DitConfig c = cfg;
        Weights w = load_krea2_dit_weights(dit_path, c);
        const auto tm = compute_timestep_mod(w, sigmas[0], c);
        mx::eval(tm.temb, tm.temb_mod);
        const Array v_skip = dit_forward_with_mod(w, lat0, cond_txt, rope, tm, c, nullptr);

        LoraBypassMap zero_bypass;
        std::unordered_map<std::string, Array> zero_lora;
        uint32_t zseed = 5400;
        for (int i = 0; i < c.num_layers; ++i) {
            const std::string blk = "blocks." + std::to_string(i);
            zero_lora.emplace("diffusion_model." + blk + ".attn.wq.lora_down.weight",
                              synth_typed({4, c.hidden_size}, zseed, mx::bfloat16));
            zero_lora.emplace("diffusion_model." + blk + ".attn.wq.lora_up.weight",
                              mx::zeros({c.num_heads * c.head_dim, 4}, mx::bfloat16));
            zero_lora.emplace("diffusion_model." + blk + ".mlp.gate.lora_down.weight",
                              synth_typed({4, c.hidden_size}, zseed, mx::bfloat16));
            zero_lora.emplace("diffusion_model." + blk + ".mlp.gate.lora_up.weight",
                              mx::zeros({c.ffn_size, 4}, mx::bfloat16));
        }
        apply_lora_tensors(w, zero_lora, 1.0f, &zero_bypass);
        check(zero_bypass.size() == static_cast<size_t>(2 * c.num_layers), "skip_h1_h2_zero_lora_bypass_active");
        const Array v_materialized = dit_forward_with_mod(w, lat0, cond_txt, rope, tm, c, &zero_bypass);
        check(bit_equal_f32(v_skip, v_materialized), "skip_h1_h2_vs_materialized_0_ulp");
    }

    // Resident block count follows the budget: everything, nothing, or the blocks that fit
    // beside a two-block read window.
    {
        DitConfig c = cfg;
        const Weights w = load_krea2_dit_weights(dit_path, c);
        size_t total = 0;
        size_t block = 0;
        for (const auto& [key, value] : w.tensors) {
            total += value.nbytes();
            if (key.starts_with("blocks.0.") && key.ends_with(".weight")) {
                block += value.nbytes();
            }
        }
        const size_t act = dit_activation_bytes(30, c);
        check(act == 30u * (static_cast<size_t>(c.hidden_size) * 32u + static_cast<size_t>(c.ffn_size) * 6u),
              "dit_activation_bytes_formula");
        check(dit_resident_layers(w, c, act, total + act) == c.num_layers, "resident_layers_all_fit");
        check(dit_resident_layers(w, c, act, 0) == 0, "resident_layers_none_fit");
        // With r resident blocks the need is total - (num_layers - r - 2) * block, because two
        // streamed blocks are live at once.
        check(dit_resident_layers(w, c, act, total - block + act) == c.num_layers - 3, "resident_layers_partial_fit");
        check(dit_resident_layers(w, c, act, total - block + act - 1) == c.num_layers - 4,
              "resident_layers_partial_fit_minus_one");
        // When no block weights are unevaluated loads, all layers remain resident.
        Weights eval_w = load_krea2_dit_weights(dit_path, c);
        std::vector<Array> all_arrays;
        all_arrays.reserve(eval_w.tensors.size());
        for (const auto& [key, value] : eval_w.tensors) {
            all_arrays.push_back(value);
        }
        mx::eval(all_arrays);
        check(dit_resident_layers(eval_w, c, act, 0) == c.num_layers, "resident_layers_non_streamable_keeps_all");
    }
    std::filesystem::remove_all(dir);
}

std::vector<uint8_t> read_png_rgb8(const std::filesystem::path& path, uint32_t expected_w, uint32_t expected_h) {
    const std::string s = path.string();
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(
        nullptr, reinterpret_cast<const UInt8*>(s.c_str()), static_cast<CFIndex>(s.size()), false);
    if (!url) {
        throw std::runtime_error("Failed to create CFURL for PNG read");
    }
    CGImageSourceRef src = CGImageSourceCreateWithURL(url, nullptr);
    CFRelease(url);
    if (!src) {
        throw std::runtime_error("Failed to open PNG image source");
    }
    CGImageRef cg = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!cg) {
        throw std::runtime_error("Failed to decode PNG image");
    }
    const size_t w = CGImageGetWidth(cg);
    const size_t h = CGImageGetHeight(cg);
    if (w != expected_w || h != expected_h) {
        CGImageRelease(cg);
        throw std::runtime_error("Unexpected decoded PNG dimensions");
    }
    std::vector<uint8_t> rgba(w * h * 4, 0);
    CGColorSpaceRef colors = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(
        rgba.data(), w, h, 8, w * 4, colors,
        static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast));
    CGColorSpaceRelease(colors);
    if (!ctx) {
        CGImageRelease(cg);
        throw std::runtime_error("Failed to create bitmap context for PNG decode");
    }
    CGContextDrawImage(ctx, CGRectMake(0, 0, static_cast<CGFloat>(w), static_cast<CGFloat>(h)), cg);
    CGContextRelease(ctx);
    CGImageRelease(cg);

    std::vector<uint8_t> rgb(w * h * 3, 0);
    for (size_t i = 0; i < w * h; ++i) {
        rgb[3 * i + 0] = rgba[4 * i + 0];
        rgb[3 * i + 1] = rgba[4 * i + 1];
        rgb[3 * i + 2] = rgba[4 * i + 2];
    }
    return rgb;
}

void test_vf_krea2_run_stepped_parity_and_cancel() {
    const auto dir = std::filesystem::temp_directory_path() /
        ("vf_krea2_run_" + std::to_string(static_cast<long>(getpid())));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir / "te");

    const int te_h = 256;
    const int te_layers = 35;
    uint32_t seed = 5100;
    {
        std::ofstream cfg(dir / "te" / "config.json");
        cfg << R"({"text_config": {"num_hidden_layers": 36, "hidden_size": 256, "intermediate_size": 256, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128, "rope_theta": 5000000, "rms_norm_eps": 1e-6, "rope_scaling": {"mrope_section": [24, 20, 20]}}})";
    }
    {
        std::unordered_map<std::string, Array> qmap;
        const std::string r = "model.language_model.";
        add_int8_convrot(qmap, r + "embed_tokens", 16, te_h, seed);
        for (int i = 0; i < te_layers; ++i) {
            const std::string l = r + "layers." + std::to_string(i);
            qmap.emplace(l + ".input_layernorm.weight", 1.0f + synth_typed({te_h}, seed, mx::bfloat16, 0.02f));
            add_int8_convrot(qmap, l + ".self_attn.q_proj", 256, te_h, seed);
            add_int8_convrot(qmap, l + ".self_attn.k_proj", 128, te_h, seed);
            add_int8_convrot(qmap, l + ".self_attn.v_proj", 128, te_h, seed);
            add_int8_convrot(qmap, l + ".self_attn.o_proj", te_h, 256, seed);
            qmap.emplace(l + ".self_attn.q_norm.weight", 1.0f + synth_typed({128}, seed, mx::bfloat16, 0.02f));
            qmap.emplace(l + ".self_attn.k_norm.weight", 1.0f + synth_typed({128}, seed, mx::bfloat16, 0.02f));
            qmap.emplace(l + ".post_attention_layernorm.weight", 1.0f + synth_typed({te_h}, seed, mx::bfloat16, 0.02f));
            add_int8_convrot(qmap, l + ".mlp.gate_proj", 256, te_h, seed);
            add_int8_convrot(qmap, l + ".mlp.up_proj", 256, te_h, seed);
            add_int8_convrot(qmap, l + ".mlp.down_proj", te_h, 256, seed);
        }
        mx::save_safetensors((dir / "te" / "model.safetensors").string(), qmap);
    }

    DitConfig dcfg = make_synth_dit_cfg();
    const auto dit_path = dir / "dit.safetensors";
    {
        const auto dmap = build_krea2_single_file(dcfg, "model.diffusion_model.", mx::bfloat16, mx::bfloat16, true, 5900);
        mx::save_safetensors(dit_path.string(), dmap);
    }

    const auto vae_path = dir / "vae.safetensors";
    build_minimal_qwen16_vae(vae_path, 6500);

    const auto lora_path = dir / "turbo_lora.safetensors";
    {
        std::unordered_map<std::string, Array> lmap;
        lmap.emplace("diffusion_model.blocks.0.attn.wq.lora_down.weight", synth_typed({4, dcfg.hidden_size}, seed, mx::bfloat16));
        lmap.emplace("diffusion_model.blocks.0.attn.wq.lora_up.weight", synth_typed({dcfg.hidden_size, 4}, seed, mx::bfloat16));
        lmap.emplace("diffusion_model.first.diff_b", synth_typed({dcfg.hidden_size}, seed, mx::bfloat16, 0.01f));
        mx::save_safetensors(lora_path.string(), lmap);
    }

    // Drain any arrays constructed above before measuring memory invariants.
    vf::sync_current_thread_streams();
    mx::clear_cache();

    const std::string te_str = (dir / "te").string();
    const std::string dit_str = dit_path.string();
    const std::string vae_str = vae_path.string();
    const std::string lora_str = lora_path.string();
    const std::vector<uint32_t> pos_ids = {1, 2, 3, 4, 5, 6};
    const std::vector<uint32_t> neg_ids = {1, 2, 5, 6};
    const float sigmas[3] = {1.0f, 0.5f, 0.0f};
    const VfKrea2Lora loras[1] = {{lora_str.c_str(), 1.0f}};
    const VfKrea2ErSde3StepCoeffs er_coeffs[2] = {
        {0.8f, 0.2f, 0.0f, 0.0f, 0.0f},
        {0.5f, 0.4f, 0.1f, 0.0f, 0.05f},
    };

    auto verify_zero_pixel_diff = [&](const char* label, bool with_lora, bool with_cfg_ersde) {
        const auto sync_png = dir / (std::string(label) + "_sync.png");
        const std::string sync_out = sync_png.string();

        VfKrea2Request sync_req{};
        sync_req.text_encoder = te_str.c_str();
        sync_req.transformer = dit_str.c_str();
        sync_req.vae = vae_str.c_str();
        sync_req.output = sync_out.c_str();
        sync_req.pos_ids = pos_ids.data();
        sync_req.pos_ids_len = pos_ids.size();
        sync_req.pos_prefix_drop = 2;
        sync_req.sigmas = sigmas;
        sync_req.sigmas_len = 3;
        sync_req.width = 32;
        sync_req.height = 32;
        sync_req.steps = 2;
        sync_req.seed = 42;
        if (with_lora) {
            sync_req.loras = loras;
            sync_req.loras_len = 1;
        }
        if (with_cfg_ersde) {
            sync_req.neg_ids = neg_ids.data();
            sync_req.neg_ids_len = neg_ids.size();
            sync_req.neg_prefix_drop = 2;
            sync_req.sampler_kind = 1;
            sync_req.er_sde3_coeffs = er_coeffs;
            sync_req.er_sde3_len = 2;
            sync_req.krea_guidance_scale = 3.5f;
        }

        VfKrea2Receipt sync_receipt{};
        char err[512] = {};
        const int sync_rc = vf_krea2_generate(&sync_req, &sync_receipt, err, sizeof(err));
        check(sync_rc == 0 && std::filesystem::is_regular_file(sync_png),
              (std::string(label) + "_sync_ok").c_str());

        // Stepped run without output path (zero temporary PNG)
        VfKrea2Request step_req = sync_req;
        step_req.output = nullptr;

        VfKrea2Run* run = nullptr;
        std::memset(err, 0, sizeof(err));
        const int new_rc = vf_krea2_run_new(&step_req, &run, err, sizeof(err));
        check(new_rc == 0 && run != nullptr, (std::string(label) + "_run_new_ok").c_str());
        check(mx::get_active_memory() == 0 && mx::get_cache_memory() == 0,
              (std::string(label) + "_idle_zero_memory").c_str());

        std::vector<uint32_t> observed_stages;
        std::vector<uint32_t> observed_steps;
        VfKrea2RunStep step{};
        VfKrea2Receipt step_receipt{};
        while (!step.done) {
            std::memset(err, 0, sizeof(err));
            const int rc = vf_krea2_run_step(run, &step, &step_receipt, err, sizeof(err));
            check(rc == 0, (std::string(label) + "_step_ok").c_str());
            if (rc != 0) break;
            observed_stages.push_back(step.stage);
            observed_steps.push_back(step.step_index);
        }
        const std::vector<uint32_t> expected_stages = {
            VF_KREA2_STAGE_ENCODE_TEXT,
            VF_KREA2_STAGE_ENCODE_TEXT,
            VF_KREA2_STAGE_ENCODE_TEXT,
            VF_KREA2_STAGE_ENCODE_TEXT,
            VF_KREA2_STAGE_ENCODE_TEXT,
            VF_KREA2_STAGE_ENCODE_TEXT,
            VF_KREA2_STAGE_ENCODE_TEXT,
            VF_KREA2_STAGE_PREPARE_DIT,
            VF_KREA2_STAGE_WARM_RESIDENT_DIT,
            VF_KREA2_STAGE_WARM_RESIDENT_DIT,
            VF_KREA2_STAGE_DENOISE_STEP,
            VF_KREA2_STAGE_DENOISE_STEP,
            VF_KREA2_STAGE_DECODE_VAE,
        };
        const std::vector<uint32_t> expected_steps = {5, 10, 15, 20, 25, 30, 35, 0, 1, 2, 0, 1, 2};
        check(observed_stages == expected_stages && observed_steps == expected_steps &&
                  step.total_steps == 2 && step.done,
              (std::string(label) + "_stage_sequence").c_str());

        // Size query + RGB8 extraction + double-take fail-closed
        size_t rgb_len = 0;
        uint32_t out_w = 0, out_h = 0;
        VfKrea2RunStep take_step{};
        check(vf_krea2_run_take_rgb8(run, nullptr, 0, &rgb_len, &out_w, &out_h, &take_step, err, sizeof(err)) == 0 &&
                  rgb_len == 32u * 32u * 3u && out_w == 32u && out_h == 32u &&
                  take_step.stage == VF_KREA2_STAGE_DONE && take_step.step_index == 2 &&
                  take_step.total_steps == 2 && take_step.done,
              (std::string(label) + "_take_rgb8_query").c_str());

        std::vector<uint8_t> stepped_rgb(rgb_len, 0);
        check(vf_krea2_run_take_rgb8(run, stepped_rgb.data(), stepped_rgb.size(), &rgb_len, &out_w, &out_h, &take_step, err, sizeof(err)) == 0,
              (std::string(label) + "_take_rgb8_copy").c_str());
        check(vf_krea2_run_take_rgb8(run, stepped_rgb.data(), stepped_rgb.size(), &rgb_len, &out_w, &out_h, &take_step, err, sizeof(err)) != 0,
              (std::string(label) + "_double_take_fails_closed").c_str());

        vf_krea2_run_free(run);
        check(mx::get_active_memory() == 0 && mx::get_cache_memory() == 0,
              (std::string(label) + "_post_free_zero_memory").c_str());

        const auto sync_rgb = read_png_rgb8(sync_png, 32, 32);
        int max_abs_diff = 0;
        for (size_t i = 0; i < sync_rgb.size(); ++i) {
            const int d = std::abs(static_cast<int>(sync_rgb[i]) - static_cast<int>(stepped_rgb[i]));
            if (d > max_abs_diff) max_abs_diff = d;
        }
        check(max_abs_diff == 0, (std::string(label) + "_0_pixel_diff").c_str());
    };

    verify_zero_pixel_diff("default_cfg_ersde3", false, true);
    verify_zero_pixel_diff("lora_euler", true, false);

    VfKrea2Request cancel_req{};
    cancel_req.text_encoder = te_str.c_str();
    cancel_req.transformer = dit_str.c_str();
    cancel_req.vae = vae_str.c_str();
    cancel_req.pos_ids = pos_ids.data();
    cancel_req.pos_ids_len = pos_ids.size();
    cancel_req.pos_prefix_drop = 2;
    cancel_req.sigmas = sigmas;
    cancel_req.sigmas_len = 3;
    cancel_req.loras = loras;
    cancel_req.loras_len = 1;
    cancel_req.width = 32;
    cancel_req.height = 32;
    cancel_req.steps = 2;
    cancel_req.seed = 42;

    // Mid-run cancellation after EncodeText slice (1), PrepareDit (8), WarmResidentDit (9), DenoiseStep(0) (11)
    for (int cancel_after : {1, 8, 9, 11}) {
        VfKrea2Run* run = nullptr;
        char err[512] = {};
        check(vf_krea2_run_new(&cancel_req, &run, err, sizeof(err)) == 0 && run != nullptr,
              ("cancel_after_" + std::to_string(cancel_after) + "_new").c_str());

        VfKrea2RunStep step{};
        for (int s = 0; s < cancel_after; ++s) {
            check(vf_krea2_run_step(run, &step, nullptr, err, sizeof(err)) == 0 && !step.done,
                  ("cancel_after_" + std::to_string(cancel_after) + "_step_" + std::to_string(s)).c_str());
        }
        vf_krea2_run_free(run);
        const size_t active = mx::get_active_memory();
        const size_t cache = mx::get_cache_memory();
        if (active != 0 || cache != 0) {
            std::printf("  [cancel_%d] active=%zu cache=%zu\n", cancel_after, active, cache);
        }
        check(active == 0 && cache == 0,
              ("cancel_after_" + std::to_string(cancel_after) + "_active0_cache0").c_str());
    }

    for (const auto& [steps, path] : {
             std::pair{7, dit_path},
             std::pair{7, lora_path},
             std::pair{9, dit_path},
             std::pair{9, lora_path},
             std::pair{12, vae_path},
         }) {
        VfKrea2Run* run = nullptr;
        char err[512] = {};
        check(vf_krea2_run_new(&cancel_req, &run, err, sizeof(err)) == 0 && run != nullptr,
              "krea2_run_new_before_checkpoint_swap");
        VfKrea2RunStep step{};
        for (int i = 0; i < steps; ++i) {
            check(vf_krea2_run_step(run, &step, nullptr, err, sizeof(err)) == 0,
                  "krea2_step_before_checkpoint_swap");
        }
        const auto replacement = dir / "replacement.safetensors";
        std::filesystem::copy_file(path, replacement);
        std::filesystem::rename(replacement, path);
        check(vf_krea2_run_step(run, &step, nullptr, err, sizeof(err)) != 0 &&
              std::string(err) == "Staged checkpoint changed: " + path.string(),
              "krea2_rejects_atomic_checkpoint_replacement");
        vf_krea2_run_free(run);
    }

    std::filesystem::remove_all(dir);
}

void krea2_cooperative_warm_dit_is_bit_exact_with_sync_path() {
    const auto dir = std::filesystem::temp_directory_path() /
        ("vf_krea2_coop_warm_" + std::to_string(static_cast<long>(getpid())));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir / "te");
    std::filesystem::create_directories(dir / "dump_sync");
    std::filesystem::create_directories(dir / "dump_coop");

    const int te_h = 256;
    const int te_layers = 35;
    uint32_t seed = 7100;
    {
        std::ofstream cfg(dir / "te" / "config.json");
        cfg << R"({"text_config": {"num_hidden_layers": 36, "hidden_size": 256, "intermediate_size": 256, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128, "rope_theta": 5000000, "rms_norm_eps": 1e-6, "rope_scaling": {"mrope_section": [24, 20, 20]}}})";
    }
    {
        std::unordered_map<std::string, Array> qmap;
        const std::string r = "model.language_model.";
        add_int8_convrot(qmap, r + "embed_tokens", 16, te_h, seed);
        for (int i = 0; i < te_layers; ++i) {
            const std::string l = r + "layers." + std::to_string(i);
            qmap.emplace(l + ".input_layernorm.weight", 1.0f + synth_typed({te_h}, seed, mx::bfloat16, 0.02f));
            add_int8_convrot(qmap, l + ".self_attn.q_proj", 256, te_h, seed);
            add_int8_convrot(qmap, l + ".self_attn.k_proj", 128, te_h, seed);
            add_int8_convrot(qmap, l + ".self_attn.v_proj", 128, te_h, seed);
            add_int8_convrot(qmap, l + ".self_attn.o_proj", te_h, 256, seed);
            qmap.emplace(l + ".self_attn.q_norm.weight", 1.0f + synth_typed({128}, seed, mx::bfloat16, 0.02f));
            qmap.emplace(l + ".self_attn.k_norm.weight", 1.0f + synth_typed({128}, seed, mx::bfloat16, 0.02f));
            qmap.emplace(l + ".post_attention_layernorm.weight", 1.0f + synth_typed({te_h}, seed, mx::bfloat16, 0.02f));
            add_int8_convrot(qmap, l + ".mlp.gate_proj", 256, te_h, seed);
            add_int8_convrot(qmap, l + ".mlp.up_proj", 256, te_h, seed);
            add_int8_convrot(qmap, l + ".mlp.down_proj", te_h, 256, seed);
        }
        mx::save_safetensors((dir / "te" / "model.safetensors").string(), qmap);
    }

    DitConfig dcfg = make_synth_dit_cfg();
    dcfg.num_layers = 4;
    const auto dit_path = dir / "dit.safetensors";
    const auto dmap = build_krea2_single_file(dcfg, "model.diffusion_model.", mx::bfloat16, mx::bfloat16, true, 7900);
    mx::save_safetensors(dit_path.string(), dmap);

    const auto vae_path = dir / "vae.safetensors";
    build_minimal_qwen16_vae(vae_path, 8500);

    const auto lora_path = dir / "lora.safetensors";
    {
        std::unordered_map<std::string, Array> lmap;
        lmap.emplace("diffusion_model.blocks.0.attn.wq.lora_down.weight", synth_typed({4, dcfg.hidden_size}, seed, mx::bfloat16));
        lmap.emplace("diffusion_model.blocks.0.attn.wq.lora_up.weight", synth_typed({dcfg.hidden_size, 4}, seed, mx::bfloat16));
        lmap.emplace("diffusion_model.blocks.2.mlp.up.lora_down.weight", synth_typed({4, dcfg.hidden_size}, seed, mx::bfloat16));
        lmap.emplace("diffusion_model.blocks.2.mlp.up.lora_up.weight", synth_typed({dcfg.ffn_size, 4}, seed, mx::bfloat16));
        mx::save_safetensors(lora_path.string(), lmap);
    }

    vf::sync_current_thread_streams();
    mx::clear_cache();

    const std::string te_str = (dir / "te").string();
    const std::string dit_str = dit_path.string();
    const std::string vae_str = vae_path.string();
    const std::string lora_str = lora_path.string();
    const std::string sync_png = (dir / "sync.png").string();
    const std::string dump_sync = (dir / "dump_sync").string();
    const std::string dump_coop = (dir / "dump_coop").string();
    const std::vector<uint32_t> pos_ids = {1, 2, 3, 4, 5, 6};
    const float sigmas[2] = {1.0f, 0.0f};
    const VfKrea2Lora loras[1] = {{lora_str.c_str(), 1.0f}};

    VfKrea2Request sync_req{};
    sync_req.text_encoder = te_str.c_str();
    sync_req.transformer = dit_str.c_str();
    sync_req.vae = vae_str.c_str();
    sync_req.output = sync_png.c_str();
    sync_req.dump_stages_dir = dump_sync.c_str();
    sync_req.pos_ids = pos_ids.data();
    sync_req.pos_ids_len = pos_ids.size();
    sync_req.pos_prefix_drop = 2;
    sync_req.sigmas = sigmas;
    sync_req.sigmas_len = 2;
    sync_req.loras = loras;
    sync_req.loras_len = 1;
    sync_req.width = 32;
    sync_req.height = 32;
    sync_req.steps = 1;
    sync_req.seed = 42;

    VfKrea2Receipt sync_receipt{};
    char err[512] = {};
    check(vf_krea2_generate(&sync_req, &sync_receipt, err, sizeof(err)) == 0,
          "krea2_coop_sync_baseline_ok");

    // Pre-materialize host copies of the raw block tensors to feed through vf_krea2_run_warm_dit_layer
    struct OwnedHostTensor {
        std::string name;
        std::vector<uint8_t> bytes;
        std::vector<int32_t> shape;
        uint32_t dtype;
    };
    std::vector<std::vector<OwnedHostTensor>> per_layer_host(static_cast<size_t>(dcfg.num_layers));
    for (const auto& [name, arr] : dmap) {
        const std::string pfx = "model.diffusion_model.blocks.";
        if (!name.starts_with(pfx)) continue;
        const auto rest = name.substr(pfx.size());
        const auto dot = rest.find('.');
        if (dot == std::string::npos) continue;
        const int layer = std::stoi(rest.substr(0, dot));
        if (layer < 0 || layer >= dcfg.num_layers) continue;
        const auto tail = rest.substr(dot + 1);
        if (tail == "mod.lin" || tail.ends_with(".weight_scale") || tail.ends_with(".comfy_quant")) {
            continue;
        }
        Array c = mx::contiguous(arr);
        mx::eval(c);
        OwnedHostTensor ht;
        ht.name = name;
        ht.bytes.resize(c.nbytes());
        std::memcpy(ht.bytes.data(), c.data<uint8_t>(), c.nbytes());
        for (int s : c.shape()) ht.shape.push_back(s);
        if (c.dtype() == mx::float32) ht.dtype = VF_KREA2_DTYPE_F32;
        else if (c.dtype() == mx::bfloat16) ht.dtype = VF_KREA2_DTYPE_BF16;
        else if (c.dtype() == mx::float16) ht.dtype = VF_KREA2_DTYPE_F16;
        else if (c.dtype() == mx::int8) ht.dtype = VF_KREA2_DTYPE_I8;
        else ht.dtype = VF_KREA2_DTYPE_U8;
        per_layer_host[static_cast<size_t>(layer)].push_back(std::move(ht));
    }

    vf::image_text::reset_image_text_embed_disk_hit_count();
    VfKrea2Request coop_req = sync_req;
    coop_req.output = nullptr;
    coop_req.dump_stages_dir = dump_coop.c_str();
    VfKrea2Run* run = nullptr;
    check(vf_krea2_run_new(&coop_req, &run, err, sizeof(err)) == 0 && run != nullptr,
          "krea2_coop_run_new_ok");

    VfKrea2RunStep step{};
    VfKrea2Receipt coop_receipt{};
    int encode_ticks = 0;
    int warm_ticks = 0;
    while (!step.done) {
        if (step.stage == VF_KREA2_STAGE_PREPARE_DIT ||
            (step.stage == VF_KREA2_STAGE_WARM_RESIDENT_DIT && step.step_index < step.total_steps)) {
            const uint32_t next_layer =
                step.stage == VF_KREA2_STAGE_PREPARE_DIT ? 0u : step.step_index;
            std::vector<VfKrea2HostTensor> ffi_tensors;
            for (const auto& ht : per_layer_host[next_layer]) {
                ffi_tensors.push_back(VfKrea2HostTensor{
                    .name = ht.name.c_str(),
                    .data = ht.bytes.data(),
                    .data_len = ht.bytes.size(),
                    .shape = ht.shape.data(),
                    .ndim = ht.shape.size(),
                    .dtype = ht.dtype,
                });
            }
            const int rc = vf_krea2_run_warm_dit_layer(
                run, next_layer, ffi_tensors.data(), ffi_tensors.size(),
                &step, &coop_receipt, err, sizeof(err));
            check(rc == 0 && step.stage == VF_KREA2_STAGE_WARM_RESIDENT_DIT,
                  "krea2_coop_warm_layer_ok");
            ++warm_ticks;
            int32_t mat = -1, res = -1;
            check(vf_krea2_run_resident_layers_materialized(run, &mat, &res) == 0 &&
                      res == dcfg.num_layers && mat == static_cast<int32_t>(warm_ticks),
                  "krea2_coop_warm_materialized_count");
        } else {
            const int rc = vf_krea2_run_step(run, &step, &coop_receipt, err, sizeof(err));
            check(rc == 0, "krea2_coop_step_ok");
            if (step.stage == VF_KREA2_STAGE_ENCODE_TEXT) ++encode_ticks;
        }
    }
    check(encode_ticks == 7 && warm_ticks == dcfg.num_layers,
          "krea2_coop_encode_and_warm_tick_counts");
    check(vf::image_text::image_text_embed_disk_hit_count() >= 1,
          "krea2_coop_encode_uses_disk_embed");

    size_t rgb_len = 0;
    uint32_t out_w = 0, out_h = 0;
    check(vf_krea2_run_take_rgb8(run, nullptr, 0, &rgb_len, &out_w, &out_h, nullptr, err, sizeof(err)) == 0,
          "krea2_coop_take_query");
    std::vector<uint8_t> coop_rgb(rgb_len, 0);
    check(vf_krea2_run_take_rgb8(run, coop_rgb.data(), coop_rgb.size(), &rgb_len, &out_w, &out_h, nullptr, err, sizeof(err)) == 0,
          "krea2_coop_take_copy");
    vf_krea2_run_free(run);

    auto [sync_dump, m1] = mx::load_safetensors((dir / "dump_sync" / "krea2_stages.safetensors").string());
    auto [coop_dump, m2] = mx::load_safetensors((dir / "dump_coop" / "krea2_stages.safetensors").string());
    (void)m1;
    (void)m2;
    Array v_sync = mx::contiguous(sync_dump.at("step_0_velocity"));
    Array v_coop = mx::contiguous(coop_dump.at("step_0_velocity"));
    mx::eval(v_sync, v_coop);
    check(v_sync.shape() == v_coop.shape() && v_sync.dtype() == v_coop.dtype() &&
              std::memcmp(v_sync.data<uint8_t>(), v_coop.data<uint8_t>(), v_sync.nbytes()) == 0,
          "krea2_cooperative_warm_dit_0_ulp_step_0_velocity");

    const auto sync_rgb = read_png_rgb8(sync_png, 32, 32);
    check(sync_rgb == coop_rgb, "krea2_cooperative_warm_dit_0_pixel_diff");

    std::filesystem::remove_all(dir);
}

void test_krea2_inject_host_tensors_fp8_nested_prefix_zero_unevaluated() {
    const auto dir = std::filesystem::temp_directory_path() / "vf_krea2_fp8_inject_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto dit_path = dir / "dit_fp8.safetensors";

    // Build a full synthetic DiT with nested base_model.model.diffusion_model.* prefix,
    // replacing blocks.0.attn.wq.weight with an F8_E4M3 weight + scale + comfy_quant.
    DitConfig dcfg = make_synth_dit_cfg();
    dcfg.num_layers = 2;
    const std::string nested_pfx = "base_model.model.diffusion_model.";
    auto raw_map = build_krea2_single_file(dcfg, nested_pfx, mx::bfloat16, mx::bfloat16, true, 7900);

    const std::string wq_key = nested_pfx + "blocks.0.attn.wq.weight";
    const auto wq_shape = raw_map.at(wq_key).shape();
    const size_t wq_numel = static_cast<size_t>(wq_shape[0]) * static_cast<size_t>(wq_shape[1]);
    raw_map.erase(wq_key);

    struct RawEntry {
        std::string name;
        std::string dtype;
        std::vector<int32_t> shape;
        std::vector<uint8_t> bytes;
        uint32_t host_dtype;
        bool prefetch;
    };
    std::vector<RawEntry> entries;
    entries.reserve(raw_map.size() + 3);
    const std::string blk0_pfx = nested_pfx + "blocks.0.";
    for (const auto& [name, arr] : raw_map) {
        Array c = mx::contiguous(arr);
        mx::eval(c);
        std::string dt_str;
        uint32_t host_dt = VF_KREA2_DTYPE_F32;
        if (c.dtype() == mx::float32) {
            dt_str = "F32";
            host_dt = VF_KREA2_DTYPE_F32;
        } else if (c.dtype() == mx::bfloat16) {
            dt_str = "BF16";
            host_dt = VF_KREA2_DTYPE_BF16;
        } else if (c.dtype() == mx::float16) {
            dt_str = "F16";
            host_dt = VF_KREA2_DTYPE_F16;
        } else if (c.dtype() == mx::int8) {
            dt_str = "I8";
            host_dt = VF_KREA2_DTYPE_I8;
        } else {
            dt_str = "U8";
            host_dt = VF_KREA2_DTYPE_U8;
        }
        std::vector<int32_t> shape(c.shape().begin(), c.shape().end());
        std::vector<uint8_t> bytes(c.nbytes());
        if (c.nbytes() > 0) {
            std::memcpy(bytes.data(), c.data<uint8_t>(), c.nbytes());
        }
        const bool in_blk0 = name.starts_with(blk0_pfx);
        entries.push_back(RawEntry{name, dt_str, std::move(shape), std::move(bytes), host_dt, in_blk0});
    }

    const std::string cq_str = R"({"format":"float8_e4m3fn"})";
    std::vector<uint8_t> fp8_bytes(wq_numel, 0x38u);
    std::vector<uint8_t> scale_bytes(4, 0u);
    const float one = 1.0f;
    std::memcpy(scale_bytes.data(), &one, 4);
    std::vector<uint8_t> cq_bytes(cq_str.begin(), cq_str.end());
    entries.push_back(RawEntry{
        wq_key, "F8_E4M3", {wq_shape[0], wq_shape[1]}, std::move(fp8_bytes), VF_KREA2_DTYPE_U8, true,
    });
    entries.push_back(RawEntry{
        nested_pfx + "blocks.0.attn.wq.weight_scale", "F32", {1}, std::move(scale_bytes), VF_KREA2_DTYPE_F32, false,
    });
    entries.push_back(RawEntry{
        nested_pfx + "blocks.0.attn.wq.comfy_quant", "U8", {static_cast<int32_t>(cq_bytes.size())},
        std::move(cq_bytes), VF_KREA2_DTYPE_U8, false,
    });

    std::string header = "{";
    size_t offset = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (i > 0) header += ",";
        const auto& e = entries[i];
        const size_t end = offset + e.bytes.size();
        header += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (size_t d = 0; d < e.shape.size(); ++d) {
            if (d > 0) header += ",";
            header += std::to_string(e.shape[d]);
        }
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(end) + "]}";
        offset = end;
    }
    header += "}";
    {
        std::ofstream out(dit_path, std::ios::binary);
        const uint64_t hlen = static_cast<uint64_t>(header.size());
        out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
        out.write(header.data(), static_cast<std::streamsize>(header.size()));
        for (const auto& e : entries) {
            out.write(reinterpret_cast<const char*>(e.bytes.data()),
                      static_cast<std::streamsize>(e.bytes.size()));
        }
    }

    std::vector<VfKrea2HostTensor> prefetched;
    bool saw_fp8 = false;
    bool saw_mod_lin = false;
    for (const auto& e : entries) {
        if (!e.prefetch) continue;
        if (e.name == wq_key) saw_fp8 = true;
        if (e.name == blk0_pfx + "mod.lin") saw_mod_lin = true;
        prefetched.push_back(VfKrea2HostTensor{
            .name = e.name.c_str(),
            .data = e.bytes.data(),
            .data_len = e.bytes.size(),
            .shape = e.shape.data(),
            .ndim = e.shape.size(),
            .dtype = e.host_dtype,
        });
    }
    check(saw_fp8 && saw_mod_lin, "krea2_inject_fp8_nested_prefix_prepared_inputs");
    const size_t remaining = count_unevaluated_dit_layer_tensors_after_inject(
        dit_path, 0, prefetched.data(), prefetched.size());
    check(remaining == 0, "krea2_inject_fp8_nested_prefix_leaves_zero_unevaluated");

    std::filesystem::remove_all(dir);
}

struct ScopedEnvVar {
    const char* name;
    bool had_old = false;
    std::string old_val;

    ScopedEnvVar(const char* n, const char* v) : name(n) {
        if (const char* cur = std::getenv(name)) {
            had_old = true;
            old_val = cur;
        }
        if (v != nullptr) {
            setenv(name, v, 1);
        } else {
            unsetenv(name);
        }
    }

    ~ScopedEnvVar() {
        if (had_old) {
            setenv(name, old_val.c_str(), 1);
        } else {
            unsetenv(name);
        }
    }
};

void test_krea2_fused_quant_vs_unfused_0_ulp() {
    auto run_case = [](int ffn_size, bool with_lora, const char* label) {
        DitConfig cfg = make_synth_dit_cfg();
        cfg.num_layers = 2;
        cfg.ffn_size = ffn_size;
        auto raw = build_krea2_single_file(cfg, "", mx::bfloat16, mx::bfloat16, true,
                                           static_cast<uint32_t>(7100 + ffn_size));
        Weights w;
        normalize_krea2_tensors(raw, w, &cfg);

        uint32_t seed = static_cast<uint32_t>(7500 + ffn_size);
        LoraBypassMap bypass;
        if (with_lora) {
            std::unordered_map<std::string, Array> lmap;
            lmap.emplace("diffusion_model.blocks.0.attn.wo.lora_down.weight",
                         synth_typed({4, cfg.hidden_size}, seed, mx::bfloat16));
            lmap.emplace("diffusion_model.blocks.0.attn.wo.lora_up.weight",
                         synth_typed({cfg.hidden_size, 4}, seed, mx::bfloat16));
            lmap.emplace("diffusion_model.blocks.1.mlp.down.lora_down.weight",
                         synth_typed({4, cfg.ffn_size}, seed, mx::bfloat16));
            lmap.emplace("diffusion_model.blocks.1.mlp.down.lora_up.weight",
                         synth_typed({cfg.hidden_size, 4}, seed, mx::bfloat16));
            apply_lora_tensors(w, lmap, 0.5f, &bypass);
        }

        const Array txt = synth_typed({5, cfg.hidden_size}, seed, mx::bfloat16, 0.2f);
        const Array lat = synth_f32({1, 16, 4, 6}, seed, 0.3f);
        const auto rope = build_3d_interleaved_rope(2, 3, cfg);
        const LoraBypassMap* lptr = with_lora ? &bypass : nullptr;

        Array v_fused(0.0f);
        {
            ScopedEnvVar enable_fused("VESPERFORGE_KREA2_FUSED_QUANT", nullptr);
            v_fused = dit_forward_step(w, lat, txt, rope, 0.7f, cfg, lptr);
        }
        Array v_unfused(0.0f);
        {
            ScopedEnvVar disable_fused("VESPERFORGE_KREA2_FUSED_QUANT", "0");
            v_unfused = dit_forward_step(w, lat, txt, rope, 0.7f, cfg, lptr);
        }

        check(bit_equal_f32(v_fused, v_unfused), label);
    };

    // No-LoRA fused vs VESPERFORGE_KREA2_FUSED_QUANT=0 on both reg (K=512) and twopass (K=9728) FFN.
    run_case(512, false, "krea2_fused_quant_reg_no_lora_vs_unfused_0_ulp");
    run_case(9728, false, "krea2_fused_quant_twopass_no_lora_vs_unfused_0_ulp");
    // With LoRA on attn.wo / mlp.down (bypasses fused quant) vs VESPERFORGE_KREA2_FUSED_QUANT=0.
    run_case(512, true, "krea2_fused_quant_with_lora_vs_unfused_0_ulp");

    // Quantized txtfusion.* blocks in run_text_fusion_and_txt_in: fused vs VESPERFORGE_KREA2_FUSED_QUANT=0.
    {
        DitConfig cfg = make_synth_dit_cfg();
        auto raw = build_krea2_single_file(cfg, "", mx::bfloat16, mx::bfloat16, false, 7800);
        uint32_t seed = 7900;
        const int td = cfg.text_hidden_size;
        const int tf_qd = cfg.text_fusion_num_heads * cfg.text_fusion_head_dim;
        const int tf_ff = cfg.text_fusion_ffn_size;
        auto quantize_tf_linear = [&](const std::string& p, int n, int k) {
            raw.erase(p + ".weight");
            add_int8_convrot(raw, p, n, k, seed);
        };
        for (const char* group : {"txtfusion.layerwise_blocks", "txtfusion.refiner_blocks"}) {
            const int count = std::string(group) == "txtfusion.layerwise_blocks"
                ? cfg.num_layerwise_blocks
                : cfg.num_refiner_blocks;
            for (int i = 0; i < count; ++i) {
                const std::string p = std::string(group) + "." + std::to_string(i);
                quantize_tf_linear(p + ".attn.wo", td, tf_qd);
                quantize_tf_linear(p + ".mlp.down", td, tf_ff);
            }
        }
        Weights w;
        normalize_krea2_tensors(raw, w, &cfg);
        const Array taps = synth_typed({5, cfg.num_taps, td}, seed, mx::bfloat16, 0.2f);
        Array txt_fused(0.0f);
        {
            ScopedEnvVar enable_fused("VESPERFORGE_KREA2_FUSED_QUANT", nullptr);
            txt_fused = run_text_fusion_and_txt_in(w, taps, cfg);
        }
        Array txt_unfused(0.0f);
        {
            ScopedEnvVar disable_fused("VESPERFORGE_KREA2_FUSED_QUANT", "0");
            txt_unfused = run_text_fusion_and_txt_in(w, taps, cfg);
        }
        check(bit_equal_f32(txt_fused, txt_unfused), "krea2_txtfusion_quantized_fused_quant_vs_unfused_0_ulp");
    }
}

void test_krea2_fused_qk_norm_rope_0_ulp() {
    auto stock_qk_norm_rope = [](const Array& q,
                                 const Array& k,
                                 const Array& q_w,
                                 const Array& k_w,
                                 const Rope3DTable& rope,
                                 int l_txt,
                                 float eps,
                                 bool output_bhld) -> std::pair<Array, Array> {
        const int seq = q.shape(0);
        const int hq = q.shape(1);
        const int hkv = k.shape(1);
        const int dh = q.shape(2);
        auto qn = zero_center_rms_norm(q, q_w, eps);
        auto kn = zero_center_rms_norm(k, k_w, eps);
        const int l_img = seq - l_txt;
        if (l_img > 0) {
            if (l_txt > 0) {
                const auto q_txt = mx::slice(qn, {0, 0, 0}, {l_txt, hq, dh});
                const auto q_img = apply_3d_interleaved_rope_fp32(
                    mx::slice(qn, {l_txt, 0, 0}, {seq, hq, dh}), rope);
                qn = mx::concatenate({q_txt, q_img}, 0);

                const auto k_txt = mx::slice(kn, {0, 0, 0}, {l_txt, hkv, dh});
                const auto k_img = apply_3d_interleaved_rope_fp32(
                    mx::slice(kn, {l_txt, 0, 0}, {seq, hkv, dh}), rope);
                kn = mx::concatenate({k_txt, k_img}, 0);
            } else {
                qn = apply_3d_interleaved_rope_fp32(qn, rope);
                kn = apply_3d_interleaved_rope_fp32(kn, rope);
            }
        }
        if (output_bhld) {
            qn = mx::transpose(mx::expand_dims(qn, 0), {0, 2, 1, 3});
            kn = mx::transpose(mx::expand_dims(kn, 0), {0, 2, 1, 3});
        }
        return {std::move(qn), std::move(kn)};
    };

    auto bit_equal_typed = [](const Array& a, const Array& b) {
        if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
            return false;
        }
        const auto ac = mx::contiguous(a);
        const auto bc = mx::contiguous(b);
        const mx::Dtype view_dt = a.dtype() == mx::float32 ? mx::uint32 : mx::uint16;
        const auto eq = mx::array_equal(mx::view(ac, view_dt), mx::view(bc, view_dt));
        mx::eval(eq);
        return eq.item<bool>();
    };

    // Poison the MLX Metal allocator pool with NaN buffers before launching the fused kernel.
    {
        std::vector<Array> poison;
        for (int i = 0; i < 4; ++i) {
            poison.push_back(mx::full({64, 48, 128}, std::numeric_limits<float>::quiet_NaN(), mx::float32));
            poison.push_back(mx::full({64, 48, 128}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16));
        }
        mx::eval(poison);
        poison.clear();
    }

    struct Case {
        const char* name;
        int hq;
        int hkv;
        int dh;
        int l_txt;
        int hp;
        int wp;
        mx::Dtype dt;
        mx::Dtype wdt;
        bool bhld;
    };
    const Case cases[] = {
        {"krea2_48_12_d128_bf16_wbf16_bhld", 48, 12, 128, 7, 3, 4, mx::bfloat16, mx::bfloat16, true},
        {"krea2_48_12_d128_bf16_wf32_bhld", 48, 12, 128, 5, 2, 3, mx::bfloat16, mx::float32, true},
        {"krea2_48_12_d128_bf16_lhd", 48, 12, 128, 4, 2, 2, mx::bfloat16, mx::bfloat16, false},
        {"krea2_48_12_d128_f32_bhld", 48, 12, 128, 3, 2, 3, mx::float32, mx::float32, true},
        {"krea2_16_4_d64_f16_bhld", 16, 4, 64, 2, 2, 2, mx::float16, mx::float16, true},
        {"krea2_8_2_d32_bf16_bhld", 8, 2, 32, 3, 2, 2, mx::bfloat16, mx::bfloat16, true},
        {"krea2_ltxt0_all_img_bf16", 12, 3, 128, 0, 2, 3, mx::bfloat16, mx::bfloat16, true},
        {"krea2_ltxt1_boundary_bf16", 12, 3, 128, 1, 2, 2, mx::bfloat16, mx::bfloat16, true},
        {"krea2_all_txt_limg0_bf16", 12, 3, 128, 6, 0, 0, mx::bfloat16, mx::bfloat16, true},
    };

    uint32_t seed = 9100;
    for (const auto& tc : cases) {
        const int l_img = tc.hp * tc.wp;
        const int seq = tc.l_txt + l_img;
        DitConfig rcfg{};
        rcfg.head_dim = tc.dh;
        if (tc.dh == 128) {
            rcfg.rope_axes_dim = {32, 48, 48};
        } else if (tc.dh == 64) {
            rcfg.rope_axes_dim = {16, 24, 24};
        } else {
            rcfg.rope_axes_dim = {8, 12, 12};
        }
        Rope3DTable rope;
        if (l_img > 0) {
            rope = build_3d_interleaved_rope(tc.hp, tc.wp, rcfg);
        } else {
            rope.half_dim = tc.dh / 2;
            rope.cos = mx::zeros({0, 1, rope.half_dim}, mx::float32);
            rope.sin = mx::zeros({0, 1, rope.half_dim}, mx::float32);
        }
        const Array q = synth_typed({seq, tc.hq, tc.dh}, seed, tc.dt, 0.7f);
        const Array k = synth_typed({seq, tc.hkv, tc.dh}, seed, tc.dt, 0.7f);
        const Array qw = synth_typed({tc.dh}, seed, tc.wdt, 0.25f);
        const Array kw = synth_typed({tc.dh}, seed, tc.wdt, 0.25f);
        const auto [qf, kf] = qk_zero_center_norm_3d_interleaved_rope_fused(
            q, k, qw, kw, rope, tc.l_txt, 1e-5f, tc.bhld);
        const auto [qs, ks] = stock_qk_norm_rope(q, k, qw, kw, rope, tc.l_txt, 1e-5f, tc.bhld);
        const bool ok = bit_equal_typed(qf, qs) && bit_equal_typed(kf, ks);
        check(ok, tc.name);
    }

    // Special values: all-zero rows, +Inf, -Inf, and NaN rows must match stock behavior
    // (0 ULP on finite rows, identical non-finite propagation on NaN/Inf rows).
    {
        DitConfig rcfg{};
        rcfg.head_dim = 128;
        rcfg.rope_axes_dim = {32, 48, 48};
        const auto rope = build_3d_interleaved_rope(2, 2, rcfg); // l_img = 4
        const int l_txt = 2;
        const int seq = l_txt + 4;
        std::vector<float> q_host(static_cast<size_t>(seq * 4 * 128), 0.0f);
        std::vector<float> k_host(static_cast<size_t>(seq * 2 * 128), 0.0f);
        // Row 0 (txt): all zeros; Row 1 (txt): +Inf; Row 2 (img): all zeros;
        // Row 3 (img): -Inf; Row 4 (img): NaN; Row 5 (img): finite non-zero.
        q_host[1 * 4 * 128 + 0] = std::numeric_limits<float>::infinity();
        q_host[3 * 4 * 128 + 3] = -std::numeric_limits<float>::infinity();
        q_host[4 * 4 * 128 + 5] = std::numeric_limits<float>::quiet_NaN();
        for (int c = 0; c < 128; ++c) {
            q_host[5 * 4 * 128 + c] = 0.05f * static_cast<float>(c - 64);
            k_host[5 * 2 * 128 + c] = -0.04f * static_cast<float>(c - 64);
        }
        k_host[1 * 2 * 128 + 1] = std::numeric_limits<float>::quiet_NaN();
        k_host[3 * 2 * 128 + 2] = std::numeric_limits<float>::infinity();
        const Array q = mx::astype(Array(q_host.data(), {seq, 4, 128}, mx::float32), mx::bfloat16);
        const Array k = mx::astype(Array(k_host.data(), {seq, 2, 128}, mx::float32), mx::bfloat16);
        const Array qw = synth_typed({128}, seed, mx::bfloat16, 0.2f);
        const Array kw = synth_typed({128}, seed, mx::bfloat16, 0.2f);
        const auto [qf, kf] = qk_zero_center_norm_3d_interleaved_rope_fused(
            q, k, qw, kw, rope, l_txt, 1e-5f, true);
        const auto [qs, ks] = stock_qk_norm_rope(q, k, qw, kw, rope, l_txt, 1e-5f, true);
        auto match_with_nan = [](const Array& a, const Array& b) {
            const auto ac = mx::contiguous(mx::astype(a, mx::float32));
            const auto bc = mx::contiguous(mx::astype(b, mx::float32));
            mx::eval(ac, bc);
            const auto* ap = ac.data<float>();
            const auto* bp = bc.data<float>();
            for (size_t i = 0; i < ac.size(); ++i) {
                if (std::isnan(ap[i]) || std::isnan(bp[i])) {
                    if (!(std::isnan(ap[i]) && std::isnan(bp[i]))) {
                        return false;
                    }
                } else if (std::memcmp(&ap[i], &bp[i], sizeof(float)) != 0) {
                    return false;
                }
            }
            return true;
        };
        check(match_with_nan(qf, qs) && match_with_nan(kf, ks),
              "krea2_fused_rope_zero_inf_nan_parity");
    }

    // Unsupported shape (D = 96) and mismatched norm scale dtypes reject direct fused call,
    // and dit_forward_step falls back to stock at 0 ULP when norm scale dtypes differ.
    {
        Rope3DTable rope96;
        rope96.half_dim = 48;
        rope96.cos = mx::ones({2, 1, 48}, mx::float32);
        rope96.sin = mx::zeros({2, 1, 48}, mx::float32);
        bool threw_d96 = false;
        try {
            (void)qk_zero_center_norm_3d_interleaved_rope_fused(
                mx::zeros({3, 4, 96}, mx::bfloat16),
                mx::zeros({3, 2, 96}, mx::bfloat16),
                mx::zeros({96}, mx::bfloat16),
                mx::zeros({96}, mx::bfloat16),
                rope96, 1, 1e-5f, true);
        } catch (const std::invalid_argument&) {
            threw_d96 = true;
        }
        check(threw_d96, "krea2_fused_rope_rejects_unsupported_d96");

        DitConfig cfg = make_synth_dit_cfg();
        cfg.num_layers = 1;
        auto raw = build_krea2_single_file(cfg, "", mx::bfloat16, mx::bfloat16, false, 9350);
        Weights w;
        normalize_krea2_tensors(raw, w, &cfg);
        w.tensors.insert_or_assign(
            "blocks.0.attn.knorm.scale",
            mx::astype(w.get("blocks.0.attn.knorm.scale"), mx::float32));
        const Array txt = synth_typed({4, cfg.hidden_size}, seed, mx::bfloat16, 0.2f);
        const Array lat = synth_f32({1, 16, 4, 6}, seed, 0.3f);
        const auto rope = build_3d_interleaved_rope(2, 3, cfg);
        Array v_default(0.0f);
        {
            ScopedEnvVar enable_rope("VESPERFORGE_KREA2_FUSED_ROPE", nullptr);
            v_default = dit_forward_step(w, lat, txt, rope, 0.65f, cfg);
        }
        Array v_stock(0.0f);
        {
            ScopedEnvVar disable_rope("VESPERFORGE_KREA2_FUSED_ROPE", "0");
            v_stock = dit_forward_step(w, lat, txt, rope, 0.65f, cfg);
        }
        check(bit_equal_f32(v_default, v_stock),
              "krea2_dit_mismatched_norm_dtype_fallback_0_ulp");
    }

    // End-to-end dit_forward_step A/B: default fused vs VESPERFORGE_KREA2_FUSED_ROPE=0.
    for (const bool quant : {false, true}) {
        DitConfig cfg = make_synth_dit_cfg();
        cfg.num_layers = 2;
        auto raw = build_krea2_single_file(cfg, "", mx::bfloat16, mx::bfloat16, quant, quant ? 9400 : 9500);
        Weights w;
        normalize_krea2_tensors(raw, w, &cfg);
        const Array txt = synth_typed({5, cfg.hidden_size}, seed, mx::bfloat16, 0.2f);
        const Array lat = synth_f32({1, 16, 4, 6}, seed, 0.3f);
        const auto rope = build_3d_interleaved_rope(2, 3, cfg);

        Array v_fused(0.0f);
        {
            ScopedEnvVar enable_rope("VESPERFORGE_KREA2_FUSED_ROPE", nullptr);
            v_fused = dit_forward_step(w, lat, txt, rope, 0.65f, cfg);
        }
        Array v_stock(0.0f);
        {
            ScopedEnvVar disable_rope("VESPERFORGE_KREA2_FUSED_ROPE", "0");
            v_stock = dit_forward_step(w, lat, txt, rope, 0.65f, cfg);
        }
        check(bit_equal_f32(v_fused, v_stock),
              quant ? "krea2_dit_fused_rope_i8_vs_stock_0_ulp"
                    : "krea2_dit_fused_rope_bf16_vs_stock_0_ulp");
    }
}

void write_safetensors_with_f8_e4m3(
    const std::filesystem::path& path,
    const std::unordered_map<std::string, Array>& tensors,
    const std::set<std::string>& f8_keys,
    const std::unordered_map<std::string, std::string>& metadata = {}) {
    struct Entry {
        std::string key;
        std::string dtype;
        std::vector<int> shape;
        std::vector<uint8_t> bytes;
    };
    std::vector<Entry> entries;
    entries.reserve(tensors.size());
    for (const auto& [k, arr] : tensors) {
        Array c = mx::contiguous(arr);
        mx::eval(c);
        Entry e;
        e.key = k;
        e.shape.assign(c.shape().begin(), c.shape().end());
        if (f8_keys.contains(k)) {
            e.dtype = "F8_E4M3";
        } else if (c.dtype() == mx::bfloat16) {
            e.dtype = "BF16";
        } else if (c.dtype() == mx::float32) {
            e.dtype = "F32";
        } else if (c.dtype() == mx::float16) {
            e.dtype = "F16";
        } else if (c.dtype() == mx::uint8) {
            e.dtype = "U8";
        } else if (c.dtype() == mx::int8) {
            e.dtype = "I8";
        } else {
            throw std::runtime_error("unexpected dtype in test safetensors writer");
        }
        e.bytes.resize(c.nbytes());
        std::memcpy(e.bytes.data(), c.data<uint8_t>(), c.nbytes());
        entries.push_back(std::move(e));
    }
    std::sort(entries.begin(), entries.end(),
              [](const Entry& a, const Entry& b) { return a.key < b.key; });

    auto json_escape = [](const std::string& s) {
        std::string out;
        out.reserve(s.size() + 8);
        for (char c : s) {
            if (c == '"' || c == '\\') out.push_back('\\');
            out.push_back(c);
        }
        return out;
    };
    std::string header = "{";
    bool need_comma = false;
    if (!metadata.empty()) {
        header += "\"__metadata__\":{";
        bool first_m = true;
        for (const auto& [mk, mv] : metadata) {
            if (!first_m) header += ",";
            first_m = false;
            header += "\"" + json_escape(mk) + "\":\"" + json_escape(mv) + "\"";
        }
        header += "}";
        need_comma = true;
    }
    size_t offset = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (need_comma || i > 0) header += ",";
        need_comma = false;
        const auto& e = entries[i];
        header += "\"" + e.key + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (size_t d = 0; d < e.shape.size(); ++d) {
            if (d > 0) header += ",";
            header += std::to_string(e.shape[d]);
        }
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
                  std::to_string(offset + e.bytes.size()) + "]}";
        offset += e.bytes.size();
    }
    header += "}";

    std::ofstream out(path, std::ios::binary);
    const uint64_t hlen = static_cast<uint64_t>(header.size());
    out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& e : entries) {
        out.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
    }
}

void test_krea2_real_f8_e4m3_safetensors_e2e_and_lora_bypass() {
    DitConfig cfg = make_synth_dit_cfg();
    cfg.num_layers = 2;
    auto dense_map = build_krea2_single_file(cfg, "model.diffusion_model.", mx::bfloat16, mx::bfloat16, false, 9600);
    auto fp8_map = dense_map;
    std::set<std::string> f8_keys;

    // Quantize block 0 projections to scaled F8_E4M3 (per-row and scalar) and block 1 to 128x128 block-FP8.
    const std::vector<std::string> targets = {
        "blocks.0.attn.wq", "blocks.0.attn.wk", "blocks.0.attn.wv", "blocks.0.attn.wo",
        "blocks.0.mlp.gate", "blocks.0.mlp.up", "blocks.0.mlp.down",
        "blocks.1.attn.wq", "blocks.1.mlp.gate", "blocks.1.mlp.down",
    };
    for (size_t idx = 0; idx < targets.size(); ++idx) {
        const std::string full_prefix = "model.diffusion_model." + targets[idx];
        const std::string wkey = full_prefix + ".weight";
        const Array w_bf16 = dense_map.at(wkey);
        const int n = w_bf16.shape(0);
        const int k = w_bf16.shape(1);
        const bool is_block = targets[idx].starts_with("blocks.1.");
        if (is_block) {
            const auto q = vf::image_proj::quantize_fp8_block128(w_bf16);
            // Build per-(128x128) block scale by taking max over each 128-row slice.
            const int nb = (n + 127) / 128;
            const int kb = (k + 127) / 128;
            const Array wf = mx::contiguous(mx::astype(w_bf16, mx::float32));
            mx::eval(wf);
            const float* wp = wf.data<float>();
            std::vector<uint8_t> qv(static_cast<size_t>(n) * k, 0);
            std::vector<float> sv(static_cast<size_t>(nb) * kb, 1.0f);
            for (int rblk = 0; rblk < nb; ++rblk) {
                const int r0 = rblk * 128;
                const int r1 = std::min(r0 + 128, n);
                for (int cblk = 0; cblk < kb; ++cblk) {
                    const int c0 = cblk * 128;
                    const int c1 = std::min(c0 + 128, k);
                    float amax = 0.0f;
                    for (int r = r0; r < r1; ++r) {
                        for (int c = c0; c < c1; ++c) {
                            amax = std::fmax(amax, std::fabs(wp[static_cast<size_t>(r) * k + c]));
                        }
                    }
                    const float sc = std::fmax(amax / 448.0f, 1e-6f);
                    sv[static_cast<size_t>(rblk) * kb + cblk] = sc;
                    const float inv = 1.0f / sc;
                    for (int r = r0; r < r1; ++r) {
                        for (int c = c0; c < c1; ++c) {
                            qv[static_cast<size_t>(r) * k + c] =
                                vf::metal41::encode_fp8_e4m3fn(wp[static_cast<size_t>(r) * k + c] * inv);
                        }
                    }
                }
            }
            const Array q_arr(qv.data(), {n, k}, mx::uint8);
            const Array s_arr(sv.data(), {nb, kb}, mx::float32);
            fp8_map.insert_or_assign(wkey, q_arr);
            fp8_map.insert_or_assign(full_prefix + ".weight_scale_inv", s_arr);
            f8_keys.insert(wkey);

            // Replace dense reference weight with exact dequantized FP8 weight so parity is exact.
            const Array row_idx = mx::floor_divide(mx::arange(0, n, mx::int32), Array(128, mx::int32));
            const Array ws_rows = mx::take(s_arr, row_idx, 0);
            const Array col_idx = mx::floor_divide(mx::arange(0, k, mx::int32), Array(128, mx::int32));
            const Array ws_full = mx::take(ws_rows, col_idx, 1);
            dense_map.insert_or_assign(wkey, mx::astype(vf::image_proj::decode_fp8_e4m3fn_array(q_arr) * ws_full, mx::bfloat16));
            (void)q;
        } else if (idx == 0) {
            // Per-tensor scalar scale
            const Array wf = mx::contiguous(mx::astype(w_bf16, mx::float32));
            mx::eval(wf);
            const float* wp = wf.data<float>();
            float amax = 0.0f;
            for (size_t i = 0; i < wf.size(); ++i) amax = std::fmax(amax, std::fabs(wp[i]));
            const float sc = std::fmax(amax / 448.0f, 1e-6f);
            const float inv = 1.0f / sc;
            std::vector<uint8_t> qv(wf.size());
            for (size_t i = 0; i < wf.size(); ++i) qv[i] = vf::metal41::encode_fp8_e4m3fn(wp[i] * inv);
            const Array q_arr(qv.data(), {n, k}, mx::uint8);
            const Array s_arr(sc, mx::float32);
            fp8_map.insert_or_assign(wkey, q_arr);
            fp8_map.insert_or_assign(full_prefix + ".weight_scale", s_arr);
            f8_keys.insert(wkey);
            dense_map.insert_or_assign(wkey, mx::astype(vf::image_proj::decode_fp8_e4m3fn_array(q_arr) * s_arr, mx::bfloat16));
        } else {
            // Per-row scale
            const auto q = vf::image_proj::quantize_fp8_per_row(w_bf16);
            fp8_map.insert_or_assign(wkey, q.x_q);
            fp8_map.insert_or_assign(full_prefix + ".weight_scale", q.x_scale);
            f8_keys.insert(wkey);
            dense_map.insert_or_assign(wkey, mx::astype(vf::image_proj::decode_fp8_e4m3fn_array(q.x_q) * q.x_scale, mx::bfloat16));
        }
    }

    const auto dir = std::filesystem::temp_directory_path() /
        ("vf_krea2_fp8_e2e_" + std::to_string(static_cast<long>(getpid())));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto fp8_path = dir / "krea2_fp8_e4m3.safetensors";
    write_safetensors_with_f8_e4m3(fp8_path, fp8_map, f8_keys);

    DitConfig loaded_cfg{};
    Weights w_fp8 = load_krea2_dit_weights(fp8_path, loaded_cfg);
    Weights w_dense;
    DitConfig dense_cfg{};
    normalize_krea2_tensors(dense_map, w_dense, &dense_cfg);

    check(vf::image_proj::classify_layer(w_fp8, "blocks.0.attn.wq") == vf::image_proj::StorageKind::Fp8Scaled &&
              vf::image_proj::classify_layer(w_fp8, "blocks.0.mlp.gate") == vf::image_proj::StorageKind::Fp8PerRow &&
              vf::image_proj::classify_layer(w_fp8, "blocks.1.attn.wq") == vf::image_proj::StorageKind::Fp8Block128,
          "krea2_f8_e4m3_safetensors_loads_and_classifies_all_fp8_modes");

    uint32_t seed = 9700;
    const Array txt = synth_typed({5, loaded_cfg.hidden_size}, seed, mx::bfloat16, 0.2f);
    const Array lat = synth_f32({1, 16, 4, 6}, seed, 0.3f);
    const auto rope = build_3d_interleaved_rope(2, 3, loaded_cfg);

    const Array out_fp8 = dit_forward_step(w_fp8, lat, txt, rope, 0.5f, loaded_cfg);
    const Array out_dense = dit_forward_step(w_dense, lat, txt, rope, 0.5f, dense_cfg);
    const float diff = max_abs_diff_f32(out_fp8, out_dense);
    const float ref_mag = mx::max(mx::abs(mx::astype(out_dense, mx::float32))).item<float>();
    check(diff <= std::max(0.125f, 1.5e-2f * ref_mag), "krea2_f8_e4m3_dit_forward_matches_dequantized_dense");

    // LoRA targeting an FP8 layer must route via LoraBypassMap without mutating uint8 weights.
    const Array wq_before = mx::copy(w_fp8.get("blocks.0.attn.wq.weight"));
    mx::eval(wq_before);
    std::unordered_map<std::string, Array> lora_map;
    lora_map.emplace("diffusion_model.blocks.0.attn.wq.lora_down.weight",
                     synth_typed({4, loaded_cfg.hidden_size}, seed, mx::bfloat16, 0.15f));
    lora_map.emplace("diffusion_model.blocks.0.attn.wq.lora_up.weight",
                     synth_typed({loaded_cfg.hidden_size, 4}, seed, mx::bfloat16, 0.15f));
    LoraBypassMap fp8_bypasses;
    apply_lora_tensors(w_fp8, lora_map, 1.0f, &fp8_bypasses);
    apply_lora_tensors(w_dense, lora_map, 1.0f, nullptr);

    const bool wq_unchanged = mx::array_equal(wq_before, w_fp8.get("blocks.0.attn.wq.weight")).item<bool>();
    const Array out_fp8_lora = dit_forward_step(w_fp8, lat, txt, rope, 0.5f, loaded_cfg, &fp8_bypasses);
    const Array out_dense_lora = dit_forward_step(w_dense, lat, txt, rope, 0.5f, dense_cfg);
    const float lora_diff = max_abs_diff_f32(out_fp8_lora, out_dense_lora);
    const float lora_ref_mag = mx::max(mx::abs(mx::astype(out_dense_lora, mx::float32))).item<float>();
    const float lora_effect = max_abs_diff_f32(out_fp8_lora, out_fp8);
    check(wq_unchanged && fp8_bypasses.contains("blocks.0.attn.wq") &&
              lora_effect > 0.5f && lora_diff <= std::max(0.125f, 1.5e-2f * lora_ref_mag),
          "krea2_f8_e4m3_lora_routes_through_bypass_without_mutating_u8_weight");

    std::filesystem::remove_all(dir);
}

void test_krea2_resident_budget_and_headroom() {
    constexpr size_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    check(krea2_resident_budget_bytes(0) == 0, "krea2_resident_budget_zero");

    struct Case {
        const char* name;
        size_t working_set;
        size_t min_budget;
        size_t max_budget;
        size_t min_headroom;
        bool exact_88_pct;
    };
    const std::array<Case, 11> cases = {{
        {"ws_8g", 8ULL * kGiB, 5ULL * kGiB, 7ULL * kGiB, 2ULL * kGiB, false},
        {"ws_10g", 10ULL * kGiB, 7ULL * kGiB, 8ULL * kGiB, (25ULL * kGiB) / 10ULL, false},
        {"ws_10_67g_16g_host_low", (32ULL * kGiB) / 3ULL, (77ULL * kGiB) / 10ULL, (80ULL * kGiB) / 10ULL,
         (28ULL * kGiB) / 10ULL, false},
        {"ws_12g_16g_host_high", 12ULL * kGiB, (82ULL * kGiB) / 10ULL, (85ULL * kGiB) / 10ULL,
         (35ULL * kGiB) / 10ULL, false},
        {"ws_16g_24g_host_low", 16ULL * kGiB, 11ULL * kGiB, 13ULL * kGiB, 4ULL * kGiB, false},
        {"ws_18g_24g_host_high", 18ULL * kGiB, 13ULL * kGiB, 15ULL * kGiB, 3ULL * kGiB, false},
        {"ws_21_33g_32g_host_low", (64ULL * kGiB) / 3ULL, 18ULL * kGiB, 19ULL * kGiB, 2ULL * kGiB, true},
        {"ws_24g_32g_host_high", 24ULL * kGiB, 21ULL * kGiB, 22ULL * kGiB, 2ULL * kGiB, true},
        {"ws_32g", 32ULL * kGiB, 28ULL * kGiB, 29ULL * kGiB, 3ULL * kGiB, true},
        {"ws_48g_64g_host", 48ULL * kGiB, 42ULL * kGiB, 43ULL * kGiB, 5ULL * kGiB, true},
        {"ws_64g", 64ULL * kGiB, 56ULL * kGiB, 57ULL * kGiB, 7ULL * kGiB, true},
    }};

    size_t prev_budget = 0;
    for (const auto& tc : cases) {
        const size_t budget = krea2_resident_budget_bytes(tc.working_set);
        const size_t base88 = (tc.working_set / 100u) * 88u;
        const size_t headroom = tc.working_set - budget;
        const bool ok = budget > prev_budget &&
                        budget <= base88 &&
                        budget >= tc.min_budget &&
                        budget <= tc.max_budget &&
                        headroom >= tc.min_headroom &&
                        (tc.exact_88_pct ? budget == base88 : budget < base88);
        check(ok, (std::string("krea2_resident_budget_") + tc.name).c_str());
        prev_budget = budget;
    }

    // Scaled 28-layer check mirroring 16 GB host (10.67-12.0 GiB working set) vs ~11.34 GiB DiT:
    // low-memory headroom brings 512x512 from 23 layers down to 16-18 and drops further at 2048x2048.
    DitConfig cfg = make_synth_dit_cfg();
    cfg.num_layers = 28;
    cfg.hidden_size = 256;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 1;
    cfg.head_dim = 128;
    cfg.ffn_size = 256;
    const auto dir = std::filesystem::temp_directory_path() /
                     ("vf_krea2_budget_" + std::to_string(static_cast<long>(getpid())));
    std::filesystem::create_directories(dir);
    const auto dit_path = dir / "dit_28l.safetensors";
    mx::save_safetensors(
        dit_path.string(),
        build_krea2_single_file(cfg, "model.diffusion_model.", mx::bfloat16, mx::bfloat16, false, 9900));

    DitConfig loaded_cfg = cfg;
    Weights w = load_krea2_dit_weights(dit_path, loaded_cfg);
    unload_text_fusion(w);
    unload_timestep_mlp(w);

    size_t total = 0;
    for (const auto& [_, value] : w.tensors) {
        total += value.nbytes();
    }
    constexpr double kRealDitBytes = 11.34 * static_cast<double>(kGiB);
    auto scale_bytes = [&](size_t real_bytes) -> size_t {
        return static_cast<size_t>(
            (static_cast<double>(real_bytes) / kRealDitBytes) * static_cast<double>(total));
    };
    const size_t act_512 = scale_bytes(300ULL * 1024ULL * 1024ULL);
    const size_t act_2048 = scale_bytes(4500ULL * 1024ULL * 1024ULL);

    const int old_12g_512 = dit_resident_layers(w, loaded_cfg, act_512, scale_bytes(((12ULL * kGiB) / 100u) * 88u));
    const int new_10_67g_512 =
        dit_resident_layers(w, loaded_cfg, act_512, scale_bytes(krea2_resident_budget_bytes((32ULL * kGiB) / 3ULL)));
    const int new_12g_512 =
        dit_resident_layers(w, loaded_cfg, act_512, scale_bytes(krea2_resident_budget_bytes(12ULL * kGiB)));
    const int new_12g_2048 =
        dit_resident_layers(w, loaded_cfg, act_2048, scale_bytes(krea2_resident_budget_bytes(12ULL * kGiB)));

    check(old_12g_512 >= 22 &&
              new_10_67g_512 >= 16 && new_10_67g_512 <= 18 &&
              new_12g_512 >= 16 && new_12g_512 <= 18 &&
              new_12g_2048 < new_12g_512 && new_12g_2048 <= 16,
          "krea2_16g_budget_selects_16_to_18_layers_and_drops_for_2048");

    std::filesystem::remove_all(dir);
}

void test_krea2_real_mxfp4_safetensors_e2e_and_lora_bypass() {
    DitConfig cfg = make_synth_dit_cfg();
    cfg.num_layers = 2;
    auto dense_map = build_krea2_single_file(cfg, "model.diffusion_model.", mx::bfloat16, mx::bfloat16, false, 9800);
    auto mxfp4_map = dense_map;
    std::set<std::string> f8_keys;

    // Quantize block 0 and block 1 projections to MXFP4 (G=32, U8 packed + U8 E8M0 weight_scale).
    const std::vector<std::string> targets = {
        "blocks.0.attn.wq", "blocks.0.attn.wk", "blocks.0.attn.wv", "blocks.0.attn.wo",
        "blocks.0.mlp.gate", "blocks.0.mlp.up", "blocks.0.mlp.down",
        "blocks.1.attn.wq", "blocks.1.mlp.gate", "blocks.1.mlp.down",
    };
    for (const auto& t : targets) {
        const std::string full_prefix = "model.diffusion_model." + t;
        const std::string wkey = full_prefix + ".weight";
        const Array w_bf16 = dense_map.at(wkey);
        const int n = w_bf16.shape(0);
        const int k = w_bf16.shape(1);
        const auto q = vf::image_proj::quantize_mxfp4_block32(w_bf16);
        mxfp4_map.insert_or_assign(wkey, q.x_q);
        mxfp4_map.insert_or_assign(full_prefix + ".weight_scale", q.x_scale);
        const Array w_f32 = vf::image_proj::decode_fp4_e2m1fn_array(q.x_q);
        const Array s_f32 = vf::image_proj::decode_e8m0_array(q.x_scale);
        const Array w_deq = mx::reshape(mx::reshape(w_f32, {n, k / 32, 32}) * mx::expand_dims(s_f32, -1), {n, k});
        dense_map.insert_or_assign(wkey, mx::astype(w_deq, mx::bfloat16));
    }

    const auto dir = std::filesystem::temp_directory_path() /
        ("vf_krea2_mxfp4_e2e_" + std::to_string(static_cast<long>(getpid())));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto mxfp4_path = dir / "krea2_turbo_mxfp4.safetensors";
    write_safetensors_with_f8_e4m3(mxfp4_path, mxfp4_map, f8_keys);

    DitConfig loaded_cfg{};
    Weights w_mxfp4 = load_krea2_dit_weights(mxfp4_path, loaded_cfg);
    Weights w_dense;
    DitConfig dense_cfg{};
    normalize_krea2_tensors(dense_map, w_dense, &dense_cfg);

    check(loaded_cfg.hidden_size == dense_cfg.hidden_size &&
              vf::image_proj::classify_layer(w_mxfp4, "blocks.0.attn.wq") == vf::image_proj::StorageKind::Mxfp4 &&
              vf::image_proj::classify_layer(w_mxfp4, "blocks.1.attn.wq") == vf::image_proj::StorageKind::Mxfp4,
          "krea2_mxfp4_safetensors_loads_and_infers_logical_hidden_size");

    uint32_t seed = 9900;
    const Array txt = synth_typed({5, loaded_cfg.hidden_size}, seed, mx::bfloat16, 0.2f);
    const Array lat = synth_f32({1, 16, 4, 6}, seed, 0.3f);
    const auto rope = build_3d_interleaved_rope(2, 3, loaded_cfg);

    const Array out_mxfp4 = dit_forward_step(w_mxfp4, lat, txt, rope, 0.5f, loaded_cfg);
    const Array out_dense = dit_forward_step(w_dense, lat, txt, rope, 0.5f, dense_cfg);
    const float diff = max_abs_diff_f32(out_mxfp4, out_dense);
    const float ref_mag = mx::max(mx::abs(mx::astype(out_dense, mx::float32))).item<float>();
    check(diff <= std::max(0.125f, 2.0e-2f * ref_mag), "krea2_mxfp4_dit_forward_matches_dequantized_dense");

    // LoRA targeting an MXFP4 layer must validate against logical K and route through LoraBypassMap.
    const Array wq_before = mx::copy(w_mxfp4.get("blocks.0.attn.wq.weight"));
    mx::eval(wq_before);
    std::unordered_map<std::string, Array> lora_map;
    lora_map.emplace("diffusion_model.blocks.0.attn.wq.lora_down.weight",
                     synth_typed({4, loaded_cfg.hidden_size}, seed, mx::bfloat16, 0.15f));
    lora_map.emplace("diffusion_model.blocks.0.attn.wq.lora_up.weight",
                     synth_typed({loaded_cfg.hidden_size, 4}, seed, mx::bfloat16, 0.15f));
    LoraBypassMap fp4_bypasses;
    apply_lora_tensors(w_mxfp4, lora_map, 1.0f, &fp4_bypasses);
    apply_lora_tensors(w_dense, lora_map, 1.0f, nullptr);

    const bool wq_unchanged = mx::array_equal(wq_before, w_mxfp4.get("blocks.0.attn.wq.weight")).item<bool>();
    const Array out_mxfp4_lora = dit_forward_step(w_mxfp4, lat, txt, rope, 0.5f, loaded_cfg, &fp4_bypasses);
    const Array out_dense_lora = dit_forward_step(w_dense, lat, txt, rope, 0.5f, dense_cfg);
    const float lora_diff = max_abs_diff_f32(out_mxfp4_lora, out_dense_lora);
    const float lora_ref_mag = mx::max(mx::abs(mx::astype(out_dense_lora, mx::float32))).item<float>();
    const float lora_effect = max_abs_diff_f32(out_mxfp4_lora, out_mxfp4);
    check(wq_unchanged && fp4_bypasses.contains("blocks.0.attn.wq") &&
              lora_effect > 0.5f && lora_diff <= std::max(0.125f, 2.0e-2f * lora_ref_mag),
          "krea2_mxfp4_lora_routes_through_bypass_without_mutating_packed_u8_weight");

    std::filesystem::remove_all(dir);
}

void test_krea2_real_nvfp4_safetensors_e2e_stream_and_lora_bypass() {
    auto encode_nvfp4_comfy = [](const Array& w_bf16, float s2,
                                 Array& w_hi_out, Array& ws_blk_out, Array& w_deq_out) {
        const Array wf_arr = mx::contiguous(mx::astype(w_bf16, mx::float32));
        mx::eval(wf_arr);
        const int n = wf_arr.shape(0);
        const int k = wf_arr.shape(1);
        const int k_blocks = k / 16;
        const int n_pad = ((n + 127) / 128) * 128;
        const int k_pad = ((k_blocks + 3) / 4) * 4;
        const int n_cb = k_pad / 4;
        const float* wf = wf_arr.data<float>();

        std::vector<uint8_t> packed(static_cast<size_t>(n) * static_cast<size_t>(k / 2), 0u);
        std::vector<uint8_t> blocked(static_cast<size_t>(n_pad) * static_cast<size_t>(k_pad), 0u);
        std::vector<float> ref(static_cast<size_t>(n) * static_cast<size_t>(k), 0.0f);

        for (int r = 0; r < n; ++r) {
            const int rb = r / 128;
            const int g4 = (r % 128) / 32;
            const int lane32 = r % 32;
            for (int kb = 0; kb < k_blocks; ++kb) {
                float amax = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    amax = std::fmax(amax, std::fabs(wf[static_cast<size_t>(r) * static_cast<size_t>(k) + static_cast<size_t>(kb * 16 + j)]));
                }
                uint8_t sb = 0u;
                float s_f32 = 0.0f;
                if (amax > 0.0f) {
                    const float target = std::fmin(amax / (6.0f * s2), 448.0f);
                    sb = vf::metal41::encode_fp8_e4m3fn(target);
                    if (sb == 0u) sb = 1u;
                    if (sb > 0x7Eu) sb = 0x7Eu;
                    s_f32 = vf::metal41::decode_fp8_e4m3fn(sb);
                }
                const int cb = kb / 4;
                const int k4 = kb % 4;
                const size_t dst = (((static_cast<size_t>(rb) * static_cast<size_t>(n_cb) + static_cast<size_t>(cb)) * 32u +
                                     static_cast<size_t>(lane32)) * 4u + static_cast<size_t>(g4)) * 4u + static_cast<size_t>(k4);
                blocked[dst] = sb;
                const float inv = (s_f32 > 0.0f) ? (1.0f / (s_f32 * s2)) : 0.0f;
                for (int j = 0; j < 16; j += 2) {
                    const size_t i0 = static_cast<size_t>(r) * static_cast<size_t>(k) + static_cast<size_t>(kb * 16 + j);
                    const uint8_t n0 = (s_f32 > 0.0f) ? vf::metal41::encode_fp4_e2m1fn(wf[i0] * inv) : 0u;
                    const uint8_t n1 = (s_f32 > 0.0f) ? vf::metal41::encode_fp4_e2m1fn(wf[i0 + 1] * inv) : 0u;
                    packed[static_cast<size_t>(r) * static_cast<size_t>(k / 2) + static_cast<size_t>(kb * 8 + j / 2)] =
                        static_cast<uint8_t>(((n0 & 0x0Fu) << 4) | (n1 & 0x0Fu));
                    ref[i0] = vf::metal41::decode_fp4_e2m1fn(n0) * s_f32 * s2;
                    ref[i0 + 1] = vf::metal41::decode_fp4_e2m1fn(n1) * s_f32 * s2;
                }
            }
        }
        w_hi_out = Array(packed.data(), {n, k / 2}, mx::uint8);
        ws_blk_out = Array(blocked.data(), {n_pad, k_pad}, mx::uint8);
        w_deq_out = mx::astype(Array(ref.data(), {n, k}, mx::float32), mx::bfloat16);
    };

    DitConfig cfg = make_synth_dit_cfg();
    cfg.num_layers = 2;
    auto dense_map = build_krea2_single_file(cfg, "model.diffusion_model.", mx::bfloat16, mx::bfloat16, false, 10100);
    auto nvfp4_map = dense_map;
    std::set<std::string> f8_keys;

    const std::vector<std::string> targets = {
        "blocks.0.attn.wq", "blocks.0.attn.wk", "blocks.0.attn.wv", "blocks.0.attn.gate", "blocks.0.attn.wo",
        "blocks.0.mlp.gate", "blocks.0.mlp.up", "blocks.0.mlp.down",
        "blocks.1.attn.wq", "blocks.1.attn.gate", "blocks.1.mlp.gate", "blocks.1.mlp.down",
    };
    std::string layers_json = "{";
    for (size_t idx = 0; idx < targets.size(); ++idx) {
        const auto& t = targets[idx];
        const std::string full_prefix = "model.diffusion_model." + t;
        const std::string wkey = full_prefix + ".weight";
        const std::string skey = full_prefix + ".weight_scale";
        const std::string s2key = full_prefix + ".weight_scale_2";
        Array w_hi(0), ws_blk(0), w_deq(0.0f);
        const float s2 = 0.005f;
        encode_nvfp4_comfy(dense_map.at(wkey), s2, w_hi, ws_blk, w_deq);
        nvfp4_map.insert_or_assign(wkey, w_hi);
        nvfp4_map.insert_or_assign(skey, ws_blk);
        nvfp4_map.insert_or_assign(s2key, Array(s2, mx::float32));
        f8_keys.insert(skey);
        dense_map.insert_or_assign(wkey, w_deq);
        if (idx > 0) layers_json += ",";
        layers_json += "\"" + t + "\":{\"format\":\"nvfp4\",\"full_precision_matrix_mult\":true}";
    }
    layers_json += "}";
    const std::unordered_map<std::string, std::string> meta = {
        {"_quantization_metadata", "{\"format_version\":\"1.0\",\"layers\":" + layers_json + "}"},
    };

    const auto dir = std::filesystem::temp_directory_path() /
        ("vf_krea2_nvfp4_e2e_" + std::to_string(static_cast<long>(getpid())));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto nvfp4_path = dir / "krea2_turbo_nvfp4.safetensors";
    write_safetensors_with_f8_e4m3(nvfp4_path, nvfp4_map, f8_keys, meta);

    DitConfig loaded_cfg{};
    Weights w_nvfp4 = load_krea2_dit_weights(nvfp4_path, loaded_cfg);
    Weights w_dense;
    DitConfig dense_cfg{};
    normalize_krea2_tensors(dense_map, w_dense, &dense_cfg);

    check(loaded_cfg.hidden_size == dense_cfg.hidden_size &&
              vf::image_proj::classify_layer(w_nvfp4, "blocks.0.attn.wq") == vf::image_proj::StorageKind::Nvfp4 &&
              vf::image_proj::classify_layer(w_nvfp4, "blocks.1.mlp.down") == vf::image_proj::StorageKind::Nvfp4,
          "krea2_nvfp4_safetensors_loads_metadata_and_infers_logical_hidden_size");

    // Verify lazy loading was preserved so split_streamed_layers can stream block 1.
    Weights w_stream = load_krea2_dit_weights(nvfp4_path, loaded_cfg);
    const DitLayerStream stream = split_streamed_layers(w_stream, loaded_cfg, 1);
    check(stream.resident_layers == 1 && !stream.sources[1].empty(),
          "krea2_nvfp4_preserves_lazy_load_for_streamed_blocks");

    uint32_t seed = 10200;
    const Array txt = synth_typed({5, loaded_cfg.hidden_size}, seed, mx::bfloat16, 0.2f);
    const Array lat = synth_f32({1, 16, 4, 6}, seed, 0.3f);
    const auto rope = build_3d_interleaved_rope(2, 3, loaded_cfg);

    const Array out_nvfp4_unfin = dit_forward_step(w_nvfp4, lat, txt, rope, 0.5f, loaded_cfg);
    vf::image_proj::finalize_nvfp4_weights(w_nvfp4);
    const Array out_nvfp4 = dit_forward_step(w_nvfp4, lat, txt, rope, 0.5f, loaded_cfg);
    const auto tm_stream = compute_timestep_mod(w_stream, 0.5f, loaded_cfg);
    vf::image_proj::finalize_nvfp4_weights(w_stream);
    const Array out_stream = dit_forward_with_mod(w_stream, lat, txt, rope, tm_stream, loaded_cfg, nullptr, &stream);
    const Array out_dense = dit_forward_step(w_dense, lat, txt, rope, 0.5f, dense_cfg);

    const float diff = max_abs_diff_f32(out_nvfp4, out_dense);
    const float ref_mag = mx::max(mx::abs(mx::astype(out_dense, mx::float32))).item<float>();
    check(bit_equal_f32(out_nvfp4_unfin, out_nvfp4) &&
              bit_equal_f32(out_nvfp4, out_stream) &&
              diff <= std::max(0.125f, 2.0e-2f * ref_mag),
          "krea2_nvfp4_dit_forward_resident_and_streamed_match_dequantized_dense");

    // LoRA targeting an NVFP4 layer must validate against logical K and route through LoraBypassMap.
    const Array wq_before = mx::copy(w_nvfp4.get("blocks.0.attn.wq.weight"));
    mx::eval(wq_before);
    std::unordered_map<std::string, Array> lora_map;
    lora_map.emplace("diffusion_model.blocks.0.attn.wq.lora_down.weight",
                     synth_typed({4, loaded_cfg.hidden_size}, seed, mx::bfloat16, 0.15f));
    lora_map.emplace("diffusion_model.blocks.0.attn.wq.lora_up.weight",
                     synth_typed({loaded_cfg.hidden_size, 4}, seed, mx::bfloat16, 0.15f));
    LoraBypassMap fp4_bypasses;
    apply_lora_tensors(w_nvfp4, lora_map, 1.0f, &fp4_bypasses);
    apply_lora_tensors(w_dense, lora_map, 1.0f, nullptr);

    const bool wq_unchanged = mx::array_equal(wq_before, w_nvfp4.get("blocks.0.attn.wq.weight")).item<bool>();
    const Array out_nvfp4_lora = dit_forward_step(w_nvfp4, lat, txt, rope, 0.5f, loaded_cfg, &fp4_bypasses);
    const Array out_dense_lora = dit_forward_step(w_dense, lat, txt, rope, 0.5f, dense_cfg);
    const float lora_diff = max_abs_diff_f32(out_nvfp4_lora, out_dense_lora);
    const float lora_ref_mag = mx::max(mx::abs(mx::astype(out_dense_lora, mx::float32))).item<float>();
    const float lora_effect = max_abs_diff_f32(out_nvfp4_lora, out_nvfp4);
    check(wq_unchanged && fp4_bypasses.contains("blocks.0.attn.wq") &&
              lora_effect > 0.5f && lora_diff <= std::max(0.125f, 2.0e-2f * lora_ref_mag),
          "krea2_nvfp4_lora_routes_through_bypass_without_mutating_packed_u8_weight");

    // Fail-closed rejection of invalid _quantization_metadata format, 0x7F/0xFF scales, and bad s2.
    auto rejects_load = [&](const std::filesystem::path& p) {
        try {
            DitConfig bad_cfg{};
            (void)load_krea2_dit_weights(p, bad_cfg);
            return false;
        } catch (const std::runtime_error&) {
            return true;
        }
    };
    const auto bad_meta_path = dir / "krea2_bad_meta.safetensors";
    write_safetensors_with_f8_e4m3(
        bad_meta_path, nvfp4_map, f8_keys,
        {{"_quantization_metadata", R"({"layers":{"blocks.0.attn.wq":{"format":"mxfp8"}}})"}});

    const auto bad_convrot_meta_path = dir / "krea2_bad_convrot_meta.safetensors";
    write_safetensors_with_f8_e4m3(
        bad_convrot_meta_path, nvfp4_map, f8_keys,
        {{"_quantization_metadata", R"({"layers":{"blocks.0.attn.wq":{"format":"nvfp4","convrot":true}}})"}});

    const auto bad_unknown_layer_path = dir / "krea2_bad_unknown_layer.safetensors";
    write_safetensors_with_f8_e4m3(
        bad_unknown_layer_path, nvfp4_map, f8_keys,
        {{"_quantization_metadata", R"({"layers":{"blocks.99.attn.wq":{"format":"nvfp4"}}})"}});

    const auto ok_fp_false_path = dir / "krea2_ok_fp_false.safetensors";
    write_safetensors_with_f8_e4m3(
        ok_fp_false_path, nvfp4_map, f8_keys,
        {{"_quantization_metadata", R"({"layers":{"blocks.0.attn.wq.weight":{"format":"nvfp4","full_precision_matrix_mult":false}}})"}});

    // Multi-shard checkpoint: shard 1 has invalid _quantization_metadata and must not be dropped.
    const auto shard_dir = dir / "sharded_bad_meta";
    std::filesystem::create_directories(shard_dir);
    std::unordered_map<std::string, Array> shard0_map;
    std::unordered_map<std::string, Array> shard1_map;
    std::set<std::string> shard0_f8;
    std::set<std::string> shard1_f8;
    for (const auto& [k, v] : nvfp4_map) {
        if (k.find("blocks.1.") != std::string::npos) {
            shard1_map.emplace(k, v);
            if (f8_keys.contains(k)) shard1_f8.insert(k);
        } else {
            shard0_map.emplace(k, v);
            if (f8_keys.contains(k)) shard0_f8.insert(k);
        }
    }
    write_safetensors_with_f8_e4m3(
        shard_dir / "model-00001-of-00002.safetensors", shard0_map, shard0_f8,
        {{"_quantization_metadata", R"({"layers":{"blocks.0.attn.wq":{"format":"nvfp4","full_precision_matrix_mult":true}}})"}});
    write_safetensors_with_f8_e4m3(
        shard_dir / "model-00002-of-00002.safetensors", shard1_map, shard1_f8,
        {{"_quantization_metadata", R"({"layers":{"blocks.1.attn.wq":{"format":"nvfp4","convrot":true}}})"}});

    auto bad_s_map = nvfp4_map;
    bad_s_map.insert_or_assign("model.diffusion_model.blocks.0.attn.wq.weight_scale",
                               mx::full(nvfp4_map.at("model.diffusion_model.blocks.0.attn.wq.weight_scale").shape(),
                                        uint8_t(0x7Fu), mx::uint8));
    const auto bad_s_path = dir / "krea2_bad_scale.safetensors";
    write_safetensors_with_f8_e4m3(bad_s_path, bad_s_map, f8_keys, meta);

    auto bad_s2_map = nvfp4_map;
    bad_s2_map.insert_or_assign("model.diffusion_model.blocks.0.attn.wq.weight_scale_2",
                                Array(-0.5f, mx::float32));
    const auto bad_s2_path = dir / "krea2_bad_s2.safetensors";
    write_safetensors_with_f8_e4m3(bad_s2_path, bad_s2_map, f8_keys, meta);

    check(rejects_load(bad_meta_path) &&
              rejects_load(bad_convrot_meta_path) &&
              rejects_load(bad_unknown_layer_path) &&
              rejects_load(shard_dir) &&
              !rejects_load(ok_fp_false_path) &&
              rejects_load(bad_s_path) &&
              rejects_load(bad_s2_path),
          "krea2_nvfp4_rejects_bad_quant_metadata_shard1_convrot_nan_scale_and_negative_s2");

    std::filesystem::remove_all(dir);
}

bool bit_equal_raw(const Array& a, const Array& b) {
    if (a.dtype() != b.dtype() || a.shape() != b.shape()) {
        return false;
    }
    const auto ac = mx::contiguous(a);
    const auto bc = mx::contiguous(b);
    mx::eval(ac, bc);
    mx::synchronize();
    return std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0;
}

std::set<std::uintptr_t> poison_pool_qnan(const mx::Shape& shape, mx::Dtype dtype, int count) {
    mx::synchronize();
    mx::clear_cache();

    size_t nelems = 1;
    for (int d : shape) {
        nelems *= static_cast<size_t>(d);
    }
    const size_t elem_size = dtype == mx::float32 ? sizeof(uint32_t) : sizeof(uint16_t);
    const size_t nbytes = nelems * elem_size;

    std::vector<Array> junk;
    junk.reserve(static_cast<size_t>(count));
    std::set<std::uintptr_t> addrs;
    for (int k = 0; k < count; ++k) {
        auto buffer = mx::allocator::malloc(nbytes);
        auto* raw = buffer.buffer().raw_ptr();
        Array a(std::move(buffer), shape, dtype);
        if (dtype == mx::float32) {
            const uint32_t pattern = 0x7fc0deadU + static_cast<uint32_t>(k);
            auto* dst = static_cast<uint32_t*>(raw);
            std::fill_n(dst, nelems, pattern);
            if (dst[0] != pattern || dst[nelems - 1] != pattern) {
                return {};
            }
        } else {
            const uint16_t pattern = static_cast<uint16_t>(
                (dtype == mx::bfloat16 ? 0x7fc5U : 0x7e55U) + static_cast<uint16_t>(k));
            auto* dst = static_cast<uint16_t*>(raw);
            std::fill_n(dst, nelems, pattern);
            if (dst[0] != pattern || dst[nelems - 1] != pattern) {
                return {};
            }
        }
        addrs.insert(reinterpret_cast<std::uintptr_t>(raw));
        junk.push_back(std::move(a));
    }
    mx::synchronize();
    junk.clear();
    return addrs;
}

bool graph_has_compiled(const Array& root, mx::Device expected_device, bool& device_match) {
    device_match = true;
    bool found = false;
    std::set<std::uintptr_t> visited;
    std::vector<Array> stack;
    stack.push_back(root);
    while (!stack.empty()) {
        Array cur = std::move(stack.back());
        stack.pop_back();
        if (!visited.insert(cur.id()).second) {
            continue;
        }
        if (cur.has_primitive()) {
            const std::string_view pname(cur.primitive().name());
            if (pname == "Compiled" || pname.rfind("Compiled", 0) == 0) {
                found = true;
                if (cur.primitive().stream().device != expected_device) {
                    device_match = false;
                }
            }
            for (const auto& in : cur.inputs()) {
                stack.push_back(in);
            }
        }
    }
    return found;
}

bool array_all_finite(const Array& a) {
    const auto ok = mx::all(mx::isfinite(mx::astype(a, mx::float32)));
    mx::eval(ok);
    return ok.item<bool>();
}

Array make_edge_case_array(mx::Dtype dtype, int rows, int cols, uint32_t seed) {
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    std::vector<float> vals(n);
    uint32_t s = seed ? seed : 0x13579bdfU;
    for (size_t i = 0; i < n; ++i) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        vals[i] = (static_cast<float>(s & 0xFFFFFFU) / 16777216.0f) * 16.0f - 8.0f;
    }
    const float specials[] = {
        0.0f, -0.0f, 1e-6f, -1e-6f, 1e-38f, -1e-38f,
        0.5f, -0.5f, 1.0f, -1.0f, 10.0f, -10.0f,
        88.0f, -88.0f, 89.0f, -89.0f, 1000.0f, -1000.0f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
    };
    const size_t nspec = sizeof(specials) / sizeof(specials[0]);
    for (size_t i = 0; i < std::min(n, nspec); ++i) {
        vals[i] = specials[i];
    }
    if (n > nspec + 2) {
        uint32_t q1 = 0x7fc00000U;
        uint32_t q2 = 0x7fc01234U;
        uint32_t q3 = 0xffc05678U;
        std::memcpy(&vals[nspec + 0], &q1, 4);
        std::memcpy(&vals[nspec + 1], &q2, 4);
        std::memcpy(&vals[nspec + 2], &q3, 4);
    }
    Array a(vals.data(), {rows, cols}, mx::float32);
    if (dtype != mx::float32) {
        a = mx::astype(a, dtype);
    }
    mx::eval(a);
    return a;
}

void test_krea2_fused_activations_0_ulp() {
    ScopedEnvVar clear_fused_env("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", nullptr);
    ScopedEnvVar force_compiled_attn_gate("VESPERFORGE_KREA2_FUSED_ATTN_GATE", "0");
    check(mx::default_device() == mx::Device::gpu, "krea2_fused_activations_requires_gpu");
    if (mx::default_device() != mx::Device::gpu) {
        return;
    }

    auto stock_swiglu = [](const Array& g, const Array& u) {
        return (g * mx::sigmoid(g)) * u;
    };
    auto stock_adaln = [](const Array& norm_f32, const Array& gain_f32,
                          const Array& shift_f32, mx::Dtype dt) {
        const auto h = gain_f32 * norm_f32 + shift_f32;
        return h.dtype() == dt ? h : mx::astype(h, dt);
    };
    auto stock_gated_res = [](const Array& x, const Array& proj,
                              const Array& gate_f32, mx::Dtype dt) {
        const auto pf = proj.dtype() == mx::float32 ? proj : mx::astype(proj, mx::float32);
        const auto gf = gate_f32 * pf;
        return x + (gf.dtype() == dt ? gf : mx::astype(gf, dt));
    };
    auto stock_attn_gate = [](const Array& attn, const Array& gate) {
        return attn * mx::sigmoid(gate);
    };

    // 1. Single-op strict 0-ULP across BF16/FP16/FP32 with -0.0, +/-inf, qNaN,
    //    verified Compiled lazy node, verified poisoned pool buffer address reuse,
    //    and >= 65536 elements for A1/A4 contiguous_n kernels.
    bool ops_ok = true;
    bool poison_reuse_ok = true;
    bool gpu_compiled_ok = true;
    for (const mx::Dtype dt : {mx::bfloat16, mx::float16, mx::float32}) {
        const auto check_op = [&](const mx::Shape& shape, const char* tag,
                                  const Array& ref, auto&& make_fused) {
            mx::eval(ref);
            mx::synchronize();
            const auto poisoned = poison_pool_qnan(shape, dt, 4);
            const Array got = make_fused();
            bool dev_ok = false;
            const bool has_comp = graph_has_compiled(got, mx::Device::gpu, dev_ok) && dev_ok;
            if (!has_comp) {
                std::fprintf(stderr, "missing Compiled on %s prim=%s\n", tag,
                             got.has_primitive() ? got.primitive().name() : "<none>");
            }
            gpu_compiled_ok = gpu_compiled_ok && has_comp;
            mx::eval(got);
            mx::synchronize();
            const auto got_addr = reinterpret_cast<std::uintptr_t>(got.data<uint8_t>());
            const bool reused = !poisoned.empty() && (poisoned.count(got_addr) > 0);
            if (!reused) {
                std::fprintf(stderr, "poison reuse miss on %s addr=%#zx\n", tag,
                             static_cast<size_t>(got_addr));
            }
            poison_reuse_ok = poison_reuse_ok && reused;
            const bool eq = bit_equal_raw(ref, got);
            if (!eq) {
                std::fprintf(stderr, "bit mismatch on %s\n", tag);
            }
            ops_ok = ops_ok && eq;
        };

        for (const auto& dims : std::array<std::pair<int, int>, 2>{{{64, 64}, {256, 512}}}) {
            const int rows = dims.first;
            const int cols = dims.second;
            const mx::Shape sh{rows, cols};

            const auto g = make_edge_case_array(dt, rows, cols, 9401);
            const auto u = make_edge_case_array(dt, rows, cols, 9402);
            check_op(sh, "swiglu", stock_swiglu(g, u), [&]() { return swiglu_fused(g, u); });

            const auto attn = make_edge_case_array(dt, rows, cols, 9409);
            const auto ag = make_edge_case_array(dt, rows, cols, 9410);
            check_op(sh, "attn_sig_gate", stock_attn_gate(attn, ag),
                     [&]() { return attn_sig_gate_fused(attn, ag); });
        }

        const mx::Shape sh64{64, 64};
        const auto norm = make_edge_case_array(mx::float32, 64, 64, 9403);
        const auto gain = make_edge_case_array(mx::float32, 1, 64, 9404);
        const auto shift = make_edge_case_array(mx::float32, 1, 64, 9405);
        check_op(sh64, "adaln_mod_cast", stock_adaln(norm, gain, shift, dt),
                 [&]() { return adaln_mod_cast_fused(norm, gain, shift, dt); });

        const auto x = make_edge_case_array(dt, 64, 64, 9406);
        const auto proj = make_edge_case_array(dt, 64, 64, 9407);
        const auto gate = make_edge_case_array(mx::float32, 1, 64, 9408);
        check_op(sh64, "gated_residual", stock_gated_res(x, proj, gate, dt),
                 [&]() { return gated_residual_fused(x, proj, gate, dt); });
    }
    check(gpu_compiled_ok, "krea2_fused_activations_gpu_graph_has_compiled");
    check(poison_reuse_ok, "krea2_fused_activations_reuses_poisoned_pool_buffer");
    check(ops_ok, "krea2_fused_activations_ops_0_ulp_edge_and_qnan_pool");

    // 2. Multi-consumer shared input complete snapshots and dual-consumer 0-ULP check.
    {
        uint32_t seed = 9500;
        const auto g = mx::contiguous(synth_typed({32, 64}, seed, mx::bfloat16, 0.5f));
        const auto u = mx::contiguous(synth_typed({32, 64}, seed, mx::bfloat16, 0.5f));
        const auto x = mx::contiguous(synth_typed({32, 64}, seed, mx::bfloat16, 0.5f));
        const auto proj = mx::contiguous(synth_typed({32, 64}, seed, mx::bfloat16, 0.5f));
        const auto gate_f32 = mx::contiguous(synth_f32({1, 64}, seed, 0.5f));
        mx::eval(g, u, x, proj, gate_f32);
        mx::synchronize();

        std::vector<uint8_t> g_snap(g.data<uint8_t>(), g.data<uint8_t>() + g.nbytes());
        std::vector<uint8_t> u_snap(u.data<uint8_t>(), u.data<uint8_t>() + u.nbytes());
        std::vector<uint8_t> x_snap(x.data<uint8_t>(), x.data<uint8_t>() + x.nbytes());
        std::vector<uint8_t> proj_snap(proj.data<uint8_t>(), proj.data<uint8_t>() + proj.nbytes());
        std::vector<uint8_t> gate_snap(gate_f32.data<uint8_t>(), gate_f32.data<uint8_t>() + gate_f32.nbytes());

        // Precompute independent stock references for both consumers before shared eval.
        const auto ref_sw = stock_swiglu(g, u);
        const auto ref_g_other = g + u;
        const auto ref_gr = stock_gated_res(x, proj, gate_f32, mx::bfloat16);
        const auto ref_x_other = x + proj;
        const auto ref_p_other = proj + proj;
        const auto ref_gate_other = gate_f32 + gate_f32;
        mx::eval(ref_sw, ref_g_other, ref_gr, ref_x_other, ref_p_other, ref_gate_other);
        mx::synchronize();

        const auto sw = swiglu_fused(g, u);
        const auto g_other = g + u;
        const auto gr = gated_residual_fused(x, proj, gate_f32, mx::bfloat16);
        const auto x_other = x + proj;
        const auto p_other = proj + proj;
        const auto gate_other = gate_f32 + gate_f32;
        mx::eval(sw, g_other, gr, x_other, p_other, gate_other);
        mx::synchronize();

        const bool inputs_intact =
            std::memcmp(g.data<uint8_t>(), g_snap.data(), g_snap.size()) == 0 &&
            std::memcmp(u.data<uint8_t>(), u_snap.data(), u_snap.size()) == 0 &&
            std::memcmp(x.data<uint8_t>(), x_snap.data(), x_snap.size()) == 0 &&
            std::memcmp(proj.data<uint8_t>(), proj_snap.data(), proj_snap.size()) == 0 &&
            std::memcmp(gate_f32.data<uint8_t>(), gate_snap.data(), gate_snap.size()) == 0;
        const bool dual_consumers_ok =
            bit_equal_raw(sw, ref_sw) &&
            bit_equal_raw(g_other, ref_g_other) &&
            bit_equal_raw(gr, ref_gr) &&
            bit_equal_raw(x_other, ref_x_other) &&
            bit_equal_raw(p_other, ref_p_other) &&
            bit_equal_raw(gate_other, ref_gate_other);
        check(inputs_intact && dual_consumers_ok, "krea2_fused_activations_shared_input_intact");
    }

    // 3. Full DiT forward step and 3D TextFusion 0-ULP parity across BF16, FP16 and FP32
    //    against stock control, with finite guards against same-bit NaN false greens.
    {
        bool dit_ok = true;
        bool tf_ok = true;
        uint32_t seed = 9600;
        for (const mx::Dtype dt : {mx::bfloat16, mx::float16, mx::float32}) {
            DitConfig cfg = make_synth_dit_cfg();
            cfg.num_layers = 2;
            auto raw = build_krea2_single_file(cfg, "", dt, dt, false, seed);
            seed += 100;
            Weights w;
            normalize_krea2_tensors(raw, w, &cfg);
            const Array txt = synth_typed({4, cfg.hidden_size}, seed, dt, 0.2f);
            const Array lat = synth_f32({1, 16, 4, 6}, seed, 0.3f);
            const auto rope = build_3d_interleaved_rope(2, 3, cfg);

            Array v_fused(0.0f);
            {
                ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", nullptr);
                v_fused = dit_forward_step(w, lat, txt, rope, 0.6f, cfg);
                mx::eval(v_fused);
            }
            Array v_stock(0.0f);
            {
                ScopedEnvVar dis("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "0");
                v_stock = dit_forward_step(w, lat, txt, rope, 0.6f, cfg);
                mx::eval(v_stock);
            }
            dit_ok = dit_ok &&
                array_all_finite(v_fused) &&
                array_all_finite(v_stock) &&
                bit_equal_raw(v_fused, v_stock);

            const Array taps = synth_typed({5, cfg.num_taps, cfg.text_hidden_size}, seed, dt, 0.2f);
            Array tf_fused(0.0f);
            {
                ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", nullptr);
                tf_fused = run_text_fusion_and_txt_in(w, taps, cfg);
                mx::eval(tf_fused);
            }
            Array tf_stock(0.0f);
            {
                ScopedEnvVar dis("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "0");
                tf_stock = run_text_fusion_and_txt_in(w, taps, cfg);
                mx::eval(tf_stock);
            }
            tf_ok = tf_ok &&
                array_all_finite(tf_fused) &&
                array_all_finite(tf_stock) &&
                bit_equal_raw(tf_fused, tf_stock);
        }
        check(dit_ok, "krea2_dit_fused_activations_vs_stock_0_ulp");
        check(tf_ok, "krea2_txtfusion_fused_activations_vs_stock_0_ulp");
    }

    // 4. Bidirectional Compiled lazy-graph checks and GPU -> CPU -> GPU cross-device fallback.
    {
        uint32_t seed = 9700;
        const auto g = synth_typed({16, 32}, seed, mx::bfloat16, 0.5f);
        const auto u = synth_typed({16, 32}, seed, mx::bfloat16, 0.5f);
        const auto norm = synth_f32({16, 32}, seed, 0.5f);
        const auto gain = synth_f32({1, 32}, seed, 0.5f);
        const auto shift = synth_f32({1, 32}, seed, 0.5f);
        const auto x = synth_typed({16, 32}, seed, mx::bfloat16, 0.5f);
        const auto proj = synth_typed({16, 32}, seed, mx::bfloat16, 0.5f);
        const auto gate = synth_f32({1, 32}, seed, 0.5f);
        mx::eval(g, u, norm, gain, shift, x, proj, gate);
        mx::synchronize();

        // GPU with VESPERFORGE_KREA2_FUSED_ACTIVATIONS=0 must not contain Compiled.
        bool gpu_disabled_ok = true;
        {
            ScopedEnvVar dis("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "0");
            const auto d_sw = swiglu_fused(g, u);
            const auto d_ad = adaln_mod_cast_fused(norm, gain, shift, mx::bfloat16);
            const auto d_gr = gated_residual_fused(x, proj, gate, mx::bfloat16);
            const auto d_ag = attn_sig_gate_fused(x, u);
            bool dev_ok = false;
            gpu_disabled_ok =
                !graph_has_compiled(d_sw, mx::Device::gpu, dev_ok) &&
                !graph_has_compiled(d_ad, mx::Device::gpu, dev_ok) &&
                !graph_has_compiled(d_gr, mx::Device::gpu, dev_ok) &&
                !graph_has_compiled(d_ag, mx::Device::gpu, dev_ok) &&
                bit_equal_raw(d_sw, stock_swiglu(g, u)) &&
                bit_equal_raw(d_ad, stock_adaln(norm, gain, shift, mx::bfloat16)) &&
                bit_equal_raw(d_gr, stock_gated_res(x, proj, gate, mx::bfloat16)) &&
                bit_equal_raw(d_ag, stock_attn_gate(x, u));
        }

        // CPU fallback must not contain Compiled and must stay 0-ULP.
        mx::set_default_device(mx::Device::cpu);
        const auto cpu_sw = swiglu_fused(g, u);
        const auto cpu_ad = adaln_mod_cast_fused(norm, gain, shift, mx::bfloat16);
        const auto cpu_gr = gated_residual_fused(x, proj, gate, mx::bfloat16);
        const auto cpu_ag = attn_sig_gate_fused(x, u);
        bool cpu_dev_ok = false;
        const bool cpu_no_compiled =
            !graph_has_compiled(cpu_sw, mx::Device::cpu, cpu_dev_ok) &&
            !graph_has_compiled(cpu_ad, mx::Device::cpu, cpu_dev_ok) &&
            !graph_has_compiled(cpu_gr, mx::Device::cpu, cpu_dev_ok) &&
            !graph_has_compiled(cpu_ag, mx::Device::cpu, cpu_dev_ok);
        const bool cpu_ok =
            cpu_no_compiled &&
            bit_equal_raw(cpu_sw, stock_swiglu(g, u)) &&
            bit_equal_raw(cpu_ad, stock_adaln(norm, gain, shift, mx::bfloat16)) &&
            bit_equal_raw(cpu_gr, stock_gated_res(x, proj, gate, mx::bfloat16)) &&
            bit_equal_raw(cpu_ag, stock_attn_gate(x, u));

        // Switch back to GPU: must emit Compiled on GPU stream and match stock at 0-ULP.
        mx::set_default_device(mx::Device::gpu);
        const auto gpu_sw = swiglu_fused(g, u);
        const auto gpu_ad = adaln_mod_cast_fused(norm, gain, shift, mx::bfloat16);
        const auto gpu_gr = gated_residual_fused(x, proj, gate, mx::bfloat16);
        const auto gpu_ag = attn_sig_gate_fused(x, u);
        bool d1 = false, d2 = false, d3 = false, d4 = false;
        const bool gpu_compiled_after =
            graph_has_compiled(gpu_sw, mx::Device::gpu, d1) && d1 &&
            graph_has_compiled(gpu_ad, mx::Device::gpu, d2) && d2 &&
            graph_has_compiled(gpu_gr, mx::Device::gpu, d3) && d3 &&
            graph_has_compiled(gpu_ag, mx::Device::gpu, d4) && d4;
        const bool gpu_after_ok =
            gpu_compiled_after &&
            bit_equal_raw(gpu_sw, stock_swiglu(g, u)) &&
            bit_equal_raw(gpu_ad, stock_adaln(norm, gain, shift, mx::bfloat16)) &&
            bit_equal_raw(gpu_gr, stock_gated_res(x, proj, gate, mx::bfloat16)) &&
            bit_equal_raw(gpu_ag, stock_attn_gate(x, u));
        check(gpu_disabled_ok && cpu_ok && gpu_after_ok,
              "krea2_fused_activations_gpu_cpu_gpu_fallback_0_ulp");
    }

    // 5. Deterministic peak memory reduction gate for adaLN, gated residual and multi-layer FFN.
    {
        uint32_t seed = 9800;
        const int seq = 2048;
        const int d = 6144;
        const auto norm = synth_f32({seq, d}, seed, 0.2f);
        const auto gain = synth_f32({1, d}, seed, 0.2f);
        const auto shift = synth_f32({1, d}, seed, 0.2f);
        const auto x = synth_typed({seq, d}, seed, mx::bfloat16, 0.2f);
        const auto proj = synth_typed({seq, d}, seed, mx::bfloat16, 0.2f);
        const auto gate = synth_f32({1, d}, seed, 0.2f);
        mx::eval(norm, gain, shift, x, proj, gate);
        mx::synchronize();

        auto measure_peak = [](auto&& fn) -> size_t {
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            {
                auto out = fn();
                mx::eval(out);
                mx::synchronize();
            }
            return mx::get_peak_memory();
        };

        // Warmup compiled kernels and verify 0-ULP on >= 65536 element [2048, 6144] tensors.
        {
            const auto w1 = adaln_mod_cast_fused(norm, gain, shift, mx::bfloat16);
            const auto r1 = stock_adaln(norm, gain, shift, mx::bfloat16);
            const auto w2 = gated_residual_fused(x, proj, gate, mx::bfloat16);
            const auto r2 = stock_gated_res(x, proj, gate, mx::bfloat16);
            mx::eval(w1, r1, w2, r2);
            mx::synchronize();
            check(bit_equal_raw(w1, r1) && bit_equal_raw(w2, r2),
                  "krea2_adaln_and_gated_residual_large_contiguous_0_ulp");
        }

        const size_t adaln_stock_peak = measure_peak([&]() {
            return stock_adaln(norm, gain, shift, mx::bfloat16);
        });
        const size_t adaln_fused_peak = measure_peak([&]() {
            return adaln_mod_cast_fused(norm, gain, shift, mx::bfloat16);
        });
        const size_t res_stock_peak = measure_peak([&]() {
            return stock_gated_res(x, proj, gate, mx::bfloat16);
        });
        const size_t res_fused_peak = measure_peak([&]() {
            return gated_residual_fused(x, proj, gate, mx::bfloat16);
        });

        constexpr size_t kMinSaveBytes = 32ULL * 1024ULL * 1024ULL;
        check(adaln_fused_peak + kMinSaveBytes <= adaln_stock_peak,
              "krea2_adaln_mod_cast_fused_reduces_peak_memory");
        check(res_fused_peak + kMinSaveBytes <= res_stock_peak,
              "krea2_gated_residual_fused_reduces_peak_memory");

        // Multi-layer FFN peak memory reduction gate (2 layers, [2048, 1024] -> ffn 8192).
        const int ffn_d = 1024;
        const int ffn_h = 8192;
        const auto fx = synth_typed({seq, ffn_d}, seed, mx::bfloat16, 0.1f);
        const auto fg0 = synth_typed({ffn_h, ffn_d}, seed, mx::bfloat16, 0.02f);
        const auto fu0 = synth_typed({ffn_h, ffn_d}, seed, mx::bfloat16, 0.02f);
        const auto fd0 = synth_typed({ffn_d, ffn_h}, seed, mx::bfloat16, 0.02f);
        const auto fg1 = synth_typed({ffn_h, ffn_d}, seed, mx::bfloat16, 0.02f);
        const auto fu1 = synth_typed({ffn_h, ffn_d}, seed, mx::bfloat16, 0.02f);
        const auto fd1 = synth_typed({ffn_d, ffn_h}, seed, mx::bfloat16, 0.02f);
        mx::eval(fx, fg0, fu0, fd0, fg1, fu1, fd1);
        mx::synchronize();

        auto run_2l_ffn = [&](bool fused) {
            auto step = [&](const Array& in, const Array& wg, const Array& wu, const Array& wd) {
                const auto g = mx::matmul(in, mx::transpose(wg));
                const auto u = mx::matmul(in, mx::transpose(wu));
                const auto act = fused ? swiglu_fused(g, u) : stock_swiglu(g, u);
                return in + mx::matmul(act, mx::transpose(wd));
            };
            return step(step(fx, fg0, fu0, fd0), fg1, fu1, fd1);
        };

        // Warmup and 0-ULP check on the 2-layer FFN.
        const auto ffn_ref = run_2l_ffn(false);
        const auto ffn_got = run_2l_ffn(true);
        check(bit_equal_raw(ffn_ref, ffn_got), "krea2_2l_ffn_swiglu_fused_0_ulp");

        const size_t ffn_stock_peak = measure_peak([&]() { return run_2l_ffn(false); });
        const size_t ffn_fused_peak = measure_peak([&]() { return run_2l_ffn(true); });
        constexpr size_t kMinFfnSaveBytes = 16ULL * 1024ULL * 1024ULL;
        check(ffn_fused_peak + kMinFfnSaveBytes <= ffn_stock_peak,
              "krea2_2l_ffn_swiglu_fused_reduces_peak_memory");
    }
}

void test_krea2_quantized_dit_pipe_stage_0_ulp_and_peak() {
    struct ScopedDefaultDevice {
        mx::Device prev;
        explicit ScopedDefaultDevice(mx::Device next) : prev(mx::default_device()) {
            mx::set_default_device(next);
        }
        ~ScopedDefaultDevice() {
            mx::set_default_device(prev);
        }
    };

    auto all_finite = [](const Array& a) {
        const auto f = mx::all(mx::isfinite(a));
        mx::eval(f);
        return f.item<bool>();
    };

    uint32_t seed = 10400;

    // 1. GPU W8A8 int8_convrot: single-stream and paired CFG must hit exact 4 * n_layers
    //    and 8 * n_layers pipe steps under default (=1), 0 under =0, and match bit-for-bit.
    {
        DitConfig cfg = make_synth_dit_cfg();
        cfg.num_layers = 2;
        auto raw = build_krea2_single_file(cfg, "", mx::bfloat16, mx::bfloat16, true, 10410);
        Weights w;
        normalize_krea2_tensors(raw, w, &cfg);
        const Array lat = synth_f32({1, 16, 4, 6}, seed, 0.3f);
        const Array pos_txt = synth_typed({5, cfg.hidden_size}, seed, mx::bfloat16, 0.2f);
        const Array neg_txt = synth_typed({4, cfg.hidden_size}, seed, mx::bfloat16, 0.2f);
        const auto rope = build_3d_interleaved_rope(2, 3, cfg);
        const auto tm = compute_timestep_mod(w, 0.65f, cfg);
        mx::eval(lat, pos_txt, neg_txt, rope.cos, rope.sin, tm.temb, tm.temb_mod);

        Array single_pipe(0.0f);
        uint64_t single_pipe_hits = 0;
        {
            ScopedEnvVar enable_pipe("VESPERFORGE_KREA2_PIPE_STAGE", nullptr);
            const uint64_t c0 = dit_pipe_stage_step_count();
            single_pipe = dit_forward_with_mod(w, lat, pos_txt, rope, tm, cfg);
            mx::eval(single_pipe);
            single_pipe_hits = dit_pipe_stage_step_count() - c0;
        }
        Array single_stock(0.0f);
        uint64_t single_stock_hits = 0;
        {
            ScopedEnvVar disable_pipe("VESPERFORGE_KREA2_PIPE_STAGE", "0");
            const uint64_t c0 = dit_pipe_stage_step_count();
            single_stock = dit_forward_with_mod(w, lat, pos_txt, rope, tm, cfg);
            mx::eval(single_stock);
            single_stock_hits = dit_pipe_stage_step_count() - c0;
        }
        check(single_pipe_hits == static_cast<uint64_t>(4 * cfg.num_layers) &&
                  single_stock_hits == 0 &&
                  all_finite(single_pipe) &&
                  bit_equal_f32(single_pipe, single_stock),
              "krea2_i8_pipe_stage_single_stream_hits_and_0_ulp");

        Array cfg_pos_pipe(0.0f), cfg_neg_pipe(0.0f);
        uint64_t cfg_pipe_hits = 0;
        {
            ScopedEnvVar enable_pipe("VESPERFORGE_KREA2_PIPE_STAGE", nullptr);
            const uint64_t c0 = dit_pipe_stage_step_count();
            std::tie(cfg_pos_pipe, cfg_neg_pipe) =
                dit_forward_pair(w, lat, pos_txt, neg_txt, rope, tm, cfg);
            mx::eval(cfg_pos_pipe, cfg_neg_pipe);
            cfg_pipe_hits = dit_pipe_stage_step_count() - c0;
        }
        Array cfg_pos_stock(0.0f), cfg_neg_stock(0.0f);
        uint64_t cfg_stock_hits = 0;
        {
            ScopedEnvVar disable_pipe("VESPERFORGE_KREA2_PIPE_STAGE", "0");
            const uint64_t c0 = dit_pipe_stage_step_count();
            std::tie(cfg_pos_stock, cfg_neg_stock) =
                dit_forward_pair(w, lat, pos_txt, neg_txt, rope, tm, cfg);
            mx::eval(cfg_pos_stock, cfg_neg_stock);
            cfg_stock_hits = dit_pipe_stage_step_count() - c0;
        }
        check(cfg_pipe_hits == static_cast<uint64_t>(8 * cfg.num_layers) &&
                  cfg_stock_hits == 0 &&
                  all_finite(cfg_pos_pipe) && all_finite(cfg_neg_pipe) &&
                  bit_equal_f32(cfg_pos_pipe, cfg_pos_stock) &&
                  bit_equal_f32(cfg_neg_pipe, cfg_neg_stock),
              "krea2_i8_pipe_stage_cfg_pair_hits_and_0_ulp");

        // CPU default device must bypass GPU stage pipelining (0 hits).
        {
            ScopedEnvVar enable_pipe("VESPERFORGE_KREA2_PIPE_STAGE", nullptr);
            ScopedDefaultDevice cpu_dev(mx::Device::cpu);
            const uint64_t c0 = dit_pipe_stage_step_count();
            const Array cpu_out = dit_forward_with_mod(w, lat, pos_txt, rope, tm, cfg);
            mx::eval(cpu_out);
            const uint64_t cpu_hits = dit_pipe_stage_step_count() - c0;
            check(cpu_hits == 0 && all_finite(cpu_out),
                  "krea2_i8_pipe_stage_cpu_device_zero_hits");
        }
    }

    // 2. GPU BF16 dense path enables fused RMSNorm adaLN and stage pipelining by default,
    //    and reverts cleanly to 0 hits when either toggle is disabled or on CPU.
    {
        DitConfig cfg = make_synth_dit_cfg();
        cfg.num_layers = 2;
        auto raw = build_krea2_single_file(cfg, "", mx::bfloat16, mx::bfloat16, false, 10460);
        Weights w;
        normalize_krea2_tensors(raw, w, &cfg);
        const Array lat = synth_f32({1, 16, 4, 6}, seed, 0.3f);
        const Array txt = synth_typed({5, cfg.hidden_size}, seed, mx::bfloat16, 0.2f);
        const auto rope = build_3d_interleaved_rope(2, 3, cfg);
        const auto tm = compute_timestep_mod(w, 0.65f, cfg);
        mx::eval(lat, txt, rope.cos, rope.sin, tm.temb, tm.temb_mod);

        Array out_pipe(0.0f);
        uint64_t pipe_hits = 0;
        uint64_t k1_hits = 0;
        uint64_t k2_hits = 0;
        {
            ScopedEnvVar en_pipe("VESPERFORGE_KREA2_PIPE_STAGE", nullptr);
            ScopedEnvVar en_act("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", nullptr);
            const uint64_t p0 = dit_pipe_stage_step_count();
            const uint64_t k0 = rms_adaln_cast_fused_hit_count();
            const uint64_t r0 = gated_residual_rms_adaln_cast_fused_hit_count();
            out_pipe = dit_forward_with_mod(w, lat, txt, rope, tm, cfg);
            mx::eval(out_pipe);
            pipe_hits = dit_pipe_stage_step_count() - p0;
            k1_hits = rms_adaln_cast_fused_hit_count() - k0;
            k2_hits = gated_residual_rms_adaln_cast_fused_hit_count() - r0;
        }
        Array out_nopipe(0.0f);
        uint64_t nopipe_hits = 0;
        uint64_t nopipe_k1_hits = 0;
        uint64_t nopipe_k2_hits = 0;
        {
            ScopedEnvVar dis_pipe("VESPERFORGE_KREA2_PIPE_STAGE", "0");
            const uint64_t p0 = dit_pipe_stage_step_count();
            const uint64_t k0 = rms_adaln_cast_fused_hit_count();
            const uint64_t r0 = gated_residual_rms_adaln_cast_fused_hit_count();
            out_nopipe = dit_forward_with_mod(w, lat, txt, rope, tm, cfg);
            mx::eval(out_nopipe);
            nopipe_hits = dit_pipe_stage_step_count() - p0;
            nopipe_k1_hits = rms_adaln_cast_fused_hit_count() - k0;
            nopipe_k2_hits = gated_residual_rms_adaln_cast_fused_hit_count() - r0;
        }
        Array out_noact(0.0f);
        uint64_t noact_pipe_hits = 0;
        uint64_t noact_k1_hits = 0;
        uint64_t noact_k2_hits = 0;
        {
            ScopedEnvVar en_pipe("VESPERFORGE_KREA2_PIPE_STAGE", nullptr);
            ScopedEnvVar dis_act("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "0");
            const uint64_t p0 = dit_pipe_stage_step_count();
            const uint64_t k0 = rms_adaln_cast_fused_hit_count();
            const uint64_t r0 = gated_residual_rms_adaln_cast_fused_hit_count();
            out_noact = dit_forward_with_mod(w, lat, txt, rope, tm, cfg);
            mx::eval(out_noact);
            noact_pipe_hits = dit_pipe_stage_step_count() - p0;
            noact_k1_hits = rms_adaln_cast_fused_hit_count() - k0;
            noact_k2_hits = gated_residual_rms_adaln_cast_fused_hit_count() - r0;
        }
        check(pipe_hits == static_cast<uint64_t>(4 * cfg.num_layers) &&
                  k1_hits == static_cast<uint64_t>(cfg.num_layers + 1) &&
                  k2_hits == static_cast<uint64_t>(cfg.num_layers) &&
                  nopipe_hits == 0 && nopipe_k1_hits == k1_hits && nopipe_k2_hits == k2_hits &&
                  noact_pipe_hits == 0 && noact_k1_hits == 0 && noact_k2_hits == 0 &&
                  all_finite(out_pipe) &&
                  bit_equal_f32(out_pipe, out_nopipe) &&
                  bit_equal_f32(out_pipe, out_noact),
              "krea2_bf16_dense_pipe_stage_hits_and_0_ulp");
    }

    // 3. Same-scope IIFE net peak memory reduction gate on 4-layer W8A8 int8_convrot DiT.
    {
        DitConfig cfg{};
        cfg.num_layers = 4;
        cfg.hidden_size = 2048;
        cfg.num_heads = 16;
        cfg.num_kv_heads = 4;
        cfg.head_dim = 128;
        cfg.ffn_size = 8192;
        cfg.text_hidden_size = 256;
        cfg.text_fusion_num_heads = 4;
        cfg.text_fusion_num_kv_heads = 4;
        cfg.text_fusion_head_dim = 64;
        cfg.text_fusion_ffn_size = 512;
        cfg.num_layerwise_blocks = 1;
        cfg.num_refiner_blocks = 1;
        cfg.num_taps = 4;
        cfg.timestep_embed_dim = 128;
        cfg.rope_axes_dim = {32, 48, 48};

        auto raw = build_krea2_single_file(cfg, "", mx::bfloat16, mx::bfloat16, true, 10500);
        Weights w;
        normalize_krea2_tensors(raw, w, &cfg);
        unload_text_fusion(w);
        const auto tm = compute_timestep_mod(w, 0.5f, cfg);
        mx::eval(tm.temb, tm.temb_mod);
        unload_timestep_mlp(w);
        std::vector<Array> eval_w;
        eval_w.reserve(w.tensors.size());
        for (const auto& [_, v] : w.tensors) {
            eval_w.push_back(v);
        }
        mx::eval(eval_w);
        eval_w.clear();

        // 512x512 latent (lat=64x64 -> l_img=1024, l_txt=64 -> seq=1088)
        const Array lat = synth_f32({1, 16, 64, 64}, seed, 0.3f);
        const Array txt = synth_typed({64, cfg.hidden_size}, seed, mx::bfloat16, 0.2f);
        const auto rope = build_3d_interleaved_rope(32, 32, cfg);
        mx::eval(lat, txt, rope.cos, rope.sin);
        mx::synchronize();

        auto measure_net_peak = [&](const char* env_val, Array& out_arr, uint64_t& hits) -> size_t {
            ScopedEnvVar toggle("VESPERFORGE_KREA2_PIPE_STAGE", env_val);
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            const size_t base = mx::get_active_memory();
            const uint64_t c0 = dit_pipe_stage_step_count();
            out_arr = [&]() {
                return dit_forward_with_mod(w, lat, txt, rope, tm, cfg);
            }();
            mx::eval(out_arr);
            mx::synchronize();
            hits = dit_pipe_stage_step_count() - c0;
            const size_t peak = mx::get_peak_memory();
            return peak > base ? (peak - base) : 0;
        };

        // Warmup both paths so Metal pipelines are compiled before peak measurement.
        {
            Array warm_a(0.0f), warm_b(0.0f);
            uint64_t ha = 0, hb = 0;
            (void)measure_net_peak("0", warm_a, ha);
            (void)measure_net_peak(nullptr, warm_b, hb);
        }

        Array out_stock(0.0f), out_pipe(0.0f);
        uint64_t hits_stock = 0, hits_pipe = 0;
        const size_t net_stock = measure_net_peak("0", out_stock, hits_stock);
        const size_t net_pipe = measure_net_peak(nullptr, out_pipe, hits_pipe);
        std::printf("  krea2_i8_pipe_stage net_peak: stock=%.1f MiB pipe=%.1f MiB delta=%.1f MiB\n",
                    static_cast<double>(net_stock) / (1024.0 * 1024.0),
                    static_cast<double>(net_pipe) / (1024.0 * 1024.0),
                    static_cast<double>(net_pipe) / (1024.0 * 1024.0) -
                        static_cast<double>(net_stock) / (1024.0 * 1024.0));
        constexpr size_t kMinPipePeakSave = 16ULL * 1024ULL * 1024ULL;
        check(hits_stock == 0 &&
                  hits_pipe == static_cast<uint64_t>(4 * cfg.num_layers) &&
                  all_finite(out_pipe) &&
                  bit_equal_f32(out_pipe, out_stock) &&
                  net_pipe + kMinPipePeakSave <= net_stock,
              "krea2_i8_pipe_stage_reduces_net_peak_memory_0_ulp");
    }
}

void test_krea2_bf16_rms_adaln_cast_and_pipe_stage_0_ulp_and_peak() {
    struct ScopedDefaultDevice {
        mx::Device prev;
        explicit ScopedDefaultDevice(mx::Device next) : prev(mx::default_device()) {
            mx::set_default_device(next);
        }
        ~ScopedDefaultDevice() {
            mx::set_default_device(prev);
        }
    };

    auto stock_rms_adaln = [](const Array& x, const Array& nw, const Array& gain,
                              const Array& shift, float eps, mx::Dtype dt) {
        const auto x32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
        const auto norm = mx::fast::rms_norm(x32, nw, eps);
        const auto h32 = gain * norm + shift;
        return h32.dtype() == dt ? h32 : mx::astype(h32, dt);
    };

    auto bit_equal_raw = [](const Array& a_in, const Array& b_in) {
        Array a = mx::contiguous(a_in);
        Array b = mx::contiguous(b_in);
        mx::eval(a, b);
        mx::synchronize();
        if (a.shape() != b.shape() || a.dtype() != b.dtype() || a.nbytes() != b.nbytes()) {
            return false;
        }
        return std::memcmp(a.data<void>(), b.data<void>(), a.nbytes()) == 0;
    };

    auto all_finite = [](const Array& a) {
        const auto f = mx::all(mx::isfinite(a));
        mx::eval(f);
        return f.item<bool>();
    };

    uint32_t seed = 10700;
    constexpr float eps = 1e-5f;

    // 1. Hit count coverage across default GPU, disabled env, CPU, unsupported widths and dtypes.
    {
        bool ok = true;
        for (int d : {256, 6144}) {
            const Array x = synth_typed({4, d}, seed, mx::bfloat16, 0.4f);
            const Array nw = Array(1.0f, mx::float32) + synth_f32({d}, seed, 0.1f);
            const Array gain = Array(1.0f, mx::float32) + synth_f32({1, d}, seed, 0.2f);
            const Array shift = synth_f32({1, d}, seed, 0.2f);
            mx::eval(x, nw, gain, shift);

            ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", nullptr);
            const uint64_t h0 = rms_adaln_cast_fused_hit_count();
            const Array got = rms_adaln_cast_fused(x, nw, gain, shift, eps, mx::bfloat16);
            const uint64_t h_gpu = rms_adaln_cast_fused_hit_count() - h0;
            const Array ref = stock_rms_adaln(x, nw, gain, shift, eps, mx::bfloat16);
            ok = ok && (h_gpu == 1) && bit_equal_raw(got, ref);

            {
                ScopedEnvVar dis("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "0");
                const uint64_t hd0 = rms_adaln_cast_fused_hit_count();
                const Array got_dis = rms_adaln_cast_fused(x, nw, gain, shift, eps, mx::bfloat16);
                const uint64_t h_dis = rms_adaln_cast_fused_hit_count() - hd0;
                ok = ok && (h_dis == 0) && bit_equal_raw(got_dis, ref);
            }

            {
                ScopedDefaultDevice cpu(mx::Device::cpu);
                const uint64_t hc0 = rms_adaln_cast_fused_hit_count();
                const Array got_cpu = rms_adaln_cast_fused(x, nw, gain, shift, eps, mx::bfloat16);
                const uint64_t h_cpu = rms_adaln_cast_fused_hit_count() - hc0;
                const Array ref_cpu = stock_rms_adaln(x, nw, gain, shift, eps, mx::bfloat16);
                ok = ok && (h_cpu == 0) && bit_equal_raw(got_cpu, ref_cpu);
            }
        }

        // Unsupported widths (not a multiple of 128 or above 8192) must record 0 hits.
        for (int bad_d : {96, 192, 9216}) {
            const Array x = synth_typed({2, bad_d}, seed, mx::bfloat16, 0.3f);
            const Array nw = Array(1.0f, mx::float32) + synth_f32({bad_d}, seed, 0.1f);
            const Array gain = Array(1.0f, mx::float32) + synth_f32({1, bad_d}, seed, 0.1f);
            const Array shift = synth_f32({1, bad_d}, seed, 0.1f);
            mx::eval(x, nw, gain, shift);
            const uint64_t h0 = rms_adaln_cast_fused_hit_count();
            const Array got = rms_adaln_cast_fused(x, nw, gain, shift, eps, mx::bfloat16);
            const uint64_t hits = rms_adaln_cast_fused_hit_count() - h0;
            const Array ref = stock_rms_adaln(x, nw, gain, shift, eps, mx::bfloat16);
            ok = ok && (hits == 0) && bit_equal_raw(got, ref);
        }

        // Non-BF16 dtypes must record 0 hits and match stock.
        for (mx::Dtype dt : {mx::float16, mx::float32}) {
            const int d = 256;
            const Array x = synth_typed({2, d}, seed, dt, 0.3f);
            const Array nw = Array(1.0f, mx::float32) + synth_f32({d}, seed, 0.1f);
            const Array gain = Array(1.0f, mx::float32) + synth_f32({1, d}, seed, 0.1f);
            const Array shift = synth_f32({1, d}, seed, 0.1f);
            mx::eval(x, nw, gain, shift);
            const uint64_t h0 = rms_adaln_cast_fused_hit_count();
            const Array got = rms_adaln_cast_fused(x, nw, gain, shift, eps, dt);
            const uint64_t hits = rms_adaln_cast_fused_hit_count() - h0;
            const Array ref = stock_rms_adaln(x, nw, gain, shift, eps, dt);
            ok = ok && (hits == 0) && bit_equal_raw(got, ref);
        }
        check(ok, "krea2_rms_adaln_cast_fused_hit_counts_and_fallback_0_ulp");
    }

    // 2. Single-row extreme isolation (+0, -0, +inf, -inf, qNaN, subnormal, BF16 max 0x7f7f0000).
    {
        float max_bf16 = 0.0f;
        const uint32_t max_bf16_bits = 0x7f7f0000u;
        std::memcpy(&max_bf16, &max_bf16_bits, sizeof(float));
        float sub_bf16 = 0.0f;
        const uint32_t sub_bf16_bits = 0x00010000u;
        std::memcpy(&sub_bf16, &sub_bf16_bits, sizeof(float));
        const float extremes[] = {
            0.0f,
            -0.0f,
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(),
            sub_bf16,
            -sub_bf16,
            max_bf16,
            -max_bf16,
        };
        bool ext_ok = true;
        for (int d : {256, 6144}) {
            const Array nw = Array(1.0f, mx::float32) + synth_f32({d}, seed, 0.1f);
            const Array gain = Array(1.0f, mx::float32) + synth_f32({1, d}, seed, 0.2f);
            const Array shift = synth_f32({1, d}, seed, 0.2f);
            const Array zero_shift = mx::zeros({1, d}, mx::float32);
            mx::eval(nw, gain, shift, zero_shift);
            for (float v : extremes) {
                std::vector<float> row(static_cast<size_t>(d), 0.25f);
                row[0] = v;
                row[static_cast<size_t>(d - 1)] = v;
                const Array x1 = mx::astype(Array(row.data(), {1, d}, mx::float32), mx::bfloat16);
                mx::eval(x1);
                const uint64_t h0 = rms_adaln_cast_fused_hit_count();
                const Array got = rms_adaln_cast_fused(x1, nw, gain, shift, eps, mx::bfloat16);
                const uint64_t hits = rms_adaln_cast_fused_hit_count() - h0;
                const Array ref = stock_rms_adaln(x1, nw, gain, shift, eps, mx::bfloat16);
                ext_ok = ext_ok && (hits == 1) && bit_equal_raw(got, ref);
            }
            // Verify signed zero preservation under unit norm weight, unit gain and -0.0f shift.
            const Array unit_nw = mx::ones({d}, mx::float32);
            const Array unit_gain = mx::ones({1, d}, mx::float32);
            float neg_zero_f = 0.0f;
            const uint32_t neg_zero_bits = 0x80000000u;
            std::memcpy(&neg_zero_f, &neg_zero_bits, sizeof(float));
            const Array neg_zero_shift = mx::full({1, d}, neg_zero_f, mx::float32);
            mx::eval(unit_nw, unit_gain, neg_zero_shift);
            {
                std::vector<float> row(static_cast<size_t>(d), neg_zero_f);
                const Array x1 = mx::astype(Array(row.data(), {1, d}, mx::float32), mx::bfloat16);
                mx::eval(x1);
                const uint64_t h0 = rms_adaln_cast_fused_hit_count();
                const Array got = rms_adaln_cast_fused(x1, unit_nw, unit_gain, neg_zero_shift, eps, mx::bfloat16);
                const uint64_t hits = rms_adaln_cast_fused_hit_count() - h0;
                const Array ref = stock_rms_adaln(x1, unit_nw, unit_gain, neg_zero_shift, eps, mx::bfloat16);
                const Array got_c = mx::contiguous(got);
                mx::eval(got_c);
                mx::synchronize();
                const auto* got_bits = reinterpret_cast<const uint16_t*>(got_c.data<mx::bfloat16_t>());
                bool all_neg_zero = true;
                for (size_t idx = 0; idx < got_c.size(); ++idx) {
                    if (got_bits[idx] != 0x8000u) {
                        all_neg_zero = false;
                        break;
                    }
                }
                ext_ok = ext_ok && (hits == 1) && all_neg_zero && bit_equal_raw(got, ref);
            }
            {
                std::vector<float> row(static_cast<size_t>(d), 0.0f);
                const Array x1 = mx::astype(Array(row.data(), {1, d}, mx::float32), mx::bfloat16);
                mx::eval(x1);
                const uint64_t h0 = rms_adaln_cast_fused_hit_count();
                const Array got = rms_adaln_cast_fused(x1, unit_nw, unit_gain, zero_shift, eps, mx::bfloat16);
                const uint64_t hits = rms_adaln_cast_fused_hit_count() - h0;
                const Array ref = stock_rms_adaln(x1, unit_nw, unit_gain, zero_shift, eps, mx::bfloat16);
                ext_ok = ext_ok && (hits == 1) && bit_equal_raw(got, ref);
            }
        }
        check(ext_ok, "krea2_rms_adaln_cast_fused_single_row_extremes_0_ulp");
    }

    // 2b. Wide boundary parity (4096, 4224, 6144, 8192) including cancelling shift amplification.
    {
        bool wide_ok = true;
        for (int d : {4096, 4224, 6144, 8192}) {
            std::vector<float> x_vals(static_cast<size_t>(d), 0.0f);
            x_vals[0] = 4096.0f;
            for (int j = 3584; j < 3588; ++j) {
                x_vals[static_cast<size_t>(j)] = 1.0f;
            }
            for (int j = d - 4; j < d; ++j) {
                x_vals[static_cast<size_t>(j)] = 1.0f;
            }
            const Array x1 = mx::astype(Array(x_vals.data(), {1, d}, mx::float32), mx::bfloat16);
            const Array nw = mx::ones({d}, mx::float32);
            const Array ref_norm = mx::fast::rms_norm(mx::astype(x1, mx::float32), nw, eps);
            mx::eval(ref_norm);
            mx::synchronize();
            std::vector<float> gain_vals(static_cast<size_t>(d), 1.0f);
            std::vector<float> shift_vals(static_cast<size_t>(d), 0.0f);
            gain_vals[0] = 65536.0f;
            shift_vals[0] = -65536.0f * ref_norm.data<float>()[0];
            const Array gain = Array(gain_vals.data(), {1, d}, mx::float32);
            const Array shift = Array(shift_vals.data(), {1, d}, mx::float32);
            mx::eval(x1, nw, gain, shift);

            const uint64_t h0 = rms_adaln_cast_fused_hit_count();
            const Array got = rms_adaln_cast_fused(x1, nw, gain, shift, eps, mx::bfloat16);
            const uint64_t hits = rms_adaln_cast_fused_hit_count() - h0;
            const Array ref = stock_rms_adaln(x1, nw, gain, shift, eps, mx::bfloat16);
            wide_ok = wide_ok && (hits == 1) && bit_equal_raw(got, ref);
        }
        check(wide_ok, "krea2_rms_adaln_cast_fused_wide_boundary_cancelling_shift_0_ulp");
    }

    // 2c. Wide probe override=false at d=6144 must force both direct and DiT paths to fallback.
    {
        struct ScopedWideOverride {
            explicit ScopedWideOverride(std::optional<bool> v) {
                set_rms_adaln_wide_qualified_override_for_test(v);
            }
            ~ScopedWideOverride() {
                set_rms_adaln_wide_qualified_override_for_test(std::nullopt);
            }
        };

        const int d = 6144;
        const Array x = synth_typed({2, d}, seed, mx::bfloat16, 0.3f);
        const Array nw = Array(1.0f, mx::float32) + synth_f32({d}, seed, 0.1f);
        const Array gain = Array(1.0f, mx::float32) + synth_f32({1, d}, seed, 0.2f);
        const Array shift = synth_f32({1, d}, seed, 0.2f);
        mx::eval(x, nw, gain, shift);
        const Array ref = stock_rms_adaln(x, nw, gain, shift, eps, mx::bfloat16);

        uint64_t direct_hits = 1;
        Array direct_got(0.0f);
        {
            ScopedWideOverride dis(false);
            const uint64_t h0 = rms_adaln_cast_fused_hit_count();
            direct_got = rms_adaln_cast_fused(x, nw, gain, shift, eps, mx::bfloat16);
            direct_hits = rms_adaln_cast_fused_hit_count() - h0;
        }

        DitConfig cfg{};
        cfg.num_layers = 1;
        cfg.hidden_size = 6144;
        cfg.num_heads = 48;
        cfg.num_kv_heads = 12;
        cfg.head_dim = 128;
        cfg.ffn_size = 256;
        cfg.text_hidden_size = 256;
        cfg.text_fusion_num_heads = 4;
        cfg.text_fusion_num_kv_heads = 4;
        cfg.text_fusion_head_dim = 64;
        cfg.text_fusion_ffn_size = 256;
        cfg.num_layerwise_blocks = 1;
        cfg.num_refiner_blocks = 1;
        cfg.num_taps = 4;
        cfg.timestep_embed_dim = 128;
        cfg.rope_axes_dim = {32, 48, 48};

        auto raw = build_krea2_single_file(cfg, "", mx::bfloat16, mx::bfloat16, false, 10750);
        Weights w;
        normalize_krea2_tensors(raw, w, &cfg);
        unload_text_fusion(w);
        const auto tm = compute_timestep_mod(w, 0.5f, cfg);
        mx::eval(tm.temb, tm.temb_mod);
        unload_timestep_mlp(w);
        const Array lat = synth_f32({1, 16, 2, 2}, seed, 0.3f);
        const Array txt = synth_typed({1, cfg.hidden_size}, seed, mx::bfloat16, 0.2f);
        const auto rope = build_3d_interleaved_rope(1, 1, cfg);
        mx::eval(lat, txt, rope.cos, rope.sin);

        Array dit_default(0.0f), dit_dis(0.0f);
        uint64_t p_def = 0, k_def = 0, r_def = 0, p_dis = 1, k_dis = 1, r_dis = 1;
        {
            const uint64_t p0 = dit_pipe_stage_step_count();
            const uint64_t k0 = rms_adaln_cast_fused_hit_count();
            const uint64_t r0 = gated_residual_rms_adaln_cast_fused_hit_count();
            dit_default = dit_forward_with_mod(w, lat, txt, rope, tm, cfg);
            mx::eval(dit_default);
            p_def = dit_pipe_stage_step_count() - p0;
            k_def = rms_adaln_cast_fused_hit_count() - k0;
            r_def = gated_residual_rms_adaln_cast_fused_hit_count() - r0;
        }
        {
            ScopedWideOverride dis(false);
            const uint64_t p0 = dit_pipe_stage_step_count();
            const uint64_t k0 = rms_adaln_cast_fused_hit_count();
            const uint64_t r0 = gated_residual_rms_adaln_cast_fused_hit_count();
            dit_dis = dit_forward_with_mod(w, lat, txt, rope, tm, cfg);
            mx::eval(dit_dis);
            p_dis = dit_pipe_stage_step_count() - p0;
            k_dis = rms_adaln_cast_fused_hit_count() - k0;
            r_dis = gated_residual_rms_adaln_cast_fused_hit_count() - r0;
        }
        check(direct_hits == 0 && bit_equal_raw(direct_got, ref) &&
                  p_def == 4 && k_def == 2 && r_def == 1 &&
                  p_dis == 0 && k_dis == 0 && r_dis == 0 &&
                  all_finite(dit_dis) && bit_equal_f32(dit_dis, dit_default),
              "krea2_rms_adaln_cast_wide_probe_false_fallback_0_ulp");
    }

    {
        constexpr int d = 6144;
        const auto x = synth_typed({4, d}, seed, mx::bfloat16, 0.4f);
        const auto backing = 1.0f + synth_f32({d + 1}, seed, 0.12f);
        mx::eval(backing);
        const auto w = mx::slice(backing, {1}, {d + 1});
        mx::eval(w);
        const auto shift = synth_f32({d}, seed, 0.12f);
        const auto got = rms_adaln_cast_fused(x, w, w, shift, eps, mx::bfloat16);
        const auto ref = stock_rms_adaln(x, w, w, shift, eps, mx::bfloat16);
        check(w.ndim() == 1 && w.offset() == 4u &&
                  reinterpret_cast<uintptr_t>(w.data<float>()) % 16u == 4u &&
                  bit_equal_raw(got, ref),
              "krea2_rms_adaln_cast_weight_4b_slice_0_ulp");
    }

    // 3. Unevaluated lazy mx::slice input (!is_available()) must stay 0-ULP vs stock graph.
    {
        const int d = 6144;
        const Array big_x = synth_typed({10, d + 64}, seed, mx::bfloat16, 0.3f);
        const Array nw = Array(1.0f, mx::float32) + synth_f32({d}, seed, 0.1f);
        const Array mod_big = synth_f32({6, d}, seed, 0.2f);
        mx::eval(big_x, nw, mod_big);

        const Array lazy_x = mx::slice(big_x, {2, 32}, {7, 32 + d});
        const Array lazy_gain = Array(1.0f, mx::float32) + mx::slice(mod_big, {0, 0}, {1, d});
        const Array lazy_shift = mx::slice(mod_big, {1, 0}, {2, d});
        const bool was_lazy = !lazy_x.is_available() && !lazy_gain.is_available() && !lazy_shift.is_available();
        const uint64_t h0 = rms_adaln_cast_fused_hit_count();
        const Array got = rms_adaln_cast_fused(lazy_x, nw, lazy_gain, lazy_shift, eps, mx::bfloat16);
        const uint64_t hits = rms_adaln_cast_fused_hit_count() - h0;
        const Array ref = stock_rms_adaln(lazy_x, nw, lazy_gain, lazy_shift, eps, mx::bfloat16);
        check(was_lazy && hits == 1 && all_finite(got) && bit_equal_raw(got, ref),
              "krea2_rms_adaln_cast_fused_lazy_slice_0_ulp");
    }

    // 4. True qNaN buffer pool poisoning with direct pointer reuse.
    {
        const int rows = 4;
        const int d = 6144;
        const Array x = synth_typed({rows, d}, seed, mx::bfloat16, 0.3f);
        const Array nw = Array(1.0f, mx::float32) + synth_f32({d}, seed, 0.1f);
        const Array gain = Array(1.0f, mx::float32) + synth_f32({1, d}, seed, 0.2f);
        const Array shift = synth_f32({1, d}, seed, 0.2f);
        const Array ref = stock_rms_adaln(x, nw, gain, shift, eps, mx::bfloat16);
        mx::eval(x, nw, gain, shift, ref);
        mx::synchronize();

        // Warmup kernel pipeline before poisoning the allocator pool.
        {
            const Array warm = rms_adaln_cast_fused(x, nw, gain, shift, eps, mx::bfloat16);
            mx::eval(warm);
            mx::synchronize();
        }

        mx::synchronize();
        mx::clear_cache();
        uintptr_t poison_addr = 0;
        {
            const Array poison = mx::full({rows, d}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
            mx::eval(poison);
            mx::synchronize();
            poison_addr = reinterpret_cast<uintptr_t>(poison.data<void>());
        }
        mx::synchronize();

        const uint64_t h0 = rms_adaln_cast_fused_hit_count();
        const Array got = rms_adaln_cast_fused(x, nw, gain, shift, eps, mx::bfloat16);
        const uint64_t hits = rms_adaln_cast_fused_hit_count() - h0;
        mx::eval(got);
        mx::synchronize();
        const uintptr_t got_addr = reinterpret_cast<uintptr_t>(got.data<void>());
        check(hits == 1 && poison_addr != 0 && got_addr == poison_addr && all_finite(got) && bit_equal_raw(got, ref),
              "krea2_rms_adaln_cast_fused_qnan_pool_reuse_0_ulp");
    }

    // 5. Same-scope 4-layer BF16 dense DiT end-to-end 0-ULP and net peak memory reduction gate.
    {
        DitConfig cfg{};
        cfg.num_layers = 4;
        cfg.hidden_size = 2048;
        cfg.num_heads = 16;
        cfg.num_kv_heads = 4;
        cfg.head_dim = 128;
        cfg.ffn_size = 8192;
        cfg.text_hidden_size = 256;
        cfg.text_fusion_num_heads = 4;
        cfg.text_fusion_num_kv_heads = 4;
        cfg.text_fusion_head_dim = 64;
        cfg.text_fusion_ffn_size = 512;
        cfg.num_layerwise_blocks = 1;
        cfg.num_refiner_blocks = 1;
        cfg.num_taps = 4;
        cfg.timestep_embed_dim = 128;
        cfg.rope_axes_dim = {32, 48, 48};

        auto raw = build_krea2_single_file(cfg, "", mx::bfloat16, mx::bfloat16, false, 10800);
        Weights w;
        normalize_krea2_tensors(raw, w, &cfg);
        unload_text_fusion(w);
        const auto tm = compute_timestep_mod(w, 0.5f, cfg);
        mx::eval(tm.temb, tm.temb_mod);
        unload_timestep_mlp(w);
        std::vector<Array> eval_w;
        eval_w.reserve(w.tensors.size());
        for (const auto& [_, v] : w.tensors) {
            eval_w.push_back(v);
        }
        mx::eval(eval_w);
        eval_w.clear();

        // 512x512 latent (lat=64x64 -> l_img=1024, l_txt=64 -> seq=1088)
        const Array lat = synth_f32({1, 16, 64, 64}, seed, 0.3f);
        const Array txt = synth_typed({64, cfg.hidden_size}, seed, mx::bfloat16, 0.2f);
        const auto rope = build_3d_interleaved_rope(32, 32, cfg);
        mx::eval(lat, txt, rope.cos, rope.sin);
        mx::synchronize();

        auto measure_net_peak = [&](const char* pipe, const char* activations, Array& out_arr,
                                    uint64_t& pipe_hits, uint64_t& k1_hits) -> size_t {
            ScopedEnvVar toggle("VESPERFORGE_KREA2_PIPE_STAGE", pipe);
            ScopedEnvVar activation_toggle("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", activations);
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            const size_t base = mx::get_active_memory();
            const uint64_t p0 = dit_pipe_stage_step_count();
            const uint64_t k0 = rms_adaln_cast_fused_hit_count();
            const uint64_t r0 = gated_residual_rms_adaln_cast_fused_hit_count();
            out_arr = [&]() {
                return dit_forward_with_mod(w, lat, txt, rope, tm, cfg);
            }();
            mx::eval(out_arr);
            mx::synchronize();
            pipe_hits = dit_pipe_stage_step_count() - p0;
            k1_hits = (rms_adaln_cast_fused_hit_count() - k0) +
                      (gated_residual_rms_adaln_cast_fused_hit_count() - r0);
            const size_t peak = mx::get_peak_memory();
            return peak > base ? (peak - base) : 0;
        };

        {
            Array warm_a(0.0f), warm_b(0.0f);
            uint64_t pa = 0, ka = 0, pb = 0, kb = 0;
            (void)measure_net_peak("0", "0", warm_a, pa, ka);
            (void)measure_net_peak(nullptr, nullptr, warm_b, pb, kb);
        }

        Array out_stock(0.0f), out_pipe(0.0f);
        uint64_t p_stock = 0, k_stock = 0, p_pipe = 0, k_pipe = 0;
        const size_t net_stock = measure_net_peak("0", "0", out_stock, p_stock, k_stock);
        const size_t net_pipe = measure_net_peak(nullptr, nullptr, out_pipe, p_pipe, k_pipe);
        std::printf("  krea2_bf16_pipe_stage net_peak: stock=%.1f MiB pipe=%.1f MiB delta=%.1f MiB\n",
                    static_cast<double>(net_stock) / (1024.0 * 1024.0),
                    static_cast<double>(net_pipe) / (1024.0 * 1024.0),
                    static_cast<double>(net_pipe) / (1024.0 * 1024.0) -
                        static_cast<double>(net_stock) / (1024.0 * 1024.0));
        constexpr size_t kMinBf16PipeSave = 16ULL * 1024ULL * 1024ULL;
        check(p_stock == 0 && k_stock == 0 &&
                  p_pipe == static_cast<uint64_t>(4 * cfg.num_layers) &&
                  k_pipe == static_cast<uint64_t>(2 * cfg.num_layers + 1) &&
                  all_finite(out_pipe) &&
                  bit_equal_f32(out_pipe, out_stock) &&
                  net_pipe + kMinBf16PipeSave <= net_stock,
              "krea2_bf16_pipe_stage_reduces_net_peak_memory_0_ulp");
    }
}

void test_krea2_gated_residual_rms_adaln_0ulp_and_guards() {
    auto make_bf16_u16 = [](const std::vector<uint16_t>& bits, const mx::Shape& shape) {
        auto buf = mx::allocator::malloc(bits.size() * sizeof(uint16_t));
        std::memcpy(buf.buffer().raw_ptr(), bits.data(), bits.size() * sizeof(uint16_t));
        return Array(std::move(buf), shape, mx::bfloat16);
    };
    struct ScopedDeviceKrea {
        mx::Device prev;
        explicit ScopedDeviceKrea(mx::Device next) : prev(mx::default_device()) {
            mx::set_default_device(next);
        }
        ~ScopedDeviceKrea() { mx::set_default_device(prev); }
    };
    constexpr float eps = 1e-5f;

    // (a) Bounded finite rows, row-isolated extreme rows, and isolated qNaN rows across widths.
    for (int d : {128, 256, 3072, 4096, 5120, 6144, 8192}) {
        constexpr int rows = 17;
        static constexpr uint16_t kBounded[] = {0x3f80, 0xbf80, 0x3f00, 0xbf00, 0x4040, 0xc040, 0x3d80, 0xbd80};
        uint32_t s = 20261224u + static_cast<uint32_t>(d);
        auto fill_bits = [&](const uint16_t* tbl, size_t n) {
            std::vector<uint16_t> out(n);
            for (auto& v : out) {
                s = s * 1664525u + 1013904223u;
                v = tbl[(s >> 16) % 8];
            }
            return out;
        };
        const size_t mat_n = static_cast<size_t>(rows) * static_cast<size_t>(d);
        auto b_bits = fill_bits(kBounded, mat_n);
        Array xb = make_bf16_u16(b_bits, {rows, d});
        Array pb = make_bf16_u16(fill_bits(kBounded, mat_n), {rows, d});
        // Row-isolated extremes so +/-BF16_MAX never collapse a whole row with bounded values.
        auto ext_bits = b_bits;
        auto set_row = [&](int r, uint16_t val) {
            for (int c = 0; c < d; ++c) {
                ext_bits[static_cast<size_t>(r) * static_cast<size_t>(d) + static_cast<size_t>(c)] = val;
            }
        };
        set_row(0, 0x8000);
        set_row(1, 0x0000);
        set_row(2, 0x0001);
        set_row(3, 0x8001);
        set_row(4, 0x7f7f);
        set_row(5, 0xff7f);
        Array xe = make_bf16_u16(ext_bits, {rows, d});
        Array pe = mx::zeros({rows, d}, mx::bfloat16);
        auto nan_bits = b_bits;
        nan_bits[3 * static_cast<size_t>(d) + 7] = 0x7fc0;
        nan_bits[11 * static_cast<size_t>(d) + 19] = 0xffc0;
        Array xn = make_bf16_u16(nan_bits, {rows, d});

        Array gate = mx::random::normal({1, d}, mx::float32, 0.0f, 0.5f, mx::random::key(9400 + d));
        Array nw = mx::ones({d}, mx::float32) + mx::random::normal({d}, mx::float32, 0.0f, 0.1f, mx::random::key(9401 + d));
        Array gain = mx::ones({1, d}, mx::float32) + mx::random::normal({1, d}, mx::float32, 0.0f, 0.25f, mx::random::key(9402 + d));
        Array shift = mx::random::normal({1, d}, mx::float32, 0.0f, 0.25f, mx::random::key(9403 + d));
        mx::eval(xb, pb, xe, pe, xn, gate, nw, gain, shift);
        mx::synchronize();

        {
            ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "1");
            const uint64_t h0 = gated_residual_rms_adaln_cast_fused_hit_count();
            auto [gy, gh] = gated_residual_rms_adaln_cast_fused(xb, pb, gate, nw, gain, shift, eps, mx::bfloat16);
            const uint64_t hits = gated_residual_rms_adaln_cast_fused_hit_count() - h0;
            Array ry(0.0f), rh(0.0f);
            {
                ScopedEnvVar dis("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "0");
                std::tie(ry, rh) = gated_residual_rms_adaln_cast_fused(xb, pb, gate, nw, gain, shift, eps, mx::bfloat16);
            }
            Array gh32 = mx::astype(gh, mx::float32);
            Array fin = mx::all(mx::isfinite(gh32));
            Array nz = mx::any(mx::not_equal(gh32, Array(0.0f, mx::float32)));
            mx::eval(fin, nz);
            check(hits == 1 && fin.item<bool>() && nz.item<bool>() &&
                      bit_equal_raw(gy, ry) && bit_equal_raw(gh, rh),
                  "krea2_gated_res_rms_adaln_bounded_finite_0ulp");
        }
        {
            ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "1");
            const uint64_t h0 = gated_residual_rms_adaln_cast_fused_hit_count();
            auto [gy, gh] = gated_residual_rms_adaln_cast_fused(xe, pe, gate, nw, gain, shift, eps, mx::bfloat16);
            const uint64_t hits = gated_residual_rms_adaln_cast_fused_hit_count() - h0;
            Array ry(0.0f), rh(0.0f);
            {
                ScopedEnvVar dis("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "0");
                std::tie(ry, rh) = gated_residual_rms_adaln_cast_fused(xe, pe, gate, nw, gain, shift, eps, mx::bfloat16);
            }
            check(hits == 1 && bit_equal_raw(gy, ry) && bit_equal_raw(gh, rh),
                  "krea2_gated_res_rms_adaln_extreme_finite_0ulp");
        }
        {
            ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "1");
            const uint64_t h0 = gated_residual_rms_adaln_cast_fused_hit_count();
            auto [gy, gh] = gated_residual_rms_adaln_cast_fused(xn, pb, gate, nw, gain, shift, eps, mx::bfloat16);
            const uint64_t hits = gated_residual_rms_adaln_cast_fused_hit_count() - h0;
            Array ry(0.0f), rh(0.0f);
            {
                ScopedEnvVar dis("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "0");
                std::tie(ry, rh) = gated_residual_rms_adaln_cast_fused(xn, pb, gate, nw, gain, shift, eps, mx::bfloat16);
            }
            check(hits == 1 && bit_equal_raw(gy, ry) && bit_equal_raw(gh, rh),
                  "krea2_gated_res_rms_adaln_isolated_qnan_0ulp");
        }
    }

    // (b) 1D {1 + n} offset slice reshaped to verify packed_bfloat4 on 2B-aligned pointer.
    {
        constexpr int rows = 4;
        constexpr int d = 256;
        const int total = rows * d;
        Array bx = mx::random::normal({1 + total}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9410));
        Array bp = mx::random::normal({1 + total}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9411));
        Array gate = mx::random::normal({1, d}, mx::float32, 0.0f, 0.5f, mx::random::key(9412));
        Array nw = mx::ones({d}, mx::float32);
        Array gain = mx::ones({1, d}, mx::float32);
        Array shift = mx::zeros({1, d}, mx::float32);
        mx::eval(bx, bp, gate, nw, gain, shift);
        mx::synchronize();
        Array xs = mx::reshape(mx::slice(bx, {1}, {1 + total}), {rows, d});
        Array ps = mx::reshape(mx::slice(bp, {1}, {1 + total}), {rows, d});
        mx::eval(xs, ps);
        mx::synchronize();
        const uintptr_t px = reinterpret_cast<uintptr_t>(xs.data<void>());
        check(xs.flags().row_contiguous && (px % 8u) == 2u,
              "krea2_offset_slice_row_contiguous_ptr_mod8_eq2");
        ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "1");
        const uint64_t h0 = gated_residual_rms_adaln_cast_fused_hit_count();
        auto [gy, gh] = gated_residual_rms_adaln_cast_fused(xs, ps, gate, nw, gain, shift, eps, mx::bfloat16);
        const uint64_t hits = gated_residual_rms_adaln_cast_fused_hit_count() - h0;
        Array ry(0.0f), rh(0.0f);
        {
            ScopedEnvVar dis("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "0");
            std::tie(ry, rh) = gated_residual_rms_adaln_cast_fused(xs, ps, gate, nw, gain, shift, eps, mx::bfloat16);
        }
        check(hits == 1 && bit_equal_raw(gy, ry) && bit_equal_raw(gh, rh),
              "krea2_offset_slice_gated_res_rms_adaln_0ulp");
    }

    // (c) 8-block qNaN poison pool reuse address assertion.
    {
        constexpr int rows = 8;
        constexpr int d = 4096;
        Array x = mx::random::normal({rows, d}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9413));
        Array p = mx::random::normal({rows, d}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9414));
        Array gate = mx::random::normal({1, d}, mx::float32, 0.0f, 0.5f, mx::random::key(9415));
        Array nw = mx::ones({d}, mx::float32);
        Array gain = mx::ones({1, d}, mx::float32);
        Array shift = mx::zeros({1, d}, mx::float32);
        mx::eval(x, p, gate, nw, gain, shift);
        mx::synchronize();
        mx::clear_cache();
        std::vector<uintptr_t> poisoned;
        {
            std::vector<Array> blocks;
            for (int i = 0; i < 8; ++i) {
                blocks.push_back(mx::full({rows, d}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16));
            }
            mx::eval(blocks);
            mx::synchronize();
            for (const auto& b : blocks) {
                poisoned.push_back(reinterpret_cast<uintptr_t>(b.data<void>()));
            }
        }
        mx::synchronize();
        ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "1");
        const uint64_t h0 = gated_residual_rms_adaln_cast_fused_hit_count();
        auto [gy, gh] = gated_residual_rms_adaln_cast_fused(x, p, gate, nw, gain, shift, eps, mx::bfloat16);
        const uint64_t hits = gated_residual_rms_adaln_cast_fused_hit_count() - h0;
        mx::eval(gy, gh);
        mx::synchronize();
        const uintptr_t ay = reinterpret_cast<uintptr_t>(gy.data<void>());
        const uintptr_t ah = reinterpret_cast<uintptr_t>(gh.data<void>());
        const bool reused = (std::find(poisoned.begin(), poisoned.end(), ay) != poisoned.end()) &&
                            (std::find(poisoned.begin(), poisoned.end(), ah) != poisoned.end());
        Array ry(0.0f), rh(0.0f);
        {
            ScopedEnvVar dis("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "0");
            std::tie(ry, rh) = gated_residual_rms_adaln_cast_fused(x, p, gate, nw, gain, shift, eps, mx::bfloat16);
        }
        check(hits == 1 && reused && bit_equal_raw(gy, ry) && bit_equal_raw(gh, rh),
              "krea2_gated_res_rms_adaln_qnan_pool_reuse_0ulp");
    }

    // (d) Unevaluated lazy positive Slice (hits==1) and lazy negative views (0 hits).
    {
        constexpr int d = 256;
        Array src = mx::random::normal({8, d * 2}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9416));
        Array src_d = mx::random::normal({8, d}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9422));
        Array gate = mx::random::normal({1, d}, mx::float32, 0.0f, 0.5f, mx::random::key(9417));
        Array nw = mx::ones({d}, mx::float32);
        Array gain = mx::ones({1, d}, mx::float32);
        Array shift = mx::zeros({1, d}, mx::float32);
        mx::eval(src, src_d, gate, nw, gain, shift);
        mx::synchronize();
        {
            auto make_pos = [&]() { return mx::slice(src_d, {2, 0}, {6, d}); };
            ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "1");
            Array lx = make_pos();
            Array lp = make_pos();
            check(!lx.is_available() && lx.status() == Array::Status::unscheduled,
                  "krea2_lazy_pos_slice_unscheduled");
            const uint64_t h0 = gated_residual_rms_adaln_cast_fused_hit_count();
            auto [gy, gh] = gated_residual_rms_adaln_cast_fused(lx, lp, gate, nw, gain, shift, eps, mx::bfloat16);
            const uint64_t hits = gated_residual_rms_adaln_cast_fused_hit_count() - h0;
            Array ry(0.0f), rh(0.0f);
            {
                ScopedEnvVar dis("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "0");
                std::tie(ry, rh) = gated_residual_rms_adaln_cast_fused(make_pos(), make_pos(), gate, nw, gain, shift, eps, mx::bfloat16);
            }
            check(hits == 1 && bit_equal_raw(gy, ry) && bit_equal_raw(gh, rh),
                  "krea2_lazy_pos_slice_hits_0ulp");
        }
        auto check_lazy_neg = [&](auto factory, const char* msg) {
            ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "1");
            Array lx = factory();
            Array lp = factory();
            check(!lx.is_available() && lx.status() == Array::Status::unscheduled,
                  "krea2_lazy_neg_must_be_unscheduled");
            const uint64_t h0 = gated_residual_rms_adaln_cast_fused_hit_count();
            auto [gy, gh] = gated_residual_rms_adaln_cast_fused(lx, lp, gate, nw, gain, shift, eps, mx::bfloat16);
            const uint64_t hits = gated_residual_rms_adaln_cast_fused_hit_count() - h0;
            Array ry(0.0f), rh(0.0f);
            {
                ScopedEnvVar dis("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "0");
                std::tie(ry, rh) = gated_residual_rms_adaln_cast_fused(factory(), factory(), gate, nw, gain, shift, eps, mx::bfloat16);
            }
            check(hits == 0 && bit_equal_raw(gy, ry) && bit_equal_raw(gh, rh), msg);
        };
        check_lazy_neg([&]() { return mx::slice(src, {7, 0}, {0, d * 2}, {-1, 2}); },
                       "krea2_lazy_strided_gated_res_rms_adaln_0hits_0ulp");
        check_lazy_neg([&]() { return mx::copy(mx::slice(src, {0, 0}, {8, d * 2}, {1, 2})); },
                       "krea2_lazy_copy_strided_0hits_0ulp");
        check_lazy_neg([&]() { return mx::full({4, d}, mx::slice(src_d, {0, 0}, {1, d}), mx::bfloat16); },
                       "krea2_lazy_full_row_0hits_0ulp");
        check_lazy_neg([&]() { return mx::split(src, 2, 1)[0]; },
                       "krea2_lazy_split_0hits_0ulp");
        check_lazy_neg([&]() {
            return mx::astype(mx::transpose(mx::random::normal({d, 4}, mx::float32, 0.0f, 1.0f, mx::random::key(9423)), {1, 0}), mx::bfloat16);
        }, "krea2_lazy_astype_transpose_0hits_0ulp");
        // AddMM with an empty inner axis scales its third input and keeps that layout.
        const Array bias_cols = mx::random::normal({d, 4}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9428));
        mx::eval(bias_cols);
        auto make_empty_addmm = [&]() {
            return mx::addmm(mx::transpose(bias_cols), mx::zeros({4, 0}, mx::bfloat16),
                             mx::zeros({0, d}, mx::bfloat16), 1.0f, 2.0f);
        };
        Array empty_addmm = make_empty_addmm();
        mx::eval(empty_addmm);
        check(empty_addmm.flags().contiguous && !empty_addmm.flags().row_contiguous,
              "krea2_empty_addmm_keeps_transposed_layout");
        check_lazy_neg(make_empty_addmm, "krea2_lazy_empty_addmm_0hits_0ulp");

        // Unscheduled 1D norm_weight_f32 negative and positive Add guards.
        {
            Array x_eval = mx::random::normal({4, d}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9424));
            Array p_eval = mx::random::normal({4, d}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9425));
            Array nw_scale = mx::random::normal({d}, mx::bfloat16, 0.0f, 0.1f, mx::random::key(9426));
            Array nw_ok = mx::random::normal({d}, mx::float32, 1.0f, 0.1f, mx::random::key(9427));
            mx::eval(x_eval, p_eval, nw_scale, nw_ok);
            mx::synchronize();
            auto check_nw_neg = [&](auto nw_factory, const char* msg) {
                Array gy(0.0f), gh(0.0f), ry(0.0f), rh(0.0f);
                uint64_t hits = 0;
                {
                    ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "1");
                    Array nw_cand = nw_factory();
                    check(!nw_cand.is_available() && nw_cand.status() == Array::Status::unscheduled,
                          "krea2_lazy_1d_nw_neg_must_be_unscheduled");
                    const uint64_t h0 = gated_residual_rms_adaln_cast_fused_hit_count();
                    std::tie(gy, gh) = gated_residual_rms_adaln_cast_fused(
                        x_eval, p_eval, gate, nw_cand, gain, shift, eps, mx::bfloat16);
                    hits = gated_residual_rms_adaln_cast_fused_hit_count() - h0;
                }
                {
                    ScopedEnvVar dis("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "0");
                    std::tie(ry, rh) = gated_residual_rms_adaln_cast_fused(
                        x_eval, p_eval, gate, nw_factory(), gain, shift, eps, mx::bfloat16);
                }
                check(hits == 0 && bit_equal_raw(gy, ry) && bit_equal_raw(gh, rh), msg);
            };
            check_nw_neg([&]() {
                return mx::broadcast_to(Array(1.0f, mx::float32), {d}) + Array(0.5f, mx::float32);
            }, "krea2_lazy_1d_nw_scalar_broadcast_add_0hits_0ulp");
            check_nw_neg([&]() {
                return mx::slice(nw_ok, {d - 1}, {-d - 1}, {-1}) + Array(1.0f, mx::float32);
            }, "krea2_lazy_1d_nw_neg_stride_add_0hits_0ulp");

            Array py(0.0f), ph(0.0f), pry(0.0f), prh(0.0f);
            uint64_t phits = 0;
            {
                ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "1");
                Array nw_pos = Array(1.0f, mx::float32) + mx::astype(nw_scale, mx::float32);
                check(!nw_pos.is_available() && nw_pos.status() == Array::Status::unscheduled,
                      "krea2_lazy_1d_nw_pos_must_be_unscheduled");
                const uint64_t h0 = gated_residual_rms_adaln_cast_fused_hit_count();
                std::tie(py, ph) = gated_residual_rms_adaln_cast_fused(
                    x_eval, p_eval, gate, nw_pos, gain, shift, eps, mx::bfloat16);
                phits = gated_residual_rms_adaln_cast_fused_hit_count() - h0;
            }
            {
                ScopedEnvVar dis("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "0");
                Array nw_pos = Array(1.0f, mx::float32) + mx::astype(nw_scale, mx::float32);
                std::tie(pry, prh) = gated_residual_rms_adaln_cast_fused(
                    x_eval, p_eval, gate, nw_pos, gain, shift, eps, mx::bfloat16);
            }
            check(phits == 1 && bit_equal_raw(py, pry) && bit_equal_raw(ph, prh),
                  "krea2_lazy_1d_nw_valid_add_hits_0ulp");
        }
    }

    // (e) Single-factor negative guards: env=0, CPU, unsupported width (64), FP32 dtype, ndim==3 [1,1,D].
    {
        Array x_ok = mx::random::normal({4, 256}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9418));
        Array g_ok = mx::random::normal({1, 256}, mx::float32, 0.0f, 0.5f, mx::random::key(9419));
        Array g_3d = mx::reshape(g_ok, {1, 1, 256});
        Array nw_ok = mx::ones({256}, mx::float32);
        Array x_64 = mx::random::normal({4, 64}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9420));
        Array g_64 = mx::random::normal({1, 64}, mx::float32, 0.0f, 0.5f, mx::random::key(9421));
        Array nw_64 = mx::ones({64}, mx::float32);
        Array x_f32 = mx::astype(x_ok, mx::float32);
        mx::eval(x_ok, g_ok, g_3d, nw_ok, x_64, g_64, nw_64, x_f32);
        mx::synchronize();
        {
            ScopedEnvVar dis("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "0");
            const uint64_t h0 = gated_residual_rms_adaln_cast_fused_hit_count();
            auto [gy, gh] = gated_residual_rms_adaln_cast_fused(x_ok, x_ok, g_ok, nw_ok, g_ok, g_ok, eps, mx::bfloat16);
            mx::eval(gy, gh);
            check(gated_residual_rms_adaln_cast_fused_hit_count() == h0,
                  "krea2_gated_res_rms_adaln_env0_zero_hits");
        }
        {
            ScopedDeviceKrea cpu(mx::Device::cpu);
            const uint64_t h0 = gated_residual_rms_adaln_cast_fused_hit_count();
            auto [gy, gh] = gated_residual_rms_adaln_cast_fused(x_ok, x_ok, g_ok, nw_ok, g_ok, g_ok, eps, mx::bfloat16);
            mx::eval(gy, gh);
            check(gated_residual_rms_adaln_cast_fused_hit_count() == h0,
                  "krea2_gated_res_rms_adaln_cpu_zero_hits");
        }
        {
            ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_ACTIVATIONS", "1");
            const uint64_t h0 = gated_residual_rms_adaln_cast_fused_hit_count();
            const uint64_t r0 = rms_adaln_cast_fused_hit_count();
            auto [g1, h1] = gated_residual_rms_adaln_cast_fused(x_64, x_64, g_64, nw_64, g_64, g_64, eps, mx::bfloat16);
            auto [g2, h2] = gated_residual_rms_adaln_cast_fused(x_f32, x_f32, g_ok, nw_ok, g_ok, g_ok, eps, mx::float32);
            auto [g3, h3] = gated_residual_rms_adaln_cast_fused(x_ok, x_ok, g_3d, nw_ok, g_ok, g_ok, eps, mx::bfloat16);
            Array g4 = rms_adaln_cast_fused(x_ok, nw_ok, g_3d, g_ok, eps, mx::bfloat16);
            mx::eval(g1, h1, g2, h2, g3, h3, g4);
            check(gated_residual_rms_adaln_cast_fused_hit_count() == h0 &&
                      rms_adaln_cast_fused_hit_count() == r0,
                  "krea2_gated_res_rms_adaln_invalid_width_dtype_or_ndim3_zero_hits");
        }
    }
}

void test_krea2_attn_sig_gate_0ulp_and_guards() {
    auto stock_ref = [](const Array& attn_flat, const Array& gate_raw) {
        return attn_flat * mx::sigmoid(gate_raw);
    };
    auto memcmp_eq = [](const Array& a, const Array& b) {
        if (a.shape() != b.shape() || a.dtype() != b.dtype()) return false;
        const auto ac = mx::contiguous(a);
        const auto bc = mx::contiguous(b);
        mx::eval(ac, bc);
        mx::synchronize();
        return std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0;
    };

    // 1. Exhaustive 65,536 BF16 values, real lazy SDPA view, and edge values (-0.0, qNaN, odd seq).
    {
        ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_ATTN_GATE", "1");
        std::vector<uint16_t> all_u16(65536);
        for (int i = 0; i < 65536; ++i) all_u16[static_cast<size_t>(i)] = static_cast<uint16_t>(i);
        const Array attn_ones = mx::ones({32, 16 * 128}, mx::bfloat16);
        const Array gate_all(reinterpret_cast<const mx::bfloat16_t*>(all_u16.data()), {32, 16 * 128}, mx::bfloat16);
        mx::eval(attn_ones, gate_all);
        const uint64_t h0 = krea2_attn_sig_gate_dispatch_count();
        const Array got = attn_sig_gate_fused(attn_ones, gate_all);
        const Array ref = stock_ref(attn_ones, gate_all);
        check(krea2_attn_sig_gate_dispatch_count() == h0 + 1u,
              "krea2_attn_sig_gate_all65536_hit");
        check(memcmp_eq(got, ref), "krea2_attn_sig_gate_all65536_0ulp");

        // Real lazy scaled_dot_product_attention -> transpose(0,2,1,3) -> reshape zero-copy view.
        {
            const int hq = 8, seq = 17, dh = 128;
            const Array q = mx::astype(mx::random::normal({1, hq, seq, dh}, mx::float32, mx::random::key(9901)), mx::bfloat16);
            const Array k = mx::astype(mx::random::normal({1, hq, seq, dh}, mx::float32, mx::random::key(9902)), mx::bfloat16);
            const Array v = mx::astype(mx::random::normal({1, hq, seq, dh}, mx::float32, mx::random::key(9903)), mx::bfloat16);
            const Array g = mx::astype(mx::random::normal({seq, hq * dh}, mx::float32, mx::random::key(9904)), mx::bfloat16);
            mx::eval(q, k, v, g);
            mx::synchronize();
            const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
            const Array sdpa_lazy = mx::fast::scaled_dot_product_attention(q, k, v, scale);
            const Array attn_flat_lazy = mx::reshape(mx::transpose(sdpa_lazy, {0, 2, 1, 3}), {seq, hq * dh});
            check(attn_flat_lazy.status() == Array::unscheduled, "krea2_attn_sig_gate_lazy_sdpa_unscheduled");
            const uint64_t hs = krea2_attn_sig_gate_dispatch_count();
            const Array g_sdpa = attn_sig_gate_fused(attn_flat_lazy, g);
            const Array r_sdpa = stock_ref(attn_flat_lazy, g);
            check(krea2_attn_sig_gate_dispatch_count() == hs + 1u,
                  "krea2_attn_sig_gate_lazy_sdpa_hit");
            check(memcmp_eq(g_sdpa, r_sdpa), "krea2_attn_sig_gate_lazy_sdpa_0ulp");
        }

        for (int seq : {1, 7, 17}) {
            const int hq = 8, dh = 128;
            std::vector<float> a_host(static_cast<size_t>(seq * hq * dh));
            std::vector<float> g_host(static_cast<size_t>(seq * hq * dh));
            for (size_t i = 0; i < a_host.size(); ++i) {
                a_host[i] = static_cast<float>(static_cast<int>(i % 29) - 14) * 0.25f;
                g_host[i] = static_cast<float>(static_cast<int>((i * 7) % 31) - 15) * 0.3f;
            }
            a_host[0] = -0.0f;
            g_host[0] = 1.5f;
            a_host[1] = std::numeric_limits<float>::quiet_NaN();
            g_host[2] = std::numeric_limits<float>::quiet_NaN();
            a_host[a_host.size() - 1] = -0.0f;
            g_host[g_host.size() - 1] = 2.0f;
            const Array attn_flat = mx::astype(Array(a_host.data(), {seq, hq * dh}, mx::float32), mx::bfloat16);
            const Array gate = mx::astype(Array(g_host.data(), {seq, hq * dh}, mx::float32), mx::bfloat16);
            mx::eval(attn_flat, gate);
            const uint64_t c0 = krea2_attn_sig_gate_dispatch_count();
            const Array g_out = attn_sig_gate_fused(attn_flat, gate);
            const Array r_out = stock_ref(attn_flat, gate);
            check(krea2_attn_sig_gate_dispatch_count() == c0 + 1u,
                  "krea2_attn_sig_gate_odd_seq_hit");
            check(memcmp_eq(g_out, r_out), "krea2_attn_sig_gate_odd_seq_0ulp");
        }

        // Partial tail threadgroup (259 vectors, one full group of 256 plus 3) matches stock at 0 ULP.
        {
            const Array attn_small = mx::astype(
                mx::random::normal({7, 148}, mx::float32, mx::random::key(9905)), mx::bfloat16);
            const Array gate_small = mx::astype(
                mx::random::normal({7, 148}, mx::float32, mx::random::key(9906)), mx::bfloat16);
            mx::eval(attn_small, gate_small);
            const uint64_t cs = krea2_attn_sig_gate_dispatch_count();
            const Array g_small = attn_sig_gate_fused(attn_small, gate_small);
            const Array r_small = stock_ref(attn_small, gate_small);
            check(krea2_attn_sig_gate_dispatch_count() == cs + 1u,
                  "krea2_attn_sig_gate_non_tg_multiple_hit");
            check(memcmp_eq(g_small, r_small), "krea2_attn_sig_gate_non_tg_multiple_0ulp");
        }
    }

    // 2. env=0 negative, 3. True lazy transpose negative, 4. Direct CPU negative.
    {
        const int hq = 8, seq = 7, dh = 128;
        const Array attn_contig = mx::astype(
            mx::random::normal({seq, hq * dh}, mx::float32, mx::random::key(9911)), mx::bfloat16);
        const Array attn_base = mx::astype(
            mx::random::normal({hq * dh, seq}, mx::float32, mx::random::key(9912)), mx::bfloat16);
        const Array gate = mx::astype(
            mx::random::normal({seq, hq * dh}, mx::float32, mx::random::key(9913)), mx::bfloat16);
        mx::eval(attn_contig, attn_base, gate);
        mx::synchronize();

        {
            ScopedEnvVar dis("VESPERFORGE_KREA2_FUSED_ATTN_GATE", "0");
            const uint64_t h0 = krea2_attn_sig_gate_dispatch_count();
            const Array out = attn_sig_gate_fused(attn_contig, gate);
            mx::eval(out);
            check(krea2_attn_sig_gate_dispatch_count() == h0,
                  "krea2_attn_sig_gate_env0_zero_hits");
            check(memcmp_eq(out, stock_ref(attn_contig, gate)),
                  "krea2_attn_sig_gate_env0_0ulp");
        }
        {
            ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_ATTN_GATE", "1");
            const uint64_t h_pos = krea2_attn_sig_gate_dispatch_count();
            const Array out_pos = attn_sig_gate_fused(attn_contig, gate);
            mx::eval(out_pos);
            check(krea2_attn_sig_gate_dispatch_count() == h_pos + 1u,
                  "krea2_attn_sig_gate_contig_positive_hit");

            const Array attn_lazy_t = mx::transpose(attn_base, {1, 0});
            check(attn_lazy_t.status() == Array::unscheduled,
                  "krea2_attn_sig_gate_lazy_t_unscheduled");
            const uint64_t h_neg = krea2_attn_sig_gate_dispatch_count();
            const Array out_neg = attn_sig_gate_fused(attn_lazy_t, gate);
            const Array ref_neg = stock_ref(mx::contiguous(mx::transpose(attn_base, {1, 0})), gate);
            mx::eval(out_neg, ref_neg);
            check(krea2_attn_sig_gate_dispatch_count() == h_neg,
                  "krea2_attn_sig_gate_lazy_t_zero_hits");
            check(memcmp_eq(out_neg, ref_neg),
                  "krea2_attn_sig_gate_lazy_t_0ulp");
        }
        {
            struct ScopedDev {
                mx::Device prev;
                explicit ScopedDev(mx::Device d) : prev(mx::default_device()) { mx::set_default_device(d); }
                ~ScopedDev() { mx::set_default_device(prev); }
            };
            ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_ATTN_GATE", "1");
            ScopedDev cpu(mx::Device::cpu);
            const uint64_t h0 = krea2_attn_sig_gate_dispatch_count();
            const Array out_cpu = attn_sig_gate_fused(attn_contig, gate);
            const Array ref_cpu = stock_ref(attn_contig, gate);
            mx::eval(out_cpu, ref_cpu);
            check(krea2_attn_sig_gate_dispatch_count() == h0,
                  "krea2_attn_sig_gate_cpu_zero_hits");
            check(memcmp_eq(out_cpu, ref_cpu),
                  "krea2_attn_sig_gate_cpu_0ulp");
        }
    }
}

void test_krea2_sig_gate_rot_quant_and_step_mod_6d_0ulp_and_guards() {
    struct ScopedDev {
        mx::Device prev;
        explicit ScopedDev(mx::Device d) : prev(mx::default_device()) { mx::set_default_device(d); }
        ~ScopedDev() { mx::set_default_device(prev); }
    };

    auto stock_step_mod = [](const Array& temb_mod_6d, const Array& mod_lin_f32) {
        const int d = temb_mod_6d.shape(1);
        const auto mod = temb_mod_6d + mod_lin_f32;
        return mx::concatenate({
            Array(1.0f, mx::float32) + mx::slice(mod, {0, 0}, {1, d}),
            mx::slice(mod, {1, 0}, {2, d}),
            mx::slice(mod, {2, 0}, {3, d}),
            Array(1.0f, mx::float32) + mx::slice(mod, {3, 0}, {4, d}),
            mx::slice(mod, {4, 0}, {5, d}),
            mx::slice(mod, {5, 0}, {6, d}),
        }, 0);
    };

    uint32_t seed = 11200;

    // 1. Direct step_mod_6d_fused: 0-ULP across widths, true 4B 1D slice, row isolation, ENV=0, CPU, invalid shape.
    {
        bool direct_ok = true;
        for (int d : {256, 3072, 6144}) {
            const Array tm6 = synth_f32({6, d}, seed, 0.5f);
            const Array ml = synth_f32({6, d}, seed, 0.5f);
            mx::eval(tm6, ml);

            ScopedEnvVar en("VESPERFORGE_KREA2_STEP_MOD_6D", nullptr);
            const uint64_t h0 = krea2_step_mod_6d_dispatch_count();
            const Array got = step_mod_6d_fused(tm6, ml);
            const Array ref = stock_step_mod(tm6, ml);
            direct_ok &= (krea2_step_mod_6d_dispatch_count() == h0 + 1u) && bit_equal_f32(got, ref);
        }
        check(direct_ok, "krea2_step_mod_6d_direct_widths_0_ulp_and_hits");

        // True 4B 1D flat slice (offset == 4u && ptr % 16 == 4u).
        {
            const int d = 512;
            const int n = 6 * d;
            const Array flat_t = synth_f32({1 + n}, seed, 0.5f);
            const Array flat_m = synth_f32({1 + n}, seed, 0.5f);
            mx::eval(flat_t, flat_m);
            const Array t_4b = mx::reshape(mx::slice(flat_t, {1}, {1 + n}), {6, d});
            const Array m_4b = mx::reshape(mx::slice(flat_m, {1}, {1 + n}), {6, d});
            mx::eval(t_4b, m_4b);
            const bool aligned_assert =
                t_4b.offset() == 4u &&
                (reinterpret_cast<uintptr_t>(t_4b.data<float>()) % 16u) == 4u &&
                m_4b.offset() == 4u &&
                (reinterpret_cast<uintptr_t>(m_4b.data<float>()) % 16u) == 4u;
            ScopedEnvVar en("VESPERFORGE_KREA2_STEP_MOD_6D", nullptr);
            const Array got = step_mod_6d_fused(t_4b, m_4b);
            const Array ref = stock_step_mod(t_4b, m_4b);
            check(aligned_assert && bit_equal_f32(got, ref),
                  "krea2_step_mod_6d_4b_1d_slice_0_ulp");
        }

        // Row-isolated qNaN / +/-Inf / -0.0f.
        {
            const int d = 256;
            std::vector<float> tv(static_cast<size_t>(6 * d), 0.25f);
            std::vector<float> mv(static_cast<size_t>(6 * d), 0.125f);
            tv[5] = std::numeric_limits<float>::quiet_NaN();
            mv[static_cast<size_t>(3 * d + 7)] = std::numeric_limits<float>::infinity();
            tv[static_cast<size_t>(1 * d + 3)] = -0.0f;
            mv[static_cast<size_t>(1 * d + 3)] = -0.0f;
            const Array tm6(tv.data(), {6, d}, mx::float32);
            const Array ml(mv.data(), {6, d}, mx::float32);
            ScopedEnvVar en("VESPERFORGE_KREA2_STEP_MOD_6D", nullptr);
            const Array got = mx::contiguous(step_mod_6d_fused(tm6, ml));
            const Array ref = mx::contiguous(stock_step_mod(tm6, ml));
            mx::eval(got, ref);
            mx::synchronize();
            const bool eq_bits = std::memcmp(got.data<uint32_t>(), ref.data<uint32_t>(), got.nbytes()) == 0;
            const float* gp = got.data<float>();
            bool clean_ok = true;
            for (int r : {2, 4, 5}) {
                for (int c = 0; c < d; ++c) {
                    if (!std::isfinite(gp[static_cast<size_t>(r * d + c)])) {
                        clean_ok = false;
                    }
                }
            }
            check(eq_bits && clean_ok && std::isnan(gp[5]) && std::isinf(gp[3 * d + 7]),
                  "krea2_step_mod_6d_row_isolation_qnan_inf_0_ulp");
        }

        // ENV=0 and CPU ScopedDevice record 0 hits and match stock at 0-ULP.
        {
            const Array tm6 = synth_f32({6, 256}, seed, 0.4f);
            const Array ml = synth_f32({6, 256}, seed, 0.4f);
            mx::eval(tm6, ml);
            const Array ref = stock_step_mod(tm6, ml);
            {
                ScopedEnvVar dis("VESPERFORGE_KREA2_STEP_MOD_6D", "0");
                const uint64_t h0 = krea2_step_mod_6d_dispatch_count();
                const Array got = step_mod_6d_fused(tm6, ml);
                check(krea2_step_mod_6d_dispatch_count() == h0 && bit_equal_f32(got, ref),
                      "krea2_step_mod_6d_env0_zero_hits_and_0_ulp");
            }
            {
                ScopedEnvVar en("VESPERFORGE_KREA2_STEP_MOD_6D", nullptr);
                ScopedDev cpu(mx::Device::cpu);
                const uint64_t h0 = krea2_step_mod_6d_dispatch_count();
                const Array got = step_mod_6d_fused(tm6, ml);
                const Array cpu_ref = stock_step_mod(tm6, ml);
                check(krea2_step_mod_6d_dispatch_count() == h0 && bit_equal_f32(got, cpu_ref),
                      "krea2_step_mod_6d_cpu_zero_hits_and_0_ulp");
            }
            bool bad_shape_threw = false;
            try {
                (void)step_mod_6d_fused(mx::zeros({5, 256}, mx::float32), mx::zeros({5, 256}, mx::float32));
            } catch (const std::runtime_error&) {
                bad_shape_threw = true;
            }
            check(bad_shape_threw, "krea2_step_mod_6d_rejects_bad_shape");
        }
    }

    // 2. Real production entry points: dit_forward_with_mod (INT8 block_pipe & non-pipe, Dense BF16)
    //    and run_text_fusion_and_txt_in across multi-step cache reuse, ENV=0, and CPU.
    {
        for (bool i8 : {true, false}) {
            DitConfig cfg = make_synth_dit_cfg();
            cfg.num_layers = 2;
            auto raw = build_krea2_single_file(cfg, "", mx::bfloat16, mx::bfloat16, i8, i8 ? 11250 : 11300);
            Weights w;
            normalize_krea2_tensors(raw, w, &cfg);
            const Array lat = synth_f32({1, 16, 4, 6}, seed, 0.3f);
            const Array txt = synth_typed({5, cfg.hidden_size}, seed, mx::bfloat16, 0.2f);
            const auto rope = build_3d_interleaved_rope(2, 3, cfg);
            const auto tm0 = compute_timestep_mod(w, 0.8f, cfg);
            const auto tm1 = compute_timestep_mod(w, 0.4f, cfg);
            mx::eval(lat, txt, rope.cos, rope.sin, tm0.temb, tm0.temb_mod, tm1.temb, tm1.temb_mod);

            clear_krea2_resident_mod_norm_cache();
            Array out_def_0(0.0f), out_def_1(0.0f);
            uint64_t sig_hits_0 = 0, mod_hits_0 = 0, cache_hits_0 = 0;
            uint64_t sig_hits_1 = 0, mod_hits_1 = 0, cache_hits_1 = 0;
            {
                ScopedEnvVar en_sig("VESPERFORGE_KREA2_FUSED_SIG_ROT_QUANT", nullptr);
                ScopedEnvVar en_mod("VESPERFORGE_KREA2_STEP_MOD_6D", nullptr);
                const uint64_t s0 = vf::image_proj::sig_gate_rotate_quantize_h256_dispatch_count();
                const uint64_t m0 = krea2_step_mod_6d_dispatch_count();
                const uint64_t c0 = krea2_resident_mod_norm_cache_hit_count();
                out_def_0 = dit_forward_with_mod(w, lat, txt, rope, tm0, cfg);
                mx::eval(out_def_0);
                sig_hits_0 = vf::image_proj::sig_gate_rotate_quantize_h256_dispatch_count() - s0;
                mod_hits_0 = krea2_step_mod_6d_dispatch_count() - m0;
                cache_hits_0 = krea2_resident_mod_norm_cache_hit_count() - c0;

                const uint64_t s1 = vf::image_proj::sig_gate_rotate_quantize_h256_dispatch_count();
                const uint64_t m1 = krea2_step_mod_6d_dispatch_count();
                const uint64_t c1 = krea2_resident_mod_norm_cache_hit_count();
                out_def_1 = dit_forward_with_mod(w, lat, txt, rope, tm1, cfg);
                mx::eval(out_def_1);
                sig_hits_1 = vf::image_proj::sig_gate_rotate_quantize_h256_dispatch_count() - s1;
                mod_hits_1 = krea2_step_mod_6d_dispatch_count() - m1;
                cache_hits_1 = krea2_resident_mod_norm_cache_hit_count() - c1;
            }

            Array out_stock_0(0.0f), out_stock_1(0.0f);
            uint64_t stock_sig = 0, stock_mod = 0, stock_cache = 0;
            {
                ScopedEnvVar dis_sig("VESPERFORGE_KREA2_FUSED_SIG_ROT_QUANT", "0");
                ScopedEnvVar dis_mod("VESPERFORGE_KREA2_STEP_MOD_6D", "0");
                const uint64_t s0 = vf::image_proj::sig_gate_rotate_quantize_h256_dispatch_count();
                const uint64_t m0 = krea2_step_mod_6d_dispatch_count();
                const uint64_t c0 = krea2_resident_mod_norm_cache_hit_count();
                out_stock_0 = dit_forward_with_mod(w, lat, txt, rope, tm0, cfg);
                out_stock_1 = dit_forward_with_mod(w, lat, txt, rope, tm1, cfg);
                mx::eval(out_stock_0, out_stock_1);
                stock_sig = vf::image_proj::sig_gate_rotate_quantize_h256_dispatch_count() - s0;
                stock_mod = krea2_step_mod_6d_dispatch_count() - m0;
                stock_cache = krea2_resident_mod_norm_cache_hit_count() - c0;
            }

            const uint64_t expected_sig = i8 ? static_cast<uint64_t>(cfg.num_layers) : 0u;
            const uint64_t expected_mod = static_cast<uint64_t>(cfg.num_layers);
            const uint64_t expected_cache_step1 = static_cast<uint64_t>(cfg.num_layers + 1);
            check(sig_hits_0 == expected_sig && sig_hits_1 == expected_sig &&
                      mod_hits_0 == expected_mod && mod_hits_1 == expected_mod &&
                      cache_hits_0 == 0u && cache_hits_1 == expected_cache_step1 &&
                      stock_sig == 0u && stock_mod == 0u && stock_cache == 0u &&
                      bit_equal_f32(out_def_0, out_stock_0) &&
                      bit_equal_f32(out_def_1, out_stock_1),
                  i8 ? "krea2_dit_i8_sig_gate_and_step_mod_6d_multistep_0_ulp"
                     : "krea2_dit_bf16_step_mod_6d_multistep_0_ulp");

            if (i8) {
                // Non-pipe INT8 path + TextFusion INT8 path also hit sig_gate_rotate_quantize_h256 at 0-ULP.
                ScopedEnvVar dis_pipe("VESPERFORGE_KREA2_PIPE_STAGE", "0");
                Array np_def(0.0f), np_stock(0.0f);
                uint64_t np_sig = 0;
                {
                    ScopedEnvVar en_sig("VESPERFORGE_KREA2_FUSED_SIG_ROT_QUANT", nullptr);
                    const uint64_t s0 = vf::image_proj::sig_gate_rotate_quantize_h256_dispatch_count();
                    np_def = dit_forward_with_mod(w, lat, txt, rope, tm0, cfg);
                    mx::eval(np_def);
                    np_sig = vf::image_proj::sig_gate_rotate_quantize_h256_dispatch_count() - s0;
                }
                {
                    ScopedEnvVar dis_sig("VESPERFORGE_KREA2_FUSED_SIG_ROT_QUANT", "0");
                    np_stock = dit_forward_with_mod(w, lat, txt, rope, tm0, cfg);
                    mx::eval(np_stock);
                }
                check(np_sig == static_cast<uint64_t>(cfg.num_layers) && bit_equal_f32(np_def, np_stock),
                      "krea2_dit_i8_nonpipe_sig_gate_0_ulp");

                // Quantize txtfusion.*.attn.wo to verify run_fusion_block routes through sig_gate_rotate_quantize_h256.
                auto tf_raw = build_krea2_single_file(cfg, "", mx::bfloat16, mx::bfloat16, false, 11350);
                const int td = cfg.text_hidden_size;
                const int tf_qd = cfg.text_fusion_num_heads * cfg.text_fusion_head_dim;
                for (const char* group : {"txtfusion.layerwise_blocks", "txtfusion.refiner_blocks"}) {
                    const int count = std::string(group) == "txtfusion.layerwise_blocks"
                        ? cfg.num_layerwise_blocks
                        : cfg.num_refiner_blocks;
                    for (int li = 0; li < count; ++li) {
                        const std::string p = std::string(group) + "." + std::to_string(li) + ".attn.wo";
                        tf_raw.erase(p + ".weight");
                        add_int8_convrot(tf_raw, p, td, tf_qd, seed);
                    }
                }
                Weights tf_w;
                normalize_krea2_tensors(tf_raw, tf_w, &cfg);
                const Array taps = synth_typed({4, cfg.num_taps, td}, seed, mx::bfloat16, 0.2f);
                mx::eval(taps);
                Array tf_def(0.0f), tf_stock(0.0f);
                uint64_t tf_sig = 0;
                {
                    ScopedEnvVar en_sig("VESPERFORGE_KREA2_FUSED_SIG_ROT_QUANT", nullptr);
                    const uint64_t s0 = vf::image_proj::sig_gate_rotate_quantize_h256_dispatch_count();
                    tf_def = run_text_fusion_and_txt_in(tf_w, taps, cfg);
                    mx::eval(tf_def);
                    tf_sig = vf::image_proj::sig_gate_rotate_quantize_h256_dispatch_count() - s0;
                }
                {
                    ScopedEnvVar dis_sig("VESPERFORGE_KREA2_FUSED_SIG_ROT_QUANT", "0");
                    tf_stock = run_text_fusion_and_txt_in(tf_w, taps, cfg);
                    mx::eval(tf_stock);
                }
                const uint64_t expected_tf_sig =
                    static_cast<uint64_t>(cfg.num_layerwise_blocks + cfg.num_refiner_blocks);
                check(tf_sig == expected_tf_sig && bit_equal_f32(mx::astype(tf_def, mx::float32),
                                                                 mx::astype(tf_stock, mx::float32)),
                      "krea2_text_fusion_i8_sig_gate_0_ulp");
            }
            clear_krea2_resident_mod_norm_cache();
        }
    }
}

void test_krea2_h256_nr8_and_sdpa_guards_0ulp() {
    struct ScopedDev {
        mx::Device prev;
        explicit ScopedDev(mx::Device d) : prev(mx::default_device()) { mx::set_default_device(d); }
        ~ScopedDev() { mx::set_default_device(prev); }
    };

    auto quant_bit_equal = [](const vf::image_proj::RotatedQuantActivation& a,
                              const vf::image_proj::RotatedQuantActivation& b) -> bool {
        if (a.x_q.shape() != b.x_q.shape() || a.x_scale.shape() != b.x_scale.shape() ||
            a.x_q.dtype() != b.x_q.dtype() || a.x_scale.dtype() != b.x_scale.dtype()) {
            return false;
        }
        const auto aq = mx::contiguous(a.x_q);
        const auto bq = mx::contiguous(b.x_q);
        const auto as = mx::contiguous(a.x_scale);
        const auto bs = mx::contiguous(b.x_scale);
        mx::eval(aq, bq, as, bs);
        mx::synchronize();
        if (std::memcmp(aq.data<int8_t>(), bq.data<int8_t>(), aq.size()) != 0) {
            return false;
        }
        const float* asp = as.data<float>();
        const float* bsp = bs.data<float>();
        for (size_t i = 0; i < as.size(); ++i) {
            uint32_t ua = 0;
            uint32_t ub = 0;
            std::memcpy(&ua, asp + i, sizeof(ua));
            std::memcpy(&ub, bsp + i, sizeof(ub));
            const bool both_nan = std::isnan(asp[i]) && std::isnan(bsp[i]);
            if (!both_nan && ua != ub) {
                return false;
            }
        }
        return true;
    };

    auto memcmp_eq = [](const Array& a, const Array& b) {
        if (a.shape() != b.shape() || a.dtype() != b.dtype()) return false;
        const auto ac = mx::contiguous(a);
        const auto bc = mx::contiguous(b);
        mx::eval(ac, bc);
        mx::synchronize();
        return std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0;
    };

    // 1. Exhaustive 65,536 BF16 bit patterns + all-zero 1e-12 floor 0-ULP across all 3 nr8 kernels.
    {
        ScopedEnvVar en("VESPERFORGE_KREA2_H256_NR8", "1");
        std::vector<uint16_t> bits(65536);
        for (uint32_t i = 0; i < 65536u; ++i) {
            bits[i] = static_cast<uint16_t>(i);
        }
        const Array all_bf(reinterpret_cast<const mx::bfloat16_t*>(bits.data()), {256, 256}, mx::bfloat16);
        const Array ones_bf = mx::ones({256, 256}, mx::bfloat16);
        const Array zeros_bf = mx::zeros({2, 256}, mx::bfloat16);
        const Array w_f32 = mx::ones({256}, mx::float32);
        const Array g_f32 = mx::ones({256}, mx::float32);
        const Array s_f32 = mx::zeros({256}, mx::float32);
        const Array sw_bf = mx::zeros({256}, mx::bfloat16);
        mx::eval(all_bf, ones_bf, zeros_bf, w_f32, g_f32, s_f32, sw_bf);

        const uint64_t sw0 = krea2_swiglu_h256_nr8_dispatch_count();
        const auto sw_ref = vf::image_proj::swiglu_rotate_quantize_h256(all_bf, ones_bf, mx::bfloat16);
        const auto sw_got = krea2_swiglu_rotate_quantize_h256(all_bf, ones_bf, mx::bfloat16);
        check(krea2_swiglu_h256_nr8_dispatch_count() == sw0 + 1u && quant_bit_equal(sw_got, sw_ref),
              "krea2_swiglu_h256_nr8_all65536_0ulp");

        const auto sw_z_ref = vf::image_proj::swiglu_rotate_quantize_h256(zeros_bf, zeros_bf, mx::bfloat16);
        const auto sw_z_got = krea2_swiglu_rotate_quantize_h256(zeros_bf, zeros_bf, mx::bfloat16);
        check(quant_bit_equal(sw_z_got, sw_z_ref), "krea2_swiglu_h256_nr8_zero_floor_1e12_0ulp");

        const uint64_t ad0 = krea2_rms_adaln_h256_nr8_dispatch_count();
        const auto ad_ref = vf::image_proj::rms_modulate_rotate_quantize_h256(
            all_bf, w_f32, g_f32, s_f32, 1e-5f, all_bf);
        const auto ad_got = krea2_rms_adaln_rotate_quantize_h256(
            all_bf, w_f32, g_f32, s_f32, 1e-5f, all_bf);
        check(krea2_rms_adaln_h256_nr8_dispatch_count() == ad0 + 1u && quant_bit_equal(ad_got, ad_ref),
              "krea2_rms_adaln_h256_nr8_all65536_0ulp");

        const uint64_t zc0 = krea2_zero_center_rms_h256_nr8_dispatch_count();
        const auto zc_h = zero_center_rms_norm(all_bf, sw_bf, 1e-5f);
        const auto zc_ref = vf::image_proj::rotate_quantize_h256(zc_h);
        const auto zc_got = krea2_zero_center_rms_rotate_quantize_h256(all_bf, sw_bf, 1e-5f, all_bf);
        check(krea2_zero_center_rms_h256_nr8_dispatch_count() == zc0 + 1u && quant_bit_equal(zc_got, zc_ref),
              "krea2_zero_center_rms_h256_nr8_all65536_0ulp");
    }

    // 2. Wide FFN K in {9728, 12288, 15360} (groups > 32) + DiT D=6144 + TextFusion D=2560 (3D).
    {
        ScopedEnvVar en("VESPERFORGE_KREA2_H256_NR8", "1");
        uint32_t seed = 12100;
        for (int K : {9728, 12288, 15360}) {
            const Array gate = synth_typed({4, K}, seed, mx::bfloat16, 0.4f);
            const Array up = synth_typed({4, K}, seed, mx::bfloat16, 0.4f);
            mx::eval(gate, up);
            const uint64_t c0 = krea2_swiglu_h256_nr8_dispatch_count();
            const auto ref = vf::image_proj::swiglu_rotate_quantize_h256(gate, up, mx::bfloat16);
            const auto got = krea2_swiglu_rotate_quantize_h256(gate, up, mx::bfloat16);
            check(krea2_swiglu_h256_nr8_dispatch_count() == c0 + 1u && quant_bit_equal(got, ref),
                  ("krea2_swiglu_h256_nr8_wide_K" + std::to_string(K) + "_0ulp").c_str());
        }
        {
            const int D = 6144;
            const Array x = synth_typed({6, D}, seed, mx::bfloat16, 0.4f);
            const Array w = synth_f32({D}, seed, 0.2f) + Array(1.0f, mx::float32);
            const Array g = synth_f32({D}, seed, 0.2f) + Array(1.0f, mx::float32);
            const Array s = synth_f32({D}, seed, 0.2f);
            mx::eval(x, w, g, s);
            const uint64_t c0 = krea2_rms_adaln_h256_nr8_dispatch_count();
            const auto ref = vf::image_proj::rms_modulate_rotate_quantize_h256(x, w, g, s, 1e-5f, x);
            const auto got = krea2_rms_adaln_rotate_quantize_h256(x, w, g, s, 1e-5f, x);
            check(krea2_rms_adaln_h256_nr8_dispatch_count() == c0 + 1u && quant_bit_equal(got, ref),
                  "krea2_rms_adaln_h256_nr8_D6144_0ulp");
        }
        {
            const int D = 2560;
            const Array x = synth_typed({1, 6, D}, seed, mx::bfloat16, 0.4f);
            const Array sw = synth_typed({D}, seed, mx::bfloat16, 0.2f);
            mx::eval(x, sw);
            const uint64_t c0 = krea2_zero_center_rms_h256_nr8_dispatch_count();
            const auto ref_h = zero_center_rms_norm(x, sw, 1e-5f);
            const auto ref = vf::image_proj::rotate_quantize_h256(ref_h);
            const auto got = krea2_zero_center_rms_rotate_quantize_h256(x, sw, 1e-5f, x);
            check(krea2_zero_center_rms_h256_nr8_dispatch_count() == c0 + 1u && quant_bit_equal(got, ref),
                  "krea2_zero_center_rms_h256_nr8_3d_D2560_0ulp");
        }
    }

    // 3. True 1D 4-byte slice (offset == 4u && offset % 16 == 4) across all 3 nr8 kernels.
    {
        ScopedEnvVar en("VESPERFORGE_KREA2_H256_NR8", "1");
        uint32_t seed = 12200;
        const int rows = 3;
        const int K = 9728;
        const int D = 512;
        const Array raw_g = synth_typed({rows * K + 4}, seed, mx::bfloat16, 0.35f);
        const Array raw_u = synth_typed({rows * K + 4}, seed, mx::bfloat16, 0.35f);
        const Array raw_x = synth_typed({rows * D + 4}, seed, mx::bfloat16, 0.35f);
        const Array raw_w = synth_f32({D + 2}, seed, 0.2f) + Array(1.0f, mx::float32);
        const Array raw_gn = synth_f32({D + 2}, seed, 0.2f) + Array(1.0f, mx::float32);
        const Array raw_sh = synth_f32({D + 2}, seed, 0.2f);
        const Array raw_sw = synth_typed({D + 4}, seed, mx::bfloat16, 0.2f);
        mx::eval(raw_g, raw_u, raw_x, raw_w, raw_gn, raw_sh, raw_sw);

        // Element offset 2 in BF16 = 4 bytes; element offset 1 in FP32 = 4 bytes.
        const Array g_slice = mx::reshape(mx::slice(raw_g, {2}, {2 + rows * K}), {rows, K});
        const Array u_slice = mx::reshape(mx::slice(raw_u, {2}, {2 + rows * K}), {rows, K});
        const Array x_slice = mx::reshape(mx::slice(raw_x, {2}, {2 + rows * D}), {rows, D});
        const Array w_slice = mx::slice(raw_w, {1}, {1 + D});
        const Array gn_slice = mx::slice(raw_gn, {1}, {1 + D});
        const Array sh_slice = mx::slice(raw_sh, {1}, {1 + D});
        const Array sw_slice = mx::slice(raw_sw, {2}, {2 + D});
        mx::eval(g_slice, u_slice, x_slice, w_slice, gn_slice, sh_slice, sw_slice);

        check(g_slice.offset() == 4u && (g_slice.offset() % 16u) == 4u && g_slice.flags().row_contiguous &&
                  w_slice.offset() == 4u && (w_slice.offset() % 16u) == 4u && w_slice.flags().row_contiguous,
              "krea2_h256_nr8_1d_4b_slice_offset_verified");

        const auto sw_ref = vf::image_proj::swiglu_rotate_quantize_h256(g_slice, u_slice, mx::bfloat16);
        const auto sw_got = krea2_swiglu_rotate_quantize_h256(g_slice, u_slice, mx::bfloat16);
        check(quant_bit_equal(sw_got, sw_ref), "krea2_swiglu_h256_nr8_4b_slice_0ulp");

        const auto ad_ref = vf::image_proj::rms_modulate_rotate_quantize_h256(
            x_slice, w_slice, gn_slice, sh_slice, 1e-5f, x_slice);
        const auto ad_got = krea2_rms_adaln_rotate_quantize_h256(
            x_slice, w_slice, gn_slice, sh_slice, 1e-5f, x_slice);
        check(quant_bit_equal(ad_got, ad_ref), "krea2_rms_adaln_h256_nr8_4b_slice_0ulp");

        const auto zc_h = zero_center_rms_norm(x_slice, sw_slice, 1e-5f);
        const auto zc_ref = vf::image_proj::rotate_quantize_h256(zc_h);
        const auto zc_got = krea2_zero_center_rms_rotate_quantize_h256(x_slice, sw_slice, 1e-5f, x_slice);
        check(quant_bit_equal(zc_got, zc_ref), "krea2_zero_center_rms_h256_nr8_4b_slice_0ulp");
    }

    // 4. Row isolation: qNaN / +Inf / -Inf in rows 1..3 must not pollute clean rows 0 and 4.
    {
        ScopedEnvVar en("VESPERFORGE_KREA2_H256_NR8", "1");
        const int rows = 5;
        const int D = 512;
        std::vector<float> host(static_cast<size_t>(rows * D));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < D; ++c) {
                host[static_cast<size_t>(r * D + c)] =
                    static_cast<float>(((r * 17 + c * 7) % 29) - 14) * 0.125f;
            }
        }
        host[1 * D + 13] = std::numeric_limits<float>::quiet_NaN();
        host[2 * D + 271] = std::numeric_limits<float>::infinity();
        host[3 * D + 509] = -std::numeric_limits<float>::infinity();
        const Array x_nf = mx::astype(Array(host.data(), {rows, D}, mx::float32), mx::bfloat16);
        const Array ones = mx::ones({rows, D}, mx::bfloat16);
        const Array w = mx::ones({D}, mx::float32);
        const Array g = mx::ones({D}, mx::float32);
        const Array s = mx::zeros({D}, mx::float32);
        const Array sw = mx::zeros({D}, mx::bfloat16);
        mx::eval(x_nf, ones, w, g, s, sw);

        auto check_nonfinite_rows = [&](const vf::image_proj::RotatedQuantActivation& got,
                                        const vf::image_proj::RotatedQuantActivation& ref,
                                        const char* name) {
            bool ok = quant_bit_equal(got, ref);
            const auto sc = mx::contiguous(got.x_scale);
            const auto q = mx::contiguous(got.x_q);
            mx::eval(sc, q);
            const float* sp = sc.data<float>();
            const int8_t* qp = q.data<int8_t>();
            ok = ok && std::isfinite(sp[0]) && std::isnan(sp[1]) && std::isnan(sp[2]) &&
                 std::isnan(sp[3]) && std::isfinite(sp[4]);
            for (int r : {1, 2, 3}) {
                for (int c = 0; c < D; ++c) {
                    if (qp[r * D + c] != 0) ok = false;
                }
            }
            check(ok, name);
        };

        check_nonfinite_rows(
            krea2_swiglu_rotate_quantize_h256(x_nf, ones, mx::bfloat16),
            vf::image_proj::swiglu_rotate_quantize_h256(x_nf, ones, mx::bfloat16),
            "krea2_swiglu_h256_nr8_row_isolation_qnan_inf");
        check_nonfinite_rows(
            krea2_rms_adaln_rotate_quantize_h256(x_nf, w, g, s, 1e-5f, x_nf),
            vf::image_proj::rms_modulate_rotate_quantize_h256(x_nf, w, g, s, 1e-5f, x_nf),
            "krea2_rms_adaln_h256_nr8_row_isolation_qnan_inf");
        const auto zc_h = zero_center_rms_norm(x_nf, sw, 1e-5f);
        check_nonfinite_rows(
            krea2_zero_center_rms_rotate_quantize_h256(x_nf, sw, 1e-5f, x_nf),
            vf::image_proj::rotate_quantize_h256(zc_h),
            "krea2_zero_center_rms_h256_nr8_row_isolation_qnan_inf");
    }

    // 5. sdpa_vector guard: L == 1 || L > 8 hits; L in [2, 8] and non-{0,2,1,3} Transpose fail closed.
    {
        ScopedEnvVar en("VESPERFORGE_KREA2_FUSED_ATTN_GATE", "1");
        const int dh = 128;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        for (int seq : {1, 2, 4, 8, 9, 17}) {
            const int hq = 8;
            const Array q = mx::astype(mx::random::normal({1, hq, seq, dh}, mx::float32, mx::random::key(12300 + seq)), mx::bfloat16);
            const Array k = mx::astype(mx::random::normal({1, hq, seq, dh}, mx::float32, mx::random::key(12400 + seq)), mx::bfloat16);
            const Array v = mx::astype(mx::random::normal({1, hq, seq, dh}, mx::float32, mx::random::key(12500 + seq)), mx::bfloat16);
            const Array g = mx::astype(mx::random::normal({seq, hq * dh}, mx::float32, mx::random::key(12600 + seq)), mx::bfloat16);
            mx::eval(q, k, v, g);
            mx::synchronize();
            const Array sdpa_lazy = mx::fast::scaled_dot_product_attention(q, k, v, scale);
            const Array flat_lazy = mx::reshape(mx::transpose(sdpa_lazy, {0, 2, 1, 3}), {seq, hq * dh});
            const uint64_t h0 = krea2_attn_sig_gate_dispatch_count();
            const Array got = attn_sig_gate_fused(flat_lazy, g);
            const Array ref = flat_lazy * mx::sigmoid(g);
            const uint64_t expected_hit = (seq == 1 || seq > 8) ? 1u : 0u;
            check(krea2_attn_sig_gate_dispatch_count() == h0 + expected_hit && memcmp_eq(got, ref),
                  ("krea2_sdpa_vector_guard_L" + std::to_string(seq)).c_str());
        }
        // Square H == L == 16 with wrong Transpose perm {0, 1, 2, 3} must fail closed.
        {
            const int hq = 16;
            const int seq = 16;
            const Array q = mx::astype(mx::random::normal({1, hq, seq, dh}, mx::float32, mx::random::key(12701)), mx::bfloat16);
            const Array k = mx::astype(mx::random::normal({1, hq, seq, dh}, mx::float32, mx::random::key(12702)), mx::bfloat16);
            const Array v = mx::astype(mx::random::normal({1, hq, seq, dh}, mx::float32, mx::random::key(12703)), mx::bfloat16);
            const Array g = mx::astype(mx::random::normal({seq, hq * dh}, mx::float32, mx::random::key(12704)), mx::bfloat16);
            mx::eval(q, k, v, g);
            mx::synchronize();
            const Array sdpa_lazy = mx::fast::scaled_dot_product_attention(q, k, v, scale);
            const Array bad_perm = mx::reshape(mx::transpose(sdpa_lazy, {0, 1, 2, 3}), {seq, hq * dh});
            const uint64_t h0 = krea2_attn_sig_gate_dispatch_count();
            const Array got = attn_sig_gate_fused(bad_perm, g);
            const Array ref = bad_perm * mx::sigmoid(g);
            check(krea2_attn_sig_gate_dispatch_count() == h0 && memcmp_eq(got, ref),
                  "krea2_transpose_state_guard_wrong_perm");
        }
    }

    // 6. ENV=0, CPU, and LoRA fail-closed + E2E W8A8 DiT/TextFusion parity.
    {
        uint32_t seed = 12800;
        const int D = 512;
        const Array x = synth_typed({4, D}, seed, mx::bfloat16, 0.3f);
        const Array u = synth_typed({4, D}, seed, mx::bfloat16, 0.3f);
        const Array w = mx::ones({D}, mx::float32);
        const Array g = mx::ones({D}, mx::float32);
        const Array s = mx::zeros({D}, mx::float32);
        const Array sw = synth_typed({D}, seed, mx::bfloat16, 0.1f);
        mx::eval(x, u, w, g, s, sw);

        // ENV=0 fail-closed
        {
            ScopedEnvVar dis("VESPERFORGE_KREA2_H256_NR8", "0");
            const uint64_t sw0 = krea2_swiglu_h256_nr8_dispatch_count();
            const uint64_t ad0 = krea2_rms_adaln_h256_nr8_dispatch_count();
            const uint64_t zc0 = krea2_zero_center_rms_h256_nr8_dispatch_count();
            const auto q_sw = krea2_swiglu_rotate_quantize_h256(x, u, mx::bfloat16);
            const auto q_ad = krea2_rms_adaln_rotate_quantize_h256(x, w, g, s, 1e-5f, x);
            const auto q_zc = krea2_zero_center_rms_rotate_quantize_h256(x, sw, 1e-5f, x);
            mx::eval(q_sw.x_q, q_ad.x_q, q_zc.x_q);
            check(krea2_swiglu_h256_nr8_dispatch_count() == sw0 &&
                      krea2_rms_adaln_h256_nr8_dispatch_count() == ad0 &&
                      krea2_zero_center_rms_h256_nr8_dispatch_count() == zc0,
                  "krea2_h256_nr8_env0_zero_hits");
        }

        // CPU fail-closed
        {
            ScopedEnvVar en("VESPERFORGE_KREA2_H256_NR8", "1");
            ScopedDev cpu(mx::Device::cpu);
            const uint64_t sw0 = krea2_swiglu_h256_nr8_dispatch_count();
            const uint64_t ad0 = krea2_rms_adaln_h256_nr8_dispatch_count();
            const uint64_t zc0 = krea2_zero_center_rms_h256_nr8_dispatch_count();
            const auto q_sw = krea2_swiglu_rotate_quantize_h256(x, u, mx::bfloat16);
            const auto q_ad = krea2_rms_adaln_rotate_quantize_h256(x, w, g, s, 1e-5f, x);
            const auto q_zc = krea2_zero_center_rms_rotate_quantize_h256(x, sw, 1e-5f, x);
            mx::eval(q_sw.x_q, q_ad.x_q, q_zc.x_q);
            check(krea2_swiglu_h256_nr8_dispatch_count() == sw0 &&
                      krea2_rms_adaln_h256_nr8_dispatch_count() == ad0 &&
                      krea2_zero_center_rms_h256_nr8_dispatch_count() == zc0,
                  "krea2_h256_nr8_cpu_zero_hits");
        }

        // E2E TextFusion W8A8 (with & without LoRA) 0-ULP vs ENV=0
        {
            DitConfig cfg = make_synth_dit_cfg();
            cfg.hidden_size = 512;
            cfg.num_heads = 4;
            cfg.num_kv_heads = 2;
            cfg.head_dim = 128;
            cfg.ffn_size = 1024;
            cfg.text_hidden_size = 512;
            cfg.text_fusion_num_heads = 4;
            cfg.text_fusion_num_kv_heads = 4;
            cfg.text_fusion_head_dim = 128;
            cfg.text_fusion_ffn_size = 1024;

            auto raw = build_krea2_single_file(cfg, "", mx::bfloat16, mx::bfloat16, true, 12900);
            const int td = cfg.text_hidden_size;
            const int tf_qd = cfg.text_fusion_num_heads * cfg.text_fusion_head_dim;
            const int tf_kd = cfg.text_fusion_num_kv_heads * cfg.text_fusion_head_dim;
            const int tf_ff = cfg.text_fusion_ffn_size;
            for (const char* group : {"txtfusion.layerwise_blocks", "txtfusion.refiner_blocks"}) {
                const int count = std::string(group) == "txtfusion.layerwise_blocks"
                    ? cfg.num_layerwise_blocks
                    : cfg.num_refiner_blocks;
                for (int li = 0; li < count; ++li) {
                    const std::string blk = std::string(group) + "." + std::to_string(li);
                    for (const auto& [sub, n_out, k_in] : std::vector<std::tuple<const char*, int, int>>{
                             {".attn.wq", tf_qd, td},
                             {".attn.wk", tf_kd, td},
                             {".attn.wv", tf_kd, td},
                             {".attn.gate", tf_qd, td},
                             {".attn.wo", td, tf_qd},
                             {".mlp.gate", tf_ff, td},
                             {".mlp.up", tf_ff, td},
                             {".mlp.down", td, tf_ff},
                         }) {
                        const std::string p = blk + sub;
                        raw.erase(p + ".weight");
                        add_int8_convrot(raw, p, n_out, k_in, seed);
                    }
                }
            }
            Weights w_i8;
            normalize_krea2_tensors(raw, w_i8, &cfg);
            const Array taps = synth_typed({4, cfg.num_taps, td}, seed, mx::bfloat16, 0.2f);
            mx::eval(taps);

            Array tf_nr8(0.0f);
            Array tf_ref(0.0f);
            uint64_t zc_hits = 0;
            uint64_t sw_hits = 0;
            {
                ScopedEnvVar en("VESPERFORGE_KREA2_H256_NR8", "1");
                const uint64_t z0 = krea2_zero_center_rms_h256_nr8_dispatch_count();
                const uint64_t s0 = krea2_swiglu_h256_nr8_dispatch_count();
                tf_nr8 = run_text_fusion_and_txt_in(w_i8, taps, cfg);
                mx::eval(tf_nr8);
                zc_hits = krea2_zero_center_rms_h256_nr8_dispatch_count() - z0;
                sw_hits = krea2_swiglu_h256_nr8_dispatch_count() - s0;
            }
            {
                ScopedEnvVar dis("VESPERFORGE_KREA2_H256_NR8", "0");
                tf_ref = run_text_fusion_and_txt_in(w_i8, taps, cfg);
                mx::eval(tf_ref);
            }
            const uint64_t total_tf_blocks =
                static_cast<uint64_t>(cfg.num_layerwise_blocks + cfg.num_refiner_blocks);
            check(zc_hits == total_tf_blocks * 2u && sw_hits == total_tf_blocks &&
                      bit_equal_f32(tf_nr8, tf_ref),
                  "krea2_text_fusion_e2e_h256_nr8_0ulp");

            // LoRA bypass on TextFusion wq and mlp.down must preserve 0-ULP parity with ENV=0.
            LoraBypassMap lora_map;
            vf::image_proj::LoraBypass lb_wq;
            lb_wq.down = synth_f32({4, td}, seed, 0.1f);
            lb_wq.up = synth_f32({tf_qd, 4}, seed, 0.1f);
            lb_wq.coeff = 0.5f;
            lora_map["txtfusion.layerwise_blocks.0.attn.wq"].push_back(lb_wq);

            vf::image_proj::LoraBypass lb_down;
            lb_down.down = synth_f32({4, tf_ff}, seed, 0.1f);
            lb_down.up = synth_f32({td, 4}, seed, 0.1f);
            lb_down.coeff = 0.5f;
            lora_map["txtfusion.layerwise_blocks.0.mlp.down"].push_back(lb_down);

            Array tf_lora_nr8(0.0f);
            Array tf_lora_ref(0.0f);
            uint64_t sw_lora_hits = 0;
            {
                ScopedEnvVar en("VESPERFORGE_KREA2_H256_NR8", "1");
                const uint64_t s0 = krea2_swiglu_h256_nr8_dispatch_count();
                tf_lora_nr8 = run_text_fusion_and_txt_in(w_i8, taps, cfg, &lora_map);
                mx::eval(tf_lora_nr8);
                sw_lora_hits = krea2_swiglu_h256_nr8_dispatch_count() - s0;
            }
            {
                ScopedEnvVar dis("VESPERFORGE_KREA2_H256_NR8", "0");
                tf_lora_ref = run_text_fusion_and_txt_in(w_i8, taps, cfg, &lora_map);
                mx::eval(tf_lora_ref);
            }
            check(sw_lora_hits == total_tf_blocks - 1u && bit_equal_f32(tf_lora_nr8, tf_lora_ref),
                  "krea2_text_fusion_lora_fail_closed_0ulp");
        }
    }
}

void test_krea2_bf16_lora_deferred_streaming_0_ulp() {
    DitConfig cfg = make_synth_dit_cfg();
    cfg.num_layers = 5;
    const auto dir = std::filesystem::temp_directory_path() /
        ("vf_krea2_bf16_lora_stream_" + std::to_string(static_cast<long>(getpid())));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto dit_path = dir / "dit_bf16.safetensors";
    mx::save_safetensors(
        dit_path.string(),
        build_krea2_single_file(cfg, "model.diffusion_model.", mx::bfloat16, mx::bfloat16, false, 7100));

    uint32_t seed = 7200;
    std::unordered_map<std::string, Array> lora1;
    std::unordered_map<std::string, Array> lora2;
    auto add_pair = [&](std::unordered_map<std::string, Array>& dst,
                        const std::string& target,
                        int out_dim,
                        int in_dim,
                        int rank,
                        std::optional<float> alpha) {
        dst.emplace("diffusion_model." + target + ".lora_down.weight",
                    synth_typed({rank, in_dim}, seed, mx::bfloat16, 0.05f));
        dst.emplace("diffusion_model." + target + ".lora_up.weight",
                    synth_typed({out_dim, rank}, seed, mx::bfloat16, 0.05f));
        if (alpha.has_value()) {
            dst.emplace("diffusion_model." + target + ".alpha", Array(*alpha, mx::float32));
        }
    };

    const int q_out = cfg.num_heads * cfg.head_dim;
    // Block targets + non-block targets + diff_b on block targets
    add_pair(lora1, "blocks.0.attn.wq", q_out, cfg.hidden_size, 4, 6.0f);
    add_pair(lora1, "blocks.3.attn.wq", q_out, cfg.hidden_size, 4, 6.0f);
    add_pair(lora1, "blocks.4.mlp.down", cfg.hidden_size, cfg.ffn_size, 4, 3.0f);
    lora1.emplace("diffusion_model.blocks.0.attn.wq.diff_b",
                  synth_typed({q_out}, seed, mx::bfloat16, 0.02f));
    lora1.emplace("diffusion_model.blocks.3.attn.wq.diff_b",
                  synth_typed({q_out}, seed, mx::bfloat16, 0.02f));
    add_pair(lora1, "first", cfg.hidden_size, cfg.latent_channels * cfg.patch_h * cfg.patch_w, 2, 4.0f);
    add_pair(lora1, "tmlp.0", cfg.hidden_size, cfg.timestep_embed_dim, 2, std::nullopt);
    add_pair(lora1, "last.linear", cfg.latent_channels * cfg.patch_h * cfg.patch_w, cfg.hidden_size, 2, 1.5f);

    // Second LoRA stacking on the same weights (blocks.0.attn.wq & blocks.3.attn.wq)
    add_pair(lora2, "blocks.0.attn.wq", q_out, cfg.hidden_size, 4, 2.0f);
    add_pair(lora2, "blocks.3.attn.wq", q_out, cfg.hidden_size, 4, 8.0f);

    // 1. Check deferred map routing, immediate non-block merge, diff_b preserving lazy load, and budget math.
    {
        DitConfig c = cfg;
        Weights w = load_krea2_dit_weights(dit_path, c);
        LoraBypassMap bypass;
        DeferredDenseLoraMap deferred;
        apply_lora_tensors(w, lora1, 0.75f, &bypass, &deferred);
        apply_lora_tensors(w, lora2, -0.5f, &bypass, &deferred);

        check(bypass.empty(), "bf16_deferred_dense_keeps_bypass_empty");
        check(!deferred.contains("first") && !deferred.contains("tmlp.0") && !deferred.contains("last.linear"),
              "bf16_deferred_non_block_merged_immediately");
        check(w.get("first.weight").is_available() && w.get("tmlp.0.weight").is_available() &&
                  w.get("last.linear.weight").is_available(),
              "bf16_deferred_non_block_weights_evaluated");
        check(deferred.size() == 3u && deferred.at("blocks.0.attn.wq").size() == 2u &&
                  deferred.at("blocks.3.attn.wq").size() == 2u &&
                  deferred.at("blocks.4.mlp.down").size() == 1u,
              "bf16_deferred_block_entries_stacked");
        check(!w.get("blocks.0.attn.wq.weight").is_available() &&
                  !w.get("blocks.3.attn.wq.weight").is_available() &&
                  !w.get("blocks.4.mlp.down.weight").is_available(),
              "bf16_deferred_block_weights_stay_unevaluated_with_diff_b");
        check(w.has("blocks.3.attn.wq.bias") && w.get("blocks.3.attn.wq.bias").is_available(),
              "bf16_deferred_diff_b_applied_immediately");

        // Tight budget test: dit_resident_layers accounts for lora_bytes and full FP32 merge scratch.
        size_t base_total = 0;
        size_t block_bytes = 0;
        for (const auto& [k, v] : w.tensors) {
            base_total += v.nbytes();
            if (k.starts_with("blocks.0.") && k.ends_with(".weight")) block_bytes += v.nbytes();
        }
        size_t lora_bytes = 0;
        for (const auto& [p, vec] : deferred) {
            (void)p;
            for (const auto& e : vec) lora_bytes += e.down.nbytes() + e.up.nbytes();
        }
        const auto& b4_down = w.get("blocks.4.mlp.down.weight");
        const auto& b4_entry = deferred.at("blocks.4.mlp.down")[0];
        const size_t scratch_b4 = b4_entry.down.size() * 4u + b4_entry.up.size() * 4u +
            3u * b4_down.size() * 4u + b4_down.nbytes();
        const size_t act = dit_activation_bytes(16, c);
        // For r = 2 (streamed [2, 5)): resident = total - 3*block, window = 2*block, scratch = scratch_b4.
        const size_t exact_r2 = (base_total + lora_bytes) - block_bytes + scratch_b4 + act;
        check(dit_resident_layers(w, c, act, exact_r2, &deferred) == 2,
              "bf16_deferred_budget_exact_r2");
        check(dit_resident_layers(w, c, act, exact_r2 - 1u, &deferred) == 1,
              "bf16_deferred_budget_tight_drops_to_r1");
        check(dit_resident_layers(w, c, act, base_total - block_bytes + act, nullptr) == 2,
              "bf16_deferred_budget_null_matches_stock");

        // Prepare-stage all-resident merge scratch overflow forces streaming even when forward fits.
        const size_t all_total = base_total + lora_bytes;
        check(dit_resident_layers(w, c, 0u, all_total + scratch_b4, &deferred) == c.num_layers,
              "bf16_deferred_prepare_peak_all_resident_exact");
        check(dit_resident_layers(w, c, 0u, all_total + scratch_b4 - 1u, &deferred) < c.num_layers,
              "bf16_deferred_prepare_peak_overflow_forces_streaming");
    }

    // 1b. High-rank BF16 LoRA (256x256 base + rank 512 BF16) must count FP32 factor casts in budget.
    {
        DitConfig c = cfg;
        Weights w = load_krea2_dit_weights(dit_path, c);
        const int rank = 512;
        std::unordered_map<std::string, Array> hi_lora;
        hi_lora.emplace("diffusion_model.blocks.4.attn.wq.lora_down.weight",
                        synth_typed({rank, c.hidden_size}, seed, mx::bfloat16, 0.01f));
        hi_lora.emplace("diffusion_model.blocks.4.attn.wq.lora_up.weight",
                        synth_typed({q_out, rank}, seed, mx::bfloat16, 0.01f));
        DeferredDenseLoraMap hi_def;
        apply_lora_tensors(w, hi_lora, 0.5f, nullptr, &hi_def);

        size_t base_total = 0;
        size_t block_bytes = 0;
        for (const auto& [k, v] : w.tensors) {
            base_total += v.nbytes();
            if (k.starts_with("blocks.0.") && k.ends_with(".weight")) block_bytes += v.nbytes();
        }
        // Independently derived exact byte counts for 256x256 BF16 base + rank-512 BF16 LoRA:
        // down [512, 256] BF16 (256 KiB -> 512 KiB f32), up [256, 512] BF16 (256 KiB -> 512 KiB f32),
        // base [256, 256] BF16 (128 KiB -> 256 KiB f32 + 256 KiB delta + 256 KiB merged + 128 KiB bf16).
        const size_t hi_lora_bytes = 2u * static_cast<size_t>(rank) * static_cast<size_t>(c.hidden_size) * 2u;
        const size_t hi_factor_f32 = 2u * static_cast<size_t>(rank) * static_cast<size_t>(c.hidden_size) * 4u;
        const size_t hi_base_scratch = 3u * static_cast<size_t>(q_out) * static_cast<size_t>(c.hidden_size) * 4u +
            static_cast<size_t>(q_out) * static_cast<size_t>(c.hidden_size) * 2u;
        const size_t hi_scratch = hi_factor_f32 + hi_base_scratch;
        const size_t act = dit_activation_bytes(8, c);
        const size_t exact_r2 = (base_total + hi_lora_bytes) - block_bytes + hi_scratch + act;
        const size_t naive_r2 = (base_total + hi_lora_bytes) - block_bytes +
            2u * static_cast<size_t>(q_out) * static_cast<size_t>(c.hidden_size) * 4u + act;
        check(dit_resident_layers(w, c, act, exact_r2, &hi_def) == 2,
              "bf16_deferred_high_rank_budget_exact_r2");
        check(dit_resident_layers(w, c, act, exact_r2 - 1u, &hi_def) == 1 &&
                  dit_resident_layers(w, c, act, naive_r2, &hi_def) < 2,
              "bf16_deferred_high_rank_budget_counts_f32_factors");
    }

    // 1c. Mid-eval between two apply_lora_tensors calls preserves strict A -> B order (0-ULP).
    {
        auto raw_one = build_krea2_single_file(cfg, "model.diffusion_model.", mx::bfloat16, mx::bfloat16, false, 7300);
        raw_one.insert_or_assign("model.diffusion_model.blocks.1.attn.wq.weight",
                                 mx::ones({q_out, cfg.hidden_size}, mx::bfloat16));
        const auto one_path = dir / "dit_order.safetensors";
        mx::save_safetensors(one_path.string(), raw_one);

        std::vector<float> d1(static_cast<size_t>(cfg.hidden_size), 0.0f);
        d1[0] = 1.0f;
        std::vector<float> ua(static_cast<size_t>(q_out), 1.0f / 256.0f);
        std::vector<float> ub(static_cast<size_t>(q_out), -1.0f);
        std::unordered_map<std::string, Array> la = {
            {"diffusion_model.blocks.1.attn.wq.lora_down.weight", mx::astype(Array(d1.data(), {1, cfg.hidden_size}, mx::float32), mx::bfloat16)},
            {"diffusion_model.blocks.1.attn.wq.lora_up.weight", mx::astype(Array(ua.data(), {q_out, 1}, mx::float32), mx::bfloat16)},
        };
        std::unordered_map<std::string, Array> lb = {
            {"diffusion_model.blocks.1.attn.wq.lora_down.weight", mx::astype(Array(d1.data(), {1, cfg.hidden_size}, mx::float32), mx::bfloat16)},
            {"diffusion_model.blocks.1.attn.wq.lora_up.weight", mx::astype(Array(ub.data(), {q_out, 1}, mx::float32), mx::bfloat16)},
        };

        DitConfig c_ref = cfg;
        Weights w_ref = load_krea2_dit_weights(one_path, c_ref);
        apply_lora_tensors(w_ref, la, 1.0f);
        apply_lora_tensors(w_ref, lb, 1.0f);

        DitConfig c_mid = cfg;
        Weights w_mid = load_krea2_dit_weights(one_path, c_mid);
        DeferredDenseLoraMap def_mid;
        apply_lora_tensors(w_mid, la, 1.0f, nullptr, &def_mid);
        mx::eval(w_mid.get("blocks.1.attn.wq.weight"));
        apply_lora_tensors(w_mid, lb, 1.0f, nullptr, &def_mid);

        // Eager A->B rounds bf16(1 + 1/256) -> 1, then 1 - 1 = 0; wrong B->A yields 1/256.
        const Array col0 = mx::astype(mx::slice(w_mid.get("blocks.1.attn.wq.weight"), {0, 0}, {1, 1}), mx::float32);
        mx::eval(col0);
        check(!def_mid.contains("blocks.1.attn.wq") &&
                  col0.item<float>() == 0.0f &&
                  bit_equal_f32(w_ref.get("blocks.1.attn.wq.weight"), w_mid.get("blocks.1.attn.wq.weight")),
              "bf16_deferred_mid_eval_preserves_a_then_b_order_0_ulp");
    }

    // 2. Stacked dual-LoRA (negative scale & zero scale) 0-ULP across resident = 5..0 + multi-step + CFG.
    const Array cond_txt = synth_typed({5, cfg.hidden_size}, seed, mx::bfloat16, 0.2f);
    const Array uncond_txt = synth_typed({3, cfg.hidden_size}, seed, mx::bfloat16, 0.2f);
    const Array lat0 = synth_f32({1, 16, 4, 6}, seed, 0.3f);
    const auto rope = build_3d_interleaved_rope(2, 3, cfg);
    const float sigmas[3] = {1.0f, 0.6f, 0.0f};

    for (const float scale2 : {-0.5f, 0.0f}) {
        auto run_case = [&](bool defer, int resident) {
            DitConfig c = cfg;
            Weights w = load_krea2_dit_weights(dit_path, c);
            LoraBypassMap bypass;
            DeferredDenseLoraMap deferred;
            apply_lora_tensors(w, lora1, 0.75f, &bypass, defer ? &deferred : nullptr);
            apply_lora_tensors(w, lora2, scale2, &bypass, defer ? &deferred : nullptr);
            std::vector<TimestepMod> mods;
            for (int k = 0; k < 2; ++k) {
                mods.push_back(compute_timestep_mod(w, sigmas[k], c, &bypass));
                mx::eval(mods.back().temb, mods.back().temb_mod);
            }
            unload_timestep_mlp(w, &bypass);
            std::optional<DitLayerStream> stream;
            if (defer) {
                stream.emplace(split_streamed_layers(w, c, resident, &deferred));
            }
            Array lat = lat0;
            const DitLayerStream* sp = (stream && resident < c.num_layers) ? &*stream : nullptr;
            for (int k = 0; k < 2; ++k) {
                const Array v = dit_forward_with_mod(w, lat, cond_txt, rope, mods[k], c, &bypass, sp);
                lat = euler_step(lat, v, sigmas[k], sigmas[k + 1]);
                mx::eval(lat);
            }
            const auto [pc, pu] = dit_forward_pair(w, lat, cond_txt, uncond_txt, rope, mods[1], c, &bypass, sp);
            Array pair_delta = pc - pu;
            mx::eval(pair_delta);
            int src_count = 0;
            bool all_uneval = true;
            if (stream) {
                for (const auto& layer : stream->sources) {
                    for (const auto& [k, src] : layer) {
                        (void)k;
                        ++src_count;
                        all_uneval = all_uneval && !src.is_available();
                    }
                }
            }
            return std::tuple<Array, Array, int, bool, bool>{
                lat, pair_delta, src_count, all_uneval, deferred.empty()};
        };

        const auto [ref_lat, ref_pair, ref_src, ref_uneval, ref_empty] = run_case(false, cfg.num_layers);
        (void)ref_src; (void)ref_uneval; (void)ref_empty;
        for (const int resident : {5, 4, 3, 2, 1, 0}) {
            const auto [lat, pair_delta, src_count, all_uneval, def_empty] = run_case(true, resident);
            const bool ok = bit_equal_f32(ref_lat, lat) && bit_equal_f32(ref_pair, pair_delta) &&
                src_count == 8 * (cfg.num_layers - resident) && all_uneval && def_empty;
            const std::string tag = std::string("bf16_deferred_s2_") +
                (scale2 == 0.0f ? "zero" : "neg") + "_r" + std::to_string(resident) + "_0_ulp";
            check(ok, tag.c_str());
        }
    }

    // 3. Evaluated weight inside streamed range [resident, num_layers) is merged in-place, never dropped.
    {
        DitConfig c = cfg;
        Weights w_ref = load_krea2_dit_weights(dit_path, c);
        apply_lora_tensors(w_ref, lora1, 0.75f);
        const auto tm_ref = compute_timestep_mod(w_ref, sigmas[0], c);
        mx::eval(tm_ref.temb, tm_ref.temb_mod);
        const Array v_ref = dit_forward_with_mod(w_ref, lat0, cond_txt, rope, tm_ref, c);

        Weights w = load_krea2_dit_weights(dit_path, c);
        LoraBypassMap bypass;
        DeferredDenseLoraMap deferred;
        apply_lora_tensors(w, lora1, 0.75f, &bypass, &deferred);
        mx::eval(w.get("blocks.3.attn.wq.weight"));
        const auto tm = compute_timestep_mod(w, sigmas[0], c, &bypass);
        mx::eval(tm.temb, tm.temb_mod);
        const auto stream = split_streamed_layers(w, c, 2, &deferred);
        const Array v = dit_forward_with_mod(w, lat0, cond_txt, rope, tm, c, &bypass, &stream);
        check(w.has("blocks.3.attn.wq.weight") && bit_equal_f32(v_ref, v),
              "bf16_deferred_evaluated_stream_weight_not_dropped_0_ulp");
    }

    // 4. Mixed-precision checkpoint (INT8 convrot + dense BF16 in same block) routes cleanly.
    {
        DitConfig mc = make_synth_dit_cfg();
        mc.num_layers = 3;
        auto mixed_raw = build_krea2_single_file(mc, "model.diffusion_model.", mx::bfloat16, mx::bfloat16, false, 7400);
        uint32_t mseed = 7450;
        const std::string qprefix = "model.diffusion_model.blocks.2.attn.wq";
        mixed_raw.erase(qprefix + ".weight");
        add_int8_convrot(mixed_raw, qprefix, mc.num_heads * mc.head_dim, mc.hidden_size, mseed);
        const auto mixed_path = dir / "dit_mixed.safetensors";
        mx::save_safetensors(mixed_path.string(), mixed_raw);

        std::unordered_map<std::string, Array> mlora;
        add_pair(mlora, "blocks.2.attn.wq", mc.num_heads * mc.head_dim, mc.hidden_size, 4, 4.0f);
        add_pair(mlora, "blocks.2.mlp.down", mc.hidden_size, mc.ffn_size, 4, 6.0f);

        DitConfig c_ref = mc;
        Weights w_ref = load_krea2_dit_weights(mixed_path, c_ref);
        LoraBypassMap bp_ref;
        apply_lora_tensors(w_ref, mlora, 0.5f, &bp_ref, nullptr);
        const auto tm_ref = compute_timestep_mod(w_ref, sigmas[0], c_ref, &bp_ref);
        mx::eval(tm_ref.temb, tm_ref.temb_mod);
        const Array v_ref = dit_forward_with_mod(w_ref, lat0, cond_txt, rope, tm_ref, c_ref, &bp_ref);

        DitConfig c_def = mc;
        Weights w_def = load_krea2_dit_weights(mixed_path, c_def);
        LoraBypassMap bp_def;
        DeferredDenseLoraMap def_map;
        apply_lora_tensors(w_def, mlora, 0.5f, &bp_def, &def_map);
        check(bp_def.contains("blocks.2.attn.wq") && !bp_def.contains("blocks.2.mlp.down") &&
                  def_map.contains("blocks.2.mlp.down") && !def_map.contains("blocks.2.attn.wq"),
              "bf16_deferred_mixed_precision_routing");

        // Mixed-precision budget must account for quantized bypass_loras factor bytes.
        size_t m_total = 0;
        for (const auto& [k, v] : w_def.tensors) {
            (void)k;
            m_total += v.nbytes();
        }
        const auto& m_def_e = def_map.at("blocks.2.mlp.down")[0];
        const size_t m_def_bytes = m_def_e.down.nbytes() + m_def_e.up.nbytes();
        const auto& m_b2_down = w_def.get("blocks.2.mlp.down.weight");
        const size_t m_scratch = m_def_e.down.size() * 4u + m_def_e.up.size() * 4u +
            3u * m_b2_down.size() * 4u + m_b2_down.nbytes();
        const size_t m_act = dit_activation_bytes(16, c_def);
        // Exact budget for all-resident (r=3) WITHOUT bypass_loras; adding bypass_loras
        // pushes total over budget and tightens r to < 3.
        const size_t m_budget_no_bp = m_total + m_def_bytes + std::max(m_scratch, m_act);
        check(dit_resident_layers(w_def, c_def, m_act, m_budget_no_bp, &def_map, nullptr) == c_def.num_layers &&
                  dit_resident_layers(w_def, c_def, m_act, m_budget_no_bp, &def_map, &bp_def) < c_def.num_layers,
              "bf16_deferred_mixed_precision_budget_counts_bypass_loras");

        const auto tm_def = compute_timestep_mod(w_def, sigmas[0], c_def, &bp_def);
        mx::eval(tm_def.temb, tm_def.temb_mod);
        const auto stream = split_streamed_layers(w_def, c_def, 1, &def_map);
        const Array v_def = dit_forward_with_mod(w_def, lat0, cond_txt, rope, tm_def, c_def, &bp_def, &stream);
        check(bit_equal_f32(v_ref, v_def), "bf16_deferred_mixed_precision_stream_0_ulp");
    }

    std::filesystem::remove_all(dir);
}

void test_krea2_bf16_lora_deferred_stepped_run_e2e_0_ulp() {
    const auto dir = std::filesystem::temp_directory_path() /
        ("vf_krea2_bf16_lora_e2e_" + std::to_string(static_cast<long>(getpid())));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir / "te");

    const int te_h = 256;
    const int te_layers = 35;
    uint32_t seed = 7600;
    {
        std::ofstream cfg(dir / "te" / "config.json");
        cfg << R"({"text_config": {"num_hidden_layers": 36, "hidden_size": 256, "intermediate_size": 256, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128, "rope_theta": 5000000, "rms_norm_eps": 1e-6, "rope_scaling": {"mrope_section": [24, 20, 20]}}})";
    }
    {
        std::unordered_map<std::string, Array> qmap;
        const std::string r = "model.language_model.";
        add_int8_convrot(qmap, r + "embed_tokens", 16, te_h, seed);
        for (int i = 0; i < te_layers; ++i) {
            const std::string l = r + "layers." + std::to_string(i);
            qmap.emplace(l + ".input_layernorm.weight", 1.0f + synth_typed({te_h}, seed, mx::bfloat16, 0.02f));
            add_int8_convrot(qmap, l + ".self_attn.q_proj", 256, te_h, seed);
            add_int8_convrot(qmap, l + ".self_attn.k_proj", 128, te_h, seed);
            add_int8_convrot(qmap, l + ".self_attn.v_proj", 128, te_h, seed);
            add_int8_convrot(qmap, l + ".self_attn.o_proj", te_h, 256, seed);
            qmap.emplace(l + ".self_attn.q_norm.weight", 1.0f + synth_typed({128}, seed, mx::bfloat16, 0.02f));
            qmap.emplace(l + ".self_attn.k_norm.weight", 1.0f + synth_typed({128}, seed, mx::bfloat16, 0.02f));
            qmap.emplace(l + ".post_attention_layernorm.weight", 1.0f + synth_typed({te_h}, seed, mx::bfloat16, 0.02f));
            add_int8_convrot(qmap, l + ".mlp.gate_proj", 256, te_h, seed);
            add_int8_convrot(qmap, l + ".mlp.up_proj", 256, te_h, seed);
            add_int8_convrot(qmap, l + ".mlp.down_proj", te_h, 256, seed);
        }
        mx::save_safetensors((dir / "te" / "model.safetensors").string(), qmap);
    }

    DitConfig dcfg = make_synth_dit_cfg();
    dcfg.num_layers = 4;
    const auto dit_path = dir / "dit_bf16.safetensors";
    mx::save_safetensors(
        dit_path.string(),
        build_krea2_single_file(dcfg, "model.diffusion_model.", mx::bfloat16, mx::bfloat16, false, 7700));
    const auto vae_path = dir / "vae.safetensors";
    build_minimal_qwen16_vae(vae_path, 7800);

    const auto lora_a = dir / "lora_a.safetensors";
    {
        std::unordered_map<std::string, Array> m;
        m.emplace("diffusion_model.blocks.0.attn.wq.lora_down.weight", synth_typed({4, dcfg.hidden_size}, seed, mx::bfloat16, 0.05f));
        m.emplace("diffusion_model.blocks.0.attn.wq.lora_up.weight", synth_typed({dcfg.hidden_size, 4}, seed, mx::bfloat16, 0.05f));
        m.emplace("diffusion_model.blocks.2.attn.wq.lora_down.weight", synth_typed({4, dcfg.hidden_size}, seed, mx::bfloat16, 0.05f));
        m.emplace("diffusion_model.blocks.2.attn.wq.lora_up.weight", synth_typed({dcfg.hidden_size, 4}, seed, mx::bfloat16, 0.05f));
        m.emplace("diffusion_model.blocks.2.attn.wq.alpha", Array(6.0f, mx::float32));
        m.emplace("diffusion_model.blocks.2.attn.wq.diff_b", synth_typed({dcfg.hidden_size}, seed, mx::bfloat16, 0.01f));
        m.emplace("diffusion_model.blocks.3.mlp.down.lora_down.weight", synth_typed({4, dcfg.ffn_size}, seed, mx::bfloat16, 0.05f));
        m.emplace("diffusion_model.blocks.3.mlp.down.lora_up.weight", synth_typed({dcfg.hidden_size, 4}, seed, mx::bfloat16, 0.05f));
        m.emplace("diffusion_model.first.diff_b", synth_typed({dcfg.hidden_size}, seed, mx::bfloat16, 0.01f));
        mx::save_safetensors(lora_a.string(), m);
    }
    const auto lora_b = dir / "lora_b.safetensors";
    {
        std::unordered_map<std::string, Array> m;
        m.emplace("diffusion_model.blocks.2.attn.wq.lora_down.weight", synth_typed({4, dcfg.hidden_size}, seed, mx::bfloat16, 0.05f));
        m.emplace("diffusion_model.blocks.2.attn.wq.lora_up.weight", synth_typed({dcfg.hidden_size, 4}, seed, mx::bfloat16, 0.05f));
        m.emplace("diffusion_model.blocks.2.attn.wq.alpha", Array(2.0f, mx::float32));
        mx::save_safetensors(lora_b.string(), m);
    }

    const std::string te_str = (dir / "te").string();
    const std::string dit_str = dit_path.string();
    const std::string vae_str = vae_path.string();
    const std::string la_str = lora_a.string();
    const std::string lb_str = lora_b.string();
    const std::vector<uint32_t> pos_ids = {1, 2, 3, 4, 5, 6};
    const std::vector<uint32_t> neg_ids = {1, 2, 5, 6};
    const float sigmas[3] = {1.0f, 0.5f, 0.0f};
    const VfKrea2Lora loras[2] = {{la_str.c_str(), 0.75f}, {lb_str.c_str(), -0.4f}};

    auto run_with_resident = [&](int resident) {
        const std::string res_str = std::to_string(resident);
        ScopedEnvVar env("VESPERFORGE_KREA2_RESIDENT_LAYERS", res_str.c_str());
        VfKrea2Request req{};
        req.text_encoder = te_str.c_str();
        req.transformer = dit_str.c_str();
        req.vae = vae_str.c_str();
        req.pos_ids = pos_ids.data();
        req.pos_ids_len = pos_ids.size();
        req.pos_prefix_drop = 2;
        req.neg_ids = neg_ids.data();
        req.neg_ids_len = neg_ids.size();
        req.neg_prefix_drop = 2;
        req.sigmas = sigmas;
        req.sigmas_len = 3;
        req.loras = loras;
        req.loras_len = 2;
        req.width = 32;
        req.height = 32;
        req.steps = 2;
        req.krea_guidance_scale = 2.5f;
        req.seed = 99;

        VfKrea2Run* run = nullptr;
        char err[512] = {};
        check(vf_krea2_run_new(&req, &run, err, sizeof(err)) == 0 && run != nullptr,
              ("bf16_e2e_r" + std::to_string(resident) + "_run_new").c_str());
        VfKrea2RunStep step{};
        VfKrea2Receipt receipt{};
        while (!step.done) {
            if (vf_krea2_run_step(run, &step, &receipt, err, sizeof(err)) != 0) {
                check(false, ("bf16_e2e_r" + std::to_string(resident) + "_step").c_str());
                break;
            }
        }
        check(receipt.resident_dit_layers == resident,
              ("bf16_e2e_r" + std::to_string(resident) + "_receipt_resident").c_str());
        size_t len = 0;
        uint32_t out_w = 0, out_h = 0;
        VfKrea2RunStep take_step{};
        check(vf_krea2_run_take_rgb8(run, nullptr, 0, &len, &out_w, &out_h, &take_step, err, sizeof(err)) == 0,
              ("bf16_e2e_r" + std::to_string(resident) + "_rgb8_query").c_str());
        std::vector<uint8_t> rgb(len, 0);
        check(vf_krea2_run_take_rgb8(run, rgb.data(), rgb.size(), &len, &out_w, &out_h, &take_step, err, sizeof(err)) == 0,
              ("bf16_e2e_r" + std::to_string(resident) + "_rgb8_copy").c_str());
        vf_krea2_run_free(run);
        return rgb;
    };

    const auto rgb_r4 = run_with_resident(4);
    const auto rgb_r1 = run_with_resident(1);
    const auto rgb_r0 = run_with_resident(0);
    check(!rgb_r4.empty() && rgb_r4 == rgb_r1, "bf16_e2e_r1_vs_r4_0_ulp_rgb8");
    check(!rgb_r4.empty() && rgb_r4 == rgb_r0, "bf16_e2e_r0_vs_r4_0_ulp_rgb8");
    std::filesystem::remove_all(dir);
}

void test_krea2_bf16_lora_deferred_negative_guards() {
    DitConfig cfg = make_synth_dit_cfg();
    cfg.num_layers = 3;
    const auto dir = std::filesystem::temp_directory_path() /
        ("vf_krea2_bf16_lora_neg_" + std::to_string(static_cast<long>(getpid())));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto dit_path = dir / "dit_bf16.safetensors";
    mx::save_safetensors(
        dit_path.string(),
        build_krea2_single_file(cfg, "model.diffusion_model.", mx::bfloat16, mx::bfloat16, false, 7900));

    auto expect_throws = [&](const char* label, auto&& fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::exception& ex) {
            threw = std::strlen(ex.what()) > 0;
        }
        check(threw, label);
    };

    uint32_t seed = 7950;
    const int q_out = cfg.num_heads * cfg.head_dim;
    const vf::image_proj::LoraBypass dummy(
        synth_typed({4, cfg.hidden_size}, seed, mx::bfloat16, 0.05f),
        synth_typed({q_out, 4}, seed, mx::bfloat16, 0.05f),
        1.0f);

    // 1. Out-of-range block layer in deferred_dense
    expect_throws("bf16_deferred_guard_oob_layer", [&]() {
        DitConfig c = cfg;
        Weights w = load_krea2_dit_weights(dit_path, c);
        DeferredDenseLoraMap bad;
        bad["blocks.99.attn.wq"].push_back(dummy);
        (void)split_streamed_layers(w, c, 1, &bad);
    });

    // 2. Non-block prefix in deferred_dense
    expect_throws("bf16_deferred_guard_non_block_prefix", [&]() {
        DitConfig c = cfg;
        Weights w = load_krea2_dit_weights(dit_path, c);
        DeferredDenseLoraMap bad;
        bad["first"].push_back(dummy);
        (void)split_streamed_layers(w, c, 1, &bad);
    });

    // 3. Missing base weight in deferred_dense
    expect_throws("bf16_deferred_guard_missing_base_in_split", [&]() {
        DitConfig c = cfg;
        Weights w = load_krea2_dit_weights(dit_path, c);
        DeferredDenseLoraMap bad;
        bad["blocks.1.attn.missing"].push_back(dummy);
        (void)split_streamed_layers(w, c, 1, &bad);
    });

    // 4. Missing base weight in apply_lora_tensors with deferred_dense_out
    expect_throws("bf16_deferred_guard_missing_base_in_apply", [&]() {
        DitConfig c = cfg;
        Weights w = load_krea2_dit_weights(dit_path, c);
        DeferredDenseLoraMap def;
        std::unordered_map<std::string, Array> bad = {
            {"diffusion_model.blocks.9.attn.wq.lora_down.weight", dummy.down},
            {"diffusion_model.blocks.9.attn.wq.lora_up.weight", dummy.up},
        };
        apply_lora_tensors(w, bad, 1.0f, nullptr, &def);
    });

    // 5. Incomplete down/up pair in apply_lora_tensors with deferred_dense_out
    expect_throws("bf16_deferred_guard_incomplete_pair", [&]() {
        DitConfig c = cfg;
        Weights w = load_krea2_dit_weights(dit_path, c);
        DeferredDenseLoraMap def;
        std::unordered_map<std::string, Array> bad = {
            {"diffusion_model.blocks.1.attn.wq.lora_down.weight", dummy.down},
        };
        apply_lora_tensors(w, bad, 1.0f, nullptr, &def);
    });

    // 6. Shape mismatch in apply_lora_tensors with deferred_dense_out
    expect_throws("bf16_deferred_guard_shape_mismatch", [&]() {
        DitConfig c = cfg;
        Weights w = load_krea2_dit_weights(dit_path, c);
        DeferredDenseLoraMap def;
        std::unordered_map<std::string, Array> bad = {
            {"diffusion_model.blocks.1.attn.wq.lora_down.weight", synth_typed({4, cfg.hidden_size + 8}, seed, mx::bfloat16)},
            {"diffusion_model.blocks.1.attn.wq.lora_up.weight", dummy.up},
        };
        apply_lora_tensors(w, bad, 1.0f, nullptr, &def);
    });

    // 7. block_dense_loras.size() != cfg.num_layers in dit_forward_with_mod
    expect_throws("bf16_deferred_guard_stream_lora_size_mismatch", [&]() {
        DitConfig c = cfg;
        Weights w = load_krea2_dit_weights(dit_path, c);
        auto stream = split_streamed_layers(w, c, 1);
        stream.block_dense_loras.resize(1); // non-empty != num_layers (3)
        const Array lat = synth_f32({1, 16, 4, 6}, seed, 0.2f);
        const Array txt = synth_typed({4, c.hidden_size}, seed, mx::bfloat16, 0.2f);
        const auto rope = build_3d_interleaved_rope(2, 3, c);
        const auto tm = compute_timestep_mod(w, 0.5f, c);
        mx::eval(tm.temb, tm.temb_mod);
        (void)dit_forward_with_mod(w, lat, txt, rope, tm, c, nullptr, &stream);
    });

    std::filesystem::remove_all(dir);
}

void test_krea2_streamed_shared_block_cfg_0_ulp_and_halving() {
    DitConfig cfg = make_synth_dit_cfg();
    cfg.num_layers = 4;
    const auto dir = std::filesystem::temp_directory_path() /
        ("vf_krea2_shared_block_" + std::to_string(static_cast<long>(getpid())));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    struct Variant {
        const char* name;
        bool quantize_blocks;
        bool with_deferred_lora;
        uint32_t seed;
    };
    const Variant variants[] = {
        {"bf16", false, false, 7100},
        {"i8_convrot", true, false, 7200},
        {"bf16_deferred_lora", false, true, 7300},
    };

    uint32_t seed = 7400;
    const Array cond_txt = synth_typed({7, cfg.hidden_size}, seed, mx::bfloat16, 0.2f);
    const Array uncond_txt = synth_typed({3, cfg.hidden_size}, seed, mx::bfloat16, 0.2f);
    const Array lat = synth_f32({1, 16, 4, 6}, seed, 0.3f);
    const auto rope = build_3d_interleaved_rope(2, 3, cfg);

    std::unordered_map<std::string, Array> lora;
    for (const char* target : {"blocks.0.attn.wq", "blocks.2.mlp.up", "blocks.3.mlp.down"}) {
        const std::string t(target);
        const bool down = t.ends_with("mlp.down");
        const int in = down ? cfg.ffn_size : cfg.hidden_size;
        const int out = t.ends_with("attn.wq") ? cfg.num_heads * cfg.head_dim : cfg.hidden_size;
        lora.emplace("diffusion_model." + t + ".lora_down.weight", synth_typed({4, in}, seed, mx::bfloat16));
        lora.emplace("diffusion_model." + t + ".lora_up.weight", synth_typed({out, 4}, seed, mx::bfloat16));
    }

    for (const auto& v : variants) {
        const auto raw = build_krea2_single_file(
            cfg, "model.diffusion_model.", mx::bfloat16, mx::bfloat16, v.quantize_blocks, v.seed);
        const auto dit_path = dir / (std::string("dit_") + v.name + ".safetensors");
        mx::save_safetensors(dit_path.string(), raw);

        for (const int resident : {0, cfg.num_layers / 2}) {
            DitConfig c = cfg;
            Weights w = load_krea2_dit_weights(dit_path, c);
            LoraBypassMap bypass;
            DeferredDenseLoraMap deferred;
            if (v.with_deferred_lora) {
                apply_lora_tensors(w, lora, 0.65f, &bypass, &deferred);
            }
            const auto tm = compute_timestep_mod(w, 0.7f, c, &bypass);
            mx::eval(tm.temb, tm.temb_mod);
            unload_timestep_mlp(w, &bypass);
            auto stream = split_streamed_layers(
                w, c, resident, v.with_deferred_lora ? &deferred : nullptr);

            const uint64_t expected_streamed = static_cast<uint64_t>(c.num_layers - resident);
            Array pc_off(0.0f), pu_off(0.0f);
            uint64_t mat_off = 0;
            {
                ScopedEnvVar off("VESPERFORGE_KREA2_STREAM_SHARED_BLOCK", "0");
                const uint64_t before = krea2_stream_block_materialization_count();
                std::tie(pc_off, pu_off) = dit_forward_pair(
                    w, lat, cond_txt, uncond_txt, rope, tm, c, &bypass, &stream);
                mx::eval(pc_off, pu_off);
                mat_off = krea2_stream_block_materialization_count() - before;
            }

            Array pc_on(0.0f), pu_on(0.0f);
            uint64_t mat_on = 0;
            {
                ScopedEnvVar on("VESPERFORGE_KREA2_STREAM_SHARED_BLOCK", "1");
                const uint64_t before = krea2_stream_block_materialization_count();
                std::tie(pc_on, pu_on) = dit_forward_pair(
                    w, lat, cond_txt, uncond_txt, rope, tm, c, &bypass, &stream);
                mx::eval(pc_on, pu_on);
                mat_on = krea2_stream_block_materialization_count() - before;
            }

            bool sources_unevaluated = true;
            for (const auto& layer : stream.sources) {
                for (const auto& [key, source] : layer) {
                    (void)key;
                    sources_unevaluated = sources_unevaluated && !source.is_available();
                }
            }

            const bool exact =
                max_abs_diff_f32(pc_on, pc_off) == 0.0f &&
                max_abs_diff_f32(pu_on, pu_off) == 0.0f &&
                bit_equal_f32(pc_on, pc_off) &&
                bit_equal_f32(pu_on, pu_off);
            const bool halved =
                mat_off == 2ULL * expected_streamed &&
                mat_on == expected_streamed;
            const std::string label = std::string("krea2_stream_shared_block_") + v.name +
                "_r" + std::to_string(resident) + "_0_ulp_and_halved";
            check(exact && halved && sources_unevaluated, label.c_str());
        }
    }

    std::filesystem::remove_all(dir);
}

} // namespace

int main() {
    // Disable M5 NAX TF32 before GPU init so cross-shape compact-vs-padded FP32
    // algebraic parity tests verify true 24-bit IEEE-754 equivalence (<= 1e-5).
    setenv("MLX_ENABLE_TF32", "0", 1);
    mx::set_default_device(mx::Device::gpu);
    test_qwen3vl_preset_and_config_json();
    test_diffusers_vs_single_file_0_ulp();
    test_compact_vs_padded_masked_vlm_textfusion_dit_0_ulp();
    test_hoisted_vs_inloop_textfusion_0_ulp();
    test_cfg_offset_and_paired_0_ulp();
    test_streamed_blocks_and_unloaded_timestep_mlp_0_ulp();
    test_krea2_fused_quant_vs_unfused_0_ulp();
    test_krea2_fused_qk_norm_rope_0_ulp();
    test_krea2_fused_activations_0_ulp();
    test_krea2_quantized_dit_pipe_stage_0_ulp_and_peak();
    test_krea2_bf16_rms_adaln_cast_and_pipe_stage_0_ulp_and_peak();
    test_krea2_gated_residual_rms_adaln_0ulp_and_guards();
    test_krea2_attn_sig_gate_0ulp_and_guards();
    test_krea2_sig_gate_rot_quant_and_step_mod_6d_0ulp_and_guards();
    test_krea2_h256_nr8_and_sdpa_guards_0ulp();
    test_symmetric_patchify_rope_modulation_and_final_raw_temb();
    test_three_lora_dialects_and_7_diff_b_bf16_and_i8();
    test_vf_krea2_generate_e2e_and_isfinite_fail_closed();
    test_vf_krea2_run_stepped_parity_and_cancel();
    krea2_cooperative_warm_dit_is_bit_exact_with_sync_path();
    test_krea2_inject_host_tensors_fp8_nested_prefix_zero_unevaluated();
    test_krea2_real_f8_e4m3_safetensors_e2e_and_lora_bypass();
    test_krea2_resident_budget_and_headroom();
    test_krea2_real_mxfp4_safetensors_e2e_and_lora_bypass();
    test_krea2_real_nvfp4_safetensors_e2e_stream_and_lora_bypass();
    test_krea2_bf16_lora_deferred_streaming_0_ulp();
    test_krea2_bf16_lora_deferred_stepped_run_e2e_0_ulp();
    test_krea2_bf16_lora_deferred_negative_guards();
    test_krea2_streamed_shared_block_cfg_0_ulp_and_halving();

    mx::synchronize();
    const size_t peak_bytes = mx::get_peak_memory();
    std::printf("Peak MLX memory: %.2f MiB\n", static_cast<double>(peak_bytes) / (1024.0 * 1024.0));
    if (failures != 0) {
        std::printf("FAILED %d checks\n", failures);
        return 1;
    }
    std::printf("ALL CHECKS PASSED\n");
    return 0;
}
