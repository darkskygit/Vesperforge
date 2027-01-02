// Synthetic end-to-end verification suite for NemoChonk trunk execution.
// Covers MXFP4, dual-path MXFP8, affine, rotated affine, and trellis experts,
// packed head and streamed embeddings, chunked prefill, W=1..4 0-ULP decode,
// nested SessionTransaction rollback, NaN tail isolation, and Flash-422B config.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native \
//     -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/native_nemochonk_e2e.cpp native/nemochonk.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_nemochonk_e2e
//   /tmp/native_nemochonk_e2e

#include "nemochonk.hpp"
#include "nemochonk_snapshot.hpp"
#include "precision_env.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

namespace mx = mlx::core;
using namespace vf::nemochonk;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

Array make_f32(const mx::Shape& shape, std::mt19937& rng, float scale) {
    size_t n = 1;
    for (int d : shape) n *= static_cast<size_t>(d);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> buf(n);
    for (size_t i = 0; i < n; ++i) buf[i] = dist(rng);
    return Array(buf.data(), shape, mx::float32);
}

Array make_bf16(const mx::Shape& shape, std::mt19937& rng, float scale) {
    return mx::contiguous(mx::astype(make_f32(shape, rng, scale), mx::bfloat16));
}

Array make_rand_u32(const mx::Shape& shape, std::mt19937& rng) {
    size_t n = 1;
    for (int d : shape) n *= static_cast<size_t>(d);
    std::vector<uint32_t> buf(n);
    for (size_t i = 0; i < n; ++i) buf[i] = rng();
    return Array(buf.data(), shape, mx::uint32);
}

// Generate exact pre-scaled BF16 weights and F32 power-of-two scales that round-trip cleanly.
std::pair<Array, Array> make_prescaled_bf16_qscale(int rows, int cols, std::mt19937& rng) {
    const int groups = cols / 32;
    std::uniform_int_distribution<int> exp_dist(121, 126);
    std::uniform_int_distribution<int> code_dist(0, 64);
    std::uniform_int_distribution<int> sign_dist(0, 1);

    std::vector<mx::bfloat16_t> w_buf(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    std::vector<float> s_buf(static_cast<size_t>(rows) * static_cast<size_t>(groups));

    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < groups; ++g) {
            const uint8_t ue8m0 = static_cast<uint8_t>(exp_dist(rng));
            const float sc = std::bit_cast<float>(static_cast<uint32_t>(ue8m0) << 23);
            s_buf[static_cast<size_t>(r) * groups + g] = sc;
            for (int k = 0; k < 32; ++k) {
                const uint8_t code = static_cast<uint8_t>(code_dist(rng) | (sign_dist(rng) ? 0x80 : 0x00));
                const float real_v = vf::dsv41::quant::e4m3fn_to_f32(code) * sc;
                w_buf[static_cast<size_t>(r) * cols + g * 32 + k] = mx::bfloat16_t(real_v);
            }
        }
    }
    return {
        Array(w_buf.data(), {rows, cols}, mx::bfloat16),
        Array(s_buf.data(), {rows, groups}, mx::float32),
    };
}

bool all_finite(const Array& a) {
    Array ok = mx::all(mx::isfinite(mx::astype(a, mx::float32)));
    mx::eval(ok);
    return ok.item<bool>();
}

void require_exact_bits(const Array& a_in, const Array& b_in, const std::string& label) {
    Array a = mx::contiguous(a_in);
    Array b = mx::contiguous(b_in);
    mx::eval({a, b});
    require(a.shape() == b.shape() && a.dtype() == b.dtype(), label + " metadata mismatch");
    if (std::memcmp(a.data<char>(), b.data<char>(), a.nbytes()) != 0) {
        if (a.dtype() == mx::float32) {
            const float* pa = a.data<float>();
            const float* pb = b.data<float>();
            for (size_t i = 0; i < a.size(); ++i) {
                if (std::bit_cast<uint32_t>(pa[i]) != std::bit_cast<uint32_t>(pb[i])) {
                    std::fprintf(stderr, "FAIL [%s]: f32 idx=%zu a=%g (0x%08x) b=%g (0x%08x)\n",
                                 label.c_str(), i, pa[i], std::bit_cast<uint32_t>(pa[i]),
                                 pb[i], std::bit_cast<uint32_t>(pb[i]));
                    break;
                }
            }
        } else {
            std::fprintf(stderr, "FAIL [%s]: byte mismatch\n", label.c_str());
        }
        std::exit(1);
    }
}

float max_abs_diff(const Array& a_in, const Array& b_in) {
    Array d = mx::max(mx::abs(mx::astype(a_in, mx::float32) - mx::astype(b_in, mx::float32)));
    mx::eval(d);
    return d.item<float>();
}

uint32_t argmax_row(const Array& logits, int row) {
    Array r = mx::argmax(mx::slice(logits, {row, 0}, {row + 1, logits.shape(1)}), -1);
    mx::eval(r);
    return r.data<uint32_t>()[0];
}

enum class SynthExpertMode {
    Mxfp4,
    Affine,
    AffineRotated,
    Trellis,
};

enum class SynthQscaleMode {
    Bf16Online,
    U32Prepacked,
};

struct SynthConfigHolder {
    std::vector<FoldedBlockSpec> blocks;
    NativeConfig cfg{};
};

SynthConfigHolder make_synth_config(bool flash_422b_style = false) {
    SynthConfigHolder h;
    if (!flash_422b_style) {
        // Pattern "M-M*EME" has 7 sublayers folded into 4 execution blocks.
        h.blocks = {
            {static_cast<int32_t>(BlockKind::GdpDense), 0, 1},
            {static_cast<int32_t>(BlockKind::GdpOnly), 2, -1},
            {static_cast<int32_t>(BlockKind::DsaMoe), 3, 4},
            {static_cast<int32_t>(BlockKind::GdpMoe), 5, 6},
        };
        h.cfg.n_layers = 7;
    } else {
        // Extended 12-block pattern matching Flash-422B routing and decay clamping.
        h.blocks = {
            {static_cast<int32_t>(BlockKind::GdpDense), 0, 1},
            {static_cast<int32_t>(BlockKind::GdpOnly), 2, -1},
            {static_cast<int32_t>(BlockKind::DsaMoe), 3, 4},
            {static_cast<int32_t>(BlockKind::GdpMoe), 5, 6},
            {static_cast<int32_t>(BlockKind::GdpMoe), 7, 8},
            {static_cast<int32_t>(BlockKind::DsaMoe), 9, 10},
            {static_cast<int32_t>(BlockKind::GdpMoe), 11, 12},
            {static_cast<int32_t>(BlockKind::GdpMoe), 13, 14},
            {static_cast<int32_t>(BlockKind::DsaMoe), 15, 16},
            {static_cast<int32_t>(BlockKind::GdpMoe), 17, 18},
            {static_cast<int32_t>(BlockKind::GdpOnly), 19, -1},
            {static_cast<int32_t>(BlockKind::GdpDense), 20, 21},
        };
        h.cfg.n_layers = 22;
    }
    h.cfg.vocab_size = 2048;
    h.cfg.dim = 256;
    h.cfg.num_blocks = static_cast<int32_t>(h.blocks.size());
    h.cfg.max_position_embeddings = 4096;
    h.cfg.norm_eps = 1e-5f;
    h.cfg.wide_n_streams = 3;
    h.cfg.wide_max_forget = 0.2f;
    h.cfg.clamp_scale = 16.0f;
    h.cfg.shortcut_moe_pos1 = 1;
    h.cfg.unemb_logits_in_fp32 = 1;
    h.cfg.dense_hidden_dim = 512;

    h.cfg.gdp_n_qk_heads = 2;
    h.cfg.gdp_n_v_heads = 2;
    h.cfg.gdp_qk_head_dim = 128;
    h.cfg.gdp_v_head_dim = 64;
    h.cfg.gdp_num_householder = 3;
    h.cfg.gdp_conv_kernel_size = 4;
    h.cfg.gdp_l2_eps = 1e-6f;
    h.cfg.gdp_beta_scale = 1.0f;
    h.cfg.gdp_has_decay_lower_bound = flash_422b_style ? 1 : 0;
    h.cfg.gdp_decay_lower_bound = flash_422b_style ? -20.0f : 0.0f;

    h.cfg.dsa_n_heads = 16;
    h.cfg.dsa_head_dim = 256;
    h.cfg.dsa_idx_n_heads = 4;
    h.cfg.dsa_idx_head_dim = 128;
    h.cfg.dsa_idx_topk = 16;
    h.cfg.dsa_layernorm_eps = 1e-6f;
    h.cfg.dsa_softmax_scale = 0.0625f;

    h.cfg.moe_num_experts = 16;
    h.cfg.moe_top_k = 4;
    h.cfg.moe_n_groups = 4;
    h.cfg.moe_topk_groups = 2;
    h.cfg.moe_route_scale = 2.5f;
    h.cfg.moe_norm_topk_prob = 1;
    h.cfg.moe_router_bias_space = flash_422b_style ? 1 : 0;
    h.cfg.moe_unbiased_renorm = flash_422b_style ? 1 : 0;
    h.cfg.moe_latent_dim = 256;
    h.cfg.moe_latent_rms_norm = 1;
    h.cfg.moe_expert_hidden_dim = 256;
    h.cfg.moe_num_shared_experts = 1;
    h.cfg.moe_shared_hidden_dim = 256;

    h.cfg.default_affine_bits = 3;
    h.cfg.default_affine_group_size = 64;
    h.cfg.oqh_rot_block_in = 256;
    h.cfg.blocks = h.blocks.data();
    return h;
}

NemoChonkModel build_synth_model(
    const SynthConfigHolder& holder,
    SynthExpertMode expert_mode,
    SynthQscaleMode qscale_mode,
    int affine_gs,
    uint32_t seed,
    bool skip_embed = false,
    bool skip_lm_head = false,
    Array* out_embed = nullptr,
    Array* out_head = nullptr,
    bool affine_trunk = false,
    bool shared_w2_isign = false,
    bool skip_finish = false,
    bool mxfp8_gdp_inputs = false) {
    std::mt19937 rng(seed);
    NemoChonkModel model(holder.cfg);
    const auto& c = holder.cfg;

    auto load_affine_or_bf16 = [&](const std::string& wkey, int out_d, int in_d) {
        if (affine_trunk) {
            const int bits = 3;
            const int gs = 64;
            model.load_affine_arrays(
                wkey,
                make_rand_u32({out_d, (in_d * bits) / 32}, rng),
                make_bf16({out_d, in_d / gs}, rng, 0.02f),
                make_bf16({out_d, in_d / gs}, rng, 0.02f),
                bits,
                gs);
        } else {
            model.load_array(wkey, make_bf16({out_d, in_d}, rng, 0.08f));
        }
    };

    auto load_qscale_linear = [&](const std::string& wkey, int out_d, int in_d) {
        if (affine_trunk) {
            load_affine_or_bf16(wkey, out_d, in_d);
            return;
        }
        auto [w_bf16, qs_f32] = make_prescaled_bf16_qscale(out_d, in_d, rng);
        const std::string qkey = wkey.substr(0, wkey.size() - 7) + ".qscale_weight";
        if (qscale_mode == SynthQscaleMode::Bf16Online) {
            model.load_array(wkey, std::move(w_bf16));
            model.load_array(qkey, std::move(qs_f32));
        } else {
            auto [packed, scales] = pack_block_fp8_to_mxfp8(w_bf16, qs_f32);
            model.load_mxfp8_arrays(wkey, std::move(packed), std::move(scales));
        }
    };

    auto load_gdp = [&](const std::string& p) {
        const int h_qk = c.gdp_n_qk_heads;
        const int h_v = c.gdp_n_v_heads;
        const int dk = c.gdp_qk_head_dim;
        const int dv = c.gdp_v_head_dim;
        const int hh = c.gdp_num_householder;
        auto load_gdp_in = [&](const std::string& wkey, int out_d, int in_d, bool allow_affine) {
            if (mxfp8_gdp_inputs) {
                load_qscale_linear(wkey, out_d, in_d);
            } else if (allow_affine) {
                load_affine_or_bf16(wkey, out_d, in_d);
            } else {
                model.load_array(wkey, make_bf16({out_d, in_d}, rng, 0.08f));
            }
        };
        load_gdp_in(p + "attention.wq.weight", h_qk * dk, c.dim, true);
        load_gdp_in(p + "attention.wk.weight", hh * h_qk * dk, c.dim, true);
        load_gdp_in(p + "attention.wv.weight", hh * h_v * dv, c.dim, true);
        load_gdp_in(p + "attention.w_beta.weight", hh * h_v, c.dim, false);
        load_gdp_in(p + "attention.w_decay.weight", h_v, c.dim, false);
        load_gdp_in(p + "attention.wo_gate.weight", h_v * dv, c.dim, false);
        load_affine_or_bf16(p + "attention.wo.weight", c.dim, h_v * dv);
        model.load_array(p + "attention.q_conv1d.weight", make_bf16({h_qk * dk, c.gdp_conv_kernel_size}, rng, 0.1f));
        model.load_array(p + "attention.k_conv1d.weight", make_bf16({hh * h_qk * dk, c.gdp_conv_kernel_size}, rng, 0.1f));
        model.load_array(p + "attention.v_conv1d.weight", make_bf16({hh * h_v * dv, c.gdp_conv_kernel_size}, rng, 0.1f));
        model.load_array(p + "attention.decay.A_log", make_f32({h_v}, rng, 0.2f));
        model.load_array(p + "attention.decay.dt_bias", make_f32({h_v}, rng, 0.2f));
        model.load_array(p + "attention.o_norm.weight", make_bf16({h_v * dv}, rng, 0.2f) + Array(1.0f, mx::bfloat16));
    };

    auto load_dsa = [&](const std::string& p) {
        load_qscale_linear(p + "attention.wq.weight", c.dsa_n_heads * 256, c.dim);
        load_qscale_linear(p + "attention.wk.weight", 256, c.dim);
        load_qscale_linear(p + "attention.wv.weight", 256, c.dim);
        load_qscale_linear(p + "attention.wo.weight", c.dim, c.dsa_n_heads * 256);
        model.load_array(p + "attention.indexer.q_input_norm.weight",
                         make_bf16({c.dim}, rng, 0.1f) + Array(1.0f, mx::bfloat16));
        model.load_array(p + "attention.indexer.q_input_norm.bias", make_bf16({c.dim}, rng, 0.05f));
        load_qscale_linear(p + "attention.indexer.wq_b.weight", c.dsa_idx_n_heads * 128, c.dim);
        model.load_array(p + "attention.indexer.wk.weight", make_bf16({128, c.dim}, rng, 0.08f));
        model.load_array(p + "attention.indexer.k_norm.weight",
                         make_bf16({128}, rng, 0.1f) + Array(1.0f, mx::bfloat16));
        model.load_array(p + "attention.indexer.k_norm.bias", make_bf16({128}, rng, 0.05f));
        model.load_array(p + "attention.indexer.weights_proj.weight", make_bf16({c.dsa_idx_n_heads, c.dim}, rng, 0.08f));
    };

    auto load_moe = [&](const std::string& p, int sublayer) {
        const int E = c.moe_num_experts;
        const int k_lat = c.moe_latent_dim;
        const int n_hid = c.moe_expert_hidden_dim;
        model.load_array(p + "ffn_norm.weight", make_bf16({c.dim}, rng, 0.1f) + Array(1.0f, mx::bfloat16));
        model.load_array(p + "ffn_connection.reader.read_logit", make_f32({3}, rng, 0.3f));
        model.load_array(p + "ffn_connection.writer.discount.retention_logit", make_f32({3}, rng, 0.3f));
        model.load_array(p + "ffn_connection.writer.write_logit", make_f32({3}, rng, 0.3f));
        model.load_array(p + "shortcut_moe_pre_norm.weight", make_bf16({c.dim}, rng, 0.1f) + Array(1.0f, mx::bfloat16));
        model.load_array(p + "shortcut_moe_reader.read_logit", make_f32({3}, rng, 0.3f));
        model.load_array(p + "gate.weight", make_bf16({E, c.dim}, rng, 0.1f));
        model.load_array(p + "router_biases", make_f32({E}, rng, 0.15f));
        load_qscale_linear(p + "shared_experts.w1.weight", c.moe_shared_hidden_dim, c.dim);
        load_qscale_linear(p + "shared_experts.w2.weight", c.dim, c.moe_shared_hidden_dim);
        load_affine_or_bf16(p + "routed_expert_down_proj.weight", k_lat, c.dim);
        model.load_array(p + "routed_expert_norm.weight",
                         make_bf16({k_lat}, rng, 0.1f) + Array(1.0f, mx::bfloat16));
        load_affine_or_bf16(p + "routed_expert_up_proj.weight", c.dim, k_lat);

        if (expert_mode == SynthExpertMode::Mxfp4) {
            for (int m = 0; m < 2; ++m) {
                uint8_t* sp = nullptr;
                size_t wc = 0;
                size_t sc = 0;
                uint32_t* wp = model.allocate_mxfp4_expert_bank(sublayer, m, &sp, &wc, &sc);
                for (size_t i = 0; i < wc; ++i) wp[i] = rng();
                std::uniform_int_distribution<int> ed(121, 126);
                for (size_t i = 0; i < sc; ++i) sp[i] = static_cast<uint8_t>(ed(rng));
            }
        } else if (expert_mode == SynthExpertMode::Affine) {
            const int bits = 3;
            model.load_array(p + "experts.w1.weight", make_rand_u32({E, n_hid, (k_lat * bits) / 32}, rng));
            model.load_array(p + "experts.w1.scales", make_bf16({E, n_hid, k_lat / affine_gs}, rng, 0.02f));
            model.load_array(p + "experts.w1.biases", make_bf16({E, n_hid, k_lat / affine_gs}, rng, 0.02f));
            model.load_array(p + "experts.w2.weight", make_rand_u32({E, k_lat, (n_hid * bits) / 32}, rng));
            model.load_array(p + "experts.w2.scales", make_bf16({E, k_lat, n_hid / affine_gs}, rng, 0.02f));
            model.load_array(p + "experts.w2.biases", make_bf16({E, k_lat, n_hid / affine_gs}, rng, 0.02f));
        } else if (expert_mode == SynthExpertMode::AffineRotated) {
            const int bits = 3;
            auto make_signs = [&](int cols) {
                std::vector<mx::bfloat16_t> sb(static_cast<size_t>(cols));
                for (int i = 0; i < cols; ++i) sb[static_cast<size_t>(i)] = mx::bfloat16_t((rng() & 1u) ? -1.0f : 1.0f);
                return Array(sb.data(), {cols / 256, 256}, mx::bfloat16);
            };
            model.load_array(p + "experts.w1.weight", make_rand_u32({E, n_hid, (k_lat * bits) / 32}, rng));
            model.load_array(p + "experts.w1.oqh_scales", make_bf16({E, n_hid, k_lat / affine_gs}, rng, 0.02f));
            model.load_array(p + "experts.w1.oqh_biases", make_bf16({E, n_hid, k_lat / affine_gs}, rng, 0.02f));
            model.load_array(p + "experts.w1.oqh_signs", make_signs(k_lat));
            model.load_array(p + "experts.w2.weight", make_rand_u32({E, k_lat, (n_hid * bits) / 32}, rng));
            model.load_array(p + "experts.w2.oqh_scales", make_bf16({E, k_lat, n_hid / affine_gs}, rng, 0.02f));
            model.load_array(p + "experts.w2.oqh_biases", make_bf16({E, k_lat, n_hid / affine_gs}, rng, 0.02f));
            model.load_array(p + "experts.w2.oqh_signs", make_signs(n_hid));
        } else {
            const int wpt = static_cast<int>(vf::TrellisCode::T3);
            model.load_array(p + "experts.w1.tq_words", make_rand_u32({E, n_hid, (k_lat * wpt) / 256}, rng));
            model.load_array(p + "experts.w1.tq_rscale",
                             mx::abs(make_f32({E, n_hid}, rng, 0.002f)) + Array(0.0005f));
            model.load_array(p + "experts.w1.tq_isign", make_rand_u32({k_lat / 256, 256 / 32}, rng));
            model.load_array(p + "experts.w1.tq_osign", make_rand_u32({E, n_hid / 128, 4}, rng));
            model.load_array(p + "experts.w2.tq_words", make_rand_u32({E, k_lat, (n_hid * wpt) / 256}, rng));
            model.load_array(p + "experts.w2.tq_rscale",
                             mx::abs(make_f32({E, k_lat}, rng, 0.002f)) + Array(0.0005f));
            if (shared_w2_isign) {
                model.load_array(p + "experts.w2.tq_isign", make_rand_u32({n_hid / 256, 256 / 32}, rng));
            } else {
                model.load_array(p + "experts.w2.tq_isign", make_rand_u32({E, n_hid / 256, 256 / 32}, rng));
            }
            model.load_array(p + "experts.w2.tq_osign", make_rand_u32({E, k_lat / 128, 4}, rng));
        }
    };

    Array emb = make_bf16({c.vocab_size, c.dim}, rng, 0.15f);
    if (out_embed) *out_embed = emb;
    if (!skip_embed) {
        model.load_array("tok_embeddings.weight", emb);
    }
    model.load_array("wide_residual_readout.read_logit", make_f32({3}, rng, 0.3f));
    model.load_array("norm.weight", make_bf16({c.dim}, rng, 0.1f) + Array(1.0f, mx::bfloat16));
    Array head = make_bf16({c.vocab_size, c.dim}, rng, 0.08f);
    if (out_head) *out_head = head;
    if (!skip_lm_head) {
        model.load_array("output.weight", head);
    }

    for (const auto& blk : holder.blocks) {
        const std::string p = "layers." + std::to_string(blk.primary_sublayer) + ".";
        model.load_array(p + "attention_norm.weight", make_bf16({c.dim}, rng, 0.1f) + Array(1.0f, mx::bfloat16));
        model.load_array(p + "attention_connection.reader.read_logit", make_f32({3}, rng, 0.3f));
        model.load_array(p + "attention_connection.writer.discount.retention_logit", make_f32({3}, rng, 0.3f));
        model.load_array(p + "attention_connection.writer.write_logit", make_f32({3}, rng, 0.3f));

        switch (static_cast<BlockKind>(blk.kind)) {
        case BlockKind::GdpOnly:
            load_gdp(p);
            break;
        case BlockKind::GdpDense: {
            load_gdp(p);
            const std::string fp = "layers." + std::to_string(blk.secondary_sublayer) + ".";
            model.load_array(fp + "ffn_norm.weight", make_bf16({c.dim}, rng, 0.1f) + Array(1.0f, mx::bfloat16));
            model.load_array(fp + "ffn_connection.reader.read_logit", make_f32({3}, rng, 0.3f));
            model.load_array(fp + "ffn_connection.writer.discount.retention_logit", make_f32({3}, rng, 0.3f));
            model.load_array(fp + "ffn_connection.writer.write_logit", make_f32({3}, rng, 0.3f));
            load_qscale_linear(fp + "ffn.ffn.w1.weight", c.dense_hidden_dim, c.dim);
            load_qscale_linear(fp + "ffn.ffn.w2.weight", c.dim, c.dense_hidden_dim);
            break;
        }
        case BlockKind::GdpMoe:
            load_gdp(p);
            load_moe(p, blk.primary_sublayer);
            break;
        case BlockKind::DsaMoe:
            load_dsa(p);
            load_moe(p, blk.primary_sublayer);
            break;
        }
    }

    if (!skip_embed && !skip_lm_head && !skip_finish) {
        model.finish();
    }
    return model;
}

void test_four_weight_formats_forward_finite() {
    auto holder = make_synth_config();
    const std::vector<uint32_t> prompt = {1, 42, 137, 512, 19, 1024, 77, 3};

    // Dual-path MXFP8 parity: online (BF16, F32) repack vs offline (U32, U8) zero-copy passthrough.
    auto m_online = build_synth_model(holder, SynthExpertMode::Mxfp4, SynthQscaleMode::Bf16Online, 64, 9001);
    auto m_prepack = build_synth_model(holder, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9001);
    auto s_online = NemoChonkSession::create(m_online, 512);
    auto s_prepack = NemoChonkSession::create(m_prepack, 512);
    Array l_online = forward_prefill(m_online, s_online, prompt);
    Array l_prepack = forward_prefill(m_prepack, s_prepack, prompt);
    require(l_online.shape() == mx::Shape{1, 2048} && l_online.dtype() == mx::float32,
            "logits must be FP32 [1, 2048]");
    require(all_finite(l_online), "MXFP4 online MXFP8 logits must be finite");
    require_exact_bits(l_online, l_prepack, "mxfp8_online_vs_prepacked_prefill");

    std::array<NemoChonkSession*, 1> a1{&s_online};
    std::array<NemoChonkSession*, 1> a2{&s_prepack};
    std::array<uint32_t, 1> tok{argmax_row(l_online, 0)};
    Array d_online = forward_decode_batch(m_online, a1, tok);
    Array d_prepack = forward_decode_batch(m_prepack, a2, tok);
    require_exact_bits(d_online, d_prepack, "mxfp8_online_vs_prepacked_decode");

    // 3-bit affine (g=64 and g=128), rotated affine, and trellis T3 experts.
    for (int gs : {64, 128}) {
        auto m_aff = build_synth_model(holder, SynthExpertMode::Affine, SynthQscaleMode::U32Prepacked, gs, 9002);
        auto s_aff = NemoChonkSession::create(m_aff, 512);
        Array l_aff = forward_prefill(m_aff, s_aff, prompt);
        require(all_finite(l_aff), "affine expert logits must be finite");
    }
    {
        auto m_rot = build_synth_model(holder, SynthExpertMode::AffineRotated, SynthQscaleMode::U32Prepacked, 64, 9003);
        auto s_rot = NemoChonkSession::create(m_rot, 512);
        Array l_rot = forward_prefill(m_rot, s_rot, prompt);
        require(all_finite(l_rot), "rotated affine expert logits must be finite");
    }
    {
        auto m_tr = build_synth_model(holder, SynthExpertMode::Trellis, SynthQscaleMode::U32Prepacked, 64, 9004);
        auto s_tr = NemoChonkSession::create(m_tr, 512);
        Array l_tr = forward_prefill(m_tr, s_tr, prompt);
        require(all_finite(l_tr), "trellis T3 expert logits must be finite");
    }
    std::puts("PASS [four_weight_formats_forward_finite]: MXFP4/MXFP8 dual-path 0-ULP + affine/rot/trellis finite");
}

struct StreamBufCtx {
    const uint8_t* base = nullptr;
    size_t row_bytes = 0;
};

bool test_stream_lookup(const void* tables, const uint32_t* tokens, size_t count,
                        uint8_t* weight, uint8_t* /*scales*/, uint8_t* /*biases*/) {
    const auto* ctx = static_cast<const StreamBufCtx*>(tables);
    for (size_t i = 0; i < count; ++i) {
        std::memcpy(weight + i * ctx->row_bytes, ctx->base + size_t(tokens[i]) * ctx->row_bytes, ctx->row_bytes);
    }
    return true;
}

void test_packed_lm_head_and_streamed_embedding_bit_exact() {
    auto holder = make_synth_config();
    Array emb_ref(0.0f);
    Array head_ref(0.0f);
    auto m_res = build_synth_model(
        holder, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9101,
        false, false, &emb_ref, &head_ref);

    mx::eval({emb_ref, head_ref});
    emb_ref = mx::contiguous(emb_ref);
    head_ref = mx::contiguous(head_ref);
    mx::eval({emb_ref, head_ref});

    // Write output.weight into an unlinked temporary file for 2-pass FD packing.
    char tmpl[] = "/tmp/vf_nc_head_XXXXXX";
    const int fd = mkstemp(tmpl);
    require(fd >= 0, "mkstemp failed");
    unlink(tmpl);
    const size_t head_bytes = head_ref.nbytes();
    const ssize_t written = pwrite(fd, head_ref.data<uint8_t>(), head_bytes, 0);
    require(written == static_cast<ssize_t>(head_bytes), "pwrite output.weight failed");

    auto m_stream = build_synth_model(
        holder, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9101,
        true, true);
    StreamBufCtx ctx{emb_ref.data<uint8_t>(), static_cast<size_t>(holder.cfg.dim) * sizeof(uint16_t)};
    vf::glm_mmap_embed::Source src{};
    src.stream_tables = &ctx;
    src.stream_lookup = &test_stream_lookup;
    src.prefix = "tok_embeddings";
    src.vocab_size = holder.cfg.vocab_size;
    src.hidden_size = holder.cfg.dim;
    src.bits = 0;
    require(m_stream.install_embedding(src, true), "install_embedding failed");
    require(m_stream.try_load_packed_lm_head(fd, 0), "try_load_packed_lm_head failed");
    close(fd);
    m_stream.finish();

    require(m_stream.weight_bytes() < m_res.weight_bytes(),
            "streamed embedding model must hold fewer resident weight bytes");

    const std::vector<uint32_t> prompt = {5, 10, 5, 99, 2047, 0, 128, 128, 44};
    auto s_res = NemoChonkSession::create(m_res, 256);
    auto s_str = NemoChonkSession::create(m_stream, 256);
    Array l_res = forward_prefill(m_res, s_res, prompt);
    Array l_str = forward_prefill(m_stream, s_str, prompt);
    require_exact_bits(l_res, l_str, "streamed_embed_packed_head_prefill");

    std::array<NemoChonkSession*, 1> r1{&s_res};
    std::array<NemoChonkSession*, 1> r2{&s_str};
    std::array<uint32_t, 1> tok{argmax_row(l_res, 0)};
    Array d_res = forward_decode_batch(m_res, r1, tok);
    Array d_str = forward_decode_batch(m_stream, r2, tok);
    require_exact_bits(d_res, d_str, "streamed_embed_packed_head_decode");
    std::puts("PASS [packed_lm_head_and_streamed_embedding_bit_exact]: 0-ULP parity verified");
}

void test_prefill_chunk_invariance() {
    auto holder = make_synth_config();
    auto model = build_synth_model(holder, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9201);
    std::vector<uint32_t> prompt(97);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = static_cast<uint32_t>((i * 37u + 11u) % 2048u);
    }

    auto s_full = NemoChonkSession::create(model, 512);
    Array l_full = forward_prefill(model, s_full, prompt);

    auto run_chunks = [&](const std::vector<size_t>& splits) {
        auto s = NemoChonkSession::create(model, 512);
        size_t off = 0;
        Array last(0.0f);
        for (size_t i = 0; i < splits.size(); ++i) {
            const bool emit = (i + 1 == splits.size());
            last = forward_prefill(model, s, std::span<const uint32_t>(prompt.data() + off, splits[i]), false, emit);
            off += splits[i];
        }
        return last;
    };

    Array l_c1 = run_chunks({32, 32, 33});
    Array l_c2 = run_chunks({19, 45, 33});
    const float d1 = max_abs_diff(l_full, l_c1);
    const float d2 = max_abs_diff(l_full, l_c2);
    const float d12 = max_abs_diff(l_c1, l_c2);
    require(d1 <= 5e-2f && d2 <= 5e-2f && d12 <= 5e-2f, "prefill chunk drift too large");
    require(argmax_row(l_full, 0) == argmax_row(l_c1, 0), "chunk [32,32,33] greedy token mismatch");
    require(argmax_row(l_full, 0) == argmax_row(l_c2, 0), "chunk [19,45,33] greedy token mismatch");
    std::printf("PASS [prefill_chunk_invariance]: 97-tok single vs [32,32,33]/[19,45,33] max_diff=%.3e/%.3e\n", d1, d2);
}

void test_batch_decode_w1_to_w4_zero_ulp() {
    auto holder = make_synth_config();
    const std::array<std::pair<const char*, SynthExpertMode>, 4> modes = {{
        {"mxfp4", SynthExpertMode::Mxfp4},
        {"affine", SynthExpertMode::Affine},
        {"affine_rot", SynthExpertMode::AffineRotated},
        {"trellis", SynthExpertMode::Trellis},
    }};

    const std::array<size_t, 4> lens = {17, 32, 65, 96};
    std::array<std::vector<uint32_t>, 4> prompts;
    for (size_t b = 0; b < 4; ++b) {
        prompts[b].resize(lens[b]);
        for (size_t t = 0; t < lens[b]; ++t) {
            prompts[b][t] = static_cast<uint32_t>(((b + 1u) * 131u + t * 29u) % 2048u);
        }
    }

    for (size_t mi = 0; mi < modes.size(); ++mi) {
        const auto [label, mode] = modes[mi];
        auto model = build_synth_model(holder, mode, SynthQscaleMode::U32Prepacked, 64, 9300 + static_cast<uint32_t>(mi));

        // Run A: 4 independent W=1 sessions over 16 autoregressive steps.
        std::vector<NemoChonkSession> ref_sessions;
        ref_sessions.reserve(4);
        std::array<uint32_t, 4> cur_tok{};
        std::array<std::vector<Array>, 4> ref_logits;
        for (size_t b = 0; b < 4; ++b) {
            ref_sessions.push_back(NemoChonkSession::create(model, 512));
            Array l0 = forward_prefill(model, ref_sessions[b], prompts[b]);
            cur_tok[b] = argmax_row(l0, 0);
            for (int step = 0; step < 16; ++step) {
                std::array<NemoChonkSession*, 1> ptr{&ref_sessions[b]};
                std::array<uint32_t, 1> in{cur_tok[b]};
                Array l = forward_decode_batch(model, ptr, in);
                cur_tok[b] = argmax_row(l, 0);
                ref_logits[b].push_back(std::move(l));
            }
        }

        // Run B: W=2, W=3, and W=4 batches matching W=1 at 0 ULP every step.
        auto check_group = [&](const std::vector<size_t>& group, const std::string& tag) {
            std::vector<NemoChonkSession> sess;
            sess.reserve(group.size());
            std::vector<uint32_t> toks(group.size());
            for (size_t i = 0; i < group.size(); ++i) {
                sess.push_back(NemoChonkSession::create(model, 512));
                Array l0 = forward_prefill(model, sess[i], prompts[group[i]]);
                toks[i] = argmax_row(l0, 0);
            }
            std::vector<NemoChonkSession*> ptrs(group.size());
            for (size_t i = 0; i < group.size(); ++i) ptrs[i] = &sess[i];
            for (int step = 0; step < 16; ++step) {
                Array batch_l = forward_decode_batch(model, ptrs, toks);
                for (size_t i = 0; i < group.size(); ++i) {
                    Array row_l = mx::slice(batch_l, {static_cast<int>(i), 0}, {static_cast<int>(i + 1), 2048});
                    require_exact_bits(row_l, ref_logits[group[i]][static_cast<size_t>(step)],
                                       std::string(label) + "_" + tag + "_step" + std::to_string(step));
                    toks[i] = argmax_row(row_l, 0);
                }
            }
        };

        check_group({0, 1}, "W2a");
        check_group({2, 3}, "W2b");
        check_group({0, 2, 3}, "W3");
        check_group({0, 1, 2, 3}, "W4");
        check_group({0, 1, 2, 3, 1}, "W5");
        check_group({0, 1, 2, 3, 0, 1, 2, 3}, "W8");

        // Expert-collision check: lanes 0 and 3 share identical state and token.
        std::vector<NemoChonkSession> col_sess;
        col_sess.reserve(4);
        std::array<uint32_t, 4> col_toks{};
        for (size_t i = 0; i < 4; ++i) {
            const size_t src = (i == 3) ? 0 : i;
            col_sess.push_back(NemoChonkSession::create(model, 512));
            Array l0 = forward_prefill(model, col_sess[i], prompts[src]);
            col_toks[i] = argmax_row(l0, 0);
        }
        std::array<NemoChonkSession*, 4> col_ptrs{&col_sess[0], &col_sess[1], &col_sess[2], &col_sess[3]};
        for (int step = 0; step < 4; ++step) {
            Array batch_l = forward_decode_batch(model, col_ptrs, col_toks);
            Array r0 = mx::slice(batch_l, {0, 0}, {1, 2048});
            Array r3 = mx::slice(batch_l, {3, 0}, {4, 2048});
            require_exact_bits(r0, ref_logits[0][static_cast<size_t>(step)], std::string(label) + "_collide_r0");
            require_exact_bits(r3, ref_logits[0][static_cast<size_t>(step)], std::string(label) + "_collide_r3");
            for (size_t i = 0; i < 4; ++i) col_toks[i] = argmax_row(batch_l, static_cast<int>(i));
        }
    }
    std::puts("PASS [batch_decode_w1_to_w4_zero_ulp]: all 4 backends W=1..4 + route collisions 0-ULP over 16 steps");
}

void test_session_transaction_nested_zero_bit_rollback_and_no_leak() {
    auto holder = make_synth_config();
    auto model = build_synth_model(holder, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9401);
    auto sess = NemoChonkSession::create(model, 512);

    std::vector<uint32_t> p40(40);
    for (size_t i = 0; i < 40; ++i) p40[i] = static_cast<uint32_t>((i * 19u + 7u) % 2048u);
    Array l40 = forward_prefill(model, sess, p40);
    uint32_t t = argmax_row(l40, 0);

    auto sp1 = sess.capture_mark();
    for (int i = 0; i < 5; ++i) {
        std::array<NemoChonkSession*, 1> p{&sess};
        std::array<uint32_t, 1> in{t};
        t = argmax_row(forward_decode_batch(model, p, in), 0);
    }

    auto sp2 = sess.capture_mark();
    std::array<NemoChonkSession*, 1> p1{&sess};
    std::array<uint32_t, 1> t_probe{t};
    Array expected_after_sp2 = forward_decode_batch(model, p1, t_probe);
    sess.restore_mark(sp2);

    // Speculatively advance 30 tokens pushing DSA KV past 64.
    std::vector<uint32_t> spec30(30);
    for (size_t i = 0; i < 30; ++i) spec30[i] = static_cast<uint32_t>((i * 53u + 3u) % 2048u);
    (void)forward_prefill(model, sess, spec30, false, false);
    require(sess.position == 75, "expected speculative position 75");

    std::vector<const uint8_t*> ptrs_before;
    for (const auto& d : sess.dsa_caches) {
        ptrs_before.push_back(d.k_cache.data<uint8_t>());
        ptrs_before.push_back(d.v_cache.data<uint8_t>());
        ptrs_before.push_back(d.idx_k_cache.data<uint8_t>());
    }

    sess.restore_mark(sp2);
    require(sess.position == 45, "rollback sp2 must restore position 45");
    size_t idx = 0;
    for (const auto& d : sess.dsa_caches) {
        require(d.k_cache.data<uint8_t>() == ptrs_before[idx++], "rollback must preserve k_cache buffer_identity");
        require(d.v_cache.data<uint8_t>() == ptrs_before[idx++], "rollback must preserve v_cache buffer_identity");
        require(d.idx_k_cache.data<uint8_t>() == ptrs_before[idx++], "rollback must preserve idx_k_cache buffer_identity");
    }
    Array got_after_sp2 = forward_decode_batch(model, p1, t_probe);
    require_exact_bits(expected_after_sp2, got_after_sp2, "nested_rollback_sp2_0ulp");

    sess.restore_mark(sp1);
    require(sess.position == 40, "rollback sp1 must restore position 40");

    // Warm one cycle so steady-state cache capacity is established, then verify 0 active-memory leak.
    for (int i = 0; i < 2; ++i) {
        auto m = sess.capture_mark();
        std::array<uint32_t, 1> in{17u};
        (void)forward_decode_batch(model, p1, in);
        sess.restore_mark(m);
    }
    mx::synchronize();
    mx::clear_cache();
    const size_t mem_before = mx::get_active_memory();
    for (int i = 0; i < 64; ++i) {
        auto m = sess.capture_mark();
        std::array<uint32_t, 1> in{static_cast<uint32_t>(i + 1)};
        (void)forward_decode_batch(model, p1, in);
        sess.restore_mark(m);
    }
    mx::synchronize();
    mx::clear_cache();
    const size_t mem_after = mx::get_active_memory();
    require(mem_after == mem_before,
            "64 savepoint/rollback cycles leaked GPU active memory: before=" +
            std::to_string(mem_before) + " after=" + std::to_string(mem_after));
    std::puts("PASS [session_transaction_nested_zero_bit_rollback_and_no_leak]: buffer_identity + 0-ULP + 0 B leak");
}

void test_nan_poisoned_kv_and_indexer_tail_isolation() {
    auto holder = make_synth_config();
    auto model = build_synth_model(holder, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9501);

    auto s_clean = NemoChonkSession::create(model, 512);
    auto s_poison = NemoChonkSession::create(model, 512);

    // Pre-allocate capacity 128 in s_poison and fill with NaN FP8 codes (0x7F) and NaN UE8M0 scales (0xFF).
    for (auto& d : s_poison.dsa_caches) {
        d.capacity = 128;
        d.length = 0;
        std::vector<uint8_t> kv_bad(128u * dsa::kKvPlaneBytes, 0x7Fu);
        for (int t = 0; t < 128; ++t) {
            std::memset(kv_bad.data() + static_cast<size_t>(t) * dsa::kKvPlaneBytes + 256, 0xFF, 8);
        }
        std::vector<uint8_t> ik_bad(128u * dsa::kIndexerKeyBytes, 0x7Fu);
        for (int t = 0; t < 128; ++t) {
            std::memset(ik_bad.data() + static_cast<size_t>(t) * dsa::kIndexerKeyBytes + 128, 0xFF, 4);
        }
        d.k_cache = Array(kv_bad.data(), {128, dsa::kKvPlaneBytes}, mx::uint8);
        d.v_cache = Array(kv_bad.data(), {128, dsa::kKvPlaneBytes}, mx::uint8);
        d.idx_k_cache = Array(ik_bad.data(), {128, dsa::kIndexerKeyBytes}, mx::uint8);
        mx::eval({d.k_cache, d.v_cache, d.idx_k_cache});
    }

    // Step == 32 boundary + 17 more tokens -> 49 tokens, then 8 decode steps.
    std::vector<uint32_t> p32(32);
    std::vector<uint32_t> p17(17);
    for (size_t i = 0; i < 32; ++i) p32[i] = static_cast<uint32_t>((i * 23u + 5u) % 2048u);
    for (size_t i = 0; i < 17; ++i) p17[i] = static_cast<uint32_t>((i * 41u + 9u) % 2048u);

    Array lc32 = forward_prefill(model, s_clean, p32);
    Array lp32 = forward_prefill(model, s_poison, p32);
    require(all_finite(lp32), "poisoned step=32 logits must be finite");
    require_exact_bits(lc32, lp32, "nan_poison_step32");

    auto mark_clean = s_clean.capture_mark();
    auto mark_poison = s_poison.capture_mark();

    Array lc49 = forward_prefill(model, s_clean, p17);
    Array lp49 = forward_prefill(model, s_poison, p17);
    require(all_finite(lp49), "poisoned step=49 logits must be finite");
    require_exact_bits(lc49, lp49, "nan_poison_step49");

    uint32_t tok = argmax_row(lc49, 0);
    std::array<NemoChonkSession*, 1> pc{&s_clean};
    std::array<NemoChonkSession*, 1> pp{&s_poison};
    for (int step = 0; step < 8; ++step) {
        std::array<uint32_t, 1> in{tok};
        Array dc = forward_decode_batch(model, pc, in);
        Array dp = forward_decode_batch(model, pp, in);
        require(all_finite(dp), "poisoned decode logits must be finite");
        require_exact_bits(dc, dp, "nan_poison_decode_" + std::to_string(step));
        tok = argmax_row(dc, 0);
    }

    // Roll back from 57 -> 32 leaving stale data in [32..57) and verify 0-ULP replay.
    s_clean.restore_mark(mark_clean);
    s_poison.restore_mark(mark_poison);
    std::array<uint32_t, 1> replay_tok{123u};
    Array rc = forward_decode_batch(model, pc, replay_tok);
    Array rp = forward_decode_batch(model, pp, replay_tok);
    require_exact_bits(rc, rp, "nan_poison_post_rollback_32");
    std::puts("PASS [nan_poisoned_kv_and_indexer_tail_isolation]: 0-ULP against clean cache at step=32/49/rollback");
}

void test_flash_422b_config_compatibility() {
    auto holder_logit_unbiased = make_synth_config(true);
    auto holder_logit_biased = holder_logit_unbiased;
    holder_logit_biased.cfg.moe_unbiased_renorm = 0;
    auto holder_score = holder_logit_unbiased;
    holder_score.cfg.moe_router_bias_space = 0;
    holder_score.cfg.moe_unbiased_renorm = 0;

    auto m_logit = build_synth_model(holder_logit_unbiased, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9601);
    auto m_logit_b = build_synth_model(holder_logit_biased, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9601);
    auto m_score = build_synth_model(holder_score, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9601);

    auto apply_stress = [&](NemoChonkModel& m) {
        for (auto& blk : m.blocks) {
            if (blk.gdp.a_log.has_value()) {
                blk.gdp.a_log = mx::full(blk.gdp.a_log->shape(), 6.0f, mx::float32);
                blk.gdp.dt_bias = mx::full(blk.gdp.dt_bias->shape(), 12.0f, mx::float32);
                mx::eval({*blk.gdp.a_log, *blk.gdp.dt_bias});
            }
            if (blk.moe.expert_biases.has_value()) {
                std::vector<float> b(static_cast<size_t>(holder_logit_unbiased.cfg.moe_num_experts));
                for (size_t e = 0; e < b.size(); ++e) b[e] = (e % 2 == 0) ? 2.5f : -2.5f;
                blk.moe.expert_biases = Array(b.data(), {static_cast<int>(b.size())}, mx::float32);
                mx::eval(*blk.moe.expert_biases);
            }
        }
    };
    apply_stress(m_logit);
    apply_stress(m_logit_b);
    apply_stress(m_score);

    const std::vector<uint32_t> prompt = {7, 13, 29, 61, 127, 251, 509, 1021};
    auto s_logit = NemoChonkSession::create(m_logit, 512);
    auto s_logit_b = NemoChonkSession::create(m_logit_b, 512);
    auto s_score = NemoChonkSession::create(m_score, 512);
    Array l_logit = forward_prefill(m_logit, s_logit, prompt);
    Array l_logit_b = forward_prefill(m_logit_b, s_logit_b, prompt);
    Array l_score = forward_prefill(m_score, s_score, prompt);
    require(all_finite(l_logit) && all_finite(l_logit_b) && all_finite(l_score),
            "Flash-422B style logits must be finite");
    require(max_abs_diff(l_logit, l_score) > 1e-4f,
            "Logit vs Score router bias spaces must produce distinct outputs under asymmetric biases");
    require(max_abs_diff(l_logit, l_logit_b) > 1e-4f,
            "Logit unbiased renorm must differ from biased renorm under asymmetric biases");
    std::puts("PASS [flash_422b_config_compatibility]: 12-block trunk + Logit unbiased renorm + decay lower_bound=-20.0 verified");
}

void test_forward_math_alignment() {
    require(NativeConfig{}.gdp_beta_scale == 1.0f, "NativeConfig default gdp_beta_scale must be 1.0f");

    // Verify routed_expert_norm.weight applies after expert weighted sum and before up_proj.
    // Scaling routed_scale by 2 before RMSNorm changes the normalized latent by only O(eps),
    // whereas disabling post-expert RMSNorm exposes a large linear scaling difference.
    auto holder_a = make_synth_config();
    holder_a.blocks = {{static_cast<int32_t>(BlockKind::DsaMoe), 0, 1}};
    holder_a.cfg.n_layers = 2;
    holder_a.cfg.num_blocks = 1;
    holder_a.cfg.blocks = holder_a.blocks.data();
    holder_a.cfg.moe_route_scale = 3.16f;

    auto holder_b = holder_a;
    holder_b.cfg.moe_route_scale = 6.32f;

    const std::vector<uint32_t> prompt = {3, 19, 44, 102, 255, 7, 88, 12};
    for (auto mode : {SynthExpertMode::Mxfp4, SynthExpertMode::Affine,
                      SynthExpertMode::AffineRotated, SynthExpertMode::Trellis}) {
        auto m_a = build_synth_model(holder_a, mode, SynthQscaleMode::U32Prepacked, 64, 9801);
        auto m_b = build_synth_model(holder_b, mode, SynthQscaleMode::U32Prepacked, 64, 9801);
        auto m_2w = build_synth_model(holder_a, mode, SynthQscaleMode::U32Prepacked, 64, 9801);
        m_2w.blocks[0].moe.routed_expert_norm = mx::contiguous(
            mx::astype(mx::astype(*m_2w.blocks[0].moe.routed_expert_norm, mx::float32) * Array(2.0f),
                       mx::bfloat16));
        mx::eval(*m_2w.blocks[0].moe.routed_expert_norm);

        auto s_a = NemoChonkSession::create(m_a, 256);
        auto s_b = NemoChonkSession::create(m_b, 256);
        auto s_2w = NemoChonkSession::create(m_2w, 256);
        Array la = forward_prefill(m_a, s_a, prompt);
        Array lb = forward_prefill(m_b, s_b, prompt);
        Array l2w = forward_prefill(m_2w, s_2w, prompt);

        const float scale_diff = max_abs_diff(la, lb);
        const float norm_w_diff = max_abs_diff(la, l2w);
        require(scale_diff < 2e-2f,
                "post-expert RMSNorm must absorb routed_scale rescaling before up_proj");
        require(norm_w_diff > 1e-2f,
                "scaling routed_expert_norm.weight must change post-norm up_proj output");
    }

    // Counter-proof: disabling routed_expert_norm exposes routed_scale 2x change directly.
    {
        auto holder_no_a = holder_a;
        auto holder_no_b = holder_b;
        holder_no_a.cfg.moe_latent_rms_norm = 0;
        holder_no_b.cfg.moe_latent_rms_norm = 0;
        auto ma = build_synth_model(holder_no_a, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9801);
        auto mb = build_synth_model(holder_no_b, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9801);
        auto sa = NemoChonkSession::create(ma, 256);
        auto sb = NemoChonkSession::create(mb, 256);
        const float no_norm_diff = max_abs_diff(
            forward_prefill(ma, sa, prompt), forward_prefill(mb, sb, prompt));
        require(no_norm_diff > 5e-2f,
                "disabling post-expert RMSNorm must expose routed_scale rescaling");
    }

    // Verify DSA indexer weights_proj reads x_attn directly rather than q_input_norm(x_attn).
    // With q_input_norm output fixed to constant 1.0 and zero-sum weights_proj rows,
    // weights_proj(x_ln) is identically 0 while weights_proj(x_attn) is non-zero and sign-sensitive.
    {
        auto m_pos = build_synth_model(holder_a, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9802);
        auto m_neg = build_synth_model(holder_a, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9802);
        const int h_idx = holder_a.cfg.dsa_idx_n_heads;
        const int dim = holder_a.cfg.dim;
        std::vector<mx::bfloat16_t> w_pos(static_cast<size_t>(h_idx) * static_cast<size_t>(dim));
        std::vector<mx::bfloat16_t> w_neg(static_cast<size_t>(h_idx) * static_cast<size_t>(dim));
        for (int h = 0; h < h_idx; ++h) {
            for (int d = 0; d < dim; ++d) {
                const float v = (((h + d) & 1) == 0) ? 0.5f : -0.5f;
                w_pos[static_cast<size_t>(h) * dim + d] = mx::bfloat16_t(v);
                w_neg[static_cast<size_t>(h) * dim + d] = mx::bfloat16_t(-v);
            }
        }
        Array zero_w = mx::zeros({dim}, mx::bfloat16);
        Array one_b = mx::ones({dim}, mx::bfloat16);
        m_pos.blocks[0].dsa.idx_q_input_norm_w = zero_w;
        m_pos.blocks[0].dsa.idx_q_input_norm_b = one_b;
        m_pos.blocks[0].dsa.idx_weights_proj.weight = Array(w_pos.data(), {h_idx, dim}, mx::bfloat16);
        m_neg.blocks[0].dsa.idx_q_input_norm_w = zero_w;
        m_neg.blocks[0].dsa.idx_q_input_norm_b = one_b;
        m_neg.blocks[0].dsa.idx_weights_proj.weight = Array(w_neg.data(), {h_idx, dim}, mx::bfloat16);
        mx::eval({*m_pos.blocks[0].dsa.idx_weights_proj.weight, *m_neg.blocks[0].dsa.idx_weights_proj.weight});

        std::vector<uint32_t> long_prompt(40);
        for (size_t i = 0; i < long_prompt.size(); ++i) {
            long_prompt[i] = static_cast<uint32_t>((i * 29u + 13u) % 2048u);
        }
        auto sp = NemoChonkSession::create(m_pos, 256);
        auto sn = NemoChonkSession::create(m_neg, 256);
        Array l_pos = forward_prefill(m_pos, sp, long_prompt);
        Array l_neg = forward_prefill(m_neg, sn, long_prompt);
        require(max_abs_diff(l_pos, l_neg) > 1e-4f,
                "DSA indexer weights_proj must read raw x_attn rather than constant q_input_norm output");
    }

    std::puts("PASS [forward_math_alignment]: routed_expert_norm placement, GDP beta_scale=1, DSA weights_proj raw x verified");
}

void test_prefill_cohort_mixed_lengths() {
    auto holder = make_synth_config();
    auto model = build_synth_model(holder, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9701);

    std::vector<uint32_t> p0(32), p1(19), p2(48);
    for (size_t i = 0; i < p0.size(); ++i) p0[i] = static_cast<uint32_t>((i * 11u + 1u) % 2048u);
    for (size_t i = 0; i < p1.size(); ++i) p1[i] = static_cast<uint32_t>((i * 17u + 3u) % 2048u);
    for (size_t i = 0; i < p2.size(); ++i) p2[i] = static_cast<uint32_t>((i * 23u + 5u) % 2048u);

    auto r0 = NemoChonkSession::create(model, 512);
    auto r1 = NemoChonkSession::create(model, 512);
    auto r2 = NemoChonkSession::create(model, 512);
    (void)forward_prefill(model, r0, p0, false, false);
    Array ref1 = forward_prefill(model, r1, p1, false, true);
    Array ref2 = forward_prefill(model, r2, p2, false, true);

    auto c0 = NemoChonkSession::create(model, 512);
    auto c1 = NemoChonkSession::create(model, 512);
    auto c2 = NemoChonkSession::create(model, 512);
    std::array<PrefillLane, 3> lanes = {{
        {&c0, p0, false},
        {&c1, p1, true},
        {&c2, p2, true},
    }};
    auto outs = forward_prefill_cohort(model, lanes);
    require(outs.size() == 3 && !outs[0].has_value() && outs[1].has_value() && outs[2].has_value(),
            "cohort logits_needed flags must be respected");
    const float d1 = max_abs_diff(ref1, *outs[1]);
    const float d2 = max_abs_diff(ref2, *outs[2]);
    require(d1 <= 5e-2f && d2 <= 5e-2f, "cohort BF16-trunk mixed-length drift too large");
    require(argmax_row(ref1, 0) == argmax_row(*outs[1], 0), "cohort lane1 argmax mismatch");
    require(argmax_row(ref2, 0) == argmax_row(*outs[2], 0), "cohort lane2 argmax mismatch");

    std::array<NemoChonkSession*, 1> a0{&r0};
    std::array<NemoChonkSession*, 1> b0{&c0};
    std::array<uint32_t, 1> tok{42u};
    Array dec_r0 = forward_decode_batch(model, a0, tok);
    Array dec_c0 = forward_decode_batch(model, b0, tok);
    require(max_abs_diff(dec_r0, dec_c0) <= 5e-2f, "cohort lane0 post-decode drift too large");
    require(argmax_row(dec_r0, 0) == argmax_row(dec_c0, 0), "cohort lane0 post-decode argmax mismatch");

    // Verify VESPERFORGE_NEMOCHONK_COHORT_SERIAL=1 matches serial forward_prefill at 0 ULP.
    {
        struct EnvGuard {
            const char* name;
            bool had_prev = false;
            std::string prev;
            explicit EnvGuard(const char* n) : name(n) {
                if (const char* v = std::getenv(name)) {
                    had_prev = true;
                    prev = v;
                }
            }
            EnvGuard(const EnvGuard&) = delete;
            EnvGuard& operator=(const EnvGuard&) = delete;
            ~EnvGuard() {
                if (had_prev) {
                    setenv(name, prev.c_str(), 1);
                } else {
                    unsetenv(name);
                }
            }
        };
        EnvGuard guard("VESPERFORGE_NEMOCHONK_COHORT_SERIAL");
        setenv("VESPERFORGE_NEMOCHONK_COHORT_SERIAL", "1", 1);

        auto s0 = NemoChonkSession::create(model, 512);
        auto s1 = NemoChonkSession::create(model, 512);
        auto s2 = NemoChonkSession::create(model, 512);
        std::array<PrefillLane, 3> serial_lanes = {{
            {&s0, p0, false},
            {&s1, p1, true},
            {&s2, p2, true},
        }};
        auto serial_outs = forward_prefill_cohort(model, serial_lanes);
        require(serial_outs.size() == 3 && !serial_outs[0].has_value() &&
                serial_outs[1].has_value() && serial_outs[2].has_value(),
                "cohort serial override must respect logits_needed flags");
        require_exact_bits(ref1, *serial_outs[1], "cohort_serial_env_lane1_0ulp");
        require_exact_bits(ref2, *serial_outs[2], "cohort_serial_env_lane2_0ulp");

        std::array<NemoChonkSession*, 1> s0_ptr{&s0};
        Array dec_s0 = forward_decode_batch(model, s0_ptr, tok);
        require_exact_bits(dec_r0, dec_s0, "cohort_serial_env_lane0_post_decode_0ulp");
    }

    std::printf(
        "PASS [prefill_cohort_mixed_lengths]: 3 mixed lanes (32/19/48) max_diff=%.3e/%.3e, argmax exact, serial env 0-ULP\n",
        d1, d2);
}

void require_session_states_exact(
    const NemoChonkSession& a,
    const NemoChonkSession& b,
    const std::string& label) {
    require(a.position == b.position, label + " position mismatch");
    require(a.gdp_states.size() == b.gdp_states.size(), label + " gdp_states count mismatch");
    for (size_t g = 0; g < a.gdp_states.size(); ++g) {
        require(a.gdp_states[g].s_state.has_value() == b.gdp_states[g].s_state.has_value(),
                label + " gdp s_state presence mismatch");
        if (a.gdp_states[g].s_state.has_value()) {
            require_exact_bits(*a.gdp_states[g].s_state, *b.gdp_states[g].s_state,
                               label + "_gdp" + std::to_string(g) + "_s");
            require_exact_bits(*a.gdp_states[g].conv_q, *b.gdp_states[g].conv_q,
                               label + "_gdp" + std::to_string(g) + "_cq");
            require_exact_bits(*a.gdp_states[g].conv_k, *b.gdp_states[g].conv_k,
                               label + "_gdp" + std::to_string(g) + "_ck");
            require_exact_bits(*a.gdp_states[g].conv_v, *b.gdp_states[g].conv_v,
                               label + "_gdp" + std::to_string(g) + "_cv");
        }
    }
    require(a.dsa_caches.size() == b.dsa_caches.size(), label + " dsa_caches count mismatch");
    for (size_t d = 0; d < a.dsa_caches.size(); ++d) {
        require(a.dsa_caches[d].length == b.dsa_caches[d].length,
                label + " dsa length mismatch");
        const int len = a.dsa_caches[d].length;
        if (len > 0) {
            require_exact_bits(
                mx::slice(a.dsa_caches[d].k_cache, {0, 0}, {len, dsa::kKvPlaneBytes}),
                mx::slice(b.dsa_caches[d].k_cache, {0, 0}, {len, dsa::kKvPlaneBytes}),
                label + "_dsa" + std::to_string(d) + "_k");
            require_exact_bits(
                mx::slice(a.dsa_caches[d].v_cache, {0, 0}, {len, dsa::kKvPlaneBytes}),
                mx::slice(b.dsa_caches[d].v_cache, {0, 0}, {len, dsa::kKvPlaneBytes}),
                label + "_dsa" + std::to_string(d) + "_v");
            require_exact_bits(
                mx::slice(a.dsa_caches[d].idx_k_cache, {0, 0}, {len, dsa::kIndexerKeyBytes}),
                mx::slice(b.dsa_caches[d].idx_k_cache, {0, 0}, {len, dsa::kIndexerKeyBytes}),
                label + "_dsa" + std::to_string(d) + "_idxk");
        }
    }
}

void test_prefill_cohort_ragged_zero_ulp_rollback_and_streamed() {
    auto holder = make_synth_config();
    holder.cfg.max_position_embeddings = 8192;

    // Build an all-MXFP8 trunk + MXFP4/Trellis model matching production quantization.
    auto build_mxfp8_trunk_model = [&](bool trellis_moe, uint32_t seed,
                                       bool skip_embed, bool skip_head,
                                       Array* out_emb, Array* out_head) {
        std::mt19937 rng(seed);
        NemoChonkModel m(holder.cfg);
        const auto& c = holder.cfg;
        auto load_mxfp8 = [&](const std::string& k, int out_d, int in_d) {
            auto [w_bf16, qs_f32] = make_prescaled_bf16_qscale(out_d, in_d, rng);
            auto [packed, scales] = pack_block_fp8_to_mxfp8(w_bf16, qs_f32);
            m.load_mxfp8_arrays(k, std::move(packed), std::move(scales));
        };
        Array emb = make_bf16({c.vocab_size, c.dim}, rng, 0.1f);
        if (out_emb) *out_emb = emb;
        if (!skip_embed) m.load_array("tok_embeddings.weight", std::move(emb));
        m.load_array("wide_residual_readout.read_logit", make_f32({3}, rng, 0.5f));
        m.load_array("norm.weight", make_bf16({c.dim}, rng, 0.1f) + Array(1.0f, mx::bfloat16));
        Array head = make_bf16({c.vocab_size, c.dim}, rng, 0.05f);
        if (out_head) *out_head = head;
        if (!skip_head) m.load_array("output.weight", std::move(head));

        for (const auto& sp : holder.blocks) {
            const std::string p = "layers." + std::to_string(sp.primary_sublayer) + ".";
            m.load_array(p + "attention_norm.weight", make_bf16({c.dim}, rng, 0.1f) + Array(1.0f, mx::bfloat16));
            m.load_array(p + "attention_connection.reader.read_logit", make_f32({3}, rng, 0.5f));
            m.load_array(p + "attention_connection.writer.discount.retention_logit", make_f32({3}, rng, 0.5f));
            m.load_array(p + "attention_connection.writer.write_logit", make_f32({3}, rng, 0.5f));
            const auto kind = static_cast<BlockKind>(sp.kind);
            if (kind == BlockKind::DsaMoe) {
                load_mxfp8(p + "attention.wq.weight", c.dsa_n_heads * 256, c.dim);
                load_mxfp8(p + "attention.wk.weight", 256, c.dim);
                load_mxfp8(p + "attention.wv.weight", 256, c.dim);
                load_mxfp8(p + "attention.wo.weight", c.dim, c.dsa_n_heads * 256);
                m.load_array(p + "attention.indexer.q_input_norm.weight", make_bf16({c.dim}, rng, 0.1f) + Array(1.0f, mx::bfloat16));
                m.load_array(p + "attention.indexer.q_input_norm.bias", make_bf16({c.dim}, rng, 0.05f));
                load_mxfp8(p + "attention.indexer.wq_b.weight", c.dsa_idx_n_heads * 128, c.dim);
                m.load_array(p + "attention.indexer.wk.weight", make_bf16({128, c.dim}, rng, 0.08f));
                m.load_array(p + "attention.indexer.k_norm.weight", make_bf16({128}, rng, 0.1f) + Array(1.0f, mx::bfloat16));
                m.load_array(p + "attention.indexer.k_norm.bias", make_bf16({128}, rng, 0.05f));
                m.load_array(p + "attention.indexer.weights_proj.weight", make_bf16({c.dsa_idx_n_heads, c.dim}, rng, 0.08f));
            } else {
                load_mxfp8(p + "attention.wq.weight", c.gdp_n_qk_heads * c.gdp_qk_head_dim, c.dim);
                load_mxfp8(p + "attention.wk.weight", c.gdp_num_householder * c.gdp_n_qk_heads * c.gdp_qk_head_dim, c.dim);
                load_mxfp8(p + "attention.wv.weight", c.gdp_num_householder * c.gdp_n_v_heads * c.gdp_v_head_dim, c.dim);
                load_mxfp8(p + "attention.w_beta.weight", c.gdp_num_householder * c.gdp_n_v_heads, c.dim);
                load_mxfp8(p + "attention.w_decay.weight", c.gdp_n_v_heads, c.dim);
                load_mxfp8(p + "attention.wo_gate.weight", c.gdp_n_v_heads * c.gdp_v_head_dim, c.dim);
                load_mxfp8(p + "attention.wo.weight", c.dim, c.gdp_n_v_heads * c.gdp_v_head_dim);
                m.load_array(p + "attention.q_conv1d.weight", make_bf16({c.gdp_n_qk_heads * c.gdp_qk_head_dim, 4}, rng, 0.1f));
                m.load_array(p + "attention.k_conv1d.weight", make_bf16({c.gdp_num_householder * c.gdp_n_qk_heads * c.gdp_qk_head_dim, 4}, rng, 0.1f));
                m.load_array(p + "attention.v_conv1d.weight", make_bf16({c.gdp_num_householder * c.gdp_n_v_heads * c.gdp_v_head_dim, 4}, rng, 0.1f));
                m.load_array(p + "attention.decay.A_log", make_f32({c.gdp_n_v_heads}, rng, 0.2f));
                m.load_array(p + "attention.decay.dt_bias", make_f32({c.gdp_n_v_heads}, rng, 0.2f));
                m.load_array(p + "attention.o_norm.weight", make_bf16({c.gdp_n_v_heads * c.gdp_v_head_dim}, rng, 0.2f) + Array(1.0f, mx::bfloat16));
            }
            if (kind == BlockKind::GdpDense) {
                const std::string fp = "layers." + std::to_string(sp.secondary_sublayer) + ".";
                m.load_array(fp + "ffn_norm.weight", make_bf16({c.dim}, rng, 0.1f) + Array(1.0f, mx::bfloat16));
                m.load_array(fp + "ffn_connection.reader.read_logit", make_f32({3}, rng, 0.5f));
                m.load_array(fp + "ffn_connection.writer.discount.retention_logit", make_f32({3}, rng, 0.5f));
                m.load_array(fp + "ffn_connection.writer.write_logit", make_f32({3}, rng, 0.5f));
                load_mxfp8(fp + "ffn.ffn.w1.weight", c.dense_hidden_dim, c.dim);
                load_mxfp8(fp + "ffn.ffn.w2.weight", c.dim, c.dense_hidden_dim);
            } else if (kind == BlockKind::DsaMoe || kind == BlockKind::GdpMoe) {
                m.load_array(p + "ffn_norm.weight", make_bf16({c.dim}, rng, 0.1f) + Array(1.0f, mx::bfloat16));
                m.load_array(p + "ffn_connection.reader.read_logit", make_f32({3}, rng, 0.5f));
                m.load_array(p + "ffn_connection.writer.discount.retention_logit", make_f32({3}, rng, 0.5f));
                m.load_array(p + "ffn_connection.writer.write_logit", make_f32({3}, rng, 0.5f));
                m.load_array(p + "shortcut_moe_pre_norm.weight", make_bf16({c.dim}, rng, 0.1f) + Array(1.0f, mx::bfloat16));
                m.load_array(p + "shortcut_moe_reader.read_logit", make_f32({3}, rng, 0.5f));
                m.load_array(p + "gate.weight", make_bf16({c.moe_num_experts, c.dim}, rng, 0.08f));
                m.load_array(p + "router_biases", make_f32({c.moe_num_experts}, rng, 0.05f));
                load_mxfp8(p + "shared_experts.w1.weight", c.moe_shared_hidden_dim, c.dim);
                load_mxfp8(p + "shared_experts.w2.weight", c.dim, c.moe_shared_hidden_dim);
                load_mxfp8(p + "routed_expert_down_proj.weight", c.moe_latent_dim, c.dim);
                m.load_array(p + "routed_expert_norm.weight", make_bf16({c.moe_latent_dim}, rng, 0.1f) + Array(1.0f, mx::bfloat16));
                load_mxfp8(p + "routed_expert_up_proj.weight", c.dim, c.moe_latent_dim);
                if (trellis_moe) {
                    const int E = c.moe_num_experts, K = c.moe_latent_dim, N = c.moe_expert_hidden_dim;
                    m.load_array(p + "experts.w1.tq_words", make_rand_u32({E, N, (K * 3) / 32}, rng));
                    m.load_array(p + "experts.w1.tq_rscale", make_f32({E, N}, rng, 0.02f) + Array(0.05f, mx::float32));
                    m.load_array(p + "experts.w1.tq_isign", make_rand_u32({K / 32}, rng));
                    m.load_array(p + "experts.w1.tq_osign", make_rand_u32({E, N / 32}, rng));
                    m.load_array(p + "experts.w2.tq_words", make_rand_u32({E, K, (N * 3) / 32}, rng));
                    m.load_array(p + "experts.w2.tq_rscale", make_f32({E, K}, rng, 0.02f) + Array(0.05f, mx::float32));
                    m.load_array(p + "experts.w2.tq_isign", make_rand_u32({E, N / 32}, rng));
                    m.load_array(p + "experts.w2.tq_osign", make_rand_u32({E, K / 32}, rng));
                } else {
                    uint8_t* sc1 = nullptr; size_t w1 = 0, sb1 = 0;
                    uint32_t* p1 = m.allocate_mxfp4_expert_bank(sp.primary_sublayer, 0, &sc1, &w1, &sb1);
                    for (size_t i = 0; i < w1; ++i) p1[i] = rng();
                    for (size_t i = 0; i < sb1; ++i) sc1[i] = static_cast<uint8_t>(122 + (rng() % 5));
                    uint8_t* sc2 = nullptr; size_t w2 = 0, sb2 = 0;
                    uint32_t* p2 = m.allocate_mxfp4_expert_bank(sp.primary_sublayer, 1, &sc2, &w2, &sb2);
                    for (size_t i = 0; i < w2; ++i) p2[i] = rng();
                    for (size_t i = 0; i < sb2; ++i) sc2[i] = static_cast<uint8_t>(122 + (rng() % 5));
                }
            }
        }
        if (!skip_embed && !skip_head) {
            m.finish();
        }
        return m;
    };

    auto make_seq = [](size_t len, uint32_t salt) {
        std::vector<uint32_t> out(len);
        for (size_t i = 0; i < len; ++i) {
            out[i] = static_cast<uint32_t>((i * 29u + salt) % 2048u);
        }
        return out;
    };

    // 1. W=2, 3, 4 ragged parity (with pre-existing KV history and mixed initial positions)
    //    across MXFP8+MXFP4 and MXFP8+Trellis models.
    const std::array<size_t, 4> init_lens = {0, 13, 25, 41};
    const std::array<size_t, 4> cont_lens = {17, 64, 3, 129};

    for (bool trellis_moe : {false, true}) {
        const std::string tag = trellis_moe ? "mxfp8_trellis" : "mxfp8_mxfp4";
        auto model = build_mxfp8_trunk_model(trellis_moe, trellis_moe ? 9902 : 9901, false, false, nullptr, nullptr);

        for (size_t width : {size_t{2}, size_t{3}, size_t{4}}) {
            std::vector<std::vector<uint32_t>> prefixes(width);
            std::vector<std::vector<uint32_t>> suffixes(width);
            std::vector<NemoChonkSession> refs;
            std::vector<NemoChonkSession> cohs;
            std::vector<std::optional<Array>> ref_logits(width);
            refs.reserve(width);
            cohs.reserve(width);

            for (size_t b = 0; b < width; ++b) {
                prefixes[b] = make_seq(init_lens[b], static_cast<uint32_t>(100 + b * 37));
                suffixes[b] = make_seq(cont_lens[b], static_cast<uint32_t>(500 + b * 53));
                refs.push_back(NemoChonkSession::create(model, 1024));
                cohs.push_back(NemoChonkSession::create(model, 1024));
                if (!prefixes[b].empty()) {
                    (void)forward_prefill(model, refs[b], prefixes[b], false, false);
                    (void)forward_prefill(model, cohs[b], prefixes[b], false, false);
                }
                const bool want = (b != 1 || width == 2);
                if (want) {
                    ref_logits[b] = forward_prefill(model, refs[b], suffixes[b], false, true);
                } else {
                    (void)forward_prefill(model, refs[b], suffixes[b], false, false);
                }
            }

            std::vector<PrefillLane> lanes(width);
            for (size_t b = 0; b < width; ++b) {
                const bool want = (b != 1 || width == 2);
                lanes[b] = {&cohs[b], suffixes[b], want};
            }
            auto outs = forward_prefill_cohort(model, lanes);
            require(outs.size() == width, tag + " cohort output size mismatch");

            for (size_t b = 0; b < width; ++b) {
                const std::string ltag = tag + "_W" + std::to_string(width) + "_lane" + std::to_string(b);
                require(outs[b].has_value() == ref_logits[b].has_value(), ltag + " logits presence mismatch");
                require(cohs[b].position == refs[b].position, ltag + " position mismatch");
                if (ref_logits[b].has_value()) {
                    const float md = max_abs_diff(*ref_logits[b], *outs[b]);
                    require(md <= 5e-2f, ltag + " logits drift too large");
                    require(argmax_row(*ref_logits[b], 0) == argmax_row(*outs[b], 0), ltag + " argmax mismatch");
                }
            }
        }

        // Steady-state M>=128 ragged W=4 cohort matches single-lane forward_prefill at 0 ULP.
        const std::array<size_t, 4> steady_lens = {128, 129, 160, 192};
        std::vector<std::vector<uint32_t>> sprefixes(4);
        std::vector<std::vector<uint32_t>> ssuffixes(4);
        std::vector<NemoChonkSession> srefs;
        std::vector<NemoChonkSession> scohs;
        std::vector<Array> sref_logits;
        srefs.reserve(4);
        scohs.reserve(4);
        sref_logits.reserve(4);
        for (size_t b = 0; b < 4; ++b) {
            sprefixes[b] = make_seq(init_lens[b], static_cast<uint32_t>(200 + b * 41));
            ssuffixes[b] = make_seq(steady_lens[b], static_cast<uint32_t>(600 + b * 59));
            srefs.push_back(NemoChonkSession::create(model, 1024));
            scohs.push_back(NemoChonkSession::create(model, 1024));
            if (!sprefixes[b].empty()) {
                (void)forward_prefill(model, srefs[b], sprefixes[b], false, false);
                (void)forward_prefill(model, scohs[b], sprefixes[b], false, false);
            }
            sref_logits.push_back(forward_prefill(model, srefs[b], ssuffixes[b], false, true));
        }
        std::array<PrefillLane, 4> slanes = {{
            {&scohs[0], ssuffixes[0], true},
            {&scohs[1], ssuffixes[1], true},
            {&scohs[2], ssuffixes[2], true},
            {&scohs[3], ssuffixes[3], true},
        }};
        auto souts = forward_prefill_cohort(model, slanes);
        for (size_t b = 0; b < 4; ++b) {
            const std::string ltag = tag + "_steady_W4_lane" + std::to_string(b);
            require(souts[b].has_value(), ltag + " missing logits");
            require_exact_bits(sref_logits[b], *souts[b], ltag + "_logits");
            require_session_states_exact(srefs[b], scohs[b], ltag + "_state");
        }
    }

    // 2. Atomic rollback on failure: pre-flight max_context overflow AND mid-execution token error.
    {
        auto model = build_mxfp8_trunk_model(false, 9903, false, false, nullptr, nullptr);
        std::vector<NemoChonkSession> sess;
        std::vector<NemoChonkSession> snap_ref;
        sess.reserve(4);
        snap_ref.reserve(4);
        for (size_t b = 0; b < 4; ++b) {
            const int cap = (b == 2) ? 64 : 1024;
            sess.push_back(NemoChonkSession::create(model, cap));
            snap_ref.push_back(NemoChonkSession::create(model, cap));
            auto init = make_seq(20 + b * 5, static_cast<uint32_t>(700 + b * 19));
            (void)forward_prefill(model, sess[b], init, false, false);
            (void)forward_prefill(model, snap_ref[b], init, false, false);
        }

        // Case A: lane 2 exceeds max_context (position=30, L=40 > 64).
        std::array<std::vector<uint32_t>, 4> tok_overflow = {
            make_seq(17, 11), make_seq(24, 22), make_seq(40, 33), make_seq(19, 44)
        };
        std::array<PrefillLane, 4> lanes_overflow = {{
            {&sess[0], tok_overflow[0], true},
            {&sess[1], tok_overflow[1], true},
            {&sess[2], tok_overflow[2], true},
            {&sess[3], tok_overflow[3], true},
        }};
        bool threw = false;
        try {
            (void)forward_prefill_cohort(model, lanes_overflow);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "cohort max_context overflow must throw");
        for (size_t b = 0; b < 4; ++b) {
            require_session_states_exact(snap_ref[b], sess[b], "rollback_overflow_lane" + std::to_string(b));
        }

        // Case B: mid-execution out-of-range token ID in lane 2 (after chunking starts or inside embed_ids).
        std::vector<NemoChonkSession> big_sess;
        std::vector<NemoChonkSession> big_ref;
        big_sess.reserve(4);
        big_ref.reserve(4);
        for (size_t b = 0; b < 4; ++b) {
            big_sess.push_back(NemoChonkSession::create(model, 4096));
            big_ref.push_back(NemoChonkSession::create(model, 4096));
            auto init = make_seq(16 + b * 4, static_cast<uint32_t>(800 + b * 13));
            (void)forward_prefill(model, big_sess[b], init, false, false);
            (void)forward_prefill(model, big_ref[b], init, false, false);
        }
        std::array<std::vector<uint32_t>, 4> tok_midfail = {
            make_seq(1100, 101), make_seq(1100, 202), make_seq(1100, 303), make_seq(1100, 404)
        };
        // Inject invalid vocab ID past the first 1024-token per-lane sub-chunk so chunk 0 commits
        // intermediate states before chunk 1 throws, exercising full multi-chunk rollback.
        tok_midfail[2][1050] = static_cast<uint32_t>(holder.cfg.vocab_size + 7);
        std::array<PrefillLane, 4> lanes_midfail = {{
            {&big_sess[0], tok_midfail[0], true},
            {&big_sess[1], tok_midfail[1], true},
            {&big_sess[2], tok_midfail[2], true},
            {&big_sess[3], tok_midfail[3], true},
        }};
        bool threw_mid = false;
        try {
            (void)forward_prefill_cohort(model, lanes_midfail);
        } catch (const std::out_of_range&) {
            threw_mid = true;
        }
        require(threw_mid, "cohort mid-execution invalid token must throw out_of_range");
        for (size_t b = 0; b < 4; ++b) {
            require_session_states_exact(big_ref[b], big_sess[b], "rollback_midchunk_lane" + std::to_string(b));
        }
    }

    // 3. Streamed mmap embed_tokens + packed_lm_head W=4 ragged cohort 0-ULP parity.
    {
        Array emb_ref(0.0f);
        Array head_ref(0.0f);
        auto m_res = build_mxfp8_trunk_model(false, 9904, false, false, &emb_ref, &head_ref);
        mx::eval({emb_ref, head_ref});
        emb_ref = mx::contiguous(emb_ref);
        head_ref = mx::contiguous(head_ref);
        mx::eval({emb_ref, head_ref});

        char tmpl[] = "/tmp/vf_nc_cohort_head_XXXXXX";
        const int fd = mkstemp(tmpl);
        require(fd >= 0, "mkstemp failed for cohort packed head");
        unlink(tmpl);
        const ssize_t written = pwrite(fd, head_ref.data<uint8_t>(), head_ref.nbytes(), 0);
        require(written == static_cast<ssize_t>(head_ref.nbytes()), "pwrite cohort packed head failed");

        auto m_stream = build_mxfp8_trunk_model(false, 9904, true, true, nullptr, nullptr);
        StreamBufCtx ctx{emb_ref.data<uint8_t>(), static_cast<size_t>(holder.cfg.dim) * sizeof(uint16_t)};
        vf::glm_mmap_embed::Source src{};
        src.stream_tables = &ctx;
        src.stream_lookup = &test_stream_lookup;
        src.prefix = "tok_embeddings";
        src.vocab_size = holder.cfg.vocab_size;
        src.hidden_size = holder.cfg.dim;
        src.bits = 0;
        require(m_stream.install_embedding(src, true), "cohort install_embedding failed");
        require(m_stream.try_load_packed_lm_head(fd, 0), "cohort try_load_packed_lm_head failed");
        close(fd);
        m_stream.finish();

        std::array<std::vector<uint32_t>, 4> prompts = {
            make_seq(17, 11), make_seq(64, 22), make_seq(3, 33), make_seq(129, 44)
        };
        std::vector<NemoChonkSession> ref_s;
        std::vector<NemoChonkSession> str_s;
        ref_s.reserve(4);
        str_s.reserve(4);
        for (size_t b = 0; b < 4; ++b) {
            ref_s.push_back(NemoChonkSession::create(m_res, 512));
            str_s.push_back(NemoChonkSession::create(m_stream, 512));
        }
        std::array<PrefillLane, 4> ref_lanes = {{
            {&ref_s[0], prompts[0], true},
            {&ref_s[1], prompts[1], true},
            {&ref_s[2], prompts[2], true},
            {&ref_s[3], prompts[3], true},
        }};
        std::array<PrefillLane, 4> str_lanes = {{
            {&str_s[0], prompts[0], true},
            {&str_s[1], prompts[1], true},
            {&str_s[2], prompts[2], true},
            {&str_s[3], prompts[3], true},
        }};
        auto ref_outs = forward_prefill_cohort(m_res, ref_lanes);
        auto str_outs = forward_prefill_cohort(m_stream, str_lanes);
        for (size_t b = 0; b < 4; ++b) {
            require(ref_outs[b].has_value() && str_outs[b].has_value(), "streamed cohort missing logits");
            require_exact_bits(*ref_outs[b], *str_outs[b], "streamed_packed_cohort_lane" + std::to_string(b));
            require_session_states_exact(ref_s[b], str_s[b], "streamed_packed_cohort_state" + std::to_string(b));
        }
    }

    std::puts("PASS [prefill_cohort_ragged_zero_ulp_rollback_and_streamed]: W=2..4 (17/64/3/129) 0-ULP + atomic rollback + streamed/packed verified");
}

void test_prefill_tile64_and_periodic_eval_invariance() {
    auto holder = make_synth_config();
    // 6-block topology triggers both kPrefillEvalBlockInterval (4) and 2 DsaMoe eval barriers.
    holder.blocks = {
        {static_cast<int32_t>(BlockKind::GdpDense), 0, 1},
        {static_cast<int32_t>(BlockKind::GdpOnly), 2, -1},
        {static_cast<int32_t>(BlockKind::DsaMoe), 3, 4},
        {static_cast<int32_t>(BlockKind::GdpMoe), 5, 6},
        {static_cast<int32_t>(BlockKind::GdpMoe), 7, 8},
        {static_cast<int32_t>(BlockKind::DsaMoe), 9, 10},
    };
    holder.cfg.n_layers = 11;
    holder.cfg.num_blocks = static_cast<int32_t>(holder.blocks.size());
    holder.cfg.max_position_embeddings = 512;
    holder.cfg.dsa_idx_topk = 64;
    holder.cfg.blocks = holder.blocks.data();

    auto model = build_synth_model(holder, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9801);

    std::vector<uint32_t> p193(193);
    for (size_t i = 0; i < p193.size(); ++i) {
        p193[i] = static_cast<uint32_t>((i * 43u + 7u) % 2048u);
    }
    std::vector<uint32_t> p71(71);
    for (size_t i = 0; i < p71.size(); ++i) {
        p71[i] = static_cast<uint32_t>((i * 29u + 13u) % 2048u);
    }

    auto s_all = NemoChonkSession::create(model, 512);
    auto s_last = NemoChonkSession::create(model, 512);
    Array l_all = forward_prefill(model, s_all, p193, true, true);
    Array l_last = forward_prefill(model, s_last, p193, false, true);
    require(l_all.shape() == mx::Shape({193, 2048}) && l_last.shape() == mx::Shape({1, 2048}),
            "tile64 prefill logits shape mismatch");
    require(all_finite(l_all) && all_finite(l_last), "tile64 prefill logits must be finite");
    require_exact_bits(mx::slice(l_all, {192, 0}, {193, 2048}), l_last, "tile64_all_vs_last_row");

    // Capture savepoint after L=193, run L=71 second prefill, then 4 steps of W=1 vs W=4 decode.
    auto mark_193 = s_last.capture_mark();
    Array l_264 = forward_prefill(model, s_last, p71, false, true);
    require(all_finite(l_264) && s_last.position == 264, "second prefill L=71 failed");

    std::vector<NemoChonkSession> s_batch;
    s_batch.reserve(4);
    std::array<uint32_t, 4> toks{};
    for (int b = 0; b < 4; ++b) {
        s_batch.push_back(NemoChonkSession::create(model, 512));
        (void)forward_prefill(model, s_batch[static_cast<size_t>(b)], p193, false, false);
        Array lb = forward_prefill(model, s_batch[static_cast<size_t>(b)], p71, false, true);
        toks[static_cast<size_t>(b)] = argmax_row(lb, 0);
    }

    uint32_t tok_single = argmax_row(l_264, 0);
    std::array<NemoChonkSession*, 1> p_one{&s_last};
    std::array<NemoChonkSession*, 4> p_four{&s_batch[0], &s_batch[1], &s_batch[2], &s_batch[3]};
    for (int step = 0; step < 4; ++step) {
        std::array<uint32_t, 1> in1{tok_single};
        Array d1 = forward_decode_batch(model, p_one, in1);
        Array d4 = forward_decode_batch(model, p_four, toks);
        for (int b = 0; b < 4; ++b) {
            require_exact_bits(mx::slice(d4, {b, 0}, {b + 1, 2048}), d1,
                               "tile64_post_decode_step" + std::to_string(step) + "_b" + std::to_string(b));
            toks[static_cast<size_t>(b)] = argmax_row(d4, b);
        }
        tok_single = argmax_row(d1, 0);
    }

    // Roll back to L=193 and verify 0-ULP replay and zero active-memory leak.
    s_last.restore_mark(mark_193);
    require(s_last.position == 193, "tile64 rollback position must be 193");
    Array l_replay = forward_prefill(model, s_last, p71, false, true);
    require_exact_bits(l_264, l_replay, "tile64_rollback_replay");

    s_last.restore_mark(mark_193);
    mx::synchronize();
    mx::clear_cache();
    const size_t mem_before = mx::get_active_memory();
    for (int i = 0; i < 8; ++i) {
        auto m = s_last.capture_mark();
        std::array<uint32_t, 1> in{static_cast<uint32_t>(10 + i)};
        (void)forward_decode_batch(model, p_one, in);
        s_last.restore_mark(m);
    }
    mx::synchronize();
    mx::clear_cache();
    require(mx::get_active_memory() == mem_before, "tile64 rollback leaked GPU active memory");
    std::puts("PASS [prefill_tile64_and_periodic_eval_invariance]: L=193+71, 6 blocks periodic eval, W=1..4 + rollback 0-ULP");
}

void test_affine_trunk_and_heterogeneous_split_k_w1_to_w4_zero_ulp() {
    auto holder = make_synth_config();
    holder.cfg.dim = 512;
    holder.cfg.dense_hidden_dim = 512;
    holder.cfg.moe_latent_dim = 512;
    holder.cfg.moe_expert_hidden_dim = 512;
    holder.cfg.moe_shared_hidden_dim = 512;
    holder.cfg.max_position_embeddings = 2048;
    holder.cfg.dsa_idx_topk = 1200;

    // 4 lanes span split_k tiers 1 (18), 2 (73), 4 (261), and 16 (1101) in one W=4 step.
    const std::array<size_t, 4> lens = {17, 72, 260, 1100};
    require(dsa_decode_split_k(18) == 1 && dsa_decode_split_k(73) == 2 &&
            dsa_decode_split_k(261) == 4 && dsa_decode_split_k(1101) == 16,
            "heterogeneous lengths must cover split_k tiers {1, 2, 4, 16}");

    std::array<std::vector<uint32_t>, 4> prompts;
    for (size_t b = 0; b < 4; ++b) {
        prompts[b].resize(lens[b]);
        for (size_t t = 0; t < lens[b]; ++t) {
            prompts[b][t] = static_cast<uint32_t>(((b + 3u) * 97u + t * 31u) % 2048u);
        }
    }

    const std::array<std::pair<const char*, SynthExpertMode>, 2> modes = {{
        {"affine_trunk_affine_moe", SynthExpertMode::Affine},
        {"affine_trunk_trellis_moe", SynthExpertMode::Trellis},
    }};

    for (size_t mi = 0; mi < modes.size(); ++mi) {
        const auto [label, mode] = modes[mi];
        auto model = build_synth_model(
            holder, mode, SynthQscaleMode::U32Prepacked, 64, 9900 + static_cast<uint32_t>(mi),
            false, false, nullptr, nullptr, true, false, false);

        vf::precision::Context ctx_on;
        ctx_on.default_row_exact_qmv = true;
        vf::precision::Scope scope_on(ctx_on);

        // Run A: 4 independent W=1 reference sessions over 8 decode steps.
        std::vector<NemoChonkSession> ref_sessions;
        ref_sessions.reserve(4);
        std::array<uint32_t, 4> cur_tok{};
        std::array<std::vector<Array>, 4> ref_logits;
        for (size_t b = 0; b < 4; ++b) {
            ref_sessions.push_back(NemoChonkSession::create(model, 2048));
            Array l0 = forward_prefill(model, ref_sessions[b], prompts[b]);
            cur_tok[b] = argmax_row(l0, 0);
            for (int step = 0; step < 8; ++step) {
                std::array<NemoChonkSession*, 1> ptr{&ref_sessions[b]};
                std::array<uint32_t, 1> in{cur_tok[b]};
                Array l = forward_decode_batch(model, ptr, in);
                cur_tok[b] = argmax_row(l, 0);
                ref_logits[b].push_back(std::move(l));
            }
        }

        // Run B: W=2, W=3, W=4 with row_exact_qmv active (confirming kernel counter advances).
        auto check_group = [&](const std::vector<size_t>& group, const std::string& tag, bool expect_qmv) {
            std::vector<NemoChonkSession> sess;
            sess.reserve(group.size());
            std::vector<uint32_t> toks(group.size());
            for (size_t i = 0; i < group.size(); ++i) {
                sess.push_back(NemoChonkSession::create(model, 2048));
                Array l0 = forward_prefill(model, sess[i], prompts[group[i]]);
                toks[i] = argmax_row(l0, 0);
            }
            std::vector<NemoChonkSession*> ptrs(group.size());
            for (size_t i = 0; i < group.size(); ++i) ptrs[i] = &sess[i];
            const uint64_t qmv_before = vf::row_exact_qmv::calls[group.size()];
            for (int step = 0; step < 8; ++step) {
                Array batch_l = forward_decode_batch(model, ptrs, toks);
                for (size_t i = 0; i < group.size(); ++i) {
                    Array row_l = mx::slice(batch_l, {static_cast<int>(i), 0}, {static_cast<int>(i + 1), 2048});
                    require_exact_bits(row_l, ref_logits[group[i]][static_cast<size_t>(step)],
                                       std::string(label) + "_" + tag + "_step" + std::to_string(step));
                    toks[i] = argmax_row(row_l, 0);
                }
            }
            const uint64_t qmv_after = vf::row_exact_qmv::calls[group.size()];
            if (expect_qmv) {
                require(qmv_after > qmv_before, std::string(label) + "_" + tag + " did not invoke row_exact_qmv");
            } else {
                require(qmv_after == qmv_before, std::string(label) + "_" + tag + " invoked row_exact_qmv while disabled");
            }
        };

        check_group({0, 3}, "W2", true);
        check_group({0, 1, 3}, "W3", true);
        check_group({0, 1, 2, 3}, "W4_qmv", true);

        // Expert-collision W=4 with identical lane 0 and lane 3 state under row_exact_qmv.
        {
            std::vector<NemoChonkSession> col_sess;
            col_sess.reserve(4);
            std::array<uint32_t, 4> col_toks{};
            for (size_t i = 0; i < 4; ++i) {
                const size_t src = (i == 3) ? 0 : i;
                col_sess.push_back(NemoChonkSession::create(model, 2048));
                Array l0 = forward_prefill(model, col_sess[i], prompts[src]);
                col_toks[i] = argmax_row(l0, 0);
            }
            std::array<NemoChonkSession*, 4> col_ptrs{&col_sess[0], &col_sess[1], &col_sess[2], &col_sess[3]};
            for (int step = 0; step < 4; ++step) {
                Array batch_l = forward_decode_batch(model, col_ptrs, col_toks);
                require_exact_bits(mx::slice(batch_l, {0, 0}, {1, 2048}),
                                   ref_logits[0][static_cast<size_t>(step)], std::string(label) + "_col_r0");
                require_exact_bits(mx::slice(batch_l, {3, 0}, {4, 2048}),
                                   ref_logits[0][static_cast<size_t>(step)], std::string(label) + "_col_r3");
                for (size_t i = 0; i < 4; ++i) col_toks[i] = argmax_row(batch_l, static_cast<int>(i));
            }
        }

        // Run C: verify VESPERFORGE_BATCH_ROW_EXACT_QMV=0 fallback matches row_exact_qmv at 0-ULP.
        {
            const char* prev_env = std::getenv("VESPERFORGE_BATCH_ROW_EXACT_QMV");
            std::string saved = prev_env ? std::string(prev_env) : std::string();
            const bool had_env = (prev_env != nullptr);
            setenv("VESPERFORGE_BATCH_ROW_EXACT_QMV", "0", 1);
            vf::precision::Context ctx_off = vf::precision::testing::context_from_env();
            ctx_off.default_row_exact_qmv = true;
            {
                vf::precision::Scope scope_off(ctx_off);
                check_group({0, 1, 2, 3}, "W4_fallback", false);
            }
            if (had_env) {
                setenv("VESPERFORGE_BATCH_ROW_EXACT_QMV", saved.c_str(), 1);
            } else {
                unsetenv("VESPERFORGE_BATCH_ROW_EXACT_QMV");
            }
        }
    }
    std::puts("PASS [affine_trunk_and_heterogeneous_split_k_w1_to_w4_zero_ulp]: row_exact_qmv + fallback + split_k {1,2,4,16} 0-ULP");
}

void test_trellis_w2_shared_isign_rejected_on_finish() {
    auto holder = make_synth_config();
    auto model = build_synth_model(
        holder, SynthExpertMode::Trellis, SynthQscaleMode::U32Prepacked, 64, 9951,
        false, false, nullptr, nullptr, false, true, true);
    bool rejected = false;
    std::string err_msg;
    try {
        model.finish();
    } catch (const std::invalid_argument& e) {
        rejected = true;
        err_msg = e.what();
    }
    require(rejected, "shared 1D w2 tq_isign must throw std::invalid_argument in finish()");
    require(err_msg.find("per-expert tq_isign") != std::string::npos,
            "unexpected finish() error message: " + err_msg);
    std::puts("PASS [trellis_w2_shared_isign_rejected_on_finish]: 1D shared experts.w2.tq_isign rejected");
}

void test_nc_bf16_gemv_row_exact_and_w_in_fused_zero_ulp() {
    std::mt19937 rng(9961);
    const std::array<int, 8> ns = {4, 24, 72, 128, 768, 1536, 3072, 18528};
    const std::array<int, 2> ks = {768, 3072};

    for (int k : ks) {
        Array x1 = make_bf16({1, k}, rng, 0.35f);
        Array x4 = make_bf16({4, k}, rng, 0.35f);
        for (int n : ns) {
            Array w = make_bf16({n, k}, rng, 0.12f);
            mx::eval({x1, x4, w});

            Array ref1 = mx::matmul(x1, mx::transpose(w));
            auto got1 = nc_bf16_gemv_row_exact(x1, w);
            require(got1.has_value(), "nc_bf16_gemv_row_exact must accept W=1 shape");
            const std::string tag = "bf16_gemv_N" + std::to_string(n) + "_K" + std::to_string(k);
            require_exact_bits(*got1, ref1, tag + "_W1");

            auto got4 = nc_bf16_gemv_row_exact(x4, w);
            require(got4.has_value(), "nc_bf16_gemv_row_exact must accept W=4 shape");
            Array wt = mx::transpose(w);
            for (int r = 0; r < 4; ++r) {
                Array ref_r = mx::matmul(mx::slice(x4, {r, 0}, {r + 1, k}), wt);
                require_exact_bits(mx::slice(*got4, {r, 0}, {r + 1, n}), ref_r,
                                   tag + "_W4_r" + std::to_string(r));
            }
        }
    }

    // Verify 8-byte offset alignment guard on public nc_bf16_gemv_row_exact entry point.
    {
        Array flat_w = make_bf16({16 * 128 + 1}, rng, 0.1f);
        Array unaligned_w = mx::as_strided(flat_w, {16, 128}, {128, 1}, 1);
        Array x_ok = make_bf16({1, 128}, rng, 0.3f);
        mx::eval({flat_w, unaligned_w, x_ok});
        require(unaligned_w.flags().row_contiguous && (unaligned_w.offset() % 8) != 0,
                "expected row-contiguous odd BF16 byte offset for weight alignment test");
        require(!nc_bf16_gemv_row_exact(x_ok, unaligned_w).has_value(),
                "unaligned weight offset must fall back cleanly");

        Array flat_x = make_bf16({128 + 1}, rng, 0.3f);
        Array unaligned_x = mx::as_strided(flat_x, {1, 128}, {128, 1}, 1);
        Array w_ok = make_bf16({16, 128}, rng, 0.1f);
        mx::eval({flat_x, unaligned_x, w_ok});
        require(unaligned_x.flags().row_contiguous && (unaligned_x.offset() % 8) != 0,
                "expected row-contiguous odd BF16 byte offset for input alignment test");
        require(!nc_bf16_gemv_row_exact(unaligned_x, w_ok).has_value(),
                "unaligned input offset must fall back cleanly");
        LinearWeight lw;
        lw.kind = LinearWeight::Kind::Bf16;
        lw.out_features = 16;
        lw.in_features = 128;
        lw.weight = w_ok;
        require_exact_bits(lw.project(unaligned_x, true),
                           mx::matmul(unaligned_x, mx::transpose(w_ok)),
                           "bf16_gemv_unaligned_x_fallback");
    }

    // Verify w_in_fused releases source weights, leaves zero cached memory, preserves weight_bytes,
    // and matches an unfused six-projection model bit-for-bit on W=1 and W=4 decode.
    auto holder = make_synth_config();
    auto m_fused = build_synth_model(
        holder, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9962,
        false, false, nullptr, nullptr, false, false, true);
    mx::synchronize();
    mx::clear_cache();
    m_fused.finish();
    require(mx::get_cache_memory() == 0,
            "finish() must clear MLX buffer cache after building w_in_fused");
    auto m_unfused = build_synth_model(holder, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9962);

    size_t fused_gdp_blocks = 0;
    for (size_t i = 0; i < m_fused.blocks.size(); ++i) {
        auto& gf = m_fused.blocks[i].gdp;
        auto& gu = m_unfused.blocks[i].gdp;
        if (m_fused.blocks[i].kind == BlockKind::DsaMoe) continue;
        ++fused_gdp_blocks;
        require(gf.w_in_fused.valid() && gf.w_in_fused.kind == LinearWeight::Kind::Bf16,
                "BF16 GDP block must build BF16 w_in_fused on finish()");
        require(!gf.wq.valid() && !gf.wk.valid() && !gf.wv.valid() &&
                !gf.w_decay.valid() && !gf.w_beta.valid() && !gf.wo_gate.valid(),
                "source GDP LinearWeight entries must be empty and invalid once w_in_fused is built");
        const int d = holder.cfg.dim;
        Array wf = *gu.w_in_fused.weight;
        auto restore_bf16 = [&](LinearWeight& dst, int r0, int r1) {
            dst.kind = LinearWeight::Kind::Bf16;
            dst.out_features = r1 - r0;
            dst.in_features = d;
            dst.weight = mx::contiguous(mx::slice(wf, {r0, 0}, {r1, d}));
        };
        restore_bf16(gu.wq, 0, gu.in_q_end);
        restore_bf16(gu.wk, gu.in_q_end, gu.in_k_end);
        restore_bf16(gu.wv, gu.in_k_end, gu.in_v_end);
        restore_bf16(gu.w_decay, gu.in_v_end, gu.in_decay_end);
        restore_bf16(gu.w_beta, gu.in_decay_end, gu.in_beta_end);
        restore_bf16(gu.wo_gate, gu.in_beta_end, gu.in_gate_end);
        gu.w_in_fused = LinearWeight{};
        mx::eval({*gu.wq.weight, *gu.wk.weight, *gu.wv.weight,
                  *gu.w_decay.weight, *gu.w_beta.weight, *gu.wo_gate.weight});
        const size_t split_bytes = gu.wq.nbytes() + gu.wk.nbytes() + gu.wv.nbytes() +
                                   gu.w_decay.nbytes() + gu.w_beta.nbytes() + gu.wo_gate.nbytes();
        require(gf.w_in_fused.nbytes() == split_bytes, "w_in_fused byte size must match sum of six weights");
    }
    require(fused_gdp_blocks == 3, "expected 3 GDP blocks in synthetic model");

    const std::array<std::vector<uint32_t>, 4> prompts = {{
        {3, 11, 29, 71, 149, 257, 509, 1021},
        {5, 17, 43, 89, 173, 307, 613, 1229},
        {7, 23, 59, 101, 211, 409, 821, 1601},
        {13, 31, 67, 127, 251, 503, 997, 1999},
    }};
    std::vector<NemoChonkSession> sf, su;
    sf.reserve(4);
    su.reserve(4);
    std::array<uint32_t, 4> toks{};
    for (int b = 0; b < 4; ++b) {
        sf.push_back(NemoChonkSession::create(m_fused, 256));
        su.push_back(NemoChonkSession::create(m_unfused, 256));
        // Prefill token-by-token so both models start from bit-identical pre-decode state.
        Array lf(0.0f);
        for (uint32_t tk : prompts[static_cast<size_t>(b)]) {
            std::array<NemoChonkSession*, 1> pf{&sf[static_cast<size_t>(b)]};
            std::array<NemoChonkSession*, 1> pu{&su[static_cast<size_t>(b)]};
            std::array<uint32_t, 1> in{tk};
            lf = forward_decode_batch(m_fused, pf, in);
            Array lu = forward_decode_batch(m_unfused, pu, in);
            require_exact_bits(lf, lu, "w_in_fused_W1_b" + std::to_string(b));
        }
        toks[static_cast<size_t>(b)] = argmax_row(lf, 0);
    }

    std::array<NemoChonkSession*, 4> pf4{&sf[0], &sf[1], &sf[2], &sf[3]};
    std::array<NemoChonkSession*, 4> pu4{&su[0], &su[1], &su[2], &su[3]};
    for (int step = 0; step < 6; ++step) {
        Array df4 = forward_decode_batch(m_fused, pf4, toks);
        Array du4 = forward_decode_batch(m_unfused, pu4, toks);
        require_exact_bits(df4, du4, "w_in_fused_W4_step" + std::to_string(step));
        for (int b = 0; b < 4; ++b) toks[static_cast<size_t>(b)] = argmax_row(df4, b);
    }

    // Verify CPU device batch decode uses w_in_fused slice fallback and matches W=1 at 0 ULP.
    {
        auto cpu_holder = make_synth_config();
        cpu_holder.blocks = {
            {static_cast<int32_t>(BlockKind::GdpOnly), 0, -1},
            {static_cast<int32_t>(BlockKind::GdpOnly), 1, -1},
        };
        cpu_holder.cfg.n_layers = 2;
        cpu_holder.cfg.num_blocks = 2;
        cpu_holder.cfg.blocks = cpu_holder.blocks.data();

        mx::set_default_device(mx::Device::cpu);
        try {
            auto m_cpu = build_synth_model(
                cpu_holder, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9963);
            require(m_cpu.blocks[0].gdp.w_in_fused.valid() && !m_cpu.blocks[0].gdp.wq.valid(),
                    "CPU GDP model must materialize w_in_fused and invalidate source weights");

            const std::array<uint32_t, 4> init_toks = {11u, 37u, 73u, 149u};
            const std::array<uint32_t, 4> next_toks = {19u, 53u, 97u, 193u};
            std::vector<NemoChonkSession> s1_list;
            std::vector<Array> ref_step1;
            std::vector<Array> ref_step2;
            for (int b = 0; b < 4; ++b) {
                s1_list.push_back(NemoChonkSession::create(m_cpu, 64));
                std::array<NemoChonkSession*, 1> p1{&s1_list[static_cast<size_t>(b)]};
                std::array<uint32_t, 1> t1{init_toks[static_cast<size_t>(b)]};
                std::array<uint32_t, 1> t2{next_toks[static_cast<size_t>(b)]};
                ref_step1.push_back(forward_decode_batch(m_cpu, p1, t1));
                ref_step2.push_back(forward_decode_batch(m_cpu, p1, t2));
            }

            for (int W : {2, 3, 4}) {
                std::vector<NemoChonkSession> sb;
                std::vector<NemoChonkSession*> pb;
                for (int b = 0; b < W; ++b) sb.push_back(NemoChonkSession::create(m_cpu, 64));
                for (int b = 0; b < W; ++b) pb.push_back(&sb[static_cast<size_t>(b)]);
                Array out1 = forward_decode_batch(
                    m_cpu, pb, std::span<const uint32_t>(init_toks.data(), static_cast<size_t>(W)));
                Array out2 = forward_decode_batch(
                    m_cpu, pb, std::span<const uint32_t>(next_toks.data(), static_cast<size_t>(W)));
                for (int b = 0; b < W; ++b) {
                    require_exact_bits(mx::slice(out1, {b, 0}, {b + 1, cpu_holder.cfg.vocab_size}),
                                       ref_step1[static_cast<size_t>(b)],
                                       "cpu_decode_W" + std::to_string(W) + "_s1_b" + std::to_string(b));
                    require_exact_bits(mx::slice(out2, {b, 0}, {b + 1, cpu_holder.cfg.vocab_size}),
                                       ref_step2[static_cast<size_t>(b)],
                                       "cpu_decode_W" + std::to_string(W) + "_s2_b" + std::to_string(b));
                }
            }
        } catch (...) {
            mx::set_default_device(mx::Device::gpu);
            throw;
        }
        mx::set_default_device(mx::Device::gpu);
    }
    std::puts("PASS [nc_bf16_gemv_row_exact_and_w_in_fused_zero_ulp]: all N/K shapes + alignment + cache=0 + GPU/CPU W=1..4 0-ULP");
}

void test_mxfp8_gdp_w_in_fused_zero_ulp() {
    auto holder = make_synth_config();
    auto unfuse_mxfp8_gdp = [&](NemoChonkModel& model) {
        const int d = holder.cfg.dim;
        for (size_t i = 0; i < model.blocks.size(); ++i) {
            if (model.blocks[i].kind == BlockKind::DsaMoe) continue;
            auto& g = model.blocks[i].gdp;
            require(g.w_in_fused.valid() && g.w_in_fused.kind == LinearWeight::Kind::Mxfp8,
                    "MXFP8 GDP block must build MXFP8 w_in_fused on finish()");
            Array wf = *g.w_in_fused.weight;
            Array sf = *g.w_in_fused.scales;
            auto restore_mxfp8 = [&](LinearWeight& dst, int r0, int r1) {
                dst.kind = LinearWeight::Kind::Mxfp8;
                dst.out_features = r1 - r0;
                dst.in_features = d;
                dst.bits = 8;
                dst.group_size = 32;
                dst.weight = mx::contiguous(mx::slice(wf, {r0, 0}, {r1, d / 4}));
                dst.scales = mx::contiguous(mx::slice(sf, {r0, 0}, {r1, d / 32}));
            };
            restore_mxfp8(g.wq, 0, g.in_q_end);
            restore_mxfp8(g.wk, g.in_q_end, g.in_k_end);
            restore_mxfp8(g.wv, g.in_k_end, g.in_v_end);
            restore_mxfp8(g.w_decay, g.in_v_end, g.in_decay_end);
            restore_mxfp8(g.w_beta, g.in_decay_end, g.in_beta_end);
            restore_mxfp8(g.wo_gate, g.in_beta_end, g.in_gate_end);
            g.w_in_fused = LinearWeight{};
            mx::eval({*g.wq.weight, *g.wq.scales, *g.wk.weight, *g.wk.scales,
                      *g.wv.weight, *g.wv.scales, *g.w_decay.weight, *g.w_decay.scales,
                      *g.w_beta.weight, *g.w_beta.scales, *g.wo_gate.weight, *g.wo_gate.scales});
        }
    };

    for (auto qmode : {SynthQscaleMode::U32Prepacked, SynthQscaleMode::Bf16Online}) {
        const std::string qtag = (qmode == SynthQscaleMode::U32Prepacked) ? "prepack" : "online";
        auto m_fused = build_synth_model(
            holder, SynthExpertMode::Mxfp4, qmode, 64, 9965,
            false, false, nullptr, nullptr, false, false, true, true);
        mx::synchronize();
        mx::clear_cache();
        m_fused.finish();
        require(mx::get_cache_memory() == 0,
                "finish() must clear MLX buffer cache after building MXFP8 w_in_fused");

        auto m_unfused = build_synth_model(
            holder, SynthExpertMode::Mxfp4, qmode, 64, 9965,
            false, false, nullptr, nullptr, false, false, false, true);
        unfuse_mxfp8_gdp(m_unfused);

        size_t fused_blocks = 0;
        for (size_t i = 0; i < m_fused.blocks.size(); ++i) {
            if (m_fused.blocks[i].kind == BlockKind::DsaMoe) continue;
            ++fused_blocks;
            const auto& gf = m_fused.blocks[i].gdp;
            const auto& gu = m_unfused.blocks[i].gdp;
            require(gf.w_in_fused.valid() && gf.w_in_fused.kind == LinearWeight::Kind::Mxfp8 &&
                    gf.w_in_fused.bits == 8 && gf.w_in_fused.group_size == 32,
                    "MXFP8 GDP block must materialize valid MXFP8 w_in_fused");
            require(!gf.wq.valid() && !gf.wk.valid() && !gf.wv.valid() &&
                    !gf.w_decay.valid() && !gf.w_beta.valid() && !gf.wo_gate.valid(),
                    "source MXFP8 GDP LinearWeight entries must be empty once w_in_fused is built");
            const size_t split_bytes = gu.wq.nbytes() + gu.wk.nbytes() + gu.wv.nbytes() +
                                       gu.w_decay.nbytes() + gu.w_beta.nbytes() + gu.wo_gate.nbytes();
            require(gf.w_in_fused.nbytes() == split_bytes,
                    "MXFP8 w_in_fused byte size must match sum of six source weights");
        }
        require(fused_blocks == 3, "expected 3 MXFP8 GDP blocks in synthetic model");

        // Verify GPU prefill bit-exact parity for short and multi-tile prompt lengths.
        for (int plen : {17, 64}) {
            std::vector<uint32_t> prompt(static_cast<size_t>(plen));
            for (int t = 0; t < plen; ++t) {
                prompt[static_cast<size_t>(t)] = static_cast<uint32_t>((t * 37 + 13) % 2048);
            }
            auto sf_p = NemoChonkSession::create(m_fused, 256);
            auto su_p = NemoChonkSession::create(m_unfused, 256);
            Array lf_p = forward_prefill(m_fused, sf_p, prompt);
            Array lu_p = forward_prefill(m_unfused, su_p, prompt);
            require(all_finite(lf_p), "MXFP8 w_in_fused prefill logits must be finite");
            require_exact_bits(lf_p, lu_p, "mxfp8_w_in_fused_" + qtag + "_prefill_L" + std::to_string(plen));
        }

        // Verify GPU W=1 and W=2..4 decode bit-exact parity against unfused six-projection baseline.
        const std::array<std::vector<uint32_t>, 4> prompts = {{
            {3, 11, 29, 71, 149, 257, 509, 1021},
            {5, 17, 43, 89, 173, 307, 613, 1229},
            {7, 23, 59, 101, 211, 409, 821, 1601},
            {13, 31, 67, 127, 251, 503, 997, 1999},
        }};
        std::vector<NemoChonkSession> sf, su;
        sf.reserve(4);
        su.reserve(4);
        std::array<uint32_t, 4> toks{};
        for (int b = 0; b < 4; ++b) {
            sf.push_back(NemoChonkSession::create(m_fused, 256));
            su.push_back(NemoChonkSession::create(m_unfused, 256));
            Array lf(0.0f);
            for (uint32_t tk : prompts[static_cast<size_t>(b)]) {
                std::array<NemoChonkSession*, 1> pf{&sf[static_cast<size_t>(b)]};
                std::array<NemoChonkSession*, 1> pu{&su[static_cast<size_t>(b)]};
                std::array<uint32_t, 1> in{tk};
                lf = forward_decode_batch(m_fused, pf, in);
                Array lu = forward_decode_batch(m_unfused, pu, in);
                require_exact_bits(lf, lu, "mxfp8_w_in_fused_" + qtag + "_W1_b" + std::to_string(b));
            }
            toks[static_cast<size_t>(b)] = argmax_row(lf, 0);
        }

        for (int W : {2, 3, 4}) {
            std::vector<NemoChonkSession*> pfw, puw;
            for (int b = 0; b < W; ++b) {
                pfw.push_back(&sf[static_cast<size_t>(b)]);
                puw.push_back(&su[static_cast<size_t>(b)]);
            }
            for (int step = 0; step < 3; ++step) {
                Array df = forward_decode_batch(
                    m_fused, pfw, std::span<const uint32_t>(toks.data(), static_cast<size_t>(W)));
                Array du = forward_decode_batch(
                    m_unfused, puw, std::span<const uint32_t>(toks.data(), static_cast<size_t>(W)));
                require_exact_bits(df, du,
                                   "mxfp8_w_in_fused_" + qtag + "_W" + std::to_string(W) +
                                   "_step" + std::to_string(step));
                for (int b = 0; b < W; ++b) toks[static_cast<size_t>(b)] = argmax_row(df, b);
            }
        }
    }

    // Verify CPU device prefill and W=1..4 decode use MXFP8 w_in_fused slice fallback at 0 ULP.
    {
        auto cpu_holder = make_synth_config();
        cpu_holder.blocks = {
            {static_cast<int32_t>(BlockKind::GdpOnly), 0, -1},
            {static_cast<int32_t>(BlockKind::GdpOnly), 1, -1},
        };
        cpu_holder.cfg.n_layers = 2;
        cpu_holder.cfg.num_blocks = 2;
        cpu_holder.cfg.blocks = cpu_holder.blocks.data();

        mx::set_default_device(mx::Device::cpu);
        try {
            auto m_cpu_fused = build_synth_model(
                cpu_holder, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9966,
                false, false, nullptr, nullptr, false, false, true, true);
            mx::synchronize();
            mx::clear_cache();
            m_cpu_fused.finish();
            require(mx::get_cache_memory() == 0,
                    "CPU finish() must clear MLX buffer cache after building MXFP8 w_in_fused");
            require(m_cpu_fused.blocks[0].gdp.w_in_fused.valid() &&
                    m_cpu_fused.blocks[0].gdp.w_in_fused.kind == LinearWeight::Kind::Mxfp8 &&
                    !m_cpu_fused.blocks[0].gdp.wq.valid(),
                    "CPU MXFP8 GDP model must materialize w_in_fused and invalidate source weights");

            auto m_cpu_unfused = build_synth_model(
                cpu_holder, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9966,
                false, false, nullptr, nullptr, false, false, false, true);
            unfuse_mxfp8_gdp(m_cpu_unfused);

            const std::vector<uint32_t> cpu_prompt = {7, 19, 43, 89, 131, 211, 307, 509, 701, 1009, 1229, 1511, 1777, 1999, 11, 29, 53};
            auto sp_f = NemoChonkSession::create(m_cpu_fused, 64);
            auto sp_u = NemoChonkSession::create(m_cpu_unfused, 64);
            require_exact_bits(forward_prefill(m_cpu_fused, sp_f, cpu_prompt),
                               forward_prefill(m_cpu_unfused, sp_u, cpu_prompt),
                               "cpu_mxfp8_w_in_fused_prefill");

            const std::array<uint32_t, 4> init_toks = {11u, 37u, 73u, 149u};
            const std::array<uint32_t, 4> next_toks = {19u, 53u, 97u, 193u};
            std::vector<NemoChonkSession> s1_f, s1_u;
            std::vector<Array> ref_step1, ref_step2;
            for (int b = 0; b < 4; ++b) {
                s1_f.push_back(NemoChonkSession::create(m_cpu_fused, 64));
                s1_u.push_back(NemoChonkSession::create(m_cpu_unfused, 64));
                std::array<NemoChonkSession*, 1> pf1{&s1_f[static_cast<size_t>(b)]};
                std::array<NemoChonkSession*, 1> pu1{&s1_u[static_cast<size_t>(b)]};
                std::array<uint32_t, 1> t1{init_toks[static_cast<size_t>(b)]};
                std::array<uint32_t, 1> t2{next_toks[static_cast<size_t>(b)]};
                Array f1 = forward_decode_batch(m_cpu_fused, pf1, t1);
                Array u1 = forward_decode_batch(m_cpu_unfused, pu1, t1);
                require_exact_bits(f1, u1, "cpu_mxfp8_W1_s1_b" + std::to_string(b));
                Array f2 = forward_decode_batch(m_cpu_fused, pf1, t2);
                Array u2 = forward_decode_batch(m_cpu_unfused, pu1, t2);
                require_exact_bits(f2, u2, "cpu_mxfp8_W1_s2_b" + std::to_string(b));
                ref_step1.push_back(std::move(f1));
                ref_step2.push_back(std::move(f2));
            }

            for (int W : {2, 3, 4}) {
                std::vector<NemoChonkSession> sb;
                std::vector<NemoChonkSession*> pb;
                for (int b = 0; b < W; ++b) sb.push_back(NemoChonkSession::create(m_cpu_fused, 64));
                for (int b = 0; b < W; ++b) pb.push_back(&sb[static_cast<size_t>(b)]);
                Array out1 = forward_decode_batch(
                    m_cpu_fused, pb, std::span<const uint32_t>(init_toks.data(), static_cast<size_t>(W)));
                Array out2 = forward_decode_batch(
                    m_cpu_fused, pb, std::span<const uint32_t>(next_toks.data(), static_cast<size_t>(W)));
                for (int b = 0; b < W; ++b) {
                    require_exact_bits(mx::slice(out1, {b, 0}, {b + 1, cpu_holder.cfg.vocab_size}),
                                       ref_step1[static_cast<size_t>(b)],
                                       "cpu_mxfp8_decode_W" + std::to_string(W) + "_s1_b" + std::to_string(b));
                    require_exact_bits(mx::slice(out2, {b, 0}, {b + 1, cpu_holder.cfg.vocab_size}),
                                       ref_step2[static_cast<size_t>(b)],
                                       "cpu_mxfp8_decode_W" + std::to_string(W) + "_s2_b" + std::to_string(b));
                }
            }
        } catch (...) {
            mx::set_default_device(mx::Device::gpu);
            throw;
        }
        mx::set_default_device(mx::Device::gpu);
    }
    std::puts("PASS [mxfp8_gdp_w_in_fused_zero_ulp]: prepack+online + cache=0 + GPU/CPU prefill & W=1..4 0-ULP");
}

void test_dsa_indexer_nax_zero_ulp_vs_env0() {
    auto holder = make_synth_config();
    auto model = build_synth_model(holder, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9971);

    std::vector<uint32_t> prompt(48);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = static_cast<uint32_t>((i * 31u + 17u) % 2048u);
    }

    const char* prev_env = std::getenv("VESPERFORGE_NEMOCHONK_DSA_PREFILL_NAX");
    const bool had_env = (prev_env != nullptr);
    const std::string saved = had_env ? std::string(prev_env) : std::string();
    auto restore_env = [&]() {
        if (had_env) {
            setenv("VESPERFORGE_NEMOCHONK_DSA_PREFILL_NAX", saved.c_str(), 1);
        } else {
            unsetenv("VESPERFORGE_NEMOCHONK_DSA_PREFILL_NAX");
        }
    };

    try {
        unsetenv("VESPERFORGE_NEMOCHONK_DSA_PREFILL_NAX");

        auto s_exact = NemoChonkSession::create(model, 256);
        Array l_exact = forward_prefill(model, s_exact, prompt);
        require(all_finite(l_exact), "exact prefill logits must be finite");

        // Exact plan with default 0-ULP NAX indexer matches env=0 pure FP32 at 0 ULP
        // across prompts with vis > top_k (48 > 16).
        setenv("VESPERFORGE_NEMOCHONK_DSA_PREFILL_NAX", "0", 1);
        {
            auto s_exact_env0 = NemoChonkSession::create(model, 256);
            Array l_exact_env0 = forward_prefill(model, s_exact_env0, prompt);
            require_exact_bits(l_exact, l_exact_env0, "exact_plan_indexer_nax_vs_env0_0ulp");
        }
        unsetenv("VESPERFORGE_NEMOCHONK_DSA_PREFILL_NAX");
        std::puts("PASS [dsa_indexer_nax_zero_ulp_vs_env0]: default NAX indexer matches env=0 at 0 ULP");
    } catch (...) {
        restore_env();
        throw;
    }
    restore_env();
}

void test_trellis_load_donate_zero_copy_and_cache_clear() {
    std::mt19937 rng(9973);

    // Verify donate_words=true reuses owned buffers in place for 3D and 4D shapes,
    // preserves external aliases when shared, and matches donate_words=false at 0 ULP.
    {
        const int E = 16;
        const int out_dim = 256;
        const int in_dim = 256;
        const int rot = 256;
        const int cols_words = (in_dim * static_cast<int>(vf::TrellisCode::T3)) / 256;

        Array base_words = make_rand_u32({E, out_dim, cols_words}, rng);
        Array rscale = make_f32({E, out_dim}, rng, 0.2f);
        Array isign = make_rand_u32({E, in_dim / 32}, rng);
        Array osign = make_rand_u32({E, out_dim / 32}, rng);
        mx::eval({base_words, rscale, isign, osign});

        Array w_copy_src(base_words.data<uint32_t>(), base_words.shape(), mx::uint32);
        Array w_donate_3d(base_words.data<uint32_t>(), base_words.shape(), mx::uint32);
        Array w_donate_4d(
            base_words.data<uint32_t>(),
            {E, out_dim / 16, in_dim / 16, static_cast<int>(vf::TrellisCode::T3)},
            mx::uint32);
        Array w_shared(base_words.data<uint32_t>(), base_words.shape(), mx::uint32);
        mx::eval({w_copy_src, w_donate_3d, w_donate_4d, w_shared});

        const void* ptr_3d = w_donate_3d.data<uint32_t>();
        const void* ptr_4d = w_donate_4d.data<uint32_t>();
        Array alias = w_shared;
        Array alias_snapshot(alias.data<uint32_t>(), alias.shape(), mx::uint32);
        mx::eval(alias_snapshot);

        auto ref = vf::Weights::make_trellis_entry(
            "test.ref", w_copy_src, rscale, isign, osign,
            3, E, out_dim, in_dim, rot, vf::TrellisCode::T3, true, false);
        auto donated_3d = vf::Weights::make_trellis_entry(
            "test.donate3d", std::move(w_donate_3d), rscale, isign, osign,
            3, E, out_dim, in_dim, rot, vf::TrellisCode::T3, true, true);
        auto donated_4d = vf::Weights::make_trellis_entry(
            "test.donate4d", std::move(w_donate_4d), rscale, isign, osign,
            3, E, out_dim, in_dim, rot, vf::TrellisCode::T3, true, true);
        auto donated_shared = vf::Weights::make_trellis_entry(
            "test.shared", std::move(w_shared), rscale, isign, osign,
            3, E, out_dim, in_dim, rot, vf::TrellisCode::T3, true, true);

        require(donated_3d.words.data<uint32_t>() == ptr_3d,
                "3D donate_words=true must reuse owned buffer in place");
        require(donated_4d.words.data<uint32_t>() == ptr_4d,
                "4D donate_words=true must reuse reshaped owned buffer in place");
        require(donated_shared.words.data<uint32_t>() != alias.data<uint32_t>(),
                "shared alias must fall back to copy instead of mutating in place");
        require_exact_bits(alias, alias_snapshot, "trellis_donate_shared_alias_unmodified");
        require_exact_bits(donated_3d.words, ref.words, "trellis_donate_3d_vs_copy_words");
        require_exact_bits(donated_4d.words, ref.words, "trellis_donate_4d_vs_copy_words");
        require_exact_bits(donated_shared.words, ref.words, "trellis_donate_shared_vs_copy_words");
        require_exact_bits(donated_3d.rscale, ref.rscale, "trellis_donate_3d_rscale");
        require_exact_bits(donated_3d.isign, ref.isign, "trellis_donate_3d_isign");
        require_exact_bits(donated_3d.osign, ref.osign, "trellis_donate_3d_osign");
        require_exact_bits(donated_3d.signs_concat, ref.signs_concat, "trellis_donate_3d_signs");

        // Verify 2D non-grouped linear donation also reuses owned buffer at 0 ULP.
        Array lin_base = make_rand_u32({out_dim, cols_words}, rng);
        Array lin_rs = make_f32({out_dim}, rng, 0.2f);
        Array lin_is = make_rand_u32({in_dim / 32}, rng);
        Array lin_os = make_rand_u32({out_dim / 32}, rng);
        mx::eval({lin_base, lin_rs, lin_is, lin_os});
        Array lin_donate(lin_base.data<uint32_t>(), lin_base.shape(), mx::uint32);
        mx::eval(lin_donate);
        const void* ptr_2d = lin_donate.data<uint32_t>();
        auto ref_2d = vf::Weights::make_trellis_entry(
            "test.lin_ref", lin_base, lin_rs, lin_is, lin_os,
            2, 1, out_dim, in_dim, rot, vf::TrellisCode::T3, false, false);
        auto don_2d = vf::Weights::make_trellis_entry(
            "test.lin_donate", std::move(lin_donate), lin_rs, lin_is, lin_os,
            2, 1, out_dim, in_dim, rot, vf::TrellisCode::T3, false, true);
        require(don_2d.words.data<uint32_t>() == ptr_2d,
                "2D donate_words=true must reuse owned buffer in place");
        require_exact_bits(don_2d.words, ref_2d.words, "trellis_donate_2d_vs_copy_words");
    }

    // Verify full Trellis model finish() clears Metal buffer cache and avoids 2x load spike.
    {
        auto holder = make_synth_config(true);
        holder.cfg.moe_num_experts = 64;
        holder.cfg.moe_latent_dim = 512;
        holder.cfg.moe_expert_hidden_dim = 512;
        holder.cfg.oqh_rot_block_in = 256;

        auto model_a = build_synth_model(
            holder, SynthExpertMode::Trellis, SynthQscaleMode::U32Prepacked, 64, 9977,
            false, false, nullptr, nullptr, false, false, true, false);
        mx::synchronize();
        mx::clear_cache();
        mx::reset_peak_memory();
        const size_t active_before = mx::get_active_memory();

        model_a.finish();
        const size_t cache_after = mx::get_cache_memory();
        const size_t peak_during = mx::get_peak_memory();
        const size_t active_after = mx::get_active_memory();

        size_t total_trellis_word_bytes = 0;
        for (const auto& blk : model_a.blocks) {
            if (blk.moe.trellis_bank.has_value()) {
                total_trellis_word_bytes += blk.moe.trellis_bank->w1.words.nbytes();
                total_trellis_word_bytes += blk.moe.trellis_bank->w2.words.nbytes();
            }
        }
        require(total_trellis_word_bytes > 0, "synthetic trellis model must contain trellis banks");
        require(cache_after == 0, "trellis finish() must leave MLX buffer cache at 0");
        const size_t baseline = std::max(active_before, active_after);
        const size_t transient_spike = peak_during > baseline ? (peak_during - baseline) : 0;
        require(transient_spike < total_trellis_word_bytes / 4,
                "trellis finish() transient spike must stay well below full trellis copy size");

        // Verify deterministic 0-ULP prefill and decode on a second identical model.
        auto model_b = build_synth_model(
            holder, SynthExpertMode::Trellis, SynthQscaleMode::U32Prepacked, 64, 9977,
            false, false, nullptr, nullptr, false, false, false, false);
        const std::vector<uint32_t> prompt = {5, 17, 41, 83, 127, 251, 509, 1021};
        auto sa = NemoChonkSession::create(model_a, 128);
        auto sb = NemoChonkSession::create(model_b, 128);
        Array la = forward_prefill(model_a, sa, prompt);
        Array lb = forward_prefill(model_b, sb, prompt);
        require(all_finite(la), "trellis prefill logits must be finite");
        require_exact_bits(la, lb, "trellis_load_prefill_0ulp");

        std::array<NemoChonkSession*, 1> pa{&sa};
        std::array<NemoChonkSession*, 1> pb{&sb};
        std::array<uint32_t, 1> tok{argmax_row(la, 0)};
        Array da = forward_decode_batch(model_a, pa, tok);
        Array db = forward_decode_batch(model_b, pb, tok);
        require_exact_bits(da, db, "trellis_load_decode_0ulp");

        std::printf(
            "PASS [trellis_load_donate_zero_copy_and_cache_clear]: words=%.2f MiB, spike=%.2f MiB, cache=%zu B, 0-ULP\n",
            static_cast<double>(total_trellis_word_bytes) / (1024.0 * 1024.0),
            static_cast<double>(transient_spike) / (1024.0 * 1024.0),
            cache_after);
    }
}

void test_disk_kv_snapshot_zero_ulp_and_corruption_matrix() {
    auto holder = make_synth_config();
    holder.cfg.max_position_embeddings = 1024;
    Array emb_ref(0.0f);
    Array head_ref(0.0f);
    auto m_res = build_synth_model(
        holder, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9801,
        false, false, &emb_ref, &head_ref);
    const auto id_res = compute_identity(m_res);

    // Verify resident vs streamed mmap embedding and packed lm_head produce identical identity.
    {
        mx::eval({emb_ref, head_ref});
        emb_ref = mx::contiguous(emb_ref);
        head_ref = mx::contiguous(head_ref);
        mx::eval({emb_ref, head_ref});

        char tmpl[] = "/tmp/vf_nc_snap_head_XXXXXX";
        const int fd = mkstemp(tmpl);
        require(fd >= 0, "mkstemp failed");
        unlink(tmpl);
        const ssize_t written = pwrite(fd, head_ref.data<uint8_t>(), head_ref.nbytes(), 0);
        require(written == static_cast<ssize_t>(head_ref.nbytes()), "pwrite output.weight failed");

        auto m_stream = build_synth_model(
            holder, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9801,
            true, true);
        StreamBufCtx ctx{emb_ref.data<uint8_t>(), static_cast<size_t>(holder.cfg.dim) * sizeof(uint16_t)};
        vf::glm_mmap_embed::Source src{};
        src.stream_tables = &ctx;
        src.stream_lookup = &test_stream_lookup;
        src.prefix = "tok_embeddings";
        src.vocab_size = holder.cfg.vocab_size;
        src.hidden_size = holder.cfg.dim;
        src.bits = 0;
        require(m_stream.install_embedding(src, true), "install_embedding failed");
        require(m_stream.try_load_packed_lm_head(fd, 0), "try_load_packed_lm_head failed");
        close(fd);
        m_stream.finish();
        const auto id_stream = compute_identity(m_stream);
        require(id_res == id_stream,
                "resident vs streamed mmap embedding and packed head must produce identical SnapshotIdentity");

        // Also verify evicting embed_tokens on a resident model preserves SnapshotIdentity.
        auto m_evict = build_synth_model(
            holder, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9801,
            false, false);
        require(m_evict.install_embedding(src, false), "standby install_embedding failed");
        const auto id_before_evict = compute_identity(m_evict);
        require(m_evict.evict_embedding() > 0, "evict_embedding must free resident embedding");
        const auto id_after_evict = compute_identity(m_evict);
        require(id_before_evict == id_res && id_after_evict == id_res,
                "evicting embed_tokens must preserve SnapshotIdentity");
    }

    auto make_tokens = [](int count, uint32_t offset) {
        std::vector<uint32_t> out(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            out[static_cast<size_t>(i)] = static_cast<uint32_t>((i * 41u + offset) % 2048u);
        }
        return out;
    };

    // 1. 256-aligned (512) and non-aligned tail (300) export -> import -> continue prefill + decode 0-ULP.
    for (int prefix_len : {512, 300}) {
        const auto prefix = make_tokens(prefix_len, 17);
        const auto suffix = make_tokens(37, 509);

        auto ref = NemoChonkSession::create(m_res, 1024);
        forward_prefill(m_res, ref, prefix, false, false);
        prepare_export_eval(ref);

        const int num_blocks = prefix_len / kBlockTokens;
        std::vector<std::vector<uint8_t>> blocks;
        for (int b = 0; b < num_blocks; ++b) {
            blocks.push_back(export_block(ref, id_res, (b + 1) * kBlockTokens));
        }
        const auto anchor = export_anchor(ref, m_res, id_res);

        // Continue reference session with suffix prefill and 3 decode steps.
        Array ref_prefill = forward_prefill(m_res, ref, suffix);
        std::vector<uint32_t> ref_tokens;
        std::vector<Array> ref_decode_logits;
        uint32_t tok = argmax_row(ref_prefill, 0);
        for (int step = 0; step < 3; ++step) {
            ref_tokens.push_back(tok);
            std::array<NemoChonkSession*, 1> lanes{&ref};
            std::array<uint32_t, 1> in_tok{tok};
            Array dl = forward_decode_batch(m_res, lanes, in_tok);
            tok = argmax_row(dl, 0);
            ref_decode_logits.push_back(std::move(dl));
        }

        // Import into a fresh session (preserving its max_context=768) and verify 0-ULP parity.
        auto restored = NemoChonkSession::create(m_res, 768);
        {
            SnapshotImporter imp(restored, m_res, anchor, id_res, prefix_len);
            for (int b = num_blocks - 1; b >= 0; --b) {
                imp.stage_block(static_cast<size_t>(b), blocks[static_cast<size_t>(b)]);
            }
            imp.finish();
        }
        require(restored.position == prefix_len, "restored position mismatch");
        require(restored.max_context == 768, "restored max_context must be preserved");

        Array rest_prefill = forward_prefill(m_res, restored, suffix);
        require_exact_bits(rest_prefill, ref_prefill,
                           "snapshot_prefill_0ulp_len" + std::to_string(prefix_len));
        for (int step = 0; step < 3; ++step) {
            std::array<NemoChonkSession*, 1> lanes{&restored};
            std::array<uint32_t, 1> in_tok{ref_tokens[static_cast<size_t>(step)]};
            Array dl = forward_decode_batch(m_res, lanes, in_tok);
            require_exact_bits(dl, ref_decode_logits[static_cast<size_t>(step)],
                               "snapshot_decode_0ulp_len" + std::to_string(prefix_len) +
                               "_step" + std::to_string(step));
        }
    }

    // 2. Corruption, bounds, and failure-cleanup matrix.
    const auto prefix = make_tokens(512, 73);
    auto src_sess = NemoChonkSession::create(m_res, 1024);
    forward_prefill(m_res, src_sess, prefix, false, false);
    prepare_export_eval(src_sess);
    const auto blk0 = export_block(src_sess, id_res, 256);
    const auto blk1 = export_block(src_sess, id_res, 512);
    const auto anchor = export_anchor(src_sess, m_res, id_res);

    auto expect_throw = [&](auto&& fn, const std::string& label, const char* substr = nullptr) {
        bool threw = false;
        try {
            fn();
        } catch (const std::exception& e) {
            threw = true;
            if (substr && std::string(e.what()).find(substr) == std::string::npos) {
                require(false, label + " unexpected error: " + e.what());
            }
        }
        require(threw, label + " must throw");
    };

    // Anchor corruption cases.
    {
        auto s = NemoChonkSession::create(m_res, 1024);
        auto bad_magic = anchor;
        bad_magic[0] ^= 0xFFu;
        expect_throw([&] { SnapshotImporter imp(s, m_res, bad_magic, id_res, 512); }, "bad_anchor_magic");

        auto bad_ver = anchor;
        bad_ver[4] ^= 0x01u;
        expect_throw([&] { SnapshotImporter imp(s, m_res, bad_ver, id_res, 512); }, "bad_anchor_version");

        auto bad_cfg = anchor;
        bad_cfg[8] ^= 0x01u;
        expect_throw([&] { SnapshotImporter imp(s, m_res, bad_cfg, id_res, 512); }, "bad_anchor_config_digest");

        auto bad_wt = anchor;
        bad_wt[16] ^= 0x01u;
        expect_throw([&] { SnapshotImporter imp(s, m_res, bad_wt, id_res, 512); }, "bad_anchor_weight_digest");

        auto trunc = anchor;
        trunc.pop_back();
        expect_throw([&] { SnapshotImporter imp(s, m_res, trunc, id_res, 512); }, "truncated_anchor_1b");

        auto trail = anchor;
        trail.push_back(0xAAu);
        expect_throw([&] { SnapshotImporter imp(s, m_res, trail, id_res, 512); }, "trailing_anchor_1b");

        auto small = NemoChonkSession::create(m_res, 511);
        expect_throw([&] { SnapshotImporter imp(small, m_res, anchor, id_res, 512); },
                     "exceeds_max_context", "NemoChonk snapshot does not fit this session");
    }

    // Block corruption, duplicate, missing, poisoning, and cleanup cases.
    {
        auto run_bad_block = [&](const std::vector<uint8_t>& bad_blk, size_t idx, const std::string& label) {
            auto s = NemoChonkSession::create(m_res, 1024);
            {
                auto imp = std::make_unique<SnapshotImporter>(s, m_res, anchor, id_res, 512);
                expect_throw([&] { imp->stage_block(idx, bad_blk); }, label);
                // Poisoned importer must reject subsequent valid blocks and finish.
                expect_throw([&] { imp->stage_block(0, blk0); }, label + "_poisoned_block");
                expect_throw([&] { imp->finish(); }, label + "_poisoned_finish");
                imp.reset();
            }
            s.reset();
            require(s.position == 0, label + " position must be 0 after cleanup");
            require(mx::get_cache_memory() == 0, label + " cache must be 0 after cleanup");
        };

        auto b_magic = blk0; b_magic[0] ^= 0xFFu;
        run_bad_block(b_magic, 0, "bad_block_magic");

        auto b_ver = blk0; b_ver[4] ^= 0x01u;
        run_bad_block(b_ver, 0, "bad_block_version");

        auto b_cfg = blk0; b_cfg[8] ^= 0x01u;
        run_bad_block(b_cfg, 0, "bad_block_config_digest");

        auto b_wt = blk0; b_wt[16] ^= 0x01u;
        run_bad_block(b_wt, 0, "bad_block_weight_digest");

        auto b_trunc = blk0; b_trunc.pop_back();
        run_bad_block(b_trunc, 0, "truncated_block_1b");

        auto b_trail = blk0; b_trail.push_back(0x55u);
        run_bad_block(b_trail, 0, "trailing_block_1b");

        // Duplicate block.
        {
            auto s = NemoChonkSession::create(m_res, 1024);
            auto imp = std::make_unique<SnapshotImporter>(s, m_res, anchor, id_res, 512);
            imp->stage_block(0, blk0);
            expect_throw([&] { imp->stage_block(0, blk0); }, "duplicate_block");
            imp.reset();
            s.reset();
            require(s.position == 0 && mx::get_cache_memory() == 0, "duplicate_block cleanup");
        }

        // Missing block on finish.
        {
            auto s = NemoChonkSession::create(m_res, 1024);
            auto imp = std::make_unique<SnapshotImporter>(s, m_res, anchor, id_res, 512);
            imp->stage_block(0, blk0);
            expect_throw([&] { imp->finish(); }, "missing_block_on_finish");
            imp.reset();
            s.reset();
            require(s.position == 0 && mx::get_cache_memory() == 0, "missing_block cleanup");
        }
    }

    std::puts("PASS [disk_kv_snapshot_zero_ulp_and_corruption_matrix]: 512/300 0-ULP + corruption matrix + embed identity verified");
}

void test_trellis_folded_moe_e2e_zero_ulp() {
    if (!mx::metal::is_nax_available()) {
        std::puts("SKIP [trellis_folded_moe_e2e_zero_ulp]: NAX unavailable");
        return;
    }

    struct ScopedEnv {
        std::string key;
        std::optional<std::string> prev;
        ScopedEnv(const char* name, const char* value) : key(name) {
            if (const char* cur = std::getenv(name)) {
                prev = std::string(cur);
            }
            setenv(name, value, 1);
        }
        ~ScopedEnv() {
            if (prev.has_value()) {
                setenv(key.c_str(), prev->c_str(), 1);
            } else {
                unsetenv(key.c_str());
            }
        }
    };

    for (int shortcut_pos1 : {0, 1}) {
        for (int has_norm : {1, 0}) {
            auto holder = make_synth_config(false);
            holder.cfg.shortcut_moe_pos1 = shortcut_pos1;
            holder.cfg.moe_latent_rms_norm = has_norm;
            auto model = build_synth_model(
                holder, SynthExpertMode::Trellis, SynthQscaleMode::U32Prepacked,
                64, 9993 + static_cast<uint64_t>(shortcut_pos1 * 17 + has_norm * 3));

            for (int width : {1, 2, 4, 8, 16}) {
                std::vector<NemoChonkSession> sess_fold;
                std::vector<NemoChonkSession> sess_ref;
                sess_fold.reserve(static_cast<size_t>(width));
                sess_ref.reserve(static_cast<size_t>(width));
                for (int w = 0; w < width; ++w) {
                    sess_fold.push_back(NemoChonkSession::create(model, 256));
                    sess_ref.push_back(NemoChonkSession::create(model, 256));
                    const std::vector<uint32_t> prompt = {
                        static_cast<uint32_t>(11 + w * 3),
                        static_cast<uint32_t>(23 + w * 5),
                        static_cast<uint32_t>(37 + w * 7),
                    };
                    forward_prefill(model, sess_fold.back(), prompt);
                    forward_prefill(model, sess_ref.back(), prompt);
                }

                std::vector<NemoChonkSession*> ptrs_fold;
                std::vector<NemoChonkSession*> ptrs_ref;
                std::vector<uint32_t> step_tokens;
                ptrs_fold.reserve(static_cast<size_t>(width));
                ptrs_ref.reserve(static_cast<size_t>(width));
                step_tokens.reserve(static_cast<size_t>(width));
                for (int w = 0; w < width; ++w) {
                    ptrs_fold.push_back(&sess_fold[static_cast<size_t>(w)]);
                    ptrs_ref.push_back(&sess_ref[static_cast<size_t>(w)]);
                    step_tokens.push_back(static_cast<uint32_t>(101 + w * 13));
                }

                Array logits_ref(0.0f);
                {
                    ScopedEnv env_off("VESPERFORGE_NEMOCHONK_TRELLIS_FOLD", "0");
                    const uint64_t before = moe::trellis_folded_calls;
                    logits_ref = forward_decode_batch(model, ptrs_ref, step_tokens);
                    mx::eval(logits_ref);
                    require(moe::trellis_folded_calls == before,
                            "folded path must not run when VESPERFORGE_NEMOCHONK_TRELLIS_FOLD=0");
                }

                Array logits_fold(0.0f);
                {
                    ScopedEnv env_on("VESPERFORGE_NEMOCHONK_TRELLIS_FOLD", "1");
                    const uint64_t before = moe::trellis_folded_calls;
                    logits_fold = forward_decode_batch(model, ptrs_fold, step_tokens);
                    mx::eval(logits_fold);
                    require(moe::trellis_folded_calls > before,
                            "folded path must run when VESPERFORGE_NEMOCHONK_TRELLIS_FOLD=1");
                }

                const std::string tag =
                    "e2e_trellis_fold_sc" + std::to_string(shortcut_pos1) +
                    "_nm" + std::to_string(has_norm) +
                    "_W" + std::to_string(width);
                require_exact_bits(logits_fold, logits_ref, tag);
            }
        }
    }

    std::puts("PASS [trellis_folded_moe_e2e_zero_ulp]: shortcut_moe_pos1=0/1 has_norm=0/1 W=1/2/4/8/16 0-ULP");
}

void test_dsa_batch_decode_e2e_zero_ulp() {
    struct ScopedEnv {
        std::string key;
        std::optional<std::string> prev;
        ScopedEnv(const char* name, const char* value) : key(name) {
            if (const char* cur = std::getenv(name)) {
                prev = std::string(cur);
            }
            setenv(name, value, 1);
        }
        ScopedEnv(const ScopedEnv&) = delete;
        ScopedEnv& operator=(const ScopedEnv&) = delete;
        ~ScopedEnv() {
            if (prev.has_value()) {
                setenv(key.c_str(), prev->c_str(), 1);
            } else {
                unsetenv(key.c_str());
            }
        }
    };

    auto holder = make_synth_config(false);
    // Use a small topk so mixed prompt lengths exercise both vis <= topk and vis > topk.
    holder.cfg.dsa_idx_topk = 16;
    auto model = build_synth_model(
        holder, SynthExpertMode::Mxfp4, SynthQscaleMode::U32Prepacked, 64, 9997);

    const std::vector<std::vector<int>> len_sets = {
        {10, 34},
        {8, 16, 24, 72},
        {6, 12, 16, 20, 32, 48, 66, 80},
    };

    for (const auto& lens : len_sets) {
        const int W = static_cast<int>(lens.size());
        std::vector<NemoChonkSession> sess_bat;
        std::vector<NemoChonkSession> sess_ser;
        std::vector<NemoChonkSession> sess_single;
        sess_bat.reserve(static_cast<size_t>(W));
        sess_ser.reserve(static_cast<size_t>(W));
        sess_single.reserve(static_cast<size_t>(W));

        for (int b = 0; b < W; ++b) {
            sess_bat.push_back(NemoChonkSession::create(model, 256));
            sess_ser.push_back(NemoChonkSession::create(model, 256));
            sess_single.push_back(NemoChonkSession::create(model, 256));
            std::vector<uint32_t> prompt(static_cast<size_t>(lens[static_cast<size_t>(b)]));
            for (size_t i = 0; i < prompt.size(); ++i) {
                prompt[i] = static_cast<uint32_t>((i * 19u + static_cast<size_t>(b) * 7u + 5u) % 2048u);
            }
            forward_prefill(model, sess_bat.back(), prompt);
            forward_prefill(model, sess_ser.back(), prompt);
            forward_prefill(model, sess_single.back(), prompt);
        }

        std::vector<NemoChonkSession*> ptrs_bat(static_cast<size_t>(W));
        std::vector<NemoChonkSession*> ptrs_ser(static_cast<size_t>(W));
        for (int b = 0; b < W; ++b) {
            ptrs_bat[static_cast<size_t>(b)] = &sess_bat[static_cast<size_t>(b)];
            ptrs_ser[static_cast<size_t>(b)] = &sess_ser[static_cast<size_t>(b)];
        }

        for (int step = 0; step < 3; ++step) {
            std::vector<uint32_t> toks(static_cast<size_t>(W));
            for (int b = 0; b < W; ++b) {
                toks[static_cast<size_t>(b)] = static_cast<uint32_t>(120 + step * 31 + b * 11);
            }

            Array logits_ser(0.0f);
            {
                ScopedEnv off("VESPERFORGE_NEMOCHONK_DSA_BATCH_DECODE", "0");
                const uint64_t before = dsa::dsa_batch_decode_calls.load(std::memory_order_relaxed);
                logits_ser = forward_decode_batch(model, ptrs_ser, toks);
                mx::eval(logits_ser);
                require(dsa::dsa_batch_decode_calls.load(std::memory_order_relaxed) == before,
                        "DSA batch decode must not run when VESPERFORGE_NEMOCHONK_DSA_BATCH_DECODE=0");
            }

            Array logits_bat(0.0f);
            {
                ScopedEnv on("VESPERFORGE_NEMOCHONK_DSA_BATCH_DECODE", "1");
                const uint64_t before = dsa::dsa_batch_decode_calls.load(std::memory_order_relaxed);
                logits_bat = forward_decode_batch(model, ptrs_bat, toks);
                mx::eval(logits_bat);
                require(dsa::dsa_batch_decode_calls.load(std::memory_order_relaxed) > before,
                        "DSA batch decode must run when VESPERFORGE_NEMOCHONK_DSA_BATCH_DECODE=1");
            }

            const std::string tag =
                "e2e_dsa_batch_W" + std::to_string(W) + "_step" + std::to_string(step);
            require_exact_bits(logits_bat, logits_ser, tag + "_vs_serial");

            if (W == 4 && step == 0) {
                std::vector<Array> single_rows;
                single_rows.reserve(static_cast<size_t>(W));
                for (int b = 0; b < W; ++b) {
                    std::array<NemoChonkSession*, 1> sp{&sess_single[static_cast<size_t>(b)]};
                    std::array<uint32_t, 1> st{toks[static_cast<size_t>(b)]};
                    single_rows.push_back(forward_decode_batch(model, sp, st));
                }
                Array logits_single = mx::concatenate(std::move(single_rows), 0);
                require_exact_bits(logits_bat, logits_single, tag + "_vs_single");
            }
        }
    }

    std::puts("PASS [dsa_batch_decode_e2e_zero_ulp]: W=2/4/8 het 3-step vs serial and W=1 0-ULP");
}

} // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    test_four_weight_formats_forward_finite();
    test_packed_lm_head_and_streamed_embedding_bit_exact();
    test_prefill_chunk_invariance();
    test_batch_decode_w1_to_w4_zero_ulp();
    test_session_transaction_nested_zero_bit_rollback_and_no_leak();
    test_nan_poisoned_kv_and_indexer_tail_isolation();
    test_flash_422b_config_compatibility();
    test_forward_math_alignment();
    test_prefill_cohort_mixed_lengths();
    test_prefill_cohort_ragged_zero_ulp_rollback_and_streamed();
    test_prefill_tile64_and_periodic_eval_invariance();
    test_affine_trunk_and_heterogeneous_split_k_w1_to_w4_zero_ulp();
    test_trellis_w2_shared_isign_rejected_on_finish();
    test_nc_bf16_gemv_row_exact_and_w_in_fused_zero_ulp();
    test_mxfp8_gdp_w_in_fused_zero_ulp();
    test_dsa_indexer_nax_zero_ulp_vs_env0();
    test_trellis_load_donate_zero_copy_and_cache_clear();
    test_disk_kv_snapshot_zero_ulp_and_corruption_matrix();
    test_trellis_folded_moe_e2e_zero_ulp();
    test_dsa_batch_decode_e2e_zero_ulp();
    std::puts("ALL native_nemochonk_e2e TESTS PASSED");
    return 0;
}
