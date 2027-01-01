#include "nemochonk.hpp"
#include "nemochonk_prefill_moe.hpp"
#include "precision.hpp"
#include "row_exact_qmv.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vf::nemochonk {

namespace {

mx::Dtype to_mlx_dtype(uint32_t code) {
    switch (static_cast<TensorDType>(code)) {
    case TensorDType::Bf16: return mx::bfloat16;
    case TensorDType::F32: return mx::float32;
    case TensorDType::U32: return mx::uint32;
    case TensorDType::U8: return mx::uint8;
    case TensorDType::U16: return mx::uint16;
    case TensorDType::F16: return mx::float16;
    }
    throw std::invalid_argument("unsupported NemoChonk tensor dtype code");
}

float bf16_bits_to_f32(uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
}

uint16_t f32_to_bf16_rne(float value) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    if ((bits & 0x7fff'ffffu) > 0x7f80'0000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t rounded = bits + (0x7fffu + lsb);
    return static_cast<uint16_t>(rounded >> 16);
}

uint16_t bf16_ulp_distance(uint16_t a, uint16_t b) noexcept {
    const bool a_zero = (a & 0x7fffu) == 0u;
    const bool b_zero = (b & 0x7fffu) == 0u;
    if (a_zero && b_zero) return 0u;
    if ((a & 0x8000u) == (b & 0x8000u)) {
        return a > b ? static_cast<uint16_t>(a - b) : static_cast<uint16_t>(b - a);
    }
    const uint32_t sum = static_cast<uint32_t>(a & 0x7fffu) + static_cast<uint32_t>(b & 0x7fffu);
    return static_cast<uint16_t>(std::min<uint32_t>(sum, UINT16_MAX));
}

uint8_t exact_ue8m0_from_f32(float scale) {
    if (!std::isfinite(scale) || scale <= 0.0f) {
        throw std::invalid_argument("block-FP8 qscale must be finite and positive");
    }
    const uint32_t bits = std::bit_cast<uint32_t>(scale);
    if (bits == 0x0040'0000u) {
        return 0x00u;
    }
    if ((bits & 0x007f'ffffu) != 0u) {
        throw std::invalid_argument("block-FP8 qscale must be an exact power of two");
    }
    const uint8_t exp = static_cast<uint8_t>((bits >> 23) & 0xffu);
    if (exp == 0x00u || exp == 0xffu) {
        throw std::invalid_argument("block-FP8 qscale exponent is outside UE8M0 range");
    }
    return exp;
}

float host_sigmoid_f32(float z) noexcept {
    const float tail = 1.0f / (1.0f + std::exp(std::fabs(z)));
    return (z < 0.0f) ? tail : (1.0f - tail);
}

Array as_bf16_contig(const Array& x) {
    Array cast = (x.dtype() == mx::bfloat16) ? x : mx::astype(x, mx::bfloat16);
    return cast.flags().row_contiguous ? cast : mx::contiguous(cast);
}

Array as_f32_contig(const Array& x) {
    Array cast = (x.dtype() == mx::float32) ? x : mx::astype(x, mx::float32);
    return cast.flags().row_contiguous ? cast : mx::contiguous(cast);
}

oqh::Mask build_oqh_mask(const Array& signs_in, int cols, int rot_block_in, std::string_view label) {
    if ((rot_block_in != 64 && rot_block_in != 128 && rot_block_in != 256) ||
        cols <= 0 || cols % rot_block_in != 0 || cols % 32 != 0) {
        throw std::invalid_argument("invalid oQh rotation geometry for " + std::string(label));
    }
    const int word_count = cols / 32;
    std::vector<uint32_t> words(static_cast<size_t>(word_count), 0u);
    Array s = mx::contiguous(signs_in);
    mx::eval(s);
    if (s.dtype() == mx::uint32 && static_cast<int>(s.size()) == word_count) {
        std::memcpy(words.data(), s.data<uint32_t>(), static_cast<size_t>(word_count) * sizeof(uint32_t));
    } else if ((s.dtype() == mx::bfloat16 || s.dtype() == mx::float16 || s.dtype() == mx::float32) &&
               static_cast<int>(s.size()) == cols) {
        Array sf = (s.dtype() == mx::float32) ? s : mx::contiguous(mx::astype(s, mx::float32));
        mx::eval(sf);
        const float* sp = sf.data<float>();
        for (int c = 0; c < cols; ++c) {
            if (sp[c] == -1.0f) {
                words[static_cast<size_t>(c / 32)] |= (1u << (c % 32));
            } else if (sp[c] != 1.0f) {
                throw std::invalid_argument("oQh sign entry is neither +1 nor -1 for " + std::string(label));
            }
        }
    } else {
        throw std::invalid_argument("unexpected oQh sign layout for " + std::string(label));
    }
    Array bits(words.data(), {word_count}, mx::uint32);
    mx::eval(bits);
    return oqh::Mask{std::move(bits), rot_block_in, cols, std::move(words)};
}

void ensure_gdp_state(const NativeConfig& cfg, GdpBlockState& st) {
    if (st.s_state.has_value()) return;
    const int h_qk = cfg.gdp_n_qk_heads;
    const int h_v = cfg.gdp_n_v_heads;
    const int dk = cfg.gdp_qk_head_dim;
    const int dv = cfg.gdp_v_head_dim;
    const int hh = cfg.gdp_num_householder;
    const int tail = cfg.gdp_conv_kernel_size - 1;
    st.s_state = mx::zeros({1, h_v, dv, dk}, mx::float32);
    st.conv_q = mx::zeros({1, h_qk * dk, tail}, mx::bfloat16);
    st.conv_k = mx::zeros({1, hh * h_qk * dk, tail}, mx::bfloat16);
    st.conv_v = mx::zeros({1, hh * h_v * dv, tail}, mx::bfloat16);
}

gdp::GdpConfig make_gdp_config(const NativeConfig& cfg) {
    gdp::GdpConfig g{};
    g.num_heads = cfg.gdp_n_v_heads;
    g.head_dim_k = cfg.gdp_qk_head_dim;
    g.head_dim_v = cfg.gdp_v_head_dim;
    g.num_householder = cfg.gdp_num_householder;
    g.conv_kernel = cfg.gdp_conv_kernel_size;
    g.q_scale = 1.0f / std::sqrt(static_cast<float>(cfg.gdp_qk_head_dim));
    g.l2_eps = cfg.gdp_l2_eps;
    g.norm_eps = cfg.norm_eps;
    g.beta_scale = cfg.gdp_beta_scale;
    if (cfg.gdp_has_decay_lower_bound != 0) {
        g.decay_lower_bound = cfg.gdp_decay_lower_bound;
    }
    return g;
}

dsa::DsaAttnConfig make_dsa_attn_config(
    const NativeConfig& cfg, int q_len, int active_keys) {
    dsa::DsaAttnConfig a{};
    a.num_heads = cfg.dsa_n_heads;
    a.num_kv_heads = 1;
    a.head_dim = cfg.dsa_head_dim;
    a.scale = cfg.dsa_softmax_scale;
    a.split_k = (q_len == 1) ? dsa_decode_split_k(active_keys) : 1;
    return a;
}

Array project_bf16_matrix(const Array& x2d, const Array& w, bool exact_lanes) {
    if (!exact_lanes) {
        return mx::matmul(x2d, mx::transpose(w));
    }
    if (auto fast = nc_bf16_gemv_row_exact(x2d, w)) {
        return std::move(*fast);
    }
    if (auto fast = dsv41::bf16_gemv::project(x2d, w)) {
        return std::move(*fast);
    }
    const int rows = x2d.shape(0);
    if (rows > 1) {
        Array wt = mx::transpose(w);
        std::vector<Array> parts;
        parts.reserve(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r) {
            Array xr = mx::slice(x2d, {r, 0}, {r + 1, x2d.shape(1)});
            parts.push_back(mx::matmul(xr, wt));
        }
        return mx::concatenate(std::move(parts), 0);
    }
    return mx::matmul(x2d, mx::transpose(w));
}

Array run_gdp_single(
    const NativeConfig& cfg,
    const GdpWeights& w,
    GdpBlockState& st,
    const Array& x_attn,
    bool exact_lanes) {
    ensure_gdp_state(cfg, st);
    const int L = x_attn.shape(0);
    const int h_qk = cfg.gdp_n_qk_heads;
    const int h_v = cfg.gdp_n_v_heads;
    const int dk = cfg.gdp_qk_head_dim;
    const int dv = cfg.gdp_v_head_dim;
    const int hh = cfg.gdp_num_householder;
    const auto gdp_cfg = make_gdp_config(cfg);

    gdp::GdpOutput out{Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f)};
    if (w.w_in_fused.valid()) {
        if (L == 1 && mx::default_device() == mx::Device::gpu) {
            Array all_in = w.w_in_fused.project(x_attn, exact_lanes);
            out = gdp::vf_nemochonk_gdp_decode_fused_t1_metal(
                all_in, *st.conv_q, *st.conv_k, *st.conv_v, *st.s_state,
                *w.q_conv1d, *w.k_conv1d, *w.v_conv1d,
                *w.a_log, *w.dt_bias, *w.o_norm, gdp_cfg);
        } else if (!exact_lanes && L > 8 &&
                   w.w_in_fused.kind == LinearWeight::Kind::Mxfp8 &&
                   (w.in_gate_end % 64) != 0 &&
                   (w.in_v_end % 64) == 0 &&
                   ((w.in_gate_end - w.in_beta_end) % 64) == 0) {
            // Keep large MXFP8 prefill slices aligned to 64 rows so quantized_matmul avoids
            // unaligned tail stores across the whole fused matrix.
            Array x2d = as_bf16_contig(x_attn);
            const int w_cols = w.w_in_fused.weight->shape(1);
            const int s_cols = w.w_in_fused.scales->shape(1);
            auto proj_slice = [&](int r0, int r1) {
                Array ws = mx::slice(*w.w_in_fused.weight, {r0, 0}, {r1, w_cols});
                Array ss = mx::slice(*w.w_in_fused.scales, {r0, 0}, {r1, s_cols});
                return mx::quantized_matmul(
                    x2d, ws, ss, std::nullopt, true,
                    w.w_in_fused.group_size, w.w_in_fused.bits, "mxfp8");
            };
            Array qkv = proj_slice(0, w.in_v_end);
            Array w_decay_2d = proj_slice(w.in_v_end, w.in_decay_end);
            Array w_beta_2d = proj_slice(w.in_decay_end, w.in_beta_end);
            Array gate_2d = proj_slice(w.in_beta_end, w.in_gate_end);
            Array q_raw = mx::reshape(mx::slice(qkv, {0, 0}, {L, w.in_q_end}), {1, L, h_qk * dk});
            Array k_raw = mx::reshape(mx::slice(qkv, {0, w.in_q_end}, {L, w.in_k_end}), {1, L, hh * h_qk * dk});
            Array v_raw = mx::reshape(mx::slice(qkv, {0, w.in_k_end}, {L, w.in_v_end}), {1, L, hh * h_v * dv});
            Array w_decay = mx::reshape(w_decay_2d, {1, L, h_v});
            Array w_beta = mx::reshape(w_beta_2d, {1, L, hh * h_v});
            Array gate = mx::reshape(gate_2d, {1, L, h_v * dv});
            out = gdp::gdp_fused_metal(
                q_raw, k_raw, v_raw, w_decay, w_beta, gate,
                *st.conv_q, *st.conv_k, *st.conv_v, *st.s_state,
                *w.q_conv1d, *w.k_conv1d, *w.v_conv1d,
                *w.a_log, *w.dt_bias, *w.o_norm, gdp_cfg);
        } else {
            Array all_in = w.w_in_fused.project(x_attn, exact_lanes);
            Array q_raw = mx::reshape(mx::slice(all_in, {0, 0}, {L, w.in_q_end}), {1, L, h_qk * dk});
            Array k_raw = mx::reshape(mx::slice(all_in, {0, w.in_q_end}, {L, w.in_k_end}), {1, L, hh * h_qk * dk});
            Array v_raw = mx::reshape(mx::slice(all_in, {0, w.in_k_end}, {L, w.in_v_end}), {1, L, hh * h_v * dv});
            Array w_decay = mx::reshape(mx::slice(all_in, {0, w.in_v_end}, {L, w.in_decay_end}), {1, L, h_v});
            Array w_beta = mx::reshape(mx::slice(all_in, {0, w.in_decay_end}, {L, w.in_beta_end}), {1, L, hh * h_v});
            Array gate = mx::reshape(mx::slice(all_in, {0, w.in_beta_end}, {L, w.in_gate_end}), {1, L, h_v * dv});
            out = gdp::gdp_fused_metal(
                q_raw, k_raw, v_raw, w_decay, w_beta, gate,
                *st.conv_q, *st.conv_k, *st.conv_v, *st.s_state,
                *w.q_conv1d, *w.k_conv1d, *w.v_conv1d,
                *w.a_log, *w.dt_bias, *w.o_norm, gdp_cfg);
        }
    } else {
        Array q_raw = mx::reshape(w.wq.project(x_attn, exact_lanes), {1, L, h_qk * dk});
        Array k_raw = mx::reshape(w.wk.project(x_attn, exact_lanes), {1, L, hh * h_qk * dk});
        Array v_raw = mx::reshape(w.wv.project(x_attn, exact_lanes), {1, L, hh * h_v * dv});
        Array w_decay = mx::reshape(w.w_decay.project(x_attn, exact_lanes), {1, L, h_v});
        Array w_beta = mx::reshape(w.w_beta.project(x_attn, exact_lanes), {1, L, hh * h_v});
        Array gate = mx::reshape(w.wo_gate.project(x_attn, exact_lanes), {1, L, h_v * dv});

        out = gdp::gdp_fused_metal(
            q_raw, k_raw, v_raw, w_decay, w_beta, gate,
            *st.conv_q, *st.conv_k, *st.conv_v, *st.s_state,
            *w.q_conv1d, *w.k_conv1d, *w.v_conv1d,
            *w.a_log, *w.dt_bias, *w.o_norm, gdp_cfg);
    }

    st.s_state = std::move(out.state_out);
    st.conv_q = std::move(out.conv_q_out);
    st.conv_k = std::move(out.conv_k_out);
    st.conv_v = std::move(out.conv_v_out);

    Array y_in = mx::reshape(out.out, {L, h_v * dv});
    return w.wo.project(y_in, exact_lanes);
}

Array run_gdp_cohort(
    const NativeConfig& cfg,
    const GdpWeights& w,
    std::span<GdpBlockState* const> states,
    std::span<const int> offsets,
    const Array& x_attn,
    bool exact_lanes) {
    const int W = static_cast<int>(states.size());
    if (W == 1) {
        return run_gdp_single(cfg, w, *states[0], x_attn, exact_lanes);
    }
    const int total_rows = x_attn.shape(0);
    const int h_qk = cfg.gdp_n_qk_heads;
    const int h_v = cfg.gdp_n_v_heads;
    const int dk = cfg.gdp_qk_head_dim;
    const int dv = cfg.gdp_v_head_dim;
    const int hh = cfg.gdp_num_householder;
    const auto gdp_cfg = make_gdp_config(cfg);

    for (int b = 0; b < W; ++b) {
        ensure_gdp_state(cfg, *states[static_cast<size_t>(b)]);
    }

    std::vector<Array> y_parts;
    y_parts.reserve(static_cast<size_t>(W));

    if (w.w_in_fused.valid()) {
        if (!exact_lanes && total_rows > 8 &&
            w.w_in_fused.kind == LinearWeight::Kind::Mxfp8 &&
            (w.in_gate_end % 64) != 0 &&
            (w.in_v_end % 64) == 0 &&
            ((w.in_gate_end - w.in_beta_end) % 64) == 0) {
            Array x2d = as_bf16_contig(x_attn);
            const int w_cols = w.w_in_fused.weight->shape(1);
            const int s_cols = w.w_in_fused.scales->shape(1);
            auto proj_slice = [&](int r0, int r1) {
                Array ws = mx::slice(*w.w_in_fused.weight, {r0, 0}, {r1, w_cols});
                Array ss = mx::slice(*w.w_in_fused.scales, {r0, 0}, {r1, s_cols});
                return mx::quantized_matmul(
                    x2d, ws, ss, std::nullopt, true,
                    w.w_in_fused.group_size, w.w_in_fused.bits, "mxfp8");
            };
            Array qkv = proj_slice(0, w.in_v_end);
            Array w_decay_2d = proj_slice(w.in_v_end, w.in_decay_end);
            Array w_beta_2d = proj_slice(w.in_decay_end, w.in_beta_end);
            Array gate_2d = proj_slice(w.in_beta_end, w.in_gate_end);

            for (int b = 0; b < W; ++b) {
                auto& st = *states[static_cast<size_t>(b)];
                const int r0 = offsets[static_cast<size_t>(b)];
                const int r1 = offsets[static_cast<size_t>(b + 1)];
                const int L_b = r1 - r0;
                Array q_raw = mx::reshape(mx::slice(qkv, {r0, 0}, {r1, w.in_q_end}), {1, L_b, h_qk * dk});
                Array k_raw = mx::reshape(mx::slice(qkv, {r0, w.in_q_end}, {r1, w.in_k_end}), {1, L_b, hh * h_qk * dk});
                Array v_raw = mx::reshape(mx::slice(qkv, {r0, w.in_k_end}, {r1, w.in_v_end}), {1, L_b, hh * h_v * dv});
                Array w_decay = mx::reshape(mx::slice(w_decay_2d, {r0, 0}, {r1, h_v}), {1, L_b, h_v});
                Array w_beta = mx::reshape(mx::slice(w_beta_2d, {r0, 0}, {r1, hh * h_v}), {1, L_b, hh * h_v});
                Array gate = mx::reshape(mx::slice(gate_2d, {r0, 0}, {r1, h_v * dv}), {1, L_b, h_v * dv});
                auto out = gdp::gdp_fused_metal(
                    q_raw, k_raw, v_raw, w_decay, w_beta, gate,
                    *st.conv_q, *st.conv_k, *st.conv_v, *st.s_state,
                    *w.q_conv1d, *w.k_conv1d, *w.v_conv1d,
                    *w.a_log, *w.dt_bias, *w.o_norm, gdp_cfg);
                st.s_state = std::move(out.state_out);
                st.conv_q = std::move(out.conv_q_out);
                st.conv_k = std::move(out.conv_k_out);
                st.conv_v = std::move(out.conv_v_out);
                y_parts.push_back(mx::reshape(out.out, {L_b, h_v * dv}));
            }
        } else {
            Array all_in = w.w_in_fused.project(x_attn, exact_lanes);
            const int total_in = all_in.shape(1);
            for (int b = 0; b < W; ++b) {
                auto& st = *states[static_cast<size_t>(b)];
                const int r0 = offsets[static_cast<size_t>(b)];
                const int r1 = offsets[static_cast<size_t>(b + 1)];
                const int L_b = r1 - r0;
                gdp::GdpOutput out{Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f)};
                if (L_b == 1 && mx::default_device() == mx::Device::gpu) {
                    Array row_in = mx::contiguous(mx::slice(all_in, {r0, 0}, {r1, total_in}));
                    out = gdp::vf_nemochonk_gdp_decode_fused_t1_metal(
                        row_in, *st.conv_q, *st.conv_k, *st.conv_v, *st.s_state,
                        *w.q_conv1d, *w.k_conv1d, *w.v_conv1d,
                        *w.a_log, *w.dt_bias, *w.o_norm, gdp_cfg);
                } else {
                    Array q_raw = mx::reshape(mx::slice(all_in, {r0, 0}, {r1, w.in_q_end}), {1, L_b, h_qk * dk});
                    Array k_raw = mx::reshape(mx::slice(all_in, {r0, w.in_q_end}, {r1, w.in_k_end}), {1, L_b, hh * h_qk * dk});
                    Array v_raw = mx::reshape(mx::slice(all_in, {r0, w.in_k_end}, {r1, w.in_v_end}), {1, L_b, hh * h_v * dv});
                    Array w_decay = mx::reshape(mx::slice(all_in, {r0, w.in_v_end}, {r1, w.in_decay_end}), {1, L_b, h_v});
                    Array w_beta = mx::reshape(mx::slice(all_in, {r0, w.in_decay_end}, {r1, w.in_beta_end}), {1, L_b, hh * h_v});
                    Array gate = mx::reshape(mx::slice(all_in, {r0, w.in_beta_end}, {r1, w.in_gate_end}), {1, L_b, h_v * dv});
                    out = gdp::gdp_fused_metal(
                        q_raw, k_raw, v_raw, w_decay, w_beta, gate,
                        *st.conv_q, *st.conv_k, *st.conv_v, *st.s_state,
                        *w.q_conv1d, *w.k_conv1d, *w.v_conv1d,
                        *w.a_log, *w.dt_bias, *w.o_norm, gdp_cfg);
                }
                st.s_state = std::move(out.state_out);
                st.conv_q = std::move(out.conv_q_out);
                st.conv_k = std::move(out.conv_k_out);
                st.conv_v = std::move(out.conv_v_out);
                y_parts.push_back(mx::reshape(out.out, {L_b, h_v * dv}));
            }
        }
    } else {
        Array q_all = w.wq.project(x_attn, exact_lanes);
        Array k_all = w.wk.project(x_attn, exact_lanes);
        Array v_all = w.wv.project(x_attn, exact_lanes);
        Array d_all = w.w_decay.project(x_attn, exact_lanes);
        Array b_all = w.w_beta.project(x_attn, exact_lanes);
        Array g_all = w.wo_gate.project(x_attn, exact_lanes);

        for (int b = 0; b < W; ++b) {
            auto& st = *states[static_cast<size_t>(b)];
            const int r0 = offsets[static_cast<size_t>(b)];
            const int r1 = offsets[static_cast<size_t>(b + 1)];
            const int L_b = r1 - r0;
            Array q_raw = mx::reshape(mx::slice(q_all, {r0, 0}, {r1, h_qk * dk}), {1, L_b, h_qk * dk});
            Array k_raw = mx::reshape(mx::slice(k_all, {r0, 0}, {r1, hh * h_qk * dk}), {1, L_b, hh * h_qk * dk});
            Array v_raw = mx::reshape(mx::slice(v_all, {r0, 0}, {r1, hh * h_v * dv}), {1, L_b, hh * h_v * dv});
            Array w_decay = mx::reshape(mx::slice(d_all, {r0, 0}, {r1, h_v}), {1, L_b, h_v});
            Array w_beta = mx::reshape(mx::slice(b_all, {r0, 0}, {r1, hh * h_v}), {1, L_b, hh * h_v});
            Array gate = mx::reshape(mx::slice(g_all, {r0, 0}, {r1, h_v * dv}), {1, L_b, h_v * dv});
            auto out = gdp::gdp_fused_metal(
                q_raw, k_raw, v_raw, w_decay, w_beta, gate,
                *st.conv_q, *st.conv_k, *st.conv_v, *st.s_state,
                *w.q_conv1d, *w.k_conv1d, *w.v_conv1d,
                *w.a_log, *w.dt_bias, *w.o_norm, gdp_cfg);
            st.s_state = std::move(out.state_out);
            st.conv_q = std::move(out.conv_q_out);
            st.conv_k = std::move(out.conv_k_out);
            st.conv_v = std::move(out.conv_v_out);
            y_parts.push_back(mx::reshape(out.out, {L_b, h_v * dv}));
        }
    }

    Array y_in = mx::concatenate(std::move(y_parts), 0);
    return w.wo.project(y_in, exact_lanes);
}

Array run_gdp_batch_decode(
    const NativeConfig& cfg,
    const GdpWeights& w,
    std::span<GdpBlockState* const> states,
    const Array& x_attn) {
    const int W = static_cast<int>(states.size());
    if (W == 1) {
        return run_gdp_single(cfg, w, *states[0], x_attn, true);
    }
    const int h_qk = cfg.gdp_n_qk_heads;
    const int h_v = cfg.gdp_n_v_heads;
    const int dk = cfg.gdp_qk_head_dim;
    const int dv = cfg.gdp_v_head_dim;
    const int hh = cfg.gdp_num_householder;

    for (int b = 0; b < W; ++b) {
        ensure_gdp_state(cfg, *states[static_cast<size_t>(b)]);
    }

    const auto gdp_cfg = make_gdp_config(cfg);
    Array q_raw(0.0f);
    Array k_raw(0.0f);
    Array v_raw(0.0f);
    Array w_decay(0.0f);
    Array w_beta(0.0f);
    Array gate(0.0f);

    if (w.w_in_fused.valid()) {
        Array all_in = w.w_in_fused.project(x_attn, true);
        if (mx::default_device() == mx::Device::gpu) {
            const int total_in = all_in.shape(1);
            auto run_fused_chunk = [&](int b0, int cw) -> Array {
                if (cw == 1) {
                    auto* st = states[static_cast<size_t>(b0)];
                    Array row_in = mx::contiguous(mx::slice(all_in, {b0, 0}, {b0 + 1, total_in}));
                    auto single = gdp::vf_nemochonk_gdp_decode_fused_t1_metal(
                        row_in, *st->conv_q, *st->conv_k, *st->conv_v, *st->s_state,
                        *w.q_conv1d, *w.k_conv1d, *w.v_conv1d,
                        *w.a_log, *w.dt_bias, *w.o_norm, gdp_cfg);
                    st->s_state = std::move(single.state_out);
                    st->conv_q = std::move(single.conv_q_out);
                    st->conv_k = std::move(single.conv_k_out);
                    st->conv_v = std::move(single.conv_v_out);
                    return mx::reshape(single.out, {1, h_v * dv});
                }
                std::array<gdp::GdpLaneStatePtrs, 4> ptrs{};
                for (int i = 0; i < cw; ++i) {
                    const auto* st = states[static_cast<size_t>(b0 + i)];
                    ptrs[static_cast<size_t>(i)] = {
                        &(*st->conv_q), &(*st->conv_k), &(*st->conv_v), &(*st->s_state)};
                }
                auto batch_out = gdp::vf_nemochonk_gdp_decode_batch_fused_t1_metal(
                    all_in, b0,
                    std::span<const gdp::GdpLaneStatePtrs>(ptrs.data(), static_cast<size_t>(cw)),
                    *w.q_conv1d, *w.k_conv1d, *w.v_conv1d,
                    *w.a_log, *w.dt_bias, *w.o_norm, gdp_cfg);
                for (int i = 0; i < cw; ++i) {
                    auto* st = states[static_cast<size_t>(b0 + i)];
                    st->s_state = std::move(batch_out.state_out[static_cast<size_t>(i)]);
                    st->conv_q = std::move(batch_out.conv_q_out[static_cast<size_t>(i)]);
                    st->conv_k = std::move(batch_out.conv_k_out[static_cast<size_t>(i)]);
                    st->conv_v = std::move(batch_out.conv_v_out[static_cast<size_t>(i)]);
                }
                return mx::reshape(batch_out.out, {cw, h_v * dv});
            };

            Array y_in(0.0f);
            if (W <= 4) {
                y_in = run_fused_chunk(0, W);
            } else {
                std::vector<Array> y_parts;
                y_parts.reserve(static_cast<size_t>((W + 3) / 4));
                for (int b0 = 0; b0 < W; b0 += 4) {
                    y_parts.push_back(run_fused_chunk(b0, std::min(4, W - b0)));
                }
                y_in = mx::concatenate(std::move(y_parts), 0);
            }
            return w.wo.project(y_in, true);
        }
        q_raw = mx::reshape(mx::slice(all_in, {0, 0}, {W, w.in_q_end}), {W, 1, h_qk * dk});
        k_raw = mx::reshape(mx::slice(all_in, {0, w.in_q_end}, {W, w.in_k_end}), {W, 1, hh * h_qk * dk});
        v_raw = mx::reshape(mx::slice(all_in, {0, w.in_k_end}, {W, w.in_v_end}), {W, 1, hh * h_v * dv});
        w_decay = mx::reshape(mx::slice(all_in, {0, w.in_v_end}, {W, w.in_decay_end}), {W, 1, h_v});
        w_beta = mx::reshape(mx::slice(all_in, {0, w.in_decay_end}, {W, w.in_beta_end}), {W, 1, hh * h_v});
        gate = mx::reshape(mx::slice(all_in, {0, w.in_beta_end}, {W, w.in_gate_end}), {W, 1, h_v * dv});
    } else {
        q_raw = mx::reshape(w.wq.project(x_attn, true), {W, 1, h_qk * dk});
        k_raw = mx::reshape(w.wk.project(x_attn, true), {W, 1, hh * h_qk * dk});
        v_raw = mx::reshape(w.wv.project(x_attn, true), {W, 1, hh * h_v * dv});
        w_decay = mx::reshape(w.w_decay.project(x_attn, true), {W, 1, h_v});
        w_beta = mx::reshape(w.w_beta.project(x_attn, true), {W, 1, hh * h_v});
        gate = mx::reshape(w.wo_gate.project(x_attn, true), {W, 1, h_v * dv});
    }

    auto run_chunk = [&](int b0, int cw,
                         const Array& qr, const Array& kr, const Array& vr,
                         const Array& wd, const Array& wb, const Array& gt) -> Array {
        if (cw == 1) {
            auto* st = states[static_cast<size_t>(b0)];
            auto single = gdp::gdp_fused_metal(
                qr, kr, vr, wd, wb, gt,
                *st->conv_q, *st->conv_k, *st->conv_v, *st->s_state,
                *w.q_conv1d, *w.k_conv1d, *w.v_conv1d,
                *w.a_log, *w.dt_bias, *w.o_norm, gdp_cfg);
            st->s_state = std::move(single.state_out);
            st->conv_q = std::move(single.conv_q_out);
            st->conv_k = std::move(single.conv_k_out);
            st->conv_v = std::move(single.conv_v_out);
            return mx::reshape(single.out, {1, h_v * dv});
        }
        std::array<gdp::GdpLaneStatePtrs, 4> ptrs{};
        for (int i = 0; i < cw; ++i) {
            const auto* st = states[static_cast<size_t>(b0 + i)];
            ptrs[static_cast<size_t>(i)] = {
                &(*st->conv_q), &(*st->conv_k), &(*st->conv_v), &(*st->s_state)};
        }
        auto batch_out = gdp::gdp_decode_batch_metal(
            qr, kr, vr, wd, wb, gt,
            std::span<const gdp::GdpLaneStatePtrs>(ptrs.data(), static_cast<size_t>(cw)),
            *w.q_conv1d, *w.k_conv1d, *w.v_conv1d,
            *w.a_log, *w.dt_bias, *w.o_norm, gdp_cfg);
        for (int i = 0; i < cw; ++i) {
            auto* st = states[static_cast<size_t>(b0 + i)];
            st->s_state = std::move(batch_out.state_out[static_cast<size_t>(i)]);
            st->conv_q = std::move(batch_out.conv_q_out[static_cast<size_t>(i)]);
            st->conv_k = std::move(batch_out.conv_k_out[static_cast<size_t>(i)]);
            st->conv_v = std::move(batch_out.conv_v_out[static_cast<size_t>(i)]);
        }
        return mx::reshape(batch_out.out, {cw, h_v * dv});
    };

    Array y_in(0);
    if (W <= 4) {
        y_in = run_chunk(0, W, q_raw, k_raw, v_raw, w_decay, w_beta, gate);
    } else {
        std::vector<Array> y_parts;
        y_parts.reserve(static_cast<size_t>((W + 3) / 4));
        for (int b0 = 0; b0 < W; b0 += 4) {
            const int cw = std::min(4, W - b0);
            y_parts.push_back(run_chunk(
                b0, cw,
                mx::slice(q_raw, {b0, 0, 0}, {b0 + cw, 1, h_qk * dk}),
                mx::slice(k_raw, {b0, 0, 0}, {b0 + cw, 1, hh * h_qk * dk}),
                mx::slice(v_raw, {b0, 0, 0}, {b0 + cw, 1, hh * h_v * dv}),
                mx::slice(w_decay, {b0, 0, 0}, {b0 + cw, 1, h_v}),
                mx::slice(w_beta, {b0, 0, 0}, {b0 + cw, 1, hh * h_v}),
                mx::slice(gate, {b0, 0, 0}, {b0 + cw, 1, h_v * dv})));
        }
        y_in = mx::concatenate(std::move(y_parts), 0);
    }
    return w.wo.project(y_in, true);
}

struct PreparedDsa {
    Array q;          // [rows, H_q, 256] BF16
    Array k_plane;    // [rows, 264] uint8
    Array v_plane;    // [rows, 264] uint8
    Array q_idx_fp8;  // [rows, H_idx, 132] uint8
    Array w_idx;      // [rows, H_idx] FP32
    Array k_idx_fp8;  // [rows, 132] uint8
};

PreparedDsa prepare_dsa(
    const NativeConfig& cfg,
    const DsaWeights& w,
    const Array& x_attn,
    bool exact_lanes) {
    const int rows = x_attn.shape(0);
    const int h_q = cfg.dsa_n_heads;
    const int h_idx = cfg.dsa_idx_n_heads;
    const int idx_dim = cfg.dsa_idx_head_dim;

    Array q = mx::reshape(w.wq.project(x_attn, exact_lanes), {rows, h_q, dsa::kHeadDim});
    Array k_raw = w.wk.project(x_attn, exact_lanes);
    Array v_raw = w.wv.project(x_attn, exact_lanes);
    auto [k_plane, v_plane] = dsa::vf_nemochonk_dsa_write_kv_ue8m0(k_raw, v_raw);

    Array x_ln = dsa::vf_nemochonk_layernorm_bf16(
        x_attn, *w.idx_q_input_norm_w, *w.idx_q_input_norm_b, cfg.dsa_layernorm_eps);
    Array q_idx_proj = w.idx_wq_b.project(x_ln, exact_lanes);
    Array q_idx_fp8 = dsa::vf_nemochonk_dsa_pack_128_ue8m0(
        mx::reshape(q_idx_proj, {rows, h_idx, idx_dim}));
    Array w_idx = mx::astype(w.idx_weights_proj.project(x_attn, exact_lanes), mx::float32);

    Array k_idx_raw = w.idx_wk.project(x_attn, exact_lanes);
    Array k_idx_ln = dsa::vf_nemochonk_layernorm_bf16(
        k_idx_raw, *w.idx_k_norm_w, *w.idx_k_norm_b, cfg.dsa_layernorm_eps);
    Array k_idx_fp8 = dsa::vf_nemochonk_dsa_pack_128_ue8m0(k_idx_ln);

    return {
        std::move(q),
        std::move(k_plane),
        std::move(v_plane),
        std::move(q_idx_fp8),
        std::move(w_idx),
        std::move(k_idx_fp8),
    };
}

Array run_dsa_single(
    const NativeConfig& cfg,
    const DsaWeights& w,
    dsa::DsaKvCache& cache,
    int pos0,
    int max_context,
    const Array& x_attn,
    bool exact_lanes) {
    const int L = x_attn.shape(0);
    auto prep = prepare_dsa(cfg, w, x_attn, exact_lanes);

    cache.ensure_capacity(pos0 + L, max_context);
    cache.k_cache = mx::slice_update(cache.k_cache, prep.k_plane, {pos0, 0}, {pos0 + L, dsa::kKvPlaneBytes});
    cache.v_cache = mx::slice_update(cache.v_cache, prep.v_plane, {pos0, 0}, {pos0 + L, dsa::kKvPlaneBytes});
    cache.idx_k_cache = mx::slice_update(
        cache.idx_k_cache, prep.k_idx_fp8, {pos0, 0}, {pos0 + L, dsa::kIndexerKeyBytes});
    cache.length = pos0 + L;

    std::vector<int32_t> pos_host(static_cast<size_t>(L));
    std::vector<int32_t> vis_host(static_cast<size_t>(L));
    for (int t = 0; t < L; ++t) {
        pos_host[static_cast<size_t>(t)] = pos0 + t;
        vis_host[static_cast<size_t>(t)] = pos0 + t + 1;
    }
    Array pos_q(pos_host.data(), {L}, mx::int32);
    Array vis_lens(vis_host.data(), {L}, mx::int32);
    const int max_vis = pos0 + L;
    const int top_k_eff = std::min(max_vis, cfg.dsa_idx_topk);

    const bool allow_indexer_nax = !exact_lanes;
    Array sel = dsa::vf_nemochonk_dsa_indexer_score_and_topk_tiled(
        prep.q_idx_fp8, prep.w_idx, cache.idx_k_cache,
        pos_q, vis_lens, pos0, cfg.dsa_idx_topk, kPrefillIndexerQueryTile, false, allow_indexer_nax);
    Array attn = dsa::vf_nemochonk_dsa_sparse_mqa_metal(
        prep.q, cache.k_cache, cache.v_cache, sel, vis_lens,
        make_dsa_attn_config(cfg, L, top_k_eff));
    return w.wo.project(mx::reshape(attn, {L, cfg.dsa_n_heads * dsa::kHeadDim}), exact_lanes);
}

Array run_dsa_cohort(
    const NativeConfig& cfg,
    const DsaWeights& w,
    std::span<dsa::DsaKvCache* const> caches,
    std::span<const int> positions,
    std::span<const int> max_contexts,
    std::span<const int> offsets,
    const Array& x_attn,
    bool exact_lanes) {
    const int W = static_cast<int>(caches.size());
    if (W == 1) {
        return run_dsa_single(
            cfg, w, *caches[0], positions[0], max_contexts[0], x_attn, exact_lanes);
    }

    auto prep = prepare_dsa(cfg, w, x_attn, exact_lanes);
    const bool allow_indexer_nax = !exact_lanes;
    std::vector<Array> attn_lanes;
    attn_lanes.reserve(static_cast<size_t>(W));

    for (int b = 0; b < W; ++b) {
        auto& cache = *caches[static_cast<size_t>(b)];
        const int r0 = offsets[static_cast<size_t>(b)];
        const int r1 = offsets[static_cast<size_t>(b + 1)];
        const int L_b = r1 - r0;
        const int pos0 = positions[static_cast<size_t>(b)];
        const int max_vis = pos0 + L_b;
        const int top_k_eff = std::min(max_vis, cfg.dsa_idx_topk);

        cache.ensure_capacity(max_vis, max_contexts[static_cast<size_t>(b)]);
        Array k_slice = mx::slice(prep.k_plane, {r0, 0}, {r1, dsa::kKvPlaneBytes});
        Array v_slice = mx::slice(prep.v_plane, {r0, 0}, {r1, dsa::kKvPlaneBytes});
        Array ik_slice = mx::slice(prep.k_idx_fp8, {r0, 0}, {r1, dsa::kIndexerKeyBytes});
        cache.k_cache = mx::slice_update(cache.k_cache, k_slice, {pos0, 0}, {max_vis, dsa::kKvPlaneBytes});
        cache.v_cache = mx::slice_update(cache.v_cache, v_slice, {pos0, 0}, {max_vis, dsa::kKvPlaneBytes});
        cache.idx_k_cache = mx::slice_update(
            cache.idx_k_cache, ik_slice, {pos0, 0}, {max_vis, dsa::kIndexerKeyBytes});
        cache.length = max_vis;

        std::vector<int32_t> pos_host(static_cast<size_t>(L_b));
        std::vector<int32_t> vis_host(static_cast<size_t>(L_b));
        for (int t = 0; t < L_b; ++t) {
            pos_host[static_cast<size_t>(t)] = pos0 + t;
            vis_host[static_cast<size_t>(t)] = pos0 + t + 1;
        }
        Array pos_q(pos_host.data(), {L_b}, mx::int32);
        Array vis_lens(vis_host.data(), {L_b}, mx::int32);

        Array q_b = mx::slice(prep.q, {r0, 0, 0}, {r1, cfg.dsa_n_heads, dsa::kHeadDim});
        Array q_idx_b = mx::slice(
            prep.q_idx_fp8, {r0, 0, 0}, {r1, cfg.dsa_idx_n_heads, dsa::kIndexerKeyBytes});
        Array w_idx_b = mx::slice(prep.w_idx, {r0, 0}, {r1, cfg.dsa_idx_n_heads});

        Array sel = dsa::vf_nemochonk_dsa_indexer_score_and_topk_tiled(
            q_idx_b, w_idx_b, cache.idx_k_cache,
            pos_q, vis_lens, pos0, cfg.dsa_idx_topk, kPrefillIndexerQueryTile, false, allow_indexer_nax);
        Array attn_b = dsa::vf_nemochonk_dsa_sparse_mqa_metal(
            q_b, cache.k_cache, cache.v_cache, sel, vis_lens,
            make_dsa_attn_config(cfg, L_b, top_k_eff));
        attn_lanes.push_back(mx::reshape(attn_b, {L_b, cfg.dsa_n_heads * dsa::kHeadDim}));
    }

    Array attn_cat = mx::concatenate(std::move(attn_lanes), 0);
    return w.wo.project(attn_cat, exact_lanes);
}

Array run_dsa_batch_decode(
    const NativeConfig& cfg,
    const DsaWeights& w,
    std::span<dsa::DsaKvCache* const> caches,
    std::span<const int> positions,
    std::span<const int> max_contexts,
    const Array& x_attn) {
    const int W = static_cast<int>(caches.size());
    if (W == 1) {
        return run_dsa_single(cfg, w, *caches[0], positions[0], max_contexts[0], x_attn, true);
    }

    auto prep = prepare_dsa(cfg, w, x_attn, true);
    if (dsa::dsa_batch_decode_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        W >= 2 && W <= 16 &&
        (cfg.dsa_n_heads == 16 || cfg.dsa_n_heads == 32) &&
        (cfg.dsa_idx_n_heads == 4 || cfg.dsa_idx_n_heads == 8) &&
        cfg.dsa_idx_topk <= dsa::kDefaultTopK) {
        std::array<int, 16> split_ks{};
        for (int b = 0; b < W; ++b) {
            const int vis = positions[static_cast<size_t>(b)] + 1;
            const int top_k_eff = std::min(vis, cfg.dsa_idx_topk);
            split_ks[static_cast<size_t>(b)] = dsa_decode_split_k(top_k_eff);
        }
        Array attn = dsa::vf_nemochonk_dsa_batch_decode_metal(
            prep.q, prep.k_plane, prep.v_plane,
            prep.q_idx_fp8, prep.w_idx, prep.k_idx_fp8,
            caches, positions, max_contexts,
            std::span<const int>(split_ks.data(), static_cast<size_t>(W)),
            cfg.dsa_idx_topk, cfg.dsa_softmax_scale);
        return w.wo.project(mx::reshape(attn, {W, cfg.dsa_n_heads * dsa::kHeadDim}), true);
    }

    std::vector<Array> attn_lanes;
    attn_lanes.reserve(static_cast<size_t>(W));

    for (int b = 0; b < W; ++b) {
        auto& cache = *caches[static_cast<size_t>(b)];
        const int pos = positions[static_cast<size_t>(b)];
        const int vis = pos + 1;
        const int top_k_eff = std::min(vis, cfg.dsa_idx_topk);
        cache.ensure_capacity(vis, max_contexts[static_cast<size_t>(b)]);

        Array k_row = mx::slice(prep.k_plane, {b, 0}, {b + 1, dsa::kKvPlaneBytes});
        Array v_row = mx::slice(prep.v_plane, {b, 0}, {b + 1, dsa::kKvPlaneBytes});
        Array ik_row = mx::slice(prep.k_idx_fp8, {b, 0}, {b + 1, dsa::kIndexerKeyBytes});
        cache.k_cache = mx::slice_update(cache.k_cache, k_row, {pos, 0}, {vis, dsa::kKvPlaneBytes});
        cache.v_cache = mx::slice_update(cache.v_cache, v_row, {pos, 0}, {vis, dsa::kKvPlaneBytes});
        cache.idx_k_cache = mx::slice_update(
            cache.idx_k_cache, ik_row, {pos, 0}, {vis, dsa::kIndexerKeyBytes});
        cache.length = vis;

        Array q_b = mx::slice(prep.q, {b, 0, 0}, {b + 1, cfg.dsa_n_heads, dsa::kHeadDim});
        Array q_idx_b = mx::slice(
            prep.q_idx_fp8, {b, 0, 0}, {b + 1, cfg.dsa_idx_n_heads, dsa::kIndexerKeyBytes});
        Array w_idx_b = mx::slice(prep.w_idx, {b, 0}, {b + 1, cfg.dsa_idx_n_heads});
        Array pos_q(&pos, {1}, mx::int32);
        Array vis_lens(&vis, {1}, mx::int32);

        Array sel = dsa::vf_nemochonk_dsa_indexer_score_and_topk_tiled(
            q_idx_b, w_idx_b, cache.idx_k_cache, pos_q, vis_lens, pos, cfg.dsa_idx_topk,
            kPrefillIndexerQueryTile);
        Array attn_b = dsa::vf_nemochonk_dsa_sparse_mqa_metal(
            q_b, cache.k_cache, cache.v_cache, sel, vis_lens,
            make_dsa_attn_config(cfg, 1, top_k_eff));
        attn_lanes.push_back(mx::reshape(attn_b, {1, cfg.dsa_n_heads * dsa::kHeadDim}));
    }

    Array attn_cat = mx::concatenate(std::move(attn_lanes), 0);
    return w.wo.project(attn_cat, true);
}

glm_router::Selection route_experts(
    const NativeConfig& cfg,
    const MoeWeights& moe,
    const Array& x_in,
    bool exact_lanes) {
    const int rows = x_in.shape(0);
    const int E = cfg.moe_num_experts;
    const int K = cfg.moe_top_k;
    const int n_groups = std::max(1, cfg.moe_n_groups);
    const int topk_groups = std::clamp(cfg.moe_topk_groups, 1, n_groups);
    const auto bias_space = (cfg.moe_router_bias_space == 1)
        ? glm_router::RouterBiasSpace::Logit
        : glm_router::RouterBiasSpace::Score;
    const bool unbiased = (cfg.moe_unbiased_renorm != 0);
    Array bias = moe.expert_biases.has_value() ? *moe.expert_biases : mx::zeros({E}, mx::float32);

    if (n_groups == 1 && cfg.moe_norm_topk_prob != 0 && moe.gate.kind == LinearWeight::Kind::Bf16) {
        return glm_router::select_routed(
            as_bf16_contig(x_in), *moe.gate.weight, bias, K, cfg.moe_route_scale, bias_space, unbiased);
    }

    // Row-exact FP32 logits for grouped routing or quantized router weights.
    Array raw(0.0f);
    if (moe.gate.kind == LinearWeight::Kind::Bf16) {
        Array xf = as_f32_contig(x_in);
        Array wf = as_f32_contig(*moe.gate.weight);
        if (exact_lanes && rows > 1) {
            std::vector<Array> parts;
            parts.reserve(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) {
                Array xr = mx::slice(xf, {r, 0}, {r + 1, x_in.shape(1)});
                parts.push_back(mx::matmul(xr, mx::transpose(wf)));
            }
            raw = mx::concatenate(std::move(parts), 0);
        } else {
            raw = mx::matmul(xf, mx::transpose(wf));
        }
    } else {
        raw = as_f32_contig(moe.gate.project(x_in, exact_lanes));
    }

    Array b_f32 = as_f32_contig(bias);
    Array raw_c = mx::contiguous(raw);
    mx::eval({raw_c, b_f32});
    const float* raw_p = raw_c.data<float>();
    const float* b_p = b_f32.data<float>();

    std::vector<uint32_t> ids_host(static_cast<size_t>(rows) * static_cast<size_t>(K));
    std::vector<float> weights_host(static_cast<size_t>(rows) * static_cast<size_t>(K));
    const int group_size = E / n_groups;
    std::vector<float> score_row(static_cast<size_t>(E));
    std::vector<float> choice_row(static_cast<size_t>(E));
    std::vector<uint8_t> allowed(static_cast<size_t>(E));
    std::vector<uint8_t> used(static_cast<size_t>(E));

    for (int r = 0; r < rows; ++r) {
        const float* rr = raw_p + static_cast<size_t>(r) * static_cast<size_t>(E);
        for (int e = 0; e < E; ++e) {
            const float d = rr[e];
            const float s_raw = host_sigmoid_f32(d);
            if (bias_space == glm_router::RouterBiasSpace::Logit) {
                const float s_b = host_sigmoid_f32(d + b_p[e]);
                choice_row[static_cast<size_t>(e)] = s_b;
                score_row[static_cast<size_t>(e)] = unbiased ? s_raw : s_b;
            } else {
                score_row[static_cast<size_t>(e)] = s_raw;
                choice_row[static_cast<size_t>(e)] = s_raw + b_p[e];
            }
        }

        if (n_groups > 1 && topk_groups < n_groups && E % n_groups == 0) {
            std::fill(allowed.begin(), allowed.end(), 0u);
            std::vector<float> gscores(static_cast<size_t>(n_groups), -std::numeric_limits<float>::infinity());
            for (int g = 0; g < n_groups; ++g) {
                float top1 = -std::numeric_limits<float>::infinity();
                float top2 = -std::numeric_limits<float>::infinity();
                for (int j = 0; j < group_size; ++j) {
                    const float v = choice_row[static_cast<size_t>(g * group_size + j)];
                    if (std::isnan(v)) continue;
                    if (v > top1) {
                        top2 = top1;
                        top1 = v;
                    } else if (v > top2) {
                        top2 = v;
                    }
                }
                gscores[static_cast<size_t>(g)] = (group_size >= 2 && std::isfinite(top2)) ? (top1 + top2) : top1;
            }
            std::vector<uint8_t> gused(static_cast<size_t>(n_groups), 0u);
            for (int rank = 0; rank < topk_groups; ++rank) {
                int best_g = -1;
                float best_s = -std::numeric_limits<float>::infinity();
                for (int g = 0; g < n_groups; ++g) {
                    if (gused[static_cast<size_t>(g)]) continue;
                    const float v = gscores[static_cast<size_t>(g)];
                    if (!std::isnan(v) && (best_g < 0 || v > best_s)) {
                        best_s = v;
                        best_g = g;
                    }
                }
                if (best_g < 0) {
                    for (int g = 0; g < n_groups; ++g) {
                        if (!gused[static_cast<size_t>(g)]) {
                            best_g = g;
                            break;
                        }
                    }
                }
                gused[static_cast<size_t>(best_g)] = 1u;
                for (int j = 0; j < group_size; ++j) {
                    allowed[static_cast<size_t>(best_g * group_size + j)] = 1u;
                }
            }
        } else {
            std::fill(allowed.begin(), allowed.end(), 1u);
        }

        std::fill(used.begin(), used.end(), 0u);
        float total = 0.0f;
        std::vector<float> gathered(static_cast<size_t>(K));
        for (int rank = 0; rank < K; ++rank) {
            float best = -std::numeric_limits<float>::infinity();
            int best_idx = -1;
            for (int e = 0; e < E; ++e) {
                if (!allowed[static_cast<size_t>(e)] || used[static_cast<size_t>(e)]) continue;
                const float v = choice_row[static_cast<size_t>(e)];
                if (!std::isnan(v) && (best_idx < 0 || v > best)) {
                    best = v;
                    best_idx = e;
                }
            }
            if (best_idx < 0) {
                for (int e = 0; e < E; ++e) {
                    if (!used[static_cast<size_t>(e)]) {
                        best_idx = e;
                        break;
                    }
                }
            }
            used[static_cast<size_t>(best_idx)] = 1u;
            ids_host[static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(rank)] =
                static_cast<uint32_t>(best_idx);
            const float sv = score_row[static_cast<size_t>(best_idx)];
            gathered[static_cast<size_t>(rank)] = sv;
            total += sv;
        }
        const float denom = (cfg.moe_norm_topk_prob != 0 && total != 0.0f) ? total : 1.0f;
        for (int rank = 0; rank < K; ++rank) {
            weights_host[static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(rank)] =
                (gathered[static_cast<size_t>(rank)] / denom) * cfg.moe_route_scale;
        }
    }

    return {
        Array(ids_host.data(), {rows, K}, mx::uint32),
        Array(weights_host.data(), {rows, K}, mx::float32),
    };
}

Array run_affine_rotated_moe(
    const MoeWeights& moe,
    const Array& z_lat,
    const Array& route_ids,
    const Array& route_weights,
    float clamp_scale,
    const Array* routed_norm_w = nullptr,
    float norm_eps = moe::kDefaultNormEps) {
    const int rows = z_lat.shape(0);
    const int topk = route_ids.shape(1);
    const int num_experts = moe.w1_weight->shape(0);
    const int n_hid = moe.w1_weight->shape(1);
    Array z_rot = oqh::fwht(as_bf16_contig(z_lat), *moe.w1_mask);
    Array flat_ids = mx::contiguous(mx::reshape(
        route_ids.dtype() == mx::uint32 ? route_ids : mx::astype(route_ids, mx::uint32), {-1}));
    if (rows == 1) {
        Array act = moe::vf_nemochonk_moe_w1_clamped_relu2_affine_single_row(
            z_rot, *moe.w1_weight, *moe.w1_scales, *moe.w1_biases,
            flat_ids, topk, moe.affine_bits, moe.affine_group_size, clamp_scale);
        Array act_rot = mx::reshape(
            oqh::fwht(mx::reshape(act, {topk, n_hid}), *moe.w2_mask),
            {1, topk, n_hid});
        Array y_routes = moe::vf_nemochonk_moe_w2_affine_single_row_raw(
            act_rot, *moe.w2_weight, *moe.w2_scales, *moe.w2_biases,
            flat_ids, topk, moe.affine_bits, moe.affine_group_size);
        if (routed_norm_w != nullptr) {
            return moe::vf_nemochonk_moe_weighted_reduce_norm(
                y_routes, route_weights, *routed_norm_w, norm_eps, false);
        }
        return moe::vf_nemochonk_moe_weighted_reduce(y_routes, route_weights, false);
    }
    auto table = dsv41::moe_fused::expert_union_compact(flat_ids, num_experts);
    Array act = moe::vf_nemochonk_moe_w1_clamped_relu2_affine_union_compact(
        z_rot, *moe.w1_weight, *moe.w1_scales, *moe.w1_biases,
        table, rows, topk, moe.affine_bits, moe.affine_group_size, clamp_scale);
    Array act_rot = mx::reshape(
        oqh::fwht(mx::reshape(act, {rows * topk, n_hid}), *moe.w2_mask),
        {rows, topk, n_hid});
    return moe::vf_nemochonk_moe_w2_affine_union_compact(
        act_rot, *moe.w2_weight, *moe.w2_scales, *moe.w2_biases,
        route_weights, table, moe.affine_bits, moe.affine_group_size, routed_norm_w, norm_eps);
}

Array dispatch_moe_bank(
    const NativeConfig& cfg,
    const MoeWeights& moe,
    const Array& z_lat,
    const Array& ids,
    const Array& weights,
    bool exact_lanes,
    const Array* routed_norm_w = nullptr) {
    const int rows = z_lat.shape(0);
    const int k_lat = z_lat.shape(1);
    const int topk = ids.shape(1);
    const bool use_prefill_nax = moe::should_use_prefill_moe_nax(rows, exact_lanes);
    auto run_one = [&](const Array& z, const Array& r_ids, const Array& r_w) -> Array {
        switch (moe.bank_kind) {
        case MoeWeights::BankKind::Mxfp4:
            if (use_prefill_nax) {
                return moe::nemochonk_prefill_moe_mxfp4(
                    z, *moe.w1_weight, *moe.w1_scales, *moe.w2_weight, *moe.w2_scales,
                    r_ids, r_w, cfg.clamp_scale, false, routed_norm_w, cfg.norm_eps);
            }
            return moe::nemochonk_moe_mxfp4(
                z, *moe.w1_weight, *moe.w1_scales, *moe.w2_weight, *moe.w2_scales,
                r_ids, r_w, cfg.clamp_scale, routed_norm_w, cfg.norm_eps);
        case MoeWeights::BankKind::Affine:
            if (use_prefill_nax) {
                return moe::nemochonk_prefill_moe_affine(
                    z, *moe.w1_weight, *moe.w1_scales, *moe.w1_biases,
                    *moe.w2_weight, *moe.w2_scales, *moe.w2_biases,
                    r_ids, r_w, moe.affine_bits, moe.affine_group_size, cfg.clamp_scale,
                    false, nullptr, nullptr, routed_norm_w, cfg.norm_eps);
            }
            return moe::nemochonk_moe_affine(
                z, *moe.w1_weight, *moe.w1_scales, *moe.w1_biases,
                *moe.w2_weight, *moe.w2_scales, *moe.w2_biases,
                r_ids, r_w, moe.affine_bits, moe.affine_group_size, cfg.clamp_scale,
                routed_norm_w, cfg.norm_eps);
        case MoeWeights::BankKind::AffineRotated:
            if (use_prefill_nax) {
                return moe::nemochonk_prefill_moe_affine(
                    z, *moe.w1_weight, *moe.w1_scales, *moe.w1_biases,
                    *moe.w2_weight, *moe.w2_scales, *moe.w2_biases,
                    r_ids, r_w, moe.affine_bits, moe.affine_group_size, cfg.clamp_scale,
                    false,
                    moe.w1_mask ? &(*moe.w1_mask) : nullptr,
                    moe.w2_mask ? &(*moe.w2_mask) : nullptr,
                    routed_norm_w, cfg.norm_eps);
            }
            return run_affine_rotated_moe(
                moe, z, r_ids, r_w, cfg.clamp_scale, routed_norm_w, cfg.norm_eps);
        case MoeWeights::BankKind::Trellis:
            if (use_prefill_nax) {
                return moe::nemochonk_prefill_moe_trellis(
                    *moe.trellis_bank, z, r_ids, r_w, cfg.clamp_scale,
                    false, routed_norm_w, cfg.norm_eps);
            }
            return moe::nemochonk_moe_trellis(
                *moe.trellis_bank, z, r_ids, r_w, cfg.clamp_scale, routed_norm_w, cfg.norm_eps);
        case MoeWeights::BankKind::None:
            throw std::invalid_argument("MoE expert bank is not initialized");
        }
        throw std::invalid_argument("unknown MoE expert bank kind");
    };

    if (exact_lanes && moe.bank_kind == MoeWeights::BankKind::Trellis &&
        rows > vf::trellis_moe::union_split_max_rows) {
        // Keep decode_union_parts invariant if an exact-lane caller exceeds 16 rows.
        constexpr int chunk = vf::trellis_moe::union_split_max_rows;
        std::vector<Array> parts;
        parts.reserve(static_cast<size_t>((rows + chunk - 1) / chunk));
        for (int r0 = 0; r0 < rows; r0 += chunk) {
            const int r1 = std::min(r0 + chunk, rows);
            Array zr = mx::contiguous(mx::slice(z_lat, {r0, 0}, {r1, k_lat}));
            Array ir = mx::contiguous(mx::slice(ids, {r0, 0}, {r1, topk}));
            Array wr = mx::contiguous(mx::slice(weights, {r0, 0}, {r1, topk}));
            parts.push_back(run_one(zr, ir, wr));
        }
        return mx::concatenate(std::move(parts), 0);
    }
    return run_one(z_lat, ids, weights);
}

Array run_routed_moe(
    const NativeConfig& cfg,
    const MoeWeights& moe,
    const Array& x_moe_in,
    bool exact_lanes) {
    auto sel = route_experts(cfg, moe, x_moe_in, exact_lanes);
    Array z_lat = (cfg.moe_latent_dim > 0)
        ? moe.routed_down_proj.project(x_moe_in, exact_lanes)
        : x_moe_in;
    const Array* norm_w = (cfg.moe_latent_dim > 0 && cfg.moe_latent_rms_norm != 0 &&
                           moe.routed_expert_norm.has_value())
        ? &(*moe.routed_expert_norm)
        : nullptr;
    Array y_lat = dispatch_moe_bank(cfg, moe, z_lat, sel.ids, sel.weights, exact_lanes, norm_w);
    if (cfg.moe_latent_dim > 0) {
        return moe.routed_up_proj.project(y_lat, exact_lanes);
    }
    return y_lat;
}

Array run_dense_ffn(
    const NativeConfig& cfg,
    const LinearWeight& w1,
    const LinearWeight& w2,
    const Array& x_ffn,
    bool exact_lanes) {
    Array h = w1.project(x_ffn, exact_lanes);
    Array act = moe::vf_nemochonk_clamped_relu2_metal(h, cfg.clamp_scale, mx::bfloat16);
    return w2.project(act, exact_lanes);
}

struct BlockInputs {
    Array x_attn{0.0f};
    std::optional<Array> x_routed;
};

bool block_uses_dual_read(const NativeConfig& cfg, const FoldedBlockWeights& blk) noexcept {
    return (blk.kind == BlockKind::GdpMoe || blk.kind == BlockKind::DsaMoe) &&
           cfg.shortcut_moe_pos1 != 0;
}

BlockInputs read_block_inputs(
    const NativeConfig& cfg,
    const FoldedBlockWeights& blk,
    const Array& s) {
    if (block_uses_dual_read(cfg, blk)) {
        auto [xa, xr] = wide_residual::vf_nemochonk_wide_res_dual_read_norm(
            s, *blk.attn_read_logit, *blk.attn_norm,
            *blk.shortcut_moe_read_logit, *blk.shortcut_moe_norm, cfg.norm_eps);
        return {std::move(xa), std::move(xr)};
    }
    return {wide_residual::vf_nemochonk_wide_res_read_norm(
                s, *blk.attn_read_logit, *blk.attn_norm, cfg.norm_eps),
            std::nullopt};
}

struct BlockEndOutput {
    Array streams{0.0f};
    std::optional<BlockInputs> next_inputs;
    std::optional<Array> final_h_norm;
};

BlockEndOutput finish_block_write(
    const NemoChonkModel& model,
    size_t blk_idx,
    const Array& s_in,
    const Array& y_a,
    const Array* y_b,
    const Array& ret_logit,
    const Array& wr_logit,
    bool fuse_final_readout) {
    const auto& cfg = model.cfg;
    if (blk_idx + 1 < model.blocks.size()) {
        const auto& next_blk = model.blocks[blk_idx + 1];
        if (block_uses_dual_read(cfg, next_blk)) {
            auto res = (y_b != nullptr)
                ? wide_residual::vf_nemochonk_wide_res_add_write_then_dual_read_norm(
                      s_in, y_a, *y_b, ret_logit, wr_logit,
                      *next_blk.attn_read_logit, *next_blk.attn_norm,
                      *next_blk.shortcut_moe_read_logit, *next_blk.shortcut_moe_norm,
                      cfg.wide_max_forget, cfg.norm_eps)
                : wide_residual::vf_nemochonk_wide_res_write_then_dual_read_norm(
                      s_in, y_a, ret_logit, wr_logit,
                      *next_blk.attn_read_logit, *next_blk.attn_norm,
                      *next_blk.shortcut_moe_read_logit, *next_blk.shortcut_moe_norm,
                      cfg.wide_max_forget, cfg.norm_eps);
            return {std::move(res[0]),
                    BlockInputs{std::move(res[1]), std::move(res[2])},
                    std::nullopt};
        }
        auto [sn, xn] = (y_b != nullptr)
            ? wide_residual::vf_nemochonk_wide_res_add_write_then_read_norm(
                  s_in, y_a, *y_b, ret_logit, wr_logit,
                  *next_blk.attn_read_logit, *next_blk.attn_norm,
                  cfg.wide_max_forget, cfg.norm_eps)
            : wide_residual::vf_nemochonk_wide_res_write_then_read_norm(
                  s_in, y_a, ret_logit, wr_logit,
                  *next_blk.attn_read_logit, *next_blk.attn_norm,
                  cfg.wide_max_forget, cfg.norm_eps);
        return {std::move(sn), BlockInputs{std::move(xn), std::nullopt}, std::nullopt};
    }

    if (fuse_final_readout) {
        auto [sn, hn] = (y_b != nullptr)
            ? wide_residual::vf_nemochonk_wide_res_add_write_then_read_norm(
                  s_in, y_a, *y_b, ret_logit, wr_logit,
                  *model.wide_residual_out_logit, *model.final_norm,
                  cfg.wide_max_forget, cfg.norm_eps)
            : wide_residual::vf_nemochonk_wide_res_write_then_read_norm(
                  s_in, y_a, ret_logit, wr_logit,
                  *model.wide_residual_out_logit, *model.final_norm,
                  cfg.wide_max_forget, cfg.norm_eps);
        return {std::move(sn), std::nullopt, std::move(hn)};
    }

    Array sn = (y_b != nullptr)
        ? wide_residual::vf_nemochonk_wide_res_add_write(
              s_in, y_a, *y_b, ret_logit, wr_logit, cfg.wide_max_forget)
        : wide_residual::vf_nemochonk_wide_res_write(
              s_in, y_a, ret_logit, wr_logit, cfg.wide_max_forget);
    return {std::move(sn), std::nullopt, std::nullopt};
}

BlockEndOutput run_moe_and_finish_block(
    const NemoChonkModel& model,
    size_t blk_idx,
    const Array& s_mid,
    const Array& x_ffn,
    const std::optional<Array>& x_routed,
    bool exact_lanes,
    bool fuse_final_readout) {
    const auto& cfg = model.cfg;
    const auto& blk = model.blocks[blk_idx];
    const Array& x_moe_in = (cfg.shortcut_moe_pos1 != 0 && x_routed.has_value()) ? *x_routed : x_ffn;

    std::optional<Array> y_shared_opt;
    std::optional<Array> y_routed_opt;
    if (exact_lanes &&
        x_ffn.ndim() == 2 && x_ffn.shape(0) >= 1 &&
        x_ffn.shape(0) <= vf::trellis_moe::union_split_max_rows &&
        blk.moe.bank_kind == MoeWeights::BankKind::Trellis &&
        blk.moe.trellis_bank.has_value() &&
        blk.moe.shared_w1.kind == LinearWeight::Kind::Mxfp8 &&
        blk.moe.shared_w2.kind == LinearWeight::Kind::Mxfp8 &&
        blk.moe.shared_w1.valid() && blk.moe.shared_w2.valid()) {
        auto sel = route_experts(cfg, blk.moe, x_moe_in, exact_lanes);
        Array z_lat = (cfg.moe_latent_dim > 0)
            ? blk.moe.routed_down_proj.project(x_moe_in, exact_lanes)
            : x_moe_in;
        const Array* norm_w = (cfg.moe_latent_dim > 0 && cfg.moe_latent_rms_norm != 0 &&
                               blk.moe.routed_expert_norm.has_value())
            ? &(*blk.moe.routed_expert_norm)
            : nullptr;
        if (auto folded = moe::try_forward_nemochonk_trellis_folded(
                *blk.moe.trellis_bank,
                *blk.moe.shared_w1.weight, *blk.moe.shared_w1.scales,
                *blk.moe.shared_w2.weight, *blk.moe.shared_w2.scales,
                x_ffn, z_lat, sel.ids, sel.weights,
                cfg.clamp_scale, norm_w, cfg.norm_eps)) {
            y_routed_opt = (cfg.moe_latent_dim > 0)
                ? blk.moe.routed_up_proj.project((*folded)[0], exact_lanes)
                : std::move((*folded)[0]);
            y_shared_opt = std::move((*folded)[1]);
        } else {
            Array y_lat = dispatch_moe_bank(
                cfg, blk.moe, z_lat, sel.ids, sel.weights, exact_lanes, norm_w);
            y_routed_opt = (cfg.moe_latent_dim > 0)
                ? blk.moe.routed_up_proj.project(y_lat, exact_lanes)
                : std::move(y_lat);
            y_shared_opt = run_dense_ffn(
                cfg, blk.moe.shared_w1, blk.moe.shared_w2, x_ffn, exact_lanes);
        }
    }

    Array y_shared = y_shared_opt.has_value()
        ? std::move(*y_shared_opt)
        : run_dense_ffn(cfg, blk.moe.shared_w1, blk.moe.shared_w2, x_ffn, exact_lanes);
    Array y_routed = y_routed_opt.has_value()
        ? std::move(*y_routed_opt)
        : run_routed_moe(cfg, blk.moe, x_moe_in, exact_lanes);
    if (blk.shortcut_moe_wr_logit.has_value()) {
        Array s_sh = wide_residual::vf_nemochonk_wide_res_write(
            s_mid, y_shared, *blk.ffn_ret_logit, *blk.ffn_wr_logit, cfg.wide_max_forget);
        const Array& ret = blk.shortcut_moe_ret_logit.has_value()
            ? *blk.shortcut_moe_ret_logit
            : *blk.ffn_ret_logit;
        return finish_block_write(
            model, blk_idx, s_sh, y_routed, nullptr, ret, *blk.shortcut_moe_wr_logit, fuse_final_readout);
    }
    return finish_block_write(
        model, blk_idx, s_mid, y_shared, &y_routed,
        *blk.ffn_ret_logit, *blk.ffn_wr_logit, fuse_final_readout);
}

Array finalize_readout(
    const NemoChonkModel& model,
    const Array& streams,
    bool exact_lanes) {
    Array h_norm = wide_residual::vf_nemochonk_wide_res_read_norm(
        streams, *model.wide_residual_out_logit, *model.final_norm, model.cfg.norm_eps);
    return model.project_lm_head(h_norm, exact_lanes);
}

size_t optional_nbytes(const std::optional<Array>& arr) noexcept {
    return arr.has_value() ? arr->nbytes() : 0;
}

} // namespace

Array TensorView::copy() const {
    const mx::Dtype dt = to_mlx_dtype(dtype);
    mx::Shape shape;
    shape.reserve(rank);
    size_t elems = 1;
    for (size_t i = 0; i < rank; ++i) {
        if (!dims || dims[i] < 0) {
            throw std::invalid_argument("invalid negative or null tensor dimension");
        }
        shape.push_back(dims[i]);
        elems *= static_cast<size_t>(dims[i]);
    }
    const size_t expected_bytes = elems * dt.size();
    if (bytes != expected_bytes) {
        throw std::invalid_argument("tensor view byte length mismatch");
    }
    if (bytes == 0) {
        return mx::zeros(shape, dt);
    }
    if (!data) {
        throw std::invalid_argument("null tensor view data pointer");
    }
    Array out(mx::allocator::malloc(bytes), shape, dt);
    std::memcpy(out.data<uint8_t>(), data, bytes);
    return out;
}

std::pair<Array, Array> pack_block_fp8_to_mxfp8(const Array& weight_bf16, const Array& qscale) {
    if (weight_bf16.ndim() != 2 || weight_bf16.dtype() != mx::bfloat16) {
        throw std::invalid_argument("pack_block_fp8_to_mxfp8 expects 2D BF16 weight");
    }
    const int rows = weight_bf16.shape(0);
    const int cols = weight_bf16.shape(1);
    if (cols <= 0 || cols % 32 != 0) {
        throw std::invalid_argument("pack_block_fp8_to_mxfp8 requires cols to be a positive multiple of 32");
    }
    const int blocks_per_row = cols / 32;
    if (qscale.ndim() != 2 || qscale.shape(0) != rows || qscale.shape(1) != blocks_per_row ||
        (qscale.dtype() != mx::float32 && qscale.dtype() != mx::bfloat16)) {
        throw std::invalid_argument("pack_block_fp8_to_mxfp8 qscale shape or dtype mismatch");
    }

    Array wc = mx::contiguous(weight_bf16);
    Array sc = mx::contiguous(
        qscale.dtype() == mx::float32 ? qscale : mx::astype(qscale, mx::float32));
    mx::eval({wc, sc});

    const auto* w_bits = reinterpret_cast<const uint16_t*>(wc.data<mx::bfloat16_t>());
    const float* s_ptr = sc.data<float>();

    std::vector<uint8_t> packed_bytes(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    std::vector<uint8_t> scale_bytes(static_cast<size_t>(rows) * static_cast<size_t>(blocks_per_row));

    for (int r = 0; r < rows; ++r) {
        const uint16_t* row_w = w_bits + static_cast<size_t>(r) * static_cast<size_t>(cols);
        const float* row_s = s_ptr + static_cast<size_t>(r) * static_cast<size_t>(blocks_per_row);
        uint8_t* dst_p = packed_bytes.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
        uint8_t* dst_s = scale_bytes.data() + static_cast<size_t>(r) * static_cast<size_t>(blocks_per_row);
        for (int b = 0; b < blocks_per_row; ++b) {
            const float qs = row_s[b];
            dst_s[b] = exact_ue8m0_from_f32(qs);
            for (int k = 0; k < 32; ++k) {
                const uint16_t w_u16 = row_w[b * 32 + k];
                const float w_f32 = bf16_bits_to_f32(w_u16);
                if (!std::isfinite(w_f32)) {
                    throw std::invalid_argument("non-finite BF16 weight in block-FP8 repack");
                }
                const uint8_t code = dsv41::quant::f32_to_e4m3fn(w_f32 / qs);
                const float recon = dsv41::quant::e4m3fn_to_f32(code) * qs;
                if (!std::isfinite(recon)) {
                    throw std::invalid_argument("non-finite MXFP8 reconstruction in block-FP8 repack");
                }
                if (bf16_ulp_distance(w_u16, f32_to_bf16_rne(recon)) > 1u) {
                    throw std::invalid_argument("lossy block-FP8 repack exceeded 1 BF16 ULP");
                }
                dst_p[b * 32 + k] = code;
            }
        }
    }

    const size_t u32_count = packed_bytes.size() / 4;
    Array w_u32(mx::allocator::malloc(packed_bytes.size()), {rows, cols / 4}, mx::uint32);
    std::memcpy(w_u32.data<uint8_t>(), packed_bytes.data(), u32_count * 4);
    Array s_u8(scale_bytes.data(), {rows, blocks_per_row}, mx::uint8);
    mx::eval({w_u32, s_u8});
    return {std::move(w_u32), std::move(s_u8)};
}

std::optional<Array> nc_bf16_gemv_row_exact(const Array& x2d, const Array& w) {
    if (mx::default_device() != mx::Device::gpu) {
        return std::nullopt;
    }
    if (x2d.ndim() != 2 || w.ndim() != 2 ||
        x2d.dtype() != mx::bfloat16 || w.dtype() != mx::bfloat16 ||
        !w.flags().row_contiguous || (x2d.offset() % 8) != 0 || (w.offset() % 8) != 0) {
        return std::nullopt;
    }
    const int lanes = x2d.shape(0);
    const int k = x2d.shape(1);
    const int n = w.shape(0);
    if (lanes < 1 || lanes > 16 || n < 1 || k < 128 || (k % 128) != 0 || w.shape(1) != k) {
        return std::nullopt;
    }

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_bf16_gemv_row_exact",
        {"x", "w"},
        {"y"},
        R"metal(
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lid = int(thread_index_in_simdgroup);
        const int base_row = int(threadgroup_position_in_grid.x) * (SG * RPS) + sg * RPS;
        if (base_row >= N_OUT) return;

        const int k4 = K_IN / 4;
        const device bfloat4* x_base = (const device bfloat4*)x;
        const device bfloat4* w_base = (const device bfloat4*)(w + size_t(base_row) * K_IN);

        float acc[RPS][W_LANES];
        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                acc[r][l] = 0.0f;
            }
        }

        const int valid_rows = min(RPS, N_OUT - base_row);
        if (valid_rows == RPS) {
            for (int k = lid; k < k4; k += 32) {
                float4 xv[W_LANES];
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    xv[l] = float4(x_base[size_t(l) * k4 + k]);
                }
                #pragma unroll
                for (int r = 0; r < RPS; ++r) {
                    const bfloat4 wv = w_base[size_t(r) * k4 + k];
                    #pragma unroll
                    for (int l = 0; l < W_LANES; ++l) {
                        acc[r][l] += wv.x * xv[l].x;
                        acc[r][l] += wv.y * xv[l].y;
                        acc[r][l] += wv.z * xv[l].z;
                        acc[r][l] += wv.w * xv[l].w;
                    }
                }
            }
        } else {
            for (int k = lid; k < k4; k += 32) {
                float4 xv[W_LANES];
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    xv[l] = float4(x_base[size_t(l) * k4 + k]);
                }
                for (int r = 0; r < valid_rows; ++r) {
                    const bfloat4 wv = w_base[size_t(r) * k4 + k];
                    #pragma unroll
                    for (int l = 0; l < W_LANES; ++l) {
                        acc[r][l] += wv.x * xv[l].x;
                        acc[r][l] += wv.y * xv[l].y;
                        acc[r][l] += wv.z * xv[l].z;
                        acc[r][l] += wv.w * xv[l].w;
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                #pragma unroll
                for (ushort sn = 16; sn >= 1; sn >>= 1) {
                    acc[r][l] += simd_shuffle_down(acc[r][l], sn);
                }
            }
        }

        if (lid == 0) {
            for (int r = 0; r < valid_rows; ++r) {
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    y[size_t(l) * N_OUT + (base_row + r)] = static_cast<bfloat16_t>(acc[r][l]);
                }
            }
        }
        )metal",
        "",
        true);

    const Array xc = (x2d.flags().row_contiguous && (x2d.offset() % 8) == 0)
        ? x2d
        : mx::contiguous(x2d);
    if ((xc.offset() % 8) != 0) {
        return std::nullopt;
    }
    const int sg = (n >= 64) ? 4 : 1;
    const int rps = (lanes == 1 && n >= 256) ? 2 : 1;
    const int rows_per_tg = sg * rps;
    const int tg_x = (n + rows_per_tg - 1) / rows_per_tg;
    return kernel(
        {xc, w},
        {{lanes, n}},
        {mx::bfloat16},
        {static_cast<uint32_t>(tg_x * 32 * sg), 1u, 1u},
        {static_cast<uint32_t>(32 * sg), 1u, 1u},
        {{"SG", sg}, {"RPS", rps}, {"W_LANES", lanes}, {"K_IN", k}, {"N_OUT", n}},
        std::nullopt,
        false,
        {})[0];
}

size_t LinearWeight::nbytes() const noexcept {
    size_t total = optional_nbytes(weight) + optional_nbytes(scales) + optional_nbytes(biases);
    if (trellis.has_value()) {
        total += trellis->words.nbytes() + trellis->rscale.nbytes() +
                 trellis->isign.nbytes() + trellis->osign.nbytes();
    }
    return total;
}

Array LinearWeight::project(const Array& x, bool exact_lanes) const {
    if (!valid()) {
        throw std::invalid_argument("attempted projection on uninitialized LinearWeight");
    }
    if (x.ndim() < 2 || x.shape(-1) != in_features) {
        throw std::invalid_argument("LinearWeight input feature dimension mismatch");
    }
    mx::Shape out_shape = x.shape();
    out_shape.back() = out_features;
    const int rows = static_cast<int>(x.size() / static_cast<size_t>(in_features));
    if (rows == 0) {
        return mx::zeros(out_shape, mx::bfloat16);
    }
    Array x2d = as_bf16_contig(mx::reshape(x, {rows, in_features}));

    Array y2d(0.0f);
    switch (kind) {
    case Kind::Bf16:
        y2d = project_bf16_matrix(x2d, *weight, exact_lanes);
        break;
    case Kind::Mxfp8:
        if (exact_lanes) {
            if (auto fast = dsv41::mxfp8_gemv::project(
                    x2d, *weight, *scales, Quant{32, 8}, QuantMode::mxfp8, false)) {
                y2d = std::move(*fast);
            } else if (rows > 1) {
                std::vector<Array> parts;
                parts.reserve(static_cast<size_t>(rows));
                for (int r = 0; r < rows; ++r) {
                    Array xr = mx::slice(x2d, {r, 0}, {r + 1, in_features});
                    parts.push_back(mx::quantized_matmul(
                        xr, *weight, *scales, std::nullopt, true, 32, 8, "mxfp8"));
                }
                y2d = mx::concatenate(std::move(parts), 0);
            } else {
                y2d = mx::quantized_matmul(
                    x2d, *weight, *scales, std::nullopt, true, 32, 8, "mxfp8");
            }
        } else if (rows <= 8) {
            if (auto fast = dsv41::mxfp8_gemv::project(
                    x2d, *weight, *scales, Quant{32, 8}, QuantMode::mxfp8, false)) {
                y2d = std::move(*fast);
            } else {
                y2d = mx::quantized_matmul(
                    x2d, *weight, *scales, std::nullopt, true, 32, 8, "mxfp8");
            }
        } else {
            y2d = mx::quantized_matmul(
                x2d, *weight, *scales, std::nullopt, true, 32, 8, "mxfp8");
        }
        break;
    case Kind::Affine:
        if (exact_lanes && rows > 1) {
            if (mx::default_device() == mx::Device::gpu && vf::row_exact_qmv::enabled()) {
                if (auto shared = vf::row_exact_qmv::project(
                        x2d, *weight, *scales, *biases, group_size, bits)) {
                    y2d = std::move(*shared);
                    break;
                }
            }
            std::vector<Array> parts;
            parts.reserve(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) {
                Array xr = mx::slice(x2d, {r, 0}, {r + 1, in_features});
                parts.push_back(mx::quantized_matmul(
                    xr, *weight, *scales, *biases, true, group_size, bits, "affine"));
            }
            y2d = mx::concatenate(std::move(parts), 0);
        } else {
            y2d = mx::quantized_matmul(
                x2d, *weight, *scales, *biases, true, group_size, bits, "affine");
        }
        break;
    case Kind::Trellis:
        if (exact_lanes) {
            if (rows > 1) {
                std::vector<Array> parts;
                parts.reserve(static_cast<size_t>(rows));
                for (int r = 0; r < rows; ++r) {
                    Array xr = mx::slice(x2d, {r, 0}, {r + 1, in_features});
                    parts.push_back(trellis::dense_decode(*trellis, xr));
                }
                y2d = mx::concatenate(std::move(parts), 0);
            } else {
                y2d = trellis::dense_decode(*trellis, x2d);
            }
        } else {
            y2d = trellis::project_linear(*trellis, x2d);
        }
        break;
    case Kind::Empty:
        throw std::invalid_argument("empty LinearWeight");
    }

    return (out_shape.size() == 2) ? y2d : mx::reshape(y2d, out_shape);
}

NemoChonkModel::NemoChonkModel(const NativeConfig& config) : cfg(config) {
    if (cfg.vocab_size <= 0 || cfg.dim <= 0 || cfg.n_layers <= 0 || cfg.num_blocks <= 0 ||
        cfg.max_position_embeddings <= 0 || !cfg.blocks) {
        throw std::invalid_argument("invalid NemoChonk NativeConfig geometry");
    }
    if (cfg.wide_n_streams != wide_residual::kNumStreams) {
        throw std::invalid_argument("NemoChonk requires wide_n_streams == 3");
    }
    block_specs.assign(cfg.blocks, cfg.blocks + cfg.num_blocks);
    cfg.blocks = block_specs.data();

    blocks.resize(static_cast<size_t>(cfg.num_blocks));
    sublayer_to_block.assign(static_cast<size_t>(cfg.n_layers), -1);
    sublayer_is_secondary.assign(static_cast<size_t>(cfg.n_layers), false);

    for (int i = 0; i < cfg.num_blocks; ++i) {
        const auto& spec = block_specs[static_cast<size_t>(i)];
        auto& blk = blocks[static_cast<size_t>(i)];
        blk.kind = static_cast<BlockKind>(spec.kind);
        blk.primary_sublayer = spec.primary_sublayer;
        blk.secondary_sublayer = spec.secondary_sublayer;
        if (spec.primary_sublayer < 0 || spec.primary_sublayer >= cfg.n_layers) {
            throw std::invalid_argument("NemoChonk primary_sublayer out of range");
        }
        sublayer_to_block[static_cast<size_t>(spec.primary_sublayer)] = i;
        sublayer_is_secondary[static_cast<size_t>(spec.primary_sublayer)] = false;
        if (spec.secondary_sublayer >= 0) {
            if (spec.secondary_sublayer >= cfg.n_layers) {
                throw std::invalid_argument("NemoChonk secondary_sublayer out of range");
            }
            sublayer_to_block[static_cast<size_t>(spec.secondary_sublayer)] = i;
            sublayer_is_secondary[static_cast<size_t>(spec.secondary_sublayer)] = true;
        }
    }
}

void NemoChonkModel::load_tensor(std::string_view name, const TensorView& view) {
    load_array(std::string(name), view.copy());
}

void NemoChonkModel::load_array(std::string name, Array arr) {
    if (finished_) {
        throw std::invalid_argument("NemoChonkModel already finished");
    }
    if (name == "output.weight" && arr.ndim() == 2 &&
        arr.shape(0) == cfg.vocab_size && arr.shape(1) == cfg.dim &&
        arr.dtype() == mx::bfloat16 &&
        dsv41::packed_head::vocabulary_packing_enabled()) {
        if (packed_lm_head.has_value() || lm_head.has_value()) {
            throw std::invalid_argument("duplicate output.weight");
        }
        if (auto packed = dsv41::packed_head::pack(arr)) {
            packed_lm_head = std::move(*packed);
            return;
        }
    }
    if (!tensors_.try_emplace(std::move(name), std::move(arr)).second) {
        throw std::invalid_argument("duplicate NemoChonk tensor");
    }
}

void NemoChonkModel::load_mxfp8_linear(
    std::string_view weight_name,
    const TensorView& packed_u32,
    const TensorView& scales_u8) {
    load_mxfp8_arrays(std::string(weight_name), packed_u32.copy(), scales_u8.copy());
}

void NemoChonkModel::load_mxfp8_arrays(std::string weight_name, Array packed_u32, Array scales_u8) {
    if (finished_) {
        throw std::invalid_argument("NemoChonkModel already finished");
    }
    if (packed_u32.ndim() != 2 || packed_u32.dtype() != mx::uint32 ||
        scales_u8.ndim() != 2 || scales_u8.dtype() != mx::uint8 ||
        packed_u32.shape(0) != scales_u8.shape(0) ||
        packed_u32.shape(1) != scales_u8.shape(1) * 8) {
        throw std::invalid_argument("invalid MXFP8 linear tensor layout for " + weight_name);
    }
    if (!mxfp8_linears_.try_emplace(
            std::move(weight_name),
            PendingMxfp8{mx::contiguous(packed_u32), mx::contiguous(scales_u8)}).second) {
        throw std::invalid_argument("duplicate MXFP8 linear weight");
    }
}

void NemoChonkModel::load_mxfp8_from_bf16_qscale(
    std::string_view weight_name,
    const TensorView& weight_bf16,
    const TensorView& qscale_view) {
    auto [packed, scales] = pack_block_fp8_to_mxfp8(weight_bf16.copy(), qscale_view.copy());
    load_mxfp8_arrays(std::string(weight_name), std::move(packed), std::move(scales));
}

void NemoChonkModel::load_affine_linear(
    std::string_view weight_name,
    const TensorView& packed_u32,
    const TensorView& scales_bf16,
    const TensorView& biases_bf16,
    int bits,
    int group_size) {
    load_affine_arrays(
        std::string(weight_name),
        packed_u32.copy(),
        scales_bf16.copy(),
        biases_bf16.copy(),
        bits,
        group_size);
}

void NemoChonkModel::load_affine_arrays(
    std::string weight_name,
    Array packed_u32,
    Array scales_bf16,
    Array biases_bf16,
    int bits,
    int group_size) {
    if (finished_) {
        throw std::invalid_argument("NemoChonkModel already finished");
    }
    if (packed_u32.ndim() != 2 || packed_u32.dtype() != mx::uint32 ||
        scales_bf16.ndim() != 2 || biases_bf16.shape() != scales_bf16.shape() ||
        packed_u32.shape(0) != scales_bf16.shape(0) || bits <= 0 || group_size <= 0) {
        throw std::invalid_argument("invalid affine linear layout for " + weight_name);
    }
    if (!affine_linears_.try_emplace(
            std::move(weight_name),
            PendingAffine{
                mx::contiguous(packed_u32),
                as_bf16_contig(scales_bf16),
                as_bf16_contig(biases_bf16),
                bits,
                group_size,
            }).second) {
        throw std::invalid_argument("duplicate affine linear weight");
    }
}

uint32_t* NemoChonkModel::allocate_mxfp4_expert_bank(
    int sublayer,
    int matrix_idx,
    uint8_t** out_scales,
    size_t* out_words,
    size_t* out_scale_bytes) {
    if (finished_) {
        throw std::invalid_argument("NemoChonkModel already finished");
    }
    if (!out_scales || !out_words || !out_scale_bytes || (matrix_idx != 0 && matrix_idx != 1) ||
        sublayer < 0 || sublayer >= cfg.n_layers) {
        throw std::invalid_argument("invalid MXFP4 expert bank allocation arguments");
    }
    const int blk_idx = sublayer_to_block[static_cast<size_t>(sublayer)];
    if (blk_idx < 0 || sublayer_is_secondary[static_cast<size_t>(sublayer)]) {
        throw std::invalid_argument("MXFP4 expert bank sublayer does not own an MoE block");
    }
    auto& blk = blocks[static_cast<size_t>(blk_idx)];
    if (blk.kind != BlockKind::DsaMoe && blk.kind != BlockKind::GdpMoe) {
        throw std::invalid_argument("MXFP4 expert bank target block is not MoE");
    }
    const int E = cfg.moe_num_experts;
    const int in_k = (cfg.moe_latent_dim > 0) ? cfg.moe_latent_dim : cfg.dim;
    const int n_hid = cfg.moe_expert_hidden_dim;
    const int out_dim = (matrix_idx == 0) ? n_hid : in_k;
    const int in_dim = (matrix_idx == 0) ? in_k : n_hid;
    if (E <= 0 || out_dim <= 0 || in_dim <= 0 || in_dim % 32 != 0) {
        throw std::invalid_argument("invalid MXFP4 expert bank dimensions");
    }
    const size_t words = static_cast<size_t>(E) * static_cast<size_t>(out_dim) *
                         static_cast<size_t>(in_dim / 8);
    const size_t scale_bytes = static_cast<size_t>(E) * static_cast<size_t>(out_dim) *
                               static_cast<size_t>(in_dim / 32);

    Array w_arr(mx::allocator::malloc(words * sizeof(uint32_t)),
                {E, out_dim, in_dim / 8}, mx::uint32);
    Array s_arr(mx::allocator::malloc(scale_bytes),
                {E, out_dim, in_dim / 32}, mx::uint8);

    auto& moe = blk.moe;
    if (moe.bank_kind != MoeWeights::BankKind::None &&
        moe.bank_kind != MoeWeights::BankKind::Mxfp4) {
        throw std::invalid_argument("conflicting expert bank format on MoE block");
    }
    moe.bank_kind = MoeWeights::BankKind::Mxfp4;
    if (matrix_idx == 0) {
        if (moe.w1_weight.has_value()) throw std::invalid_argument("duplicate w1 MXFP4 bank");
        moe.w1_weight = std::move(w_arr);
        moe.w1_scales = std::move(s_arr);
        *out_scales = moe.w1_scales->data<uint8_t>();
        *out_words = words;
        *out_scale_bytes = scale_bytes;
        return moe.w1_weight->data<uint32_t>();
    }
    if (moe.w2_weight.has_value()) throw std::invalid_argument("duplicate w2 MXFP4 bank");
    moe.w2_weight = std::move(w_arr);
    moe.w2_scales = std::move(s_arr);
    *out_scales = moe.w2_scales->data<uint8_t>();
    *out_words = words;
    *out_scale_bytes = scale_bytes;
    return moe.w2_weight->data<uint32_t>();
}

bool NemoChonkModel::try_load_packed_lm_head(int fd, uint64_t offset) {
    if (finished_) {
        throw std::invalid_argument("NemoChonkModel already finished");
    }
    if (packed_lm_head.has_value() || lm_head.has_value() || tensors_.contains("output.weight")) {
        throw std::invalid_argument("duplicate output.weight");
    }
    if (!dsv41::packed_head::vocabulary_packing_enabled()) {
        return false;
    }
    auto packed = dsv41::packed_head::pack_from_fd(
        fd, offset, cfg.vocab_size, cfg.dim, "output.weight");
    if (!packed) {
        return false;
    }
    packed_lm_head = std::move(*packed);
    return true;
}

bool NemoChonkModel::install_embedding(glm_mmap_embed::Source source, bool active) {
    streamed_embed_standby = source;
    if (active) {
        streamed_embed = std::move(source);
    }
    return true;
}

uint64_t NemoChonkModel::evict_embedding() {
    if (!streamed_embed_standby || !embed_tokens.has_value()) {
        return 0;
    }
    streamed_embed = streamed_embed_standby;
    const uint64_t freed = static_cast<uint64_t>(embed_tokens->nbytes());
    embed_tokens.reset();
    evicted_embed_bytes += freed;
    if (total_weight_bytes_ >= freed) {
        total_weight_bytes_ -= freed;
    }
    return freed;
}

uint64_t NemoChonkModel::resident_embed_bytes() const noexcept {
    return (streamed_embed_standby && embed_tokens.has_value())
        ? static_cast<uint64_t>(embed_tokens->nbytes())
        : 0;
}

void NemoChonkModel::finish() {
    if (finished_) {
        throw std::invalid_argument("NemoChonkModel already finished");
    }

    const auto take = [&](const std::string& key) -> Array {
        auto node = tensors_.extract(key);
        if (node.empty()) {
            throw std::invalid_argument("missing required NemoChonk tensor: " + key);
        }
        return std::move(node.mapped());
    };
    const auto take_opt = [&](const std::string& key) -> std::optional<Array> {
        auto node = tensors_.extract(key);
        if (node.empty()) return std::nullopt;
        return std::move(node.mapped());
    };
    const auto take_linear = [&](const std::string& weight_key, int expected_out, int expected_in) -> LinearWeight {
        LinearWeight lw;
        lw.out_features = expected_out;
        lw.in_features = expected_in;

        if (auto mnode = mxfp8_linears_.extract(weight_key); !mnode.empty()) {
            auto& pending = mnode.mapped();
            if (pending.weight.shape(0) != expected_out || pending.weight.shape(1) * 4 != expected_in ||
                pending.scales.shape(0) != expected_out || pending.scales.shape(1) * 32 != expected_in) {
                throw std::invalid_argument("MXFP8 linear shape mismatch for " + weight_key);
            }
            lw.kind = LinearWeight::Kind::Mxfp8;
            lw.bits = 8;
            lw.group_size = 32;
            lw.weight = std::move(pending.weight);
            lw.scales = std::move(pending.scales);
            return lw;
        }
        if (auto anode = affine_linears_.extract(weight_key); !anode.empty()) {
            auto& pending = anode.mapped();
            if (pending.weight.shape(0) != expected_out ||
                pending.scales.shape(0) != expected_out ||
                pending.scales.shape(1) * pending.group_size != expected_in ||
                pending.weight.shape(1) * 32 != expected_in * pending.bits) {
                throw std::invalid_argument("affine linear shape mismatch for " + weight_key);
            }
            lw.kind = LinearWeight::Kind::Affine;
            lw.bits = pending.bits;
            lw.group_size = pending.group_size;
            lw.weight = std::move(pending.weight);
            lw.scales = std::move(pending.scales);
            lw.biases = std::move(pending.biases);
            return lw;
        }

        // Check for raw qscale_weight paired directly in tensors_.
        const std::string_view suffix = ".weight";
        const std::string prefix = weight_key.ends_with(suffix)
            ? weight_key.substr(0, weight_key.size() - suffix.size())
            : weight_key;
        if (auto qscale = take_opt(prefix + ".qscale_weight")) {
            Array w = take(weight_key);
            if (w.dtype() == mx::uint32 && qscale->dtype() == mx::uint8) {
                if (w.shape(0) != expected_out || w.shape(1) * 4 != expected_in ||
                    qscale->shape(0) != expected_out || qscale->shape(1) * 32 != expected_in) {
                    throw std::invalid_argument("prepacked MXFP8 shape mismatch for " + weight_key);
                }
                lw.kind = LinearWeight::Kind::Mxfp8;
                lw.bits = 8;
                lw.group_size = 32;
                lw.weight = mx::contiguous(w);
                lw.scales = mx::contiguous(*qscale);
                return lw;
            }
            if (w.dtype() == mx::bfloat16 &&
                (qscale->dtype() == mx::float32 || qscale->dtype() == mx::bfloat16)) {
                auto [packed, scales] = pack_block_fp8_to_mxfp8(w, *qscale);
                if (packed.shape(0) != expected_out || packed.shape(1) * 4 != expected_in) {
                    throw std::invalid_argument("packed MXFP8 shape mismatch for " + weight_key);
                }
                lw.kind = LinearWeight::Kind::Mxfp8;
                lw.bits = 8;
                lw.group_size = 32;
                lw.weight = std::move(packed);
                lw.scales = std::move(scales);
                return lw;
            }
            throw std::invalid_argument("unsupported qscale dtype pair for " + weight_key);
        }

        // Check for 2D affine scales and biases stored directly in tensors_.
        if (auto scales = take_opt(prefix + ".scales")) {
            Array biases = take(prefix + ".biases");
            Array w = take(weight_key);
            if (w.ndim() != 2 || w.dtype() != mx::uint32 || scales->ndim() != 2 ||
                scales->shape(0) != expected_out || scales->shape(1) <= 0 ||
                expected_in % scales->shape(1) != 0) {
                throw std::invalid_argument("2D affine tensor shape mismatch for " + weight_key);
            }
            const int gs = expected_in / scales->shape(1);
            const int64_t total_bits = int64_t(w.shape(1)) * 32;
            if (total_bits % expected_in != 0) {
                throw std::invalid_argument("2D affine bit width mismatch for " + weight_key);
            }
            const int bits = static_cast<int>(total_bits / expected_in);
            lw.kind = LinearWeight::Kind::Affine;
            lw.bits = bits;
            lw.group_size = gs;
            lw.weight = mx::contiguous(w);
            lw.scales = as_bf16_contig(*scales);
            lw.biases = as_bf16_contig(biases);
            return lw;
        }

        // Check for 2D trellis entry stored directly in tensors_.
        if (auto tq_words = take_opt(prefix + ".tq_words")) {
            Array rscale = take(prefix + ".tq_rscale");
            Array isign = take(prefix + ".tq_isign");
            Array osign = take(prefix + ".tq_osign");
            lw.kind = LinearWeight::Kind::Trellis;
            lw.trellis = Weights::make_trellis_entry(
                prefix, std::move(*tq_words), rscale, isign, osign,
                2, 1, expected_out, expected_in, cfg.oqh_rot_block_in, TrellisCode::T3, false, true);
            return lw;
        }

        Array w = take(weight_key);
        if (w.ndim() != 2 || w.shape(0) != expected_out || w.shape(1) != expected_in) {
            throw std::invalid_argument("BF16 linear shape mismatch for " + weight_key);
        }
        lw.kind = LinearWeight::Kind::Bf16;
        lw.weight = as_bf16_contig(w);
        return lw;
    };

    const auto load_gdp = [&](const std::string& p, GdpWeights& g) {
        const int D = cfg.dim;
        const int h_qk = cfg.gdp_n_qk_heads;
        const int h_v = cfg.gdp_n_v_heads;
        const int dk = cfg.gdp_qk_head_dim;
        const int dv = cfg.gdp_v_head_dim;
        const int hh = cfg.gdp_num_householder;
        const int k_conv = cfg.gdp_conv_kernel_size;

        g.wq = take_linear(p + "attention.wq.weight", h_qk * dk, D);
        g.wk = take_linear(p + "attention.wk.weight", hh * h_qk * dk, D);
        g.wv = take_linear(p + "attention.wv.weight", hh * h_v * dv, D);
        g.w_beta = take_linear(p + "attention.w_beta.weight", hh * h_v, D);
        g.w_decay = take_linear(p + "attention.w_decay.weight", h_v, D);
        g.wo_gate = take_linear(p + "attention.wo_gate.weight", h_v * dv, D);
        g.wo = take_linear(p + "attention.wo.weight", D, h_v * dv);

        // Concatenate all six BF16 or MXFP8 input projections per block and free source weights
        // immediately so resident bytes stay flat and transient memory stays bounded to one block.
        const bool all_bf16 =
            g.wq.kind == LinearWeight::Kind::Bf16 &&
            g.wk.kind == LinearWeight::Kind::Bf16 &&
            g.wv.kind == LinearWeight::Kind::Bf16 &&
            g.w_decay.kind == LinearWeight::Kind::Bf16 &&
            g.w_beta.kind == LinearWeight::Kind::Bf16 &&
            g.wo_gate.kind == LinearWeight::Kind::Bf16;
        const bool all_mxfp8 =
            g.wq.kind == LinearWeight::Kind::Mxfp8 &&
            g.wk.kind == LinearWeight::Kind::Mxfp8 &&
            g.wv.kind == LinearWeight::Kind::Mxfp8 &&
            g.w_decay.kind == LinearWeight::Kind::Mxfp8 &&
            g.w_beta.kind == LinearWeight::Kind::Mxfp8 &&
            g.wo_gate.kind == LinearWeight::Kind::Mxfp8 &&
            g.wq.valid() && g.wk.valid() && g.wv.valid() &&
            g.w_decay.valid() && g.w_beta.valid() && g.wo_gate.valid() &&
            g.wq.bits == 8 && g.wk.bits == 8 && g.wv.bits == 8 &&
            g.w_decay.bits == 8 && g.w_beta.bits == 8 && g.wo_gate.bits == 8 &&
            g.wq.group_size == 32 && g.wk.group_size == 32 && g.wv.group_size == 32 &&
            g.w_decay.group_size == 32 && g.w_beta.group_size == 32 && g.wo_gate.group_size == 32 &&
            g.wq.weight->shape(1) == g.wk.weight->shape(1) &&
            g.wq.weight->shape(1) == g.wv.weight->shape(1) &&
            g.wq.weight->shape(1) == g.w_decay.weight->shape(1) &&
            g.wq.weight->shape(1) == g.w_beta.weight->shape(1) &&
            g.wq.weight->shape(1) == g.wo_gate.weight->shape(1) &&
            g.wq.scales->shape(1) == g.wk.scales->shape(1) &&
            g.wq.scales->shape(1) == g.wv.scales->shape(1) &&
            g.wq.scales->shape(1) == g.w_decay.scales->shape(1) &&
            g.wq.scales->shape(1) == g.w_beta.scales->shape(1) &&
            g.wq.scales->shape(1) == g.wo_gate.scales->shape(1);
        if (all_bf16 || all_mxfp8) {
            const int total_out = g.wq.out_features + g.wk.out_features + g.wv.out_features +
                                  g.w_decay.out_features + g.w_beta.out_features +
                                  g.wo_gate.out_features;
            LinearWeight fused;
            fused.out_features = total_out;
            fused.in_features = D;
            if (all_bf16) {
                fused.kind = LinearWeight::Kind::Bf16;
                fused.weight = mx::contiguous(mx::concatenate(
                    {*g.wq.weight, *g.wk.weight, *g.wv.weight,
                     *g.w_decay.weight, *g.w_beta.weight, *g.wo_gate.weight},
                    0));
                mx::eval(*fused.weight);
            } else {
                fused.kind = LinearWeight::Kind::Mxfp8;
                fused.bits = g.wq.bits;
                fused.group_size = g.wq.group_size;
                fused.weight = mx::contiguous(mx::concatenate(
                    {*g.wq.weight, *g.wk.weight, *g.wv.weight,
                     *g.w_decay.weight, *g.w_beta.weight, *g.wo_gate.weight},
                    0));
                fused.scales = mx::contiguous(mx::concatenate(
                    {*g.wq.scales, *g.wk.scales, *g.wv.scales,
                     *g.w_decay.scales, *g.w_beta.scales, *g.wo_gate.scales},
                    0));
                mx::eval({*fused.weight, *fused.scales});
            }
            g.w_in_fused = std::move(fused);
            g.in_q_end = g.wq.out_features;
            g.in_k_end = g.in_q_end + g.wk.out_features;
            g.in_v_end = g.in_k_end + g.wv.out_features;
            g.in_decay_end = g.in_v_end + g.w_decay.out_features;
            g.in_beta_end = g.in_decay_end + g.w_beta.out_features;
            g.in_gate_end = g.in_beta_end + g.wo_gate.out_features;
            g.wq = LinearWeight{};
            g.wk = LinearWeight{};
            g.wv = LinearWeight{};
            g.w_decay = LinearWeight{};
            g.w_beta = LinearWeight{};
            g.wo_gate = LinearWeight{};
            mx::synchronize();
            mx::clear_cache();
        }

        auto load_conv = [&](const std::string& key, int ch) {
            Array c = as_bf16_contig(take(key));
            if (c.ndim() == 3 && c.shape(1) == 1) {
                c = mx::reshape(c, {c.shape(0), c.shape(2)});
            }
            if (c.ndim() != 2 || c.shape(0) != ch || c.shape(1) != k_conv) {
                throw std::invalid_argument("GDP conv1d shape mismatch for " + key);
            }
            return c;
        };
        g.q_conv1d = load_conv(p + "attention.q_conv1d.weight", h_qk * dk);
        g.k_conv1d = load_conv(p + "attention.k_conv1d.weight", hh * h_qk * dk);
        g.v_conv1d = load_conv(p + "attention.v_conv1d.weight", hh * h_v * dv);
        g.a_log = as_f32_contig(take(p + "attention.decay.A_log"));
        g.dt_bias = as_f32_contig(take(p + "attention.decay.dt_bias"));
        g.o_norm = as_bf16_contig(take(p + "attention.o_norm.weight"));
    };

    const auto load_dsa = [&](const std::string& p, DsaWeights& d) {
        const int D = cfg.dim;
        const int h_q = cfg.dsa_n_heads;
        const int h_idx = cfg.dsa_idx_n_heads;
        const int idx_dim = cfg.dsa_idx_head_dim;

        d.wq = take_linear(p + "attention.wq.weight", h_q * dsa::kHeadDim, D);
        d.wk = take_linear(p + "attention.wk.weight", dsa::kHeadDim, D);
        d.wv = take_linear(p + "attention.wv.weight", dsa::kHeadDim, D);
        d.wo = take_linear(p + "attention.wo.weight", D, h_q * dsa::kHeadDim);
        d.idx_q_input_norm_w = as_bf16_contig(take(p + "attention.indexer.q_input_norm.weight"));
        d.idx_q_input_norm_b = as_bf16_contig(take(p + "attention.indexer.q_input_norm.bias"));
        d.idx_wq_b = take_linear(p + "attention.indexer.wq_b.weight", h_idx * idx_dim, D);
        d.idx_wk = take_linear(p + "attention.indexer.wk.weight", idx_dim, D);
        d.idx_k_norm_w = as_bf16_contig(take(p + "attention.indexer.k_norm.weight"));
        d.idx_k_norm_b = as_bf16_contig(take(p + "attention.indexer.k_norm.bias"));
        d.idx_weights_proj = take_linear(p + "attention.indexer.weights_proj.weight", h_idx, D);
    };

    const auto load_moe = [&](const std::string& p, FoldedBlockWeights& blk) {
        const int D = cfg.dim;
        const int E = cfg.moe_num_experts;
        const int in_k = (cfg.moe_latent_dim > 0) ? cfg.moe_latent_dim : D;
        const int n_hid = cfg.moe_expert_hidden_dim;
        const int sh_hid = cfg.moe_shared_hidden_dim > 0
            ? cfg.moe_shared_hidden_dim
            : (cfg.moe_num_shared_experts * cfg.moe_expert_hidden_dim);

        blk.ffn_norm = as_bf16_contig(take(p + "ffn_norm.weight"));
        blk.ffn_read_logit = as_f32_contig(take(p + "ffn_connection.reader.read_logit"));
        blk.ffn_ret_logit = as_f32_contig(take(p + "ffn_connection.writer.discount.retention_logit"));
        blk.ffn_wr_logit = as_f32_contig(take(p + "ffn_connection.writer.write_logit"));

        if (cfg.shortcut_moe_pos1 != 0) {
            blk.shortcut_moe_norm = as_bf16_contig(take(p + "shortcut_moe_pre_norm.weight"));
            blk.shortcut_moe_read_logit = as_f32_contig(take(p + "shortcut_moe_reader.read_logit"));
        } else {
            if (auto norm = take_opt(p + "shortcut_moe_pre_norm.weight")) {
                blk.shortcut_moe_norm = as_bf16_contig(*norm);
            }
            if (auto rd = take_opt(p + "shortcut_moe_reader.read_logit")) {
                blk.shortcut_moe_read_logit = as_f32_contig(*rd);
            }
        }
        if (auto ret = take_opt(p + "shortcut_moe_connection.writer.discount.retention_logit")) {
            blk.shortcut_moe_ret_logit = as_f32_contig(*ret);
        }
        if (auto wr = take_opt(p + "shortcut_moe_connection.writer.write_logit")) {
            blk.shortcut_moe_wr_logit = as_f32_contig(*wr);
        }

        auto& moe = blk.moe;
        moe.gate = take_linear(p + "gate.weight", E, D);
        if (auto b = take_opt(p + "router_biases")) {
            moe.expert_biases = as_f32_contig(*b);
        } else if (auto b2 = take_opt(p + "gate.bias")) {
            moe.expert_biases = as_f32_contig(*b2);
        }
        // Discard optional unused alias if both bias keys were present.
        (void)take_opt(p + "gate.bias");

        moe.shared_w1 = take_linear(p + "shared_experts.w1.weight", sh_hid, D);
        moe.shared_w2 = take_linear(p + "shared_experts.w2.weight", D, sh_hid);

        if (cfg.moe_latent_dim > 0) {
            moe.routed_down_proj = take_linear(p + "routed_expert_down_proj.weight", in_k, D);
            if (auto norm = take_opt(p + "routed_expert_norm.weight")) {
                moe.routed_expert_norm = as_bf16_contig(*norm);
            } else if (auto ln = take_opt(p + "expert_latent_rms_norm.weight")) {
                moe.routed_expert_norm = as_bf16_contig(*ln);
            } else if (auto un = take_opt(p + "routed_expert_up_norm.weight")) {
                moe.routed_expert_norm = as_bf16_contig(*un);
            }
            (void)take_opt(p + "routed_expert_up_norm.weight");
            moe.routed_up_proj = take_linear(p + "routed_expert_up_proj.weight", D, in_k);
        }

        // Resolve routed expert bank format.
        if (moe.bank_kind == MoeWeights::BankKind::Mxfp4) {
            if (!moe.w1_weight || !moe.w1_scales || !moe.w2_weight || !moe.w2_scales) {
                throw std::invalid_argument("incomplete MXFP4 expert bank at " + p);
            }
            return;
        }
        if (auto w1_tq = take_opt(p + "experts.w1.tq_words")) {
            const int rot = cfg.oqh_rot_block_in > 0 ? cfg.oqh_rot_block_in : 256;
            auto e1 = [&]() {
                Array w1_rs = take(p + "experts.w1.tq_rscale");
                Array w1_is = take(p + "experts.w1.tq_isign");
                Array w1_os = take(p + "experts.w1.tq_osign");
                return Weights::make_trellis_entry(
                    p + "experts.w1", std::move(*w1_tq), w1_rs, w1_is, w1_os,
                    3, E, n_hid, in_k, rot, TrellisCode::T3, true, true);
            }();
            w1_tq.reset();
            auto e2 = [&]() {
                Array w2_tq = take(p + "experts.w2.tq_words");
                Array w2_rs = take(p + "experts.w2.tq_rscale");
                Array w2_is = take(p + "experts.w2.tq_isign");
                Array w2_os = take(p + "experts.w2.tq_osign");
                return Weights::make_trellis_entry(
                    p + "experts.w2", std::move(w2_tq), w2_rs, w2_is, w2_os,
                    3, E, in_k, n_hid, rot, TrellisCode::T3, true, true);
            }();
            if (e2.isign.ndim() != 2) {
                throw std::invalid_argument("per-expert tq_isign required for " + p + "experts.w2");
            }
            const bool shared_w1 = (e1.isign.ndim() == 1);
            moe.bank_kind = MoeWeights::BankKind::Trellis;
            moe.rot_block_in = rot;
            moe.trellis_bank = moe::TrellisMoe2MatBank{std::move(e1), std::move(e2), E, shared_w1};
            mx::synchronize();
            mx::clear_cache();
            return;
        }
        if (auto w1_oqh_sc = take_opt(p + "experts.w1.oqh_scales")) {
            {
                Array w1_w = take(p + "experts.w1.weight");
                Array w1_b = take(p + "experts.w1.oqh_biases");
                Array w1_s = take(p + "experts.w1.oqh_signs");
                Array w2_w = take(p + "experts.w2.weight");
                Array w2_sc = take(p + "experts.w2.oqh_scales");
                Array w2_b = take(p + "experts.w2.oqh_biases");
                Array w2_s = take(p + "experts.w2.oqh_signs");

                if (w1_w.ndim() != 3 || w1_w.shape(0) != E || w1_w.shape(1) != n_hid ||
                    w2_w.ndim() != 3 || w2_w.shape(0) != E || w2_w.shape(1) != in_k ||
                    w1_oqh_sc->ndim() != 3 || w1_oqh_sc->shape(2) <= 0 || in_k % w1_oqh_sc->shape(2) != 0) {
                    throw std::invalid_argument("invalid oQh V1 expert bank shape at " + p);
                }
                const int gs = in_k / w1_oqh_sc->shape(2);
                const int bits = static_cast<int>((int64_t(w1_w.shape(2)) * 32) / in_k);
                const int rot = cfg.oqh_rot_block_in > 0 ? cfg.oqh_rot_block_in : 256;
                moe.bank_kind = MoeWeights::BankKind::AffineRotated;
                moe.affine_bits = bits;
                moe.affine_group_size = gs;
                moe.rot_block_in = rot;
                moe.w1_weight = mx::contiguous(w1_w);
                moe.w1_scales = as_bf16_contig(*w1_oqh_sc);
                moe.w1_biases = as_bf16_contig(w1_b);
                moe.w1_mask = build_oqh_mask(w1_s, in_k, rot, p + "experts.w1.oqh_signs");
                moe.w2_weight = mx::contiguous(w2_w);
                moe.w2_scales = as_bf16_contig(w2_sc);
                moe.w2_biases = as_bf16_contig(w2_b);
                moe.w2_mask = build_oqh_mask(w2_s, n_hid, rot, p + "experts.w2.oqh_signs");
                mx::eval({*moe.w1_weight, *moe.w1_scales, *moe.w1_biases, moe.w1_mask->bits,
                          *moe.w2_weight, *moe.w2_scales, *moe.w2_biases, moe.w2_mask->bits});
            }
            w1_oqh_sc.reset();
            mx::synchronize();
            mx::clear_cache();
            return;
        }
        if (auto w1_w = take_opt(p + "experts.w1.weight")) {
            {
                Array w1_sc = take(p + "experts.w1.scales");
                Array w1_b = take(p + "experts.w1.biases");
                Array w2_w = take(p + "experts.w2.weight");
                Array w2_sc = take(p + "experts.w2.scales");
                Array w2_b = take(p + "experts.w2.biases");
                if (w1_w->ndim() != 3 || w1_w->shape(0) != E || w1_w->shape(1) != n_hid ||
                    w2_w.ndim() != 3 || w2_w.shape(0) != E || w2_w.shape(1) != in_k ||
                    w1_sc.ndim() != 3 || w1_sc.shape(2) <= 0 || in_k % w1_sc.shape(2) != 0) {
                    throw std::invalid_argument("invalid affine expert bank shape at " + p);
                }
                const int gs = in_k / w1_sc.shape(2);
                const int bits = static_cast<int>((int64_t(w1_w->shape(2)) * 32) / in_k);
                moe.bank_kind = MoeWeights::BankKind::Affine;
                moe.affine_bits = bits;
                moe.affine_group_size = gs;
                moe.w1_weight = mx::contiguous(*w1_w);
                moe.w1_scales = as_bf16_contig(w1_sc);
                moe.w1_biases = as_bf16_contig(w1_b);
                moe.w2_weight = mx::contiguous(w2_w);
                moe.w2_scales = as_bf16_contig(w2_sc);
                moe.w2_biases = as_bf16_contig(w2_b);
                mx::eval({*moe.w1_weight, *moe.w1_scales, *moe.w1_biases,
                          *moe.w2_weight, *moe.w2_scales, *moe.w2_biases});
            }
            w1_w.reset();
            mx::synchronize();
            mx::clear_cache();
            return;
        }
        throw std::invalid_argument("missing routed expert bank at " + p);
    };

    if (!streamed_embed) {
        Array emb = as_bf16_contig(take("tok_embeddings.weight"));
        if (emb.ndim() != 2 || emb.shape(0) != cfg.vocab_size || emb.shape(1) != cfg.dim) {
            throw std::invalid_argument("tok_embeddings.weight shape mismatch");
        }
        embed_tokens = std::move(emb);
    } else {
        (void)take_opt("tok_embeddings.weight");
        if (streamed_embed.vocab_size != cfg.vocab_size || streamed_embed.hidden_size != cfg.dim) {
            throw std::invalid_argument("streamed embedding geometry mismatch");
        }
    }

    wide_residual_out_logit = as_f32_contig(take("wide_residual_readout.read_logit"));
    final_norm = as_bf16_contig(take("norm.weight"));
    if (!packed_lm_head.has_value()) {
        Array head = as_bf16_contig(take("output.weight"));
        if (head.ndim() != 2 || head.shape(0) != cfg.vocab_size || head.shape(1) != cfg.dim) {
            throw std::invalid_argument("output.weight shape mismatch");
        }
        lm_head = std::move(head);
    } else {
        (void)take_opt("output.weight");
    }

    for (auto& blk : blocks) {
        const std::string p = "layers." + std::to_string(blk.primary_sublayer) + ".";
        blk.attn_norm = as_bf16_contig(take(p + "attention_norm.weight"));
        blk.attn_read_logit = as_f32_contig(take(p + "attention_connection.reader.read_logit"));
        blk.attn_ret_logit = as_f32_contig(take(p + "attention_connection.writer.discount.retention_logit"));
        blk.attn_wr_logit = as_f32_contig(take(p + "attention_connection.writer.write_logit"));

        switch (blk.kind) {
        case BlockKind::GdpOnly:
            load_gdp(p, blk.gdp);
            break;
        case BlockKind::GdpDense: {
            load_gdp(p, blk.gdp);
            const std::string fp = "layers." + std::to_string(blk.secondary_sublayer) + ".";
            blk.ffn_norm = as_bf16_contig(take(fp + "ffn_norm.weight"));
            blk.ffn_read_logit = as_f32_contig(take(fp + "ffn_connection.reader.read_logit"));
            blk.ffn_ret_logit = as_f32_contig(take(fp + "ffn_connection.writer.discount.retention_logit"));
            blk.ffn_wr_logit = as_f32_contig(take(fp + "ffn_connection.writer.write_logit"));
            blk.dense_ffn.w1 = take_linear(fp + "ffn.ffn.w1.weight", cfg.dense_hidden_dim, cfg.dim);
            blk.dense_ffn.w2 = take_linear(fp + "ffn.ffn.w2.weight", cfg.dim, cfg.dense_hidden_dim);
            break;
        }
        case BlockKind::GdpMoe:
            load_gdp(p, blk.gdp);
            load_moe(p, blk);
            break;
        case BlockKind::DsaMoe:
            load_dsa(p, blk.dsa);
            load_moe(p, blk);
            break;
        }
    }

    if (!tensors_.empty()) {
        throw std::invalid_argument("unexpected leftover NemoChonk tensor: " + tensors_.begin()->first);
    }
    if (!mxfp8_linears_.empty()) {
        throw std::invalid_argument("unexpected leftover MXFP8 linear: " + mxfp8_linears_.begin()->first);
    }
    if (!affine_linears_.empty()) {
        throw std::invalid_argument("unexpected leftover affine linear: " + affine_linears_.begin()->first);
    }

    uint64_t bytes = optional_nbytes(embed_tokens) + optional_nbytes(wide_residual_out_logit) +
                     optional_nbytes(final_norm) + optional_nbytes(lm_head);
    if (packed_lm_head.has_value()) {
        bytes += packed_lm_head->nbytes();
    }
    for (const auto& blk : blocks) {
        bytes += optional_nbytes(blk.attn_norm) + optional_nbytes(blk.attn_read_logit) +
                 optional_nbytes(blk.attn_ret_logit) + optional_nbytes(blk.attn_wr_logit) +
                 optional_nbytes(blk.ffn_norm) + optional_nbytes(blk.ffn_read_logit) +
                 optional_nbytes(blk.ffn_ret_logit) + optional_nbytes(blk.ffn_wr_logit) +
                 optional_nbytes(blk.shortcut_moe_norm) + optional_nbytes(blk.shortcut_moe_read_logit) +
                 optional_nbytes(blk.shortcut_moe_ret_logit) + optional_nbytes(blk.shortcut_moe_wr_logit);
        bytes += blk.gdp.wq.nbytes() + blk.gdp.wk.nbytes() + blk.gdp.wv.nbytes() +
                 blk.gdp.w_beta.nbytes() + blk.gdp.w_decay.nbytes() +
                 blk.gdp.wo_gate.nbytes() + blk.gdp.wo.nbytes() +
                 blk.gdp.w_in_fused.nbytes() +
                 optional_nbytes(blk.gdp.q_conv1d) + optional_nbytes(blk.gdp.k_conv1d) +
                 optional_nbytes(blk.gdp.v_conv1d) + optional_nbytes(blk.gdp.a_log) +
                 optional_nbytes(blk.gdp.dt_bias) + optional_nbytes(blk.gdp.o_norm);
        bytes += blk.dsa.wq.nbytes() + blk.dsa.wk.nbytes() + blk.dsa.wv.nbytes() + blk.dsa.wo.nbytes() +
                 optional_nbytes(blk.dsa.idx_q_input_norm_w) + optional_nbytes(blk.dsa.idx_q_input_norm_b) +
                 blk.dsa.idx_wq_b.nbytes() + blk.dsa.idx_wk.nbytes() +
                 optional_nbytes(blk.dsa.idx_k_norm_w) + optional_nbytes(blk.dsa.idx_k_norm_b) +
                 blk.dsa.idx_weights_proj.nbytes();
        bytes += blk.dense_ffn.w1.nbytes() + blk.dense_ffn.w2.nbytes();
        bytes += blk.moe.gate.nbytes() + optional_nbytes(blk.moe.expert_biases) +
                 blk.moe.shared_w1.nbytes() + blk.moe.shared_w2.nbytes() +
                 blk.moe.routed_down_proj.nbytes() + optional_nbytes(blk.moe.routed_expert_norm) +
                 blk.moe.routed_up_proj.nbytes() +
                 optional_nbytes(blk.moe.w1_weight) + optional_nbytes(blk.moe.w1_scales) +
                 optional_nbytes(blk.moe.w1_biases) +
                 optional_nbytes(blk.moe.w2_weight) + optional_nbytes(blk.moe.w2_scales) +
                 optional_nbytes(blk.moe.w2_biases);
        if (blk.moe.w1_mask.has_value()) bytes += blk.moe.w1_mask->bits.nbytes();
        if (blk.moe.w2_mask.has_value()) bytes += blk.moe.w2_mask->bits.nbytes();
        if (blk.moe.trellis_bank.has_value()) {
            const auto& tb = *blk.moe.trellis_bank;
            bytes += tb.w1.words.nbytes() + tb.w1.rscale.nbytes() + tb.w1.isign.nbytes() + tb.w1.osign.nbytes() +
                     tb.w2.words.nbytes() + tb.w2.rscale.nbytes() + tb.w2.isign.nbytes() + tb.w2.osign.nbytes();
        }
    }
    total_weight_bytes_ = bytes;
    finished_ = true;
    mx::synchronize();
    mx::clear_cache();
}

uint64_t NemoChonkModel::weight_bytes() const noexcept {
    return total_weight_bytes_;
}

Array NemoChonkModel::embed_ids(std::span<const uint32_t> ids) const {
    if (ids.empty()) {
        return mx::zeros({0, cfg.dim}, mx::bfloat16);
    }
    for (uint32_t id : ids) {
        if (id >= static_cast<uint32_t>(cfg.vocab_size)) {
            throw std::out_of_range("NemoChonk token ID exceeds vocab_size");
        }
    }
    if (embed_tokens.has_value()) {
        Array idx(ids.data(), {static_cast<int>(ids.size())}, mx::uint32);
        return mx::take(*embed_tokens, idx, 0);
    }
    if (streamed_embed) {
        return glm_mmap_embed::lookup(streamed_embed, ids, cfg.vocab_size);
    }
    throw std::invalid_argument("NemoChonkModel has neither resident nor streamed embeddings");
}

Array NemoChonkModel::project_lm_head(const Array& h_norm, bool exact_lanes) const {
    const int rows = h_norm.shape(0);
    if (rows == 0) {
        return mx::zeros({0, cfg.vocab_size}, cfg.unemb_logits_in_fp32 ? mx::float32 : mx::bfloat16);
    }
    Array h2d = as_bf16_contig(mx::reshape(h_norm, {rows, cfg.dim}));
    const mx::Dtype out_dtype = cfg.unemb_logits_in_fp32 ? mx::float32 : mx::bfloat16;
    if (packed_lm_head.has_value()) {
        return dsv41::packed_head::simt(*packed_lm_head, h2d, out_dtype);
    }
    if (!lm_head.has_value()) {
        throw std::invalid_argument("NemoChonkModel has no lm_head");
    }
    if (cfg.unemb_logits_in_fp32 != 0) {
        Array hf = as_f32_contig(h2d);
        Array wf = as_f32_contig(*lm_head);
        if (exact_lanes && rows > 1) {
            Array wt = mx::transpose(wf);
            std::vector<Array> parts;
            parts.reserve(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) {
                Array hr = mx::slice(hf, {r, 0}, {r + 1, cfg.dim});
                parts.push_back(mx::matmul(hr, wt));
            }
            return mx::concatenate(std::move(parts), 0);
        }
        return mx::matmul(hf, mx::transpose(wf));
    }
    if (exact_lanes && rows > 1) {
        Array wt = mx::transpose(*lm_head);
        std::vector<Array> parts;
        parts.reserve(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r) {
            Array hr = mx::slice(h2d, {r, 0}, {r + 1, cfg.dim});
            parts.push_back(mx::matmul(hr, wt));
        }
        return mx::concatenate(std::move(parts), 0);
    }
    return mx::matmul(h2d, mx::transpose(*lm_head));
}

NemoChonkSession NemoChonkSession::create(const NemoChonkModel& model, int max_context) {
    NemoChonkSession s;
    const int cap = (max_context > 0)
        ? std::min(max_context, model.cfg.max_position_embeddings)
        : model.cfg.max_position_embeddings;
    s.max_context = cap;
    s.position = 0;
    s.block_state_ordinal.resize(model.blocks.size(), -1);
    int gdp_count = 0;
    int dsa_count = 0;
    for (size_t i = 0; i < model.blocks.size(); ++i) {
        if (model.blocks[i].kind == BlockKind::DsaMoe) {
            s.block_state_ordinal[i] = dsa_count++;
        } else {
            s.block_state_ordinal[i] = gdp_count++;
        }
    }
    s.gdp_states.resize(static_cast<size_t>(gdp_count));
    s.dsa_caches.resize(static_cast<size_t>(dsa_count));
    return s;
}

void NemoChonkSession::set_context_limit(const NemoChonkModel& model, int limit) {
    const int next = (limit > 0)
        ? std::min(limit, model.cfg.max_position_embeddings)
        : model.cfg.max_position_embeddings;
    if (next < position) {
        throw std::invalid_argument("NemoChonk context limit cannot shrink below current position");
    }
    max_context = next;
}

void NemoChonkSession::reset() {
    position = 0;
    for (auto& g : gdp_states) {
        g = GdpBlockState{};
    }
    for (auto& d : dsa_caches) {
        d = dsa::DsaKvCache{};
    }
    mx::synchronize();
    mx::clear_cache();
}

NemoChonkMark NemoChonkSession::capture_mark() const {
    NemoChonkMark mark;
    mark.position = position;
    mark.gdp_marks.reserve(gdp_states.size());
    for (const auto& g : gdp_states) {
        mark.gdp_marks.push_back(GdpMark{g.s_state, g.conv_q, g.conv_k, g.conv_v});
    }
    mark.dsa_marks.reserve(dsa_caches.size());
    for (const auto& d : dsa_caches) {
        mark.dsa_marks.push_back(DsaMark{d.length});
    }
    return mark;
}

void NemoChonkSession::restore_mark(const NemoChonkMark& mark) {
    if (mark.position > position ||
        mark.gdp_marks.size() != gdp_states.size() ||
        mark.dsa_marks.size() != dsa_caches.size()) {
        throw std::invalid_argument("invalid NemoChonk savepoint mark");
    }
    position = mark.position;
    for (size_t i = 0; i < gdp_states.size(); ++i) {
        gdp_states[i].s_state = mark.gdp_marks[i].s_state;
        gdp_states[i].conv_q = mark.gdp_marks[i].conv_q;
        gdp_states[i].conv_k = mark.gdp_marks[i].conv_k;
        gdp_states[i].conv_v = mark.gdp_marks[i].conv_v;
    }
    for (size_t i = 0; i < dsa_caches.size(); ++i) {
        if (mark.dsa_marks[i].length > dsa_caches[i].length) {
            throw std::invalid_argument("NemoChonk DSA savepoint length exceeds live cache");
        }
        dsa_caches[i].length = mark.dsa_marks[i].length;
    }
}

bool NemoChonkSession::same_dsa_buffers(const NemoChonkSession& other) const noexcept {
    if (dsa_caches.size() != other.dsa_caches.size()) return false;
    for (size_t i = 0; i < dsa_caches.size(); ++i) {
        if (dsa_caches[i].k_cache.data<uint8_t>() != other.dsa_caches[i].k_cache.data<uint8_t>() ||
            dsa_caches[i].v_cache.data<uint8_t>() != other.dsa_caches[i].v_cache.data<uint8_t>() ||
            dsa_caches[i].idx_k_cache.data<uint8_t>() != other.dsa_caches[i].idx_k_cache.data<uint8_t>()) {
            return false;
        }
    }
    return true;
}

void NemoChonkSession::visit_state_arrays(const std::function<void(const Array&)>& fn) const {
    for (const auto& g : gdp_states) {
        if (g.s_state) fn(*g.s_state);
        if (g.conv_q) fn(*g.conv_q);
        if (g.conv_k) fn(*g.conv_k);
        if (g.conv_v) fn(*g.conv_v);
    }
    for (const auto& d : dsa_caches) {
        if (d.capacity > 0) {
            fn(d.k_cache);
            fn(d.v_cache);
            fn(d.idx_k_cache);
        }
    }
}

Array forward_prefill(
    const NemoChonkModel& model,
    NemoChonkSession& session,
    std::span<const uint32_t> tokens,
    bool return_all_logits,
    bool logits_needed) {
    if (tokens.empty()) {
        throw std::invalid_argument("forward_prefill requires at least one token");
    }
    const int L = static_cast<int>(tokens.size());
    if (session.position + L > session.max_context) {
        throw std::invalid_argument("NemoChonk prefill exceeds session max_context");
    }
    const auto rollback_guard = session.capture_mark();
    try {
        const auto& cfg = model.cfg;
        Array h0 = model.embed_ids(tokens);
        Array s = wide_residual::wide_residual_init_broadcast(h0);
        const int pos0 = session.position;
        const bool fuse_final_readout = logits_needed && (return_all_logits || L == 1);
        std::vector<Array> pending_state;
        pending_state.reserve(24);

        BlockInputs cur_in = read_block_inputs(cfg, model.blocks[0], s);
        std::optional<Array> final_h_norm;

        for (size_t i = 0; i < model.blocks.size(); ++i) {
            const auto& blk = model.blocks[i];
            const int ord = session.block_state_ordinal[i];
            BlockEndOutput end_out;

            switch (blk.kind) {
            case BlockKind::GdpOnly: {
                Array y_attn = run_gdp_single(
                    cfg, blk.gdp, session.gdp_states[static_cast<size_t>(ord)], cur_in.x_attn, false);
                end_out = finish_block_write(
                    model, i, s, y_attn, nullptr, *blk.attn_ret_logit, *blk.attn_wr_logit, fuse_final_readout);
                break;
            }
            case BlockKind::GdpDense: {
                Array y_attn = run_gdp_single(
                    cfg, blk.gdp, session.gdp_states[static_cast<size_t>(ord)], cur_in.x_attn, false);
                auto [s_mid, x_ffn] = wide_residual::vf_nemochonk_wide_res_write_then_read_norm(
                    s, y_attn, *blk.attn_ret_logit, *blk.attn_wr_logit,
                    *blk.ffn_read_logit, *blk.ffn_norm, cfg.wide_max_forget, cfg.norm_eps);
                Array y_ffn = run_dense_ffn(cfg, blk.dense_ffn.w1, blk.dense_ffn.w2, x_ffn, false);
                end_out = finish_block_write(
                    model, i, s_mid, y_ffn, nullptr, *blk.ffn_ret_logit, *blk.ffn_wr_logit, fuse_final_readout);
                break;
            }
            case BlockKind::GdpMoe: {
                Array y_attn = run_gdp_single(
                    cfg, blk.gdp, session.gdp_states[static_cast<size_t>(ord)], cur_in.x_attn, false);
                auto [s_mid, x_ffn] = wide_residual::vf_nemochonk_wide_res_write_then_read_norm(
                    s, y_attn, *blk.attn_ret_logit, *blk.attn_wr_logit,
                    *blk.ffn_read_logit, *blk.ffn_norm, cfg.wide_max_forget, cfg.norm_eps);
                end_out = run_moe_and_finish_block(
                    model, i, s_mid, x_ffn, cur_in.x_routed, false, fuse_final_readout);
                break;
            }
            case BlockKind::DsaMoe: {
                Array y_attn = run_dsa_single(
                    cfg, blk.dsa, session.dsa_caches[static_cast<size_t>(ord)],
                    pos0, session.max_context, cur_in.x_attn, false);
                auto [s_mid, x_ffn] = wide_residual::vf_nemochonk_wide_res_write_then_read_norm(
                    s, y_attn, *blk.attn_ret_logit, *blk.attn_wr_logit,
                    *blk.ffn_read_logit, *blk.ffn_norm, cfg.wide_max_forget, cfg.norm_eps);
                end_out = run_moe_and_finish_block(
                    model, i, s_mid, x_ffn, cur_in.x_routed, false, fuse_final_readout);
                break;
            }
            }

            s = std::move(end_out.streams);
            if (end_out.next_inputs.has_value()) {
                cur_in = std::move(*end_out.next_inputs);
            }
            if (end_out.final_h_norm.has_value()) {
                final_h_norm = std::move(*end_out.final_h_norm);
            }

            if (L > 1) {
                if (blk.kind == BlockKind::DsaMoe) {
                    const auto& dc = session.dsa_caches[static_cast<size_t>(ord)];
                    pending_state.push_back(dc.k_cache);
                    pending_state.push_back(dc.v_cache);
                    pending_state.push_back(dc.idx_k_cache);
                } else {
                    const auto& gs = session.gdp_states[static_cast<size_t>(ord)];
                    pending_state.push_back(*gs.s_state);
                    pending_state.push_back(*gs.conv_q);
                    pending_state.push_back(*gs.conv_k);
                    pending_state.push_back(*gs.conv_v);
                }
                if (i + 1 < model.blocks.size() &&
                    (blk.kind == BlockKind::DsaMoe ||
                     ((i + 1) % static_cast<size_t>(kPrefillEvalBlockInterval) == 0))) {
                    pending_state.push_back(s);
                    pending_state.push_back(cur_in.x_attn);
                    if (cur_in.x_routed.has_value()) {
                        pending_state.push_back(*cur_in.x_routed);
                    }
                    mx::eval(pending_state);
                    pending_state.clear();
                }
            }
        }

        std::vector<Array> roots;
        Array logits(0.0f);
        if (logits_needed) {
            if (final_h_norm.has_value()) {
                logits = model.project_lm_head(*final_h_norm, false);
            } else {
                Array s_out = return_all_logits
                    ? s
                    : mx::contiguous(mx::slice(s, {L - 1, 0, 0}, {L, cfg.wide_n_streams, cfg.dim}));
                logits = finalize_readout(model, s_out, false);
            }
            roots.push_back(logits);
        }
        session.visit_state_arrays([&](const Array& a) { roots.push_back(a); });
        if (!roots.empty()) {
            mx::eval(roots);
        }
        session.position += L;
        return logits;
    } catch (...) {
        session.restore_mark(rollback_guard);
        throw;
    }
}

std::vector<std::optional<Array>> forward_prefill_cohort(
    const NemoChonkModel& model,
    std::span<const PrefillLane> lanes) {
    if (lanes.empty()) {
        return {};
    }

    // Set VESPERFORGE_NEMOCHONK_COHORT_SERIAL=1 for serial lane-by-lane prefill A/B runs.
    const char* serial_env = std::getenv("VESPERFORGE_NEMOCHONK_COHORT_SERIAL");
    const bool force_serial = serial_env != nullptr && std::strcmp(serial_env, "1") == 0;

    const size_t total_lanes = lanes.size();
    std::vector<NemoChonkMark> guards;
    guards.reserve(total_lanes);
    for (size_t i = 0; i < total_lanes; ++i) {
        const auto& lane = lanes[i];
        if (!lane.session) {
            throw std::invalid_argument("null session in NemoChonk prefill cohort");
        }
        if (lane.tokens.empty()) {
            throw std::invalid_argument("forward_prefill requires at least one token");
        }
        for (size_t j = 0; j < i; ++j) {
            if (lanes[j].session == lane.session) {
                throw std::invalid_argument("duplicate session in NemoChonk prefill cohort");
            }
        }
        const int L = static_cast<int>(lane.tokens.size());
        if (lane.session->position + L > lane.session->max_context) {
            throw std::invalid_argument("NemoChonk prefill exceeds session max_context");
        }
        guards.push_back(lane.session->capture_mark());
    }

    try {
        std::vector<std::optional<Array>> results(total_lanes);
        if (total_lanes == 1 || force_serial) {
            for (size_t i = 0; i < total_lanes; ++i) {
                const auto& lane = lanes[i];
                if (lane.logits_needed) {
                    results[i] = forward_prefill(model, *lane.session, lane.tokens, false, true);
                } else {
                    (void)forward_prefill(model, *lane.session, lane.tokens, false, false);
                }
            }
            return results;
        }

        const auto& cfg = model.cfg;
        std::vector<size_t> cursor(total_lanes, 0);

        while (true) {
            std::vector<size_t> active_indices;
            active_indices.reserve(total_lanes);
            for (size_t i = 0; i < total_lanes; ++i) {
                if (cursor[i] < lanes[i].tokens.size()) {
                    active_indices.push_back(i);
                }
            }
            if (active_indices.empty()) {
                break;
            }

            // Cap total rows per cohort step to kPrefillCohortMaxRows while packing slack fairly.
            std::vector<size_t> chunk_lens(active_indices.size(), 0);
            size_t budget = static_cast<size_t>(kPrefillCohortMaxRows);
            size_t undecided = active_indices.size();
            while (budget > 0 && undecided > 0) {
                const size_t share = std::max<size_t>(1, budget / undecided);
                size_t progress = 0;
                undecided = 0;
                for (size_t a = 0; a < active_indices.size(); ++a) {
                    const size_t idx = active_indices[a];
                    const size_t rem = lanes[idx].tokens.size() - cursor[idx] - chunk_lens[a];
                    if (rem == 0) {
                        continue;
                    }
                    const size_t add = std::min(rem, std::min(share, budget));
                    chunk_lens[a] += add;
                    budget -= add;
                    progress += add;
                    if (rem > add) {
                        ++undecided;
                    }
                    if (budget == 0) {
                        break;
                    }
                }
                if (progress == 0) {
                    break;
                }
            }

            const int W = static_cast<int>(active_indices.size());
            if (W == 1) {
                const size_t idx = active_indices[0];
                const size_t len = chunk_lens[0];
                const bool is_final = (cursor[idx] + len == lanes[idx].tokens.size());
                const bool emit = is_final && lanes[idx].logits_needed;
                auto slice_tokens = lanes[idx].tokens.subspan(cursor[idx], len);
                if (emit) {
                    results[idx] = forward_prefill(model, *lanes[idx].session, slice_tokens, false, true);
                } else {
                    (void)forward_prefill(model, *lanes[idx].session, slice_tokens, false, false);
                }
                cursor[idx] += len;
                continue;
            }

            std::vector<uint32_t> flat_tokens;
            std::vector<int> offsets(static_cast<size_t>(W) + 1, 0);
            std::vector<int> positions(static_cast<size_t>(W), 0);
            std::vector<int> max_contexts(static_cast<size_t>(W), 0);
            size_t total_rows = 0;
            for (int b = 0; b < W; ++b) {
                total_rows += chunk_lens[static_cast<size_t>(b)];
            }
            flat_tokens.reserve(total_rows);
            for (int b = 0; b < W; ++b) {
                const size_t idx = active_indices[static_cast<size_t>(b)];
                const size_t len = chunk_lens[static_cast<size_t>(b)];
                auto seg = lanes[idx].tokens.subspan(cursor[idx], len);
                flat_tokens.insert(flat_tokens.end(), seg.begin(), seg.end());
                offsets[static_cast<size_t>(b + 1)] = offsets[static_cast<size_t>(b)] + static_cast<int>(len);
                positions[static_cast<size_t>(b)] = lanes[idx].session->position;
                max_contexts[static_cast<size_t>(b)] = lanes[idx].session->max_context;
            }

            Array h0 = model.embed_ids(flat_tokens);
            Array s = wide_residual::wide_residual_init_broadcast(h0);
            std::vector<GdpBlockState*> gdp_ptrs(static_cast<size_t>(W));
            std::vector<dsa::DsaKvCache*> dsa_ptrs(static_cast<size_t>(W));
            std::vector<Array> pending_state;
            pending_state.reserve(static_cast<size_t>(W) * 8u + 4u);

            const int eval_interval = std::max(1, kPrefillEvalBlockInterval / W);
            BlockInputs cur_in = read_block_inputs(cfg, model.blocks[0], s);

            for (size_t i = 0; i < model.blocks.size(); ++i) {
                const auto& blk = model.blocks[i];
                const int ord = lanes[active_indices[0]].session->block_state_ordinal[i];
                BlockEndOutput end_out;

                switch (blk.kind) {
                case BlockKind::GdpOnly: {
                    for (int b = 0; b < W; ++b) {
                        gdp_ptrs[static_cast<size_t>(b)] =
                            &lanes[active_indices[static_cast<size_t>(b)]].session->gdp_states[static_cast<size_t>(ord)];
                    }
                    Array y_attn = run_gdp_cohort(cfg, blk.gdp, gdp_ptrs, offsets, cur_in.x_attn, false);
                    end_out = finish_block_write(
                        model, i, s, y_attn, nullptr, *blk.attn_ret_logit, *blk.attn_wr_logit, false);
                    break;
                }
                case BlockKind::GdpDense: {
                    for (int b = 0; b < W; ++b) {
                        gdp_ptrs[static_cast<size_t>(b)] =
                            &lanes[active_indices[static_cast<size_t>(b)]].session->gdp_states[static_cast<size_t>(ord)];
                    }
                    Array y_attn = run_gdp_cohort(cfg, blk.gdp, gdp_ptrs, offsets, cur_in.x_attn, false);
                    auto [s_mid, x_ffn] = wide_residual::vf_nemochonk_wide_res_write_then_read_norm(
                        s, y_attn, *blk.attn_ret_logit, *blk.attn_wr_logit,
                        *blk.ffn_read_logit, *blk.ffn_norm, cfg.wide_max_forget, cfg.norm_eps);
                    Array y_ffn = run_dense_ffn(cfg, blk.dense_ffn.w1, blk.dense_ffn.w2, x_ffn, false);
                    end_out = finish_block_write(
                        model, i, s_mid, y_ffn, nullptr, *blk.ffn_ret_logit, *blk.ffn_wr_logit, false);
                    break;
                }
                case BlockKind::GdpMoe: {
                    for (int b = 0; b < W; ++b) {
                        gdp_ptrs[static_cast<size_t>(b)] =
                            &lanes[active_indices[static_cast<size_t>(b)]].session->gdp_states[static_cast<size_t>(ord)];
                    }
                    Array y_attn = run_gdp_cohort(cfg, blk.gdp, gdp_ptrs, offsets, cur_in.x_attn, false);
                    auto [s_mid, x_ffn] = wide_residual::vf_nemochonk_wide_res_write_then_read_norm(
                        s, y_attn, *blk.attn_ret_logit, *blk.attn_wr_logit,
                        *blk.ffn_read_logit, *blk.ffn_norm, cfg.wide_max_forget, cfg.norm_eps);
                    end_out = run_moe_and_finish_block(
                        model, i, s_mid, x_ffn, cur_in.x_routed, false, false);
                    break;
                }
                case BlockKind::DsaMoe: {
                    for (int b = 0; b < W; ++b) {
                        dsa_ptrs[static_cast<size_t>(b)] =
                            &lanes[active_indices[static_cast<size_t>(b)]].session->dsa_caches[static_cast<size_t>(ord)];
                    }
                    Array y_attn = run_dsa_cohort(
                        cfg, blk.dsa, dsa_ptrs, positions, max_contexts, offsets, cur_in.x_attn, false);
                    auto [s_mid, x_ffn] = wide_residual::vf_nemochonk_wide_res_write_then_read_norm(
                        s, y_attn, *blk.attn_ret_logit, *blk.attn_wr_logit,
                        *blk.ffn_read_logit, *blk.ffn_norm, cfg.wide_max_forget, cfg.norm_eps);
                    end_out = run_moe_and_finish_block(
                        model, i, s_mid, x_ffn, cur_in.x_routed, false, false);
                    break;
                }
                }

                s = std::move(end_out.streams);
                if (end_out.next_inputs.has_value()) {
                    cur_in = std::move(*end_out.next_inputs);
                }

                if (blk.kind == BlockKind::DsaMoe) {
                    for (int b = 0; b < W; ++b) {
                        const auto& dc = lanes[active_indices[static_cast<size_t>(b)]].session->dsa_caches[static_cast<size_t>(ord)];
                        pending_state.push_back(dc.k_cache);
                        pending_state.push_back(dc.v_cache);
                        pending_state.push_back(dc.idx_k_cache);
                    }
                } else {
                    for (int b = 0; b < W; ++b) {
                        const auto& gs = lanes[active_indices[static_cast<size_t>(b)]].session->gdp_states[static_cast<size_t>(ord)];
                        pending_state.push_back(*gs.s_state);
                        pending_state.push_back(*gs.conv_q);
                        pending_state.push_back(*gs.conv_k);
                        pending_state.push_back(*gs.conv_v);
                    }
                }
                if (i + 1 < model.blocks.size() &&
                    (blk.kind == BlockKind::DsaMoe ||
                     ((i + 1) % static_cast<size_t>(eval_interval) == 0))) {
                    pending_state.push_back(s);
                    pending_state.push_back(cur_in.x_attn);
                    if (cur_in.x_routed.has_value()) {
                        pending_state.push_back(*cur_in.x_routed);
                    }
                    mx::eval(pending_state);
                    pending_state.clear();
                }
            }

            std::vector<size_t> emit_lane_indices;
            std::vector<Array> last_streams;
            emit_lane_indices.reserve(static_cast<size_t>(W));
            last_streams.reserve(static_cast<size_t>(W));
            for (int b = 0; b < W; ++b) {
                const size_t idx = active_indices[static_cast<size_t>(b)];
                const size_t len = chunk_lens[static_cast<size_t>(b)];
                if (cursor[idx] + len == lanes[idx].tokens.size() && lanes[idx].logits_needed) {
                    const int last_row = offsets[static_cast<size_t>(b + 1)] - 1;
                    emit_lane_indices.push_back(idx);
                    last_streams.push_back(mx::contiguous(
                        mx::slice(s, {last_row, 0, 0}, {last_row + 1, cfg.wide_n_streams, cfg.dim})));
                }
            }

            std::vector<Array> roots;
            if (!emit_lane_indices.empty()) {
                Array s_emit = (last_streams.size() == 1)
                    ? last_streams[0]
                    : mx::concatenate(std::move(last_streams), 0);
                Array logits_emit = finalize_readout(model, s_emit, true);
                roots.push_back(logits_emit);
                for (size_t e = 0; e < emit_lane_indices.size(); ++e) {
                    Array row_logits = (emit_lane_indices.size() == 1)
                        ? logits_emit
                        : mx::contiguous(mx::slice(
                              logits_emit,
                              {static_cast<int>(e), 0},
                              {static_cast<int>(e + 1), cfg.vocab_size}));
                    results[emit_lane_indices[e]] = row_logits;
                    roots.push_back(row_logits);
                }
            }
            for (int b = 0; b < W; ++b) {
                const size_t idx = active_indices[static_cast<size_t>(b)];
                lanes[idx].session->visit_state_arrays([&](const Array& a) { roots.push_back(a); });
            }
            if (!roots.empty()) {
                mx::eval(roots);
            }
            for (int b = 0; b < W; ++b) {
                const size_t idx = active_indices[static_cast<size_t>(b)];
                const size_t len = chunk_lens[static_cast<size_t>(b)];
                lanes[idx].session->position += static_cast<int>(len);
                cursor[idx] += len;
            }
        }

        return results;
    } catch (...) {
        for (size_t i = 0; i < total_lanes; ++i) {
            lanes[i].session->restore_mark(guards[i]);
        }
        throw;
    }
}

Array forward_decode_batch(
    const NemoChonkModel& model,
    std::span<NemoChonkSession* const> lanes,
    std::span<const uint32_t> tokens) {
    if (lanes.empty() || lanes.size() != tokens.size()) {
        throw std::invalid_argument("forward_decode_batch requires non-empty matched lanes and tokens");
    }
    const int W = static_cast<int>(lanes.size());
    std::vector<NemoChonkMark> guards;
    guards.reserve(static_cast<size_t>(W));
    std::vector<int> positions(static_cast<size_t>(W));
    std::vector<int> max_contexts(static_cast<size_t>(W));

    for (int b = 0; b < W; ++b) {
        auto* sess = lanes[static_cast<size_t>(b)];
        if (!sess) {
            throw std::invalid_argument("null session in forward_decode_batch");
        }
        if (sess->position + 1 > sess->max_context) {
            throw std::invalid_argument("NemoChonk decode exceeds session max_context");
        }
        guards.push_back(sess->capture_mark());
        positions[static_cast<size_t>(b)] = sess->position;
        max_contexts[static_cast<size_t>(b)] = sess->max_context;
    }

    try {
        const auto& cfg = model.cfg;
        Array h0 = model.embed_ids(tokens);
        Array s = wide_residual::wide_residual_init_broadcast(h0);

        std::vector<GdpBlockState*> gdp_ptrs(static_cast<size_t>(W));
        std::vector<dsa::DsaKvCache*> dsa_ptrs(static_cast<size_t>(W));

        BlockInputs cur_in = read_block_inputs(cfg, model.blocks[0], s);
        std::optional<Array> final_h_norm;

        for (size_t i = 0; i < model.blocks.size(); ++i) {
            const auto& blk = model.blocks[i];
            const int ord = lanes[0]->block_state_ordinal[i];
            BlockEndOutput end_out;

            switch (blk.kind) {
            case BlockKind::GdpOnly: {
                for (int b = 0; b < W; ++b) {
                    gdp_ptrs[static_cast<size_t>(b)] =
                        &lanes[static_cast<size_t>(b)]->gdp_states[static_cast<size_t>(ord)];
                }
                Array y_attn = run_gdp_batch_decode(cfg, blk.gdp, gdp_ptrs, cur_in.x_attn);
                end_out = finish_block_write(
                    model, i, s, y_attn, nullptr, *blk.attn_ret_logit, *blk.attn_wr_logit, true);
                break;
            }
            case BlockKind::GdpDense: {
                for (int b = 0; b < W; ++b) {
                    gdp_ptrs[static_cast<size_t>(b)] =
                        &lanes[static_cast<size_t>(b)]->gdp_states[static_cast<size_t>(ord)];
                }
                Array y_attn = run_gdp_batch_decode(cfg, blk.gdp, gdp_ptrs, cur_in.x_attn);
                auto [s_mid, x_ffn] = wide_residual::vf_nemochonk_wide_res_write_then_read_norm(
                    s, y_attn, *blk.attn_ret_logit, *blk.attn_wr_logit,
                    *blk.ffn_read_logit, *blk.ffn_norm, cfg.wide_max_forget, cfg.norm_eps);
                Array y_ffn = run_dense_ffn(cfg, blk.dense_ffn.w1, blk.dense_ffn.w2, x_ffn, true);
                end_out = finish_block_write(
                    model, i, s_mid, y_ffn, nullptr, *blk.ffn_ret_logit, *blk.ffn_wr_logit, true);
                break;
            }
            case BlockKind::GdpMoe: {
                for (int b = 0; b < W; ++b) {
                    gdp_ptrs[static_cast<size_t>(b)] =
                        &lanes[static_cast<size_t>(b)]->gdp_states[static_cast<size_t>(ord)];
                }
                Array y_attn = run_gdp_batch_decode(cfg, blk.gdp, gdp_ptrs, cur_in.x_attn);
                auto [s_mid, x_ffn] = wide_residual::vf_nemochonk_wide_res_write_then_read_norm(
                    s, y_attn, *blk.attn_ret_logit, *blk.attn_wr_logit,
                    *blk.ffn_read_logit, *blk.ffn_norm, cfg.wide_max_forget, cfg.norm_eps);
                end_out = run_moe_and_finish_block(
                    model, i, s_mid, x_ffn, cur_in.x_routed, true, true);
                break;
            }
            case BlockKind::DsaMoe: {
                for (int b = 0; b < W; ++b) {
                    dsa_ptrs[static_cast<size_t>(b)] =
                        &lanes[static_cast<size_t>(b)]->dsa_caches[static_cast<size_t>(ord)];
                }
                Array y_attn = run_dsa_batch_decode(
                    cfg, blk.dsa, dsa_ptrs, positions, max_contexts, cur_in.x_attn);
                auto [s_mid, x_ffn] = wide_residual::vf_nemochonk_wide_res_write_then_read_norm(
                    s, y_attn, *blk.attn_ret_logit, *blk.attn_wr_logit,
                    *blk.ffn_read_logit, *blk.ffn_norm, cfg.wide_max_forget, cfg.norm_eps);
                end_out = run_moe_and_finish_block(
                    model, i, s_mid, x_ffn, cur_in.x_routed, true, true);
                break;
            }
            }

            s = std::move(end_out.streams);
            if (end_out.next_inputs.has_value()) {
                cur_in = std::move(*end_out.next_inputs);
            }
            if (end_out.final_h_norm.has_value()) {
                final_h_norm = std::move(*end_out.final_h_norm);
            }
        }

        Array logits = final_h_norm.has_value()
            ? model.project_lm_head(*final_h_norm, true)
            : finalize_readout(model, s, true);
        std::vector<Array> roots;
        roots.push_back(logits);
        for (int b = 0; b < W; ++b) {
            lanes[static_cast<size_t>(b)]->visit_state_arrays(
                [&](const Array& a) { roots.push_back(a); });
        }
        mx::eval(roots);
        for (int b = 0; b < W; ++b) {
            lanes[static_cast<size_t>(b)]->position += 1;
        }
        return logits;
    } catch (...) {
        for (int b = 0; b < W; ++b) {
            lanes[static_cast<size_t>(b)]->restore_mark(guards[static_cast<size_t>(b)]);
        }
        throw;
    }
}

} // namespace vf::nemochonk
