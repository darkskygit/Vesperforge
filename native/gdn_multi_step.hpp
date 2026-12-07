#pragma once

#include "metal_kernel.hpp"
#include "gdn_native.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vf::gdn_multistep {

namespace metal {

// Multi-lane, multi-step register-resident GDN decode kernel.
// Preserves the exact arithmetic order and threadgroup layout of `vf::gdn::metal::decode`,
// keeping the FP32 recurrent state (and 3-tap conv1d window) in registers across `steps`
// while launching all `lanes * HV` heads in a single Metal dispatch (`grid.z = lanes * HV`).
inline constexpr auto decode = R"metal(
#ifdef VF_GDN_MULTISTEP_SPLIT
#define VF_GDN_LANE_BASE size_t(0)
#else
#define VF_GDN_LANE_BASE size_t(w_idx)
#endif
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint wg = threadgroup_position_in_grid.z;
    const uint w_idx = wg / uint(HV);
    const uint hv = wg % uint(HV);
    const uint hk = hv / uint(HV / HK);
    const int n_steps = steps;

    threadgroup T tq[DK];
    threadgroup T tk[DK];
    threadgroup T tv[DV];
    threadgroup T ty[DV];
    threadgroup float tg_g[1];
    threadgroup T tg_beta[1];

    // Recurrence geometry (packed kernel): four lanes per value row.
    constexpr int lanes_per_row = 4;
    constexpr int rows_per_simdgroup = 32 / lanes_per_row;
    constexpr int values_per_lane = DK / lanes_per_row;
    constexpr int partials_per_lane = values_per_lane / 4;
    const int lane_in_row = int(lane) & (lanes_per_row - 1);
    const int dv_idx = int(sg) * rows_per_simdgroup + int(lane) / lanes_per_row;

    const size_t head_state_base =
        (VF_GDN_LANE_BASE * size_t(HV) + size_t(hv)) * size_t(DV) * size_t(DK);
    const size_t row_lane_offset =
        size_t(dv_idx) * size_t(DK) + size_t(lane_in_row * values_per_lane);
    auto i_state = state_in + head_state_base + row_lane_offset;
    auto o_state = state_out + head_state_base + row_lane_offset;

    float state[values_per_lane];
    const auto i_state4 = reinterpret_cast<const device float4*>(i_state);
    for (int i = 0; i < values_per_lane / 4; ++i) {
        const float4 v = i_state4[i];
        state[i * 4 + 0] = v.x;
        state[i * 4 + 1] = v.y;
        state[i * 4 + 2] = v.z;
        state[i * 4 + 3] = v.w;
    }

    // Conv1d metadata & sliding 3-tap history kept in registers for sg < 3.
    const bool is_q = sg == 0;
    const bool is_k = sg == 1;
    const uint conv_head = (is_q || is_k) ? hk : hv;
    const uint channel_base = is_q
        ? conv_head * uint(DK)
        : (is_k ? uint(HK) * uint(DK) + conv_head * uint(DK)
                : 2 * uint(HK) * uint(DK) + conv_head * uint(DV));
    const bool write_conv = !(is_q || is_k) || (hv % uint(HV / HK)) == 0;

    T c0[4];
    T c1[4];
    T c2[4];
    if (sg < 3) {
        const size_t lane_conv_in = VF_GDN_LANE_BASE * 3u * size_t(C);
        for (uint i = 0; i < 4; ++i) {
            const uint channel = channel_base + lane * 4 + i;
            c0[i] = conv_state[lane_conv_in + channel];
            c1[i] = conv_state[lane_conv_in + size_t(C) + channel];
            c2[i] = conv_state[lane_conv_in + 2u * size_t(C) + channel];
        }
    }

    for (int step = 0; step < n_steps; ++step) {
        if (sg < 3) {
            const size_t step_qkv_base =
                (size_t(w_idx) * size_t(n_steps) + size_t(step)) * size_t(C);
            T activated[4];
            T l2acc = T(0);
            float sumsq = 0.0f;
            for (uint i = 0; i < 4; ++i) {
                const uint channel = channel_base + lane * 4 + i;
                const T x_cur = qkv[step_qkv_base + channel];
                const T taps[4] = {c0[i], c1[i], c2[i], x_cur};
                float acc = 0.0f;
                for (uint tap = 0; tap < 4; ++tap) {
                    acc += float(taps[tap]) * float(conv_w[channel * 4 + tap]);
                }
                const T conv = T(acc);
                const auto sy = 1 / (1 + metal::precise::exp(metal::abs(conv)));
                const T act = conv * T((conv < T(0)) ? sy : 1 - sy);
                activated[i] = act;
                if constexpr (DenseVariant) {
                    const float val = float(act);
                    sumsq += val * val;
                } else {
                    const T sqv = T(float(act) * float(act));
                    l2acc = T(float(l2acc) + float(sqv));
                }

                c0[i] = c1[i];
                c1[i] = c2[i];
                c2[i] = x_cur;
                if (write_conv) {
#ifdef VF_GDN_MULTISTEP_CHECKPOINTS
                    if (step + 1 < n_steps) {
                        const size_t cp_base =
                            (size_t(w_idx) * size_t(n_steps - 1) + size_t(step)) * 3u * size_t(C);
                        conv_checkpoints_out[cp_base + channel] = c0[i];
                        conv_checkpoints_out[cp_base + size_t(C) + channel] = c1[i];
                        conv_checkpoints_out[cp_base + 2u * size_t(C) + channel] = c2[i];
                    } else {
                        const size_t lane_conv_out = VF_GDN_LANE_BASE * 3u * size_t(C);
                        conv_out[lane_conv_out + channel] = c0[i];
                        conv_out[lane_conv_out + size_t(C) + channel] = c1[i];
                        conv_out[lane_conv_out + 2u * size_t(C) + channel] = c2[i];
                    }
#else
                    if (step + 1 == n_steps) {
                        const size_t lane_conv_out = VF_GDN_LANE_BASE * 3u * size_t(C);
                        conv_out[lane_conv_out + channel] = c0[i];
                        conv_out[lane_conv_out + size_t(C) + channel] = c1[i];
                        conv_out[lane_conv_out + 2u * size_t(C) + channel] = c2[i];
                    }
#endif
                }
            }

            if (is_q || is_k) {
                if constexpr (DenseVariant) {
                    sumsq = simd_sum(sumsq);
                    const float inv = metal::precise::rsqrt(sumsq / float(DK) + float(eps) / float(DK));
                    const T scale = is_q ? q_scale : k_scale;
                    for (uint i = 0; i < 4; ++i) {
                        const T rms = T(float(activated[i]) * inv);
                        const T value = T(float(scale) * float(rms));
                        if (is_q) {
                            tq[lane * 4 + i] = value;
                        } else {
                            tk[lane * 4 + i] = value;
                        }
                    }
                } else {
                    float tv_sum = omlx_l2_row_sum(l2acc);
                    const T eps_l2 = T(float(T(tv_sum)) + float(T(1e-6f)));
                    const T inv = T(metal::precise::rsqrt(float(eps_l2)));
                    for (uint i = 0; i < 4; ++i) {
                        const T l2 = T(float(activated[i]) * float(inv));
                        if (is_q) {
                            tq[lane * 4 + i] = T(float(l2) * float(q_scale));
                        } else {
                            tk[lane * 4 + i] = l2;
                        }
                    }
                }
            } else {
                for (uint i = 0; i < 4; ++i) {
                    tv[lane * 4 + i] = activated[i];
                }
            }
        } else if (sg == 3 && lane == 0) {
            const size_t step_head =
                (size_t(w_idx) * size_t(n_steps) + size_t(step)) * size_t(HV) + size_t(hv);
            const T bv = b_in[step_head];
            const auto by = 1 / (1 + metal::precise::exp(metal::abs(bv)));
            tg_beta[0] = T((bv < T(0)) ? by : 1 - by);

            const T apd = T(float(a_in[step_head]) + float(dt_bias[hv]));
            const T sp = omlx_softplus(apd);
            float ea = metal::precise::exp(float(A_log[hv]));
            tg_g[0] = metal::precise::exp(-(ea * float(sp)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            float gt = static_cast<float>(tg_g[0]);
            const threadgroup T* q_ = tq + lane_in_row * values_per_lane;
            const threadgroup T* k_ = tk + lane_in_row * values_per_lane;

            float part[partials_per_lane];
            for (int pb = 0; pb < partials_per_lane; ++pb) {
                float acc = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    int e = pb * 4 + i;
                    state[e] = state[e] * gt;
                    acc += state[e] * static_cast<float>(k_[e]);
                }
                part[pb] = acc;
            }
            float kv_mem =
                ((part[0] + part[1]) + (part[2] + part[3])) +
                ((part[4] + part[5]) + (part[6] + part[7]));
            kv_mem += simd_shuffle_xor(kv_mem, 1);
            kv_mem += simd_shuffle_xor(kv_mem, 2);

            auto delta =
                (static_cast<float>(tv[dv_idx]) - kv_mem) *
                static_cast<float>(tg_beta[0]);

            for (int pb = 0; pb < partials_per_lane; ++pb) {
                float acc = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    int e = pb * 4 + i;
                    state[e] = state[e] + static_cast<float>(k_[e]) * delta;
                    acc += state[e] * static_cast<float>(q_[e]);
                }
                part[pb] = acc;
            }
            float row_out =
                ((part[0] + part[1]) + (part[2] + part[3])) +
                ((part[4] + part[5]) + (part[6] + part[7]));
            row_out += simd_shuffle_xor(row_out, 1);
            row_out += simd_shuffle_xor(row_out, 2);
            if (lane_in_row == 0) {
                ty[dv_idx] = static_cast<T>(row_out);
            }

#ifdef VF_GDN_MULTISTEP_CHECKPOINTS
            if (step + 1 < n_steps) {
                const size_t cp_head_base =
                    ((size_t(w_idx) * size_t(n_steps - 1) + size_t(step)) * size_t(HV) +
                     size_t(hv)) * size_t(DV) * size_t(DK);
                auto cp_state4 =
                    reinterpret_cast<device float4*>(checkpoints_out + cp_head_base + row_lane_offset);
                for (int i = 0; i < values_per_lane / 4; ++i) {
                    cp_state4[i] = float4(state[i * 4 + 0], state[i * 4 + 1],
                                          state[i * 4 + 2], state[i * 4 + 3]);
                }
            } else {
                auto o_state4 = reinterpret_cast<device float4*>(o_state);
                for (int i = 0; i < values_per_lane / 4; ++i) {
                    o_state4[i] = float4(state[i * 4 + 0], state[i * 4 + 1],
                                         state[i * 4 + 2], state[i * 4 + 3]);
                }
            }
#else
            if (step + 1 == n_steps) {
                auto o_state4 = reinterpret_cast<device float4*>(o_state);
                for (int i = 0; i < values_per_lane / 4; ++i) {
                    o_state4[i] = float4(state[i * 4 + 0], state[i * 4 + 1],
                                         state[i * 4 + 2], state[i * 4 + 3]);
                }
            }
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            const size_t base =
                ((size_t(w_idx) * size_t(n_steps) + size_t(step)) * size_t(HV) + size_t(hv)) *
                    size_t(DV) +
                size_t(lane * 4);
            float xs[4];
            float sumsq = 0.0f;
            for (uint i = 0; i < 4; ++i) {
                xs[i] = float(ty[lane * 4 + i]);
                sumsq += xs[i] * xs[i];
            }
            sumsq = simd_sum(sumsq);
            float inv = metal::precise::rsqrt(sumsq / float(DV) + float(eps));
            for (uint i = 0; i < 4; ++i) {
                const T normed = norm_w[lane * 4 + i] * T(xs[i] * inv);
                float zv = float(z[base + i]);
                float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(zv)));
                float sig = zv < 0.0f ? sy : 1.0f - sy;
                if constexpr (DenseVariant) {
                    const float gate = zv * sig;
                    out[base + i] = T(float(normed) * gate);
                } else {
                    out[base + i] = T(float(normed) * sig);
                }
            }
        }

        if (step + 1 < n_steps) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
)metal";

} // namespace metal

inline thread_local uint64_t calls = 0;

struct Result {
    Array conv_out;                          // [lanes, tail, channels]
    Array state_out;                         // [lanes, hv, dim, dim]
    Array out;                               // [lanes * steps, hv * dim]
    std::optional<Array> conv_checkpoints;   // [lanes, steps - 1, tail, channels]
    std::optional<Array> state_checkpoints;  // [lanes, steps - 1, hv, dim, dim]

    Array lane_conv_out(int lane) const {
        const int c = conv_out.shape(2);
        return mx::reshape(mx::slice(conv_out, {lane, 0, 0}, {lane + 1, gdn::tail, c}),
                           {gdn::tail, c});
    }

    Array lane_state_out(int lane) const {
        const int hv = state_out.shape(1);
        return mx::slice(state_out, {lane, 0, 0, 0}, {lane + 1, hv, gdn::dim, gdn::dim});
    }

    Array lane_out(int lane, int steps) const {
        const int width = out.shape(1);
        return mx::slice(out, {lane * steps, 0}, {(lane + 1) * steps, width});
    }

    Array lane_conv_checkpoint(int lane, int step) const {
        if (!conv_checkpoints) {
            throw std::logic_error("conv_checkpoints were not requested");
        }
        const int c = conv_checkpoints->shape(3);
        return mx::reshape(
            mx::slice(*conv_checkpoints, {lane, step, 0, 0}, {lane + 1, step + 1, gdn::tail, c}),
            {gdn::tail, c});
    }

    Array lane_state_checkpoint(int lane, int step) const {
        if (!state_checkpoints) {
            throw std::logic_error("state_checkpoints were not requested");
        }
        const int hv = state_checkpoints->shape(2);
        return mx::reshape(
            mx::slice(*state_checkpoints, {lane, step, 0, 0, 0},
                      {lane + 1, step + 1, hv, gdn::dim, gdn::dim}),
            {1, hv, gdn::dim, gdn::dim});
    }
};

inline std::vector<std::pair<std::string, mx::fast::TemplateArg>> geometry(
    mx::Dtype dtype, bool dense_variant, int hv) {
    return gdn::geometry(dtype, dense_variant, hv);
}

inline bool eligible(const Array& qkv, const Array& z, const Array& b, const Array& a,
                     const Array& conv_states, const Array& conv_weight,
                     const Array& rate_log, const Array& step_bias,
                     const Array& states, const Array& norm,
                     int lanes, int steps, bool dense_variant) {
    if (mx::default_device() != mx::Device::gpu || lanes < 1 || steps < 1) {
        return false;
    }
    if (states.ndim() != 4 || states.shape(0) != lanes ||
        states.shape(2) != gdn::dim || states.shape(3) != gdn::dim ||
        states.dtype() != mx::float32) {
        return false;
    }
    const int hv = states.shape(1);
    if (!gdn::supported_value_heads(hv)) {
        return false;
    }
    const int c = gdn::channels_for(hv);
    const auto dtype = qkv.dtype();
    if (dtype != mx::bfloat16 && dtype != mx::float16) {
        return false;
    }
    const size_t total_rows = static_cast<size_t>(lanes) * static_cast<size_t>(steps);
    if (qkv.size() != total_rows * static_cast<size_t>(c) ||
        z.size() != total_rows * static_cast<size_t>(hv * gdn::dim) ||
        b.size() != total_rows * static_cast<size_t>(hv) ||
        a.size() != total_rows * static_cast<size_t>(hv)) {
        return false;
    }
    const bool valid_conv_shape =
        conv_states.shape() == mx::Shape{lanes, gdn::tail, c} ||
        conv_states.shape() == mx::Shape{lanes * gdn::tail, c};
    if (!valid_conv_shape || conv_weight.shape() != mx::Shape{c, gdn::conv_width, 1} ||
        rate_log.shape() != mx::Shape{hv} || step_bias.shape() != mx::Shape{hv} ||
        norm.shape() != mx::Shape{gdn::dim}) {
        return false;
    }
    if (z.dtype() != dtype || b.dtype() != dtype || a.dtype() != dtype ||
        conv_states.dtype() != dtype || conv_weight.dtype() != dtype ||
        step_bias.dtype() != dtype || norm.dtype() != dtype ||
        (rate_log.dtype() != dtype && rate_log.dtype() != mx::float32)) {
        return false;
    }
    return !dense_variant || gdn::dense_available();
}

namespace detail {

inline Array normalize(const Array& arr, const mx::Shape& shape, mx::StreamOrDevice stream) {
    auto c = arr.flags().row_contiguous ? arr : mx::contiguous(arr, false, stream);
    return c.shape() == shape ? c : mx::reshape(c, shape, stream);
}

inline Array ensure_contiguous(const Array& arr, mx::StreamOrDevice stream) {
    return arr.flags().row_contiguous ? arr : mx::contiguous(arr, false, stream);
}

template <bool DenseVariant, bool SaveCheckpoints>
inline Result dispatch(const Array& qkv, const Array& z, const Array& b, const Array& a,
                       const Array& conv_states, const Array& conv_weight,
                       const Array& rate_log, const Array& step_bias,
                       const Array& states, const Array& norm,
                       float eps, int lanes, int steps, mx::StreamOrDevice stream) {
    static const auto kernel = [] {
        const std::vector<std::string> outputs = SaveCheckpoints
            ? std::vector<std::string>{
                  "conv_out", "state_out", "out", "conv_checkpoints_out", "checkpoints_out"}
            : std::vector<std::string>{"conv_out", "state_out", "out"};
        const std::string source = SaveCheckpoints
            ? (std::string("#define VF_GDN_MULTISTEP_CHECKPOINTS 1\n") + metal::decode)
            : std::string(metal::decode);
        return vf::metal_kernel(
            SaveCheckpoints
                ? (DenseVariant ? "vesperforge_gdn_decode_multistep_cp_dense"
                                : "vesperforge_gdn_decode_multistep_cp")
                : (DenseVariant ? "vesperforge_gdn_decode_multistep_dense"
                                : "vesperforge_gdn_decode_multistep"),
            {"qkv", "z", "b_in", "a_in", "conv_state", "conv_w", "q_scale", "k_scale",
             "A_log", "dt_bias", "state_in", "norm_w", "eps", "steps"},
            outputs, source, gdn::metal::decode_header);
    }();

    const int hv = states.shape(1);
    const int c = gdn::channels_for(hv);
    const auto dtype = qkv.dtype();
    const float scale = 1.0f / std::sqrt(gdn::dim);
    const Array q_scale = Array(DenseVariant ? scale * scale : scale, dtype);
    const Array k_scale = Array(DenseVariant ? scale : 1.0f, dtype);

    const int rows = lanes * steps;
    const auto n_qkv = normalize(qkv, {rows, c}, stream);
    const auto n_z = normalize(z, {rows, hv * gdn::dim}, stream);
    const auto n_b = normalize(b, {rows, hv}, stream);
    const auto n_a = normalize(a, {rows, hv}, stream);
    const auto n_conv = normalize(conv_states, {lanes, gdn::tail, c}, stream);
    const auto n_cw = ensure_contiguous(conv_weight, stream);
    const auto n_rl = ensure_contiguous(rate_log, stream);
    const auto n_sb = ensure_contiguous(step_bias, stream);
    const auto n_st = normalize(states, {lanes, hv, gdn::dim, gdn::dim}, stream);
    const auto n_nm = ensure_contiguous(norm, stream);

    const std::vector<Array> inputs = {
        n_qkv, n_z, n_b, n_a, n_conv, n_cw, q_scale, k_scale,
        n_rl, n_sb, n_st, n_nm, Array(eps), Array(steps, mx::int32),
    };
    const mx::Shape conv_shape{lanes, gdn::tail, c};
    const mx::Shape state_shape{lanes, hv, gdn::dim, gdn::dim};
    const mx::Shape out_shape{rows, hv * gdn::dim};

    const std::tuple<int, int, int> grid{32, gdn::dim / 8, lanes * hv};
    const std::tuple<int, int, int> group{32, gdn::dim / 8, 1};
    const auto tmpl = geometry(dtype, DenseVariant, hv);

    ++calls;
    if constexpr (SaveCheckpoints) {
        const mx::Shape cp_conv_shape{lanes, steps - 1, gdn::tail, c};
        const mx::Shape cp_state_shape{lanes, steps - 1, hv, gdn::dim, gdn::dim};
        auto outs = kernel(inputs,
                           {conv_shape, state_shape, out_shape, cp_conv_shape, cp_state_shape},
                           {dtype, mx::float32, dtype, dtype, mx::float32},
                           grid, group, tmpl, std::nullopt, false, stream);
        return {std::move(outs[0]), std::move(outs[1]), std::move(outs[2]),
                std::move(outs[3]), std::move(outs[4])};
    } else {
        auto outs = kernel(inputs,
                           {conv_shape, state_shape, out_shape},
                           {dtype, mx::float32, dtype},
                           grid, group, tmpl, std::nullopt, false, stream);
        return {std::move(outs[0]), std::move(outs[1]), std::move(outs[2]),
                std::nullopt, std::nullopt};
    }
}

} // namespace detail

// Runs fused multi-lane (`lanes >= 1`) multi-step (`steps >= 1`) GDN decode in a single
// Metal kernel launch (`grid.z = lanes * HV`).
// Input layouts:
//   qkv:         [lanes * steps, C] (row-major by (lane, step))
//   z:           [lanes * steps, HV * DV]
//   b, a:        [lanes * steps, HV]
//   conv_states: [lanes, 3, C] or [lanes * 3, C]
//   states:      [lanes, HV, DV, DK] (FP32)
// When `save_checkpoints && steps > 1`, steps `0 .. steps - 2` are written out-of-band to
// `conv_checkpoints` and `state_checkpoints` without re-reading them from DRAM.
template <bool DenseVariant = false>
inline Result decode(const Array& qkv, const Array& z, const Array& b, const Array& a,
                     const Array& conv_states, const Array& conv_weight,
                     const Array& rate_log, const Array& step_bias,
                     const Array& states, const Array& norm,
                     float eps, int lanes, int steps, bool save_checkpoints = false,
                     mx::StreamOrDevice stream = {}) {
    if (lanes < 1 || steps < 1 || states.ndim() != 4 || states.shape(0) != lanes ||
        states.shape(2) != gdn::dim || states.shape(3) != gdn::dim ||
        states.dtype() != mx::float32) {
        throw std::invalid_argument("invalid GDN multistep state geometry");
    }
    const int hv = states.shape(1);
    if (!gdn::supported_value_heads(hv)) {
        throw std::invalid_argument("unsupported GDN multistep value head count");
    }
    const int c = gdn::channels_for(hv);
    const size_t total_rows = static_cast<size_t>(lanes) * static_cast<size_t>(steps);
    if (qkv.size() != total_rows * static_cast<size_t>(c) ||
        z.size() != total_rows * static_cast<size_t>(hv * gdn::dim) ||
        b.size() != total_rows * static_cast<size_t>(hv) ||
        a.size() != total_rows * static_cast<size_t>(hv) ||
        (conv_states.shape() != mx::Shape{lanes, gdn::tail, c} &&
         conv_states.shape() != mx::Shape{lanes * gdn::tail, c})) {
        throw std::invalid_argument("invalid GDN multistep input tensor shape");
    }
    if (save_checkpoints && steps > 1) {
        return detail::dispatch<DenseVariant, true>(
            qkv, z, b, a, conv_states, conv_weight, rate_log, step_bias,
            states, norm, eps, lanes, steps, stream);
    }
    return detail::dispatch<DenseVariant, false>(
        qkv, z, b, a, conv_states, conv_weight, rate_log, step_bias,
        states, norm, eps, lanes, steps, stream);
}

inline Result decode(const Array& qkv, const Array& z, const Array& b, const Array& a,
                     const Array& conv_states, const Array& conv_weight,
                     const Array& rate_log, const Array& step_bias,
                     const Array& states, const Array& norm,
                     float eps, int lanes, int steps, bool dense_variant,
                     bool save_checkpoints = false, mx::StreamOrDevice stream = {}) {
    if (dense_variant) {
        return decode<true>(qkv, z, b, a, conv_states, conv_weight, rate_log, step_bias,
                            states, norm, eps, lanes, steps, save_checkpoints, stream);
    }
    return decode<false>(qkv, z, b, a, conv_states, conv_weight, rate_log, step_bias,
                         states, norm, eps, lanes, steps, save_checkpoints, stream);
}

// Lanes kept in their own buffers. Each lane's convolution tail and FP32 state are read
// from and written to separate arrays, so a multi-lane launch needs no concatenation of
// per-session state (which would add a full state copy per layer) and every lane's new
// state is an array of its own. Arithmetic and threadgroup layout equal `decode`.
inline constexpr int max_split_lanes = 4;

struct SplitResult {
    std::vector<Array> conv_out;             // lanes x [tail, channels]
    std::vector<Array> state_out;            // lanes x [1, hv, dim, dim]
    Array out;                               // [lanes * steps, hv * dim]
    std::optional<Array> conv_checkpoints;   // [lanes, steps - 1, tail, channels]
    std::optional<Array> state_checkpoints;  // [lanes, steps - 1, hv, dim, dim]

    Array lane_conv_checkpoint(int lane, int step) const {
        if (!conv_checkpoints) {
            throw std::logic_error("conv_checkpoints were not requested");
        }
        const int c = conv_checkpoints->shape(3);
        return mx::reshape(
            mx::slice(*conv_checkpoints, {lane, step, 0, 0}, {lane + 1, step + 1, gdn::tail, c}),
            {gdn::tail, c});
    }

    Array lane_state_checkpoint(int lane, int step) const {
        if (!state_checkpoints) {
            throw std::logic_error("state_checkpoints were not requested");
        }
        const int hv = state_checkpoints->shape(2);
        return mx::reshape(
            mx::slice(*state_checkpoints, {lane, step, 0, 0, 0},
                      {lane + 1, step + 1, hv, gdn::dim, gdn::dim}),
            {1, hv, gdn::dim, gdn::dim});
    }
};

namespace detail {

inline std::string split_select(const std::string& type, const std::string& name, int lanes) {
    std::string expr = name + std::to_string(lanes - 1);
    for (int n = lanes - 2; n >= 0; --n) {
        expr = "(vf_split_lane == " + std::to_string(n) + "u ? " + name + std::to_string(n) +
            " : " + expr + ")";
    }
    return "    " + type + " " + name + " = " + expr + ";\n";
}

template <bool DenseVariant, bool SaveCheckpoints>
inline const mx::fast::CustomKernelFunction& split_kernel(int lanes) {
    static const auto kernels = [] {
        std::vector<mx::fast::CustomKernelFunction> result;
        for (int n = 1; n <= max_split_lanes; ++n) {
            std::vector<std::string> inputs{"qkv", "z", "b_in", "a_in"};
            std::vector<std::string> outputs;
            for (int i = 0; i < n; ++i) {
                inputs.push_back("conv_state" + std::to_string(i));
            }
            for (const auto* name : {"conv_w", "q_scale", "k_scale", "A_log", "dt_bias"}) {
                inputs.push_back(name);
            }
            for (int i = 0; i < n; ++i) {
                inputs.push_back("state_in" + std::to_string(i));
            }
            for (const auto* name : {"norm_w", "eps", "steps"}) {
                inputs.push_back(name);
            }
            for (int i = 0; i < n; ++i) {
                outputs.push_back("conv_out" + std::to_string(i));
            }
            for (int i = 0; i < n; ++i) {
                outputs.push_back("state_out" + std::to_string(i));
            }
            outputs.push_back("out");
            if (SaveCheckpoints) {
                outputs.push_back("conv_checkpoints_out");
                outputs.push_back("checkpoints_out");
            }
            std::string source = "#define VF_GDN_MULTISTEP_SPLIT 1\n";
            if (SaveCheckpoints) {
                source += "#define VF_GDN_MULTISTEP_CHECKPOINTS 1\n";
            }
            source += "    const uint vf_split_lane = threadgroup_position_in_grid.z / uint(HV);\n";
            source += split_select("const device T*", "conv_state", n);
            source += split_select("const device float*", "state_in", n);
            source += split_select("device T*", "conv_out", n);
            source += split_select("device float*", "state_out", n);
            source += metal::decode;
            std::string name = std::string("vesperforge_gdn_decode_multistep_split") +
                std::to_string(n) + (SaveCheckpoints ? "_cp" : "") + (DenseVariant ? "_dense" : "");
            result.push_back(vf::metal_kernel(name, inputs, outputs, source,
                                                    gdn::metal::decode_header));
        }
        return result;
    }();
    return kernels.at(lanes - 1);
}

template <bool DenseVariant, bool SaveCheckpoints>
inline SplitResult dispatch_split(const Array& qkv, const Array& z, const Array& b, const Array& a,
                                  std::span<const Array> conv_states, const Array& conv_weight,
                                  const Array& rate_log, const Array& step_bias,
                                  std::span<const Array> states, const Array& norm,
                                  float eps, int steps, mx::StreamOrDevice stream) {
    const int lanes = static_cast<int>(states.size());
    const auto& kernel = split_kernel<DenseVariant, SaveCheckpoints>(lanes);
    const int hv = states.front().shape(1);
    const int c = gdn::channels_for(hv);
    const auto dtype = qkv.dtype();
    const float scale = 1.0f / std::sqrt(gdn::dim);
    const int rows = lanes * steps;
    std::vector<Array> inputs{normalize(qkv, {rows, c}, stream),
                              normalize(z, {rows, hv * gdn::dim}, stream),
                              normalize(b, {rows, hv}, stream), normalize(a, {rows, hv}, stream)};
    for (const auto& conv : conv_states) {
        inputs.push_back(normalize(conv, {gdn::tail, c}, stream));
    }
    inputs.push_back(ensure_contiguous(conv_weight, stream));
    inputs.push_back(Array(DenseVariant ? scale * scale : scale, dtype));
    inputs.push_back(Array(DenseVariant ? scale : 1.0f, dtype));
    inputs.push_back(ensure_contiguous(rate_log, stream));
    inputs.push_back(ensure_contiguous(step_bias, stream));
    for (const auto& state : states) {
        inputs.push_back(normalize(state, gdn::recurrent_shape(hv), stream));
    }
    inputs.push_back(ensure_contiguous(norm, stream));
    inputs.push_back(Array(eps));
    inputs.push_back(Array(steps, mx::int32));

    std::vector<mx::Shape> shapes(lanes, mx::Shape{gdn::tail, c});
    std::vector<mx::Dtype> dtypes(lanes, dtype);
    for (int n = 0; n < lanes; ++n) {
        shapes.push_back(gdn::recurrent_shape(hv));
        dtypes.push_back(mx::float32);
    }
    shapes.push_back({rows, hv * gdn::dim});
    dtypes.push_back(dtype);
    if constexpr (SaveCheckpoints) {
        shapes.push_back({lanes, steps - 1, gdn::tail, c});
        dtypes.push_back(dtype);
        shapes.push_back({lanes, steps - 1, hv, gdn::dim, gdn::dim});
        dtypes.push_back(mx::float32);
    }
    ++calls;
    auto outs = kernel(inputs, shapes, dtypes, {32, gdn::dim / 8, lanes * hv},
                       {32, gdn::dim / 8, 1}, geometry(dtype, DenseVariant, hv), std::nullopt,
                       false, stream);
    SplitResult result{{outs.begin(), outs.begin() + lanes},
                       {outs.begin() + lanes, outs.begin() + 2 * lanes},
                       outs[2 * lanes], std::nullopt, std::nullopt};
    if constexpr (SaveCheckpoints) {
        result.conv_checkpoints = outs[2 * lanes + 1];
        result.state_checkpoints = outs[2 * lanes + 2];
    }
    return result;
}

} // namespace detail

// Runs `steps` consecutive decode rows for each of 1..4 lanes whose convolution tails
// ([tail, C]) and FP32 states ([1, HV, DV, DK]) stay in separate per-session arrays.
// Rows of qkv/z/b/a are ordered by (lane, step) as in `decode`.
template <bool DenseVariant = false>
inline SplitResult decode_split(const Array& qkv, const Array& z, const Array& b, const Array& a,
                                std::span<const Array> conv_states, const Array& conv_weight,
                                const Array& rate_log, const Array& step_bias,
                                std::span<const Array> states, const Array& norm,
                                float eps, int steps, bool save_checkpoints = false,
                                mx::StreamOrDevice stream = {}) {
    const int lanes = static_cast<int>(states.size());
    if (lanes < 1 || lanes > max_split_lanes || steps < 1 ||
        conv_states.size() != states.size()) {
        throw std::invalid_argument("invalid GDN split multistep lane count");
    }
    const int hv = states.front().shape(1);
    if (!gdn::supported_value_heads(hv)) {
        throw std::invalid_argument("unsupported GDN multistep value head count");
    }
    const int c = gdn::channels_for(hv);
    for (int n = 0; n < lanes; ++n) {
        if (states[n].shape() != gdn::recurrent_shape(hv) || states[n].dtype() != mx::float32 ||
            conv_states[n].shape() != mx::Shape{gdn::tail, c}) {
            throw std::invalid_argument("invalid GDN split multistep state geometry");
        }
    }
    const size_t total_rows = static_cast<size_t>(lanes) * static_cast<size_t>(steps);
    if (qkv.size() != total_rows * static_cast<size_t>(c) ||
        z.size() != total_rows * static_cast<size_t>(hv * gdn::dim) ||
        b.size() != total_rows * static_cast<size_t>(hv) ||
        a.size() != total_rows * static_cast<size_t>(hv)) {
        throw std::invalid_argument("invalid GDN split multistep input tensor shape");
    }
    if (save_checkpoints && steps > 1) {
        return detail::dispatch_split<DenseVariant, true>(
            qkv, z, b, a, conv_states, conv_weight, rate_log, step_bias, states, norm, eps,
            steps, stream);
    }
    return detail::dispatch_split<DenseVariant, false>(
        qkv, z, b, a, conv_states, conv_weight, rate_log, step_bias, states, norm, eps,
        steps, stream);
}

inline SplitResult decode_split(const Array& qkv, const Array& z, const Array& b, const Array& a,
                                std::span<const Array> conv_states, const Array& conv_weight,
                                const Array& rate_log, const Array& step_bias,
                                std::span<const Array> states, const Array& norm,
                                float eps, int steps, bool dense_variant,
                                bool save_checkpoints, mx::StreamOrDevice stream = {}) {
    return dense_variant
        ? decode_split<true>(qkv, z, b, a, conv_states, conv_weight, rate_log, step_bias,
                             states, norm, eps, steps, save_checkpoints, stream)
        : decode_split<false>(qkv, z, b, a, conv_states, conv_weight, rate_log, step_bias,
                              states, norm, eps, steps, save_checkpoints, stream);
}

// Pre-compiles both the checkpointed (steps >= 2) and non-checkpointed (steps >= 1) Metal
// pipelines for `(hv, dense_variant, rate_dtype, dtype)` so runtime `lanes` / `steps`
// changes incur zero Metal JIT compilation.
inline void prewarm(int hv, bool dense_variant,
                    mx::Dtype rate_dtype = mx::float32,
                    mx::Dtype dtype = mx::bfloat16,
                    mx::StreamOrDevice stream = {}) {
    if (mx::default_device() != mx::Device::gpu || !gdn::supported_value_heads(hv)) {
        return;
    }
    if (dense_variant && !gdn::dense_available()) {
        return;
    }
    const uint64_t saved_calls = calls;
    const int c = gdn::channels_for(hv);
    auto conv_states = mx::zeros({1, gdn::tail, c}, dtype, stream);
    auto conv_weight = mx::zeros({c, gdn::conv_width, 1}, dtype, stream);
    auto rate_log = mx::zeros({hv}, rate_dtype, stream);
    auto step_bias = mx::zeros({hv}, dtype, stream);
    auto states = mx::zeros({1, hv, gdn::dim, gdn::dim}, mx::float32, stream);
    auto norm = mx::ones({gdn::dim}, dtype, stream);

    auto qkv1 = mx::zeros({1, c}, dtype, stream);
    auto z1 = mx::zeros({1, hv * gdn::dim}, dtype, stream);
    auto b1 = mx::zeros({1, hv}, dtype, stream);
    auto a1 = mx::zeros({1, hv}, dtype, stream);
    auto r1 = decode(qkv1, z1, b1, a1, conv_states, conv_weight, rate_log, step_bias,
                     states, norm, 1e-6f, 1, 1, dense_variant, false, stream);

    auto qkv2 = mx::zeros({2, c}, dtype, stream);
    auto z2 = mx::zeros({2, hv * gdn::dim}, dtype, stream);
    auto b2 = mx::zeros({2, hv}, dtype, stream);
    auto a2 = mx::zeros({2, hv}, dtype, stream);
    auto r2 = decode(qkv2, z2, b2, a2, conv_states, conv_weight, rate_log, step_bias,
                     states, norm, 1e-6f, 1, 2, dense_variant, true, stream);

    std::vector<Array> to_eval{r1.conv_out, r1.state_out, r1.out,
                               r2.conv_out, r2.state_out, r2.out};
    // Split-lane pipelines for 2..4 sessions, with and without checkpoints.
    const auto conv_tail = mx::zeros({gdn::tail, c}, dtype, stream);
    const auto state_one = mx::zeros(gdn::recurrent_shape(hv), mx::float32, stream);
    for (int lanes = 2; lanes <= max_split_lanes; ++lanes) {
        const std::vector<Array> tails(lanes, conv_tail);
        const std::vector<Array> lane_states(lanes, state_one);
        for (const int steps : {1, 2}) {
            const int rows = lanes * steps;
            auto split = decode_split(
                mx::zeros({rows, c}, dtype, stream), mx::zeros({rows, hv * gdn::dim}, dtype, stream),
                mx::zeros({rows, hv}, dtype, stream), mx::zeros({rows, hv}, dtype, stream),
                tails, conv_weight, rate_log, step_bias, lane_states, norm, 1e-6f, steps,
                dense_variant, steps > 1, stream);
            to_eval.push_back(split.out);
            to_eval.insert(to_eval.end(), split.state_out.begin(), split.state_out.end());
            to_eval.insert(to_eval.end(), split.conv_out.begin(), split.conv_out.end());
            if (split.state_checkpoints) {
                to_eval.push_back(*split.state_checkpoints);
                to_eval.push_back(*split.conv_checkpoints);
            }
        }
    }
    if (r2.conv_checkpoints) {
        to_eval.push_back(*r2.conv_checkpoints);
    }
    if (r2.state_checkpoints) {
        to_eval.push_back(*r2.state_checkpoints);
    }
    mx::eval(std::move(to_eval));
    calls = saved_calls;
}

inline void prewarm_defaults(mx::StreamOrDevice stream = {}) {
    for (const auto& [hv, dense, rate_dtype] : {
             std::tuple{gdn::a3b_value_heads, false, mx::float32},
             std::tuple{gdn::a3b_value_heads, false, mx::bfloat16},
             std::tuple{gdn::value_heads, false, mx::float32},
             std::tuple{gdn::value_heads, false, mx::bfloat16},
             std::tuple{gdn::value_heads, true, mx::float32},
             std::tuple{gdn::value_heads, true, mx::bfloat16},
         }) {
        prewarm(hv, dense, rate_dtype, mx::bfloat16, stream);
    }
}

} // namespace vf::gdn_multistep
