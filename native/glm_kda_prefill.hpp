#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "precision.hpp"
#include "row_contiguous.hpp"
#include "text_weights.hpp"
#include "vendor/omlx_glm/kda_prework.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace vf::glm_kda_prefill {
inline constexpr int heads = 64, dim = 128, width = heads * dim, channels = width * 3;
inline constexpr int min_rows = 64;
inline constexpr int max_rows = 4096;

inline std::vector<Array> stock(const Array& window, const Array& weight, int rows) {
    auto out = mx::squeeze(mx::conv1d(mx::expand_dims(window,0),weight,1,0,1,channels),0);
    out = out * mx::sigmoid(out);
    auto norm = [&](int start, float scale) {
        auto part = mx::slice(out,{0,start},{rows,start+width});
        auto y = mx::astype(mx::reshape(part,{rows,heads,dim}),mx::float32);
        return mx::astype((y * mx::rsqrt(mx::sum(mx::square(y),-1,true)+1e-6f))*scale,
                          out.dtype());
    };
    auto value = mx::slice(out,{0,2*width},{rows,channels});
    return {norm(0,1.f/std::sqrt(dim)), norm(width,1.f), mx::reshape(value,{rows,heads,dim})};
}

inline bool eligible(const Array& combined, const Array& history, const Array& weight) {
    return combined.shape(0) >= min_rows && combined.shape(0) <= max_rows &&
        combined.shape(1) == channels && combined.dtype() == mx::bfloat16 &&
        history.shape() == mx::Shape{3,channels} && history.dtype() == combined.dtype() &&
        weight.shape() == mx::Shape{channels,4,1} && weight.dtype() == combined.dtype() &&
        mx::default_device() == mx::Device::gpu;
}

inline Array ensure_row_contiguous_if_needed(const Array& a) {
    return vf::is_known_row_contiguous(a) ? a : mx::contiguous(a);
}

inline Array q_scale_device() {
    std::array<float, 8> data{};
    data[0] = 1.f / std::sqrt(static_cast<float>(dim));
    return Array(data.begin(), {8}, mx::float32);
}

inline Array lane_meta(int lanes_count) {
    std::array<int32_t, 8> data{};
    data[0] = lanes_count;
    return Array(data.begin(), {8}, mx::int32);
}

inline std::vector<Array> prepare(const Array& combined, const Array& history, const Array& weight);

// ---------------------------------------------------------------------------
// Fused prefill KDA (decode == nullptr): one launch per stage covers several
// independent lanes (W=4 sessions along grid.z) or one long lane (W=1 merges
// a session's adjacent cohort segments, up to 4,096 rows). The recurrence is
// causal and keeps master's per-step arithmetic, so a 4,096-row lane equals
// four 1,024-row segments bit for bit.
//
//   lane prework : conv1d + SiLU + FP32 q/k L2 norm (the vendored prework
//                  arithmetic) over [history; rows] for each lane, plus the
//                  three-row convolution tail written from the same loads
//                  (no [history; rows] window concatenation, no tail copy);
//   gates        : master's FP32 vector gate
//                  exp(-5 sigmoid((fp32(forget) + fp32(dt_bias)) exp(A_log)))
//                  and float(sigmoid(beta)) in one pass (five FP32 passes in master);
//   recurrence   : master's scan arithmetic (32 lanes x 4 keys per value row,
//                  the same FP32 reduction tree per row). Default "percore":
//                  one head per threadgroup, with inputs and decay staged in
//                  12-token blocks. "rows" (VESPERFORGE_GLM_KDA_PERCORE=0):
//                  R value rows per simdgroup share one k/q/gate load per step
//                  and interleave R independent dependency chains (R = 4; 8 and
//                  16 via VESPERFORGE_GLM_KDA_SCAN_ROWS);
//   norm gate    : rms_norm(fp32(y), fp32(o_norm)) * sigmoid(fp32(gate)) cast
//                  to BF16 in one pass (rms_single_row order for 128 columns).
// Measured on an M4 (10-core GPU, MLX 0.32.5, 1,024 rows, median of 5): master's
// scan 9.4 ms, rows R=4 6.4 ms, R=8 6.3 ms.
// ---------------------------------------------------------------------------

struct Lane {
    std::optional<Array> conv;      // [3, channels] or empty (zeros)
    std::optional<Array> recurrent; // [heads, dim, dim] FP32 or empty (zeros)
    int offset;                     // first row in the flat projection rows
    int rows;
};

struct Advanced {
    Array mixed;                  // [flat rows, width]; rows outside every lane are unset
    std::vector<Array> conv;      // per lane [3, channels]
    std::vector<Array> recurrent; // per lane [heads, dim, dim] FP32
};

enum class Scan { rows, percore };

struct Plan {
    bool probed = false;
    bool enabled = false;
    Scan scan = Scan::rows;
    int value_rows = 0; // rows: value rows per simdgroup; percore: groups for 1 lane
    bool split_prework = false;
    bool fused_norm_gate = false;
};

struct Counts {
    uint64_t launches = 0;
    uint64_t lanes = 0;
    uint64_t rows = 0;
    uint64_t merged_segments = 0;
    uint64_t fallback_lanes = 0;
    uint64_t fused_gate_launches = 0;
};
inline thread_local Counts counts;

inline bool env_flag(const char* name, bool default_value) {
    const auto* setting = std::getenv(name);
    if (!setting) {
        return default_value;
    }
    const std::string_view value(setting);
    if (value == "1") {
        return true;
    }
    if (value == "0") {
        return false;
    }
    return default_value;
}

inline bool fused_requested() { return env_flag("VESPERFORGE_GLM_KDA_FUSED", true); }
inline bool cohort_requested() { return env_flag("VESPERFORGE_GLM_KDA_COHORT", true); }
inline bool split_requested() { return env_flag("VESPERFORGE_GLM_KDA_SPLIT_QKV", true); }
// VESPERFORGE_GLM_KDA_FUSED_GATE=0 disables the CB=128 fused norm_gate epilogue
// and runs the separate norm_gate launch for A/B verification.
inline bool fused_gate_requested() { return env_flag("VESPERFORGE_GLM_KDA_FUSED_GATE", true); }

// VESPERFORGE_GLM_KDA_FUSED_WIDE_CORES=0 keeps the 128-group unfused split
// for one lane on GPUs with at least 60 cores.
inline bool fused_wide_cores_requested() {
    return env_flag("VESPERFORGE_GLM_KDA_FUSED_WIDE_CORES", true);
}

inline int rows_requested() {
    const auto* setting = std::getenv("VESPERFORGE_GLM_KDA_SCAN_ROWS");
    const std::string_view value = setting ? setting : "";
    for (int rows : {1, 2, 4, 8, 16}) {
        if (value == std::to_string(rows)) {
            return rows;
        }
    }
    return 4;
}

inline bool supports_gates(int rows, mx::Dtype dtype, const Array& forget, const Array& beta,
                           const Array& gate, const Array& weight) {
    return mx::default_device() == mx::Device::gpu && dtype == mx::bfloat16 &&
        forget.shape() == mx::Shape{rows, width} && forget.dtype() == dtype &&
        beta.shape() == mx::Shape{rows, heads} && beta.dtype() == dtype &&
        gate.shape() == mx::Shape{rows, width} && gate.dtype() == dtype &&
        weight.shape() == mx::Shape{channels, 4, 1} && weight.dtype() == dtype;
}

inline bool supports(const Array& combined, const Array& forget, const Array& beta,
                     const Array& gate, const Array& weight) {
    return combined.ndim() == 2 && combined.shape(1) == channels &&
        supports_gates(combined.shape(0), combined.dtype(), forget, beta, gate, weight);
}

inline bool supports_qkv(const std::array<Array, 3>& qkv, const Array& forget, const Array& beta,
                         const Array& gate, const Array& weight) {
    const int rows = forget.shape(0);
    const auto dtype = forget.dtype();
    return std::all_of(qkv.begin(), qkv.end(), [&](const Array& part) {
        return part.shape() == mx::Shape{rows, width} && part.dtype() == dtype;
    }) && supports_gates(rows, dtype, forget, beta, gate, weight);
}

inline bool lane_supported(const Lane& lane, mx::Dtype dtype) {
    return lane.rows >= min_rows && lane.rows <= max_rows &&
        (!lane.conv || (lane.conv->shape() == mx::Shape{3, channels} && lane.conv->dtype() == dtype)) &&
        (!lane.recurrent || (lane.recurrent->shape() == mx::Shape{heads, dim, dim} &&
                             lane.recurrent->dtype() == mx::float32));
}

inline Array lane_table(std::span<const Lane> lanes) {
    const int size = std::max<int>(8, static_cast<int>(lanes.size()) * 2);
    std::vector<int32_t> table(static_cast<size_t>(size), 0);
    for (size_t i = 0; i < lanes.size(); ++i) {
        table[2 * i] = lanes[i].offset;
        table[2 * i + 1] = lanes[i].rows;
    }
    return Array(table.begin(), {size}, mx::int32);
}

inline Array stacked(std::vector<Array> parts) {
    return parts.size() == 1 ? mx::expand_dims(parts.front(), 0) : mx::stack(parts, 0);
}

inline constexpr auto sigmoid_header = R"metal(
template <typename U>
inline U vf_kda_sigmoid(U x) {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
}
)metal";

// Prework over every lane: q/k/v rows at the lane's flat rows, tail[lane].
inline constexpr auto lane_prework_source = R"metal(
        constexpr uint H = 64, D = 128, C = 24576, NKEEP = 3;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint row = threadgroup_position_in_grid.y;
        const uint global_lh = threadgroup_position_in_grid.z * 8u + sg;
        if (global_lh >= uint(meta[0]) * (3u * H)) return;
        const uint li = global_lh / (3u * H);
        const uint lh = global_lh % (3u * H);
        const uint offset = uint(lanes[2 * li]);
        const uint rows = uint(lanes[2 * li + 1]);
        if (row >= rows) return;
        const bool is_q = lh < H;
        const bool is_k = lh >= H && lh < 2u * H;
        const uint head = is_q ? lh : (is_k ? lh - H : lh - 2u * H);
        const uint channel_base = lh * D;
        #ifdef VF_KDA_SPLIT
        const device T* input = is_q ? qkv : (is_k ? k_input : v_input);
        const uint input_channel_base = head * D;
        constexpr uint row_stride = H * D;
        #else
        const device T* input = qkv;
        const uint input_channel_base = channel_base;
        constexpr uint row_stride = C;
        #endif
        const device T* state = history + size_t(li) * NKEEP * C;
        const bool tail_row = row + NKEEP >= rows;

        const uint d0 = lane * 4u;
        const uint channel0 = channel_base + d0;
        const vec<T, 4> w0 = vec<T, 4>(*(const device packed_vec<T, 4>*)(conv_w + size_t(channel0 + 0u) * 4u));
        const vec<T, 4> w1 = vec<T, 4>(*(const device packed_vec<T, 4>*)(conv_w + size_t(channel0 + 1u) * 4u));
        const vec<T, 4> w2 = vec<T, 4>(*(const device packed_vec<T, 4>*)(conv_w + size_t(channel0 + 2u) * 4u));
        const vec<T, 4> w3 = vec<T, 4>(*(const device packed_vec<T, 4>*)(conv_w + size_t(channel0 + 3u) * 4u));

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        vec<T, 4> newest = vec<T, 4>(T(0));
        #pragma clang loop unroll(full)
        for (uint tap = 0; tap < 4u; ++tap) {
            const uint input_row = row + tap;
            const vec<T, 4> xv = input_row < NKEEP
                ? vec<T, 4>(*(const device packed_vec<T, 4>*)(state + size_t(input_row) * C + channel0))
                : vec<T, 4>(*(const device packed_vec<T, 4>*)(input + size_t(offset + input_row - NKEEP) * row_stride + input_channel_base + d0));
            acc[0] += float(xv[0]) * float(w0[tap]);
            acc[1] += float(xv[1]) * float(w1[tap]);
            acc[2] += float(xv[2]) * float(w2[tap]);
            acc[3] += float(xv[3]) * float(w3[tap]);
            newest = xv;
        }
        if (tail_row) {
            *(device packed_vec<T, 4>*)(tail + size_t(li) * NKEEP * C + size_t(row + NKEEP - rows) * C + channel0) = packed_vec<T, 4>(newest);
        }

        vec<T, 4> activated;
        float sumsq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4u; ++i) {
            const T conv = T(acc[i]);
            const auto sy = 1 / (1 + metal::precise::exp(metal::abs(conv)));
            const T act = conv * T((conv < T(0)) ? sy : 1 - sy);
            activated[i] = act;
            if (is_q || is_k) {
                const float f = float(act);
                const float squared = f * f;
                sumsq = squared + sumsq;
            }
        }

        const size_t out_base = (size_t(offset + row) * H + head) * D + d0;
        if (is_q || is_k) {
            const float norm_sum = simd_sum(sumsq);
            const float inv = metal::precise::rsqrt(norm_sum + 1e-6f);
            const float qscale = fparams[0];
            vec<T, 4> out4;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4u; ++i) {
                const float l2 = float(activated[i]) * inv;
                out4[i] = is_q ? T(l2 * qscale) : T(l2);
            }
            if (is_q) {
                *(device packed_vec<T, 4>*)(q_out + out_base) = packed_vec<T, 4>(out4);
            } else {
                *(device packed_vec<T, 4>*)(k_out + out_base) = packed_vec<T, 4>(out4);
            }
        } else {
            *(device packed_vec<T, 4>*)(v_out + out_base) = packed_vec<T, 4>(activated);
        }
        )metal";

inline std::array<Array, 4> lane_prework(const Array& combined, const Array& history,
                                        const Array& weight, const Array& table,
                                        int lanes, int longest) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm53_kda_lane_prework", {"qkv", "history", "conv_w", "fparams", "lanes", "meta"},
        {"q_out", "k_out", "v_out", "tail"}, lane_prework_source, "", false);
    const mx::Shape output{combined.shape(0), heads, dim};
    const auto dtype = combined.dtype();
    const int gz = (lanes * 3 * heads + 7) / 8;
    auto out = kernel({ensure_row_contiguous_if_needed(combined),
                       ensure_row_contiguous_if_needed(history),
                       ensure_row_contiguous_if_needed(weight),
                       q_scale_device(),
                       ensure_row_contiguous_if_needed(table),
                       lane_meta(lanes)},
                      {output, output, output, {lanes, 3, channels}}, {dtype, dtype, dtype, dtype},
                      {256, longest, gz}, {256, 1, 1}, {{"T", dtype}},
                      std::nullopt, false, {});
    return {out[0], out[1], out[2], out[3]};
}

inline std::vector<Array> prepare(const Array& combined, const Array& history, const Array& weight) {
    const int rows = combined.shape(0);
    const std::array<Lane, 1> lanes{Lane{{}, {}, 0, rows}};
    auto out = lane_prework(combined, mx::expand_dims(history, 0), weight,
                            lane_table(lanes), 1, rows);
    return {out[0], out[1], out[2]};
}

inline std::array<Array, 4> prepare_qkv(const Array& q, const Array& k, const Array& v,
                                        const Array& history, const Array& weight,
                                        const Array& table, int lanes, int longest) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm53_kda_lane_prework_qkv",
        {"qkv", "k_input", "v_input", "history", "conv_w", "fparams", "lanes", "meta"},
        {"q_out", "k_out", "v_out", "tail"}, lane_prework_source, "#define VF_KDA_SPLIT 1\n", false);
    const mx::Shape output{q.shape(0), heads, dim};
    const auto dtype = q.dtype();
    const int gz = (lanes * 3 * heads + 7) / 8;
    auto out = kernel({ensure_row_contiguous_if_needed(q),
                       ensure_row_contiguous_if_needed(k),
                       ensure_row_contiguous_if_needed(v),
                       ensure_row_contiguous_if_needed(history),
                       ensure_row_contiguous_if_needed(weight),
                       q_scale_device(),
                       ensure_row_contiguous_if_needed(table),
                       lane_meta(lanes)},
                      {output, output, output, {lanes, 3, channels}}, {dtype, dtype, dtype, dtype},
                      {256, longest, gz}, {256, 1, 1}, {{"T", dtype}},
                      std::nullopt, false, {});
    return {out[0], out[1], out[2], out[3]};
}

// decay [flat, width] FP32 and float(sigmoid(beta)) [flat, heads] FP32.
inline std::array<Array, 2> lane_gates(const Array& forget, const Array& beta,
                                       const Array& a_log, const Array& dt_bias) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm53_kda_gates", {"forget", "beta", "a_log", "dt_bias"}, {"decay", "beta_s"},
        R"metal(
        const uint i = thread_position_in_grid.x;
        const uint row = i / 8192;
        const uint c = i % 8192;
        const uint h = c / 128;
        // master: exp(-5 * sigmoid((fp32(forget) + fp32(dt_bias)) * exp(fp32(A_log))))
        const float rate = metal::precise::exp(float(a_log[h]));
        const float shifted = float(forget[i]) + float(dt_bias[c]);
        decay[i] = metal::precise::exp(-5.0f * vf_kda_sigmoid<float>(shifted * rate));
        // master: float(sigmoid(beta)) with the sigmoid in the input dtype
        if (c % 128 == 0) {
            beta_s[row * 64 + h] = float(vf_kda_sigmoid<T>(beta[row * 64 + h]));
        }
        )metal",
        sigmoid_header);
    const int flat = forget.shape(0);
    auto out = kernel({forget, beta, a_log, dt_bias}, {{flat, width}, {flat, heads}},
                      {mx::float32, mx::float32}, {flat * width, 1, 1}, {256, 1, 1},
                      {{"T", forget.dtype()}}, std::nullopt, false, {});
    return {out[0], out[1]};
}

// Master's scan with R value rows per simdgroup: per row the same products,
// the same 32-lane simd_sum and the same casts; k, q and the gate are read
// once per step for all R rows.
inline std::array<Array, 2> rows_recurrence(const Array& q, const Array& k, const Array& v,
                                            const Array& decay, const Array& beta_s,
                                            const Array& initial, const Array& table,
                                            int lanes, int rows_per_simdgroup) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm53_kda_rows_scan", {"q", "k", "v", "decay", "beta_s", "initial", "lanes"},
        {"y", "next"},
        R"metal(
        constexpr uint H = 64, DK = 128;
        const uint h = thread_position_in_grid.z % H;
        const uint li = thread_position_in_grid.z / H;
        const uint c0 = thread_position_in_grid.y * R;
        const uint key = thread_position_in_threadgroup.x * 4;
        const int offset = lanes[2 * li];
        const int steps = lanes[2 * li + 1];
        const size_t base = ((size_t(li) * H + h) * DK + c0) * DK + key;
        float state[R][4];
        for (uint r = 0; r < R; ++r)
            for (uint i = 0; i < 4; ++i) state[r][i] = initial[base + r * DK + i];
        for (int t = 0; t < steps; ++t) {
            const size_t head = size_t(uint(offset + t)) * H + h;
            const size_t off = head * DK;
            const float4 gate = float4(*(const device packed_float4*)(decay + off + key));
            const vec<T, 4> k4 = vec<T, 4>(*(const device packed_vec<T, 4>*)(k + off + key));
            const vec<T, 4> q4 = vec<T, 4>(*(const device packed_vec<T, 4>*)(q + off + key));
            const float b = beta_s[head];
            float prediction[R];
            for (uint r = 0; r < R; ++r) {
                prediction[r] = 0.f;
                for (uint i = 0; i < 4; ++i) {
                    state[r][i] *= gate[i];
                    prediction[r] += state[r][i] * float(k4[i]);
                }
            }
            float result[R];
            for (uint r = 0; r < R; ++r) {
                const float delta = (float(v[off + c0 + r]) - simd_sum(prediction[r])) * b;
                result[r] = 0.f;
                for (uint i = 0; i < 4; ++i) {
                    state[r][i] += float(k4[i]) * delta;
                    result[r] += state[r][i] * float(q4[i]);
                }
            }
            for (uint r = 0; r < R; ++r) {
                const float out = simd_sum(result[r]);
                if (thread_index_in_simdgroup == 0) y[off + c0 + r] = static_cast<T>(out);
            }
        }
        for (uint r = 0; r < R; ++r)
            for (uint i = 0; i < 4; ++i) next[base + r * DK + i] = state[r][i];
        )metal");
    const int groups = dim / rows_per_simdgroup;
    auto out = kernel({q, k, v, decay, beta_s, initial, table},
                      {q.shape(), {lanes, heads, dim, dim}}, {q.dtype(), mx::float32},
                      {32, groups, heads * lanes}, {32, std::min(groups, 4), 1},
                      {{"T", q.dtype()}, {"R", rows_per_simdgroup}}, std::nullopt, false, {});
    return {out[0], out[1]};
}

// Each threadgroup scans one head (or a disjoint slice of its value rows).
// Eight lanes per row, each carrying four adjacent four-key partials of the
// reference simdgroup. Fold the two low tree levels locally, then cross eight
// lanes in the same order. The live probe checks the tree on the current GPU.
inline std::array<Array, 2> percore_recurrence(
    const Array& q, const Array& k, const Array& v, const Array& forget,
    const Array& beta, const Array& a_log, const Array& dt_bias, const Array& initial,
    const Array& table, int lanes, int groups) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm53_kda_percore_scan",
        {"q", "k", "v", "forget", "beta", "a_log", "dt_bias", "initial", "lanes"},
        {"y", "next"},
        R"metal(
        constexpr uint H = 64, DK = 128, TB = 12, NT = CB * 8;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = tid % 8;
        const uint h = threadgroup_position_in_grid.x % H;
        const uint li = threadgroup_position_in_grid.z;
        const uint tile = threadgroup_position_in_grid.x / H;
        const uint c = tid / 8;
        const uint row = tile * CB + c;
        const int offset = lanes[2 * li];
        const int steps = lanes[2 * li + 1];
        const size_t base = ((size_t(li) * H + h) * DK + row) * DK;
        const uint chunk = lane * 4;
        const float rate = metal::precise::exp(float(a_log[h]));

        // At CB = 128, BF16 inputs plus FP32 decay and beta use about 15 KiB.
        threadgroup vec<T, 4> q_s[TB][DK / 4], k_s[TB][DK / 4];
        threadgroup float4 decay_s[TB][DK / 4];
        threadgroup T v_s[TB][CB];
        threadgroup float beta_s[TB];

        float state[4][4];
        for (uint j = 0; j < 4; ++j) {
            const float4 s4 = float4(*(const device packed_float4*)(initial + base + (chunk + j) * 4));
            for (uint i = 0; i < 4; ++i) state[j][i] = s4[i];
        }

        for (int start = 0; start < steps; start += TB) {
            const uint count = min(uint(steps - start), TB);
            for (uint j = tid; j < count * (DK / 4); j += NT) {
                const uint t = j / (DK / 4);
                const uint d = j % (DK / 4);
                const size_t token_head = size_t(uint(offset + start + t)) * H + h;
                const size_t off = token_head * DK + d * 4;
                q_s[t][d] = vec<T, 4>(*(const device packed_vec<T, 4>*)(q + off));
                k_s[t][d] = vec<T, 4>(*(const device packed_vec<T, 4>*)(k + off));
                const vec<T, 4> f4 = vec<T, 4>(*(const device packed_vec<T, 4>*)(forget + off));
                float4 decay;
                for (uint i = 0; i < 4; ++i) {
                    const float shifted = float(f4[i]) + float(dt_bias[h * DK + d * 4 + i]);
                    decay[i] = metal::precise::exp(-5.0f * vf_kda_sigmoid<float>(shifted * rate));
                }
                decay_s[t][d] = decay;
                if (d == 0) beta_s[t] = float(vf_kda_sigmoid<T>(beta[token_head]));
            }
            for (uint j = tid; j < count * CB; j += NT) {
                const uint t = j / CB;
                const uint col = j % CB;
                const size_t off = (size_t(uint(offset + start + t)) * H + h) * DK + tile * CB;
                v_s[t][col] = v[off + col];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint t = 0; t < count; ++t) {
                const size_t off = (size_t(uint(offset + start + t)) * H + h) * DK;
                float prediction[4];
                vec<T, 4> k4[4], q4[4];
                for (uint j = 0; j < 4; ++j) {
                    const uint pos = chunk + j;
                    const float4 gate = decay_s[t][pos];
                    k4[j] = k_s[t][pos];
                    q4[j] = q_s[t][pos];
                    prediction[j] = 0.f;
                    for (uint i = 0; i < 4; ++i) {
                        state[j][i] *= gate[i];
                        prediction[j] += state[j][i] * float(k4[j][i]);
                    }
                }
                const float delta = (float(v_s[t][c]) - vf_percore_sum(prediction)) * beta_s[t];
                float result[4];
                for (uint j = 0; j < 4; ++j) {
                    result[j] = 0.f;
                    for (uint i = 0; i < 4; ++i) {
                        state[j][i] += float(k4[j][i]) * delta;
                        result[j] += state[j][i] * float(q4[j][i]);
                    }
                }
                const float out = vf_percore_sum(result);
                if (lane == 0) y[off + row] = static_cast<T>(out);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint j = 0; j < 4; ++j) {
            const float4 s4(state[j][0], state[j][1], state[j][2], state[j][3]);
            *(device packed_float4*)(next + base + (chunk + j) * 4) = packed_float4(s4);
        }
        )metal", std::string(sigmoid_header) + R"metal(
        inline float vf_percore_sum(const thread float* partial) {
            float out = (partial[0] + partial[1]) + (partial[2] + partial[3]);
            out += simd_shuffle_xor(out, ushort(1));
            out += simd_shuffle_xor(out, ushort(2));
            out += simd_shuffle_xor(out, ushort(4));
            return out;
        }
        )metal");
    const int value_rows = heads * dim / groups;
    const int threads = value_rows * 8;
    auto out = kernel({q, k, v, forget, beta, a_log, dt_bias, initial, table},
                      {q.shape(), {lanes, heads, dim, dim}}, {q.dtype(), mx::float32},
                      {threads * groups, 1, lanes}, {threads, 1, 1},
                      {{"T", q.dtype()}, {"CB", value_rows}}, std::nullopt, false, {});
    return {out[0], out[1]};
}

// Single-head CB = 128 percore scan with the norm_gate epilogue fused per
// 12-token tile. Writes BF16 mixed directly without materializing y.
inline std::array<Array, 2> percore_recurrence_fused_gate(
    const Array& q, const Array& k, const Array& v, const Array& forget,
    const Array& beta, const Array& gate, const Array& a_log, const Array& dt_bias,
    const Array& norm, const Array& initial, const Array& table, int lanes) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm53_kda_percore_scan_fused_gate",
        {"q", "k", "v", "forget", "beta", "gate", "a_log", "dt_bias", "norm", "initial", "lanes"},
        {"mixed", "next"},
        R"metal(
        constexpr uint H = 64, DK = 128, TB = 12, CB = 128;
        constexpr uint V_START = TB * (DK / 4), BETA_START = V_START + TB * (CB / 4);
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = tid % 8;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint sg_lane = thread_index_in_simdgroup;
        const uint h = threadgroup_position_in_grid.x;
        const uint li = threadgroup_position_in_grid.z;
        const uint c = tid / 8;
        const int offset = lanes[2 * li];
        const int steps = lanes[2 * li + 1];
        const size_t base = ((size_t(li) * H + h) * DK + c) * DK;
        const uint chunk = lane * 4;
        const float rate = metal::precise::exp(float(a_log[h]));

        // BF16 inputs, FP32 decay/beta and BF16 tile output y_s (~18.05 KiB <= 32 KiB).
        threadgroup vec<T, 4> q_s[TB][DK / 4], k_s[TB][DK / 4];
        threadgroup float4 decay_s[TB][DK / 4];
        threadgroup T v_s[TB][CB];
        threadgroup T y_s[TB][DK];
        threadgroup float beta_s[TB];

        float state[4][4];
        for (uint j = 0; j < 4; ++j) {
            const float4 s4 = float4(*(const device packed_float4*)(initial + base + (chunk + j) * 4));
            for (uint i = 0; i < 4; ++i) state[j][i] = s4[i];
        }

        for (int start = 0; start < steps; start += TB) {
            const uint count = min(uint(steps - start), TB);
            // Give q/k/decay and v separate SIMD groups with one group per token.
            if (tid < count * (DK / 4)) {
                const uint t = tid / (DK / 4);
                const uint d = tid % (DK / 4);
                const size_t token_head = size_t(uint(offset + start + t)) * H + h;
                const size_t off = token_head * DK + d * 4;
                q_s[t][d] = vec<T, 4>(*(const device packed_vec<T, 4>*)(q + off));
                k_s[t][d] = vec<T, 4>(*(const device packed_vec<T, 4>*)(k + off));
                const vec<T, 4> f4 = vec<T, 4>(*(const device packed_vec<T, 4>*)(forget + off));
                float4 decay;
                for (uint i = 0; i < 4; ++i) {
                    const float shifted = float(f4[i]) + float(dt_bias[h * DK + d * 4 + i]);
                    decay[i] = metal::precise::exp(-5.0f * vf_kda_sigmoid<float>(shifted * rate));
                }
                decay_s[t][d] = decay;
            } else if (tid >= V_START && tid < V_START + count * (CB / 4)) {
                const uint j = tid - V_START;
                const uint t = j / (CB / 4);
                const uint col = (j % (CB / 4)) * 4;
                const size_t off = (size_t(uint(offset + start + t)) * H + h) * DK + col;
                const vec<T, 4> v4 = vec<T, 4>(*(const device packed_vec<T, 4>*)(v + off));
                for (uint i = 0; i < 4; ++i) v_s[t][col + i] = v4[i];
            } else if (tid >= BETA_START && tid < BETA_START + count) {
                const uint t = tid - BETA_START;
                const size_t token_head = size_t(uint(offset + start + t)) * H + h;
                beta_s[t] = float(vf_kda_sigmoid<T>(beta[token_head]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint t = 0; t < count; ++t) {
                float prediction[4];
                vec<T, 4> k4[4], q4[4];
                for (uint j = 0; j < 4; ++j) {
                    const uint pos = chunk + j;
                    const float4 g_decay = decay_s[t][pos];
                    k4[j] = k_s[t][pos];
                    q4[j] = q_s[t][pos];
                    prediction[j] = 0.f;
                    for (uint i = 0; i < 4; ++i) {
                        state[j][i] *= g_decay[i];
                        prediction[j] += state[j][i] * float(k4[j][i]);
                    }
                }
                const float delta = (float(v_s[t][c]) - vf_percore_sum(prediction)) * beta_s[t];
                float result[4];
                for (uint j = 0; j < 4; ++j) {
                    result[j] = 0.f;
                    for (uint i = 0; i < 4; ++i) {
                        state[j][i] += float(k4[j][i]) * delta;
                        result[j] += state[j][i] * float(q4[j][i]);
                    }
                }
                const float out = vf_percore_sum(result);
                if (lane == 0) y_s[t][c] = static_cast<T>(out);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Next tile's first barrier completes this epilogue before y_s is overwritten (WAR safe).
            if (sg < count) {
                const size_t out_off =
                    (size_t(uint(offset + start + sg)) * H + h) * DK + sg_lane * 4;
                float yv[4];
                float sum = 0.0f;
                for (uint u = 0; u < 4; ++u) {
                    yv[u] = float(y_s[sg][sg_lane * 4 + u]);
                    sum += yv[u] * yv[u];
                }
                const float inv = metal::precise::rsqrt(simd_sum(sum) / 128.0f + 1e-5f);
                const vec<T, 4> g4 = vec<T, 4>(*(const device packed_vec<T, 4>*)(gate + out_off));
                vec<T, 4> out4;
                for (uint u = 0; u < 4; ++u) {
                    const uint col = sg_lane * 4 + u;
                    const float normalized = yv[u] * inv;
                    const float weighted = float(norm[col]) * normalized;
                    const float gated = weighted * vf_kda_sigmoid<float>(float(g4[u]));
                    out4[u] = static_cast<T>(gated);
                }
                *(device packed_vec<T, 4>*)(mixed + out_off) = packed_vec<T, 4>(out4);
            }
        }

        for (uint j = 0; j < 4; ++j) {
            const float4 s4(state[j][0], state[j][1], state[j][2], state[j][3]);
            *(device packed_float4*)(next + base + (chunk + j) * 4) = packed_float4(s4);
        }
        )metal",
        std::string(sigmoid_header) + R"metal(
        inline float vf_percore_sum(const thread float* partial) {
            float out = (partial[0] + partial[1]) + (partial[2] + partial[3]);
            out += simd_shuffle_xor(out, ushort(1));
            out += simd_shuffle_xor(out, ushort(2));
            out += simd_shuffle_xor(out, ushort(4));
            return out;
        }
        )metal");
    const int flat = q.shape(0);
    constexpr int threads = dim * 8;
    auto out = kernel({q, k, v, forget, beta, gate, a_log, dt_bias, norm, initial, table},
                      {{flat, width}, {lanes, heads, dim, dim}}, {gate.dtype(), mx::float32},
                      {threads * heads, 1, lanes}, {threads, 1, 1}, {{"T", q.dtype()}},
                      std::nullopt, false, {});
    return {out[0], out[1]};
}

inline int gpu_core_count() {
    static const int count = [] {
        int cores = 0;
        if (auto* pipe = popen("/usr/sbin/ioreg -r -c AGXAccelerator -d 1", "r")) {
            char line[4096];
            while (std::fgets(line, sizeof(line), pipe)) {
                std::string_view view(line);
                const auto name = view.find("\"gpu-core-count\" = ");
                if (name != std::string_view::npos) {
                    cores = std::atoi(line + name + sizeof("\"gpu-core-count\" = ") - 1);
                    break;
                }
            }
            pclose(pipe);
        }
        return cores;
    }();
    return count;
}

inline int percore_groups_for_cores(int lanes, int cores, bool fused_gate = false) {
    // Keep the head partition even and cap each group at 1024 threads.
    const auto* setting = std::getenv("VESPERFORGE_GLM_KDA_PERCORE_NTG");
    if (setting) {
        for (int groups : {64, 128, 256, 512}) {
            if (std::string_view(setting) == std::to_string(groups)) return groups;
        }
    }
    const int active_lanes = std::max(1, lanes);
    const bool wide_single_lane = cores >= 60 && heads * active_lanes < 128;
    if (wide_single_lane && fused_gate && fused_wide_cores_requested()) return heads;
    const int min_groups = wide_single_lane ? 128 : 64;
    for (int groups : {64, 128, 256}) {
        if (groups >= min_groups && cores <= groups * active_lanes) return groups;
    }
    return 512;
}

inline int percore_groups(int lanes = 1, bool fused_gate = false) {
    return percore_groups_for_cores(lanes, gpu_core_count(), fused_gate);
}

// rms_norm(fp32(y), fp32(norm), 1e-5) * sigmoid(fp32(gate)) -> BF16, lane rows only.
inline Array norm_gate(const Array& y, const Array& gate, const Array& norm,
                       const Array& table, int lanes, int longest) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm53_kda_norm_gate", {"y", "gate", "norm", "lanes"}, {"mixed"},
        R"metal(
        constexpr uint H = 64, DK = 128;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint li = threadgroup_position_in_grid.z;
        const uint row = threadgroup_position_in_grid.y / 8;
        const uint head = (threadgroup_position_in_grid.y % 8) * 8 + sg;
        if (row >= uint(lanes[2 * li + 1])) return;
        const size_t base = (size_t(uint(lanes[2 * li]) + row) * H + head) * DK + lane * 4;
        float v[4];
        float sum = 0.0f;
        for (uint t = 0; t < 4; ++t) {
            v[t] = float(y[base + t]);
            sum += v[t] * v[t];
        }
        const float inv = metal::precise::rsqrt(simd_sum(sum) / 128.0f + 1e-5f);
        for (uint t = 0; t < 4; ++t) {
            const uint c = 4 * lane + t;
            const float normalized = v[t] * inv;
            const float weighted = float(norm[c]) * normalized;
            const float gated = weighted * vf_kda_sigmoid<float>(float(gate[base + t]));
            mixed[base + t] = static_cast<T>(gated);
        }
        )metal",
        sigmoid_header);
    const int flat = y.shape(0);
    return kernel({y, gate, norm, table}, {{flat, width}}, {gate.dtype()},
                  {256, longest * 8, lanes}, {256, 1, 1}, {{"T", gate.dtype()}},
                  std::nullopt, false, {})[0];
}

// One fused advance over distinct session lanes. Prework provides Q/K/V and
// convolution tails from either the combined projection or separate inputs.
template<class Prework>
Advanced advance_lanes(const Array& forget, const Array& beta, const Array& gate,
                       const Array& a_log, const Array& dt_bias, const Array& norm_weight,
                       std::span<const Lane> lanes, const Plan& plan, Prework prework) {
    const auto dtype = forget.dtype();
    const int count = static_cast<int>(lanes.size());
    if (count == 0) {
        return {mx::zeros({0, width}, dtype), {}, {}};
    }
    int longest = 0;
    std::vector<Array> histories, states;
    histories.reserve(lanes.size());
    states.reserve(lanes.size());
    for (const auto& lane : lanes) {
        longest = std::max(longest, lane.rows);
        histories.push_back(lane.conv ? *lane.conv : mx::zeros({3, channels}, dtype));
        states.push_back(lane.recurrent ? *lane.recurrent : mx::zeros({heads, dim, dim}, mx::float32));
        counts.rows += lane.rows;
    }
    const auto table = lane_table(lanes);
    auto [q, k, v, tails] = prework(stacked(std::move(histories)), table, count, longest);
    auto initial = stacked(std::move(states));
    Array mixed = mx::zeros({0}, dtype);
    Array next = mx::zeros({0}, mx::float32);
    if (plan.scan == Scan::percore && longest >= min_rows &&
        env_flag("VESPERFORGE_GLM_KDA_PERCORE", true)) {
        const bool want_fused_gate = plan.fused_norm_gate && fused_gate_requested();
        const int groups = percore_groups(count, want_fused_gate);
        if (groups == heads && want_fused_gate) {
            auto [m, n] = percore_recurrence_fused_gate(
                q, k, v, forget, beta, gate, a_log, dt_bias, norm_weight, initial, table, count);
            mixed = std::move(m);
            next = std::move(n);
            ++counts.fused_gate_launches;
        } else {
            auto [y, n] = percore_recurrence(
                q, k, v, forget, beta, a_log, dt_bias, initial, table, count, groups);
            mixed = norm_gate(y, gate, norm_weight, table, count, longest);
            next = std::move(n);
        }
    } else {
        auto [decay, beta_s] = lane_gates(forget, beta, a_log, dt_bias);
        auto [y, n] = rows_recurrence(
            q, k, v, decay, beta_s, initial, table, count,
            plan.scan == Scan::percore ? rows_requested() : plan.value_rows);
        mixed = norm_gate(y, gate, norm_weight, table, count, longest);
        next = std::move(n);
    }
    ++counts.launches;
    counts.lanes += count;
    Advanced result{mixed, {}, {}};
    result.conv.reserve(lanes.size());
    result.recurrent.reserve(lanes.size());
    for (int i = 0; i < count; ++i) {
        if (count == 1) {
            result.conv.push_back(mx::reshape(tails, {3, channels}));
            result.recurrent.push_back(mx::reshape(next, {heads, dim, dim}));
        } else {
            result.conv.push_back(mx::squeeze(mx::slice(tails, {i, 0, 0}, {i + 1, 3, channels}), 0));
            result.recurrent.push_back(
                mx::squeeze(mx::slice(next, {i, 0, 0, 0}, {i + 1, heads, dim, dim}), 0));
        }
    }
    return result;
}

inline Advanced advance(const Array& combined, const Array& forget, const Array& beta,
                        const Array& gate, const Array& weight, const Array& a_log,
                        const Array& dt_bias, const Array& norm_weight,
                        std::span<const Lane> lanes, const Plan& plan) {
    return advance_lanes(forget, beta, gate, a_log, dt_bias, norm_weight, lanes, plan,
        [&](const Array& history, const Array& table, int count, int longest) {
            return lane_prework(combined, history, weight, table, count, longest);
        });
}

inline Advanced run_cohort_qkv(const std::array<Array, 3>& qkv, const Array& forget,
                               const Array& beta, const Array& gate, const Array& weight,
                               const Array& a_log, const Array& dt_bias, const Array& norm_weight,
                               std::span<const Lane> lanes, const Plan& plan) {
    return advance_lanes(forget, beta, gate, a_log, dt_bias, norm_weight, lanes, plan,
        [&](const Array& history, const Array& table, int count, int longest) {
            return prepare_qkv(qkv[0], qkv[1], qkv[2], history, weight, table, count, longest);
        });
}

inline bool same_bits(const Array& lhs, const Array& rhs) {
    if (lhs.dtype() != rhs.dtype() || lhs.shape() != rhs.shape()) {
        return false;
    }
    const auto bits = lhs.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return mx::array_equal(mx::view(lhs, bits), mx::view(rhs, bits)).item<bool>();
}

struct PlanKey {
    uint64_t generation = 0;
    int weight_dtype = 0;
    int a_log_dtype = 0;
    int dt_bias_dtype = 0;
    int norm_dtype = 0;
    uint32_t env_bits = 0;

    bool operator==(const PlanKey&) const = default;
};

struct PlanKeyHash {
    size_t operator()(const PlanKey& key) const noexcept {
        size_t h = std::hash<uint64_t>{}(key.generation);
        auto mix = [&](uint64_t v) {
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(static_cast<uint64_t>(key.weight_dtype));
        mix(static_cast<uint64_t>(key.a_log_dtype));
        mix(static_cast<uint64_t>(key.dt_bias_dtype));
        mix(static_cast<uint64_t>(key.norm_dtype));
        mix(static_cast<uint64_t>(key.env_bits));
        return h;
    }
};

inline std::unordered_map<PlanKey, std::unique_ptr<Plan>, PlanKeyHash>& plan_cache() {
    static std::unordered_map<PlanKey, std::unique_ptr<Plan>, PlanKeyHash> cache;
    return cache;
}
inline std::mutex& plan_mutex() {
    static std::mutex mutex;
    return mutex;
}

inline void erase_generation(uint64_t generation) {
    if (generation == 0) {
        return;
    }
    std::lock_guard lock(plan_mutex());
    std::erase_if(plan_cache(), [generation](const auto& entry) {
        return entry.first.generation == generation;
    });
}

// Per-model/dtype probe: two lanes (77 and 64 rows, a partial 12-token block in the
// first) against master's per-segment advance, `reference(combined, forget,
// beta, gate, history, recurrent) -> {mixed, conv, recurrent}`, bit for bit.
// It picks the widest recurrence threadgroup that launches and matches.
template<class Reference>
const Plan& plan(const Array& weight, const Array& a_log, const Array& dt_bias,
                 const Array& norm_weight, Reference&& reference,
                 uint64_t generation = 0) {
    static const Plan ineligible{};
    if (!fused_requested() || mx::default_device() != mx::Device::gpu ||
        weight.dtype() != mx::bfloat16 ||
        weight.shape() != mx::Shape{channels, 4, 1} ||
        a_log.size() != heads || dt_bias.size() != width ||
        norm_weight.shape() != mx::Shape{dim}) {
        return ineligible;
    }
    const uint64_t active_gen = generation ? generation : vf::precision::current().model_generation;
    const bool want_fused_gate = fused_gate_requested();
    const uint32_t env_bits =
        (env_flag("VESPERFORGE_GLM_KDA_PERCORE", true) ? 1u : 0u) |
        (split_requested() ? 2u : 0u) |
        (want_fused_gate ? 4u : 0u) |
        (want_fused_gate && fused_wide_cores_requested() ? 8u : 0u) |
        (static_cast<uint32_t>(rows_requested()) << 4) |
        (static_cast<uint32_t>(percore_groups(1)) << 10) |
        (static_cast<uint32_t>(percore_groups(2)) << 20);
    const PlanKey cache_key{
        active_gen,
        static_cast<int>(weight.dtype().val()),
        static_cast<int>(a_log.dtype().val()),
        static_cast<int>(dt_bias.dtype().val()),
        static_cast<int>(norm_weight.dtype().val()),
        env_bits,
    };
    std::lock_guard lock(plan_mutex());
    auto& slot = plan_cache()[cache_key];
    if (!slot) {
        slot = std::make_unique<Plan>();
    }
    auto& plan = *slot;
    if (plan.probed) {
        return plan;
    }
    struct StreamDrainGuard {
        mx::Stream stream;
        ~StreamDrainGuard() noexcept {
            try {
                mx::synchronize(stream);
            } catch (...) {
            }
        }
    };
    mx::synchronize();
    static thread_local const auto probe_stream = vf::new_stream(mx::Device::gpu);
    const StreamDrainGuard drain{probe_stream};
    mx::StreamContext context(probe_stream);
    std::string failed;
    try {
        constexpr int first = 77, second = 64, total = first + second;
        const auto dtype = mx::bfloat16;
        auto keys = mx::random::split(mx::random::key(0x6b646133), 7);
        auto key = [&](int i) { return mx::reshape(mx::slice(keys, {i, 0}, {i + 1, 2}), {2}); };
        auto normal = [&](mx::Shape shape, int i, float scale, mx::Dtype type) {
            return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale, key(i)), type);
        };
        const auto combined = normal({total, channels}, 0, 1.f, dtype);
        const auto forget = normal({total, width}, 1, 1.f, dtype);
        const auto beta = normal({total, heads}, 2, 1.f, dtype);
        const auto gate = normal({total, width}, 3, 1.f, dtype);
        const auto history = normal({3, channels}, 4, 1.f, dtype);
        const auto recurrent = normal({heads, dim, dim}, 5, 0.1f, mx::float32);
        mx::eval(combined, forget, beta, gate, history, recurrent);
        auto rows = [](const Array& x, int begin, int end) {
            return mx::slice(x, {begin, 0}, {end, x.shape(1)});
        };
        // Lane 0 starts from a cache, lane 1 from an empty session.
        auto expected0 = reference(rows(combined, 0, first), rows(forget, 0, first),
                                   rows(beta, 0, first), rows(gate, 0, first), history,
                                   std::optional<Array>(recurrent));
        auto expected1 = reference(rows(combined, first, total), rows(forget, first, total),
                                   rows(beta, first, total), rows(gate, first, total),
                                   mx::zeros({3, channels}, dtype), std::optional<Array>());
        {
            std::vector<Array> roots(expected0);
            roots.insert(roots.end(), expected1.begin(), expected1.end());
            mx::eval(roots);
        }
        const std::array<Lane, 2> lanes{
            Lane{history, recurrent, 0, first},
            Lane{std::nullopt, std::nullopt, first, second},
        };
        // The requested arm first, master-layout rows (R = 1) last.
        std::vector<Plan> candidates;
        if (env_flag("VESPERFORGE_GLM_KDA_PERCORE", true)) {
            const int groups1 = percore_groups(1);
            const int groups2 = percore_groups(2);
            const int fused_groups1 = percore_groups(1, want_fused_gate);
            if (want_fused_gate && (fused_groups1 == heads || groups2 == heads)) {
                candidates.push_back({true, true, Scan::percore, fused_groups1, false, true});
            }
            candidates.push_back({true, true, Scan::percore, groups1, false, false});
        }
        for (int value_rows : {rows_requested(), 4, 1}) {
            candidates.push_back({true, true, Scan::rows, value_rows, false, false});
        }
        for (const auto& candidate : candidates) {
            const auto name = std::string(candidate.scan == Scan::percore
                                              ? (candidate.fused_norm_gate
                                                     ? " percore fused_gate groups="
                                                     : " percore groups=")
                                              : " rows R=") +
                std::to_string(candidate.value_rows);
            try {
                if (candidate.scan == Scan::percore) {
                    const int groups1 = percore_groups(1);
                    const int groups2 = percore_groups(2);
                    const auto table = lane_table(lanes);
                    auto histories = mx::stack({history, mx::zeros_like(history)}, 0);
                    auto initial = mx::stack({recurrent, mx::zeros_like(recurrent)}, 0);
                    auto [q, k, v, tails] = lane_prework(combined, histories, weight, table, 2, first);
                    auto [decay, beta_s] = lane_gates(forget, beta, a_log, dt_bias);
                    auto [y_ref, state_ref] = rows_recurrence(q, k, v, decay, beta_s, initial, table, 2, 4);
                    auto [y, state] = percore_recurrence(q, k, v, forget, beta, a_log, dt_bias, initial,
                                                          table, 2, groups2);
                    bool scan_ok = same_bits(y, y_ref) && same_bits(state, state_ref);
                    if (scan_ok && groups1 != groups2) {
                        auto [y1, state1] = percore_recurrence(q, k, v, forget, beta, a_log, dt_bias,
                                                                initial, table, 2, groups1);
                        scan_ok = same_bits(y1, y_ref) && same_bits(state1, state_ref);
                    }
                    if (!scan_ok) {
                        failed += name + ": scan bits differ";
                        continue;
                    }
                }
                auto fused = advance(combined, forget, beta, gate, weight, a_log, dt_bias,
                                     norm_weight, lanes, candidate);
                auto single = advance(combined, forget, beta, gate, weight, a_log, dt_bias,
                                      norm_weight, std::span<const Lane>(lanes).first(1), candidate);
                const bool same =
                    same_bits(rows(fused.mixed, 0, first), expected0[0]) &&
                    same_bits(fused.conv[0], expected0[1]) &&
                    same_bits(fused.recurrent[0], expected0[2]) &&
                    same_bits(rows(fused.mixed, first, total), expected1[0]) &&
                    same_bits(fused.conv[1], expected1[1]) &&
                    same_bits(fused.recurrent[1], expected1[2]) &&
                    same_bits(rows(single.mixed, 0, first), expected0[0]) &&
                    same_bits(single.conv[0], expected0[1]) &&
                    same_bits(single.recurrent[0], expected0[2]);
                if (same) {
                    plan = candidate;
                    break;
                }
                failed += name + ": bits differ";
            } catch (const std::exception& error) {
                failed += name + ": " + error.what();
            }
        }
        if (plan.enabled && split_requested()) {
            try {
                std::array<Array, 3> qkv{
                    mx::slice(combined, {0, 0}, {total, width}),
                    mx::slice(combined, {0, width}, {total, 2 * width}),
                    mx::slice(combined, {0, 2 * width}, {total, channels}),
                };
                auto split = run_cohort_qkv(qkv, forget, beta, gate, weight, a_log, dt_bias,
                                            norm_weight, lanes, plan);
                plan.split_prework =
                    same_bits(rows(split.mixed, 0, first), expected0[0]) &&
                    same_bits(split.conv[0], expected0[1]) &&
                    same_bits(split.recurrent[0], expected0[2]) &&
                    same_bits(rows(split.mixed, first, total), expected1[0]) &&
                    same_bits(split.conv[1], expected1[1]) &&
                    same_bits(split.recurrent[1], expected1[2]);
                if (!plan.split_prework) {
                    failed += " split QKV: bits differ";
                }
            } catch (const std::exception& error) {
                failed += std::string(" split QKV: ") + error.what();
            }
        }
        plan.probed = true;
    } catch (const std::exception& error) {
        plan = {};
        failed += std::string(" setup: ") + error.what();
    }
    counts = {};
    if (!plan.enabled || !failed.empty()) {
        std::fprintf(stderr, "vesperforge: GLM fused KDA prefill probe %s;%s\n",
                     plan.enabled ? "fell back" : "failed, keeping stock", failed.c_str());
    }
    return plan;
}
}  // namespace vf::glm_kda_prefill
