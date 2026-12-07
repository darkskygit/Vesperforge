#pragma once

#include "metal_kernel.hpp"
#include "text_weights.hpp"

#include <array>
#include <cstdint>

namespace vf::glm_g6 {

// The counters also cover shadow comparisons on the real checkpoint.
enum Field {
    hc_calls, kda_calls, hc_checks, kda_checks,
    hc_pre_diff, hc_post_diff, kda_output_diff, kda_conv_diff, kda_state_diff, size
};
inline thread_local std::array<uint64_t, size> counts{};

inline bool same_bits(const Array& lhs, const Array& rhs) {
    const auto bits = lhs.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return lhs.dtype() == rhs.dtype() && lhs.shape() == rhs.shape()
        && mx::array_equal(mx::view(lhs, bits), mx::view(rhs, bits)).item<bool>();
}

inline Array hc_collapse(const Array& pre, const Array& residual, mx::Dtype dtype) {
    // Keep MLX's four-stream reduction and cast. Compile the singleton graph once.
    const auto collapse = [](const std::vector<Array>& in) {
        return std::vector<Array>{mx::sum(mx::expand_dims(in[0], -1) * in[1], 1)};
    };
    static const auto compiled = mx::compile(collapse);
    return mx::astype(compiled({pre, residual})[0], dtype);
}

inline Array hc_write(const Array& carried, const Array& branch, const Array& post) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm53_hc_write", {"carried","branch","post"}, {"out"},
        R"metal(
        const uint i = thread_position_in_grid.x;
        const float injection = post[i / 4096] * float(branch[i % 4096]);
        const float value = carried[i] + injection;
        out[i] = static_cast<T>(value);
        )metal");
    return kernel({carried,branch,post}, {{1,4,4096}}, {branch.dtype()},
                  {16384,1,1}, {256,1,1}, {{"T",branch.dtype()}},
                  std::nullopt, false, {})[0];
}

// This adapts the installed oMLX GLM KDA dispatch to native projection and cache
// layouts. Native affine quantized projections stay outside this kernel.
inline std::vector<Array> kda(const Array& qkv, const Array& conv, const Array& conv_weight,
                              const Array& state, const Array& forget, const Array& gate,
                              const Array& beta, const Array& a_log, const Array& dt_bias,
                              const Array& norm) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm53_kda_decode",
        {"qkv","conv","conv_weight","state","forget","gate","beta","a_log","dt_bias","norm"},
        {"mixed","conv_next","state_next"},
        R"metal(
        constexpr uint width = 8192, channels = 24576;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint head = threadgroup_position_in_grid.x;

        threadgroup T signal[3][128];
        threadgroup T output[128];
        threadgroup float decay[128];
        if (tid < 384) {
            const uint part = tid / 128;
            const uint d = tid % 128;
            const uint c = part * width + head * 128 + d;
            const T input0 = conv[c];
            const T input1 = conv[channels + c];
            const T input2 = conv[2 * channels + c];
            const T input3 = qkv[c];
            const T input[4] = {input0, input1, input2, input3};
            float value = 0.0f;
            for (uint t = 0; t < 4; ++t) {
                value += float(input[t]) * float(conv_weight[c * 4 + t]);
            }
            const T cval = static_cast<T>(value);
            signal[part][d] = cval * vf_glm_sigmoid<T>(cval);
            conv_next[c] = input1;
            conv_next[channels + c] = input2;
            conv_next[2 * channels + c] = input3;
        }
        if (tid < 128) {
            const uint c = head * 128 + tid;
            const float rate = metal::precise::exp(float(a_log[head]));
            const float offset = float(forget[c]) + float(dt_bias[c]);
            decay[tid] = metal::precise::exp(-5.0f * vf_glm_sigmoid<float>(offset * rate));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2) {
            float v[4];
            float sum = 0.0f;
            for (uint t = 0; t < 4; ++t) {
                v[t] = float(signal[sg][4 * lane + t]);
                sum += v[t] * v[t];
            }
            const float inv = metal::precise::rsqrt(simd_sum(sum) + 1e-6f);
            for (uint t = 0; t < 4; ++t) {
                const float normalized = v[t] * inv;
                signal[sg][4 * lane + t] = static_cast<T>(
                    normalized * (sg == 0 ? 0.0883883461356163f : 1.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float b = float(vf_glm_sigmoid<T>(beta[head]));
        for (uint c = sg; c < 128; c += 16) {
            const uint key = 4 * lane;
            const uint base = (head * 128 + c) * 128 + key;
            float memory[4];
            float prediction = 0.0f;
            for (uint t = 0; t < 4; ++t) {
                memory[t] = state[base + t] * decay[key + t];
                prediction += memory[t] * float(signal[1][key + t]);
            }
            const float delta = (float(signal[2][c]) - simd_sum(prediction)) * b;
            float value = 0.0f;
            for (uint t = 0; t < 4; ++t) {
                memory[t] += float(signal[1][key + t]) * delta;
                value += memory[t] * float(signal[0][key + t]);
                state_next[base + t] = memory[t];
            }
            value = simd_sum(value);
            if (lane == 0) {
                output[c] = static_cast<T>(value);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            float v[4];
            float sum = 0.0f;
            for (uint t = 0; t < 4; ++t) {
                v[t] = float(output[4 * lane + t]);
                sum += v[t] * v[t];
            }
            const float inv = metal::precise::rsqrt(simd_sum(sum) / 128.0f + 1e-5f);
            for (uint t = 0; t < 4; ++t) {
                const uint c = 4 * lane + t;
                const float normalized = v[t] * inv;
                const float weighted = float(norm[c]) * normalized;
                const float gated = weighted * vf_glm_sigmoid<float>(float(gate[head * 128 + c]));
                mixed[head * 128 + c] = static_cast<T>(gated);
            }
        }
        )metal",
        R"metal(
        template <typename T>
        inline T vf_glm_sigmoid(T x) {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
        }
        )metal");
    return kernel({qkv,conv,conv_weight,state,forget,gate,beta,a_log,dt_bias,norm},
                  {{1,8192},conv.shape(),state.shape()}, {qkv.dtype(),conv.dtype(),state.dtype()},
                  {512 * 64,1,1}, {512,1,1}, {{"T",qkv.dtype()}}, std::nullopt, false, {});
}

}  // namespace vf::glm_g6
