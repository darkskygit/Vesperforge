// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX glm53_kda_prework.py. The native cache owner still writes the tail.
// Upstream source SHA-256: 0d82094f494e44ed6c44ef6718a3366770d817dd35fa21c54860f9191c445c7e
#pragma once

namespace vf::omlx_glm {
inline constexpr auto kda_prework = R"metal(
    uint lane = thread_position_in_threadgroup.x;
    uint row = threadgroup_position_in_grid.y;
    uint lh = threadgroup_position_in_grid.z;
    bool is_q = lh < uint(H);
    bool is_k = lh >= uint(H) && lh < 2u * uint(H);
    uint head = is_q ? lh : (is_k ? lh - uint(H) : lh - 2u * uint(H));
    uint channel_base = head * uint(D)
        + (is_q ? 0u : (is_k ? uint(H) * uint(D) : 2u * uint(H) * uint(D)));

    T activated[4];
    float sumsq = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        uint channel = channel_base + lane * 4 + i;
        float acc = 0.0f;
        for (uint tap = 0; tap < 4; ++tap) {
            uint input_row = row + tap;
            const T xv = input_row < uint(NKEEP)
                ? conv_state[input_row * uint(C) + channel]
                : qkv[(input_row - uint(NKEEP)) * uint(RS) + channel];
            acc += float(xv) * float(conv_w[channel * 4 + tap]);
        }
        const T conv = T(acc);
        const auto sy = 1 / (1 + metal::precise::exp(metal::abs(conv)));
        const T act = conv * T((conv < T(0)) ? sy : 1 - sy);
        activated[i] = act;
        if (is_q || is_k) {
            const float f = float(act);
            const float squared = f * f;
            sumsq = squared + sumsq;
        }
    }

    if (is_q || is_k) {
        // MLX 0.32.5 reduces the float squared values with Sum::simd_reduce.
        const float norm_sum = simd_sum(sumsq);
        const float inv = metal::precise::rsqrt(norm_sum + 1e-6f);
        uint out_base = (row * uint(H) + head) * uint(D) + lane * 4;
        for (uint i = 0; i < 4; ++i) {
            const float l2 = float(activated[i]) * inv;
            const T value = is_q ? T(l2 * float(q_scale)) : T(l2);
            if (is_q) {
                q_out[out_base + i] = value;
            } else {
                k_out[out_base + i] = value;
            }
        }
    } else {
        uint out_base = (row * uint(H) + head) * uint(D) + lane * 4;
        for (uint i = 0; i < 4; ++i) {
            v_out[out_base + i] = activated[i];
        }
    }

)metal";
} // namespace vf::omlx_glm
