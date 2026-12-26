// SPDX-License-Identifier: Apache-2.0
// Adapted from the installed oMLX GLM-5.3 decode_kernels.py router.
// Source SHA-256: 4092ec48accb4cfd7474790437597e4e3ec2d13e1e9924df46af5fdd520788e8
#pragma once

namespace vf::omlx_glm {

inline constexpr auto router_logits = R"metal(
    const uint lane = thread_index_in_simdgroup;
    const uint expert = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
    const uint base_row = threadgroup_position_in_grid.y * ROWS;
    const uint total_rows = uint(hidden_shape[0]);
    const auto matrix = weight + size_t(expert) * 4096;

    // MLX's float32 BM=4, BN=1 GEMV processes four consecutive
    // products per lane per 128 inputs and reduces with shuffle-down.
    float dot[ROWS];
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) {
        dot[r] = 0.0f;
    }
    for (uint offset = lane * 4; offset < 4096; offset += 128) {
        const float w0 = float(matrix[offset + 0]);
        const float w1 = float(matrix[offset + 1]);
        const float w2 = float(matrix[offset + 2]);
        const float w3 = float(matrix[offset + 3]);
        #pragma unroll
        for (uint r = 0; r < ROWS; ++r) {
            const uint row = min(base_row + r, total_rows - 1u);
            const device bfloat16_t* vec = hidden + size_t(row) * 4096 + offset;
            dot[r] += w0 * float(vec[0]);
            dot[r] += w1 * float(vec[1]);
            dot[r] += w2 * float(vec[2]);
            dot[r] += w3 * float(vec[3]);
        }
    }
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) {
        float d = dot[r];
        for (ushort off = 16; off >= 1; off >>= 1) {
            d += simd_shuffle_down(d, off);
        }
        if (lane == 0 && base_row + r < total_rows) {
            const uint i = (base_row + r) * 288 + expert;
            const float y = 1 / (1 + metal::precise::exp(metal::abs(d)));
            const float s = d < 0 ? y : 1 - y;
            sigmoid[i] = s;
            biased[i] = s + float(bias[expert]);
            /* raw witness */
        }
    }
)metal";

inline constexpr auto router_select = R"metal(
    const uint lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.x;
    const device float* choice = biased + row * 288;
    const device float* scores = sigmoid + row * 288;
    float local[9];
    bool used[9] = {false};
    for (uint j = 0; j < 9; ++j) {
        local[j] = choice[j * 32 + lane];
    }
    uint picked[8];
    for (uint rank = 0; rank < 8; ++rank) {
        float best = -INFINITY;
        uint index = 0x7fffffffu;
        for (uint j = 0; j < 9; ++j) {
            const uint e = j * 32 + lane;
            const float s = local[j];
            if (!used[j] && !isnan(s) &&
                (index == 0x7fffffffu || s > best || (s == best && e < index))) {
                best = s;
                index = e;
            }
        }
        for (ushort off = 16; off >= 1; off >>= 1) {
            const float other = simd_shuffle_xor(best, off);
            const uint other_index = simd_shuffle_xor(index, off);
            if (other_index != 0x7fffffffu &&
                (index == 0x7fffffffu || other > best ||
                 (other == best && other_index < index))) {
                best = other;
                index = other_index;
            }
        }
        if (index == 0x7fffffffu) {
            // MLX's block sort at E=288 puts NaNs after numbers.
            for (uint j = 0; j < 9; ++j) {
                if (!used[j]) {
                    index = min(index, j * 32 + lane);
                }
            }
            for (ushort off = 16; off >= 1; off >>= 1) {
                index = min(index, simd_shuffle_xor(index, off));
            }
        }
        picked[rank] = index;
        if (index % 32 == lane) {
            used[index / 32] = true;
        }
    }
    if (lane == 0) {
        float total = 0.0f;
        float gathered[8];
        for (uint rank = 0; rank < 8; ++rank) {
            gathered[rank] = scores[picked[rank]];
            total = gathered[rank] + total;
        }
        for (uint rank = 0; rank < 8; ++rank) {
            ids[row * 8 + rank] = picked[rank];
            weights[row * 8 + rank] = (gathered[rank] / total) * 2.5f;
        }
    }
)metal";

}  // namespace vf::omlx_glm
