// SPDX-License-Identifier: Apache-2.0
// Twelve-token staging adapted from the installed oMLX
// custom_kernels/attention/gated_delta.py gated_delta_pipelined.
// Use the native scan's FP32 accumulation order within that layout.
#pragma once

namespace vf::gdn::metal {

inline constexpr auto tb12 = R"metal(
    constexpr int block = 12;
    constexpr int tile_values = 16;
    constexpr int lanes_per_value = 8;
    constexpr int lanes = tile_values * lanes_per_value;
    constexpr int packs = 32;
    constexpr int qk_loads = block * packs / lanes;
    const int tid = thread_index_in_threadgroup;
    const int value_head = threadgroup_position_in_grid.y;
    const int key_head = value_head / (ValueHeads / KeyHeads);
    const int tile = threadgroup_position_in_grid.x * tile_values;
    const int row = tid / lanes_per_value;
    const int segment = tid % lanes_per_value;
    const int value_channel = tile + row;
    const int head_stride = ValueHeads * 128;
    const int key_stride = KeyHeads * 128;
    const device T* q_base = q + key_head * 128;
    const device T* k_base = k + key_head * 128;
    const device T* v_base = v + value_head * 128 + tile;
    float state[16];
    const int state_base = (value_head * 128 + value_channel) * 128 + segment * 16;
    for (int i = 0; i < 16; ++i) {
        state[i] = initial[state_base + i];
    }

    threadgroup vec<T, 4> qs[block][packs];
    threadgroup vec<T, 4> ks[block][packs];
    threadgroup T vs[block][tile_values];
    threadgroup T ys[block][tile_values];
    threadgroup float gs[block];
    threadgroup float bs[block];
    vec<T, 4> load_q[qk_loads], load_k[qk_loads], load_v;
    float load_g = 0.0f, load_b = 0.0f;

#define FETCH_BLOCK(start) { \
        const int limit = min(block, steps - (start)); \
        for (int i = 0; i < qk_loads; ++i) { \
            const int position = tid + i * lanes; \
            const int t = position / packs; \
            const int col = position % packs; \
            if (t < limit) { \
                const int at = ((start) + t) * key_stride + 4 * col; \
                load_q[i] = *(const device vec<T, 4>*)(q_base + at); \
                load_k[i] = *(const device vec<T, 4>*)(k_base + at); \
            } \
        } \
        if (tid < limit * (tile_values / 4)) { \
            const int t = tid / (tile_values / 4); \
            const int c = tid % (tile_values / 4); \
            load_v = *(const device vec<T, 4>*)(v_base + ((start) + t) * head_stride + c * 4); \
        } \
        if (tid < limit) { \
            load_g = decay[((start) + tid) * ValueHeads + value_head]; \
            load_b = float(beta[((start) + tid) * ValueHeads + value_head]); \
        } \
    }

    FETCH_BLOCK(0)
    for (int start = 0; start < steps; start += block) {
        const int n = min(block, steps - start);
        for (int i = 0; i < qk_loads; ++i) {
            const int position = tid + i * lanes;
            const int t = position / packs;
            const int col = position % packs;
            if (t < n) {
                // Keep four adjacent original lanes per new lane. Swizzle
                // the staged rows so adjacent new lanes read adjacent packs.
                const int swizzled = (col % 4) * lanes_per_value + col / 4;
                qs[t][swizzled] = load_q[i];
                ks[t][swizzled] = load_k[i];
            }
        }
        if (tid < n * (tile_values / 4)) {
            const int t = tid / (tile_values / 4);
            const int c = tid % (tile_values / 4);
            *(threadgroup vec<T, 4>*)(&vs[t][c * 4]) = load_v;
        }
        if (tid < n) {
            gs[tid] = load_g;
            bs[tid] = load_b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (start + block < steps) {
            FETCH_BLOCK(start + block)
        }

        #pragma clang loop unroll(full)
        for (int t = 0; t < block; ++t) {
            if (t >= n) {
                break;
            }
            float predictions[4];
            float readouts[4];
            float4 k_row[4];
            for (int i = 0; i < 4; ++i) {
                k_row[i] = float4(ks[t][i * lanes_per_value + segment]);
                float prediction = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const int c = i * 4 + j;
                    state[c] *= gs[t];
                    prediction += state[c] * k_row[i][j];
                }
                predictions[i] = prediction;
            }
            // The stock 32-lane simd_sum starts with the xor-1 and xor-2
            // levels. Fold those levels locally, then shuffle xor-1/2/4.
            float prediction = (predictions[0] + predictions[1]) +
                               (predictions[2] + predictions[3]);
            prediction += simd_shuffle_xor(prediction, short(1));
            prediction += simd_shuffle_xor(prediction, short(2));
            prediction += simd_shuffle_xor(prediction, short(4));
            const float update = (float(vs[t][row]) - prediction) * bs[t];
            for (int i = 0; i < 4; ++i) {
                const float4 q_row = float4(qs[t][i * lanes_per_value + segment]);
                float readout = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const int c = i * 4 + j;
                    state[c] += k_row[i][j] * update;
                    readout += state[c] * q_row[j];
                }
                readouts[i] = readout;
            }
            float readout = (readouts[0] + readouts[1]) + (readouts[2] + readouts[3]);
            readout += simd_shuffle_xor(readout, short(1));
            readout += simd_shuffle_xor(readout, short(2));
            readout += simd_shuffle_xor(readout, short(4));
            if (segment == 0) {
                ys[t][row] = T(readout);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int p = tid; p < n * (tile_values / 4); p += lanes) {
            const int t = p / (tile_values / 4);
            const int c = p % (tile_values / 4);
            *(device vec<T, 4>*)(output + (start + t) * head_stride + value_head * 128 +
                                tile + 4 * c) = *(threadgroup vec<T, 4>*)(&ys[t][c * 4]);
        }
    }
#undef FETCH_BLOCK

    for (int i = 0; i < 16; ++i) {
        next[state_base + i] = state[i];
    }
)metal";

} // namespace vf::gdn::metal
