// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX qwen4_exp/qsa_fast.py and MLX sdpa_vector.h.
// Use the selected-token rank as the partition coordinate. The K/V row id
// changes only the source address, as in the gathered native control.
#pragma once

namespace vf::omlx_qsa {

inline constexpr auto indexed_decode_partials = R"metal(
    constexpr int components = 8;
    constexpr int prefetch = 4;
    const int kv_head = threadgroup_position_in_grid.x;
    const int block = threadgroup_position_in_grid.z;
    const int head = kv_head * 12 + thread_position_in_threadgroup.y;
    const int lane = thread_index_in_simdgroup;
    const int col = lane * components;
    const int count = int(indices_shape[1]);
    thread float q[components];
    thread float out[components] = {0};

    for (int j = 0; j < components; ++j) {
        q[j] = 0.0625f * float(queries[head * queries_strides[1] +
                                      (col + j) * queries_strides[2]]);
    }
    float max_score = Limits<float>::finite_min;
    float sum_exp_score = 0;
    int slot = block;
    for (; slot + (prefetch - 1) * BLOCKS < count; slot += prefetch * BLOCKS) {
        T k_reg[prefetch][components];
        T v_reg[prefetch][components];
        for (int t = 0; t < prefetch; ++t) {
            const int key = indices[(slot + t * BLOCKS) * indices_strides[1]];
            const device T* kp = keys + kv_head * keys_strides[0] + size_t(key) * keys_strides[1] + col * keys_strides[2];
            const device T* vp = values + kv_head * values_strides[0] + size_t(key) * values_strides[1] + col * values_strides[2];
            for (int j = 0; j < components; ++j) {
                k_reg[t][j] = kp[j * keys_strides[2]];
                v_reg[t][j] = vp[j * values_strides[2]];
            }
        }
        for (int t = 0; t < prefetch; ++t) {
            float score = 0;
            for (int j = 0; j < components; ++j) {
                score += q[j] * float(k_reg[t][j]);
            }
            score = simd_sum(score);
            const float next = max(max_score, score);
            const float keep = fast::exp(max_score - next);
            const float add = fast::exp(score - next);
            max_score = next;
            sum_exp_score = sum_exp_score * keep + add;
            for (int j = 0; j < components; ++j) {
                out[j] = out[j] * keep + add * float(v_reg[t][j]);
            }
        }
    }
    for (; slot < count; slot += BLOCKS) {
        const int key = indices[slot * indices_strides[1]];
        const device T* kp = keys + kv_head * keys_strides[0] + size_t(key) * keys_strides[1] + col * keys_strides[2];
        const device T* vp = values + kv_head * values_strides[0] + size_t(key) * values_strides[1] + col * values_strides[2];
        float score = 0;
        for (int j = 0; j < components; ++j) {
            score += q[j] * kp[j * keys_strides[2]];
        }
        score = simd_sum(score);
        const float next = max(max_score, score);
        const float keep = fast::exp(max_score - next);
        const float add = fast::exp(score - next);
        max_score = next;
        sum_exp_score = sum_exp_score * keep + add;
        for (int j = 0; j < components; ++j) {
            out[j] = out[j] * keep + add * vp[j * values_strides[2]];
        }
    }

    const int partial = head * BLOCKS + block;
    if (lane == 0) {
        sums[partial] = sum_exp_score;
        maxs[partial] = max_score;
    }
    for (int j = 0; j < components; ++j) {
        partials[partial * 256 + col + j] = T(out[j]);
    }
)metal";

inline constexpr auto indexed_decode_reduce = R"metal(
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int elem_per_thread = D / BD;
    typedef float U;

    thread U o[elem_per_thread] = {0};
    threadgroup U outputs[BN * BD];

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int q_offset = threadgroup_position_in_grid.x;
    const device T* pp = partials + q_offset * BLOCKS * D + simd_gid * D
        + simd_lid * elem_per_thread;
    const device float* sp = sums + q_offset * BLOCKS;
    const device float* mp = maxs + q_offset * BLOCKS;

    U sum_exp_score = 0.0;
    U max_score = Limits<U>::finite_min;

    for (int b = 0; b < BLOCKS / BN; ++b) {
        max_score = max(max_score, mp[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);

    for (int b = 0; b < BLOCKS / BN; ++b) {
        U factor = fast::exp(mp[simd_lid + BN * b] - max_score);
        sum_exp_score += factor * sp[simd_lid + BN * b];
    }
    sum_exp_score = simd_sum(sum_exp_score);

    for (int b = 0; b < BLOCKS / BN; ++b) {
        U factor = fast::exp(mp[simd_gid] - max_score);
        for (int i = 0; i < elem_per_thread; i++) {
            o[i] += factor * static_cast<U>(pp[i]);
        }
        mp += BN;
        sp += BN;
        pp += BN * D;
    }

    for (int i = 0; i < elem_per_thread; i++) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
        o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0) {
        for (int i = 0; i < elem_per_thread; i++) {
            out[q_offset * D + simd_gid * elem_per_thread + i] = static_cast<T>(o[i]);
        }
    }
)metal";

} // namespace vf::omlx_qsa
