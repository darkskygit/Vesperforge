#pragma once

// Split-K causal pair GQA SDPA with fused sigmoid gate for Qwen3.8-27B
// MTP verification (24 query heads, 4 KV heads, GQA 6, head_dim 256, BF16).
//
// Each MTP verification step attends two consecutive query rows (lengths past+1
// and past+2) over the same KV prefix. Splitting into two single-query calls
// reads the full KV cache twice, and MLX stock two-query causal SDPA schedules
// the two rows across separate threadgroups and breaks 0-ULP at partition-count
// boundaries. This kernel keeps both query rows in registers inside one 6-simdgroup
// threadgroup (one simdgroup per GQA query head), loads each K/V vector once with
// 128-bit coalesced reads, and fuses the output sigmoid gate into the reduction.
// The short context path keeps 32 FP32 partials. The long context path matches the
// MLX 0.32.5 two-pass partition count and uses BF16 partials. Multi-stream batches (W = 1..4) sharing the same
// partition count launch in a single grid.
//
// Environment controls:
//   VESPERFORGE_QWEN_PAIR_SDPA_KERNEL=0  fall back to stock SDPA for A/B checks

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "precision.hpp"
#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace vf::qwen27_pair_sdpa {
namespace mx = mlx::core;
using Array = mx::array;

inline constexpr int query_heads = 24;
inline constexpr int kv_heads = 4;
inline constexpr int gqa_factor = query_heads / kv_heads;
inline constexpr int head_dim = 256;
inline constexpr int query_width = query_heads * head_dim;
inline constexpr int max_lanes = 4;
inline constexpr int two_pass_min_len = 1024;
inline constexpr int nax_block_k = 512;

struct Counts {
    uint64_t calls = 0;
    uint64_t batch_calls = 0;
    uint64_t lanes = 0;
};
inline thread_local Counts counts;
inline thread_local std::array<uint64_t, 33> nax_calls{};

inline bool nax_available() {
    return mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available();
}

inline bool env_enabled() {
    const auto* value = std::getenv("VESPERFORGE_QWEN_PAIR_SDPA_KERNEL");
    if (!value) {
        return true;
    }
    const std::string_view setting(value);
    return setting != "0";
}

inline char gpu_arch_tail() {
    static const char tail = []() -> char {
        try {
            const auto& info = mx::device_info(mx::Device::gpu);
            const auto it = info.find("architecture");
            const auto* arch = it == info.end() ? nullptr : std::get_if<std::string>(&it->second);
            if (arch && !arch->empty()) {
                return arch->back();
            }
        } catch (...) {
        }
        return '\0';
    }();
    return tail;
}

// MLX 0.32.5 uses 32 FP32 partitions in its single Metal dispatch.
inline int rows_two_pass_threshold(char arch) {
    return arch == 's' || arch == 'd' ? two_pass_min_len : 4096;
}

// Match MLX 0.32.5 sdpa_vector / sdpa_vector_2pass partition count for q_len=1,
// gqa_factor=6 (q_groups=6). A single pass is represented by 32 FP32 partitions.
inline int stock_plan_blocks(int kv_len, char arch_tail = gpu_arch_tail()) {
    if (kv_len < rows_two_pass_threshold(arch_tail)) {
        return 32;
    }
    if (arch_tail == 'd') {
        if (kv_len >= 65536) {
            return 1024;
        }
        if (kv_len >= 16384) {
            return 512;
        }
        return 128;
    }
    if (arch_tail == 's') {
        if (kv_len <= 1024) {
            return 64;
        }
        if (kv_len <= 8192) {
            return 128;
        }
        if (kv_len <= 32768) {
            return 256;
        }
        if (kv_len <= 65536) {
            return 512;
        }
        return 1024;
    }
    // Base and Pro use 64 BF16 partitions at every two-pass length for GQA 6.
    return 64;
}

// Return the shared partition count when both causal lengths (past+1
// and past+2) map to the same MLX schedule, or 0 otherwise.
inline int shared_plan_blocks(int past, char arch_tail = gpu_arch_tail()) {
    if (past < 0 || past > INT32_MAX - 2) {
        return 0;
    }
    const int b0 = stock_plan_blocks(past + 1, arch_tail);
    const int b1 = stock_plan_blocks(past + 2, arch_tail);
    if (b0 != b1) {
        return 0;
    }
    return b0;
}

// True when stock MLX causal two-query SDPA matches split single-query decode
// at 0 ULP (both rows use the same 1-pass or 2-pass partition plan).
inline bool causal_stock_exact(int past, char arch_tail = gpu_arch_tail()) {
    if (past < 0 || past > INT32_MAX - 2) {
        return false;
    }
    if (std::getenv("MLX_SDPA_BLOCKS")) {
        const int threshold = rows_two_pass_threshold(arch_tail);
        return past + 1 >= threshold || past + 2 < threshold;
    }
    return stock_plan_blocks(past + 1, arch_tail) == stock_plan_blocks(past + 2, arch_tail);
}

inline constexpr auto kernel_header = R"metal(
struct alignas(16) Bf16x8 {
    vec<bfloat16_t, 4> a;
    vec<bfloat16_t, 4> b;
};
)metal";

inline constexpr auto nax_header = R"metal(
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;
struct alignas(16) Bf16x8 {
    vec<bfloat16_t, 4> a;
    vec<bfloat16_t, 4> b;
};
)metal";

inline constexpr auto nax_partials_source = R"metal(
#if __METAL_VERSION__ >= 400
    using namespace mpp::tensor_ops;
    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using DevBf = metal::tensor<device bfloat, Extents, metal::tensor_inline>;
    using ShBf = metal::tensor<threadgroup bfloat, Extents, metal::tensor_inline>;

    constexpr int H = 16;
    constexpr int BK = 32;
    constexpr int BD = 64;
    constexpr int QK_K = 32;
    constexpr int ACTIVE_ROWS = ROWS * 6;
    constexpr int M_TILES = (ACTIVE_ROWS + H - 1) / H;
    constexpr auto accumulate = matmul2d_descriptor::mode::multiply_accumulate;
    constexpr auto qk_desc = matmul2d_descriptor(H, BK, QK_K, false, true, false, accumulate);
    constexpr auto pv_desc = matmul2d_descriptor(H, BD, BK, false, false, false, accumulate);
    matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

    const int block = int(threadgroup_position_in_grid.x);
    const int z = int(threadgroup_position_in_grid.z);
    const int group_z = (M_TILES > 1) ? (z / M_TILES) : z;
    const int first_m = (M_TILES > 1) ? (z % M_TILES) : 0;
    const int stream = (LANES > 1) ? (group_z / 4) : 0;
    const int kv_head = (LANES > 1) ? (group_z % 4) : group_z;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const int d_base = sg * BD;

    const int past = int(params[stream]);
    const int blocks = int(params[4]);
    const int length = past + ROWS;
    const int block_start = block * BLOCK_K;

    const int r = int(((lane >> 2) & 4u) | ((lane >> 1) & 3u));
    if (block_start >= length) {
        if (sg == 0 && (lane & 9u) == 0u) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int row = first_m * H + r + i * 8;
                if (row < ACTIVE_ROWS) {
                    const int mtp_row = row / 6;
                    const int head = kv_head * 6 + (row % 6);
                    const size_t part =
                        (size_t(stream * ROWS + mtp_row) * 24u + size_t(head)) * size_t(blocks) + size_t(block);
                    sums[part] = 0.0f;
                    maxs[part] = -INFINITY;
                }
            }
        }
        return;
    }
    const int block_count = min(BLOCK_K, length - block_start);

    threadgroup float partial_scores[3][H][BK];
    threadgroup bfloat prob[H][BK];
    threadgroup float alpha_sh[H];

    auto q_ct0 = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto q_ct1 = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    const auto load_q_half = [&](auto& dst, int d_off) {
        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < dst.get_capacity(); ++e) {
            if (dst.is_valid_element(e)) {
                const auto xy = dst.get_multidimensional_index(e);
                const int row = first_m * H + int(xy[1]);
                const int d = int(xy[0]);
                if (row < ACTIVE_ROWS) {
                    const int mtp_row = row / 6;
                    const int head = kv_head * 6 + (row % 6);
                    const size_t q_off =
                        (size_t(stream * ROWS + mtp_row) * 24u + size_t(head)) * 256u +
                        size_t(d_base + d_off + d);
                    dst[e] = queries[q_off];
                } else {
                    dst[e] = bfloat(0.0f);
                }
            }
        }
    };
    load_q_half(q_ct0, 0);
    load_q_half(q_ct1, QK_K);

    const device bfloat* k_base = k0 + size_t(kv_head) * size_t(k0_strides[0]) + size_t(d_base);
    const device bfloat* v_base = v0 + size_t(kv_head) * size_t(v0_strides[0]) + size_t(d_base);
    int32_t ks1 = int32_t(k0_strides[1]);
    int32_t vs1 = int32_t(v0_strides[1]);
    if (LANES > 1 && stream == 1) {
        k_base = k1 + size_t(kv_head) * size_t(k1_strides[0]) + size_t(d_base);
        v_base = v1 + size_t(kv_head) * size_t(v1_strides[0]) + size_t(d_base);
        ks1 = int32_t(k1_strides[1]);
        vs1 = int32_t(v1_strides[1]);
    } else if (LANES > 2 && stream == 2) {
        k_base = k2 + size_t(kv_head) * size_t(k2_strides[0]) + size_t(d_base);
        v_base = v2 + size_t(kv_head) * size_t(v2_strides[0]) + size_t(d_base);
        ks1 = int32_t(k2_strides[1]);
        vs1 = int32_t(v2_strides[1]);
    } else if (LANES > 3 && stream == 3) {
        k_base = k3 + size_t(kv_head) * size_t(k3_strides[0]) + size_t(d_base);
        v_base = v3 + size_t(kv_head) * size_t(v3_strides[0]) + size_t(d_base);
        ks1 = int32_t(k3_strides[1]);
        vs1 = int32_t(v3_strides[1]);
    }

    auto s_acc = qk_op.template get_destination_cooperative_tensor<DevBf, DevBf, float>();
    auto o_acc = pv_op.template get_destination_cooperative_tensor<ShBf, DevBf, float>();
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < o_acc.get_capacity(); ++e) {
        o_acc[e] = 0.0f;
    }

    float2 m(-INFINITY);
    float2 l(0.0f);
    ShBf p_view(&prob[0][0], Extents(BK, H), Strides{1, BK});

    for (int tile_off = 0; tile_off < block_count; tile_off += BK) {
        const int tile_start = block_start + tile_off;
        const int tc = min(BK, block_count - tile_off);
        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < s_acc.get_capacity(); ++e) {
            s_acc[e] = 0.0f;
        }
        const device bfloat* k_ptr = k_base + size_t(tile_start) * size_t(ks1);
        DevBf k_view0((device bfloat*)k_ptr, Extents(QK_K, tc), Strides{1, ks1});
        DevBf k_view1((device bfloat*)(k_ptr + QK_K), Extents(QK_K, tc), Strides{1, ks1});
        qk_op.run(q_ct0, k_view0, s_acc);
        qk_op.run(q_ct1, k_view1, s_acc);

        if (sg != 0) {
            #pragma clang loop unroll(full)
            for (uint16_t e = 0; e < s_acc.get_capacity(); ++e) {
                if (s_acc.is_valid_element(e)) {
                    const auto xy = s_acc.get_multidimensional_index(e);
                    partial_scores[sg - 1][xy[1]][xy[0]] = s_acc[e];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            float2 next = m;
            #pragma clang loop unroll(full)
            for (uint16_t e = 0; e < s_acc.get_capacity(); ++e) {
                if (s_acc.is_valid_element(e)) {
                    const auto xy = s_acc.get_multidimensional_index(e);
                    const int local_row = int(xy[1]);
                    const int row = first_m * H + local_row;
                    const int t = int(xy[0]);
                    const int slot = tile_start + t;
                    const bool valid = t < tc && row < ACTIVE_ROWS && slot <= past + row / 6;
                    const float s = (s_acc[e] + partial_scores[0][local_row][t]) +
                                    (partial_scores[1][local_row][t] + partial_scores[2][local_row][t]);
                    s_acc[e] = valid ? (s * 0.0625f) : -INFINITY;
                    next[local_row >> 3] = max(next[local_row >> 3], s_acc[e]);
                }
            }
            next = max(next, simd_shuffle_xor(next, ushort(1)));
            next = max(next, simd_shuffle_xor(next, ushort(8)));
            float2 keep;
            float2 weights(0.0f);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                keep[i] = isfinite(next[i]) ? fast::exp(m[i] - next[i]) : 1.0f;
                if ((lane & 9u) == 0u) {
                    alpha_sh[r + i * 8] = keep[i];
                }
            }
            m = next;
            #pragma clang loop unroll(full)
            for (uint16_t e = 0; e < s_acc.get_capacity(); ++e) {
                if (s_acc.is_valid_element(e)) {
                    const auto xy = s_acc.get_multidimensional_index(e);
                    const int row = int(xy[1]);
                    const int i = row >> 3;
                    const float w = isfinite(m[i]) ? fast::exp(s_acc[e] - m[i]) : 0.0f;
                    weights[i] += w;
                    prob[row][xy[0]] = bfloat(w);
                }
            }
            weights += simd_shuffle_xor(weights, ushort(1));
            l = l * keep + weights + simd_shuffle_xor(weights, ushort(8));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < o_acc.get_capacity(); ++e) {
            if (o_acc.is_valid_element(e)) {
                o_acc[e] *= alpha_sh[o_acc.get_multidimensional_index(e)[1]];
            }
        }

        DevBf v_view((device bfloat*)(v_base + size_t(tile_start) * size_t(vs1)),
                     Extents(BD, tc), Strides{1, vs1});
        pv_op.run(p_view, v_view, o_acc);
    }

    if (sg == 0 && (lane & 9u) == 0u) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = first_m * H + r + i * 8;
            if (row < ACTIVE_ROWS) {
                const int mtp_row = row / 6;
                const int head = kv_head * 6 + (row % 6);
                const size_t part =
                    (size_t(stream * ROWS + mtp_row) * 24u + size_t(head)) * size_t(blocks) + size_t(block);
                sums[part] = l[i];
                maxs[part] = m[i];
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < o_acc.get_capacity(); ++e) {
        if (o_acc.is_valid_element(e)) {
            const auto xy = o_acc.get_multidimensional_index(e);
            const int row = first_m * H + int(xy[1]);
            if (row < ACTIVE_ROWS) {
                const int mtp_row = row / 6;
                const int head = kv_head * 6 + (row % 6);
                const size_t part =
                    (size_t(stream * ROWS + mtp_row) * 24u + size_t(head)) * size_t(blocks) + size_t(block);
                partials[part * 256u + size_t(d_base + int(xy[0]))] = bfloat(o_acc[e]);
            }
        }
    }
#endif
)metal";

inline constexpr auto nax_reduce_source = R"metal(
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int EPT = 8;
    thread float o[EPT] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    threadgroup float outputs[BN * BD];

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const size_t q_offset = threadgroup_position_in_grid.x;
    const int blocks = params[0];

    const device bfloat16_t* pp_base = partials + q_offset * size_t(blocks) * 256u;
    const device float* sp = sums + q_offset * size_t(blocks);
    const device float* mp = maxs + q_offset * size_t(blocks);

    float max_score = -INFINITY;
    for (int b = int(simd_lid); b < blocks; b += BN) {
        if (sp[b] > 0.f) {
            max_score = max(max_score, mp[b]);
        }
    }
    max_score = simd_max(max_score);

    float sum_exp = 0.f;
    for (int b = int(simd_lid); b < blocks; b += BN) {
        if (sp[b] > 0.f) {
            sum_exp += fast::exp(mp[b] - max_score) * sp[b];
        }
    }
    sum_exp = simd_sum(sum_exp);

    for (int b = int(simd_gid); b < blocks; b += BN) {
        if (sp[b] > 0.f) {
            const float factor = fast::exp(mp[b] - max_score);
            const Bf16x8 pl = *(const device Bf16x8*)(pp_base + size_t(b) * 256u + size_t(simd_lid) * EPT);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                o[i] += factor * float(pl.a[i]);
                o[i + 4] += factor * float(pl.b[i]);
            }
        }
    }

    for (int i = 0; i < EPT; ++i) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
        o[i] = sum_exp == 0.f ? 0.f : (o[i] / sum_exp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0u) {
        const size_t row = q_offset / 24u;
        const size_t head = q_offset % 24u;
        const size_t d = size_t(simd_gid) * 8u;
        const size_t qg_off = (row * 24u + head) * 512u + 256u + d;
        const Bf16x8 gl = *(const device Bf16x8*)(qg + qg_off);
        vec<bfloat16_t, 4> r0;
        vec<bfloat16_t, 4> r1;
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            const bfloat16_t a0 = bfloat16_t(o[i]);
            const bfloat16_t g0 = gl.a[i];
            const auto sy0 = 1 / (1 + metal::precise::exp(metal::abs(g0)));
            const bfloat16_t s0 = static_cast<bfloat16_t>((g0 < bfloat16_t(0)) ? sy0 : 1 - sy0);
            r0[i] = static_cast<bfloat16_t>(a0 * s0);

            const bfloat16_t a1 = bfloat16_t(o[i + 4]);
            const bfloat16_t g1 = gl.b[i];
            const auto sy1 = 1 / (1 + metal::precise::exp(metal::abs(g1)));
            const bfloat16_t s1 = static_cast<bfloat16_t>((g1 < bfloat16_t(0)) ? sy1 : 1 - sy1);
            r1[i] = static_cast<bfloat16_t>(a1 * s1);
        }
        *(device Bf16x8*)(out + row * 6144u + head * 256u + d) = {r0, r1};
    }
)metal";

inline constexpr auto partials_source = R"metal(
    const int block = int(threadgroup_position_in_grid.x);
    const int z = int(threadgroup_position_in_grid.z);
    const int stream = (LANES > 1) ? (z / 4) : 0;
    const int kv_head = (LANES > 1) ? (z % 4) : z;
    const int g = int(thread_position_in_threadgroup.y);
    const int head = kv_head * 6 + g;
    const int lane = int(thread_index_in_simdgroup);
    const int col = lane * 8;
    const int past = int(params[stream]);
    const int len0 = past + 1;
    const int len1 = past + 2;

    const size_t q_base0 = (size_t(stream * 2) * 24u + size_t(head)) * 256u + size_t(col);
    const size_t q_base1 = (size_t(stream * 2 + 1) * 24u + size_t(head)) * 256u + size_t(col);
    const Bf16x8 q0l = *(const device Bf16x8*)(queries + q_base0);
    const Bf16x8 q1l = *(const device Bf16x8*)(queries + q_base1);

    float q0[8];
    float q1[8];
    float o0[8] = {0};
    float o1[8] = {0};
    for (int j = 0; j < 4; ++j) {
        q0[j] = 0.0625f * float(q0l.a[j]);
        q0[j + 4] = 0.0625f * float(q0l.b[j]);
        q1[j] = 0.0625f * float(q1l.a[j]);
        q1[j + 4] = 0.0625f * float(q1l.b[j]);
    }
    float max0 = Limits<float>::finite_min;
    float sum0 = 0.f;
    float max1 = Limits<float>::finite_min;
    float sum1 = 0.f;

    const device bfloat16_t* k_base = k0 + size_t(kv_head) * size_t(k0_strides[0]) + size_t(col);
    const device bfloat16_t* v_base = v0 + size_t(kv_head) * size_t(v0_strides[0]) + size_t(col);
    size_t ks1 = size_t(k0_strides[1]);
    size_t vs1 = size_t(v0_strides[1]);
    if (LANES > 1 && stream == 1) {
        k_base = k1 + size_t(kv_head) * size_t(k1_strides[0]) + size_t(col);
        v_base = v1 + size_t(kv_head) * size_t(v1_strides[0]) + size_t(col);
        ks1 = size_t(k1_strides[1]);
        vs1 = size_t(v1_strides[1]);
    } else if (LANES > 2 && stream == 2) {
        k_base = k2 + size_t(kv_head) * size_t(k2_strides[0]) + size_t(col);
        v_base = v2 + size_t(kv_head) * size_t(v2_strides[0]) + size_t(col);
        ks1 = size_t(k2_strides[1]);
        vs1 = size_t(v2_strides[1]);
    } else if (LANES > 3 && stream == 3) {
        k_base = k3 + size_t(kv_head) * size_t(k3_strides[0]) + size_t(col);
        v_base = v3 + size_t(kv_head) * size_t(v3_strides[0]) + size_t(col);
        ks1 = size_t(k3_strides[1]);
        vs1 = size_t(v3_strides[1]);
    }

    int slot = block;
    for (; slot < len0; slot += BLOCKS) {
        const Bf16x8 kl = *(const device Bf16x8*)(k_base + size_t(slot) * ks1);
        const Bf16x8 vl = *(const device Bf16x8*)(v_base + size_t(slot) * vs1);
        float sc0 = 0.f;
        float sc1 = 0.f;
        for (int j = 0; j < 4; ++j) {
            const float kf = float(kl.a[j]);
            sc0 += q0[j] * kf;
            sc1 += q1[j] * kf;
        }
        for (int j = 0; j < 4; ++j) {
            const float kf = float(kl.b[j]);
            sc0 += q0[j + 4] * kf;
            sc1 += q1[j + 4] * kf;
        }
        sc0 = simd_sum(sc0);
        sc1 = simd_sum(sc1);

        const float next0 = max(max0, sc0);
        const float keep0 = fast::exp(max0 - next0);
        const float add0 = fast::exp(sc0 - next0);
        max0 = next0;
        sum0 = sum0 * keep0 + add0;

        const float next1 = max(max1, sc1);
        const float keep1 = fast::exp(max1 - next1);
        const float add1 = fast::exp(sc1 - next1);
        max1 = next1;
        sum1 = sum1 * keep1 + add1;

        for (int j = 0; j < 4; ++j) {
            const float vf = float(vl.a[j]);
            o0[j] = o0[j] * keep0 + add0 * vf;
            o1[j] = o1[j] * keep1 + add1 * vf;
        }
        for (int j = 0; j < 4; ++j) {
            const float vf = float(vl.b[j]);
            o0[j + 4] = o0[j + 4] * keep0 + add0 * vf;
            o1[j + 4] = o1[j + 4] * keep1 + add1 * vf;
        }
    }
    if (slot < len1) {
        const Bf16x8 kl = *(const device Bf16x8*)(k_base + size_t(slot) * ks1);
        const Bf16x8 vl = *(const device Bf16x8*)(v_base + size_t(slot) * vs1);
        float sc1 = 0.f;
        for (int j = 0; j < 4; ++j) {
            sc1 += q1[j] * float(kl.a[j]);
        }
        for (int j = 0; j < 4; ++j) {
            sc1 += q1[j + 4] * float(kl.b[j]);
        }
        sc1 = simd_sum(sc1);
        const float next1 = max(max1, sc1);
        const float keep1 = fast::exp(max1 - next1);
        const float add1 = fast::exp(sc1 - next1);
        max1 = next1;
        sum1 = sum1 * keep1 + add1;
        for (int j = 0; j < 4; ++j) {
            o1[j] = o1[j] * keep1 + add1 * float(vl.a[j]);
        }
        for (int j = 0; j < 4; ++j) {
            o1[j + 4] = o1[j + 4] * keep1 + add1 * float(vl.b[j]);
        }
    }

    const size_t p0 = (size_t(stream * 2) * 24u + size_t(head)) * size_t(BLOCKS) + size_t(block);
    const size_t p1 = (size_t(stream * 2 + 1) * 24u + size_t(head)) * size_t(BLOCKS) + size_t(block);
    if (lane == 0) {
        sums[p0] = sum0;
        maxs[p0] = max0;
        sums[p1] = sum1;
        maxs[p1] = max1;
    }
    *(device Bf16x8*)(partials + p0 * 256u + size_t(col)) = {
        vec<bfloat16_t, 4>(bfloat16_t(o0[0]), bfloat16_t(o0[1]), bfloat16_t(o0[2]), bfloat16_t(o0[3])),
        vec<bfloat16_t, 4>(bfloat16_t(o0[4]), bfloat16_t(o0[5]), bfloat16_t(o0[6]), bfloat16_t(o0[7]))};
    *(device Bf16x8*)(partials + p1 * 256u + size_t(col)) = {
        vec<bfloat16_t, 4>(bfloat16_t(o1[0]), bfloat16_t(o1[1]), bfloat16_t(o1[2]), bfloat16_t(o1[3])),
        vec<bfloat16_t, 4>(bfloat16_t(o1[4]), bfloat16_t(o1[5]), bfloat16_t(o1[6]), bfloat16_t(o1[7]))};
)metal";

inline constexpr auto reduce_gated_source = R"metal(
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int EPT = 8;
    thread float o[EPT] = {0};
    threadgroup float outputs[BN * BD];

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const size_t q_offset = threadgroup_position_in_grid.x;
#ifdef VF_SDPA_FP32_PARTIALS
    const device float* pp =
#else
    const device bfloat16_t* pp =
#endif
        partials + q_offset * size_t(BLOCKS) * 256u + size_t(simd_gid) * 256u + size_t(simd_lid) * EPT;
    const device float* sp = sums + q_offset * size_t(BLOCKS);
    const device float* mp = maxs + q_offset * size_t(BLOCKS);

    float max_score = Limits<float>::finite_min;
    for (int b = 0; b < BLOCKS / BN; ++b) {
        max_score = max(max_score, mp[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);

    float sum_exp = 0.f;
    for (int b = 0; b < BLOCKS / BN; ++b) {
        sum_exp += fast::exp(mp[simd_lid + BN * b] - max_score) * sp[simd_lid + BN * b];
    }
    sum_exp = simd_sum(sum_exp);

#ifdef VF_SDPA_FP32_PARTIALS
    for (int i = 0; i < EPT; ++i) {
        o[i] = pp[i];
    }
    const float factor = fast::exp(mp[simd_lid] - max_score);
#else
    for (int b = 0; b < BLOCKS / BN; ++b) {
        const float factor = fast::exp(mp[simd_gid] - max_score);
        const Bf16x8 pl = *(const device Bf16x8*)pp;
        for (int i = 0; i < 4; ++i) {
            o[i] += factor * float(pl.a[i]);
        }
        for (int i = 0; i < 4; ++i) {
            o[i + 4] += factor * float(pl.b[i]);
        }
        mp += BN;
        pp += size_t(BN) * 256u;
    }

#endif
    for (int i = 0; i < EPT; ++i) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef VF_SDPA_FP32_PARTIALS
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
#else
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
#endif
        o[i] = sum_exp == 0.f ? o[i] : (o[i] / sum_exp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0) {
        const size_t row = q_offset / 24u;
        const size_t head = q_offset % 24u;
        const size_t d = size_t(simd_gid) * 8u;
        const size_t qg_off = (row * 24u + head) * 512u + 256u + d;
        const Bf16x8 gl = *(const device Bf16x8*)(qg + qg_off);
        vec<bfloat16_t, 4> r0;
        vec<bfloat16_t, 4> r1;
        for (uint i = 0; i < 4u; ++i) {
            const bfloat16_t a0 = bfloat16_t(o[i]);
            const bfloat16_t g0 = gl.a[i];
            const auto sy0 = 1 / (1 + metal::precise::exp(metal::abs(g0)));
            const bfloat16_t s0 = static_cast<bfloat16_t>((g0 < bfloat16_t(0)) ? sy0 : 1 - sy0);
            r0[i] = static_cast<bfloat16_t>(a0 * s0);

            const bfloat16_t a1 = bfloat16_t(o[i + 4]);
            const bfloat16_t g1 = gl.b[i];
            const auto sy1 = 1 / (1 + metal::precise::exp(metal::abs(g1)));
            const bfloat16_t s1 = static_cast<bfloat16_t>((g1 < bfloat16_t(0)) ? sy1 : 1 - sy1);
            r1[i] = static_cast<bfloat16_t>(a1 * s1);
        }
        *(device Bf16x8*)(out + row * 6144u + head * 256u + d) = {r0, r1};
    }
)metal";

inline bool supports_kv(const Array& k, const Array& v, int past) {
    return k.dtype() == mx::bfloat16 && v.dtype() == mx::bfloat16 &&
           k.ndim() == 3 && v.ndim() == 3 &&
           k.shape(0) == kv_heads && k.shape(2) == head_dim &&
           v.shape(0) == kv_heads && v.shape(2) == head_dim &&
           past >= 0 && k.shape(1) >= past + 2 && v.shape(1) >= past + 2 &&
           k.strides()[2] == 1 && v.strides()[2] == 1 &&
           (k.strides()[0] % 8) == 0 && (k.strides()[1] % 8) == 0 &&
           (v.strides()[0] % 8) == 0 && (v.strides()[1] % 8) == 0;
}

inline bool supports_nax_kv(const Array& k, const Array& v, int past, int rows) {
    return k.dtype() == mx::bfloat16 && v.dtype() == mx::bfloat16 &&
           k.ndim() == 3 && v.ndim() == 3 &&
           k.shape(0) == kv_heads && k.shape(2) == head_dim &&
           v.shape(0) == kv_heads && v.shape(2) == head_dim &&
           past >= 0 && past <= INT32_MAX - rows &&
           k.shape(1) >= past + rows && v.shape(1) >= past + rows &&
           k.strides()[2] == 1 && v.strides()[2] == 1 &&
           k.strides()[0] > 0 && v.strides()[0] > 0 &&
           k.strides()[1] > 0 && v.strides()[1] > 0 &&
           k.strides()[1] <= INT32_MAX && v.strides()[1] <= INT32_MAX &&
           (k.strides()[0] % 8) == 0 && (k.strides()[1] % 8) == 0 &&
           (v.strides()[0] % 8) == 0 && (v.strides()[1] % 8) == 0;
}

inline Array launch_gated_nax(const Array& q, const Array& qg,
                              std::span<const Array* const> ks,
                              std::span<const Array* const> vs,
                              std::span<const int> pasts, int rows,
                              mx::StreamOrDevice stream = {}) {
    static const auto pass1 = vf::metal_kernel(
        "vf_qwen27_nax_sdpa_partials",
        {"queries", "k0", "v0", "k1", "v1", "k2", "v2", "k3", "v3", "params"},
        {"partials", "sums", "maxs"}, nax_partials_source, nax_header, false);
    static const auto pass2 = vf::metal_kernel(
        "vf_qwen27_nax_sdpa_reduce_gated",
        {"partials", "sums", "maxs", "qg", "params"},
        {"out"}, nax_reduce_source, kernel_header, false);

    const int width = static_cast<int>(ks.size());
    int max_len = 0;
    std::array<int32_t, 5> param_buf{};
    for (int s = 0; s < width; ++s) {
        param_buf[s] = static_cast<int32_t>(pasts[s]);
        max_len = std::max(max_len, pasts[s] + rows);
    }
    const int blocks = std::max(
        1, static_cast<int>((static_cast<int64_t>(max_len) + nax_block_k - 1) / nax_block_k));
    param_buf[4] = static_cast<int32_t>(blocks);
    const int total_rows = width * rows;
    const int total_q = total_rows * query_heads;

    auto q_c = mx::contiguous(q, false, stream);
    auto qg_c = mx::contiguous(qg, false, stream);
    auto params = Array(param_buf.data(), {5}, mx::int32);
    const Array& k0 = *ks[0];
    const Array& v0 = *vs[0];
    const Array& k1 = width > 1 ? *ks[1] : k0;
    const Array& v1 = width > 1 ? *vs[1] : v0;
    const Array& k2 = width > 2 ? *ks[2] : k0;
    const Array& v2 = width > 2 ? *vs[2] : v0;
    const Array& k3 = width > 3 ? *ks[3] : k0;
    const Array& v3 = width > 3 ? *vs[3] : v0;

    auto partial = pass1(
        {q_c, k0, v0, k1, v1, k2, v2, k3, v3, params},
        {{total_q, blocks, head_dim}, {total_q, blocks}, {total_q, blocks}},
        {mx::bfloat16, mx::float32, mx::float32},
        {32 * blocks, 4, width * kv_heads * ((rows * gqa_factor + 15) / 16)}, {32, 4, 1},
        {{"ROWS", rows}, {"LANES", width}, {"BLOCK_K", nax_block_k}},
        std::nullopt, false, stream);
    const std::array<int32_t, 2> rparam_buf{blocks, 0};
    const Array rparams(rparam_buf.data(), {2}, mx::int32);
    return pass2(
        {partial[0], partial[1], partial[2], qg_c, rparams},
        {{total_rows, query_width}}, {mx::bfloat16},
        {1024 * total_q, 1, 1}, {1024, 1, 1},
        {}, std::nullopt, false, stream)[0];
}

inline std::optional<Array> attend_gated_nax_batch(const Array& q, const Array& qg,
                                                   std::span<const Array* const> ks,
                                                   std::span<const Array* const> vs,
                                                   std::span<const int> pasts, int rows) {
    const int width = static_cast<int>(ks.size());
    if ((rows < 1 || rows > 8) || width < 1 || width > max_lanes ||
        static_cast<int>(vs.size()) != width || static_cast<int>(pasts.size()) != width) {
        return std::nullopt;
    }
    const int total_rows = width * rows;
    if (q.dtype() != mx::bfloat16 || qg.dtype() != mx::bfloat16 ||
        q.shape() != mx::Shape{total_rows, query_heads, head_dim} ||
        qg.shape() != mx::Shape{total_rows, 2 * query_width} ||
        !nax_available()) {
        return std::nullopt;
    }
    for (int s = 0; s < width; ++s) {
        if (!ks[s] || !vs[s] || !supports_nax_kv(*ks[s], *vs[s], pasts[s], rows)) {
            return std::nullopt;
        }
    }
    if (total_rows >= 0 && static_cast<size_t>(total_rows) < nax_calls.size()) {
        ++nax_calls[static_cast<size_t>(total_rows)];
    }
    return launch_gated_nax(q, qg, ks, vs, pasts, rows);
}

inline Array launch_gated(const Array& q, const Array& qg,
                          std::span<const Array* const> ks,
                          std::span<const Array* const> vs,
                          std::span<const int> pasts,
                          int blocks, mx::StreamOrDevice stream = {}) {
    static const auto pass1 = vf::metal_kernel(
        "vf_qwen27_pair_sdpa_partials",
        {"queries", "k0", "v0", "k1", "v1", "k2", "v2", "k3", "v3", "params"},
        {"partials", "sums", "maxs"}, partials_source, kernel_header, false);
    static const auto pass2 = vf::metal_kernel(
        "vf_qwen27_pair_sdpa_reduce_gated",
        {"partials", "sums", "maxs", "qg"},
        {"out"}, reduce_gated_source, kernel_header, true);

    const int width = static_cast<int>(ks.size());
    const int total_rows = 2 * width;
    const int total_q = total_rows * query_heads;

    std::array<int32_t, max_lanes> past_buf{};
    for (int s = 0; s < width; ++s) {
        past_buf[s] = static_cast<int32_t>(pasts[s]);
    }
    auto q_c = mx::contiguous(q, false, stream);
    auto qg_c = mx::contiguous(qg, false, stream);
    auto params = Array(past_buf.data(), {max_lanes}, mx::int32);

    const Array& k0 = *ks[0];
    const Array& v0 = *vs[0];
    const Array& k1 = width > 1 ? *ks[1] : k0;
    const Array& v1 = width > 1 ? *vs[1] : v0;
    const Array& k2 = width > 2 ? *ks[2] : k0;
    const Array& v2 = width > 2 ? *vs[2] : v0;
    const Array& k3 = width > 3 ? *ks[3] : k0;
    const Array& v3 = width > 3 ? *vs[3] : v0;

    auto partial = pass1(
        {q_c, k0, v0, k1, v1, k2, v2, k3, v3, params},
        {{total_q, blocks, head_dim}, {total_q, blocks}, {total_q, blocks}},
        {mx::bfloat16, mx::float32, mx::float32},
        {32 * blocks, gqa_factor, width * kv_heads}, {32, gqa_factor, 1},
        {{"BLOCKS", blocks}, {"LANES", width}}, std::nullopt, false, stream);

    return pass2(
        {partial[0], partial[1], partial[2], qg_c},
        {{total_rows, query_width}}, {mx::bfloat16},
        {1024 * total_q, 1, 1}, {1024, 1, 1},
        {{"BLOCKS", blocks}}, std::nullopt, false, stream)[0];
}

inline constexpr auto rows_partials_source = R"metal(
    const int block = int(threadgroup_position_in_grid.x);
    const int z = int(threadgroup_position_in_grid.z);
    constexpr int row_tiles = (ROWS + TILE_R - 1) / TILE_R;
    const int stream = z / (4 * row_tiles);
    const int kv_head = (z / row_tiles) % 4;
    const int first_row = (z % row_tiles) * TILE_R;
    const int active = min(TILE_R, ROWS - first_row);
    const int head = kv_head * 6 + int(simdgroup_index_in_threadgroup);
    const int lane = int(thread_index_in_simdgroup);
    const int col = lane * 8;
    const int past = int(params[stream]);
    const size_t first_q = size_t(stream * ROWS + first_row) * 24u + size_t(head);

    const device bfloat16_t* keys = k0;
    const device bfloat16_t* values = v0;
    auto ks = k0_strides;
    auto vs = v0_strides;
    if (LANES > 1 && stream == 1) {
        keys = k1; values = v1; ks = k1_strides; vs = v1_strides;
    } else if (LANES > 2 && stream == 2) {
        keys = k2; values = v2; ks = k2_strides; vs = v2_strides;
    } else if (LANES > 3 && stream == 3) {
        keys = k3; values = v3; ks = k3_strides; vs = v3_strides;
    }
    keys += size_t(kv_head) * size_t(ks[0]) + size_t(col);
    values += size_t(kv_head) * size_t(vs[0]) + size_t(col);

    // One packed query vector per row keeps the per-thread query footprint at 16 bytes per row.
    uint4 query_tile[TILE_R];
    float out_acc[TILE_R][8] = {};
    float maxima[TILE_R];
    float totals[TILE_R] = {};
    #pragma unroll
    for (int r = 0; r < TILE_R; ++r) {
        if (r < active) {
            const size_t q_offset = (first_q + size_t(r) * 24u) * 256u + size_t(col);
            query_tile[r] = *(const device uint4*)(queries + q_offset);
            maxima[r] = Limits<float>::finite_min;
        }
    }

    for (int slot = block; slot < past + first_row + active; slot += BLOCKS) {
        const Bf16x8 k = *(const device Bf16x8*)(keys + size_t(slot) * size_t(ks[1]));
        const Bf16x8 v = *(const device Bf16x8*)(values + size_t(slot) * size_t(vs[1]));
        const bfloat16_t k_values[8] = {k.a[0], k.a[1], k.a[2], k.a[3], k.b[0], k.b[1], k.b[2], k.b[3]};
        #pragma unroll
        for (int r = 0; r < TILE_R; ++r) {
            if (r < active && slot < past + first_row + r + 1) {
                const uint4 packed = query_tile[r];
                float score = 0.f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const auto q = as_type<vec<bfloat16_t, 2>>(packed[j]);
                    score += (0.0625f * float(q[0])) * float(k_values[2 * j]);
                    score += (0.0625f * float(q[1])) * float(k_values[2 * j + 1]);
                }
                score = simd_sum(score);
                const float next = max(maxima[r], score);
                const float keep = fast::exp(maxima[r] - next);
                const float add = fast::exp(score - next);
                maxima[r] = next;
                totals[r] = totals[r] * keep + add;
                for (int j = 0; j < 4; ++j) {
                    out_acc[r][j] = out_acc[r][j] * keep + add * float(v.a[j]);
                }
                for (int j = 0; j < 4; ++j) {
                    out_acc[r][j + 4] = out_acc[r][j + 4] * keep + add * float(v.b[j]);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < TILE_R; ++r) {
        if (r < active) {
            const size_t part = (first_q + size_t(r) * 24u) * size_t(BLOCKS) + size_t(block);
            if (lane == 0) {
                sums[part] = totals[r];
                maxs[part] = maxima[r];
            }
            auto dest = partials + part * 256u + size_t(col);
            *(device vec<PARTIAL_T, 4>*)dest =
                vec<PARTIAL_T, 4>(PARTIAL_T(out_acc[r][0]), PARTIAL_T(out_acc[r][1]),
                                  PARTIAL_T(out_acc[r][2]), PARTIAL_T(out_acc[r][3]));
            *(device vec<PARTIAL_T, 4>*)(dest + 4) =
                vec<PARTIAL_T, 4>(PARTIAL_T(out_acc[r][4]), PARTIAL_T(out_acc[r][5]),
                                  PARTIAL_T(out_acc[r][6]), PARTIAL_T(out_acc[r][7]));
        }
    }
)metal";

inline Array launch_gated_rows(const Array& q, const Array& qg,
                              std::span<const Array* const> ks, std::span<const Array* const> vs,
                              std::span<const int> pasts, int rows_per_lane, int blocks,
                              mx::StreamOrDevice stream = {}) {
    const bool single_pass = blocks == 32;
    // Four-row tiles leave room for more resident SIMD groups.
    const int tile = std::min(4, rows_per_lane);
    const int tiles = (rows_per_lane + tile - 1) / tile;
    if (rows_per_lane == 2 && !single_pass) {
        return launch_gated(q, qg, ks, vs, pasts, blocks, stream);
    }
    static const auto pass1 = vf::metal_kernel(
        "vf_qwen27_rows_sdpa_partials",
        {"queries", "k0", "v0", "k1", "v1", "k2", "v2", "k3", "v3", "params"},
        {"partials", "sums", "maxs"}, rows_partials_source, kernel_header, false);
    static const auto pass2 = vf::metal_kernel(
        "vf_qwen27_pair_sdpa_reduce_gated",
        {"partials", "sums", "maxs", "qg"},
        {"out"}, reduce_gated_source, kernel_header, true);

    static const auto pass2_fp32 = vf::metal_kernel(
        "vf_qwen27_rows_sdpa_reduce_gated_fp32",
        {"partials", "sums", "maxs", "qg"},
        {"out"}, reduce_gated_source, std::string(kernel_header) + "\n#define VF_SDPA_FP32_PARTIALS\n", true);

    const int width = static_cast<int>(ks.size());
    const int total_rows = width * rows_per_lane;
    const int total_q = total_rows * query_heads;
    std::array<int32_t, max_lanes> past_buf{};
    std::copy(pasts.begin(), pasts.end(), past_buf.begin());
    std::vector<Array> inputs{mx::contiguous(q, false, stream)};
    for (int n = 0; n < max_lanes; ++n) {
        const int index = n < width ? n : 0;
        inputs.push_back(*ks[index]);
        inputs.push_back(*vs[index]);
    }
    inputs.emplace_back(past_buf.data(), mx::Shape{max_lanes}, mx::int32);
    const auto partial_dtype = single_pass ? mx::float32 : mx::bfloat16;
    auto partial = pass1(
        inputs, {{total_q, blocks, head_dim}, {total_q, blocks}, {total_q, blocks}},
        {partial_dtype, mx::float32, mx::float32},
        {32 * blocks, gqa_factor, width * kv_heads * tiles}, {32, gqa_factor, 1},
        {{"BLOCKS", blocks}, {"LANES", width}, {"ROWS", rows_per_lane}, {"TILE_R", tile},
         {"PARTIAL_T", partial_dtype}}, std::nullopt, false, stream);

    const auto& reduce = single_pass ? pass2_fp32 : pass2;
    return reduce(
        {partial[0], partial[1], partial[2], mx::contiguous(qg, false, stream)},
        {{total_rows, query_width}}, {mx::bfloat16},
        {1024 * total_q, 1, 1}, {1024, 1, 1},
        {{"BLOCKS", blocks}}, std::nullopt, false, stream)[0];
}

inline bool rows_probe_case(int past, int rows, int blocks, mx::Stream stream, int width = 1) {
    uint32_t seed = 0x71323772u + static_cast<uint32_t>(past);
    const auto input = [&](const mx::Shape& shape, float scale) {
        return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale,
                                             mx::random::key(seed++), stream), mx::bfloat16, stream);
    };
    std::vector<Array> keys, values;
    std::vector<int> pasts;
    for (int lane = 0; lane < width; ++lane) {
        const int lane_past = past + 4 * lane;
        pasts.push_back(lane_past);
        keys.push_back(input({kv_heads, lane_past + rows, head_dim}, 1.f));
        values.push_back(input({kv_heads, lane_past + rows, head_dim}, 1.f));
    }
    const int total_rows = width * rows;
    auto q = input({total_rows, query_heads, head_dim}, 1.f);
    auto qg = input({total_rows, 2 * query_width}, 2.5f);
    std::vector<const Array*> ks, vs;
    std::vector<Array> attended;
    for (int lane = 0; lane < width; ++lane) {
        ks.push_back(&keys[lane]);
        vs.push_back(&values[lane]);
        for (int row = 0; row < rows; ++row) {
            const int end = pasts[lane] + row + 1;
            const int qr_index = lane * rows + row;
            auto qr = mx::slice(q, {qr_index, 0, 0}, {qr_index + 1, query_heads, head_dim}, stream);
            auto kr = mx::slice(keys[lane], {0, 0, 0}, {kv_heads, end, head_dim}, stream);
            auto vr = mx::slice(values[lane], {0, 0, 0}, {kv_heads, end, head_dim}, stream);
            auto out = mx::fast::scaled_dot_product_attention(
                mx::expand_dims(mx::transpose(qr, {1, 0, 2}, stream), 0, stream),
                mx::expand_dims(kr, 0, stream), mx::expand_dims(vr, 0, stream),
                1.f / 16.f, -1, "", {}, {}, false, stream);
            attended.push_back(mx::transpose(mx::squeeze(out, 0, stream), {1, 0, 2}, stream));
        }
    }
    auto actual = launch_gated_rows(q, qg, ks, vs, pasts, rows, blocks, stream);
    auto gate = mx::slice(mx::reshape(qg, {total_rows, query_heads, 2 * head_dim}, stream),
                         {0, 0, head_dim}, {total_rows, query_heads, 2 * head_dim}, stream);
    auto expected = mx::reshape(mx::concatenate(std::move(attended), 0, stream) *
                                mx::sigmoid(gate, stream), {total_rows, query_width}, stream);
    return mx::array_equal(mx::view(actual, mx::uint16, stream),
                          mx::view(expected, mx::uint16, stream), stream).item<bool>();
}

inline bool available() {
    if (!env_enabled() || mx::default_device() != mx::Device::gpu ||
        std::getenv("MLX_SDPA_BLOCKS")) {
        return false;
    }
    static const bool passed = [] {
        try {
            const auto stream = vf::new_stream(mx::Device::gpu);
            const mx::StreamContext context(stream);
            const int threshold = rows_two_pass_threshold(gpu_arch_tail());
            const int short_past = std::min(1024, threshold - 8);
            return rows_probe_case(short_past, 2, 32, stream) &&
                   rows_probe_case(short_past, 2, 32, stream, 2) &&
                   rows_probe_case(threshold, 2, stock_plan_blocks(threshold + 1), stream) &&
                   rows_probe_case(threshold, 2, stock_plan_blocks(threshold + 1), stream, 2);
        } catch (...) {
            return false;
        }
    }();
    return passed;
}

inline std::optional<Array> attend_gated_batch(const Array& q, const Array& qg,
                                               std::span<const Array* const> ks,
                                               std::span<const Array* const> vs,
                                               std::span<const int> pasts) {
    const auto& context = vf::precision::current();
    if (context.phase == vf::precision::Phase::decode &&
        context.has(vf::precision::c_verify_nax_sdpa)) {
        if (auto fused = attend_gated_nax_batch(q, qg, ks, vs, pasts, 2)) {
            return fused;
        }
    }
    const int width = static_cast<int>(ks.size());
    if (width < 1 || width > max_lanes ||
        static_cast<int>(vs.size()) != width || static_cast<int>(pasts.size()) != width) {
        return std::nullopt;
    }
    const int total_rows = 2 * width;
    if (q.dtype() != mx::bfloat16 || qg.dtype() != mx::bfloat16 ||
        q.shape() != mx::Shape{total_rows, query_heads, head_dim} ||
        qg.shape() != mx::Shape{total_rows, 2 * query_width} ||
        !available()) {
        return std::nullopt;
    }
    const int blocks = shared_plan_blocks(pasts[0]);
    if (blocks < 32) {
        return std::nullopt;
    }
    for (int s = 0; s < width; ++s) {
        if (!ks[s] || !vs[s] || !supports_kv(*ks[s], *vs[s], pasts[s]) ||
            shared_plan_blocks(pasts[s]) != blocks) {
            return std::nullopt;
        }
    }
    ++counts.calls;
    if (width > 1) {
        ++counts.batch_calls;
    }
    counts.lanes += static_cast<uint64_t>(width);
    return launch_gated_rows(q, qg, ks, vs, pasts, 2, blocks);
}

inline bool rows_available() {
    static std::atomic<bool> done{false};
    static bool passed = false;
    if (done.load(std::memory_order_acquire)) {
        return passed;
    }
    static std::mutex mutex;
    const std::lock_guard lock(mutex);
    if (!done.load(std::memory_order_relaxed)) {
        try {
            const auto probe_stream = vf::new_stream(mx::Device::gpu);
            const mx::StreamContext context(probe_stream);
            const int threshold = rows_two_pass_threshold(gpu_arch_tail());
            // Stop the boundary block one row before the partition plan changes.
            passed = rows_probe_case(64, 5, 32, probe_stream) &&
                     rows_probe_case(threshold - 8, 7, 32, probe_stream) &&
                     rows_probe_case(threshold, 8, stock_plan_blocks(threshold + 1), probe_stream);
        } catch (...) {
            passed = false;
        }
        done.store(true, std::memory_order_release);
    }
    return passed;
}

inline std::optional<Array> attend_gated_rows_batch(
    const Array& q, const Array& qg, std::span<const Array* const> ks,
    std::span<const Array* const> vs, std::span<const int> pasts, int rows_per_lane) {
    const int width = static_cast<int>(ks.size());
    if (rows_per_lane < 2 || rows_per_lane > 8 || width < 1 || width > max_lanes ||
        ks.size() != vs.size() || ks.size() != pasts.size()) {
        return std::nullopt;
    }
    const auto& context = precision::current();
    if (context.phase == precision::Phase::decode && context.has(precision::c_verify_nax_sdpa)) {
        if (auto fused = attend_gated_nax_batch(q, qg, ks, vs, pasts, rows_per_lane)) {
            return fused;
        }
    }
    const int total_rows = width * rows_per_lane;
    if (q.dtype() != mx::bfloat16 || qg.dtype() != mx::bfloat16 ||
        q.shape() != mx::Shape{total_rows, query_heads, head_dim} ||
        qg.shape() != mx::Shape{total_rows, 2 * query_width} || !env_enabled() ||
        mx::default_device() != mx::Device::gpu || std::getenv("MLX_SDPA_BLOCKS")) {
        return std::nullopt;
    }
    if (pasts[0] < 0 || pasts[0] > INT32_MAX - rows_per_lane) {
        return std::nullopt;
    }
    const int blocks = stock_plan_blocks(pasts[0] + 1);
    for (int n = 0; n < width; ++n) {
        const int past = pasts[n];
        if (past < 0 || past > INT32_MAX - rows_per_lane || !ks[n] || !vs[n] ||
            !supports_kv(*ks[n], *vs[n], past + rows_per_lane - 2) ||
            stock_plan_blocks(past + 1) != blocks || stock_plan_blocks(past + rows_per_lane) != blocks) {
            return std::nullopt;
        }
    }
    if (!rows_available()) {
        return std::nullopt;
    }
    ++counts.calls;
    counts.batch_calls += width > 1;
    counts.lanes += static_cast<uint64_t>(width);
    return launch_gated_rows(q, qg, ks, vs, pasts, rows_per_lane, blocks);
}

inline std::optional<Array> attend_gated(const Array& q, const Array& qg,
                                         const Array& k, const Array& v, int past) {
    const std::array<const Array*, 1> ks{&k};
    const std::array<const Array*, 1> vs{&v};
    const std::array<int, 1> pasts{past};
    return attend_gated_batch(q, qg, ks, vs, pasts);
}

} // namespace vf::qwen27_pair_sdpa
