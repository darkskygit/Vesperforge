#pragma once

// Decode-only sealed-page rotated 4-bit KV kernels for Inkling-2 (gs = 128).
// Uses normalized Walsh-Hadamard rotation H_128 with symmetric 4-bit quantization
// (zero-point 8, FP16 per-head scale). Provides:
// - 1-SG 0-barrier page sealing, chunk coalescing, chunk slicing, and streaming dequant
// - 1-SG 0-barrier SIMT decode pass 1 (M <= 6 or non-NAX fallback)
// - 2-SG Metal 4 NAX decode pass 1 (M > 6, BK = 32, < 16 KiB TG SRAM)
// - Unsealed BF16 pass 1 over non-contiguous pages (Page 0 plus tail pages)
// - Fused pass 2 merge with inline 1-SG inverse H_128
// - Batched multi-lane SIMT decode for W = 1..4

#include "metal_kernel.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vf::inkling2 {

namespace mx = mlx::core;
using Array = mx::array;

inline constexpr int kRot4HeadDim = 128;
inline constexpr int kRot4QuantWordsPerHead = 16;
inline constexpr int kRot4WordsPerHeadRow = 33;  // 16 K + 16 V + 0.5 K scale + 0.5 V scale
inline constexpr int kRot4BytesPerHeadRow = 132; // 64 B K + 64 B V + 2 B K scale + 2 B V scale
inline constexpr int kRot4SealBatchPages = 8;
inline constexpr int kRot4SuperChunkPages = 32;
inline constexpr int kRot4MaxBindChunks = 16;
inline constexpr int kRot4DecodeSplitRows = 256;
inline constexpr int kRot4MaxUnsealedPages = 4;
inline constexpr int kRot4MaxBatchUnsealedPages = 10;

// Thread-local counters for rotated 4-bit KV telemetry.
inline thread_local uint64_t rot4_decode_simt_calls = 0;
inline thread_local uint64_t rot4_decode_nax_calls = 0;
inline thread_local uint64_t rot4_seal_pages = 0;
inline thread_local uint64_t rot4_prefill_dequant_pages = 0;
inline thread_local bool rot4_nax_enabled = true;

struct ScopedRot4Nax {
    bool prev;
    explicit ScopedRot4Nax(bool enabled) : prev(rot4_nax_enabled) { rot4_nax_enabled = enabled; }
    ~ScopedRot4Nax() { rot4_nax_enabled = prev; }
    ScopedRot4Nax(const ScopedRot4Nax&) = delete;
    ScopedRot4Nax& operator=(const ScopedRot4Nax&) = delete;
};

namespace rot4_detail {

inline constexpr char kRot4CommonHeader[] = R"metal(
inline float4 rot4_load_bf16_quad(const device bfloat16_t* p) {
    const ushort4 raw = *reinterpret_cast<const device ushort4*>(p);
    return float4(float(as_type<bfloat>(raw.x)),
                  float(as_type<bfloat>(raw.y)),
                  float(as_type<bfloat>(raw.z)),
                  float(as_type<bfloat>(raw.w)));
}

inline void rot4_store_bf16_quad(device bfloat16_t* p, float4 v) {
    const ushort4 raw = ushort4(as_type<ushort>(bfloat(v.x)),
                                as_type<ushort>(bfloat(v.y)),
                                as_type<ushort>(bfloat(v.z)),
                                as_type<ushort>(bfloat(v.w)));
    *reinterpret_cast<device ushort4*>(p) = raw;
}

inline float4 rot4_wht_128(float4 v, uint lid) {
    float4 t;
    t.x = v.x + v.y;
    t.y = v.x - v.y;
    t.z = v.z + v.w;
    t.w = v.z - v.w;
    v.x = t.x + t.z;
    v.z = t.x - t.z;
    v.y = t.y + t.w;
    v.w = t.y - t.w;
    #pragma unroll
    for (uint s = 0; s < 5; ++s) {
        const ushort mask = ushort(1u << s);
        const float4 other = simd_shuffle_xor(v, mask);
        const bool hi = (lid & uint(mask)) != 0u;
        v = hi ? (other - v) : (v + other);
    }
    return v * rsqrt(128.0f);
}

inline float4 rot4_unpack_quad(uint word, uint lid) {
    const uint nibs = (lid & 1u) != 0u ? (word >> 16) : (word & 0xFFFFu);
    return float4(float(int(nibs & 0xFu) - 8),
                  float(int((nibs >> 4) & 0xFu) - 8),
                  float(int((nibs >> 8) & 0xFu) - 8),
                  float(int((nibs >> 12) & 0xFu) - 8));
}

inline void rot4_quant_store_vec(float4 v, uint lid, device uint* q_dst, device half* s_dst) {
    const float4 r = rot4_wht_128(v, lid);
    const float local_amax = max(max(abs(r.x), abs(r.y)), max(abs(r.z), abs(r.w)));
    const float amax = simd_max(local_amax);
    const half s_h = isfinite(amax) ? half(min(amax * (1.0f / 7.0f), 65504.0f)) : half(NAN);
    const float s_f = float(s_h);
    const float inv_s = (isfinite(s_f) && s_f > 0.0f) ? (1.0f / s_f) : 0.0f;
    const uint q0 = uint(clamp(int(rint(r.x * inv_s)), -7, 7) + 8);
    const uint q1 = uint(clamp(int(rint(r.y * inv_s)), -7, 7) + 8);
    const uint q2 = uint(clamp(int(rint(r.z * inv_s)), -7, 7) + 8);
    const uint q3 = uint(clamp(int(rint(r.w * inv_s)), -7, 7) + 8);
    const uint u16 = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12);
    const uint partner = simd_shuffle_xor(u16, ushort(1));
    if ((lid & 1u) == 0u) {
        q_dst[lid >> 1] = u16 | (partner << 16);
    }
    if (lid == 0u) {
        *s_dst = s_h;
    }
}
)metal";

inline std::string make_chunk_select_code(int count, const char* prefix, const char* ptr_name,
                                          const char* idx_expr) {
    std::string code = "const device uint* " + std::string(ptr_name) + " = " + prefix + "0;\n";
    code += "switch (" + std::string(idx_expr) + ") {\n";
    for (int i = 0; i < count; ++i) {
        code += "    case " + std::to_string(i) + ": " + ptr_name + " = " + prefix + std::to_string(i) + "; break;\n";
    }
    code += "    default: break;\n}\n";
    return code;
}

inline std::string make_kv_pair_select_code(int count, const char* k_ptr, const char* v_ptr,
                                            const char* idx_expr) {
    std::string code = "const device bfloat16_t* " + std::string(k_ptr) + " = k0;\n";
    code += "const device bfloat16_t* " + std::string(v_ptr) + " = v0;\n";
    code += "switch (" + std::string(idx_expr) + ") {\n";
    for (int i = 0; i < count; ++i) {
        code += "    case " + std::to_string(i) + ": " + k_ptr + " = k" + std::to_string(i) + "; " +
                v_ptr + " = v" + std::to_string(i) + "; break;\n";
    }
    code += "    default: break;\n}\n";
    return code;
}

inline size_t chunk_blob_words(int cap_rows, int num_kv_heads) {
    if (cap_rows <= 0 || num_kv_heads <= 0 || ((cap_rows * num_kv_heads) & 1) != 0) {
        throw std::invalid_argument("invalid rot4 chunk dimensions");
    }
    return static_cast<size_t>(cap_rows) * static_cast<size_t>(num_kv_heads) * kRot4WordsPerHeadRow;
}

inline mx::fast::CustomKernelFunction make_seal_pages_kernel() {
    std::vector<std::string> inputs;
    inputs.reserve(kRot4SealBatchPages * 2 + 1);
    for (int i = 0; i < kRot4SealBatchPages; ++i) {
        inputs.push_back("k" + std::to_string(i));
        inputs.push_back("v" + std::to_string(i));
    }
    inputs.push_back("params");
    std::string body = R"metal(
        const int num_pages = params[0];
        const int page_rows = params[1];
        const int num_kv_heads = params[2];
        const int total_rows = num_pages * page_rows;

        const uint lid = thread_index_in_simdgroup;
        const int kv_h = int(threadgroup_position_in_grid.x);
        const int row = int(threadgroup_position_in_grid.y);
        if (kv_h >= num_kv_heads || row >= total_rows) return;

        const int p_idx = row / page_rows;
        const int p_row = row - p_idx * page_rows;
    )metal";
    body += make_kv_pair_select_code(kRot4SealBatchPages, "kp", "vp", "p_idx");
    body += R"metal(
        const size_t src_off = (size_t(p_row) * num_kv_heads + kv_h) * 128u + lid * 4u;
        const float4 k_vec = rot4_load_bf16_quad(kp + src_off);
        const float4 v_vec = rot4_load_bf16_quad(vp + src_off);

        const size_t total_heads = size_t(total_rows) * num_kv_heads;
        const size_t head_idx = size_t(row) * num_kv_heads + kv_h;
        device uint* k_q = blob;
        device uint* v_q = blob + total_heads * 16u;
        device half* k_s = reinterpret_cast<device half*>(blob + total_heads * 32u);
        device half* v_s = k_s + total_heads;

        rot4_quant_store_vec(k_vec, lid, k_q + head_idx * 16u, k_s + head_idx);
        rot4_quant_store_vec(v_vec, lid, v_q + head_idx * 16u, v_s + head_idx);
    )metal";
    return vf::metal_kernel(
        "vf_inkling2_rot4_seal_pages", inputs, {"blob"}, body, kRot4CommonHeader, true);
}

inline mx::fast::CustomKernelFunction make_coalesce_chunks_kernel() {
    std::vector<std::string> inputs;
    inputs.reserve(kRot4SealBatchPages + 1);
    for (int i = 0; i < kRot4SealBatchPages; ++i) {
        inputs.push_back("c" + std::to_string(i));
    }
    inputs.push_back("params");
    // params: [num_chunks, num_kv_heads, total_rows,
    //          row_start[0..7], chunk_rows[0..7]]
    std::string body = R"metal(
        const int num_chunks = params[0];
        const int num_kv_heads = params[1];
        const int total_rows = params[2];

        const uint lid = thread_index_in_simdgroup;
        const int kv_h = int(threadgroup_position_in_grid.x);
        const int row = int(threadgroup_position_in_grid.y);
        if (kv_h >= num_kv_heads || row >= total_rows) return;

        int c_idx = 0;
        int local_row = row;
        int src_cap = params[3 + 8];
        for (int c = 0; c < num_chunks; ++c) {
            const int r0 = params[3 + c];
            const int rc = params[3 + 8 + c];
            if (row >= r0 && row < r0 + rc) {
                c_idx = c;
                local_row = row - r0;
                src_cap = rc;
                break;
            }
        }
    )metal";
    body += make_chunk_select_code(kRot4SealBatchPages, "c", "src_blob", "c_idx");
    body += R"metal(
        const size_t src_total_heads = size_t(src_cap) * num_kv_heads;
        const size_t dst_total_heads = size_t(total_rows) * num_kv_heads;
        const size_t src_head = size_t(local_row) * num_kv_heads + kv_h;
        const size_t dst_head = size_t(row) * num_kv_heads + kv_h;

        if (lid < 16u) {
            blob[dst_head * 16u + lid] = src_blob[src_head * 16u + lid];
            blob[dst_total_heads * 16u + dst_head * 16u + lid] =
                src_blob[src_total_heads * 16u + src_head * 16u + lid];
        }
        if (lid == 0u) {
            const device half* src_ks = reinterpret_cast<const device half*>(src_blob + src_total_heads * 32u);
            const device half* src_vs = src_ks + src_total_heads;
            device half* dst_ks = reinterpret_cast<device half*>(blob + dst_total_heads * 32u);
            device half* dst_vs = dst_ks + dst_total_heads;
            dst_ks[dst_head] = src_ks[src_head];
            dst_vs[dst_head] = src_vs[src_head];
        }
    )metal";
    return vf::metal_kernel(
        "vf_inkling2_rot4_coalesce_chunks", inputs, {"blob"}, body, "", true);
}

inline mx::fast::CustomKernelFunction make_slice_chunk_kernel() {
    return vf::metal_kernel(
        "vf_inkling2_rot4_slice_chunk", {"src_blob", "params"}, {"blob"},
        R"metal(
        const int src_cap = params[0];
        const int dst_cap = params[1];
        const int num_kv_heads = params[2];
        const int row_offset = params[3];

        const uint lid = thread_index_in_simdgroup;
        const int kv_h = int(threadgroup_position_in_grid.x);
        const int row = int(threadgroup_position_in_grid.y);
        if (kv_h >= num_kv_heads || row >= dst_cap) return;

        const size_t src_total_heads = size_t(src_cap) * num_kv_heads;
        const size_t dst_total_heads = size_t(dst_cap) * num_kv_heads;
        const size_t src_head = size_t(row_offset + row) * num_kv_heads + kv_h;
        const size_t dst_head = size_t(row) * num_kv_heads + kv_h;

        if (lid < 16u) {
            blob[dst_head * 16u + lid] = src_blob[src_head * 16u + lid];
            blob[dst_total_heads * 16u + dst_head * 16u + lid] =
                src_blob[src_total_heads * 16u + src_head * 16u + lid];
        }
        if (lid == 0u) {
            const device half* src_ks = reinterpret_cast<const device half*>(src_blob + src_total_heads * 32u);
            const device half* src_vs = src_ks + src_total_heads;
            device half* dst_ks = reinterpret_cast<device half*>(blob + dst_total_heads * 32u);
            device half* dst_vs = dst_ks + dst_total_heads;
            dst_ks[dst_head] = src_ks[src_head];
            dst_vs[dst_head] = src_vs[src_head];
        }
        )metal",
        "", true);
}

inline mx::fast::CustomKernelFunction make_dequant_page_kernel() {
    return vf::metal_kernel(
        "vf_inkling2_rot4_dequant_page", {"blob", "params"}, {"k_out", "v_out"},
        R"metal(
        const int chunk_cap_rows = params[0];
        const int row_offset = params[1];
        const int page_rows = params[2];
        const int num_kv_heads = params[3];

        const uint lid = thread_index_in_simdgroup;
        const int kv_h = int(threadgroup_position_in_grid.x);
        const int row = int(threadgroup_position_in_grid.y);
        if (kv_h >= num_kv_heads || row >= page_rows) return;

        const size_t total_heads = size_t(chunk_cap_rows) * num_kv_heads;
        const size_t head_idx = size_t(row_offset + row) * num_kv_heads + kv_h;
        const device uint* k_q = blob + head_idx * 16u;
        const device uint* v_q = blob + total_heads * 16u + head_idx * 16u;
        const device half* k_s = reinterpret_cast<const device half*>(blob + total_heads * 32u);
        const device half* v_s = k_s + total_heads;

        const float ks = float(k_s[head_idx]);
        const float vs = float(v_s[head_idx]);
        const float4 k_vec = rot4_wht_128(rot4_unpack_quad(k_q[lid >> 1], lid) * ks, lid);
        const float4 v_vec = rot4_wht_128(rot4_unpack_quad(v_q[lid >> 1], lid) * vs, lid);

        const size_t dst_off = (size_t(row) * num_kv_heads + kv_h) * 128u + lid * 4u;
        rot4_store_bf16_quad(k_out + dst_off, k_vec);
        rot4_store_bf16_quad(v_out + dst_off, v_vec);
        )metal",
        kRot4CommonHeader, true);
}

// Kernel A: 1-SG 0-barrier SIMT register-dequant pass 1 over up to 16 bound Rot4Chunks.
// Template Q_PER_SG = 1 (general, including t_len == 1 and fallback t_len >= 3) or 2 (t_len == 2).
inline mx::fast::CustomKernelFunction make_decode_rot4_simt_p1_kernel() {
    std::vector<std::string> inputs{"q"};
    inputs.reserve(kRot4MaxBindChunks + 2);
    for (int i = 0; i < kRot4MaxBindChunks; ++i) {
        inputs.push_back("c" + std::to_string(i));
    }
    inputs.push_back("params");
    // params: [t_len, num_q_heads, num_kv_heads, num_chunks, total_splits, split_rows,
    //          chunk_row_start[16], chunk_cap_rows[16], chunk_valid_rows[16]]
    std::string body = R"metal(
        const int t_len = params[0];
        const int num_q_heads = params[1];
        const int num_kv_heads = params[2];
        const int num_chunks = params[3];
        const int total_splits = params[4];
        const int split_rows = params[5];

        const uint lid = thread_index_in_simdgroup;
        const int split_id = int(threadgroup_position_in_grid.x);
        const int kv_h = int(threadgroup_position_in_grid.y);
        const int q_block = int(threadgroup_position_in_grid.z);
        const int q_base = q_block * Q_PER_SG;
        if (split_id >= total_splits || kv_h >= num_kv_heads || q_base >= t_len) return;

        const int global_row = split_id * split_rows;
        int c_idx = -1;
        int local_row = 0;
        int chunk_cap = 0;
        int valid_in_split = 0;
        for (int c = 0; c < num_chunks; ++c) {
            const int r0 = params[6 + c];
            const int valid = params[6 + 32 + c];
            if (global_row >= r0 && global_row < r0 + valid) {
                c_idx = c;
                local_row = global_row - r0;
                chunk_cap = params[6 + 16 + c];
                valid_in_split = min(split_rows, valid - local_row);
                break;
            }
        }
        if (c_idx < 0 || valid_in_split <= 0) return;
    )metal";
    body += make_chunk_select_code(kRot4MaxBindChunks, "c", "blob", "c_idx");
    body += R"metal(
        constexpr int M_LOCAL = Q_PER_SG * GQA_RATIO;
        const float inv_sqrt_d = rsqrt(128.0f);
        float4 q4[M_LOCAL];
        float m_run[M_LOCAL];
        float l_run[M_LOCAL];
        float4 acc4[M_LOCAL];

        #pragma unroll
        for (int qt = 0; qt < Q_PER_SG; ++qt) {
            const int qi = q_base + qt;
            #pragma unroll
            for (int g = 0; g < GQA_RATIO; ++g) {
                const int m = qt * GQA_RATIO + g;
                m_run[m] = -INFINITY;
                l_run[m] = 0.0f;
                acc4[m] = float4(0.0f);
                if (qi < t_len) {
                    const int h_q = kv_h * GQA_RATIO + g;
                    const size_t q_off = (size_t(qi) * num_q_heads + h_q) * 128u + lid * 4u;
                    q4[m] = rot4_wht_128(rot4_load_bf16_quad(q + q_off), lid) * inv_sqrt_d;
                } else {
                    q4[m] = float4(0.0f);
                }
            }
        }

        const size_t total_heads = size_t(chunk_cap) * num_kv_heads;
        const device uint* k_q_base = blob;
        const device uint* v_q_base = blob + total_heads * 16u;
        const device half* k_s_base = reinterpret_cast<const device half*>(blob + total_heads * 32u);
        const device half* v_s_base = k_s_base + total_heads;
        const uint word_lane = lid >> 1;

        for (int r = 0; r < valid_in_split; ++r) {
            const size_t head_idx = size_t(local_row + r) * num_kv_heads + kv_h;
            const uint kw = k_q_base[head_idx * 16u + word_lane];
            const uint vw = v_q_base[head_idx * 16u + word_lane];
            const float ks = float(k_s_base[head_idx]);
            const float vs = float(v_s_base[head_idx]);
            const float4 k4 = rot4_unpack_quad(kw, lid);
            const float4 v4 = rot4_unpack_quad(vw, lid);

            #pragma unroll
            for (int qt = 0; qt < Q_PER_SG; ++qt) {
                const int qi = q_base + qt;
                if (qi >= t_len) continue;
                #pragma unroll
                for (int g = 0; g < GQA_RATIO; ++g) {
                    const int m = qt * GQA_RATIO + g;
                    const float score = simd_sum(dot(q4[m], k4)) * ks;
                    const float next = max(m_run[m], score);
                    const float alpha = (l_run[m] > 0.0f) ? exp(m_run[m] - next) : 0.0f;
                    const float weight = exp(score - next);
                    l_run[m] = l_run[m] * alpha + weight;
                    acc4[m] = acc4[m] * alpha + (weight * vs) * v4;
                    m_run[m] = next;
                }
            }
        }

        const size_t split_stride = size_t(t_len) * num_q_heads;
        #pragma unroll
        for (int qt = 0; qt < Q_PER_SG; ++qt) {
            const int qi = q_base + qt;
            if (qi >= t_len) continue;
            #pragma unroll
            for (int g = 0; g < GQA_RATIO; ++g) {
                const int m = qt * GQA_RATIO + g;
                const int h_q = kv_h * GQA_RATIO + g;
                const size_t idx = size_t(split_id) * split_stride + size_t(qi) * num_q_heads + h_q;
                if (lid == 0u) {
                    m_part[idx] = m_run[m];
                    l_part[idx] = l_run[m];
                }
                device float* dst = acc_part + idx * 128u + lid * 4u;
                dst[0] = acc4[m].x;
                dst[1] = acc4[m].y;
                dst[2] = acc4[m].z;
                dst[3] = acc4[m].w;
            }
        }
    )metal";
    return vf::metal_kernel(
        "vf_inkling2_decode_rot4_simt_p1", inputs, {"m_part", "l_part", "acc_part"},
        body, kRot4CommonHeader, true);
}

// Kernel B: 2-SG Metal 4 NAX pass 1 for M > 6 (t_len in 3..8, M in 9..24).
// Uses 8,320 B TG SRAM (< 16 KiB), BK = 32 always, 1-pass NAX matmul2d(16, 32, 64),
// zero Split-D, zero dynamic INT8 P*V, exact GQA KV sharing across both SGs.
inline constexpr char kRot4NaxHeader[] = R"metal(
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;
)metal";

inline mx::fast::CustomKernelFunction make_decode_rot4_nax_p1_kernel() {
    std::vector<std::string> inputs{"q"};
    inputs.reserve(kRot4MaxBindChunks + 2);
    for (int i = 0; i < kRot4MaxBindChunks; ++i) {
        inputs.push_back("c" + std::to_string(i));
    }
    inputs.push_back("params");
    std::string header = std::string(kRot4NaxHeader) + kRot4CommonHeader;
    std::string body = R"metal(
#if __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        using Extents = metal::dextents<int32_t, 2>;
        using Strides = metal::array<int32_t, 2>;
        using ShBf = metal::tensor<threadgroup bfloat, Extents, metal::tensor_inline>;
        using ShFloat = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;

        constexpr int H = 16;
        constexpr int BK = 32;
        constexpr int BD = 64;
        constexpr auto accumulate = matmul2d_descriptor::mode::multiply_accumulate;
        constexpr auto qk_desc = matmul2d_descriptor(H, BK, BD, false, true, false, accumulate);
        constexpr auto pv_desc = matmul2d_descriptor(H, BD, BK, false, false, false, accumulate);
        matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
        matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

        const int t_len = params[0];
        const int num_q_heads = params[1];
        const int num_kv_heads = params[2];
        const int num_chunks = params[3];
        const int total_splits = params[4];
        const int split_rows = params[5];
        const int active_rows = t_len * GQA_RATIO;

        const int split_id = int(threadgroup_position_in_grid.x);
        const int kv_h = int(threadgroup_position_in_grid.y);
        if (split_id >= total_splits || kv_h >= num_kv_heads) return;

        const int sg = int(simdgroup_index_in_threadgroup);
        const uint lid = thread_index_in_simdgroup;

        const int global_row = split_id * split_rows;
        int c_idx = -1;
        int local_row = 0;
        int chunk_cap = 0;
        int valid_in_split = 0;
        for (int c = 0; c < num_chunks; ++c) {
            const int r0 = params[6 + c];
            const int valid = params[6 + 32 + c];
            if (global_row >= r0 && global_row < r0 + valid) {
                c_idx = c;
                local_row = global_row - r0;
                chunk_cap = params[6 + 16 + c];
                valid_in_split = min(split_rows, valid - local_row);
                break;
            }
        }
        if (c_idx < 0 || valid_in_split <= 0) return;
    )metal";
    body += make_chunk_select_code(kRot4MaxBindChunks, "c", "blob", "c_idx");
    body += R"metal(
        // Shared 8,192 B staging union: rotated Q at startup, K tile, softmax scratch, V tile.
        union StageUnion {
            bfloat kv[BK][128];
            struct {
                float scores[2][H][BK];
                bfloat prob[2][H][BK];
            } sm;
        };
        alignas(16) threadgroup StageUnion stage;
        threadgroup float alpha_sh[2][H];

        // 1. Cooperatively rotate Q rows [0..active_rows) and zero-pad [active_rows..32).
        const float inv_sqrt_d = rsqrt(128.0f);
        for (int r = sg; r < 32; r += 2) {
            float4 qr = float4(0.0f);
            if (r < active_rows) {
                const int qi = r / GQA_RATIO;
                const int g = r - qi * GQA_RATIO;
                const int h_q = kv_h * GQA_RATIO + g;
                const size_t q_off = (size_t(qi) * num_q_heads + h_q) * 128u + lid * 4u;
                qr = rot4_wht_128(rot4_load_bf16_quad(q + q_off), lid) * inv_sqrt_d;
            }
            *(threadgroup bfloat4*)(&stage.kv[r][lid * 4u]) = bfloat4(qr);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load each SG's 16 query rows into two [16, 64] cooperative tensors (d=0..63, 64..127).
        auto q0_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto q1_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        const int sg_row_base = sg * H;
        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < q0_ct.get_capacity(); ++e) {
            if (q0_ct.is_valid_element(e)) {
                const auto xy = q0_ct.get_multidimensional_index(e);
                q0_ct[e] = stage.kv[sg_row_base + int(xy[1])][int(xy[0])];
                q1_ct[e] = stage.kv[sg_row_base + int(xy[1])][64 + int(xy[0])];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto s_acc = qk_op.template get_destination_cooperative_tensor<ShBf, ShBf, float>();
        auto o0_acc = pv_op.template get_destination_cooperative_tensor<ShBf, ShBf, float>();
        auto o1_acc = pv_op.template get_destination_cooperative_tensor<ShBf, ShBf, float>();
        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < o0_acc.get_capacity(); ++e) {
            o0_acc[e] = 0.0f;
            o1_acc[e] = 0.0f;
        }

        const size_t total_heads = size_t(chunk_cap) * num_kv_heads;
        const device uint* k_q_base = blob;
        const device uint* v_q_base = blob + total_heads * 16u;
        const device half* k_s_base = reinterpret_cast<const device half*>(blob + total_heads * 32u);
        const device half* v_s_base = k_s_base + total_heads;
        const uint word_lane = lid >> 1;

        // Softmax ownership: 2 lanes per row (row = lid & 15, col_half = (lid >> 4) * 16).
        const int sm_row = int(lid & 15u);
        const int sm_col_base = int((lid >> 4) * 16u);
        const int global_sm_row = sg_row_base + sm_row;
        const bool sm_row_active = global_sm_row < active_rows;
        float m_row = -INFINITY;
        float l_row = 0.0f;

        ShBf kv0_view(&stage.kv[0][0], Extents(BD, BK), Strides{1, 128});
        ShBf kv1_view(&stage.kv[0][64], Extents(BD, BK), Strides{1, 128});
        ShFloat own_scores(&stage.sm.scores[sg][0][0], Extents(BK, H), Strides{1, BK});

        for (int tile = 0; tile < valid_in_split; tile += BK) {
            // 2. Cooperatively dequantize 32 K rows into stage.kv[32][128].
            for (int r = sg * 16; r < sg * 16 + 16; ++r) {
                const size_t head_idx = size_t(local_row + tile + r) * num_kv_heads + kv_h;
                const uint kw = k_q_base[head_idx * 16u + word_lane];
                const float ks = float(k_s_base[head_idx]);
                const float4 k4 = rot4_unpack_quad(kw, lid) * ks;
                *(threadgroup bfloat4*)(&stage.kv[r][lid * 4u]) = bfloat4(k4);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 3. 1-pass QK^T in FP32 across d=0..63 and d=64..127.
            #pragma clang loop unroll(full)
            for (uint16_t e = 0; e < s_acc.get_capacity(); ++e) s_acc[e] = 0.0f;
            qk_op.run(q0_ct, kv0_view, s_acc);
            qk_op.run(q1_ct, kv1_view, s_acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 4. Online softmax inside the reused union buffer.
            s_acc.store(own_scores);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float local_max = -INFINITY;
            float s_vals[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float s = sm_row_active ? stage.sm.scores[sg][sm_row][sm_col_base + j] : -INFINITY;
                s_vals[j] = s;
                local_max = (isnan(local_max) || isnan(s)) ? NAN : max(local_max, s);
            }
            const float peer_max = simd_shuffle_xor(local_max, ushort(16));
            const float tile_max = (isnan(local_max) || isnan(peer_max)) ? NAN : max(local_max, peer_max);
            const float next = (isnan(m_row) || isnan(tile_max)) ? NAN : max(m_row, tile_max);
            const float keep = isnan(next) ? NAN : (isfinite(next) ? exp(m_row - next) : 1.0f);
            if (sm_col_base == 0) {
                alpha_sh[sg][sm_row] = keep;
            }
            m_row = next;

            float local_sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float w = !sm_row_active
                    ? 0.0f
                    : ((isnan(s_vals[j]) || isnan(m_row))
                           ? NAN
                           : (isfinite(m_row) ? exp(s_vals[j] - m_row) : 0.0f));
                local_sum += w;
                stage.sm.prob[sg][sm_row][sm_col_base + j] = bfloat(w);
            }
            const float mass = local_sum + simd_shuffle_xor(local_sum, ushort(16));
            l_row = l_row * keep + mass;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            auto p_ct = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            #pragma clang loop unroll(full)
            for (uint16_t e = 0; e < p_ct.get_capacity(); ++e) {
                if (p_ct.is_valid_element(e)) {
                    const auto xy = p_ct.get_multidimensional_index(e);
                    p_ct[e] = stage.sm.prob[sg][int(xy[1])][int(xy[0])];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 5. Cooperatively dequantize 32 V rows into stage.kv[32][128].
            for (int r = sg * 16; r < sg * 16 + 16; ++r) {
                const size_t head_idx = size_t(local_row + tile + r) * num_kv_heads + kv_h;
                const uint vw = v_q_base[head_idx * 16u + word_lane];
                const float vs = float(v_s_base[head_idx]);
                const float4 v4 = rot4_unpack_quad(vw, lid) * vs;
                *(threadgroup bfloat4*)(&stage.kv[r][lid * 4u]) = bfloat4(v4);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 6. Rescale FP32 accumulators and run PV across d=0..63 and d=64..127.
            #pragma clang loop unroll(full)
            for (uint16_t e = 0; e < o0_acc.get_capacity(); ++e) {
                if (o0_acc.is_valid_element(e)) {
                    const float a = alpha_sh[sg][int(o0_acc.get_multidimensional_index(e)[1])];
                    o0_acc[e] *= a;
                    o1_acc[e] *= a;
                }
            }
            pv_op.run(p_ct, kv0_view, o0_acc);
            pv_op.run(p_ct, kv1_view, o1_acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const size_t split_stride = size_t(t_len) * num_q_heads;
        if (sm_col_base == 0 && sm_row_active) {
            const int qi = global_sm_row / GQA_RATIO;
            const int g = global_sm_row - qi * GQA_RATIO;
            const int h_q = kv_h * GQA_RATIO + g;
            const size_t idx = size_t(split_id) * split_stride + size_t(qi) * num_q_heads + h_q;
            m_part[idx] = m_row;
            l_part[idx] = l_row;
        }
        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < o0_acc.get_capacity(); ++e) {
            if (o0_acc.is_valid_element(e)) {
                const auto xy = o0_acc.get_multidimensional_index(e);
                const int row = sg_row_base + int(xy[1]);
                if (row < active_rows) {
                    const int qi = row / GQA_RATIO;
                    const int g = row - qi * GQA_RATIO;
                    const int h_q = kv_h * GQA_RATIO + g;
                    const size_t idx = size_t(split_id) * split_stride + size_t(qi) * num_q_heads + h_q;
                    acc_part[idx * 128u + int(xy[0])] = o0_acc[e];
                    acc_part[idx * 128u + 64 + int(xy[0])] = o1_acc[e];
                }
            }
        }
#endif
    )metal";
    return vf::metal_kernel(
        "vf_inkling2_decode_rot4_nax_p1", inputs, {"m_part", "l_part", "acc_part"},
        body, header, true);
}

// Dispatch 2: BF16 Split-K pass 1 over up to 4 non-contiguous unsealed BF16 pages
// (Page 0 plus 1 to 2 active tail pages), matching exact relative bias and causal clip.
inline mx::fast::CustomKernelFunction make_bf16_unsealed_p1_kernel() {
    std::vector<std::string> inputs{"q", "r", "rel_proj_t"};
    for (int i = 0; i < kRot4MaxUnsealedPages; ++i) {
        inputs.push_back("k" + std::to_string(i));
        inputs.push_back("v" + std::to_string(i));
    }
    inputs.push_back("params");
    // params: [t_len, num_q_heads, num_kv_heads, start_pos, rel_extent, num_pages, total_splits,
    //          page_start[4], page_valid[4], page_split_start[4], page_splits[4]]
    std::string body = R"metal(
        const int t_len = params[0];
        const int num_q_heads = params[1];
        const int num_kv_heads = params[2];
        const int start_pos = params[3];
        const int rel_extent = params[4];
        const int num_pages = params[5];
        const int total_splits = params[6];

        const uint lid = thread_index_in_simdgroup;
        const int split_id = int(threadgroup_position_in_grid.x);
        const int kv_h = int(threadgroup_position_in_grid.y);
        const int qi = int(threadgroup_position_in_grid.z);
        if (split_id >= total_splits || kv_h >= num_kv_heads || qi >= t_len) return;

        int p_idx = -1;
        int page_start = 0;
        int page_valid = 0;
        int local_split = 0;
        for (int p = 0; p < num_pages; ++p) {
            const int s0 = params[7 + 8 + p];
            const int sc = params[7 + 12 + p];
            if (split_id >= s0 && split_id < s0 + sc) {
                p_idx = p;
                page_start = params[7 + p];
                page_valid = params[7 + 4 + p];
                local_split = split_id - s0;
                break;
            }
        }
        if (p_idx < 0) return;
    )metal";
    body += make_kv_pair_select_code(kRot4MaxUnsealedPages, "kp", "vp", "p_idx");
    body += R"metal(
        const int p_q = start_pos + qi;
        const int row_lo = local_split * 256;
        const int row_hi = min(min(row_lo + 256, page_valid), p_q - page_start + 1);

        const float scale = rsqrt(128.0f);
        float4 q4[GQA_RATIO];
        float rq[GQA_RATIO];
        float m_run[GQA_RATIO];
        float l_run[GQA_RATIO];
        float4 acc4[GQA_RATIO];

        #pragma unroll
        for (int g = 0; g < GQA_RATIO; ++g) {
            const int h_q = kv_h * GQA_RATIO + g;
            const size_t qh = size_t(qi) * num_q_heads + h_q;
            q4[g] = rot4_load_bf16_quad(q + qh * 128u + lid * 4u);
            rq[g] = (int(lid) < D_REL) ? float(r[qh * D_REL + lid]) : 0.0f;
            m_run[g] = -INFINITY;
            l_run[g] = 0.0f;
            acc4[g] = float4(0.0f);
        }

        const size_t row_stride = size_t(num_kv_heads) * 128u;
        const size_t head_off = size_t(kv_h) * 128u + lid * 4u;
        for (int row = row_lo; row < row_hi; ++row) {
            const size_t off = size_t(row) * row_stride + head_off;
            const float4 k_vec = rot4_load_bf16_quad(kp + off);
            const float4 v_vec = rot4_load_bf16_quad(vp + off);
            const int dist = p_q - (page_start + row);
            const bool has_rel = (dist >= 0 && dist < rel_extent);
            const float rp = (has_rel && int(lid) < D_REL)
                ? float(rel_proj_t[size_t(dist) * D_REL + lid])
                : 0.0f;
            #pragma unroll
            for (int g = 0; g < GQA_RATIO; ++g) {
                float score = simd_sum(dot(q4[g], k_vec)) * scale;
                if (has_rel) {
                    score += simd_sum(rq[g] * rp);
                }
                const float next = max(m_run[g], score);
                const float alpha = (l_run[g] > 0.0f) ? exp(m_run[g] - next) : 0.0f;
                const float weight = exp(score - next);
                l_run[g] = l_run[g] * alpha + weight;
                acc4[g] = acc4[g] * alpha + weight * v_vec;
                m_run[g] = next;
            }
        }

        const size_t split_stride = size_t(t_len) * num_q_heads;
        #pragma unroll
        for (int g = 0; g < GQA_RATIO; ++g) {
            const int h_q = kv_h * GQA_RATIO + g;
            const size_t idx = size_t(split_id) * split_stride + size_t(qi) * num_q_heads + h_q;
            if (lid == 0u) {
                m_part[idx] = m_run[g];
                l_part[idx] = l_run[g];
            }
            device float* dst = acc_part + idx * 128u + lid * 4u;
            dst[0] = acc4[g].x;
            dst[1] = acc4[g].y;
            dst[2] = acc4[g].z;
            dst[3] = acc4[g].w;
        }
    )metal";
    return vf::metal_kernel(
        "vf_inkling2_decode_bf16_unsealed_p1", inputs, {"m_part", "l_part", "acc_part"},
        body, kRot4CommonHeader, true);
}

// Dispatch 3: Fused Pass 2 merge with inline 1-SG inverse H_128.
// Reduces rot4 splits in rotated space, applies one inverse H_128, then merges with sink
// and unsealed BF16 splits in FP32 and writes BF16 output.
inline mx::fast::CustomKernelFunction make_decode_rot4_merge_p2_kernel() {
    return vf::metal_kernel(
        "vf_inkling2_decode_rot4_merge_p2",
        {"m_rot4", "l_rot4", "acc_rot4", "m_bf16", "l_bf16", "acc_bf16", "sink", "params"},
        {"out_bf16"},
        R"metal(
        const int rot4_splits = params[0];
        const int bf16_splits = params[1];
        const int t_len = params[2];
        const int num_q_heads = params[3];

        const uint lid = thread_index_in_simdgroup;
        const int h_q = int(threadgroup_position_in_grid.y);
        const int qi = int(threadgroup_position_in_grid.z);
        if (qi >= t_len || h_q >= num_q_heads) return;

        const size_t split_stride = size_t(t_len) * num_q_heads;
        const size_t qh_idx = size_t(qi) * num_q_heads + h_q;

        // 1. Reduce rot4 splits in rotated space.
        float m_r = -INFINITY;
        float l_r = 0.0f;
        float4 acc_r = float4(0.0f);
        for (int s = 0; s < rot4_splits; ++s) {
            const size_t idx = size_t(s) * split_stride + qh_idx;
            const float ls = l_rot4[idx];
            if (ls <= 0.0f) continue;
            const float ms = m_rot4[idx];
            const float m_new = (isnan(m_r) || isnan(ms)) ? NAN : max(m_r, ms);
            const float a0 = !(l_r <= 0.0f) ? exp(m_r - m_new) : 0.0f;
            const float a1 = exp(ms - m_new);
            l_r = l_r * a0 + ls * a1;
            const size_t base = idx * 128u + lid * 4u;
            const float4 av = float4(acc_rot4[base + 0], acc_rot4[base + 1],
                                     acc_rot4[base + 2], acc_rot4[base + 3]);
            acc_r = acc_r * a0 + av * a1;
            m_r = m_new;
        }

        // 2. Initialize from sink and merge unrotated rot4 accumulator (one inverse H_128).
        float m_run = float(sink[qh_idx]);
        float l_run = 1.0f;
        float4 acc_run = float4(0.0f);
        if (!(l_r <= 0.0f)) {
            const float4 unrot = rot4_wht_128(acc_r, lid);
            const float m_new = (isnan(m_run) || isnan(m_r)) ? NAN : max(m_run, m_r);
            const float a0 = exp(m_run - m_new);
            const float a1 = exp(m_r - m_new);
            l_run = l_run * a0 + l_r * a1;
            acc_run = acc_run * a0 + unrot * a1;
            m_run = m_new;
        }

        // 3. Merge unsealed BF16 splits in ascending order.
        for (int s = 0; s < bf16_splits; ++s) {
            const size_t idx = size_t(s) * split_stride + qh_idx;
            const float ls = l_bf16[idx];
            if (ls <= 0.0f) continue;
            const float ms = m_bf16[idx];
            const float m_new = (isnan(m_run) || isnan(ms)) ? NAN : max(m_run, ms);
            const float a0 = !(l_run <= 0.0f) ? exp(m_run - m_new) : 0.0f;
            const float a1 = exp(ms - m_new);
            l_run = l_run * a0 + ls * a1;
            const size_t base = idx * 128u + lid * 4u;
            const float4 av = float4(acc_bf16[base + 0], acc_bf16[base + 1],
                                     acc_bf16[base + 2], acc_bf16[base + 3]);
            acc_run = acc_run * a0 + av * a1;
            m_run = m_new;
        }

        const float inv_l = !(l_run <= 0.0f) ? (1.0f / l_run) : 0.0f;
        rot4_store_bf16_quad(out_bf16 + qh_idx * 128u + lid * 4u, acc_run * inv_l);
        )metal",
        kRot4CommonHeader, true);
}

// Batched W=1..4 single-token SIMT rot4 pass 1 (total chunks across lanes <= 16).
inline mx::fast::CustomKernelFunction make_decode_rot4_batch_simt_p1_kernel() {
    std::vector<std::string> inputs{"q"};
    inputs.reserve(kRot4MaxBindChunks + 2);
    for (int i = 0; i < kRot4MaxBindChunks; ++i) {
        inputs.push_back("c" + std::to_string(i));
    }
    inputs.push_back("params");
    // params: [batch, num_q_heads, num_kv_heads, max_splits, split_rows,
    //          lane_chunk_begin[4], lane_chunk_count[4],
    //          chunk_row_start[16], chunk_cap_rows[16], chunk_valid_rows[16]]
    std::string body = R"metal(
        const int batch = params[0];
        const int num_q_heads = params[1];
        const int num_kv_heads = params[2];
        const int max_splits = params[3];
        const int split_rows = params[4];

        const uint lid = thread_index_in_simdgroup;
        const int split_id = int(threadgroup_position_in_grid.x);
        const int kv_h = int(threadgroup_position_in_grid.y);
        const int lane = int(threadgroup_position_in_grid.z);
        if (split_id >= max_splits || kv_h >= num_kv_heads || lane >= batch) return;

        const int c_begin = params[5 + lane];
        const int c_count = params[5 + 4 + lane];
        const int global_row = split_id * split_rows;
        int c_idx = -1;
        int local_row = 0;
        int chunk_cap = 0;
        int valid_in_split = 0;
        for (int i = 0; i < c_count; ++i) {
            const int c = c_begin + i;
            const int r0 = params[13 + c];
            const int valid = params[13 + 32 + c];
            if (global_row >= r0 && global_row < r0 + valid) {
                c_idx = c;
                local_row = global_row - r0;
                chunk_cap = params[13 + 16 + c];
                valid_in_split = min(split_rows, valid - local_row);
                break;
            }
        }

        const size_t split_stride = size_t(batch) * num_q_heads;
        if (c_idx < 0 || valid_in_split <= 0) {
            #pragma unroll
            for (int g = 0; g < GQA_RATIO; ++g) {
                const int h_q = kv_h * GQA_RATIO + g;
                const size_t idx = size_t(split_id) * split_stride + size_t(lane) * num_q_heads + h_q;
                if (lid == 0u) {
                    m_part[idx] = -INFINITY;
                    l_part[idx] = 0.0f;
                }
                device float* dst = acc_part + idx * 128u + lid * 4u;
                dst[0] = 0.0f;
                dst[1] = 0.0f;
                dst[2] = 0.0f;
                dst[3] = 0.0f;
            }
            return;
        }
    )metal";
    body += make_chunk_select_code(kRot4MaxBindChunks, "c", "blob", "c_idx");
    body += R"metal(
        const float inv_sqrt_d = rsqrt(128.0f);
        float4 q4[GQA_RATIO];
        float m_run[GQA_RATIO];
        float l_run[GQA_RATIO];
        float4 acc4[GQA_RATIO];
        #pragma unroll
        for (int g = 0; g < GQA_RATIO; ++g) {
            const int h_q = kv_h * GQA_RATIO + g;
            const size_t q_off = (size_t(lane) * num_q_heads + h_q) * 128u + lid * 4u;
            q4[g] = rot4_wht_128(rot4_load_bf16_quad(q + q_off), lid) * inv_sqrt_d;
            m_run[g] = -INFINITY;
            l_run[g] = 0.0f;
            acc4[g] = float4(0.0f);
        }

        const size_t total_heads = size_t(chunk_cap) * num_kv_heads;
        const device uint* k_q_base = blob;
        const device uint* v_q_base = blob + total_heads * 16u;
        const device half* k_s_base = reinterpret_cast<const device half*>(blob + total_heads * 32u);
        const device half* v_s_base = k_s_base + total_heads;
        const uint word_lane = lid >> 1;

        for (int r = 0; r < valid_in_split; ++r) {
            const size_t head_idx = size_t(local_row + r) * num_kv_heads + kv_h;
            const uint kw = k_q_base[head_idx * 16u + word_lane];
            const uint vw = v_q_base[head_idx * 16u + word_lane];
            const float ks = float(k_s_base[head_idx]);
            const float vs = float(v_s_base[head_idx]);
            const float4 k4 = rot4_unpack_quad(kw, lid);
            const float4 v4 = rot4_unpack_quad(vw, lid);
            #pragma unroll
            for (int g = 0; g < GQA_RATIO; ++g) {
                const float score = simd_sum(dot(q4[g], k4)) * ks;
                const float next = max(m_run[g], score);
                const float alpha = (l_run[g] > 0.0f) ? exp(m_run[g] - next) : 0.0f;
                const float weight = exp(score - next);
                l_run[g] = l_run[g] * alpha + weight;
                acc4[g] = acc4[g] * alpha + (weight * vs) * v4;
                m_run[g] = next;
            }
        }

        #pragma unroll
        for (int g = 0; g < GQA_RATIO; ++g) {
            const int h_q = kv_h * GQA_RATIO + g;
            const size_t idx = size_t(split_id) * split_stride + size_t(lane) * num_q_heads + h_q;
            if (lid == 0u) {
                m_part[idx] = m_run[g];
                l_part[idx] = l_run[g];
            }
            device float* dst = acc_part + idx * 128u + lid * 4u;
            dst[0] = acc4[g].x;
            dst[1] = acc4[g].y;
            dst[2] = acc4[g].z;
            dst[3] = acc4[g].w;
        }
    )metal";
    return vf::metal_kernel(
        "vf_inkling2_decode_rot4_batch_simt_p1", inputs, {"m_part", "l_part", "acc_part"},
        body, kRot4CommonHeader, true);
}

// Batched W=1..4 single-token BF16 pass 1 over up to 10 unsealed BF16 pages across lanes.
inline mx::fast::CustomKernelFunction make_bf16_unsealed_batch_p1_kernel() {
    std::vector<std::string> inputs{"q", "r", "rel_proj_t"};
    for (int i = 0; i < kRot4MaxBatchUnsealedPages; ++i) {
        inputs.push_back("k" + std::to_string(i));
        inputs.push_back("v" + std::to_string(i));
    }
    inputs.push_back("params");
    // params: [batch, num_q_heads, num_kv_heads, rel_extent, max_splits,
    //          lane_start_pos[4], lane_page_begin[4], lane_page_count[4],
    //          page_start[10], page_valid[10], page_split_start[10], page_splits[10]]
    std::string body = R"metal(
        const int batch = params[0];
        const int num_q_heads = params[1];
        const int num_kv_heads = params[2];
        const int rel_extent = params[3];
        const int max_splits = params[4];

        const uint lid = thread_index_in_simdgroup;
        const int split_id = int(threadgroup_position_in_grid.x);
        const int kv_h = int(threadgroup_position_in_grid.y);
        const int lane = int(threadgroup_position_in_grid.z);
        if (split_id >= max_splits || kv_h >= num_kv_heads || lane >= batch) return;

        const int p_q = params[5 + lane];
        const int p_begin = params[9 + lane];
        const int p_count = params[13 + lane];

        int p_idx = -1;
        int page_start = 0;
        int page_valid = 0;
        int local_split = 0;
        for (int i = 0; i < p_count; ++i) {
            const int p = p_begin + i;
            const int s0 = params[17 + 20 + p];
            const int sc = params[17 + 30 + p];
            if (split_id >= s0 && split_id < s0 + sc) {
                p_idx = p;
                page_start = params[17 + p];
                page_valid = params[17 + 10 + p];
                local_split = split_id - s0;
                break;
            }
        }

        const size_t split_stride = size_t(batch) * num_q_heads;
        if (p_idx < 0) {
            #pragma unroll
            for (int g = 0; g < GQA_RATIO; ++g) {
                const int h_q = kv_h * GQA_RATIO + g;
                const size_t idx = size_t(split_id) * split_stride + size_t(lane) * num_q_heads + h_q;
                if (lid == 0u) {
                    m_part[idx] = -INFINITY;
                    l_part[idx] = 0.0f;
                }
                device float* dst = acc_part + idx * 128u + lid * 4u;
                dst[0] = 0.0f;
                dst[1] = 0.0f;
                dst[2] = 0.0f;
                dst[3] = 0.0f;
            }
            return;
        }
    )metal";
    body += make_kv_pair_select_code(kRot4MaxBatchUnsealedPages, "kp", "vp", "p_idx");
    body += R"metal(
        const int row_lo = local_split * 256;
        const int row_hi = min(min(row_lo + 256, page_valid), p_q - page_start + 1);

        const float scale = rsqrt(128.0f);
        float4 q4[GQA_RATIO];
        float rq[GQA_RATIO];
        float m_run[GQA_RATIO];
        float l_run[GQA_RATIO];
        float4 acc4[GQA_RATIO];
        #pragma unroll
        for (int g = 0; g < GQA_RATIO; ++g) {
            const int h_q = kv_h * GQA_RATIO + g;
            const size_t qh = size_t(lane) * num_q_heads + h_q;
            q4[g] = rot4_load_bf16_quad(q + qh * 128u + lid * 4u);
            rq[g] = (int(lid) < D_REL) ? float(r[qh * D_REL + lid]) : 0.0f;
            m_run[g] = -INFINITY;
            l_run[g] = 0.0f;
            acc4[g] = float4(0.0f);
        }

        const size_t row_stride = size_t(num_kv_heads) * 128u;
        const size_t head_off = size_t(kv_h) * 128u + lid * 4u;
        for (int row = row_lo; row < row_hi; ++row) {
            const size_t off = size_t(row) * row_stride + head_off;
            const float4 k_vec = rot4_load_bf16_quad(kp + off);
            const float4 v_vec = rot4_load_bf16_quad(vp + off);
            const int dist = p_q - (page_start + row);
            const bool has_rel = (dist >= 0 && dist < rel_extent);
            const float rp = (has_rel && int(lid) < D_REL)
                ? float(rel_proj_t[size_t(dist) * D_REL + lid])
                : 0.0f;
            #pragma unroll
            for (int g = 0; g < GQA_RATIO; ++g) {
                float score = simd_sum(dot(q4[g], k_vec)) * scale;
                if (has_rel) {
                    score += simd_sum(rq[g] * rp);
                }
                const float next = max(m_run[g], score);
                const float alpha = (l_run[g] > 0.0f) ? exp(m_run[g] - next) : 0.0f;
                const float weight = exp(score - next);
                l_run[g] = l_run[g] * alpha + weight;
                acc4[g] = acc4[g] * alpha + weight * v_vec;
                m_run[g] = next;
            }
        }

        #pragma unroll
        for (int g = 0; g < GQA_RATIO; ++g) {
            const int h_q = kv_h * GQA_RATIO + g;
            const size_t idx = size_t(split_id) * split_stride + size_t(lane) * num_q_heads + h_q;
            if (lid == 0u) {
                m_part[idx] = m_run[g];
                l_part[idx] = l_run[g];
            }
            device float* dst = acc_part + idx * 128u + lid * 4u;
            dst[0] = acc4[g].x;
            dst[1] = acc4[g].y;
            dst[2] = acc4[g].z;
            dst[3] = acc4[g].w;
        }
    )metal";
    return vf::metal_kernel(
        "vf_inkling2_decode_bf16_unsealed_batch_p1", inputs, {"m_part", "l_part", "acc_part"},
        body, kRot4CommonHeader, true);
}

}  // namespace rot4_detail

// Seal 1..8 consecutive BF16 pages into one contiguous uint32 Rot4Chunk blob.
inline Array seal_pages_rot4_metal(std::span<const Array> k_pages, std::span<const Array> v_pages,
                                   int page_rows, int num_kv_heads, int head_dim) {
    const int num_pages = static_cast<int>(k_pages.size());
    if (num_pages < 1 || num_pages > kRot4SealBatchPages ||
        static_cast<int>(v_pages.size()) != num_pages ||
        head_dim != kRot4HeadDim || page_rows <= 0 || num_kv_heads <= 0) {
        throw std::invalid_argument("invalid arguments for rot4 page sealing");
    }
    static const auto kernel = rot4_detail::make_seal_pages_kernel();
    const int total_rows = num_pages * page_rows;
    const size_t out_words = rot4_detail::chunk_blob_words(total_rows, num_kv_heads);

    std::vector<Array> args;
    args.reserve(kRot4SealBatchPages * 2 + 1);
    for (int i = 0; i < kRot4SealBatchPages; ++i) {
        const size_t src = static_cast<size_t>(i < num_pages ? i : 0);
        args.push_back(k_pages[src]);
        args.push_back(v_pages[src]);
    }
    const int32_t params[] = {num_pages, page_rows, num_kv_heads};
    args.emplace_back(params, mx::Shape{3}, mx::int32);

    rot4_seal_pages += static_cast<uint64_t>(num_pages);
    return kernel(
        args, {mx::Shape{static_cast<int>(out_words)}}, {mx::uint32},
        {32 * num_kv_heads, total_rows, 1}, {32, 1, 1}, {},
        std::nullopt, false, {})[0];
}

// Coalesce 2..8 existing Rot4Chunk blobs into one contiguous Rot4Chunk blob.
inline Array coalesce_rot4_chunks_metal(std::span<const Array> blobs, std::span<const int> cap_rows,
                                        int num_kv_heads) {
    const int num_chunks = static_cast<int>(blobs.size());
    if (num_chunks < 2 || num_chunks > kRot4SealBatchPages ||
        static_cast<int>(cap_rows.size()) != num_chunks || num_kv_heads <= 0) {
        throw std::invalid_argument("invalid arguments for rot4 chunk coalescing");
    }
    static const auto kernel = rot4_detail::make_coalesce_chunks_kernel();
    std::array<int32_t, 3 + 2 * kRot4SealBatchPages> params{};
    int total_rows = 0;
    for (int i = 0; i < num_chunks; ++i) {
        params[3 + i] = total_rows;
        params[3 + kRot4SealBatchPages + i] = cap_rows[static_cast<size_t>(i)];
        total_rows += cap_rows[static_cast<size_t>(i)];
    }
    params[0] = num_chunks;
    params[1] = num_kv_heads;
    params[2] = total_rows;

    const size_t out_words = rot4_detail::chunk_blob_words(total_rows, num_kv_heads);
    std::vector<Array> args;
    args.reserve(kRot4SealBatchPages + 1);
    for (int i = 0; i < kRot4SealBatchPages; ++i) {
        args.push_back(blobs[static_cast<size_t>(i < num_chunks ? i : 0)]);
    }
    args.emplace_back(params.data(), mx::Shape{static_cast<int>(params.size())}, mx::int32);

    return kernel(
        args, {mx::Shape{static_cast<int>(out_words)}}, {mx::uint32},
        {32 * num_kv_heads, total_rows, 1}, {32, 1, 1}, {},
        std::nullopt, false, {})[0];
}

// Extract a row range [row_offset, row_offset + keep_rows) from a Rot4Chunk blob.
inline Array slice_rot4_chunk_metal(const Array& src_blob, int src_cap_rows, int row_offset,
                                    int keep_rows, int num_kv_heads) {
    if (src_cap_rows <= 0 || keep_rows <= 0 || row_offset < 0 ||
        row_offset + keep_rows > src_cap_rows || num_kv_heads <= 0) {
        throw std::invalid_argument("invalid arguments for rot4 chunk slicing");
    }
    static const auto kernel = rot4_detail::make_slice_chunk_kernel();
    const size_t out_words = rot4_detail::chunk_blob_words(keep_rows, num_kv_heads);
    const int32_t params[] = {src_cap_rows, keep_rows, num_kv_heads, row_offset};
    return kernel(
        {src_blob, Array(params, mx::Shape{4}, mx::int32)},
        {mx::Shape{static_cast<int>(out_words)}}, {mx::uint32},
        {32 * num_kv_heads, keep_rows, 1}, {32, 1, 1}, {},
        std::nullopt, false, {})[0];
}

// Stream-dequantize one sealed rot4 page back into BF16 [page_rows, num_kv_heads, 128] K and V.
inline std::pair<Array, Array> dequant_page_rot4_to_bf16_metal(
    const Array& chunk_blob, int chunk_cap_rows, int page_offset,
    int page_rows, int num_kv_heads, int head_dim) {
    if (head_dim != kRot4HeadDim || chunk_cap_rows <= 0 || page_rows <= 0 ||
        page_offset < 0 || (page_offset + 1) * page_rows > chunk_cap_rows || num_kv_heads <= 0) {
        throw std::invalid_argument("invalid arguments for rot4 page dequant");
    }
    static const auto kernel = rot4_detail::make_dequant_page_kernel();
    const int32_t params[] = {chunk_cap_rows, page_offset * page_rows, page_rows, num_kv_heads};
    const mx::Shape out_sh{page_rows, num_kv_heads, head_dim};
    auto outs = kernel(
        {chunk_blob, Array(params, mx::Shape{4}, mx::int32)},
        {out_sh, out_sh}, {mx::bfloat16, mx::bfloat16},
        {32 * num_kv_heads, page_rows, 1}, {32, 1, 1}, {},
        std::nullopt, false, {});
    return {std::move(outs[0]), std::move(outs[1])};
}

// Kernel A launch: 1-SG SIMT rot4 pass 1 over up to 16 bound chunks.
inline std::vector<Array> rot4_decode_simt_pass1(
    const Array& q, std::span<const Array> chunk_blobs,
    std::span<const int> chunk_cap_rows, std::span<const int> chunk_valid_rows,
    int num_kv_heads, int gqa_ratio, int split_rows = kRot4DecodeSplitRows) {
    const int num_chunks = static_cast<int>(chunk_blobs.size());
    const int t_len = q.shape(0);
    const int num_q_heads = q.shape(1);
    if (num_chunks < 1 || num_chunks > kRot4MaxBindChunks ||
        static_cast<int>(chunk_cap_rows.size()) != num_chunks ||
        static_cast<int>(chunk_valid_rows.size()) != num_chunks ||
        t_len < 1 || t_len > 8 || q.shape(2) != kRot4HeadDim || split_rows <= 0) {
        throw std::invalid_argument("invalid rot4 SIMT decode pass 1 arguments");
    }
    static const auto kernel = rot4_detail::make_decode_rot4_simt_p1_kernel();
    std::array<int32_t, 6 + 3 * kRot4MaxBindChunks> params{};
    int total_rows = 0;
    for (int i = 0; i < num_chunks; ++i) {
        params[6 + i] = total_rows;
        params[6 + kRot4MaxBindChunks + i] = chunk_cap_rows[static_cast<size_t>(i)];
        params[6 + 2 * kRot4MaxBindChunks + i] = chunk_valid_rows[static_cast<size_t>(i)];
        total_rows += chunk_valid_rows[static_cast<size_t>(i)];
    }
    const int total_splits = (total_rows + split_rows - 1) / split_rows;
    params[0] = t_len;
    params[1] = num_q_heads;
    params[2] = num_kv_heads;
    params[3] = num_chunks;
    params[4] = total_splits;
    params[5] = split_rows;

    std::vector<Array> args;
    args.reserve(kRot4MaxBindChunks + 2);
    args.push_back(q);
    for (int i = 0; i < kRot4MaxBindChunks; ++i) {
        args.push_back(chunk_blobs[static_cast<size_t>(i < num_chunks ? i : 0)]);
    }
    args.emplace_back(params.data(), mx::Shape{static_cast<int>(params.size())}, mx::int32);

    const int q_per_sg = (t_len == 2) ? 2 : 1;
    const int q_blocks = (t_len + q_per_sg - 1) / q_per_sg;
    const mx::Shape ml_sh{total_splits, t_len, num_q_heads};
    ++rot4_decode_simt_calls;
    return kernel(
        args, {ml_sh, ml_sh, {total_splits, t_len, num_q_heads, kRot4HeadDim}},
        {mx::float32, mx::float32, mx::float32},
        {total_splits * 32, num_kv_heads, q_blocks}, {32, 1, 1},
        {{"GQA_RATIO", gqa_ratio}, {"Q_PER_SG", q_per_sg}},
        std::nullopt, false, {});
}

// Kernel B launch: 2-SG Metal 4 NAX rot4 pass 1 for M > 6 (t_len in 3..8).
inline std::vector<Array> rot4_decode_nax_pass1(
    const Array& q, std::span<const Array> chunk_blobs,
    std::span<const int> chunk_cap_rows, std::span<const int> chunk_valid_rows,
    int num_kv_heads, int gqa_ratio, int split_rows = kRot4DecodeSplitRows) {
    const int num_chunks = static_cast<int>(chunk_blobs.size());
    const int t_len = q.shape(0);
    const int num_q_heads = q.shape(1);
    if (num_chunks < 1 || num_chunks > kRot4MaxBindChunks ||
        static_cast<int>(chunk_cap_rows.size()) != num_chunks ||
        static_cast<int>(chunk_valid_rows.size()) != num_chunks ||
        t_len < 1 || t_len * gqa_ratio > 32 || q.shape(2) != kRot4HeadDim ||
        split_rows <= 0 || split_rows % 32 != 0) {
        throw std::invalid_argument("invalid rot4 NAX decode pass 1 arguments");
    }
    static const auto kernel = rot4_detail::make_decode_rot4_nax_p1_kernel();
    std::array<int32_t, 6 + 3 * kRot4MaxBindChunks> params{};
    int total_rows = 0;
    for (int i = 0; i < num_chunks; ++i) {
        const int vr = chunk_valid_rows[static_cast<size_t>(i)];
        if (vr % 32 != 0) {
            throw std::invalid_argument("rot4 NAX pass 1 requires valid rows divisible by 32");
        }
        params[6 + i] = total_rows;
        params[6 + kRot4MaxBindChunks + i] = chunk_cap_rows[static_cast<size_t>(i)];
        params[6 + 2 * kRot4MaxBindChunks + i] = vr;
        total_rows += vr;
    }
    const int total_splits = (total_rows + split_rows - 1) / split_rows;
    params[0] = t_len;
    params[1] = num_q_heads;
    params[2] = num_kv_heads;
    params[3] = num_chunks;
    params[4] = total_splits;
    params[5] = split_rows;

    std::vector<Array> args;
    args.reserve(kRot4MaxBindChunks + 2);
    args.push_back(q);
    for (int i = 0; i < kRot4MaxBindChunks; ++i) {
        args.push_back(chunk_blobs[static_cast<size_t>(i < num_chunks ? i : 0)]);
    }
    args.emplace_back(params.data(), mx::Shape{static_cast<int>(params.size())}, mx::int32);

    const mx::Shape ml_sh{total_splits, t_len, num_q_heads};
    ++rot4_decode_nax_calls;
    return kernel(
        args, {ml_sh, ml_sh, {total_splits, t_len, num_q_heads, kRot4HeadDim}},
        {mx::float32, mx::float32, mx::float32},
        {total_splits * 64, num_kv_heads, 1}, {64, 1, 1},
        {{"GQA_RATIO", gqa_ratio}},
        std::nullopt, false, {});
}

// Dispatch 2 launch: BF16 pass 1 over up to 4 non-contiguous unsealed BF16 pages.
inline std::vector<Array> rot4_bf16_unsealed_pass1(
    const Array& q, const Array& r, const Array& rel_proj_t,
    std::span<const Array> k_pages, std::span<const Array> v_pages,
    std::span<const int> page_starts, std::span<const int> page_valids,
    int start_pos, int rel_extent, int num_kv_heads, int d_rel, int gqa_ratio) {
    const int num_pages = static_cast<int>(k_pages.size());
    const int t_len = q.shape(0);
    const int num_q_heads = q.shape(1);
    if (num_pages < 1 || num_pages > kRot4MaxUnsealedPages ||
        static_cast<int>(v_pages.size()) != num_pages ||
        static_cast<int>(page_starts.size()) != num_pages ||
        static_cast<int>(page_valids.size()) != num_pages) {
        throw std::invalid_argument("invalid unsealed BF16 pass 1 arguments");
    }
    static const auto kernel = rot4_detail::make_bf16_unsealed_p1_kernel();
    std::array<int32_t, 7 + 4 * kRot4MaxUnsealedPages> params{};
    int total_splits = 0;
    for (int i = 0; i < num_pages; ++i) {
        const int vr = page_valids[static_cast<size_t>(i)];
        const int sp = (vr + kRot4DecodeSplitRows - 1) / kRot4DecodeSplitRows;
        params[7 + i] = page_starts[static_cast<size_t>(i)];
        params[7 + 4 + i] = vr;
        params[7 + 8 + i] = total_splits;
        params[7 + 12 + i] = sp;
        total_splits += sp;
    }
    params[0] = t_len;
    params[1] = num_q_heads;
    params[2] = num_kv_heads;
    params[3] = start_pos;
    params[4] = rel_extent;
    params[5] = num_pages;
    params[6] = total_splits;

    std::vector<Array> args{q, r, rel_proj_t};
    args.reserve(3 + 2 * kRot4MaxUnsealedPages + 1);
    for (int i = 0; i < kRot4MaxUnsealedPages; ++i) {
        const size_t src = static_cast<size_t>(i < num_pages ? i : 0);
        args.push_back(k_pages[src]);
        args.push_back(v_pages[src]);
    }
    args.emplace_back(params.data(), mx::Shape{static_cast<int>(params.size())}, mx::int32);

    const mx::Shape ml_sh{total_splits, t_len, num_q_heads};
    return kernel(
        args, {ml_sh, ml_sh, {total_splits, t_len, num_q_heads, kRot4HeadDim}},
        {mx::float32, mx::float32, mx::float32},
        {total_splits * 32, num_kv_heads, t_len}, {32, 1, 1},
        {{"GQA_RATIO", gqa_ratio}, {"D_REL", d_rel}},
        std::nullopt, false, {});
}

// Dispatch 3 launch: fused pass 2 merge with inline 1-SG inverse H_128.
inline Array rot4_decode_merge_pass2(
    const Array& m_rot4, const Array& l_rot4, const Array& acc_rot4, int rot4_splits,
    const Array& m_bf16, const Array& l_bf16, const Array& acc_bf16, int bf16_splits,
    const Array& sink, int t_len, int num_q_heads) {
    static const auto kernel = rot4_detail::make_decode_rot4_merge_p2_kernel();
    const int32_t params[] = {rot4_splits, bf16_splits, t_len, num_q_heads};
    return kernel(
        {m_rot4, l_rot4, acc_rot4, m_bf16, l_bf16, acc_bf16, sink,
         Array(params, mx::Shape{4}, mx::int32)},
        {mx::Shape{t_len, num_q_heads, kRot4HeadDim}}, {mx::bfloat16},
        {32, num_q_heads, t_len}, {32, 1, 1}, {},
        std::nullopt, false, {})[0];
}

// Batched W=1..4 single-token SIMT rot4 pass 1.
inline std::vector<Array> rot4_decode_batch_simt_pass1(
    const Array& q, std::span<const Array> chunk_blobs,
    std::span<const int> lane_chunk_begin, std::span<const int> lane_chunk_count,
    std::span<const int> chunk_row_start, std::span<const int> chunk_cap_rows,
    std::span<const int> chunk_valid_rows,
    int batch, int max_splits, int num_kv_heads, int gqa_ratio,
    int split_rows = kRot4DecodeSplitRows) {
    static const auto kernel = rot4_detail::make_decode_rot4_batch_simt_p1_kernel();
    const int num_q_heads = q.shape(1);
    const int num_chunks = static_cast<int>(chunk_blobs.size());
    if (batch < 1 || batch > 4 || num_chunks < 1 || num_chunks > kRot4MaxBindChunks || max_splits < 1) {
        throw std::invalid_argument("invalid batched rot4 SIMT pass 1 arguments");
    }
    std::array<int32_t, 13 + 3 * kRot4MaxBindChunks> params{};
    params[0] = batch;
    params[1] = num_q_heads;
    params[2] = num_kv_heads;
    params[3] = max_splits;
    params[4] = split_rows;
    for (int i = 0; i < batch; ++i) {
        params[5 + i] = lane_chunk_begin[static_cast<size_t>(i)];
        params[9 + i] = lane_chunk_count[static_cast<size_t>(i)];
    }
    for (int i = 0; i < num_chunks; ++i) {
        params[13 + i] = chunk_row_start[static_cast<size_t>(i)];
        params[13 + kRot4MaxBindChunks + i] = chunk_cap_rows[static_cast<size_t>(i)];
        params[13 + 2 * kRot4MaxBindChunks + i] = chunk_valid_rows[static_cast<size_t>(i)];
    }
    std::vector<Array> args{q};
    args.reserve(kRot4MaxBindChunks + 2);
    for (int i = 0; i < kRot4MaxBindChunks; ++i) {
        args.push_back(chunk_blobs[static_cast<size_t>(i < num_chunks ? i : 0)]);
    }
    args.emplace_back(params.data(), mx::Shape{static_cast<int>(params.size())}, mx::int32);
    const mx::Shape ml_sh{max_splits, batch, num_q_heads};
    ++rot4_decode_simt_calls;
    return kernel(
        args, {ml_sh, ml_sh, {max_splits, batch, num_q_heads, kRot4HeadDim}},
        {mx::float32, mx::float32, mx::float32},
        {max_splits * 32, num_kv_heads, batch}, {32, 1, 1},
        {{"GQA_RATIO", gqa_ratio}},
        std::nullopt, false, {});
}

// Batched W=1..4 single-token BF16 pass 1 over up to 10 unsealed BF16 pages across lanes.
inline std::vector<Array> rot4_bf16_unsealed_batch_pass1(
    const Array& q, const Array& r, const Array& rel_proj_t,
    std::span<const Array> k_pages, std::span<const Array> v_pages,
    std::span<const int> lane_start_pos, std::span<const int> lane_page_begin,
    std::span<const int> lane_page_count, std::span<const int> page_starts,
    std::span<const int> page_valids, std::span<const int> page_split_starts,
    std::span<const int> page_splits,
    int batch, int max_splits, int rel_extent, int num_kv_heads, int d_rel, int gqa_ratio) {
    static const auto kernel = rot4_detail::make_bf16_unsealed_batch_p1_kernel();
    const int num_q_heads = q.shape(1);
    const int num_pages = static_cast<int>(k_pages.size());
    if (batch < 1 || batch > 4 || num_pages < 1 || num_pages > kRot4MaxBatchUnsealedPages || max_splits < 1) {
        throw std::invalid_argument("invalid batched unsealed BF16 pass 1 arguments");
    }
    std::array<int32_t, 17 + 4 * kRot4MaxBatchUnsealedPages> params{};
    params[0] = batch;
    params[1] = num_q_heads;
    params[2] = num_kv_heads;
    params[3] = rel_extent;
    params[4] = max_splits;
    for (int i = 0; i < batch; ++i) {
        params[5 + i] = lane_start_pos[static_cast<size_t>(i)];
        params[9 + i] = lane_page_begin[static_cast<size_t>(i)];
        params[13 + i] = lane_page_count[static_cast<size_t>(i)];
    }
    for (int i = 0; i < num_pages; ++i) {
        params[17 + i] = page_starts[static_cast<size_t>(i)];
        params[17 + 10 + i] = page_valids[static_cast<size_t>(i)];
        params[17 + 20 + i] = page_split_starts[static_cast<size_t>(i)];
        params[17 + 30 + i] = page_splits[static_cast<size_t>(i)];
    }
    std::vector<Array> args{q, r, rel_proj_t};
    args.reserve(3 + 2 * kRot4MaxBatchUnsealedPages + 1);
    for (int i = 0; i < kRot4MaxBatchUnsealedPages; ++i) {
        const size_t src = static_cast<size_t>(i < num_pages ? i : 0);
        args.push_back(k_pages[src]);
        args.push_back(v_pages[src]);
    }
    args.emplace_back(params.data(), mx::Shape{static_cast<int>(params.size())}, mx::int32);
    const mx::Shape ml_sh{max_splits, batch, num_q_heads};
    return kernel(
        args, {ml_sh, ml_sh, {max_splits, batch, num_q_heads, kRot4HeadDim}},
        {mx::float32, mx::float32, mx::float32},
        {max_splits * 32, num_kv_heads, batch}, {32, 1, 1},
        {{"GQA_RATIO", gqa_ratio}, {"D_REL", d_rel}},
        std::nullopt, false, {});
}

// One check per process verifying H_128 seal/dequant, SIMT kernel (t=1, 2), and NAX kernel
// (t=4, 8 on NAX GPUs) stay finite and within relative L2 tolerance of FP32 reference.
inline bool rot4_kv_self_test() {
    static const bool passed = [] {
        struct CounterGuard {
            uint64_t simt = rot4_decode_simt_calls;
            uint64_t nax = rot4_decode_nax_calls;
            uint64_t seal = rot4_seal_pages;
            uint64_t deq = rot4_prefill_dequant_pages;
            ~CounterGuard() {
                rot4_decode_simt_calls = simt;
                rot4_decode_nax_calls = nax;
                rot4_seal_pages = seal;
                rot4_prefill_dequant_pages = deq;
            }
        } guard;
        try {
            if (mx::default_device() != mx::Device::gpu) {
                return false;
            }
            constexpr int rows = 512;
            constexpr int kv_heads = 8;
            constexpr int gqa = 3;
            constexpr int q_heads = kv_heads * gqa;
            constexpr int dim = kRot4HeadDim;
            const Array k = mx::random::normal({rows, kv_heads, dim}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(101));
            const Array v = mx::random::normal({rows, kv_heads, dim}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(102));
            const Array k_arr[] = {k};
            const Array v_arr[] = {v};
            const Array blob = seal_pages_rot4_metal(k_arr, v_arr, rows, kv_heads, dim);
            auto [kd, vd] = dequant_page_rot4_to_bf16_metal(blob, rows, 0, rows, kv_heads, dim);
            mx::eval({blob, kd, vd});
            if (!mx::all(mx::isfinite(kd)).item<bool>() || !mx::all(mx::isfinite(vd)).item<bool>()) {
                return false;
            }

            const Array dummy_f32 = mx::zeros({1}, mx::float32);
            const Array blobs[] = {blob};
            const int caps[] = {rows};
            const int valids[] = {rows};
            const int splits = rows / kRot4DecodeSplitRows;

            const auto check_t = [&](int t, bool use_nax) -> bool {
                const Array q = mx::random::normal({t, q_heads, dim}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(110 + t));
                const Array sink = mx::random::normal({t, q_heads}, mx::bfloat16, 0.0f, 0.5f, mx::random::key(120 + t));
                auto p1 = use_nax
                    ? rot4_decode_nax_pass1(q, blobs, caps, valids, kv_heads, gqa)
                    : rot4_decode_simt_pass1(q, blobs, caps, valids, kv_heads, gqa);
                Array got = rot4_decode_merge_pass2(
                    p1[0], p1[1], p1[2], splits, dummy_f32, dummy_f32, dummy_f32, 0, sink, t, q_heads);

                // FP32 reference over the dequantized K/V.
                const Array qf = mx::transpose(mx::astype(q, mx::float32), {1, 0, 2});
                const Array kf = mx::repeat(mx::transpose(mx::astype(kd, mx::float32), {1, 0, 2}), gqa, 0);
                const Array vf_arr = mx::repeat(mx::transpose(mx::astype(vd, mx::float32), {1, 0, 2}), gqa, 0);
                const Array logits = mx::matmul(qf, mx::transpose(kf, {0, 2, 1})) * (1.0f / std::sqrt(float(dim)));
                const Array sf = mx::expand_dims(mx::transpose(mx::astype(sink, mx::float32), {1, 0}), -1);
                const Array m_max = mx::maximum(mx::max(logits, -1, true), sf);
                const Array ex = mx::exp(logits - m_max);
                const Array den = mx::sum(ex, -1, true) + mx::exp(sf - m_max);
                const Array ref = mx::transpose(mx::matmul(ex / den, vf_arr), {1, 0, 2});

                const Array got_f = mx::astype(got, mx::float32);
                const Array fin = mx::all(mx::isfinite(got_f));
                const Array rel = mx::sqrt(mx::sum(mx::square(got_f - ref))) /
                                  mx::maximum(mx::sqrt(mx::sum(mx::square(ref))), Array(1e-6f));
                mx::eval({fin, rel});
                return fin.item<bool>() && rel.item<float>() < 0.03f;
            };

            if (!check_t(1, false) || !check_t(2, false)) {
                return false;
            }
            if (mx::metal::is_nax_available()) {
                if (!check_t(4, true) || !check_t(8, true)) {
                    return false;
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return passed;
}

// VESPERFORGE_INKLING2_ROT4_KV=0 disables rotated 4-bit KV for A/B comparison.
inline bool rot4_kv_available() {
    const char* setting = std::getenv("VESPERFORGE_INKLING2_ROT4_KV");
    return mx::default_device() == mx::Device::gpu &&
           !(setting && std::string_view(setting) == "0") &&
           rot4_kv_self_test();
}

}  // namespace vf::inkling2
