#pragma once

#include "bailing_state.hpp"
#include "metal_kernel.hpp"

namespace vf::bailing {

inline bool mla_decode_paged_supported(int r_kv, int rope_dim, int page_rows) {
    return r_kv == 512 && rope_dim == 64 && page_rows > 0 &&
        mx::default_device() == mx::Device::gpu;
}

namespace mla_decode_detail {

inline constexpr int bf16_batch_pages = 16;
inline constexpr int q8_batch_pages = 7;
static_assert(q8_batch_pages * 3 + 4 + 3 < 31);

inline constexpr auto register_geometry = R"metal(
    const int block = int(threadgroup_position_in_grid.z);
    const int head = int(thread_position_in_grid.y);
    const int query = int(threadgroup_position_in_grid.x);
)metal";

inline constexpr auto shared_geometry = R"metal(
    constexpr int tile_rows = 8;
    const int block = int(threadgroup_position_in_grid.y);
    const int head_groups = (dims[0] + 7) / 8;
    const int group = int(threadgroup_position_in_grid.x);
    const int head = (group % head_groups) * 8 + int(simdgroup_index_in_threadgroup);
    const int tid = int(thread_index_in_threadgroup);
    const int query = group / head_groups;
    threadgroup vec<bfloat16_t, 4> c_tile[tile_rows][128];
    threadgroup vec<bfloat16_t, 4> pe_tile[tile_rows][16];
)metal";

inline constexpr auto partial_begin = R"metal(
    const int lane = int(thread_index_in_simdgroup);
    constexpr int lane_stride = Q8 ? 4 : 1;
    constexpr int vector_stride = Q8 ? 1 : 32;
    constexpr int rope_stride = Q8 ? 2 : 1;
    constexpr int rope_gap = Q8 ? 1 : 32;
    const int heads = dims[0];
    const int queries = dims[1];
    const int block_rows = dims[2];
    const int page_rows = dims[3];
    const int start = dims[4];
    const int total = dims[5];
    const int batch_start = dims[6];
    const int local_start = block * block_rows;
    const int page = local_start / page_rows;
    const int row_start = local_start % page_rows;
    const int count = min(block_rows, min(total, start + query + 1) - batch_start - local_start);
    const size_t partial = (size_t(block) * heads + head) * queries + query;
    float m = -INFINITY;
    float l = 0.0f;
    float4 accum[4] = {};

    if (count > 0) {
        const size_t q = size_t(min(head, heads - 1)) * queries + query;
        float4 qc[4];
        const auto qv = reinterpret_cast<const device float4*>(q_abs) + q * 128 + lane * lane_stride;
        for (int j = 0; j < 4; ++j) {
            qc[j] = qv[j * vector_stride];
        }
        const float qp0 = q_pe[q * 64 + lane * rope_stride];
        const float qp1 = q_pe[q * 64 + lane * rope_stride + rope_gap];
)metal";

inline constexpr auto register_loop = R"metal(
        // Pair rows inside the causal prefix, including an odd final row.
        for (int i = 0; i < count; i += 2) {
            const int r0 = row_start + i;
            const bool paired = i + 1 < count;
            const int r1 = r0 + int(paired);
            float4 c0[4];
            float4 c1[4];
            float d0 = 0.0f;
            float d1 = 0.0f;
            for (int j = 0; j < 4; ++j) {
                const int col = (lane * lane_stride + j * vector_stride) * 4;
                c0[j] = read_c(r0, col);
                c1[j] = read_c(r1, col);
                d0 += dot(qc[j], c0[j]);
                d1 += dot(qc[j], c1[j]);
            }
            d0 = fma(qp0, read_pe(r0, lane), d0);
            d1 = fma(qp0, read_pe(r1, lane), d1);
            d0 = fma(qp1, read_pe(r0, lane + 32), d0);
            d1 = fma(qp1, read_pe(r1, lane + 32), d1);
            const float s0 = simd_sum(d0) * scale;
            const float s1 = simd_sum(d1) * scale;
            const float next = max(m, max(s0, s1));
            const float keep = fast::exp(m - next);
            const float w0 = fast::exp(s0 - next);
            const float w1 = paired ? fast::exp(s1 - next) : 0.0f;
            m = next;
            l = fma(l, keep, w0) + w1;
            for (int j = 0; j < 4; ++j) {
                accum[j] = fma(w1, c1[j], fma(w0, c0[j], accum[j] * keep));
            }
        }
    }

)metal";

inline constexpr auto shared_loop = R"metal(
        // All eight simdgroups have the same query and the same causal extent.
        for (int base = 0; base < count; base += tile_rows) {
            const int tile_count = min(tile_rows, count - base);
            for (int idx = tid; idx < (tile_count << 7); idx += 256) {
                const int row = idx >> 7;
                const int col = idx & 127;
                c_tile[row][col] = read_c(row_start + base + row, col * 4);
            }
            for (int idx = tid; idx < (tile_count << 4); idx += 256) {
                const int row = idx >> 4;
                const int col = idx & 15;
                pe_tile[row][col] = read_pe4(row_start + base + row, col * 4);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = 0; i < tile_count; i += 2) {
                const bool paired = i + 1 < tile_count;
                const int second = i + int(paired);
                float d0 = 0.0f;
                float d1 = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const int col = lane * 4 + j;
                    d0 += dot(qc[j], float4(c_tile[i][col]));
                    d1 += dot(qc[j], float4(c_tile[second][col]));
                }
                const int pe_vec = lane / 2;
                const int pe_lane = (lane % 2) * 2;
                d0 = fma(qp0, float(pe_tile[i][pe_vec][pe_lane]), d0);
                d1 = fma(qp0, float(pe_tile[second][pe_vec][pe_lane]), d1);
                d0 = fma(qp1, float(pe_tile[i][pe_vec][pe_lane + 1]), d0);
                d1 = fma(qp1, float(pe_tile[second][pe_vec][pe_lane + 1]), d1);
                const float s0 = simd_sum(d0) * scale;
                const float s1 = simd_sum(d1) * scale;
                const float next = max(m, paired ? max(s0, s1) : s0);
                const float keep = fast::exp(m - next);
                const float w0 = fast::exp(s0 - next);
                const float w1 = paired ? fast::exp(s1 - next) : 0.0f;
                m = next;
                l = fma(l, keep, w0) + w1;
                for (int j = 0; j < 4; ++j) {
                    const int col = lane * 4 + j;
                    accum[j] = fma(w0, float4(c_tile[i][col]), accum[j] * keep);
                    if (paired) {
                        accum[j] = fma(w1, float4(c_tile[second][col]), accum[j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

)metal";

inline constexpr auto partial_end = R"metal(
    if (head >= heads) return;
    if (lane == 0) {
        part_m[partial] = m;
        part_l[partial] = l;
    }
    auto dest = reinterpret_cast<device float4*>(part_o) + partial * 128 + lane * lane_stride;
    for (int j = 0; j < 4; ++j) {
        dest[j * vector_stride] = accum[j];
    }
)metal";

inline constexpr auto nax_header = R"metal(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
)metal";

inline constexpr auto nax_geometry = R"metal(
    const int block = int(threadgroup_position_in_grid.y);
    const int groups = dims[0] / 16;
    const int group = int(threadgroup_position_in_grid.x);
    const int head = (group % groups) * 16;
    const int query = group / groups;
    const int queries = dims[1];
    const int block_rows = dims[2];
    const int page_rows = dims[3];
    const int local_start = block * block_rows;
    const int page = local_start / page_rows;
    const int row_start = local_start % page_rows;
    const int count = min(block_rows, min(dims[5], dims[4] + query + 1) - dims[6] - local_start);
    const size_t partial = (size_t(block) * dims[0] + head) * queries + query;
)metal";

inline constexpr auto nax_loop = R"metal(
    constexpr int H = 16;
    constexpr int BK = Q8 ? 16 : 32;
    constexpr int D = 512;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int col_base = int(sg) * 128;

    // Q8 uses 21 KiB + 64 bytes of threadgroup memory and decodes each
    // latent tile once for both products. BF16 reads the backing page directly.
    threadgroup float scores[4][H][BK];
    threadgroup bfloat prob_hi[H][BK];
    threadgroup bfloat prob_lo[H][BK];
    threadgroup float keep[H];
    threadgroup bfloat c_q8[Q8 ? BK * D : 1];

    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using DevBf = metal::tensor<device bfloat, Extents, metal::tensor_inline>;
    using ShBf = metal::tensor<threadgroup bfloat, Extents, metal::tensor_inline>;
    using ShF = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;
    constexpr auto accumulate = mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate;
    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(H, BK, 64, false, true, true, accumulate);
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(H, 64, BK, false, false, true, accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

    const auto split_query = [&](auto& hi, auto& lo, const device float* q, int stride, int col) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < hi.get_capacity(); ++i) {
            if (hi.is_valid_element(i)) {
                const auto idx = hi.get_multidimensional_index(i);
                const float v = q[(size_t(idx[1]) * queries + query) * stride + col + idx[0]];
                hi[i] = bfloat(v);
                lo[i] = bfloat(v - float(hi[i]));
            }
        }
    };
    using Q = decltype(qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>());
    Q q0_hi, q0_lo, q1_hi, q1_lo, qp_hi, qp_lo;
    if (count > 0) {
        const auto qa = q_abs + size_t(head) * queries * D;
        split_query(q0_hi, q0_lo, qa, D, col_base);
        split_query(q1_hi, q1_lo, qa, D, col_base + 64);
        if (sg == 0) {
            split_query(qp_hi, qp_lo, q_pe + size_t(head) * queries * 64, 64, 0);
        }
    }

    ShF s_sh(&scores[sg][0][0], Extents(BK, H), Strides{1, BK});
    ShBf hi_sh(&prob_hi[0][0], Extents(BK, H), Strides{1, BK});
    ShBf lo_sh(&prob_lo[0][0], Extents(BK, H), Strides{1, BK});
    using P = decltype(hi_sh.template slice<BK, H>(0, 0));
    auto s_acc = qk_op.template get_destination_cooperative_tensor<DevBf, DevBf, float>();
    auto o0 = pv_op.template get_destination_cooperative_tensor<P, DevBf, float>();
    decltype(o0) o1;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        o0[i] = 0.0f;
        o1[i] = 0.0f;
    }

    // One lane per head retains that head's normalizer. Each simdgroup
    // computes probabilities for four heads and writes them for all groups.
    float m = -INFINITY;
    float l = 0.0f;
    for (int base = 0; base < count; base += BK) {
        const int tile_count = min(BK, count - base);
        const int row = row_start + base;
        constexpr int kv_stride = Q8 ? 64 : 576;

        if constexpr (Q8) {
            // Decode one contiguous packed row at a time into the tile that
            // both matrix products consume.
            for (uint r = 0; r < BK; ++r) {
                const uint c = thread_index_in_threadgroup * 4;
                const bfloat4 v = int(r) < tile_count
                    ? read_c_vector(row + r, c) : bfloat4(bfloat(0.0f));
                *reinterpret_cast<threadgroup bfloat4*>(&c_q8[r * D + c]) = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            s_acc[i] = 0.0f;
        }
        // A dynamic row extent protects the last tile at a page or causal edge.
        const auto qk_pair = [&](auto& hi, auto& lo, auto k) {
            qk_op.run(hi, k, s_acc);
            qk_op.run(lo, k, s_acc);
        };
        if constexpr (Q8) {
            ShBf tile(c_q8, Extents(D, BK), Strides{1, D});
            qk_pair(q0_hi, q0_lo, tile.template slice<64, BK>(col_base, 0));
            qk_pair(q1_hi, q1_lo, tile.template slice<64, BK>(col_base + 64, 0));
        } else {
            const auto ptr = (device bfloat*)kv + size_t(row) * kv_stride + col_base;
            qk_pair(q0_hi, q0_lo, DevBf(ptr, Extents(64, tile_count), Strides{1, kv_stride}));
            qk_pair(q1_hi, q1_lo, DevBf(ptr + 64, Extents(64, tile_count), Strides{1, kv_stride}));
        }
        if (sg == 0) {
            const auto ptr = (device bfloat*)kv + size_t(row) * kv_stride + (Q8 ? 0 : D);
            qk_pair(qp_hi, qp_lo, DevBf(ptr, Extents(64, tile_count), Strides{1, kv_stride}));
        }
        s_acc.store(s_sh.template slice<BK, H>(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
            const uint h = sg * 4 + r;
            const float s = int(lane) < tile_count
                ? ((scores[0][h][lane] + scores[1][h][lane]) +
                   (scores[2][h][lane] + scores[3][h][lane])) * scale
                : -INFINITY;
            const float old_m = simd_broadcast(m, r);
            const float old_l = simd_broadcast(l, r);
            const float next_m = max(old_m, simd_max(s));
            const float alpha = fast::exp(old_m - next_m);
            const float p = fast::exp(s - next_m);
            const float next_l = fma(old_l, alpha, simd_sum(p));
            if (lane == r) {
                m = next_m;
                l = next_l;
                keep[h] = alpha;
            }
            if (lane < BK) {
                const bfloat hi = bfloat(p);
                prob_hi[h][lane] = hi;
                prob_lo[h][lane] = bfloat(p - float(hi));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                const float alpha = keep[o0.get_multidimensional_index(i)[1]];
                o0[i] *= alpha;
                o1[i] *= alpha;
            }
        }
        auto p_hi = hi_sh.template slice<BK, H>(0, 0);
        auto p_lo = lo_sh.template slice<BK, H>(0, 0);
        const auto pv_pair = [&](auto v, auto& out) {
            pv_op.run(p_hi, v, out);
            pv_op.run(p_lo, v, out);
        };
        if constexpr (Q8) {
            ShBf tile(c_q8, Extents(D, BK), Strides{1, D});
            pv_pair(tile.template slice<64, BK>(col_base, 0), o0);
            pv_pair(tile.template slice<64, BK>(col_base + 64, 0), o1);
        } else {
            const auto ptr = (device bfloat*)kv + size_t(row) * kv_stride + col_base;
            pv_pair(DevBf(ptr, Extents(64, tile_count), Strides{1, kv_stride}), o0);
            pv_pair(DevBf(ptr + 64, Extents(64, tile_count), Strides{1, kv_stride}), o1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane < 4) {
        const size_t p = partial + (sg * 4 + lane) * queries;
        part_m[p] = m;
        part_l[p] = l;
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
            const auto idx = o0.get_multidimensional_index(i);
            const size_t dst = (partial + size_t(idx[1]) * queries) * D + col_base + idx[0];
            part_o[dst] = o0[i];
            part_o[dst + 64] = o1[i];
        }
    }
)metal";

inline mx::fast::CustomKernelFunction make_partial_kernel(bool q8, bool nax) {
    std::vector<std::string> inputs{"q_abs", "q_pe", "dims", "scale"};
    std::string source = q8 ? "    constexpr bool Q8 = true;\n" : "    constexpr bool Q8 = false;\n";
    source += nax ? nax_geometry : q8 ? shared_geometry : register_geometry;
    if (!nax) {
        source += partial_begin;
    }
    source += "        const device bfloat16_t* kv;\n";
    if (q8) {
        source += "        const device int8_t* quants;\n"
                  "        const device bfloat16_t* scales;\n";
    }

    // Select the bound page once per simdgroup before reading its block.
    const int pages = q8 ? q8_batch_pages : bf16_batch_pages;
    source += "        switch (page) {\n";
    for (int p = 0; p < pages; ++p) {
        const auto suffix = std::to_string(p);
        const auto kv = "kv" + suffix;
        inputs.push_back(kv);
        source += p == 0 ? "        default: " : "        case " + suffix + ": ";
        source += "kv = " + kv + "; ";
        if (q8) {
            const auto quant = "quants" + suffix;
            const auto scale = "scales" + suffix;
            inputs.push_back(quant);
            inputs.push_back(scale);
            source += "quants = " + quant + "; scales = " + scale + "; ";
        }
        source += "break;\n";
    }
    source += "        }\n";
    if (nax) {
        if (q8) {
            source += R"metal(
        const auto read_c_vector = [&](int row, int col) {
            const auto q = reinterpret_cast<const device char4*>(quants);
            const float s = float(scales[size_t(row) * 16 + col / 32]);
            return bfloat4(float4(q[size_t(row) * 128 + col / 4]) * s);
        };
)metal";
        } else {
            source += "        const auto read_c_vector = [](int, int) { return bfloat4(bfloat(0.0f)); };\n";
        }
        source += nax_loop;
        return vf::metal_kernel(q8 ? "vf_bailing_mla_nax_q8" : "vf_bailing_mla_nax_bf16",
                               inputs, {"part_o", "part_m", "part_l"}, source, nax_header);
    }
    if (q8) {
        source += R"metal(
        auto read_c = [&](int row, int col) {
            // Match the pool's BF16 dequantization before FP32 attention.
            const auto q = reinterpret_cast<const device char4*>(quants);
            const float scale = float(scales[size_t(row) * 16 + col / 32]);
            return vec<bfloat16_t, 4>(float4(q[size_t(row) * 128 + col / 4]) * scale);
        };
        auto read_pe4 = [&](int row, int col) {
            const auto packed = reinterpret_cast<const device vec<bfloat16_t, 4>*>(kv);
            return packed[size_t(row) * 16 + col / 4];
        };
)metal";
    } else {
        source += R"metal(
        auto read_c = [&](int row, int col) {
            const auto packed = reinterpret_cast<const device vec<bfloat16_t, 4>*>(kv);
            return float4(packed[size_t(row) * 144 + col / 4]);
        };
        auto read_pe = [&](int row, int col) { return float(kv[size_t(row) * 576 + 512 + col]); };
)metal";
    }
    source += q8 ? shared_loop : register_loop;
    source += partial_end;
    return vf::metal_kernel(q8 ? "vf_bailing_mla_partial_q8" : "vf_bailing_mla_partial_bf16",
                           inputs, {"part_o", "part_m", "part_l"}, source);
}

inline constexpr auto reduce_source = R"metal(
    const size_t col = thread_index_in_threadgroup;
    const size_t q = threadgroup_position_in_grid.y;
    const size_t queries = dims[0];
    const int blocks = dims[1];
    float m = -INFINITY;
    for (int b = 0; b < blocks; ++b) {
        const size_t p = size_t(b) * queries + q;
        if (part_l[p] != 0.0f) {
            m = max(m, part_m[p]);
        }
    }

    const auto parts = reinterpret_cast<const device float4*>(part_o);
    float l = 0.0f;
    float4 accum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const size_t p = size_t(b) * queries + q;
        if (part_l[p] == 0.0f) {
            continue;
        }
        const float w = fast::exp(part_m[p] - m);
        l = fma(w, part_l[p], l);
        accum = fma(w, parts[p * 128 + col], accum);
    }
    auto dest = reinterpret_cast<device float4*>(out);
    dest[q * 128 + col] = accum / l;
)metal";

inline Array run(const Array& q_abs, const Array& q_pe, const PagedLatentKvPool& kv_pool,
                 int start_pos, float scale, bool nax) {
    const int page_rows = kv_pool.page_rows();
    const int length = kv_pool.length();
    if (!mla_decode_paged_supported(kv_pool.kv_lora_rank(), kv_pool.qk_rope_dim(), page_rows) ||
        q_abs.ndim() != 3 || q_pe.ndim() != 3 ||
        q_abs.dtype() != mx::float32 || q_pe.dtype() != mx::float32 ||
        q_abs.shape(0) <= 0 || q_abs.shape(0) != q_pe.shape(0) ||
        q_abs.shape(1) < 1 || q_abs.shape(1) > 8 || q_abs.shape(1) != q_pe.shape(1) ||
        q_abs.shape(2) != 512 || q_pe.shape(2) != 64 ||
        start_pos < 0 || start_pos > length - q_abs.shape(1)) {
        throw std::invalid_argument("invalid paged MLA decode input");
    }

    const int heads = q_abs.shape(0);
    const int queries = q_abs.shape(1);
    const int total = start_pos + queries;
    const int pages = (total - 1) / page_rows + 1;
    const bool q8 = kv_pool.mode() == LatentKvMode::q8_0;
    // Fixed per format so each absolute block has the same reduction order
    // at every decode width. The narrower Q8 tile needs more blocks at 8K.
    int block_rows = std::min(page_rows, nax && q8 ? 512 : 1024);
    while (page_rows % block_rows != 0) {
        --block_rows;
    }

    static const auto reduce = vf::metal_kernel(
        "vf_bailing_mla_reduce", {"part_o", "part_m", "part_l", "dims"}, {"out"}, reduce_source);

    const int pages_per_batch = q8 ? q8_batch_pages : bf16_batch_pages;
    const int planes = q8 ? 3 : 1;
    const auto& partial = [&]() -> const mx::fast::CustomKernelFunction& {
        if (nax) {
            static const auto nax_bf16 = make_partial_kernel(false, true);
            static const auto nax_q8 = make_partial_kernel(true, true);
            return q8 ? nax_q8 : nax_bf16;
        }
        static const auto scalar_bf16 = make_partial_kernel(false, false);
        static const auto shared_q8 = make_partial_kernel(true, false);
        return q8 ? shared_q8 : scalar_bf16;
    }();
    const Array qa = mx::contiguous(q_abs);
    const Array qp = mx::contiguous(q_pe);
    const Array softmax_scale(scale);
    std::vector<Array> all_o, all_m, all_l;

    for (int first = 0; first < pages;) {
        const int real_pages = std::min(pages_per_batch, pages - first);
        const int batch_start = first * page_rows;
        const int blocks = (std::min<int64_t>(total - batch_start, real_pages * int64_t(page_rows)) - 1) /
            block_rows + 1;
        const mx::Shape stats{blocks, heads, queries};
        std::vector<Array> inputs{
            qa, qp, Array({heads, queries, block_rows, page_rows, start_pos, total, batch_start}),
            softmax_scale};
        for (int p = 0; p < real_pages; ++p) {
            const int page = first + p;
            const int rows = kv_pool.page_valid_rows(page, total);
            if (q8) {
                auto [quants, scales, pe] = kv_pool.read_page_q8_raw(page, rows);
                inputs.insert(inputs.end(), {pe, quants, scales});
            } else {
                inputs.push_back(kv_pool.read_page_packed_bf16(page, rows));
            }
        }
        for (int p = real_pages; p < pages_per_batch; ++p) {
            for (int plane = 0; plane < planes; ++plane) {
                inputs.push_back(inputs[4 + plane]);
            }
        }
        const auto grid = nax ? std::tuple{128 * (heads / 16) * queries, blocks, 1} :
            q8 ? std::tuple{256 * ((heads + 7) / 8) * queries, blocks, 1} :
            std::tuple{32 * queries, heads, blocks};
        const auto group = nax ? std::tuple{128, 1, 1} : q8 ? std::tuple{256, 1, 1} : std::tuple{32, 4, 1};
        auto parts = partial(inputs, {{blocks, heads, queries, 512}, stats, stats},
                             {mx::float32, mx::float32, mx::float32},
                             grid, group,
                             {}, std::nullopt, false, {});
        all_o.push_back(std::move(parts[0]));
        all_m.push_back(std::move(parts[1]));
        all_l.push_back(std::move(parts[2]));
        first += real_pages;
    }

    const auto join = [](const std::vector<Array>& parts) {
        return parts.size() == 1 ? parts.front() : mx::concatenate(parts, 0);
    };
    auto o = join(all_o);
    auto out = reduce({o, join(all_m), join(all_l), Array({heads * queries, o.shape(0)})},
                      {q_abs.shape()}, {mx::float32}, {128, heads * queries, 1},
                      {128, 1, 1}, {}, std::nullopt, false, {});
    return out[0];
}

}  // namespace mla_decode_detail

// Queries and output are head-major FP32. Each query attends through its own
// absolute position inclusive, even when the pool holds a longer prefix.
inline Array mla_decode_paged_2pass(const Array& q_abs, const Array& q_pe,
                                   const PagedLatentKvPool& kv_pool, int start_pos, float scale) {
    const bool nax = q_abs.ndim() == 3 && q_abs.shape(0) % 16 == 0 && mx::metal::is_nax_available();
    return mla_decode_detail::run(q_abs, q_pe, kv_pool, start_pos, scale, nax);
}

}  // namespace vf::bailing
