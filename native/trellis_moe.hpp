#pragma once

// Expert tiling and projection conventions follow oMLX moe.py (oMLX contributors, Apache-2.0).
// SHA-256: 97b1f695a3dff63ff9ad860a30e2e98a1876a02e8d46dd1b7acaf43c6e9ff0a6
// Code types follow FITQ FORMAT.md section 6 (Morrowmake, CC BY 4.0).
// SHA-256: 19607407e89c23f81713239608d48541d9a7e518cd27aed026bf7bdd011ec8a0

#include "dsv41_moe_fused.hpp"
#include "glm_prefill_moe.hpp"
#include "text_weights.hpp"

#include <array>

namespace vf::trellis_moe {

inline constexpr int decode_rows = 32;
inline constexpr auto moe_header = "#define VF_TRELLIS_MOE\n";

inline constexpr auto activation_header = R"metal(
inline float trellis_swiglu(float g, float u, float limit) {
    #pragma clang fp reassociate(off) contract(off)
    if (limit > 0.0f) {
        g = metal::min(g, limit);
        u = metal::clamp(u, -limit, limit);
    }
    const float y = 1.0f / (1.0f + metal::precise::exp(fabs(g)));
    return (g * (g < 0.0f ? y : 1.0f - y)) * u;
}
)metal";

struct Routes {
    Array experts; // Expert IDs in projection order
    Array order;   // Projection row to original row and slot
    Array weights; // FP32 weights in original row and slot order
    int topk;
};

inline std::vector<Array> rotate(const TrellisLinearEntry& tr, const Array& x,
                                 const Routes& routes, bool dn, bool ordered_x,
                                 int sign_stride, float limit) {
    static const auto kernel = vf::metal_kernel(
        "trellis_moe_rotate", {"x", "signs", "rows", "experts", "order", "limit"},
        {"xh", "xsum"}, trellis::rotate_source,
        std::string(moe_header) + trellis::signs_header + activation_header);
    const int rows = routes.experts.shape(0);
    return kernel(
        {x, tr.isign, Array(rows), routes.experts, routes.order, Array(limit)},
        {{rows, tr.k}, {rows, tr.k / trellis::rotation_group(tr.rot_in)}}, {mx::float16, mx::float32},
        trellis::rotate_grid(rows, tr.k, tr.rot_in), trellis::rotate_tgroup(tr.rot_in),
        {{"X", x.dtype()}, {"K", tr.k}, {"ROT", tr.rot_in}, {"ORDERED_X", ordered_x},
         {"DN", dn}, {"TOPK", routes.topk}, {"SIGN_STRIDE", sign_stride}},
        std::nullopt, false, mx::Device::gpu);
}

inline std::vector<Array> rotate_shared_prefill(const TrellisLinearEntry& tr, const Array& x) {
    static const auto kernel = vf::metal_kernel(
        "trellis_moe_rotate_shared", {"x", "signs", "rows"}, {"xh", "xsum"},
        trellis::rotate_source, trellis::signs_header);
    const int rows = x.shape(0);
    return kernel(
        {x, tr.isign, Array(rows)},
        {{rows, tr.k}, {rows, tr.k / trellis::rotation_group(tr.rot_in)}}, {mx::float16, mx::float32},
        trellis::rotate_grid(rows, tr.k, tr.rot_in), trellis::rotate_tgroup(tr.rot_in),
        {{"X", x.dtype()}, {"K", tr.k}, {"ROT", tr.rot_in}},
        std::nullopt, false, mx::Device::gpu);
}

inline Array finish(const TrellisLinearEntry& tr, const Array& partial,
                    const Routes& routes, bool dn) {
    static const auto kernel = vf::metal_kernel(
        "trellis_moe_finish", {"partial", "scale", "signs", "rs_scale", "experts", "route_w"},
        {"y"}, trellis::finish_source, std::string(moe_header) + trellis::signs_header);
    const int rows = routes.experts.shape(0);
    const auto output_type = dn ? mx::bfloat16 : mx::float32;
    return kernel(
        {partial, tr.rscale, tr.osign, Array(trellis::rscale_normalizer(tr.rot_in)),
         routes.experts, routes.weights},
        {{rows, tr.n}}, {output_type}, {tr.n, rows, 1}, {trellis::threads, 1, 1},
        {{"Y", output_type}, {"N", tr.n}, {"S", partial.shape(1)}, {"DN", dn}},
        std::nullopt, false, mx::Device::gpu)[0];
}

inline Array decode(const TrellisLinearEntry& tr, const Array& x, const Routes& routes,
                    bool dn, int sign_stride, float limit) {
    static const auto kernel = vf::metal_kernel(
        "trellis_moe_decode", {"w", "xh", "xsum", "rows", "centre", "experts"}, {"partial"},
        trellis::decode_source, std::string(moe_header) + trellis::codes_header);
    const int rows = routes.experts.shape(0);
    const int xg = trellis::rotation_group(tr.rot_in);
    const int splits = tr.k / xg;
    const auto spec = trellis::parameters(tr.code);
    const auto rotated = rotate(tr, x, routes, dn, false, sign_stride, limit);
    const auto partial = kernel(
        {tr.words, rotated[0], rotated[1], Array(rows), Array(spec.centre), routes.experts},
        {{rows, splits, tr.n}}, {mx::float32}, {tr.n, rows, splits}, {trellis::threads, 1, 1},
        {{"K", tr.k}, {"N", tr.n}, {"XG", xg}, {"MT", 1}, {"W", static_cast<int>(tr.code)},
         {"STEP", spec.step}, {"FINE", spec.fine}, {"GROUPED", tr.grouped_words}},
        std::nullopt, false, mx::Device::gpu)[0];
    return finish(tr, partial, routes, dn);
}

inline thread_local uint64_t nax_launches = 0;
inline thread_local uint64_t exact_prefill_calls = 0;

inline constexpr auto decode_union_words = R"metal(
// Each half of the SIMD group covers a different packet. Four lanes per
// row group read adjacent columns and share their last coarse word.
template <int K, int W, int STEP, int FINE, bool GROUPED>
inline auto trellis_load_union_words(const device uint4* row, int col, uint lane) {
    const int group = (lane >> 2) & 3;
    if constexpr (!GROUPED || W < 32) {
        return trellis_load_row_group<K, W, STEP, FINE, GROUPED>(row, col, group);
    } else {
        static_assert(W == 32 || W == 40 || W == 48);
        const device uint4* tile = row + size_t(col / 4) * W + col % 4;
        const uint peer = (lane & 16u) | ((lane + 12u) & 15u);
        const uint4 first = tile[group * 4];
        // T4, T5 and T6 have four coarse words after four, six or eight fine words.
        uint4 fine = uint4(0u);
        uint4 coarse;
        if constexpr (W == 32) {
            coarse = tile[(4 + group) * 4];
        } else if constexpr (W == 40) {
            const int plane = 4 + group * 6 / 4;
            const uint4 a = tile[plane * 4], b = tile[(plane + 1) * 4];
            fine.xy = (group & 1) ? a.zw : a.xy;
            coarse = (group & 1) ? b : uint4(a.zw, b.xy);
        } else {
            fine = tile[(4 + 2 * group) * 4];
            coarse = tile[(5 + 2 * group) * 4];
        }
        return T6RegWords{first, fine, coarse, simd_shuffle(coarse.w, peer)};
    }
}
)metal";

inline constexpr auto decode_union_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int BM = 16;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int SN = 32;
    constexpr int S = K / XG;
    constexpr float centre = as_type<float>(uint(CENTRE_BITS));
    constexpr float rs_scale = as_type<float>(uint(RS_SCALE_BITS));

    const uint u = threadgroup_position_in_grid.y;
    // PARTS > 1 gives each threadgroup along grid z a run of XG segments. It stores each segment
    // partial in y as [route, S, N] and `decode_union_finish` adds them in segment order.
    const int part = int(threadgroup_position_in_grid.z);
    const int split_lo = (part * S) / PARTS;
    const int split_hi = ((part + 1) * S) / PARTS;
    const int k_end = split_hi * XG;
    uint count = 0u;
    uint expert = 0u;
    size_t hits_base = 0u;
    if constexpr (SINGLE_ROW) {
        count = 1u;
        expert = route_hits[u];
        hits_base = size_t(u);
    } else if constexpr (COMPACT) {
        const size_t base = size_t(u) * 3u;
        count = table[base];
        if (count == 0u) return;
        expert = table[base + 1u];
        hits_base = size_t(table[base + 2u]);
    } else {
        const size_t base = size_t(u) * TABLE_STRIDE;
        count = table[base];
        if (count == 0u) return;
        expert = table[base + 1u];
        hits_base = base + 2u;
    }
    auto get_hit = [&](uint h) -> uint {
        if constexpr (SINGLE_ROW) return uint(hits_base);
        if constexpr (COMPACT) return route_hits[hits_base + h];
        return table[hits_base + h];
    };

    const int tid = int(thread_position_in_threadgroup.x);
    const uint lane = thread_index_in_simdgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int col = int(threadgroup_position_in_grid.x) * BN;
    const device uint* bank = w + size_t(expert) * (size_t(N / 16) * (K / 16) * W);
    const auto expert_rs = rs + size_t(expert) * N;
    const auto expert_osign = osign + size_t(expert) * (N / 32);

    const int kc_tile = tid & 3;
    const int group = (tid >> 2) & 3;
    const int nr_tile = tid >> 4;
    const device uint4* wrow = (const device uint4*)bank + size_t(col / 16 + nr_tile) * (K / 16) * (W / 4);
    const int n_local_base = nr_tile * 16 + group * 4;
    const int k_local_base = kc_tile * 16;
    const int rb = 4 * int(lane);
    const int a_kvec = tid & 7;
    const int a_m = tid >> 3;

    union alignas(16) DecodeUnionSmem {
        struct {
            uchar b[BN * BK];
            half a[BM * BK];
        } ab;
        float epilogue[BM * BN];
    };
    threadgroup DecodeUnionSmem smem;
    threadgroup float row_xsum[BM];
    threadgroup uint row_hits[BM];

    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using InputA = metal::tensor<threadgroup half, Extents, metal::tensor_inline>;
    using InputB = metal::tensor<threadgroup uchar, Extents, metal::tensor_inline>;
    InputA ta(smem.ab.a, Extents(BK, BM), Strides{1, BK});
    InputB tb(smem.ab.b, Extents(BK, BN), Strides{1, BK});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, SN, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    using SliceA = decltype(ta.template slice<32, BM>(0, 0));
    using SliceB = decltype(tb.template slice<32, SN>(0, 0));
    auto acc = op.template get_destination_cooperative_tensor<SliceA, SliceB, float>();
    auto total = op.template get_destination_cooperative_tensor<SliceA, SliceB, float>();

    for (uint h0 = 0u; h0 < count; h0 += uint(BM)) {
        if (h0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int n_hits = int(min(count - h0, uint(BM)));
        if (tid < BM) {
            row_hits[tid] = (tid < n_hits) ? get_hit(h0 + uint(tid)) : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint a_hit = (a_m < n_hits) ? row_hits[a_m] : 0u;
        const uint a_xrow = SHARED_X ? (a_hit / uint(TOPK)) : a_hit;
        const device half* a_row_ptr = xh + size_t(a_xrow) * K + a_kvec * 8;
        const uint xs_hit = (tid < n_hits) ? row_hits[tid] : 0u;
        const uint xs_xrow = SHARED_X ? (xs_hit / uint(TOPK)) : xs_hit;

        if constexpr (PARTS == 1) {
            #pragma unroll
            for (uint16_t i = 0; i < total.get_capacity(); ++i) total[i] = 0.0f;
        }

        auto words = trellis_load_union_words<K, W, STEP, FINE, GROUPED>(
            wrow, split_lo * (XG / 16) + kc_tile, lane);
        for (int split = split_lo; split < split_hi; ++split) {
            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
            if (tid < BM) {
                row_xsum[tid] = (tid < n_hits) ? xsum[size_t(xs_xrow) * S + split] : 0.0f;
            }
            const int first = split * XG;
            for (int k = first; k < first + XG; k += BK) {
                #pragma unroll
                for (int rl = 0; rl < 4; ++rl) {
                    threadgroup uchar4* dst =
                        (threadgroup uchar4*)(smem.ab.b + (n_local_base + rl) * BK + k_local_base);
                    #pragma unroll
                    for (int kq = 0; kq < 4; ++kq) {
                        dst[kq] = decode_quad<STEP, FINE>(words, rl * 4 + kq);
                    }
                }
                const int next_k = k + BK;
                if (next_k < k_end) {
                    words = trellis_load_union_words<K, W, STEP, FINE, GROUPED>(wrow, next_k / 16 + kc_tile, lane);
                }
                uint4 aval = uint4(0u);
                if (a_m < n_hits) {
                    aval = trellis_load_half8_bits(a_row_ptr + k);
                }
                *(threadgroup uint4*)(smem.ab.a + a_m * BK + a_kvec * 8) = aval;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                auto a0 = ta.template slice<32, BM>(0, 0);
                auto b0 = tb.template slice<32, SN>(0, sg * SN);
                op.run(a0, b0, acc);
                auto a1 = ta.template slice<32, BM>(32, 0);
                auto b1 = tb.template slice<32, SN>(32, sg * SN);
                op.run(a1, b1, acc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                const auto idx = acc.get_multidimensional_index(i);
                const int m_loc = int(idx[1]);
                if (m_loc < n_hits) {
                    const float partial_s = (acc[i] * 64.0f) - (centre * row_xsum[m_loc]);
                    if constexpr (PARTS == 1) {
                        total[i] = total[i] + partial_s;
                    } else {
                        ((device float*)y)[(size_t(row_hits[m_loc]) * S + split) * N + col + sg * SN + int(idx[0])] =
                            partial_s;
                    }
                }
            }
            if (split + 1 < split_hi) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if constexpr (PARTS > 1) continue;

        using Output = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;
        Output out(smem.epilogue, Extents(BN, BM), Strides{1, BN});
        total.store(out.template slice<SN, BM>(sg * SN, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = sg; r < n_hits; r += 4) {
            float zz[4];
            trellis_exact_fwht128_row(
                smem.epilogue + r * BN, expert_rs, rs_scale, expert_osign, col, lane, zz);
            const uint hit = row_hits[r];
            if constexpr (DN) {
                const float rw = route_w[hit];
                #pragma unroll
                for (int q = 0; q < 4; ++q) zz[q] *= rw;
                trellis_store_bf16_quad((device bfloat*)y + size_t(hit) * N + col + rb, zz);
            } else {
                *(device float4*)((device float*)y + size_t(hit) * N + col + rb) =
                    float4(zz[0], zz[1], zz[2], zz[3]);
            }
        }
    }
)metal";

// Adds the segment partials of one route row and 128 columns in segment order, then runs the
// decode_union epilogue.
inline constexpr auto decode_union_finish_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int BN = 128;
    constexpr float rs_scale = as_type<float>(uint(RS_SCALE_BITS));
    const uint hit = threadgroup_position_in_grid.y;
    const int col = int(threadgroup_position_in_grid.x) * BN;
    const int tid = int(thread_position_in_threadgroup.x);
    const uint lane = thread_index_in_simdgroup;
    threadgroup float4 row4[BN / 4];
    threadgroup float* row = (threadgroup float*)row4;
    const device float* p = partial + size_t(hit) * S * N + col + tid;
    float total = 0.0f;
    for (int s = 0; s < S; ++s) total = total + p[size_t(s) * N];
    row[tid] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup_index_in_threadgroup != 0u) return;
    const uint expert = experts[hit];
    float zz[4];
    trellis_exact_fwht128_row(row, rs + size_t(expert) * N, rs_scale, osign + size_t(expert) * (N / 32),
                              col, lane, zz);
    const int rb = 4 * int(lane);
    if constexpr (DN) {
        const float rw = route_w[hit];
        #pragma unroll
        for (int q = 0; q < 4; ++q) zz[q] *= rw;
        trellis_store_bf16_quad((device bfloat*)y + size_t(hit) * N + col + rb, zz);
    } else {
        *(device float4*)((device float*)y + size_t(hit) * N + col + rb) = float4(zz[0], zz[1], zz[2], zz[3]);
    }
)metal";

// Threadgroups per expert that keep a decode_union launch from ending in a long single-wave tail.
inline constexpr int union_target_tiles = 128;

// Widest batch that splits K, with or without the compact route table. Wider batches keep one
// part and the fused epilogue.
inline constexpr int union_split_max_rows = 16;

inline bool decode_union_compact(int rows, int total_routes, int experts) {
    return rows > 1 &&
        (rows > 8 || total_routes > dsv41::moe_fused::kSmallMaxRoutes) &&
        experts <= dsv41::moe_fused::kCompactMaxExperts;
}

// Number of K parts per expert tile. One part keeps the fused epilogue.
inline int decode_union_parts(const TrellisLinearEntry& tr, int rows) {
    if (rows > union_split_max_rows) return 1;
    const int segments = tr.k / trellis::rotation_group(tr.rot_in);
    const int tiles = tr.n / 128;
    return std::clamp((union_target_tiles + tiles / 2) / tiles, 1, segments);
}

inline const std::string& decode_union_header() {
    static const std::string header = std::string(
        "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n") +
        trellis::signs_header + trellis::codes_header + trellis::nax_rows_header +
        trellis::exact_prefill_header + trellis::nax_prefill_header + decode_union_words;
    return header;
}

inline Array decode_union(const TrellisLinearEntry& tr, const std::vector<Array>& rotated,
                          const Routes& routes, bool shared_x, bool dn,
                          int u_cap, const Array& table, const Array& route_hits,
                          bool compact, bool single_row) {
    static const auto kernel = vf::metal_kernel(
        "trellis_moe_decode_union",
        {"w", "xh", "xsum", "rs", "osign", "route_w", "table", "route_hits"}, {"y"},
        decode_union_source, decode_union_header());
    const int total_routes = routes.experts.shape(0);
    const int xg = trellis::rotation_group(tr.rot_in);
    const auto spec = trellis::parameters(tr.code);
    const float rs_scale = trellis::rscale_normalizer(tr.rot_in);
    const auto output_type = dn ? mx::bfloat16 : mx::float32;
    const int parts = decode_union_parts(tr, total_routes / routes.topk);
    const int segments = tr.k / xg;
    const auto stage_type = parts == 1 ? output_type : mx::float32;
    auto out = kernel(
        {tr.words, rotated[0], rotated[1], tr.rscale, tr.osign, routes.weights, table, route_hits},
        {parts == 1 ? mx::Shape{total_routes, tr.n} : mx::Shape{total_routes * segments, tr.n}}, {stage_type},
        {tr.n, u_cap, parts}, {trellis::threads, 1, 1},
        {{"Y", stage_type}, {"PARTS", parts}, {"K", tr.k}, {"N", tr.n}, {"XG", xg},
         {"W", static_cast<int>(tr.code)}, {"STEP", spec.step}, {"FINE", spec.fine},
         {"TOPK", routes.topk}, {"SHARED_X", shared_x}, {"DN", dn},
         {"COMPACT", compact}, {"SINGLE_ROW", single_row},
         {"GROUPED", tr.grouped_words},
         {"TABLE_STRIDE", dsv41::moe_fused::kMaxTableStride},
         {"CENTRE_BITS", std::bit_cast<int>(spec.centre)},
         {"RS_SCALE_BITS", std::bit_cast<int>(rs_scale)}},
        std::nullopt, false, mx::Device::gpu)[0];
    if (parts == 1) return out;
    static const auto finish = vf::metal_kernel(
        "trellis_moe_decode_union_finish", {"partial", "rs", "osign", "route_w", "experts"}, {"y"},
        decode_union_finish_source, decode_union_header());
    return finish(
        {out, tr.rscale, tr.osign, routes.weights, routes.experts},
        {{total_routes, tr.n}}, {output_type}, {tr.n, total_routes, 1}, {trellis::threads, 1, 1},
        {{"Y", output_type}, {"N", tr.n}, {"S", segments}, {"DN", dn},
         {"RS_SCALE_BITS", std::bit_cast<int>(rs_scale)}},
        std::nullopt, false, mx::Device::gpu)[0];
}

inline Array trellis_moe_decode(const TrellisExpertBank& bank, const Array& x,
                                const Array& ids, const Array& weights, float limit) {
    const int topk = ids.shape(1);
    auto flat_ids = mx::reshape(ids, {-1});
    const Routes routes{flat_ids, flat_ids, mx::reshape(weights, {-1}), topk};
    auto gu = decode(bank.gu, x, routes, false, bank.shared_gu_isign ? 0 : bank.hidden / 32, limit);
    return decode(bank.dn, gu, routes, true, bank.inter / 32, limit);
}

inline Array trellis_moe_decode_union(const TrellisExpertBank& bank, const Array& x,
                                      const Array& ids, const Array& weights, float limit) {
    if (mx::default_device() != mx::Device::gpu || !mx::metal::is_nax_available() ||
        !trellis::prefill_tile_aligned(bank.gu) || !trellis::prefill_tile_aligned(bank.dn)) {
        return trellis_moe_decode(bank, x, ids, weights, limit);
    }
    const int rows = x.shape(0);
    const int topk = ids.shape(1);
    const int total_routes = rows * topk;
    auto x_in = mx::contiguous(x);
    auto flat_ids = mx::contiguous(mx::reshape(ids, {-1}));
    auto flat_weights = mx::contiguous(mx::reshape(weights, {-1}));
    const bool single_row = (rows == 1);
    const bool use_compact = decode_union_compact(rows, total_routes, bank.num_experts);
    if (!single_row && !use_compact && total_routes > dsv41::moe_fused::kSmallMaxRoutes) {
        return trellis_moe_decode(bank, x_in, ids, weights, limit);
    }

    Array table(0.0f);
    Array route_hits(0.0f);
    if (single_row) {
        table = flat_ids;
        route_hits = flat_ids;
    } else if (use_compact) {
        auto compact_table = dsv41::moe_fused::expert_union_compact(flat_ids, bank.num_experts);
        table = std::move(compact_table.meta);
        route_hits = std::move(compact_table.hits);
    } else {
        table = dsv41::moe_fused::expert_union(flat_ids);
        route_hits = table;
    }

    const int u_cap = single_row ? total_routes : std::min(total_routes, bank.num_experts);
    const Routes routes{flat_ids, flat_ids, flat_weights, topk};
    const auto xh_gu = bank.shared_gu_isign
        ? rotate_shared_prefill(bank.gu, x_in)
        : rotate(bank.gu, x_in, routes, false, false, bank.hidden / 32, limit);
    auto gu = decode_union(bank.gu, xh_gu, routes, bank.shared_gu_isign, false,
                           u_cap, table, route_hits, use_compact, single_row);
    const auto xh_dn = rotate(bank.dn, gu, routes, true, false, bank.inter / 32, limit);
    return decode_union(bank.dn, xh_dn, routes, false, true,
                        u_cap, table, route_hits, use_compact, single_row);
}

inline std::pair<Array, Array> sort_routes(const Array& flat_ids, int num_experts) {
    const int total_routes = flat_ids.shape(0);
    if (mx::default_device() == mx::Device::gpu && total_routes > 0 &&
        num_experts > 0 && num_experts <= 1024 &&
        (flat_ids.dtype() == mx::uint32 || flat_ids.dtype() == mx::int32)) {
        static const auto place = vf::metal_kernel(
            "trellis_moe_route_place", {"idx", "base", "n_routes"},
            {"sorted_ids", "order"},
            R"metal(
            const uint lid = thread_position_in_threadgroup.x;
            const uint block = threadgroup_position_in_grid.x;
            const uint i = block * uint(B) + lid;
            const uint n = uint(n_routes);
            threadgroup uint keys[B];
            keys[lid] = i < n ? uint(idx[i]) : 0xffffffffu;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (i < n) {
                const uint e = keys[lid];
                uint rank = 0;
                for (uint j = 0; j < lid; ++j) rank += keys[j] == e;
                const uint pos = base[block * uint(E) + e] + rank;
                sorted_ids[pos] = e;
                order[pos] = i;
            }
            )metal");
        constexpr int block = glm_prefill_moe::route_block;
        const int blocks = (total_routes + block - 1) / block;
        auto [base, _] = glm_prefill_moe::counting_route_bases(
            flat_ids, total_routes, num_experts, mx::Device::gpu);
        auto out = place(
            {flat_ids, base, Array(total_routes)},
            {{total_routes}, {total_routes}}, {mx::uint32, mx::uint32},
            {block * blocks, 1, 1}, {block, 1, 1},
            {{"E", num_experts}, {"B", block}},
            std::nullopt, false, mx::Device::gpu);
        return {std::move(out[0]), std::move(out[1])};
    }
    auto order = mx::argsort(flat_ids);
    return {mx::take(flat_ids, order, 0), std::move(order)};
}

// One kernel per row bucket BM in {64, 32}. Each bucket reads its tile count and first
// tile from meta[bucket] and meta[2 + bucket].
inline constexpr auto prefill_nax_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int BN = 128;
    constexpr int BK_A = 64;
    constexpr int BK_B = XG % 128 == 0 && K % 128 == 0 ? 128 : 64;
    constexpr int PAD_K_A = BK_A + 8;
    constexpr int PAD_K_B = BK_B + 16;
    constexpr int S = K / XG;
    constexpr int SM = BM / 2;
    constexpr int SN = 32;
    constexpr int BUCKET = BM == 64 ? 0 : 1;
    constexpr float centre = as_type<float>(uint(CENTRE_BITS));
    constexpr float rs_scale = as_type<float>(uint(RS_SCALE_BITS));

    const int tile_id = int(threadgroup_position_in_grid.y);
    if (uint(tile_id) >= meta[BUCKET]) return;
    const device uint* tile_info = tiles + (meta[2 + BUCKET] + uint(tile_id)) * 4;
    const int tile_begin = int(tile_info[0]);
    const int expert = int(tile_info[1]);
    const int len = int(tile_info[2]);

    const int tid = int(thread_position_in_threadgroup.x);
    const uint lane = thread_index_in_simdgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int sg_m = sg >> 2;
    const int sg_n = sg & 3;
    const int col = int(threadgroup_position_in_grid.x) * BN;

    union alignas(16) PrefillSmem {
        struct {
            half a[BM * PAD_K_A];
            uchar b[BN * PAD_K_B];
        } ab;
        float c[32 * BN];
    };
    static_assert(sizeof(PrefillSmem) + BM * (sizeof(float) + 2 * sizeof(uint)) <= 32512);
    threadgroup PrefillSmem smem;
    threadgroup float row_xsum[BM];
    threadgroup uint row_orig[BM];
    threadgroup uint row_xidx[BM];

    if constexpr (SHARED_X || DN) {
        if (tid < BM) {
            uint orig = 0u;
            uint xrow = 0u;
            if (tid < len) {
                const int slot = tile_begin + tid;
                orig = order[slot];
                if constexpr (SHARED_X) xrow = orig / uint(TOPK);
            }
            row_orig[tid] = orig;
            if constexpr (SHARED_X) row_xidx[tid] = xrow;
        }
        if constexpr (SHARED_X) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using InputA = metal::tensor<threadgroup half, Extents, metal::tensor_inline>;
    using InputB = metal::tensor<threadgroup uchar, Extents, metal::tensor_inline>;
    using Output = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;
    InputA ta(smem.ab.a, Extents(PAD_K_A, BM), Strides{1, PAD_K_A});
    InputB tb(smem.ab.b, Extents(PAD_K_B, BN), Strides{1, PAD_K_B});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        SM, SN, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    using SliceA = decltype(ta.template slice<32, SM>(0, 0));
    using SliceB = decltype(tb.template slice<32, SN>(0, 0));
    auto total = op.template get_destination_cooperative_tensor<SliceA, SliceB, float>();
    auto acc = op.template get_destination_cooperative_tensor<SliceA, SliceB, float>();
    for (uint16_t i = 0; i < total.get_capacity(); ++i) total[i] = 0.0f;

    const device uint* bank = w + size_t(expert) * (size_t(N / 16) * (K / 16) * W);
    constexpr int A_THREADS = BK_B == 128 ? 256 : 128;
    const int k_vec = tid & 7;
    const int m_base = (tid % A_THREADS) >> 3;

    for (int split = 0; split < S; ++split) {
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
        if (tid < BM) {
            float xs = 0.0f;
            if (tid < len) {
                const uint xrow = SHARED_X ? row_xidx[tid] : uint(tile_begin + tid);
                xs = xsum[size_t(xrow) * S + split];
            }
            row_xsum[tid] = xs;
        }
        const int first = split * XG;
        for (int k = first; k < first + XG; k += BK_B) {
            if constexpr (BK_B == 128) {
                trellis_prefill_load_b_tile<K, W, STEP, FINE, PAD_K_B, 8, GROUPED>(bank, col, k, tid, smem.ab.b);
            } else if (tid < 128) {
                trellis_prefill_load_b_tile<K, W, STEP, FINE, PAD_K_B, 4, GROUPED>(bank, col, k, tid, smem.ab.b);
            }

            #pragma unroll
            for (int sub = 0; sub < BK_B; sub += BK_A) {
                if (BK_B == 128 || tid >= 128) {
                    #pragma unroll
                    for (int mr = m_base; mr < BM; mr += A_THREADS / 8) {
                        uint4 val = uint4(0u);
                        if (mr < len) {
                            const uint xrow = SHARED_X ? row_xidx[mr] : uint(tile_begin + mr);
                            val = trellis_load_half8_bits(xh + size_t(xrow) * K + k + sub + k_vec * 8);
                        }
                        *(threadgroup uint4*)(smem.ab.a + mr * PAD_K_A + k_vec * 8) = val;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sg_m * SM < len) {
                    auto a0 = ta.template slice<32, SM>(0, sg_m * SM);
                    auto b0 = tb.template slice<32, SN>(sub, sg_n * SN);
                    op.run(a0, b0, acc);
                    auto a1 = ta.template slice<32, SM>(32, sg_m * SM);
                    auto b1 = tb.template slice<32, SN>(sub + 32, sg_n * SN);
                    op.run(a1, b1, acc);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (sg_m * SM < len) {
            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                const int m_loc = sg_m * SM + int(acc.get_multidimensional_index(i)[1]);
                const float partial_s = (acc[i] * 64.0f) - (centre * row_xsum[m_loc]);
                total[i] = total[i] + partial_s;
            }
        }
        if (split + 1 < S) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const auto expert_rs = rs + size_t(expert) * N;
    const auto expert_osign = osign + size_t(expert) * (N / 32);
    const int rb = 4 * int(lane);

    auto emit_row = [&](int smem_r, int tile_r) {
        if (tile_r >= len) return;
        float zz[4];
        trellis_exact_fwht128_row(
            smem.c + smem_r * BN, expert_rs, rs_scale, expert_osign, col, lane, zz);
        if constexpr (DN) {
            const uint orig = row_orig[tile_r];
            const float rw = route_w[orig];
            #pragma unroll
            for (int q = 0; q < 4; ++q) zz[q] *= rw;
            trellis_store_bf16_quad((device bfloat*)y + size_t(orig) * N + col + rb, zz);
        } else {
            const int slot = tile_begin + tile_r;
            *(device float4*)((device float*)y + size_t(slot) * N + col + rb) =
                float4(zz[0], zz[1], zz[2], zz[3]);
        }
    };

    if constexpr (BM == 64) {
        Output out(smem.c, Extents(BN, SM), Strides{1, BN});
        #pragma unroll
        for (int phase = 0; phase < 2; ++phase) {
            if (phase == 1 && SM >= len) break;
            if (sg_m == phase) {
                total.store(out.template slice<SN, SM>(sg_n * SN, 0));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int mr = sg + 8 * r;
                emit_row(mr, phase * SM + mr);
            }
            if (phase == 0 && SM < len) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        Output out(smem.c, Extents(BN, BM), Strides{1, BN});
        if (sg_m * SM < len) {
            total.store(out.template slice<SN, SM>(sg_n * SN, sg_m * SM));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int mr = sg + 8 * r;
            emit_row(mr, mr);
        }
    }
)metal";

// Row buckets of the NAX prefill tiles. Above 256 routes (two_level) an expert takes
// 64-row tiles while more than 32 rows remain and puts the rest in one 32-row tile, so
// a 1..32 row tail runs every simdgroup on 16-row slices instead of leaving half of a
// 64-row tile idle. At 256 routes or fewer every expert takes 32-row tiles.
inline constexpr int bucket_rows[2] = {64, 32};

struct BucketTiles {
    Array tiles;      // (row_start, expert, rows, 0) per tile, bucket after bucket
    Array meta;       // tile count of each bucket, then its first tile
    int max_tiles[2]; // tile capacity of each bucket
};

inline BucketTiles scan_bucket_tiles(const Array& sorted_ids, int experts, bool two_level) {
    static const auto scan = vf::metal_kernel(
        "trellis_moe_bucket_tiles", {"idx", "params"}, {"tiles", "meta"},
        R"metal(
        threadgroup uint run_start[MAXE];
        threadgroup uint run_end[MAXE];
        threadgroup uint simd_tot[32];
        constexpr uint rows_of[2] = {64u, 32u};
        const uint lid = thread_position_in_threadgroup.x;
        const uint tg = threads_per_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint m = uint(params[0]);
        const uint e_count = uint(params[1]);
        const uint cap[2] = {uint(params[2]), uint(params[3])};
        for (uint e = lid; e < e_count; e += tg) {
            run_start[e] = 0u;
            run_end[e] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lid; i < m; i += tg) {
            const uint e = idx[i];
            if (e < e_count) {
                if (i == 0u || idx[i - 1u] != e) run_start[e] = i;
                if (i + 1u == m || idx[i + 1u] != e) run_end[e] = i + 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint n_simd = (tg + 31u) / 32u;
        uint running[2] = {0u, 0u};
        for (uint base = 0u; base < e_count; base += tg) {
            const uint e = base + lid;
            uint start = 0u;
            uint cnt = 0u;
            if (e < e_count) {
                start = run_start[e];
                cnt = run_end[e] - start;
            }
            uint n[2];
            n[0] = TWO_LEVEL && cnt > 32u ? (cnt - 32u + 63u) / 64u : 0u;
            n[1] = (cnt - min(cnt, n[0] * 64u) + 31u) / 32u;
            uint consumed = 0u;
            for (int b = 0; b < 2; ++b) {
                const uint local = simd_prefix_exclusive_sum(n[b]);
                const uint tot = simd_sum(n[b]);
                if (lane == 0u) simd_tot[sg] = tot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint prefix = 0u;
                uint total = 0u;
                for (uint s = 0u; s < n_simd; ++s) {
                    const uint v = simd_tot[s];
                    prefix += s < sg ? v : 0u;
                    total += v;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint off = running[b] + prefix + local;
                for (uint j = 0u; j < n[b]; ++j) {
                    const uint rows = min(rows_of[b], cnt - consumed);
                    if (off + j < cap[b]) {
                        *((device uint4*)tiles + (b == 0 ? 0u : cap[0]) + off + j) =
                            uint4(start + consumed, e, rows, 0u);
                    }
                    consumed += rows;
                }
                running[b] += total;
            }
        }
        if (lid == 0u) {
            meta[0] = min(running[0], cap[0]);
            meta[1] = min(running[1], cap[1]);
            meta[2] = 0u;
            meta[3] = cap[0];
        }
        )metal");
    const int routes = sorted_ids.shape(0);
    // Every 64-row tile holds more than 32 rows. A two-level expert has at most one
    // 32-row tile, a single-level one at most one partial 32-row tile.
    const int cap64 = two_level ? routes / 33 : 0;
    const int cap32 = two_level ? std::min(experts, routes)
                                : (routes + 31) / 32 + std::min(experts, routes);
    auto res = scan(
        {sorted_ids, Array({routes, experts, cap64, cap32})},
        {{(cap64 + cap32) * 4}, {4}}, {mx::uint32, mx::uint32}, {1024, 1, 1}, {1024, 1, 1},
        {{"MAXE", experts}, {"TWO_LEVEL", two_level}}, std::nullopt, false, mx::Device::gpu);
    return {std::move(res[0]), std::move(res[1]), {cap64, cap32}};
}

// Runs the bucket kernels into one output so each bucket writes its own rows.
class PrefillNaxPrimitive : public mx::Primitive {
public:
    PrefillNaxPrimitive(mx::Stream stream, int n, int k, TrellisCode code, int rot_in, int topk,
                        bool shared_x, bool dn, bool grouped, int routes, std::array<int, 2> max_tiles)
        : Primitive(stream), n_(n), k_(k), code_(code), rot_in_(rot_in), topk_(topk),
          shared_x_(shared_x), dn_(dn), grouped_(grouped), routes_(routes), max_tiles_(max_tiles) {}

    void eval_cpu(const std::vector<Array>&, std::vector<Array>&) override {
        throw std::runtime_error("trellis moe NAX prefill requires Metal");
    }

    void eval_gpu(const std::vector<Array>& inputs, std::vector<Array>& outputs) override {
        auto& d = mx::metal::device(stream().device);
        auto& encoder = mx::metal::get_command_encoder(stream());
        auto* lib = library(d);
        outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));
        for (int b = 0; b < 2; ++b) {
            if (max_tiles_[b] == 0) continue;
            constexpr int threads = trellis::nax_threads;
            auto* pso = d.get_kernel("trellis_moe_prefill_nax_bm" + std::to_string(bucket_rows[b]), lib);
            if (pso->maxTotalThreadsPerThreadgroup() < static_cast<size_t>(threads)) {
                throw std::runtime_error("trellis_moe_prefill_nax: pipeline maxTotalThreadsPerThreadgroup is below 256");
            }
            encoder.set_compute_pipeline_state(pso);
            for (int i = 0; i < static_cast<int>(inputs.size()); ++i) encoder.set_input_array(inputs[i], i);
            encoder.set_output_array(outputs[0], static_cast<int>(inputs.size()));
            encoder.dispatch_threadgroups(MTL::Size(n_ / 128, max_tiles_[b], 1), MTL::Size(threads, 1, 1));
        }
    }

    DEFINE_NAME(TrellisMoePrefillNax)

    std::vector<mx::Shape> output_shapes(const std::vector<Array>&) override {
        return {{routes_, n_}};
    }

    bool is_equivalent(const Primitive& other) const override {
        const auto& rhs = static_cast<const PrefillNaxPrimitive&>(other);
        return n_ == rhs.n_ && k_ == rhs.k_ && code_ == rhs.code_ && rot_in_ == rhs.rot_in_ &&
               topk_ == rhs.topk_ && shared_x_ == rhs.shared_x_ && dn_ == rhs.dn_ &&
               grouped_ == rhs.grouped_ && routes_ == rhs.routes_ && max_tiles_ == rhs.max_tiles_;
    }

private:
    MTL::Library* library(mx::metal::Device& device) const {
        const int w = static_cast<int>(code_);
        const std::string name = std::string("vf_trellis_moe_prefill_nax_") + (dn_ ? "d" : "g") +
                                 (shared_x_ ? "s" : "r") + "_n" + std::to_string(n_) +
                                 "_k" + std::to_string(k_) + "_w" + std::to_string(w) +
                                 "_r" + std::to_string(rot_in_) + "_t" + std::to_string(topk_) +
                                 (grouped_ ? "_grouped" : "");
        return device.get_library(name, [&] {
            const auto spec = trellis::parameters(code_);
            const float rs_scale = trellis::rscale_normalizer(rot_in_);
            std::string src =
                "#include <metal_stdlib>\n"
                "#include <metal_tensor>\n"
                "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                "using namespace metal;\n";
            src += trellis::signs_header;
            src += trellis::codes_header;
            src += trellis::nax_rows_header;
            src += trellis::exact_prefill_header;
            src += trellis::nax_prefill_header;
            src += "constexpr constant int N = " + std::to_string(n_) + ";\n"
                   "constexpr constant int K = " + std::to_string(k_) + ";\n"
                   "constexpr constant int XG = " + std::to_string(trellis::rotation_group(rot_in_)) + ";\n"
                   "constexpr constant int W = " + std::to_string(w) + ";\n"
                   "constexpr constant int STEP = " + std::to_string(spec.step) + ";\n"
                   "constexpr constant int FINE = " + std::to_string(spec.fine) + ";\n"
                   "constexpr constant int TOPK = " + std::to_string(topk_) + ";\n"
                   "constexpr constant bool SHARED_X = " + (shared_x_ ? "true" : "false") + ";\n"
                   "constexpr constant bool DN = " + (dn_ ? "true" : "false") + ";\n"
                   "constexpr constant bool GROUPED = " + (grouped_ ? "true" : "false") + ";\n"
                   "constexpr constant int CENTRE_BITS = " +
                   std::to_string(std::bit_cast<int>(spec.centre)) + ";\n"
                   "constexpr constant int RS_SCALE_BITS = " +
                   std::to_string(std::bit_cast<int>(rs_scale)) + ";\n";
            for (const int bm : bucket_rows) {
                src += "[[kernel]] void trellis_moe_prefill_nax_bm" + std::to_string(bm) + R"metal((
    const device uint* w [[buffer(0)]],
    const device half* xh [[buffer(1)]],
    const device float* xsum [[buffer(2)]],
    const device float* rs [[buffer(3)]],
    const device uint* osign [[buffer(4)]],
    const device uint* tiles [[buffer(5)]],
    const device uint* meta [[buffer(6)]],
    const device uint* order [[buffer(7)]],
    const device float* route_w [[buffer(8)]],
    device uchar* y [[buffer(9)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = )metal" + std::to_string(bm) + ";\n";
                src += "{\n";
                src += prefill_nax_source;
                src += "}\n}\n";
            }
            return src;
        });
    }

    int n_;
    int k_;
    TrellisCode code_;
    int rot_in_;
    int topk_;
    bool shared_x_;
    bool dn_;
    bool grouped_;
    int routes_;
    std::array<int, 2> max_tiles_;
};

inline Array prefill_tiles_nax(const TrellisLinearEntry& tr, const std::vector<Array>& rotated,
                               const Routes& routes, const BucketTiles& tiles,
                               bool shared_x, bool dn) {
    const int total_routes = routes.experts.shape(0);
    auto out = Array(
        {total_routes, tr.n}, dn ? mx::bfloat16 : mx::float32,
        std::make_shared<PrefillNaxPrimitive>(
            mx::to_stream(mx::Device::gpu), tr.n, tr.k, tr.code, tr.rot_in, routes.topk, shared_x, dn,
            tr.grouped_words, total_routes, std::array<int, 2>{tiles.max_tiles[0], tiles.max_tiles[1]}),
        {tr.words, rotated[0], rotated[1], tr.rscale, tr.osign, tiles.tiles, tiles.meta,
         routes.order, routes.weights});
    ++nax_launches;
    return out;
}

inline Array trellis_moe_prefill_nax(const TrellisExpertBank& bank, const Array& x,
                                     const Array& ids, const Array& weights, float limit) {
    auto x_in = mx::contiguous(x);
    auto flat_ids = mx::contiguous(mx::reshape(ids, {-1}));
    auto flat_weights = mx::contiguous(mx::astype(mx::reshape(weights, {-1}), mx::float32));
    const int topk = ids.shape(1);
    const int total_routes = flat_ids.shape(0);
    auto [sorted_experts, order] = sort_routes(flat_ids, bank.num_experts);
    const Routes routes{std::move(sorted_experts), std::move(order), std::move(flat_weights), topk};
    const auto tiles = scan_bucket_tiles(routes.experts, bank.num_experts, total_routes > 256);
    const auto xh = bank.shared_gu_isign
        ? rotate_shared_prefill(bank.gu, x_in)
        : rotate(bank.gu, x_in, routes, false, true, bank.hidden / 32, limit);
    const auto gu = prefill_tiles_nax(bank.gu, xh, routes, tiles, bank.shared_gu_isign, false);
    const auto activated = rotate(bank.dn, gu, routes, true, true, bank.inter / 32, limit);
    return prefill_tiles_nax(bank.dn, activated, routes, tiles, false, true);
}

inline constexpr auto prefill_exact_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int S = K / XG;
    constexpr int SG_M = BM / 8;
    constexpr int NUM_SG = 8;
    constexpr float centre = as_type<float>(uint(CENTRE_BITS));
    constexpr float rs_scale = as_type<float>(uint(RS_SCALE_BITS));

    const int tile_id = int(threadgroup_position_in_grid.y);
    if (uint(tile_id) >= count[0]) return;
    const device uint* tile_info = tiles + tile_id * 4;
    const int tile_begin = int(tile_info[0]);
    const int expert = int(tile_info[1]);
    const int len = int(tile_info[2]);

    const int tid = int(thread_position_in_threadgroup.x);
    const uint lane = thread_index_in_simdgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int sg_m = tid >> 6;
    const int col_pair = tid & 63;
    const int m_off = sg_m * 8;
    const int n0 = 2 * col_pair;
    const int n1 = n0 + 1;
    const int col = int(threadgroup_position_in_grid.x) * BN;
    const int m_act = min(8, max(0, len - m_off));

    union alignas(16) ExactPrefillSmem {
        struct {
            uchar4 b[4][4][129];
            half xh[BM][64];
        } tile;
        float epilogue[8][128];
    };
    threadgroup ExactPrefillSmem smem;
    threadgroup uint row_orig[BM];
    threadgroup uint row_xidx[BM];

    if constexpr (SHARED_X || DN) {
        if (tid < BM) {
            uint orig = 0u;
            uint xrow = 0u;
            if (tid < len) {
                const int slot = tile_begin + tid;
                orig = order[slot];
                if constexpr (SHARED_X) xrow = orig / uint(TOPK);
            }
            row_orig[tid] = orig;
            if constexpr (SHARED_X) row_xidx[tid] = xrow;
        }
        if constexpr (SHARED_X) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float total[8][2];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        total[r][0] = 0.0f;
        total[r][1] = 0.0f;
    }

    const device uint* bank = w + size_t(expert) * (size_t(N / 16) * (K / 16) * W);
    const int a_tid = tid - 128;
    const int k_vec = a_tid & 7;
    const int m_base = a_tid >> 3;

    for (int split = 0; split < S; ++split) {
        float acc[8][2];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            acc[r][0] = 0.0f;
            acc[r][1] = 0.0f;
        }
        const int first = split * XG;
        for (int c = first; c < first + XG; c += BK) {
            if (tid < 128) {
                trellis_exact_load_b_tile<K, W, STEP, FINE, GROUPED>(bank, col, c, tid, smem.tile.b);
            } else {
                #pragma unroll
                for (int mr = m_base; mr < BM; mr += 16) {
                    uint4 val = uint4(0u);
                    if (mr < len) {
                        const uint xrow = SHARED_X ? row_xidx[mr] : uint(tile_begin + mr);
                        val = trellis_exact_load_half8(xh + size_t(xrow) * K + c + k_vec * 8);
                    }
                    *(threadgroup uint4*)(smem.tile.xh[mr] + k_vec * 8) = val;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (m_act > 0) {
                if (m_act <= 4) {
                    trellis_exact_fma_tile<4>(smem.tile.b, smem.tile.xh, m_off, n0, n1, acc);
                } else {
                    trellis_exact_fma_tile<8>(smem.tile.b, smem.tile.xh, m_off, n0, n1, acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (m_act > 0) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < m_act) {
                    const uint xrow = SHARED_X ? row_xidx[m_off + r] : uint(tile_begin + m_off + r);
                    const float offset = centre * xsum[size_t(xrow) * S + split];
                    total[r][0] += (acc[r][0] * 64.0f) - offset;
                    total[r][1] += (acc[r][1] * 64.0f) - offset;
                }
            }
        }
    }

    const auto expert_rs = rs + size_t(expert) * N;
    const auto expert_osign = osign + size_t(expert) * (N / 32);
    const int rb = 4 * int(lane);
    #pragma unroll
    for (int g = 0; g < SG_M; ++g) {
        const int m_base_g = g * 8;
        const int m_act_g = min(8, max(0, len - m_base_g));
        if (m_act_g <= 0) break;
        if (sg_m == g) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < m_act_g) {
                    smem.epilogue[r][n0] = total[r][0];
                    smem.epilogue[r][n1] = total[r][1];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int r = sg; r < 8; r += NUM_SG) {
            if (r < m_act_g) {
                float zz[4];
                trellis_exact_fwht128_row(smem.epilogue[r], expert_rs, rs_scale, expert_osign, col, lane, zz);
                if constexpr (DN) {
                    const uint orig = row_orig[m_base_g + r];
                    const float rw = route_w[orig];
                    device bfloat* dst = (device bfloat*)y + size_t(orig) * N + col + rb;
                    dst[0] = bfloat(zz[0] * rw);
                    dst[1] = bfloat(zz[1] * rw);
                    dst[2] = bfloat(zz[2] * rw);
                    dst[3] = bfloat(zz[3] * rw);
                } else {
                    const int slot = tile_begin + m_base_g + r;
                    device float* dst = (device float*)y + size_t(slot) * N + col + rb;
                    dst[0] = zz[0];
                    dst[1] = zz[1];
                    dst[2] = zz[2];
                    dst[3] = zz[3];
                }
            }
        }
        if (g + 1 < SG_M) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
)metal";

inline Array prefill_tiles_exact(const TrellisLinearEntry& tr, const std::vector<Array>& rotated,
                                 const Routes& routes, const glm_prefill_moe::Tiles& tiles,
                                 bool shared_x, bool dn) {
    static const std::string header =
        std::string(trellis::signs_header) + trellis::codes_header +
        trellis::nax_rows_header + trellis::exact_prefill_header;
    static const auto kernel = vf::metal_kernel(
        "trellis_moe_prefill_exact",
        {"w", "xh", "xsum", "rs", "osign", "tiles", "count", "order", "route_w"},
        {"y"}, prefill_exact_source, header);
    const int total_routes = routes.experts.shape(0);
    constexpr int bm = 32;
    constexpr int bn = 128;
    constexpr int tgroup = 256;
    const int n_tiles = tr.n / bn;
    const int xg = trellis::rotation_group(tr.rot_in);
    const auto spec = trellis::parameters(tr.code);
    const float rs_scale = trellis::rscale_normalizer(tr.rot_in);
    const auto output_type = dn ? mx::bfloat16 : mx::float32;
    auto out = kernel(
        {tr.words, rotated[0], rotated[1], tr.rscale, tr.osign,
         tiles.tiles, tiles.count, routes.order, routes.weights},
        {{total_routes, tr.n}}, {output_type},
        {tgroup * n_tiles, tiles.max_tiles, 1}, {tgroup, 1, 1},
        {{"Y", output_type}, {"N", tr.n}, {"K", tr.k}, {"BM", bm}, {"XG", xg},
         {"W", static_cast<int>(tr.code)}, {"STEP", spec.step}, {"FINE", spec.fine},
         {"TOPK", routes.topk}, {"SHARED_X", shared_x}, {"DN", dn},
         {"GROUPED", tr.grouped_words},
         {"CENTRE_BITS", std::bit_cast<int>(spec.centre)},
         {"RS_SCALE_BITS", std::bit_cast<int>(rs_scale)}},
        std::nullopt, false, mx::Device::gpu)[0];
    ++exact_prefill_calls;
    return out;
}

inline Array trellis_moe_prefill_exact(const TrellisExpertBank& bank, const Array& x,
                                       const Array& ids, const Array& weights, float limit) {
    auto x_in = mx::contiguous(x);
    auto flat_ids = mx::contiguous(mx::reshape(ids, {-1}));
    auto flat_weights = mx::contiguous(mx::reshape(weights, {-1}));
    const int topk = ids.shape(1);
    auto [sorted_experts, order] = sort_routes(flat_ids, bank.num_experts);
    const Routes routes{std::move(sorted_experts), std::move(order), std::move(flat_weights), topk};
    const auto tiles = glm_prefill_moe::scan_tiles(
        routes.experts, bank.num_experts, {0, 32, 64, 0, 0}, mx::Device::gpu);
    const auto xh = bank.shared_gu_isign
        ? rotate_shared_prefill(bank.gu, x_in)
        : rotate(bank.gu, x_in, routes, false, true, bank.hidden / 32, limit);
    const auto gu = prefill_tiles_exact(bank.gu, xh, routes, tiles, bank.shared_gu_isign, false);
    const auto activated = rotate(bank.dn, gu, routes, true, true, bank.inter / 32, limit);
    return prefill_tiles_exact(bank.dn, activated, routes, tiles, false, true);
}

inline Array forward_routed(const TrellisExpertBank& bank, const Array& x, const Array& ids,
                            const Array& weights, float limit) {
    const int rows = x.shape(0), topk = ids.shape(1);
    if (rows == 0) return mx::zeros({0, topk, bank.hidden}, mx::bfloat16);
    const bool tile_aligned =
        trellis::prefill_tile_aligned(bank.gu) &&
        trellis::prefill_tile_aligned(bank.dn);
    const bool can_prefill_nax =
        mx::default_device() == mx::Device::gpu &&
        mx::metal::is_nax_available() &&
        tile_aligned;
    const bool small_bank_prefill = rows >= 5 && rows * topk >= bank.num_experts * 4;
    if (can_prefill_nax && (rows > decode_rows || small_bank_prefill)) {
        auto out = trellis_moe_prefill_nax(bank, x, ids, weights, limit);
        return mx::reshape(out, {rows, topk, bank.hidden});
    }
    if (rows <= decode_rows) {
        auto out = trellis_moe_decode_union(bank, x, ids, weights, limit);
        return mx::reshape(out, {rows, topk, bank.hidden});
    }
    if (mx::default_device() == mx::Device::gpu && tile_aligned) {
        auto out = trellis_moe_prefill_exact(bank, x, ids, weights, limit);
        return mx::reshape(out, {rows, topk, bank.hidden});
    }
    std::vector<Array> chunks;
    chunks.reserve((rows + decode_rows - 1) / decode_rows);
    for (int start = 0; start < rows; start += decode_rows) {
        const int end = std::min(start + decode_rows, rows);
        auto x_chunk = mx::slice(x, {start, 0}, {end, bank.hidden});
        auto id_chunk = mx::slice(ids, {start, 0}, {end, topk});
        auto w_chunk = mx::slice(weights, {start, 0}, {end, topk});
        chunks.push_back(trellis_moe_decode_union(bank, x_chunk, id_chunk, w_chunk, limit));
    }
    return mx::reshape(mx::concatenate(chunks, 0), {rows, topk, bank.hidden});
}

} // namespace vf::trellis_moe
