#pragma once

// Expert tiling and projection conventions follow oMLX moe.py (oMLX contributors, Apache-2.0).
// SHA-256: 97b1f695a3dff63ff9ad860a30e2e98a1876a02e8d46dd1b7acaf43c6e9ff0a6
// Code types follow FITQ FORMAT.md section 6 (Morrowmake, CC BY 4.0).
// SHA-256: 19607407e89c23f81713239608d48541d9a7e518cd27aed026bf7bdd011ec8a0

#include "dsv41_moe_fused.hpp"
#include "glm_prefill_moe.hpp"
#include "text_weights.hpp"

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
                                 int sign_stride, float limit, bool pad = true,
                                 bool decode_convention = false) {
    static const auto kernel = vf::metal_kernel(
        "trellis_moe_rotate", {"x", "signs", "rows", "norm", "experts", "order", "limit"},
        {"xh", "xsum"}, trellis::rotate_source,
        std::string(moe_header) + trellis::signs_header + activation_header);
    const int rows = routes.experts.shape(0);
    const bool prefill_sum = ordered_x && !decode_convention;
    // Keep a zero row even when every route fits in a full matrix tile.
    const int padded = (ordered_x && pad) ? (rows / trellis::prefill_rows + 1) * trellis::prefill_rows : rows;
    return kernel(
        {x, tr.isign, Array(rows), Array(static_cast<float>(1 / std::sqrt(double(tr.rot_in)))),
         routes.experts, routes.order, Array(limit)},
        {{padded, tr.k}, {padded, tr.k / trellis::rotation_group(tr.rot_in)}}, {mx::float16, mx::float32},
        {trellis::threads * (tr.k / tr.rot_in), padded, 1}, {trellis::threads, 1, 1},
        {{"X", x.dtype()}, {"K", tr.k}, {"ROT", tr.rot_in}, {"ORDERED_X", ordered_x},
         {"PREFILL_SUM", prefill_sum}, {"DN", dn}, {"TOPK", routes.topk}, {"SIGN_STRIDE", sign_stride}},
        std::nullopt, false, mx::Device::gpu);
}

inline std::vector<Array> rotate_shared_prefill(const TrellisLinearEntry& tr, const Array& x) {
    static const auto kernel = vf::metal_kernel(
        "trellis_moe_rotate_shared", {"x", "signs", "rows", "norm"}, {"xh", "xsum"},
        trellis::rotate_source, trellis::signs_header);
    const int rows = x.shape(0);
    return kernel(
        {x, tr.isign, Array(rows), Array(static_cast<float>(1 / std::sqrt(double(tr.rot_in))))},
        {{rows, tr.k}, {rows, tr.k / trellis::rotation_group(tr.rot_in)}}, {mx::float16, mx::float32},
        {trellis::threads * (tr.k / tr.rot_in), rows, 1}, {trellis::threads, 1, 1},
        {{"X", x.dtype()}, {"K", tr.k}, {"ROT", tr.rot_in}, {"PREFILL_SUM", false}},
        std::nullopt, false, mx::Device::gpu);
}

inline Array finish(const TrellisLinearEntry& tr, const Array& partial, const Array& sums,
                    const Routes& routes, float centre, bool dn, bool prefill) {
    static const auto kernel = vf::metal_kernel(
        "trellis_moe_finish", {"partial", "xsum", "scale", "signs", "centre", "rs_scale",
                               "experts", "order", "route_w"},
        {"y"}, trellis::finish_source, std::string(moe_header) + trellis::signs_header);
    const int rows = routes.experts.shape(0);
    const auto output_type = dn ? mx::bfloat16 : mx::float32;
    return kernel(
        {partial, sums, tr.rscale, tr.osign, Array(centre), Array(trellis::rscale_normalizer(tr.rot_in, prefill)),
         routes.experts, routes.order, routes.weights},
        {{rows, tr.n}}, {output_type}, {tr.n, rows, 1}, {trellis::threads, 1, 1},
        {{"Y", output_type}, {"N", tr.n}, {"S", partial.shape(1)}, {"XGROUPS", sums.shape(1)},
         {"PREFILL", prefill}, {"DN", dn}},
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
         {"STEP", spec.step}, {"FINE", spec.fine}}, std::nullopt, false, mx::Device::gpu)[0];
    return finish(tr, partial, rotated[1], routes, spec.centre, dn, false);
}

inline thread_local uint64_t nax_launches = 0;
inline thread_local uint64_t exact_prefill_calls = 0;

inline Array prefill_tiles(const TrellisLinearEntry& tr, const std::vector<Array>& rotated,
                           const Routes& routes, const glm_prefill_moe::Tiles& tiles, bool dn, bool nax) {
    static const auto simd_kernel = vf::metal_kernel(
        "trellis_moe_prefill_simd", {"w", "xh", "rows", "tiles", "count"}, {"partial"},
        trellis::gemm_source, std::string("#include <metal_simdgroup_matrix>\n") + moe_header + trellis::codes_header);
    const auto& kernel = [&]() -> const auto& {
        if (!nax) return simd_kernel;
        static const auto nax_kernel = vf::metal_kernel(
            "trellis_moe_prefill_nax", {"w", "xh", "rows", "tiles", "count"}, {"partial"}, trellis::gemm_source,
            std::string("#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                        "#define VF_TRELLIS_NAX\n") + moe_header + trellis::codes_header);
        return nax_kernel;
    }();
    const int rows = routes.experts.shape(0);
    const auto spec = trellis::parameters(tr.code);
    const auto partial = kernel(
        {tr.words, rotated[0], Array(rows), tiles.tiles, tiles.count}, {{rows, 1, tr.n}}, {mx::float32},
        {trellis::threads * (tr.n / 64), tiles.max_tiles, 1}, {trellis::threads, 1, 1},
        {{"N", tr.n}, {"K", tr.k}, {"S", 1}, {"W", static_cast<int>(tr.code)},
         {"STEP", spec.step}, {"FINE", spec.fine}}, std::nullopt, false, mx::Device::gpu)[0];
    if (nax) ++nax_launches;
    return finish(tr, partial, rotated[1], routes, spec.centre, dn, true);
}

inline constexpr auto tg_tile_header = R"metal(
template <int W, int STEP, int FINE>
struct TgTile {
    const threadgroup uint* words;

    inline uint packet_word(int g, int w) const {
        constexpr int GW = W / 4;
        const int ordered = w < 4 ? 4 * g + w : 16 + g * (GW - 4) + w - 4;
        return words[ordered];
    }

    inline uint coarse(int w) const {
        constexpr int CW = STEP / 2;
        return packet_word(w / CW, FINE * 2 + w % CW);
    }

    inline uint fine(int w) const {
        constexpr int FW = FINE == 0 ? 1 : FINE * 2;
        return packet_word(w / FW, w % FW);
    }

    inline uchar4 quad(int q) const {
        return decode_quad<STEP, FINE>(*this, q);
    }
};
)metal";

inline constexpr auto decode_union_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int S = K / XG;
    constexpr int W4 = W / 4;
    constexpr int H_TILE = 8;

    const uint u = threadgroup_position_in_grid.y;
    uint count = 0u;
    uint expert = 0u;
    size_t hits_base = 0u;
    if constexpr (COMPACT) {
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
        if constexpr (COMPACT) return route_hits[hits_base + h];
        return table[hits_base + h];
    };

    const int tid = int(thread_position_in_threadgroup.x);
    const int nt = tid / 16;
    const int lane16 = tid % 16;
    const int tg_n = int(threadgroup_position_in_grid.x) * 128;
    const int n = tg_n + tid;
    const int split = int(threadgroup_position_in_grid.z);
    const int first = split * XG;
    const device uint* bank = w + size_t(expert) * (size_t(N / 16) * (K / 16) * W);

    threadgroup uint tile_words[8][W];

    auto run_fixed = [&](uint h0, uint n_hits) {
        auto run_exact = [&](auto h_tag) {
            constexpr uint H = decltype(h_tag)::value;
            uint hits[H];
            uint xrows[H];
            #pragma unroll
            for (uint h = 0u; h < H; ++h) {
                hits[h] = get_hit(h0 + h);
                xrows[h] = SHARED_X ? (hits[h] / uint(TOPK)) : hits[h];
            }
            float acc[H] = {};
            for (int c = first; c < first + XG; c += 16) {
                const auto tile = open_tile<K, W, STEP, FINE>(bank, (tg_n + nt * 16) / 16, c / 16);
                if (lane16 < W4) {
                    const uint4 v = *(const device uint4*)(tile.base + size_t(lane16 * tile.stride) * 4);
                    threadgroup uint* dst = tile_words[nt] + lane16 * 4;
                    dst[0] = v.x;
                    dst[1] = v.y;
                    dst[2] = v.z;
                    dst[3] = v.w;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const TgTile<W, STEP, FINE> tg_tile{tile_words[nt]};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uchar4 bytes = tg_tile.quad(lane16 * 4 + q);
                    const float4 b = float4(as_type<half4>(ushort4(bytes)));
                    #pragma unroll
                    for (uint h = 0u; h < H; ++h) {
                        const auto p = xh + size_t(xrows[h]) * K + c + 4 * q;
                        acc[h] = fma(float(p[0]), b[0], acc[h]);
                        acc[h] = fma(float(p[1]), b[1], acc[h]);
                        acc[h] = fma(float(p[2]), b[2], acc[h]);
                        acc[h] = fma(float(p[3]), b[3], acc[h]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma unroll
            for (uint h = 0u; h < H; ++h) {
                const float offset = centre * xsum[size_t(xrows[h]) * S + split];
                partial[(size_t(hits[h]) * S + split) * N + n] = acc[h] * (64.0f * 16777216.0f) - offset;
            }
        };
        if (n_hits == 1u) {
            run_exact(metal::integral_constant<uint, 1u>{});
        } else if (n_hits == 2u) {
            run_exact(metal::integral_constant<uint, 2u>{});
        } else if (n_hits == 3u) {
            run_exact(metal::integral_constant<uint, 3u>{});
        } else if (n_hits == 4u) {
            run_exact(metal::integral_constant<uint, 4u>{});
        } else {
            uint hits[H_TILE];
            uint xrows[H_TILE];
            #pragma unroll
            for (uint h = 0u; h < uint(H_TILE); ++h) {
                const uint idx = h < n_hits ? h : 0u;
                hits[h] = get_hit(h0 + idx);
                xrows[h] = SHARED_X ? (hits[h] / uint(TOPK)) : hits[h];
            }
            float acc[H_TILE] = {};
            for (int c = first; c < first + XG; c += 16) {
                const auto tile = open_tile<K, W, STEP, FINE>(bank, (tg_n + nt * 16) / 16, c / 16);
                if (lane16 < W4) {
                    const uint4 v = *(const device uint4*)(tile.base + size_t(lane16 * tile.stride) * 4);
                    threadgroup uint* dst = tile_words[nt] + lane16 * 4;
                    dst[0] = v.x;
                    dst[1] = v.y;
                    dst[2] = v.z;
                    dst[3] = v.w;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const TgTile<W, STEP, FINE> tg_tile{tile_words[nt]};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uchar4 bytes = tg_tile.quad(lane16 * 4 + q);
                    const float4 b = float4(as_type<half4>(ushort4(bytes)));
                    #pragma unroll
                    for (uint h = 0u; h < uint(H_TILE); ++h) {
                        if (h < n_hits) {
                            const auto p = xh + size_t(xrows[h]) * K + c + 4 * q;
                            acc[h] = fma(float(p[0]), b[0], acc[h]);
                            acc[h] = fma(float(p[1]), b[1], acc[h]);
                            acc[h] = fma(float(p[2]), b[2], acc[h]);
                            acc[h] = fma(float(p[3]), b[3], acc[h]);
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma unroll
            for (uint h = 0u; h < uint(H_TILE); ++h) {
                if (h < n_hits) {
                    const float offset = centre * xsum[size_t(xrows[h]) * S + split];
                    partial[(size_t(hits[h]) * S + split) * N + n] = acc[h] * (64.0f * 16777216.0f) - offset;
                }
            }
        }
    };

    for (uint h0 = 0u; h0 < count; h0 += uint(H_TILE)) {
        run_fixed(h0, min(count - h0, uint(H_TILE)));
    }
)metal";

inline Array decode_union(const TrellisLinearEntry& tr, const std::vector<Array>& rotated,
                          const Routes& routes, bool shared_x, bool dn, int u_cap,
                          const Array& table, const Array& route_hits, bool compact) {
    static const auto kernel = vf::metal_kernel(
        "trellis_moe_decode_union", {"w", "xh", "xsum", "centre", "table", "route_hits"}, {"partial"},
        decode_union_source, std::string(moe_header) + trellis::codes_header + tg_tile_header);
    const int total_routes = routes.experts.shape(0);
    const int xg = trellis::rotation_group(tr.rot_in);
    const int splits = tr.k / xg;
    const auto spec = trellis::parameters(tr.code);
    const auto partial = kernel(
        {tr.words, rotated[0], rotated[1], Array(spec.centre), table, route_hits},
        {{total_routes, splits, tr.n}}, {mx::float32},
        {tr.n, u_cap, splits}, {trellis::threads, 1, 1},
        {{"K", tr.k}, {"N", tr.n}, {"XG", xg}, {"W", static_cast<int>(tr.code)},
         {"STEP", spec.step}, {"FINE", spec.fine}, {"TOPK", routes.topk},
         {"SHARED_X", shared_x}, {"COMPACT", compact},
         {"TABLE_STRIDE", dsv41::moe_fused::kMaxTableStride}},
        std::nullopt, false, mx::Device::gpu)[0];
    return finish(tr, partial, rotated[1], routes, spec.centre, dn, false);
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
    const int rows = x.shape(0);
    const int topk = ids.shape(1);
    const int total_routes = rows * topk;
    auto flat_ids = mx::contiguous(mx::reshape(ids, {-1}));
    auto flat_weights = mx::contiguous(mx::reshape(weights, {-1}));
    const bool use_compact =
        (rows > 8 || total_routes > dsv41::moe_fused::kSmallMaxRoutes) &&
        bank.num_experts <= dsv41::moe_fused::kCompactMaxExperts;
    if (!use_compact && total_routes > dsv41::moe_fused::kSmallMaxRoutes) {
        return trellis_moe_decode(bank, x, ids, weights, limit);
    }

    Array table(0.0f);
    Array route_hits(0.0f);
    if (use_compact) {
        auto compact_table = dsv41::moe_fused::expert_union_compact(flat_ids, bank.num_experts);
        table = std::move(compact_table.meta);
        route_hits = std::move(compact_table.hits);
    } else {
        table = dsv41::moe_fused::expert_union(flat_ids);
        route_hits = table;
    }

    const int u_cap = std::min(total_routes, bank.num_experts);
    const Routes routes{flat_ids, flat_ids, flat_weights, topk};
    const std::vector<Array> gu_rot = [&]() {
        if (bank.shared_gu_isign) {
            auto row_ids = mx::slice(flat_ids, {0}, {rows});
            const Routes shared_routes{row_ids, row_ids, flat_weights, 1};
            return rotate(bank.gu, x, shared_routes, false, false, 0, limit);
        }
        return rotate(bank.gu, x, routes, false, false, bank.hidden / 32, limit);
    }();
    auto gu = decode_union(bank.gu, gu_rot, routes, bank.shared_gu_isign, false,
                           u_cap, table, route_hits, use_compact);
    auto dn_rot = rotate(bank.dn, gu, routes, true, false, bank.inter / 32, limit);
    return decode_union(bank.dn, dn_rot, routes, false, true,
                        u_cap, table, route_hits, use_compact);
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

inline constexpr auto prefill_nax_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int PAD_K = BK + 8;
    constexpr int SM = BM / 2;
    constexpr int SN = 32;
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
    const int sg_m = sg >> 2;
    const int sg_n = sg & 3;
    const int col = int(threadgroup_position_in_grid.x) * BN;

    union alignas(16) PrefillSmem {
        struct {
            half a[BM * PAD_K];
            half b[BN * PAD_K];
        } ab;
        float c[32 * BN];
    };
    threadgroup PrefillSmem smem;
    threadgroup float row_xsum[BM];
    threadgroup uint row_orig[BM];
    threadgroup uint row_xidx[BM];

    if (tid < BM) {
        float s = 0.0f;
        uint orig = 0u;
        uint xrow = 0u;
        if (tid < len) {
            const int slot = tile_begin + tid;
            if constexpr (SHARED_X || DN) {
                orig = order[slot];
            }
            xrow = SHARED_X ? (orig / uint(TOPK)) : uint(slot);
            for (int g = 0; g < XGROUPS; ++g) {
                s += xsum[size_t(xrow) * XGROUPS + g];
            }
        }
        row_xsum[tid] = s;
        if constexpr (SHARED_X || DN) row_orig[tid] = orig;
        if constexpr (SHARED_X) row_xidx[tid] = xrow;
    }
    if constexpr (SHARED_X) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using Input = metal::tensor<threadgroup half, Extents, metal::tensor_inline>;
    using Output = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;
    Input ta(smem.ab.a, Extents(PAD_K, BM), Strides{1, PAD_K});
    Input tb(smem.ab.b, Extents(PAD_K, BN), Strides{1, PAD_K});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        SM, SN, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    using SliceA = decltype(ta.template slice<32, SM>(0, 0));
    using SliceB = decltype(tb.template slice<32, SN>(0, 0));
    auto acc = op.template get_destination_cooperative_tensor<SliceA, SliceB, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const device uint* bank = w + size_t(expert) * (size_t(N / 16) * (K / 16) * W);
    const int a_tid = tid - 128;
    const int k_vec = a_tid & 7;
    const int m_base = a_tid >> 3;

    for (int k = 0; k < K; k += BK) {
        if (tid < 128) {
            trellis_prefill_load_b_tile<K, W, STEP, FINE, PAD_K>(bank, col, k, tid, smem.ab.b);
        } else {
            #pragma unroll
            for (int mr = m_base; mr < BM; mr += 16) {
                uint4 val = uint4(0u);
                if (mr < len) {
                    const uint xrow = SHARED_X ? row_xidx[mr] : uint(tile_begin + mr);
                    val = trellis_load_half8_bits(xh + size_t(xrow) * K + k + k_vec * 8);
                }
                *(threadgroup uint4*)(smem.ab.a + mr * PAD_K + k_vec * 8) = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto a0 = ta.template slice<32, SM>(0, sg_m * SM);
        auto b0 = tb.template slice<32, SN>(0, sg_n * SN);
        op.run(a0, b0, acc);
        auto a1 = ta.template slice<32, SM>(32, sg_m * SM);
        auto b1 = tb.template slice<32, SN>(32, sg_n * SN);
        op.run(a1, b1, acc);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const device float* expert_rs = rs + size_t(expert) * N;
    const device uint* expert_osign = osign + size_t(expert) * (N / 32);
    const int rb = 4 * int(lane);

    auto emit_row = [&](int smem_r, int tile_r) {
        if (tile_r >= len) return;
        float zz[4];
        trellis_prefill_fwht128_row(
            smem.c + smem_r * BN, centre * row_xsum[tile_r],
            expert_rs, rs_scale, expert_osign, col, lane, zz);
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
            if (sg_m == phase) {
                acc.store(out.template slice<SN, SM>(sg_n * SN, 0));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int mr = sg + 8 * r;
                emit_row(mr, phase * SM + mr);
            }
            if (phase == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        Output out(smem.c, Extents(BN, BM), Strides{1, BN});
        acc.store(out.template slice<SN, SM>(sg_n * SN, sg_m * SM));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int mr = sg + 8 * r;
            emit_row(mr, mr);
        }
    }
)metal";

inline Array prefill_tiles_nax(const TrellisLinearEntry& tr, const std::vector<Array>& rotated,
                               const Routes& routes, const glm_prefill_moe::Tiles& tiles,
                               bool shared_x, bool dn) {
    static const std::string header = std::string(
        "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n") +
        trellis::codes_header + trellis::nax_rows_header + trellis::nax_prefill_header;
    static const auto kernel = vf::metal_kernel(
        "trellis_moe_prefill_nax_fused",
        {"w", "xh", "xsum", "rs", "osign", "tiles", "count", "order", "route_w"},
        {"y"}, prefill_nax_source, header);
    const int total_routes = routes.experts.shape(0);
    const int bm = tiles.plan.bm;
    constexpr int bn = 128;
    const int n_tiles = tr.n / bn;
    const auto spec = trellis::parameters(tr.code);
    const float rs_scale = trellis::rscale_normalizer(tr.rot_in, false);
    const auto output_type = dn ? mx::bfloat16 : mx::float32;
    auto out = kernel(
        {tr.words, rotated[0], rotated[1], tr.rscale, tr.osign,
         tiles.tiles, tiles.count, routes.order, routes.weights},
        {{total_routes, tr.n}}, {output_type},
        {trellis::nax_threads * n_tiles, tiles.max_tiles, 1}, {trellis::nax_threads, 1, 1},
        {{"Y", output_type}, {"N", tr.n}, {"K", tr.k}, {"BM", bm},
         {"W", static_cast<int>(tr.code)}, {"STEP", spec.step}, {"FINE", spec.fine},
         {"XGROUPS", rotated[1].shape(1)}, {"TOPK", routes.topk},
         {"SHARED_X", shared_x}, {"DN", dn},
         {"CENTRE_BITS", std::bit_cast<int>(spec.centre)},
         {"RS_SCALE_BITS", std::bit_cast<int>(rs_scale)}},
        std::nullopt, false, mx::Device::gpu)[0];
    ++nax_launches;
    return out;
}

inline Array trellis_moe_prefill(const TrellisExpertBank& bank, const Array& x,
                                 const Array& ids, const Array& weights, float limit, bool nax) {
    auto x_in = mx::contiguous(x);
    auto flat_ids = mx::contiguous(mx::reshape(ids, {-1}));
    auto flat_weights = mx::contiguous(mx::reshape(weights, {-1}));
    const int topk = ids.shape(1);
    const int total_routes = flat_ids.shape(0);
    auto [sorted_experts, order] = sort_routes(flat_ids, bank.num_experts);
    const Routes routes{std::move(sorted_experts), std::move(order), std::move(flat_weights), topk};

    const bool use_nax_gu = nax && trellis::nax_prefill_supported(bank.gu);
    const bool use_nax_dn = nax && trellis::nax_prefill_supported(bank.dn);
    const int nax_bm = total_routes <= 256 ? 32 : 64;
    std::optional<glm_prefill_moe::Tiles> nax_tiles;
    std::optional<glm_prefill_moe::Tiles> legacy_tiles;
    if (use_nax_gu || use_nax_dn) {
        nax_tiles = glm_prefill_moe::scan_tiles(
            routes.experts, bank.num_experts, {0, nax_bm, 64, 0, 0}, mx::Device::gpu);
    }
    if (!use_nax_gu || !use_nax_dn) {
        legacy_tiles = glm_prefill_moe::scan_tiles(
            routes.experts, bank.num_experts, {0, trellis::prefill_rows, 64, 0, 0}, mx::Device::gpu);
    }

    const bool shared_x = use_nax_gu && bank.shared_gu_isign;
    const auto xh = shared_x
        ? rotate_shared_prefill(bank.gu, x_in)
        : rotate(bank.gu, x_in, routes, false, true,
                 bank.shared_gu_isign ? 0 : bank.hidden / 32, limit, !use_nax_gu, use_nax_gu);
    const auto gu = use_nax_gu
        ? prefill_tiles_nax(bank.gu, xh, routes, *nax_tiles, shared_x, false)
        : prefill_tiles(bank.gu, xh, routes, *legacy_tiles, false, nax);
    const auto activated = rotate(bank.dn, gu, routes, true, true, bank.inter / 32, limit, !use_nax_dn, use_nax_dn);
    return use_nax_dn
        ? prefill_tiles_nax(bank.dn, activated, routes, *nax_tiles, false, true)
        : prefill_tiles(bank.dn, activated, routes, *legacy_tiles, true, nax);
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
                trellis_exact_load_b_tile<K, W, STEP, FINE>(bank, col, c, tid, smem.tile.b);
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
                    total[r][0] += acc[r][0] * (64.0f * 16777216.0f) - offset;
                    total[r][1] += acc[r][1] * (64.0f * 16777216.0f) - offset;
                }
            }
        }
    }

    const device float* expert_rs = rs + size_t(expert) * N;
    const device uint* expert_osign = osign + size_t(expert) * (N / 32);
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
    const float rs_scale = trellis::rscale_normalizer(tr.rot_in, false);
    const auto output_type = dn ? mx::bfloat16 : mx::float32;
    auto out = kernel(
        {tr.words, rotated[0], rotated[1], tr.rscale, tr.osign,
         tiles.tiles, tiles.count, routes.order, routes.weights},
        {{total_routes, tr.n}}, {output_type},
        {tgroup * n_tiles, tiles.max_tiles, 1}, {tgroup, 1, 1},
        {{"Y", output_type}, {"N", tr.n}, {"K", tr.k}, {"BM", bm}, {"XG", xg},
         {"W", static_cast<int>(tr.code)}, {"STEP", spec.step}, {"FINE", spec.fine},
         {"TOPK", routes.topk}, {"SHARED_X", shared_x}, {"DN", dn},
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
        : rotate(bank.gu, x_in, routes, false, true, bank.hidden / 32, limit, false, true);
    const auto gu = prefill_tiles_exact(bank.gu, xh, routes, tiles, bank.shared_gu_isign, false);
    const auto activated = rotate(bank.dn, gu, routes, true, true, bank.inter / 32, limit, false, true);
    return prefill_tiles_exact(bank.dn, activated, routes, tiles, false, true);
}

inline Array forward_routed(const TrellisExpertBank& bank, const Array& x, const Array& ids,
                            const Array& weights, float limit, bool exact_lanes, bool verify_nax = false) {
    (void)verify_nax;
    const int rows = x.shape(0), topk = ids.shape(1);
    if (rows == 0) return mx::zeros({0, topk, bank.hidden}, mx::bfloat16);
    if (rows >= 5 && !exact_lanes) {
        auto out = trellis_moe_prefill(bank, x, ids, weights, limit, mx::metal::is_nax_available());
        return mx::reshape(out, {rows, topk, bank.hidden});
    }
    if (rows <= decode_rows) {
        auto out = rows >= 2 ? trellis_moe_decode_union(bank, x, ids, weights, limit)
                             : trellis_moe_decode(bank, x, ids, weights, limit);
        return mx::reshape(out, {rows, topk, bank.hidden});
    }
    if (mx::default_device() == mx::Device::gpu &&
        trellis::nax_prefill_supported(bank.gu) &&
        trellis::nax_prefill_supported(bank.dn)) {
        auto out = trellis_moe_prefill_exact(bank, x, ids, weights, limit);
        return mx::reshape(out, {rows, topk, bank.hidden});
    }
    std::vector<Array> chunks;
    chunks.reserve((rows + decode_rows - 1) / decode_rows);
    for (int start = 0; start < rows; start += decode_rows) {
        const int end = std::min(start + decode_rows, rows);
        const int chunk_rows = end - start;
        auto x_chunk = mx::slice(x, {start, 0}, {end, bank.hidden});
        auto id_chunk = mx::slice(ids, {start, 0}, {end, topk});
        auto w_chunk = mx::slice(weights, {start, 0}, {end, topk});
        chunks.push_back(chunk_rows >= 2
                             ? trellis_moe_decode_union(bank, x_chunk, id_chunk, w_chunk, limit)
                             : trellis_moe_decode(bank, x_chunk, id_chunk, w_chunk, limit));
    }
    return mx::reshape(mx::concatenate(chunks, 0), {rows, topk, bank.hidden});
}

} // namespace vf::trellis_moe
