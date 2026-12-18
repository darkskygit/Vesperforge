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
                                 const Routes& routes, bool dn, bool prefill,
                                 int sign_stride, float limit) {
    static const auto kernel = vf::metal_kernel(
        "trellis_moe_rotate", {"x", "signs", "rows", "norm", "experts", "order", "limit"},
        {"xh", "xsum"}, trellis::rotate_source,
        std::string(moe_header) + trellis::signs_header + activation_header);
    const int rows = routes.experts.shape(0);
    // Keep a zero row even when every route fits in a full matrix tile.
    const int padded = prefill ? (rows / trellis::prefill_rows + 1) * trellis::prefill_rows : rows;
    return kernel(
        {x, tr.isign, Array(rows), Array(static_cast<float>(1 / std::sqrt(double(tr.rot_in)))),
         routes.experts, routes.order, Array(limit)},
        {{padded, tr.k}, {padded, tr.k / trellis::rotation_group(tr.rot_in)}}, {mx::float16, mx::float32},
        {trellis::threads * (tr.k / tr.rot_in), padded, 1}, {trellis::threads, 1, 1},
        {{"X", x.dtype()}, {"K", tr.k}, {"ROT", tr.rot_in}, {"PREFILL", prefill}, {"DN", dn},
         {"TOPK", routes.topk}, {"SIGN_STRIDE", sign_stride}},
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

inline Array trellis_moe_prefill(const TrellisExpertBank& bank, const Array& x,
                                 const Array& ids, const Array& weights, float limit, bool nax) {
    auto flat = mx::reshape(ids, {-1});
    auto order = mx::argsort(flat);
    const int topk = ids.shape(1);
    const Routes routes{mx::take(flat, order, 0), order, mx::reshape(weights, {-1}), topk};
    const auto tiles = glm_prefill_moe::scan_tiles(
        routes.experts, bank.num_experts, {0, trellis::prefill_rows, 64, 0, 0}, mx::Device::gpu);
    const auto xh = rotate(bank.gu, x, routes, false, true, bank.shared_gu_isign ? 0 : bank.hidden / 32, limit);
    const auto gu = prefill_tiles(bank.gu, xh, routes, tiles, false, nax);
    const auto activated = rotate(bank.dn, gu, routes, true, true, bank.inter / 32, limit);
    return prefill_tiles(bank.dn, activated, routes, tiles, true, nax);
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
