#pragma once

// Expert tiling and projection conventions follow oMLX moe.py (oMLX contributors, Apache-2.0).
// SHA-256: 97b1f695a3dff63ff9ad860a30e2e98a1876a02e8d46dd1b7acaf43c6e9ff0a6
// Code types follow FITQ FORMAT.md section 6 (Morrowmake, CC BY 4.0).
// SHA-256: 19607407e89c23f81713239608d48541d9a7e518cd27aed026bf7bdd011ec8a0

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

inline Array trellis_moe_decode(const TrellisExpertBank& bank, const Array& x,
                                const Array& ids, const Array& weights, float limit) {
    const int topk = ids.shape(1);
    auto flat_ids = mx::reshape(ids, {-1});
    const Routes routes{flat_ids, flat_ids, mx::reshape(weights, {-1}), topk};
    auto gu = decode(bank.gu, x, routes, false, bank.shared_gu_isign ? 0 : bank.hidden / 32, limit);
    return decode(bank.dn, gu, routes, true, bank.inter / 32, limit);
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
    const int rows = x.shape(0), topk = ids.shape(1);
    if (rows == 0) return mx::zeros({0, topk, bank.hidden}, mx::bfloat16);
    if (rows >= 5 && (!exact_lanes || verify_nax)) {
        auto out = trellis_moe_prefill(bank, x, ids, weights, limit, mx::metal::is_nax_available());
        return mx::reshape(out, {rows, topk, bank.hidden});
    }
    if (rows <= decode_rows) {
        auto out = trellis_moe_decode(bank, x, ids, weights, limit);
        return mx::reshape(out, {rows, topk, bank.hidden});
    }
    std::vector<Array> chunks;
    chunks.reserve((rows + decode_rows - 1) / decode_rows);
    for (int start = 0; start < rows; start += decode_rows) {
        const int end = std::min(start + decode_rows, rows);
        chunks.push_back(trellis_moe_decode(bank,
            mx::slice(x, {start, 0}, {end, bank.hidden}),
            mx::slice(ids, {start, 0}, {end, topk}),
            mx::slice(weights, {start, 0}, {end, topk}), limit));
    }
    return mx::reshape(mx::concatenate(chunks, 0), {rows, topk, bank.hidden});
}

} // namespace vf::trellis_moe
